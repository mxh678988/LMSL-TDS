# -*- coding: utf-8 -*-
"""E43：下载前的账本漂移闸。

`pull` / `pull-set` 的判档（显存占用、写盘体积）全部来自账本里的体积快照。
快照一旦与本地实测不符，预检就会给出**看起来确定、实际不可信**的结论：

* 账面写着 22000 MB，本地实际是 26000 MB —— 判档说"可装"，装完 OOM；
* 账面写着 9000 MB，本地实际是 4000 MB —— 判档说"装不下"，白劝退。

E37 有核对能力，E41 让它在启动时自动跑，E42 让它能被界面看到；但**下载这条路上
从没问过账本一句**。本模块补这一问：动手之前先核一遍"这次要下的条目，账本与本地
实测是否一致"，不一致就先停下来说清楚。

设计取舍：

* **只核本次条目**（:func:`check` 收到的 specs），不拿无关条目的漂移拦人；
* **只认会污染判档数字的两种状态**。``size_mismatch`` 直接让判档失真（账面 22 GB、
  实际 26 GB 就敢说"装得下"），必须拦；``ambiguous`` 是多个目录都凑齐了声明文件、
  体积互相矛盾，属于"数字存疑"，提示但不拦。至于 ``name_clash`` / ``incomplete``
  / ``no_snapshot``——它们描述的是"本条目在本地还没就位"或"新条目还没回填体积"，
  这在下载前是常态而不是异常，拿它们拦人纯属制造麻烦，一律忽略；
* **闸自己永不成为新故障源**：找不到 models 根、扫描抛异常、超预算，一律判 pass，
  只把原因写进返回值（CLI 显示一行 debug 级说明）；
* **界面能问同一句**（E46）：CLI 拿的是 ``ModelSpec``，界面手上只有名字，因此额外
  提供 :func:`check_keys`（名字 → 条目 → 同一套裁决）与 :func:`summarize`
  （精简 JSON + 覆盖率）。同一条边界必须只有一个答案，不许界面临摹一份判定逻辑。
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

from . import catalog as catalog_mod
from . import drift as drift_mod
from . import selftest as sf
from . import verify as verify_mod

#: 闸的结论级别
LEVEL_PASS = "pass"
LEVEL_WARN = "warn"
LEVEL_BLOCK = "block"

#: 闸内部状态（与 CLI 展示文案分离）
STATE_OK = "ok"
STATE_DRIFT = "drift"
STATE_SKIP = "skip"
STATE_TIMEOUT = "timeout"
STATE_ERROR = "error"

#: 扫描预算（秒）：检查点式，超了就不出结论，不装硬中断
DEFAULT_DEADLINE_S = 5.0

#: 指纹裁决（E44）：对 size_mismatch 的条目，按内容摘要判断"到底谁错了"
VERDICT_LEDGER_STALE = "ledger_stale"
VERDICT_LOCAL_BAD = "local_bad"
VERDICT_INCONCLUSIVE = "inconclusive"
#: E45：核了但没核全（超预算/缺分片/无摘要），**不足以**支撑"账本过期"的结论
VERDICT_INSUFFICIENT = "insufficient"

#: E45/E48：抽样不足以定论时，条目总字节装得进"一次全量核对的读盘时间预算"就自动
#: 升一次全量核对。阈值不再写死 4 GB —— 那是按"SSD 假设"拍的数，换个判断口径：
#: 按**保守吞吐 × 可接受等待时长**换算成可核字节，机械盘/网络盘都算得进去。
#: E48 实测口径：22 GB 权重在 NVMe 上全量哈希约十几秒，先前的 4 GB 上限反而把
#: "能在几十秒内拿到确定结论"的条目挡在门外，逼用户去手敲 ``--checksum-all``。
ESCALATE_IO_MBPS = 120
ESCALATE_BUDGET_S = 60
#: 绝对上限（防呆）：超过它就不自动全量，避免在慢盘上把一次普通检查拖成几分钟
ESCALATE_MAX_BYTES = 16 * 1024 * 1024 * 1024


def escalate_limit(
    mbps: int = ESCALATE_IO_MBPS,
    seconds: int = ESCALATE_BUDGET_S,
    ceiling: int = ESCALATE_MAX_BYTES,
) -> int:
    """自动升级全量核对的字节上限 = min(绝对上限, 吞吐 × 秒数)。"""
    return max(0, min(int(ceiling), int(mbps) * 1024 * 1024 * int(seconds)))

#: 直接污染判档数字：本地实测体积与账本不符（涨了误判"能装"，缩了误判"装不下"）
GATE_BLOCK_STATUSES = frozenset({drift_mod.STATUS_SIZE_MISMATCH})

#: 数字存疑：多个目录都凑齐了声明文件，体积互相不一致，无法确定哪份属于本条目
GATE_WARN_STATUSES = frozenset({drift_mod.STATUS_AMBIGUOUS})


def _elapsed(started: float) -> float:
    return round(time.monotonic() - started, 3)


def _verdict_of(digest: Dict[str, Any]) -> str:
    """按指纹结论定裁决（E45 收紧版）。

    * 内容对不上 → ``local_bad``：本地这份不是账本登记的那一份，继续拦；
    * 全部可核文件都核过且一致 → ``ledger_stale``：本地没毛病，是体积快照过期；
    * 其余（抽样只核了一部分、缺分片、超预算、无摘要）→ ``insufficient``：
      证据不足**不能**当成"账本过期"放行，保持拦。
    """
    status = str(digest.get("status") or "")
    if status == verify_mod.STATUS_MISMATCH:
        return VERDICT_LOCAL_BAD
    if digest.get("complete") and status == verify_mod.STATUS_OK:
        return VERDICT_LEDGER_STALE
    if status in (
        verify_mod.STATUS_NO_CHECKSUM,
        verify_mod.STATUS_SKIPPED,
    ) or not digest.get("checked"):
        return VERDICT_INCONCLUSIVE
    return VERDICT_INSUFFICIENT


def _declared_bytes(spec: Any) -> int:
    """账本为该条目登记的总字节（升级阈值的判断依据）。"""
    try:
        sizes = getattr(spec, "sizes", {}) or {}
        if sizes:
            return int(sum(int(v or 0) for v in sizes.values()))
        return int(getattr(spec, "total_size_bytes", 0) or 0)
    except Exception:                                    # noqa: BLE001
        return 0


def _escalatable(spec: Any, digest: Dict[str, Any], limit: int) -> bool:
    """是否值得当场补一次全量核对：体积够小、且本地并非缺文件/无摘要。"""
    if limit <= 0:
        return False
    if str(digest.get("mode")) == verify_mod.MODE_ALL:
        return False
    if digest.get("missing") or digest.get("unverifiable"):
        return False
    total = _declared_bytes(spec)
    if total <= 0:
        return False
    return total <= int(limit)


def _base(**kw: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "level": LEVEL_PASS,
        "state": STATE_OK,
        "root": None,
        "entries": 0,
        #: 请求核对的条目（entries）里，真正在本地就位、参与了比对的条数
        "checked": 0,
        "blocked": [],
        "warned": [],
        "reports": [],
        #: E44：``{key: {"verdict", "status", "checked", "mismatched", ...}}``
        "digests": {},
        "stale": [],
        #: E45：有内容证据但核不全，无法判断"账本过期"还是"本地有问题"——保持拦
        "insufficient": [],
        "archs": False,
        "elapsed_s": 0.0,
        "reason": "",
    }
    out.update(kw)
    return out


def check(
    specs: Iterable[Any],
    root: Optional[str] = None,
    exts: Optional[Sequence[str]] = None,
    tol: float = 0.0,
    deadline_s: Optional[float] = None,
    with_archs: bool = True,
    checksum: Optional[str] = None,
    checksum_max_bytes: int = verify_mod.DEFAULT_MAX_BYTES,
    checksum_budget_s: float = verify_mod.DEFAULT_BUDGET_S,
    escalate_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    """核一遍本次要下载的条目，返回闸结论。

    ``level``：``block``（有错误级漂移，判档数字不可信）/ ``warn``（只有警告级）/
    ``pass``（一致，或压根没核成）。

    ``state``：``ok`` / ``drift`` / ``skip`` / ``timeout`` / ``error``，供展示与日志。

    ``checksum``（E44）：``None``/``"off"`` 不做内容校验；``"sample"``/``"all"`` 时，
    对**被判尺寸不符**的条目追加一次内容摘要核对，用于分辨"账本过期"还是"本地文件
    坏了"——两者都表现为尺寸不符，但处置方向完全相反。

    ``escalate_bytes``（E45/E48）：抽样核不全时，条目账本总字节不超过该值就自动补一次
    全量核对（拿到确定结论），超过则维持拦截、由用户决定是否 ``--checksum-all``。
    缺省取 :func:`escalate_limit`（按保守吞吐 × 可接受等待换算），不再写死 4 GB。
    """
    started = time.monotonic()
    if escalate_bytes is None:
        escalate_bytes = escalate_limit()
    deadline = DEFAULT_DEADLINE_S if deadline_s is None else float(deadline_s)
    specs = list(specs or [])
    resolved = root if root is not None else sf.default_models_root()

    if not specs:
        return _base(elapsed_s=_elapsed(started), reason="没有待核条目")
    if not resolved or not os.path.isdir(resolved):
        return _base(
            state=STATE_SKIP,
            root=resolved,
            entries=len(specs),
            elapsed_s=_elapsed(started),
            # 下载前落点目录多半还不存在（首次下载到新目录），这是常态：
            # 没有可比对的本地文件，就没有"账本与实测不符"可言。
            reason="落点目录尚不存在或不可读，跳过账本核对",
        )

    try:
        index = drift_mod.index_local(resolved, exts or sf.EXTS)
        if time.monotonic() - started > deadline:
            return _base(
                state=STATE_TIMEOUT,
                root=resolved,
                entries=len(specs),
                elapsed_s=_elapsed(started),
                reason="建本地索引超出 {:.0f}s 预算，未出结论".format(deadline),
            )

        archs: Optional[Dict[str, Dict[str, int]]] = None
        archs_used = False
        if with_archs:
            archs = drift_mod.index_archs(resolved)
            if time.monotonic() - started > deadline:
                # 超预算就退回"只看体积"：宁可少一层消歧，也不要卡住下载
                return _base(
                    state=STATE_TIMEOUT,
                    root=resolved,
                    entries=len(specs),
                    elapsed_s=_elapsed(started),
                    reason="建架构指纹超出 {:.0f}s 预算，未出结论".format(deadline),
                )
            archs_used = True

        reports = drift_mod.scan(
            specs, index, tol=tol, include_not_present=False, archs=archs
        )
    except Exception as exc:  # noqa: BLE001 —— 闸失败不等于下载失败
        return _base(
            state=STATE_ERROR,
            root=resolved,
            entries=len(specs),
            elapsed_s=_elapsed(started),
            reason="账本核对异常（已忽略）：{}".format(exc),
        )

    blocked = [r.key for r in reports if r.status in GATE_BLOCK_STATUSES]
    warned = [r.key for r in reports if r.status in GATE_WARN_STATUSES]

    digests: Dict[str, Dict[str, Any]] = {}
    stale: List[str] = []
    insufficient: List[str] = []
    digest_mode = (checksum or "off").strip().lower()
    if blocked and digest_mode not in ("off", "", "none"):
        by_key = {str(getattr(spec, "key", "")): spec for spec in specs}
        by_key_report = {r.key: r for r in reports}
        for key in list(blocked):
            spec = by_key.get(key)
            report = by_key_report.get(key)
            if spec is None or report is None:
                continue
            mode = verify_mod.MODE_ALL if digest_mode == "all" else verify_mod.MODE_SAMPLE
            digest = verify_mod.verify_spec(
                spec,
                resolved,
                matched_dir=report.matched_dir,
                mode=mode,
                max_bytes=checksum_max_bytes,
                budget_s=checksum_budget_s,
            )
            verdict = _verdict_of(digest)
            # E45：抽样核不全时不再"乐观放行"，但也不把用户卡死在小条目上——
            # 体积在升级阈值内的，当场补一次全量核对拿确定结论。
            if verdict == VERDICT_INSUFFICIENT and _escalatable(
                spec, digest, escalate_bytes
            ):
                full = verify_mod.verify_spec(
                    spec,
                    resolved,
                    matched_dir=report.matched_dir,
                    mode=verify_mod.MODE_ALL,
                    max_bytes=checksum_max_bytes,
                    # E48：全量核对不受读盘时间预算约束（verify 内部对 MODE_ALL 也
                    # 会忽略它），这里显式传 0 表明意图，别再出现"补了全量还是部分通过"
                    budget_s=0,
                )
                if full.get("status") != verify_mod.STATUS_SKIPPED or full.get("checked"):
                    digest = full
                    digest["escalated"] = True
                    verdict = _verdict_of(digest)
            digest["verdict"] = verdict
            # E47：把"这份文件在哪个子目录"一并留证，修复/界面都靠它定位到确切路径，
            # 不用再去 reports 里倒查（也避免调用方自己拼路径拼错）。
            digest["dir"] = report.matched_dir or ""
            digests[key] = digest
            if verdict == VERDICT_LEDGER_STALE:
                stale.append(key)
            elif verdict == VERDICT_INSUFFICIENT:
                insufficient.append(key)
        # 只有"全部可核文件都核过且一致"才算账本过期，才允许放行；
        # 抽样部分通过（E44 的做法）不再具备放行资格。
        blocked = [k for k in blocked if k not in stale]

    if blocked:
        level, state = LEVEL_BLOCK, STATE_DRIFT
    elif warned or stale:
        level, state = LEVEL_WARN, STATE_DRIFT
    else:
        level, state = LEVEL_PASS, STATE_OK

    return _base(
        level=level,
        state=state,
        root=resolved,
        entries=len(specs),
        checked=len(reports),
        blocked=blocked,
        warned=warned,
        reports=[r.to_dict() for r in reports],
        digests=digests,
        stale=stale,
        insufficient=insufficient,
        archs=archs_used,
        elapsed_s=_elapsed(started),
        reason="",
    )


def advice(result: Dict[str, Any]) -> str:
    """把闸结论翻成一句可执行的话（CLI 与后续界面共用同一句）。"""
    state = result.get("state")
    if state == STATE_DRIFT:
        if result.get("blocked"):
            digests = result.get("digests") or {}
            if any(d.get("verdict") == VERDICT_LOCAL_BAD for d in digests.values()):
                return (
                    "本地文件内容与账本登记的摘要不符；加 --repair 自动改名归档后重下"
                    "（坏文件会留成 *.bad-<时间戳>，可用 repair-undo --to <目录> 改回原名回退），"
                    "也可手动删掉该目录"
                )
            if any(d.get("verdict") == VERDICT_INSUFFICIENT for d in digests.values()):
                missing = any((d.get("missing") or []) for d in digests.values())
                if missing:
                    return "本地缺了声明里的分片，体积对不上；直接重下可补齐，或用 --no-gate 直连下载"
                return (
                    "只核了部分文件就撞到体积不符，证据不足以判断是谁错；"
                    "加 --checksum-all 全量核一次再决定"
                )
            return (
                "先确认本地文件是否下载中断或被替换；若账本快照过期，"
                "重跑 tools/e36_backfill.py --write"
            )
        if result.get("stale"):
            return (
                "本地内容与账本登记一致，只是体积快照过期；"
                "重跑 tools/e36_backfill.py --write 刷新后判档才准"
            )
        return "多个目录都凑齐了声明文件，清掉重复副本后再下载"
    if state == STATE_TIMEOUT:
        return "可加大 deadline_s，或加 --no-gate 跳过核对"
    if state == STATE_ERROR:
        return "核对未完成（不影响下载），详见日志"
    if state == STATE_SKIP:
        return "落点目录不存在或无权限，本次无可核对（不影响下载）"
    return ""


def coverage_of(result: Dict[str, Any]) -> Dict[str, Any]:
    """把闸的内部计数压成"界面能直接显示"的覆盖率（E46）。

    界面最容易误读的地方是：``checked == entries`` 不等于"全验过"。``checked``
    只说明这些条目**在本地就位并参与了体积比对**，内容摘要那一步可能压根没做
    （默认 ``checksum=off``）。所以这里把两件事分开报：

    * ``unverified``：参与了体积核对、但**没做内容指纹**的条目数；
    * ``fingerprinted`` / ``complete`` / ``partial``：做过内容核对的条目及其完成度。
    """
    digests = result.get("digests") or {}
    items: Dict[str, Dict[str, Any]] = {}
    for key, digest in digests.items():
        items[str(key)] = {
            "verdict": digest.get("verdict"),
            "checked": int(digest.get("checked") or 0),
            "total": digest.get("total"),
            "complete": bool(digest.get("complete")),
            "escalated": bool(digest.get("escalated")),
            "missing": len(digest.get("missing") or []),
        }
    checked = int(result.get("checked") or 0)
    return {
        "entries": int(result.get("entries") or 0),
        "checked": checked,
        "fingerprinted": len(items),
        "complete": sum(1 for v in items.values() if v["complete"]),
        "partial": sum(1 for v in items.values() if v["checked"] and not v["complete"]),
        # 体积一致即放行的那一批：结论成立，但没有内容证据
        "unverified": max(0, checked - len(items)),
        "items": items,
    }


def check_keys(
    keys: Iterable[Any],
    root: Optional[str] = None,
    catalog: Optional[Dict[str, Any]] = None,
    deadline_s: Optional[float] = None,
    checksum: Optional[str] = "off",
    **kwargs: Any
) -> Dict[str, Any]:
    """按条目 key 做一次下载前核对——界面与脚本的入口（E46）。

    CLI 直接拿 ``ModelSpec`` 调 :func:`check`，而界面/HTTP 手上只有**名字**。
    这里补上名字到条目的解析，并把两处容易踩的地方处理掉：

    * **未知 key 不抛异常**：界面打错一个名字不该拿到 500，未知项记进 ``unknown``
      如实回给界面，其余条目照常核；
    * **重复 key 先去重**：``pull a a`` 与 ``pull a`` 是同一件事，不该让条目数翻倍。

    口径与 :func:`check` 完全一致（争议只该有一个答案），额外附带 ``coverage``。
    """
    resolved = dict(catalog) if catalog is not None else catalog_mod.load_catalog()
    specs: List[Any] = []
    unknown: List[str] = []
    requested: List[str] = []
    for raw in keys or []:
        key = str(raw or "").strip()
        if not key or key in requested:
            continue
        requested.append(key)
        spec = resolved.get(key)
        if spec is None:
            unknown.append(key)
            continue
        specs.append(spec)

    result = check(
        specs, root=root, deadline_s=deadline_s, checksum=checksum, **kwargs
    )
    result["requested"] = list(requested)
    result["unknown"] = unknown
    result["coverage"] = coverage_of(result)
    return result


def summarize(result: Dict[str, Any], max_reports: int = 8) -> Dict[str, Any]:
    """把闸结论收成可上网的 JSON（E46）。

    ``reports`` / ``digests`` 是为排查准备的内部结构，条目一多就是几十 KB，
    直接吐给浏览器既慢又容易被误读。这里只保留界面需要的结论 + 覆盖率 +
    少量报告样本，且**永不携带密钥类字段**（闸本来也没有）。
    """
    reports = list(result.get("reports") or [])
    sample = reports[: max(0, int(max_reports))]
    out: Dict[str, Any] = {
        "level": result.get("level", LEVEL_PASS),
        "state": result.get("state", STATE_OK),
        "root": result.get("root"),
        "entries": int(result.get("entries") or 0),
        "checked": int(result.get("checked") or 0),
        "blocked": list(result.get("blocked") or []),
        "warned": list(result.get("warned") or []),
        "stale": list(result.get("stale") or []),
        "insufficient": list(result.get("insufficient") or []),
        "archs": bool(result.get("archs")),
        "elapsed_s": result.get("elapsed_s", 0.0),
        "reason": result.get("reason", ""),
        "advice": advice(result),
        "coverage": result.get("coverage") or coverage_of(result),
        "reports": sample,
        "truncated": max(0, len(reports) - len(sample)),
    }
    unknown = list(result.get("unknown") or [])
    if unknown:
        # 未命中的名字必须说出来：否则界面拿着"落点不存在"的建议走，永远不知道
        # 是自己把 key 打错了。已有建议时并列显示，不覆盖。
        out["unknown"] = unknown
        note = "未命中条目：{}（检查 key 拼写或账本条目名）".format("、".join(unknown))
        out["advice"] = "{}；{}".format(out["advice"], note) if out["advice"] else note
    return out
