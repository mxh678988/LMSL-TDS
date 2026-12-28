"""面板侧账本视图（E50）：把 E44~E49 的证据链变成界面能直接显示的三列表。

E49 之前，这套证据链只活在 CLI 里：闸判了什么、核到第几个文件、属于"账本过期"还是
"本地文件坏了"，全都只能从命令行输出里读。对普通用户等于不存在。本模块只做一件事——
把同一套结论**不加工地**搬成结构化 JSON，供 ``tds/ui`` 面板渲染。

三条底线（与 E46/E49 同口径）：

* **只读**：不归档、不下载、不改账本。界面不代按任何改文件的按钮（E47 的原则）；
* **不抛异常**：面板是旁路视图，注册表出问题不该让面板 500，一律降级为
  ``{"available": False, "reason": ...}``；
* **不美化结论**：``unverified``（体积一致但没做内容指纹）绝不显示成"已校验",
  这正是 E45 治过的病——把"判不了"说成"通过了"。
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Iterable, List, Optional

from . import breaker as breaker_mod
from . import audit as audit_mod
from . import catalog as catalog_mod
from . import dispose as dispose_mod
from . import drift as drift_mod
from . import gate as gate_mod
from . import jobs as jobs_mod
from . import provenance as provenance_mod
from . import remote as remote_mod
from . import selftest as selftest_mod
from . import verify as verify_mod

__all__ = [
    "entries",
    "verify_entry",
    "verify_entry_async",
    "verify_progress",
    "endpoints",
    "audit_view",
    "dispose_view",
    "provenance_view",
    "advice_of",
]

_MB = 1024.0 * 1024.0

#: E57：计算处置计划时反查来源的默认文件预算（转发 :data:`dispose.TRACE_LIMIT`，
#: 供 HTTP 层取默认值时用，避免把 200 这个数字在几处各写一遍）
DISPOSE_TRACE_LIMIT = dispose_mod.TRACE_LIMIT

#: E53：未登记落盘四类的中文名（与 :mod:`tds.registry.audit` 的 kind 一一对应）
_AUDIT_TEXT = {
    audit_mod.KIND_UNREGISTERED: "来源不明",
    audit_mod.KIND_STRANDED: "散落（疑似同一模型）",
    audit_mod.KIND_PARTIAL: "下载中间态",
    audit_mod.KIND_EMPTY: "0 字节残骸",
    audit_mod.KIND_ARCHIVED: "repair 归档备份",
}

#: 下载后核对给面板的三种模式（与 CLI 的 --checksum / --checksum-all 对齐）
_SAMPLE = verify_mod.MODE_SAMPLE
_ALL = verify_mod.MODE_ALL

_VERDICT_TEXT = {
    "ok": "内容一致",
    verify_mod.STATUS_NO_CHECKSUM: "账本无摘要",
    verify_mod.STATUS_OK: "内容一致",
    verify_mod.STATUS_MISMATCH: "内容不符",
    verify_mod.STATUS_PARTIAL: "只核了部分",
    verify_mod.STATUS_SKIPPED: "无法核对",
    "no_checksum": "账本无摘要",
}


def _mb(value: Any) -> float:
    try:
        return round(float(value or 0) / _MB, 1)
    except (TypeError, ValueError):
        return 0.0


def _row_level(status: str, verdict: Optional[str]) -> str:
    """单条目的红/黄/绿。内容不符一定红，与闸的口径一致（E43）。"""
    if verdict in (verify_mod.STATUS_MISMATCH, gate_mod.VERDICT_LOCAL_BAD):
        return gate_mod.LEVEL_BLOCK
    if status in gate_mod.GATE_BLOCK_STATUSES:
        return gate_mod.LEVEL_BLOCK
    if status in gate_mod.GATE_WARN_STATUSES:
        return gate_mod.LEVEL_WARN
    return gate_mod.LEVEL_PASS


def _content_verdict(digest: Dict[str, Any]) -> Optional[str]:
    """内容核对的裁决——与闸的 ``_verdict_of`` 刻意分开。

    闸要回答"能不能放行下载"，所以"内容全对但体积不符"在它那里等于
    ``ledger_stale``；面板要回答"这份文件是不是账本登记的那份"，同样的证据
    答案就是 ``ok``。混用会让界面把"文件是好的"显示成"账本过期"。
    """
    status = str(digest.get("status") or "")
    if status == verify_mod.STATUS_MISMATCH:
        return gate_mod.VERDICT_LOCAL_BAD
    if status == verify_mod.STATUS_OK and digest.get("complete"):
        return "ok"
    return None


def _select(
    keys: Optional[Iterable[str]],
    domain: Optional[str],
    catalog: Optional[Dict[str, Any]],
) -> tuple:
    """挑出要展示的条目。返回 (specs, unknown)。未知 key 不抛，如实回报。"""
    cat = dict(catalog) if catalog is not None else catalog_mod.load_catalog()
    unknown: List[str] = []
    if keys:
        picked: List[Any] = []
        seen = set()
        for raw in keys:
            key = str(raw or "").strip()
            if not key or key in seen:
                continue
            seen.add(key)
            spec = cat.get(key)
            if spec is None:
                unknown.append(key)
                continue
            picked.append(spec)
        return picked, unknown
    specs = [s for s in cat.values() if not domain or getattr(s, "domain", "") == domain]
    specs.sort(key=lambda s: (str(getattr(s, "domain", "")), str(getattr(s, "key", ""))))
    return specs, unknown


def entries(
    keys: Optional[Iterable[str]] = None,
    to: Optional[str] = None,
    domain: Optional[str] = None,
    checksum: str = "off",
    deadline_s: Optional[float] = None,
    catalog: Optional[Dict[str, Any]] = None,
    limit: int = 200,
) -> Dict[str, Any]:
    """条目清单 + 下载前核对结论（= ``pull --check`` 的同源视图）。

    ``checksum`` 默认 ``"off"``：面板打开时**不做**任何读盘哈希——界面上每按一次刷新就
    读几十 GB 是不可接受的。要看内容证据由用户显式点"核对内容"（:func:`verify_entry`）。
    """
    started = time.monotonic()
    try:
        specs, unknown = _select(keys, domain, catalog)
        if not specs:
            return {
                "available": True,
                "root": to,
                "level": gate_mod.LEVEL_PASS,
                "state": gate_mod.STATE_SKIP,
                "advice": "账本里没有匹配的条目",
                "rows": [],
                "unknown": unknown,
                "coverage": gate_mod.coverage_of({}),
                "elapsed_s": round(time.monotonic() - started, 3),
            }

        res = gate_mod.check(
            specs,
            root=to,
            checksum=checksum,
            deadline_s=deadline_s,
            escalate_bytes=0,          # 面板不做自动补全量：刷新不该悄悄读盘几十秒
        )
        summary = gate_mod.summarize(res, max_reports=len(specs))
        reports = {str(r.get("key")): r for r in (res.get("reports") or [])}
        cov_items = (summary.get("coverage") or {}).get("items") or {}
        digests = res.get("digests") or {}

        # 闸整体跳过（落点目录不存在、建索引超时、注册表异常）时，逐条列"未核"行
        # 只会让人误以为核过了；直接空表 + 闸给的原因更诚实。
        skipped_all = str(summary.get("state") or "") in (
            gate_mod.STATE_SKIP, gate_mod.STATE_TIMEOUT, gate_mod.STATE_ERROR,
        )
        rows: List[Dict[str, Any]] = [] if skipped_all else []
        for spec in ([] if skipped_all else specs):
            key = str(getattr(spec, "key", ""))
            report = reports.get(key) or {}
            item = cov_items.get(key) or {}
            digest = digests.get(key) or {}
            # 闸用 include_not_present=False，没下到本地的条目**不会**有报告。
            # 这种缺报告只能解释成"本地没有"，不能填空串让界面显示一片空白，
            # 也不能冒充 no_snapshot（那是"账本缺体积"，两码事）。
            status = str(report.get("status") or drift_mod.STATUS_NOT_PRESENT)
            verdict = item.get("verdict") or digest.get("verdict")
            rows.append({
                "key": key,
                "domain": getattr(spec, "domain", ""),
                "repo": getattr(spec, "repo", ""),
                "files": len(getattr(spec, "files", ()) or ()),
                "declared_mb": _mb(getattr(spec, "total_size_bytes", 0)),
                "size_complete": bool(getattr(spec, "size_complete", False)),
                "status": status,
                "level": _row_level(status, verdict),
                "matched_dir": report.get("matched_dir") or "",
                "expected_mb": _mb(report.get("expected_bytes")),
                "actual_mb": _mb(report.get("actual_bytes")),
                "missing": len(report.get("missing") or []),
                "verdict": verdict,
                "verdict_text": _VERDICT_TEXT.get(verdict or "", "") or "",
                "checked": int(item.get("checked") or 0),
                "total": item.get("total"),
                "complete": bool(item.get("complete")),
                "escalated": bool(item.get("escalated")),
                # unverified=True 的含义必须显式：**体积对上了，但没验过内容**
                "unverified": verdict is None,
                "detail": report.get("detail") or "",
            })
            if len(rows) >= max(1, int(limit)):
                break

        out = {
            "available": True,
            "root": summary.get("root") or to,
            "level": summary.get("level"),
            "state": summary.get("state"),
            "advice": summary.get("advice") or "",
            "entries": summary.get("entries"),
            "checked": summary.get("checked"),
            "blocked": summary.get("blocked") or [],
            "warned": summary.get("warned") or [],
            "stale": summary.get("stale") or [],
            "insufficient": summary.get("insufficient") or [],
            "coverage": summary.get("coverage") or {},
            "rows": rows,
            "unknown": unknown,
            "truncated": max(0, len(specs) - len(rows)),
            "elapsed_s": round(time.monotonic() - started, 3),
        }
        if unknown:
            note = "未命中条目：{}（检查 key 拼写）".format("、".join(unknown))
            out["advice"] = "{}；{}".format(out["advice"], note) if out["advice"] else note
        return out
    except Exception as exc:  # noqa: BLE001 —— 面板不该因为注册表异常而 500
        return _degraded(to, started, exc)


def verify_entry(
    key: str,
    to: Optional[str] = None,
    mode: str = "sample",
    catalog: Optional[Dict[str, Any]] = None,
    max_bytes: Optional[int] = None,
    budget_s: Optional[float] = None,
    progress: Optional[Any] = None,
) -> Dict[str, Any]:
    """对**已落盘**的条目做一次内容核对（E49 的界面入口）。

    面板没有下载器，所以这里核的是"本地存量"，与 CLI ``pull --check --checksum``
    走同一个 :func:`verify_spec`；区别只是把结论翻译成界面能读的字段，并把
    "部分通过"和"账本没摘要"如实分开——它们都**不是**"通过"。
    """
    started = time.monotonic()
    name = str(key or "").strip()
    if not name:
        return {"available": False, "reason": "缺少条目名", "key": name}
    try:
        cat = dict(catalog) if catalog is not None else catalog_mod.load_catalog()
        spec = cat.get(name)
        if spec is None:
            return {
                "available": False,
                "key": name,
                "reason": "账本里没有条目：{}".format(name),
            }
        root = to
        if root is None:
            try:
                root = selftest_mod.default_models_root()
            except Exception:  # noqa: BLE001 —— 宿主未就绪时按"无根目录"处理
                root = None

        matched_dir = ""
        if root and os.path.isdir(root):
            try:
                index = drift_mod.index_local(root)
                report = drift_mod.scan(
                    [spec], index, include_not_present=False
                )[0]
                matched_dir = report.matched_dir
            except Exception:  # noqa: BLE001 —— 定位失败就交给 verify_spec 自己找
                matched_dir = ""

        use_mode = _ALL if str(mode) == "all" else _SAMPLE
        res = verify_mod.verify_spec(
            spec,
            root,
            matched_dir=matched_dir,
            mode=use_mode,
            max_bytes=verify_mod.DEFAULT_MAX_BYTES if max_bytes is None else int(max_bytes),
            budget_s=verify_mod.DEFAULT_BUDGET_S if budget_s is None else float(budget_s),
            progress=progress,
        )
        verdict = _content_verdict(res)
        status = res.get("status")
        if status == verify_mod.STATUS_OK:
            advice = "内容与账本摘要一致"
        elif status == verify_mod.STATUS_MISMATCH:
            advice = ("落盘的不是账本登记的那一份；在 CLI 用 "
                      "pull <条目> --repair 归档坏文件并重下")
        elif res.get("missing"):
            advice = "本地缺了声明里的文件；直接重下可补齐"
        elif status == verify_mod.STATUS_NO_CHECKSUM:
            advice = ("账本没登记该文件摘要，无法做内容核对（不等于通过）；"
                      "重新登记账本后才能核")
        elif status == verify_mod.STATUS_SKIPPED:
            advice = "无法核对：本地没有可读文件"
        else:
            advice = "只核了部分文件，证据不足；换全量核对再判断"
        return {
            "available": True,
            "key": name,
            "root": root,
            "mode": use_mode,
            "status": status,
            "verdict": verdict,
            "verdict_text": _VERDICT_TEXT.get(status or "", status or ""),
            "level": _row_level(drift_mod.STATUS_OK, status),
            "checked": int(res.get("checked") or 0),
            "total": res.get("total"),
            "complete": bool(res.get("complete")),
            "passed": list(res.get("passed") or []),
            "mismatched": list(res.get("mismatched") or []),
            "missing": list(res.get("missing") or []),
            "unverifiable": list(res.get("unverifiable") or []),
            "bytes_mb": _mb(res.get("bytes")),
            "elapsed_s": round(time.monotonic() - started, 3),
            "advice": advice,
        }
    except Exception as exc:  # noqa: BLE001
        return _degraded(to, started, exc)


def verify_entry_async(
    key: str,
    to: Optional[str] = None,
    mode: str = "sample",
) -> Dict[str, Any]:
    """起一次后台核对并立刻返回作业快照（E52）。

    面板做全量核对时要读几 GB，一次 HTTP 干等几分钟既看不出进展，也容易被中间设备
    掐断。这里把 :func:`verify_entry` 包成后台作业，界面按 ``job_id`` 轮询进度。
    """
    name = str(key or "").strip()

    def runner(progress: Any) -> Dict[str, Any]:
        return verify_entry(name, to=to, mode=mode, progress=progress)

    return jobs_mod.start(name, runner=runner, mode=mode)


def verify_progress(job_id: str) -> Dict[str, Any]:
    """取核对作业快照；作业不存在（重启 / 过期）时如实说明，别装作在跑。"""
    snap = jobs_mod.snapshot(job_id)
    if snap is None:
        return {
            "job_id": str(job_id or ""),
            "available": False,
            "state": "unknown",
            "error": "作业不存在或已过期（面板重启后需重新发起核对）",
        }
    snap["available"] = True
    return snap


def advice_of(payload: Dict[str, Any]) -> str:
    """一行人能读的建议；面板与后续 HTTP 接口共用，免得两处措辞不一致。"""
    if not payload:
        return ""
    if not payload.get("available", True):
        return str(payload.get("reason") or "注册表不可用")
    return str(payload.get("advice") or "")


def endpoints(
    now: Optional[float] = None,
    state_path: Optional[str] = None,
) -> Dict[str, Any]:
    """端点健康与候选链（E51 的界面入口，只读）。

    CLI 那边熔断只体现在 ``endpoint --health`` 与下载时的几行提示里；面板要让用户
    在**下一次下载之前**就看到"哪个源刚坑过我、现在会先试谁"。与 ``entries`` 一样
    只读：不落账、不清账、不探测网络——`--reset` 这类改状态的动作用户必须自己按。
    """
    started = time.monotonic()
    try:
        clock = time.time() if now is None else float(now)
        snap = breaker_mod.snapshot(now=clock, path=state_path)
        chain = breaker_mod.order(
            remote_mod.resolve_endpoints(), now=clock, path=state_path
        )
        degraded = False
        live = list(chain["live"])
        blocked = list(chain["blocked"])
        if not live:
            # 与下载侧同一条兜底：全熔断也不许让"下一源"变成空
            live, blocked, degraded = blocked, [], True
        rows = []
        for row in snap["endpoints"]:
            left = 0.0
            opened_at = row.get("opened_at")
            if opened_at and row.get("open"):
                try:
                    left = max(
                        0.0, float(opened_at) + snap["cooldown_s"] - clock
                    )
                except (TypeError, ValueError):
                    left = 0.0
            last = row.get("last") or {}
            rows.append(
                {
                    "endpoint": row["endpoint"],
                    "open": bool(row.get("open")),
                    "text": row.get("text") or "",
                    "consecutive_failures": int(row.get("consecutive_failures") or 0),
                    "total_failures": int(row.get("total_failures") or 0),
                    "total_success": int(row.get("total_success") or 0),
                    "cooldown_left_s": round(left, 1),
                    "last_kind": last.get("kind") or "",
                    "last_kind_text": breaker_mod.KIND_TEXT.get(
                        last.get("kind") or "", ""
                    ),
                    "last_reason": str(last.get("reason") or "")[:200],
                    "level": gate_mod.LEVEL_WARN if row.get("open") else gate_mod.LEVEL_PASS,
                }
            )
        if degraded:
            advice = "所有候选端点都在熔断期；本次下载仍会先试 {}，成功即恢复".format(
                live[0] if live else "（无候选）"
            )
        elif blocked:
            advice = "熔断中的端点已排到候选链末尾，成功一次即恢复"
        else:
            advice = "端点全部正常"
        return {
            "available": True,
            "live": live,
            "blocked": blocked,
            "degraded": degraded,
            "threshold": snap["threshold"],
            "cooldown_s": snap["cooldown_s"],
            "state_path": snap["path"],
            "sources": list(remote_mod.resolve_endpoints()),
            "rows": rows,
            "advice": advice,
            "mode": "readonly",
            "elapsed_s": round(time.monotonic() - started, 3),
        }
    except Exception as exc:  # noqa: BLE001 —— 面板旁路，不因熔断账本坏了而 500
        return _degraded(None, started, exc)


def audit_view(
    to: Optional[str] = None,
    limit: int = 200,
    catalog: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """未登记落盘清单（E53 的界面入口，只读）。

    ``entries`` 只看得见"账本有的条目"，宿主下载按钮 / 手动拷贝进来的权重在那边
    永远是一片空白；这个入口把它补上：盘上哪些权重没有任何条目认领、哪些是下载
    中间态、哪些是 0 字节残骸。

    这里**不重写判定逻辑**，只是把 :func:`audit_mod.audit` 的结论按面板口径搬出来
    （一行一句人话 + ``kind_text``），否则界面与 CLI 迟早给出两个答案。``level``
    只有 ``pass``/``warn``：审计**不拦任何下载**，别让它变成新的闸。
    """
    started = time.monotonic()
    try:
        raw = audit_mod.audit(to=to, catalog=catalog, limit=limit)
        rows: List[Dict[str, Any]] = []
        for row in raw.get("orphans") or []:
            rows.append({
                "kind": row.get("kind"),
                "kind_text": _AUDIT_TEXT.get(row.get("kind") or "", ""),
                "dir": row.get("dir") or "",
                "files": list(row.get("files") or ()),
                "file_count": int(row.get("file_count") or 0),
                "mb": row.get("mb"),
                "advice": row.get("advice") or "",
                # 有疑似归属就点名：用户可以直接判断"这是某条目的半截"
                "hint_key": row.get("hint_key") or "",
            })
        summary = audit_mod.summarize(raw)
        return {
            "available": bool(raw.get("available")),
            "root": raw.get("root"),
            "level": raw.get("level") or gate_mod.LEVEL_PASS,
            "advice": summary.get("advice") or raw.get("advice") or "",
            "counts": raw.get("counts") or {},
            "bytes": raw.get("bytes") or {},
            "scanned_files": raw.get("scanned_files") or 0,
            "scanned_mb": raw.get("scanned_mb") or 0.0,
            "claimed_files": raw.get("claimed_files") or 0,
            "quarantined_files": raw.get("quarantined_files") or 0,
            "quarantined_mb": raw.get("quarantined_mb") or 0.0,
            "rows": rows,
            "truncated": bool(raw.get("truncated")),
            "warnings": list(raw.get("warnings") or ()),
            "reason": raw.get("reason") or "",
            # 与其它面板视图同口径：界面永不代按改文件/删文件的按钮
            "mode": "readonly",
            "elapsed_s": round(time.monotonic() - started, 3),
        }
    except Exception as exc:  # noqa: BLE001 —— 面板旁路，不许因审计坏了而 500
        return _degraded(to, started, exc)


def dispose_view(
    to: Optional[str] = None,
    kinds: Optional[Iterable[str]] = None,
    limit: int = 1000,
    dirs: Optional[Iterable[str]] = None,
    min_mb: float = 0.0,
    catalog: Optional[Dict[str, Any]] = None,
    skip_traced: bool = False,
    trace_limit: Optional[int] = None,
    protect_last_copy: bool = True,
    allow: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """未登记落盘的**处置计划**（E54 的界面入口，仍然只读）。

    界面只负责"把批量处置变成可审阅的方案 + 一条可复制的命令"，**绝不代按执行**：
    移动用户资产这一步必须发生在 CLI（``--apply --yes --plan-id``），与 E50 以来
    "界面永不代按改文件/删文件的按钮"同一条边界。这里连 ``apply`` 都不导入。

    ``skip_traced``（E57）打开后，计划里会多出 ``traced`` 一段：那些能自证来源、
    因此被摘出批次只作"待确认"的文件。界面照旧只展示，不提供一键处置入口。
    """
    started = time.monotonic()
    try:
        planned = dispose_mod.plan(
            to=to, kinds=kinds, limit=limit, dirs=dirs, min_mb=min_mb, catalog=catalog,
            skip_traced=skip_traced, trace_limit=trace_limit,
            protect_last_copy=protect_last_copy,
            allow=allow,
        )
        rows: List[Dict[str, Any]] = []
        for row in planned.get("groups") or []:
            rows.append({
                "kind": row.get("kind"),
                "kind_text": row.get("kind_text") or "",
                "dir": row.get("dir") or "",
                "files": [item.get("name") for item in row.get("files") or ()],
                "file_count": int(row.get("file_count") or 0),
                "mb": row.get("mb"),
                "bytes": row.get("bytes"),
                "advice": row.get("advice") or "",
                "hint_key": row.get("hint_key") or "",
                # E68：这一行是"点名放行的唯一副本"还是普通孤儿，界面要能分别上色
                "last_copy": bool(row.get("last_copy")),
                "last_copy_allowed": bool(row.get("last_copy_allowed")),
            })
        totals = planned.get("totals") or {}
        cmd_kinds = " ".join("--kind {}".format(k) for k in (planned.get("kinds") or ()))
        # 计划里带了目录过滤时，命令必须一并带上，否则复制出去执行的是另一个范围
        cmd_dirs = " ".join(
            '--dir "{}"'.format(d) for d in (planned.get("dirs") or ()) if d
        )
        # 同理：反查开关与体积门槛也进 plan_id，缺一个就会"内容没变却拒绝执行"
        cmd_min_mb = (
            " --min-mb {:g}".format(float(planned.get("min_mb") or 0.0))
            if float(planned.get("min_mb") or 0.0) > 0
            else ""
        )
        cmd_trace = (
            " --skip-traced --trace-limit {}".format(int(planned.get("trace_limit") or 0))
            if planned.get("skip_traced")
            else ""
        )
        traced = planned.get("traced") or {}
        last_copy = planned.get("last_copy") or {}
        cmd_last_copy = (
            "" if planned.get("protect_last_copy", True) else " --include-last-copy"
        )
        # E68：点名清单同样决定 plan_id。少写一条，复制出去的命令跑出来是"另一个批次"，
        # 会在 --plan-id 那一步被拒，而报错说"盘上内容已变"——与真实原因差了十万八千里
        cmd_allow = "".join(
            ' --allow "{}"'.format(p)
            for p in ((planned.get("allow") or {}).get("paths") or ())
        )
        payload = {
            "available": bool(planned.get("available")),
            "root": planned.get("root"),
            "batch": planned.get("batch") or "",
            "quarantine_dir": planned.get("quarantine_dir"),
            "kinds": list(planned.get("kinds") or ()),
            "rejected_kinds": list(planned.get("rejected_kinds") or ()),
            "rows": rows,
            "totals": totals,
            "quarantined_files": planned.get("quarantined_files") or 0,
            "quarantined_mb": planned.get("quarantined_mb") or 0.0,
            "limits": planned.get("limits") or {},
            "exceeded": list(planned.get("exceeded") or ()),
            # 超上限时给出的拆批建议：界面只展示，执行仍由用户在终端逐批进行
            "waves": list(planned.get("waves") or ()),
            "wave_total": int(planned.get("wave_total") or 0),
            "wave_hint": planned.get("wave_hint") or "",
            "refused": bool(planned.get("refused")),
            "reason": planned.get("reason") or "",
            "note": planned.get("note") or "",
            "plan_id": planned.get("plan_id") or "",
            "warnings": list(planned.get("warnings") or ()),
            # E57：被来源反查摘出批次的文件（能自证身份 / 没查清），只作待确认展示
            "skip_traced": bool(planned.get("skip_traced")),
            "trace_limit": int(planned.get("trace_limit") or 0),
            "traced": {
                "count": int(traced.get("count") or 0),
                "mb": traced.get("mb") or 0.0,
                "by_verdict": dict(traced.get("by_verdict") or {}),
                "budget": int(traced.get("budget") or 0),
                "checked": int(traced.get("checked") or 0),
                "text": traced.get("text") or "",
                "rows": [
                    {
                        "rel": r.get("rel") or "",
                        "name": r.get("name") or "",
                        "mb": r.get("mb") or 0.0,
                        "verdict": r.get("verdict") or "",
                        "verdict_text": r.get("verdict_text") or "",
                        "level": r.get("level") or "warn",
                        "unchecked": bool(r.get("unchecked")),
                        "why": r.get("why") or "",
                        "labels": list(r.get("labels") or ()),
                    }
                    for r in (traced.get("rows") or ())
                ],
            },
            # E66/E67：被"唯一副本"判据拦下、因此不在批次里的文件。默认口径下这类
            # 文件会被拦在门外，界面若不列出来，用户看到的是一张"空计划"——既不知
            # 道为什么空，也没有放开的入口。这里只展示与给命令，绝不代按。
            "protect_last_copy": bool(planned.get("protect_last_copy", True)),
            "last_copy": {
                "count": int(last_copy.get("count") or 0),
                "mb": last_copy.get("mb") or 0.0,
                "held": int(last_copy.get("held") or 0),
                # E68：点名放行、已进批次的份数；与 held 严格互斥，界面别把两者相加
                "released": int(last_copy.get("released") or 0),
                "released_mb": last_copy.get("released_mb") or 0.0,
                "hf_count": int(last_copy.get("hf_count") or 0),
                "loose_count": int(last_copy.get("loose_count") or 0),
                "text": last_copy.get("text") or "",
                # 界面只画前 20 行，但不能让"106 份被拦"配着 20 条明细就这样交出去：
                # 得把总数和被略掉的条数一起给出，用户才知道还有多少没看见
                "rows_shown": min(20, len(last_copy.get("rows") or ())),
                "rows_omitted": max(0, len(last_copy.get("rows") or ()) - 20),
                "rows": [
                    {
                        "rel": r.get("rel") or "",
                        "name": r.get("name") or "",
                        "mb": r.get("mb") or 0.0,
                        "layout": r.get("layout") or "",
                        "unique": bool(r.get("unique", True)),
                        "why": r.get("why") or "",
                        "ref_names": list(r.get("ref_names") or ()),
                        "held": bool(r.get("held")),
                        "allowed": bool(r.get("allowed")),
                    }
                    for r in (last_copy.get("rows") or ())[:20]
                ],
            },
            # 供界面展示的"复制即用"命令：执行动作只在终端发生
            "apply_command": (
                "python -m tds.registry.cli dispose --to \"{}\" {}{}{}{}{}{} --apply --yes --plan-id {}"
                .format(
                    planned.get("root") or "",
                    cmd_kinds,
                    (" " + cmd_dirs) if cmd_dirs else "",
                    cmd_min_mb,
                    cmd_trace,
                    cmd_last_copy,
                    cmd_allow,
                    planned.get("plan_id") or "",
                )
                if planned.get("kinds")
                and not planned.get("refused")
                # 只有"全被唯一副本拦下"才收口；被 traced 清空的计划仍旧给命令
                and (rows or not int((planned.get("last_copy") or {}).get("held") or 0))
                else ""
            ),

            "restore_command": "python -m tds.registry.cli dispose --restore --to \"{}\"".format(
                planned.get("root") or ""
            ),
            "batches": dispose_mod.list_batches(to=planned.get("root")),
            "mode": "readonly",
            "elapsed_s": round(time.monotonic() - started, 3),
        }
        return payload
    except Exception as exc:  # noqa: BLE001 —— 面板旁路，不许因处置计划坏了而 500
        out = _degraded(to, started, exc)
        out["mode"] = "readonly"
        out["refused"] = True
        return out


def provenance_view(
    to: Optional[str] = None,
    rels: Optional[Iterable[str]] = None,
    limit: int = 20,
    log_path: Optional[str] = None,
) -> Dict[str, Any]:
    """未登记落盘的**来源反查**（E56 的界面入口，仍然只读）。

    界面与 CLI 共用 ``provenance`` 的结论，面板这一层只做两件事：把 ``rel`` 列表
    规整成可循环的形状、把异常降级成 ``available=False``。**不重判结论**、不加工
    证据强弱——E45 的教训是"面板自己加戏"必然与 CLI 打架。
    """
    started = time.monotonic()
    try:
        items = [str(r) for r in (rels or ()) if str(r).strip()][: max(1, int(limit))]
        report = provenance_mod.trace_many(
            to=to, rels=items, log_path=log_path, limit=limit
        )
        rows: List[Dict[str, Any]] = []
        for item in report.get("items") or ():
            rows.append({
                "rel": item.get("rel") or "",
                "name": item.get("name") or "",
                "available": bool(item.get("available")),
                "size": int(item.get("size") or 0),
                "mb": item.get("mb"),
                "mtime": item.get("mtime") or "",
                "level": item.get("level") or gate_mod.LEVEL_PASS,
                "verdict": item.get("verdict") or "",
                "verdict_text": item.get("verdict_text") or "",
                "labels": list(item.get("labels") or ()),
                "advice": item.get("advice") or "",
                "reason": item.get("reason") or "",
                # 证据原文供"展开看细节"，但不含绝对路径，避免把目录结构递到前端
                "evidence": item.get("evidence") or {},
                "warnings": list(item.get("warnings") or ()),
            })
        return {
            "available": bool(report.get("available")),
            "root": report.get("root") or to or "",
            "rows": rows,
            "counts": report.get("counts") or {},
            "truncated": bool(report.get("truncated")),
            "mode": "readonly",
            "elapsed_s": round(time.monotonic() - started, 3),
        }
    except Exception as exc:  # noqa: BLE001 —— 面板旁路，不许因反查坏了而 500
        out = _degraded(to, started, exc)
        out["mode"] = "readonly"
        out["counts"] = {}
        return out


def _degraded(root: Optional[str], started: float, exc: Exception) -> Dict[str, Any]:
    return {
        "available": False,
        "root": root,
        "level": gate_mod.LEVEL_PASS,
        "state": gate_mod.STATE_ERROR,
        "rows": [],
        "advice": "注册表核对不可用（不影响下载）：{}".format(exc),
        "reason": str(exc),
        "elapsed_s": round(time.monotonic() - started, 3),
    }
