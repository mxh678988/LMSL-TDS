"""tds.registry 命令行工具。

用法（在含 tds 包的路径下执行）
------------------------------
    python -m tds.registry.cli hw                        # 整机画像
    python -m tds.registry.cli endpoint                  # 镜像端点连通性
    python -m tds.registry.cli list [domain]             # 目录清单
    python -m tds.registry.cli plan <key> [--probe] [--ctx N] [--json]
    python -m tds.registry.cli rank [domain] [--probe] [--ctx N]
    python -m tds.registry.cli pull <key> --to <dir> [--probe] [--force]
                                     [--check] [--allow-oom] [--allow-disk]
                                     # 下载前先算体积/磁盘/显存，装不下即中止
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional

from . import audit as _audit
from . import breaker as _breaker
from . import catalog as _catalog
from . import dispose as _dispose
from . import estimate as _estimate
from . import gate as _gate
from . import intake as _intake
from . import planner as _planner
from . import provenance as _provenance
from . import repair as _repair
from . import verify as _verify
from .downloader import download_spec, download_spec_failover
from .hardware import probe_hardware
from .remote import probe_endpoint, resolve_endpoint, resolve_endpoints

_MARK = {"ok": "[OK]  ", "tight": "[TIGHT]", "oom": "[OOM]", "unknown": "[?]  "}


def _endpoint_chain(extra: Optional[List[str]] = None, failover: bool = True) -> Dict[str, Any]:
    """构造本轮候选端点链：``{"live": [...], "blocked": [...], "disabled": bool}``。

    全熔断时把 blocked 拿来当 live 用——宁可再试一个刚坑过的源，也不能让下载无从下手。
    """
    if not failover:
        ep = resolve_endpoint()
        return {"live": [ep], "blocked": [], "disabled": True, "degraded": False}
    chain = _breaker.order(resolve_endpoints(extra=extra))
    chain["disabled"] = False
    chain["degraded"] = False
    if not chain["live"]:
        chain["live"] = list(chain["blocked"])
        chain["blocked"] = []
        chain["degraded"] = True
    return chain


def _print_chain(chain: Dict[str, Any]) -> None:
    """把候选链和每个源的熔断状态打出来：换源是**可解释的动作**，不是黑箱。"""
    if chain.get("disabled"):
        print("  端点     : {}（--no-failover，单源不换）".format(chain["live"][0]))
        return
    print("  端点链   : {}".format(" → ".join(chain["live"])))
    if chain.get("blocked"):
        print("  已熔断   : {}".format("、".join(chain["blocked"])))
    if chain.get("degraded"):
        print("  端点提示 : 所有候选都在熔断期，本次仍按首个源试一次")


def _demote(chain: Dict[str, Any], endpoint: str, kind: str, why: str) -> Dict[str, Any]:
    """记一次失败并把该端点在本轮内排到后面（持久化由 breaker 负责）。"""
    row = _breaker.record_failure(endpoint, kind, why)
    name = str(endpoint or "").strip().rstrip("/")
    if name and name in chain.get("live", []):
        chain["live"].remove(name)
    if name and name not in chain.get("blocked", []):
        chain.setdefault("blocked", []).append(name)
    return row


def _promote(chain: Dict[str, Any], endpoint: str) -> Dict[str, Any]:
    """记一次成功：清掉该端点的连败计数。"""
    return _breaker.record_success(endpoint)


def _failover_download(
    spec: Any,
    dest: str,
    chain: Dict[str, Any],
    progress: Any = None,
    force: bool = False,
) -> Dict[str, Any]:
    """按候选链下载一条条目，并把每次换源的**理由**打出来。"""
    res = download_spec_failover(
        spec,
        dest,
        endpoints=list(chain.get("live") or []),
        progress=progress,
        force=force,
        # 显式传本模块的 download_spec：保持单一注入点，测试可只替换它
        fetcher=download_spec,
        on_failure=lambda ep, kind, why: _demote(chain, ep, kind, why),
        on_success=lambda ep: _promote(chain, ep),
    )
    for row in res.get("attempts") or []:
        print("  换源     : {} 失败（{}），{}".format(
            row["endpoint"],
            _breaker.KIND_TEXT.get(row.get("kind", ""), row.get("kind") or "未知"),
            row.get("error", "")[:160],
        ))
    if res.get("ok"):
        print("  实际源   : {}".format(res["endpoint"]))
    return res



def _print_hw() -> int:
    profile = probe_hardware(refresh=True)
    print("OS        : {}".format(profile.os_name))
    print("Python    : {}".format(profile.python_version))
    print("CPU cores : {}".format(profile.cpu_count))
    print("RAM       : {} MB".format(profile.ram_mb or "?"))
    print("Device    : {}".format(profile.summary()))
    print("Source    : {}".format(profile.source))
    print("Budget    : {:.0f} MB（min(配置预算, 实测空闲)，预留已含在配置值内）".format(_planner.budget_mb(hw=profile)))
    return 0


def _print_endpoint(health: bool = False, reset: Optional[str] = None) -> int:
    if reset is not None:
        target = None if reset in ("*", "") else reset
        out = _breaker.reset(target)
        names = "、".join(out["cleared"]) if out["cleared"] else "（原本就没有记录）"
        print("熔断账本 : {}".format(out["path"]))
        print("已清账   : {}".format(names))
        if not out["persisted"]:
            print("注意     : 状态文件写不进去，清账只对本次进程有效")
        return 0

    print("Default endpoint : {}".format(resolve_endpoint()))
    print("Env override     : TDS_HF_ENDPOINT / TDS_HF_ENDPOINTS（逗号分隔候选链）")
    if health:
        chain = _breaker.order(resolve_endpoints())
        print("候选链           : {}".format(" → ".join(chain["live"] + chain["blocked"])))
        snap = _breaker.snapshot()
        print("熔断账本         : {}".format(snap["path"]))
        print(
            "阈值             : 连续 {} 次失败即摘除，冷却 {:.0f} 分钟后自动半开".format(
                snap["threshold"], snap["cooldown_s"]
            )
        )
        if not snap["endpoints"]:
            print("端点状态         : （无记录，全部正常）")
        else:
            print("{:<40} {:<12} {:<8} {}".format("ENDPOINT", "连败", "累计失败", "状态"))
            for row in snap["endpoints"]:
                print("{:<40} {:<12} {:<8} {}".format(
                    row["endpoint"],
                    row["consecutive_failures"],
                    row["total_failures"],
                    row["text"],
                ))
        return 0
    print("Probe            : {}".format(json.dumps(probe_endpoint(), ensure_ascii=False)))
    print("提示             : 加 --health 看熔断账本，--reset [端点] 清账")
    return 0



def _print_list(domain: Optional[str]) -> int:
    rows = _catalog.list_entries(domain=domain)
    if not rows:
        print("（无条目）")
        return 1
    print("{:<34} {:<14} {:<10} {}".format("KEY", "DOMAIN", "VERIFIED", "REPO"))
    for spec in rows:
        print(
            "{:<34} {:<14} {:<10} {}".format(
                spec.key, spec.domain, "yes" if spec.verified else "no", spec.repo
            )
        )
    return 0


def _print_sizes(
    keys: Optional[List[str]],
    endpoint: Optional[str],
    dry_run: bool,
    as_json: bool,
    probe: bool,
) -> int:
    """E60：账本字节数补齐（只读远端清单，不碰本地文件）。"""
    if not probe:
        # 不联网时只报"谁缺体积"，不臆测任何数字。
        catalog = _catalog.load_catalog()
        rows = [
            (k, s) for k, s in sorted(catalog.items()) if not s.size_complete
        ]
        if keys:
            wanted = [str(k).strip() for k in keys if str(k).strip()]
            rows = [(k, s) for k, s in rows if k in wanted]
        if as_json:
            print(json.dumps(
                {
                    "mode": "inspect",
                    "missing": [
                        {"key": k, "repo": s.repo, "files": len(s.files)} for k, s in rows
                    ],
                },
                ensure_ascii=False, indent=2,
            ))
            return 0
        if not rows:
            print("账本体积已完整，无需补齐。")
            return 0
        print("缺字节数的条目（共 {} 条）：".format(len(rows)))
        for key, spec in rows:
            print("  {:<34} {}".format(key, spec.repo))
        print("\n补齐（走远端清单，--dry-run 可先比对不写盘）：")
        print("  python -m tds.registry.cli sizes --probe{}".format(" --dry-run" if dry_run else ""))
        return 0

    report = _catalog.backfill_sizes(keys=keys, endpoint=endpoint, dry_run=dry_run)
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    print("体积缓存 : {}".format(report["path"]))
    print("候选条目 : {}（已完整 {}，未知 key {}）".format(
        report["candidates"], len(report["already"]), len(report["unknown"])
    ))
    for key in report["unknown"]:
        print("  [未知] {}".format(key))
    if report["dry_run"]:
        print("模式     : 试跑（不写盘）")
    print("补齐文件 : {} 个，共 {}".format(
        report["filled_files"], _human_mb(report["filled_bytes"])
    ))
    for key, names in sorted(report["filled"].items()):
        print("  {:<34} {} 个文件".format(key, len(names)))
    for item in report["failed"]:
        print("  [失败] {:<30} {}".format(item["key"], item["reason"]))
    if report.get("save_error"):
        print("写入失败 : {}".format(report["save_error"]))
    elif report["persisted"]:
        print("已写盘   : {}".format(report["path"]))
    if report["filled_files"] and not report["dry_run"]:
        print("\n复查来源反查：python -m tds.registry.cli provenance --rel <路径>")
    return 0


def _print_intake(args) -> int:
    """E62：下载登记表（列表 / 手工补登记 / 清理过期）。

    三个动作都不碰权重文件：``--add`` 只写登记表，``--prune`` 只删过期记录。
    """
    if _intake.disabled():
        print("下载登记已关闭（TDS_REGISTRY_INTAKE_OFF）。")
        return 0
    path = _intake.default_path()
    store = _intake.load()
    if args.prune:
        res = _intake.save_with_prune(store, force=True)
        if args.as_json:
            print(json.dumps({"pruned": res, "path": path}, ensure_ascii=False, indent=2))
            return 0
        print("清理过期登记 : {} 条（保留 {} 条，有效期 {} 天）".format(
            res["removed"], res["kept"], _intake.TTL_DAYS
        ))
        if res.get("undated"):
            print("跳过无时间行 : {} 条（时间读不出来，不替你决定删留）".format(
                res["undated"]
            ))
        print("已写盘       : {}".format(res.get("path") or path))
        return 0
    if args.add:
        repo = (args.repo or "").strip()
        if not repo:
            print("错误：--add 必须同时给 --repo（没有仓库名的登记等于假证据）",
                  file=sys.stderr)
            return 1
        sizes = {}
        for pair in args.size or []:
            name, _, value = str(pair).partition("=")
            if not value.strip():
                print("错误：--size 需要 文件名=字节数 形式，收到 {}".format(pair),
                      file=sys.stderr)
                return 1
            sizes[name.strip()] = value.strip()
        try:
            res = _intake.record_many(
                store, repo, args.add, sizes=sizes, source="cli"
            )
        except Exception as exc:                        # noqa: BLE001
            print("错误：{}".format(exc), file=sys.stderr)
            return 1
        # E63：写盘时顺带整理（一天最多一次），手工补登记也走同一条路径
        auto = _intake.save_with_prune(store)
        if args.as_json:
            print(json.dumps({"recorded": res["recorded"], "path": path,
                              "pruned": auto if auto.get("ran") else None},
                             ensure_ascii=False, indent=2))
            return 0
        for row in res["recorded"]:
            print("已登记 : {}".format(_intake.describe(row)))
        if auto.get("ran") and auto.get("removed"):
            print("顺带整理 : 清掉 {} 条超出 {} 天的旧登记".format(
                auto["removed"], auto.get("retention_days", _intake.RETENTION_DAYS)
            ))
        print("写盘   : {}".format(path))
        return 0

    entries = store.get("entries") or []
    now = time.time()
    ttl = _intake.TTL_DAYS * 86400.0
    rows = []
    for row in entries:
        at = _intake._parse_at(row.get("at"))
        expired = bool(at and (now - at) > ttl)
        if expired and not args.include_expired:
            continue
        rows.append((expired, row))
    rows.sort(key=lambda item: str(item[1].get("at") or ""), reverse=True)
    if args.limit:
        rows = rows[: int(args.limit)]
    if args.as_json:
        print(json.dumps(
            {
                "path": path,
                "ttl_days": _intake.TTL_DAYS,
                "retention_days": _intake.RETENTION_DAYS,
                "pruned_at": str(store.get("pruned_at") or ""),
                "prune_due": _intake.prune_due(store, now=now),
                "total": len(entries),
                "shown": len(rows),
                "entries": [{**row, "expired": expired} for expired, row in rows],
            },
            ensure_ascii=False, indent=2,
        ))
        return 0
    print("登记表 : {}".format(path))
    print("有效期 : {} 天（过期记录不参与反查，但不会自动删除）".format(
        _intake.TTL_DAYS
    ))
    print("自动整理 : 每 {} 小时一次、写盘时触发，只清 {} 天以上的记录（上次：{}）".format(
        int(_intake.PRUNE_INTERVAL_S // 3600), _intake.RETENTION_DAYS,
        str(store.get("pruned_at") or "从未"),
    ))
    if not rows:
        print("当前没有有效登记（共 {} 条，含过期）".format(len(entries)))
        return 0
    for expired, row in rows:
        print("  {}{}".format(
            _intake.describe(row), "  [已过期]" if expired else ""
        ))
    print("\n手工补登记：python -m tds.registry.cli intake --add <文件名> "
          "--repo <org/name> [--size 文件名=字节数]")
    print("清理过期  ：python -m tds.registry.cli intake --prune")
    return 0


def _human_mb(value: Any) -> str:
    try:
        size = float(value or 0)
    except (TypeError, ValueError):
        return "0 MB"
    if size >= 1024 ** 3:
        return "{:.2f} GB".format(size / 1024 ** 3)
    return "{:.2f} MB".format(size / 1024 ** 2)


def _print_plan(
    key: str, probe: bool, ctx: Optional[int], as_json: bool, batch: int = 1
) -> int:
    result = _planner.plan(key, ctx_tokens=ctx, probe=probe, batch=batch)
    if as_json:
        payload = {k: v for k, v in result.items() if k != "spec"}
        payload["spec"] = result["spec"].to_dict()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    fp, vd = result["footprint"], result["verdict"]
    print("条目     : {}".format(result["key"]))
    print("域       : {}".format(result["domain"]))
    print("硬件     : {}".format(result["hardware"]))
    if int(fp.get("batch", 1) or 1) > 1:
        print("并发序列 : {} 条（KV 已按此倍数计入）".format(fp.get("batch")))
    print("可用预算 : {:.0f} MB".format(result["budget_mb"]))
    reserve = _estimate.fragment_reserve_mb(result["budget_mb"])
    if reserve > 0:
        print(
            "碎片预留 : {:.0f} MB（判档实际按 {:.0f} MB 计算）".format(
                reserve, _estimate.usable_budget_mb(result["budget_mb"])
            )
        )
    print(
        "显存画像 : 权重 {weights_mb} + KV {kv_mb} + 工作区 {workspace_mb} "
        "= {total_mb} MB（依据 {basis}{adjust}{partial}）".format(
            partial="" if fp.get("complete") else "·部分",
            adjust="·按标称参数量估算，实测可能偏差 ±10%" if fp.get("params_adjusted") else "",
            **fp,
        )
    )
    # 词表矩阵份数只在"量化部署 + 维度齐全"时才影响账本，其余情况不显示噪声
    spec = result.get("spec")
    bits = int(getattr(spec, "quant_bits", 0) or 0)
    if 0 < bits < 16 and getattr(spec, "vocab_size", 0) and getattr(spec, "hidden_size", 0):
        copies = int(getattr(spec, "word_table_copies", 0) or 0) or 1
        print(
            "词表矩阵 : {} 份（{}）".format(
                copies,
                "embed/lm_head 共享，补差 1 份"
                if copies <= 1
                else "embed/lm_head 独立，补差 2 份",
            )
        )

    # 评估点与声明上限分开显示：判定按评估点算，声明上限仅供参照，两者不可混读
    # basis=unknown 时整条画像本身不可信，再报评估点只会误导
    eval_ctx = 0 if fp.get("basis") == "unknown" else (fp.get("ctx_tokens") or 0)
    declared = fp.get("declared_ctx") or 0
    if not eval_ctx:
        print("上下文   : 未知（缺少体积与架构信息）")
    else:
        print(
            "上下文   : 评估 {} tokens{}{}".format(
                eval_ctx,
                "（声明上限 {}）".format(declared) if declared else "（无声明上限）",
                " · 超出实测标定范围，估算为外推值" if fp.get("extrapolated") else "",
            )
        )
    print("结论     : {} {}（余量 {:.0f} MB）".format(
        _MARK.get(vd["level"], vd["level"]), vd["reason"], vd["headroom_mb"]
    ))
    hints = result.get("hints") or []
    if hints:
        print("降级建议 :")
        for idx, hint in enumerate(hints, 1):
            print("  {}. [{}] {}".format(idx, hint["action"], hint["detail"]))
    if fp.get("basis") == "unknown" and not probe:
        # unknown 不是结论，只是缺输入。必须把补救动作直接写出来，否则用户只会
        # 看到一串 0.0 然后以为工具坏了。
        print(
            "补救     : 加 --probe 联网探测文件体积与架构配置后重算"
            "（离线环境需先保证能访问模型仓库）"
        )
    return 0 if vd["fits"] else 2


def _print_rank(
    domain: Optional[str], probe: bool, ctx: Optional[int], batch: int = 1
) -> int:
    rows = _planner.rank(domain=domain, ctx_tokens=ctx, probe=probe, batch=batch)
    if not rows:
        print("（无条目）")
        return 1
    print("{:<34} {:<14} {:>12} {}".format("KEY", "DOMAIN", "TOTAL(MB)", "VERDICT"))
    for row in rows:
        fp, vd = row["footprint"], row["verdict"]
        total = fp.get("total_mb", 0.0)
        print(
            "{:<34} {:<14} {:>12} {} {}".format(
                row["key"], row["domain"], "{:.0f}".format(total) if total else "-",
                _MARK.get(vd["level"], vd["level"]), vd["reason"],
            )
        )
    return 0


def _print_set(
    keys: List[str],
    probe: bool,
    ctx: Optional[int],
    as_json: bool,
    batch: int = 1,
    concurrent: bool = False,
) -> int:
    """组合判档：一套工作流同时驻留的多个条目，合起来到底装不装得下。"""
    result = _planner.plan_set(
        keys, ctx_tokens=ctx, probe=probe, batch=batch, concurrent=concurrent
    )
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    fp, vd = result["footprint"], result["verdict"]
    print("条目组合 : {}（{} 条）".format("、".join(result["keys"]), result["count"]))
    if result["duplicate_keys"]:
        print(
            "去重     : {} 重复传入，只按一份计入".format(
                "、".join(result["duplicate_keys"])
            )
        )
    print("硬件     : {}".format(result["hardware"]))
    print("可用预算 : {:.0f} MB".format(result["budget_mb"]))
    reserve = _estimate.fragment_reserve_mb(result["budget_mb"])
    if reserve > 0:
        print(
            "碎片预留 : {:.0f} MB（判档实际按 {:.0f} MB 计算）".format(
                reserve, _estimate.usable_budget_mb(result["budget_mb"])
            )
        )
    print(
        "组合画像 : 权重 {weights_mb} + KV {kv_mb} + 工作区 {workspace_mb}"
        "（{label}）= {total_mb} MB（依据 {basis}{adjust}{partial}）".format(
            label="并发叠加" if result["concurrent"] else "取最大单条，顺序执行不叠加",
            adjust="·按标称参数量估算，实测可能偏差 ±10%" if fp.get("params_adjusted") else "",
            partial="·部分" if not fp.get("complete") else "",
            **fp,
        )
    )
    if int(fp.get("batch", 1) or 1) > 1:
        print("并发序列 : {} 条（各 KV 条目均按此倍数计入）".format(fp.get("batch")))
    if fp.get("ctx_tokens"):
        print(
            "上下文   : 最大评估 {} tokens{}{}".format(
                fp.get("ctx_tokens"),
                "（声明上限 {}）".format(fp.get("declared_ctx"))
                if fp.get("declared_ctx")
                else "",
                " · 超出实测标定范围，估算为外推值" if fp.get("extrapolated") else "",
            )
        )
    print("分项占用 :")
    for row in sorted(result["items"], key=lambda r: -r["footprint"]["total_mb"]):
        item_fp, item_vd = row["footprint"], row["verdict"]
        print(
            "  {:<28} {:>10} MB  {}".format(
                row["key"],
                "{:.0f}".format(item_fp["total_mb"]),
                _MARK.get(item_vd["level"], item_vd["level"]),
            )
        )
    print("结论     : {} {}（余量 {:.0f} MB）".format(
        _MARK.get(vd["level"], vd["level"]), vd["reason"], vd["headroom_mb"]
    ))
    hints = result.get("hints") or []
    if hints:
        print("取舍建议 :")
        for idx, hint in enumerate(hints, 1):
            print("  {}. [{}] {}".format(idx, hint["action"], hint["detail"]))
    minimal = result.get("minimal") or {}
    if minimal:
        # "最小可达"是"功能全保"的下界：只换同族更省的变体、不删条目。
        # 用户拿到 OOM 后最想知道的就是"再怎么压也压不到哪去"，这一行直接给答案，
        # 免得在注定装不下的组合上反复试精度。
        mfp, mvd = minimal["footprint"], minimal["verdict"]
        if mvd["fits"]:
            tail = "，可容纳（余量 {:.0f} MB）".format(minimal["headroom_mb"])
        else:
            tail = "，仍缺 {:.0f} MB：降精度无解，只能减条目或分层卸载".format(
                minimal["gap_mb"]
            )
        note = "" if minimal["changed"] or not minimal["unpriced_siblings"] else (
            "（另有未探测变体，实际下限可能更低）"
        )
        print(
            "最小可达 : {:.0f} MB（{}，依据 {}）{}{}".format(
                mfp["total_mb"],
                "全部换同族最省档" if minimal["changed"] else "无实质更省的变体（差异 <64MB 视作同档）",
                mfp["basis"],
                tail,
                note,
            )
        )
        for swap in minimal["swaps"]:
            print(
                "  替换   : {:<28} {:>8.0f} MB → {} {:.0f} MB（省 {:.0f}）".format(
                    swap["from_key"],
                    swap["from_mb"],
                    swap["to_key"],
                    swap["to_mb"],
                    swap["saved_mb"],
                )
            )
        if minimal.get("no_variant_keys"):
            print(
                "  无变体 : {}（目录未收录同族变体如 GGUF/nf4，需手动注册或换模型）".format(
                    "、".join(minimal["no_variant_keys"])
                )
            )
        if minimal["unpriced_siblings"]:
            print(
                "  待探测 : {}（加 --probe 后参与判定；未探测体积不臆测更省）".format(
                    "、".join(minimal["unpriced_siblings"])
                )
            )
    if fp.get("basis") == "unknown" and not probe:
        print(
            "补救     : 加 --probe 联网探测文件体积与架构配置后重算"
            "（离线环境需先保证能访问模型仓库）"
        )
    return 0 if vd["fits"] else 2


def _disk_free_bytes(dest: str):
    """返回 (目标卷剩余字节, 实际探测目录)。

    ``dest`` 尚不存在时向上找到最近的已存在父目录再取卷余量，避免因目录未建
    而误判为 0 字节可用。
    """
    probe_dir = os.path.abspath(dest)
    while not os.path.isdir(probe_dir):
        parent = os.path.dirname(probe_dir)
        if parent == probe_dir:
            break
        probe_dir = parent
    try:
        return int(shutil.disk_usage(probe_dir).free), probe_dir
    except OSError:
        return 0, probe_dir


def pull_preflight(
    spec: Any,
    dest: str,
    ctx_tokens: Optional[int] = None,
    batch: int = 1,
) -> Dict[str, Any]:
    """下载前预检：体积、磁盘余量、加载可行性。

    只读，不触发任何下载。体积未解析完整时硬盘检查跳过（不按残缺体积下结论），
    显存判档为 unknown 时同样不阻断——只有拿到确定的"装不下"才拦。
    """
    need = int(getattr(spec, "total_size_bytes", 0) or 0)
    complete = bool(getattr(spec, "size_complete", False))
    free, probe_dir = _disk_free_bytes(dest)
    plan = _planner.plan(spec, ctx_tokens=ctx_tokens, batch=batch)
    verdict = plan.get("verdict") or {}
    fits = verdict.get("fits")
    blockers: List[str] = []
    if complete and need > free:
        blockers.append("disk")
    if fits is False:
        blockers.append("vram")
    return {
        "need_bytes": need,
        "size_complete": complete,
        "disk_free_bytes": free,
        "disk_probe_dir": probe_dir,
        "disk_short_bytes": max(0, need - free) if complete else 0,
        "fits": fits,
        "verdict": verdict,
        "footprint": plan.get("footprint") or {},
        "hints": plan.get("hints") or [],
        "blockers": blockers,
    }


def _split_endpoints(raw: Optional[str]) -> Optional[List[str]]:
    """把 ``--endpoints a,b`` 拆成候选链；没给就返回 None（走环境变量/内置链）。"""
    if not raw:
        return None
    items = [part.strip() for part in str(raw).split(",") if part.strip()]
    return items or None


def _checksum_mode(args: Any) -> Optional[str]:
    """把 ``--checksum`` / ``--checksum-all`` 归一成闸要的模式串（None=不核内容）。"""
    if getattr(args, "checksum_all", False):
        return "all"
    if getattr(args, "checksum", False):
        return "sample"
    return None


def _print_audit(report: Dict[str, Any], as_json: bool = False) -> int:
    """打印"未登记落盘"审计结果。

    审计只出清单：**不删、不改、不拦下载**。返回码也据此定死——发现孤儿仍返回 0，
    否则有人把它写进脚本就会变成"盘上多一个文件就阻止下载"的新闸。
    """
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if not report.get("available"):
        print("  未登记落盘: [--]  {}".format(report.get("reason") or "审计不可用"))
        return 0
    summary = _audit.summarize(report)
    mark = "[WARN]" if summary.get("level") == _gate.LEVEL_WARN else "[OK]  "
    print(
        "  未登记落盘: {} 扫 {} 个文件（{:.1f} MB），账本认领 {} 个，{}（{:.2f}s）".format(
            mark,
            int(report.get("scanned_files") or 0),
            float(report.get("scanned_mb") or 0.0),
            int(report.get("claimed_files") or 0),
            summary.get("advice") or "无异常",
            float(report.get("elapsed_s") or 0.0),
        )
    )
    for row in report.get("orphans") or []:
        files = list(row.get("files") or ())
        shown = "、".join(files[:3]) + ("…" if len(files) > 3 else "")
        print(
            "    - [{}] {}/{}（{:.1f} MB）".format(
                row.get("kind"),
                row.get("dir") or ".",
                shown,
                float(row.get("mb") or 0.0),
            )
        )
        if row.get("advice"):
            print("      {}".format(row.get("advice")))
        if row.get("hint_key"):
            print("      疑似账本条目 {} 的一部分".format(row.get("hint_key")))
    if report.get("truncated"):
        print("    （清单已截断，只显示体积最大的若干项，可用 --limit 放宽）")
    for warn in report.get("warnings") or ():
        print("    ! {}".format(warn))
    return 0


def _print_provenance(report: Dict[str, Any], as_json: bool = False) -> int:
    """打印来源反查结果（E56）。

    与 audit 同一条底线：只读、只给结论、**退出码恒 0**——反查不出结论不是错误，
    是"证据不足"，不能让它变成脚本里的拦截条件。
    """
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    items = list(report.get("items") or ())
    if not items:
        print("  来源反查: [--]  没有给出可反查的相对路径（用 --rel 指定）")
        return 0
    counts = report.get("counts") or {}
    print(
        "  来源反查: 共 {} 个文件（{:.2f}s）  {}".format(
            len(items),
            float(report.get("elapsed_s") or 0.0),
            "  ".join("{}={}".format(k, v) for k, v in sorted(counts.items())),
        )
    )
    for item in items:
        head = "    - {}".format(item.get("rel") or "")
        if item.get("available"):
            print("{}（{:.1f} MB）[{}]".format(
                head, float(item.get("mb") or 0.0), item.get("verdict")
            ))
            print("      结论：{}".format(item.get("verdict_text") or ""))
            for label in item.get("labels") or ():
                print("      · {}".format(label))
            if item.get("advice"):
                print("      建议：{}".format(item.get("advice")))
        else:
            print("{}  [--] {}".format(head, item.get("reason") or "不可反查"))
        for warn in item.get("warnings") or ():
            print("      ! {}".format(warn))
    if report.get("truncated"):
        print("    （清单已截断，可用 --limit 放宽）")
    return 0


def _rel_list(raw: Optional[List[str]]) -> List[str]:
    """把可重复的 ``--rel`` 合成相对路径清单。

    允许两种写法：``--rel "unet/x.safetensors"`` 一次给全，或 ``--rel unet
    --rel x.safetensors`` 拆成目录+文件名（Windows 下手打长路径容易漏引号，
    拆写更不容易出错）。判据是"这一段有没有扩展名"——目录一般没有。
    """
    out: List[str] = []
    pending = ""
    for seg in raw or []:
        text = str(seg).strip().strip('"').replace("\\", "/").strip("/")
        if not text:
            continue
        if pending:
            out.append("{}/{}".format(pending, text))
            pending = ""
            continue
        if os.path.splitext(text)[1]:
            out.append(text)
        else:
            pending = text
    if pending:
        out.append(pending)
    return out


def _do_provenance(args) -> int:
    """E56 入口：只读反查，任何异常都压成一条不可用记录，退出码恒 0。"""
    report = _provenance.trace_many(
        to=args.to,
        rels=_rel_list(getattr(args, "rel", None)),
        log_path=args.log_path,
        with_embedded=args.with_embedded,
        limit=args.limit,
    )
    return _print_provenance(report, as_json=args.as_json)


def _allow_list(args) -> List[str]:
    """收集 --allow / --allow-file 的点名清单；空行与 # 注释直接丢掉。

    写错一条不该让整批计划作废——plan 会把没对上的路径记进 allow.unmatched 并告警，
    再靠 describe 回一句"命中几条"，人一眼能看出哪条手滑了。
    """
    raw: List[str] = []
    for item in getattr(args, "allow", None) or ():
        raw.append(str(item))
    path = str(getattr(args, "allow_file", "") or "").strip()
    if path:
        try:
            with open(path, "r", encoding="utf-8-sig") as fh:
                for line in fh:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        raw.append(line)
        except OSError as exc:
            print("警告：读不到 --allow-file（{}），已忽略该参数".format(exc), file=sys.stderr)
    return raw


def _dispose_apply_command(planned: Dict[str, Any]) -> str:
    """按计划还原一条"复制即用"的执行命令。

    必须把**影响 plan_id 的全部条件**写回去（类别/目录/体积门槛/反查开关/上限），
    否则用户照抄一条缺条件的命令，重算出的清单与计划不是同一批，``--plan-id`` 会
    直接拒绝执行——报错指向"内容变了"，而真实原因是命令少了个开关。
    """
    parts: List[str] = ["tds dispose"]
    for kind in planned.get("kinds") or ():
        parts.append("--kind {}".format(kind))
    for rel in planned.get("dirs") or ():
        if rel:
            parts.append('--dir "{}"'.format(rel))
    min_mb = float(planned.get("min_mb") or 0.0)
    if min_mb > 0:
        parts.append("--min-mb {:g}".format(min_mb))
    if planned.get("skip_traced"):
        parts.append("--skip-traced")
        parts.append("--trace-limit {}".format(int(planned.get("trace_limit") or 0)))
    if not planned.get("protect_last_copy", True):
        # 少这一项，重算就回到"拦下唯一副本"，清单与计划不同，--plan-id 必被拒
        parts.append("--include-last-copy")
    else:
        # E68：逐份点名的清单也要写回去。少一条，重算的批次就少一份文件，
        # plan_id 对不上，用户照抄命令只会得到"盘上内容已变"的误导性报错
        for rel in (planned.get("allow") or {}).get("paths") or ():
            parts.append('--allow "{}"'.format(rel))
    limits = planned.get("limits") or {}
    max_files = int(limits.get("max_files") or _dispose.MAX_FILES)
    if max_files != _dispose.MAX_FILES:
        parts.append("--max-files {}".format(max_files))
    max_bytes = int(limits.get("max_bytes") or _dispose.MAX_BYTES)
    if max_bytes != _dispose.MAX_BYTES:
        parts.append("--max-gb {:g}".format(round(max_bytes / float(1024 ** 3), 3)))
    parts.append('--to "{}"'.format(planned.get("root") or ""))
    parts.append("--apply --yes --plan-id {}".format(planned.get("plan_id") or ""))
    return " ".join(parts)


def _do_dispose(args) -> int:
    """E54 批量处置入口：默认只出计划；``--apply`` 还需 ``--yes`` 与一致的 ``--plan-id``。

    退出码：计划/预览恒 0（与 audit 同口径，别让清单进脚本变成新闸）；真正执行且失败
    或有文件没搬动时为 2；参数不成立时为 1。
    """
    dry = not (getattr(args, "apply", False) and getattr(args, "yes", False))
    if getattr(args, "restore", False):
        res = _dispose.restore(
            to=args.to, batch=args.batch, dry_run=dry
        )
        print("  隔离还原: {}".format(res.get("reason") or ""))
        for row in (res.get("restored") or [])[:20]:
            print("    - {} → {}".format(row.get("src"), row.get("dst")))
        if len(res.get("restored") or []) > 20:
            print("    （其余 {} 项略）".format(len(res["restored"]) - 20))
        for row in res.get("failed") or []:
            print("    ! {}（{}）".format(row.get("path"), row.get("why")))
        if res.get("param_error"):
            # 批次没点名 / 点名了不存在：这是参数错误，不该混进"预览成功"的 0
            for name in (res.get("batches") or [])[:20]:
                print("    可还原批次: {}".format(name))
            print("    用法：tds dispose --restore --batch <批次> --to \"<模型目录>\"")
            return 1
        if dry:
            print("    （预览：加 --apply --yes 才会真的还原）")
            return 0
        return 0 if res.get("ok") else 2

    planned = _dispose.plan(
        to=args.to,
        kinds=args.kind,
        limit=args.limit,
        dirs=args.dir,
        min_mb=args.min_mb,
        batch=args.batch,
        max_files=args.max_files,
        max_bytes=int(float(args.max_gb) * 1024 ** 3),
        skip_traced=bool(getattr(args, "skip_traced", False)),
        trace_limit=int(getattr(args, "trace_limit", _dispose.TRACE_LIMIT) or 0),
        protect_last_copy=not bool(getattr(args, "include_last_copy", False)),
        allow=_allow_list(args),
    )
    if getattr(args, "json", False):
        print(json.dumps(planned, ensure_ascii=False, indent=2))
        return 0 if not planned.get("refused") else 1
    for line in _dispose.describe(planned):
        print(line)
    if planned.get("refused"):
        print("    （计划被拒绝，未做任何改动）")
        return 1
    if dry:
        # 计划里一份都没进批次（全被"唯一副本"拦下）时，把 plan_id 和 apply 命令
        # 摆出来是误导：照抄那条命令执行的是"空批次"，用户会以为自己已经处理完了。
        # 这会儿该给的是"怎么重新出一份带这些东西的计划"。
        if not (planned.get("moves") or ()):
            lc = planned.get("last_copy") or {}
            if int(lc.get("held") or 0):
                print("    加上 --include-last-copy 重新出计划，才能把这些文件放进批次")
                print("    或者 --allow <相对路径> 只放需要处置的那几份（可重复，配 --allow-file 读清单）")
            else:
                print("    本批没有可执行项")
            return 0
        print("    计划指纹: {}".format(planned.get("plan_id")))
        print("    确认无误后执行：{}".format(_dispose_apply_command(planned)))
        return 0

    want = str(getattr(args, "plan_id", "") or "").strip()
    if want and want != str(planned.get("plan_id") or ""):
        print(
            "错误：盘上内容已与 --plan-id 对应清单不一致（体积/文件有变动）；请重新 dry-run",
            file=sys.stderr,
        )
        return 1
    res = _dispose.apply(
        planned, to=args.to, confirm=True, batch=args.batch,
        # 放开唯一副本这件事，只能由 --include-last-copy 这一次显式表态带来；
        # --yes 不能顺带同意"删掉本地最后一份"
        confirm_last_copy=bool(getattr(args, "include_last_copy", False)),
    )
    print("  处置结果: {}（{}）".format("OK" if res.get("ok") else "FAIL", res.get("reason") or ""))
    for row in (res.get("moved") or [])[:20]:
        print("    - {} → {}".format(row.get("src"), row.get("dst")))
    if len(res.get("moved") or []) > 20:
        print("    （其余 {} 项略）".format(len(res["moved"]) - 20))
    for row in res.get("failed") or []:
        print("    ! {}（{}）".format(row.get("path"), row.get("why")))
    # 落点被迫改名这类事必须显式说出来：还原时靠批次清单才认得出原名，
    # 用户不知道有这回事，回头在隔离区里看见 "x-2.safetensors" 只会当成脏数据
    for warn in res.get("warnings") or []:
        print("    ! {}".format(warn))
    if res.get("batch"):
        print("    还原：tds dispose --restore --batch {}".format(res.get("batch")))
    return 0 if res.get("ok") else 2


def _print_gate(gate: Dict[str, Any]) -> None:
    """打印下载前的账本核对结论（一行式，异常态也占一行，避免用户以为没跑）。"""
    state = gate.get("state")
    level = gate.get("level")
    elapsed = float(gate.get("elapsed_s") or 0.0)
    if state == _gate.STATE_OK:
        checked = int(gate.get("checked") or 0)
        entries = int(gate.get("entries") or 0)
        if checked == 0:
            print(
                "  账本核对 : [--]  {} 条均未就位，无需核对（{:.2f}s）".format(
                    entries, elapsed
                )
            )
            return
        print(
            "  账本核对 : [OK]  {}/{} 条已就位且与本地实测一致（{:.2f}s）".format(
                checked, entries, elapsed
            )
        )
        return
    if state == _gate.STATE_DRIFT:
        blocking = level == _gate.LEVEL_BLOCK
        mark = "[DRIFT]" if blocking else "[WARN]"
        keys = (gate.get("blocked") if blocking else gate.get("warned")) or []
        stale = gate.get("stale") or []
        if not keys and stale:
            keys = stale
            label = "本地内容与账本一致、体积快照过期"
        else:
            label = "与本地实测不符" if blocking else "需留意"
        shown = "、".join(keys[:5]) + ("…" if len(keys) > 5 else "")
        print(
            "  账本核对 : {} {} 条{}：{}（{:.2f}s）".format(
                mark, len(keys), label, shown, elapsed
            )
        )
        for key, digest in (gate.get("digests") or {}).items():
            status = digest.get("status")
            verdict = digest.get("verdict")
            checked = int(digest.get("checked") or 0)
            total = int(digest.get("total") or checked or 0)
            covered = "{}/{}".format(checked, total)
            if status == "digest_ok":
                print("  指纹核对 : [OK]  {} 内容与登记摘要一致（{} 个文件{}）".format(
                    key, checked, "，已全量核" if digest.get("escalated") else ""))
            elif status == "digest_mismatch":
                bad = (digest.get("mismatched") or [{}])[0].get("name", "?")
                print("  指纹核对 : [BAD] {} 内容与登记摘要不符（如 {}）".format(key, bad))
            elif verdict == _gate.VERDICT_INSUFFICIENT:
                why = "本地缺分片" if digest.get("missing") else "证据不全"
                # E48：已经自动补跑过全量还不足时要说出来，否则用户会照着建议再跑一遍
                tried = "，已自动补核仍不全" if digest.get("escalated") else ""
                print("  指纹核对 : [--]  {} 只核了 {} 个文件（{}{}）".format(
                    key, covered, why, tried))
            elif status in ("digest_partial",):
                print("  指纹核对 : [--]  {} {} 个文件通过、{} 个跳过（结论不完整）".format(
                    key, checked, len(digest.get("skipped") or [])))
            elif status == "digest_no_checksum":
                print("  指纹核对 : [--]  {} 账本未登记摘要，无法判定内容".format(key))
            elif verdict == _gate.VERDICT_INCONCLUSIVE:
                print("  指纹核对 : [--]  {} 未取得结论（{}）".format(
                    key, digest.get("reason") or status))
        line = _gate.advice(gate)
        if line:
            print("  核对建议 : {}".format(line))
        return
    print(
        "  账本核对 : [--]  {}（{:.2f}s）".format(
            gate.get("reason") or "未执行", elapsed
        )
    )


def _print_pull_preflight(pre: Dict[str, Any]) -> None:
    if pre["size_complete"]:
        need_mb = pre["need_bytes"] / 1048576.0
        if 0 < need_mb < 1:
            print(
                "  预检体积 : {:.0f} KB（全部文件体积已解析）".format(
                    pre["need_bytes"] / 1024.0
                )
            )
        else:
            print("  预检体积 : {:.1f} MB（全部文件体积已解析）".format(need_mb))
    else:
        print("  预检体积 : 未知（存在未解析文件，磁盘检查跳过；可加 --probe 回填）")
    print(
        "  磁盘余量 : {:.1f} GB @ {}".format(
            pre["disk_free_bytes"] / 1073741824.0, pre["disk_probe_dir"]
        )
    )
    fp, vd = pre["footprint"], pre["verdict"]
    level = vd.get("level", "unknown")
    headroom = vd.get("headroom")
    line = "  加载判档 : {} 占用 {:.0f} MB / 预算 {:.0f} MB".format(
        _MARK.get(level, "[?]  "),
        float(fp.get("total_mb") or 0.0),
        float(vd.get("budget_mb") or 0.0),
    )
    if headroom is not None:
        line += "（余量 {:+.0f} MB）".format(float(headroom))
    print(line)
    if vd.get("reason"):
        print("  判档依据 : {}".format(vd["reason"]))
    if pre["hints"]:
        head = pre["hints"][0]
        text = head.get("detail") if isinstance(head, dict) else str(head)
        if text:
            print("  建议     : {}".format(text))


def _print_repair_undo(res: Dict[str, Any], dest: str) -> None:
    verb = "将回退" if res.get("dry_run") else "已回退"
    print("归档回退 {}（{}）".format(res.get("root") or dest, verb))
    for row in res.get("restored") or []:
        print("  {} : {} ← {}".format(verb, row.get("target"), row.get("name")))
    for row in res.get("failed") or []:
        print("  [XX] {}（{}）".format(row.get("path"), row.get("why")))
    for row in res.get("skipped") or []:
        print("  [--] {}（{}）".format(row.get("path"), row.get("why")))
    if not (res.get("restored") or res.get("failed") or res.get("skipped")):
        print("  [--] {}".format(res.get("reason") or "没有找到可回退的归档"))
    print(
        "  合计     : {} 个文件 / {:.2f} GB".format(
            len(res.get("restored") or []),
            float(res.get("bytes") or 0) / 1073741824.0,
        )
    )


def _do_repair_undo(
    dest: Optional[str],
    tag: Optional[str],
    match: str,
    dry_run: bool,
) -> int:
    """把 --repair 归档的坏文件改回原名；沿用宿主 models 根作默认落点。"""
    root = dest
    if not root:
        try:
            import folder_paths

            root = getattr(folder_paths, "models_dir", None)
        except Exception:                                # noqa: BLE001
            root = None
    if not root:
        print("错误：没有指定落点目录，也没有宿主 models 根可推断；请加 --to", file=sys.stderr)
        return 1
    res = _repair.undo_archives(root, tag=tag, match=match, dry_run=dry_run)
    _print_repair_undo(res, root)
    if not res.get("ok"):
        return 2
    return 0


def _print_repair(res: Dict[str, Any]) -> None:
    dry = bool(res.get("dry_run"))
    verb = "预览归档" if dry else "已归档"
    for row in res.get("archived") or []:
        print(
            "  自动修复 : {} {} → {}".format(
                verb, row.get("path"), row.get("archive")
            )
        )
    for row in res.get("failed") or []:
        print(
            "  自动修复 : [XX] {} 改名失败（{}）".format(
                row.get("path"), row.get("why")
            )
        )
    for row in res.get("skipped") or []:
        print(
            "  自动修复 : [--] {} {}（{}）".format(
                row.get("key") or "-", row.get("name") or "-", row.get("why")
            )
        )
    if not (res.get("archived") or res.get("failed")):
        print("  自动修复 : [--] {}".format(res.get("reason") or "没有可归档的坏文件"))
    elif dry:
        print("  自动修复 : 预览模式，未改动任何文件")


def _repair_gate(
    gate_res: Dict[str, Any],
    dest: str,
    specs: List[Any],
    checksum: Optional[str],
    dry_run: bool,
) -> Any:
    """按 ``--repair`` 归档坏文件并复查闸 → ``(闸结论或 None, 中止原因或 None)``。"""
    res = _repair.repair(gate_res, root=dest, dry_run=dry_run)
    _print_repair(res)
    if not res.get("ok"):
        return None, "自动修复未完成：{}".format(res.get("reason") or "未知原因")
    if not res.get("archived"):
        return None, None
    if dry_run:
        return None, "预览完成，未改动任何文件；去掉 --repair-dry 才会真的归档再下载"
    print("  修复后复查 :")
    return _gate.check(specs, root=dest, checksum=checksum), None


def _do_pull(
    key: str,
    dest: str,
    probe: bool,
    force: bool,
    ctx: Optional[int] = None,
    batch: int = 1,
    check_only: bool = False,
    allow_oom: bool = False,
    allow_disk: bool = False,
    gate: bool = True,
    allow_drift: bool = False,
    checksum: Optional[str] = None,
    repair: bool = False,
    repair_dry: bool = False,
    verify_after: bool = True,
    endpoints: Optional[List[str]] = None,
    failover: bool = True,
) -> int:
    spec = _catalog.get(key)
    if probe:
        spec = _catalog.probe_entry(spec)
        _catalog.register(spec, override=True)

    chain = _endpoint_chain(endpoints, failover)

    # 核的是**本次落点**，不是全局 models 根：用户 `--to D:\x` 时，models 根里的
    # 文件跟这次下载毫无关系，拿它判"账本与实测一致"会给出与本次无关的结论。
    specs = [spec]
    gate_res = _gate.check(specs, root=dest, checksum=checksum) if gate else None
    print("下载前预检 {} → {}".format(spec.key, dest))
    _print_chain(chain)
    if gate_res is not None:
        _print_gate(gate_res)
        if repair and gate_res["level"] == _gate.LEVEL_BLOCK:
            new_gate, why = _repair_gate(gate_res, dest, specs, checksum, repair_dry)
            if why:
                print("  已中止   : {}".format(why))
                return 2
            if new_gate is not None:
                gate_res = new_gate
                _print_gate(gate_res)
    elif repair:
        print("  自动修复 : [--] 已按 --no-gate 跳过核对，没有可依据的指纹结论")

    # 修复会挪走坏文件，预检的"已就位/待写入"必须按修复后的落点重算
    pre = pull_preflight(spec, dest, ctx_tokens=ctx, batch=batch)
    _print_pull_preflight(pre)
    if gate_res is not None and gate_res["level"] == _gate.LEVEL_BLOCK:
        if not allow_drift:
            print(
                "  已中止   : 未开始下载。账本与本地实测不符，上面的判档数字不可信；"
                "确认账本另有来源加 --allow-drift，本地文件确实坏了加 --repair 归档重下"
            )
            return 2
        print("  强制继续 : 账本与本地实测不符，按 --allow-drift 继续")
    blockers = pre["blockers"]
    if blockers:
        names = {"disk": "磁盘余量不足", "vram": "显存装不下"}
        print(
            "  预检结论 : {}".format(
                "、".join(names.get(b, b) for b in blockers)
            )
        )
    else:
        print("  预检结论 : 通过")
    if check_only:
        return 0 if not blockers else 2

    forced = {"vram": allow_oom, "disk": allow_disk}
    hard = [b for b in blockers if not forced.get(b)]
    if hard:
        flags = []
        if "vram" in hard:
            flags.append("--allow-oom")
        if "disk" in hard:
            flags.append("--allow-disk")
        print(
            "  已中止   : 未开始下载。确认要在不满足条件的情况下继续，"
            "加 {} 重跑".format(" / ".join(flags))
        )
        return 2
    if blockers:
        print("  强制继续 : 预检未通过，按 {} 强制下载".format(
            " / ".join("--allow-" + ("oom" if b == "vram" else "disk") for b in blockers)
        ))

    def _progress(name: str, done: int, total: int) -> None:
        pct = "{:.1f}%".format(done * 100.0 / total) if total else "?"
        sys.stderr.write("\r  {} {} / {} ({})".format(name, done, total or "?", pct))
        sys.stderr.flush()

    res = _failover_download(spec, dest, chain, progress=_progress, force=force)
    sys.stderr.write("\n")
    if not res["ok"]:
        print("  下载失败   : 所有候选端点都没能交付这条，最后一个错误：{}".format(res["error"]))
        print("  端点建议   : 逐源失败原因见上面的换源行；站点状态可用 endpoint --health 查看，"
              "清账用 endpoint --reset")
        return 2
    paths = res["paths"]
    served_by = res["endpoint"]
    for name, path in paths.items():
        print("  {} → {}".format(name, path))
    if verify_after:
        rc = _after_verify(
            paths,
            getattr(spec, "checksums", None),
            spec.key,
            repair=repair,
            redownload=lambda: _failover_download(
                spec, dest, chain, progress=_progress, force=force
            )["paths"],
            repair_dry=repair_dry,
            endpoint=served_by,
            chain=chain,
        )
        if rc:
            return rc
    else:
        print("  下载后核对 : [--] 已按 --no-verify-after 跳过，落盘内容未核对")
    return 0


def _verify_written(
    paths: Dict[str, str],
    checksums: Optional[Dict[str, str]],
) -> Dict[str, Any]:
    """跑一遍下载后全量核对，并把结论打印成人能读的形式。返回 verify_paths 原始结果。"""
    paths = {k: v for k, v in (paths or {}).items() if v}
    if not paths:
        print("  下载后核对 : [--] 本次没有写入文件（已就位），无需核对")
        return {"status": _verify.STATUS_OK, "ok": [], "mismatched": [],
                "missing": [], "no_checksum": [], "checked": 0, "bytes": 0,
                "elapsed_s": 0.0, "total": 0, "files": []}

    total = 0
    for path in paths.values():
        try:
            total += os.path.getsize(path)
        except OSError:
            pass
    print("  下载后核对 : 全量核对 {} 个文件（{}）…".format(len(paths), _mb(total)))

    last = [0.0]

    def _progress(name: str, done: int, size: int) -> None:
        now = time.monotonic()
        if now - last[0] < 0.2 and size and done < size:
            return
        last[0] = now
        pct = "{:.1f}%".format(done * 100.0 / size) if size else "?"
        sys.stderr.write("\r    核对 {} {} / {} ({})".format(
            name, _mb(done), _mb(size), pct))
        sys.stderr.flush()

    res = _verify.verify_paths(paths, checksums or {}, progress=_progress)
    sys.stderr.write("\r" + " " * 72 + "\r")
    sys.stderr.flush()

    name_list = "、".join(list(paths)[:3]) + ("…" if len(paths) > 3 else "")
    if res["status"] == _verify.STATUS_OK:
        print("  下载后核对 : [OK]  {} 个文件内容与账本摘要一致（{}，{:.1f}s）".format(
            res["checked"], _mb(res["bytes"]), res["elapsed_s"]))
    elif res["mismatched"]:
        print("  下载后核对 : [BAD] {} 个文件内容与账本摘要不符：{}".format(
            len(res["mismatched"]), "、".join(res["mismatched"][:3])))
    elif res["status"] == _verify.STATUS_NO_CHECKSUM:
        print("  下载后核对 : [--]  账本未登记这些文件的摘要，无法判定内容（{}）".format(
            name_list))
    else:
        gaps = []
        if res["missing"]:
            gaps.append("{} 个文件读不到".format(len(res["missing"])))
        if res["no_checksum"]:
            gaps.append("{} 个文件无摘要".format(len(res["no_checksum"])))
        print("  下载后核对 : [--]  {} 个文件通过，结论不完整（{}）".format(
            len(res["ok"]), "；".join(gaps) or "见明细"))
    return res


def _after_verify(
    paths: Dict[str, str],
    checksums: Optional[Dict[str, str]],
    label: str = "",
    repair: bool = False,
    redownload: Optional[Any] = None,
    repair_dry: bool = False,
    endpoint: str = "",
    chain: Optional[Dict[str, Any]] = None,
) -> int:
    """下载后核对（E49）：把"下完就结束"改成"下完必须有内容证据"。

    返回值：0 = 通过或无可核对项；3 = 内容与账本摘要不符（下载已完成，但落盘的是错的）。
    单独用 3 而不是 2，是为了让脚本能区分"没下"和"下了但坏了"——两者的处置完全不同：
    前者要查预检/网络，后者要归档重下。

    ``repair`` + ``redownload`` 同时给出时，就地归档坏文件并重下一次（只重试一次）：
    必须在这儿做，因为**预检修不了这个场景**——体积一致的坏文件在闸看来是"已就位"，
    重跑 ``--repair`` 也不会归档它，``download_spec`` 又按已存在跳过，结果就是
    永远带着一个坏文件报 BAD。
    """
    written = {k: v for k, v in (paths or {}).items() if v}
    if not written:
        _verify_written(written, checksums)
        return 0

    attempt = 0
    blamed: set = set()
    while True:
        res = _verify_written(written, checksums)
        if not res["mismatched"]:
            return 0

        # E51：内容不符要算到**交付这份文件的源**头上。不记账不降级，--repair 的
        # "归档后就地重下一次"还是同一个源，坏字节会被原样再下一遍。
        if endpoint and chain is not None and endpoint not in blamed:
            blamed.add(endpoint)
            row = _demote(chain, endpoint, _breaker.KIND_CONTENT,
                          "下载后核对内容与账本摘要不符")
            tail = "、".join(chain.get("live") or []) or "无备源（已全部熔断）"
            print("  端点降级   : {} 被判内容不符（{}）；下次优先换源：{}".format(
                endpoint, row.get("open_reason") or "连败计数 +1", tail))

        bad = [written[n] for n in res["mismatched"] if n in written]
        if repair_dry:
            arc = _repair.archive_paths(bad, dry_run=True)
            print("  预览修复   : 会归档 {} 个坏文件（未改动磁盘）".format(
                len(arc["archived"])))
            for row in arc["archived"]:
                print("    {} → {}".format(os.path.basename(row["path"]),
                                          os.path.basename(row["archive"])))
            return 3

        if not (repair and redownload is not None and attempt < 1):
            print("  处置建议   : 落盘的这份不是账本登记的那一份（被截断/被改写/盘上有问题）。"
                  "加 --repair 重跑会从**别的端点**重新下载，"
                  "归档错了可用 repair-undo 改回原名")
            return 3

        arc = _repair.archive_paths(bad)
        for row in arc["archived"]:
            print("  已归档     : {} → {}".format(
                os.path.basename(row["path"]), os.path.basename(row["archive"])))
        for row in arc["failed"]:
            print("  归档失败   : {} {}".format(
                os.path.basename(row["path"]), row.get("why", "")))
        if arc["failed"]:
            print("  处置建议   : 有坏文件没能归档（可能被占用），关掉占用它的进程后用 --repair 重跑")
            return 3
        if not arc["archived"]:
            print("  处置建议   : 没有可归档的坏文件，请人工检查账本登记是否本身有误")
            return 3

        attempt += 1
        print("  重下       : 归档后重新下载（仅重试一次）")
        again = redownload()
        if not again:
            print("  处置建议   : 重下没有产出文件，检查端点/网络后重跑")
            return 3
        written = {k: v for k, v in again.items() if v}


def _merge_checksums(specs: List[Any]) -> Dict[str, str]:
    """合并多条声明的摘要表：同一文件只留一份，摘要不一致时留空（宁可不判，不猜）。"""
    out: Dict[str, str] = {}
    clash = set()
    for spec in specs:
        for name, want in (getattr(spec, "checksums", None) or {}).items():
            if not str(want or "").strip():
                continue
            key = str(name)
            if key in out and out[key].lower() != str(want).strip().lower():
                clash.add(key)
                continue
            out[key] = str(want).strip()
    for name in clash:
        out.pop(name, None)
    return out


def _collect_set_files(specs: List[Any], dest: str, force: bool) -> Dict[str, Any]:
    """合并多条声明的文件清单，给出真实下载量。

    同一文件被多条声明时只算一份（权重只有一份），但**同名不同体积**必须报冲突：
    这种组合下后下的会覆盖先下的，静默继续只会产出"看似齐全、实则错版"的目录。
    """
    by_name: Dict[str, List[Any]] = {}
    for spec in specs:
        for name in spec.files:
            size = int((getattr(spec, "sizes", None) or {}).get(name, 0) or 0)
            by_name.setdefault(name, []).append((size, str(getattr(spec, "key", ""))))

    files: List[Any] = []
    conflicts: List[Dict[str, Any]] = []
    for name, rows in by_name.items():
        sizes = sorted({s for s, _ in rows if s > 0})
        if len(sizes) > 1:
            conflicts.append(
                {
                    "file": name,
                    "sizes": sizes,
                    "keys": sorted({k for _, k in rows}),
                }
            )
            continue
        files.append((name, sizes[0] if sizes else 0))

    need = sum(s for _, s in files)
    unknown = sum(1 for _, s in files if s <= 0)
    base = os.path.abspath(dest)
    present = 0
    present_files = 0
    part_files = 0
    if not force:
        for name, size in files:
            if size <= 0:
                continue
            target = os.path.join(base, name.replace("/", os.sep))
            if os.path.isfile(target) and os.path.getsize(target) == size:
                present += size
                present_files += 1
            elif os.path.isfile(target + ".part"):
                # 续传分片不计入"已就位"：restart 场景会被丢弃，按它抵扣会低估需求
                part_files += 1
    return {
        "files": files,
        "conflicts": conflicts,
        "need_bytes": need,
        "unknown_files": unknown,
        "complete": unknown == 0 and not conflicts,
        "present_bytes": present,
        "present_files": present_files,
        "part_files": part_files,
        "file_count": len(files),
    }


def pull_set_preflight(
    specs: List[Any],
    dest: str,
    ctx_tokens: Optional[int] = None,
    batch: int = 1,
    concurrent: bool = False,
    force: bool = False,
    strict: bool = False,
) -> Dict[str, Any]:
    """整族下载前的预检：组合显存 + 去重后体积 + 磁盘余量 + 同名冲突。

    ``strict=True`` 按**全部声明体积**判磁盘；默认按**尚未就位**的体积判，避免
    重跑/续传时因为"已经下过的也算一遍"被误拦。
    """
    info = _collect_set_files(specs, dest, force=force)
    plan = _planner.plan_set(
        specs, ctx_tokens=ctx_tokens, batch=batch, concurrent=concurrent
    )
    verdict = plan.get("verdict") or {}
    free, probe_dir = _disk_free_bytes(dest)
    judged = info["need_bytes"] if strict else max(0, info["need_bytes"] - info["present_bytes"])
    blockers: List[str] = []
    if info["conflicts"]:
        blockers.append("conflict")
    if info["complete"] and judged > free:
        blockers.append("disk")
    if verdict.get("fits") is False:
        blockers.append("vram")
    return {
        "plan": plan,
        "files": info["files"],
        "file_count": info["file_count"],
        "conflicts": info["conflicts"],
        "need_bytes": info["need_bytes"],
        "present_bytes": info["present_bytes"],
        "present_files": info["present_files"],
        "unknown_files": info["unknown_files"],
        "part_files": info["part_files"],
        "complete": info["complete"],
        "write_bytes": judged,
        "strict": strict,
        "disk_free_bytes": free,
        "disk_probe_dir": probe_dir,
        "disk_short_bytes": max(0, judged - free) if info["complete"] else 0,
        "verdict": verdict,
        "hints": plan.get("hints") or [],
        "blockers": blockers,
    }


def _mb(n: int) -> str:
    return "{:.1f} MB".format(n / 1048576.0)


def _print_pull_set_preflight(
    keys: List[str],
    dest: str,
    pre: Dict[str, Any],
) -> None:
    plan = pre["plan"]
    if pre["complete"]:
        print(
            "  预检体积 : {}（去重后 {} 个文件）".format(
                _mb(pre["need_bytes"]), pre["file_count"]
            )
        )
    else:
        tail = ""
        if pre["unknown_files"]:
            tail = "，{} 个文件体积未解析".format(pre["unknown_files"])
        if pre["conflicts"]:
            tail += "，存在同名冲突"
        print("  预检体积 : 未知（部分体积未解析{}）".format(tail))
    if pre["present_bytes"]:
        print(
            "  已就位   : {}（{} 个文件体积相符，将跳过）".format(
                _mb(pre["present_bytes"]), pre["present_files"]
            )
        )
    if pre["part_files"]:
        print("  续传分片 : {} 个 .part（不计入已就位）".format(pre["part_files"]))
    print(
        "  磁盘余量 : {:.1f} GB @ {}".format(
            pre["disk_free_bytes"] / 1073741824.0, pre["disk_probe_dir"]
        )
    )
    print(
        "  实际写入 : {}{}".format(
            _mb(pre["write_bytes"]), "（严格口径：按全部声明体积）" if pre["strict"] else ""
        )
    )
    fp, vd = plan.get("footprint") or {}, pre["verdict"]
    level = vd.get("level", "unknown")
    line = "  组合判档 : {} 占用 {:.0f} MB / 预算 {:.0f} MB".format(
        _MARK.get(level, "[?]  "),
        float(fp.get("total_mb") or 0.0),
        float(vd.get("budget_mb") or 0.0),
    )
    if vd.get("headroom") is not None:
        line += "（余量 {:+.0f} MB）".format(float(vd["headroom"]))
    print(line)
    if vd.get("reason"):
        print("  判档依据 : {}".format(vd["reason"]))
    if plan.get("duplicate_keys"):
        print("  重复条目 : {}（已去重，不叠加占用）".format("、".join(plan["duplicate_keys"])))
    for c in pre["conflicts"]:
        print(
            "  同名冲突 : {} ← {}（声明体积 {} 不一致）。请分目录下载，"
            "同目录继续会互相覆盖".format(
                c["file"], "、".join(c["keys"]), "/".join(str(s) for s in c["sizes"])
            )
        )
    if pre["hints"]:
        head = pre["hints"][0]
        text = head.get("detail") if isinstance(head, dict) else str(head)
        if text:
            print("  建议     : {}".format(text))


def _do_pull_set(
    keys: List[str],
    dest: str,
    probe: bool,
    force: bool,
    ctx: Optional[int] = None,
    batch: int = 1,
    concurrent: bool = False,
    check_only: bool = False,
    allow_oom: bool = False,
    allow_disk: bool = False,
    strict: bool = False,
    gate: bool = True,
    allow_drift: bool = False,
    checksum: Optional[str] = None,
    repair: bool = False,
    repair_dry: bool = False,
    verify_after: bool = True,
    endpoints: Optional[List[str]] = None,
    failover: bool = True,
) -> int:
    specs: List[Any] = []
    for key in keys:
        spec = _catalog.get(key)
        if probe:
            spec = _catalog.probe_entry(spec)
            _catalog.register(spec, override=True)
        specs.append(spec)

    chain = _endpoint_chain(endpoints, failover)

    gate_res = _gate.check(specs, root=dest, checksum=checksum) if gate else None
    print("下载前预检（组合 {} 条）→ {}".format(len(keys), dest))
    _print_chain(chain)
    if gate_res is not None:
        _print_gate(gate_res)
        if repair and gate_res["level"] == _gate.LEVEL_BLOCK:
            new_gate, why = _repair_gate(gate_res, dest, specs, checksum, repair_dry)
            if why:
                print("  已中止   : {}".format(why))
                return 2
            if new_gate is not None:
                gate_res = new_gate
                _print_gate(gate_res)
    elif repair:
        print("  自动修复 : [--] 已按 --no-gate 跳过核对，没有可依据的指纹结论")
    if gate_res is not None and gate_res["level"] == _gate.LEVEL_BLOCK:
        if not allow_drift:
            print(
                "  已中止   : 未开始下载。账本与本地实测不符，上面的判档数字不可信；"
                "确认账本另有来源加 --allow-drift，本地文件确实坏了加 --repair 归档重下"
            )
            return 2
        print("  强制继续 : 账本与本地实测不符，按 --allow-drift 继续")

    # 修复会挪走坏文件，预检的"已就位/待写入"必须按修复后的落点重算
    pre = pull_set_preflight(
        specs,
        dest,
        ctx_tokens=ctx,
        batch=batch,
        concurrent=concurrent,
        force=force,
        strict=strict,
    )
    _print_pull_set_preflight(keys, dest, pre)

    blockers = pre["blockers"]
    names = {"disk": "磁盘余量不足", "vram": "显存装不下", "conflict": "同名文件冲突"}
    print(
        "  预检结论 : {}".format(
            "、".join(names.get(b, b) for b in blockers) if blockers else "通过"
        )
    )
    if check_only:
        return 0 if not blockers else 2

    # 同名冲突不是"条件不足"，是必然写坏：任何开关都不放行
    if "conflict" in blockers:
        print("  已中止   : 同名文件会互相覆盖，请改 --to 分目录下载")
        return 2
    forced = {"vram": allow_oom, "disk": allow_disk}
    hard = [b for b in blockers if not forced.get(b)]
    if hard:
        flags = [
            "--allow-" + ("oom" if b == "vram" else "disk")
            for b in hard
            if b in ("vram", "disk")
        ]
        print(
            "  已中止   : 未开始下载。确认要在不满足条件的情况下继续，加 {} 重跑".format(
                " / ".join(flags) or "（无可放行开关）"
            )
        )
        return 2

    def _progress(name: str, done: int, total: int) -> None:
        pct = "{:.1f}%".format(done * 100.0 / total) if total else "?"
        sys.stderr.write("\r  {} {} / {} ({})".format(name, done, total or "?", pct))
        sys.stderr.flush()

    total = 0
    written: Dict[str, str] = {}
    served: Dict[str, int] = {}
    failed_keys: List[str] = []
    for spec in specs:
        print("  下载 {}（{}）".format(spec.key, _mb(int(spec.total_size_bytes or 0))))
        res = _failover_download(spec, dest, chain, progress=_progress, force=force)
        sys.stderr.write("\n")
        if not res["ok"]:
            print("  下载失败   : {} ——所有候选端点都没交付出这条：{}".format(
                spec.key, res["error"]))
            failed_keys.append(spec.key)
            continue
        served[res["endpoint"]] = served.get(res["endpoint"], 0) + len(res["paths"])
        for name, path in res["paths"].items():
            print("    {} → {}".format(name, path))
            total += 1
            if path:
                written[name] = path
    if failed_keys:
        print("  已中止核对 : {} 条没下到，组合结论不完整".format(len(failed_keys)))
        return 2
    if verify_after:
        # 整族一次性核对：跨条重名文件只核一次，避免同一份权重被逐个 key 反复读
        def _redownload_set() -> Dict[str, str]:
            again: Dict[str, str] = {}
            for spec in specs:
                got = _failover_download(spec, dest, chain, progress=_progress, force=force)
                sys.stderr.write("\n")
                for name, path in (got.get("paths") or {}).items():
                    if path:
                        again[name] = path
            return again

        sole = ""
        if len(served) == 1:
            sole = list(served)[0]
        elif len(served) > 1:
            print("  端点提示   : 本轮文件来自 {} 个源（{}），内容不符时无法归因到单一源，不记账".format(
                len(served), "、".join(sorted(served))))

        rc = _after_verify(
            written,
            _merge_checksums(specs),
            "set",
            repair=repair,
            redownload=_redownload_set,
            repair_dry=repair_dry,
            endpoint=sole,
            chain=chain,
        )
        if rc:
            print("  完成     : {} 个文件，预检需求 {}".format(total, _mb(pre["need_bytes"])))
            return rc
    else:
        print("  下载后核对 : [--] 已按 --no-verify-after 跳过，落盘内容未核对")
    print("  完成     : {} 个文件，预检需求 {}".format(total, _mb(pre["need_bytes"])))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="tds.registry", description="TDS 模型获取与显存预判")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("hw", help="打印整机画像与保守可用预算")
    p_ep = sub.add_parser("endpoint", help="打印镜像端点并做连通性自检")
    p_ep.add_argument(
        "--health", action="store_true",
        help="打印候选端点链与熔断账本（各源连败次数、熔断原因）",
    )
    p_ep.add_argument(
        "--reset", nargs="?", const="*", default=None, metavar="ENDPOINT",
        help="清熔断账本：不带值清全部，带端点只清那一个",
    )

    p_list = sub.add_parser("list", help="列出目录条目")
    p_list.add_argument("domain", nargs="?", choices=list(_catalog.DOMAINS))

    p_plan = sub.add_parser("plan", help="对单个条目做加载可行性判定")
    p_plan.add_argument("key")
    p_plan.add_argument("--probe", action="store_true", help="先向远端校验并回填体积")
    p_plan.add_argument("--ctx", type=int, default=None, help="上下文长度（覆盖条目默认）")
    p_plan.add_argument("--json", action="store_true", help="以 JSON 输出")
    p_plan.add_argument(
        "--batch", type=int, default=1, help="并发序列数（KV 按此倍数计入，默认 1）"
    )

    p_set = sub.add_parser("set", help="对同时驻留的一组条目做联合判档（工作流级）")
    p_set.add_argument("keys", nargs="+", help="条目 key，如 flux-dev-fp8 t5xxl-fp8 vae-flux")
    p_set.add_argument("--probe", action="store_true", help="先向远端校验并回填体积")
    p_set.add_argument("--ctx", type=int, default=None, help="上下文长度（覆盖条目默认）")
    p_set.add_argument("--json", action="store_true", help="以 JSON 输出")
    p_set.add_argument(
        "--batch", type=int, default=1, help="并发序列数（KV 按此倍数计入，默认 1）"
    )
    p_set.add_argument(
        "--concurrent",
        action="store_true",
        help="多条确实会同时推理（工作区求和）；默认按顺序执行取最大单条",
    )

    p_rank = sub.add_parser("rank", help="按域对候选排序")
    p_rank.add_argument("domain", nargs="?", choices=list(_catalog.DOMAINS))
    p_rank.add_argument("--probe", action="store_true")
    p_rank.add_argument("--ctx", type=int, default=None)
    p_rank.add_argument(
        "--batch", type=int, default=1, help="并发序列数（KV 按此倍数计入，默认 1）"
    )

    p_pull = sub.add_parser("pull", help="下载条目声明的全部文件")
    p_pull.add_argument("key")
    p_pull.add_argument("--to", required=True, help="目标目录")
    p_pull.add_argument("--probe", action="store_true", help="下载前校验并回填体积")
    p_pull.add_argument("--force", action="store_true", help="忽略已存在文件强制重下")
    p_pull.add_argument("--ctx", type=int, default=None, help="上下文长度（覆盖条目默认）")
    p_pull.add_argument(
        "--batch", type=int, default=1, help="并发序列数（KV 按此倍数计入，默认 1）"
    )
    p_pull.add_argument("--check", action="store_true", help="只做下载前预检，不下载")
    p_pull.add_argument(
        "--allow-oom", action="store_true", help="预检判定显存装不下时仍下载"
    )
    p_pull.add_argument(
        "--allow-disk", action="store_true", help="预检判定磁盘余量不足时仍下载"
    )
    p_pull.add_argument(
        "--no-gate", dest="gate", action="store_false",
        help="跳过下载前的账本核对（默认核对，账本与实测不符时中止）",
    )
    p_pull.add_argument(
        "--allow-drift", action="store_true", help="账本与本地实测不符时仍继续下载"
    )
    p_pull.add_argument(
        "--checksum", action="store_true",
        help="尺寸不符时再核内容摘要（抽样），分清账本过期还是本地文件坏了",
    )
    p_pull.add_argument(
        "--checksum-all", action="store_true",
        help="内容摘要全量核对（大权重很慢，建议只在怀疑错版时用）",
    )
    p_pull.add_argument(
        "--repair", action="store_true",
        help="指纹判定本地文件坏了时，自动改名归档为 *.bad-<时间戳> 后重下（不删除）",
    )
    p_pull.add_argument(
        "--repair-dry", dest="repair_dry", action="store_true",
        help="只预览会归档哪些坏文件，不改动磁盘",
    )
    p_pull.add_argument(
        "--verify-after", dest="verify_after", action="store_true", default=True,
        help="下载后全量核对落盘内容（默认开）",
    )
    p_pull.add_argument(
        "--no-verify-after", dest="verify_after", action="store_false",
        help="下载后不核对（只在确认账本未登记摘要、又急着用时使用）",
    )
    p_pull.add_argument(
        "--endpoints", default=None,
        help="候选端点链（逗号分隔，前面的先试）；缺省用环境变量与内置镜像链",
    )
    p_pull.add_argument(
        "--no-failover", dest="failover", action="store_false",
        help="只用首个端点，失败就停（默认逐源换源重试）",
    )

    p_pulls = sub.add_parser(
        "pull-set", help="按整族（组合）下载：先做聚合预检，再逐条下载"
    )
    p_pulls.add_argument("keys", nargs="+", help="条目 key，如 flux-dev-fp8 t5xxl-fp8 vae-flux")
    p_pulls.add_argument("--to", required=True, help="目标目录")
    p_pulls.add_argument("--probe", action="store_true", help="下载前校验并回填体积")
    p_pulls.add_argument("--force", action="store_true", help="忽略已存在文件强制重下")
    p_pulls.add_argument("--ctx", type=int, default=None, help="上下文长度（覆盖条目默认）")
    p_pulls.add_argument(
        "--batch", type=int, default=1, help="并发序列数（KV 按此倍数计入，默认 1）"
    )
    p_pulls.add_argument(
        "--concurrent",
        action="store_true",
        help="多条确实会同时推理（工作区求和）；默认按顺序执行取最大单条",
    )
    p_pulls.add_argument("--check", action="store_true", help="只做聚合预检，不下载")
    p_pulls.add_argument(
        "--allow-oom", action="store_true", help="预检判定显存装不下时仍下载"
    )
    p_pulls.add_argument(
        "--allow-disk", action="store_true", help="预检判定磁盘余量不足时仍下载"
    )
    p_pulls.add_argument(
        "--strict",
        action="store_true",
        help="磁盘按全部声明体积判（默认扣除已就位文件，续传/重跑不被误拦）",
    )
    p_pulls.add_argument(
        "--no-gate", dest="gate", action="store_false",
        help="跳过下载前的账本核对（默认核对，账本与实测不符时中止）",
    )
    p_pulls.add_argument(
        "--allow-drift", action="store_true", help="账本与本地实测不符时仍继续下载"
    )
    p_pulls.add_argument(
        "--checksum", action="store_true",
        help="尺寸不符时再核内容摘要（抽样），分清账本过期还是本地文件坏了",
    )
    p_pulls.add_argument(
        "--checksum-all", action="store_true",
        help="内容摘要全量核对（大权重很慢，建议只在怀疑错版时用）",
    )
    p_pulls.add_argument(
        "--repair", action="store_true",
        help="指纹判定本地文件坏了时，自动改名归档为 *.bad-<时间戳> 后重下（不删除）",
    )
    p_pulls.add_argument(
        "--repair-dry", dest="repair_dry", action="store_true",
        help="只预览会归档哪些坏文件，不改动磁盘",
    )
    p_pulls.add_argument(
        "--verify-after", dest="verify_after", action="store_true", default=True,
        help="整族下载完成后全量核对落盘内容（默认开）",
    )
    p_pulls.add_argument(
        "--no-verify-after", dest="verify_after", action="store_false",
        help="下载后不核对（确认账本未登记摘要时才用）",
    )
    p_pulls.add_argument(
        "--endpoints", default=None,
        help="候选端点链（逗号分隔，前面的先试）；缺省用环境变量与内置镜像链",
    )
    p_pulls.add_argument(
        "--no-failover", dest="failover", action="store_false",
        help="只用首个端点，失败就停（默认逐源换源重试）",
    )

    p_undo = sub.add_parser(
        "repair-undo", help="把 --repair 归档的 *.bad-<时间戳> 改回原名（不覆盖、不删除）"
    )
    p_undo.add_argument("--to", default=None, help="落点目录（缺省用宿主 models 根）")
    p_undo.add_argument("--tag", default=None, help="只回退指定时间戳（如 20261026-101500）")
    p_undo.add_argument("--only", default="", help="只处理文件名含该子串的归档")
    p_undo.add_argument(
        "--dry-run", dest="dry_run", action="store_true", help="只列出会回退哪些文件"
    )

    p_audit = sub.add_parser(
        "audit",
        help="列出 models 下账本认领不到的落盘文件（只读，不删不拦，退出码恒 0）",
    )
    p_audit.add_argument("--to", default=None, help="落点目录（缺省用宿主 models 根）")
    p_audit.add_argument(
        "--limit", type=int, default=200, help="最多显示多少行（默认 200）"
    )
    p_audit.add_argument(
        "--no-archs", dest="with_archs", action="store_false",
        help="不做 config.json 维度指纹消歧（更快，但同名目录会多报散落）",
    )
    p_audit.add_argument("--json", dest="as_json", action="store_true", help="机器可读输出")

    p_dispose = sub.add_parser(
        "dispose",
        help="把审计出的未登记落盘批量移入隔离区（默认只出计划，--apply --yes 才动盘）",
    )
    p_dispose.add_argument("--to", default=None, help="落点目录（缺省用宿主 models 根）")
    p_dispose.add_argument(
        "--kind", action="append", default=None,
        help="处置类别，可重复：unregistered / stranded / partial / empty"
             "（必须显式指定；archived 不在此列，用 repair-undo）",
    )
    p_dispose.add_argument(
        "--dir", action="append", default=None,
        help="只处置这些相对目录（前缀匹配，可重复），用于把大清单拆批",
    )
    p_dispose.add_argument(
        "--min-mb", dest="min_mb", type=float, default=0.0,
        help="只处置不小于该体积的组（MB），先清大头用",
    )
    p_dispose.add_argument("--limit", type=int, default=1000, help="审计行数上限（默认 1000）")
    p_dispose.add_argument(
        "--max-files", dest="max_files", type=int, default=_dispose.MAX_FILES,
        help="单批文件数上限（默认 {}，超限拒绝执行）".format(_dispose.MAX_FILES),
    )
    p_dispose.add_argument(
        "--max-gb", dest="max_gb", type=float,
        default=_dispose.MAX_BYTES / float(1024 ** 3),
        help="单批体积上限 GB（默认 {}，超限拒绝执行）".format(
            _dispose.MAX_BYTES // (1024 ** 3)),
    )
    p_dispose.add_argument(
        "--batch", default=None,
        help="隔离批次名（默认按时间生成）；--restore 时指定要还原的批次",
    )
    p_dispose.add_argument(
        "--plan-id", dest="plan_id", default="",
        help="dry-run 打印的计划指纹；与实际清单不一致即拒绝执行",
    )
    p_dispose.add_argument(
        "--apply", action="store_true", help="真的移动文件（必须同时给 --yes）",
    )
    p_dispose.add_argument(
        "--yes", action="store_true", help="二次确认：不说 --yes 一律按 dry-run 处理",
    )
    p_dispose.add_argument(
        "--skip-traced", dest="skip_traced", action="store_true",
        help="先反查来源，把能自证身份（identity/hf_repo/ledger_family）的文件摘出批次、"
             "只列待确认（E57；未查清的也不动）",
    )
    p_dispose.add_argument(
        "--trace-limit", dest="trace_limit", type=int, default=_dispose.TRACE_LIMIT,
        help="本轮最多反查多少个文件（默认 {}，按体积从大到小花预算，"
             "超出者标为未查清、不进批次）".format(_dispose.TRACE_LIMIT),
    )
    p_dispose.add_argument(
        "--include-last-copy", dest="include_last_copy", action="store_true",
        help="允许处置本地唯一副本（默认拦下）：refs/main 所指提交里已无同名文件，"
             "删了重下补不回来；加了这一项才会进批次，且执行时仍需它再次表态（E66）",
    )
    p_dispose.add_argument(
        "--allow", dest="allow", action="append", default=None,
        help="逐份放行本地唯一副本：给具体文件的相对路径（如 \"unet/x.safetensors\"，"
             "也接受绝对路径/反斜杠/只写文件名），可重复；只放开点过名的这几份（E68）",
    )
    p_dispose.add_argument(
        "--allow-file", dest="allow_file", default=None,
        help="从文件读点名清单（每行一个路径，# 开头为注释），与 --allow 叠加",
    )
    p_dispose.add_argument(
        "--restore", action="store_true", help="反向操作：把隔离区文件按原路径移回（不覆盖）",
    )
    p_dispose.add_argument("--json", dest="json", action="store_true", help="机器可读输出")

    p_prov = sub.add_parser(
        "provenance",
        help="反查未登记落盘的来源证据（只读，不给结论就明说判不了，退出码恒 0）",
    )
    p_prov.add_argument("--to", default=None, help="落点目录（缺省用宿主 models 根）")
    p_prov.add_argument(
        "--rel", action="append", default=None,
        help="相对 models 根的路径，可重复（如 --rel \"unet/x.safetensors\"）；"
             "也支持 --rel unet --rel x.safetensors 这种目录+文件名拆写",
    )
    p_prov.add_argument(
        "--log", dest="log_path", default=None,
        help="指定宿主日志路径（缺省自动找 user/comfyui.log）",
    )
    p_prov.add_argument(
        "--no-embedded", dest="with_embedded", action="store_false",
        help="不读权重头部元数据（更快，但会丢掉最强的自证证据）",
    )
    p_prov.add_argument("--limit", type=int, default=50, help="最多反查多少个文件（默认 50）")
    p_prov.add_argument("--json", dest="as_json", action="store_true", help="机器可读输出")

    p_sizes = sub.add_parser(
        "sizes",
        help="账本字节数补齐：把缺 sizes 的条目按远端清单核对后写入体积缓存（不碰本地文件）",
    )
    p_sizes.add_argument(
        "--key", action="append", default=None, help="只处理这些条目 key，可重复",
    )
    p_sizes.add_argument(
        "--probe", action="store_true",
        help="真正联网核对并写入缓存（缺省只列出缺体积的条目）",
    )
    p_sizes.add_argument(
        "--dry-run", dest="dry_run", action="store_true", help="--probe 时只比对、不写盘",
    )
    p_sizes.add_argument("--endpoint", default=None, help="镜像端点（缺省按解析链取）")
    p_sizes.add_argument("--json", dest="as_json", action="store_true", help="机器可读输出")

    p_intake = sub.add_parser(
        "intake",
        help="下载意图登记（E62）：查看/补登记/清理，不碰任何权重文件",
    )
    p_intake.add_argument(
        "--add", action="append", default=None, metavar="FILE",
        help="登记一次下载（文件名，可重复）；必须同时给 --repo",
    )
    p_intake.add_argument("--repo", default=None, help="来源仓库（org/name）")
    p_intake.add_argument(
        "--size", action="append", default=None, metavar="FILE=BYTES",
        help="登记时一并记下体积（有体积才能成为硬证据）",
    )
    p_intake.add_argument(
        "--prune", action="store_true", help="清理过期登记（超过有效期）",
    )
    p_intake.add_argument(
        "--include-expired", dest="include_expired", action="store_true",
        help="列表时包含已过期登记",
    )
    p_intake.add_argument("--limit", type=int, default=50, help="最多列多少条（默认 50）")
    p_intake.add_argument("--json", dest="as_json", action="store_true", help="机器可读输出")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "hw":
            return _print_hw()
        if args.cmd == "endpoint":
            return _print_endpoint(health=args.health, reset=args.reset)
        if args.cmd == "list":
            return _print_list(args.domain)
        if args.cmd == "plan":
            return _print_plan(args.key, args.probe, args.ctx, args.json, args.batch)
        if args.cmd == "set":
            return _print_set(
                args.keys, args.probe, args.ctx, args.json, args.batch, args.concurrent
            )
        if args.cmd == "rank":
            return _print_rank(args.domain, args.probe, args.ctx, args.batch)
        if args.cmd == "repair-undo":
            return _do_repair_undo(args.to, args.tag, args.only, args.dry_run)
        if args.cmd == "audit":
            return _print_audit(
                _audit.audit(
                    to=args.to, limit=args.limit, with_archs=args.with_archs
                ),
                as_json=args.as_json,
            )
        if args.cmd == "dispose":
            return _do_dispose(args)
        if args.cmd == "provenance":
            return _do_provenance(args)
        if args.cmd == "sizes":
            return _print_sizes(
                args.key, args.endpoint, args.dry_run, args.as_json, args.probe
            )
        if args.cmd == "intake":
            return _print_intake(args)
        if args.cmd == "pull":
            return _do_pull(
                args.key,
                args.to,
                args.probe,
                args.force,
                ctx=args.ctx,
                batch=args.batch,
                check_only=args.check,
                allow_oom=args.allow_oom,
                allow_disk=args.allow_disk,
                gate=args.gate,
                allow_drift=args.allow_drift,
                checksum=_checksum_mode(args),
                repair=args.repair,
                repair_dry=args.repair_dry,
                verify_after=getattr(args, "verify_after", True),
                endpoints=_split_endpoints(args.endpoints),
                failover=getattr(args, "failover", True),
            )
        if args.cmd == "pull-set":
            return _do_pull_set(
                args.keys,
                args.to,
                args.probe,
                args.force,
                ctx=args.ctx,
                batch=args.batch,
                concurrent=args.concurrent,
                check_only=args.check,
                allow_oom=args.allow_oom,
                allow_disk=args.allow_disk,
                strict=args.strict,
                gate=args.gate,
                allow_drift=args.allow_drift,
                checksum=_checksum_mode(args),
                repair=args.repair,
                repair_dry=args.repair_dry,
                verify_after=getattr(args, "verify_after", True),
                endpoints=_split_endpoints(args.endpoints),
                failover=getattr(args, "failover", True),
            )
    except Exception as exc:  # CLI 兜底：异常转为可读错误
        print("错误：{}".format(exc), file=sys.stderr)
        return 1
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

