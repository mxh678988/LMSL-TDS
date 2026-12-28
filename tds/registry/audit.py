# -*- coding: utf-8 -*-
"""E53：未登记落盘审计——把"宿主下载按钮拦不住"的后果变成可见。

E43~E52 把下载**之前**（漂移闸）、**之后**（内容核对）、**界面**（只读视图 + 块级进度）
都补齐了，但整条链条有一个绕不过去的入口边界：ComfyUI 宿主的原生下载按钮不调用任何
节点函数，``custom_node`` 无法 hook（E45/E46 已反复确认，别再去 grep ``/prefetch``——
那玩意儿是显存/KV 预取，跟模型下载无关）。

于是所有"从宿主按钮 / 手动拷贝 / 第三方管理器"落盘的权重，都处在证据链之外：它们不
在账本的 ``entries`` 里，快照体积对不上，面板上也永远看不到——**看不见的东西，核对能
力再强也够不着**。E53 不再幻想拦截，改为承认现实后做**事后可见化**：把 ``models`` 目录
里"没有任何账本条目认领"的权重文件揪出来，明确标成"来源不明 / 无证据"，并给出唯一正
确的处置方向（登记进账本，或由用户自行清理）。

设计取舍：

* **只读，绝不删、绝不改**。审计报告是给人看的清单，不是清理器。任何自动删除都会把
  "来源不明的权重"变成"来源不明且已消失的用户资产"；
* **不参与闸裁决**。orphan 只说明"这文件没人记账"，不代表本次下载会出错；拿它去拦
  ``pull`` 会让闸变成新故障源（E43 的底线）；
* **认领表复用 drift**。某文件是否被账本认领，判据只有一条：它出现在某条目的声明文件
  列表里，且该条目在**同一目录**内被 ``drift`` 命中。自己另写一套匹配逻辑必然与闸的
  结论打架；
* **中间态单列**。``.part`` / ``.crdownload`` 这类后缀说明下载正在进行或已崩溃，处置
  方向与"多出来一个完整权重"完全不同，混在一起会误导。
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import catalog as catalog_mod
from . import drift as drift_mod
from . import selftest as sf

__all__ = [
    "KIND_UNREGISTERED",
    "KIND_STRANDED",
    "KIND_PARTIAL",
    "KIND_EMPTY",
    "KIND_ARCHIVED",
    "PARTIAL_SUFFIXES",
    "QUARANTINE_DIR",
    "audit",
    "summarize",
]

#: 盘上有权重文件，但账本里没有任何条目认领（宿主按钮 / 手动拷贝 / 第三方管理器）
KIND_UNREGISTERED = "unregistered"
#: 文件名对得上某条目声明，但所在目录没被该条目认领（下到一半、被挪动、目录层级不对）
KIND_STRANDED = "stranded"
#: 下载中间态文件（浏览器/下载器留下的半成品）
KIND_PARTIAL = "partial"
#: 0 字节的权重文件：几乎必然是中断的下载
KIND_EMPTY = "empty"
#: ``pull --repair`` 归档的 ``*.bad-<时间戳>``，是刻意保留的备份，不算孤儿
KIND_ARCHIVED = "archived"

#: 下载中间态后缀（小写比较）。命中即判 :data:`KIND_PARTIAL`。
PARTIAL_SUFFIXES: Tuple[str, ...] = (
    ".part",
    ".partial",
    ".tmp",
    ".temp",
    ".download",
    ".downloading",
    ".incomplete",
    ".crdownload",
    ".aria2",
    ".td",
    ".td.cfg",
    ".!qb",
    ".bt.tmp",
    ".bc!",
    ".opdownload",
)

#: 归档标记：``x.safetensors.bad-20261026-101500``
_ARCHIVE_MARK = ".bad-"

#: 隔离区目录名（E54 处置落点，位于 ``models`` 根下）。审计必须整体跳过它：否则
#: "处置来源不明"这个动作本身就会制造出一批新的"来源不明"，越清理越乱。
#: 单独统计成 ``quarantined_files`` / ``quarantined_mb``，只作信息展示，不入孤儿分母。
QUARANTINE_DIR = "_tds_quarantine"

#: 隔离批次清单文件名（E54 写、E53 统计时排除）：它不是被处置的用户资产
_QUARANTINE_MANIFEST = "manifest.json"

#: 这些状态说明条目**在本地被命中过**，其 ``matched_dir`` 就是认领目录。
#: 注意 ``matched_dir == ""`` 表示命中 ``models`` 根本身，是合法值——不能用
#: ``if not rel`` 过滤，否则根目录下的权重会被整体误判成孤儿。
_CLAIM_STATUSES = frozenset({
    drift_mod.STATUS_OK,
    drift_mod.STATUS_SIZE_MISMATCH,
    drift_mod.STATUS_INCOMPLETE,
    drift_mod.STATUS_AMBIGUOUS,
})

_ADVICE: Dict[str, str] = {
    KIND_UNREGISTERED: "账本里没有这条：来源不明、无体积/哈希证据。要么登记进账本，要么由你自行决定去留",
    KIND_STRANDED: "文件名在账本里，但没跟同条目的其它文件凑在同一目录：多半是下到一半或被挪过位置",
    KIND_PARTIAL: "疑似下载中间态：下载可能仍在进行，也可能已中断。确认进程已停再处置",
    KIND_EMPTY: "0 字节权重：几乎必然是中断的下载，从未写进任何数据",
    KIND_ARCHIVED: "repair 归档的坏文件备份（repair-undo 可还原），刻意保留，不算孤儿",
}

_PARTIAL_SET = frozenset(PARTIAL_SUFFIXES)


def _mb(value: Any) -> float:
    try:
        return round(float(value or 0) / (1024.0 * 1024.0), 1)
    except (TypeError, ValueError):
        return 0.0


def _classify(name: str) -> Tuple[str, str]:
    """按文件名判类别。返回 ``(后缀类别, 去掉中间态后缀后的基名)``。

    后缀类别只有 ``partial`` / ``weight`` / ``other`` 三种；基名用于 subsequent
    的"是不是权重"判断——``model.safetensors.part`` 是半成品权重，而不是普通临时文件。
    """
    low = name.lower()
    for suf in PARTIAL_SUFFIXES:
        if low.endswith(suf):
            return "partial", name[: -len(suf)]
    if low.endswith(tuple(e.lower() for e in sf.EXTS)):
        return "weight", name
    return "other", name


def _is_weight(name: str) -> bool:
    return _classify(name)[1].lower().endswith(tuple(e.lower() for e in sf.EXTS))


def _group_key(name: str) -> str:
    """同一模型的分片归成一行，避免 5 个分片列 5 条。"""
    try:
        from .local_scan import shard_group
    except Exception:  # pragma: no cover —— 兜底：拿不到就按整名当一组
        return name
    shard = shard_group(name)
    return shard[0] if shard else name


def _name_hints(specs: Iterable[Any]) -> Dict[str, str]:
    """``{声明文件名: 首个引用它的条目 key}``，用于给孤儿找"疑似归属"。"""
    hints: Dict[str, str] = {}
    for spec in specs:
        key = str(getattr(spec, "key", "") or "")
        for raw in getattr(spec, "files", ()) or ():
            name = str(raw)
            if name and name not in hints:
                hints[name] = key
    return hints


def audit(
    to: Optional[str] = None,
    catalog: Optional[Dict[str, Any]] = None,
    limit: int = 200,
    with_archs: bool = True,
) -> Dict[str, Any]:
    """审计 ``models`` 根目录，列出"账本没有认领"的落盘文件。

    Parameters
    ----------
    to:
        ``models`` 根目录；缺省按安装位置反推。目录不存在时 ``available=False``，
        **不抛异常**（面板/接口调用方不该因路径问题拿到 500）。
    limit:
        最多返回多少行（分片归并后），防止超大仓库把响应撑爆；``truncated`` 会标出。
    with_archs:
        是否用 ``config.json`` 维度指纹消歧同名目录。关掉会多报 ``stranded``。

    Returns
    -------
    dict
        ``orphans`` 为行列表（按体积降序），每行含 ``kind`` / ``dir`` / ``files`` /
        ``bytes`` / ``advice`` / ``hint_key``。``level`` 恒为 ``pass``/``warn``——
        审计只提示，**不拦下载**。
    """
    started = time.monotonic()
    root = to if to is not None else sf.default_models_root()
    base: Dict[str, Any] = {
        "available": False,
        "root": root,
        "level": "pass",
        "orphans": [],
        "counts": {k: 0 for k in (KIND_UNREGISTERED, KIND_STRANDED, KIND_PARTIAL,
                                  KIND_EMPTY, KIND_ARCHIVED)},
        "bytes": {k: 0 for k in (KIND_UNREGISTERED, KIND_STRANDED, KIND_PARTIAL,
                                 KIND_EMPTY, KIND_ARCHIVED)},
        "scanned_files": 0,
        "scanned_mb": 0.0,
        "claimed_files": 0,
        "quarantined_files": 0,
        "quarantined_mb": 0.0,
        "truncated": False,
        "advice": "",
        "reason": "",
        "warnings": [],
        "elapsed_s": 0.0,
    }

    if not root or not os.path.isdir(root):
        base["reason"] = "落点目录不存在或不可读，无从审计"
        base["elapsed_s"] = round(time.monotonic() - started, 3)
        return base

    try:
        index = drift_mod.index_local(root)
    except Exception as exc:  # noqa: BLE001
        base["reason"] = "本地索引建立失败：{}".format(exc)
        base["elapsed_s"] = round(time.monotonic() - started, 3)
        return base

    specs = list(
        (catalog if catalog is not None else catalog_mod.load_catalog()).values()
    )
    archs = None
    if with_archs:
        try:
            archs = drift_mod.index_archs(root)
        except Exception:  # noqa: BLE001
            archs = None
    claimed: Dict[Tuple[str, str], str] = {}
    try:
        reports = drift_mod.scan(specs, index, include_not_present=True, archs=archs)
        by_key = {str(getattr(s, "key", "") or ""): s for s in specs}
        for report in reports:
            if str(report.status or "") not in _CLAIM_STATUSES:
                continue
            rel = str(report.matched_dir or "")
            spec = by_key.get(str(report.key or ""))
            if spec is None:
                continue
            for raw in getattr(spec, "files", ()) or ():
                claimed[(rel, str(raw))] = str(report.key)
    except Exception as exc:  # noqa: BLE001
        base["warnings"].append("账本认领表建立失败（已降级为不判归属）：{}".format(exc))

    hints = _name_hints(specs)
    scanned_files = 0
    scanned_bytes = 0
    claimed_files = 0
    quarantined_files = 0
    quarantined_bytes = 0
    groups: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    for rel, bucket in index.items():
        if rel == QUARANTINE_DIR or rel.startswith(QUARANTINE_DIR + "/"):
            # 隔离区整体跳过（见 QUARANTINE_DIR 注释）；只单独计数供界面显示
            for qname, qsize in bucket.items():
                if qname.lower() == _QUARANTINE_MANIFEST:
                    continue
                quarantined_files += 1
                quarantined_bytes += int(qsize or 0)
            continue
        for name, size in bucket.items():
            scanned_files += 1
            scanned_bytes += int(size or 0)
            if (rel, name) in claimed:
                claimed_files += 1
                continue

            category, stem = _classify(name)
            weight_like = stem.lower().endswith(tuple(e.lower() for e in sf.EXTS))
            # ``x.safetensors.bad-20261026-101500``：repair 归档的名字整体不再以权重后缀
            # 结尾，必须在"不是权重就跳过"之前先认出来，否则这些刻意保留的备份会凭空消失。
            archived = _ARCHIVE_MARK in name.lower() and _is_weight(
                name.lower().split(_ARCHIVE_MARK)[0]
            )
            if category != "partial" and not weight_like and not archived:
                # 配置、图片、README 之类：既不是权重也不是半成品，不归审计管
                continue
            if archived:
                kind = KIND_ARCHIVED
            elif category == "partial":
                kind = KIND_PARTIAL
            elif int(size or 0) <= 0:
                kind = KIND_EMPTY
            elif name in hints:
                kind = KIND_STRANDED
            else:
                kind = KIND_UNREGISTERED

            if kind == KIND_ARCHIVED:
                # 归档备份按文件计一行即可，不并入分片组
                gkey = (kind, rel, name)
            else:
                gkey = (kind, rel, _group_key(name))
            row = groups.get(gkey)
            if row is None:
                row = {
                    "kind": kind,
                    "dir": rel or ".",
                    "files": [],
                    "bytes": 0,
                    "ext": os.path.splitext(stem)[1].lower(),
                    "advice": _ADVICE.get(kind, ""),
                    "hint_key": hints.get(stem) or hints.get(name) or "",
                }
                groups[gkey] = row
            row["files"].append(name)
            row["bytes"] += int(size or 0)

    rows = sorted(groups.values(), key=lambda r: (-int(r["bytes"]), r["dir"], r["kind"]))
    for row in rows:
        row["files"].sort()
        row["file_count"] = len(row["files"])
        row["mb"] = _mb(row["bytes"])
        row["dir"] = row["dir"]

    counts = base["counts"]
    byts = base["bytes"]
    for row in rows:
        kind = row["kind"]
        if kind in counts:
            counts[kind] += 1
            byts[kind] += int(row["bytes"])

    truncated = len(rows) > max(1, int(limit))
    visible = rows[: max(1, int(limit))]

    base.update({
        "available": True,
        "orphans": visible,
        "scanned_files": scanned_files,
        "scanned_mb": _mb(scanned_bytes),
        "claimed_files": claimed_files,
        "quarantined_files": quarantined_files,
        "quarantined_mb": _mb(quarantined_bytes),
        "truncated": truncated,
        "elapsed_s": round(time.monotonic() - started, 3),
    })
    base["level"] = "warn" if any(
        counts[k] for k in (KIND_UNREGISTERED, KIND_STRANDED, KIND_PARTIAL, KIND_EMPTY)
    ) else "pass"
    base["advice"] = summarize(base)["advice"]
    return base


def summarize(report: Dict[str, Any]) -> Dict[str, Any]:
    """把审计结果压成一句人话，供面板/CLI 直接显示。"""
    counts = dict(report.get("counts") or {})
    bytes_ = dict(report.get("bytes") or {})
    if not report.get("available"):
        return {
            "level": "pass",
            "advice": report.get("reason") or "未审计",
            "counts": counts,
        }
    parts: List[str] = []
    if counts.get(KIND_UNREGISTERED):
        parts.append("{} 份来源不明的权重（{} MB）".format(
            counts[KIND_UNREGISTERED], _mb(bytes_.get(KIND_UNREGISTERED))))
    if counts.get(KIND_STRANDED):
        parts.append("{} 处散落".format(counts[KIND_STRANDED]))
    if counts.get(KIND_PARTIAL):
        parts.append("{} 个下载中间态".format(counts[KIND_PARTIAL]))
    if counts.get(KIND_EMPTY):
        parts.append("{} 个 0 字节权重".format(counts[KIND_EMPTY]))
    # 隔离区不算孤儿，但要让人知道"处置过的东西还在盘上、可以还原"
    qfiles = int(report.get("quarantined_files") or 0)
    qsuffix = (
        "；隔离区另有 {} 个已处置文件（{} MB），dispose --restore 可还原".format(
            qfiles, _mb(report.get("quarantined_mb")))
        if qfiles else ""
    )
    if not parts:
        advice = "盘上没有账本认领不到的东西：{} 个文件全部有账".format(
            int(report.get("scanned_files") or 0)
        )
        return {"level": "pass", "advice": advice + qsuffix, "counts": counts}
    return {
        "level": "warn",
        "advice": "发现 " + "、".join(parts) + "；审计只提示不拦下载，处置由你决定" + qsuffix,
        "counts": counts,
    }
