# -*- coding: utf-8 -*-
"""E37：账本体积快照与本地真实文件的漂移核对。

E36 把体积固化进了 ``builtin_catalog.json``，但固化出来的是**快照**：上游重打包、
量化重出、分片数变化之后，账本里的数字就悄悄过期了。过期本身不致命——致命的是
判断依据是陈旧的却依然给出确定档位（``size_complete`` 仍为 True，无法感知本地文件
已经变了）。

本模块只做**离线只读**核对，不联网、不写库：

* 输入：目录索引 ``{相对目录: {文件名: 字节数}}``（由 :func:`index_local` 扫描得到）
* 输出：逐条目 :class:`DriftReport`，状态见 ``STATUS_*``

为什么按"目录"而不是按"文件名"匹配：LLM 分片名（``model-00001-of-00004.safetensors``）
在不同模型目录里完全重名，只按文件名索引会把 qwen2.5-7b 的片子匹配到 14b 的条目上，
得到"体积一致"的假结论。因此只有在**同一目录内**凑齐条目声明的全部文件，才算命中。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

#: 本地文件与登记体积一致
STATUS_OK = "ok"
#: 文件齐全但字节数对不上（上游换了权重 / 换了量化 / 重打包）
STATUS_SIZE_MISMATCH = "size_mismatch"
#: 只找到部分文件（下载不全 / 分片缺失）
STATUS_INCOMPLETE = "incomplete_local"
#: 本地完全没有该模型
STATUS_NOT_PRESENT = "not_present"
#: 条目没有可核对的快照（无 sizes，或 files 仍是通配符）
STATUS_NO_SNAPSHOT = "no_snapshot"
#: 多个目录都凑齐了声明文件且体积互相不一致，无法判定该信哪个
STATUS_AMBIGUOUS = "ambiguous"
#: 本地有同名文件，但所在目录的 config.json 维度与之不符（同名不同模型）
STATUS_NAME_CLASH = "name_clash"

#: 会让账本给出"确定但错误"结论的状态：必须让调用方失败
ERROR_STATUSES = (STATUS_SIZE_MISMATCH, STATUS_AMBIGUOUS)
#: 不影响账本自洽、但需要人看一眼的状态
WARN_STATUSES = (STATUS_INCOMPLETE, STATUS_NO_SNAPSHOT, STATUS_NAME_CLASH)

_WILDCARDS = ("*", "?", "[", "]")


@dataclass(frozen=True)
class DriftReport:
    """单条 catalog 条目的漂移核对结果。"""

    key: str
    status: str
    matched_dir: str = ""
    expected_bytes: int = 0
    actual_bytes: int = 0
    deltas: Tuple[Tuple[str, int, int], ...] = field(default_factory=tuple)
    missing: Tuple[str, ...] = field(default_factory=tuple)
    candidates: Tuple[str, ...] = field(default_factory=tuple)
    detail: str = ""

    @property
    def is_error(self) -> bool:
        return self.status in ERROR_STATUSES

    @property
    def is_warn(self) -> bool:
        return self.status in WARN_STATUSES

    @property
    def diff_bytes(self) -> int:
        return int(self.actual_bytes) - int(self.expected_bytes)

    @property
    def diff_ratio(self) -> float:
        if not self.expected_bytes:
            return 0.0
        return self.diff_bytes / float(self.expected_bytes)

    def to_dict(self) -> Dict[str, object]:
        return {
            "key": self.key,
            "status": self.status,
            "matched_dir": self.matched_dir,
            "expected_bytes": self.expected_bytes,
            "actual_bytes": self.actual_bytes,
            "diff_bytes": self.diff_bytes,
            "diff_ratio": round(self.diff_ratio, 6),
            "deltas": [list(d) for d in self.deltas],
            "missing": list(self.missing),
            "candidates": list(self.candidates),
            "detail": self.detail,
        }


def _is_wildcard(name: str) -> bool:
    return any(ch in name for ch in _WILDCARDS)


#: (ModelSpec 字段, config.json 字段)。E36 已把左侧固化进库，这里正好当"目录指纹"用。
ARCH_FINGERPRINT = (
    ("layers", "num_hidden_layers"),
    ("hidden_size", "hidden_size"),
    ("heads", "num_attention_heads"),
    ("kv_heads", "num_key_value_heads"),
    ("vocab_size", "vocab_size"),
)


def read_config_arch(config_path: str) -> Dict[str, int]:
    """从本地 ``config.json`` 抽出可核对维度；读不到就返回空 dict（不猜）。"""
    try:
        with open(config_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    # 多模态仓库常把语言模型参数藏在 text_config / llm_config 里
    for wrap in ("text_config", "llm_config", "language_config"):
        inner = raw.get(wrap)
        if isinstance(inner, dict) and inner.get("hidden_size"):
            raw = inner
            break
    out: Dict[str, int] = {}
    for spec_field, cfg_field in ARCH_FINGERPRINT:
        val = raw.get(cfg_field)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        if int(val) > 0:
            out[spec_field] = int(val)
    return out


def index_archs(root: str) -> Dict[str, Dict[str, int]]:
    """扫 ``root`` 下每个目录的 ``config.json``，返回 ``{相对目录: 维度指纹}``。"""
    out: Dict[str, Dict[str, int]] = {}
    if not root or not os.path.isdir(root):
        return out
    for dirpath, _dirnames, filenames in os.walk(root):
        if "config.json" not in filenames:
            continue
        rel = os.path.relpath(dirpath, root).replace("\\", "/")
        if rel == ".":
            rel = ""
        arch = read_config_arch(os.path.join(dirpath, "config.json"))
        if arch:
            out[rel] = arch
    return out


def arch_conflicts(spec, arch: Mapping[str, int]) -> List[str]:
    """比对目录指纹与条目维度，返回**冲突**字段；两侧都有值且不等才算冲突。"""
    if not arch:
        return []
    bad: List[str] = []
    for field_name in arch:
        want = int(getattr(spec, field_name, 0) or 0)
        got = int(arch[field_name])
        if want and want != got:
            bad.append("{} 期望 {} 实测 {}".format(field_name, want, got))
    return bad


def index_local(root: str, exts: Sequence[str] = ()) -> Dict[str, Dict[str, int]]:
    """扫描 ``root``，返回 ``{相对目录(正斜杠): {文件名: 字节数}}``。

    ``exts`` 为空表示收录全部文件；给出时按后缀过滤（大小写不敏感）。
    目录层级只作为分组的键，不做裁剪——同名文件在不同子目录各归各的组。
    """
    index: Dict[str, Dict[str, int]] = {}
    if not root or not os.path.isdir(root):
        return index
    lowered = tuple(e.lower() for e in exts)
    for dirpath, _dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root).replace("\\", "/")
        if rel == ".":
            rel = ""
        bucket: Dict[str, int] = {}
        for name in filenames:
            if lowered and os.path.splitext(name)[1].lower() not in lowered:
                continue
            full = os.path.join(dirpath, name)
            try:
                bucket[name] = int(os.path.getsize(full))
            except OSError:
                # 读不到大小（权限/竞态删除）就当没这个文件，绝不按 0 记。
                continue
        if bucket:
            index[rel] = bucket
    return index


def check_spec(
    spec,
    index: Mapping[str, Mapping[str, int]],
    tol: float = 0.0,
    archs: Mapping[str, Mapping[str, int]] | None = None,
) -> DriftReport:
    """核对单条条目。

    ``tol`` 为相对容差（0 表示严格相等），用于容忍个别平台/工具链对同一权重写出
    极小的元数据差异；默认严格，因为"差 1 字节"在本机从未出现过，一旦出现就值得看。

    ``archs`` 为 ``{相对目录: config.json 维度指纹}``（见 :func:`index_archs`）：
    给出时，会剔除**同名但维度不符**的目录。没有这一步，``model-00001-of-00002``
    这种通用分片名会把 gemma-3-4b 的权重算成 qwen2.5-3b 的体积，报出 +39% 的假漂移。
    """
    key = getattr(spec, "key", "")
    files = tuple(str(f) for f in (getattr(spec, "files", ()) or ()))
    sizes = dict(getattr(spec, "sizes", {}) or {})

    if not files:
        return DriftReport(key, STATUS_NO_SNAPSHOT, detail="条目未声明任何文件")
    if any(_is_wildcard(name) for name in files):
        return DriftReport(
            key, STATUS_NO_SNAPSHOT,
            detail="files 仍是通配符（体积无法核对，请重跑 tools/e36_backfill.py --write）",
        )
    absent = [name for name in files if not sizes.get(name)]
    if absent:
        return DriftReport(
            key, STATUS_NO_SNAPSHOT,
            missing=tuple(absent),
            detail="{} 个文件没有登记体积".format(len(absent)),
        )

    expected_bytes = int(sum(int(sizes[name]) for name in files))
    archs = archs or {}

    # 1) 先按"同目录凑齐声明文件"找候选，再用 config.json 维度剔除同名不同模型
    full_hits: List[str] = []
    best_dir = ""
    best_count = 0
    clashes: List[str] = []
    for rel, bucket in index.items():
        hit = sum(1 for name in files if name in bucket)
        if hit == 0:
            continue
        bad = arch_conflicts(spec, archs.get(rel) or {})
        if bad:
            if hit == len(files):
                clashes.append("{}（{}）".format(rel or "<根>", "；".join(bad)))
            continue
        if hit > best_count:
            best_dir, best_count = rel, hit
        if hit == len(files):
            full_hits.append(rel)

    # 2) 所有凑齐的目录都被指纹否掉、且没有别的候选：本地这份文件是别的模型
    if not full_hits and not best_count and clashes:
        return DriftReport(
            key, STATUS_NAME_CLASH,
            expected_bytes=expected_bytes,
            candidates=tuple(clashes),
            detail="本地同名文件属于其它模型，本条目实际未就位",
        )

    if len(full_hits) > 1:
        # 多个目录都完整命中：只有体积全都对得上时才可以说"没问题"，否则无法判定。
        graded = []
        for rel in full_hits:
            bucket = index[rel]
            total = sum(int(bucket[name]) for name in files)
            deltas = tuple(
                (name, int(sizes[name]), int(bucket[name]))
                for name in files
                if not _close(int(sizes[name]), int(bucket[name]), tol)
            )
            graded.append((deltas, rel, total))
        clean = [g for g in graded if not g[0]]
        if clean:
            _deltas, rel, total = clean[0]
            return DriftReport(
                key, STATUS_OK, matched_dir=rel,
                expected_bytes=expected_bytes, actual_bytes=total,
                candidates=tuple(full_hits),
                detail="{} 个目录同时命中且体积一致（重名副本）".format(len(full_hits)),
            )
        _deltas, rel, total = graded[0]
        return DriftReport(
            key, STATUS_AMBIGUOUS, matched_dir=rel,
            expected_bytes=expected_bytes, actual_bytes=total,
            candidates=tuple(full_hits),
            detail="{} 个目录都凑齐了声明文件但体积互相不一致".format(len(full_hits)),
        )

    if full_hits:
        rel = full_hits[0]
        bucket = index[rel]
        deltas = tuple(
            (name, int(sizes[name]), int(bucket[name]))
            for name in files
            if not _close(int(sizes[name]), int(bucket[name]), tol)
        )
        total = sum(int(bucket[name]) for name in files)
        if not deltas:
            return DriftReport(
                key, STATUS_OK, matched_dir=rel,
                expected_bytes=expected_bytes, actual_bytes=total,
            )
        return DriftReport(
            key, STATUS_SIZE_MISMATCH, matched_dir=rel,
            expected_bytes=expected_bytes, actual_bytes=total, deltas=deltas,
        )

    if best_count == 0:
        return DriftReport(
            key, STATUS_NOT_PRESENT,
            expected_bytes=expected_bytes,
            detail="本地未下载",
        )

    bucket = index[best_dir]
    missing = tuple(name for name in files if name not in bucket)
    present = [name for name in files if name in bucket]
    actual = sum(int(bucket[name]) for name in present)
    expect_partial = sum(int(sizes[name]) for name in present)
    return DriftReport(
        key, STATUS_INCOMPLETE, matched_dir=best_dir,
        expected_bytes=expected_bytes, actual_bytes=actual,
        missing=missing,
        detail="命中 {}/{} 个文件（已到 {} MB，全量应 {} MB）".format(
            len(present), len(files),
            round(actual / 1024.0 / 1024.0, 1),
            round(expect_partial / 1024.0 / 1024.0, 1),
        ),
    )


def _close(expected: int, actual: int, tol: float) -> bool:
    if expected == actual:
        return True
    if tol <= 0:
        return False
    return abs(actual - expected) <= abs(expected) * float(tol)


def scan(
    specs: Iterable,
    index: Mapping[str, Mapping[str, int]],
    tol: float = 0.0,
    include_not_present: bool = True,
    archs: Mapping[str, Mapping[str, int]] | None = None,
) -> List[DriftReport]:
    """批量核对；默认连"本地未下载"一起返回（调用方自行决定是否展示）。"""
    reports = [check_spec(spec, index, tol=tol, archs=archs) for spec in specs]
    if not include_not_present:
        reports = [r for r in reports if r.status != STATUS_NOT_PRESENT]
    return sorted(reports, key=lambda r: (r.status, r.key))


def summarize(reports: Sequence[DriftReport]) -> Dict[str, int]:
    """按状态计数，键为状态名。"""
    out: Dict[str, int] = {}
    for rep in reports:
        out[rep.status] = out.get(rep.status, 0) + 1
    return out


def has_errors(reports: Sequence[DriftReport], strict: bool = False) -> bool:
    """是否存在需要立刻处理的项；``strict`` 把警告也升级为失败。"""
    if any(r.is_error for r in reports):
        return True
    return bool(strict and any(r.is_warn for r in reports))
