"""L3-b：跨轮归档前缀偏移判定层（token 增量 prefill 的放行闸门）。

背景（承接 ``docs/kv_prefix_reuse_eval.md`` 与 ``docs/kv_archive_fingerprint.md``）：

* L2（``tds.kv.prefix_reuse``）只回答「前缀能否复用」，不碰 KV 页；
* L3-a（``tds.kv.archive_guard``）只回答「归档页能否安全导入」，不做位置偏移；
* 两者都不决定 **prefill 从哪个位置起算**。宿主跨轮重放时仍会把整段
  prompt 重新 prefill 一遍，归档页虽已命中，位置却从 0 起算，增量收益为零。

本模块补上最后一环：把「归档可复用前缀长度」与「L2 EXACT 结论」做交叉验证，
在不通过时一律回退 0（全量 prefill），通过时返回可采信的前缀长度，
供 ``PageCache.prepare(num_tokens, start=prefix)`` 把 position 从命中点起算。

三条硬约束（与 L2 / L3-a 完全一致）：

1. **只认从头连续命中**——偏移必须从 0 开始连续覆盖，不接受中间挖空；
2. **有证据才放行**——严格模式下必须同时拿到 L3-a 归档可复用前缀与 L2 EXACT
   结论，两者取交集，任一侧缺失即拒绝；
3. **首个失配即 fail-fast**——不放行即回退 0，绝不部分采信、绝不猜测。

零第三方依赖，只做纯数据判定与张量位置写入，不分配显存、不搬 K/V、
不改动既有匹配逻辑，开关缺省开启但仅在显式传入 ``start`` 时生效。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

__all__ = [
    "OFFSET_OK",
    "REASON_OFFSET_OK",
    "REASON_NOT_REQUESTED",
    "REASON_DISABLED",
    "REASON_NO_ARCHIVE_EVIDENCE",
    "REASON_NO_L2_EVIDENCE",
    "REASON_EVIDENCE_SHORT",
    "REASON_START_EXCEEDS_SEQ",
    "REASON_APPLY_FAILED",
    "REASON_DTYPE_DENIED",
    "OffsetDecision",
    "offset_enabled",
    "strict_offset_enabled",
    "deny_dtypes",
    "dtype_allows_offset",
    "dtype_gate_stats",
    "reset_dtype_gate",
    "note_prefix_reuse",
    "clear_prefix_reuse",
    "prefix_reuse_tokens",
    "resolve_prefix_offset",
    "apply_prefix_offset",
    "offset_stats",
    "reset_offset_state",
]

# ---------------------------------------------------------------------------
# 常量与开关
# ---------------------------------------------------------------------------

#: 放行成功的 evidence 标记（供上层与文档引用，与 L2 的 EXACT 同形）
OFFSET_OK = "exact"

REASON_OFFSET_OK = "ok"
REASON_NOT_REQUESTED = "not_requested"
REASON_DISABLED = "disabled"
REASON_NO_ARCHIVE_EVIDENCE = "no_archive_evidence"
REASON_NO_L2_EVIDENCE = "no_l2_evidence"
REASON_EVIDENCE_SHORT = "evidence_short"
REASON_START_EXCEEDS_SEQ = "start_exceeds_seq"
REASON_APPLY_FAILED = "apply_failed"
REASON_DTYPE_DENIED = "dtype_denied"

#: L2 verdict 的 evidence 值取自 prefix_reuse.EXACT（此处不 import，保持零耦合）
_L2_EXACT = "exact"

#: 每层最近一次 L2 判定结果（token 口径），-1 表示从未记录
_L2_TOKENS: Dict[int, int] = {}
_L2_EVIDENCE: Dict[int, str] = {}
_STATS: Dict[str, int] = {
    "requests": 0,
    "applied": 0,
    "rejected": 0,
    "tokens_skipped": 0,
    "last_reason": 0,  # 占位，保持 dict 值全为 int
}
_LAST_REASON: List[str] = [""]


def _env_flag(name: str, default: int) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return bool(default)
    return raw.strip().lower() not in ("0", "off", "false", "no", "disable", "disabled")


def offset_enabled() -> bool:
    """前缀偏移总开关，缺省开启（``TDS_KV_PREFIX_OFFSET``）。"""
    return _env_flag("TDS_KV_PREFIX_OFFSET", 1)


def strict_offset_enabled() -> bool:
    """严格模式，缺省开启（``TDS_KV_PREFIX_OFFSET_STRICT``）：缺证据即拒绝放行。"""
    return _env_flag("TDS_KV_PREFIX_OFFSET_STRICT", 1)


def _layer_key(layer: Any) -> int:
    try:
        return int(layer)
    except Exception:
        return -1


# ---------------------------------------------------------------------------
# dtype 闸门（决策层，与 PageCache.prepare 内的写入层闸门同源）
# ---------------------------------------------------------------------------
#
# 依据：真权重实测（``tds/benchmarks/kv_sampling_probe.py``）表明 bf16 下
# 分段续算与全量 prefill 的 suffix 分布实质分叉（贪心翻牌 31.25%、同种子采样
# 不一致 44.14%、KL 0.148 nat），而 fp32 完全等价、fp16 属可忽略偏移
# （argmax 全一致、KL 0.0038 nat），故缺省只拒绝 bf16。
#
# 闸门必须同时存在于「判定」与「写入」两侧：只拦写入侧时，宿主已按
# resolve_prefix_offset 的结论决定跳过前缀段，而 PageCache 又拒绝前置位置，
# 结果是前缀既没算、位置也没前置——比不放行更危险。两侧共用本模块口径。
DTYPE_ALIASES = {
    "bf16": ("bfloat16", "bf16"),
    "fp16": ("float16", "fp16", "half"),
}
_DTYPE_GATE_STATS: Dict[str, Any] = {
    "blocked": 0, "allowed": 0, "last_dtype": "", "deny": "",
}


def deny_dtypes() -> tuple:
    """读取需要拒绝前缀偏移的精度清单（``TDS_KV_PREFIX_OFFSET_DENY_DTYPE``）。

    缺省 ``bf16``；``bf16,fp16`` / ``all`` 两者都拦；空串 / ``none`` /
    ``off`` / ``false`` / ``0`` 全放行（由使用者自行承担数值风险）。
    """
    try:
        raw = os.environ.get("TDS_KV_PREFIX_OFFSET_DENY_DTYPE", "bf16") or ""
    except Exception:      # pragma: no cover
        raw = "bf16"
    raw = raw.strip().lower()
    if raw in ("", "none", "off", "false", "0"):
        return ()
    if raw == "all":
        return ("bf16", "fp16")
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def dtype_allows_offset(name: Any, count: bool = True) -> bool:
    """按精度名判定是否允许走前缀偏移续算。

    ``count=False`` 供纯观测调用使用，避免污染拦放计数。
    """
    deny = deny_dtypes()
    try:
        low = str(name or "").strip().lower()
    except Exception:      # pragma: no cover
        low = ""
    if not deny:
        if count:
            _DTYPE_GATE_STATS["allowed"] += 1
            _DTYPE_GATE_STATS["last_dtype"] = low
            _DTYPE_GATE_STATS["deny"] = ""
        return True
    # ``bfloat16`` 字面包含 ``float16``，先判 bf16 再判 fp16，顺序不可颠倒
    is_bf16 = any(tok in low for tok in DTYPE_ALIASES["bf16"])
    is_fp16 = (not is_bf16) and any(tok in low for tok in DTYPE_ALIASES["fp16"])
    hit = ("bf16" in deny and is_bf16) or ("fp16" in deny and is_fp16)
    if count:
        _DTYPE_GATE_STATS["last_dtype"] = low
        _DTYPE_GATE_STATS["deny"] = ",".join(deny)
        _DTYPE_GATE_STATS["blocked" if hit else "allowed"] += 1
    return not hit


def dtype_gate_stats() -> Dict[str, Any]:
    """dtype 闸门拦放计数快照。"""
    return dict(_DTYPE_GATE_STATS)


def reset_dtype_gate() -> None:
    """清零 dtype 闸门计数（单测与压测分桶用）。"""
    _DTYPE_GATE_STATS.update(
        {"blocked": 0, "allowed": 0, "last_dtype": "", "deny": ""})


def _table_dtype(table: Any) -> str:
    """从页表对象上读精度名（读不到返回空串，按未知处理＝放行）。"""
    if table is None:
        return ""
    for attr in ("dtype", "_dtype"):
        try:
            val = getattr(table, attr, None)
            if val:
                return str(val)
        except Exception:      # pragma: no cover
            continue
    return ""


# ---------------------------------------------------------------------------
# L2 证据登记（由持有 token 的上层在 judge_then_commit 之后调用一次）
# ---------------------------------------------------------------------------


def note_prefix_reuse(verdict: Any, layer: Any = None) -> int:
    """登记一次 L2 前缀复用判定结果，返回登记的 token 数（不可复用记 0）。

    只接受 EXACT 证据：STRUCTURAL / NONE 一律记 0，避免「形状相同即复用」的
    静默错配。``layer`` 缺省时从 verdict 上取 ``layer`` 字段，取不到则归到 -1
    （全局兜底槽，仅单层场景可用）。
    """
    if verdict is None:
        return 0
    lyr = _layer_key(layer if layer is not None else getattr(verdict, "layer", -1))
    evidence = str(getattr(verdict, "evidence", "") or "")
    reusable = bool(getattr(verdict, "reusable", False))
    tokens = int(getattr(verdict, "reusable_tokens", 0) or 0)
    ok = reusable and evidence == _L2_EXACT and tokens > 0
    _L2_EVIDENCE[lyr] = evidence if evidence else "none"
    _L2_TOKENS[lyr] = tokens if ok else 0
    return _L2_TOKENS[lyr]


def clear_prefix_reuse(layer: Any = None) -> None:
    """清除 L2 证据登记（``layer`` 为 None 时清空全部）。"""
    if layer is None:
        _L2_TOKENS.clear()
        _L2_EVIDENCE.clear()
        return
    lyr = _layer_key(layer)
    _L2_TOKENS.pop(lyr, None)
    _L2_EVIDENCE.pop(lyr, None)


def prefix_reuse_tokens(layer: Any) -> int:
    """返回该层已登记的 L2 可复用前缀 token 数，无记录返回 0。"""
    return int(_L2_TOKENS.get(_layer_key(layer), 0) or 0)


# ---------------------------------------------------------------------------
# 判定
# ---------------------------------------------------------------------------


@dataclass
class OffsetDecision:
    """一次前缀偏移判定的结论。"""

    layer: int = -1
    requested: int = 0
    resolved: int = 0
    archive_tokens: int = 0
    l2_tokens: int = 0
    evidence: str = "none"
    reason: str = REASON_NOT_REQUESTED
    apply: bool = False

    def describe(self) -> str:
        return (
            "offset layer=%d apply=%s resolved=%d/%d archive=%d l2=%d evidence=%s reason=%s"
            % (
                self.layer,
                "true" if self.apply else "false",
                self.resolved,
                self.requested,
                self.archive_tokens,
                self.l2_tokens,
                self.evidence,
                self.reason,
            )
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "layer": self.layer,
            "requested": self.requested,
            "resolved": self.resolved,
            "archive_tokens": self.archive_tokens,
            "l2_tokens": self.l2_tokens,
            "evidence": self.evidence,
            "reason": self.reason,
            "apply": self.apply,
        }


def _archive_tokens_of(layer: int, table: Any = None) -> int:
    """取 L3-a 归档层的可复用前缀长度（取不到按 0 处理）。"""
    try:
        from .archive_guard import get_guard  # 延迟导入，避免循环依赖

        guard = get_guard()
        if table is not None:
            return int(guard.reusable_prefix_of_table(table) or 0)
        return int(guard.reusable_prefix_tokens(layer) or 0)
    except Exception:
        return 0


def resolve_prefix_offset(
    layer: Any,
    requested: int,
    table: Any = None,
    archive_tokens: Optional[int] = None,
    l2_tokens: Optional[int] = None,
) -> OffsetDecision:
    """判定 ``requested`` 长度的前缀偏移能否被采信。

    采信条件（严格模式，缺省）：

    1. 总开关开启；
    2. ``requested > 0``；
    3. L3-a 归档可复用前缀 ``>= requested``；
    4. L2 EXACT 结论 ``>= requested``。

    非严格模式下允许只凭 L3-a 证据放行，且把偏移收敛到证据上限（宁可少跳过，
    不可多跳过）。

    任何一项不满足都不放行（``apply=False``、``resolved=0``），由调用方回退
    全量 prefill。
    """
    lyr = _layer_key(layer)
    req = int(requested or 0)
    arch = int(archive_tokens) if archive_tokens is not None else _archive_tokens_of(lyr, table)
    l2 = int(l2_tokens) if l2_tokens is not None else prefix_reuse_tokens(lyr)
    strict = strict_offset_enabled()

    decision = OffsetDecision(
        layer=lyr,
        requested=req,
        archive_tokens=arch,
        l2_tokens=l2,
        reason=REASON_NOT_REQUESTED,
    )

    if not offset_enabled():
        decision.reason = REASON_DISABLED
        return decision
    if req <= 0:
        return decision
    # dtype 闸门前置到判定层：被拒时立刻给出 apply=False，宿主据此补全前缀段，
    # 不会出现「宿主跳过前缀 / 页层拒绝前置」的错位组合。
    _dtype_name = _table_dtype(table)
    if _dtype_name and not dtype_allows_offset(_dtype_name):
        decision.reason = REASON_DTYPE_DENIED
        return decision
    if arch <= 0:
        decision.reason = REASON_NO_ARCHIVE_EVIDENCE
        return decision
    if l2 <= 0:
        # 非严格模式允许只凭归档证据放行；严格模式直接拒绝。
        if strict:
            decision.reason = REASON_NO_L2_EVIDENCE
            return decision
        decision.resolved = min(req, arch)
        decision.evidence = OFFSET_OK
        decision.reason = REASON_OFFSET_OK
        decision.apply = decision.resolved > 0
        return decision

    cap = min(arch, l2)
    if strict and req > cap:
        # 请求超过证据覆盖范围：严格模式 fail-fast，不退让成部分跳过。
        decision.reason = REASON_EVIDENCE_SHORT
        return decision
    resolved = min(req, cap)
    if resolved <= 0:
        decision.reason = REASON_EVIDENCE_SHORT
        return decision
    decision.resolved = resolved
    decision.evidence = OFFSET_OK
    decision.reason = REASON_OFFSET_OK
    decision.apply = True
    return decision


# ---------------------------------------------------------------------------
# 张量位置写入（被 PageCache.prepare 调用）
# ---------------------------------------------------------------------------


def _fill_scalar(tensor: Any, value: int) -> bool:
    """把标量写进 0 维或 [1] 张量，兼容 fill_ 缺失的假表实现。"""
    if tensor is None:
        return False
    try:
        if hasattr(tensor, "fill_"):
            tensor.fill_(value)
            return True
        if hasattr(tensor, "copy_"):
            import torch  # 局部导入，纯 CPU 标量中转

            tensor.copy_(torch.tensor([value], dtype=tensor.dtype, device=tensor.device))
            return True
    except Exception:
        return False
    return False


def apply_prefix_offset(
    page_table: Any,
    num_tokens: int,
    start: Optional[int],
    layer: Any = None,
) -> OffsetDecision:
    """按判定结论把 ``page_table`` 的 position / seqlen / token 计数前置到命中点。

    写入语义（与 FixedKV 等价）：

    * ``position = start``（下一次 KV 写入从命中点起算）
    * ``seqlen   = start + num_tokens``（只累计增量 token）
    * ``_token_count = start``（``advance`` 之后自然等于 ``start + num_tokens``）

    判定不放行时不写任何东西并返回 ``apply=False``，调用方走原有全量路径。
    """
    n = int(num_tokens or 0)
    lyr = _layer_key(layer if layer is not None else getattr(page_table, "layer", -1))
    decision = resolve_prefix_offset(lyr, int(start or 0), table=page_table)
    _STATS["requests"] += 1

    if not decision.apply:
        _STATS["rejected"] += 1
        _LAST_REASON[0] = decision.reason
        return decision

    resolved = decision.resolved
    if n > 0 and resolved <= 0:
        decision.apply = False
        decision.reason = REASON_EVIDENCE_SHORT
        _STATS["rejected"] += 1
        _LAST_REASON[0] = decision.reason
        return decision

    ok = True
    ok = _fill_scalar(getattr(page_table, "position_tensor", None), resolved) or ok
    ok = _fill_scalar(getattr(page_table, "seqlen_tensor", None), resolved + n) or ok
    try:
        page_table._token_count = resolved
    except Exception:
        ok = False

    if not ok:
        decision.apply = False
        decision.reason = REASON_APPLY_FAILED
        _STATS["rejected"] += 1
        _LAST_REASON[0] = decision.reason
        return decision

    _STATS["applied"] += 1
    _STATS["tokens_skipped"] += resolved
    _LAST_REASON[0] = REASON_OFFSET_OK
    return decision


# ---------------------------------------------------------------------------
# 统计与复位
# ---------------------------------------------------------------------------


def offset_stats() -> Dict[str, Any]:
    """返回前缀偏移层的累计计数与最近一次原因。"""
    out: Dict[str, Any] = dict(_STATS)
    out.pop("last_reason", None)
    out["last_reason"] = _LAST_REASON[0]
    out["l2_layers"] = len([v for v in _L2_TOKENS.values() if v > 0])
    out["enabled"] = offset_enabled()
    out["strict"] = strict_offset_enabled()
    return out


def reset_offset_state() -> None:
    """清空全部登记与计数（单测与宿主重启时调用）。"""
    clear_prefix_reuse(None)
    for key in list(_STATS.keys()):
        _STATS[key] = 0
    _LAST_REASON[0] = ""
