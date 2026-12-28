# -*- coding: utf-8 -*-
"""E13 · span 级前缀 KV 复用判定层（L2）。

定位
----
本模块**只做判定，不做搬运**：给定「上一轮已驻留的 span 指纹序列」与
「本轮待 prefill 的 span 指纹序列」，判定从头开始有多少 token 的 KV 可以
直接复用，产出可复用 token 数与该轮占比实测数据。不触碰 KV 链路、
不改变任何调度与分配行为，纯新增可独立合入。

为什么需要
----------
``page_manager._import_archive_pages`` 的跨轮归档只比对
``layer/batch/device/dtype`` 与容量，**不校验任何内容指纹**，导入页仅进入
``ram_buffer`` 且照常参与 prefill 计算——现有跨轮复用省的是分配与搬运，
计算一分没省。要拿到真实算力节省，必须在搬运之前先回答一个问题：
这一页的 KV 内容，和本轮前缀的 KV 内容是否逐字节一致。

判定语义（严格前缀）
--------------------
1. 复用单元是 span，与 ``span.py`` 的 ``SpanSplitter`` 共用同一套切分口径；
2. 只认**从头开始连续命中**的前缀，遇到首个指纹不一致即停止累加——
   KV 按位置排列，中间任何一处不同，其后所有位置都不可复用；
3. 指纹只由 **token 内容**决定，domain 不参与摘要。KV 缓存由 token id
   序列唯一决定，域标记只用于切分，不改变 KV——同一段文本上一轮标
   ``query``、下一轮并入 ``hist``，KV 完全相同，必须判为可复用；把 domain
   并入摘要会系统性地把真实可复用前缀判掉（实测中历史段每轮换标签，
   这类漏判足够清零收益）；
4. 只有 domain、没有内容时判定降级为 ``structural``，**默认拒绝**计入
   可复用 token，需调用方显式 ``allow_structural=True`` 才统计。

粗粒度说明
----------
span 对齐是**下界**：若上一轮 span[1] 长 100、本轮 span[1] 长 50，即使两者
前 50 个 token 完全相同，也会在 span 边界判失配。因此判定结果分两个口径：

- ``span_aligned_tokens``：严格 span 对齐的保守下界；
- ``reusable_tokens``：在 span 下界之上用 token 级比对补齐的最终前缀长度。

只调 ``judge_prefix_reuse`` 时两者相等（纯 span 口径）；调用
``refine_with_tokens`` 或经 ``SpanPrefixCache``（默认保留上一轮 token）
时 ``reusable_tokens`` 会补齐到真实前缀长度。实测差异很大——边界不对齐
会把整段历史判掉，只看 span 口径会严重低估收益。

零第三方依赖（仅标准库），与 tds/core 的依赖约束一致。
"""
from __future__ import annotations

import hashlib
from array import array
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .span import SpanSplitter

# 证据等级
EXACT = "exact"
STRUCTURAL = "structural"
NONE = "none"

# 判定原因
REASON_OK = "ok"
REASON_FULL_MATCH = "full_match"
REASON_PREFIX_MATCH = "prefix_match"
REASON_NO_PREVIOUS = "no_previous"
REASON_EMPTY_CURRENT = "empty_current"
REASON_LENGTH_MISMATCH = "length_mismatch"
REASON_FINGERPRINT_MISMATCH = "fingerprint_mismatch"
REASON_STRUCTURAL_REJECTED = "structural_only_rejected"
REASON_REFINED = "token_refined"

_SEP = b"\x00"
_FIELD_SEP = b"\x1f"


# ---------------------------------------------------------------- 指纹


@dataclass(frozen=True)
class SpanFingerprint:
    """单个 span 的内容指纹。

    ``verified=True`` 表示 digest 覆盖了真实 token 内容，可比对判定复用；
    ``verified=False`` 表示调用方只给了 domain 序列，digest 只是形状标识，
    不足以证明 KV 一致。
    """

    index: int
    domain: str
    length: int
    digest: str
    verified: bool

    def matches(self, other: "SpanFingerprint") -> bool:
        """严格比对：长度一致且内容摘要一致（domain 不参与，KV 不分区）。"""
        return self.length == other.length and self.digest == other.digest

    def same_shape(self, other: "SpanFingerprint") -> bool:
        """仅比对形状（domain + 长度），供 structural 模式使用。"""
        return self.domain == other.domain and self.length == other.length


def _encode_tokens(tokens: Sequence[Any]) -> bytes:
    """把 token 序列编码为确定字节串（跨进程稳定，不用内置 hash）。"""
    if not tokens:
        return b""
    first = tokens[0]
    if isinstance(first, bool):
        return _FIELD_SEP.join(b"1" if t else b"0" for t in tokens)
    if isinstance(first, int):
        try:
            return array("q", tokens).tobytes()
        except (OverflowError, TypeError):
            return _FIELD_SEP.join(str(int(t)).encode("ascii") for t in tokens)
    if isinstance(first, str):
        return _FIELD_SEP.join(t.encode("utf-8") for t in tokens)
    if isinstance(first, (bytes, bytearray, memoryview)):
        return _FIELD_SEP.join(bytes(t) for t in tokens)
    return _FIELD_SEP.join(repr(t).encode("utf-8") for t in tokens)


def _span_digest(
    domain: str, tokens: Optional[Sequence[Any]], digest_size: int
) -> Tuple[str, bool]:
    """内容摘要：exact 模式只吃 token 内容，structural 模式只吃 domain 形状。

    两种模式加不同前缀标记，保证 exact 与 structural 的 digest 永不相等，
    避免结构指纹被误当内容指纹使用。
    """
    h = hashlib.blake2b(digest_size=digest_size)
    if tokens is None:
        h.update(b"shape")
        h.update(_SEP)
        h.update(domain.encode("utf-8"))
        return h.hexdigest(), False
    h.update(b"kv")
    h.update(_SEP)
    h.update(_encode_tokens(tokens))
    return h.hexdigest(), True


def compute_fingerprints(
    domains: Sequence[str],
    tokens: Optional[Sequence[Any]] = None,
    splitter: Optional[SpanSplitter] = None,
    digest_size: int = 16,
) -> List[SpanFingerprint]:
    """把域序列（配合可选的 token 内容）切成 span 并逐 span 计算指纹。

    Args:
        domains: 逐 token 的域标记序列。
        tokens: 与 ``domains`` 等长的 token 内容序列；缺省表示只做结构指纹。
        splitter: 自定义切分器，缺省用默认 ``SpanConfig``。
        digest_size: blake2b 输出字节数。

    Raises:
        ValueError: ``tokens`` 长度与 ``domains`` 不一致。
    """
    if not domains:
        return []
    if tokens is not None and len(tokens) != len(domains):
        raise ValueError(
            "tokens 长度(%d)与 domains 长度(%d)不一致" % (len(tokens), len(domains))
        )
    sp = splitter or SpanSplitter()
    spans = sp.split(domains)
    out: List[SpanFingerprint] = []
    for i, s in enumerate(spans):
        seg = None if tokens is None else tokens[s.start : s.end]
        digest, verified = _span_digest(s.domain, seg, digest_size)
        out.append(
            SpanFingerprint(
                index=i, domain=s.domain, length=s.length, digest=digest, verified=verified
            )
        )
    return out


# ---------------------------------------------------------------- 判定


@dataclass(frozen=True)
class PrefixReuseVerdict:
    """单轮前缀复用判定结果。

    ``reusable_tokens`` 是最终可复用前缀长度（含 token 级补齐）；
    ``span_aligned_tokens`` 是只认整 span 命中时的保守下界。
    """

    reusable_tokens: int
    total_tokens: int
    matched_spans: int
    compared_spans: int
    evidence: str
    reason: str
    first_mismatch_index: Optional[int] = None
    first_mismatch_domain: str = ""
    previous_tokens: int = 0
    span_aligned_tokens: int = -1
    refined_tokens: int = 0

    def __post_init__(self) -> None:
        if self.span_aligned_tokens < 0:
            object.__setattr__(self, "span_aligned_tokens", self.reusable_tokens)

    @property
    def reuse_ratio(self) -> float:
        if not self.total_tokens:
            return 0.0
        return self.reusable_tokens / self.total_tokens

    @property
    def span_ratio(self) -> float:
        if not self.total_tokens:
            return 0.0
        return self.span_aligned_tokens / self.total_tokens

    @property
    def reusable(self) -> bool:
        return self.reusable_tokens > 0

    @property
    def full_match(self) -> bool:
        """上一轮的每一个 span 都在本轮前缀里命中。"""
        return self.reason == REASON_FULL_MATCH

    def describe(self) -> str:
        return (
            "reuse=%d/%d (%.1f%%) span_lb=%d refined=+%d spans=%d/%d evidence=%s reason=%s"
            % (
                self.reusable_tokens,
                self.total_tokens,
                self.reuse_ratio * 100.0,
                self.span_aligned_tokens,
                self.refined_tokens,
                self.matched_spans,
                self.compared_spans,
                self.evidence,
                self.reason,
            )
        )


def _make_verdict(
    reusable: int,
    total: int,
    matched: int,
    compared: int,
    evidence: str,
    reason: str,
    mismatch: Optional[SpanFingerprint] = None,
    previous_tokens: int = 0,
) -> PrefixReuseVerdict:
    return PrefixReuseVerdict(
        reusable_tokens=reusable,
        total_tokens=total,
        matched_spans=matched,
        compared_spans=compared,
        evidence=evidence,
        reason=reason,
        first_mismatch_index=None if mismatch is None else mismatch.index,
        first_mismatch_domain="" if mismatch is None else mismatch.domain,
        previous_tokens=previous_tokens,
        span_aligned_tokens=reusable,
    )


def judge_prefix_reuse(
    previous: Sequence[SpanFingerprint],
    current: Sequence[SpanFingerprint],
    allow_structural: bool = False,
    total_tokens: Optional[int] = None,
) -> PrefixReuseVerdict:
    """判定本轮相对上一轮可复用的前缀 token 数。

    Args:
        previous: 上一轮已驻留的 span 指纹（按位置升序）。
        current: 本轮待 prefill 的 span 指纹（按位置升序）。
        allow_structural: 是否允许在只有结构指纹（无内容）时计入复用；
            缺省 False，此时 structural 证据一律拒绝，只报候选。
        total_tokens: 本轮总 token 数，缺省按 ``current`` 各 span 长度求和。

    Returns:
        判定结果。``reusable_tokens`` 为本轮可直接复用 KV 的前缀长度。
    """
    prev = list(previous)
    cur = list(current)
    total = total_tokens if total_tokens is not None else sum(s.length for s in cur)
    prev_total = sum(s.length for s in prev)

    if not prev:
        return _make_verdict(0, total, 0, 0, NONE, REASON_NO_PREVIOUS)
    if not cur:
        return _make_verdict(0, total, 0, 0, NONE, REASON_EMPTY_CURRENT, previous_tokens=prev_total)

    compared = min(len(prev), len(cur))
    reusable = 0
    matched = 0
    evidence = EXACT

    for i in range(compared):
        a, b = prev[i], cur[i]
        if a.length != b.length:
            return _make_verdict(
                reusable, total, matched, compared, evidence,
                REASON_LENGTH_MISMATCH, b, prev_total,
            )
        if a.verified and b.verified:
            if a.digest != b.digest:
                return _make_verdict(
                    reusable, total, matched, compared, evidence,
                    REASON_FINGERPRINT_MISMATCH, b, prev_total,
                )
        else:
            # 结构指纹：只能证明 domain + 长度一致，不足以证明 KV 一致
            if not (allow_structural and a.same_shape(b) and a.digest == b.digest):
                return _make_verdict(
                    reusable, total, matched, compared, STRUCTURAL,
                    REASON_STRUCTURAL_REJECTED, b, prev_total,
                )
            evidence = STRUCTURAL
        reusable += b.length
        matched += 1

    reason = REASON_FULL_MATCH if matched == len(prev) else REASON_PREFIX_MATCH
    return _make_verdict(
        reusable, total, matched, compared, evidence, reason, None, prev_total
    )


def _common_prefix_len(a: Sequence[Any], b: Sequence[Any], start: int) -> int:
    """从 ``start`` 起求两个 token 序列的最长公共前缀终点。

    先试整段切片比较（C 层，快路径），不一致再二分，避免逐 token 慢扫。
    """
    n = min(len(a), len(b))
    if start >= n:
        return n
    if a[start:n] == b[start:n]:
        return n
    lo, hi = start, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[start:mid] == b[start:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def refine_with_tokens(
    verdict: PrefixReuseVerdict,
    previous_tokens: Sequence[Any],
    current_tokens: Sequence[Any],
    total_tokens: Optional[int] = None,
) -> PrefixReuseVerdict:
    """在 span 下界之上用 token 级比对把可复用前缀补齐。

    span 边界错位（例如上一轮末尾是一个 11 token 的 query span、本轮同一段
    文本并入 4000 token 的 hist span）会让 span 判定在此处失配，但 token 内容
    其实连续相同。仅在证据等级为 ``EXACT``（内容已校验）时补齐；structural
    证据不改动，避免把结构相同当成内容相同。

    Returns:
        新判定结果：``reusable_tokens`` 为补齐后的前缀长度，
        ``span_aligned_tokens`` 保留原下界，``refined_tokens`` 为补齐增量。
    """
    if verdict.reason in (REASON_NO_PREVIOUS, REASON_EMPTY_CURRENT):
        return verdict
    if verdict.evidence != EXACT:
        return verdict
    base = verdict.reusable_tokens
    exact = _common_prefix_len(previous_tokens, current_tokens, base)
    total = verdict.total_tokens if total_tokens is None else total_tokens
    refined = max(0, exact - base)

    if previous_tokens and exact >= len(previous_tokens):
        reason = REASON_FULL_MATCH
    elif refined > 0 and verdict.reason in (REASON_LENGTH_MISMATCH, REASON_FINGERPRINT_MISMATCH):
        reason = REASON_REFINED
    else:
        reason = verdict.reason

    return PrefixReuseVerdict(
        reusable_tokens=exact,
        total_tokens=total,
        matched_spans=verdict.matched_spans,
        compared_spans=verdict.compared_spans,
        evidence=verdict.evidence,
        reason=reason,
        first_mismatch_index=verdict.first_mismatch_index,
        first_mismatch_domain=verdict.first_mismatch_domain,
        previous_tokens=len(previous_tokens),
        span_aligned_tokens=base,
        refined_tokens=refined,
    )


# ---------------------------------------------------------------- 统计


def summarize_verdicts(verdicts: Sequence[PrefixReuseVerdict]) -> Dict[str, Any]:
    """把多轮判定结果汇总为实测占比数据。"""
    items = [v for v in verdicts if v.total_tokens > 0 or v.reason != REASON_NO_PREVIOUS]
    total = sum(v.total_tokens for v in items)
    reusable = sum(v.reusable_tokens for v in items)
    span_aligned = sum(v.span_aligned_tokens for v in items)
    refined = sum(v.refined_tokens for v in items)
    ratios = [v.reuse_ratio for v in items]
    exact = sum(1 for v in items if v.evidence == EXACT and v.reusable)
    structural = sum(1 for v in items if v.evidence == STRUCTURAL and v.reusable)
    full = sum(1 for v in items if v.full_match)
    return {
        "turns": len(items),
        "exact_turns": exact,
        "structural_turns": structural,
        "full_match_turns": full,
        "total_tokens": total,
        "reusable_tokens": reusable,
        "reuse_ratio": (reusable / total) if total else 0.0,
        "span_aligned_tokens": span_aligned,
        "span_ratio": (span_aligned / total) if total else 0.0,
        "refined_tokens": refined,
        "mean_reuse_ratio": (sum(ratios) / len(ratios)) if ratios else 0.0,
        "max_reuse_ratio": max(ratios) if ratios else 0.0,
        "min_reuse_ratio": min(ratios) if ratios else 0.0,
    }


@dataclass
class PrefixReuseTracker:
    """多轮判定结果收集器，用于产出实测占比。"""

    records: List[PrefixReuseVerdict] = field(default_factory=list)

    def record(self, verdict: PrefixReuseVerdict) -> PrefixReuseVerdict:
        self.records.append(verdict)
        return verdict

    def extend(self, verdicts: Sequence[PrefixReuseVerdict]) -> None:
        self.records.extend(verdicts)

    def reset(self) -> None:
        self.records.clear()

    def __len__(self) -> int:
        return len(self.records)

    def summary(self) -> Dict[str, Any]:
        return summarize_verdicts(self.records)


# ---------------------------------------------------------------- 两轮持有


class SpanPrefixCache:
    """持有上一轮 span 指纹，提供「判定 → 提交」的常用闭环。

    典型用法::

        cache = SpanPrefixCache()
        for turn in turns:
            v = cache.judge_then_commit(turn.domains, turn.tokens)
            tracker.record(v)

    本类不做任何显存/内存搬运，只持有指纹（每 span 一条短字符串）。
    """

    def __init__(
        self,
        splitter: Optional[SpanSplitter] = None,
        digest_size: int = 16,
        tracker: Optional[PrefixReuseTracker] = None,
        keep_tokens: bool = True,
    ):
        self.splitter = splitter
        self.digest_size = digest_size
        self.tracker = tracker
        self.keep_tokens = keep_tokens
        self._pending: Optional[List[SpanFingerprint]] = None
        self._pending_tokens: Optional[List[Any]] = None

    @property
    def pending(self) -> Optional[List[SpanFingerprint]]:
        return self._pending

    @property
    def pending_tokens(self) -> Optional[List[Any]]:
        return self._pending_tokens

    def clear(self) -> None:
        self._pending = None
        self._pending_tokens = None

    def commit(
        self, domains: Sequence[str], tokens: Optional[Sequence[Any]] = None
    ) -> List[SpanFingerprint]:
        fps = compute_fingerprints(domains, tokens, self.splitter, self.digest_size)
        self._pending = fps
        if self.keep_tokens and tokens is not None:
            self._pending_tokens = list(tokens)
        else:
            self._pending_tokens = None
        return fps

    def judge(
        self,
        domains: Sequence[str],
        tokens: Optional[Sequence[Any]] = None,
        allow_structural: bool = False,
        refine: bool = True,
    ) -> PrefixReuseVerdict:
        cur = compute_fingerprints(domains, tokens, self.splitter, self.digest_size)
        verdict = judge_prefix_reuse(self._pending or [], cur, allow_structural)
        if refine and tokens is not None and self._pending_tokens is not None:
            verdict = refine_with_tokens(verdict, self._pending_tokens, tokens)
        return verdict

    def judge_then_commit(
        self,
        domains: Sequence[str],
        tokens: Optional[Sequence[Any]] = None,
        allow_structural: bool = False,
        refine: bool = True,
    ) -> PrefixReuseVerdict:
        """先按上一轮基线判定本轮，再把本轮记为下一轮基线。"""
        verdict = self.judge(domains, tokens, allow_structural, refine)
        self.commit(domains, tokens)
        if self.tracker is not None:
            self.tracker.record(verdict)
        return verdict


__all__ = [
    "EXACT",
    "STRUCTURAL",
    "NONE",
    "SpanFingerprint",
    "PrefixReuseVerdict",
    "PrefixReuseTracker",
    "SpanPrefixCache",
    "compute_fingerprints",
    "judge_prefix_reuse",
    "refine_with_tokens",
    "summarize_verdicts",
]
