"""L3 · 跨轮归档页的内容指纹守卫与可复用前缀长度记录。

背景（承接 ``docs/kv_input_cost_eval.md`` 与 ``docs/kv_prefix_reuse_eval.md``）：

* 现有跨轮归档（``page_manager._free_page_table(keep_ram=True)`` 写入
  ``_KV_PAGE_STATE["ram_archive"]``，``_import_archive_pages`` 回读）
  **只比对 layer / batch / capacity_tokens / device / dtype**，
  不校验任何「这一桶页到底装的是哪段前缀」，因此旧轮 KV 可能被当作新轮的
  前缀直接复用，属于静默正确性风险。
* L2 已提供 token 级前缀判定（``tds.kv.prefix_reuse``），但判定层与归档层
  之间没有承载「归档页当时对应的前缀指纹」与「可复用前缀长度」的通道。

本模块只做三件事，全部为纯数据判定，不分配显存、不搬 K/V、不改
``page_manager`` 既有匹配行为（默认放行，仅在证据冲突时拒绝）：

1. **表结构指纹**：把归档页表的结构特征（layer / batch / device / dtype /
   head_dim / num_kv_heads / capacity_tokens / page_size_tokens）固化为
   ``TableSignature``，导入前逐项比对，容量允许向大漂移、禁止向小漂移。
2. **内容指纹**：对归档页的 K/V 张量做**定点采样 blake2b**（首尾各
   ``SAMPLE_ELEMS`` 个元素 / 页），得到 16 字节内容摘要；张量不可读
   （例如已在 RAM 侧被释放、或未安装 torch）时摘要退化为 ``None`` 并自动
   跳过内容比对，不产生假阳性拒绝。
3. **可复用前缀长度**：记录并对外暴露 ``reusable_prefix_tokens``，供 L3-b
   让 ``restore()`` 后 ``position`` 从命中点接续，上层只传增量 token。

开关（环境变量，缺省开启）：

* ``TDS_KV_ARCHIVE_GUARD``  0/1，总闸，0 表示完全回退到历史行为。
* ``TDS_KV_ARCHIVE_STRICT`` 0/1，严格模式，1 时结构或内容任一不符即拒绝导入。

判定语义（与 L2 一致的三条硬约束）：

* 只认「从头连续」的归档：前缀指纹按 span 顺序比较，任一失配即 fail-fast。
* 只在 EXACT 证据充分时判复用；缺证据一律放行（不猜）。
* 首个失配即返回，不做全量比对。
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "TableSignature",
    "ArchiveRecord",
    "ArchiveGuard",
    "get_guard",
    "reset_guard",
    "guard_stats",
    "guard_enabled",
    "strict_enabled",
    "table_signature",
    "content_digest",
    "REASON_OK",
    "REASON_NO_RECORD",
    "REASON_LAYER_MISMATCH",
    "REASON_BATCH_MISMATCH",
    "REASON_DEVICE_MISMATCH",
    "REASON_DTYPE_MISMATCH",
    "REASON_SHAPE_MISMATCH",
    "REASON_CAPACITY_SHRINK",
    "REASON_PAGE_SIZE_MISMATCH",
    "REASON_FINGERPRINT_MISMATCH",
]

# ---------------------------------------------------------------------------
# 判定原因常量（与 prefix_reuse 的 REASON_* 命名风格保持一致）
# ---------------------------------------------------------------------------
REASON_OK = "ok"                                   # 校验通过
REASON_NO_RECORD = "no_record"                     # 无归档记录，放行
REASON_LAYER_MISMATCH = "layer_mismatch"           # 层号不符
REASON_BATCH_MISMATCH = "batch_mismatch"           # batch 不符
REASON_DEVICE_MISMATCH = "device_mismatch"         # 设备不符
REASON_DTYPE_MISMATCH = "dtype_mismatch"           # 精度不符
REASON_SHAPE_MISMATCH = "shape_mismatch"           # head_dim / num_kv_heads 不符
REASON_CAPACITY_SHRINK = "capacity_shrink"         # 新表容量小于归档页
REASON_PAGE_SIZE_MISMATCH = "page_size_mismatch"   # 页宽不符
REASON_FINGERPRINT_MISMATCH = "fingerprint_mismatch"  # 前缀内容指纹不符

_DIGEST_PREFIX = b"kvarc"
_SAMPLE_ELEMS = 64          # 每张量首尾各采样的元素个数
_HISTORY_LIMIT = 64         # 归档记录历史上限


# ---------------------------------------------------------------------------
# 环境开关
# ---------------------------------------------------------------------------
def _env_flag(name: str, default: int) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return bool(default)
    try:
        return int(str(raw).strip()) != 0
    except (TypeError, ValueError):
        return str(raw).strip().lower() in ("1", "true", "yes", "on")


def guard_enabled() -> bool:
    """总闸：``TDS_KV_ARCHIVE_GUARD``，缺省开启。"""
    return _env_flag("TDS_KV_ARCHIVE_GUARD", 1)


def strict_enabled() -> bool:
    """严格模式：``TDS_KV_ARCHIVE_STRICT``，缺省开启。"""
    return _env_flag("TDS_KV_ARCHIVE_STRICT", 1)


# ---------------------------------------------------------------------------
# 表结构指纹
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TableSignature:
    """归档页表的结构指纹（不含内容，纯形状与参数）。"""

    layer: int = -1
    batch: int = 0
    device: str = ""
    dtype: str = ""
    head_dim: int = 0
    num_kv_heads: int = 0
    capacity_tokens: int = 0
    page_size_tokens: int = 0

    # -- 构造 ---------------------------------------------------------------
    @classmethod
    def from_table(cls, table: Any) -> "TableSignature":
        """从 PageTable（或任何具备同名属性的对象）提取结构指纹。"""
        try:
            layer = int(getattr(table, "layer", -1))
        except (TypeError, ValueError):
            layer = -1
        return cls(
            layer=layer,
            batch=int(getattr(table, "batch", 0) or 0),
            device=str(getattr(table, "device", "") or ""),
            dtype=str(getattr(table, "dtype", "") or ""),
            head_dim=int(getattr(table, "head_dim", 0) or 0),
            num_kv_heads=int(getattr(table, "num_kv_heads", 0) or 0),
            capacity_tokens=int(getattr(table, "capacity_tokens", 0) or 0),
            page_size_tokens=int(getattr(table, "page_size_tokens", 0) or 0),
        )

    # -- 比较 ---------------------------------------------------------------
    def same_shape(self, other: "TableSignature") -> bool:
        """head_dim / num_kv_heads 是否一致（两者都为 0 视为「未知」，不参与比较）。"""
        if self.head_dim and other.head_dim and self.head_dim != other.head_dim:
            return False
        if (self.num_kv_heads and other.num_kv_heads
                and self.num_kv_heads != other.num_kv_heads):
            return False
        return True

    def first_mismatch(self, other: "TableSignature") -> str:
        """fail-fast 返回首个失配原因，全部一致返回 ``REASON_OK``。"""
        if self.layer != other.layer:
            return REASON_LAYER_MISMATCH
        if self.batch != other.batch:
            return REASON_BATCH_MISMATCH
        if self.device and other.device and self.device != other.device:
            return REASON_DEVICE_MISMATCH
        if self.dtype and other.dtype and self.dtype != other.dtype:
            return REASON_DTYPE_MISMATCH
        if not self.same_shape(other):
            return REASON_SHAPE_MISMATCH
        if (self.page_size_tokens and other.page_size_tokens
                and self.page_size_tokens != other.page_size_tokens):
            return REASON_PAGE_SIZE_MISMATCH
        if other.capacity_tokens and self.capacity_tokens > other.capacity_tokens:
            # 归档页容量大于新表容量：装不下，禁止导入。
            return REASON_CAPACITY_SHRINK
        return REASON_OK

    def as_dict(self) -> Dict[str, Any]:
        return {
            "layer": self.layer,
            "batch": self.batch,
            "device": self.device,
            "dtype": self.dtype,
            "head_dim": self.head_dim,
            "num_kv_heads": self.num_kv_heads,
            "capacity_tokens": self.capacity_tokens,
            "page_size_tokens": self.page_size_tokens,
        }


def table_signature(table: Any) -> TableSignature:
    """对外便捷入口：``table_signature(page_table)``。"""
    return TableSignature.from_table(table)


# ---------------------------------------------------------------------------
# 内容指纹（定点采样，绝不整张量拷贝）
# ---------------------------------------------------------------------------
def _sample_bytes(tensor: Any, max_elems: int = _SAMPLE_ELEMS) -> bytes:
    """对张量做首尾定点采样并序列化；不可读时返回空字节串。"""
    if tensor is None:
        return b""
    try:
        flat = tensor.reshape(-1)
    except Exception:
        return b""
    try:
        numel = int(flat.numel())
    except Exception:
        return b""
    if numel <= 0:
        return b""
    k = min(int(max_elems), numel)
    try:
        head = flat[:k].detach().to("cpu").contiguous()
        tail = flat[max(0, numel - k):].detach().to("cpu").contiguous()
        try:
            return head.numpy().tobytes() + tail.numpy().tobytes()
        except Exception:
            return repr(head.tolist()).encode("utf-8") + repr(tail.tolist()).encode("utf-8")
    except Exception:
        return b""


def content_digest(pages: Any, digest_size: int = 16,
                   max_elems: int = _SAMPLE_ELEMS) -> Optional[bytes]:
    """对一组归档页的 K/V 内容生成 16 字节摘要。

    ``pages`` 可以是 ``OrderedDict[str, Page]`` 或 ``List[Page]``。
    全部页都拿不到张量时返回 ``None``（表示「内容未知」，调用方跳过内容比对）。
    """
    if pages is None:
        return None
    if isinstance(pages, dict):
        items: Iterable[Any] = [pages[k] for k in sorted(pages.keys())]
    else:
        items = list(pages)
    h = hashlib.blake2b(digest_size=digest_size)
    h.update(_DIGEST_PREFIX)
    touched = False
    for page in items:
        if page is None:
            continue
        chunk = b""
        for name in ("key_tensor", "value_tensor"):
            buf = _sample_bytes(getattr(page, name, None), max_elems=max_elems)
            if buf:
                touched = True
                chunk += buf
        if chunk:
            h.update(b"\x00")
            h.update(chunk)
    return h.digest() if touched else None


# ---------------------------------------------------------------------------
# 归档记录
# ---------------------------------------------------------------------------
@dataclass
class ArchiveRecord:
    """单层的归档记录：结构指纹 + 内容摘要 + 可复用前缀长度。"""

    signature: TableSignature
    content: Optional[bytes] = None
    prefix_fingerprints: Tuple[Any, ...] = ()
    reusable_prefix_tokens: int = 0
    page_count: int = 0
    round_seq: int = 0
    archived_at: float = field(default_factory=time.time)

    def describe(self) -> str:
        return (
            "layer=%d pages=%d content=%s prefix_tokens=%d round=%d"
            % (
                self.signature.layer,
                self.page_count,
                "none" if self.content is None else self.content.hex()[:16],
                self.reusable_prefix_tokens,
                self.round_seq,
            )
        )


# ---------------------------------------------------------------------------
# 守卫主体
# ---------------------------------------------------------------------------
class ArchiveGuard:
    """跨轮归档的内容指纹守卫。

    生命周期与 ``page_manager`` 的 ``ram_archive`` 平行：归档时 ``remember``，
    导入时 ``verify``，导入成功后 ``note_import`` 记账。
    """

    def __init__(self) -> None:
        self._records: Dict[int, ArchiveRecord] = {}
        self._history: List[ArchiveRecord] = []
        self._lock = threading.RLock()
        self._checks = 0
        self._rejects = 0
        self._imports = 0
        self._invalidations = 0
        self._reject_reasons: Dict[str, int] = {}
        self._reject_reasons: Dict[str, int] = {}

    # -- 归档侧 -------------------------------------------------------------
    def remember(self, table: Any,
                 pages: Any = None,
                 prefix_fingerprints: Optional[Sequence[Any]] = None,
                 reusable_prefix_tokens: Optional[int] = None,
                 round_seq: Optional[int] = None) -> ArchiveRecord:
        """记录一次归档：结构指纹 + 内容摘要 + 可复用前缀长度。"""
        sig = TableSignature.from_table(table)
        if pages is None:
            pages = getattr(table, "ram_buffer", None)
            if not pages:
                pages = getattr(table, "pages", None)
        digest = content_digest(pages)
        if reusable_prefix_tokens is None:
            reusable_prefix_tokens = int(getattr(table, "_l3_prefix_tokens", 0) or 0)
        rec = ArchiveRecord(
            signature=sig,
            content=digest,
            prefix_fingerprints=tuple(prefix_fingerprints or ()),
            reusable_prefix_tokens=max(0, int(reusable_prefix_tokens)),
            page_count=len(pages) if pages is not None else 0,
            round_seq=int(round_seq or 0),
        )
        with self._lock:
            self._records[int(sig.layer)] = rec
            self._history.append(rec)
            if len(self._history) > _HISTORY_LIMIT:
                del self._history[: len(self._history) - _HISTORY_LIMIT]
        return rec

    # -- 导入侧 -------------------------------------------------------------
    def verify(self, table: Any,
               expected_fingerprints: Optional[Sequence[Any]] = None,
               digest: Optional[bytes] = None) -> Tuple[bool, str]:
        """判定能否把归档页导入到当前页表。返回 ``(ok, reason)``。"""
        if not guard_enabled():
            return True, REASON_OK
        sig = TableSignature.from_table(table)
        with self._lock:
            self._checks += 1
            rec = self._records.get(int(sig.layer))
            if rec is None:
                return True, REASON_NO_RECORD
            reason = rec.signature.first_mismatch(sig)
            if reason != REASON_OK:
                return self._reject_prefix(sig.layer, reason)
            if expected_fingerprints is not None and rec.prefix_fingerprints:
                if tuple(expected_fingerprints) != tuple(rec.prefix_fingerprints):
                    return self._reject_prefix(sig.layer, REASON_FINGERPRINT_MISMATCH)
            if strict_enabled() and digest is not None and rec.content is not None:
                if digest != rec.content:
                    return self._reject_prefix(sig.layer, REASON_FINGERPRINT_MISMATCH)
            return True, REASON_OK

    def _reject(self, reason: str) -> Tuple[bool, str]:
        self._rejects += 1
        self._reject_reasons[reason] = self._reject_reasons.get(reason, 0) + 1
        return False, reason

    def _reject_prefix(self, layer: Any, reason: str) -> Tuple[bool, str]:
        """拒绝导入，同时作废该层归档前缀证据。

        导入被拒说明归档页与当前页表已不是同一份内容，旧前缀长度若继续留着，
        宽松模式（``TDS_KV_PREFIX_OFFSET_STRICT=0``）会把它当成证据放行，
        造成位置错位的静默错误。故任何拒绝都必须连带清掉前缀证据。
        """
        self._invalidate_prefix(layer, reason)
        return self._reject(reason)

    def _invalidate_prefix(self, layer: Any, reason: str = "") -> int:
        """作废某层的归档前缀证据，返回被清掉的 token 数。"""
        try:
            key = int(layer)
        except (TypeError, ValueError):
            return 0
        with self._lock:
            rec = self._records.get(key)
            if rec is None:
                return 0
            dropped = int(rec.reusable_prefix_tokens or 0)
            if not dropped and not rec.prefix_fingerprints:
                return 0
            rec.reusable_prefix_tokens = 0
            rec.prefix_fingerprints = ()
            self._invalidations += 1
            return dropped

    # -- 记账与查询 ---------------------------------------------------------
    def note_import(self, table: Any, imported: int) -> None:
        with self._lock:
            self._imports += int(imported)
        if imported <= 0:
            return
        rec = self.record_of(getattr(table, "layer", -1))
        if rec is not None and rec.reusable_prefix_tokens:
            try:
                table._l3_prefix_tokens = int(rec.reusable_prefix_tokens)
            except Exception:
                pass

    def record_of(self, layer: Any) -> Optional[ArchiveRecord]:
        try:
            key = int(layer)
        except (TypeError, ValueError):
            return None
        with self._lock:
            return self._records.get(key)

    def reusable_prefix_tokens(self, layer: Any) -> int:
        """该层归档页可安全复用的前缀 token 数；无记录返回 0。"""
        rec = self.record_of(layer)
        return int(rec.reusable_prefix_tokens) if rec else 0

    def reusable_prefix_of_table(self, table: Any) -> int:
        return self.reusable_prefix_tokens(getattr(table, "layer", -1))

    # -- 维护 ---------------------------------------------------------------
    def reset(self) -> None:
        with self._lock:
            self._records.clear()
            self._history.clear()
            self._checks = 0
            self._rejects = 0
            self._imports = 0
            self._invalidations = 0
            self._reject_reasons.clear()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": guard_enabled(),
                "strict": strict_enabled(),
                "layers": len(self._records),
                "checks": self._checks,
                "rejects": self._rejects,
                "imports": self._imports,
                "prefix_invalidations": self._invalidations,
                "reject_reasons": dict(self._reject_reasons),
                "records": [r.describe() for r in self._history[-8:]],
            }


_GUARD: Optional[ArchiveGuard] = None
_GUARD_LOCK = threading.Lock()


def get_guard() -> ArchiveGuard:
    """进程级单例。"""
    global _GUARD
    if _GUARD is None:
        with _GUARD_LOCK:
            if _GUARD is None:
                _GUARD = ArchiveGuard()
    return _GUARD


def reset_guard() -> None:
    get_guard().reset()


def guard_stats() -> Dict[str, Any]:
    return get_guard().stats()
