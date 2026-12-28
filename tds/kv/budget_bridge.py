"""预算桥接（方向2·E2）：把运行时页表反推的 token 级 KV 计量接进太极规划器。

问题
----
E1 的 ``TaijiPlanner.plan`` 已支持 ``spec / vram_budget_mb / used_tokens``，
但 page_manager 调用时手里没有这三样东西，``plan.budget_tokens`` 恒为 None，
「上下文预算」这一维实际没落地——规划只剩预测与水位两维。

本模块提供运行时计量
--------------------
1. **每 token KV 字节**：从 PageTable 的 ``head_dim / num_kv_heads / dtype``
   反推（缺失时回退 ``page_size_bytes / page_size_tokens``）；跨层求和即
   一次前向在全部层上的单 token KV 占用。
2. **显存预算**：沿用 Phase2 口径——``TDS_KV_BUDGET_MB`` 固定字节优先，
   否则 ``TDS_KV_BUDGET_AUTO`` 比例 × 全 KV 驻留规模；两者都没设则
   ``available=False``（不臆测，宁可不出预算也不瞎给）。
3. **token 预算与 keep 页上限**：``tokens_budget = 预算字节 / 每 token 字节``，
   ``headroom = tokens_budget - 已处理 token``，再按页粒度折算成可保活页数，
   供 Phase3 预取限流（token 级 keep 决策）。
4. **ModelSpec 交叉校验**（可选）：传入目录条目时按其 layers/kv_heads/head_dim
   口径算一遍字节数，与页面反推值偏差 >30% 只记在 reason 里，**仍以页面为准**
   ——真实张量比目录估算可信。

设计约束
--------
- 零第三方依赖、不 import page_manager、不 import torch（全部鸭子类型），
  因此可在无宿主、无 GPU 的单测环境直接跑。
- 任何异常都返回 ``available=False`` 的空视图，绝不影响推理主路径。
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .layer_weights import (
    DEFAULT_BOUNDARY_ALPHA,
    DEFAULT_EDGE_WIDTH,
    DEFAULT_MIDDLE_BETA,
    allocate_layer_budget,
    layer_weight_profile,
)
from . import load_balance

MB = 1024.0 * 1024.0
_SPEC_DRIFT_TOLERANCE = 0.30   # ModelSpec 与页面反推的允许偏差

# PyTorch dtype 名 → 单元素字节（覆盖 KV 常见精度；未知按 fp16 处理）
_DTYPE_BYTES = {
    "float64": 8, "double": 8,
    "float32": 4, "float": 4, "fp32": 4,
    "float16": 2, "half": 2, "fp16": 2,
    "bfloat16": 2, "bf16": 2,
    "float8_e4m3fn": 1, "float8_e5m2": 1, "fp8": 1,
}


def _dtype_bytes(name: str) -> int:
    """dtype 名转字节数；无法识别时按 fp16（2 字节）。"""
    return _DTYPE_BYTES.get(str(name or "").strip().lower(), 2)


def _env_float(name: str) -> Optional[float]:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def table_layer_bytes_per_token(table: Any) -> int:
    """单层「每 token」KV 字节：2(Key+Value) × kv_heads × head_dim × itemsize。"""
    heads = int(getattr(table, "num_kv_heads", 0) or 0)
    dim = int(getattr(table, "head_dim", 0) or 0)
    if heads and dim:
        batch = max(1, int(getattr(table, "batch", 0) or 0))
        return 2 * heads * dim * _dtype_bytes(getattr(table, "dtype", "")) * batch
    # 回退：页字节 / 页 token
    page_bytes = int(getattr(table, "page_size_bytes", 0) or 0)
    page_tokens = int(getattr(table, "page_size_tokens", 0) or 0)
    if page_bytes and page_tokens:
        return max(1, page_bytes // page_tokens)
    return 0


def bytes_per_token(tables: Iterable[Any]) -> int:
    """全层合计的每 token KV 字节（一次前向在全部层上的占用）。"""
    return sum(table_layer_bytes_per_token(t) for t in tables)


def kv_total_bytes(tables: Iterable[Any]) -> int:
    """全层 KV 全驻留字节数（自适应预算的基准，口径同 page_manager）。"""
    total = 0
    for t in tables:
        key = getattr(t, "key_tensor", None)
        if key is not None:
            try:
                total += key.numel() * key.element_size() * 2
                continue
            except Exception:  # noqa: BLE001 - 非真张量的替身对象
                pass
        cap = int(getattr(t, "capacity_tokens", 0) or 0)
        if cap:
            total += table_layer_bytes_per_token(t) * cap
    return total


def spec_bytes_per_token(spec: Any) -> int:
    """按 ModelSpec 契约（layers/kv_heads/head_dim）估算每 token 字节。"""
    if spec is None:
        return 0
    try:
        layers = int(getattr(spec, "layers", 0) or 0)
        heads = int(getattr(spec, "kv_heads", 0) or 0)
        dim = int(getattr(spec, "head_dim", 0) or 0)
    except Exception:  # noqa: BLE001
        return 0
    if min(layers, heads, dim) <= 0:
        return 0
    return 2 * layers * heads * dim * 2  # 目录口径固定 fp16，与 estimate 一致


@dataclass
class BudgetView:
    """一次运行时预算解析结果（单位：token / MB）。"""

    available: bool = False
    layers: int = 0
    bytes_per_token: int = 0            # 全层单 token KV 字节
    tokens_budget: int = 0              # 预算换算出的可驻留 token 数
    used_tokens: int = 0                # 当前已处理 token（取各层最大值）
    headroom_tokens: int = 0            # 剩余可扩 token
    page_size_tokens: int = 0
    page_size_source: str = ""          # tables / fallback / none（E5-3 口径来源）
    max_keep_pages: int = 0             # 每层可额外保活/预取的页数上限
    vram_budget_mb: float = 0.0
    kv_total_mb: float = 0.0
    spec_bytes_per_token: int = 0
    basis: str = ""                     # env_fixed / env_ratio / none
    reason: str = ""
    # ---- 边界优先层权重（P0-1）：默认不参与，字段保持中性值 ----
    layer_weighting: bool = False       # 是否按层权重分配预算
    weighted_bytes_per_token: int = 0   # 按层权重加权的单 token 字节（0=未启用）
    layer_pages: Optional[List[int]] = None  # 每层可保活页数（边界层更多）

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def weighted_bytes_per_token(
    tables: Iterable[Any],
    *,
    alpha: float = DEFAULT_BOUNDARY_ALPHA,
    beta: float = DEFAULT_MIDDLE_BETA,
    edge_width: int = DEFAULT_EDGE_WIDTH,
    weights: Optional[Sequence[float]] = None,
) -> int:
    """按层权重加权的每 token KV 字节（边界层计 α、中间层计 β）。

    ``weights`` 显式给出时按其长度对齐 tables；长度不足的层按 β 兜底。
    口径意义：这是「边界保真」策略下的等效单 token 占用，用它去换 token
    预算才是自洽的；直接拿均匀口径算却按层分配，等于凭空多要显存。
    """
    rows = list(tables)
    if not rows:
        return 0
    if weights is None:
        base = layer_weight_profile(len(rows), alpha=alpha, beta=beta,
                                    edge_width=edge_width)
    else:
        base = [float(x) for x in weights]
    total = 0.0
    for i, t in enumerate(rows):
        w = base[i] if i < len(base) else float(beta)
        total += table_layer_bytes_per_token(t) * max(0.0, w)
    return int(round(total))


def layer_page_budget(
    total_pages: Any,
    layers: Any,
    *,
    alpha: float = DEFAULT_BOUNDARY_ALPHA,
    beta: float = DEFAULT_MIDDLE_BETA,
    edge_width: int = DEFAULT_EDGE_WIDTH,
    loads: Any = None,
    biases: Any = None,
    mu: Any = None,
    cap: Any = None,
) -> List[int]:
    """把总页数按层权重切到每层（边界层多给页），总量严格守恒。

    ``loads`` 给出时做一步负载反馈修正（见 :mod:`tds.kv.load_balance`）：超用
    的层下一轮少分页。``loads`` 缺省/不可用时与 P0-1 的静态分配**逐位一致**。
    """
    profile = layer_weight_profile(layers, alpha=alpha, beta=beta, edge_width=edge_width)
    if not profile:
        return []
    if loads:
        kw: Dict[str, Any] = {}
        if mu is not None:
            kw["mu"] = mu
        if cap is not None:
            kw["cap"] = cap
        weights, _b, _info = load_balance.step(profile, loads, biases, **kw)
        return allocate_layer_budget(total_pages, weights)
    return allocate_layer_budget(total_pages, profile)


def adaptive_layer_page_budget(
    total_pages: Any,
    layers: Any,
    *,
    loads: Any = None,
    biases: Any = None,
    alpha: float = DEFAULT_BOUNDARY_ALPHA,
    beta: float = DEFAULT_MIDDLE_BETA,
    edge_width: int = DEFAULT_EDGE_WIDTH,
    mu: Any = None,
    cap: Any = None,
) -> Dict[str, Any]:
    """带账本的层页预算：除每层页数外回传更新后的偏置与反馈信息。

    偏置需要在调用方（或页管理器）跨轮持久化，否则每轮都从 0 起步等于没反馈。
    """
    profile = layer_weight_profile(layers, alpha=alpha, beta=beta, edge_width=edge_width)
    if not profile:
        return {"pages": [], "weights": [], "biases": [], "total": 0,
                "info": {"applied": False, "reason": "层数为 0，无分配"}}
    kw: Dict[str, Any] = {}
    if mu is not None:
        kw["mu"] = mu
    if cap is not None:
        kw["cap"] = cap
    return load_balance.reallocate(total_pages, profile, loads, biases, **kw)


def _layer_weighting_enabled() -> bool:
    """环境开关：TDS_KV_LAYER_WEIGHTING 为 1/true/yes/on 时启用边界优先分配。"""
    raw = os.environ.get("TDS_KV_LAYER_WEIGHTING", "")
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def resolve(
    tables: Optional[List[Any]] = None,
    *,
    spec: Any = None,
    vram_budget_mb: Optional[float] = None,
    fallback_page_size_tokens: int = 0,
) -> BudgetView:
    """解析运行时预算；无预算依据时返回 available=False 的空视图。"""
    try:
        return _resolve(
            list(tables or []),
            spec=spec,
            vram_budget_mb=vram_budget_mb,
            fallback_page_size_tokens=fallback_page_size_tokens,
        )
    except Exception as exc:  # noqa: BLE001 - 旁路不允许抛出
        return BudgetView(available=False, reason="budget resolve degraded: {}".format(exc))


def _resolve(
    tables: List[Any],
    *,
    spec: Any,
    vram_budget_mb: Optional[float],
    fallback_page_size_tokens: int,
) -> BudgetView:
    view = BudgetView(layers=len(tables))
    bpt = bytes_per_token(tables)
    view.bytes_per_token = bpt
    if not bpt:
        view.reason = "无法反推每 token KV 字节（head_dim/num_kv_heads 缺失）"
        return view

    total_kv = kv_total_bytes(tables)
    view.kv_total_mb = round(total_kv / MB, 2)

    # ---- 显存预算：固定字节 > 比例 > 外部传入 ----
    budget_mb: Optional[float] = None
    basis = "none"
    fixed = _env_float("TDS_KV_BUDGET_MB")
    ratio = _env_float("TDS_KV_BUDGET_AUTO")
    if fixed and fixed > 0:
        budget_mb = fixed
        basis = "env_fixed"
    elif ratio and ratio > 0 and total_kv > 0:
        budget_mb = total_kv * ratio / MB
        basis = "env_ratio"
    elif vram_budget_mb and vram_budget_mb > 0:
        budget_mb = float(vram_budget_mb)
        basis = "param"
    if not budget_mb:
        view.basis = "none"
        view.reason = "未设置 TDS_KV_BUDGET_MB / TDS_KV_BUDGET_AUTO，不出预算"
        view.used_tokens = _used_tokens(tables)
        return view

    view.available = True
    view.vram_budget_mb = round(float(budget_mb), 2)
    view.basis = basis
    view.tokens_budget = int(budget_mb * MB / bpt)
    view.used_tokens = _used_tokens(tables)
    view.headroom_tokens = view.tokens_budget - view.used_tokens

    # E5-3 页口径：优先用页表实测 page_size_tokens；全局默认值仅在页表
    # 全部未报告时才兜底。旧实现无条件把 fallback 并入 max()，当全局默认
    # （TDS_PAGE_SIZE_TOKENS）大于实际页大小时会把可保活页数低估数倍。
    page_candidates = [int(getattr(t, "page_size_tokens", 0) or 0) for t in tables]
    reported = [c for c in page_candidates if c > 0]
    if reported:
        page_tokens = max(reported)   # 异构页表取最大页：keep 页数偏保守
        view.page_size_source = "tables"
    else:
        page_tokens = int(fallback_page_size_tokens or 0)
        view.page_size_source = "fallback" if page_tokens > 0 else "none"
    view.page_size_tokens = page_tokens
    if page_tokens > 0:
        view.max_keep_pages = max(0, view.headroom_tokens // page_tokens)

    # P0-1 边界优先：默认不改既有口径（tokens_budget / max_keep_pages 一律照旧），
    # 仅当 TDS_KV_LAYER_WEIGHTING 打开时追加「加权字节」与「分层页预算」两个字段，
    # 由上层自行决定是否改用边界层多保活的策略。
    if _layer_weighting_enabled():
        a = _env_float("TDS_KV_BOUNDARY_ALPHA") or DEFAULT_BOUNDARY_ALPHA
        b = _env_float("TDS_KV_BOUNDARY_BETA") or DEFAULT_MIDDLE_BETA
        view.layer_weighting = True
        view.weighted_bytes_per_token = weighted_bytes_per_token(
            tables, alpha=a, beta=b, edge_width=DEFAULT_EDGE_WIDTH)
        if page_tokens > 0 and view.max_keep_pages > 0:
            view.layer_pages = layer_page_budget(
                view.max_keep_pages, len(tables), alpha=a, beta=b,
                edge_width=DEFAULT_EDGE_WIDTH)

    # ---- ModelSpec 交叉校验（仅记录，不覆盖实测值）----
    spec_bpt = spec_bytes_per_token(spec)
    view.spec_bytes_per_token = spec_bpt
    if spec_bpt:
        drift = abs(spec_bpt - bpt) / float(bpt)
        if drift > _SPEC_DRIFT_TOLERANCE:
            view.reason = (
                "ModelSpec 口径 {} B/token 与页面实测 {} B/token 偏差 {:.0f}%，"
                "以页面实测为准".format(spec_bpt, bpt, drift * 100)
            )
    return view


def _used_tokens(tables: List[Any]) -> int:
    """当前已处理 token：取各层最大值（层间推进同步，取 max 即当前序列长度）。"""
    best = 0
    for t in tables:
        try:
            best = max(best, int(getattr(t, "_token_count", 0) or 0))
        except Exception:  # noqa: BLE001
            continue
    return best


def keep_page_limit(view: BudgetView, default: int = 0) -> int:
    """把预算视图折算成 Phase3 预取的页数上限；不可用时返回 default。"""
    if not view or not view.available or view.page_size_tokens <= 0:
        return default
    return max(0, view.max_keep_pages)


__all__ = [
    "BudgetView",
    "adaptive_layer_page_budget",
    "bytes_per_token",
    "keep_page_limit",
    "kv_total_bytes",
    "layer_page_budget",
    "resolve",
    "spec_bytes_per_token",
    "table_layer_bytes_per_token",
    "weighted_bytes_per_token",
]
