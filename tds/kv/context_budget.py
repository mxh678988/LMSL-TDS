"""上下文预算自动计算：按硬件显存反推安全上下文长度。

口径
----
显存预算 - 权重 - 工作区 - 预留 = 可分配给 KV Cache 的显存；
再按单 token KV 占用（2 × layers × kv_heads × head_dim × dtype_bytes）反推
最大上下文 token 数，并对齐到 chunk 粒度给出"安全值"。

三才视角
--------
L0（显存）放得下的上下文 → 建议值；放不下时由 KV 分页引擎把冷页换出到
L1（RAM）/ L2（SSD），因此本模块给出的 safe 值是可无压力驻留的上限，
并非硬性容量上限。

设计约束
--------
- 零第三方依赖，与 tds.registry.estimate 共用估算口径；
- 无 KV 维度（非 text_encoder / llm）时返回 max_ctx_tokens=None（不受
  上下文显存约束），不臆测。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from ..registry.estimate import (
    DEFAULT_ACTIVATION_RATIO,
    estimate_footprint,
    estimate_kv_mb,
)
from .layer_weights import (
    DEFAULT_BOUNDARY_ALPHA,
    DEFAULT_EDGE_WIDTH,
    DEFAULT_MIDDLE_BETA,
    allocate_layer_budget,
    layer_weight_profile,
    normalized_layer_weights,
    weighted_kv_factor,
)


@dataclass
class ContextBudget:
    """上下文预算结果（单位：token / MB）。"""

    max_ctx_tokens: Optional[int]      # 理论上限；None = 无 KV 约束
    safe_ctx_tokens: Optional[int]     # 对齐 chunk 的安全建议值
    kv_mb: float = 0.0                 # 建议上下文对应的 KV 显存
    weights_mb: float = 0.0            # 权重显存
    workspace_mb: float = 0.0          # 工作区显存
    headroom_mb: float = 0.0           # 预算剩余余量
    basis: str = "hardware"            # hardware / manual / unbounded / no_budget
    # ---- 边界优先层权重（P0-1）：默认关闭，关闭时下面几项保持中性值 ----
    layer_weighting: bool = False      # 是否启用边界优先分配
    weighted_kv_factor: float = 1.0    # 边界保真相对均匀分配的显存倍数（均匀=1.0）
    layer_weights: Optional[List[float]] = None   # 归一化层权重（和为 1）
    layer_token_budget: Optional[List[int]] = None  # 每层分配到的 token 预算
    boundary_alpha: float = 0.0        # 生效的边界层权重 α
    boundary_beta: float = 0.0         # 生效的中间层权重 β

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def suggest_context(
    spec: Any,
    vram_budget_mb: float,
    reserve_mb: float = 0.0,
    chunk_tokens: int = 256,
    activation_ratio: float = DEFAULT_ACTIVATION_RATIO,
    layer_weighting: bool = False,
    boundary_alpha: float = DEFAULT_BOUNDARY_ALPHA,
    boundary_beta: float = DEFAULT_MIDDLE_BETA,
    edge_width: int = DEFAULT_EDGE_WIDTH,
) -> ContextBudget:
    """按显存预算反推安全上下文长度。

    Parameters
    ----------
    spec:
        具备 files/sizes/params_b/quant_bits/layers/kv_heads/head_dim 字段的
        模型目录条目（ModelSpec 契约，鸭子类型）。
    vram_budget_mb:
        可用显存预算（MB）。传硬件可用显存或 TDSConfig.vram_budget_mb。
    reserve_mb:
        预留显存（防 OOM 抖动）。
    chunk_tokens:
        安全值对齐粒度（默认 256，与 TDSConfig.chunk_tokens 一致）。
    layer_weighting:
        启用边界优先分配（P0-1）。默认 **False**，此时计算路径与改造前逐位一致。
        开启后边界层按 α、中间层按 β 计权，等效 KV 单 token 占用乘以加权平均倍数
        ``weighted_kv_factor``——「边界保真」不是白拿的，要用容量去换，账必须记在
        同一个预算里，否则就变成凭空多加显存。
    """
    fp = estimate_footprint(spec, ctx_tokens=1, activation_ratio=activation_ratio)
    weights = fp.weights_mb
    workspace = fp.workspace_mb

    layers = int(getattr(spec, "layers", 0) or 0)
    lw = bool(layer_weighting)
    factor = (weighted_kv_factor(layers, alpha=boundary_alpha, beta=boundary_beta,
                                edge_width=edge_width) if lw else 1.0)
    raw_profile: List[float] = (layer_weight_profile(
        layers, alpha=boundary_alpha, beta=boundary_beta,
        edge_width=edge_width) if lw else [])
    extra: Dict[str, Any] = {
        "layer_weighting": lw,
        "weighted_kv_factor": round(factor, 6),
        "boundary_alpha": float(boundary_alpha) if lw else 0.0,
        "boundary_beta": float(boundary_beta) if lw else 0.0,
    }
    if raw_profile:
        extra["layer_weights"] = [round(x, 8) for x in
                                  normalized_layer_weights(layers, alpha=boundary_alpha,
                                                           beta=boundary_beta,
                                                           edge_width=edge_width)]

    kv_per_token = estimate_kv_mb(
        layers,
        int(getattr(spec, "kv_heads", 0) or 0),
        int(getattr(spec, "head_dim", 0) or 0),
        1,
    )
    if kv_per_token <= 0:
        # 无 KV 维度：上下文不受显存约束
        return ContextBudget(
            max_ctx_tokens=None,
            safe_ctx_tokens=None,
            kv_mb=0.0,
            weights_mb=round(weights, 2),
            workspace_mb=round(workspace, 2),
            headroom_mb=round(max(0.0, vram_budget_mb - weights - workspace), 2),
            basis="unbounded",
            **extra,
        )

    # 边界优先 = 边界层高保真，代价按加权平均倍数记进同一个预算（不凭空加显存）
    kv_eff = kv_per_token * factor
    remaining = vram_budget_mb - weights - workspace - reserve_mb
    if remaining <= 0:
        return ContextBudget(
            max_ctx_tokens=0,
            safe_ctx_tokens=0,
            kv_mb=0.0,
            weights_mb=round(weights, 2),
            workspace_mb=round(workspace, 2),
            headroom_mb=round(remaining, 2),
            basis="no_budget",
            **extra,
        )

    max_ctx = int(remaining / kv_eff)
    safe_ctx = int(max_ctx / chunk_tokens) * chunk_tokens
    if max_ctx > 0 and safe_ctx <= 0:
        safe_ctx = chunk_tokens
    kv_used = safe_ctx * kv_eff
    if raw_profile:
        extra["layer_token_budget"] = allocate_layer_budget(safe_ctx, raw_profile)
    return ContextBudget(
        max_ctx_tokens=max_ctx,
        safe_ctx_tokens=safe_ctx,
        kv_mb=round(kv_used, 2),
        weights_mb=round(weights, 2),
        workspace_mb=round(workspace, 2),
        headroom_mb=round(remaining - kv_used, 2),
        basis="hardware",
        **extra,
    )
