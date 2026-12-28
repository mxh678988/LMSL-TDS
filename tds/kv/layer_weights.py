"""层权重与层预算分配：把「边界层更值钱」写成一个可算的纯函数。

依据
----
长上下文推理里各层注意力并不等价：首层（接嵌入）与末层（接输出头）承载
全局/答案相关的信息流，中间层更多做局部的特征重组；把有限的 KV 显存与
位宽按「边界高保真、中间可压缩」分配，比全层均匀分配更省显存且不丢关键信息。

本模块只做纯计算，不碰显存、不碰调度：

* :func:`layer_weight_profile` —— 每层权重（未归一化）：边界 α、中间 β；
* :func:`normalized_layer_weights` —— 归一化到和为 1；
* :func:`weighted_kv_factor` —— 加权平均倍数（= 边界保真的显存代价），
  全层均匀时为 1.0；
* :func:`allocate_layer_budget` —— 把总 token 预算按权重切到每层，
  最大余数法保证**总量严格守恒**（多一个少一个都不许）；
* :func:`layer_precision_bits` —— 每层目标位宽（边界高位、中间低位）。

设计约束
--------
- stdlib only，无第三方依赖；
- ``layers <= 0`` 一律返回空结果，不臆测层数；
- ``alpha == beta`` 时结果与均匀分配**逐位相同**，便于作为回归基线。
"""
from __future__ import annotations

from typing import Any, List, Optional, Sequence

DEFAULT_BOUNDARY_ALPHA = 3.0    # 边界层权重：α:β = 3:1 起步（方案 P0-1 起始值）
DEFAULT_MIDDLE_BETA = 1.0
DEFAULT_EDGE_WIDTH = 1          # 边界宽度：首、末各取几层算「边界」
DEFAULT_HIGH_BITS = 16.0        # 边界层目标位宽
DEFAULT_LOW_BITS = 8.0          # 中间层目标位宽

__all__ = [
    "DEFAULT_BOUNDARY_ALPHA",
    "DEFAULT_MIDDLE_BETA",
    "DEFAULT_EDGE_WIDTH",
    "DEFAULT_HIGH_BITS",
    "DEFAULT_LOW_BITS",
    "layer_weight_profile",
    "normalized_layer_weights",
    "weighted_kv_factor",
    "allocate_layer_budget",
    "layer_precision_bits",
]


def _edge_count(layers: int, edge_width: int) -> int:
    """边界层数（单侧）：不许超过一半，否则「边界」吃掉整个模型。"""
    if layers <= 1:
        return layers
    return max(0, min(int(edge_width), layers // 2))


def layer_weight_profile(layers: Any, *, alpha: float = DEFAULT_BOUNDARY_ALPHA,
                         beta: float = DEFAULT_MIDDLE_BETA,
                         edge_width: int = DEFAULT_EDGE_WIDTH) -> List[float]:
    """每层权重（未归一化）：首末 ``edge_width`` 层取 α，其余取 β。

    ``layers <= 0`` 返回 ``[]``；``layers == 1`` 唯一层即边界，取 α。
    """
    try:
        n = int(layers or 0)
    except (TypeError, ValueError):
        return []
    if n <= 0:
        return []
    a = float(alpha)
    b = float(beta)
    if n == 1:
        return [a]
    edge = _edge_count(n, edge_width)
    if edge <= 0:
        return [b] * n
    return [a] * edge + [b] * (n - 2 * edge) + [a] * edge


def normalized_layer_weights(layers: Any, *, alpha: float = DEFAULT_BOUNDARY_ALPHA,
                             beta: float = DEFAULT_MIDDLE_BETA,
                             edge_width: int = DEFAULT_EDGE_WIDTH) -> List[float]:
    """归一化层权重（和为 1）；空模型返回 ``[]``。"""
    raw = layer_weight_profile(layers, alpha=alpha, beta=beta, edge_width=edge_width)
    total = sum(raw)
    if total <= 0:
        return []
    return [w / total for w in raw]


def weighted_kv_factor(layers: Any, *, alpha: float = DEFAULT_BOUNDARY_ALPHA,
                       beta: float = DEFAULT_MIDDLE_BETA,
                       edge_width: int = DEFAULT_EDGE_WIDTH) -> float:
    """加权平均倍数：边界保真相对全层均匀的显存代价。

    口径：以中间层权重 β 为基准（β 归一到 1），返回平均权重
    ``mean(w) / β``。因此

    * α == β（对称/均匀策略）→ 恒为 1.0，与 β 的绝对取值无关；
    * α:β = 3:1、4 层 → 2.0；8 层 → 1.5。

    这个数是「边界保真要多付几倍 KV 显存」，必须真的乘进预算，
    否则就是既按层分配又按均匀口径占用，凭空多要显存。
    """
    raw = layer_weight_profile(layers, alpha=alpha, beta=beta, edge_width=edge_width)
    if not raw:
        return 1.0
    base = float(beta)
    if base <= 0:
        return 1.0
    return (float(sum(raw)) / float(len(raw))) / base


def allocate_layer_budget(total_tokens: Any, weights: Sequence[float]) -> List[int]:
    """把总预算按权重切到每层；总量严格守恒（最大余数法）。

    ``total_tokens <= 0`` 或权重为空 → ``[]``；权重和为 0 → 平均分配。
    """
    try:
        total = int(total_tokens)
    except (TypeError, ValueError):
        return []
    n = len(weights)
    if total <= 0 or n == 0:
        return []
    w = [max(0.0, float(x)) for x in weights]
    s = sum(w)
    if s <= 0:
        w = [1.0] * n
        s = float(n)
    raw = [total * x / s for x in w]
    base = [int(x) for x in raw]
    short = total - sum(base)
    if short > 0:
        # 余数大的先补；同样大时按层号先后，保证结果确定（同输入同输出）
        order = sorted(range(n), key=lambda i: (-(raw[i] - base[i]), i))
        for i in order[:short]:
            base[i] += 1
    elif short < 0:
        order = sorted(range(n), key=lambda i: (raw[i] - base[i], -i))
        for i in order[:(-short)]:
            if base[i] > 0:
                base[i] -= 1
    return base


def layer_precision_bits(layers: Any, *, high_bits: float = DEFAULT_HIGH_BITS,
                         low_bits: float = DEFAULT_LOW_BITS,
                         edge_width: int = DEFAULT_EDGE_WIDTH,
                         alpha: float = DEFAULT_BOUNDARY_ALPHA,
                         beta: float = DEFAULT_MIDDLE_BETA) -> List[float]:
    """每层目标位宽：边界层 ``high_bits``、中间层 ``low_bits``。

    边界/中间按与 :func:`layer_weight_profile` **同一套边界判定**，避免出现
    「权重算边界、位宽算中间」的口径错位（这类错位最难查）。
    """
    raw = layer_weight_profile(layers, alpha=alpha, beta=beta, edge_width=edge_width)
    if not raw:
        return []
    return _bits_from_profile(raw, float(high_bits), float(low_bits))


def _bits_from_profile(profile: Sequence[float], high_bits: float,
                       low_bits: float) -> List[float]:
    """按权重大小映射位宽：取到最大权重（边界）的层给高位，其余给低位。"""
    if not profile:
        return []
    top = max(profile)
    out: List[float] = []
    for w in profile:
        out.append(float(high_bits) if w >= top else float(low_bits))
    return out
