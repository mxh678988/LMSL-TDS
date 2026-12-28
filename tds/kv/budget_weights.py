# -*- coding: utf-8 -*-
"""边界优先预算权重（P0-1）：把 KV / 阶段预算向入口与出口倾斜。

依据
----
Muon 曲率异质性实证（方案文档 §2.2 / 来源 S4）：首末两层贡献约 70% 的方向
锐度差距，中间层合计约 2%。等价结论——预算不该均摊，入口（分类 / 编码）
与出口（校验 / 解码）该拿更多配额，中间环节可以再降一档。

口径
----
- 原始权重：``w(0) = w(L-1) = alpha``，中间层 ``w(i) = beta``；
  默认 ``alpha:beta = 3:1``，即 ``ratio=3.0``。
- ``ratio=1.0`` 退化为均摊，等价改造前行为（可用于对照回归）。
- 分配按「份额 × 总量 + 最大余数法」取整，保证 **总和恒等于给定的总量**，
  不产生浮点残差，也不因取整把某一层饿成 0（除非总量小于层数）。

设计约束
--------
- 零第三方依赖，纯逻辑，不读环境、不碰显存；
- 不改变任何既有默认路径：调用方不传 ``ratio`` 时行为由其自身决定，
  本模块只提供纯函数；
- ``layers <= 0`` 返回空列表，不臆测层数。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

#: 默认边界/中间权重比（3:1，方案文档 P0-1 起点值）
DEFAULT_RATIO = 3.0

#: 判定「边界层」的语义说明，供报告与文档对齐
BOUNDARY_NOTE = "首末层为边界层（入口分类 / 出口校验），中间层降档"


def boundary_weights(layers: int, ratio: float = DEFAULT_RATIO) -> List[float]:
    """返回逐层原始权重（未归一）。

    :param layers: 层数；``<= 0`` 返回 ``[]``。
    :param ratio: 边界层权重 / 中间层权重；``<= 0`` 视为非法。
    :raises ValueError: ``ratio <= 0`` 或非有限值时。
    """
    n = int(layers or 0)
    if n <= 0:
        return []
    r = float(ratio)
    if not (r > 0.0) or r != r or r in (float("inf"), float("-inf")):
        raise ValueError("ratio 必须是有限正数，收到 %r" % (ratio,))
    if n == 1:
        return [r]
    if n == 2:
        return [r, r]
    return [r] + [1.0] * (n - 2) + [r]


def normalized_shares(layers: int, ratio: float = DEFAULT_RATIO) -> List[float]:
    """归一化份额（各层占比，和恒为 1.0；``layers<=0`` 返回 ``[]``）。"""
    w = boundary_weights(layers, ratio)
    if not w:
        return []
    total = sum(w)
    return [x / total for x in w]


def allocate(layers: int, total: float, ratio: float = DEFAULT_RATIO) -> List[int]:
    """把 ``total`` 按边界优先份额分配成整数向量，总和恒等于 ``int(total)``。

    采用最大余数法（Hamilton 法）：先取整数部分，再按余数从大到小补足，
    保证不出现「份额加总比总量少 1」这类取整漂移。

    :param total: 总量（如 token 数、页数、字节数）；``<= 0`` 时全 0。
    """
    n = int(layers or 0)
    if n <= 0:
        return []
    budget = int(total)
    if budget <= 0:
        return [0] * n
    shares = normalized_shares(n, ratio)
    raw = [budget * s for s in shares]
    base = [int(x) for x in raw]
    remain = budget - sum(base)
    if remain > 0:
        order = sorted(range(n), key=lambda i: (-(raw[i] - base[i]), i))
        for i in order[:remain]:
            base[i] += 1
    return base


def layer_quota(
    layers: int,
    total_tokens: float,
    *,
    ratio: float = DEFAULT_RATIO,
    min_tokens: int = 0,
) -> List[int]:
    """逐层 token 配额，可选每层下限 ``min_tokens``。

    下限通过「先保底再按份额分配余额」实现；余额不足时按比例退让，
    不虚增总量（返回总和可能小于 ``total_tokens``，但不会超过）。
    """
    n = int(layers or 0)
    if n <= 0:
        return []
    total = max(0, int(total_tokens))
    floor = max(0, int(min_tokens))
    if floor == 0:
        return allocate(n, total, ratio)
    guarantee = floor * n
    if guarantee >= total:
        # 余额不足以全员保底：按保底需求等比退让，保持总和不超过 total
        if guarantee == 0:
            return [0] * n
        each = total // n
        out = [each] * n
        for i in range(total - each * n):
            out[i] += 1
        return out
    rest = allocate(n, total - guarantee, ratio)
    return [floor + x for x in rest]


def describe(layers: int, ratio: float = DEFAULT_RATIO) -> Dict[str, Any]:
    """报告用摘要：层数、比值、边界/中间份额与归一性自证。"""
    shares = normalized_shares(layers, ratio)
    info: Dict[str, Any] = {
        "layers": int(layers or 0),
        "ratio": float(ratio),
        "note": BOUNDARY_NOTE,
    }
    if not shares:
        info.update({"boundary_share": None, "middle_share": None, "sum_share": 0.0})
        return info
    boundary = shares[0] + (shares[-1] if len(shares) > 1 else 0.0)
    middle = 1.0 - boundary
    info.update({
        "boundary_share": round(boundary, 6),
        "middle_share": round(middle, 6),
        "boundary_layer_share": round(shares[0], 6),
        "middle_layer_share": round(shares[1], 6) if len(shares) > 2 else None,
        "sum_share": round(sum(shares), 12),
    })
    return info


def is_uniform(layers: int, ratio: float = DEFAULT_RATIO, tol: float = 1e-9) -> bool:
    """是否等价均摊（用于对照：``ratio=1`` 即改造前均摊行为）。"""
    shares = normalized_shares(layers, ratio)
    if not shares:
        return True
    first = shares[0]
    return all(abs(s - first) <= tol for s in shares)


def rebalance_by_quota(
    values: List[float], ratio: float = DEFAULT_RATIO
) -> List[float]:
    """把已有逐层数值按边界优先重新加权并保持总量不变。

    用途：调用方已有「均摊结果」时，可在不改变总量的前提下把配额搬到边界层。
    """
    n = len(values)
    if n <= 0:
        return []
    total = float(sum(values))
    if total <= 0:
        return [0.0] * n
    shares = normalized_shares(n, ratio)
    return [total * s for s in shares]


def effective_ratio(layers: int, weights: Optional[List[float]]) -> Optional[float]:
    """反解实际权重比（边界层均值 / 中间层均值），供门禁核对配置是否生效。"""
    if not weights:
        return None
    n = int(layers or len(weights))
    if n <= 2:
        if not weights:
            return None
        return 1.0
    boundary = (float(weights[0]) + float(weights[-1])) / 2.0
    middle = sum(float(x) for x in weights[1:-1]) / float(n - 2)
    if middle <= 0:
        return None
    return boundary / middle


__all__ = [
    "DEFAULT_RATIO",
    "BOUNDARY_NOTE",
    "allocate",
    "boundary_weights",
    "describe",
    "effective_ratio",
    "is_uniform",
    "layer_quota",
    "normalized_shares",
    "rebalance_by_quota",
]
