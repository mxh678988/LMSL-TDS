"""按残差协方差有效秩定精度档（P0-4）。

问题
----
此前的 KV 精度决策只有两个层级：全模型一个档位（fp16 / int8 / int4），
或者干脆「没测过就按最保守来」。但各层 KV 残差的可压缩性本来就不一样：
残差能量集中在少数方向（低秩）的层，量化损伤小，可以放心降档；残差在各维
均匀铺开（近满秩）的层，降档直接伤分布。一刀切等于「用自己的短板给整机定档」。

口径
----
- 有效秩用**参与比**（participation ratio）：``PR = (Σλ)² / Σλ²``，
  全等特征值时为维数 n，单一方向集中时为 1，因此 ``PR/n ∈ (0, 1]``；
- 只吃**对角方差**（每层每维残差方差）即可算，不引入 numpy、不做矩阵分解，
  在无 GPU 的单测环境同样可跑；
- 这里的结论是**定档先验**，最终是否放行仍以 ``kv_precision`` 的实测门为准，
  门没过一律不得降档（本模块只给建议，不给许可）。

与 P0-1 的关系
--------------
边界层（首/末）即便秩不低也不该降档——它们承载全局信息与输出头。因此定档时
叠加 :mod:`tds.kv.layer_weights` 的层权重：边界层在秩给出的位宽上再加 ``bonus``，
上限不超过 ``high_bits``。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .layer_weights import (
    DEFAULT_BOUNDARY_ALPHA,
    DEFAULT_EDGE_WIDTH,
    DEFAULT_HIGH_BITS,
    DEFAULT_LOW_BITS,
    DEFAULT_MIDDLE_BETA,
    normalized_layer_weights,
)

DEFAULT_RANK_FLOOR = 0.15   # rank_ratio ≤ floor → 最低档（残差高度集中）
DEFAULT_RANK_CEIL = 0.60    # rank_ratio ≥ ceil → 最高档（残差铺满，别动）
DEFAULT_BOUNDARY_BONUS = 2.0  # 边界层在秩定档基础上加的位宽（上限 high_bits）

__all__ = [
    "DEFAULT_RANK_FLOOR",
    "DEFAULT_RANK_CEIL",
    "DEFAULT_BOUNDARY_BONUS",
    "participation_ratio",
    "effective_rank",
    "rank_ratio",
    "samples_variances",
    "bits_from_rank",
    "tier_from_bits",
    "RankPlan",
    "plan_precision",
]


def participation_ratio(values: Sequence[float]) -> float:
    """参与比 ``(Σλ)² / Σλ²``：方差/特征值越均匀越大，越集中在少数维越小。

    负值按 0 处理（数值误差可能给出极小负特征值）；全零返回 0.0。
    """
    xs = [max(0.0, float(v)) for v in values]
    if not xs:
        return 0.0
    s1 = sum(xs)
    if s1 <= 0:
        return 0.0
    s2 = sum(v * v for v in xs)
    if s2 <= 0:
        return 0.0
    return (s1 * s1) / s2


def effective_rank(values: Sequence[float]) -> float:
    """有效秩 = 参与比（语义别名，便于与文献口径对齐）。"""
    return participation_ratio(values)


def rank_ratio(values: Sequence[float]) -> float:
    """归一化有效秩：``PR / n``，落在 (0, 1]；空输入返回 0.0。"""
    xs = [max(0.0, float(v)) for v in values]
    if not xs:
        return 0.0
    return participation_ratio(xs) / float(len(xs))


def samples_variances(rows: Sequence[Sequence[float]]) -> List[float]:
    """由残差样本（每行一个 token 的残差向量）求各维方差（总体方差）。

    维度不一致或空样本返回 ``[]``——不猜维度。
    """
    data = [list(map(float, r)) for r in rows if r]
    if not data:
        return []
    dim = len(data[0])
    if any(len(r) != dim for r in data):
        return []
    n = float(len(data))
    means = [sum(r[d] for r in data) / n for d in range(dim)]
    return [sum((r[d] - means[d]) ** 2 for r in data) / n for d in range(dim)]


def bits_from_rank(ratio: float, *, low_bits: float = DEFAULT_LOW_BITS,
                   high_bits: float = DEFAULT_HIGH_BITS,
                   floor: float = DEFAULT_RANK_FLOOR,
                   ceil: float = DEFAULT_RANK_CEIL) -> float:
    """把归一化有效秩映射成位宽：秩低给低档，秩高给高档，两端裁剪。

    ``ceil <= floor`` 视为配置错误，直接返回 ``high_bits``（保守优先）。
    """
    lo = float(low_bits)
    hi = float(high_bits)
    if hi < lo:
        lo, hi = hi, lo
    f = float(floor)
    c = float(ceil)
    if c <= f:
        return hi
    t = (float(ratio) - f) / (c - f)
    t = 0.0 if t < 0 else (1.0 if t > 1 else t)
    return lo + (hi - lo) * t


def tier_from_bits(bits: float) -> str:
    """位宽 → 档位名：≤8.5 记 int8，≤12.5 记 fp8，其余 fp16。"""
    b = float(bits)
    if b <= 8.5:
        return "int8"
    if b <= 12.5:
        return "fp8"
    return "fp16"


@dataclass
class RankPlan:
    """逐层定档结果（建议，不含放行许可）。"""

    layers: int = 0
    rank_ratios: List[float] = field(default_factory=list)   # 每层归一化有效秩
    bits: List[float] = field(default_factory=list)          # 每层目标位宽
    tiers: List[str] = field(default_factory=list)           # 每层档位名
    mean_rank_ratio: float = 0.0
    boundary_layers: List[int] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def low_precision_layers(self, threshold_bits: float = 12.5) -> List[int]:
        """位宽低于阈值的层号（可降档候选）。"""
        return [i for i, b in enumerate(self.bits) if b < float(threshold_bits)]


def plan_precision(
    variances_by_layer: Sequence[Sequence[float]],
    *,
    low_bits: float = DEFAULT_LOW_BITS,
    high_bits: float = DEFAULT_HIGH_BITS,
    floor: float = DEFAULT_RANK_FLOOR,
    ceil: float = DEFAULT_RANK_CEIL,
    boundary_bonus: float = DEFAULT_BOUNDARY_BONUS,
    layer_weights: Optional[Sequence[float]] = None,
    alpha: float = DEFAULT_BOUNDARY_ALPHA,
    beta: float = DEFAULT_MIDDLE_BETA,
    edge_width: int = DEFAULT_EDGE_WIDTH,
) -> RankPlan:
    """按每层残差方差给逐层位宽建议。

    Parameters
    ----------
    variances_by_layer:
        每层一个方差向量（同层各维残差方差）；某层为空则该层按最高档处理
        （无证据不降档）。
    boundary_bonus:
        边界层在秩定档结果上追加的位宽（``layer_weights`` 给出时按其偏离
        均值的程度缩放，否则只看边界位置）。
    """
    rows = list(variances_by_layer or [])
    n = len(rows)
    plan = RankPlan(layers=n)
    if n == 0:
        plan.reasons.append("无层数据，不出定档")
        return plan

    lo = float(low_bits)
    hi = float(high_bits)
    if hi < lo:
        lo, hi = hi, lo

    ratios: List[float] = []
    for i, vals in enumerate(rows):
        r = rank_ratio(vals)
        ratios.append(r)
        if r <= 0.0:
            plan.reasons.append(f"第 {i} 层无有效方差，按最高档 {hi:g} 处理")

    if layer_weights is not None:
        base_w = [float(x) for x in layer_weights]
        if len(base_w) != n:
            plan.reasons.append("层权重长度与层数不一致，忽略边界加成")
            base_w = []
    else:
        base_w = normalized_layer_weights(n, alpha=alpha, beta=beta,
                                          edge_width=edge_width)
    mean_w = (sum(base_w) / float(n)) if base_w else 0.0

    bits: List[float] = []
    tiers: List[str] = []
    boundary: List[int] = []
    for i, r in enumerate(ratios):
        if r <= 0.0:
            b = hi
        else:
            b = bits_from_rank(r, low_bits=lo, high_bits=hi, floor=floor, ceil=ceil)
            if base_w and mean_w > 0 and base_w[i] > mean_w * 1.01:
                share = base_w[i] / mean_w - 1.0
                b = min(hi, b + float(boundary_bonus) * min(1.0, share))
                boundary.append(i)
        bits.append(round(b, 2))
        tiers.append(tier_from_bits(b))

    plan.rank_ratios = [round(x, 6) for x in ratios]
    plan.bits = bits
    plan.tiers = tiers
    plan.boundary_layers = boundary
    valid = [x for x in ratios if x > 0]
    plan.mean_rank_ratio = round(sum(valid) / len(valid), 6) if valid else 0.0
    cands = plan.low_precision_layers()
    if not cands:
        plan.reasons.append("全部层秩偏高，不建议任何层降档")
    else:
        plan.reasons.append(
            "可降档层 {} 个（层号 {}），高位层 {} 个".format(
                len(cands), cands[:8], n - len(cands)))
    return plan
