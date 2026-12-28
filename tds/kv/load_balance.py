"""层预算的负载反馈（单步原始-对偶，P0-2）。

问题
----
P0-1 的「边界优先」是**开环**的静态分配：给出 α:β 就固定了每层配额。真实
运行里某层可能因为注意力集中/长尾上下文而持续吃超配额，静态分配只会让超支
一直记在总账上，谁也拉不回来。

做法
----
把「每层占用 ≤ 目标份额」写成约束，用对偶变量（每层一个价格 ``b_i``）做单步
梯度上升：

    b_i ← clip(b_i + μ · (target_i − load_i), −cap, +cap)

**方向必须讲清楚**：``load_i > target_i`` 表示该层超用，此时 ``b_i`` 下降；
分配权重取其指数 ``w_i · exp(b_i)``，于是超用层下一轮拿到的配额变少。反过来
写成 ``b_i + μ(load_i − target_i)`` 再配 ``exp(+b)``，就是正反馈发散——方向
错了公式看着一样，行为完全相反。

收敛性
------
``μ`` 上限 0.5（超了按 0.5 用并在 info 里记一笔），偏置夹在 ``±cap``；两者
共同保证单步不会把权重推到 0 或爆掉，也不会因为一次离群抖动把层饿死。

边界
----
长度不一致、全零负载、空输入一律原样返回——不猜、不补、不归一化到假数据上。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "DEFAULT_MU",
    "DEFAULT_CAP",
    "MAX_MU",
    "normalize_loads",
    "update_biases",
    "apply_biases",
    "step",
    "reallocate",
]

DEFAULT_MU = 0.25
DEFAULT_CAP = 2.0
MAX_MU = 0.5


def normalize_loads(loads: Any) -> List[float]:
    """把每层负载（页数/字节数/占用率）归一成份额。

    负值按 0 处理；全零或非数值返回 ``[]``（无从判断谁超谁欠）。
    """
    if not loads:
        return []
    vals: List[float] = []
    for x in loads:
        try:
            v = float(x)
        except (TypeError, ValueError):
            return []
        vals.append(max(0.0, v))
    total = sum(vals)
    if total <= 0:
        return []
    return [v / total for v in vals]


def _clip_mu(mu: Any) -> float:
    try:
        m = float(mu)
    except (TypeError, ValueError):
        return DEFAULT_MU
    if m <= 0:
        return 0.0
    return MAX_MU if m > MAX_MU else m


def update_biases(
    biases: Sequence[float],
    loads: Sequence[float],
    targets: Optional[Sequence[float]] = None,
    *,
    mu: float = DEFAULT_MU,
    cap: float = DEFAULT_CAP,
) -> List[float]:
    """单步原始-对偶更新：``b_i += μ·(target_i − load_i)``，夹在 ±cap。

    ``loads`` 与 ``targets`` 须为同长度的份额序列（和为 1 最佳，未归一化时按
    传入值直接相减）；``targets`` 省略时取均匀份额。
    """
    n = len(biases)
    if n == 0 or len(loads) != n:
        return [float(b) for b in biases]
    if targets is None:
        tgt = [1.0 / float(n)] * n
    else:
        if len(targets) != n:
            return [float(b) for b in biases]
        tgt = [float(t) for t in targets]
    step_mu = _clip_mu(mu)
    c = abs(float(cap)) if cap else DEFAULT_CAP
    out: List[float] = []
    for i in range(n):
        b = float(biases[i]) + step_mu * (tgt[i] - float(loads[i]))
        if b > c:
            b = c
        elif b < -c:
            b = -c
        out.append(round(b, 6))
    return out


def apply_biases(weights: Sequence[float], biases: Sequence[float]) -> List[float]:
    """``w_i · exp(b_i)`` 后归一；长度不符或不可用时返回原权重（归一化）。"""
    w = [max(0.0, float(x)) for x in weights]
    if not w:
        return []
    if len(biases) != len(w):
        total = sum(w)
        return [x / total for x in w] if total > 0 else w
    import math

    b = [float(x) for x in biases]
    top = max(b) if b else 0.0
    raw = [w[i] * math.exp(b[i] - top) for i in range(len(w))]   # 减 max 防溢出
    total = sum(raw)
    if total <= 0:
        return [1.0 / len(w)] * len(w)
    return [x / total for x in raw]


def step(
    weights: Sequence[float],
    loads: Any,
    biases: Optional[Sequence[float]] = None,
    *,
    targets: Optional[Sequence[float]] = None,
    mu: float = DEFAULT_MU,
    cap: float = DEFAULT_CAP,
) -> Tuple[List[float], List[float], Dict[str, Any]]:
    """一步闭环：更新偏置 → 调制权重 → 归一。

    返回 ``(weights, biases, info)``。负载不可用（全零/长度不符）时不更新任何
    东西，``info["applied"]`` 为 False——静默调权重比不调更危险。
    """
    n = len(weights)
    base_b = [float(x) for x in biases] if biases is not None else []
    if len(base_b) != n:
        base_b = [0.0] * n
    info: Dict[str, Any] = {"applied": False, "mu": _clip_mu(mu), "cap": float(cap or DEFAULT_CAP)}
    if _clip_mu(mu) != float(mu):
        info["mu_clamped"] = True
    shares = normalize_loads(loads)
    if n == 0 or not shares or len(shares) != n:
        info["reason"] = "负载不可用，保持既有权重"
        total = sum(max(0.0, float(x)) for x in weights)
        norm = [max(0.0, float(x)) / total for x in weights] if total > 0 else list(weights)
        return norm, base_b, info
    new_b = update_biases(base_b, shares, targets, mu=mu, cap=cap)
    new_w = apply_biases(weights, new_b)
    info.update({
        "applied": True,
        "loads": [round(x, 6) for x in shares],
        "over": [i for i in range(n) if shares[i] > (targets[i] if targets else 1.0 / n)],
    })
    return new_w, new_b, info


def reallocate(
    total: Any,
    weights: Sequence[float],
    loads: Any,
    biases: Optional[Sequence[float]] = None,
    *,
    targets: Optional[Sequence[float]] = None,
    mu: float = DEFAULT_MU,
    cap: float = DEFAULT_CAP,
) -> Dict[str, Any]:
    """按负载反馈重算总量分配。返回 ``pages`` / ``weights`` / ``biases`` / ``info``。

    分配用量取自 :mod:`tds.kv.layer_weights` 的最大余数法，总量严格守恒。
    """
    from .layer_weights import allocate_layer_budget

    new_w, new_b, info = step(weights, loads, biases, targets=targets, mu=mu, cap=cap)
    pages = allocate_layer_budget(total, new_w)
    return {
        "pages": pages,
        "weights": [round(x, 6) for x in new_w],
        "biases": new_b,
        "info": info,
        "total": sum(pages),
    }
