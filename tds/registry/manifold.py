# -*- coding: utf-8 -*-
"""流形探针（Manifold Probe，P1-2 漂移检测升级）。

旧探针是**单方向线性探针**：把观测压成一个标量（比如"登记体积 vs 实测体积"的比值），
再看这个标量有没有越过阈值。它有两个硬伤：

1. **只在一条轴上量**：整批条目同比例缩放与单条目畸变，压成标量后可能给出同一个数；
2. **没有反事实**：只能说"偏了"，不能说"往哪个方向偏、掰回去要多大劲"。

本模块按 Manifold Probe 的思路（S2，Llama 2-7b 上找到时间/空间流形并可沿流形 steering
因果改变输出）做三件事，全部零依赖（不 import numpy，纯 stdlib 迭代）：

- ``fit_manifold``：对一组观测拟合低维流形（协方差 + 幂迭代 + deflation，保留解释度
  ``var_keep`` 个方向）；
- ``angle_distance``：两套流形之间的**主角度**（principal angles）最大值 —— 角度距离
  对"整体缩放"不敏感（缩放不改变子空间朝向），对"结构畸变"极敏感，这正是线性探针
  分不开的两类漂移；
- ``steer_to``：把当前观测沿流形方向做一次**因果干预**（steering），回报残差下降比例 ——
  干预效果越高，说明这次漂移确实落在该流形的语义方向上，而不是噪声。

判读口径（默认值集中在模块顶部，测试与门禁共用）：

    angle < WARN_DEG 且 residual <= RESIDUAL_MAX  -> stable
    angle < FAIL_DEG 且 residual <= RESIDUAL_MAX*2 -> warn
    其余                                          -> drift
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

#: 主角度告警 / 判漂移阈值（度）
WARN_DEG = 5.0
FAIL_DEG = 15.0

#: 重构残差（未解释能量占比）上限
RESIDUAL_MAX = 0.25

#: 幂迭代参数
POWER_ITERS = 200
POWER_TOL = 1e-12

VERDICT_STABLE = "stable"
VERDICT_WARN = "warn"
VERDICT_DRIFT = "drift"


@dataclass(frozen=True)
class Manifold:
    """低维流形：中心 + 正交基 + 奇异值谱 + 残差比。"""

    center: Tuple[float, ...]
    basis: Tuple[Tuple[float, ...], ...]
    singular_values: Tuple[float, ...]
    explained_ratio: float
    residual_ratio: float
    samples: int
    dim: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "center": list(self.center),
            "basis": [list(v) for v in self.basis],
            "singular_values": list(self.singular_values),
            "explained_ratio": self.explained_ratio,
            "residual_ratio": self.residual_ratio,
            "samples": self.samples,
            "dim": self.dim,
        }


# --------------------------------------------------------------------------
# 基础线性代数（零依赖）
# --------------------------------------------------------------------------

def _as_points(points: Iterable[Sequence[float]]) -> List[List[float]]:
    rows: List[List[float]] = []
    width: Optional[int] = None
    for raw in points:
        row = [float(x) for x in raw]
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError("维度不一致：{} != {}".format(len(row), width))
        if not row:
            raise ValueError("空向量")
        rows.append(row)
    return rows


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: Sequence[float]) -> float:
    return math.sqrt(max(_dot(a, a), 0.0))


def _center(points: Sequence[Sequence[float]]) -> List[float]:
    n = len(points)
    dim = len(points[0])
    return [sum(p[i] for p in points) / n for i in range(dim)]


def _covariance_apply(centered: Sequence[Sequence[float]], v: Sequence[float]) -> List[float]:
    """y = C·v，C = (1/n)·XᵀX，用两次矩阵-向量乘避免显式建 C。"""
    n = len(centered)
    proj = [_dot(row, v) for row in centered]
    dim = len(v)
    return [sum(centered[i][j] * proj[i] for i in range(n)) / n for j in range(dim)]


def _power_iteration(centered: Sequence[Sequence[float]], dim: int,
                     exclude: Sequence[Sequence[float]]) -> Tuple[List[float], float]:
    """在排除已有方向后求最大特征向量与特征值（deflation）。"""
    v = [1.0 / math.sqrt(dim)] * dim
    # 初始向量若与已求方向共线则换一个（确定性选择，不引入随机）
    for k, e in enumerate(exclude):
        if abs(_dot(v, e)) > 0.9:
            v = [(1.0 if i == (k + 1) % dim else 0.0) for i in range(dim)]
            break
    eigenvalue = 0.0
    for _ in range(POWER_ITERS):
        w = _covariance_apply(centered, v)
        for e in exclude:
            proj = _dot(w, e)
            w = [wi - proj * ei for wi, ei in zip(w, e)]
        nw = _norm(w)
        if nw <= POWER_TOL:
            return ([0.0] * dim), 0.0
        w = [wi / nw for wi in w]
        # 符号稳定：让最大分量为正
        idx = max(range(dim), key=lambda i: abs(w[i]))
        if w[idx] < 0:
            w = [-wi for wi in w]
        move = _norm([a - b for a, b in zip(w, v)])
        v = w
        eigenvalue = nw
        if move <= POWER_TOL:
            break
    return v, max(eigenvalue, 0.0)


def fit_manifold(points: Iterable[Sequence[float]], *,
                 dim: Optional[int] = None,
                 var_keep: float = 0.9) -> Manifold:
    """拟合低维流形。

    ``dim`` 给定则固定维数；否则按 ``var_keep`` 累计解释度自动定维（至少 1 维，
    至多 min(d, n-1)）。
    """
    rows = _as_points(points)
    if len(rows) < 2:
        raise ValueError("至少需要 2 个样本才能拟合流形")
    n = len(rows)
    d = len(rows[0])
    center = _center(rows)
    centered = [[r[j] - center[j] for j in range(d)] for r in rows]

    total = sum(_dot(row, row) for row in centered) / n
    max_dim = max(1, min(d, n - 1))
    target = max_dim if dim is None else max(1, min(int(dim), max_dim))

    basis: List[List[float]] = []
    spectrum: List[float] = []
    for _ in range(target):
        vec, eig = _power_iteration(centered, d, basis)
        if eig <= 0.0:
            break
        basis.append(vec)
        spectrum.append(math.sqrt(eig))
        if dim is None:
            explained = sum(e * e for e in spectrum) / total if total > 0 else 0.0
            if explained >= float(var_keep):
                break

    if not basis:
        basis = [[1.0] + [0.0] * (d - 1)]
        spectrum = [0.0]

    captured = sum(e * e for e in spectrum)
    explained_ratio = round(captured / total, 6) if total > 0 else 1.0
    residual_ratio = round(max(0.0, 1.0 - explained_ratio), 6)
    return Manifold(center=tuple(center),
                    basis=tuple(tuple(v) for v in basis),
                    singular_values=tuple(round(s, 9) for s in spectrum),
                    explained_ratio=explained_ratio,
                    residual_ratio=residual_ratio,
                    samples=n,
                    dim=len(basis))


def project(model: Manifold, point: Sequence[float]) -> Tuple[float, ...]:
    """把点投到流形坐标系（去中心后在每个基方向上的坐标）。"""
    vec = [float(x) for x in point]
    if len(vec) != len(model.center):
        raise ValueError("维度不一致：{} != {}".format(len(vec), len(model.center)))
    delta = [v - c for v, c in zip(vec, model.center)]
    return tuple(round(_dot(delta, b), 9) for b in model.basis)


def reconstruct(model: Manifold, point: Sequence[float]) -> List[float]:
    """用流形基重构该点（丢掉法向分量）。"""
    vec = [float(x) for x in point]
    if len(vec) != len(model.center):
        raise ValueError("维度不一致：{} != {}".format(len(vec), len(model.center)))
    coords = project(model, vec)
    out = list(model.center)
    for coord, basis in zip(coords, model.basis):
        out = [o + coord * b for o, b in zip(out, basis)]
    return out


def residual(model: Manifold, point: Sequence[float]) -> float:
    """点相对该流形的重构残差（欧氏距离）。"""
    vec = [float(x) for x in point]
    rec = reconstruct(model, vec)
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(vec, rec)))


def _principal_cosines(a: Manifold, b: Manifold) -> List[float]:
    """两子空间的主角余弦：对 M = A·Bᵀ 做 2x2/k×k 特征分解（这里用幂迭代取谱）。"""
    k = min(len(a.basis), len(b.basis))
    # 构造 MᵀM 的特征值 —— 主角余弦 = sqrt(eig(MᵀM))，用幂迭代 + deflation
    m = [[_dot(ai, bj) for bj in b.basis] for ai in a.basis]  # k_a × k_b
    mtm = [[sum(m[i][p] * m[j][p] for p in range(len(b.basis)))
            for j in range(len(a.basis))]
           for i in range(len(a.basis))]
    # 只取前 k 大特征值（对称半正定，用正交化幂迭代）
    vecs: List[List[float]] = []
    cosines: List[float] = []
    for _ in range(k):
        v = [1.0 / math.sqrt(len(mtm))] * len(mtm)
        for e in vecs:
            proj = _dot(v, e)
            v = [vi - proj * ei for vi, ei in zip(v, e)]
        nv = _norm(v)
        if nv <= POWER_TOL:
            break
        v = [vi / nv for vi in v]
        lam = 0.0
        for _ in range(POWER_ITERS):
            w = [_dot(row, v) for row in mtm]
            for e in vecs:
                proj = _dot(w, e)
                w = [wi - proj * ei for wi, ei in zip(w, e)]
            nw = _norm(w)
            if nw <= POWER_TOL:
                lam = 0.0
                break
            w = [wi / nw for wi in w]
            idx = max(range(len(w)), key=lambda i: abs(w[i]))
            if w[idx] < 0:
                w = [-wi for wi in w]
            move = _norm([x - y for x, y in zip(w, v)])
            v = w
            lam = nw
            if move <= POWER_TOL:
                break
        vecs.append(v)
        cosines.append(math.sqrt(max(lam, 0.0)))
    return sorted((min(1.0, max(0.0, c)) for c in cosines), reverse=True)


def principal_angles(a: Manifold, b: Manifold) -> List[float]:
    """主角（度），降序。0 表示两个子空间完全同向。"""
    return [round(math.degrees(math.acos(c)), 4) for c in _principal_cosines(a, b)]


def angle_distance(a: Manifold, b: Manifold) -> float:
    """角度距离 = 最大主角（度）。"""
    angles = principal_angles(a, b)
    return angles[0] if angles else 0.0


# --------------------------------------------------------------------------
# 因果干预（steering）
# --------------------------------------------------------------------------

def steer_to(model: Manifold, point: Sequence[float], axis: int = 0,
             step: float = 1.0) -> Dict[str, Any]:
    """沿流形第 ``axis`` 方向做一次干预（steering），回报位移与可观测变化。

    注意：残差是"点到流形的法向距离"，沿**切向**移动不会改变残差（这是几何事实，
    早期版本把"残差下降"当干预效果是个设计错误）。所以这里量的是两件不同的事：

    - ``effect_ratio``：沿流形方向挪 ``step`` 个奇异值单位后，**可观测量**（在该方向的
      投影坐标，如"体积/时间"这类读出）的相对变化幅度 —— 这才是"干预能撬动什么"；
    - ``snap_residual``：把点投影回流形后的剩余残差（几何上应为 ~0），用于证明"投影
      这一步确实把观测拉回了流形"，与 effect 不是同一个量。

    ``step`` 为负表示反向干预。
    """
    if axis < 0 or axis >= len(model.basis):
        raise ValueError("axis 越界：{}（流形维数 {}）".format(axis, len(model.basis)))
    vec = [float(x) for x in point]
    before = residual(model, vec)
    direction = model.basis[axis]
    sigma = max(model.singular_values[axis], 1e-9)
    moved = [v + step * sigma * d for v, d in zip(vec, direction)]

    readout_before = project(model, vec)[axis]
    readout_after = project(model, moved)[axis]
    denom = abs(readout_before) if abs(readout_before) > 1e-12 else 1.0
    effect = abs(readout_after - readout_before) / denom

    snapped = reconstruct(model, vec)
    return {
        "axis": axis,
        "step": float(step),
        "displacement": round(math.sqrt(sum((a - b) ** 2 for a, b in zip(moved, vec))), 9),
        "residual_before": round(before, 9),
        "snap_residual": round(residual(model, snapped), 12),
        "readout_before": round(readout_before, 9),
        "readout_after": round(readout_after, 9),
        "effect_ratio": round(effect, 6),
    }


# --------------------------------------------------------------------------
# 漂移报告
# --------------------------------------------------------------------------

def drift_report(baseline: Iterable[Sequence[float]],
                 current: Iterable[Sequence[float]], *,
                 dim: Optional[int] = None,
                 warn_deg: float = WARN_DEG,
                 fail_deg: float = FAIL_DEG,
                 residual_max: float = RESIDUAL_MAX) -> Dict[str, Any]:
    """对两批观测给出漂移结论（角度距离 + 残差 + 干预效果）。"""
    base_rows = _as_points(baseline)
    cur_rows = _as_points(current)
    base_model = fit_manifold(base_rows, dim=dim)
    cur_model = fit_manifold(cur_rows, dim=dim)
    angles = principal_angles(base_model, cur_model)
    top = angles[0] if angles else 0.0

    # 干预效果：对当前批里残差最大的样本，沿基线主方向 steering
    worst = max(cur_rows, key=lambda p: residual(base_model, p))
    effect = steer_to(base_model, worst, axis=0, step=1.0)

    cur_res = [round(residual(base_model, p), 9) for p in cur_rows]
    mean_res_ratio = 0.0
    denom = sum(math.sqrt(_dot(r, r)) for r in cur_rows) or 1.0
    mean_res_ratio = round(sum(cur_res) / denom, 6)

    if top < float(warn_deg) and mean_res_ratio <= float(residual_max):
        verdict = VERDICT_STABLE
    elif top < float(fail_deg) and mean_res_ratio <= float(residual_max) * 2:
        verdict = VERDICT_WARN
    else:
        verdict = VERDICT_DRIFT

    return {
        "verdict": verdict,
        "angle_distance_deg": top,
        "principal_angles_deg": angles,
        "baseline_explained": base_model.explained_ratio,
        "current_explained": cur_model.explained_ratio,
        "residual_ratio_mean": mean_res_ratio,
        "intervention": effect,
        "thresholds": {"warn_deg": float(warn_deg), "fail_deg": float(fail_deg),
                       "residual_max": float(residual_max)},
        "baseline_dim": base_model.dim,
        "current_dim": cur_model.dim,
        "baseline_samples": base_model.samples,
        "current_samples": cur_model.samples,
    }


def is_drift(report: Dict[str, Any]) -> bool:
    return str(report.get("verdict")) == VERDICT_DRIFT
