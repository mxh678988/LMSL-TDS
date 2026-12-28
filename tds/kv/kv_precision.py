"""E13 · KV 量化精度门。

E10 留下的局限 3 是「生成质量未测，不得进默认路径」。E11 把这条结论固化成了一个
常数：`QuantOption.precision_checked` 永远为 False，顾问因此永远无法自动放行 KV 量化。

本模块把 `tools/probe_kv_precision.py` 的真机实测结果（三档精度 × 两档上下文的
logits 对齐指标）读进来，做成**可判定、可解释、可复核**的门：

    lossless   —— 与基线几乎不可区分（KV 相对差 ≤3%、top1 全一致、cos ≥0.998）
    acceptable —— 过门（top1 ≥0.98、cos ≥0.995、top5 IoU ≥0.65、KL ≤1e-3）
    degraded   —— 未过门，禁止进任何默认路径

门的价值在于**把结论从「没测过」升级为「测过了，亏在别处」**：
本机 sm_86 上 int8/fp8 KV 的精度账已经通过，但延迟账仍然亏（dequant 每步开销），
所以 verdict 依旧是 reject —— 只是 reason 从「精度未知」变成「精度已知合格，延迟不合格」。
反过来，在原生 fp8 硬件上，精度门一旦打开，fp8 KV 就可以从 unverified 升为 allow。

长上下文放大检查：int4 在 2069 token 下 KL 比 241 token 时放大约 7 倍、top5 从 0.64 掉到
0.52，而 int8/fp8 的 KL 反而变小（长上下文 logits 更尖）。所以「位宽越低、上下文越长
越危险」这个直觉，实测只在 int4 上成立 —— 门里单独记了这一项。

用法：
    from tds.kv.kv_precision import load_report
    rep = load_report()                      # 默认读 temp/kv_precision.json
    if rep and rep.usable:
        rep.verdicts["int8"].passed          # True
        rep.verdicts["int4"].grade           # "degraded"
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 相对 cwd 的默认位置（与 quant_advisor.EVID 的写法保持一致）
DEFAULT_REPORT = "temp/kv_precision.json"

# 报告可信下限：上下文太短或步数太少，结论不足以支撑"精度已校验"
MIN_CONTEXT_TOKENS = 200
MIN_STEPS = 8


@dataclass(frozen=True)
class GateThresholds:
    """精度门阈值。每一项都可单独覆盖，便于按模型族调紧/放松。"""

    top1_min: float = 0.98          # argmax 一致率：生成走向不能变
    cos_min: float = 0.995          # logits 余弦：分布整体不能歪
    top5_iou_min: float = 0.65      # 候选空间：前 5 不能塌
    kl_max: float = 1e-3            # 单步 KL，nats
    lossless_rel_diff: float = 0.03  # KV 张量相对误差 ≤3% 视为无损档
    lossless_top1: float = 0.999
    amplification_kl_ratio: float = 5.0  # 长/短上下文 KL 比值上限


@dataclass
class ModeVerdict:
    mode: str
    passed: bool
    grade: str                  # lossless | acceptable | degraded
    reasons: list[str] = field(default_factory=list)
    worst: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "passed": self.passed,
            "grade": self.grade,
            "reasons": self.reasons,
            "worst": self.worst,
        }


@dataclass
class PrecisionReport:
    source: str
    model: str = "unknown"
    usable: bool = False
    cases: dict[str, Any] = field(default_factory=dict)
    verdicts: dict[str, ModeVerdict] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def passed_modes(self) -> list[str]:
        if not self.usable:
            return []
        return sorted(m for m, v in self.verdicts.items() if v.passed)

    @property
    def lossless_modes(self) -> list[str]:
        if not self.usable:
            return []
        return sorted(m for m, v in self.verdicts.items() if v.grade == "lossless")

    def verdict(self, mode: str) -> ModeVerdict | None:
        return self.verdicts.get(mode) if self.usable else None

    def passed(self, mode: str) -> bool:
        v = self.verdict(mode)
        return bool(v and v.passed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "model": self.model,
            "usable": self.usable,
            "passed_modes": self.passed_modes,
            "lossless_modes": self.lossless_modes,
            "verdicts": {m: v.to_dict() for m, v in self.verdicts.items()},
            "notes": self.notes,
        }


def evaluate_mode(mode: str, rows: list[dict[str, Any]],
                  th: GateThresholds | None = None) -> ModeVerdict:
    """按多档上下文的实测行判定单一精度档。越差的 case 决定结论（取最差值）。"""
    th = th or GateThresholds()
    if not rows:
        return ModeVerdict(mode=mode, passed=False, grade="degraded",
                           reasons=["无实测数据"])

    worst = {
        "top1": min(r.get("top1", 0.0) for r in rows),
        "cos": min(r.get("cos", 0.0) for r in rows),
        "top5_iou": min(r.get("top5_iou", 0.0) for r in rows),
        "kl": max(r.get("kl", 0.0) for r in rows),
        "kv_rel_diff": max(r.get("kv_rel_diff", 0.0) for r in rows),
    }

    reasons: list[str] = []
    if worst["top1"] < th.top1_min:
        reasons.append(f"top1={worst['top1']:.3f} < {th.top1_min}：生成走向会变")
    if worst["cos"] < th.cos_min:
        reasons.append(f"cos={worst['cos']:.5f} < {th.cos_min}：logits 分布偏离")
    if worst["top5_iou"] < th.top5_iou_min:
        reasons.append(f"top5_iou={worst['top5_iou']:.3f} < {th.top5_iou_min}：候选空间塌陷")
    if worst["kl"] > th.kl_max:
        reasons.append(f"kl={worst['kl']:.2e} > {th.kl_max:.0e}")

    passed = not reasons
    grade = "degraded"
    if passed:
        if (worst["kv_rel_diff"] <= th.lossless_rel_diff
                and worst["top1"] >= th.lossless_top1
                and worst["cos"] >= 0.998):
            grade = "lossless"
        else:
            grade = "acceptable"

    return ModeVerdict(mode=mode, passed=passed, grade=grade,
                       reasons=reasons, worst={k: round(v, 6) for k, v in worst.items()})


def amplification_check(rows_by_case: dict[str, dict[str, Any]],
                        th: GateThresholds | None = None) -> list[str]:
    """长上下文误差放大检查：短/长两档都有的精度档才判。

    KL 随上下文增大 >ratio 倍且绝对值超过 1e-4 时记警告（int4 会命中）。
    """
    th = th or GateThresholds()
    out: list[str] = []
    cases = {k: v for k, v in rows_by_case.items() if isinstance(v, dict)}
    if len(cases) < 2:
        return out
    ordered = sorted(cases.values(), key=lambda c: c.get("context_tokens", 0))
    short, long_ = ordered[0], ordered[-1]

    for mode in set(short.get("modes", {})) & set(long_.get("modes", {})):
        k_s = float(short["modes"][mode].get("kl", 0.0))
        k_l = float(long_["modes"][mode].get("kl", 0.0))
        if k_s <= 0:
            continue
        ratio = k_l / k_s
        if ratio > th.amplification_kl_ratio and k_l > 1e-4:
            out.append(
                f"{mode}: 上下文 {short.get('context_tokens')}→{long_.get('context_tokens')} token，"
                f"KL {k_s:.2e}→{k_l:.2e}（×{ratio:.1f}），误差随长度放大，不得用于长上下文"
            )
    return out


def build_report(data: dict[str, Any], source: str = DEFAULT_REPORT,
                 th: GateThresholds | None = None) -> PrecisionReport:
    """把 probe 脚本产出的 JSON 转成判定报告（纯函数，便于测试）。"""
    th = th or GateThresholds()
    cases = {k: v for k, v in data.items() if isinstance(v, dict) and "modes" in v}
    rep = PrecisionReport(source=source, model=str(data.get("model", "unknown")), cases=cases)

    if not cases:
        rep.notes.append("报告中没有任何实测 case")
        return rep

    # 按精度档聚合所有 case 的指标行
    per_mode: dict[str, list[dict[str, Any]]] = {}
    for c in cases.values():
        for mode, metrics in c.get("modes", {}).items():
            per_mode.setdefault(mode, []).append(metrics)

    for mode, rows in per_mode.items():
        rep.verdicts[mode] = evaluate_mode(mode, rows, th)

    # 可信度门槛
    min_ctx = min(int(c.get("context_tokens", 0)) for c in cases.values())
    min_steps = min(int(c.get("steps", 0)) for c in cases.values())
    rep.usable = True
    if min_ctx < MIN_CONTEXT_TOKENS:
        rep.usable = False
        rep.notes.append(f"最短上下文仅 {min_ctx} token < {MIN_CONTEXT_TOKENS}，样本不足")
    if min_steps < MIN_STEPS:
        rep.usable = False
        rep.notes.append(f"最少仅 {min_steps} 步 decode < {MIN_STEPS}，样本不足")
    # 量化没真正生效时（KV 相对差为 0）整份报告作废
    zero_diff = [m for m, rows in per_mode.items()
                 if all(float(r.get("kv_rel_diff", 0.0)) <= 0.0 for r in rows)]
    if zero_diff and len(zero_diff) == len(per_mode):
        rep.usable = False
        rep.notes.append("所有精度档的 KV 相对差均为 0：量化未生效，结果不可信")

    rep.notes.extend(amplification_check(cases, th))
    return rep


def load_report(json_path: str | Path | None = None,
                th: GateThresholds | None = None,
                project_root: str | Path | None = None) -> PrecisionReport | None:
    """读取实测报告。文件不存在或解析失败时返回 None（调用方据此退回"未测"分支）。

    相对路径会按 cwd 与项目根（`tds/kv` 上溯两级）双路查找：ComfyUI 运行时的 cwd
    是 ComfyUI 根而不是 TDS 根，只认 cwd 会让实测报告在真实链路里"消失"。
    """
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    candidates: list[Path] = []
    raw = Path(json_path) if json_path else Path(DEFAULT_REPORT)
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(raw)
        candidates.append(root / raw)
        if raw != Path(DEFAULT_REPORT):
            # 指定了相对路径但 cwd 不对时，仍退回项目根下的默认实测报告
            candidates.append(root / DEFAULT_REPORT)

    for p in candidates:
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        return build_report(data, source=str(p), th=th)
    return None


__all__ = [
    "GateThresholds", "ModeVerdict", "PrecisionReport",
    "DEFAULT_REPORT", "MIN_CONTEXT_TOKENS", "MIN_STEPS",
    "evaluate_mode", "amplification_check", "build_report", "load_report",
]
