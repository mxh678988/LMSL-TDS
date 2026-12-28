"""太极规划器（方向2·E1）：上下文预算 × 太极预测 × 真实水位三合一。

定位
----
`taiji_predictor` 只负责「下一个域会是谁」（纯统计旁路），
`context_budget` 只负责「这个模型能开多大上下文」（静态硬件反推）。
本模块在上层把两者与**运行时真实水位**合成为一个可执行计划：

    TaijiPlan = 预取目标域 + 保活档位 + 上下文预算夹紧 + 理由串

设计约束
--------
1. **纯旁路、零阻塞**：任何异常都降级为 ready=False 的空计划，绝不影响主流程。
2. **不直接操作页表**：只产出建议，由 page_manager 决定是否执行。
3. **可观测**：stats() 暴露命中率/门限偏移/预算夹紧次数。
4. **可关闭**：环境变量 TDS_TAIJI_PLAN=0 时 plan() 恒返回空计划。

术语对齐（与 taiji_policy 一致）
--------------------------------
太极=整体预测器；两仪=阴阳（tag）；四象=压力档（PressureState）；
八卦=域间转移；三才=tier（0 当前热区 / 1 次热 / 2 冷区）。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .context_budget import ContextBudget, suggest_context
from .taiji_policy import BAGUA_EVICT_ORDER, PressureState
from .taiji_predictor import TaijiPrediction, TaijiPredictor, get_taiji_predictor
from .taiji_reasoner import ReasonVerdict, TaijiReasoner, get_taiji_reasoner

# 各压力档的基础保活步数（三才之上的四象修正）
_KEEP_BY_PRESSURE = {
    PressureState.LOW: 3,
    PressureState.HIGH: 1,
    PressureState.CRITICAL: 0,
    PressureState.FROZEN: 1,
}


def _env_raw(name: str) -> Optional[str]:
    """E12：读取环境变量（Windows 上 os.environ.get 每次 ~587ns，逐步热路径敏感）。

    Windows 的 os.environ 是 ``_Environ`` 包装，每次 get 都要 encode key、
    decode value；直接走底层 ``_data`` 字典约 268ns。取不到 _data（非 CPython
    实现）时回退标准接口，语义完全一致。
    """
    data = getattr(os.environ, "_data", None)
    if isinstance(data, dict):
        return data.get(name)
    return os.environ.get(name)


def _env_on(name: str, default: bool = True) -> bool:
    raw = _env_raw(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no")


@dataclass(slots=True)
class TaijiPlanConfig:
    """规划器配置。"""

    enabled: bool = True
    prefetch: bool = True          # 是否输出预取建议
    keep_budget_ratio: float = 0.90  # safe 预算的使用率上限（超出则建议收缩）
    min_safe_ctx: int = 2048       # 夹紧后上下文下限
    tag_keep_bonus: int = 1        # 阳（tier0）额外保活步数
    # E12·调度预算守卫：单次 plan() 的耗时上限（µs）。超限即降级掉推理裁决，
    # 保住「调度不得成为 decode 主路径瓶颈」这条底线。
    sched_budget_us: float = 500.0
    sched_guard: bool = True


@dataclass(slots=True)
class TaijiPlan:
    """一次规划的可执行结论。

    E12：``slots=True``——本对象每个 decode 步都可能被构造，普通 dataclass 的
    ``__dict__`` 分配是热路径固定成本；slots 后字段访问走描述符，构造与
    属性读取均更快，对外接口（属性名/默认值/可读性）完全不变。
    """

    ready: bool = False                    # 是否有可用预取目标
    domain: Optional[str] = None           # 预取/优先保活的域
    tag: str = ""                          # 两仪：yang / yin
    tier: int = 2                          # 三才档位
    pressure: str = "low"                  # 四象水位
    gate: float = 0.0                      # 本次生效门限（含自适应偏移）
    confidence: float = 0.0
    keep_steps: int = 0                    # 建议保活步数
    budget_tokens: Optional[int] = None    # 夹紧后的建议上下文上限
    used_tokens: Optional[int] = None      # 当前已用（调用方提供时）
    headroom_tokens: Optional[int] = None  # 距建议上限的剩余空间
    tighten: bool = False                  # 是否建议收缩上下文
    evict_first: List[str] = field(default_factory=list)  # 建议优先淘汰的域
    reason: str = ""
    verdict: Optional[ReasonVerdict] = None  # E3：推理器的可审计结论
    # E8-R：供推理器 R13/R14 判定用的预测元信息
    margin: float = 1.0                    # top1 与 top2 评分差（越小越歧义）
    ambiguous: bool = False                # 预测是否处于候选势均力敌
    from_domain: Optional[str] = None      # 本次预测的前序域（判定自续用）
    self_loop: bool = False                # E8-R：预测为自续（无需跨域搬运）
    stay_prob: float = 0.0                 # E8-R：自续概率
    survival: float = -1.0                 # E9：段尾生存概率（-1=样本不足）
    handoff: bool = False                  # E9：因段尾让位而转投跨域预取
    gate_applied: float = 0.0              # E9-B：实际生效门限（让位期=放宽后）
    relax: float = 0.0                     # E9-B：让位期门限放宽量（0=未放宽）

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ready": self.ready,
            "domain": self.domain,
            "tag": self.tag,
            "tier": self.tier,
            "pressure": self.pressure,
            "gate": round(self.gate, 4),
            "confidence": round(self.confidence, 4),
            "keep_steps": self.keep_steps,
            "budget_tokens": self.budget_tokens,
            "used_tokens": self.used_tokens,
            "headroom_tokens": self.headroom_tokens,
            "tighten": self.tighten,
            "evict_first": list(self.evict_first),
            "reason": self.reason,
            "margin": round(self.margin, 4),
            "ambiguous": self.ambiguous,
            "from_domain": self.from_domain,
            "self_loop": self.self_loop,
            "stay_prob": round(self.stay_prob, 4),
            "survival": round(self.survival, 4),
            "handoff": self.handoff,
            "gate_applied": round(self.gate_applied, 4),
            "relax": round(self.relax, 4),
            "verdict": self.verdict.as_dict() if self.verdict is not None else None,
        }


class TaijiPlanner:
    """把预测、预算与水位合成一个计划。"""

    def __init__(
        self,
        predictor: Optional[TaijiPredictor] = None,
        config: Optional[TaijiPlanConfig] = None,
        env_flag: str = "TDS_TAIJI_PLAN",
        reasoner: Optional[TaijiReasoner] = None,
    ):
        self.predictor = predictor or get_taiji_predictor()
        self.cfg = config or TaijiPlanConfig()
        self._env_flag = env_flag
        self.reasoner = reasoner or get_taiji_reasoner()
        self._plans = 0
        self._tightened = 0
        self._hits = 0
        self._misses = 0
        self._budgeted = 0     # 预算生效次数（运行时实测 token 预算）
        # E12：trust() 每步都被 plan 调用，而它内部要汇总 shadow 统计
        # （字典遍历 + 多次 round）。预测器的可观测状态只在 observe/feedback
        # 时推进，故按「状态指纹」缓存，指纹不变直接复用上次结论。
        self._trust_key: Any = None
        self._trust_val: Optional[Dict[str, Any]] = None
        # E12：预算反推（suggest_context）是纯函数，同一 spec/显存/预留/chunk 下
        # 结果恒定。单槽缓存 + 持有 spec 强引用（避免 id 被回收复用导致误命中）。
        self._budget_key: Any = None
        self._budget_val: Optional[ContextBudget] = None
        self._budget_spec_ref: Any = None
        # E12·调度预算守卫：按窗口统计 plan() 自身耗时，超预算时降级推理裁决。
        self._sched_ns = 0
        self._sched_calls = 0
        self._sched_peak_us = 0.0
        self._sched_degraded = False
        self._sched_skipped = 0
        self._sched_window_ns = 0
        self._sched_window_calls = 0

    # ---- 调度开销守卫 ----

    def _note_sched(self, elapsed_ns: int) -> None:
        """累计 plan() 自身耗时；每 64 次评估一次窗口均值，超预算即降级。"""
        self._sched_ns += elapsed_ns
        self._sched_calls += 1
        self._sched_window_ns += elapsed_ns
        self._sched_window_calls += 1
        if elapsed_ns > self._sched_peak_us * 1000.0:
            self._sched_peak_us = elapsed_ns / 1000.0
        if not self.cfg.sched_guard:
            return
        budget_ns = float(self.cfg.sched_budget_us) * 1000.0
        if self._sched_window_calls < 64:
            return
        avg = self._sched_window_ns / self._sched_window_calls
        if avg > budget_ns and not self._sched_degraded:
            self._sched_degraded = True
        elif avg < budget_ns * 0.7 and self._sched_degraded:
            # 回落后自动恢复：守卫是"限流阀"，不是一次性保险丝
            self._sched_degraded = False
        self._sched_window_ns = 0
        self._sched_window_calls = 0

    def sched_stats(self) -> Dict[str, Any]:
        calls = self._sched_calls or 0
        return {
            "calls": calls,
            "avg_us": round((self._sched_ns / calls) / 1000.0, 2) if calls else 0.0,
            "peak_us": round(self._sched_peak_us, 2),
            "budget_us": float(self.cfg.sched_budget_us),
            "guard": bool(self.cfg.sched_guard),
            "degraded": bool(self._sched_degraded),
            "skipped_reason": self._sched_skipped,
        }

    # ---- 真实访问入口 ----

    def touch(self, domain: str, previous: Optional[str] = None,
              score: bool = True) -> Optional[bool]:
        """登记一次真实域访问，并核销上一次预测。

        previous: 本次访问之前所处的域（用于反馈核销的目标判定）。
                  为 None 时按「上一次预测是否等于本次域」核销。
        score:    False 时只观测不核销（用于同一域连续访问、无判别力采样）。
        """
        if not domain:
            return None
        try:
            actual = previous
            hit = self.predictor.feedback(actual if actual is not None else domain) if score else None
            if hit is True:
                self._hits += 1
            elif hit is False:
                self._misses += 1
            # E8-R：用真实进入的域核销上一次推理裁决（规则效力审计）。
            # 只在有判别力的采样点记账（score=True），同域连续访问不计。
            if score:
                review_fn = getattr(self.reasoner, "review", None)
                if callable(review_fn):
                    review_fn(domain)
            self.predictor.observe(domain)
            return hit
        except Exception:  # noqa: BLE001 - 旁路不允许抛出
            return None

    # ---- 规划 ----

    def plan(
        self,
        last_domain: Optional[str] = None,
        pressure_ratio: float = 0.0,
        *,
        spec: Any = None,
        vram_budget_mb: Optional[float] = None,
        reserve_mb: float = 0.0,
        used_tokens: Optional[int] = None,
        protected: Optional[List[str]] = None,
        chunk_tokens: int = 256,
        token_budget: Optional[int] = None,
    ) -> TaijiPlan:
        """生成一次计划；任何异常都降级为空计划。

        token_budget: 运行时实测的可用 token 上限（E2·budget_bridge 提供）。
                      给出时优先于 spec 反推口径——真实张量比目录估算可信。
        """
        t0 = time.perf_counter_ns()
        try:
            return self._plan(
                last_domain, pressure_ratio,
                spec=spec, vram_budget_mb=vram_budget_mb, reserve_mb=reserve_mb,
                used_tokens=used_tokens, protected=protected, chunk_tokens=chunk_tokens,
                token_budget=token_budget,
            )
        except Exception as exc:  # noqa: BLE001
            return TaijiPlan(ready=False, reason="plan degraded: {}".format(exc))
        finally:
            self._note_sched(time.perf_counter_ns() - t0)

    def _plan(
        self,
        last_domain: Optional[str],
        pressure_ratio: float,
        *,
        spec: Any,
        vram_budget_mb: Optional[float],
        reserve_mb: float,
        used_tokens: Optional[int],
        protected: Optional[List[str]],
        chunk_tokens: int,
        token_budget: Optional[int] = None,
    ) -> TaijiPlan:
        if not self.cfg.enabled or not _env_on(self._env_flag, True):
            return TaijiPlan(ready=False, reason="planner disabled")

        self._plans += 1
        # 不截断上界：>1.0 表示真实超支，由 from_ratio 归入 FROZEN
        state = PressureState.from_ratio(max(0.0, pressure_ratio or 0.0))
        pred: TaijiPrediction = self.predictor.predict(last_domain, pressure_ratio)
        gate = self.predictor.effective_gate(state)
        # E8-R：自续预测保留目标域（供 R14 裁决与审计），但绝不触发跨域搬运
        pred_self_loop = bool(getattr(pred, "self_loop", False))
        _surv = getattr(pred, "survival", -1.0)
        # E9-B：让位期预测自带放宽后的门限，计划里要如实反映"这次是按哪个门限放行的"，
        # 否则事后审计只能看到原门限，无法区分"合法预取"与"门限漏放"。
        _applied = float(getattr(pred, "gate", 0.0) or 0.0)
        _relax = float(getattr(pred, "relax", 0.0) or 0.0)

        plan = TaijiPlan(
            ready=bool(pred.ready and self.cfg.prefetch and not pred_self_loop),
            domain=pred.domain if self.cfg.prefetch else None,
            tag=pred.tag,
            tier=pred.tier,
            pressure=state.value,
            gate=gate,
            confidence=pred.confidence,
            reason=pred.reason,
            margin=float(getattr(pred, "margin", 1.0) or 0.0),
            ambiguous=bool(getattr(pred, "ambiguous", False)),
            from_domain=last_domain,
            self_loop=pred_self_loop,
            stay_prob=float(getattr(pred, "stay_prob", 0.0) or 0.0),
            survival=(-1.0 if _surv is None else float(_surv)),
            handoff=bool(getattr(pred, "handoff", False)),
            gate_applied=(_applied if _applied > 0.0 else gate),
            relax=_relax,
        )

        # E12：附加理由先入列表、末尾一次 join，避免逐步 3 次字符串拼接
        _notes: List[str] = []

        # 三才档位 + 四象压力 → 保活步数
        base_keep = _KEEP_BY_PRESSURE.get(state, 1)
        plan.keep_steps = base_keep + (self.cfg.tag_keep_bonus if plan.tier == 0 else 0)

        # E8：用该域历史平均停留时长校正保活步数（短停留少占显存，长停留不误逐）
        stay = None
        try:
            stay = self.predictor.expected_stay(plan.domain)
        except Exception:  # noqa: BLE001 - 停留模型属增强项，失败即回退默认
            stay = None
        if stay:
            bounded = max(1, min(int(round(stay)), base_keep * 2))
            if plan.tier == 0:
                bounded += self.cfg.tag_keep_bonus
            plan.keep_steps = max(1, bounded)
            _notes.append("停留均值 {} 步".format(stay))

        # 上下文预算夹紧：运行时实测 token 预算优先，其次按 ModelSpec 反推
        cap: Optional[int] = None
        if token_budget and int(token_budget) > 0:
            cap = max(self.cfg.min_safe_ctx, int(token_budget))
            plan.budget_tokens = cap
            self._budgeted += 1
        else:
            budget = self._budget(spec, vram_budget_mb, reserve_mb, chunk_tokens)
            if budget is not None and budget.safe_ctx_tokens:
                cap = int(budget.safe_ctx_tokens * self.cfg.keep_budget_ratio)
                cap = max(self.cfg.min_safe_ctx, cap)
                plan.budget_tokens = cap
                self._budgeted += 1
        if cap is not None and used_tokens is not None:
            plan.used_tokens = int(used_tokens)
            plan.headroom_tokens = cap - int(used_tokens)
            if plan.headroom_tokens < 0:
                plan.tighten = True
                self._tightened += 1
                _notes.append("上下文超预算 {} tokens，建议收缩".format(-plan.headroom_tokens))
        if cap is not None and state in (
            PressureState.HIGH, PressureState.CRITICAL, PressureState.FROZEN,
        ):
            if not plan.tighten:
                self._tightened += 1
            plan.tighten = True
            _notes.append("{}水位下建议降档".format(state.value))

        # 高压下给出优先淘汰集合：非预测域且未被保护
        if state in (PressureState.HIGH, PressureState.FROZEN) and plan.ready and plan.domain:
            keep_set = set(protected or []) | {plan.domain}
            if last_domain:
                keep_set.add(last_domain)
            plan.evict_first = [d for d in BAGUA_EVICT_ORDER if d not in keep_set]

        # E12：理由串一次性合成（原实现每命中一段就复制整串，逐步 2~3 次）
        if _notes:
            plan.reason = "；".join([plan.reason] + _notes)

        # E3：把计划交给推理器做可审计裁决（只附加结论，不改写上游字段）
        # E8：样本/命中率改用 trust() 证据（优先影子样本），冷启动 R09_COLD_START
        # 不再因为「没走 plan 就没有反馈样本」而恒 KEEP_ONLY。
        if self._sched_degraded:
            # E12·预算降级：只摘掉推理裁决（约 11 µs/步），预测/门控/保活/预算全部保留，
            # 因此预取目标与淘汰序不受影响，损失的仅是 verdict 可审计串。
            self._sched_skipped += 1
        else:
            try:
                ev = self.trust(self.reasoner.cfg.cold_start_samples, 0.5)
                samples = int(ev.get("samples", 0) or 0)
                hit_rate = float(ev["hit_rate"]) if samples > 0 else None
                shadow = ev.get("shadow") or {}
                plan.verdict = self.reasoner.reason(
                    plan,
                    hit_rate=hit_rate,
                    samples=samples,
                    protected=protected or [],
                    # E8-R15：影子证据随裁决一并下传，冷启动可凭此免降级
                    shadow_trusted=bool(ev.get("trusted")) and ev.get("source") == "shadow",
                    shadow_samples=int(shadow.get("scored", samples) or 0),
                    shadow_hit_rate=float(shadow.get("hit_rate", 0.0) or 0.0),
                )
                # E8-R：登记待审计裁决，下一次真实域切换处 review 记账
                note_fn = getattr(self.reasoner, "note", None)
                if callable(note_fn):
                    note_fn(plan.verdict, self_loop=bool(plan.self_loop))
            except Exception:  # noqa: BLE001 - 推理失败不影响计划
                plan.verdict = None

        return plan

    def _budget(
        self,
        spec: Any,
        vram_budget_mb: Optional[float],
        reserve_mb: float,
        chunk_tokens: int,
    ) -> Optional[ContextBudget]:
        """按 ModelSpec 反推安全上下文预算（结果单槽缓存）。

        E12：prof 实测本调用占 plan() 冷路径的大头（无运行时 token_budget 时
        每步都会走一遍）。它是纯函数，参数不变结果必然相同，故缓存；spec 用
        强引用钉住，杜绝 id 复用导致的错命中。
        """
        if spec is None or not vram_budget_mb:
            return None
        key = (
            id(spec), round(float(vram_budget_mb), 3),
            round(float(reserve_mb or 0.0), 3), int(chunk_tokens or 256),
        )
        if self._budget_val is not None and key == self._budget_key:
            return self._budget_val
        try:
            val = suggest_context(
                spec,
                float(vram_budget_mb),
                reserve_mb=float(reserve_mb or 0.0),
                chunk_tokens=int(chunk_tokens or 256),
            )
        except Exception:  # noqa: BLE001
            return None
        self._budget_key = key
        self._budget_val = val
        self._budget_spec_ref = spec
        return val

    def trust(self, min_samples: int = 8, min_hit: float = 0.5) -> Dict[str, Any]:
        """E8：预测器立信证据（优先影子样本，不受门控/计划节流影响）。

        E12 缓存：指纹 = 预测器状态（ticks / 历史长度 / 影子核销数 / 样本数）。
        指纹未变说明可观测状态未动，结论必然相同，直接复用；指纹取不到
        （非常规预测器实现）时退化为每次重算，保证行为不偏离。
        """
        p = self.predictor
        try:
            sh = getattr(p, "_shadow", None) or {}
            ver = (
                getattr(p, "_ticks", None), len(getattr(p, "_history", ()) or ()),
                sh.get("scored", 0), sh.get("hits", 0),
                getattr(p, "_samples", 0), int(min_samples), float(min_hit),
            )
            if ver[0] is None:
                ver = None
        except Exception:  # noqa: BLE001 - 指纹构造失败即放弃缓存
            ver = None
        if ver is not None and ver == self._trust_key and self._trust_val is not None:
            return dict(self._trust_val)
        try:
            val = p.trust(min_samples, min_hit)
        except Exception:  # noqa: BLE001 - 旁路不允许抛出
            return {
                "trusted": False, "source": "none", "samples": 0,
                "hit_rate": 0.0, "min_samples": min_samples, "min_hit": min_hit,
            }
        if ver is not None:
            self._trust_key = ver
            self._trust_val = dict(val)
        return val

    # ---- 观测 ----

    def stats(self) -> Dict[str, Any]:
        total = self._hits + self._misses
        out: Dict[str, Any] = {
            "plans": self._plans,
            "tightened": self._tightened,
            "budgeted": self._budgeted,
            "feedback_hits": self._hits,
            "feedback_misses": self._misses,
            "hit_rate": round(self._hits / total, 4) if total else 0.0,
            "sched": self.sched_stats(),
        }
        try:
            out["predictor"] = self.predictor.stats()
        except Exception:  # noqa: BLE001
            out["predictor"] = {}
        try:
            out["reasoner"] = self.reasoner.stats()
        except Exception:  # noqa: BLE001
            out["reasoner"] = {}
        return out


# 与 taiji_policy 的八卦淘汰序保持一致，直接复用 BAGUA_EVICT_ORDER
_planner: Optional[TaijiPlanner] = None


def get_taiji_planner() -> TaijiPlanner:
    """全局单例（与预测器共用同一份统计）。"""
    global _planner
    if _planner is None:
        _planner = TaijiPlanner()
    return _planner


def reset_taiji_planner() -> None:
    """重置单例（测试用）。"""
    global _planner
    _planner = None


__all__ = [
    "TaijiPlan",
    "TaijiPlanConfig",
    "TaijiPlanner",
    "get_taiji_planner",
    "reset_taiji_planner",
]
