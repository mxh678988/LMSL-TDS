# -*- coding: utf-8 -*-
"""太极·调度决策推理器（Taiji Decision Reasoner, TDR）—— TDS 自研推理器。

为什么需要推理器（而不是再加一个预测器）
========================================
预测器回答「下一个域是谁」，规划器回答「该预取谁、保活几步」，
但两者都没有回答**为什么**，也没有回答**在什么条件下结论会反转**。
TDR 就是在预测/规划之上的一层**符号推理**：

    输入：四象水位 + 两仪标签 + 三才档位 + 预算余量 + 预测置信/门限 + 反馈命中率
    输出：决策 + 可审计的规则链（每一步的 前提→结论→影响）+ 反事实条件

它不是 LLM，不调用任何模型：是**确定性规则推理机**，零依赖、可复现、可审计。
在 ComfyUI 这类对确定性敏感的宿主里，这比"黑盒置信度"更重要。

推理链（八条规则，顺序敏感）
============================
    R01_NO_PLAN        无计划对象              → VETO
    R02_PLANNER_OFF    规划器关闭              → VETO
    R03_NO_SIGNAL      预测未达门限（无依据）   → VETO      不臆测
    R04_GATE_MARGIN    置信度低于生效门限       → VETO
    R05_PRESSURE_FROZEN 老阳冻结               → DEGRADE  整层卸载优先
    R06_BUDGET_EXCEEDED 已用超预算             → DEGRADE  反事实：扩容即恢复
    R07_BUDGET_TIGHT   余量不足一个 chunk      → KEEP_ONLY 反事实：扩容即可预取
    R08_PROTECTED      目标域属保护域          → KEEP_ONLY 保护域无需预取
    R09_LOW_PRIOR      历史命中率过低          → KEEP_ONLY 预测不可信，降级
    R10_HIGH_PRESSURE  老阴高压               → KEEP_ONLY 只保活不预取
    R11_ACCEPT         全部通过               → PREFETCH
    R12_LOW_CONVIDENCE 综合置信低于地板        → KEEP_ONLY
    R13_AMBIGUOUS      top1/top2 势均力敌       → VETO/KEEP_ONLY 歧义抑制，不掷硬币
    R14_SELF_LOOP      目标域==当前域（自续）    → KEEP_ONLY 驻留即可，跨域搬运无收益
    R15_SHADOW_TRUST   冷启动但影子证据可信      → 免 R09_COLD_START 降级
    R16_SEGMENT_TAIL   停留段近尾，自续让位      → CONTINUE（段尾交还跨域预取）
    R17_HANDOFF_RELAX  让位期部分信任放宽门限    → CONTINUE（有界放宽留痕）

规则效力审计（rule efficacy）
============================
每次裁决登记 note()，在下一次真实域切换处 review(actual) 记账：
    hit        预取命中（目标域确实到来）        → 收益
    false_fire 误发（预取了别的域）              → 无效搬运成本
    regret     错杀（该域确实到来但被拦下）      → 漏掉的机会
    avoided    正确拦下（目标域没来）            → 过滤噪声的功劳
    stay_hit   自续命中（目标=当前域且真的留下） → 正确判断"不该搬"
    stay_miss  自续落空（判留却被切走）          → 判断失误
自续裁决单独记账：它的"命中"不产生搬运收益，混入 precision/regret 会把
块状负载下的准确率与错杀率一起搅浑。
stats() 输出 precision / false_fire_rate / regret_rate / stay_accuracy，用于判断
每条规则是真省了事还是纯粹拖后腿（可回流调节阈值）。

设计约束
========
1. **纯函数式决策**：不读写页表、不碰 torch、不阻塞；
2. **只建议不改写**：不修改上游 plan 字段，由 page_manager 决定是否采纳；
3. **可审计**：每一步保留 前提/结论/影响 与规则名，stats() 给出规则命中分布；
4. **可关闭**：TDS_TAIJI_REASON=0 时恒返回 ACCEPT（等价于不干预）；
5. **可复现**：同输入同输出，无随机、无时间依赖。
"""
from __future__ import annotations

import enum
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def _env_raw(name: str) -> Optional[str]:
    """E12：快速读环境变量。

    Windows 的 os.environ 是包装对象，每次 get 要 encode key / decode value
    （实测 ~587ns）；本模块的开关判定处在每步热路径（reason 至少一次），
    直读底层 _data 字典约 268ns，语义一致。非 CPython 实现回退标准接口。
    """
    data = getattr(os.environ, "_data", None)
    if isinstance(data, dict):
        return data.get(name)
    return os.environ.get(name)


class Verdict(str, enum.Enum):
    """推理结论（四档动作强度）。"""

    PREFETCH = "prefetch"    # 允许预取 + 保活
    KEEP_ONLY = "keep_only"  # 只保活不预取
    VETO = "veto"            # 无依据，不做任何动作
    DEGRADE = "degrade"      # 反向动作：收缩/卸载


@dataclass
class ReasonStep:
    """推理链上的一步。"""

    rule: str                 # 规则名（稳定标识，供审计/统计）
    premise: str              # 观察到的事实
    conclusion: str           # 由事实推出的结论
    effect: str               # 对动作的影响
    confidence: float = 0.0   # 该步结论的置信度

    def as_dict(self) -> Dict[str, Any]:
        return {
            "rule": self.rule,
            "premise": self.premise,
            "conclusion": self.conclusion,
            "effect": self.effect,
            "confidence": round(self.confidence, 4),
        }


@dataclass
class ReasonVerdict:
    """一次推理的整体结论。"""

    decision: Verdict = Verdict.VETO
    target: Optional[str] = None
    confidence: float = 0.0
    keep_steps: int = 0
    steps: List[ReasonStep] = field(default_factory=list)
    counterfactuals: List[Dict[str, str]] = field(default_factory=list)
    reason: str = ""

    # 便捷判断：是否允许预取
    @property
    def allow_prefetch(self) -> bool:
        return self.decision is Verdict.PREFETCH

    def as_dict(self, full: bool = False) -> Dict[str, Any]:
        """精简视图（进 /status）或完整视图（进日志/证据报告）。"""
        out: Dict[str, Any] = {
            "decision": self.decision.value,
            "target": self.target,
            "confidence": round(self.confidence, 4),
            "keep_steps": self.keep_steps,
            "rules": [s.rule for s in self.steps],
            "reason": self.reason,
        }
        if full:
            out["steps"] = [s.as_dict() for s in self.steps]
            out["counterfactuals"] = list(self.counterfactuals)
        return out


@dataclass
class ReasonerConfig:
    """推理器配置（阈值全部显式，便于证据报告复算）。"""

    enabled: bool = True
    chunk_tokens: int = 256        # 一个 KV chunk 的 token 数（预算余量判据）
    min_margin: float = 0.0        # 置信度 - 门限 的最小余量
    low_hit_rate: float = 0.50     # 命中率低于此值视为预测不可信
    min_samples: int = 20          # 命中率判据所需最小样本
    cold_start_samples: int = 8    # 冷启动判据样本数（影子样本无偏，可低于命中率判据）
    confidence_floor: float = 0.25  # 低于此置信度的正向结论不给出 PREFETCH
    # E5-5 冷启动裁决：样本不足 min_samples 时预测器尚未被验证，
    # keep_only（默认）= 仅保活不跨域预取；allow = 恢复旧行为（无样本也放行）
    cold_start_policy: str = "keep_only"


class TaijiReasoner:
    """确定性规则推理机。"""

    def __init__(
        self,
        config: Optional[ReasonerConfig] = None,
        env_flag: str = "TDS_TAIJI_REASON",
    ):
        self.cfg = config or ReasonerConfig()
        self._env_flag = env_flag
        self._calls = 0
        self._verdicts: Counter = Counter()
        self._rules: Counter = Counter()
        # E8-R：待审计裁决 + 规则效力账本（只看有目标域的裁决）
        self._pending: Optional[Dict[str, Any]] = None
        self._eff: Counter = Counter()

    # ---- 开关 ----

    def _enabled(self) -> bool:
        if not self.cfg.enabled:
            return False
        raw = _env_raw(self._env_flag)
        if raw is None or raw == "":
            return True
        return raw.strip().lower() not in ("0", "false", "off", "no")

    def _cold_start_allows_prefetch(self) -> bool:
        """E5-5：冷启动是否允许跨域预取。默认 False；TDS_TAIJI_COLD_START=allow 放行。"""
        policy = (self.cfg.cold_start_policy or "keep_only").strip().lower()
        raw = _env_raw("TDS_TAIJI_COLD_START")
        if raw is not None and raw.strip() != "":
            policy = raw.strip().lower()
        return policy in ("allow", "1", "true", "on", "yes")

    # ---- 推理主入口 ----

    def reason(
        self,
        plan: Any = None,
        *,
        hit_rate: Optional[float] = None,
        samples: int = 0,
        protected: Optional[List[str]] = None,
        shadow_trusted: bool = False,
        shadow_samples: int = 0,
        shadow_hit_rate: Optional[float] = None,
    ) -> ReasonVerdict:
        """对一次计划做推理。任何异常都降级为 VETO（不干预主流程）。

        shadow_*: E8-R15 影子证据（覆盖全部域切换的无偏样本）。冷启动时若影子
                  已立信，则不再按 R09_COLD_START 一票降级。
        """
        try:
            return self._reason(
                plan, hit_rate=hit_rate, samples=samples,
                protected=protected or [],
                shadow_trusted=shadow_trusted,
                shadow_samples=shadow_samples,
                shadow_hit_rate=shadow_hit_rate,
            )
        except Exception as exc:  # noqa: BLE001 - 推理器不允许抛出
            return ReasonVerdict(
                decision=Verdict.VETO,
                reason="reasoner degraded: {}".format(exc),
                steps=[ReasonStep("R00_INTERNAL", str(exc), "降级为不干预", "VETO")],
            )

    def _reason(
        self,
        plan: Any,
        *,
        hit_rate: Optional[float],
        samples: int,
        protected: List[str],
        shadow_trusted: bool = False,
        shadow_samples: int = 0,
        shadow_hit_rate: Optional[float] = None,
    ) -> ReasonVerdict:
        self._calls += 1
        steps: List[ReasonStep] = []

        if not self._enabled():
            return self._finish(Verdict.PREFETCH, None, 0.0, 0, steps,
                                "reasoner disabled（不干预）")

        # R01：没有计划对象
        if plan is None:
            steps.append(ReasonStep(
                "R01_NO_PLAN", "规划器未产出计划对象",
                "缺少预测依据", "VETO", 1.0))
            return self._finish(Verdict.VETO, None, 0.0, 0, steps, "无计划对象")

        ready = bool(getattr(plan, "ready", False))
        domain = getattr(plan, "domain", None)
        confidence = float(getattr(plan, "confidence", 0.0) or 0.0)
        gate = float(getattr(plan, "gate", 0.0) or 0.0)
        pressure = str(getattr(plan, "pressure", "low") or "low")
        tier = int(getattr(plan, "tier", 2) or 2)
        keep_steps = int(getattr(plan, "keep_steps", 0) or 0)
        headroom = getattr(plan, "headroom_tokens", None)
        budget_tokens = getattr(plan, "budget_tokens", None)
        used_tokens = getattr(plan, "used_tokens", None)
        plan_reason = str(getattr(plan, "reason", "") or "")
        # E8-R：歧义边际 / 自续来源（旧 plan 无此字段时按"不歧义、无来源"处理）
        try:
            margin = float(getattr(plan, "margin", 1.0) or 0.0)
        except (TypeError, ValueError):
            margin = 1.0
        ambiguous = bool(getattr(plan, "ambiguous", False))
        from_domain = getattr(plan, "from_domain", None)
        # E8-R：自续裁决不受 ready 门限束缚——planner 对自续刻意置 ready=False
        # （不搬运），但"该不该搬"本身仍需裁决与审计，否则一律被 R03 吃掉，
        # R14 永远不会出现在规则命中分布里。
        self_loop = bool(getattr(plan, "self_loop", False)) or bool(
            from_domain and domain and domain == from_domain)

        # R02：规划器被关闭
        if "disabled" in plan_reason:
            steps.append(ReasonStep(
                "R02_PLANNER_OFF", plan_reason, "规划层关闭", "VETO", 1.0))
            return self._finish(Verdict.VETO, None, 0.0, 0, steps, plan_reason)

        # R13（E8-R）：歧义抑制——top1/top2 势均力敌时不预取。
        # 置于 R03 之前：predictor 的 block_ambiguous 会先把 ready 置 False，
        # 若不先判歧义，这里会被 R03 误记成"无预测依据"，审计看不到真实原因。
        if ambiguous:
            steps.append(ReasonStep(
                "R13_AMBIGUOUS",
                "候选域间边际 {:.3f} 过小（top1 与 top2 势均力敌）".format(margin),
                "无法在候选间择一，预取等于掷硬币",
                "VETO" if not (ready and domain) else "KEEP_ONLY", 0.0))
            cf = [{
                "if": "同一前序域的转移边际扩大到阈值以上，或 3-gram 交叉验证给出一致指向",
                "then": "可重新产出唯一预取目标",
                "target": str(domain or ""),
            }]
            if ready and domain:
                return self._finish(Verdict.KEEP_ONLY, domain, confidence, keep_steps,
                                    steps, "候选歧义，抑制跨域预取", extra_cf=cf)
            return self._finish(Verdict.VETO, None, confidence, 0, steps,
                                "候选歧义，无唯一目标", extra_cf=cf)

        # R03：无预测依据（自续预测例外：它的 ready 语义是"不值得搬"，非"没依据"）
        if (not ready or not domain) and not (domain and self_loop):
            steps.append(ReasonStep(
                "R03_NO_SIGNAL",
                "预测未达门限或无目标域（confidence={:.3f} gate={:.3f}）".format(
                    confidence, gate),
                "当前无可用预测依据", "VETO", 1.0))
            cf = [{
                "if": "同一前序域上观测到更稳定的转移（置信≥门限 {:.2f}）".format(gate),
                "then": "可进入预取裁决策",
                "target": "",
            }]
            return self._finish(Verdict.VETO, None, confidence, 0, steps,
                                "预测未就绪，不臆测预取", extra_cf=cf)

        # E8-R15：冷启动期用影子命中率代入门率先验（若有影子证据），
        # 否则再弱的信号都会被 prior=1.0 放大成"看似可信"。
        prior_hit, prior_samples = hit_rate, samples
        if (
            samples < self.cfg.cold_start_samples
            and int(shadow_samples or 0) >= self.cfg.cold_start_samples
        ):
            prior_hit, prior_samples = shadow_hit_rate, int(shadow_samples)
        verdict_conf = self._confidence(confidence, gate, prior_hit, prior_samples)
        keep = keep_steps

        # R04：置信度不足门限
        margin = confidence - gate
        if margin < self.cfg.min_margin:
            steps.append(ReasonStep(
                "R04_GATE_MARGIN",
                "置信度 {:.3f} < 门限 {:.3f}（差 {:.3f}）".format(confidence, gate, margin),
                "证据强度不足", "VETO", verdict_conf))
            return self._finish(Verdict.VETO, domain, verdict_conf, 0, steps,
                                "置信度未过门限")

        # R05：老阳冻结
        if pressure == "frozen":
            steps.append(ReasonStep(
                "R05_PRESSURE_FROZEN",
                "显存水位处于老阳（frozen），目标域 {}".format(domain),
                "任何预取都会加剧超支", "DEGRADE(keep=0)", verdict_conf))
            return self._finish(Verdict.DEGRADE, domain, verdict_conf, 0, steps,
                                "冻结水位，转整层卸载")

        # R06/R07：预算裁决
        if headroom is not None:
            headroom_i = int(headroom)
            if headroom_i < 0:
                steps.append(ReasonStep(
                    "R06_BUDGET_EXCEEDED",
                    "已用 {} tokens 超预算 {}（超支 {}）".format(
                        used_tokens, budget_tokens, -headroom_i),
                    "必须先收缩，不能预取", "DEGRADE(keep=0)", verdict_conf))
                cf = self._counterfactual_budget(
                    need=-headroom_i, domain=domain,
                    then="可恢复保活 {} 步".format(keep_steps))
                return self._finish(Verdict.DEGRADE, domain, verdict_conf, 0, steps,
                                    "上下文超预算，转收缩", extra_cf=cf)
            if headroom_i < self.cfg.chunk_tokens:
                steps.append(ReasonStep(
                    "R07_BUDGET_TIGHT",
                    "预算余量 {} tokens < 一个 chunk（{}）".format(
                        headroom_i, self.cfg.chunk_tokens),
                    "预取会挤占本层消费页", "KEEP_ONLY", verdict_conf))
                cf = self._counterfactual_budget(
                    need=self.cfg.chunk_tokens - headroom_i, domain=domain,
                    then="可预取 {} 域".format(domain))
                return self._finish(Verdict.KEEP_ONLY, domain, verdict_conf, keep,
                                    steps, "预算余量不足，仅保活", extra_cf=cf)

        # R08：保护域无需预取（已驻留语义）
        if domain in protected:
            steps.append(ReasonStep(
                "R08_PROTECTED",
                "目标域 {} 属保护域".format(domain),
                "保护域由 pinned 语义维持，预取冗余", "KEEP_ONLY", verdict_conf))
            return self._finish(Verdict.KEEP_ONLY, domain, verdict_conf, keep, steps,
                                "保护域无需预取")

        # R14（E8-R）：自续——预测目标就是当前域，跨域搬运无收益。
        # 只保活即可（页面已在 RAM），避免为"留在原地"做一次无效换入。
        if from_domain and domain == from_domain:
            stay = float(getattr(plan, "stay_prob", 0.0) or 0.0)
            detail = "预测目标域 {} 即当前域（自续{:.2f}）".format(
                domain, stay) if stay > 0 else "预测目标域 {} 即当前域（自续）".format(domain)
            steps.append(ReasonStep(
                "R14_SELF_LOOP",
                detail,
                "同域继续驻留即可，跨域预取无收益",
                "KEEP_ONLY", verdict_conf))
            return self._finish(Verdict.KEEP_ONLY, domain, verdict_conf, keep, steps,
                                "同域自续，仅维持驻留")

        # R16（E9）：段尾让位——自续已按经验生存曲线主动交还跨域预测。
        # 这一步不改变裁决方向（跨域预取本就合法），只把"为什么这次允许预取"
        # 记进审计链：否则一次段尾让位成功的预取，在事后归因里会看不出
        # 它与"自续判失败"的区别。
        if bool(getattr(plan, "handoff", False)):
            surv = float(getattr(plan, "survival", -1.0) or -1.0)
            steps.append(ReasonStep(
                "R16_SEGMENT_TAIL",
                "停留段已近尾（生存概率 {:.2f}），自续让位".format(surv)
                if surv >= 0 else "停留段已近尾，自续让位",
                "段尾继续判自续会吃掉切换预取窗口，交还跨域预测更优",
                "CONTINUE", verdict_conf))
            # R17（E9-B）：让位期部分信任——门限被有界放宽才放行的预测，必须留痕。
            # 不留痕的话，同一档"置信 0.47 < 门限 0.48 却放行"在事后审计里
            # 与门限失效无法区分，等于把一道有意的口子变成一处可疑的漏洞。
            relax = float(getattr(plan, "relax", 0.0) or 0.0)
            if relax > 0:
                strict = float(getattr(plan, "gate", 0.0) or 0.0)
                applied = float(getattr(plan, "gate_applied", 0.0) or 0.0)
                steps.append(ReasonStep(
                    "R17_HANDOFF_RELAX",
                    "让位期部分信任：门限 {:.2f} 放宽至 {:.2f}（-{:.2f}）".format(
                        strict, applied, relax),
                    "让位已独立证明段将结束，略低于原门限的候选值得放行；放宽有界且不低于 min_gate",
                    "CONTINUE", verdict_conf))

        # R09b：冷启动裁决（E5-5）——样本不足时预测器未被验证，默认仅保活。
        # 位置在 R05/R06/R07 之后、R09 之前：冻结与超预算等更强裁决不被降级，
        # keep_only 只拦下"无样本也要跨域预取"这一条（E4-B 命中率 0 的主因）。
        cold_start = samples < self.cfg.cold_start_samples
        # R15（E8-R）：冷启动但影子证据已立信 → 免降级。
        # 影子样本在 observe() 内对每次域切换自证核销，与门控/计划节流解耦，
        # 是预测器真实能力的无偏证据；据此可提前放行，避免"无 live 样本→
        # 恒 KEEP_ONLY→永不产生 live 样本"的自我封闭。
        shadow_ok = (
            bool(shadow_trusted)
            and int(shadow_samples or 0) >= self.cfg.cold_start_samples
            and float(shadow_hit_rate or 0.0) >= self.cfg.low_hit_rate
        )
        if cold_start and shadow_ok:
            steps.append(ReasonStep(
                "R15_SHADOW_TRUST",
                "live 样本 {} 不足，但影子样本 {} 次命中率 {:.0%} 已立信".format(
                    samples, shadow_samples, float(shadow_hit_rate or 0.0)),
                "影子证据无偏地验证了预测能力，冷启动降级可放宽",
                "CONTINUE", verdict_conf))
        elif cold_start and not self._cold_start_allows_prefetch():
            steps.append(ReasonStep(
                "R09_COLD_START",
                "冷启动样本不足（{} < {}），预测器尚未验证".format(
                    samples, self.cfg.cold_start_samples),
                "无验证先验，跨域预取易成无效搬运", "KEEP_ONLY", verdict_conf))
            return self._finish(Verdict.KEEP_ONLY, domain, verdict_conf, keep, steps,
                                "冷启动仅保活（TDS_TAIJI_COLD_START=allow 可放行）")

        # R09：命中率先验过低
        if (
            hit_rate is not None
            and samples >= self.cfg.min_samples
            and hit_rate < self.cfg.low_hit_rate
        ):
            steps.append(ReasonStep(
                "R09_LOW_PRIOR",
                "近 {} 次反馈命中率 {:.0%} 低于 {:.0%}".format(
                    samples, hit_rate, self.cfg.low_hit_rate),
                "预测器当前不可信，预取易成无效搬运", "KEEP_ONLY", verdict_conf))
            return self._finish(Verdict.KEEP_ONLY, domain, verdict_conf, max(0, keep - 1),
                                steps, "预测可信度不足，降为保活")

        # R10：高压只保活
        if pressure == "high":
            steps.append(ReasonStep(
                "R10_HIGH_PRESSURE",
                "显存水位老阴（high）",
                "预取收益不足以覆盖挤占风险", "KEEP_ONLY", verdict_conf))
            return self._finish(Verdict.KEEP_ONLY, domain, verdict_conf, keep, steps,
                                "高压水位，仅保活")

        # R11：全部通过
        steps.append(ReasonStep(
            "R11_ACCEPT",
            "置信 {:.3f}≥门限 {:.3f}、水位 {}、余量 {}、tier={}".format(
                confidence, gate, pressure,
                "n/a" if headroom is None else headroom, tier),
            "证据充分且资源允许", "PREFETCH", verdict_conf))

        # 低置信但有正向证据：不预取，只保活（防噪声）
        if verdict_conf < self.cfg.confidence_floor:
            steps.append(ReasonStep(
                "R12_LOW_CONVIDENCE",
                "综合置信 {:.3f} < 地板 {:.3f}".format(
                    verdict_conf, self.cfg.confidence_floor),
                "证据偏弱，抑制预取", "KEEP_ONLY", verdict_conf))
            return self._finish(Verdict.KEEP_ONLY, domain, verdict_conf, keep, steps,
                                "综合置信偏低，仅保活")

        return self._finish(Verdict.PREFETCH, domain, verdict_conf, keep, steps,
                            "允许预取")

    # ---- 辅助 ----

    def _confidence(
        self,
        confidence: float,
        gate: float,
        hit_rate: Optional[float],
        samples: int,
    ) -> float:
        """综合置信 = 预测置信 × 门限余量因子 × 命中率先验因子，夹紧到 [0,1]。"""
        margin = max(0.0, confidence - gate)
        margin_factor = 0.5 + 0.5 * min(1.0, margin / 0.30 if margin else 0.0)
        prior = 1.0
        if hit_rate is not None and samples >= self.cfg.min_samples:
            prior = 0.6 + 0.4 * max(0.0, min(1.0, hit_rate))
        return round(max(0.0, min(1.0, confidence * margin_factor * prior)), 4)

    def _counterfactual_budget(
        self, *, need: int, domain: Optional[str], then: str
    ) -> List[Dict[str, str]]:
        return [{
            "if": "可用 token 预算再增加 {} tokens（约 {} 页 KV）".format(
                need, max(1, round(need / max(1, self.cfg.chunk_tokens)))),
            "then": "结论由收缩/保活转为 {}".format(then),
            "target": str(domain or ""),
        }]

    def _finish(
        self,
        decision: Verdict,
        target: Optional[str],
        confidence: float,
        keep_steps: int,
        steps: List[ReasonStep],
        reason: str,
        extra_cf: Optional[List[Dict[str, str]]] = None,
    ) -> ReasonVerdict:
        self._verdicts[decision.value] += 1
        for s in steps:
            self._rules[s.rule] += 1
        cf = list(extra_cf or [])
        if decision in (Verdict.VETO, Verdict.DEGRADE) and not cf and target:
            cf.append({
                "if": "出现更强的转移证据（置信提升 0.10 以上）",
                "then": "可重建预取判断",
                "target": target,
            })
        return ReasonVerdict(
            decision=decision,
            target=target,
            confidence=confidence,
            keep_steps=max(0, int(keep_steps)),
            steps=steps,
            counterfactuals=cf,
            reason=reason,
        )

    # ---- 规则效力审计（E8-R） ----

    def note(self, verdict: Optional[ReasonVerdict], self_loop: bool = False) -> None:
        """登记一次待审计裁决（由调用方在生成计划后调用）。

        只记有目标域的裁决：没给出目标的 VETO 无从判定"该来没来"，记账无意义。
        ``self_loop`` 标记该次裁决目标就是当前域（E8-R 自续预测）：这类裁决验的是
        "该不该搬"，命中/落空的语义与跨域搬运不同，需单独记账，否则会把
        "本来就不该搬"算成 regret，把 regret 率虚抬。
        """
        if verdict is None:
            self._pending = None
            return
        try:
            self._pending = {
                "target": str(verdict.target) if verdict.target else None,
                "decision": verdict.decision.value,
                "confidence": float(verdict.confidence),
                "rule": verdict.steps[-1].rule if verdict.steps else "",
                "self_loop": bool(self_loop),
            }
        except Exception:  # noqa: BLE001 - 审计不允许影响主流程
            self._pending = None

    def review(self, actual_domain: Optional[str]) -> Optional[Dict[str, Any]]:
        """用真实到来的域核销上一次裁决，累计规则效力。

        返回本次记账明细（供日志/测试断言）；无可审计裁决时返回 None。
        语义：
            PREFETCH + 目标命中 → hit；PREFETCH + 未命中 → false_fire（无效搬运）
            KEEP_ONLY/VETO + 目标命中 → regret（错杀）；未命中 → avoided（正确拦下）
            自续裁决（self_loop）+ 留在原域 → stay_hit；已切走 → stay_miss
                （自续的"命中"不产生搬运收益，单独口径衡量判断质量）
        """
        if not actual_domain or not self._pending:
            return None
        pending, self._pending = self._pending, None
        target = pending.get("target")
        if not target:
            self._eff["no_target"] += 1
            return None
        decision = pending.get("decision")
        hit = actual_domain == target
        if pending.get("self_loop"):
            # 自续裁决：目标恒等于当时的当前域，只判"是否真的留下"
            self._eff["stay_reviewed"] += 1
            outcome = "stay_hit" if hit else "stay_miss"
            self._eff[outcome] += 1
            return {
                "actual": actual_domain,
                "target": target,
                "decision": decision,
                "rule": pending.get("rule", ""),
                "outcome": outcome,
                "self_loop": True,
            }
        self._eff["reviewed"] += 1
        if decision == Verdict.PREFETCH.value:
            outcome = "hit" if hit else "false_fire"
        else:
            outcome = "regret" if hit else "avoided"
        self._eff[outcome] += 1
        return {
            "actual": actual_domain,
            "target": target,
            "decision": decision,
            "rule": pending.get("rule", ""),
            "outcome": outcome,
        }

    def efficacy(self) -> Dict[str, Any]:
        """规则效力指标：precision 越高说明放行真有用，regret 高说明拦错太多。"""
        e = self._eff
        reviewed = e.get("reviewed", 0)
        pf = e.get("hit", 0) + e.get("false_fire", 0)
        blocked = e.get("regret", 0) + e.get("avoided", 0)
        out: Dict[str, Any] = {
            "reviewed": reviewed,
            "hit": e.get("hit", 0),
            "false_fire": e.get("false_fire", 0),
            "regret": e.get("regret", 0),
            "avoided": e.get("avoided", 0),
            "no_target": e.get("no_target", 0),
            # E8-R 自续口径
            "stay_reviewed": e.get("stay_reviewed", 0),
            "stay_hit": e.get("stay_hit", 0),
            "stay_miss": e.get("stay_miss", 0),
        }
        if pf:
            out["precision"] = round(e.get("hit", 0) / pf, 4)
            out["false_fire_rate"] = round(e.get("false_fire", 0) / pf, 4)
        if blocked:
            out["regret_rate"] = round(e.get("regret", 0) / blocked, 4)
        if e.get("stay_reviewed"):
            out["stay_accuracy"] = round(
                e.get("stay_hit", 0) / e["stay_reviewed"], 4)
        return out

    # ---- 观测 ----

    def stats(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "enabled": self._enabled(),
            "calls": self._calls,
            "verdicts": dict(self._verdicts),
            "rules": dict(self._rules),
            "efficacy": self.efficacy(),
        }
        if self._calls:
            out["prefetch_ratio"] = round(
                self._verdicts.get(Verdict.PREFETCH.value, 0) / self._calls, 4)
        return out

    def reset(self) -> None:
        self._calls = 0
        self._verdicts.clear()
        self._rules.clear()
        self._pending = None
        self._eff.clear()


_reasoner: Optional[TaijiReasoner] = None


def get_taiji_reasoner() -> TaijiReasoner:
    """全局单例。"""
    global _reasoner
    if _reasoner is None:
        _reasoner = TaijiReasoner()
    return _reasoner


def reset_taiji_reasoner() -> None:
    """重置单例（测试用）。"""
    global _reasoner
    _reasoner = None


__all__ = [
    "ReasonStep",
    "ReasonVerdict",
    "ReasonerConfig",
    "TaijiReasoner",
    "Verdict",
    "get_taiji_reasoner",
    "reset_taiji_reasoner",
]
