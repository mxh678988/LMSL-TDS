# -*- coding: utf-8 -*-
"""太极·域转移预测器（Taiji Domain Predictor, TDP）—— 自研预测器。

哲学内核
=========
把太极紫梅理论运转逻辑注入访问序列预测，替代纯统计 N-gram 的"无差别
频率排序"：

    太极（一）  →  整条域访问序列视为一个动态整体（窗口内全部历史）
    两仪（阴阳）→  最近使用距离加权：近期访问 = 阳（加分、倾向保活），
                  久未访问 = 阴（无加成、倾向换出），recency 即阴阳消长
    四象（压力）→  显存水位调制置信门限：压力越高门限越高（老阴/老阳
                  保守不误判），压力低则门限放宽（少阴激进预判）
    八卦（八域）→  转移统计按八域计数；BAGUA_KEEP_STEPS 决定保活档位
                  （保活步数大 → 三才 L0 驻留建议）
    三才（层级）→  预测结果映射存储层级：tier0=VRAM 驻留（保活）、
                  tier1=RAM 预取、tier2=SSD 不进

与传统 N-gram 对比
==================
    传统：confidence = 最高转移频率，无时间维度，无压力调制
    太极：score = 转移频率 + 两仪 recency 加成，置信门限随四象压力浮动，
          并按八卦保活步数给出三才层级建议

设计约束
=========
- 纯标准库，零第三方依赖，不触碰宿主；
- 接口与 kv/domain_predictor.DomainPredictor 兼容（observe/predict/reset）；
- 无观测/无依据时不产出预测，不臆测。
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

from .taiji_policy import (
    BAGUA_KEEP_STEPS,
    PressureState,
    YANG,
    YIN,
)

# Wilson 区间 90% 单侧 z 值（固定常量，保证跨平台/跨轮次可复现）
_Z_WILSON = 1.645


def _wilson_lower(hits: float, total: float, z: float = _Z_WILSON) -> float:
    """伯努利比例的 Wilson 置信下界（小样本自动保守，大样本趋近真实频率）。

    hits/total 为"最高频候选的转移计数 / 该前域的总转移计数"。
    total=1、hits=1 时下界仅约 0.27，可抑制"一条样本即 100% 置信"的虚高。
    """
    if total <= 0:
        return 0.0
    p = max(0.0, min(1.0, hits / total))
    n = float(total)
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    margin = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n)))
    return max(0.0, min(1.0, (centre - margin) / denom))


@dataclass
class TaijiPrediction:
    """一次太极域预测结果。"""

    domain: Optional[str]      # 预测的下一个域；None = 未产出
    confidence: float          # 组合置信度（0~1）
    ready: bool = False        # 是否达到门限产出
    tag: str = YIN             # 两仪标签：yang=保活建议 / yin=预取建议
    tier: int = 2              # 三才层级建议：0=VRAM 1=RAM 2=不进
    pressure: str = "low"      # 四象压力档位（决策时水位）
    reason: str = ""

    # ---- E8 新增字段（均有默认值，不影响旧调用方）----
    calibrated: float = 0.0    # Wilson 校准置信（小样本折价后）
    margin: float = 1.0        # top1 与 top2 的评分差（越大越不歧义）
    ambiguous: bool = False    # 是否势均力敌（歧义）
    agreement: int = 0         # 3-gram 交叉验证：1=一致 / 0=无高阶样本 / -1=冲突
    support: int = 0           # 该前域的总转移样本数
    candidates: Tuple[Tuple[str, float], ...] = ()   # (域, 评分) 降序，最多 3 项
    self_loop: bool = False    # E8-R：预测为自续（下一个仍是当前域，无需搬运）
    stay_prob: float = 0.0     # E8-R：自续概率 p(留下 | 当前域)
    survival: float = -1.0     # E9：P(当前段还将延续) ，-1=样本不足未估计
    handoff: bool = False      # E9：因段尾让位而放弃自续、转投跨域预测
    gate: float = 0.0          # E9-B：本次实际生效门限（让位期=放宽后的门限）
    relax: float = 0.0         # E9-B：让位期门限放宽量（0=未放宽）

    def to_dict(self) -> Dict[str, object]:
        return {
            "domain": self.domain,
            "confidence": round(self.confidence, 4),
            "ready": self.ready,
            "tag": self.tag,
            "tier": self.tier,
            "pressure": self.pressure,
            "reason": self.reason,
            "calibrated": round(self.calibrated, 4),
            "margin": round(self.margin, 4),
            "ambiguous": self.ambiguous,
            "agreement": self.agreement,
            "support": self.support,
            "candidates": [[d, round(s, 4)] for d, s in self.candidates],
            "self_loop": self.self_loop,
            "stay_prob": round(self.stay_prob, 4),
            "survival": round(self.survival, 4),
            "handoff": self.handoff,
            "gate": round(self.gate, 4),
            "relax": round(self.relax, 4),
        }


@dataclass
class AdaptiveGateConfig:
    """在线自适应门限配置（方向2·E1）。

    用真实访问反馈的命中率驱动门限偏移：
        命中率低于 target → 抬高门限（少产出、更保守，减少错杀）
        命中率高于 target + hi_band → 压低门限（多产出、更激进，增加预取收益）

    偏移量 gate_delta 参与最终门限：幅度由 max_delta 约束，下限由 min_gate 兜底。
    **上界不夹紧**——老阳（FROZEN）门限本就高于 1.0 用于硬抑制预取，
    若在此夹到 1.0 会让高压抑制失效，因此只保证不越过下限。
    """

    enabled: bool = True
    window: int = 50                    # 反馈样本窗口
    target_hit: float = 0.65            # 期望命中率
    lo_band: float = 0.05               # 低于 target-lo_band 抬门限
    hi_band: float = 0.10               # 高于 target+hi_band 压门限
    step: float = 0.02                  # 每次调整步长
    min_samples: int = 10               # 样本不足不调整
    max_delta: float = 0.20             # 偏移绝对值上限
    min_gate: float = 0.40              # 有效门限下限（防止全放行）


@dataclass
class TaijiPredictorConfig:
    """太极预测器配置。"""

    window: int = 20            # 序列窗口（太极整体）
    base_gate: float = 0.60     # 基准置信门限（四象·少阳）
    recency_bonus: float = 0.15 # 两仪·阳加成上限（最近一次访问满额）
    low_gate_factor: float = 0.80      # 少阴（低压）：门限 × 0.8（激进预判）
    high_gate_delta: float = 0.10      # 老阴（高压）：门限 + 0.1
    frozen_gate_delta: float = 0.20    # 老阳（冻结）：门限 + 0.2
    adaptive: AdaptiveGateConfig = field(default_factory=AdaptiveGateConfig)

    # ---- E8 能力升级配置 ----
    trigram: bool = True               # 3-gram 交叉验证开关
    trigram_bonus: float = 0.10        # 3-gram 与 2-gram 一致时的置信加成（乘高阶置信）
    trigram_conflict: float = 0.5      # 3-gram 与 2-gram 结论不同且自身置信达此值 → 判冲突
    conflict_damp: float = 0.75        # 冲突时的置信折价系数
    ambiguity_margin: float = 0.05     # top1-top2 评分差低于此值 → 歧义抑制
    ambiguity_damp: float = 0.6        # 歧义时的置信折价系数
    block_ambiguous: bool = True       # 歧义时是否禁止产出 ready
    min_support: int = 3               # 影子立信所需最小转移样本（供 trust() 用）
    wilson_calibration: bool = True    # Wilson 小样本置信校准（关闭=旧口径，供 A/B）
    decay_half_life: int = 0           # 时间衰减半衰期（观测次数；0=关闭）
    shadow: bool = True                # 影子自学习（observe 时自动核销/生成）
    # E8-2 影子门限折价：影子预测只做统计、不做搬运，若沿用真实 CRITICAL 门限，
    # 小样本下 Wilson 下界永远够不到 → coverage≈0，"预测能力可自证"落空。
    # 影子按 base_gate × 本系数 取统计门限，产出样本但命中率仍按真实到达核销。
    shadow_gate_factor: float = 0.75
    stay_model: bool = True            # 停留时长建模（用历史连续段均值校正保活步数）
    # E8-R 自续（stay）预测：块状负载下"下一个仍是当前域"，跨域预取必然落空。
    # 同域连续访问此前只用于停留时长建模、不进转移计数，因此永远预测不出"留下"，
    # 只能靠 R14 事后兜底。这里把自续当成一类正规预测：p_stay 高则直接判自续，
    # 既不搬运也不污染跨域命中率（影子统计单独记账）。
    self_loop_model: bool = True
    self_loop_min: float = 0.5         # p_stay 达到此值 → 判自续
    self_loop_samples: int = 4         # 自续判定所需最少同域连续观测
    # ---- E9 块尾让位（生存分析）----
    # E8-R 的自续只看 p_stay = stay/(stay+out)，是"整段历史"的比例，看不到
    # "当前这一段已经跑了多久"。块状负载每段长度固定时，段尾 p_stay 依然很高
    # （因为整段大部分步数都在自续），于是自续一路判到最后一步，跨域预取窗口
    # 被整段吃掉——切换那一刻必然 miss。这里补上条件生存概率：
    #   S(k) = P(段长 > k | 已完成段直方图)，k = 当前段已连续步数。
    # S 低即"这段快结束了"，让位给跨域预测，把预取窗口还给真正的切换点。
    stay_survival: bool = True
    stay_survival_min: float = 0.5     # 生存概率低于此值 → 放弃自续
    stay_handoff_lead: int = 2         # 剩余预期步数低于此值 → 提前让位（预取窗口）
    stay_hist_cap: int = 32            # 直方图分箱上限（更长段归入末箱）
    stay_hist_min_runs: int = 2        # 生存估计所需最少已完成段数
    # ---- E9-B 让位期部分信任（放宽校准门限）----
    # E9 让位后跨域预测仍走原门限，段尾那条最该预取的预测反而常被拦下
    # （实测 0.47 vs 0.48）。让位本身是"必须切换"的独立证据，据此给跨域预测
    # 一份有界的部分信任：门限按系数折价、并受绝对放宽上限与 min_gate 双重夹紧，
    # 只放宽"够不着门限一点点"的候选，不放行低置信噪声（那不是部分信任，是放弃门控）。
    handoff_relax: bool = True
    handoff_gate_factor: float = 0.95  # 让位期门限 × 本系数（只兜极小门限，避免被折穿）
    handoff_relax_max: float = 0.02    # 绝对放宽上限（实测 0.02 恰能救回 0.47 vs 0.48 那条）


class TaijiPredictor:
    """太极·域转移预测器：两仪 recency × 四象压力 × 八卦域统计 × 三才层级。"""

    def __init__(self, config: Optional[TaijiPredictorConfig] = None):
        self.cfg = config or TaijiPredictorConfig()
        self._history: List[str] = []
        self._ngram: Dict[str, Counter] = defaultdict(Counter)
        # E8 高阶回退：3-gram (prev2, prev1) -> Counter(next)
        self._trigram: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        # E8 时间衰减：转移键 -> 最近一次更新时的观测编号
        self._ticks: int = 0
        self._stamp2: Dict[Tuple[str, str], int] = {}
        self._stamp3: Dict[Tuple[str, str, str], int] = {}
        # 在线自适应状态：真实命中反馈 + 门限偏移 + 待核销的预测
        self._feedback: Deque[bool] = deque(maxlen=max(1, self.cfg.adaptive.window))
        self._gate_delta: float = 0.0
        self._pending: Optional[TaijiPrediction] = None
        # E8 影子自学习：独立于 live 待核销槽，域切换处自行核销/生成
        self._shadow_pending: Optional[TaijiPrediction] = None
        # E8 停留时长建模：当前连续段长度 + 各域历史连续段 (总步数, 段数)
        self._run_len: int = 0
        self._runs: Dict[str, List[float]] = {}
        # E9 停留段长直方图：域 -> {段长分箱: 段数}，用于条件生存概率 S(k)
        self._run_hist: Dict[str, Dict[int, int]] = {}
        # E8-R 自续计数：域 -> 同域连续访问次数（作为"留下"的观测样本）
        self._self_cnt: Dict[str, int] = defaultdict(int)
        # E8-R 自续待核销：(域, 校准置信)，每次访问重建、下次访问核销
        self._stay_pending: Optional[Tuple[str, float]] = None
        self._shadow: Dict[str, float] = {
            "switches": 0,      # 观测到的域切换次数
            "scored": 0,        # 有影子预测可核销的切换数（产出样本窗口）
            "hits": 0,          # 影子 top1 命中次数
            "abstain": 0,       # 影子未产出（无样本/门限未达/歧义）
            "self_loop": 0,     # 预测为自续（无需跨域搬运）的次数
            "stay_scored": 0,   # 自续预测被核销的次数（不计入跨域命中率）
            "stay_hits": 0,     # 自续预测命中（确实留在原域）
            "handoff": 0,       # E9 因段尾让位而放弃自续的次数
            "handoff_relax": 0,        # E9-B 让位期实际放宽门限的次数
            "handoff_relax_pass": 0,   # E9-B 放宽后由"拦下"翻转为"放行"的次数
            "brier": 0.0,       # 校准置信的 Brier 累加
            "conf_sum": 0.0,    # 校准置信累加（求均值）
        }

    # ---- 观测 ----

    def observe(self, domain: str) -> None:
        """记录一次域访问（2-gram/3-gram 转移计数，同域连续合并）。

        E8：域切换处顺带完成影子预测的核销与再生成——不预取、不搬运，
        只用零成本计数换取「预测能力可自证」的样本，打破
        「无样本 → 门控关闭 → 无样本」的死循环。
        """
        if not domain:
            return
        # E8-R：先核销上一访问留下的自续预测。自续的核销点是"每一次访问"，
        # 不能挂在切换处——切换处按定义必然不是自续，账会永远记成落空。
        self._score_stay(domain)
        if self._history and domain == self._history[-1]:
            # E8：同域连续访问不构成转移，但用于停留时长建模
            self._run_len += 1
            # E8-R：同时作为"自续"的观测样本，供 p_stay 估计
            self._self_cnt[domain] += 1
            self._make_stay_pending(domain)
            return
        self._ticks += 1
        # E8：切换处结算上一段的停留时长（段长 = 连续访问次数）
        if self._history:
            self._close_run(self._history[-1])

        # 1) 先用真实到达域核销上一次影子预测（此时 history 末尾仍是旧域）
        if self._shadow_pending is not None:
            self._score_shadow(domain)

        # 2) 更新 2-gram / 3-gram 转移计数（含可选时间衰减）
        prev = self._history[-1] if self._history else None
        if prev is not None:
            self._inc2(prev, domain)
            if self.cfg.trigram and len(self._history) >= 2:
                self._inc3(self._history[-2], prev, domain)

        self._history.append(domain)
        if self._run_len <= 0:
            self._run_len = 1
        if len(self._history) > self.cfg.window:
            self._history.pop(0)

        # 3) 为下一次切换生成影子预测（压力档按 CRITICAL 取基准门限，
        #    避免影子样本受实时水位漂移影响，保证统计口径可比）
        #    E8-R：关闭自续分支——该槽位在切换处核销，按定义必非自续；
        #    自续由 _make_stay_pending 在每次访问单独生成与核销。
        if self.cfg.shadow:
            self._shadow_pending = self._infer(
                self._history[-1], PressureState.CRITICAL,
                gate_override=self.shadow_gate(), allow_self_loop=False,
            )
        else:
            self._shadow_pending = None
        self._make_stay_pending(self._history[-1])

    def _stay_estimate(self, domain: str) -> Tuple[float, int, int, float]:
        """自续估计：(p_stay, 连续次数, 转移次数, Wilson 下界)。"""
        stay = int(self._self_cnt.get(domain, 0) or 0)
        out_cnt = sum((self._ngram.get(domain) or {}).values())
        denom = stay + float(out_cnt)
        if denom <= 0:
            return 0.0, stay, 0, 0.0
        return stay / denom, stay, int(out_cnt), _wilson_lower(stay, int(round(denom)))

    def _tail_handoff(self, domain: Optional[str]) -> Tuple[bool, float]:
        """E9：当前停留段是否已到尾巴 → (是否让位, 生存概率)。

        两个判据任一成立即让位：①条件生存概率低于阈值（段明确快结束）；
        ②预期剩余步数小于预取提前量（来不及搬运，必须提前交还跨域预测）。
        样本不足时两者均为 None → 不让位，保持 E8-R 行为。
        """
        if not domain or not self.cfg.stay_survival:
            return False, -1.0
        surf = self.survival(domain)
        resid = self.residual(domain)
        if surf is not None and surf < float(self.cfg.stay_survival_min):
            return True, float(surf)
        if resid is not None and resid < float(self.cfg.stay_handoff_lead):
            return True, float(surf if surf is not None else -1.0)
        return False, float(surf if surf is not None else -1.0)

    def handoff_gate(self, state: PressureState, gate_override: Optional[float] = None) -> Tuple[float, float]:
        """E9-B：让位期门限 → (实际门限, 放宽量)。

        让位是「这一段马上要结束」的独立证据，据此给跨域预测一份**有界**的部分信任：

            放宽量 = min(门限 × (1 - factor), handoff_relax_max)
            实际门限 = max(min_gate, 门限 - 放宽量)

        三道夹紧是刻意的：系数折价保证随压力档同步缩放（高压少放行），
        绝对上限防止 FROZEN 的硬抑制被折价折穿，min_gate 兜住全放行。
        放宽只覆盖「差一点点够不到门限」的候选——低置信噪声照旧拦下。
        """
        base = (float(gate_override) if gate_override is not None
                else float(self.effective_gate(state)))
        if not self.cfg.handoff_relax:
            return base, 0.0
        factor = max(0.0, min(1.0, float(self.cfg.handoff_gate_factor)))
        relax = min(base * (1.0 - factor), max(0.0, float(self.cfg.handoff_relax_max)))
        if relax <= 0.0:
            return base, 0.0
        floor = float(self.cfg.adaptive.min_gate)
        relaxed = max(floor, base - relax)
        return relaxed, round(max(0.0, base - relaxed), 4)

    def _make_stay_pending(self, domain: str) -> None:
        """为"下一次访问是否仍留在本域"生成待核销的自续预测。

        与切换槽位分离：自续只问"该不该搬"，因此每次访问都留一个待核销点，
        由 _score_stay 在真正到达时核销，形成不受门控影响的独立准确率。
        """
        if not self.cfg.self_loop_model or not self.cfg.shadow:
            self._stay_pending = None
            return
        p_stay, stay, out_cnt, wilson = self._stay_estimate(domain)
        if stay < self.cfg.self_loop_samples or p_stay < self.cfg.self_loop_min:
            self._stay_pending = None
            return
        # E9：段尾不再挂自续待核销——否则这段的最后几步会稳定记成"自续落空"，
        # 把已经让位成功的段尾污名化成预测错误，自续准确率被系统性低估。
        handoff, _surf = self._tail_handoff(domain)
        if handoff:
            self._stay_pending = None
            return
        self._stay_pending = (domain, min(1.0, wilson))

    def _score_stay(self, actual: str) -> Optional[bool]:
        """核销自续预测：命中=确实留在原域。不计入跨域命中率。"""
        pend, self._stay_pending = self._stay_pending, None
        if pend is None:
            return None
        target, _conf = pend
        self._shadow["stay_scored"] += 1
        hit = target == actual
        if hit:
            self._shadow["stay_hits"] += 1
            self._shadow["self_loop"] += 1
        return hit

    def shadow_gate(self) -> float:
        """影子统计门限（E8-2）：真实 CRITICAL 门限 × shadow_gate_factor。

        影子不驱动搬运动作，只负责产出「可核销的预测样本」；若沿用真实门限，
        小样本 Wilson 下界（n=2/3 时 ≈0.34/0.44）永远低于 0.60，coverage 恒 0，
        trust() 无从立信，门控又回到缺省关闭——E8 本要打破的循环会换个形态复现。
        """
        factor = float(self.cfg.shadow_gate_factor or 1.0)
        return self.effective_gate(PressureState.CRITICAL) * factor

    # ---- E8 计数与衰减 ----

    def _decay_factor(self, stamp: int) -> float:
        """指数衰减因子：距上次更新经过的观测次数换算半衰期。"""
        half = int(self.cfg.decay_half_life or 0)
        if half <= 0:
            return 1.0
        age = max(0, self._ticks - int(stamp))
        return 0.5 ** (age / float(half))

    def _eff2(self, prev: str, nxt: str) -> float:
        """2-gram 有效计数（含衰减）。"""
        cnt = self._ngram.get(prev, {}).get(nxt, 0)
        if not cnt:
            return 0.0
        return float(cnt) * self._decay_factor(self._stamp2.get((prev, nxt), self._ticks))

    def _eff3(self, prev2: str, prev1: str, nxt: str) -> float:
        """3-gram 有效计数（含衰减）。"""
        cnt = self._trigram.get((prev2, prev1), {}).get(nxt, 0)
        if not cnt:
            return 0.0
        return float(cnt) * self._decay_factor(
            self._stamp3.get((prev2, prev1, nxt), self._ticks)
        )

    def _inc2(self, prev: str, nxt: str) -> None:
        """2-gram 计数 +1（衰减开启时先把旧计数折到当前时点再加）。"""
        key = (prev, nxt)
        cell = self._ngram[prev]
        if self.cfg.decay_half_life:
            cell[nxt] = int(round(self._eff2(prev, nxt) + 1.0))
        else:
            cell[nxt] = int(cell.get(nxt, 0)) + 1
        self._stamp2[key] = self._ticks

    def _inc3(self, prev2: str, prev1: str, nxt: str) -> None:
        """3-gram 计数 +1（同 2-gram 的衰减口径）。"""
        cell = self._trigram[(prev2, prev1)]
        if self.cfg.decay_half_life:
            cell[nxt] = int(round(self._eff3(prev2, prev1, nxt) + 1.0))
        else:
            cell[nxt] = int(cell.get(nxt, 0)) + 1
        self._stamp3[(prev2, prev1, nxt)] = self._ticks

    # ---- E8 停留时长建模 ----

    def _close_run(self, domain: str) -> None:
        """结算一段连续停留，累积 (总步数, 段数) 与段长直方图。"""
        n = max(1, int(self._run_len or 1))
        cell = self._runs.get(domain)
        if cell is None:
            self._runs[domain] = [float(n), 1.0]
        else:
            cell[0] += n
            cell[1] += 1.0
        hist = self._run_hist.get(domain)
        if hist is None:
            hist = {}
            self._run_hist[domain] = hist
        bucket = min(n, int(self.cfg.stay_hist_cap))
        hist[bucket] = hist.get(bucket, 0) + 1
        self._run_len = 1

    def survival(self, domain: Optional[str], run_len: Optional[int] = None) -> Optional[float]:
        """条件生存概率 P(段长 > k)：当前段已跑 k 步、还会继续的概率。

        E8 的 p_stay 是「整段历史里留下 vs 离开」的比例，对段尾不敏感：
        一段长 100 的停留里，第 100 步的 p_stay 仍接近 0.99，于是自续一直判到
        最后一步，跨域预取窗口被整段吃掉。这里改用已完成段的经验生存曲线，
        S(k) = #{段长 > k} / #{段长 >= k}（Laplace 平滑，小样本保守），
        段尾自然掉到 0，从而把控制权交还跨域预测。
        """
        if not self.cfg.stay_survival or not domain or not self.cfg.stay_model:
            return None
        hist = self._run_hist.get(domain)
        if not hist:
            return None
        runs = sum(hist.values())
        if runs < max(1, int(self.cfg.stay_hist_min_runs)):
            return None
        k = max(0, int(self._run_len if run_len is None else run_len))
        cap = int(self.cfg.stay_hist_cap)
        if k > cap:  # 已越过历史最长段：分布外，保守判"未结束"
            return 1.0
        # 已知段长短于 k+1 的样本必然已结束；分箱里长度 == cap 的是"至少 cap"。
        longer = 0
        at_least = 0
        for limit, cnt in hist.items():
            if limit > k:
                longer += cnt
                at_least += cnt
            elif limit == k:
                at_least += cnt
        denom = at_least + 1.0
        return round((longer + 0.5) / denom, 4) if denom > 0 else None

    def residual(self, domain: Optional[str], run_len: Optional[int] = None) -> Optional[float]:
        """预期剩余步数 E[L - k | L >= k]：段尾预警量，比概率更贴近调度决策。

        固定段长 12 的负载下，第 10 步就应开始为切换做准备（预取要时间），
        若等到 S(k) 掉到 0.5 以下（第 12 步）才让位，预取窗口已被压成 0。
        """
        if not self.cfg.stay_survival or not domain or not self.cfg.stay_model:
            return None
        hist = self._run_hist.get(domain)
        if not hist:
            return None
        runs = sum(hist.values())
        if runs < max(1, int(self.cfg.stay_hist_min_runs)):
            return None
        k = max(0, int(self._run_len if run_len is None else run_len))
        if k > int(self.cfg.stay_hist_cap):
            return None
        acc = 0.0
        denom = 0.0
        for limit, cnt in hist.items():
            if limit >= k:
                denom += cnt
                acc += cnt * max(0, limit - k)
        if denom <= 0:
            return None
        return round(acc / denom, 3)

    def expected_stay(self, domain: Optional[str]) -> Optional[float]:
        """该域的历史平均停留步数（无数据返回 None，调用方沿用默认保活）。"""
        if not self.cfg.stay_model or not domain:
            return None
        cell = self._runs.get(domain)
        if not cell or cell[1] <= 0:
            return None
        return round(cell[0] / cell[1], 3)

    def stay_stats(self) -> Dict[str, float]:
        return {d: round(c[0] / c[1], 2) for d, c in self._runs.items() if c[1] > 0}

    # ---- E8 影子自学习 ----

    def _score_shadow(self, actual: str) -> Optional[bool]:
        """用真实到达域核销影子预测：只统计「已产出且非歧义」的预测。"""
        pend, self._shadow_pending = self._shadow_pending, None
        if pend is None:
            return None
        self._shadow["switches"] += 1
        if pend.self_loop:
            # E8-R：自续预测单独记账——它验的是"该不该搬"，不是"搬到哪"，
            # 混进跨域命中率会把准确率虚抬成看似很高的假象。
            self._shadow["stay_scored"] += 1
            if pend.domain == actual:
                self._shadow["stay_hits"] += 1
                self._shadow["self_loop"] += 1
            return None
        if not pend.domain or not pend.ready:
            # 未产出（无样本 / 低于门限 / 歧义）→ 记弃权，不计命中率
            self._shadow["abstain"] += 1
            if pend.domain and pend.domain == actual:
                self._shadow["self_loop"] += 1
            return None
        hit = pend.domain == actual
        self._shadow["scored"] += 1
        if hit:
            self._shadow["hits"] += 1
        self._shadow["brier"] += (pend.calibrated - (1.0 if hit else 0.0)) ** 2
        self._shadow["conf_sum"] += pend.calibrated
        # E8：影子样本也可驱动门限自适应（live 反馈缺失时的唯一证据源）
        self._adapt_gate()
        return hit

    def shadow_stats(self) -> Dict[str, Any]:
        """影子预测统计：真实预测准确率（不受门控/节流影响）。"""
        s = self._shadow
        scored = int(s["scored"])
        switches = int(s["switches"])
        hits = int(s["hits"])
        return {
            "enabled": bool(self.cfg.shadow),
            "switches": switches,
            "scored": scored,
            "hits": hits,
            "abstain": int(s["abstain"]),
            "hit_rate": round(hits / scored, 4) if scored else 0.0,
            "coverage": round(scored / switches, 4) if switches else 0.0,
            "brier": round(s["brier"] / scored, 4) if scored else None,
            "mean_calibrated": round(s["conf_sum"] / scored, 4) if scored else 0.0,
            "gate": round(self.shadow_gate(), 4),
            # E8-R 自续统计：验证"该搬/不该搬"的判断质量
            "stay_scored": int(s.get("stay_scored", 0)),
            "stay_hits": int(s.get("stay_hits", 0)),
            "stay_hit_rate": (
                round(s.get("stay_hits", 0) / s["stay_scored"], 4)
                if s.get("stay_scored") else 0.0),
            # E9 段尾让位：有多少次自续因"这段快结束"而主动交还跨域预测
            "handoff": int(s.get("handoff", 0)),
            # E9-B 让位期部分信任：放宽门限的次数 / 其中由拦下翻转为放行的次数
            "handoff_relax": int(s.get("handoff_relax", 0)),
            "handoff_relax_pass": int(s.get("handoff_relax_pass", 0)),
        }

    def trust(self, min_samples: int = 8, min_hit: float = 0.5) -> Dict[str, Any]:
        """给出「预测器是否立信」的证据（供 page_manager 门控使用）。

        优先影子样本：它覆盖全部域切换、不受门控与计划节流影响，是预测器
        真实能力的无偏度量；live 反馈样本仅在影子关闭时兜底。
        """
        sh = self.shadow_stats()
        live_n = len(self._feedback)
        live_hit = (sum(1 for x in self._feedback if x) / live_n) if live_n else 0.0
        if sh["enabled"] and sh["scored"] > 0:
            samples, hit_rate, src = sh["scored"], sh["hit_rate"], "shadow"
        else:
            samples, hit_rate, src = live_n, live_hit, ("live" if live_n else "none")
        return {
            "trusted": bool(samples >= max(1, int(min_samples)) and hit_rate >= min_hit),
            "source": src,
            "samples": int(samples),
            "hit_rate": round(float(hit_rate), 4),
            "min_samples": int(min_samples),
            "min_hit": float(min_hit),
            "shadow": sh,
            "live": {"samples": live_n, "hit_rate": round(live_hit, 4)},
        }

    # ---- 太极决策 ----

    def _recency_bonus(self, candidate: str) -> float:
        """两仪·阳加成：候选域在历史中的最近距离越近，加成越高。"""
        for dist, dom in enumerate(reversed(self._history), start=1):
            if dom == candidate:
                return self.cfg.recency_bonus * (1.0 / dist)
        return 0.0

    def _gate_for_pressure(self, state: PressureState) -> float:
        """四象·压力调制门限。"""
        base = self.cfg.base_gate
        if state is PressureState.LOW:
            return base * self.cfg.low_gate_factor
        if state is PressureState.HIGH:
            return base + self.cfg.high_gate_delta
        if state is PressureState.FROZEN:
            return base + self.cfg.frozen_gate_delta
        return base  # CRITICAL

    def effective_gate(self, state: PressureState) -> float:
        """四象压力门限 + 在线自适应偏移。

        下限由 min_gate 兜底，上界不封顶：FROZEN 档门限刻意 >1.0 以硬抑制预取。
        """
        gate = self._gate_for_pressure(state) + self._gate_delta
        if not self.cfg.adaptive.enabled:
            return gate
        return max(self.cfg.adaptive.min_gate, gate)

    # ---- 在线自适应（方向2·E1）----

    def feedback(self, actual: Optional[str]) -> Optional[bool]:
        """核销上一次已产出的预测，用真实结果驱动门限自适应。

        actual: 真实发生的下一个域；None 表示本轮无后续访问（按未命中计，
                因为预测的预取没有换来真实使用，属于空投入）。

        返回 True=命中 / False=未命中 / None=无可核销预测。
        未产出预测（ready=False）不计分，避免门限自激震荡。
        """
        pending, self._pending = self._pending, None
        if pending is None or not pending.ready or not pending.domain:
            return None
        hit = bool(actual) and actual == pending.domain
        self._feedback.append(hit)
        self._adapt_gate()
        return hit

    def _adapt_gate(self) -> None:
        """按滑动窗口命中率调整门限偏移（带死区与夹紧）。

        E8：live 反馈窗口样本不足时改用影子样本（覆盖全部域切换、无门控依赖），
        否则「门控关 → 无 feedback → 门限不调」会自锁。
        """
        a = self.cfg.adaptive
        if not a.enabled:
            return
        n = len(self._feedback)
        if n >= a.min_samples:
            hit_rate = sum(1 for x in self._feedback if x) / n
        else:
            sh = self._shadow
            scored = int(sh["scored"])
            if scored < a.min_samples:
                return
            hit_rate = int(sh["hits"]) / scored
        if hit_rate < a.target_hit - a.lo_band:
            self._gate_delta = min(a.max_delta, self._gate_delta + a.step)
        elif hit_rate > a.target_hit + a.hi_band:
            self._gate_delta = max(-a.max_delta, self._gate_delta - a.step)

    def stats(self) -> Dict[str, Any]:
        """运行时统计：命中率、门限偏移、有效门限、影子样本与立信状态。"""
        n = len(self._feedback)
        hit_rate = (sum(1 for x in self._feedback if x) / n) if n else 0.0
        shadow = self.shadow_stats()
        return {
            "samples": n,
            "hit_rate": round(hit_rate, 4),
            "gate_delta": round(self._gate_delta, 4),
            "effective_gate_critical": round(self.effective_gate(PressureState.CRITICAL), 4),
            "pending": bool(self._pending and self._pending.ready),
            "adaptive": bool(self.cfg.adaptive.enabled),
            # ---- E8 ----
            "shadow_samples": shadow["scored"],
            "shadow_hit_rate": shadow["hit_rate"],
            "shadow_coverage": shadow["coverage"],
            "shadow_brier": shadow["brier"],
            "shadow_abstain": shadow["abstain"],
            "shadow_gate": shadow["gate"],
            "shadow_stay_scored": shadow["stay_scored"],
            "shadow_stay_hit_rate": shadow["stay_hit_rate"],
            "self_loop_obs": int(sum(self._self_cnt.values())),
            "transitions": int(sum(len(c) for c in self._ngram.values())),
            "trigram_keys": len(self._trigram),
            "trusted": bool(
                shadow["scored"] >= self.cfg.min_support
                and shadow["hit_rate"] >= 0.5
            ),
        }

    def _tier_for_domain(self, domain: str, last_domain: Optional[str]) -> int:
        """八卦·保活步数 → 三才层级建议。"""
        keep = BAGUA_KEEP_STEPS.get(domain, 1)
        if domain == last_domain or keep >= 3:
            return 0    # 自续/高保活 → VRAM 驻留
        if keep >= 2:
            return 1    # 中保活 → RAM 预取
        return 2        # 低保活 → 不进

    def predict(
        self,
        last_domain: Optional[str] = None,
        pressure_ratio: float = 0.0,
    ) -> TaijiPrediction:
        """预测下一个域（对 _infer 的薄封装，产出结果登记为待核销）。

        last_domain: 当前/最近已观测域（缺省取历史末尾）。
        pressure_ratio: 显存水位（0~1），用于四象门限调制。
        """
        if last_domain is None:
            last_domain = self._history[-1] if self._history else None
        state = PressureState.from_ratio(pressure_ratio)
        pred = self._infer(last_domain, state)
        if pred.handoff and self.cfg.shadow:
            self._shadow["handoff"] += 1
        # 留给 feedback() 核销；同一时刻只保留最近一次待核销预测
        self._pending = pred if pred.ready else None
        return pred

    # ---- E8 推理内核：2-gram + 3-gram 交叉验证 + Wilson 校准 + 歧义抑制 ----

    def _score_candidates(self, last_domain: str) -> Tuple[List[Tuple[str, float, float, float]], float]:
        """给 last_domain 的全部后继候选打分。

        返回 ([(域, 组合评分, 转移频率, 有效计数)], 有效总样本数)，按评分降序。
        """
        counts = self._ngram.get(last_domain) or {}
        if not counts:
            return [], 0.0
        effective = [(dom, self._eff2(last_domain, dom)) for dom in counts]
        total = sum(c for _, c in effective)
        if total <= 0:
            return [], 0.0
        scored: List[Tuple[str, float, float, float]] = []
        for dom, cnt in effective:
            if cnt <= 0:
                continue
            freq = cnt / total
            score = freq + self._recency_bonus(dom)
            scored.append((dom, score, freq, cnt))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored, total

    def _trigram_vote(self, last_domain: str) -> Tuple[Optional[str], float]:
        """3-gram 交叉验证票：返回 (高阶预测域, 高阶置信)，无样本返回 (None, 0)。"""
        if not self.cfg.trigram or len(self._history) < 2:
            return None, 0.0
        if self._history[-1] != last_domain:
            return None, 0.0
        key = (self._history[-2], last_domain)
        counts = self._trigram.get(key) or {}
        if not counts:
            return None, 0.0
        effective = [(dom, self._eff3(key[0], key[1], dom)) for dom in counts]
        total = sum(c for _, c in effective)
        if total <= 0:
            return None, 0.0
        dom, cnt = max(effective, key=lambda x: (x[1], x[0]))
        if cnt <= 0:
            return None, 0.0
        return dom, _wilson_lower(cnt, total)

    def _infer(
        self,
        last_domain: Optional[str],
        state: PressureState,
        gate_override: Optional[float] = None,
        allow_self_loop: bool = True,
    ) -> TaijiPrediction:
        """纯推理：不修改待核销槽，可被影子自学习安全复用。

        ``gate_override`` 仅供影子统计路径使用（E8-2）：影子样本要在稀疏切换下
        产出可核销的预测，否则 coverage 恒为 0、预测能力无法自证。
        ``allow_self_loop=False`` 供"切换处核销"的影子槽位使用：那个槽位按定义
        必然已发生切换，产出自续预测等于必错，故只允许跨域预测。
        """
        if not last_domain:
            return TaijiPrediction(
                domain=None, confidence=0.0, ready=False,
                pressure=state.value, reason="无转移样本，未产出预测",
            )

        # E8-R 自续优先：块状负载下 p(留下) 高时，跨域预取几乎必定落空。
        # 先判自续再算转移，避免用"下一个域"硬猜一个必然错的目标。
        handoff, survival = False, -1.0
        if self.cfg.self_loop_model and allow_self_loop:
            p_stay, stay, out_cnt, cal_sl = self._stay_estimate(last_domain)
            if stay >= self.cfg.self_loop_samples and p_stay >= self.cfg.self_loop_min:
                # E9：段尾让位——自续在段尾再判下去就是"陪跑"，把切换窗口吃干净。
                handoff, survival = self._tail_handoff(last_domain)
                if not handoff:
                    gate_sl = (self.effective_gate(state)
                               if gate_override is None else float(gate_override))
                    return TaijiPrediction(
                        domain=last_domain, confidence=min(1.0, p_stay),
                        ready=bool(cal_sl >= gate_sl), tag=YIN, tier=2,
                        pressure=state.value,
                        calibrated=min(1.0, cal_sl), margin=1.0, ambiguous=False,
                        agreement=0, support=stay + out_cnt,
                        self_loop=True, stay_prob=p_stay, survival=survival,
                        reason="自续 {:.2f}（连续 {} 次 / 转移 {} 次），留在当前域".format(
                            p_stay, stay, out_cnt),
                    )

        scored, total = self._score_candidates(last_domain)
        if not scored:
            return TaijiPrediction(
                domain=None, confidence=0.0, ready=False,
                pressure=state.value, reason="无转移样本，未产出预测",
            )

        best_domain, best_score, best_freq, best_cnt = scored[0]
        second_score = scored[1][1] if len(scored) > 1 else 0.0
        margin = best_score - second_score
        support = int(round(total))

        # 组合置信（旧口径，供对比）+ Wilson 校准置信（E8 主口径）
        raw_conf = min(1.0, best_freq + self._recency_bonus(best_domain))
        if self.cfg.wilson_calibration:
            wilson = _wilson_lower(best_cnt, total)
        else:
            wilson = best_freq
        calibrated = min(1.0, wilson + self._recency_bonus(best_domain))

        # 3-gram 交叉验证：一致加权 / 冲突抑制 / 无样本中性
        tri_dom, tri_conf = self._trigram_vote(last_domain)
        if tri_dom is None:
            agreement = 0
        elif tri_dom == best_domain:
            agreement = 1
            calibrated = min(1.0, calibrated + self.cfg.trigram_bonus * tri_conf)
        else:
            agreement = -1
            if tri_conf >= self.cfg.trigram_conflict:
                # 高阶序列给出了不同的强结论 → 降权，避免低阶"惯性"误导
                calibrated *= self.cfg.conflict_damp

        # 歧义抑制：top1/top2 势均力敌时不产出（预取错误比不预取更贵）
        ambiguous = bool(margin < self.cfg.ambiguity_margin)
        if ambiguous:
            calibrated *= self.cfg.ambiguity_damp

        gate = self.effective_gate(state) if gate_override is None else float(gate_override)
        # E9-B：让位期部分信任——让位已独立证明"这段要结束"，跨域候选只需略高于
        # 噪声即可放行，否则段尾那条最该预取的预测会被原门限拦死（实测 0.47 vs 0.48）。
        strict_gate = gate
        relax = 0.0
        if handoff and allow_self_loop:
            gate, relax = self.handoff_gate(state, gate_override)
            if relax > 0.0:
                self._shadow["handoff_relax"] += 1
        candidates = tuple((d, s) for d, s, _, _ in scored[:3])
        reason_bits = [
            "八卦转移 {:.2f}".format(best_freq),
            "Wilson校准 {:.2f}".format(wilson),
            "边际 {:.2f}".format(margin),
            "3-gram {}".format({1: "一致", 0: "无样本", -1: "冲突"}[agreement]),
            "四象水位 {}".format(state.value),
        ]

        if ambiguous and self.cfg.block_ambiguous:
            return TaijiPrediction(
                domain=None, confidence=raw_conf, ready=False,
                pressure=state.value,
                calibrated=calibrated, margin=margin, ambiguous=True,
                agreement=agreement, support=support, candidates=candidates,
                survival=survival, handoff=handoff, gate=gate, relax=relax,
                reason="候选势均力敌（{}），歧义抑制不产出".format("，".join(reason_bits)),
            )

        if calibrated < gate:
            return TaijiPrediction(
                domain=best_domain, confidence=raw_conf, ready=False,
                pressure=state.value,
                calibrated=calibrated, margin=margin, ambiguous=ambiguous,
                agreement=agreement, support=support, candidates=candidates,
                survival=survival, handoff=handoff, gate=gate, relax=relax,
                reason="校准置信 {:.2f} 低于四象门限 {:.2f}（{}）".format(
                    calibrated, gate, "，".join(reason_bits)
                ),
            )

        # E9-B：让位期放宽直接救了原本会被拦下的那条预测 → 单独记账，
        # 用来看"部分信任"到底换回了多少覆盖，而不是只看总 prepare 次数。
        if handoff and relax > 0.0 and calibrated < strict_gate:
            self._shadow["handoff_relax_pass"] += 1

        tier = self._tier_for_domain(best_domain, last_domain)
        tag = YANG if tier == 0 else YIN
        tail_bits = "，让位放宽 {:.2f}→{:.2f}".format(strict_gate, gate) if relax > 0 else ""
        return TaijiPrediction(
            domain=best_domain,
            confidence=raw_conf,
            ready=True,
            tag=tag,
            tier=tier,
            pressure=state.value,
            calibrated=calibrated,
            margin=margin,
            ambiguous=ambiguous,
            agreement=agreement,
            support=support,
            candidates=candidates,
            survival=survival,
            handoff=handoff, gate=gate, relax=relax,
            reason="{} + 两仪阳加成，三才建议 tier{}{}".format(
                "，".join(reason_bits), tier, tail_bits
            ),
        )

    def reset(self) -> None:
        """清空观测序列、转移统计、影子状态与自适应状态。"""
        self._history.clear()
        self._ngram.clear()
        self._trigram.clear()
        self._stamp2.clear()
        self._stamp3.clear()
        self._ticks = 0
        self._feedback.clear()
        self._gate_delta = 0.0
        self._pending = None
        self._shadow_pending = None
        self._run_len = 0
        self._runs.clear()
        self._run_hist.clear()
        self._self_cnt.clear()
        self._stay_pending = None
        for k in self._shadow:
            self._shadow[k] = 0


# 全局单例
_predictor = TaijiPredictor()


def get_taiji_predictor() -> TaijiPredictor:
    return _predictor
