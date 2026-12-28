# -*- coding: utf-8 -*-
"""E2 · 冷热索引 + 决策轨迹（工程化）。

来源：Phase2 M2 原型（tds_m2_hot_index.py），工程化要点：

1. 淘汰判据 = **八卦域序 + 域内 LRU**（对齐 M2 调参结论：多维热度加权在
   随机切换下反劣于 LRU，须以 keep_steps 保活窗口 + 八卦域序淘汰为骨架）；
2. 查询与热度更新 O(1)（dict），淘汰按域序优先 + 每域最小堆取最旧
   （heapq，O(log n)，n 为单域驻留数）；
3. 阴阳标记（yang/yin/gu）语义对齐 tds/core/scheduler.yin_yang_tag：
   基于 last_used 距离与八卦保活窗口；
4. 决策轨迹复用 tds/core/trace.DecisionTrace 环形缓冲，淘汰/保活事件
   全量可审计，E4 与调度层轨迹统一消费。

零第三方依赖（仅标准库 + core.trace）。
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..core.trace import DecisionTrace
from .predictor import DomainPredictor
from .span import Span

SpanKey = Tuple[int, str]  # (start, domain)


@dataclass
class HotIndexConfig:
    """冷热索引配置。"""

    #: L0 可驻留 span 上限（预算受限）
    capacity: int = 60
    #: 八卦域前瞻保活窗口（token 步数）
    keep_steps: Dict[str, int] = field(default_factory=dict)
    #: 优先淘汰域序（靠前的域先淘汰）；空则按 keep_steps 升序推导
    evict_domain_order: List[str] = field(default_factory=list)
    #: 决策轨迹环形缓冲容量
    trace_maxlen: int = 200


@dataclass
class HotEntry:
    """单个 span 的冷热元数据。"""

    key: SpanKey
    domain: str
    access_count: int = 0
    last_used_step: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "key": list(self.key),
            "domain": self.domain,
            "access_count": self.access_count,
            "last_used_step": self.last_used_step,
        }


class HotIndex:
    """冷热索引：八卦域序淘汰 + 域内 LRU + 决策轨迹。"""

    def __init__(self, config: Optional[HotIndexConfig] = None):
        self.cfg = config or HotIndexConfig()
        self._resolve_evict_order()
        self._entries: Dict[SpanKey, HotEntry] = {}
        self._heaps: Dict[str, List[Tuple[int, SpanKey]]] = {
            d: [] for d in self._domains()
        }
        self.step = 0
        self.stats = {"hit": 0, "miss": 0, "evict": 0}
        self.trace = DecisionTrace(maxlen=self.cfg.trace_maxlen)
        self.predictor: Optional[DomainPredictor] = None
        self._last_domain: Optional[str] = None

    # ---------- 预测器挂接 ----------

    def set_predictor(self, predictor: Optional[DomainPredictor]) -> None:
        """挂接 E3 域预测器；淘汰时高置信预测域获得保活豁免。"""
        self.predictor = predictor

    # ---------- 配置解析 ----------

    def _domains(self) -> List[str]:
        return list(self.cfg.keep_steps)

    def _resolve_evict_order(self) -> None:
        if self.cfg.evict_domain_order:
            self._evict_order = [d for d in self.cfg.evict_domain_order
                                 if d in self.cfg.keep_steps]
        else:
            # 保活窗口小的域先淘汰（文章 64 < 图像 128 < 代码 256 < 对话 512）
            self._evict_order = sorted(self.cfg.keep_steps,
                                       key=lambda d: self.cfg.keep_steps[d])
        # 未显式列出的域追加到末尾
        self._evict_order += [d for d in self.cfg.keep_steps
                              if d not in self._evict_order]

    # ---------- 查询与更新 ----------

    def access(self, span: Span) -> str:
        """访问一个 span。命中返回 'hit'，未命中（拉入 L0）返回 'miss'。

        挂接预测器时自动喂养域转移观察序列（含自转移），
        供 evict 阶段按当前访问域做下一域预测（E3 闭环）。
        """
        key = (span.start, span.domain)
        self.step += 1
        if self.predictor is not None:
            # 仅喂跨域切换（对齐 M3：块内自转移是必然噪声，不参与学习）
            if self._last_domain is not None and self._last_domain != span.domain:
                self.predictor.observe(self._last_domain, span.domain)
            self._last_domain = span.domain
        if key in self._entries:
            e = self._entries[key]
            e.access_count += 1
            e.last_used_step = self.step
            self.stats["hit"] += 1
            self._record("hit", span, note=f"count={e.access_count}")
            return "hit"
        self.stats["miss"] += 1
        if len(self._entries) >= self.cfg.capacity:
            self.evict(span=span)
        e = HotEntry(key=key, domain=span.domain,
                     access_count=1, last_used_step=self.step)
        self._entries[key] = e
        heapq.heappush(self._heaps[span.domain], (self.step, key))
        self._record("load", span, note="cold start into L0")
        return "miss"

    # ---------- 淘汰 ----------

    def evict(self, span: Optional[Span] = None) -> Optional[SpanKey]:
        """按域序优先 + 域内 LRU 淘汰一个 span，返回被淘汰 key。

        ``span`` 为触发淘汰的当前访问（用于轨迹归因与预测上下文）。
        挂接预测器时按触发域预测下一域，高置信（≥ gate）则豁免该域
        （E3 预测 + 保活组合）；span 为空时回退最近一次预测的门控结果。
        """
        exclude = None
        if self.predictor is not None:
            if span is not None:
                pred = self.predictor.predict(span.domain)
                if pred is not None and pred.confidence >= self.predictor.cfg.confidence_gate:
                    exclude = pred.domain
            else:
                exclude = self.predictor.confident_domain()
        victim = self._pick_victim(exclude_domain=exclude)
        if victim is None:
            return None
        self._entries.pop(victim, None)
        self.stats["evict"] += 1
        cause = span.domain if span is not None else "pressure"
        note = f"cause={cause} order={self._evict_order.index(victim[1])}"
        if exclude is not None:
            note += f" pred_exempt={exclude}"
        self._record("evict", span, key=victim, note=note)
        return victim

    def _pick_victim(self, exclude_domain: Optional[str] = None) -> Optional[SpanKey]:
        """按域序取第一个非空域的域内最旧 span（堆顶，惰性清理）。

        ``exclude_domain`` 不为 None 时该域 span 不参与本轮淘汰；
        若全部驻留都在豁免域（单域预测），退化为域内最旧保底淘汰。
        """
        others = [d for d in self._evict_order if d != exclude_domain]
        domains = others if others else self._evict_order
        for d in domains:
            heap = self._heaps.get(d)
            if not heap:
                continue
            while heap:
                last_used, key = heap[0]
                entry = self._entries.get(key)
                if entry is not None and entry.last_used_step == last_used:
                    heapq.heappop(heap)
                    return key
                # 惰性清理：entry 已不在索引（旧堆元素）
                heapq.heappop(heap)
        return None

    # ---------- 阴阳冷热标记 ----------

    def yin_yang_tag(self, span: Span) -> str:
        """阳：近期将使用；阴：低频/历史；孤：久未使用（gu）。

        语义对齐 tds/core/scheduler.yin_yang_tag：基于 last_used 距离
        与八卦保活窗口（阳 ≤ keep_steps；阴 ≤ keep_steps*2；其余孤）。
        """
        key = (span.start, span.domain)
        e = self._entries.get(key)
        if e is None:
            return "gu"
        dist = self.step - e.last_used_step
        k = self.cfg.keep_steps.get(span.domain, 0)
        if k <= 0:
            return "gu"
        if dist <= k:
            return "yang"
        if dist <= k * 2:
            return "yin"
        return "gu"

    # ---------- 热度信号（决策可观测 / E3 预测器输入） ----------

    def heat(self, span: Span) -> float:
        """热度信号 = 域保活权重 + 访问频率 + 最近使用衰减。"""
        key = (span.start, span.domain)
        e = self._entries.get(key)
        if e is None:
            return 0.0
        k = self.cfg.keep_steps.get(span.domain, 0)
        w_keep = min(1.0, k / 512.0)
        w_freq = e.access_count * 0.8
        dist = max(1, self.step - e.last_used_step)
        w_recency = 1.0 / dist
        return w_keep * 5 + w_freq + w_recency

    # ---------- 轨迹 ----------

    def _record(self, action: str, span: Optional[Span],
                key: Optional[SpanKey] = None, note: str = "") -> None:
        if span is None:
            primary = key[1] if key else "unknown"
            plan = f"key={key}"
        else:
            primary = span.domain
            plan = f"span=({span.start},{span.end})"
        self.trace.record(
            step=self.step,
            primary=primary,
            pressure="l0",
            action=action,
            plan=plan,
            applied=True,
            note=note,
        )

    # ---------- 统计 ----------

    def hit_rate(self) -> float:
        total = self.stats["hit"] + self.stats["miss"]
        return (self.stats["hit"] / total) if total else 0.0

    def entries(self, limit: Optional[int] = None) -> List[HotEntry]:
        rows = list(self._entries.values())
        if limit is not None and limit >= 0:
            rows = rows[-limit:]
        return rows

    def reset(self) -> None:
        self._entries.clear()
        for heap in self._heaps.values():
            heap.clear()
        self.step = 0
        self.stats = {"hit": 0, "miss": 0, "evict": 0}
        self.trace = DecisionTrace(maxlen=self.cfg.trace_maxlen)
        self._last_domain = None


class LRUIndex:
    """对照：经典 LRU（最久未使用淘汰），用于 E2 对照测试。"""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._entries: Dict[SpanKey, int] = {}
        self.step = 0
        self.stats = {"hit": 0, "miss": 0, "evict": 0}

    def access(self, span: Span) -> str:
        key = (span.start, span.domain)
        self.step += 1
        if key in self._entries:
            self._entries[key] = self.step
            self.stats["hit"] += 1
            return "hit"
        self.stats["miss"] += 1
        if len(self._entries) >= self.capacity:
            victim = min(self._entries, key=lambda k: self._entries[k])
            self._entries.pop(victim)
            self.stats["evict"] += 1
        self._entries[key] = self.step
        return "miss"

    def hit_rate(self) -> float:
        total = self.stats["hit"] + self.stats["miss"]
        return (self.stats["hit"] / total) if total else 0.0
