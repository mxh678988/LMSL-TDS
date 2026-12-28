# -*- coding: utf-8 -*-
"""E3 · 域转移马尔可夫预测器 + 置信度门控（工程化）。

来源：Phase2 M3 原型（tds_m3_predictor.py），工程化要点：

1. **在线转移计数**：显式 observe(prev, curr) 增量更新转移矩阵（含自转移
   权重），修复原型"切换才统计"导致的自转移键缺失问题；
2. **预热窗口**：转移样本数 < warmup 时不产出预测（原型 warmup=20）；
3. **置信度门控**：confidence = 最高转移计数 / 该域总计数，低于 gate 时
   不产出保活豁免信号，避免低置信预测误保活；
4. **在线准确率统计**：预测与实际下一域比对，accuracy 可观测，供 E4 集成
   审计；
5. **L2 预留**：update_weights() 桩 = 方向2 在线学习预测器的挂接点
   （M3 马尔可夫基础上加在线权重更新）。

零第三方依赖（仅标准库）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class Prediction:
    """一次域预测结果。"""

    domain: str
    confidence: float
    samples: int
    ready: bool = True

    def to_dict(self) -> Dict[str, object]:
        return {
            "domain": self.domain,
            "confidence": round(self.confidence, 4),
            "samples": self.samples,
            "ready": self.ready,
        }


@dataclass
class PredictorConfig:
    """预测器配置。"""

    #: 启用预测前最少转移样本数（预热）
    warmup: int = 20
    #: 置信度门限：低于该值不产出保活豁免
    confidence_gate: float = 0.45
    #: 转移平滑系数（0 = 不平滑；给未出现转移的目标域一个极小权重，
    #: 避免 max() 在零计数时无意义）
    smoothing: float = 0.01


class DomainPredictor:
    """域转移马尔可夫预测器（在线统计，L1 冷启动可持久化）。"""

    def __init__(self, config: Optional[PredictorConfig] = None):
        self.cfg = config or PredictorConfig()
        self.counts: Dict[str, Dict[str, float]] = {}
        self.total_transitions = 0
        self.total = 0      # 预测次数
        self.hit = 0        # 预测命中次数
        self.last_prediction: Optional[Prediction] = None

    # ---------- 学习 ----------

    def observe(self, prev_dom: str, next_dom: str) -> None:
        """记录一次域转移（含自转移）。"""
        row = self.counts.setdefault(prev_dom, {})
        row[next_dom] = row.get(next_dom, 0.0) + 1.0
        self.total_transitions += 1

    def observe_domains(self, domains) -> None:
        """批量记录访问序列的相邻转移；自带去重与保护。"""
        prev = None
        for d in domains:
            if prev is not None:
                self.observe(prev, d)
            prev = d

    # ---------- 预测 ----------

    def predict(self, current_dom: str) -> Optional[Prediction]:
        """预测下一域。

        未预热返回 None（ready=False 的 Prediction 不产出信号）；
        返回 Prediction(domain, confidence, samples)。
        """
        row = self.counts.get(current_dom)
        if row is None or self.total_transitions < self.cfg.warmup:
            self.last_prediction = None
            return None
        best_dom = max(row, key=row.get)
        total = sum(row.values()) + self.cfg.smoothing * len(row)
        confidence = row[best_dom] / total
        pred = Prediction(
            domain=best_dom,
            confidence=round(confidence, 4),
            samples=self.total_transitions,
            ready=True,
        )
        self.last_prediction = pred
        return pred

    def confident_domain(self) -> Optional[str]:
        """返回通过置信度门控的预测域；未通过或未预热返回 None。"""
        pred = self.predict_from_last()
        if pred is None:
            return None
        if pred.confidence < self.cfg.confidence_gate:
            return None
        return pred.domain

    def predict_from_last(self) -> Optional[Prediction]:
        """返回最近一次预测（不重算）；无预测返回 None。"""
        return self.last_prediction

    def score(self, actual_next_dom: str) -> float:
        """用实际下一域结算最近一次预测，返回累计准确率。"""
        if self.last_prediction is not None:
            self.total += 1
            if self.last_prediction.domain == actual_next_dom:
                self.hit += 1
        return self.accuracy()

    def accuracy(self) -> float:
        return self.hit / self.total if self.total else 0.0

    # ---------- L2 预留 ----------

    def update_weights(self, **kwargs) -> None:
        """L2 在线学习预留：在此挂接权重在线更新（当前为恒等）。"""
        return None

    # ---------- 状态 ----------

    def to_dict(self) -> Dict[str, object]:
        return {
            "counts": {f: dict(row) for f, row in self.counts.items()},
            "total_transitions": self.total_transitions,
            "pred_total": self.total,
            "pred_hit": self.hit,
            "accuracy": round(self.accuracy(), 4),
            "last_prediction": self.last_prediction.to_dict()
            if self.last_prediction else None,
        }

    def reset(self) -> None:
        self.counts.clear()
        self.total_transitions = 0
        self.total = 0
        self.hit = 0
        self.last_prediction = None
