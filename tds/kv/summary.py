# -*- coding: utf-8 -*-
"""E1 · 训练无关摘要提取器 + L0 摘要索引（工程化）。

来源：Phase2 M1 原型（tds_span_proto.py）的 ``SummaryExtractor`` 与
``SimRouter``，工程化后拆分两层：

1. ``SummaryExtractor`` —— 均值池化 + 随机投影降维。无可训练参数，
   投影矩阵由种子固定生成并可持久化（训练无关 + 可复现）；
2. ``SummaryIndex`` —— L0 摘要层路由表：span_key → summary 向量，
   查询命中即免展开 L1，未命中计为冷启动 miss（按域统计）。

实现约束：零第三方依赖（仅标准库），向量操作为纯 Python 数值计算，
E4 接入真实 KV 时由适配层把 torch 张量转为数值序列传入。

摘要相似度用余弦距离，作为后续 L0↔L1 路由信号与预测器置信度门控的输入。
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .span import Span


class SummaryExtractor:
    """均值池化 + 随机投影摘要提取器（训练无关）。

    ``summarize`` 接受任意长度 KV 向量块（List[List[float]]），
    先对每个维度做均值池化（变长输入天然支持），再乘以固定的
    d_in × d_out 投影矩阵降维。
    """

    def __init__(self, d_in: int = 64, d_out: int = 16, seed: int = 42):
        if d_in <= 0 or d_out <= 0:
            raise ValueError("d_in/d_out 必须为正整数")
        self.d_in = d_in
        self.d_out = d_out
        self.seed = seed
        self._proj = self._make_proj(d_in, d_out, seed)

    # ---------- 投影矩阵 ----------

    @staticmethod
    def _make_proj(d_in: int, d_out: int, seed: int) -> List[List[float]]:
        """生成 N(0, 1/sqrt(d_in)) 投影矩阵（固定种子可复现）。"""
        rng = random.Random(seed)
        scale = 1.0 / math.sqrt(max(d_in, 1))
        return [[rng.gauss(0.0, scale) for _ in range(d_out)] for _ in range(d_in)]

    # ---------- 摘要 ----------

    def summarize(self, kv_block: Sequence[Sequence[float]]) -> List[float]:
        """对 KV 块做均值池化 + 随机投影，返回 d_out 维摘要向量。"""
        if not kv_block:
            raise ValueError("kv_block 为空")
        d = len(kv_block[0])
        if d != self.d_in:
            raise ValueError(f"输入维度 {d} != 配置维度 {self.d_in}")
        n = len(kv_block)
        # 均值池化
        pooled = [sum(row[i] for row in kv_block) / n for i in range(d)]
        # 随机投影（d_in → d_out）
        return [
            sum(pooled[i] * self._proj[i][j] for i in range(d))
            for j in range(self.d_out)
        ]

    # ---------- 持久化 ----------

    def to_dict(self) -> Dict[str, object]:
        return {
            "d_in": self.d_in,
            "d_out": self.d_out,
            "seed": self.seed,
            "proj": self._proj,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "SummaryExtractor":
        obj = cls(d_in=int(data["d_in"]), d_out=int(data["d_out"]), seed=int(data["seed"]))
        obj._proj = [[float(v) for v in row] for row in data["proj"]]
        return obj

    def save(self, path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "SummaryExtractor":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    """余弦相似度（摘要路由信号）。"""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class SummaryIndex:
    """L0 摘要层路由表。

    ``lookup`` 命中返回摘要（免 L1 展开），未命中计为冷启动 miss
    （按域统计，对应 M1 结论：跨域冷启动是 miss 主因）。
    """

    def __init__(self, extractor: Optional[SummaryExtractor] = None):
        self.extractor = extractor
        self._index: Dict[Tuple[int, str], List[float]] = {}
        self.stats = {"hit": 0, "miss": 0, "miss_by_domain": {}}

    @property
    def size(self) -> int:
        return len(self._index)

    def lookup(self, span: Span) -> Optional[List[float]]:
        """查询 span 摘要；命中计 hit，未命中计 miss 并返回 None。"""
        key = (span.start, span.domain)
        if key in self._index:
            self.stats["hit"] += 1
            return self._index[key]
        self.stats["miss"] += 1
        self.stats["miss_by_domain"][span.domain] = \
            self.stats["miss_by_domain"].get(span.domain, 0) + 1
        return None

    def store(self, span: Span, summary: Sequence[float]) -> None:
        """写入 span 摘要（幂等：同 key 覆盖）。"""
        self._index[(span.start, span.domain)] = list(summary)

    def ensure(self, span: Span, kv_block: Sequence[Sequence[float]]) -> List[float]:
        """查询并落摘要：命中直接返回，未命中用 kv_block 生成摘要入表。"""
        hit = self.lookup(span)
        if hit is not None:
            return hit
        if self.extractor is None:
            raise RuntimeError("SummaryIndex 未配置 extractor，无法生成摘要")
        summary = self.extractor.summarize(kv_block)
        self.store(span, summary)
        return summary

    def hit_rate(self) -> float:
        total = self.stats["hit"] + self.stats["miss"]
        return (self.stats["hit"] / total) if total else 0.0

    def reset_stats(self) -> None:
        self.stats = {"hit": 0, "miss": 0, "miss_by_domain": {}}

    def clear(self) -> None:
        self._index.clear()
        self.reset_stats()
