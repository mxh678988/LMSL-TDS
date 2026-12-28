# -*- coding: utf-8 -*-
"""E1 · span 切分器（工程化）：把域标记序列切分为 KV span。

来源：Phase2 M1 原型（tds_span_proto.py）的 ``split_spans``，
工程化后支持批量切分与在线增量两种用法：

- 批量：``SpanSplitter.split(domains)`` —— 对已完成的域序列一次性切分，
  用于 TDS_BRIDGE 图预扫描后处理；
- 增量：``SpanSplitter.feed(domain)`` —— 边扫边切，随
  add_on_prompt_handler 序列实时构建 span，用于 keep_loaded 注入前
  推断使用距离。

切分规则（与 M1 保持一致）：
1. 域边界处自然断裂（当前 span 收尾）；
2. 同一域内达到目标长度时强制收尾（长内容域拆成多个 span，控制索引粒度）；
3. 硬上限 max_len 防止异常超长 span。

零第三方依赖（仅标准库），与 tds/core 的依赖约束一致。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence


@dataclass
class SpanConfig:
    """span 切分配置。"""

    #: 各域目标 span 长度（token 数），达到即收尾
    domain_target_len: Dict[str, int] = field(default_factory=dict)
    #: 全局硬上限：任一 span 不得超过该长度
    max_len: int = 8192
    #: 最小 span 长度：低于该长度不单独成 span（合并到前一 span；首 span 除外）
    min_len: int = 1


@dataclass
class Span:
    """单个 KV span：左闭右开 [start, end)，域标记 + 长度。"""

    start: int
    end: int
    domain: str

    @property
    def length(self) -> int:
        return self.end - self.start


class SpanSplitter:
    """按域边界与目标长度切分 span（训练无关、无状态批量 / 有状态增量）。"""

    def __init__(self, config: Optional[SpanConfig] = None):
        self.config = config or SpanConfig()

    # ---------- 批量切分 ----------

    def split(self, domains: Sequence[str], start: int = 0) -> List[Span]:
        """对完整域序列切分。

        ``start`` 为绝对起点偏移（用于把切分结果对齐到全局 token 位置）。
        """
        if not domains:
            return []
        spans: List[Span] = []
        cur_start = start
        cur_domain = domains[0]
        for i in range(1, len(domains)):
            d = domains[i]
            seg_len = i - cur_start
            if d != cur_domain or seg_len >= self._target_len(cur_domain):
                if self._should_emit(cur_domain, seg_len, bool(spans)):
                    spans.append(Span(start=cur_start, end=i, domain=cur_domain))
                cur_start = i
                cur_domain = d
        seg_len = len(domains) - cur_start
        if self._should_emit(cur_domain, seg_len, bool(spans)):
            spans.append(Span(start=cur_start, end=start + len(domains), domain=cur_domain))
        return spans

    # ---------- 在线增量 ----------

    def feed(self, domain: str) -> Optional[Span]:
        """逐个喂入域标记，返回"已收尾"的 span（无收尾时返回 None）。

        用法：``for d in domain_seq: sp = splitter.feed(d)``，
        最终调用 ``flush()`` 取出末段。
        """
        if self._pending_domain is None:
            self._pending_domain = domain
            self._pending_start = self._offset
            self._pending_len = 1
            self._offset += 1
            return None
        closed = None
        if domain != self._pending_domain or self._pending_len >= self._target_len(self._pending_domain):
            closed = self._emit_pending()
            self._pending_domain = domain
            self._pending_start = self._offset
            self._pending_len = 1
        else:
            self._pending_len += 1
        self._offset += 1
        return closed

    def flush(self) -> Optional[Span]:
        """取出最后一个未收尾的 span（无挂起时返回 None）。"""
        if self._pending_domain is None:
            return None
        return self._emit_pending()

    def reset(self) -> None:
        """清空在线状态（偏移、挂起 span、统计）。"""
        self._offset = 0
        self._pending_domain = None
        self._pending_start = 0
        self._pending_len = 0

    # ---------- 内部 ----------

    _offset: int = 0
    _pending_domain: Optional[str] = None
    _pending_start: int = 0
    _pending_len: int = 0

    def _target_len(self, domain: str) -> int:
        return min(self.config.domain_target_len.get(domain, 0) or self.config.max_len,
                   self.config.max_len)

    def _should_emit(self, domain: str, seg_len: int, has_prev: bool) -> bool:
        if seg_len < self.config.min_len and has_prev:
            return False
        return True

    def _emit_pending(self) -> Span:
        sp = Span(start=self._pending_start,
                  end=self._pending_start + self._pending_len,
                  domain=self._pending_domain)
        self._pending_domain = None
        self._pending_start = 0
        self._pending_len = 0
        return sp


def span_stats(spans: Sequence[Span]) -> Dict[str, object]:
    """span 集合统计：数量 / 平均长度 / 各域数量 / 长度分布。"""
    lengths = [s.length for s in spans]
    by_domain: Dict[str, int] = {}
    for s in spans:
        by_domain[s.domain] = by_domain.get(s.domain, 0) + 1
    return {
        "n_spans": len(spans),
        "avg_len": (sum(lengths) / len(lengths)) if lengths else 0.0,
        "min_len": min(lengths) if lengths else 0,
        "max_len": max(lengths) if lengths else 0,
        "by_domain": by_domain,
    }
