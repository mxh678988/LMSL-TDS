# -*- coding: utf-8 -*-
"""太极·论衡（Taiji Lunheng, TLH）—— 双引擎仲裁：律令定性，玄机佐证。

为什么要仲裁层
==============
规则能解释「为什么」，LLM 能说出「人话」，但两者的可信度完全不同：
- 规则错了会稳定地错，所以规则必须可审计、可复现、可被反事实推翻；
- LLM 错了会流畅地错，所以 LLM 只能佐证，不能改动作。

论衡就是把这条边界写成代码：
    judge()  → 律令裁决（权威，直接用于调度）
    audit()  → 玄机旁挂（异步，只产出 note）
    collect()→ 分歧留痕 + 达标提案（needs_human=True，永不自动生效）

提案门控
========
同一建议（归一化文本）累计达到 `agree_threshold` 次，才形成一条 `proposal`，
且 `needs_human=True`。论衡**没有任何自动改写 verdict 的代码路径**——这是设计约束，
不是遗漏。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from tds.kv.taiji_reasoner import (
    ReasonVerdict,
    TaijiReasoner,
    Verdict,
    get_taiji_reasoner,
)
from tds.kv.taiji_xuanji import (
    XuanjiLlmReasoner,
    XuanjiNote,
    get_taiji_xuanji,
)


@dataclass
class LunhengConfig:
    """论衡配置。"""

    enabled: bool = True
    audit_every: int = 1          # 每 N 次裁决旁挂一次玄机
    agree_threshold: int = 3      # 同一建议累计多少次才成提案
    max_proposals: int = 8


@dataclass
class LunhengStats:
    """论衡统计（供 /status 与 CLI 展示）。"""

    judged: int = 0
    audited: int = 0
    audit_skipped: int = 0        # E5-4 门控前置被跳过的次数（无计划/无结论）
    notes_ok: int = 0
    notes_failed: int = 0
    concur: int = 0               # 合
    dissent: int = 0              # 驳
    proposals: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "judged": self.judged,
            "audited": self.audited,
            "audit_skipped": self.audit_skipped,
            "notes_ok": self.notes_ok,
            "notes_failed": self.notes_failed,
            "concur": self.concur,
            "dissent": self.dissent,
            "proposals": self.proposals,
            "concur_ratio": (round(self.concur / self.notes_ok, 4)
                             if self.notes_ok else None),
        }


class LunhengArbiter:
    """仲裁器：律令 + 玄机。"""

    def __init__(
        self,
        lvling: Optional[TaijiReasoner] = None,
        xuanji: Optional[XuanjiLlmReasoner] = None,
        config: Optional[LunhengConfig] = None,
        env_flag: str = "TDS_TAIJI_LUNHENG",
    ):
        self.lvling = lvling or get_taiji_reasoner()
        self.xuanji = xuanji or get_taiji_xuanji()
        self.cfg = config or LunhengConfig()
        self._env_flag = env_flag
        self.stats_obj = LunhengStats()
        self._seen = 0
        self._proposals: List[Dict[str, Any]] = []
        self._tally: Dict[str, Dict[str, Any]] = {}
        self._dissent_tail: List[Dict[str, Any]] = []

    # ---- 开关 ----

    def enabled(self) -> bool:
        if not self.cfg.enabled:
            return False
        raw = os.environ.get(self._env_flag)
        if raw is None or raw == "":
            return True
        return raw.strip().lower() not in ("0", "false", "off", "no")

    # ---- 裁决（律令为准） ----

    def judge(
        self,
        plan: Any = None,
        *,
        hit_rate: Optional[float] = None,
        samples: int = 0,
        protected: Optional[List[str]] = None,
        audit: bool = True,
    ) -> Optional[ReasonVerdict]:
        """律令裁决；论衡关闭时返回 None（调用方按不干预处理）。"""
        if not self.enabled():
            return None
        verdict = self.lvling.reason(
            plan, hit_rate=hit_rate, samples=samples, protected=protected)
        self.stats_obj.judged += 1
        if audit:
            self.audit(plan, verdict, hit_rate=hit_rate, samples=samples)
        return verdict

    # ---- 旁挂 ----

    def audit(
        self,
        plan: Any = None,
        verdict: Optional[ReasonVerdict] = None,
        *,
        hit_rate: Optional[float] = None,
        samples: int = 0,
    ) -> bool:
        """把一次裁决交给玄机说人话（异步，失败无感）。"""
        if not self.enabled() or not self.xuanji.enabled():
            return False
        # E5-4 门控前置：无计划 / 无结论 / 无信号时不消耗玄机配额。
        # 旧实现先计 _seen 再判门控，导致「空计划」也占旁挂名额，
        # audit_every>1 时会把真正有结论的裁决挤掉（抽样失真）。
        if not self._should_audit(plan, verdict):
            self.stats_obj.audit_skipped += 1
            return False
        self._seen += 1
        every = max(1, int(self.cfg.audit_every))
        if every > 1 and self._seen % every:
            return False
        facts = XuanjiLlmReasoner.facts_from_plan(
            plan, verdict=verdict, hit_rate=hit_rate, samples=samples)
        ok = self.xuanji.submit(facts)
        if ok:
            self.stats_obj.audited += 1
        return ok

    @staticmethod
    def _should_audit(plan: Any, verdict: Optional[ReasonVerdict]) -> bool:
        """旁挂门控（E5-4）：必须存在计划且「有结论或预测就绪」才送玄机。"""
        if plan is None:
            return False
        if verdict is not None:
            return True
        try:
            return bool(getattr(plan, "ready", False)) and bool(getattr(plan, "domain", None))
        except Exception:  # noqa: BLE001 - 门控异常按不送审处理
            return False

    # ---- 分歧与提案 ----

    def _tally_key(self, note: XuanjiNote) -> str:
        text = (note.text or "").strip()
        for prefix in ("合：", "合:", "驳：", "驳:"):
            if text.startswith(prefix):
                text = text[len(prefix):]
                break
        return (note.target or "-") + "|" + text[:24]

    def collect(self) -> List[XuanjiNote]:
        """取回已完成诊断，更新分歧与提案（不自动改 verdict）。"""
        notes = self.xuanji.collect()
        for note in notes:
            if note.ok:
                self.stats_obj.notes_ok += 1
            else:
                self.stats_obj.notes_failed += 1
            if note.stance == "合":
                self.stats_obj.concur += 1
                continue
            if note.stance != "驳":
                continue
            self.stats_obj.dissent += 1
            item = {
                "target": note.target,
                "verdict": note.decision,
                "note": note.text,
                "model": note.model,
            }
            self._dissent_tail.append(item)
            if len(self._dissent_tail) > 16:
                del self._dissent_tail[: len(self._dissent_tail) - 16]
            key = self._tally_key(note)
            slot = self._tally.setdefault(
                key, {"suggest": note.text, "target": note.target,
                      "agree": 0, "verdicts": set()})
            slot["agree"] += 1
            slot["verdicts"].add(note.decision)
            if slot["agree"] >= max(1, int(self.cfg.agree_threshold)):
                self._promote(key, slot)
        return notes

    def _promote(self, key: str, slot: Dict[str, Any]) -> None:
        for p in self._proposals:
            if p.get("key") == key:
                p["agree"] = slot["agree"]
                return
        if len(self._proposals) >= max(1, int(self.cfg.max_proposals)):
            return
        self._proposals.append({
            "key": key,
            "target": slot.get("target"),
            "suggest": slot.get("suggest", ""),
            "agree": slot["agree"],
            "verdicts": sorted(v for v in slot.get("verdicts", set()) if v),
            "needs_human": True,
        })
        self.stats_obj.proposals = len(self._proposals)

    def proposals(self) -> List[Dict[str, Any]]:
        return [dict(p, verdicts=list(p.get("verdicts") or []))
                for p in self._proposals]

    def dissent(self) -> List[Dict[str, Any]]:
        return list(self._dissent_tail)

    def clear(self) -> None:
        with_drain = self.xuanji.collect()
        del with_drain
        self._seen = 0
        self._proposals = []
        self._tally = {}
        self._dissent_tail = []
        self.stats_obj = LunhengStats()

    # ---- 观测 ----

    def stats(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "enabled": self.enabled(),
            "lvling": self.lvling.stats(),
            "xuanji": self.xuanji.stats(),
            "lunheng": self.stats_obj.as_dict(),
            "audit_every": int(self.cfg.audit_every),
            "agree_threshold": int(self.cfg.agree_threshold),
        }
        if self._proposals:
            out["proposals"] = self.proposals()
        if self._dissent_tail:
            out["dissent_tail"] = list(self._dissent_tail[-3:])
        return out

    def reset(self) -> None:
        self.stats_obj = LunhengStats()
        self._seen = 0
        self._proposals = []
        self._tally = {}
        self._dissent_tail = []


_lunheng: Optional[LunhengArbiter] = None


def get_taiji_lunheng() -> LunhengArbiter:
    """全局单例。"""
    global _lunheng
    if _lunheng is None:
        _lunheng = LunhengArbiter()
    return _lunheng


def reset_taiji_lunheng() -> None:
    """重置单例（测试用）。"""
    global _lunheng
    _lunheng = None


__all__ = [
    "LunhengArbiter",
    "LunhengConfig",
    "LunhengStats",
    "Verdict",
    "get_taiji_lunheng",
    "reset_taiji_lunheng",
]


# ---------------------------------------------------------------- 状态复位契约
# §2.5：太极轮衡单例是进程级全局态，跨用例残留会让裁决统计互相污染。
RESETTABLE_STATE = ("_lunheng",)


def reset_module_state() -> Dict[str, Any]:
    """契约别名：复位太极轮衡全局单例（实现见 reset_taiji_lunheng）。"""
    reset_taiji_lunheng()
    return {"ok": True, "layer": "tds/kv/taiji_lunheng.py",
            "reset": len(RESETTABLE_STATE), "keys": list(RESETTABLE_STATE)}
