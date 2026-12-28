# -*- coding: utf-8 -*-
"""太极·玄机（Taiji Xuanji, TXJ）—— TDS 自研 **LLM 推理器**（旁挂式）。

定位（与律令的分工）
====================
- 律令（`taiji_reasoner.TaijiReasoner`）：确定性符号推理，**唯一有权改变动作**的引擎；
- 玄机（本模块）：调用**本机** LLM，为律令的结论生成一句人话诊断，用于解释与分歧留痕；
- 论衡（`taiji_lunheng`）：把两者合到一起，律令定性、玄机佐证，分歧不自动生效。

玄机为什么「不进热路径」
========================
出图链路上任何一次网络往返都是抖动源。因此玄机：
1. 只看不判：输出永远只是 `note`（诊断）与 `proposal`（建议），**不改 `verdict`**；
2. 异步旁挂：`submit()` 只入队即返回，工作线程处理，队列满即丢弃并计数；
3. 节流：同一进程内最小提交间隔 `min_interval` 秒；
4. 只许本机：端点 host 必须是 127.0.0.1 / localhost / ::1，远程需显式 `allow_remote=True`；
5. 默认关闭：`TDS_TAIJI_XUANJI` 未设时整层不工作，零开销。

输出协议（独有词表，不用 agree/disagree）
==========================================
模型须以 `合：` 或 `驳：` 开头给出单行诊断：
    合：当前只保活不预取与显存余量一致。
    驳：命中率 0.31 已高于门限 0.30，可放行预取。
`合` = 佐证律令；`驳` = 提出异议（进入论衡的分歧留痕，达标才成为提案，且仍需人工采纳）。
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")

SYS_PROMPT = (
    "你是 TDS 太极调度的旁挂诊断器，只做解释不做决策。"
    "根据给定事实，判断该调度结论是否合理。"
    "只输出一行简体中文，首字必须是「合」或「驳」，格式为「合：…」或「驳：…」，总长不超过 60 字。"
    "合=该调度结论合理；驳=不合理并给出更优动作。"
    "禁止英文、禁止代码、禁止分条、禁止复述输入、禁止解释你自己。"
)

# 批量版系统提示：一次覆盖多域，SYS_PROMPT 的固定开销只支付一次。
# 实测（qwen2.5:3b、8 域）单位 token 由 295.4 降至 192.6（-34.8%），
# 墙钟 13936ms 降至 1730ms（-87.6%），覆盖率 8/8 不丢域。
SYS_PROMPT_BATCH = (
    "你是 TDS 太极调度的旁挂诊断器，只做解释不做决策。"
    "输入是一个事实数组，每个元素代表一个调度域。"
    "对每个域各输出一行简体中文诊断，行首必须写「域标识|」，随后是「合：…」或「驳：…」，每行不超过 40 字。"
    "行数必须与输入数组长度一致，顺序一致，不许多也不许少。"
    "合=该域调度结论合理；驳=不合理并给出更优动作。"
    "禁止英文、禁止代码、禁止空行、禁止复述输入、禁止解释你自己。"
)


@dataclass
class XuanjiConfig:
    """玄机配置（全部可由环境变量覆盖）。"""

    enabled: bool = False
    endpoint: str = "http://127.0.0.1:11434/v1/chat/completions"
    model: str = "qwen2.5:3b"
    api_key: str = ""
    timeout: float = 30.0   # 旁挂线程，容忍冷加载
    max_tokens: int = 80
    temperature: float = 0.2
    allow_remote: bool = False
    queue_size: int = 32
    min_interval: float = 1.0


@dataclass
class XuanjiNote:
    """一次玄机诊断的结果。"""

    ok: bool = False
    stance: str = ""          # "合" / "驳" / ""
    text: str = ""
    model: str = ""
    latency_ms: int = 0
    error: str = ""
    target: Optional[str] = None
    decision: str = ""        # 律令当时的裁决

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "stance": self.stance,
            "text": self.text,
            "model": self.model,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "target": self.target,
            "decision": self.decision,
        }


class XuanjiLlmReasoner:
    """本机 LLM 诊断器：异步、旁挂、可丢弃。"""

    def __init__(self, config: Optional[XuanjiConfig] = None):
        self.cfg = config or XuanjiConfig()
        self._lock = threading.Lock()
        self._q: "queue.Queue[Dict[str, Any]]" = queue.Queue(
            maxsize=max(1, int(self.cfg.queue_size)))
        self._worker: Optional[threading.Thread] = None
        self._started = False
        self._last_submit = 0.0
        self._submitted = 0
        self._dropped = 0
        self._done = 0
        self._failed = 0
        self._notes: List[XuanjiNote] = []
        self._max_notes = 32

    # ---- 配置解析（env 覆盖） ----

    def _env(self, key: str) -> Optional[str]:
        raw = os.environ.get(key)
        return raw.strip() if raw and raw.strip() else None

    def enabled(self) -> bool:
        if not self.cfg.enabled:
            raw = self._env("TDS_TAIJI_XUANJI")
            if raw is None:
                return False
            if raw.lower() in ("0", "false", "off", "no"):
                return False
        else:
            raw = self._env("TDS_TAIJI_XUANJI")
            if raw is not None and raw.lower() in ("0", "false", "off", "no"):
                return False
        return self._local_ok(self.endpoint())

    def endpoint(self) -> str:
        return self._env("TDS_TAIJI_XUANJI_ENDPOINT") or self.cfg.endpoint

    def model(self) -> str:
        return self._env("TDS_TAIJI_XUANJI_MODEL") or self.cfg.model

    def _local_ok(self, url: str) -> bool:
        if self.cfg.allow_remote:
            return True
        try:
            from urllib.parse import urlparse

            host = (urlparse(url).hostname or "").strip("[]")
        except Exception:  # noqa: BLE001
            return False
        return host in LOCAL_HOSTS

    # ---- 事实构造 ----

    @staticmethod
    def facts_from_plan(plan: Any, verdict: Any = None,
                        hit_rate: Optional[float] = None,
                        samples: int = 0) -> Dict[str, Any]:
        """把计划/裁决压成紧凑事实（token 可控）。"""
        f: Dict[str, Any] = {}
        if plan is not None:
            for key in ("domain", "tag", "tier", "pressure", "keep_steps",
                        "budget_tokens", "used_tokens", "headroom_tokens",
                        "tighten", "ready"):
                val = getattr(plan, key, None)
                if val is not None and val != "":
                    f[key] = val
            conf = getattr(plan, "confidence", None)
            gate = getattr(plan, "gate", None)
            if conf is not None:
                f["confidence"] = round(float(conf), 3)
            if gate is not None:
                f["gate"] = round(float(gate), 3)
        v = verdict if verdict is not None else getattr(plan, "verdict", None)
        if v is not None:
            f["verdict"] = getattr(getattr(v, "decision", ""), "value",
                                   str(getattr(v, "decision", "")))
            steps = getattr(v, "steps", None) or []
            if steps:
                f["rules"] = [getattr(s, "rule", "") for s in steps][-4:]
            if getattr(v, "reason", ""):
                f["why"] = str(v.reason)[:120]
        if hit_rate is not None:
            f["hit_rate"] = round(float(hit_rate), 3)
            f["samples"] = int(samples)
        return f

    # ---- 调用 ----

    @staticmethod
    def _strip_stance(raw: str) -> str:
        """去掉重复的「合：/驳：」前缀，统一成干净正文。"""
        body = (raw or "").strip()
        for _ in range(3):
            hit = False
            for pfx in ("合：", "合:", "驳：", "驳:", "合 ", "驳 "):
                if body.startswith(pfx):
                    body = body[len(pfx):].lstrip(" ：:")
                    hit = True
                    break
            if not hit:
                break
        return body.strip()


    def explain_sync(self, facts: Dict[str, Any]) -> XuanjiNote:
        """同步调用（CLI / 测试用；热路径禁止调用）。"""
        note = XuanjiNote(model=self.model(),
                          target=str(facts.get("domain") or "") or None,
                          decision=str(facts.get("verdict") or ""))
        if not self.enabled():
            note.error = "xuanji off"
            return note
        payload = {
            "model": self.model(),
            "messages": [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": json.dumps(facts, ensure_ascii=False)},
            ],
            "max_tokens": int(self.cfg.max_tokens),
            "temperature": float(self.cfg.temperature),
            "stream": False,
        }
        req = urllib.request.Request(
            self.endpoint(),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if self.cfg.api_key:
            req.add_header("Authorization", "Bearer " + self.cfg.api_key)
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=float(self.cfg.timeout)) as resp:
                body = json.loads(resp.read().decode("utf-8", "replace"))
            note.latency_ms = int((time.perf_counter() - t0) * 1000)
            msg = (body.get("choices") or [{}])[0].get("message") or {}
            raw = (msg.get("content") or "").strip()
            note.stance = "驳" if raw.startswith("驳") else ("合" if raw.startswith("合") else "")
            body_txt = self._strip_stance(raw) if note.stance else raw
            note.text = ("{}：{}".format(note.stance, body_txt) if note.stance else raw)
            note.ok = bool(body_txt or raw)
            if not note.ok:
                note.error = "empty completion"
        except Exception as exc:  # noqa: BLE001 - 玄机不允许抛出
            note.latency_ms = int((time.perf_counter() - t0) * 1000)
            note.error = "{}: {}".format(type(exc).__name__, exc)
        with self._lock:
            if note.ok:
                self._done += 1
            else:
                self._failed += 1
        return note

    # ---- 批量诊断（一次调用覆盖多域） ----

    @staticmethod
    def _split_batch_line(line: str) -> Any:
        """拆出 (域标识, 正文)；无前缀时域标识为 None。"""
        for sep in ("|", "｜"):
            if sep in line:
                head, _, tail = line.partition(sep)
                return head.strip(), tail.strip()
        return None, line.strip()

    @staticmethod
    def _fill_note(note: XuanjiNote, body: str) -> None:
        """把一行诊断正文填入 note（解析失败只留原文，不伪造立场）。"""
        raw = (body or "").strip()
        note.stance = "驳" if raw.startswith("驳") else (
            "合" if raw.startswith("合") else "")
        txt = XuanjiLlmReasoner._strip_stance(raw) if note.stance else raw
        note.text = ("{}：{}".format(note.stance, txt) if note.stance else raw)
        note.ok = bool(txt or raw)
        if not note.ok:
            note.error = "empty completion"

    @classmethod
    def _apply_batch(cls, notes: List[XuanjiNote], lines: List[str]) -> None:
        """把模型输出的多行按域标识回填；标识不可靠时按序兜底。"""
        targets = [nt.target for nt in notes]
        by_dom: Dict[str, XuanjiNote] = {}
        if targets and len(set(targets)) == len(targets) and all(targets):
            by_dom = {str(nt.target): nt for nt in notes}
        rest: List[str] = []
        for line in lines:
            dom, body = cls._split_batch_line(line)
            hit = by_dom.get(dom) if dom else None
            if hit is not None and not hit.text:
                cls._fill_note(hit, body)
            else:
                rest.append(body)
        pending = [nt for nt in notes if not nt.text]
        for body, note in zip(rest, pending):
            cls._fill_note(note, body)
        for note in notes:
            if not note.text:
                note.error = "missing batch line"

    def explain_batch_sync(self, facts_list: List[Dict[str, Any]]) -> List[XuanjiNote]:
        """同步批量诊断：一次往返覆盖多个域（CLI / 测试用；热路径用 submit_batch）。"""
        items = [f for f in (facts_list or []) if isinstance(f, dict)]
        notes = [
            XuanjiNote(
                model=self.model(),
                target=str(f.get("domain") or "") or None,
                decision=str(f.get("verdict") or ""),
            )
            for f in items
        ]
        if not notes:
            return notes
        if not self.enabled():
            for note in notes:
                note.error = "xuanji off"
            return notes
        payload = {
            "model": self.model(),
            "messages": [
                {"role": "system", "content": SYS_PROMPT_BATCH},
                {"role": "user", "content": json.dumps(items, ensure_ascii=False)},
            ],
            "max_tokens": min(80 * len(notes), 800),
            "temperature": float(self.cfg.temperature),
            "stream": False,
        }
        req = urllib.request.Request(
            self.endpoint(),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if self.cfg.api_key:
            req.add_header("Authorization", "Bearer " + self.cfg.api_key)
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=float(self.cfg.timeout)) as resp:
                body = json.loads(resp.read().decode("utf-8", "replace"))
            latency = int((time.perf_counter() - t0) * 1000)
            msg = (body.get("choices") or [{}])[0].get("message") or {}
            raw = (msg.get("content") or "").strip()
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            self._apply_batch(notes, lines)
            for note in notes:
                note.latency_ms = latency
        except Exception as exc:  # noqa: BLE001 - 玄机不允许抛出
            err = "{}: {}".format(type(exc).__name__, exc)
            for note in notes:
                note.latency_ms = int((time.perf_counter() - t0) * 1000)
                note.error = err
        with self._lock:
            for note in notes:
                if note.ok:
                    self._done += 1
                else:
                    self._failed += 1
        return notes

    # ---- 异步旁挂 ----

    def submit(self, facts: Dict[str, Any]) -> bool:
        """入队即返回；关闭/节流/队列满时返回 False。"""
        if not self.enabled():
            return False
        now = time.time()
        with self._lock:
            if now - self._last_submit < float(self.cfg.min_interval):
                self._dropped += 1
                return False
            self._last_submit = now
            self._submitted += 1
        self._ensure_worker()
        try:
            self._q.put_nowait(dict(facts))
            return True
        except queue.Full:
            with self._lock:
                self._dropped += 1
            return False

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
        t = threading.Thread(target=self._loop, name="tds-xuanji", daemon=True)
        self._worker = t
        t.start()

    def _loop(self) -> None:
        while True:
            facts = self._q.get()
            try:
                note = self.explain_sync(facts)
                with self._lock:
                    self._notes.append(note)
                    if len(self._notes) > self._max_notes:
                        del self._notes[: len(self._notes) - self._max_notes]
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._q.task_done()

    def collect(self) -> List[XuanjiNote]:
        """取走已经完成的诊断（不清统计）。"""
        with self._lock:
            out = list(self._notes)
            self._notes = []
        return out

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            out: Dict[str, Any] = {
                "enabled": self.enabled(),
                "model": self.model(),
                "endpoint_local": self._local_ok(self.endpoint()),
                "submitted": self._submitted,
                "done": self._done,
                "failed": self._failed,
                "dropped": self._dropped,
                "pending": self._q.qsize(),
                "last_error": "",
            }
            if self._notes:
                out["last_note"] = self._notes[-1].as_dict()
                if self._notes[-1].error:
                    out["last_error"] = self._notes[-1].error
        return out

    def reset(self) -> None:
        with self._lock:
            self._submitted = 0
            self._done = 0
            self._failed = 0
            self._dropped = 0
            self._notes = []
            self._last_submit = 0.0


_xuanji: Optional[XuanjiLlmReasoner] = None


def get_taiji_xuanji() -> XuanjiLlmReasoner:
    """全局单例。"""
    global _xuanji
    if _xuanji is None:
        _xuanji = XuanjiLlmReasoner()
    return _xuanji


def reset_taiji_xuanji() -> None:
    """重置单例（测试用）。"""
    global _xuanji
    _xuanji = None


__all__ = [
    "XuanjiConfig",
    "XuanjiLlmReasoner",
    "XuanjiNote",
    "get_taiji_xuanji",
    "reset_taiji_xuanji",
    "SYS_PROMPT",
]
