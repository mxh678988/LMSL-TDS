"""执行期韧性护栏（Agent Resilience Guard）。

落点：2026 年全球 Agent 类软件的真实投诉 Top 痛点，逐条给出可执行的运行时约束。

  1. 工具静默失败
     工具返回“空 / 未查到 / ok:false”，上游仍把它当成成功并自信作答，
     一次就构成一次真实事故（虚构单号、误退款是典型）。这里用
     :func:`classify_tool_result` 把返回值诚实归类为 OK / EMPTY / FAILED，
     让“空结果”不得以成功身份继续流转。
  2. 死循环 / 无进展
     任务缺少明确 done 条件时，Agent 会反复重试同一动作直到超时。
     :class:`StepBudget` 管步数 / 时长 / 工具调用数上限，
     :class:`ProgressDetector` 用动作指纹 + 产出信号识别“原地打转”。
  3. 不可逆动作无闸门
     退款、删除、发信、提交表单没有授权与范围校验，一次误判即真实损失。
     :class:`IrreversibleGate` 对不可逆动作强制授权，并对“效果量”做上限校验。
  4. 失败不可归因
     排障只能翻原始日志，无法回答“到底哪一类失败最多”。
     :class:`FailureLedger` 记录固定 cause 分类，支持计数与 Top 排序。

设计约束
--------
1. 仅依赖标准库，保持 ``tds.core`` 宿主无关（可随可售 IP 一起交付）；
2. 只记录执行元数据（动作、预算用量、失败归类），不落任何正文或用户数据；
3. 落盘默认关闭（``path=None``），显式指定才写 JSONL，避免隐式副作用。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------- 失败归类常量
CAUSE_TOOL_FAILED = "tool_failed"            # 工具显式报错
CAUSE_EMPTY_RESULT = "empty_result"          # 工具明确返回空
CAUSE_SILENT_FAILURE = "silent_failure"      # 空/失败结果被当成成功
CAUSE_NO_PROGRESS = "no_progress"            # 重复动作、无产出
CAUSE_BUDGET_EXHAUSTED = "budget_exhausted"  # 步数 / 时长 / 调用数超限
CAUSE_UNAPPROVED = "unapproved_irreversible"  # 不可逆动作缺授权
CAUSE_OUT_OF_RANGE = "out_of_range"          # 效果量 / 动作超出允许范围

CAUSE_TEXT: Dict[str, str] = {
    CAUSE_TOOL_FAILED: "工具调用失败",
    CAUSE_EMPTY_RESULT: "工具返回空结果",
    CAUSE_SILENT_FAILURE: "空结果被当作成功（静默失败）",
    CAUSE_NO_PROGRESS: "重复动作、无进展",
    CAUSE_BUDGET_EXHAUSTED: "预算耗尽",
    CAUSE_UNAPPROVED: "不可逆动作缺少授权",
    CAUSE_OUT_OF_RANGE: "超出允许范围",
}


def describe_cause(cause: Optional[str]) -> str:
    """返回 cause 的中文说明，未知 cause 原样返回。"""
    if not cause:
        return ""
    return CAUSE_TEXT.get(cause, cause)


# ---------------------------------------------------------------- 工具结果归类
TOOL_OK = "ok"
TOOL_EMPTY = "empty"
TOOL_FAILED = "failed"

_EMPTY_KEYS = ("items", "results", "data", "rows", "matches", "records", "hits")
_ERROR_KEYS = ("error", "err", "errors", "exception", "traceback")


def classify_tool_result(result: Any) -> str:
    """把工具返回值诚实归类为 ``ok`` / ``empty`` / ``failed``。

    关键语义：**空结果不是成功**。只有当返回值里存在实质内容，或显式声明
    ``ok=True`` 且不含空载荷时，才判定为 ``ok``。
    """
    if result is None:
        return TOOL_EMPTY

    if isinstance(result, bool):
        return TOOL_OK if result else TOOL_FAILED

    if isinstance(result, str):
        return TOOL_OK if result.strip() else TOOL_EMPTY

    if isinstance(result, (list, tuple, set)):
        return TOOL_OK if len(result) > 0 else TOOL_EMPTY

    if isinstance(result, dict):
        for key in _ERROR_KEYS:
            val = result.get(key)
            if val:  # 空字符串 / None / 空列表不算报错
                return TOOL_FAILED
        if "ok" in result or "success" in result:
            flag = result.get("ok", result.get("success"))
            if flag is False:
                return TOOL_FAILED
            # 显式 ok=True，但载荷为空 -> 仍然是空
            for key in _EMPTY_KEYS:
                if key in result and isinstance(result[key], (list, tuple, dict, set)):
                    if len(result[key]) == 0:
                        return TOOL_EMPTY
            if not result:
                return TOOL_EMPTY
            return TOOL_OK
        if not result:
            return TOOL_EMPTY
        for key in _EMPTY_KEYS:
            if key in result and isinstance(result[key], (list, tuple, dict, set)):
                if len(result[key]) == 0:
                    return TOOL_EMPTY
        return TOOL_OK

    return TOOL_OK


def is_silent_failure(outcome: str, claimed_success: bool = True) -> bool:
    """空或失败的结果被上游当成成功，即静默失败。"""
    return claimed_success and outcome in (TOOL_EMPTY, TOOL_FAILED)


# ---------------------------------------------------------------- 预算
class BudgetExhausted(RuntimeError):
    """预算耗尽；``cause`` 固定为 ``budget_exhausted``。"""

    cause = CAUSE_BUDGET_EXHAUSTED

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class StepBudget:
    """步数 / 时长 / 工具调用数三重上限。

    默认值取“足够长任务跑完、又不至于无限打转”的量级；调用方可按场景收紧。
    """

    max_steps: int = 24
    max_seconds: float = 180.0
    max_tool_calls: int = 40
    steps: int = 0
    tool_calls: int = 0
    _start: Optional[float] = field(default=None, repr=False)

    def tick(self, now: Optional[float] = None) -> int:
        """记一步；超限抛 :class:`BudgetExhausted`。"""
        clock = time.monotonic() if now is None else now
        if self._start is None:
            self._start = clock
        self.steps += 1
        if self.steps > self.max_steps:
            raise BudgetExhausted("步数超限：%d > %d" % (self.steps, self.max_steps))
        elapsed = clock - self._start
        if elapsed > self.max_seconds:
            raise BudgetExhausted("时长超限：%.1fs > %.1fs" % (elapsed, self.max_seconds))
        return self.steps

    def count_tool_call(self) -> int:
        self.tool_calls += 1
        if self.tool_calls > self.max_tool_calls:
            raise BudgetExhausted(
                "工具调用超限：%d > %d" % (self.tool_calls, self.max_tool_calls)
            )
        return self.tool_calls

    def elapsed(self, now: Optional[float] = None) -> float:
        if self._start is None:
            return 0.0
        clock = time.monotonic() if now is None else now
        return clock - self._start

    def report(self) -> Dict[str, Any]:
        return {
            "steps": self.steps,
            "max_steps": self.max_steps,
            "tool_calls": self.tool_calls,
            "max_tool_calls": self.max_tool_calls,
            "elapsed_s": round(self.elapsed(), 3),
            "max_seconds": self.max_seconds,
        }


# ---------------------------------------------------------------- 进展检测
PROGRESS = "progress"
NO_PROGRESS = "no_progress"
STALLED = "stalled"


@dataclass
class ProgressDetector:
    """用动作指纹 + 产出信号识别“原地打转”。

    - 有产出：立即算进展，清零停滞计数；
    - 无产出且指纹与上次相同：同类重复，达 ``repeat_limit`` 判 ``stalled``；
    - 无产出且指纹不同：算 ``no_progress``，连续达 ``window`` 判 ``stalled``。
    """

    window: int = 6
    repeat_limit: int = 3
    _last_signature: Optional[str] = field(default=None, repr=False)
    _repeat: int = field(default=0, repr=False)
    _stall: int = field(default=0, repr=False)

    def observe(self, signature: str, produced_output: bool = False) -> str:
        if produced_output:
            self._last_signature = signature
            self._repeat = 0
            self._stall = 0
            return PROGRESS

        if signature == self._last_signature:
            self._repeat += 1
        else:
            self._repeat = 1
        self._last_signature = signature
        self._stall += 1

        if self._repeat >= self.repeat_limit:
            return STALLED
        if self._stall >= self.window:
            return STALLED
        return NO_PROGRESS if self._stall else PROGRESS

    def reset(self) -> None:
        self._last_signature = None
        self._repeat = 0
        self._stall = 0

    def report(self) -> Dict[str, Any]:
        return {
            "repeat": self._repeat,
            "stall": self._stall,
            "window": self.window,
            "repeat_limit": self.repeat_limit,
        }


# ---------------------------------------------------------------- 不可逆闸门
@dataclass(frozen=True)
class Decision:
    """一次准入判定的结果。"""

    allow: bool
    cause: Optional[str] = None
    reason: str = ""

    @staticmethod
    def deny(cause: str, reason: str) -> "Decision":
        return Decision(False, cause, reason)


ALLOW = Decision(True)


@dataclass
class IrreversibleGate:
    """不可逆动作的授权与范围校验。

    - ``allowlist`` 非空时，不可逆动作必须命中名单，否则视为越界；
    - ``max_effect`` 非空时，效果量（金额、条数、文件数等）绝对值不得超限。
    """

    allowlist: Optional[Tuple[str, ...]] = None
    max_effect: Optional[float] = None

    def check(
        self,
        action: str,
        irreversible: bool = False,
        approved: bool = False,
        effect: Optional[float] = None,
    ) -> Decision:
        if irreversible and not approved:
            return Decision.deny(
                CAUSE_UNAPPROVED, "%s 属不可逆动作，缺少显式授权" % action
            )
        if irreversible and self.allowlist is not None and action not in self.allowlist:
            return Decision.deny(
                CAUSE_OUT_OF_RANGE, "%s 不在允许的不可逆动作名单内" % action
            )
        if effect is not None and self.max_effect is not None:
            if abs(effect) > self.max_effect:
                return Decision.deny(
                    CAUSE_OUT_OF_RANGE,
                    "%s 效果量 %.4g 超过上限 %.4g" % (action, effect, self.max_effect),
                )
        return ALLOW


# ---------------------------------------------------------------- 失败台账
@dataclass
class FailureLedger:
    """结构化失败台账：内存环形缓冲 + 可选 JSONL 落盘。"""

    path: Optional[str] = None
    capacity: int = 500
    _rows: List[Dict[str, Any]] = field(default_factory=list, repr=False)

    def record(
        self,
        task_id: str,
        cause: str,
        detail: str = "",
        **extra: Any,
    ) -> Dict[str, Any]:
        row: Dict[str, Any] = {
            "ts": round(time.time(), 3),
            "task_id": task_id,
            "cause": cause,
            "detail": detail,
        }
        if extra:
            row["extra"] = extra
        self._rows.append(row)
        if len(self._rows) > self.capacity:
            del self._rows[: len(self._rows) - self.capacity]
        self._append_disk(row)
        return row

    def _append_disk(self, row: Dict[str, Any]) -> None:
        if not self.path:
            return
        try:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            # 落盘是旁路能力，不得因 IO 失败打断任务
            pass

    def rows(self) -> List[Dict[str, Any]]:
        return list(self._rows)

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for row in self._rows:
            out[row["cause"]] = out.get(row["cause"], 0) + 1
        return out

    def top(self, limit: int = 5) -> List[Tuple[str, int]]:
        return sorted(self.counts().items(), key=lambda kv: (-kv[1], kv[0]))[:limit]

    def summary(self) -> Dict[str, Any]:
        return {
            "total": len(self._rows),
            "by_cause": self.counts(),
            "top": [
                {"cause": c, "count": n, "text": describe_cause(c)}
                for c, n in self.top()
            ],
        }

    def clear(self) -> None:
        self._rows.clear()


# ---------------------------------------------------------------- 汇总护栏
@dataclass
class RunVerdict:
    """一次受护栏保护的任务的执行结论。"""

    task_id: str
    ok: bool
    cause: Optional[str] = None
    detail: str = ""
    budget: Dict[str, Any] = field(default_factory=dict)
    progress: Dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        if self.ok:
            return "完成"
        return "失败：%s%s" % (
            describe_cause(self.cause),
            ("（%s）" % self.detail) if self.detail else "",
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "ok": self.ok,
            "cause": self.cause,
            "detail": self.detail,
            "budget": self.budget,
            "progress": self.progress,
        }


class ExecutionGuard:
    """把预算、进展、闸门、台账串成一条执行期护栏。

    典型用法::

        guard = ExecutionGuard(task_id="t-1")
        decision = guard.before_action("refund", irreversible=True, approved=True, effect=380)
        if not decision.allow:
            ...   # 停下并向用户说明，而不是继续执行
        outcome = guard.after_action({"ok": True, "data": []}, claimed_success=True)
        verdict = guard.finish(ok=False)
    """

    def __init__(
        self,
        task_id: str = "",
        budget: Optional[StepBudget] = None,
        detector: Optional[ProgressDetector] = None,
        gate: Optional[IrreversibleGate] = None,
        ledger: Optional[FailureLedger] = None,
    ) -> None:
        self.task_id = task_id
        self.budget = budget or StepBudget()
        self.detector = detector or ProgressDetector()
        self.gate = gate or IrreversibleGate()
        self.ledger = ledger or FailureLedger()
        self.cause: Optional[str] = None
        self.detail: str = ""
        self.last_outcome: Optional[str] = None

    # -- 动作前
    def before_action(
        self,
        action: str,
        irreversible: bool = False,
        approved: bool = False,
        effect: Optional[float] = None,
        signature: Optional[str] = None,
    ) -> Decision:
        try:
            self.budget.tick()
        except BudgetExhausted as exc:
            self._fail(CAUSE_BUDGET_EXHAUSTED, exc.reason)
            return Decision.deny(CAUSE_BUDGET_EXHAUSTED, exc.reason)

        decision = self.gate.check(
            action, irreversible=irreversible, approved=approved, effect=effect
        )
        if not decision.allow:
            self._fail(decision.cause or CAUSE_OUT_OF_RANGE, decision.reason)
            return decision

        verdict = self.detector.observe(signature or action, produced_output=False)
        if verdict == STALLED:
            reason = "连续 %s 与无进展判定停滞，需中止或改走人工" % action
            self._fail(CAUSE_NO_PROGRESS, reason)
            return Decision.deny(CAUSE_NO_PROGRESS, reason)
        return ALLOW

    # -- 动作后
    def after_action(self, result: Any, claimed_success: bool = True) -> str:
        try:
            self.budget.count_tool_call()
        except BudgetExhausted as exc:
            self._fail(CAUSE_BUDGET_EXHAUSTED, exc.reason)
        outcome = classify_tool_result(result)
        self.last_outcome = outcome

        if is_silent_failure(outcome, claimed_success):
            self._fail(CAUSE_SILENT_FAILURE, "工具结果为空或失败，但被当作成功")
        elif outcome == TOOL_FAILED:
            self.ledger.record(
                self.task_id, CAUSE_TOOL_FAILED, "工具返回显式错误", action_detail=""
            )
            if self.cause is None:
                self.cause, self.detail = CAUSE_TOOL_FAILED, "工具返回显式错误"
        elif outcome == TOOL_EMPTY:
            self.ledger.record(self.task_id, CAUSE_EMPTY_RESULT, "工具返回空结果")
            if self.cause is None:
                self.cause, self.detail = CAUSE_EMPTY_RESULT, "工具返回空结果"
        else:
            self.detector.observe("output:" + str(claimed_success), produced_output=True)
        return outcome

    # -- 收口
    def _fail(self, cause: str, detail: str) -> None:
        self.cause = cause
        self.detail = detail
        self.ledger.record(self.task_id, cause, detail)

    def finish(self, ok: Optional[bool] = None) -> RunVerdict:
        success = (self.cause is None) if ok is None else bool(ok)
        return RunVerdict(
            task_id=self.task_id,
            ok=success,
            cause=None if success else self.cause,
            detail="" if success else self.detail,
            budget=self.budget.report(),
            progress=self.detector.report(),
        )
