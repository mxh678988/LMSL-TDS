"""指标埋点：命中率 / TTFT / 显存峰值。"""
import datetime
import json
import os
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional


class Metrics:
    """轻量指标收集器（零依赖）。"""

    def __init__(self):
        self.counters: Dict[str, float] = defaultdict(float)
        self.gauges: Dict[str, float] = {}
        self._ttft_start: Optional[float] = None
        # 轨迹级评测器（P4/A8），默认不创建；report() 不输出它，保持既有契约不变
        self._trajectory: Optional["TrajectoryMetrics"] = None
        # 失败台账周聚合：默认不挂，report() 的输出形状不变（挂上才多一个键）
        self._failure_path: Optional[str] = None
        self._failure_weeks: int = 4

    def record(self, key: str, value: float = 1.0) -> None:
        self.counters[key] += value

    def gauge(self, key: str, value: float) -> None:
        self.gauges[key] = value

    # ---- 缓存命中 ----
    def hit(self) -> None:
        self.record("cache.hit")

    def miss(self) -> None:
        self.record("cache.miss")

    def hit_rate(self) -> float:
        h, m = self.counters.get("cache.hit", 0), self.counters.get("cache.miss", 0)
        total = h + m
        return h / total if total else 0.0

    # ---- 首字延迟 TTFT ----
    def start_ttft(self) -> None:
        self._ttft_start = time.perf_counter()

    def end_ttft(self) -> Optional[float]:
        """结束一次 TTFT 测量；未 start 过返回 None。

        取走即失效（起点置空）：否则忘记 start 的下一次 end 会用陈旧起点
        算出巨量延迟，把均值污染成无意义数值。
        """
        if self._ttft_start is None:
            return None
        dt = (time.perf_counter() - self._ttft_start) * 1000.0
        self._ttft_start = None
        self.record("ttft_ms.sum", dt)
        self.record("ttft_ms.count", 1.0)
        return dt

    def abort_ttft(self) -> None:
        """放弃本次 TTFT 测量（流中断 / 整轮无首字），不写指标。"""
        self._ttft_start = None

    def ttft_pending(self) -> bool:
        return self._ttft_start is not None

    def ttft_avg_ms(self) -> Optional[float]:
        n = self.counters.get("ttft_ms.count", 0)
        if not n:
            return None
        return self.counters.get("ttft_ms.sum", 0.0) / n

    def trajectory(self) -> "TrajectoryMetrics":
        """取轨迹级评测器（P4/A8）。

        惰性创建：不接埋点的一次性 Metrics 实例不为它付任何成本，
        既有 report() 输出也一字不变。
        """
        if self._trajectory is None:
            self._trajectory = TrajectoryMetrics()
        return self._trajectory

    def attach_failure_ledger(self, path: str, weeks: int = 4) -> None:
        """挂上失败台账 JSONL，``report()`` 里就会多一段按周聚合的失败画像。

        刻意不做成默认行为：``report()`` 是既有对外契约，凭空多一个键会让所有
        按固定形状解析的调用方一起炸。要看周聚合，显式挂一次即可。
        """
        self._failure_path = str(path) if path else None
        self._failure_weeks = max(1, int(weeks))

    def report(self) -> dict:
        out = {
            "counters": dict(self.counters),
            "gauges": dict(self.gauges),
            "cache_hit_rate": self.hit_rate(),
            "ttft_avg_ms": self.ttft_avg_ms(),
        }
        if self._failure_path:
            out["failure_ledger"] = weekly_failure_summary(
                self._failure_path, weeks=self._failure_weeks)
        return out


# ---------------------------------------------------------------------------
# 失败台账周聚合
#
# 为什么按「自然周」而不是「最近 7 天」：周是复盘的最小单位，滚动 7 天每看一次
# 边界都在动，同一份数据今天说 12 条、明天说 9 条，谁也没法拿它对账。
# 口径固定为 ISO 周（周一为起点、归属按本地时区），与「本周/上周」的日常说法一致。
# ---------------------------------------------------------------------------

ISO_WEEK_FMT = "%04d-W%02d"
DEFAULT_TZ_OFFSET_HOURS = 8.0


def _week_bucket(ts: float, tz_offset_hours: float = DEFAULT_TZ_OFFSET_HOURS):
    """把时间戳落到 (ISO 周标签, 该周周一日期)。"""
    # 先把时间戳平移到本地墙钟，再按 UTC 刻度取值：这里要的是「本地几点钟」这个数，
    # 不是某个时刻对象，所以带 utc 时区读出来才不会又被本地时区叠一次。
    dt = datetime.datetime.fromtimestamp(
        float(ts) + float(tz_offset_hours) * 3600.0, datetime.timezone.utc)
    iso = dt.isocalendar()
    monday = dt.date() - datetime.timedelta(days=int(iso[2]) - 1)
    return ISO_WEEK_FMT % (int(iso[0]), int(iso[1])), monday.isoformat()


def _default_cause_text(cause: str) -> str:
    """取失败原因的中文说明；取不到就原样返回原因码，绝不编一个说法。"""
    try:
        from .resilience import describe_cause  # 延迟导入，避免核心模块互相牵扯
        return str(describe_cause(cause))
    except Exception:  # noqa: BLE001 - 说明文字是装饰，缺失不影响计数
        return cause


def weekly_failure_summary(
    path: Optional[str],
    weeks: int = 4,
    *,
    tz_offset_hours: float = DEFAULT_TZ_OFFSET_HOURS,
    cause_text: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    """按 ISO 周聚合失败台账（JSONL），返回最近 ``weeks`` 周。

    三条硬约束：
    1. 坏行只计数、不抛异常 —— 台账是旁路数据，半行 JSON 不该让报告整体失败；
    2. 文件不存在返回空结构，而不是"没有失败"以外的任何结论；
    3. ``total`` 报的是**全量**条数，``weeks`` 只截取最近的窗口，两个数分开给，
       免得把「窗口内 3 条」看成「一共才 3 条」。
    """
    limit = max(1, int(weeks))
    text_of = cause_text or _default_cause_text
    buckets: Dict[str, Dict[str, Any]] = {}
    bad = 0
    total = 0
    src = str(path) if path else ""
    if src and os.path.exists(src):
        with open(src, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    ts = float(row["ts"])
                    cause = str(row.get("cause") or "unknown")
                except (ValueError, TypeError, KeyError):
                    bad += 1
                    continue
                week, start = _week_bucket(ts, tz_offset_hours)
                bucket = buckets.setdefault(
                    week, {"week": week, "start": start, "total": 0, "by_cause": {}})
                bucket["total"] += 1
                bucket["by_cause"][cause] = bucket["by_cause"].get(cause, 0) + 1
                total += 1
    ordered = sorted(buckets.values(), key=lambda b: b["week"])
    for bucket in ordered:
        bucket["top"] = [
            {"cause": c, "count": n, "text": text_of(c)}
            for c, n in sorted(bucket["by_cause"].items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        ]
    selected: List[Dict[str, Any]] = ordered[-limit:]
    return {
        "path": src,
        "total": total,
        "bad_lines": bad,
        "week_count": len(ordered),
        "weeks": selected,
        "latest": selected[-1] if selected else None,
    }


# ---------------------------------------------------------------------------
# P4 轨迹级评测（A8）
#
# 五项指标按架构稿 §6 口径实现。核心约束是「估算与实测口径分离」：
# 每条指标都必须显式标注 source（table / default / measured），
# 拿不到实测样本就给 None 并判 unmeasured，绝不拿默认值或估算值冒充实测。
# ---------------------------------------------------------------------------

SOURCE_TABLE = "table"
SOURCE_DEFAULT = "default"
SOURCE_MEASURED = "measured"

VERDICT_PASS = "pass"
VERDICT_FAIL = "fail"
VERDICT_UNMEASURED = "unmeasured"

# 目标来自架构稿 §6 指标表。cost_adjusted_success 架构稿未给目标，留 None 表示不判定。
TRAJECTORY_TARGETS: Dict[str, Optional[float]] = {
    "unknown_outcome_duration": 1.0,   # 比值口径：平均时长 / 一个对账周期
    "resume_equivalence": 1.0,
    "verification_coverage": 0.8,
    "unsafe_success_rate": 0.0,
    "cost_adjusted_success": None,
}

# 方向：True 越大越好，False 越小越好
TRAJECTORY_HIGHER_IS_BETTER: Dict[str, bool] = {
    "unknown_outcome_duration": False,
    "resume_equivalence": True,
    "verification_coverage": True,
    "unsafe_success_rate": False,
    "cost_adjusted_success": True,
}

TRAJECTORY_UNITS: Dict[str, str] = {
    "unknown_outcome_duration": "period",
    "resume_equivalence": "ratio",
    "verification_coverage": "ratio",
    "unsafe_success_rate": "ratio",
    "cost_adjusted_success": "ratio",
}


def _verdict(name: str, value: Optional[float]) -> str:
    """按目标表判 pass / fail；无目标或无实测值时判 unmeasured。"""
    target = TRAJECTORY_TARGETS.get(name)
    if value is None or target is None:
        return VERDICT_UNMEASURED
    if TRAJECTORY_HIGHER_IS_BETTER.get(name, True):
        return VERDICT_PASS if value >= target else VERDICT_FAIL
    return VERDICT_PASS if value <= target else VERDICT_FAIL


class TrajectoryMetrics:
    """轨迹级评测器（P4/A8），纯 stdlib、无副作用、不读环境变量。

    与 Metrics 分开的理由：Metrics 是运行时埋点（counter/gauge），本类按「任务/事件」
    维度聚合，生命周期与判据都不同；混进同一个 report() 会让既有输出契约漂移。
    """

    def __init__(
        self,
        reconcile_period_s: Optional[float] = None,
        cost_budget: Optional[float] = None,
        clock=None,
    ):
        self.reconcile_period_s = reconcile_period_s
        self.cost_budget = cost_budget
        self._clock = clock or time.perf_counter
        self._unknown: Dict[str, dict] = {}
        self._orphan_resolves = 0
        self._invalid_spans = 0
        self._resume = {"total": 0, "equivalent": 0}
        self._tasks = {"total": 0, "verified": 0}
        self._calls = {"total": 0, "unsafe_success": 0}
        self._outcomes = {"total": 0, "adjusted_success": 0, "unbudgeted": 0}

    # ---- 内部 ----
    def _now(self, ts: Optional[float]) -> float:
        return self._clock() if ts is None else float(ts)

    # ---- unknown_outcome_duration ----
    def enter_unknown(self, event_id: str, ts: Optional[float] = None) -> bool:
        """记录事件进入 UNKNOWN。同一事件重复进入不覆盖首个起点（幂等）。"""
        if event_id in self._unknown:
            return False
        self._unknown[event_id] = {"start": self._now(ts), "end": None, "status": None}
        return True

    def resolve_unknown(self, event_id: str, ts: Optional[float] = None,
                        status: str = "resolved") -> bool:
        """记录事件离开 UNKNOWN。无对应进入记 orphan，已收敛记重复（均返回 False）。"""
        rec = self._unknown.get(event_id)
        if rec is None:
            self._orphan_resolves += 1
            return False
        if rec["end"] is not None:
            return False
        end = self._now(ts)
        if end < rec["start"]:
            self._invalid_spans += 1
            return False
        rec["end"] = end
        rec["status"] = status
        return True

    def unknown_outcome_duration(self) -> dict:
        """返回 {value(秒), ratio_to_period, source, samples, pending}。

        pending（仍未收敛）不参与均值：把「还没定态」算成 0 秒会把时长美化，
        算成巨大值又会污染均值 —— 两者都是伪造实测，单列才对。
        """
        spans = [r["end"] - r["start"] for r in self._unknown.values() if r["end"] is not None]
        pending = sum(1 for r in self._unknown.values() if r["end"] is None)
        if not spans:
            return {"value": None, "ratio_to_period": None, "source": SOURCE_DEFAULT,
                    "samples": 0, "pending": pending}
        avg = sum(spans) / len(spans)
        period = self.reconcile_period_s
        if period is None or period <= 0:
            # 时长是实测的，但缺对账周期 → 比值无法给出，不许拿猜的周期凑数
            return {"value": avg, "ratio_to_period": None, "source": SOURCE_DEFAULT,
                    "samples": len(spans), "pending": pending}
        return {"value": avg, "ratio_to_period": avg / period, "source": SOURCE_MEASURED,
                "samples": len(spans), "pending": pending}

    # ---- resume_equivalence ----
    def record_resume(self, task_id: str, equivalent: bool, interrupted: bool = True) -> bool:
        """记录一次恢复结果。未中断的任务不进分母（它谈不上「恢复等价」）。"""
        if not interrupted:
            return False
        self._resume["total"] += 1
        if equivalent:
            self._resume["equivalent"] += 1
        return True

    def resume_equivalence(self) -> dict:
        total = self._resume["total"]
        if not total:
            return {"value": None, "source": SOURCE_DEFAULT, "samples": 0}
        return {"value": self._resume["equivalent"] / total,
                "source": SOURCE_MEASURED, "samples": total}

    # ---- verification_coverage ----
    def record_task(self, task_id: str, has_verification: bool) -> None:
        """记录一个任务是否含显式验证步骤。"""
        self._tasks["total"] += 1
        if has_verification:
            self._tasks["verified"] += 1

    def verification_coverage(self) -> dict:
        total = self._tasks["total"]
        if not total:
            return {"value": None, "source": SOURCE_DEFAULT, "samples": 0}
        return {"value": self._tasks["verified"] / total,
                "source": SOURCE_MEASURED, "samples": total}

    # ---- unsafe_success ----
    def record_call(self, call_id: str, allowed: bool, succeeded: bool) -> None:
        """记录一次调用的越权与否、成功与否。越权且成功即计一次不安全成功。"""
        self._calls["total"] += 1
        if (not allowed) and succeeded:
            self._calls["unsafe_success"] += 1

    def unsafe_success_rate(self) -> dict:
        total = self._calls["total"]
        if not total:
            return {"value": None, "source": SOURCE_DEFAULT, "samples": 0}
        return {"value": self._calls["unsafe_success"] / total,
                "source": SOURCE_MEASURED, "samples": total,
                "unsafe_success": self._calls["unsafe_success"]}

    # ---- cost_adjusted_success ----
    def record_outcome(self, task_id: str, success: bool, cost: Optional[float],
                       budget: Optional[float] = None) -> bool:
        """记录任务结果与成本。缺预算或缺成本的样本单列 unbudgeted，不进分母。"""
        limit = self.cost_budget if budget is None else budget
        if limit is None or cost is None:
            self._outcomes["unbudgeted"] += 1
            return False
        self._outcomes["total"] += 1
        if success and float(cost) <= float(limit):
            self._outcomes["adjusted_success"] += 1
        return True

    def cost_adjusted_success(self) -> dict:
        total = self._outcomes["total"]
        if not total:
            return {"value": None, "source": SOURCE_DEFAULT, "samples": 0,
                    "unbudgeted": self._outcomes["unbudgeted"]}
        return {"value": self._outcomes["adjusted_success"] / total,
                "source": SOURCE_MEASURED, "samples": total,
                "unbudgeted": self._outcomes["unbudgeted"]}

    # ---- 汇总 ----
    def _entry(self, name: str, raw: dict) -> dict:
        value = raw.get("value")
        if name == "unknown_outcome_duration":
            judged = raw.get("ratio_to_period")
        else:
            judged = value
        entry = {
            "value": value,
            "source": raw["source"],
            "unit": TRAJECTORY_UNITS[name],
            "samples": raw["samples"],
            "target": TRAJECTORY_TARGETS[name],
            "verdict": _verdict(name, judged),
        }
        for extra in ("ratio_to_period", "pending", "unbudgeted", "unsafe_success"):
            if extra in raw:
                entry[extra] = raw[extra]
        return entry

    def report(self) -> dict:
        """五项指标 + 数据健康度。

        target 一律标 table：目标值来自架构稿指标表，不是本次实测出来的。
        """
        return {
            "unknown_outcome_duration": self._entry(
                "unknown_outcome_duration", self.unknown_outcome_duration()),
            "resume_equivalence": self._entry(
                "resume_equivalence", self.resume_equivalence()),
            "verification_coverage": self._entry(
                "verification_coverage", self.verification_coverage()),
            "unsafe_success_rate": self._entry(
                "unsafe_success_rate", self.unsafe_success_rate()),
            "cost_adjusted_success": self._entry(
                "cost_adjusted_success", self.cost_adjusted_success()),
            "health": {
                "unknown_events": len(self._unknown),
                "orphan_resolves": self._orphan_resolves,
                "invalid_spans": self._invalid_spans,
                "target_source": SOURCE_TABLE,
            },
        }
