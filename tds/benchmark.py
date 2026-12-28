"""TDS SDK 性能基准测试模块。

定位
----
SDK 级别的性能测试工具，覆盖三类测试：

  1. **单流测试**：串行执行任务，测量平均延迟、吞吐量、显存占用
  2. **并发测试**：并行执行 N 个任务，测量并发吞吐、资源竞争、内存膨胀
  3. **挂载/卸载测试**：测试热插拔开销，验证 SDK 动态挂载能力

使用方式
--------
from tds.benchmark import SDKBenchmark

benchmark = SDKBenchmark(runtime)

# 单流测试
result = benchmark.single_stream(test_cases=["测试用例1", "测试用例2"], repeat=5)

# 并发测试
result = benchmark.concurrent_streams(num_tasks=10, repeat=3)

# 挂载/卸载测试
result = benchmark.attach_detach_test(iterations=10)

# 综合基准
result = benchmark.run_full_benchmark()
"""
from __future__ import annotations

import concurrent.futures
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .api import TDSRuntime, BenchmarkResult


# --------------------------------------------------------------------------
# 测试用例
# --------------------------------------------------------------------------

@dataclass
class TestCase:
    """一个基准测试用例。"""

    # pytest 按 "Test*" 类名前缀收集测试类。本类是基准用例的纯数据载体，不是测试类：
    # 一旦被 tests/ 下的文件 import（如 tests/test_adapter_vram_honesty.py），pytest
    # 就会尝试收集它并报 PytestCollectionWarning；更隐蔽的风险是日后有人给它加
    # test_* 方法时，它会被当成一个空测试类静默"通过"。显式 __test__ = False 阻断。
    __test__ = False

    name: str
    description: str
    category: str = "general"  # general | math | code | reasoning | other

    def to_description(self) -> str:
        return self.description


# 内置测试用例集
BASIC_TEST_CASES: List[TestCase] = [
    TestCase(
        name="short_response",
        description="请回答：中国的首都是哪座城市？请用一句话回答。",
        category="general",
    ),
    TestCase(
        name="math_reasoning",
        description="一个书架上三层共放84本书，第二层是第一层的2倍，第三层比第一层多4本。第一层有多少本？只回答数字。",
        category="math",
    ),
    TestCase(
        name="code_generation",
        description="请生成一个Python函数，计算两个数的最大公约数，并给出注释。",
        category="code",
    ),
    TestCase(
        name="logical_reasoning",
        description="如果所有的猫都喜欢吃鱼，而汤姆是一只猫，那么汤姆喜欢吃什么？请用一句话回答。",
        category="reasoning",
    ),
    TestCase(
        name="summarize",
        description="用不超过50个字总结下面这段话：TDS是一个宿主无关的调度中间层，在显存与模型之间做分类预判，把不同规模的请求分流到合适的执行单元，内核不依赖任何第三方库，宿主对接统一收敛到适配器。",
        category="general",
    ),
    TestCase(
        name="list_tasks",
        description="请列出三个提高工作效率的方法。",
        category="general",
    ),
]


# --------------------------------------------------------------------------
# 结果模型
# --------------------------------------------------------------------------

@dataclass
class SingleStreamResult:
    """单流测试结果。"""
    total_duration_ms: float = 0.0
    num_tasks: int = 0
    num_failed: int = 0
    avg_latency_ms: float = 0.0
    avg_tps: float = 0.0
    peak_vram_mb: float = 0.0
    min_vram_mb: float = 0.0
    # 显存采样的可信度账：samples 是真正读到实测值的次数，
    # probe_failures 是探测失败（ok=False / 抛异常）的次数。
    # 旧实现把失败的 0 也计入统计，peak/min 因此可能写着「0 MB」却无从分辨
    # 到底是真空闲还是根本没读到；要判读必须先看这两个计数。
    vram_samples: int = 0
    vram_probe_failures: int = 0
    details: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ConcurrentStreamResult:
    """并发测试结果。"""
    num_tasks: int = 0
    num_concurrent: int = 0
    total_duration_ms: float = 0.0
    num_failed: int = 0
    avg_latency_ms: float = 0.0
    avg_tps: float = 0.0
    peak_vram_mb: float = 0.0
    min_vram_mb: float = 0.0
    # 口径同 SingleStreamResult：samples 只计实测，probe_failures 计失败次数。
    vram_samples: int = 0
    vram_probe_failures: int = 0
    concurrency_overhead: float = 0.0  # 并发开销百分比
    details: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class FullBenchmarkResult:
    """综合基准测试结果。"""
    single_stream: Optional[SingleStreamResult] = None
    concurrent_stream: Optional[ConcurrentStreamResult] = None
    attach_detach: Optional[BenchmarkResult] = None
    total_duration_ms: float = 0.0
    summary: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------
# 显存行渲染
# --------------------------------------------------------------------------

def format_vram_line(label: str, value: float, samples: int, failures: int) -> str:
    """渲染一行显存指标，把「没读到」与「实测为某值」分开。

    旧实现固定打印「峰值显存: 0 MB」，无论探测成功与否：显存真空闲与
    根本没有探测能力在报表上长得一模一样（不变量 86-1 禁止的假成功）。
    """
    if samples <= 0:
        if failures > 0:
            return f"{label}: 未读到（{failures} 次探测失败）"
        return f"{label}: 未采样"
    if failures > 0:
        return f"{label}: {value:.0f} MB（另有 {failures} 次探测失败未计入）"
    return f"{label}: {value:.0f} MB"


# --------------------------------------------------------------------------
# SDKBenchmark — 性能基准测试器
# --------------------------------------------------------------------------

class SDKBenchmark:
    """TDS SDK 性能基准测试器。

    参数
    ----
    runtime: TDSRuntime 实例，已注册适配器并处于挂载状态
    """

    def __init__(self, runtime: TDSRuntime):
        self.runtime = runtime

    def _probe_used_mb(self) -> Optional[float]:
        """探测当前已用显存（MB）；探测不可用返回 None，绝不伪造 0。"""
        adapter = self.runtime.get_adapter()
        if adapter is None:
            return None
        try:
            vram = adapter.vram_state()
        except Exception:                      # noqa: BLE001 - 探测失败不影响基准
            return None
        # 适配器明确回报「这份快照不是实测」（ok=False，例如无 CUDA、
        # 引擎无查询接口、或回落虚拟档）时同样按「没读到」处理：
        # 它的 usage 数值没有实测含义，不能进峰值/谷值统计。
        if vram is not None and not getattr(vram, "ok", True):
            return None
        usage = getattr(vram, "usage_mb", None) if vram is not None else None
        if usage is None:
            return None
        try:
            return float(usage)
        except (TypeError, ValueError):
            return None

    # ---- 单流测试 ----

    def single_stream(self, test_cases: Optional[Sequence[TestCase]] = None,
                      repeat: int = 3) -> SingleStreamResult:
        """运行单流基准测试。

        参数
        ----
        test_cases: 测试用例列表，默认使用 BASIC_TEST_CASES
        repeat: 每个测试用例重复执行次数

        返回
        ----
        SingleStreamResult: 单流测试结果
        """
        if not test_cases:
            test_cases = BASIC_TEST_CASES

        results: List[Dict[str, Any]] = []
        total_duration = 0.0
        num_failed = 0
        total_tasks = 0
        peak_vram = 0.0
        min_vram = float('inf')
        vram_samples = 0
        vram_probe_failures = 0

        for case in test_cases:
            for i in range(repeat):
                start_time = time.perf_counter()
                try:
                    result = self.runtime.run_task(case.to_description())
                    duration = (time.perf_counter() - start_time) * 1000.0
                    total_duration += duration
                    total_tasks += 1

                    # 记录显存：只统计真读到的样本。
                    # 旧实现把探测失败的 0 也送进 max/min，报表于是同时失去
                    # 「峰值」与「谷值」的含义（0 既可能是空闲也可能是没采到）。
                    adapter = self.runtime.get_adapter()
                    if adapter:
                        try:
                            vram = adapter.vram_state()
                            if vram and getattr(vram, "ok", True):
                                usage = vram.usage_mb
                                peak_vram = max(peak_vram, usage)
                                min_vram = min(min_vram, usage)
                                vram_samples += 1
                            else:
                                vram_probe_failures += 1
                        except Exception:  # 显存探测失败不应影响基准流程
                            vram_probe_failures += 1

                    # run_task 也可能不抛异常、只在返回值里带 error 报错。
                    # 原实现把返回值整个丢弃、无条件记 success=True，成功率被
                    # 系统性抬高（与 api 侧 "error" in res 的口径也不一致）。
                    run_error = ""
                    if isinstance(result, dict) and result.get("error"):
                        run_error = str(result.get("error"))
                    if run_error:
                        num_failed += 1
                    row: Dict[str, Any] = {
                        "case": case.name,
                        "repeat": i + 1,
                        "duration_ms": duration,
                        "success": not run_error,
                    }
                    if run_error:
                        row["error"] = run_error
                    results.append(row)
                except Exception as e:
                    duration = (time.perf_counter() - start_time) * 1000.0
                    total_duration += duration
                    num_failed += 1
                    results.append({
                        "case": case.name,
                        "repeat": i + 1,
                        "duration_ms": duration,
                        "success": False,
                        "error": str(e),
                    })

        if min_vram == float('inf'):
            min_vram = 0.0

        return SingleStreamResult(
            total_duration_ms=total_duration,
            num_tasks=total_tasks,
            num_failed=num_failed,
            avg_latency_ms=total_duration / total_tasks if total_tasks > 0 else 0.0,
            avg_tps=total_tasks / (total_duration / 1000.0) if total_duration > 0 else 0.0,
            peak_vram_mb=peak_vram,
            min_vram_mb=min_vram,
            vram_samples=vram_samples,
            vram_probe_failures=vram_probe_failures,
            details=results,
        )

    # ---- 并发测试 ----

    def concurrent_streams(self, num_tasks: int = 10,
                           repeat: int = 3,
                           test_cases: Optional[Sequence[TestCase]] = None) -> ConcurrentStreamResult:
        """运行并发基准测试。

        参数
        ----
        num_tasks: 并发任务数
        repeat: 测试重复次数
        test_cases: 测试用例列表，默认使用 BASIC_TEST_CASES

        返回
        ----
        ConcurrentStreamResult: 并发测试结果
        """
        if not test_cases:
            test_cases = BASIC_TEST_CASES

        results: List[Dict[str, Any]] = []
        # 两种时间务必分开记：墙钟是这一批真实流逝时间，单任务耗时之和用于
        # 平均延迟。原实现把两者累加进同一个 total_duration，吞吐被重复计数
        # 拉低到约 1/(1+N)，平均延迟也跟着失真。
        wall_total_ms = 0.0
        task_sum_ms = 0.0
        num_failed = 0
        total_tasks = 0
        peak_vram = 0.0
        min_vram = float('inf')
        vram_samples = 0
        vram_probe_failures = 0

        for r in range(repeat):
            start_time = time.perf_counter()
            round_completed = 0
            round_failed = 0
            round_task_ms = 0.0
            round_errors: List[str] = []

            def run_single_task(task_idx: int) -> Dict[str, Any]:
                case = test_cases[task_idx % len(test_cases)]
                task_start = time.perf_counter()
                try:
                    res = self.runtime.run_task(case.to_description())
                    duration = (time.perf_counter() - task_start) * 1000.0
                    # 与单流口径一致：不抛异常但返回值带 error 也算失败，
                    # 否则并发成功率恒为 100%。
                    if isinstance(res, dict) and res.get("error"):
                        return {"success": False, "duration_ms": duration,
                                "error": str(res.get("error"))}
                    return {"success": True, "duration_ms": duration}
                except Exception as exc:  # noqa: BLE001 - 单任务失败不影响整批
                    duration = (time.perf_counter() - task_start) * 1000.0
                    return {"success": False, "duration_ms": duration, "error": str(exc)}

            with concurrent.futures.ThreadPoolExecutor(max_workers=num_tasks) as executor:
                futures = [executor.submit(run_single_task, i) for i in range(num_tasks)]
                for future in concurrent.futures.as_completed(futures):
                    total_tasks += 1
                    try:
                        task_result = future.result()
                    except Exception as exc:  # noqa: BLE001 - 线程池自身异常
                        num_failed += 1
                        round_failed += 1
                        round_errors.append(str(exc))
                        continue

                    round_task_ms += float(task_result.get("duration_ms", 0.0))
                    if not task_result.get("success"):
                        num_failed += 1
                        round_failed += 1
                        round_errors.append(str(task_result.get("error", "")))
                        continue

                    round_completed += 1
                    task_sum_ms += float(task_result.get("duration_ms", 0.0))
                    usage = self._probe_used_mb()
                    if usage is not None:
                        peak_vram = max(peak_vram, usage)
                        min_vram = min(min_vram, usage)
                        vram_samples += 1
                    else:
                        vram_probe_failures += 1

            end_time = time.perf_counter()
            batch_duration = (end_time - start_time) * 1000.0
            wall_total_ms += batch_duration

            results.append({
                "repeat": r + 1,
                "num_tasks": num_tasks,
                # 逐轮数值必须是本轮的量，原实现写的是跨轮累计值，报表逐轮递增
                "duration_ms": batch_duration,
                "completed": round_completed,
                "failed": round_failed,
                "task_duration_ms": round(round_task_ms, 3),
                "errors": round_errors,
            })

        if min_vram == float('inf'):
            min_vram = 0.0

        # 并发开销：墙钟相对"任务耗时之和"的偏离。
        # 负值 = 任务确实重叠执行（并发收益），大于 0 表示排队/锁竞争更贵。
        overhead = 0.0
        if task_sum_ms > 0:
            overhead = round((wall_total_ms / task_sum_ms - 1.0) * 100.0, 2)

        return ConcurrentStreamResult(
            num_tasks=total_tasks,
            num_concurrent=num_tasks,
            total_duration_ms=wall_total_ms,
            num_failed=num_failed,
            avg_latency_ms=task_sum_ms / total_tasks if total_tasks > 0 else 0.0,
            avg_tps=total_tasks / (wall_total_ms / 1000.0) if wall_total_ms > 0 else 0.0,
            peak_vram_mb=peak_vram,
            min_vram_mb=min_vram,
            vram_samples=vram_samples,
            vram_probe_failures=vram_probe_failures,
            concurrency_overhead=overhead,
            details=results,
        )

    # ---- 挂载/卸载测试 ----

    def attach_detach_test(self, iterations: int = 10) -> BenchmarkResult:
        """运行挂载/卸载性能基准测试。

        参数
        ----
        iterations: 测试迭代次数

        返回
        ----
        BenchmarkResult: 测试结果
        """
        return self.runtime.attach_detach_benchmark("attach_detach", iterations=iterations)

    # ---- 综合基准测试 ----

    def run_full_benchmark(self) -> FullBenchmarkResult:
        """运行综合基准测试。

        顺序执行：
        1. 单流测试
        2. 并发测试
        3. 挂载/卸载测试

        返回
        ----
        FullBenchmarkResult: 综合测试结果
        """
        full_start = time.perf_counter()

        # 单流测试
        single_stream = self.single_stream()

        # 并发测试
        concurrent_stream = self.concurrent_streams(num_tasks=10, repeat=3)

        # 挂载/卸载测试
        attach_detach = self.attach_detach_test(iterations=10)

        full_duration = (time.perf_counter() - full_start) * 1000.0

        return FullBenchmarkResult(
            single_stream=single_stream,
            concurrent_stream=concurrent_stream,
            attach_detach=attach_detach,
            total_duration_ms=full_duration,
            summary={
                "single_stream_tasks": single_stream.num_tasks,
                "single_stream_avg_latency_ms": single_stream.avg_latency_ms,
                "single_stream_avg_tps": single_stream.avg_tps,
                "concurrent_stream_tasks": concurrent_stream.num_tasks,
                "concurrent_stream_avg_latency_ms": concurrent_stream.avg_latency_ms,
                "concurrent_stream_avg_tps": concurrent_stream.avg_tps,
                "attach_detach_iterations": 10,
                "attach_detach_avg_ms": attach_detach.avg_latency_ms,
                "total_duration_ms": full_duration,
            },
        )

    # ---- 报告输出 ----

    def print_report(self, result: FullBenchmarkResult):
        """打印基准测试报告。"""
        print("=" * 60)
        print("TDS SDK 性能基准测试报告")
        print("=" * 60)

        # 单流测试结果
        if result.single_stream:
            ss = result.single_stream
            print("\n单流测试结果:")
            print(f"  总任务数: {ss.num_tasks}")
            print(f"  失败任务数: {ss.num_failed}")
            print(f"  平均延迟: {ss.avg_latency_ms:.2f} ms")
            print(f"  平均吞吐: {ss.avg_tps:.2f} tasks/s")
            print("  " + format_vram_line("峰值显存", ss.peak_vram_mb,
                                           ss.vram_samples, ss.vram_probe_failures))
            print("  " + format_vram_line("最小显存", ss.min_vram_mb,
                                           ss.vram_samples, ss.vram_probe_failures))

        # 并发测试结果
        if result.concurrent_stream:
            cs = result.concurrent_stream
            print("\n并发测试结果:")
            print(f"  总任务数: {cs.num_tasks}")
            print(f"  并发数: {cs.num_concurrent}")
            print(f"  失败任务数: {cs.num_failed}")
            print(f"  平均延迟: {cs.avg_latency_ms:.2f} ms")
            print(f"  平均吞吐: {cs.avg_tps:.2f} tasks/s")
            print("  " + format_vram_line("峰值显存", cs.peak_vram_mb,
                                           cs.vram_samples, cs.vram_probe_failures))
            print("  " + format_vram_line("最小显存", cs.min_vram_mb,
                                           cs.vram_samples, cs.vram_probe_failures))

        # 挂载/卸载测试结果
        if result.attach_detach:
            ad = result.attach_detach
            print("\n挂载/卸载测试结果:")
            print(f"  迭代次数: {ad.tasks_completed}")
            print(f"  平均挂载+卸载时间: {ad.avg_latency_ms:.2f} ms")
            print(f"  平均挂载时间: {ad.avg_attach_ms:.2f} ms")
            print(f"  平均卸载时间: {ad.avg_detach_ms:.2f} ms")

        print(f"\n总耗时: {result.total_duration_ms:.2f} ms")
        print("=" * 60)


# --------------------------------------------------------------------------
# 命令行入口
# --------------------------------------------------------------------------

def main():
    """命令行入口：python -m tds.benchmark"""

    print("TDS SDK 性能基准测试工具")
    print("用法: python -m tds.benchmark")
    print()

    # 导入 Runtime 来创建测试

    # 创建运行时（这里需要适配器才能测试，仅展示接口）
    print("接口已就绪，需要注册适配器后方可运行实际测试")
    print("示例代码:")
    print("  runtime = TDSRuntime()")
    print("  benchmark = SDKBenchmark(runtime)")
    print("  result = benchmark.run_full_benchmark()")
    print("  benchmark.print_report(result)")


if __name__ == "__main__":
    main()
