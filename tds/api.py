"""SDK 挂载/卸载入口层 —— 宿主无关的调度中间层 API。

定位
----
本模块是 TDS SDK 面向宿主的唯一入口。宿主通过 TDSRuntime 完成三件事：

  1. 注册适配器（扫描/加载/卸载/显存快照）；
  2. 挂载（attach）—— 将宿主当前上下文（模型、显存状态等）接入调度链路；
  3. 卸载（detach）—— 断开调度链路，释放 TDS 占用的资源，宿主继续独立运行。

挂载/卸载的设计要点：
  - **唯一入口**：所有操作通过 TDSRuntime 一个对象完成，无全局 state。
  - **幂等安全**：attach/detach 可多次调用，内部做状态保护。
  - **宿主解耦**：SDK 不依赖任何宿主类名硬编码，宿主只需实现 BaseAdapter 接口。
  - **热插拔**：挂载/卸载不重启宿主，调度状态（分类器、计划器、存储层）保留，
    仅断开外部适配器的调度驱动。

设计哲学
--------
挂载（attach）= 让 TDS 接管调度决策，adapter 的 load/unload/prefetch 被调度器驱动；
卸载（detach）= 让宿主恢复自主调度，adapter 直接服务于宿主自身框架，不再受 TDS 驱动。

宿主对接收敛：宿主把自身的适配器实现注册到 TDSRuntime，SDK 内部不引用
宿主任何类名、模块名或版本信息，仅通过 BaseAdapter 抽象层交互。
"""
from __future__ import annotations

import threading
import concurrent.futures
import time
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional

from .core.scheduler import Scheduler
from .config import TDSConfig, apply_log_level


# --------------------------------------------------------------------------
# 运行时状态
# --------------------------------------------------------------------------

class RuntimeState:
    """SDK 运行时状态机。"""
    INIT = "init"       # 初始化，未挂载
    ATTACHED = "attached"   # 已挂载，调度器接管
    DETACHED = "detached"   # 已卸载，适配器独立

    ALL: ClassVar[tuple] = (INIT, ATTACHED, DETACHED)


@dataclass
class AttachResult:
    """attach() 返回结果。"""
    success: bool = True
    adapter_name: str = ""
    vram_before: Optional[Dict[str, Any]] = None
    vram_after: Optional[Dict[str, Any]] = None
    message: str = ""


@dataclass
class DetachResult:
    """detach() 返回结果。"""
    success: bool = True
    adapters_detached: int = 0
    message: str = ""


@dataclass
class BenchmarkResult:
    """基准测试返回结果。"""
    name: str = ""
    mode: str = ""        # single | concurrent
    duration_ms: float = 0.0
    tasks_completed: int = 0
    tasks_failed: int = 0
    avg_latency_ms: float = 0.0
    avg_tps: float = 0.0
    peak_vram_mb: float = 0.0
    min_vram_mb: float = 0.0
    details: List[Dict[str, Any]] = field(default_factory=list)
    # 挂载/卸载基准专用（attach_detach_benchmark 会传这两个 kwarg；
    # 字段未声明时 dataclass 构造直接 TypeError，该接口此前一调就崩）
    avg_attach_ms: float = 0.0
    avg_detach_ms: float = 0.0
    #: 参与峰值/最小显存统计的**有效样本数**（实测到的次数）。
    #: 为 0 时 ``peak_vram_mb`` / ``min_vram_mb`` 只是字段默认值，**不承载实测含义**，
    #: 报表与消费方必须按「未实测」处理，不得渲染成「峰值显存 0MB」。
    vram_samples: int = 0
    #: 采样失败次数（适配器回报 ok=False、无 CUDA、探测抛异常）。
    #: 与 ``vram_samples`` 分开记：失败次数本身是一条事实，不该被静默吞掉。
    vram_probe_failures: int = 0

    @property
    def vram_measured(self) -> bool:
        """是否有过至少一次有效显存实测。"""
        return self.vram_samples > 0


# --------------------------------------------------------------------------
# TDSRuntime — 唯一入口
# --------------------------------------------------------------------------

class TDSRuntime:
    """SDK 挂载/卸载运行时。

    使用方式
    --------
    1. 创建：runtime = TDSRuntime()
    2. 注册适配器：runtime.register_adapter(MyAdapter())
    3. 挂载：runtime.attach()
    4. 执行调度：result = runtime.run_task("用户输入文本")
    5. 卸载：runtime.detach()

    参数
    ----
    config: TDSConfig, 可选，SDK 配置，默认 TDSConfig 实例
    """

    def __init__(self, config: Optional[TDSConfig] = None):
        self.cfg = config or TDSConfig()
        # 配置里的日志级别在此真正生效（只作用于 tds 命名空间，不动宿主 root）。
        apply_log_level(self.cfg.log_level)
        self.scheduler: Optional[Scheduler] = None
        self._adapters: Dict[str, Any] = {}
        self._state = RuntimeState.INIT
        self._lock = threading.RLock()
        # 显存账本：最近一次调度后的 vram 快照（成功/异常路径均回填，问题6）
        self.last_vram: Optional[Dict[str, Any]] = None

    @property
    def state(self) -> str:
        return self._state

    def is_attached(self) -> bool:
        return self._state == RuntimeState.ATTACHED

    def is_detached(self) -> bool:
        return self._state == RuntimeState.DETACHED

    # ---- 适配器管理 ----

    def register_adapter(self, adapter: Any, name: str = "default") -> bool:
        """注册宿主适配器。

        参数
        ----
        adapter: 实现 BaseAdapter 接口的适配器实例
        name: 适配器名称（支持多适配器注册）

        返回
        ----
        bool: 注册成功为 True

        注意
        ----
        - 适配器是宿主的实现，SDK 内部不引用宿主类名
        - 同一 name 注册会被覆盖
        """
        if not hasattr(adapter, "scan_usage"):
            raise ValueError("适配器必须实现 scan_usage 方法")
        if not hasattr(adapter, "load"):
            raise ValueError("适配器必须实现 load 方法")
        if not hasattr(adapter, "unload"):
            raise ValueError("适配器必须实现 unload 方法")
        if not hasattr(adapter, "prefetch"):
            raise ValueError("适配器必须实现 prefetch 方法")
        if not hasattr(adapter, "vram_state"):
            raise ValueError("适配器必须实现 vram_state 方法")

        with self._lock:
            self._adapters[name] = adapter

        return True

    def get_adapter(self, name: str = "default") -> Optional[Any]:
        """获取已注册的适配器。"""
        return self._adapters.get(name)

    def list_adapters(self) -> List[str]:
        """列出所有已注册的适配器名称。"""
        return list(self._adapters.keys())

    # ---- 挂载 / 卸载 ----

    def attach(self, adapter_name: str = "default") -> AttachResult:
        """挂载 SDK —— 将适配器接入调度链路。

        挂载后，调度器会接管 adapter 的 load/unload/prefetch 调用，
        宿主无需直接调用适配器方法。

        参数
        ----
        adapter_name: 要挂载的适配器名称

        返回
        ----
        AttachResult: 挂载结果

        异常
        ----
        RuntimeError: 适配器未注册或 SDK 已挂载
        """
        with self._lock:
            if adapter_name not in self._adapters:
                raise RuntimeError(f"适配器未注册: {adapter_name}")

            if self._state == RuntimeState.ATTACHED:
                return AttachResult(
                    success=False,
                    message="SDK 已挂载，无需重复挂载"
                )

            adapter = self._adapters[adapter_name]
            vram_before = self._capture_vram(adapter)

            # 初始化调度器并绑定适配器
            self.scheduler = Scheduler(config=self.cfg, adapter=adapter)

            # 标记挂载完成
            self._state = RuntimeState.ATTACHED

            vram_after = self._capture_vram(adapter)

            return AttachResult(
                success=True,
                adapter_name=adapter_name,
                vram_before=vram_before,
                vram_after=vram_after,
                message=f"SDK 挂载成功，adapter={adapter_name}"
            )

    def detach(self) -> DetachResult:
        """卸载 SDK —— 断开调度链路，释放 TDS 资源。

        卸载后，适配器恢复到独立运行状态，宿主框架直接管理调度。
        TDS 内部状态（分类器、计划器）保留，可随时重新挂载。

        返回
        ----
        DetachResult: 卸载结果

        异常
        ----
        RuntimeError: SDK 未挂载
        """
        with self._lock:
            if self._state == RuntimeState.DETACHED:
                return DetachResult(
                    success=False,
                    message="SDK 已卸载，无需重复卸载"
                )

            if self._state != RuntimeState.ATTACHED or self.scheduler is None:
                raise RuntimeError("SDK 未挂载，无法卸载")

            # 获取调度器关联的适配器
            scheduler_adapter = self.scheduler.adapter
            scheduler_adapter_name = None
            for name, adapter in self._adapters.items():
                if adapter is scheduler_adapter:
                    scheduler_adapter_name = name
                    break

            # 断开调度器（adapter 仍保留在 _adapters 中供后续重新挂载）
            self.scheduler.adapter = None
            self.scheduler = None
            self._state = RuntimeState.DETACHED

            # 计数与消息必须反映真实解绑对象：旧实现恒返回 1，
            # 调度器原本没绑适配器时会凭空多报一个；且反查到名字却不用，
            # 出问题时无从判断解绑的是哪个（对外与 attach 也不对称）。
            detached = 1 if scheduler_adapter is not None else 0
            if scheduler_adapter is None:
                who = "（调度器未绑定适配器）"
            elif scheduler_adapter_name is None:
                who = "（未在注册表中的适配器）"
            else:
                who = scheduler_adapter_name

            return DetachResult(
                success=True,
                adapters_detached=detached,
                message=f"SDK 卸载成功，adapter={who}"
            )

    # ---- 调度入口 ----

    def run_task(self, task_desc: str, graph=None, blocks=None) -> Dict[str, Any]:
        """执行调度任务。

        挂载后调用，由调度器自动驱动适配器完成 load/unload/prefetch。

        参数
        ----
        task_desc: 任务描述（文本，用于语义分类）
        graph: 执行图（可选）。传入时调度器先经 adapter.scan_usage(graph)
               扫描出块序列并登记，再据此生成调度计划 —— 这是 scan 结果
               真实驱动 adapter.load/unload 的闭环接线。
        blocks: 可选，已构造的 Block 列表（与 graph 二选一，优先级更高）

        返回
        ----
        dict: 调度结果，包含 step、primary、scores、pressure、plan、metrics 等

        异常
        ----
        RuntimeError: SDK 未挂载
        """
        with self._lock:
            if self._state != RuntimeState.ATTACHED or self.scheduler is None:
                raise RuntimeError("SDK 未挂载，请先调用 attach()")

            try:
                result = self.scheduler.run_task(task_desc, blocks=blocks, graph=graph)
            except Exception:
                # 问题6：异常路径同样回填显存账本快照，避免账本停留在
                # 上一次成功值（外部 catch 后据 last_vram 判断水位会失真）。
                self.last_vram = self._capture_vram(self.scheduler.adapter)
                raise
            self.last_vram = self._capture_vram(self.scheduler.adapter)
            return result

    # ---- 性能基准测试 ----

    @staticmethod
    def _probe_used_mb(adapter) -> Optional[float]:
        """读取适配器当前显存占用(MB)；不可用时返回 None（不参与峰值/谷值统计）。

        原实现把 try/except 直接包在统计逻辑外，探测失败虽被吞掉，但各处重复
        且容易漏；统一到一处，同时避免把"探测不到"误记成 0MB。
        """
        try:
            vram = adapter.vram_state() if adapter is not None else None
        except Exception:  # noqa: BLE001 - 显存探测失败不应影响基准流程
            return None
        # 适配器明确回报「这份快照不是实测」（ok=False，例如无 CUDA、
        # 引擎无查询接口、回落虚拟档）时按「没读到」处理：它的 used_mb
        # 没有实测含义，进了峰值/谷值统计就是假数据。口径与
        # SDKBenchmark._probe_used_mb 必须一致，否则两个基准出口自相矛盾。
        if vram is not None and not getattr(vram, "ok", True):
            return None
        used = getattr(vram, "used_mb", None)
        if used is None:
            return None
        try:
            used = float(used)
        except (TypeError, ValueError):
            return None
        return used if used >= 0 else None

    def run_benchmark(self, test_name: str = "default", repeat: int = 3,
                      concurrent_tasks: int = 1) -> BenchmarkResult:
        """运行性能基准测试。

        测试类型：
        - single: 单流测试，逐个任务串行执行
        - concurrent: 并发测试，同时执行 N 个任务

        参数
        ----
        test_name: 测试名称
        repeat: 测试重复次数
        concurrent_tasks: 并发任务数（concurrent 模式下）

        返回
        ----
        BenchmarkResult: 测试结果

        异常
        ----
        RuntimeError: SDK 未挂载
        """
        # 只在入口短暂持有运行时锁做状态校验：基准测试要真实并发提交，
        # 若把整段包在锁里，工作线程内的 run_task 会被同一把锁挡住（甚至死锁）。
        # 调度步本身仍由 run_task 内部加锁，因此并发模式下测的是
        # 「并发请求压力下的端到端吞吐」，而非并行调度。
        with self._lock:
            if self._state != RuntimeState.ATTACHED or self.scheduler is None:
                raise RuntimeError("SDK 未挂载，请先调用 attach()")
            adapter = self.scheduler.adapter

        results: List[Dict[str, Any]] = []
        durations = []
        task_durations: List[float] = []  # 单任务耗时（并发模式下与批次墙钟区分）
        completed = 0
        failed = 0
        peak_vram = 0.0
        min_vram = float('inf')
        vram_samples = 0        # 有效样本数：只有实测到才 +1
        vram_probe_failures = 0  # 采样失败次数：读不到也留痕，不静默吞

        if concurrent_tasks > 1:
            # 并发模式：真实多线程提交。
            # 原实现是 for 循环逐个同步调用，名为 concurrent 实为串行，
            # 报出来的"并发吞吐"是串行数据，属测量口径错误。
            for i in range(repeat):
                start_time = time.perf_counter()
                outcomes: List[Optional[Dict[str, Any]]] = [None] * concurrent_tasks

                def _one(idx: int, round_no: int = i + 1,
                         slot: List[Optional[Dict[str, Any]]] = outcomes) -> None:
                    t_task = time.perf_counter()
                    desc = f"并发任务 {idx+1}/{concurrent_tasks} 在测试 {round_no}/{repeat}"
                    try:
                        res = self.run_task(desc)
                        ok = not (isinstance(res, dict) and "error" in res)
                        err = "" if ok else str(res.get("error"))
                    except Exception as exc:  # noqa: BLE001 - 单任务失败不打断整轮
                        ok, err = False, str(exc)
                    task_durations.append((time.perf_counter() - t_task) * 1000.0)
                    slot[idx] = {"ok": ok, "error": err}

                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=concurrent_tasks
                ) as pool:
                    futures = [pool.submit(_one, j) for j in range(concurrent_tasks)]
                    for future in futures:
                        future.result()

                end_time = time.perf_counter()
                duration = (end_time - start_time) * 1000.0
                durations.append(duration)

                ok_n = sum(1 for row in outcomes if row and row["ok"])
                failed_n = len(outcomes) - ok_n
                completed += ok_n
                failed += failed_n

                # 记录显存（批内峰值）：vram_state 读取失败不应中断基准，
                # 但必须计入 vram_probe_failures —— 只有「样本数 + 失败次数」
                # 一起回传，上层才能区分「实测就是 0MB」与「一次都没读到」。
                usage = self._probe_used_mb(adapter)
                if usage is not None:
                    vram_samples += 1
                    peak_vram = max(peak_vram, usage)
                    min_vram = min(min_vram, usage)
                else:
                    vram_probe_failures += 1

                results.append({
                    "repeat": i + 1,
                    "concurrent_tasks": concurrent_tasks,
                    "duration_ms": duration,
                    "completed": ok_n,
                    "failed": failed_n,
                    "errors": [row["error"] for row in outcomes if row and not row["ok"]],
                })
        else:
            # 单流模式
            for i in range(repeat):
                start_time = time.perf_counter()
                try:
                    self.scheduler.run_task(f"基准测试单流任务 {i+1}/{repeat}")
                    completed += 1
                    ok = True
                except Exception as e:
                    failed += 1
                    ok = False
                    err = str(e)

                end_time = time.perf_counter()
                duration = (end_time - start_time) * 1000.0
                durations.append(duration)

                if not ok:
                    # 失败轮必须只留一条失败记录：原实现先 append 一条
                    # {"error": ...}，再在尾部追加一条 failed=0 的"成功"记录，
                    # 同一轮出现自相矛盾的两行，报表口径全乱。
                    results.append({
                        "repeat": i + 1,
                        "duration_ms": duration,
                        "completed": 0,
                        "failed": 1,
                        "error": err
                    })
                    continue

                # 记录显存（含失败留痕，口径同并发分支）
                usage = self._probe_used_mb(adapter)
                if usage is not None:
                    vram_samples += 1
                    peak_vram = max(peak_vram, usage)
                    min_vram = min(min_vram, usage)
                else:
                    vram_probe_failures += 1

                # 成功分支一律 failed=0：原实现用 "error" not in str(result)
                # 做子串判断，正常返回值里出现 error 字样（如统计键 error=None）
                # 就会被误判失败，属于靠字符串猜语义。
                results.append({
                    "repeat": i + 1,
                    "duration_ms": duration,
                    "completed": 1,
                    "failed": 0
                })

        # 延迟口径：并发模式下 durations 是批次墙钟，直接当"平均任务延迟"会
        # 把 N 个任务的耗时算成一个任务，必须用逐任务耗时；单流模式两者相同。
        latency_samples = task_durations or durations
        avg_duration = (sum(latency_samples) / len(latency_samples)) if latency_samples else 0.0
        total_wall_ms = sum(durations)
        avg_tps = completed / (total_wall_ms / 1000.0) if total_wall_ms > 0 else 0.0

        if min_vram == float('inf'):
            # 一次都没实测到：min 保持字段默认 0.0，但 vram_samples 会是 0，
            # 消费方据此判「未实测」，不得把这里的 0.0 当读数。
            min_vram = 0.0

        return BenchmarkResult(
            name=test_name,
            mode="concurrent" if concurrent_tasks > 1 else "single",
            duration_ms=sum(durations),
            tasks_completed=completed,
            tasks_failed=failed,
            avg_latency_ms=avg_duration,
            avg_tps=avg_tps,
            peak_vram_mb=peak_vram,
            min_vram_mb=min_vram,
            details=results,
            vram_samples=vram_samples,
            vram_probe_failures=vram_probe_failures,
        )

    def attach_detach_benchmark(self, test_name: str = "attach_detach",
                                iterations: int = 5) -> BenchmarkResult:
        """挂载/卸载性能基准测试。

        测试挂载/卸载操作的开销，验证热插拔性能。

        参数
        ----
        test_name: 测试名称
        iterations: 测试迭代次数

        返回
        ----
        BenchmarkResult: 测试结果
        """
        if self._state != RuntimeState.INIT:
            raise RuntimeError("SDK 必须处于 INIT 状态才能运行挂载/卸载测试")

        if not self._adapters:
            raise RuntimeError("没有注册适配器，无法运行挂载/卸载测试")

        adapter_name = list(self._adapters.keys())[0]
        results: List[Dict[str, Any]] = []
        attach_durations = []
        detach_durations = []

        failed = 0
        for i in range(iterations):
            # 挂载
            start_attach = time.perf_counter()
            try:
                attach_result = self.attach(adapter_name)
            except Exception as e:
                attach_duration = (time.perf_counter() - start_attach) * 1000.0
                attach_durations.append(attach_duration)
                results.append({
                    "iteration": i + 1,
                    "phase": "attach",
                    "duration_ms": attach_duration,
                    "success": False,
                    "error": str(e)
                })
                failed += 1
                # 状态不可预测（可能已半挂载），继续迭代只会污染后续样本
                break

            attach_duration = (time.perf_counter() - start_attach) * 1000.0
            attach_durations.append(attach_duration)
            # attach() 用 AttachResult(success=False) 表达"已挂载无需重复挂载"
            # 这类软失败，不抛异常。原实现只看异常、丢弃返回值，会把软失败
            # 记成 success=True，基准报表因此系统性偏高。
            if not getattr(attach_result, "success", False):
                results.append({
                    "iteration": i + 1,
                    "phase": "attach",
                    "duration_ms": attach_duration,
                    "success": False,
                    "error": getattr(attach_result, "message", "attach 返回 success=False")
                })
                failed += 1
                break

            # 卸载
            start_detach = time.perf_counter()
            try:
                detach_result = self.detach()
            except Exception as e:
                detach_duration = (time.perf_counter() - start_detach) * 1000.0
                detach_durations.append(detach_duration)
                results.append({
                    "iteration": i + 1,
                    "phase": "detach",
                    "duration_ms": detach_duration,
                    "success": False,
                    "error": str(e)
                })
                failed += 1
                break

            detach_duration = (time.perf_counter() - start_detach) * 1000.0
            detach_durations.append(detach_duration)
            if not getattr(detach_result, "success", False):
                results.append({
                    "iteration": i + 1,
                    "phase": "detach",
                    "duration_ms": detach_duration,
                    "success": False,
                    "error": getattr(detach_result, "message", "detach 返回 success=False")
                })
                failed += 1
                break

            results.append({
                "iteration": i + 1,
                "phase": "complete",
                "attach_duration_ms": attach_durations[-1],
                "detach_duration_ms": detach_durations[-1] if detach_durations else 0,
                "success": True
            })

        avg_attach = sum(attach_durations) / len(attach_durations) if attach_durations else 0.0
        avg_detach = sum(detach_durations) / len(detach_durations) if detach_durations else 0.0
        total_duration = sum(attach_durations) + sum(detach_durations)

        return BenchmarkResult(
            name=test_name,
            mode="attach_detach",
            duration_ms=total_duration,
            tasks_completed=iterations - failed,
            tasks_failed=failed,
            avg_latency_ms=(avg_attach + avg_detach),
            avg_tps=((iterations - failed) / (total_duration / 1000.0)
                     if total_duration > 0 else 0.0),
            # 本测试只测挂载/卸载耗时，全程不采样显存：这两个 0.0 是「未测」的
            # 占位，vram_samples 保持默认 0，消费方须按未实测处理。
            peak_vram_mb=0.0,
            min_vram_mb=0.0,
            vram_samples=0,
            details=results,
            # 挂载/卸载测试额外字段
            avg_attach_ms=avg_attach,
            avg_detach_ms=avg_detach
        )

    # ---- 内部方法 ----

    def _capture_vram(self, adapter: Any) -> Optional[Dict[str, Any]]:
        """捕获当前显存状态；读不到返回 None。

        返回的字典带 ``ok``：适配器回报「非实测」（ok=False）时 ok 为 False，
        调用方据此把该样本排除在统计之外，而不是把 0 当成实测值。
        """
        try:
            state = adapter.vram_state()
            if state:
                return {
                    "total_mb": state.total_mb,
                    "used_mb": state.used_mb,
                    "free_mb": state.free_mb,
                    "usage_mb": state.used_mb,
                    "usage_ratio": state.usage_ratio,
                    "ok": bool(getattr(state, "ok", True)),
                }
        except Exception:
            pass
        return None

    def reset(self):
        """重置 SDK 运行时到初始状态。"""
        with self._lock:
            self.scheduler = None
            self._adapters.clear()
            self._state = RuntimeState.INIT

    def __repr__(self):
        return (
            f"TDSRuntime(state={self._state}, "
            f"adapters={len(self._adapters)}, "
            f"version={__version__})"
        )


# ---- 版本信息 ----
# 从 tds/_version.py 取，禁止在此手写：历史值 "0.1.0" 与 pyproject 的 0.3.0
# 长期漂移，导致 repr(TDSRuntime()) 打印的版本与实际打包版本不一致。
from ._version import resolve_version as _resolve_version  # noqa: E402

__version__ = _resolve_version()
__author__ = "BY LAOMENG 网络工作室"
__all__ = ["TDSRuntime", "RuntimeState", "AttachResult", "DetachResult",
           "BenchmarkResult"]
