"""太极调度层 TDS —— 大模型权重-显存动态调度中间层。

SDK 入口
--------
from tds import TDSRuntime

runtime = TDSRuntime()
runtime.register_adapter(MyAdapter())
runtime.attach()  # 挂载
result = runtime.run_task("用户输入")
runtime.detach()  # 卸载
"""
__author__ = "BY LAOMENG 网络工作室"

# 版本解析统一实现在 tds/_version.py（api.py 也要用，避免循环导入）。
# _FALLBACK_VERSION 在本模块内不直接读取，但 tests/test_version_consistency.py 以
# `tds._FALLBACK_VERSION` 作为版本一致性断言的基准，属对外可见的兼容别名，不可删。
from ._version import (  # noqa: F401 - _FALLBACK_VERSION 供测试契约断言使用
    FALLBACK_VERSION as _FALLBACK_VERSION,
    resolve_version as _resolve_version,
)

__version__ = _resolve_version()

from .config import TDSConfig, BAGUA_DOMAINS, apply_log_level, ssd_tier_status
from .api import (
    TDSRuntime,
    RuntimeState,
    AttachResult,
    DetachResult,
    BenchmarkResult,
)

__all__ = [
    "TDSConfig",
    "BAGUA_DOMAINS",
    "__version__",
    "apply_log_level",
    "ssd_tier_status",
    "TDSRuntime",
    "RuntimeState",
    "AttachResult",
    "DetachResult",
    "BenchmarkResult",
]

# 导入即按默认配置生效一次（幂等；只作用于 tds 命名空间）。
apply_log_level()
