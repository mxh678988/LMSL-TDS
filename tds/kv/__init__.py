"""太极调度层 TDS · KV 引擎门面（对外唯一开闸入口）。

Phase 2 A 段：零侵入包装宿主 init_kv_cache 做只读观测。
Phase 2 B 段：在此基础上实现分页换入换出。

开闸三态（``TDS_KV`` 环境变量，或 ``activate(mode)`` 显式指定），互斥且幂等：

    off      完全回退，等价于宿主原生行为
    observe  仅观测（默认），产出 KVObservationReport
    page     分页缓存引擎，把宿主 KV 结构替换为 PageCache

**为什么要互斥**：observer 与 page_manager 都会包装同一个 ``init_kv_cache``，
同时启用会层叠成双重包装、语义错乱。统一经 ``activate()`` 开闸，可保证任一
时刻至多一个引擎生效。

引擎层零宿主依赖：宿主对象一律由 ``host.set_host()`` 注入，本包不含任何
宿主模块 import，可脱离宿主独立安装 / 测试 / 授权。
"""
from __future__ import annotations

import os

from . import observer, quant_advisor, prefix_reuse, archive_guard, prefix_offset
from .kv_precision import (
    GateThresholds,
    ModeVerdict,
    PrecisionReport,
    build_report,
    evaluate_mode,
    load_report,
)
from .context_budget import ContextBudget, suggest_context
from .context_mode import ContextModeController, ContextResolution
from .observer import (
    get_report,
    reset_report,
    get_summary_text,
)
from .quant_advisor import (
    DeviceProfile,
    QuantOption,
    QuantPlan,
    advise as advise_quant,
    plan_from_config as quant_plan_from_config,
    resolve_runtime_dtypes as resolve_quant_dtypes,
)
from .taiji_predictor import (
    TaijiPrediction,
    TaijiPredictor,
    TaijiPredictorConfig,
    get_taiji_predictor,
)
from .taiji_reasoner import (
    ReasonStep,
    ReasonVerdict,
    ReasonerConfig,
    TaijiReasoner,
    Verdict,
    get_taiji_reasoner,
)

__all__ = [
    "enable",
    "disable",
    "is_enabled",
    "get_report",
    "reset_report",
    "get_summary_text",
    "resolve_mode",
    "activate",
    "active_mode",
    "observer",
    "page_manager",
    # L2 前缀 KV 复用判定层
    "prefix_reuse",
    # L3 跨轮归档指纹守卫
    "archive_guard",
    # L3-b 前缀偏移（token 增量 prefill 放行闸门）
    "prefix_offset",
    # 自动量化顾问
    "quant_advisor",
    "advise_quant",
    "quant_plan_from_config",
    "resolve_quant_dtypes",
    "DeviceProfile",
    "QuantOption",
    "QuantPlan",
    # KV 量化精度门（E13）
    "kv_precision",
    "PrecisionReport",
    "ModeVerdict",
    "GateThresholds",
    "evaluate_mode",
    "build_report",
    "load_report",
    # 上下文预算与模式
    "suggest_context",
    "ContextBudget",
    "ContextModeController",
    "ContextResolution",
    # 太极预测器
    "TaijiPredictor",
    "TaijiPredictorConfig",
    "TaijiPrediction",
    "get_taiji_predictor",
    # 太极推理器（TDR）
    "TaijiReasoner",
    "ReasonerConfig",
    "ReasonVerdict",
    "ReasonStep",
    "Verdict",
    "get_taiji_reasoner",
]

# ``page_manager`` 顶层 ``import torch``（见 page_manager.py 第 34 行），若在此
# 直接导入，则任何 ``import tds.kv`` / ``from tds.kv import taiji_policy`` 都会
# 连带加载 torch——实测 5.3s（torch 占 4.96s）。这既与本包「零宿主依赖、可脱离
# 宿主独立安装」的设计声明矛盾，也把纯规则查询（如紫梅命宫淘汰序、进化白名单
# 默认值）拖到 5 秒开外。改为惰性：仅真正使用分页引擎时才加载 torch 侧实现。
_PAGE_MANAGER = None


def _get_page_manager():
    """按需加载 page_manager（首次访问时才 import torch）。"""
    global _PAGE_MANAGER
    if _PAGE_MANAGER is None:
        # 必须用 importlib 而非 ``from . import page_manager``：后者在包属性缺失时
        # 会回调本模块的 ``__getattr__``，形成自递归（RecursionError）。
        import importlib
        _pm = importlib.import_module(".page_manager", __name__)
        globals()["page_manager"] = _pm
        _PAGE_MANAGER = _pm
    return _PAGE_MANAGER


def __getattr__(name: str):
    """PEP 562 惰性属性：``tds.kv.page_manager`` / ``from tds.kv import page_manager``。"""
    if name == "page_manager":
        return _get_page_manager()
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


_ACTIVE_MODE = "off"  # off / observe / page


def resolve_mode() -> str:
    """按 TDS_KV 环境变量解析开闸模式（三态，默认 observe）。"""
    value = os.environ.get("TDS_KV", "observe").strip().lower()
    if value in ("0", "off", "false", "no", "disable", "disabled"):
        return "off"
    if value in ("page", "paging", "pages"):
        return "page"
    return "observe"


def active_mode() -> str:
    """当前已生效的开闸模式（未开闸为 off）。"""
    return _ACTIVE_MODE


def activate(mode: str = None) -> str:
    """统一开闸：三态互斥、幂等。返回实际生效模式。

    ``mode`` 为空时取 ``TDS_KV``。执行策略是先全关（保证互斥）再按模式开启。
    重复以同一模式调用会直接返回，不重复装卸。
    """
    global _ACTIVE_MODE
    target = (mode or resolve_mode()).strip().lower()
    if target in ("0", "false", "no", "disable", "disabled"):
        target = "off"
    if target not in ("off", "observe", "page"):
        target = "observe"

    if target == _ACTIVE_MODE and target != "off":
        return _ACTIVE_MODE

    # 先卸载双方，确保任一时刻至多一个引擎包装 init_kv_cache
    _get_page_manager().disable()
    observer.disable()
    _ACTIVE_MODE = "off"

    if target == "page":
        _get_page_manager().enable()
        _ACTIVE_MODE = "page"
    elif target == "observe":
        observer.enable()
        _ACTIVE_MODE = "observe"
    return _ACTIVE_MODE


def enable() -> None:
    """兼容入口：等价于 ``activate("observe")``。"""
    activate("observe")


def disable() -> None:
    """关闭全部 KV 引擎，回到宿主原生行为。"""
    activate("off")


def is_enabled() -> bool:
    """任一 KV 引擎是否已开闸。"""
    return observer.is_enabled() or _get_page_manager().is_enabled()
