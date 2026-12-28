"""太极调度层 TDS · KV 分页缓存引擎（Phase 2 B 段）。

目标
----
零侵入包装宿主模型类的 init_kv_cache()，将每层 KV cache 从连续大张量替换为
PageCache：内存中只保留活跃页，冷页换出到 RAM。基于八卦加权距离
(keep/gain/prefetch) 驱动换入/换出决策。

架构
----
    init_kv_cache()
        └─ PageCache(key=mem_tensor, value=mem_tensor, index=mem_tensor)
            └─ PageTable {page_id: Page}
                └─ RAMBuffer (LRU 淘汰)

零侵入约束
----------
- PageCache 必须有 .key / .value / .index 属性（与 FixedKV 同接口）
- .key / .value / .index 必须返回 Tensor 或支持 .numel() 的代理
- 所有操作均在 wrapper 内完成，不修改宿主代码
"""
from __future__ import annotations

import copy
import logging
import os
import time
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from operator import attrgetter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# torch 惰性加载（见下方 _LazyTorch 说明）：本模块导入时不付 torch 的 4.9s 代价。
_HAS_TORCH: Optional[bool] = None      # None = 尚未探测

# E9-4：淘汰宫序表（与页律引擎同一张表，热路径直接引用，避免每次调用再导入）。
# 常量表纯数据、无副作用，故可安全在模块层导入；缺失时回落默认权重 5（与引擎一致）。
try:
    from tds.kv.page_rule import _EVICT_RANK as _PAGE_EVICT_RANK
except Exception:  # noqa: BLE001 - 常量缺失不得影响模块可用性
    _PAGE_EVICT_RANK = {}  # type: ignore[assignment]


def _load_torch():
    """真正导入 torch，并落地到模块全局名 ``torch``（后续引用直接命中真模块）。"""
    global _HAS_TORCH, torch
    try:
        import torch as _real
    except ImportError:
        _HAS_TORCH = False
        raise
    torch = _real                       # type: ignore[assignment]
    _HAS_TORCH = True
    return _real


class _LazyTorch:
    """torch 延迟加载代理。

    为什么需要：``import torch`` 实测 4.9s，而本模块被 ``tds.kv`` 门面导入后，
    任何只用到纯规则/元数据的调用方（紫梅命宫淘汰序、进化白名单默认值、调度
    沙盘的页级推演）都会被这 4.9s 拖住——它们根本不碰张量。

    语义等价性：代理仅在属性访问时触发一次真实 import，随后模块全局 ``torch``
    被替换为真模块；宿主（ComfyUI）进程内 torch 早已在 sys.modules，首次访问
    即命中缓存，运行时行为与顶层直接 import 完全一致。类型注解不执行
    （本文件启用 ``from __future__ import annotations``），不受影响。
    """

    __slots__ = ()

    def __getattr__(self, name: str):
        return getattr(_load_torch(), name)

    def __repr__(self) -> str:          # pragma: no cover - 调试展示
        return "<lazy torch module>"


def _has_torch() -> bool:
    """探测 torch 是否可用（首次调用时才真正 import）。"""
    if _HAS_TORCH is None:
        try:
            _load_torch()
        except ImportError:
            pass
    return bool(_HAS_TORCH)


torch = _LazyTorch()                    # type: ignore[assignment]

from ..config import TDS_PAGE_SIZE_TOKENS, TDS_PAGE_SIZE_BYTES

LOG = logging.getLogger("tds.kv.page")

# --------------------------------------------------------------------------
# 太极页策略（TBP）：独有知识产权，替换西方 LRU 的页级换入换出调用逻辑
# 由 TDS_KV_POLICY 环境变量控制：lru=传统 LRU（默认，可回退），
# taiji=太极·八卦域加权页调度（两仪阴阳 × 四象压力 × 八卦八域）
# --------------------------------------------------------------------------

_KV_POLICY_TAIJI = os.environ.get("TDS_KV_POLICY", "lru").strip().lower() == "taiji"

try:
    from .taiji_policy import (
        TaijiPagePolicy, YANG, YIN,
    )
    _HAS_TAIJI = True
except Exception:  # pragma: no cover - 导入失败不影响 LRU 主路径
    _HAS_TAIJI = False

_taiji_policy = TaijiPagePolicy() if (_HAS_TAIJI and _KV_POLICY_TAIJI) else None

# 紫梅层（TBP 二期 IP）：紫微斗数命宫/主辅星 × 梅花易数动态卦象
try:
    from .taiji_zimei import (
        zimei_evict_order, classify_star,
    )
    _HAS_ZIMEI = True
except Exception:  # pragma: no cover - 导入失败回退纯太极
    _HAS_ZIMEI = False

# --------------------------------------------------------------------------
# 预算联动（Phase2）：CUDA 错误降级保护 + 页空即释放母张量
# --------------------------------------------------------------------------

_BUDGET_FAILED = False          # 预算淘汰路径触发过 CUDA 错误 → 降级无预算模式
_BUDGET_MAX_EVICT = 100000      # 单次预算淘汰最大页数（防 memory_bytes=0 死循环）

# --------------------------------------------------------------------------
# 太极规划器接入（方向2·E1）：上下文预算 × 太极预测 × 四象水位 三合一
# TDS_TAIJI_PLAN=0 整体关闭；关闭或异常时回退 Phase3 的 domain_predictor 基线
# --------------------------------------------------------------------------

_PLANNER: Any = None
_PLANNER_RESOLVED = False
_PLANNER_LAST_DOMAIN: Optional[str] = None

_LUNHENG: Any = None
_LUNHENG_RESOLVED = False

# E2 预算桥接观测计数器（keep 页限流触发次数 / 预算解析失败次数）
_BUDGET_KEEP_STATE: Dict[str, int] = {"capped": 0, "degraded": 0}
_BUDGET_VIEW: Any = None
_BUDGET_VIEW_AT: int = -1   # 视图缓存对应的页表代数（-1 = 无缓存）

# E5-1 预算检查节流：预算字节解析缓存 + 页级检查间隔（避免每层每步全表扫描）
_BUDGET_BYTES_CACHE: Dict[str, Any] = {"key": None, "bytes": 0, "tables": -1,
                                       "hits": 0, "misses": 0}
_EVICT_LAST_TOKEN: Dict[int, int] = {}     # layer -> 上次预算检查时的 token 计数
_BUDGET_THROTTLE_STATE: Dict[str, int] = {"checked": 0, "skipped": 0, "evicted": 0}

# E5-2 预取窗口收敛：候选观察量（供 /lmsl_sdk/status 与压测报告复算）
_PREFETCH_STATE: Dict[str, int] = {"scanned": 0, "skipped_cold": 0,
                                   "capped": 0, "prefetched": 0}

# E8-3 窗口扫描退避：立信后窗口扫描虽被放行，但真实 KV 链路上候选常为 0
# （R05 冻结降级 / 页面全冷），此时每层每步遍历 ram_buffer 是纯开销。
# 连续空扫描后按 2/4 步步长退避，域切换即复位——保留功能，砍掉无效扫描。
_WINDOW_STATE: Dict[str, Any] = {"empty": 0, "stride": 1, "next_step": 0,
                                 "domain": "", "skipped": 0}

# E5-5b 规划节流：同域复用上次计划，冷启动（无反馈样本）下按间隔重算。
# E4-B 实测 taiji 相对 lru 的 +8ms/step 全部来自 plan() 调用（TDS_TAIJI_PLAN=off
# 后与 lru 齐平），而冷启动期计划恒为 KEEP_ONLY，逐 prepare 重算是纯开销。
_PLAN_THROTTLE_STATE: Dict[str, int] = {"computed": 0, "reused": 0}
_PLAN_CACHE: Dict[int, Any] = {}           # layer -> (domain, plan, age)
# E8-4 单步计划 key 缓存：key 的输入（压力比、预算视图）与层无关，
# 每步每域只算一次，供 24 层复用。step 变化即清空，内存恒定。
_PLAN_KEY_CACHE: Dict[str, Any] = {"step": -1, "entries": {}}

# E7-0 细粒度耗时分解：TDS_KV_PROFILE=1 时按桶累计 prepare 路径各段墙钟，
# 只做观测、不改变调度语义。E4-B/E5 只能靠"开关对比"倒推开销归属，
# 本表把 plan / 裁决 / 论衡 / 预取扫描 / 预算检查 各自的真实耗时拆开。
_PROFILE_ON = os.environ.get("TDS_KV_PROFILE", "0").strip().lower() not in (
    "0", "off", "false", "no", "", "disabled",
)
_PROFILE: Dict[str, List[float]] = {}      # key -> [total_ns, calls]

# E7-4 真实访问时间戳（hard_step）参与太极淘汰排序：默认开启。
# 置 0 可回退到"record_access 全量刷新 last_used_step"的旧语义，用于 A/B 对照。
_TAIJI_TRUE_RECENCY = os.environ.get("TDS_TAIJI_TRUE_RECENCY", "1").strip().lower() not in (
    "0", "off", "false", "no", "", "disabled",
)

# E7-1 单步全局计划缓存：同一 step 内所有层共享同一个 plan 对象。
# plan 的输入（域 / 水位 / 预算 / 样本数）全部是全局量，与层无关；
# E5 却按层重算，24 层 × 每步 prepare 把 plan+裁决成本放大 24 倍（实测 1.8ms/step）。
_PLAN_GLOBAL: Dict[str, Any] = {"key": None, "plan": None, "step": -1,
                                "global_hits": 0, "global_misses": 0}

# E7-3 跨域门控：预测器未立信时整条预取链路降级为 LRU 语义（不重算计划、
# 不做预测域预取）。同域连续 decode 无域切换 → 无反馈样本 → 计划恒为
# KEEP_ONLY，此时重算是纯开销；页级保活收益由 taiji_policy 提供，与 plan 无关。
_GATE_STATE: Dict[str, Any] = {"off": False, "checked_step": -999, "checks": 0,
                               "gated_steps": 0}

# E7-2 论衡旁挂去重：同一 plan 对象只审计一次（原实现每层每 prepare 都送审）
_AUDIT_STATE: Dict[str, Any] = {"plan_id": None, "step": -1, "skipped": 0}

# E9-2 步级日志聚合：PHASE3 的预取遥测原本按「每层每 prepare 一条 INFO」输出，
# 而内容只随步变化（域跳变 / 计划 / 裁决 / 预算），逐层重复 24 条纯属洪泛。
# 真实代价不止字符串拼接：每条 INFO 都要走 makeRecord → findCaller（栈回溯 +
# normpath），cProfile 实测 logging 两帧合计 0.084s / 2400 条。改为同一步内
# 累加、跨步时汇总输出一条 INFO，逐层明细降 DEBUG（日志级别调 DEBUG 仍可见），
# 信息量不降、条数降到 1 步 1~2 条。
_STEP_LOG: Dict[str, Any] = {
    "step": -1, "src": "", "layers": 0, "prefetch": 0, "capped": 0,
    "last_domain": "", "plan_domain": "", "conf": 0.0, "tier": -1,
    "keep": -1, "plan_ref": None, "verdict": "", "flushes": 0,
    "layers_total": 0,
}


def _step_log_flush() -> None:
    """把上一步累计的预取遥测汇总成一条 INFO 输出（无累积则静默）。"""
    st = _STEP_LOG
    if st["step"] < 0 or st["layers"] <= 0:
        return
    if st["src"] == "taiji":
        LOG.info(
            "[TDS-KV-PHASE3] 步%d 太极计划 %s->%s (conf=%.2f tier=%d keep=%d)"
            " 层=%d 预取=%d 页 钳制=%d",
            st["step"], st["last_domain"], st["plan_domain"], st["conf"],
            st["tier"], st["keep"], st["layers"], st["prefetch"], st["capped"])
        if st["verdict"]:
            LOG.info("[TDS-KV-PHASE3] 步%d %s", st["step"], st["verdict"])
    elif st["src"] == "taiji_blocked":
        LOG.info(
            "[TDS-KV-PHASE3] 步%d 推理器拦截 %s->%s 层=%d %s",
            st["step"], st["last_domain"], st["plan_domain"], st["layers"],
            st["verdict"])
    elif st["src"] == "predict":
        LOG.info(
            "[TDS-KV-PHASE3] 步%d 预判 %s->%s (conf=%.2f) 层=%d 预取=%d 页",
            st["step"], st["last_domain"], st["plan_domain"], st["conf"],
            st["layers"], st["prefetch"])
    elif st["src"] == "predict_miss":
        LOG.info(
            "[TDS-KV-PHASE3] 步%d 预判 %s -> %s (conf=%.2f) 低于阈值或未命中",
            st["step"], st["last_domain"], st["plan_domain"], st["conf"])
    st["layers_total"] += st["layers"]
    st["layers"] = 0
    st["prefetch"] = 0
    st["capped"] = 0
    st["verdict"] = ""
    st["flushes"] += 1


def _step_log_note(src: str, last_domain: str = "", plan: Any = None,
                   domain: str = "", conf: float = 0.0,
                   n_prefetch: int = 0, capped: int = 0,
                   verdict: Any = None) -> None:
    """累加本步预取遥测；跨步时先 flush 上一步。

    步内只做几次整数加法与属性读取，避免每层构造日志串与栈回溯；
    ``verdict`` 仅在首次遇到时格式化一次（同一步内各层裁决对象相同）。
    """
    st = _STEP_LOG
    if st["step"] != _current_step:
        _step_log_flush()
        st["step"] = _current_step
        st["src"] = src
        st["last_domain"] = last_domain
        st["plan_domain"] = domain
        st["conf"] = float(conf)
        st["tier"] = -1
        st["keep"] = -1
        st["plan_ref"] = None
        st["verdict"] = ""
    st["layers"] += 1
    if n_prefetch:
        st["prefetch"] += n_prefetch
    if capped:
        st["capped"] += capped
    # E13-2：同一步内各层拿到的是同一个 plan 对象（planner 步级缓存），故只在本步
    # 首次遇到时取一次 plan 属性并转换，省掉每层 4 次属性读 + 2 次类型转换
    # （实测 0.4us/层）。此处存强引用而非 id()：既保证同一步内换了 plan 对象会重新
    # 取值，也避免旧 plan 释放后新对象复用同一地址造成的漏判。
    if plan is not None and plan is not st["plan_ref"]:
        st["plan_ref"] = plan
        st["plan_domain"] = plan.domain or st["plan_domain"]
        st["conf"] = float(plan.confidence)
        st["tier"] = int(plan.tier)
        st["keep"] = int(plan.keep_steps)
    if verdict is not None and not st["verdict"]:
        v = verdict
        st["verdict"] = "裁决=%s 理由=%s 规则=%s 反事实=%s" % (
            getattr(getattr(v, "decision", None), "value", "unknown"),
            getattr(v, "reason", "") or "",
            ",".join(s.rule for s in getattr(v, "steps", ()) or ()),
            (getattr(v, "counterfactuals", None) or [])[:1],
        )

# E7-1b 重算间隔按步缓存（避免每层每 prepare 调一次 planner.stats()）
_INTERVAL_CACHE: Dict[str, Any] = {"step": -1, "interval": 1}


def _prof_add(key: str, t0_ns: int) -> None:
    """登记一段耗时（ns）。仅在 TDS_KV_PROFILE=1 时生效，关闭时零成本返回。"""
    if not _PROFILE_ON:
        return
    bucket = _PROFILE.get(key)
    if bucket is None:
        bucket = _PROFILE[key] = [0.0, 0.0]
    bucket[0] += time.perf_counter_ns() - t0_ns
    bucket[1] += 1


def profile_stats(steps: Optional[int] = None) -> Dict[str, Any]:
    """E7-0 耗时分解（ms/step 口径）。steps 为被测步数，缺省按 plan 调用推断。"""
    out: Dict[str, Any] = {"enabled": _PROFILE_ON}
    if not _PROFILE_ON:
        return out
    for key, (total_ns, calls) in _PROFILE.items():
        ms = total_ns / 1e6
        item: Dict[str, Any] = {"total_ms": round(ms, 3), "calls": int(calls),
                                "us_per_call": round(total_ns / 1e3 / calls, 2) if calls else 0.0}
        if steps:
            item["ms_per_step"] = round(ms / steps, 4)
        out[key] = item
    out["plan_global"] = {"hits": _PLAN_GLOBAL["global_hits"],
                          "misses": _PLAN_GLOBAL["global_misses"]}
    out["gate"] = dict(_GATE_STATE)
    out["audit_dedup"] = dict(_AUDIT_STATE)
    return out


# ---- E12 九宫页律（默认关：TDS_PAGE_RULE=1 开启） ----
# 页级自主调度：三才定住（段首/段中/段尾）+ 价值密度（µs/MB）定档 → 九宫定策。
# 与既有紫梅域级策略的区别：域级只回答"淘汰哪个域"，页级回答"同域内哪一页更该留"。
_PAGE_RULE_STATE: Dict[str, Any] = {"step": -1, "sig": None, "decision": None}
# E9-3：预取排名按步缓存。页律开关本身不缓存（见 page_rule_enabled 注释：
# 运行期可被改写，按步缓存会读到过期值），单次 os.environ.get 的代价相对
# 每步 24 层的过滤成本可忽略。
_PAGE_RULE_RANK: Dict[str, Any] = {"step": -1, "sig": None, "rank": None, "cap": 0,
                                  "ok": False}
# E9-4：淘汰路径用的「宫位」结构级缓存。宫位只依赖页结构与预测证据，与
# in_vram / hard_step / access_count 无关，故键里不含步号，也不含层内易变量，
# 结构不变时可跨步、跨层复用（页律决策缓存的键含步号，每步必重算一次全表密度）。
_PAGE_RULE_GONG: Dict[str, Any] = {"sig": None, "key": None, "ok": False,
                                   "gong": None, "by_offset": None, "seq": None,
                                   "step": -1, "struct": None}


def page_rule_enabled() -> bool:
    # 注意：此处不做步级缓存。环境开关可能在运行期被改写（测试 monkeypatch、
    # 宿主热切换策略），按 _current_step 缓存会读到过期的开关值；单次
    # os.environ.get 约百纳秒，24 层/步合计不足 3us，不值得用正确性换取。
    v = os.environ.get("TDS_PAGE_RULE", "0").strip().lower()
    return v in ("1", "true", "on", "yes", "enable", "enabled")


def _page_rule_engine() -> Any:
    from tds.kv.page_rule import PageRuleConfig, get_page_rule_engine
    eng = get_page_rule_engine()
    if not eng.cfg.enabled:
        bpt = _env_int("TDS_PAGE_RULE_BPT", 12288)
        bw = _env_float("TDS_PAGE_RULE_BW", 10.8)
        eng.cfg = PageRuleConfig(enabled=True, bytes_per_token=bpt, h2d_gb_per_s=bw)
    return eng


def _page_views(page_table: Any, bpt: int) -> Any:
    """把页表投影成页律引擎要的只读快照（E9-3 抽出，供 decide 与 rank 共用）。"""
    from tds.kv.page_rule import PageView
    seen = set()
    views = []
    for p in list(page_table.pages.values()) + list(page_table.ram_buffer.values()):
        if p.page_id in seen:
            continue
        seen.add(p.page_id)
        # Page.memory_bytes 在 head_dim/num_kv_heads 缺省时按 dtype_bytes 折算，
        # 会把整页字节当每 token 字节（放大 128 倍），故此处按真实形状优先计算。
        if p.head_dim and p.num_kv_heads:
            nb = 2 * p.head_dim * p.num_kv_heads * p.capacity_tokens
        else:
            nb = p.capacity_tokens * bpt
        views.append(PageView(
            page_id=str(p.offset), domain=p.domain, offset=p.offset,
            capacity_tokens=p.capacity_tokens, nbytes=nb,
            in_vram=p.is_in_vram, hard_step=p.hard_step,
            access_count=p.access_count,
        ))
    return views


def _page_rule_decision(page_table: Any, plan: Any = None) -> Any:
    """按步缓存一次九宫页律决策（跨层复用：页以 offset 为身份，层间结构一致）。"""
    if not page_rule_enabled():
        return None
    st = _PAGE_RULE_STATE
    rdy = bool(getattr(plan, "ready", False))
    pd = getattr(plan, "domain", None) if rdy else None
    conf = float(getattr(plan, "confidence", 0.0) or 0.0) if rdy else 0.0
    sig = (page_table.page_size_tokens, len(page_table.pages),
           len(page_table.ram_buffer), _ACTIVE_DOMAIN or "", pd, round(conf, 2))
    if st["step"] == _current_step and st["sig"] == sig:
        return st["decision"]        # 含 None：同一步内失败也不重复重算
    try:
        eng = _page_rule_engine()
        bpt = int(eng.cfg.bytes_per_token or 0) or 12288
        views = _page_views(page_table, bpt)
        d = eng.decide(views, step=_current_step, active_domain=_ACTIVE_DOMAIN,
                       pred_domain=pd, confidence=conf, ready=rdy)
    except Exception:  # noqa: BLE001 - 页律失败一律静默降级到既有策略
        d = None
    st.update({"step": _current_step, "sig": sig, "decision": d})
    return d


def _page_rule_prefetch_rank(page_table: Any, plan: Any = None) -> Any:
    """E9-3 预取热路径用的页律排名（按步缓存，层间复用同一份排名）。

    热路径只需要「哪些页值得搬」这一个结论，而密度/宫位全部只依赖
    （位、域、预测证据、页容量），层间一致；层间差异只有 in_vram。
    故此处缓存整份排名，逐层仅做一次线性过滤取前 cap，替代原先每层
    重算全表 decide（实测 18.3us/层 × 24 层/步）。
    """
    if not page_rule_enabled():
        return None, 0
    st = _PAGE_RULE_RANK
    rdy = bool(getattr(plan, "ready", False))
    pd = getattr(plan, "domain", None) if rdy else None
    conf = round(float(getattr(plan, "confidence", 0.0) or 0.0), 2) if rdy else 0.0
    # 与 decide 的 sig 差异：不含 ram_buffer 页数（排名不看 in_vram）
    sig = (page_table.page_size_tokens, len(page_table.pages),
           _ACTIVE_DOMAIN or "", pd, conf)
    # E9-4：不再按步号失效。排名的输入（页大小、页数、活跃域、预测域、置信度）
    # 全在 sig 里，步号本身不参与排名；按步失效会让每步首次调用重算一次全表
    # 密度（实测 439us/步，占 prepare 总耗时 13%）。
    # 失败态（ok=False）只在同一步内复用，跨步允许重试：既不因一次异常永久
    # 降级，也不在同一步的 24 层里重复触发异常路径。
    if st["sig"] == sig:
        if st["ok"]:
            return st["rank"], int(st["cap"] or 0)
        if st["step"] == _current_step:
            return st["rank"], int(st["cap"] or 0)
    cap = 0
    rank = None
    try:
        eng = _page_rule_engine()
        bpt = int(eng.cfg.bytes_per_token or 0) or 12288
        cap = int(eng.cfg.prefetch_cap_pages or 0)
        views = _page_views(page_table, bpt)
        rank = eng.prefetch_rank(views, active_domain=_ACTIVE_DOMAIN,
                                 pred_domain=pd, confidence=conf, ready=rdy)
    except Exception:  # noqa: BLE001 - 页律失败一律静默降级到既有策略
        rank = None
    st.update({"step": _current_step, "sig": sig, "rank": rank, "cap": cap,
               "ok": rank is not None})
    return rank, cap


def _page_rule_gong_map(page_table: Any, plan: Any = None) -> Any:
    """E9-4 淘汰热路径用的页宫位（结构级缓存，键不含步号与层内易变量）。

    淘汰路径每层都要回答一次「本层哪个页最该先杀」。宫位只依赖页结构与预测
    证据，与 in_vram / hard_step / access_count 无关；而页律决策缓存的键含
    步号，导致每步仍要重算一次全表密度（实测 280us/步，占 rule_eval 的
    大部分）。这里把结构段单独缓存，结构不变时跨步复用，逐层只付一次
    「按本层 in_vram 过滤 + 取宫序最小」。

    返回 ``(gong_by_pid, by_offset, seq)``，其中 ``seq`` 是与各层页表同序的
    ``[(offset, evict_rank)]`` 列表，供热路径用 zip 对齐迭代、免去逐页哈希查
    宫位（实测单层 4.0us → 0.9us）。失败时返回 ``(None, None, None)``，
    调用方回落紫梅域序。
    """
    if not page_rule_enabled():
        return None, None, None
    st = _PAGE_RULE_GONG
    rdy = bool(getattr(plan, "ready", False))
    pd = getattr(plan, "domain", None) if rdy else None
    conf = round(float(getattr(plan, "confidence", 0.0) or 0.0), 2) if rdy else 0.0
    # 步级快路径：页结构 + 活跃域 + 预测证据四元组不变即复用，跳过引擎获取与
    # 阈值项构造。**不含 ram_buffer 长度**——换入换出每层都在改 ram_buffer，
    # 把它放进键会让快路径在真实 prepare 里几乎从不命中（实测命中率跌到 0 后
    # 退化为每层重算全表宫位）。宫位与页是否驻留 RAM 无关，故只取这两个量；
    # 阈值/先验变化由下面的深键兜住，引擎重建时另有 reset 清缓存。
    struct = (page_table.page_size_tokens, len(page_table.pages))
    key = (struct, _ACTIVE_DOMAIN or "", pd, conf)
    if st["key"] == key:
        if st["ok"]:
            return st["gong"], st["by_offset"], st["seq"]
        # 失败态：同一步内不重试，跨步允许恢复（避免一次异常永久降级）
        if st["step"] == _current_step:
            return None, None, None
    try:
        eng = _page_rule_engine()
        cfg = eng.cfg
    except Exception:  # noqa: BLE001 - 页律失败一律静默降级到既有策略
        return None, None, None
    # 阈值与先验一旦被改写，宫位随之变化，故一并进深键（不做深比较，只取数值）
    sig = key + (cfg.bytes_per_token, cfg.h2d_gb_per_s, cfg.hi_density,
                 cfg.lo_density, cfg.p_head, cfg.p_body_pred, cfg.p_body_unpred,
                 cfg.p_tail, cfg.active_bonus)
    if st["sig"] == sig and st["ok"]:
        st.update({"step": _current_step, "struct": struct, "key": key})
        return st["gong"], st["by_offset"], st["seq"]
    by_pid = by_off = seq = None
    try:
        bpt = int(cfg.bytes_per_token or 0) or 12288
        views = _page_views(page_table, bpt)
        by_pid = eng.gong_map(views, active_domain=_ACTIVE_DOMAIN,
                              pred_domain=pd, confidence=conf, ready=rdy)
        # 视图以 offset 字符串为身份、页表以 layer{n}_p{idx} 为身份，故另建
        # 整数键映射；同时按视图顺序生成 (offset, 宫序) 序列供热路径对齐迭代。
        by_off = {}
        seq = []
        rank_tbl = _PAGE_EVICT_RANK
        for pid, g in by_pid.items():
            try:
                off = int(pid)
            except (TypeError, ValueError):
                continue
            by_off[off] = g
            seq.append((off, rank_tbl.get(g, 5)))
    except Exception:  # noqa: BLE001 - 页律失败一律静默降级到既有策略
        by_pid = by_off = seq = None
    if seq is None:
        # 失败态不写 sig/key 为成功值：否则下次直接命中 None，等于永久降级。
        # 只记本步步号，由上面的「同一步内不重试」分支兜住热路径。
        st.update({"sig": None, "step": _current_step, "struct": struct,
                   "key": key, "ok": False,
                   "gong": None, "by_offset": None, "seq": None})
        return None, None, None
    st.update({"sig": sig, "step": _current_step, "struct": struct,
               "key": key, "ok": True,
               "gong": by_pid, "by_offset": by_off, "seq": seq})
    return by_pid, by_off, seq


def page_rule_stats() -> Dict[str, Any]:
    """页律账本（供 summary/诊断读取；未启用时返回 enabled=False）。"""
    if not page_rule_enabled():
        return {"enabled": False}
    try:
        return _page_rule_engine().stats()
    except Exception:  # noqa: BLE001
        return {"enabled": True, "error": "stats_failed"}


def _gate_cross_domain(planner: Any, step: int) -> bool:
    """E7-3 门控判定：True=降级为 LRU 语义（关闭太极预取链路）。

    判定依据 = 预测器是否「立信」（E8 起优先用影子样本）：
    样本 ≥ TDS_TAIJI_GATE_MIN_SAMPLES（默认 8）且命中率 ≥
    TDS_TAIJI_GATE_MIN_HIT（默认 0.5）。
    每 TDS_TAIJI_GATE_RECHECK 步（默认 8）复核一次，允许后续重新立信。
    TDS_TAIJI_GATE_CROSS=0 → 关闭门控（恢复 E5 行为：冷启动也按间隔重算）。
    """
    if os.environ.get("TDS_TAIJI_GATE_CROSS", "1").strip().lower() in (
        "0", "off", "false", "no", "disabled",
    ):
        return False
    recheck = max(1, _env_int("TDS_TAIJI_GATE_RECHECK", 8))
    if abs(step - int(_GATE_STATE["checked_step"])) < recheck:
        return bool(_GATE_STATE["off"])
    _GATE_STATE["checks"] += 1
    _GATE_STATE["checked_step"] = step
    min_samples = _env_int("TDS_TAIJI_GATE_MIN_SAMPLES", 8)
    min_hit = _env_float("TDS_TAIJI_GATE_MIN_HIT", 0.5)
    try:
        # E8：优先取预测器自证的影子立信证据（覆盖全部域切换，不受节流影响）
        trust_fn = getattr(planner, "trust", None)
        if callable(trust_fn):
            ev = trust_fn(min_samples, min_hit) or {}
            trusted = bool(ev.get("trusted"))
        else:  # 兼容旧 planner
            pred = (planner.stats() or {}).get("predictor") or {}
            trusted = (
                int(pred.get("samples", 0) or 0) >= min_samples
                and float(pred.get("hit_rate", 0.0) or 0.0) >= min_hit
            )
    except Exception:  # pragma: no cover - 统计失败按放行处理
        _GATE_STATE["off"] = False
        return False
    off = not trusted
    _GATE_STATE["off"] = off
    return off


# E9-1 步级全局视图缓存：压力态、门控、预取窗口、单次上限、预算视图、页律开关
# 全部是「当前步的全局量」，同一步内 24 层的结论必然一致，而原实现每层各求一遍。
# 归因实测（temp/probe_pm_attr.py，同进程逐函数计时）：
#   _pressure_state_obj 12.65us / _gate_cross_domain 3.29us /
#   _runtime_budget_view 1.75us / _prefetch_window 1.59us /
#   _prefetch_max 1.57us / page_rule_enabled 1.55us → 合计 ≈22.7us/层。
# 按 24 层放大即 ≈545us/步，是 E7 把 plan 收敛到 1×/步之后剩下的最大单项。
# 改为按 (步, planner 身份) 缓存后，这部分每步只付一次，逐层只付一次 dict 命中。
# 语义口径与既有教训一致：同一步内视这些全局量为常量（同 _PLAN_KEY_CACHE 对
# _pressure_ratio 的 round(,3) 缓存），滞后最多 1 步，只影响预取进取程度，
# 不改变页保活与淘汰判定（收益来源仍在 taiji_policy 与预算核算）。
_STEP_VIEW: Dict[str, Any] = {
    "step": -1,
    "planner_id": -1,
    "vals": {},
    "hits": 0,
    "misses": 0,
    "rebuilds": 0,
}


def _step_view_reset() -> None:
    """清空步级视图缓存（供测试或显式失效使用）。"""
    _STEP_VIEW.update({"step": -1, "planner_id": -1, "vals": {}})


def _step_view(planner: Any, key: str) -> Any:
    """取当前步的全局视图字段（key 见 _step_view_compute）。"""
    stamp = _current_step
    pid = id(planner) if planner is not None else 0
    view = _STEP_VIEW
    if view["step"] != stamp or view["planner_id"] != pid:
        view["step"] = stamp
        view["planner_id"] = pid
        view["vals"] = {}
        view["rebuilds"] += 1
    vals = view["vals"]
    if key in vals:
        view["hits"] += 1
        return vals[key]
    view["misses"] += 1
    value = _step_view_compute(planner, key)
    vals[key] = value
    return value


# E12 否证：曾有候选把主路径 7 个步级字段合并成 _step_view_many 批量取（3 组共
# 4 次调用替代 7 次），实测命中口径「逐次 7 次 3.65us/层 → 批量 3.40us/层」，
# 每层仅省 0.25us（每步 6us，占整步 0.35%），不值得引入第二套取数接口，故不采用。
def _step_view_compute(planner: Any, key: str) -> Any:
    """步级视图字段的首次求值（每步每字段最多执行一次）。"""
    if key == "pressure":
        return _pressure_state_obj()
    if key == "window":
        return _prefetch_window()
    if key == "cap":
        return _prefetch_max()
    if key == "budget":
        return _runtime_budget_view()
    if key == "budget_ready":
        bv = _step_view(planner, "budget")
        return bool(bv is not None and getattr(bv, "available", False))
    if key == "gated":
        return _gate_cross_domain(planner, _current_step) if planner is not None else False
    if key == "rule":
        return page_rule_enabled()
    # E11-2 否证：曾有候选把 taiji_enabled() 也纳入步级视图，实测该函数是纯内存
    # 判断（_KV_POLICY_TAIJI and _taiji_policy is not None），直读 0.11us/次，
    # 而 _step_view 命中需 0.57us（戳比较 + dict 查找 + 计数自增），反而慢 5 倍，
    # 故不纳入缓存，保留各调用点直读。
    return None


def step_view_stats() -> Dict[str, Any]:
    """步级视图缓存命中账本（诊断用）。"""
    return {
        "hits": int(_STEP_VIEW["hits"]),
        "misses": int(_STEP_VIEW["misses"]),
        "rebuilds": int(_STEP_VIEW["rebuilds"]),
        "cached_keys": sorted(_STEP_VIEW["vals"].keys()),
    }


# E5-7 压力比缓存：_pressure_ratio() 每次 prepare 都被调用，原实现全表 sum
# （profile：840 次调用 / 62.8 万次 genexpr，独占 0.73s），而输入仅在页集合或
# 预算口径变化时改变，故用签名命中缓存。
_PRESSURE_CACHE: Dict[str, Any] = {"sig": None, "ratio": 1.0, "hits": 0, "misses": 0}

# E5-7b 驻留 KV 字节缓存：_evict_to_budget 与 _pressure_ratio 都要对全表页做
# sum(p.memory_bytes)，而页集合只在换入/换出/新页产生时变化，故共用同一签名缓存。
_KV_BYTES_CACHE: Dict[str, Any] = {"sig": None, "bytes": 0.0, "hits": 0, "misses": 0}


def _kv_table_signature(tables: Any) -> Any:
    """页表集合签名（页表 id + RAM 页总数），任一变化都意味着占用可能改变。"""
    n_pages = 0
    for t in tables:
        n_pages += len(t.pages)
    return (len(tables), id(tables), n_pages)


def _resident_kv_bytes() -> float:
    """RAM 中驻留 KV 页的字节总数（E5-7b：按签名缓存）。"""
    tables = _KV_PAGE_STATE.get("page_tables") or []
    sig = _kv_table_signature(tables)
    if _KV_BYTES_CACHE.get("sig") == sig:
        _KV_BYTES_CACHE["hits"] += 1
        return _KV_BYTES_CACHE["bytes"]
    total = float(sum(p.memory_bytes for t in tables for p in t.pages.values()))
    _KV_BYTES_CACHE["sig"] = sig
    _KV_BYTES_CACHE["bytes"] = total
    _KV_BYTES_CACHE["misses"] += 1
    return total


def _resident_bytes_of(tables) -> float:
    """指定页表集合的驻留页字节合计（不走全局缓存，供显式传表路径使用）。

    _resident_kv_bytes 只统计全局 _KV_PAGE_STATE 的表且带签名缓存；
    预算淘汰若按传入 page_tables 挑页却用全局总量判预算，会出现
    "删的是一套表、判的是另一套表"的口径错位（自定义表场景淘汰恒失效）。
    """
    return float(sum(p.memory_bytes for t in tables for p in t.pages.values()))


def _env_int(name: str, default: int) -> int:
    """读整数环境变量；非法或缺省时回退默认值（不抛异常）。"""
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(float(raw))
    except (TypeError, ValueError, OverflowError):
        return default


def _env_float(name: str, default: float) -> float:
    """读浮点环境变量；非法或缺省时回退默认值（不抛异常）。

    原实现直接 ``float(os.environ.get(...))``：用户把带宽/阈值写成 ``abc`` 会在
    调度热路径抛 ValueError，再被上层 try 吞掉 → 规则引擎静默退回默认口径，
    现象是"设了环境变量却毫无效果"，极难排查。
    """
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if val != val or val in (float("inf"), float("-inf")):  # NaN / ±inf
        return default
    return val


def _plan_interval_cached(planner: Any) -> int:
    """E7-1b 重算间隔按步缓存：_plan_recompute_interval 会调 planner.stats()，
    原实现每层每 prepare 调一次（24 层 → 每步 24 次），而样本/命中率只有
    跨步才可能变化，故按 (_current_step) 缓存一档。"""
    stamp = _current_step
    if _INTERVAL_CACHE["step"] == stamp and _INTERVAL_CACHE["interval"]:
        return int(_INTERVAL_CACHE["interval"])
    interval = _plan_recompute_interval(planner)
    _INTERVAL_CACHE["step"] = stamp
    _INTERVAL_CACHE["interval"] = interval
    return interval


def _plan_recompute_interval(planner: Any) -> int:
    """E5-5b 计划重算间隔：预测未立信时按 TDS_TAIJI_PLAN_INTERVAL（默认 8）节流。

    「立信」= 样本数 ≥ TDS_TAIJI_PLAN_MIN_SAMPLES（默认 8）且命中率 ≥ 0.5；
    E8 起优先用影子样本（覆盖全部域切换，不受本函数节流反噬）。
    不满足时计划放行概率极低（冷启动恒 KEEP_ONLY / R03_NO_SIGNAL 否决），
    逐 prepare 重算是纯开销。立信后返回 1，恢复每次重算的响应性。
    """
    min_samples = _env_int("TDS_TAIJI_PLAN_MIN_SAMPLES", 8)
    try:
        trust_fn = getattr(planner, "trust", None)
        if callable(trust_fn):
            trusted = bool((trust_fn(min_samples, 0.5) or {}).get("trusted"))
        else:
            st = planner.stats()
            pred = st.get("predictor") or {}
            trusted = (
                int(pred.get("samples", 0) or 0) >= min_samples
                and float(pred.get("hit_rate", 0.0) or 0.0) >= 0.5
            )
    except Exception:  # pragma: no cover
        return 1
    if trusted:
        # E5-5c：立信后仍可做轻度节流（TDS_TAIJI_PLAN_WARM，默认 1 = 每次重算）。
        # 实测稳态下 plan() 仍占 ~1.8ms/step，而预测域在连续同域 decode 中几乎不变，
        # warm=3 可把重算次数再降 2/3；代价是压力突变最多延迟 3 次 prepare 才反映。
        return max(1, _env_int("TDS_TAIJI_PLAN_WARM", 1))
    return max(1, _env_int("TDS_TAIJI_PLAN_INTERVAL", 8))


def _budget_check_interval(page_table: Any) -> int:
    """预算检查间隔（token 数）：默认一页，随页大小自适应。

    新页只在 token 跨过页边界时产生，故「每推进一页 token 检查一次」与
    「每层每步检查」在语义上等价，而全表扫描次数降为 1/页跨度。
    TDS_KV_BUDGET_CHECK_PAGES=0 恢复旧行为（每次 prepare 都检查）。
    """
    pages = _env_int("TDS_KV_BUDGET_CHECK_PAGES", 1)
    if pages <= 0:
        return 0
    size = int(getattr(page_table, "page_size_tokens", 0) or 0)
    return max(1, size * pages)


def _resolve_budget_bytes() -> int:
    """解析当前预算字节数（E5-1：结果缓存，仅环境变量/页表规模变化时重算）。

    自适应档（TDS_KV_BUDGET_AUTO）以「总 KV 规模 × 比例」为基准，而总规模在
    母张量卸载/恢复时会在「张量实测」与「字段估算」两种口径间切换；缓存一份
    稳定基准可避免预算随层装载状态抖动（E4-B 已观测到档位抖振）。
    """
    mb = os.environ.get("TDS_KV_BUDGET_MB")
    auto = os.environ.get("TDS_KV_BUDGET_AUTO")
    if not mb and not auto:
        return 0
    tables = _KV_PAGE_STATE.get("page_tables") or []
    cache = _BUDGET_BYTES_CACHE
    key = (mb, auto)
    same_key = cache["key"] == key and cache["tables"] == len(tables)
    stale = same_key and bool(auto) and cache["hits"] % 512 == 511
    if same_key and not stale:
        cache["hits"] += 1
        return int(cache["bytes"])
    cache["misses"] += 1
    value = 0
    try:
        if mb:
            try:
                value = int(float(mb) * 1024 * 1024)
            except (TypeError, ValueError):
                value = 0
        else:
            try:
                frac = float(auto)
            except (TypeError, ValueError):
                frac = 0.0
            if 0.0 < frac <= 1.0:
                value = int(_kv_total_bytes() * frac)
    except Exception:  # noqa: BLE001 - 预算解析失败按无预算处理
        value = 0
    cache["key"] = key
    cache["tables"] = len(tables)
    cache["bytes"] = max(0, value)
    return int(cache["bytes"])


def _prefetch_window() -> int:
    """预取保活窗口（步）：距离超过该值的页不再参与预取（0 = 不限）。"""
    return max(0, _env_int("TDS_KV_PREFETCH_WINDOW", 32))


def _prefetch_max() -> int:
    """单次 prepare 的最大预取页数（0 = 不限）。"""
    return max(0, _env_int("TDS_KV_PREFETCH_MAX", 16))


def _prefetch_cap(pages: List[Any]) -> Any:
    """按最近访问优先截断候选页（E5-2）：返回 (保留页, 被截断页数)。"""
    cap = _prefetch_max()
    if cap <= 0 or len(pages) <= cap:
        return pages, 0
    kept = sorted(pages, key=lambda p: getattr(p, "last_used_step", 0),
                  reverse=True)[:cap]
    _PREFETCH_STATE["capped"] += len(pages) - cap
    return kept, len(pages) - cap


def prefetch_stats() -> Dict[str, Any]:
    """预取窗口收敛观测（E5-2 / E8-3 / E9-2）。"""
    _step_log_flush()   # E9-2：排障时刻把最后一步未输出的汇总补发
    out: Dict[str, Any] = dict(_PREFETCH_STATE)
    out["window"] = _prefetch_window()
    out["max_per_prepare"] = _prefetch_max()
    out["skipped_backoff"] = int(_WINDOW_STATE["skipped"])
    out["stride"] = int(_WINDOW_STATE["stride"])
    out["step_view"] = step_view_stats()
    out["step_log"] = {"flushes": int(_STEP_LOG["flushes"]),
                       "layers_total": int(_STEP_LOG["layers_total"]),
                       "compression": (round(int(_STEP_LOG["layers_total"])
                                             / max(1, int(_STEP_LOG["flushes"])), 2))}
    return out


def _runtime_budget_view() -> Any:
    """运行时预算视图（E2）：从当前页表反推 token 预算。

    TDS_TAIJI_BUDGET=0 可单独关闭预算维度（保留预测+水位）；无页表或
    解析异常返回 None，规划器自动退回 E1 行为（不传 token_budget）。
    视图按页表对象身份缓存，避免每层每步重复遍历全部页。
    """
    global _BUDGET_VIEW, _BUDGET_VIEW_AT
    if os.environ.get("TDS_TAIJI_BUDGET", "on").strip().lower() in (
        "0", "off", "false", "no", "disabled",
    ):
        return None
    tables = _KV_PAGE_STATE.get("page_tables") or []
    if not tables:
        return None
    stamp = id(tables)
    if _BUDGET_VIEW_AT == stamp:
        return _BUDGET_VIEW
    try:
        from . import budget_bridge
        view = budget_bridge.resolve(tables, fallback_page_size_tokens=TDS_PAGE_SIZE_TOKENS)
    except Exception:  # pragma: no cover - 旁路失败不影响主路径
        _BUDGET_KEEP_STATE["degraded"] += 1
        view = None
    _BUDGET_VIEW = view
    _BUDGET_VIEW_AT = stamp
    return view


_LAST_USED_KEY = attrgetter("last_used_step")


def _sort_by_last_used(pages: List[Any]) -> List[Any]:
    """按 ``last_used_step`` 降序排序候选页（稳定排序）。

    E9-7：热路径每次都要给上百个页取排序键，``lambda + getattr(default)``
    的 Python 层调用开销约为 C 级 ``attrgetter`` 的两倍（400 页实测 76us vs
    48us），故默认走 ``attrgetter``；仅当页对象缺该属性时才回退到带默认值
    的 ``getattr`` 版本 —— 两条分支给出的键完全相同，排序结果一致。
    """
    try:
        return sorted(pages, key=_LAST_USED_KEY, reverse=True)
    except AttributeError:
        return sorted(pages, key=lambda p: getattr(p, "last_used_step", 0),
                      reverse=True)


def _budget_clip(pages: List[Any], budget_view: Any, ready: bool) -> Any:
    """按预算余量截断候选页（E2）：最近访问的页优先保留，超出的不预取。

    返回 (保留页列表, 被截断页数)；无预算依据时原样返回，不改变 E1 行为。
    """
    if not ready or budget_view is None or budget_view.page_size_tokens <= 0:
        return pages, 0
    limit = max(0, int(budget_view.max_keep_pages))
    if len(pages) <= limit:
        return pages, 0
    pages = _sort_by_last_used(pages)
    _BUDGET_KEEP_STATE["capped"] += 1
    return pages[:limit], len(pages) - limit


def _clip_candidates(pages: Iterable[Any], budget_view: Any, ready: bool,
                     cap: Optional[int] = None) -> Any:
    """预算裁剪 + 单次预取上限合并裁断（E9-5）。返回 (保留页, 预算裁掉数, 上限裁掉数)。

    等价性：原实现先 ``_budget_clip`` 再 ``_prefetch_cap``，两趟都以
    ``last_used_step`` 降序截断。第一趟输入为候选原序，第二趟输入已降序；
    Python 排序稳定，故第二趟结果 = 原序降序后的前 ``min(limit, cap)``
    （``cap<=0`` 即不限，等于前 ``limit``）。改为只排序一趟、一次切片取前 n，
    保留的页集合与顺序完全一致，仅省掉第二趟的整表排序与切片分配。
    两处计数口径按原语义逐项复现：``_BUDGET_KEEP_STATE["capped"]`` 每层至多 +1，
    ``_PREFETCH_STATE["capped"]`` 累加第二趟实际裁掉的页数。

    ``cap``（E11-2）：预取上限属「当前步的全局量」，调用方已在步级视图里
    取到（``_step_view(planner, "cap")``）时直接传入，省掉每层一次
    ``_prefetch_max()`` 的 env 读与解析（实测 1.75us/次 → 步级缓存命中约 0.1us）。
    传 ``None`` 保持旧行为（就地读 env），供测试与旁路调用使用。

    ``pages``（E13-1）：只需 ``len`` 与可迭代（``sorted`` 直接吃迭代器），
    故允许调用方直接传 ``dict.values()`` 视图，省掉每层一次 O(N) 的全量
    复制（400 页实测 2.53us/层，24 层约 60.7us/步）。未触发截断时原样
    返回入参（可能仍是视图），调用方仅做迭代，语义不受影响。
    """
    if cap is None:
        cap = _prefetch_max()
    limit = -1
    if ready and budget_view is not None and budget_view.page_size_tokens > 0:
        limit = max(0, int(budget_view.max_keep_pages))
    total = len(pages)
    after = total if limit < 0 else min(total, limit)
    n = after if cap <= 0 else min(after, cap)
    budget_capped = 0
    cap_clipped = 0
    if limit >= 0 and total > limit:
        _BUDGET_KEEP_STATE["capped"] += 1
        budget_capped = total - limit
    if cap > 0 and after > cap:
        _PREFETCH_STATE["capped"] += after - cap
        cap_clipped = after - cap
    if n >= total:
        # E13-1：入参可能是 dict.values() 视图，而下发段会在迭代中调用
        # prefetch_to_vram（内部会 pop 该域子映射）→ 视图必须在此快照成
        # list，否则「dict changed size during iteration」。传 list 时原样
        # 返回，与旧行为一致，不多付一次复制。
        return (pages if type(pages) is list else list(pages),
                budget_capped, cap_clipped)
    kept = _sort_by_last_used(pages)[:n]
    return kept, budget_capped, cap_clipped


def budget_stats() -> Dict[str, Any]:
    """预算桥接观测（供 /lmsl_sdk/status 消费）。"""
    view = _runtime_budget_view()
    out: Dict[str, Any] = {
        "enabled": os.environ.get("TDS_TAIJI_BUDGET", "on").strip().lower()
        not in ("0", "off", "false", "no", "disabled"),
        "capped": _BUDGET_KEEP_STATE["capped"],
        "degraded": _BUDGET_KEEP_STATE["degraded"],
        "throttle": dict(_BUDGET_THROTTLE_STATE),
    }
    if view is None:
        out["available"] = False
    else:
        out.update(view.as_dict())
    return out


def budget_view() -> Any:
    """当前运行时预算视图（无预算依据时返回 None）。"""
    return _runtime_budget_view()


def _get_taiji_planner() -> Any:
    """懒加载规划器单例；关闭开关或导入失败时返回 None（不抛异常）。"""
    global _PLANNER, _PLANNER_RESOLVED
    if _PLANNER_RESOLVED:
        return _PLANNER
    _PLANNER_RESOLVED = True
    if os.environ.get("TDS_TAIJI_PLAN", "on").strip().lower() in (
        "0", "off", "false", "no", "disabled",
    ):
        _PLANNER = None
        return None
    try:
        from .taiji_planner import get_taiji_planner
        _PLANNER = get_taiji_planner()
    except Exception:  # pragma: no cover - 旁路失败不影响主路径
        _PLANNER = None
    return _PLANNER


def _verdict_allows(plan: Any) -> bool:
    """推理器裁决是否允许预取；无推理结论时按上游计划放行（可回退）。"""
    try:
        verdict = getattr(plan, "verdict", None)
        if verdict is None:
            return True
        return bool(getattr(verdict, "allow_prefetch", True))
    except Exception:  # pragma: no cover
        return True


def _get_taiji_lunheng() -> Any:
    """懒加载论衡仲裁器；关闭开关或导入失败时返回 None（旁挂不阻塞）。"""
    global _LUNHENG, _LUNHENG_RESOLVED
    if _LUNHENG_RESOLVED:
        return _LUNHENG
    _LUNHENG_RESOLVED = True
    if os.environ.get("TDS_TAIJI_LUNHENG", "on").strip().lower() in (
        "0", "off", "false", "no", "disabled",
    ):
        _LUNHENG = None
        return None
    try:
        from .taiji_lunheng import get_taiji_lunheng
        _LUNHENG = get_taiji_lunheng()
    except Exception:  # pragma: no cover - 旁路失败不影响主路径
        _LUNHENG = None
    return _LUNHENG


def _lunheng_audit(plan: Any) -> None:
    """放行路径上的论衡旁挂：异步、失败无感、玄机关闭时零开销。"""
    try:
        arb = _get_taiji_lunheng()
        if arb is None:
            return
        arb.audit(plan, getattr(plan, "verdict", None))
        arb.collect()
    except Exception:  # pragma: no cover - 旁挂失败不影响调度
        pass


def taiji_plan_stats() -> Dict[str, Any]:
    """规划器运行时统计（供 /lmsl_sdk/status 与压测报告消费）。"""
    planner = _get_taiji_planner()
    if planner is None:
        return {"enabled": False}
    try:
        out = {"enabled": True}
        out.update(planner.stats())
        out["budget"] = budget_stats()
        out["plan_throttle"] = dict(_PLAN_THROTTLE_STATE)
        out["prefetch_window"] = prefetch_stats()
        arb = _get_taiji_lunheng()
        if arb is not None:
            out["lunheng"] = arb.stats()
        return out
    except Exception:  # pragma: no cover
        return {"enabled": False}


def _cuda_safe_sync() -> None:
    """流序同步，把 cudaMallocAsync 的异步错误转成可捕获异常。

    ComfyUI --cuda-malloc 下（PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync），
    显存块的归还/复用是流序的；若此前有未决的非法访问或未完成搬运，
    torch.cuda.synchronize() 会抛 RuntimeError。此处捕获并置 _BUDGET_FAILED，
    让上层降级为无预算模式，避免进程在 C++/驱动层无 traceback 硬崩
    （10/17 实机 256MiB 第 2 轮模型加载 6/12 步消失现场）。
    """
    global _BUDGET_FAILED
    if not (_has_torch() and torch.cuda.is_available()):
        return
    try:
        torch.cuda.synchronize()
    except Exception as exc:  # pragma: no cover - 驱动级错误路径
        LOG.error("[TDS-KV-PHASE2] CUDA 同步失败，预算联动降级为无预算模式: %r", exc)
        _BUDGET_FAILED = True

# --------------------------------------------------------------------------
# 固定 KV 检测（延迟导入，避免在测试阶段硬依赖 comfy）
# --------------------------------------------------------------------------

_FixedKV_class: Optional[type] = None


def _get_FixedKV_class() -> Optional[type]:
    global _FixedKV_class
    if _FixedKV_class is not None:
        return _FixedKV_class
    if _injected_host is not None:                 # 测试注入优先（按 KvHost 字段名约定）
        _FixedKV_class = getattr(_injected_host, "fixed_kv_cls", None)
        return _FixedKV_class
    try:
        from .host import get_host
        h = get_host()
    except Exception:
        h = None
    _FixedKV_class = getattr(h, "fixed_kv_cls", None) if h is not None else None
    return _FixedKV_class


def _is_fixed_kv(layer: Any) -> bool:
    cls = _get_FixedKV_class()
    return cls is not None and isinstance(layer, cls)


# --------------------------------------------------------------------------
# 页表结构
# --------------------------------------------------------------------------

@dataclass
class Page:
    """单个 KV 页，包含 token 偏移和页内状态。"""
    page_id: str                              # 唯一标识
    capacity_tokens: int                      # 页内 token 容量
    dtype_bytes: int                          # 每个 token 的字节数 (2*dim)
    device: str                               # GPU device 标签 (如 "cuda:0")
    offset: int                               # 页在 batch 中的 token 偏移
    layer_id: int                             # 所属层
    head_dim: int = 0                         # 注意力头维度
    num_kv_heads: int = 0                     # KV 头数
    domain: str = "qita"                      # 八卦域标签（太极页策略使用）
    is_in_vram: bool = True                   # 是否驻留显存
    last_used_step: int = 0                   # 最后使用步数
    access_count: int = 0                     # 访问计数 (用于 LRU)
    # E7-4 真实访问时间戳：record_access() 会把**所有**驻留页的 last_used_step
    # 刷成当前步（历史实现），导致距离恒为 0、淘汰顺序退化为"域序+计数"，
    # 真正的冷热信息被抹平——这是 E6 里同域前缀页仍被反复淘汰的直接原因。
    # hard_step 只在页被真实访问（get_or_create_page 命中/新建）时更新。
    hard_step: int = 0
    key_tensor: Optional[torch.Tensor] = None # 页内 key 张量 (batch, cap, heads, dim)
    value_tensor: Optional[torch.Tensor] = None # 页内 value 张量

    @property
    def memory_bytes(self) -> int:
        """计算页内存字节数：2 * head_dim * num_kv_heads * token_count。"""
        if self.head_dim and self.num_kv_heads:
            return 2 * self.head_dim * self.num_kv_heads * self.capacity_tokens
        return self.capacity_tokens * self.dtype_bytes

    def bind(self, key_master: "torch.Tensor", value_master: "torch.Tensor") -> None:
        """把本页绑定为母张量的切片视图（共享内存，非拷贝）。

        attention 内对 KV 的原位 scatter_/copy_ 会直接落到母张量对应区间，
        因此母张量必须与页视图共享存储。
        """
        start = self.offset
        end = self.offset + self.capacity_tokens
        self.key_tensor = key_master[:, start:end]
        self.value_tensor = value_master[:, start:end]
        self.is_in_vram = True

    def unbind_to_cpu(self) -> None:
        """脱离母张量视图，落成独立的 CPU 副本（真实搬运，母张量方可被释放）。

        必须**同步**完成 D2H 拷贝：调用方紧接着释放母张量，其显存块可能被后续
        分配（例如另一层的 allocate_master）立即复用；若拷贝仍在异步队列中，
        副本会读到已被覆写的显存，造成该层 KV 静默丢失（实测仅首层复现）。
        卸载属慢路径，正确性优先于微小延迟。
        """
        if self.key_tensor is not None:
            self.key_tensor = self.key_tensor.detach().to("cpu").clone()
        if self.value_tensor is not None:
            self.value_tensor = self.value_tensor.detach().to("cpu").clone()
        self.is_in_vram = False


@dataclass
class PageTable:
    """页面索引表 + 换入换出缓存。"""
    capacity_tokens: int                      # 总 token 容量
    page_size_tokens: int                     # 页大小 (tokens)
    page_size_bytes: int                      # 页大小 (bytes)
    pages: OrderedDict[str, Page] = field(default_factory=OrderedDict)
    ram_buffer: OrderedDict[str, Page] = field(default_factory=OrderedDict)
    # E9-5：RAM 驻留页的 offset 索引，与 ram_buffer 严格同步、增量维护。
    # 预取收窄（page_rule）每层每步都要问一句「本层这些 offset 哪些还驻留 RAM」，
    # 原实现为此在每层重建一次全表 offset 集合（O(N) / 层 / 步）；改查本索引即 O(1)。
    # 一致性靠双保险：写入点就地增删 + 使用处校验 len(索引) == len(ram_buffer)，
    # 一旦不等（外部代码直接改 ram_buffer、或同 offset 多页 id）就整体重建，
    # 只退化成原来的全表成本，绝不改变判定结果。
    _ram_offsets: set = field(default_factory=set, repr=False)
    # E9-6：RAM 页按域二级索引 {domain: {offset: Page}}。子映射的插入序与
    # ram_buffer 同源（同一换入/换出事件），故取任一域的子映射即得候选页，
    # 且域内相对顺序与「遍历 ram_buffer 后过滤本域」完全一致。
    _ram_by_dom: dict = field(default_factory=dict, repr=False)
    layer: int = -1                           # 所属层
    dtype: str = ""                           # 数据类型
    device: str = ""                          # 设备标签
    batch: int = 0                            # 批量大小
    head_dim: int = 0                         # 注意力头维度
    num_kv_heads: int = 0                     # KV 头数

    # --- 与 FixedKV 对齐的全局状态 ---
    _token_count: int = 0                     # 该层已处理的 token 总数
    position_tensor: Optional[torch.Tensor] = None  # (batch,) int64
    seqlen_tensor: Optional[torch.Tensor] = None    # (batch,) int32

    # --- 母张量：对外暴露给 attention 的完整连续 KV ---
    key_tensor: Optional[torch.Tensor] = None    # (batch, capacity, heads, dim)
    value_tensor: Optional[torch.Tensor] = None  # (batch, capacity, heads, dim)

    @property
    def total_pages(self) -> int:
        return (self.capacity_tokens + self.page_size_tokens - 1) // self.page_size_tokens

    def _page_id(self, idx: int) -> str:
        return f"layer{self.layer}_p{idx}"

    def get_page(self, token_idx: int) -> Optional[Page]:
        """根据 token 索引找到对应页。"""
        page_idx = token_idx // self.page_size_tokens
        page_id = self._page_id(page_idx)
        return self.pages.get(page_id)

    def get_or_create_page(self, token_idx: int, domain_hint: Optional[str] = None) -> Page:
        """获取或创建页（懒分配）。

        domain_hint: 从 prompt 推断的域，优先使用；回退到 _ACTIVE_DOMAIN。
        """
        page_idx = token_idx // self.page_size_tokens
        page_id = self._page_id(page_idx)
        domain = domain_hint or (_ACTIVE_DOMAIN or _TAIJI_LAYER_DOMAIN)
        if page_id not in self.pages:
            offset = page_idx * self.page_size_tokens
            page = Page(
                page_id=page_id,
                capacity_tokens=min(
                    self.page_size_tokens,
                    self.capacity_tokens - offset),
                dtype_bytes=self.page_size_bytes,
                device=self.device,
                offset=offset,
                layer_id=self.layer,
                head_dim=self.head_dim,
                num_kv_heads=self.num_kv_heads,
                domain=domain,
                is_in_vram=True,
                last_used_step=_current_step,
                hard_step=_current_step,
            )
            self.pages[page_id] = page
            LOG.debug("[TDS-KV-PAGE] 创建页 %s (偏移=%d, 域=%s)",
                      page_id, offset, domain)
        else:
            page = self.pages[page_id]
            page.domain = domain
            # E7-4：真实访问才刷新 hard_step（record_access 的全量刷新不参与淘汰排序）
            page.hard_step = _current_step
        return page

    def evict_to_ram(self, page: Page) -> None:
        """将页换出到 RAM 缓冲区（真实张量搬运）。

        页从母张量视图脱离为独立 CPU 副本，母张量对应区间不再被该页引用，
        因此当整层全部换出后母张量可被安全释放，实现真实显存回收。
        """
        if page.page_id in self.pages:
            del self.pages[page.page_id]
        if page.page_id not in self.ram_buffer:
            self.ram_buffer[page.page_id] = page
        self._ram_offsets.add(page.offset)
        # E9-6：按域维护 RAM 页索引（插入序与 ram_buffer 同源，域内相对序一致），
        # 使预取候选构建从「遍历全层 RAM 逐页比 domain」降为「取本域子映射」。
        self._ram_by_dom.setdefault(page.domain, {})[page.offset] = page
        page.unbind_to_cpu()

        LOG.info("[TDS-KV-PAGE] 换出页 %s -> RAM (设备=%s)",
                 page.page_id, page.device)

    def prefetch_to_vram(self, page: Page) -> bool:
        """将页换入显存（真实张量搬运）。返回是否成功。

        优先复用 RAM 缓冲区中的同一 Page 对象，以保留其
        last_used_step / access_count 等热度元数据。
        """
        if page.page_id in self.pages:
            page.is_in_vram = True
            return True

        # 命中 RAM 缓冲区：复用原对象，保留热度元数据
        src = self.ram_buffer.pop(page.page_id, None)
        if src is not None:
            self._ram_offsets.discard(src.offset)
            _dm = self._ram_by_dom.get(src.domain)
            if _dm is not None:
                _dm.pop(src.offset, None)
                if not _dm:
                    self._ram_by_dom.pop(src.domain, None)
            # 真实搬运：把 CPU 页数据写回母张量对应切片，并重新绑定为视图
            if self.key_tensor is not None and src.key_tensor is not None:
                start = src.offset
                end = src.offset + src.capacity_tokens
                self.key_tensor[:, start:end].copy_(
                    src.key_tensor.to(self.device, non_blocking=True))
                self.value_tensor[:, start:end].copy_(
                    src.value_tensor.to(self.device, non_blocking=True))
                src.bind(self.key_tensor, self.value_tensor)
            else:
                src.is_in_vram = True
            self.pages[src.page_id] = src
            # E13-2：逐页明细日志按需取 —— Logger.debug 即使关闭也要付一次
            # 方法调用与参数签名检查（实测 0.32us/篇），先判级别再进调用
            # （isEnabledFor 0.21us），关闭态单篇净省约 0.11~0.24us。
            if LOG.isEnabledFor(logging.DEBUG):
                LOG.debug("[TDS-KV-PAGE] 换入页 %s <- RAM", src.page_id)
            return True

        # 未命中：以调用方传入的页对象重建
        self.pages[page.page_id] = page
        if self.key_tensor is not None and page.key_tensor is not None:
            page.bind(self.key_tensor, self.value_tensor)
        else:
            page.is_in_vram = True
        if LOG.isEnabledFor(logging.DEBUG):
            LOG.debug("[TDS-KV-PAGE] 换入页 %s (RAM 未命中)", page.page_id)
        return True

    def evict_lru_page(self, _ctx: Optional[Dict[str, Any]] = None) -> Optional[Page]:
        """从页面表中淘汰一个页（统一页级淘汰入口）。

        - TDS_KV_POLICY=taiji：走太极页决策（两仪×八卦域序，见 _evict_taiji_page）
        - 否则：传统 LRU（last_used_step 最小，并列 access_count 小者先淘汰）

        _ctx: 批量淘汰上下文缓存（含 order_idx/median），由 evict_pages_to_budget
        预计算后传入，避免同批淘汰内反复重建序字典与重排求中位数；None 时按
        单页淘汰路径自行计算（行为完全一致）。
        """
        if not self.pages:
            return None

        if taiji_enabled() and _taiji_policy is not None:
            victim = self._evict_taiji_page(_ctx)
        else:
            victim = min(
                self.pages.values(),
                key=lambda p: (p.last_used_step, p.access_count))

        self.evict_to_ram(victim)
        return victim

    def _evict_taiji_page(self, _ctx: Optional[Dict[str, Any]] = None) -> Optional[Page]:
        """紫梅页级淘汰：命宫保护 × 主辅星 × 两仪阴阳 × 动态卦象域序 × 热度。

        排序键（值越小越先淘汰）：
            1) 命宫软保护：非命宫域(0) 先于 命宫域(1) —— 当前活跃域页最后动。
               （必须置于首位：decode 后期当前域页也会转阴，若阴阳优先会
                把刚新建的命宫页当作冷页优先淘汰，造成"新建即淘汰"抖振。）
            2) 主辅星：辅星(0) 先于 主星(1) —— 低频页可杀，高频页保活
            3) 两仪：阴页(0) 先于 阳页(1) —— 距离 > 域保活步数者为阴
            4) 动态卦象域序：命宫五行生克驱动的紫梅序（梅花易数动态卦象）
            5) 热度：last_used_step 越久未用先淘汰；并列 access_count 小者先
        软保护保证极端预算下仍有 victim 可选（防卡脖子），
        命宫"永不整层卸载"的硬保护在层间调度 taiji_select_evict_layers 执行。

        _ctx: 批量淘汰上下文（含 order_idx/median），由 evict_pages_to_budget
        预计算传入；None 时按单页淘汰路径自行计算（行为完全一致）。
        """
        step = _current_step
        ming = active_domain()
        # E12：九宫页律优先（默认关）。给出候选 victim 就直接采用，否则回落紫梅域序。
        if page_rule_enabled():
            _rv = self._evict_by_page_rule()
            if _rv is not None:
                return _rv
        if _ctx is not None:
            order_idx, median = _ctx["order_idx"], _ctx["median"]
        else:
            if _HAS_ZIMEI:
                order_idx = {d: i for i, d in enumerate(zimei_evict_order(ming))}
            else:
                order_idx = {d: i for i, d in enumerate(_taiji_policy.cfg.evict_order)}
            # 域内访问计数中位数：主辅星分界（紫微斗数：主星掌吉凶，驻留；辅星佐助，可杀）
            counts = sorted(p.access_count for p in self.pages.values())
            median = float(counts[len(counts) // 2]) if counts else None
        dom_default = len(order_idx)
        true_recency = _TAIJI_TRUE_RECENCY

        def key(p: Page):
            ming_w = 0 if p.domain != ming else 1
            star_w = 0
            if _HAS_ZIMEI and classify_star(p.access_count, median) == "zhu":
                star_w = 1
            # E7-4：优先用真实访问时间戳判断冷热；record_access 的全量刷新会让
            # last_used_step 失去区分度（所有页都等于当前步），使淘汰退化为域序。
            if true_recency:
                recency = p.hard_step or p.last_used_step
            else:
                recency = p.last_used_step
            distance = step - recency if step else 0
            tag = 0 if distance > _taiji_policy.keep_steps_of(p.domain) else 1
            dom_w = order_idx.get(p.domain, dom_default)
            return (ming_w, star_w, tag, dom_w, recency, p.access_count)

        return min(self.pages.values(), key=key)

    def _evict_by_page_rule(self) -> Optional[Page]:
        """E12：按九宫页律给出的淘汰序取本层第一个可淘汰页。

        页律给出的序以 offset 为身份（跨层一致），这里映射回本层页；
        只挑**当前驻留显存**的页。返回 None 表示本层无可淘汰页，调用方回落紫梅。

        E9-4：序不再由 decide 的全表 ``evict_order`` 逐条试探，而是取结构级
        缓存的宫位（``_page_rule_gong_map``，与步号无关，可跨步复用）后，在
        本层 in_vram 页里按 (宫序, hard_step, access_count) 取最小者。与
        「全表排序后第一个 in_vram 页」严格等价：淘汰序是全序键，跳过非
        in_vram 页不改变剩余元素的相对次序。收益：每步不再重算一次全表密度
        （实测 280us/步），逐层只付一次本层过滤。
        """
        _by_pid, by_off, seq = _page_rule_gong_map(self, _PLAN_GLOBAL.get("plan"))
        if not by_off:
            return None
        ps = self.page_size_tokens or 0
        if ps <= 0:
            return None
        # 两趟筛选：先按宫序（6 档）取出最该淘汰的那一档，再在该档内比
        # (hard_step, access_count)。等价于全序键比较，但每页只做一次整数比较，
        # 避免每页构造三元组（本层 32 页，24 层/步）。
        # 宫序随 seq 与页表同序给出，逐项校验 offset 对齐；一旦漂移即回落
        # 到哈希查宫位的保守路径，绝不用错位宫序做破坏性决策。
        best_rank = 99
        pool: List[Page] = []
        if seq is not None and len(seq) == len(self.pages):
            for page, pair in zip(self.pages.values(), seq):
                if page.offset != pair[0]:
                    return None
                if not page.is_in_vram:
                    continue
                r = pair[1]
                if r < best_rank:
                    best_rank = r
                    pool = [page]
                elif r == best_rank:
                    pool.append(page)
        else:
            rank = _PAGE_EVICT_RANK
            for page in self.pages.values():
                if not page.is_in_vram:
                    continue
                g = by_off.get(page.offset)
                if g is None:
                    return None
                r = rank.get(g, 5)
                if r < best_rank:
                    best_rank = r
                    pool = [page]
                elif r == best_rank:
                    pool.append(page)
        if not pool:
            return None
        if len(pool) == 1:
            return pool[0]
        best = pool[0]
        best_key = (best.hard_step or 0, best.access_count or 0)
        for page in pool[1:]:
            k = (page.hard_step or 0, page.access_count or 0)
            if k < best_key:
                best_key = k
                best = page
        return best

    def _prepare_tensors(self, dtype_name: str, device_str: str) -> None:
        """初始化与 FixedKV 对齐的 position/seqlen 张量。

        真实 FixedKV 中 position 为 int64、seqlen 为 int32，形状均为 (batch,)。
        """
        if self.position_tensor is None:
            self.position_tensor = torch.zeros(self.batch, dtype=torch.int64, device=device_str)
        if self.seqlen_tensor is None:
            self.seqlen_tensor = torch.zeros(self.batch, dtype=torch.int32, device=device_str)

    def _kv_shape(self) -> tuple:
        return (self.batch, self.capacity_tokens, self.num_kv_heads, self.head_dim)

    def allocate_master(self, dtype_name: str) -> None:
        """分配该层完整 KV 母张量（FixedKV 契约形状 (batch, capacity, heads, dim)）。"""
        dtype = _dtype_from_name(dtype_name)
        if self.key_tensor is None:
            self.key_tensor = torch.zeros(self._kv_shape(), dtype=dtype, device=self.device)
        if self.value_tensor is None:
            self.value_tensor = torch.zeros(self._kv_shape(), dtype=dtype, device=self.device)

    def attach_master(self, key_master, value_master,
                      position_tensor=None, seqlen_tensor=None) -> bool:
        """接管宿主已分配的母张量（不重新分配），并把页视图绑到其上。

        宿主 fixed_kv 分支在 init_kv_cache 里已经分配了完整连续的 KV 母张量
        （形状 (batch, capacity, heads, dim)）。分页层若再走 allocate_master
        就会把同一份 KV 分配两遍，显存峰值翻倍（实测 2.0x），直接抵消
        "同等显存承载更多上下文"的收益，并在大容量下先于原生 OOM。

        因此包装器必须接管宿主母张量，使分页层与原生共用同一份存储：
        页视图是母张量的切片视图，attention 的原位写入照旧落到母张量。

        形状不匹配（例如非 flash 分支的 (batch, heads, capacity, dim)）时
        返回 False，由调用方原样透传宿主结果，绝不半包装。
        """
        if key_master is None or value_master is None:
            return False
        want = self._kv_shape()
        if tuple(key_master.shape) != want or tuple(value_master.shape) != want:
            LOG.debug("[TDS-KV-PAGE] 母张量形状不匹配 %s != %s，透传原生",
                      tuple(key_master.shape), want)
            return False
        self.key_tensor = key_master
        self.value_tensor = value_master
        if position_tensor is not None:
            self.position_tensor = position_tensor
        if seqlen_tensor is not None:
            self.seqlen_tensor = seqlen_tensor
        self.ensure_pages_bound()
        return True

    def ensure_pages_bound(self) -> None:
        """确保所有页存在并绑定为母张量切片视图。"""
        for i in range(self.total_pages):
            pid = self._page_id(i)
            if pid not in self.pages and pid not in self.ram_buffer:
                self.get_or_create_page(i * self.page_size_tokens)
        for page in self.pages.values():
            page.bind(self.key_tensor, self.value_tensor)

    def restore(self, dtype_name: str) -> None:
        """装载整层：分配母张量 -> 把 RAM 中的页搬回 -> 补齐并绑定剩余页。"""
        self.allocate_master(dtype_name)
        for pid in list(self.ram_buffer.keys()):
            self.prefetch_to_vram(self.ram_buffer[pid])
        self.ensure_pages_bound()

    def _prepare_pages(self, dtype_name: str) -> None:
        """兼容入口：装载整层母张量与页视图。"""
        self.restore(dtype_name)


# --------------------------------------------------------------------------
# PageCache: 包装层（替换 FixedKV）
# --------------------------------------------------------------------------

class PageCache:
    """页缓存包装器，替换 FixedKV。

    必须有 .key / .value / .index 属性以兼容 FixedKV 接口。
    实际数据由 PageTable 管理。
    """
    __slots__ = ("_page_table", "_device", "_dtype", "_layer_id", "_capacity",
                 "_key_tensor", "_value_tensor", "_index_int",
                 "_position_dirty", "_value_dirty", "_l3b_auto", "__weakref__")

    def __init__(self, page_table: PageTable):
        self._page_table = page_table
        self._device = page_table.device
        self._dtype = page_table.dtype
        self._layer_id = page_table.layer
        self._capacity = page_table.capacity_tokens
        self._index_int = 0
        self._key_tensor = None
        self._value_tensor = None
        self._position_dirty = True
        self._value_dirty = True
        # L3-b 自动桥接：本轮首次 prepare 前尝试用归档+L2 证据把起点前置到可复用前缀
        self._l3b_auto = False

    @property
    def key(self) -> torch.Tensor:
        """返回该层完整连续 KV 母张量（FixedKV 契约）。

        必须是稳定对象且完整：attention 内部会对 key 做原位 scatter_ 并整块
        送入 flash_attention_decode，任何“临时拼接”都会导致写入丢失。
        若母张量已被整层卸载，此处作为安全网自动重新装载。
        """
        pt = self._page_table
        if pt.key_tensor is None:
            pt.restore(self._dtype)
        return pt.key_tensor

    @property
    def value(self) -> torch.Tensor:
        """返回该层完整连续 V 母张量，语义同 key。"""
        pt = self._page_table
        if pt.value_tensor is None:
            pt.restore(self._dtype)
        return pt.value_tensor

    @property
    def index(self) -> int:
        """索引：该层已处理的 token 总数（int，与 FixedKV.index 同类型）。"""
        return self._index_int

    @property
    def position(self) -> torch.Tensor:
        """下一个 token 的位置（与 FixedKV.position 同形状：(batch,) int64）。

        必须返回**持久张量**：真实 attention 会取其 view/expand 作为
        scatter_ 的目标索引，若每次访问返回新建临时张量，位置推进即失效。
        """
        pt = self._page_table
        if pt.position_tensor is None:
            pt._prepare_tensors(self._dtype, self._device)
        return pt.position_tensor

    @property
    def seqlen(self) -> torch.Tensor:
        """总序列长度（与 FixedKV.seqlen 同形状：(batch,) int32），同样必须持久。"""
        pt = self._page_table
        if pt.seqlen_tensor is None:
            pt._prepare_tensors(self._dtype, self._device)
        return pt.seqlen_tensor

    @property
    def device(self) -> str:
        return self._device

    @property
    def capacity_tokens(self) -> int:
        return self._capacity

    @property
    def is_fixed_kv(self) -> bool:
        return False  # PageCache 模式

    def arm_prefix_offset(self) -> bool:
        """标记本轮允许自动前缀偏移（由宿主包装器在新建缓存时调用）。

        低精度（bf16 / fp16）路径默认不上膛：真权重实测显示该精度下续算与
        全量 prefill 不等价，偏移会改变生成文本。需要强行开启时把
        ``TDS_KV_PREFIX_OFFSET_DENY_DTYPE`` 设为空串或 ``none``。
        """
        if not _l3b_auto_enabled():
            return False
        if not _l3b_dtype_allows_offset(self):
            return False
        self._l3b_auto = True
        return True

    def _l3b_consume_auto(self) -> Optional[int]:
        """一次性消费自动偏移标记，返回可跳过的前缀 token 数（不放行返回 None）。"""
        self._l3b_auto = False
        if not _l3b_dtype_allows_offset(self):
            return None
        mod = _l3b_offset()
        if mod is None:
            return None
        layer = self._layer_id
        try:
            req = mod.prefix_reuse_tokens(layer)
            if req <= 0:
                return None
            decision = mod.resolve_prefix_offset(layer, req, table=self._page_table)
        except Exception:      # pragma: no cover - 判定失败一律回退全量
            return None
        if not getattr(decision, "apply", False):
            return None
        LOG.info("[TDS-KV-L3B] 自动前缀偏移 layer=%s %s", layer, decision.describe())
        return int(decision.resolved)

    def prepare(self, num_tokens: int, start: Optional[int] = None) -> None:
        """prepare 钩子，严格对齐 FixedKV 语义：

            position.copy_(seqlen); seqlen.add_(num_tokens)

        注意：prepare 不推进 index（index 只由 advance 推进），二者语义不同，
        若在 prepare 里同时加 index 会造成 index 翻倍、KV 写入位置错乱。
        同时作为层进入钩子，预换入本层所需的页（在 CUDA capture 区外完成）。

        L3-b（``start`` 非空时生效）：跨轮归档命中、且 L2 EXACT 证据经交叉验证
        通过时，把 position 从命中点 ``start`` 起算、seqlen 只累计增量 token，
        从而只 prefill 增量段；判定不通过一律回退原有全量路径（position←seqlen、
        seqlen+=num_tokens），正确性优先。
        """
        pt = self._page_table
        t_prep = time.perf_counter_ns() if _PROFILE_ON else 0
        if start is None and self._l3b_auto:
            # 宿主只传 num_tokens（FixedKV 契约），轮首由本层自行判定能否跳前缀
            start = self._l3b_consume_auto()
        if start is not None and (pt.position_tensor is None or pt.seqlen_tensor is None):
            # 偏移路径必须落 position/seqlen，宿主尚未绑定时按 FixedKV 契约补张量
            pt._prepare_tensors(self._dtype, pt.device)
        if not _l3b_apply_offset(self, num_tokens, start):
            # position.copy_(seqlen)
            if pt.position_tensor is not None and pt.seqlen_tensor is not None:
                pt.position_tensor.copy_(pt.seqlen_tensor)
            # seqlen.add_(num_tokens)
            if pt.seqlen_tensor is not None:
                pt.seqlen_tensor.add_(num_tokens)

        # 层进入钩子：确保本层母张量与所需页驻留 VRAM
        if pt.key_tensor is None:
            pt.restore(self._dtype)
        t_page = time.perf_counter_ns() if _PROFILE_ON else 0
        self._prefetch_needed_pages(num_tokens)
        _prof_add("prefetch_pages", t_page)

        # 每层进入即记一次访问（供 LRU 与 Phase3 域序列学习）
        t_acc = time.perf_counter_ns() if _PROFILE_ON else 0
        self.record_access()
        _prof_add("record_access", t_acc)

        # 预算淘汰联动（Phase3 预判联动层调度）：当前层豁免，其余按
        # 策略淘汰至预算内。取代"页级预取"成为预测域页的保护手段——
        # 宿主跨轮丢弃缓存导致无页可预取，预测域页的保护只能靠"不淘汰"。
        self._evict_to_budget()

        self._position_dirty = True
        self._value_dirty = True
        _prof_add("prepare_total", t_prep)

    def _evict_to_budget(self) -> None:
        """预算淘汰联动：占用超预算时按策略淘汰，保护当前层与预测域层。

        仅在设置了 TDS_KV_BUDGET_MB 或 TDS_KV_BUDGET_AUTO 时生效；未设置
        预算时保持原有（全驻留 + 页级 LRU 自然淘汰）行为，零回归。

        档位解析（Phase2 必修：固定档改自适应）：
          - TDS_KV_BUDGET_AUTO=<比例>（如 0.35 = 总 KV 全驻留规模的 35%）：
            按当前模型层数/头数/维度估算总 KV 字节后等比缩放，避免
            192/256 固定 MiB 在 7B 文本编码器上压力比失控（10/17 实测）。
          - TDS_KV_BUDGET_MB=<MiB>：固定字节预算（压测 / 兼容旧行为）。

        CUDA 错误降级：淘汰释放路径若触发 cudaMallocAsync 异步错误，
        置 _BUDGET_FAILED 并立即降级为无预算模式，绝不重试。
        """
        global _BUDGET_FAILED
        if _BUDGET_FAILED:
            return
        budget = _resolve_budget_bytes()
        if budget <= 0:
            return
        # E5-1 节流：预算字节解析走缓存；页级检查间隔内不再重复全表扫描。
        # 新页只在 token 跨页边界时产生，超支也只随 token 推进累积，故按页粒度
        # 检查与逐 prepare 检查等价，而扫描次数降为 1/页跨度（E4-B 为 24 层 ×
        # 每步全表扫描，占 taiji 相对 lru 劣化的一部分）。
        pt = self._page_table
        interval = _budget_check_interval(pt)
        if interval > 0:
            tokens = int(getattr(pt, "_token_count", 0) or 0)
            last = _EVICT_LAST_TOKEN.get(self._layer_id)
            if last is not None and 0 <= tokens - last < interval:
                _BUDGET_THROTTLE_STATE["skipped"] += 1
                return
            _EVICT_LAST_TOKEN[self._layer_id] = tokens
        _BUDGET_THROTTLE_STATE["checked"] += 1
        try:
            stats = evict_pages_to_budget(budget, protect_layer=self._layer_id)
            if stats["evicted_pages"]:
                _BUDGET_THROTTLE_STATE["evicted"] += stats["evicted_pages"]
                LOG.info("[TDS-KV-PHASE2] 预算淘汰联动 layer=%d: evicted=%d freed=%d bytes",
                         self._layer_id, stats["evicted_pages"], stats["freed_bytes"])
        except Exception as exc:  # pragma: no cover - CUDA 错误路径
            LOG.error("[TDS-KV-PHASE2] 预算淘汰异常，降级为无预算模式: %r", exc)
            _BUDGET_FAILED = True

    def advance(self, num_tokens: int) -> None:
        """advance 钩子：index += num_tokens（唯一推进 index 的位置）。"""
        self._index_int += num_tokens
        self._page_table._token_count += num_tokens

    @property
    def vram_bytes(self) -> int:
        """该层当前实际驻留的显存字节数（母张量已卸载时为 0）。"""
        pt = self._page_table
        if pt.key_tensor is None:
            return 0
        return pt.key_tensor.numel() * pt.key_tensor.element_size() * 2

    def release_vram(self) -> int:
        """整层卸载：把所有页落成 CPU 副本并释放母张量，返回回收的字节数。

        搬运以层为原子单位——层内任一页被换出后，母张量对该区间已无引用，
        故必须整层释放才能真实回收显存；这是唯一能真正省下显存的粒度。
        必须在 CUDA graph capture 区外调用。
        """
        pt = self._page_table
        freed = self.vram_bytes
        for page in list(pt.pages.values()):
            pt.evict_to_ram(page)
        # 兜底同步：确认所有 D2H 搬运已落地，再归还母张量显存。
        # cudaMallocAsync 下必须流序同步，否则归还的块可能被复用，
        # 与未完成的搬运/计算产生 use-after-free（256MiB 硬崩溃根因）。
        if freed and torch.cuda.is_available():
            _cuda_safe_sync()
        pt.key_tensor = None
        pt.value_tensor = None
        LOG.info("[TDS-KV-PAGE] 整层卸载 layer=%d, 回收 %d bytes", self._layer_id, freed)
        return freed

    def restore_vram(self) -> None:
        """整层装载：重新分配母张量并把 RAM 中的页数据搬回。"""
        self._page_table.restore(self._dtype)

    def _plan_throttled(self, planner: Any, last_domain: str,
                        budget_view: Any, budget_ready: bool) -> Any:
        """E5-5b：按间隔复用计划，返回 (plan, reused)。

        - 域切换 → 立即重算（域是预测的前提，复用会串味）
        - 有反馈样本（预测器已被验证）→ 每次重算，保持响应性
        - 冷启动（无样本）→ 每 TDS_TAIJI_PLAN_INTERVAL 次重算（默认 8）
        """
        # E7-3 门控：预测器未立信 → 整条预取链路降级为 LRU 语义。
        # 返回 (None, True) 让调用方既不做预测域预取、也不落到基线预判分支，
        # 页级调度仍由 taiji_policy 决定（E6 收益来自该处，不受影响）。
        if _step_view(planner, "gated"):
            _GATE_STATE["gated_steps"] += 1
            _PLAN_CACHE.pop(self._layer_id, None)
            return None, True

        t0 = time.perf_counter_ns() if _PROFILE_ON else 0
        interval = _plan_interval_cached(planner)
        cached = _PLAN_CACHE.get(self._layer_id)
        if cached is not None:
            c_domain, c_plan, c_age = cached
            if c_domain == last_domain and c_age + 1 < interval:
                _PLAN_CACHE[self._layer_id] = (c_domain, c_plan, c_age + 1)
                _prof_add("plan_throttle", t0)
                return c_plan, True

        # E7-1 单步全局复用：plan 的输入全是全局量，同一步内各层结论必然一致，
        # 直接共享同一对象，避免 24 层重复 plan + 裁决（1.8ms/step → ~0.08ms/step）。
        # E8-4：key 的输入（压力比/预算视图）也是全局量，按 (步, 域) 缓存一次，
        # 避免 24 层各自重算 _pressure_ratio（含全表签名）与预算视图。
        _kc = _PLAN_KEY_CACHE
        if _kc["step"] != _current_step:
            _kc["step"] = _current_step
            _kc["entries"].clear()
        _ent = _kc["entries"].get(last_domain)
        if _ent is None:
            ratio = _pressure_ratio()
            t_budget = budget_view.tokens_budget if budget_ready else None
            t_used = budget_view.used_tokens if budget_ready else None
            _ent = ((last_domain, _current_step, round(ratio, 3), t_budget, t_used),
                    ratio, t_budget, t_used)
            _kc["entries"][last_domain] = _ent
        key, ratio, t_budget, t_used = _ent
        if _PLAN_GLOBAL["key"] == key:
            plan = _PLAN_GLOBAL["plan"]
            _PLAN_GLOBAL["global_hits"] += 1
            _PLAN_CACHE[self._layer_id] = (last_domain, plan, 0)
            _prof_add("plan_throttle", t0)
            return plan, True
        t_plan = time.perf_counter_ns() if _PROFILE_ON else 0
        try:
            plan = planner.plan(
                last_domain, ratio, protected=["qian"],
                token_budget=t_budget,
                used_tokens=t_used,
            )
        except Exception:  # pragma: no cover - 规划失败一律回退基线
            plan = None
        _prof_add("plan_call", t_plan)
        _PLAN_GLOBAL["key"] = key
        _PLAN_GLOBAL["plan"] = plan
        _PLAN_GLOBAL["step"] = _current_step
        _PLAN_GLOBAL["global_misses"] += 1
        _PLAN_CACHE[self._layer_id] = (last_domain, plan, 0)
        _prof_add("plan_throttle", t0)
        return plan, False

    def _prefetch_needed_pages(self, num_tokens: int) -> None:
        """层进入时预换入本层所需的页（安全网，正常路径在 capture 区外完成）。

        引入 TBP 预读决策：先无条件换入本层即将消费的页（保正确性），
        再对 RAM 中所有距离在保活窗口前沿的阳页提前预取（TBP 工作流感知预调度），
        最后基于访问序列预判，将预测域页提前驻留（Phase 3 访问序列学习）。
        """
        if num_tokens <= 0:
            return
        t_head = time.perf_counter_ns() if _PROFILE_ON else 0
        pt = self._page_table

        start_token = pt._token_count
        end_token = pt._token_count + num_tokens
        start_page = start_token // pt.page_size_tokens
        end_page = (end_token - 1) // pt.page_size_tokens

        for i in range(start_page, end_page + 1):
            pid = pt._page_id(i)
            if pid in pt.ram_buffer:
                pt.prefetch_to_vram(pt.ram_buffer[pid])
        if _PROFILE_ON:
            _prof_add("page_warm", t_head)

        # TBP 预读决策：对距离在保活窗口前沿的页提前驻留
        # 四象压力门控：紧张预算下收窄/禁用预取，避免挤占本层消费页
        # E5-2 窗口收敛：只扫保活窗口内的页，且单次预取量设上限——
        # E4-B 实测无窗口时每层每步遍历全部 RAM 页（6166 次/轮无效搬运，命中率 0），
        # 冷页（距离 > TDS_KV_PREFETCH_WINDOW）对当步无收益，只剩换入换出成本。
        # E7-3：门控命中（预测器未立信）时整段扫描跳过——E6 实测该链路命中率 0，
        # 每步 24 层全表扫描换不来任何命中，是纯开销。
        planner = _get_taiji_planner()
        gated = False
        cap: Optional[int] = None
        # E11-2：单次预取上限是「当前步的全局量」（_prefetch_max 内含 env 读 +
        # int 解析，实测 1.72us/次），改由步级视图取一次，窗口段与候选裁断共用；
        # 同一步内 24 层不再各解析一次。taiji_enabled 是纯内存判断（0.11us），
        # 走缓存反而更慢（0.57us），保持直读。
        if planner is not None:
            gated = _step_view(planner, "gated")
            cap = _step_view(planner, "cap")
        if taiji_enabled() and _taiji_policy is not None and not gated:
            pressure = _step_view(planner, "pressure")
            window = _step_view(planner, "window")
            candidates: List[Any] = []
            # E8-3：域切换复位退避；连续空扫描后按 2/4 步跳扫，避免无候选时空转
            _dom = _ACTIVE_DOMAIN or ""
            if _dom != _WINDOW_STATE["domain"]:
                _WINDOW_STATE.update({"empty": 0, "stride": 1, "next_step": 0, "domain": _dom})
            if _current_step < int(_WINDOW_STATE["next_step"]):
                _WINDOW_STATE["skipped"] += 1
            else:
                _PREFETCH_STATE["scanned"] += len(pt.ram_buffer)
                t_scan = time.perf_counter_ns() if _PROFILE_ON else 0
                for pid, page in pt.ram_buffer.items():
                    distance = _current_step - page.last_used_step
                    if window and distance > window:
                        _PREFETCH_STATE["skipped_cold"] += 1
                        continue
                    if _taiji_policy.should_prefetch(page.domain, distance, pressure):
                        candidates.append((distance, pid, page))
                if cap and len(candidates) > cap:
                    candidates.sort(key=lambda x: (x[0], x[1]))
                    _PREFETCH_STATE["capped"] += len(candidates) - cap
                    candidates = candidates[:cap]
                for _dist, _pid, page in candidates:
                    pt.prefetch_to_vram(page)
                    _PREFETCH_STATE["prefetched"] += 1
                if candidates:
                    _WINDOW_STATE.update({"empty": 0, "stride": 1})
                else:
                    _WINDOW_STATE["empty"] += 1
                    _WINDOW_STATE["stride"] = 4 if _WINDOW_STATE["empty"] >= 2 else 2
                _WINDOW_STATE["next_step"] = _current_step + int(_WINDOW_STATE["stride"])
                if _PROFILE_ON:
                    _prof_add("window_scan", t_scan)

        # Phase 3：访问序列预判预取（TDS_KV_PREDICT=off 可关闭，用于对照实验）
        # 优先走太极规划器（预测 × 四象门控 × 预算）；未就绪时回退 domain_predictor 基线
        last_domain = _ACTIVE_DOMAIN or _TAIJI_LAYER_DOMAIN or "qita"
        plan = None
        plan_gated = gated
        budget_view = _step_view(planner, "budget")   # 预算维度独立于预测器开关
        budget_ready = _step_view(planner, "budget_ready")
        if planner is not None:
            plan, plan_reused = self._plan_throttled(planner, last_domain, budget_view, budget_ready)
            if plan_reused:
                _PLAN_THROTTLE_STATE["reused"] += 1
            else:
                _PLAN_THROTTLE_STATE["computed"] += 1
            plan_gated = plan is None and plan_reused

        # 放行前先交论衡旁挂（律令已定案，玄机只说人话；失败无感）
        # E7-2：同一 plan 对象只送审一次，避免 24 层重复审计
        if plan is not None:
            pid = id(plan)
            if not (_AUDIT_STATE["plan_id"] == pid and _AUDIT_STATE["step"] == _current_step):
                t_audit = time.perf_counter_ns() if _PROFILE_ON else 0
                _lunheng_audit(plan)
                _prof_add("lunheng_audit", t_audit)
                _AUDIT_STATE["plan_id"] = pid
                _AUDIT_STATE["step"] = _current_step
            else:
                _AUDIT_STATE["skipped"] += 1

        t_verdict = time.perf_counter_ns() if _PROFILE_ON else 0
        verdict_ok = bool(
            plan is not None and plan.ready and plan.domain and _verdict_allows(plan))
        if _PROFILE_ON:
            _prof_add("verdict", t_verdict)

        if verdict_ok:
            # E2·token 级 keep 决策：预算余量折算成可保活页数，超出即按最近访问截断
            t_cand = time.perf_counter_ns() if _PROFILE_ON else 0
            # E9-6：候选改取按域二级索引（本域子映射），免去全层 RAM 逐页比
            # domain。「子映射长度之和 ≠ ram_buffer 长度」即判定失同步，就地
            # 整体重建 —— 重建值与索引值同源，候选集与顺序不因此改变，只退化成本。
            _by_dom = getattr(pt, "_ram_by_dom", None)
            if _by_dom is None or sum(
                    len(_v) for _v in _by_dom.values()) != len(pt.ram_buffer):
                _by_dom = {}
                for _pp in pt.ram_buffer.values():
                    _by_dom.setdefault(_pp.domain, {})[_pp.offset] = _pp
                try:
                    pt._ram_by_dom = _by_dom
                except (AttributeError, TypeError):  # 只读/无 __dict__ 的替代实现
                    pass
            _sub = _by_dom.get(plan.domain)
            # E11：候选构建与页律收窄合并为一趟 —— 收窄生效时直接按域子映射边取边
            # 过滤，省掉「先建全量 list 再整表过滤」的中间列表分配与二次遍历
            # （实测 cand_build 4.2us + rule_filter 21.9us → 合并趟 22.5us/层）。
            # 顺序仍严格取自域子映射的插入序，与 list(_sub.values()) 再过滤同序。
            if not _step_view(planner, "rule"):
                # E13-1：裁剪段只做 len / 迭代，故直接把域子映射视图交下去，
                # 省掉每层一次全量 list 复制（60.7us/步）；下发段仅迭代，顺序同旧实现。
                candidates = _sub.values() if _sub else ()
                if _PROFILE_ON:
                    _prof_add("cand_build", t_cand)
            else:
                t_rule = time.perf_counter_ns() if _PROFILE_ON else 0
                _rank, _cap = _page_rule_prefetch_rank(pt, plan)
                if _PROFILE_ON:
                    _prof_add("rule_eval", t_rule)
                _allow = None
                if _rank and _cap > 0:
                    # E9-3：排名与层无关（密度只依赖位/域/预测证据/页容量），
                    # 故排名按步缓存，逐层只按本层 RAM 页过滤后取前 cap。
                    # 严格等价口径：原 = 「本层 RAM 页里密度前 cap」再与本层候选求交，
                    # 故此处同样先对 RAM 页（pt.ram_buffer）消耗 cap 名额，再落到候选上。
                    # E9-5：驻留判定改查页表维护的 offset 索引，免去每层重建全表集合
                    # （O(N)/层/步）。索引与 ram_buffer 长度不一致即判定失同步，就地
                    # 整体重建 —— 重建值与索引值同源，结果不因此改变，只退化成本。
                    t_alloc = time.perf_counter_ns() if _PROFILE_ON else 0
                    _ram = getattr(pt, "_ram_offsets", None)
                    if _ram is None or len(_ram) != len(pt.ram_buffer):
                        _ram = {pp.offset for pp in pt.ram_buffer.values()}
                        if hasattr(pt, "_ram_offsets"):
                            pt._ram_offsets = _ram
                    # E11：快路径 —— 排名前 cap 项本就全在 RAM 时，原逐项累加循环必然
                    # 恰在取满 cap 处 break，结果就是 set(排名前 cap)，可直接切片构造；
                    # 只有切片集合并非 RAM 子集（排名含 VRAM 页/外域）时才回退原循环。
                    # 判据与回退同源，取到的 allow 集合逐元素相同。
                    _allow = set(_rank[:_cap] if len(_rank) >= _cap else _rank)
                    if not _allow.issubset(_ram):
                        _allow = set()
                        for _off in _rank:
                            if _off in _ram:
                                _allow.add(_off)
                                if len(_allow) >= _cap:
                                    break
                    if _PROFILE_ON:
                        _prof_add("rule_allow", t_alloc)
                t_filt = time.perf_counter_ns() if _PROFILE_ON else 0
                _vals = _sub.values() if _sub else ()
                _narrowed = ([p for p in _vals if p.offset in _allow]
                             if _allow else [])
                if _PROFILE_ON:
                    _prof_add("rule_filter", t_filt)
                if _narrowed:
                    _PREFETCH_STATE["rule_narrowed"] = (
                        _PREFETCH_STATE.get("rule_narrowed", 0)
                        + len(_sub or ()) - len(_narrowed))
                    candidates = _narrowed
                else:
                    # E13-1：同 not-rule 分支，视图直传裁剪段。
                    candidates = _sub.values() if _sub else ()
                    if _PROFILE_ON:
                        _prof_add("cand_build", t_cand)
            t_clip = time.perf_counter_ns() if _PROFILE_ON else 0
            # E9-5：预算裁剪与预取上限合并为一趟排序裁断（选择集与顺序严格等价）
            # E11-2：上限已在步级视图取到，直接传入，免每层一次 env 解析
            candidates, budget_capped, _cap_clipped = _clip_candidates(
                candidates, budget_view, budget_ready, cap)
            if _PROFILE_ON:
                _prof_add("cand_clip", t_clip)
            n_prefetch = len(candidates)
            t_apply = time.perf_counter_ns() if _PROFILE_ON else 0
            # E13-2：prefetch_to_vram 恒返回 True 且逐候选必调一次，故计数直接取
            # 候选长度，循环内省掉「绑定方法查找 + 每篇一次 +=1」（实测 0.7us/层）。
            # candidates 必为 list（_clip_candidates 两个返回点均为 list），len 安全。
            _prefetch = pt.prefetch_to_vram
            for page in candidates:
                _prefetch(page)
            if _PROFILE_ON:
                _prof_add("prefetch_apply", t_apply)
            # E9-2：逐层遥测折成步级汇总（_STEP_LOG），逐层明细降 DEBUG。
            t_log = time.perf_counter_ns() if _PROFILE_ON else 0
            _step_log_note("taiji", last_domain=last_domain, plan=plan,
                           n_prefetch=n_prefetch, capped=budget_capped,
                           verdict=plan.verdict)
            if LOG.isEnabledFor(logging.DEBUG):
                LOG.debug(
                    "[TDS-KV-PHASE3] 太极计划 layer=%d %s->%s (conf=%.2f gate=%.2f"
                    " tier=%d keep=%d) 预取 %d 页 预算档=%d 已用=%d 余量=%d"
                    " 页上限=%d 截断=%d",
                    self._layer_id, last_domain, plan.domain, plan.confidence,
                    plan.gate, plan.tier, plan.keep_steps, n_prefetch,
                    (plan.budget_tokens or 0) if budget_ready else 0,
                    budget_view.used_tokens if (budget_ready and budget_view is not None) else 0,
                    budget_view.headroom_tokens if (budget_ready and budget_view is not None) else 0,
                    budget_view.max_keep_pages if (budget_ready and budget_view is not None) else 0,
                    budget_capped,
                )
            if _PROFILE_ON:
                _prof_add("step_log", t_log)
        elif plan is not None and plan.ready and plan.domain:
            # E3：推理器否决/降级 → 不回退基线预取，避免审核形同虚设
            v = plan.verdict
            _step_log_note("taiji_blocked", last_domain=last_domain, plan=plan,
                           verdict=v)
            if LOG.isEnabledFor(logging.DEBUG):
                LOG.debug(
                    "[TDS-KV-PHASE3] 推理器拦截 layer=%d %s->%s 裁决=%s 理由=%s"
                    " 反事实=%s",
                    self._layer_id, last_domain, plan.domain,
                    v.decision.value if v is not None else "unknown",
                    v.reason if v is not None else "",
                    v.counterfactuals[:1] if v is not None else [],
                )
        elif plan_gated:
            # E7-3 门控命中：预测器未立信，本步整体走 LRU 语义。
            # 不再落到 domain_predictor 基线预取（那同样是无收益搬运，
            # 且会把 taiji 的零预取优势抵消掉），只记一次观测。
            _PREFETCH_STATE["gated"] = _PREFETCH_STATE.get("gated", 0) + 1
        elif os.environ.get("TDS_KV_PREDICT", "on").strip().lower() not in ("0", "off", "false", "no", "disabled"):
            from tds.kv.domain_predictor import get_predictor
            predictor = get_predictor()
            predicted, conf = predictor.predict(last_domain)
            if predicted is not None and conf >= 0.60:
                candidates = [p for p in pt.ram_buffer.values() if p.domain == predicted]
                candidates, _capped = _budget_clip(candidates, budget_view, budget_ready)
                n_prefetch = 0
                for page in candidates:
                    pt.prefetch_to_vram(page)
                    n_prefetch += 1
                _step_log_note("predict", last_domain=last_domain,
                               domain=predicted, conf=conf,
                               n_prefetch=n_prefetch, capped=_capped)
                if LOG.isEnabledFor(logging.DEBUG):
                    LOG.debug("[TDS-KV-PHASE3] 预判 layer=%d %s->%s (conf=%.2f) 预取 %d 页",
                              self._layer_id, last_domain, predicted, conf, n_prefetch)
            else:
                _step_log_note("predict_miss", last_domain=last_domain,
                               domain=predicted or "None", conf=conf)
                if LOG.isEnabledFor(logging.DEBUG):
                    LOG.debug("[TDS-KV-PHASE3] 预判 layer=%d %s -> %s (conf=%.2f) 低于阈值或未命中",
                              self._layer_id, last_domain,
                              predicted if predicted else "None", conf)

    def record_access(self) -> None:
        """记录访问，用于 LRU 淘汰。"""
        global _PLANNER_LAST_DOMAIN
        t_pages = time.perf_counter_ns() if _PROFILE_ON else 0
        for page in self._page_table.pages.values():
            if page.is_in_vram:
                page.access_count += 1
                page.last_used_step = _current_step
        if _PROFILE_ON:
            _prof_add("record_pages", t_pages)
        # Phase 3：记录全局域访问序列（供预判预取使用）
        # 太极规划器存在时：仅在发生域切换处核销预测（同域连访无判别力，不计分）
        last_domain = _ACTIVE_DOMAIN or _TAIJI_LAYER_DOMAIN or "qita"
        planner = _get_taiji_planner()
        if planner is not None:
            prev = _PLANNER_LAST_DOMAIN
            t_touch = time.perf_counter_ns() if _PROFILE_ON else 0
            planner.touch(
                last_domain,
                previous=prev,
                score=(prev is not None and prev != last_domain),
            )
            _PLANNER_LAST_DOMAIN = last_domain
            if _PROFILE_ON:
                _prof_add("record_touch", t_touch)
        # 基线预测器始终喂数据，保证 TDS_TAIJI_PLAN=0 回退与对照实验可用
        from tds.kv.domain_predictor import get_predictor
        t_obs = time.perf_counter_ns() if _PROFILE_ON else 0
        get_predictor().observe(last_domain)
        if _PROFILE_ON:
            _prof_add("record_observe", t_obs)


    def get_memory_bytes(self) -> int:
        """计算当前驻留显存的内存字节数。"""
        total = 0
        for page in self._page_table.pages.values():
            if page.is_in_vram:
                total += page.memory_bytes
        return total

    def __repr__(self) -> str:
        vram_pages = sum(1 for p in self._page_table.pages.values() if p.is_in_vram)
        ram_pages = sum(1 for p in self._page_table.pages.values() if not p.is_in_vram)
        return (f"PageCache(layer={self._layer_id}, vram={vram_pages}+ram={ram_pages},"
                f" capacity={self._capacity} tokens, memory={self.get_memory_bytes()} bytes)")


# --------------------------------------------------------------------------
# 宿主兼容派生：PageCache 必须在运行时继承宿主 FixedKV
# --------------------------------------------------------------------------

_PAGE_CACHE_VARIANTS: Dict[type, type] = {}


def _get_page_cache_cls() -> type:
    """返回与宿主 FixedKV 兼容的 PageCache 类（运行时派生，引擎不 import 宿主）。

    宿主以 ``isinstance(past_key_value, FixedKV)`` 判定分页缓存——attention
    分支与 ``get_past_len()`` 都依赖该判定（见 comfy.text_encoders.llama）。
    若 PageCache 与宿主 FixedKV 无继承关系，真实推理会把分页缓存当作"非分页"
    处理并按下标解包，直接抛 TypeError。故此处按当前宿主动态派生一个同时继承
    PageCache 与宿主 FixedKV 的变体并缓存；无宿主时回退为独立实现。
    """
    base = _get_FixedKV_class()
    if base is None:
        return PageCache
    try:
        if issubclass(PageCache, base):
            return PageCache
        cached = _PAGE_CACHE_VARIANTS.get(base)
        if cached is not None:
            return cached
        variant = type("PageCache", (PageCache, base), {"__slots__": ()})
    except TypeError:
        LOG.warning("[TDS-KV-PAGE] 宿主 %s 无法派生 PageCache 子类，退回独立实现",
                    getattr(base, "__name__", base))
        return PageCache
    _PAGE_CACHE_VARIANTS[base] = variant
    LOG.info("[TDS-KV-PAGE] PageCache 已派生宿主子类: %s",
             getattr(base, "__name__", base))
    return variant


# --------------------------------------------------------------------------
# 全局状态
# --------------------------------------------------------------------------

_KV_PAGE_ENABLED = True
_KV_PAGE_STATE: Dict[str, Any] = {
    "patched": False,
    "model_cls": None,
    "original_init_kv_cache": None,
    "original_class_dict": False,
    "page_tables": [],
    "cache_refs": [],  # 与 page_tables 一一对应的 PageCache 弱引用，用于回收判定
    # 跨轮 RAM 归档（Phase3 推理能力闭环）：
    #   ram_archive: OrderedDict[int, List[Page]]  轮号 -> 该轮被回收页表的 RAM 副本页
    #   archive_round_seq: int                      自增轮号计数器
    #   受 TDS_KV_RAM_KEEP_ROUNDS 控制（默认 0 = 关闭，行为与历史完全一致）
    "ram_archive": OrderedDict(),
    "archive_round_seq": 0,
}

_current_step = 0  # 当前推理步数，用于 LRU 和距离计算

# 懒初始化的域分类器（避免非 tds.kv 路径 import 开销）
_classifier = None


def _get_classifier() -> Any:
    """懒加载域分类器。"""
    global _classifier
    if _classifier is None:
        try:
            from .domain_classifier import DomainClassifier
            _classifier = DomainClassifier()
        except ImportError:
            _classifier = False  # 分类器不可用
    return _classifier


def _classify_domain(prompt: str) -> str:
    """根据 prompt 文本推断域，回退到 qita。"""
    cls = _get_classifier()
    if cls is False:
        return "qita"
    if cls is None:
        return "qita"
    try:
        return cls.classify(prompt)
    except Exception:
        return "qita"


def tick(step: Optional[int] = None) -> int:
    """推进当前推理步数（每 decode 一步调用一次）。

    LRU 的 last_used_step 与太极的距离计算均以 _current_step 为基准；
    若不推进，所有页恒为"刚使用过"（distance=0 → 全阳），淘汰与卸载决策
    会退化为纯 access_count / 全驻留，压测与实机都无区分度。
    显式传 step 用于校准 / 对齐外部步进。
    """
    global _current_step
    _current_step = step if step is not None else _current_step + 1
    return _current_step


def _env_enabled() -> bool:
    """按 TDS_KV 环境变量解析分页开关。"""
    value = os.environ.get("TDS_KV", "observe").strip().lower()
    return value not in ("0", "off", "false", "no", "disable", "disabled")


_KV_PAGE_ENABLED = _env_enabled()


def _dtype_from_name(name: str) -> Any:
    """将 dtype 名称映射到 torch dtype（延迟导入 torch）。"""
    if not _has_torch():
        LOG.warning("[TDS-KV-PAGE] 无法导入 torch，回退到 float32")
        return torch.float32

    mapping = {
        "torch.float16": torch.float16,
        "torch.bfloat16": torch.bfloat16,
        "torch.float32": torch.float32,
        "torch.float64": torch.float64,
        "torch.int64": torch.int64,
        "torch.int32": torch.int32,
        "torch.int16": torch.int16,
        "torch.int8": torch.int8,
        "torch.uint8": torch.uint8,
        "torch.bool": torch.bool,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float64": torch.float64,
        "int64": torch.int64,
        "int32": torch.int32,
        "int16": torch.int16,
        "int8": torch.int8,
        "uint8": torch.uint8,
        "bool": torch.bool,
        "half": torch.float16,
    }
    return mapping.get(name, torch.float32)


def _page_table_vram_bytes(page_table: PageTable) -> int:
    """页表当前驻留显存字节数（母张量已卸载则为 0）。"""
    if page_table.key_tensor is None:
        return 0
    return page_table.key_tensor.numel() * page_table.key_tensor.element_size() * 2


def _evict_pages(page_table: PageTable, max_vram_bytes: int) -> int:
    """按显存预算卸载层，返回释放的字节数。

    安全约束：attention 每步都要消费整块 KV，单页换出会让母张量出现空洞、
    直接破坏结果。因此换出粒度只能是“整层”——母张量整体释放、页落 RAM。
    必须在 CUDA graph capture 区外调用（通常由 bridge 在层间调度点触发）。
    """
    current = _page_table_vram_bytes(page_table)
    if current <= max_vram_bytes:
        return 0
    # 整层卸载：把所有页落 CPU 并释放母张量
    freed = current
    for page in list(page_table.pages.values()):
        page_table.evict_to_ram(page)
    page_table.key_tensor = None
    page_table.value_tensor = None
    LOG.info("[TDS-KV-PAGE] 预算淘汰：整层卸载 layer=%d, 回收 %d bytes",
             page_table.layer, freed)
    return freed


def _prefetch_pages(page_table: PageTable, dtype_name: str = "") -> int:
    """把 RAM 中的页换回 VRAM 并重建母张量，返回搬回的页数。"""
    if page_table.key_tensor is None and not page_table.ram_buffer:
        return 0
    page_table.restore(dtype_name or page_table.dtype or "float16")
    return len(page_table.pages)


# --------------------------------------------------------------------------
# Patch 逻辑
# --------------------------------------------------------------------------

# 可注入的宿主描述命名空间（测试用；生产环境为 None，改由 host 供给）
# 字段名与 KvHost 契约一致（model_cls / fixed_kv_cls），引擎不识别任何宿主专有类名。
_injected_host: Any = None


def _resolve_model_cls() -> Any:
    """解析宿主中拥有 init_kv_cache 的类；无宿主返回 None。"""
    if _injected_host is not None:
        return getattr(_injected_host, "model_cls", None)
    try:
        from .host import get_host
        h = get_host()
    except Exception:
        h = None
    return getattr(h, "model_cls", None) if h is not None else None


def _on_host_ready() -> None:
    """宿主就绪 / 变更回调：补包装（幂等，仅在本引擎已开闸时生效）。"""
    if _KV_PAGE_ENABLED:
        _ensure_wrapped()


# --------------------------------------------------------------------------
# 页表生命周期回收
# --------------------------------------------------------------------------
# 每次 host.init_kv_cache() 都会为一批层新建 PageTable，并把它们登记进
# _KV_PAGE_STATE["page_tables"] 以便观测 / 报告。若只登记不回收，上一轮推理
# 的母张量会一直被该登记表强引用而无法释放——真实 ComfyUI 每次文生图都会
# 重新 init_kv_cache，显存将随出图次数线性增长直至 OOM。
#
# 因此以弱引用跟踪每层 PageCache：仅当宿主已丢弃该缓存对象（本轮推理确已
# 结束）时，才释放其母张量与 RAM 副本。仍在推理中的缓存对象不会被回收。



# --- L3 archive fingerprint guard -------------------------------------------
# 归档指纹守卫：把「这一桶归档页属于哪段前缀」的判定从 token 层接到 page 层。
# 缺省放行（无记录时不拒绝），仅在结构/内容证据冲突时拒绝导入；
# TDS_KV_ARCHIVE_GUARD=0 可完全回退到历史行为。
def _l3_guard():
    try:
        from . import archive_guard
    except Exception:      # pragma: no cover - 安装缺失时静默回退
        try:
            import tds.kv.archive_guard as archive_guard  # type: ignore
        except Exception:
            return None
    return archive_guard.get_guard() if archive_guard.guard_enabled() else None


def _l3_l2_prefix(layer: Any) -> int:
    """取 L2 已登记的 EXACT 可复用前缀长度（L3-a 归档侧记账来源）。

    L3-a 的 ``reusable_prefix_tokens`` 必须由持有 L2 结论的上层写入，否则归档
    记录恒为 0、L3-b 严格模式永远拿不到归档证据（前缀偏移在真实链路永不生效）。
    """
    mod = _l3b_offset()
    if mod is None:
        return 0
    try:
        return int(mod.prefix_reuse_tokens(layer) or 0)
    except Exception:      # pragma: no cover
        return 0


def _l3_page_prefix(page_table: "PageTable", want: int) -> int:
    """按页连续性核对前缀覆盖：只认从头连续、且确实在 RAM 副本里的页。

    归档只收 RAM 副本页（VRAM 视图在释放时被丢弃），因此驻留 VRAM 的页不算
    可复用证据；遇首个缺口即停（fail-fast），返回值永不超过 ``want``。
    """
    if want <= 0:
        return 0
    page_tokens = int(getattr(page_table, "page_size_tokens", 0) or 0)
    if page_tokens <= 0:
        return 0
    covered = 0
    idx = 0
    limit = (want + page_tokens - 1) // page_tokens
    ram_buffer = getattr(page_table, "ram_buffer", None) or {}
    while idx < limit and covered < want:
        page = ram_buffer.get(page_table._page_id(idx))
        if page is None:
            break
        covered += int(getattr(page, "capacity_tokens", 0) or page_tokens)
        idx += 1
    return min(covered, want)


def _l3_remember(page_table: "PageTable") -> None:
    guard = _l3_guard()
    if guard is None:
        return
    try:
        prefix = _l3_page_prefix(page_table, _l3_l2_prefix(getattr(page_table, "layer", -1)))
        if prefix > 0:
            guard.remember(page_table, reusable_prefix_tokens=prefix)
        else:
            guard.remember(page_table)
    except Exception:      # pragma: no cover - 守卫绝不阻断主链路
        pass


def _l3_verify(page_table: "PageTable") -> bool:
    guard = _l3_guard()
    if guard is None:
        return True
    try:
        ok, reason = guard.verify(page_table)
    except Exception:      # pragma: no cover
        return True
    if not ok:
        LOG.info("[TDS-KV-L3] 归档导入拒绝 layer=%s: %s",
                 getattr(page_table, "layer", -1), reason)
    return ok


def _l3_note_import(page_table: "PageTable", imported: int) -> None:
    guard = _l3_guard()
    if guard is None or imported <= 0:
        return
    try:
        guard.note_import(page_table, imported)
    except Exception:      # pragma: no cover
        pass


def archive_prefix_tokens(layer: int) -> int:
    """对外查询：该层归档页可安全复用的前缀 token 数（L3-b 接续 position 用）。"""
    guard = _l3_guard()
    if guard is None:
        return 0
    try:
        return guard.reusable_prefix_tokens(layer)
    except Exception:      # pragma: no cover
        return 0


def _l3b_auto_enabled() -> bool:
    """自动前缀偏移总开关：缺省关闭，仅在显式开启时让宿主 prepare 自动跳前缀。"""
    raw = os.environ.get("TDS_KV_PREFIX_OFFSET_AUTO", "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def _l3b_offset():
    """惰性加载 L3-b 前缀偏移模块；导入失败返回 None（静默回退原路径）。"""
    try:
        from . import prefix_offset
    except Exception:      # pragma: no cover
        return None
    return prefix_offset


def note_prefix_reuse(verdict, layer=None) -> int:
    """上层在 L2 ``judge_then_commit`` 之后调用，登记该层可复用前缀 token 数。

    只登记 EXACT 证据；登记后 ``PageCache.prepare(num_tokens, start=prefix)``
    才有资格放行偏移（严格模式下缺此证据一律回退全量 prefill）。
    """
    mod = _l3b_offset()
    if mod is None:
        return 0
    try:
        return mod.note_prefix_reuse(verdict, layer)
    except Exception:      # pragma: no cover
        return 0


def prepare_with_prefix(cache: Any, num_tokens: int, verdict: Any = None, layer: Optional[int] = None,
                        start: Optional[int] = None, table: Any = None) -> Dict[str, Any]:
    """宿主一步闭环：登记 L2 证据 → 判定偏移 → 带偏移 ``prepare``。

    正式节点里「``judge_then_commit`` 之后调 ``note_prefix_reuse``，再让
    ``PageCache.prepare`` 对齐到可复用前缀」是成对动作，分散写容易漏掉其中一半：
    漏登记则偏移永不放行（严格模式恒拒），漏判定则可能拿陈旧前缀直接跳位。
    这里合成单一入口，任何宿主（ComfyUI 节点 / 基准 / 外部包装）调用一次即可。

    返回 ``dict``：``registered`` 登记到的 L2 证据 tokens、``offset`` 实际跳过的
    前缀长度、``applied`` 是否真的放行、``reason`` 判定原因。
    未放行时内部走全量 prefill 路径，调用方无需处理回退。
    """
    lyr = int(layer) if layer is not None else int(getattr(cache, "_layer_id", -1) or -1)
    out: Dict[str, Any] = {"layer": lyr, "registered": 0, "offset": 0, "applied": False,
                           "reason": "disabled"}
    if verdict is not None:
        out["registered"] = note_prefix_reuse(verdict, lyr)
    mod = _l3b_offset()
    if mod is None:                                     # pragma: no cover
        cache.prepare(num_tokens)
        return out
    req = int(start) if start is not None else int(mod.prefix_reuse_tokens(lyr) or 0)
    if req <= 0:
        out["reason"] = mod.REASON_NOT_REQUESTED
        cache.prepare(num_tokens)
        return out
    pt = table if table is not None else getattr(cache, "_page_table", None)
    try:
        decision = mod.resolve_prefix_offset(lyr, req, table=pt)
    except Exception:                                   # pragma: no cover
        cache.prepare(num_tokens)
        return out
    if not getattr(decision, "apply", False):
        out["reason"] = getattr(decision, "reason", "")
        out["archive_tokens"] = int(getattr(decision, "archive_tokens", 0) or 0)
        out["l2_tokens"] = int(getattr(decision, "l2_tokens", 0) or 0)
        cache.prepare(num_tokens)
        return out
    resolved = int(decision.resolved)
    cache.prepare(num_tokens, start=resolved)
    out.update({"offset": resolved, "applied": True,
                "reason": getattr(decision, "reason", ""),
                "archive_tokens": int(getattr(decision, "archive_tokens", 0) or 0),
                "l2_tokens": int(getattr(decision, "l2_tokens", 0) or 0)})
    return out


# L3-b dtype 闸门：对已被实测证明不等价的低精度路径拒绝前缀偏移。
# 依据是真权重实测（``tds/benchmarks/kv_sampling_probe.py``）：bf16 下分段续算
# 与全量 prefill 的 suffix 分布出现实质分叉（贪心翻牌率 31.25%、同种子采样
# 不一致率 44.14%、KL 均值 0.148 nat、top-5 候选池重叠 0.80），而 fp32 下完全
# 等价（翻牌率 0、KL≈0、8 轮采样零分歧）。差异来自分块累加与舍入路径变化，
# 不是随机性，重复执行无法消除，故默认拒绝并回退全量 prefill。
#
# 口径由 ``TDS_KV_PREFIX_OFFSET_DENY_DTYPE`` 控制：
#   ``bf16``（缺省）只拦 bf16；``bf16,fp16`` 两者都拦；``all`` 等同两者；
#   空串 / ``none`` / ``off`` 表示全放行（自行承担数值风险）。
_L3B_DTYPE_ALIASES = {
    "bf16": ("bfloat16", "bf16"),
    "fp16": ("float16", "fp16", "half"),
}
_l3b_dtype_gate_stats = {"blocked": 0, "allowed": 0, "last_dtype": "", "deny": ""}


def _l3b_deny_dtypes() -> tuple:
    """读取需要拒绝偏移的精度清单（规范化后的键，如 ``("bf16",)``）。

    口径唯一真源在 ``tds.kv.prefix_offset.deny_dtypes()``：判定层与写入层必须
    用同一份清单，否则会出现「宿主按判定结论跳前缀、页层按写入闸门拒绝前置」
    的错位，前缀既没算、位置也没前置。此处仅做带缓存模块的转发 + 兜底。
    """
    mod = _l3b_offset()
    fn = getattr(mod, "deny_dtypes", None) if mod is not None else None
    if callable(fn):
        try:
            return tuple(fn())
        except Exception:      # pragma: no cover - 转发失败退回本地解析
            pass
    try:
        raw = os.environ.get("TDS_KV_PREFIX_OFFSET_DENY_DTYPE", "bf16") or ""
    except Exception:      # pragma: no cover
        raw = "bf16"
    raw = raw.strip().lower()
    if raw in ("", "none", "off", "false", "0"):
        return ()
    if raw == "all":
        return ("bf16", "fp16")
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def _l3b_dtype_allows_offset(cache, count: bool = True) -> bool:
    """当前缓存精度是否允许走前缀偏移续算。

    默认拒绝 bf16；fp32 / fp16 / dtype 无法判定一律放行，保持既有契约与
    单测语义不反转。被拒时调用方回退全量 prefill，绝不半写。
    """
    deny = _l3b_deny_dtypes()
    name = ""
    try:
        name = str(getattr(cache, "_dtype", "") or "").lower()
        if not name:
            pt = getattr(cache, "_page_table", None)
            name = str(getattr(pt, "dtype", "") or "").lower()
    except Exception:      # pragma: no cover - 读取失败按未知处理
        name = ""
    mod = _l3b_offset()
    fn = getattr(mod, "dtype_allows_offset", None) if mod is not None else None
    if callable(fn):
        # 判定逻辑统一走 prefix_offset（与 resolve_prefix_offset 同源），
        # 此处只补记一份写入侧观测计数，便于分侧核对拦放是否一致。
        try:
            ok = bool(fn(name, count=False))
        except Exception:      # pragma: no cover
            ok = True
        if count:
            _l3b_dtype_gate_stats["last_dtype"] = name
            _l3b_dtype_gate_stats["deny"] = ",".join(deny)
            _l3b_dtype_gate_stats["allowed" if ok else "blocked"] += 1
        if not ok:
            LOG.debug("[TDS-KV-L3B] dtype 闸门拦下偏移 dtype=%s deny=%s", name, deny)
        return ok
    if not deny:
        if count:
            _l3b_dtype_gate_stats["allowed"] += 1
            _l3b_dtype_gate_stats["last_dtype"] = name
            _l3b_dtype_gate_stats["deny"] = ""
        return True
    # 先判 bf16 再判 fp16：``bfloat16`` 字面包含 ``float16``，顺序不能颠倒
    is_bf16 = any(tok in name for tok in _L3B_DTYPE_ALIASES["bf16"])
    is_fp16 = (not is_bf16) and any(tok in name for tok in _L3B_DTYPE_ALIASES["fp16"])
    hit = ("bf16" in deny and is_bf16) or ("fp16" in deny and is_fp16)
    if count:
        _l3b_dtype_gate_stats["last_dtype"] = name
        _l3b_dtype_gate_stats["deny"] = ",".join(deny)
        _l3b_dtype_gate_stats["blocked" if hit else "allowed"] += 1
    if hit:
        LOG.debug("[TDS-KV-L3B] dtype 闸门拦下偏移 dtype=%s deny=%s", name, deny)
    return not hit


def prefix_offset_dtype_gate() -> dict:
    """对外查询：dtype 闸门的拦放计数与最近观测到的 dtype。

    返回里 ``blocked`` / ``allowed`` 是两侧合计；``resolve_blocked`` /
    ``resolve_allowed`` 只统计判定层（``resolve_prefix_offset``），
    ``write_blocked`` / ``write_allowed`` 只统计写入层（``PageCache.prepare``）。
    两侧计数应始终同向：判定层拦下时写入层根本不会被调用；若出现
    ``resolve_allowed>0`` 而 ``write_blocked>0``，说明有宿主绕过判定层直传
    ``start``，这正是要盯的错位信号。
    """
    out = dict(_l3b_dtype_gate_stats)
    out["write_blocked"] = int(out.get("blocked", 0) or 0)
    out["write_allowed"] = int(out.get("allowed", 0) or 0)
    mod = _l3b_offset()
    fn = getattr(mod, "dtype_gate_stats", None) if mod is not None else None
    if callable(fn):
        try:
            sub = dict(fn() or {})
        except Exception:      # pragma: no cover
            sub = {}
        rb = int(sub.get("blocked", 0) or 0)
        ra = int(sub.get("allowed", 0) or 0)
        out["resolve_blocked"] = rb
        out["resolve_allowed"] = ra
        out["blocked"] = int(out.get("blocked", 0) or 0) + rb
        out["allowed"] = int(out.get("allowed", 0) or 0) + ra
        if sub.get("last_dtype") and not out.get("last_dtype"):
            out["last_dtype"] = sub["last_dtype"]
            out["deny"] = sub.get("deny", out.get("deny", ""))
    else:
        out["resolve_blocked"] = 0
        out["resolve_allowed"] = 0
    return out


def prefix_offset_stats() -> dict:
    """对外查询：前缀偏移层的放行 / 拒绝计数与最近原因。"""
    mod = _l3b_offset()
    if mod is None:
        return {}
    try:
        stats = dict(mod.offset_stats())
    except Exception:      # pragma: no cover
        return {}
    stats["dtype_gate"] = prefix_offset_dtype_gate()
    return stats


def _l3b_apply_offset(cache, num_tokens: int, start):
    """L3-b 接线：尝试把 prepare 的位置前置到归档命中点。

    返回 True 表示位置已由本函数写好（调用方跳过原有 position/seqlen 逻辑）；
    返回 False 表示判不放行或内部异常，调用方走原有全量 prefill 路径，
    绝不半写。
    """
    mod = _l3b_offset()
    if mod is None or start is None:
        return False
    if not _l3b_dtype_allows_offset(cache):
        return False
    try:
        pt = cache._page_table
        decision = mod.apply_prefix_offset(pt, num_tokens, start,
                                           layer=getattr(cache, "_layer_id", -1))
    except Exception:      # pragma: no cover - 偏移失败绝不阻断 KV 主链路
        return False
    if not getattr(decision, "apply", False):
        return False
    LOG.info("[TDS-KV-L3B] 前缀偏移放行 layer=%s %s",
             getattr(cache, "_layer_id", -1), decision.describe())
    return True


def archive_guard_stats() -> dict:
    """对外查询：归档守卫统计，便于压测与日志核对。"""
    try:
        from . import archive_guard
    except Exception:      # pragma: no cover
        return {}
    try:
        return archive_guard.guard_stats()
    except Exception:      # pragma: no cover
        return {}


def _free_page_table(page_table: PageTable, keep_ram: bool = False,
                     top_keep: int = 0) -> int:
    """释放单层页表的母张量 / 页视图 / RAM 副本，返回回收的显存字节数。

    keep_ram=True：RAM 副本页不销毁、移入跨轮归档（供下一轮同参数页表
    导入复用）；仍释放 VRAM 母张量与页视图，显存回收语义不变。

    top_keep>0（配合 keep_ram）：除被淘汰到 RAM 的页外，再把本层仍驻留
    VRAM 的高频页（按 access_count 降序、同分按 last_used_step 降序）拷为
    CPU 副本并入归档，实现核心上下文跨轮无损；显存仍按原语义回收。
    """
    if keep_ram:
        _l3_remember(page_table)
    freed = 0
    if page_table.key_tensor is not None:
        freed += page_table.key_tensor.numel() * page_table.key_tensor.element_size() * 2
    page_table.key_tensor = None
    page_table.value_tensor = None
    if keep_ram:
        if top_keep > 0:
            keep_ids = set(page_table.ram_buffer.keys())
            ranked = sorted(
                (p for p in page_table.pages.values()
                 if p.page_id not in keep_ids),
                key=lambda p: (p.access_count, p.last_used_step),
                reverse=True)[:top_keep]
            for page in ranked:
                page_table.evict_to_ram(page)
        # 归档本轮 RAM 副本：只释放 VRAM 视图，CPU 页数据整体保留
        archived = list(page_table.ram_buffer.values())
        for page in list(page_table.pages.values()):
            page.key_tensor = None
            page.value_tensor = None
        page_table.pages.clear()
        page_table.ram_buffer.clear()
        page_table._ram_offsets.clear()
        page_table._ram_by_dom.clear()
        if archived:
            seq = _KV_PAGE_STATE.get("archive_round_seq", 0)
            _KV_PAGE_STATE.setdefault("ram_archive", OrderedDict())
            bucket = _KV_PAGE_STATE["ram_archive"].setdefault(seq, {})
            key = (page_table.layer, page_table.batch,
                   page_table.capacity_tokens, page_table.device, page_table.dtype)
            bucket.setdefault(key, []).extend(archived)
    else:
        for page in list(page_table.pages.values()) + list(page_table.ram_buffer.values()):
            page.key_tensor = None
            page.value_tensor = None
        page_table.pages.clear()
        page_table.ram_buffer.clear()
        page_table._ram_offsets.clear()
        page_table._ram_by_dom.clear()
    page_table.position_tensor = None
    page_table.seqlen_tensor = None
    page_table._token_count = 0
    return freed


def _pair_table_refs(tables: Sequence["PageTable"]) -> List[Tuple[Any, "PageTable"]]:
    """把 ``page_tables`` 与 ``cache_refs`` 配对，长度不等时按"存活"补齐。

    必须成对访问：zip 会沿短的一侧静默截断。一旦两个列表错位，会出现两类
    后果相反但都严重的错误——
      1) 活层被当死层回收：正在用的 KV 页被释放，推理输出错乱甚至崩溃；
      2) 页表从账上消失但显存没还：泄漏，且压力比 / 层数统计全部失真。
    生产写入点一直成对 append，但外部代码（bench、未来接入方）可能只往
    ``page_tables`` 里塞表，故在此统一收口：缺失引用按"存活"处理，绝不误回收。
    """
    refs = list(_KV_PAGE_STATE.get("cache_refs") or [])
    if len(refs) != len(tables):
        LOG.warning("[TDS-KV-PAGE] page_tables/cache_refs 长度不一致 (%d vs %d)，"
                    "缺失引用按存活处理（保留不回收）", len(tables), len(refs))
        refs = (refs + [None] * len(tables))[:len(tables)]
    return list(zip(refs, tables))


def _reap_stale_tables() -> int:
    """回收宿主已丢弃的页表（弱引用失效者），返回回收的显存字节数。

    保守策略：weakref 不可用或引用仍存活时一律保留，绝不动可能在用中的缓存。

    跨轮 RAM 归档：TDS_KV_RAM_KEEP_ROUNDS>0 时，被回收页表的 RAM 副本
    移入归档并保留最近 N 轮（供下一轮同参数页表导入复用，实现预测域保护
    与上下文复用的跨轮闭环）；默认 0 保持历史行为（RAM 副本随页表销毁）。
    """
    tables = _KV_PAGE_STATE.get("page_tables") or []
    refs = _KV_PAGE_STATE.get("cache_refs")
    if not tables or refs is None:
        return 0

    # 统一走 _env_int：原三处手写 try 只捕 (TypeError, ValueError)，
    # 而 "1e999" 这类值会在 int(float(...)) 抛 OverflowError 直接穿透；
    # 且 strip 后空串同样会走进 float("") 分支。一个入口收口掉这些边角。
    keep_rounds = _env_int("TDS_KV_RAM_KEEP_ROUNDS", 0)
    keep_ram = keep_rounds > 0
    top_keep = _env_int("TDS_KV_RAM_ARCHIVE_TOP_PAGES", 0)
    max_pages = _env_int("TDS_KV_RAM_ARCHIVE_MAX_PAGES", 0)

    freed = 0
    kept_tables, kept_refs = [], []
    archived_any = False
    for ref, page_table in _pair_table_refs(tables):
        alive = ref is None or ref() is not None
        if alive:
            kept_tables.append(page_table)
            kept_refs.append(ref)
        else:
            freed += _free_page_table(page_table, keep_ram=keep_ram,
                                      top_keep=top_keep if keep_ram else 0)
            archived_any = True

    if keep_ram and archived_any:
        # 新一轮清理完成：归档轮号 +1，并裁剪超出保留轮数的最老桶
        _KV_PAGE_STATE["archive_round_seq"] = _KV_PAGE_STATE.get("archive_round_seq", 0) + 1
        archive = _KV_PAGE_STATE.setdefault("ram_archive", OrderedDict())
        while len(archive) > keep_rounds:
            archive.popitem(last=False)
        # 稳定性保护：归档页总数超上限时从最老桶逐页裁剪
        if max_pages > 0:
            total = sum(len(pgs) for b in archive.values()
                        for pgs in b.values())
            while total > max_pages and archive:
                _, bucket = next(iter(archive.items()))
                # 先清理空 key，避免空 key 阻塞裁剪进度造成死循环
                for k in [k for k, pgs in bucket.items() if not pgs]:
                    del bucket[k]
                if not bucket:
                    archive.popitem(last=False)
                    continue
                _, pages = next(iter(bucket.items()))
                need = total - max_pages
                for _ in range(min(len(pages), need)):
                    p = pages.pop()
                    if p is not None:
                        p.key_tensor = None
                        p.value_tensor = None
                    total -= 1
                if not pages:
                    del bucket[next(iter(bucket.keys()))]
        # 归档页是 CPU 副本，轮末显存回收不受影响；仅记录归档规模便于观测
        archived_pages = sum(len(pgs) for b in archive.values() for pgs in b.values())
        if archived_pages:
            LOG.info("[TDS-KV-PHASE3] 跨轮 RAM 归档: 保留 %d 轮 %d 页, 裁剪至 %d 轮",
                     _KV_PAGE_STATE["archive_round_seq"], archived_pages, keep_rounds)

    if len(kept_tables) != len(tables):
        _KV_PAGE_STATE["page_tables"] = kept_tables
        _KV_PAGE_STATE["cache_refs"] = kept_refs
        if freed and _has_torch() and torch.cuda.is_available():
            _cuda_safe_sync()
        LOG.info("[TDS-KV-PAGE] 回收废弃页表 %d 个, 释放 %d bytes",
                 len(tables) - len(kept_tables), freed)
    return freed


def _import_archive_pages(page_table: PageTable) -> int:
    """从跨轮归档导入与当前页表同参数的 RAM 副本页（Phase3 跨轮闭环）。

    匹配条件：layer / batch / capacity_tokens / device / dtype 完全一致，
    避免把不同模型或不同容量的轮次数据错接到新页表。导入的页进入
    ram_buffer，随后由 restore() 统一搬回 VRAM；未匹配的归档页滞留
    直至轮次裁剪。返回导入页数。
    """
    if not _l3_verify(page_table):
        return 0
    archive = _KV_PAGE_STATE.get("ram_archive") or OrderedDict()
    if not archive:
        return 0

    want = (page_table.layer, page_table.batch,
            page_table.device, page_table.dtype)
    imported = 0
    # 从新到旧遍历桶，同一层优先取最近一轮的数据
    for bucket in reversed(list(archive.values())):
        for (layer, batch, cap_tokens, device, dtype), pages in list(bucket.items()):
            if (layer, batch, device, dtype) != want:
                continue
            # 容量漂移兼容：真实模型轮间 capacity 会随输入长度变化，
            # 旧页容量不超过新页表容量即可安全承接（bind/copy 用旧页区间）
            if cap_tokens > page_table.capacity_tokens:
                continue
            for page in pages:
                if page.page_id in page_table.pages or page.page_id in page_table.ram_buffer:
                    continue
                if page.offset + page.capacity_tokens > page_table.capacity_tokens:
                    continue
                page.is_in_vram = False
                page_table.ram_buffer[page.page_id] = page
                page_table._ram_offsets.add(page.offset)
                page_table._ram_by_dom.setdefault(page.domain, {})[page.offset] = page
                imported += 1
        if imported:
            break  # 每层只从最近一轮导入，避免同页多桶重复接错
    if imported:
        LOG.info("[TDS-KV-PHASE3] 跨轮导入 layer=%d: %d 页 (RAM 副本复用)",
                 page_table.layer, imported)
    _l3_note_import(page_table, imported)
    return imported


def enable() -> None:
    """启用 KV 分页（幂等）。

    互斥声明：本函数与 ``tds.kv.observer.enable()`` 互斥——二者都会包装
    同一个 ``init_kv_cache``，同时启用会产生双重包装。生产路径请统一经
    ``tds.kv.activate()`` 开闸，由该入口保证三态互斥。
    """
    global _KV_PAGE_ENABLED
    _KV_PAGE_ENABLED = True
    try:
        from .host import register_host_hook
        register_host_hook(_on_host_ready)
    except Exception:
        pass
    _ensure_wrapped()


def disable() -> None:
    """禁用 KV 分页（恢复原生行为，幂等）。"""
    global _KV_PAGE_ENABLED
    _KV_PAGE_ENABLED = False
    _ensure_unwrapped()


def is_enabled() -> bool:
    return _KV_PAGE_ENABLED


def _ensure_wrapped() -> None:
    """将 init_kv_cache 包装到宿主模型类上（幂等）。"""
    if _KV_PAGE_STATE["patched"]:
        return
    try:
        model_cls = _resolve_model_cls()
        if model_cls is None:
            LOG.info("[TDS-KV-PAGE] 未绑定宿主，包装待命")
            return
        if "init_kv_cache" in model_cls.__dict__:
            original = model_cls.__dict__["init_kv_cache"]
            own_attr = True
        else:
            original = getattr(model_cls, "init_kv_cache")
            own_attr = False
        _KV_PAGE_STATE["model_cls"] = model_cls
        _KV_PAGE_STATE["original_init_kv_cache"] = original
        _KV_PAGE_STATE["original_class_dict"] = own_attr
        model_cls.init_kv_cache = _make_kv_page_wrapper(original)
        _KV_PAGE_STATE["patched"] = True
        LOG.info("[TDS-KV-PAGE] init_kv_cache 已包装 (own_attr=%s)", own_attr)
    except Exception:
        LOG.exception("[TDS-KV-PAGE] 包装 init_kv_cache 失败（已忽略，不影响宿主行为）")


def _ensure_unwrapped() -> None:
    """恢复宿主模型类的原始 init_kv_cache（幂等）。"""
    if not _KV_PAGE_STATE["patched"]:
        return
    try:
        # 优先使用包装时记录的真实类，避免测试注入模块后类不一致
        model_cls = _KV_PAGE_STATE.get("model_cls") or _resolve_model_cls()
        if model_cls is None:
            _KV_PAGE_STATE["patched"] = False
            return
        orig = _KV_PAGE_STATE.get("original_init_kv_cache")
        if orig is not None:
            if _KV_PAGE_STATE.get("original_class_dict"):
                model_cls.init_kv_cache = orig
            else:
                # 原函数继承自父类，删除覆盖层即可还原
                try:
                    delattr(model_cls, "init_kv_cache")
                except AttributeError:
                    model_cls.init_kv_cache = orig
        _KV_PAGE_STATE["patched"] = False
        _KV_PAGE_STATE["model_cls"] = None
        _KV_PAGE_STATE["original_init_kv_cache"] = None
        LOG.info("[TDS-KV-PAGE] init_kv_cache 已恢复原生")
    except Exception:
        LOG.exception("[TDS-KV-PAGE] 恢复 init_kv_cache 异常（已忽略）")


def _make_kv_page_wrapper(original_fn):
    """为 init_kv_cache 创建分页包装器。

    关键：先执行原始调用，然后用 PageCache 替换返回结果。
    """

    def wrapper(self, batch, capacity, device, dtype):
        # 入口先回收上一轮推理遗留（宿主已丢弃）的页表，避免显存随出图次数累积
        _reap_stale_tables()

        # 先执行原始调用
        result = original_fn(self, batch, capacity, device, dtype)

        # 分页禁用时原样透传（不新建任何结构）
        if not _KV_PAGE_ENABLED:
            return result

        # 分支守卫：仅对 FixedKV 分支替换，其他分支必须原样透传
        cls = _get_FixedKV_class()
        if cls is None:
            return result

        layer_list = result if isinstance(result, (list, tuple)) else [result]
        if not layer_list or not isinstance(layer_list[0], cls):
            # 裸三元组（非 fixed_kv）分支：原样返回
            LOG.debug("[TDS-KV-PAGE] 非 fixed_kv 分支，透传原生结果")
            return result

        config = getattr(self, "config", None)
        head_dim = int(getattr(config, "head_dim", 0) or 0)
        num_kv_heads = int(getattr(config, "num_key_value_heads", 0) or 0)
        dtype_str = str(dtype)
        device_str = str(device)
        batch_size = int(batch)

        page_caches = []
        for layer_idx, _layer in enumerate(layer_list):
            page_table = PageTable(
                capacity_tokens=capacity,
                page_size_tokens=TDS_PAGE_SIZE_TOKENS,
                page_size_bytes=TDS_PAGE_SIZE_BYTES,
                layer=layer_idx,
                dtype=dtype_str,
                device=device_str,
                batch=batch_size,
                head_dim=head_dim,
                num_kv_heads=num_kv_heads,
            )
            # 接管宿主已分配的母张量（不再二次分配，避免峰值翻倍），
            # 同时复用宿主的 position/seqlen 张量，保持与原生逐位同源。
            took_over = page_table.attach_master(
                _layer.key, _layer.value,
                getattr(_layer, "position", None),
                getattr(_layer, "seqlen", None),
            )
            if took_over:
                # Phase3 跨轮闭环：导入上一轮同参数页表的 RAM 副本并搬回
                # VRAM（预测域页跨轮存活的前提）；无归档页时不搬运。
                if _import_archive_pages(page_table):
                    for _pid in list(page_table.ram_buffer.keys()):
                        page_table.prefetch_to_vram(page_table.ram_buffer[_pid])
                    page_table.ensure_pages_bound()
            else:
                # 宿主母张量不符合固定契约（占位空张量 / 非固定分支形状）：
                # 退回自行分配，保证分页层始终可用。真实 flash 分支的
                # FixedKV 母张量恒为 (batch, capacity, heads, dim)，必走接管，
                # 故生产路径不会出现"双份母张量"。
                page_table._prepare_tensors(dtype_str, device_str)
                _import_archive_pages(page_table)
                page_table.restore(dtype_str)

            page_cache = _get_page_cache_cls()(page_table)
            try:
                page_cache.arm_prefix_offset()
            except Exception:      # pragma: no cover - 布防失败不影响主链路
                pass
            page_caches.append(page_cache)
            _KV_PAGE_STATE["page_tables"].append(page_table)
            try:
                cache_ref = weakref.ref(page_cache)
            except TypeError:
                # 对象无 __weakref__ 槽时不支持弱引用：退化为 None，按"存活"处理
                cache_ref = None
            _KV_PAGE_STATE.setdefault("cache_refs", []).append(cache_ref)

            LOG.info(
                "[TDS-KV-PAGE] 层 %d: 创建 PageCache (capacity=%d tokens, pages=%d, dtype=%s, device=%s)",
                layer_idx, capacity, page_table.total_pages, dtype_str, device_str)

        LOG.info(
            "[TDS-KV-PAGE] init_kv_cache: %d 层, batch=%s, capacity=%s, dtype=%s, device=%s",
            len(page_caches), batch, capacity, dtype_str, device_str)

        return page_caches if isinstance(result, (list, tuple)) else page_caches[0]

    return wrapper


# --------------------------------------------------------------------------
# 报告接口
# --------------------------------------------------------------------------

def get_page_tables() -> List[PageTable]:
    """获取所有页面表。"""
    return _KV_PAGE_STATE.get("page_tables", [])


def get_summary_text() -> str:
    """获取分页摘要文本。"""
    if not _KV_PAGE_STATE.get("page_tables"):
        return "无分页数据"

    lines = ["KV 分页缓存状态", "=" * 50]
    for pt in _KV_PAGE_STATE["page_tables"]:
        vram_pages = sum(1 for p in pt.pages.values() if p.is_in_vram)
        ram_pages = sum(1 for p in pt.pages.values() if not p.is_in_vram)
        total_bytes = sum(p.memory_bytes for p in pt.pages.values() if p.is_in_vram)
        lines.append(
            f"层 {pt.layer}: vram={vram_pages}+ram={ram_pages}, "
            f"total={total_bytes} bytes, capacity={pt.capacity_tokens} tokens")

    return "\n".join(lines)


# --------------------------------------------------------------------------
# 太极层间调度（TBP）：两仪阴阳 × 四象压力 → 整层换入换出顺序
# --------------------------------------------------------------------------
# KV 天然属"对话·多轮上下文"（duihua 域）：它是上下文之气的载体，先天地
# 归于坎水（duihua）。太极层调度因此以 duihua 域保活窗口为"两仪"基准，
# 以四象压力定淘汰深度，替代顺序遍历的无差别整层卸载。

_TAIJI_LAYER_DOMAIN = "duihua"  # KV 先天八卦域：对话·多轮上下文

_ACTIVE_DOMAIN: Optional[str] = None  # 当前活跃域（多域负载由外部按轮注入）


def set_active_domain(domain: Optional[str]) -> None:
    """设置当前活跃八卦域（供多域负载 / 调度器按任务域注入）。

    置 None / 空串 时回退到 _TAIJI_LAYER_DOMAIN（KV 先天域）。
    仅影响此后新建页的 domain 标签；已有页标签保持不变。
    """
    global _ACTIVE_DOMAIN
    _ACTIVE_DOMAIN = (domain or "").strip() or None


def active_domain() -> str:
    """返回当前活跃域（缺省回退先天域，保证单域场景行为不变）。"""
    return _ACTIVE_DOMAIN or _TAIJI_LAYER_DOMAIN


def taiji_enabled() -> bool:
    """太极页策略是否已启用。"""
    return _KV_POLICY_TAIJI and _taiji_policy is not None


def _layer_tag(layer_id: int, distance: int) -> str:
    """两仪判定：层距离 <= duihua 保活窗口 → 阳（保活），否则 → 阴（可卸）。"""
    if not taiji_enabled():
        return YANG  # 未启用：一律视作阳，等价全驻留
    ks = _taiji_policy.keep_steps_of(_TAIJI_LAYER_DOMAIN)
    return YANG if distance <= ks else YIN


def _layer_domain(t: "PageTable") -> Optional[str]:
    """返回层的八卦域标签：取层内任意页的 domain（层建页时按活跃域注入）。"""
    for p in (t.pages.values() if hasattr(t, "pages") else []):
        return p.domain
    return None


def _is_ming_layer(t: "PageTable", ming: str) -> bool:
    """命宫层判定：层内页域 == 当前活跃域（命宫）→ 永不整层卸载。"""
    d = _layer_domain(t)
    return d is not None and d == ming


def taiji_select_evict_layers(pressure: str, current_step: Optional[int] = None,
                              budget_bytes: Optional[int] = None) -> List[Tuple["PageTable", str]]:
    """紫梅层间调度：返回应按顺序整层卸载的 (page_table, reason) 列表。

    - 低压/未启用：空列表（全驻留，零开销）
    - 临界：仅阴层可卸载（阳层保活）
    - 高压：所有阴层卸载，阳层窗口收缩（由策略配置衰减）
    - 冻结：全部卸载（天VRAM→地RAM）
    排序：先按四象动作，再按两仪（阴先于阳），层号升序稳定。
    紫梅硬保护：命宫层（当前活跃域层）永不进入卸载候选（防错杀当前域）。
    候选直接携带 PageTable 对象：多轮共享页池下 layer 号每轮重复，
    若只带 layer_id 会让执行端按号匹配到"最新一轮"的层，造成整层误卸。
    """
    tables = list(_KV_PAGE_STATE.get("page_tables") or [])
    if not tables or not taiji_enabled():
        return []
    if pressure == "low":
        return []

    ming = active_domain()
    step = _current_step if current_step is None else current_step

    if pressure == "frozen":
        # 冻结：仍保活窗口内阳层，只卸窗口外阴层（防止 decode 每步
        # 卸载→重建全层抖振；真正的"全层清场"交由显式 unload_all 场景）。
        # 紫梅：命宫层（当前活跃域）永不清场。
        ks = _taiji_policy.keep_steps_of(_TAIJI_LAYER_DOMAIN)
        eff_ks = max(1, int(ks * _taiji_policy.cfg.high_keep_decay))
        frozen_candidates = []
        if step:
            frozen_candidates = [
                (t, "老阳·冻结：窗口外阴层整层卸载（天VRAM→地RAM）")
                for t in tables
                if step - t._token_count > eff_ks and not _is_ming_layer(t, ming)
            ]
        return frozen_candidates

    candidates: List[Tuple["PageTable", str, str]] = []  # (table, tag, reason)
    for t in tables:
        # 紫梅命宫硬保护：当前活跃域层永不整层卸载（防错杀当前域页）
        if _is_ming_layer(t, ming):
            continue
        distance = step - t._token_count if step else 0
        tag = _layer_tag(t.layer, distance)
        if tag == YIN:
            if pressure == "critical":
                candidates.append((t, YIN, "少阳·临界：阴层换出（duihua窗口外）"))
            else:  # high
                candidates.append((t, YIN, "老阴·高压：阴层域序卸载"))
        elif pressure == "high":
            # 高压：阳层窗口收缩（衰减因子），窗口外也进入候选
            ks = _taiji_policy.keep_steps_of(_TAIJI_LAYER_DOMAIN)
            eff_ks = max(1, int(ks * _taiji_policy.cfg.high_keep_decay))
            if distance > eff_ks:
                candidates.append((t, YIN, f"老阴·高压：阳层窗口收缩至{eff_ks}步后转阴"))

    # 阴先于阳（实际上述高压只有阴候选），层号稳定升序
    candidates.sort(key=lambda x: (0 if x[1] == YIN else 1, x[0].layer))
    return [(table, reason) for table, _tag, reason in candidates]


def taiji_plan_report() -> str:
    """太极层间调度决策报告（独有 IP 可观测性：每层阴阳标签与理由）。"""
    if not taiji_enabled():
        return "太极页策略未启用（TDS_KV_POLICY=lru）"

    lines = ["紫梅·太极八卦域加权页调度（TBP-II）", "=" * 56]
    lines.append(f"先天域：{_TAIJI_LAYER_DOMAIN}（对话·多轮上下文） "
                 f"保活窗口={_taiji_policy.keep_steps_of(_TAIJI_LAYER_DOMAIN)}步")
    if _HAS_ZIMEI:
        from .taiji_zimei import zimei_evict_order, relation_to_ming, wuxing_of
        ming = active_domain()
        lines.append(f"命宫（当前活跃域）：{ming}（五行={wuxing_of(ming)}）")
        order = zimei_evict_order(ming)
        rel_desc = {d: relation_to_ming(d, ming) for d in order if d != ming}
        lines.append("动态卦象淘汰序（梅花易数生克）：")
        lines.append("  " + " > ".join(
            f"{d}({rel_desc[d]})" for d in order if d != ming))
    for t in _KV_PAGE_STATE.get("page_tables") or []:
        distance = _current_step - t._token_count if _current_step else 0
        tag = _layer_tag(t.layer, distance)
        lines.append(f"层 {t.layer}: {tag}（距离={distance}步）")
    return "\n".join(lines)


def _kv_total_bytes() -> int:
    """估算当前所有层 KV 全驻留字节数（自适应预算基准，Phase2 必修）。

    按 PageTable 母张量实际字节（numel*element_size*2）优先；母张量已释放的
    层回退到 2*num_kv_heads*head_dim*capacity*dtype_bytes 字段估算。
    结果随模型规模等比缩放——固定 192/256 MiB 一刀切在 7B 文本编码器上
    压力比失控（10/17 实机：192MiB 抖动×14、256MiB 硬崩），自适应档位
    TDS_KV_BUDGET_AUTO 以"总 KV 规模的百分比"替代固定字节数。
    """
    tables = _KV_PAGE_STATE.get("page_tables") or []
    total = 0
    for t in tables:
        if t.key_tensor is not None:
            total += t.key_tensor.numel() * t.key_tensor.element_size() * 2
        elif t.num_kv_heads and t.head_dim and t.capacity_tokens:
            try:
                dtype = _dtype_from_name(t.dtype)
                total += (2 * t.num_kv_heads * t.head_dim
                          * t.capacity_tokens * dtype.itemsize)
            except Exception:
                pass
    return total


def evict_pages_to_budget(budget_bytes: int,
                          page_tables: Optional[List["PageTable"]] = None,
                          protect_layer: Optional[int] = None) -> Dict[str, int]:
    """把 KV 总占用压到显存预算内（运行时预算控制点，供推理循环调用）。

    按策略选出的次序逐页淘汰（taiji 走八卦域序，lru 走最后使用序），
    直至所有表合计占用 ≤ budget_bytes 或无可再淘汰页。
    返回统计：{evicted_pages, freed_bytes, tables}。

    protect_layer: 当前正在进入的层号，该层页整体豁免淘汰（避免"换入即换出"
    抖振）；同时 Phase3 预测目标域层也在排序中排最后。
    """
    tables = page_tables if page_tables is not None else (
        _KV_PAGE_STATE.get("page_tables") or [])
    if not tables:
        return {"evicted_pages": 0, "freed_bytes": 0, "tables": 0}
    # 预算联动已因 CUDA 错误降级：直接空转，避免反复触碰驱动级错误路径
    if _BUDGET_FAILED:
        return {"evicted_pages": 0, "freed_bytes": 0, "tables": len(tables)}

    evicted = 0
    freed = 0
    # 预算口径必须与"实际被淘汰的表"同源：显式传入 page_tables 时按传入表
    # 重算总量（不得走 _resident_kv_bytes 的全局缓存——自定义表场景会把
    # 全局 0 字节当成总量，预算判定恒"未超支"，淘汰静默失效）。
    total = (_resident_bytes_of(tables) if page_tables is not None
             else _resident_kv_bytes())

    # 预算缺口：当前驻留 KV 页（memory_bytes 合计）超过预算才算溢出
    if total <= budget_bytes:
        return {"evicted_pages": 0, "freed_bytes": 0, "tables": len(tables)}

    # 批量淘汰上下文：命宫与访问计数分布在同批淘汰内不变，
    # 预计算一次 order_idx / median，供每层 _evict_taiji_page 复用，
    # 避免每淘汰一页都重建序字典并 O(P log P) 排序求中位数。
    ctx = None
    if taiji_enabled() and _taiji_policy is not None:
        ming = active_domain()
        if _HAS_ZIMEI:
            order_idx = {d: i for i, d in enumerate(zimei_evict_order(ming))}
        else:
            order_idx = {d: i for i, d in enumerate(_taiji_policy.cfg.evict_order)}
        counts = sorted(p.access_count for t in tables for p in t.pages.values())
        median = float(counts[len(counts) // 2]) if counts else None
        ctx = {"order_idx": order_idx, "median": median}

    # Phase3 预判联动层调度：预测域页面不参与淘汰
    predict_domain = None
    try:
        from .domain_predictor import get_predictor
        p = get_predictor()
        pred, _conf = p.predict(active_domain())
        if pred is not None:
            predict_domain = pred
            LOG.info("[TDS-KV-PHASE3] 淘汰保护预测域 %s (conf=%.2f)",
                     pred, _conf)
    except Exception:
        pass  # Phase3 未就绪时降级回纯 LRU

    # 层占用增量表：避免每轮对全部层重算 sum(memory_bytes)
    usage = [(t.layer, sum(p.memory_bytes for p in t.pages.values()), t)
             for t in tables]
    # E8-4 排序键降本：预测域层集合改为每轮淘汰前预计算一次。
    # 旧实现把 any(域扫描) 写在 sort_key 里，每次比较都遍历该层全部页，
    # 24 层排序 × 每淘汰一页 ≈ 2k 次生成器遍历，真实基准中共约 3 千万次。
    pred_layers: set = set()
    if predict_domain:
        pred_layers = {t.layer for t in tables
                       if any(getattr(pg, "domain", None) == predict_domain
                              for pg in t.pages.values())}
    _evict_round = 0
    while total > budget_bytes and evicted < _BUDGET_MAX_EVICT:
        victim = None
        owner = None
        # 层间顺序：先挑驻留占用最多的层，其次按层序；预测目标域层排最后
        if predict_domain or protect_layer is not None:
            def sort_key(x, _pred=pred_layers, _keep_layer=protect_layer):
                # pred_layers 会在循环内按 64 页刷新，这里按轮绑定当前快照
                t = x[2]
                protected = int(t.layer == _keep_layer or t.layer in _pred)
                # 保护层（当前层/预测域层）整体豁免，排在最后；其余按占用降序
                return (protected, -x[1], x[0])
            usage.sort(key=sort_key)
        else:
            usage.sort(key=lambda x: (-x[1], x[0]))
        for _, _, t in usage:
            if t.pages:
                victim = t.evict_lru_page(ctx)
                owner = t
                break
        if victim is None:
            break
        total -= victim.memory_bytes
        # 仅更新 victim 所属层的占用值（增量扣减，等价于重算 sum 但 O(1)）
        for i, (layer_id, layer_bytes, t) in enumerate(usage):
            if t is owner:
                usage[i] = (layer_id, layer_bytes - victim.memory_bytes, t)
                break
        evicted += 1
        freed += victim.memory_bytes
        # 预测域页随淘汰可能清空，集合需定期刷新（每 64 页一次，成本可忽略）
        _evict_round += 1
        if pred_layers and _evict_round % 64 == 0:
            pred_layers = {t.layer for t in tables
                           if any(getattr(pg, "domain", None) == predict_domain
                                  for pg in t.pages.values())}
        # Phase2 必修：页空即释放母张量。页级淘汰只把页视图脱离母张量、
        # 并不归还显存（母张量仍整块驻留），低预算下造成"逻辑淘汰、
        # 物理空占"的假象，且母张量与 ComfyUI lowvram 动态加载竞争显存
        # （256MiB 第 2 轮模型加载 6/12 步硬崩现场）。页全空即整层卸载，
        # 显存真实归还；流序同步防止 cudaMallocAsync 下 use-after-free。
        if not owner.pages and owner.key_tensor is not None:
            owner_freed = (owner.key_tensor.numel() * owner.key_tensor.element_size() * 2)
            owner.key_tensor = None
            owner.value_tensor = None
            freed += owner_freed
            LOG.info("[TDS-KV-PHASE2] 预算淘汰页空释放 layer=%d freed=%d bytes",
                     owner.layer, owner_freed)
            _cuda_safe_sync()

    return {"evicted_pages": evicted, "freed_bytes": freed, "tables": len(tables)}


def _kv_layer_count() -> int:
    """当前持有页的层数（用于调度报告 / 可观测性）。"""
    return sum(1 for t in _KV_PAGE_STATE.get("page_tables") or [] if t.pages)


def _pressure_ratio() -> float:
    """计算当前压力比：KV 实际分配容量 / 目标预算。

    目标预算优先取环境变量 TDS_KV_BUDGET_MB（压测 / 实机统一可控）；
    未设置预算时按 1.0（视为高压力），避免把"无预算约束"误判成 LOW。

    注意：不截断到 1.0。超预算时返回真实超支比例（>1.0），
    由 from_ratio 阈值区分 CRITICAL / HIGH / FROZEN，
    避免"预算略紧就被 min(1.0,...) 一律判成 FROZEN 全层卸载"的抖振。
    """
    tables = _KV_PAGE_STATE.get("page_tables") or []
    # E5-7：签名 = (页表 id 集合, RAM 页总数, 预算口径)；命中即返回缓存值
    sig = (_kv_table_signature(tables),
           os.environ.get("TDS_KV_BUDGET_MB"), os.environ.get("TDS_KV_BUDGET_AUTO"))
    if _env_int("TDS_KV_PRESSURE_CACHE", 1) > 0:
        if _PRESSURE_CACHE.get("sig") == sig:
            _PRESSURE_CACHE["hits"] += 1
            return _PRESSURE_CACHE["ratio"]
        _PRESSURE_CACHE["misses"] += 1
    total = _resident_kv_bytes()
    ratio = _pressure_ratio_from(total)
    _PRESSURE_CACHE["sig"] = sig
    _PRESSURE_CACHE["ratio"] = ratio
    return ratio


def _pressure_ratio_from(total: float) -> float:
    """由 KV 实际占用字节数折算压力比（与预算口径解耦，便于缓存复用）。"""
    if total <= 0:
        return 1.0
    budget_mb = os.environ.get("TDS_KV_BUDGET_MB")
    budget_auto = os.environ.get("TDS_KV_BUDGET_AUTO")
    if budget_auto:
        try:
            frac = float(budget_auto)
            if 0.0 < frac <= 1.0:
                kv_total = _kv_total_bytes()
                if kv_total > 0:
                    return total / (kv_total * frac)
        except (TypeError, ValueError):
            pass
    if budget_mb:
        # 裸 float() 会让 "8GB"/"abc" 这类手误在压力检测热路径抛 ValueError，
        # 上层吞掉后压力比恒为 1.0，表现为"预算设了完全不生效"。
        budget = _env_float("TDS_KV_BUDGET_MB", 0.0) * 1024 * 1024
        if budget > 0:
            return total / budget
    return 1.0


def _pressure_thresholds() -> Tuple[float, float, float]:
    """压力阈值单一来源：TDSConfig 默认值 → 环境变量覆盖。

    原实现直接吃 from_ratio 的默认 0.92/0.98，而调度器吃的是
    cfg.pressure_ratio/frozen_ratio（进化引擎会调它，范围 0.5~0.99）。
    两边阈值一旦分叉，同一水位会得出不同档位：调度器判 FROZEN 整层卸载，
    分页侧还以为只是 HIGH；进化调参在 KV 侧等于不生效。
    """
    pr, fr = 0.92, 0.98
    try:
        from ..config import TDSConfig
        _cfg = TDSConfig()
        pr = float(getattr(_cfg, "pressure_ratio", pr))
        fr = float(getattr(_cfg, "frozen_ratio", fr))
    except Exception:  # pragma: no cover - 配置不可导入时用内置默认
        pass
    pr = _env_float("TDS_PRESSURE_RATIO", pr)
    fr = _env_float("TDS_FROZEN_RATIO", fr)
    cr = _env_float("TDS_CRITICAL_RATIO", 0.85)
    return pr, fr, cr


def _pressure_status() -> str:
    """把压力比映射为四象压力状态名（LOW / HIGH / CRITICAL / FROZEN）。"""
    ratio = _pressure_ratio()
    try:
        from .taiji_policy import PressureState
        pr, fr, cr = _pressure_thresholds()
        state = PressureState.from_ratio(ratio, pr, fr, cr)
        return state.name
    except Exception:  # pragma: no cover - 兜底
        pr, _fr, _cr = _pressure_thresholds()
        return "CRITICAL" if ratio >= pr else "LOW"


def _pressure_state_obj():
    """返回四象压力状态枚举对象（供预取/调度决策直接消费）。"""
    try:
        from .taiji_policy import PressureState
        pr, fr, cr = _pressure_thresholds()
        return PressureState.from_ratio(_pressure_ratio(), pr, fr, cr)
    except Exception:  # pragma: no cover - 兜底 LOW（不拦截预取）
        return None


def run_taiji_schedule(pressure_ratio: Optional[float] = None,
                       pressure: Optional[str] = None) -> str:
    """太极层间运行时调度入口（实机/压测统一调用点）。

    消费 taiji_select_evict_layers 的层卸载决策，并立即执行 release_vram，
    把"决策"真正接到"搬运"上。仅在 TDS_KV_POLICY=taiji 时生效；
    否则原样返回 lru 回退说明，不执行任何卸载（由页级 LRU 自然淘汰）。

    返回人可读的调度执行报告（同显存压测对比时的关键区分依据）。
    """
    if not taiji_enabled() or _taiji_policy is None:
        return "太极调度未启用：TDS_KV_POLICY!=taiji，层间卸载保持原 LRU 行为（不回退执行）。"

    layers = _KV_PAGE_STATE.get("page_tables") or []
    if not layers:
        return "太极调度未启用：当前无已注册 PageTable。"

    pressure = (pressure or _pressure_status()).strip().lower()
    ratio = pressure_ratio if pressure_ratio is not None else _pressure_ratio()

    decision = taiji_select_evict_layers(pressure=pressure,
                                         current_step=_current_step,
                                         budget_bytes=int(
                                             os.environ.get("TDS_KV_BUDGET_MB", "0")
                                         ) * 1024 * 1024 or None)
    if not decision:
        return f"太极调度：压力={pressure} ratio={ratio:.3f}，无需要卸载的层（全驻留）。"

    offloaded = 0
    # 决策已携带 PageTable 对象：逐项精确匹配其对应的 PageCache。
    # 不可再按 layer 号建 dict——多轮共享页池下每轮都新建 layer 0..N-1
    # 的 PageTable，键会被最新一轮覆盖，导致"决策选旧层、执行卸新层"。
    tables = _KV_PAGE_STATE.get("page_tables") or []
    # 配对表在循环外建一次：既省 O(n·m) 重建，也让"长度不一致"只告警一次
    pairs = _pair_table_refs(tables)
    for table, reason in decision:
        cache = None
        for ref, pt in pairs:
            if pt is table:
                obj = ref() if ref is not None else None
                if obj is not None:
                    cache = obj
                break
        if cache is None or not getattr(cache, "_page_table", None).pages:
            continue
        freed = cache.release_vram()  # 整层卸载：页表清空 → 0 占用
        if freed:
            LOG.info("TBP层间卸载 layer=%d freed_bytes=%d reason=%s",
                     table.layer, freed, reason)
            offloaded += 1

    return (f"太极调度：压力={pressure} ratio={ratio:.3f} "
            f"决策卸载 {len(decision)} 层，实际卸载 {offloaded} 层，"
            f"当前驻留层数={_kv_layer_count()}")


# ---------------------------------------------------------------- 状态复位契约
# §2.5 定性：模块级可变全局态属架构隐患。跨用例/跨轮残留会让并发与串行结果漂移，
# 因此任何运行期可变态都必须能被一次调用清回导入期初值。
# 登记口径：
#   - 登记：运行期会被改写的状态（缓存、计数器、单例指针、探测标志、Patch 台账）
#   - 不登记：导入期由环境变量派生的配置快照（_PROFILE_ON / _TAIJI_TRUE_RECENCY /
#     _KV_POLICY_TAIJI / _taiji_policy / _BUDGET_MAX_EVICT / _L3B_DTYPE_ALIASES /
#     _TAIJI_LAYER_DOMAIN / _LAST_USED_KEY）。复位它们等于假装可以热改 env。
# 新增运行期全局态必须同步登记到 RESETTABLE_STATE，否则
# tests/test_state_reset_contract.py 的 AST 契约会直接失败。
RESETTABLE_STATE: Tuple[str, ...] = (
    "_HAS_TORCH", "_BUDGET_FAILED",
    "_PLANNER", "_PLANNER_RESOLVED", "_PLANNER_LAST_DOMAIN",
    "_LUNHENG", "_LUNHENG_RESOLVED",
    "_BUDGET_KEEP_STATE", "_BUDGET_VIEW", "_BUDGET_VIEW_AT", "_BUDGET_BYTES_CACHE",
    "_EVICT_LAST_TOKEN", "_BUDGET_THROTTLE_STATE", "_PREFETCH_STATE", "_WINDOW_STATE",
    "_PLAN_THROTTLE_STATE", "_PLAN_CACHE", "_PLAN_KEY_CACHE", "_PLAN_GLOBAL", "_PROFILE",
    "_GATE_STATE", "_AUDIT_STATE", "_STEP_LOG", "_INTERVAL_CACHE",
    "_PAGE_RULE_STATE", "_PAGE_RULE_RANK", "_PAGE_RULE_GONG", "_STEP_VIEW",
    "_PRESSURE_CACHE", "_KV_BYTES_CACHE",
    "_FixedKV_class", "_PAGE_CACHE_VARIANTS", "_KV_PAGE_ENABLED", "_KV_PAGE_STATE",
    "_current_step", "_classifier", "_injected_host", "_l3b_dtype_gate_stats",
    "_ACTIVE_DOMAIN",
)

#: 环境派生策略实例：导入期按 env 定好，复位不重建（热改 env 需重导入模块）
RESETTABLE_IMMUTABLE_OK: Tuple[str, ...] = ("_taiji_policy",)


def _state_initial(value: Any) -> Any:
    """取初值副本：容器深拷贝（嵌套容器各自独立），不可拷贝对象退化为引用。"""
    if not isinstance(value, (dict, list, set)):
        return value
    try:
        return copy.deepcopy(value)
    except Exception:  # noqa: BLE001 - 夹带宿主对象的容器不可深拷贝时退化浅拷贝
        return copy.copy(value)


_STATE_INITIAL: Tuple[str, ...] = {_name: _state_initial(globals()[_name]) for _name in RESETTABLE_STATE}


def reset_module_state() -> Dict[str, Any]:
    """把本模块所有运行期可变全局态复位到导入期初值。

    用途：测试隔离、热重载、故障恢复。**非并发安全** —— 调用方须保证此刻没有
    推理线程在跑，否则会与换页/预算淘汰路径竞争。

    容器就地清空后回填而非替换对象，保持对象同一性：外部
    ``from tds.kv.page_manager import _PLAN_CACHE`` 拿到的引用不断链。
    返回复位项数与被复位的键清单，供契约测试断言。
    """
    reset = 0
    for name, initial in _STATE_INITIAL.items():
        current = globals().get(name)
        if isinstance(current, dict) and isinstance(initial, dict):
            current.clear()
            current.update(_state_initial(initial))
        elif isinstance(current, list) and isinstance(initial, list):
            current[:] = _state_initial(initial)
        elif isinstance(current, set) and isinstance(initial, set):
            current.clear()
            current.update(_state_initial(initial))
        else:
            globals()[name] = initial
        reset += 1
    return {"ok": True, "layer": "tds/kv/page_manager.py", "reset": reset,
            "keys": list(RESETTABLE_STATE)}
