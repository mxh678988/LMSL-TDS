# -*- coding: utf-8 -*-
"""E41：ComfyUI 启动时的账本轻量自检（drift 巡检接入启动流程）。

E37 给了离线核对工具 ``tools/e37_drift_check.py``，但它是**手动**的：没人跑，账本就一直
拿着旧快照给出确定档位。E41 把它接进宿主启动流程，并守住三条底线：

1. **不拖慢启动**：后台 daemon 线程 + 延迟启动，主流程从不 join；
2. **不联网、不碰 GPU**：只读本地 models 目录的体积和 config.json，启动瞬间 GPU 还没初始化；
3. **不干扰宿主**：任何异常都吞掉并降级为一条日志，绝不影响 ComfyUI 加载与 /prompt。

开关（环境变量）：

    TDS_DRIFT_SELFTEST=0/off/false   关闭（默认开启）
    TDS_DRIFT_SELFTEST_DELAY=3       启动后延迟秒数
    TDS_DRIFT_SELFTEST_DEADLINE=10   自检自身的时间预算（秒），超时只报"未完成"
    TDS_MODELS_ROOT=...              显式指定 models 根（不给则按安装位置反推）
"""
from __future__ import annotations

import logging
import os
import threading
import time

from . import catalog as _catalog
from . import drift as _drift

LOG = logging.getLogger("tds.registry.selftest")

#: ComfyUI 认的权重后缀（与 tools/e37_drift_check.py 保持一致）
EXTS = (".safetensors", ".gguf", ".pt", ".pth", ".bin", ".ckpt", ".sft")

DEFAULT_DELAY_S = 3.0
DEFAULT_DEADLINE_S = 10.0

_OFF = {"0", "off", "false", "no", "disable", "disabled"}

#: 同一 root 只跑一次（ComfyUI 重载节点包时不会重复扫）
_STARTED = {}
_LOCK = threading.Lock()

#: 最近一次自检结论（供只读查询，不触发任何扫描）
_LAST: dict = {}
_LAST_LOCK = threading.Lock()

#: 是否因开关被关闭（查询端据此说明"没跑"而不是"还在跑"）
_DISABLED = False

#: 结论保鲜期：超过这个时长，查询端会标 stale（进程长跑时快照会慢慢过时）
DEFAULT_STALE_AFTER_S = 3600.0

#: E46：自检的核对面。启动自检只比**体积**与 config.json 里的架构指纹，
#: 从不读权重内容；查询端据此说明"这份结论没核内容"，不许让 ``status=ok``
#: 冒充"内容也验过了"。
COVERAGE_SCOPE = "volume"
COVERAGE_FINGERPRINT = "none"
COVERAGE_NOTE = (
    "启动自检只比体积与架构指纹，未做内容摘要核对；"
    "要确认内容一致请用 pull --check --checksum"
)

#: 各状态对应的下一步建议（查询端直接展示，不必自己维护文案）
ADVICE = {
    "ok": "",
    "drift": "账本与本地实测不符：判档结论可能偏乐观，重跑 tools/e36_backfill.py --write 刷新快照",
    "timeout": "自检超出时间预算未出结论，可调大 TDS_DRIFT_SELFTEST_DEADLINE",
    "skip": "未找到 models 目录，可用 TDS_MODELS_ROOT 指定",
    "error": "自检异常（已忽略，不影响宿主），详见 ComfyUI 日志",
}


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in _OFF


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return default


def default_models_root():
    """按安装位置反推 ``<ComfyUI>/models``；不成立时返回 None。

    tds/registry/selftest.py -> registry -> tds -> TDS -> custom_nodes -> ComfyUI
    """
    env = os.environ.get("TDS_MODELS_ROOT")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    comfy = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(here))))
    root = os.path.join(comfy, "models")
    return root if os.path.isdir(root) else None


def run_selftest(root=None, exts=None, deadline_s=DEFAULT_DEADLINE_S) -> dict:
    """同步执行一次自检，返回结论字典（永不抛异常）。

    status: ok / drift / timeout / skip / error
    """
    started = time.monotonic()
    out = {
        "status": "ok",
        "root": None,
        "elapsed_s": 0.0,
        "entries": 0,
        "checked": 0,
        "stats": {},
        "errors": [],
        "warns": [],
        "reason": "",
    }
    try:
        root = root or default_models_root()
        out["root"] = root
        if not root or not os.path.isdir(root):
            out["status"] = "skip"
            out["reason"] = "models 目录不存在（用 TDS_MODELS_ROOT 指定）"
            return _finish(out, started)

        index = _drift.index_local(root, exts=exts or EXTS)
        if time.monotonic() - started > deadline_s:
            # 建索引已经吃掉预算：不判结论，宁可不说话也不错判
            out["status"] = "timeout"
            out["reason"] = "建本地索引超出 {}s 预算".format(deadline_s)
            return _finish(out, started)

        specs = list(_catalog.load_catalog().values())
        archs = _drift.index_archs(root)
        if time.monotonic() - started > deadline_s:
            out["status"] = "timeout"
            out["reason"] = "架构指纹索引超出 {}s 预算".format(deadline_s)
            return _finish(out, started)

        reports = _drift.scan(specs, index, include_not_present=False, archs=archs)
        out["entries"] = len(specs)
        #: E46：真正参与比对的条数（``entries`` 是账本条目总数，两者别混）
        out["checked"] = len(reports)
        out["stats"] = _drift.summarize(reports)
        out["errors"] = [r.key for r in reports if r.is_error]
        out["warns"] = [r.key for r in reports if r.is_warn]
        out["status"] = "drift" if out["errors"] else "ok"
    except Exception as exc:  # noqa: BLE001 —— 自检绝不允许影响宿主
        out["status"] = "error"
        out["reason"] = "{}: {}".format(type(exc).__name__, exc)
        LOG.debug("[TDS] 账本自检异常", exc_info=True)
    return _finish(out, started)


def _finish(out: dict, started: float) -> dict:
    out["elapsed_s"] = round(time.monotonic() - started, 3)
    out["checked_at"] = time.time()
    with _LAST_LOCK:
        _LAST.clear()
        _LAST.update(out)
    return out


def log_result(result: dict, logger=None) -> None:
    log = logger or LOG
    status = result.get("status")
    if status == "ok":
        log.info(
            "[TDS] 账本自检通过（%s 条 / %.2fs）",
            result.get("entries"),
            result.get("elapsed_s"),
        )
    elif status == "drift":
        errors = result.get("errors") or []
        shown = "、".join(errors[:5])
        more = "" if len(errors) <= 5 else " 等 {} 条".format(len(errors))
        log.warning(
            "[TDS] 账本与本地实测不符：%s%s。判档结论可能偏乐观，"
            "重跑 tools/e36_backfill.py --write 刷新快照",
            shown,
            more,
        )
    elif status == "timeout":
        log.info("[TDS] 账本自检跳过：%s", result.get("reason"))
    elif status == "skip":
        log.debug("[TDS] 账本自检跳过：%s", result.get("reason"))
    elif status == "error":
        log.warning("[TDS] 账本自检异常（已忽略）：%s", result.get("reason"))


def start_background_selftest(root=None, delay_s=None, deadline_s=None, logger=None):
    """后台起一次自检；关闭时返回 None，已在跑/跑过返回既有线程。

    调用方（宿主插件）拿到返回值只为便于测试观察，**不得 join**。
    """
    if not _env_flag("TDS_DRIFT_SELFTEST", True):
        global _DISABLED
        _DISABLED = True
        return None
    root = root or default_models_root()
    delay = _env_float("TDS_DRIFT_SELFTEST_DELAY", DEFAULT_DELAY_S) if delay_s is None else delay_s
    deadline = (
        _env_float("TDS_DRIFT_SELFTEST_DEADLINE", DEFAULT_DEADLINE_S)
        if deadline_s is None
        else deadline_s
    )
    key = root or ""
    with _LOCK:
        existing = _STARTED.get(key)
        if existing is not None and existing.is_alive():
            return existing

        def _run():
            if delay > 0:
                time.sleep(delay)
            log_result(run_selftest(root=root, deadline_s=deadline), logger=logger)

        thread = threading.Thread(target=_run, name="tds-drift-selftest", daemon=True)
        _STARTED[key] = thread
        thread.start()
    return thread


def last_result() -> dict:
    """最近一次自检结论的副本；没跑过返回空字典。**只读缓存，不触发扫描。**"""
    with _LAST_LOCK:
        return dict(_LAST)


def status_payload(now=None, stale_after_s=None) -> dict:
    """给查询端（HTTP / 界面）用的只读状态。纯内存读，毫秒级返回。

    ``state`` 与 ``status`` 是两个维度，别混：

    * ``state``：这条结论现在处于什么阶段 —— ``disabled``（开关关了）/ ``running``
      （正在扫）/ ``pending``（已排队但还没出结论）/ ``done``；
    * ``status``：结论本身 —— ``ok`` / ``drift`` / ``timeout`` / ``skip`` / ``error``。

    分开的理由：前端要能区分"还没算"和"算了但不算数"。把 ``pending`` 混进 ``status``
    会让界面显示一个并不存在的结论。
    """
    now = time.time() if now is None else now
    stale_after = (
        _env_float("TDS_LEDGER_STALE_AFTER", DEFAULT_STALE_AFTER_S)
        if stale_after_s is None
        else stale_after_s
    )
    last = last_result()

    with _LOCK:
        running = any(t.is_alive() for t in _STARTED.values())

    if _DISABLED:
        state = "disabled"
    elif running:
        state = "running"
    elif not last:
        state = "pending"
    else:
        state = "done"

    payload = {
        "state": state,
        "status": last.get("status"),
        "advice": ADVICE.get(last.get("status") or "", ""),
        "root": last.get("root"),
        "entries": last.get("entries", 0),
        "checked": last.get("checked", 0),
        "errors": list(last.get("errors") or []),
        "warns": list(last.get("warns") or []),
        "stats": dict(last.get("stats") or {}),
        "elapsed_s": last.get("elapsed_s"),
        "reason": last.get("reason", ""),
        #: E46：这份结论覆盖到哪一步。``scope=volume`` 表示只核了体积，
        #: ``fingerprint=none`` 表示没读内容——界面不能把 ok 说成"内容验过"。
        "coverage": {
            "scope": COVERAGE_SCOPE,
            "fingerprint": COVERAGE_FINGERPRINT,
            "entries": last.get("entries", 0),
            "checked": last.get("checked", 0),
            "note": COVERAGE_NOTE,
        },
        "checked_at": None,
        "age_s": None,
        "stale": False,
        "stale_after_s": stale_after,
    }
    checked = last.get("checked_at")
    if checked:
        payload["checked_at"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(checked))
        age = max(0.0, now - float(checked))
        payload["age_s"] = round(age, 1)
        payload["stale"] = bool(stale_after and age > stale_after)
        if payload["stale"]:
            # 结论过期不等于错，但不能再当"当前事实"用
            payload["advice"] = payload["advice"] or "结论已超过 {}s，重启或手动巡检可刷新".format(
                int(stale_after)
            )
    return payload


def reset_for_tests() -> None:
    """清空幂等登记与结论缓存（仅测试用）。"""
    global _DISABLED
    with _LOCK:
        _STARTED.clear()
    with _LAST_LOCK:
        _LAST.clear()
    _DISABLED = False

