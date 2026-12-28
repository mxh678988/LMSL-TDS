"""端点熔断（E51）：下载或核对连续出错时，把这个源摘掉，换下一个源再试。

为什么非做不可
--------------
E44~E50 已经把"这份落盘文件是不是账本登记的那一份"判得很准了：默认下载后全量核对，
不符就给 rc3，还能 `--repair` 归档坏文件并"就地重下一次"。但那段重下走的是**同一个端点**。
如果坏字节正是这个镜像吐出来的（CDN 缓存污染、中间设备改写、镜像同步残缺、运营商劫持
注入错误页），归档重下拿回来的还是同一份坏货——判得再准，也只是把同一件事再演一遍，
最后仍然 rc3 收场。**不换源，等于没修。**

本模块只解决一件事：记住"哪个端点刚刚连续坑了我几次"，并给出下一次该先试谁。
它不下载、不校验、不改落盘文件，也不判断文件好坏（那是 ``verify`` / ``gate`` 的活）。

三条硬口径
----------
1. **只记远端能负责的错**。内容不符、传输失败、远端缺文件算端点的账；磁盘满、权限、
   本地文件被占用**不算**——把本地问题记到端点头上，会让好端点被冤枉地拉黑。
2. **本地异常不外抛**。熔断状态是旁路记忆，写盘失败、文件被写坏都只能降级为
   "这次没记住"（``persisted=False``），绝不能让下载因为记账失败而失败。
3. **熔断不是永久封杀**。连续 ``THRESHOLD`` 次失败才开放；冷却 ``COOLDOWN_S`` 后自动
   半开（重新参与候选）。端点只是"暂时别先试它"，不是"永不用它"。
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence

from .errors import DownloadError, IntegrityError

__all__ = [
    "KIND_CONTENT",
    "KIND_TRANSPORT",
    "KIND_MISSING",
    "THRESHOLD",
    "COOLDOWN_S",
    "classify",
    "state_path",
    "load",
    "record_failure",
    "record_success",
    "status",
    "is_open",
    "order",
    "snapshot",
    "reset",
]

#: 落盘内容与账本摘要不符 —— 最该换源的一类
KIND_CONTENT = "content"
#: 连不上 / HTTP 5xx / 读到一半断流 —— 换源常有奇效
KIND_TRANSPORT = "transport"
#: 远端 404/403 —— 镜像缺文件；官方源可能有
KIND_MISSING = "missing"

KIND_TEXT = {
    KIND_CONTENT: "内容不符",
    KIND_TRANSPORT: "传输失败",
    KIND_MISSING: "远端缺文件",
}

#: 连续失败多少次后摘除该端点
THRESHOLD = 2
#: 摘除后多久自动半开（秒）
COOLDOWN_S = 1800.0

_ENV_STATE = "TDS_BREAKER_STATE"
_STATE_FILE = "endpoint_breaker.json"
_VERSION = 1


def state_path(path: Optional[str] = None) -> str:
    """熔断状态文件的位置：显式参数 > ``TDS_BREAKER_STATE`` > ``~/.tds/endpoint_breaker.json``。"""
    explicit = path or os.environ.get(_ENV_STATE)
    if explicit and str(explicit).strip():
        return os.path.abspath(str(explicit).strip())
    return os.path.join(os.path.expanduser("~"), ".tds", _STATE_FILE)


def _blank() -> Dict[str, Any]:
    return {"version": _VERSION, "endpoints": {}}


def load(path: Optional[str] = None) -> Dict[str, Any]:
    """读状态；文件不存在、坏 JSON、版本不符一律返回空态，不抛异常。"""
    target = state_path(path)
    try:
        with open(target, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        return _blank()
    if not isinstance(raw, dict):
        return _blank()
    rows = raw.get("endpoints")
    if not isinstance(rows, dict):
        return _blank()
    return {"version": int(raw.get("version") or _VERSION), "endpoints": rows}


def _save(state: Dict[str, Any], path: Optional[str] = None) -> bool:
    """原子写盘（先写 ``.tmp`` 再 ``os.replace``）。返回是否真的写成功。

    写失败**不上抛**：记账是旁路能力，磁盘满 / 目录只读时只能承认"没记住"，
    让下载按原逻辑继续，比因为记账失败而中断下载合理得多。
    """
    target = state_path(path)
    payload = {"version": _VERSION, "endpoints": state.get("endpoints") or {}}
    try:
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, target)
        return True
    except OSError:
        try:
            os.remove(target + ".tmp")
        except OSError:
            pass
        return False


def _norm(endpoint: str) -> str:
    return str(endpoint or "").strip().rstrip("/")


def classify(exc: BaseException) -> str:
    """把异常归成端点责任的三类之一；本地问题返回空串（不该记账）。"""
    if isinstance(exc, IntegrityError):
        return KIND_CONTENT
    if isinstance(exc, DownloadError):
        text = str(exc)
        # 镜像没这份文件：本地没问题，官方源大概率有
        if "HTTP 404" in text or "HTTP 403" in text or "HTTP 410" in text:
            return KIND_MISSING
        return KIND_TRANSPORT
    # 磁盘满、权限、被占用等本地错误——不是端点的错
    return ""


def _row(state: Dict[str, Any], endpoint: str) -> Dict[str, Any]:
    return (state.get("endpoints") or {}).get(_norm(endpoint)) or {}


def is_open(
    row_or_endpoint: Any,
    now: Optional[float] = None,
    cooldown_s: float = COOLDOWN_S,
) -> bool:
    """该端点当前是否处于熔断期。

    冷却到点即视为半开：**不**自动清账，只允许重新参与候选——下一次真的成功了
    才清账，失败则立刻重新摘除（计数从零重算，但连续两次就又会摘）。
    """
    if isinstance(row_or_endpoint, str):
        row = status(row_or_endpoint)
    else:
        row = dict(row_or_endpoint or {})
    opened_at = row.get("opened_at")
    if not opened_at:
        return False
    clock = time.time() if now is None else float(now)
    try:
        elapsed = clock - float(opened_at)
    except (TypeError, ValueError):
        return False
    return elapsed < max(0.0, float(cooldown_s))


def record_failure(
    endpoint: str,
    kind: str = KIND_CONTENT,
    reason: str = "",
    repo: str = "",
    now: Optional[float] = None,
    path: Optional[str] = None,
    threshold: int = THRESHOLD,
    cooldown_s: float = COOLDOWN_S,
) -> Dict[str, Any]:
    """记一次失败；连续到阈值即开放熔断。返回该端点的最新状态行。"""
    name = _norm(endpoint)
    if not name:
        return {"endpoint": "", "persisted": False, "counted": False}
    clock = time.time() if now is None else float(now)
    state = load(path)
    rows = state.setdefault("endpoints", {})
    row = dict(rows.get(name) or {})
    # 冷却到点后的第一次失败按"半开试用失败"处理：计数清零重来。
    # 若沿用冷却前的计数，一次抖动就会立刻重新摘除，冷却等于白给。
    if row.get("opened_at") and not is_open(row, now=clock, cooldown_s=cooldown_s):
        row.pop("opened_at", None)
        row.pop("open_reason", None)
        row["consecutive_failures"] = 0
        row["half_open_probe"] = True
    row["consecutive_failures"] = int(row.get("consecutive_failures") or 0) + 1
    row["total_failures"] = int(row.get("total_failures") or 0) + 1
    row["last"] = {
        "kind": kind,
        "reason": str(reason or "")[:400],
        "repo": str(repo or ""),
        "at": clock,
    }
    if row["consecutive_failures"] >= max(1, int(threshold)) and not is_open(
        row, now=clock, cooldown_s=cooldown_s
    ):
        row["opened_at"] = clock
        row["open_reason"] = "{} 连续 {} 次".format(
            KIND_TEXT.get(kind, kind), row["consecutive_failures"]
        )
    rows[name] = row
    row["endpoint"] = name
    row["persisted"] = _save(state, path)
    row["counted"] = True
    row["open"] = is_open(row, now=clock, cooldown_s=cooldown_s)
    return row


def record_success(
    endpoint: str,
    now: Optional[float] = None,
    path: Optional[str] = None,
) -> Dict[str, Any]:
    """记一次成功：清连续失败计数与熔断标记（累计失败数保留，供诊断看历史）。"""
    name = _norm(endpoint)
    if not name:
        return {"endpoint": "", "persisted": False, "counted": False}
    clock = time.time() if now is None else float(now)
    state = load(path)
    rows = state.setdefault("endpoints", {})
    row = dict(rows.get(name) or {})
    row.pop("opened_at", None)
    row.pop("open_reason", None)
    row["consecutive_failures"] = 0
    row["total_success"] = int(row.get("total_success") or 0) + 1
    row["last_success_at"] = clock
    rows[name] = row
    row["endpoint"] = name
    row["persisted"] = _save(state, path)
    row["counted"] = True
    return row


def status(
    endpoint: str,
    now: Optional[float] = None,
    path: Optional[str] = None,
    cooldown_s: float = COOLDOWN_S,
) -> Dict[str, Any]:
    """单个端点的可读状态（不用来看盘，给 CLI/界面显示）。"""
    name = _norm(endpoint)
    row = dict(_row(load(path), name) or {})
    opened = is_open(row, now=now, cooldown_s=cooldown_s)
    return {
        "endpoint": name,
        "open": opened,
        "consecutive_failures": int(row.get("consecutive_failures") or 0),
        "total_failures": int(row.get("total_failures") or 0),
        "total_success": int(row.get("total_success") or 0),
        "opened_at": row.get("opened_at"),
        "open_reason": row.get("open_reason") or "",
        "last": row.get("last") or {},
        "text": _text(opened, row, now=now, cooldown_s=cooldown_s),
    }


def _text(
    opened: bool,
    row: Dict[str, Any],
    now: Optional[float] = None,
    cooldown_s: float = COOLDOWN_S,
) -> str:
    if opened:
        return "熔断中（{}），冷却后可再试".format(row.get("open_reason") or "连续失败")
    if row.get("opened_at"):
        return "已冷却，可回到候选"
    fails = int(row.get("consecutive_failures") or 0)
    if fails:
        return "连续失败 {} 次（到 {} 次即熔断）".format(fails, THRESHOLD)
    return "正常"


def order(
    candidates: Sequence[str],
    now: Optional[float] = None,
    path: Optional[str] = None,
    cooldown_s: float = COOLDOWN_S,
) -> Dict[str, List[str]]:
    """把候选端点排成 ``{"live": [...], "blocked": [...]}``，保持入参内的相对顺序。

    熔断中的端点不会消失——只是排到后面。调用方若发现 live 为空，应当把 blocked
    拿来用：**宁可试一个刚坑过的源，也不能让下载无从下手**。
    """
    live: List[str] = []
    blocked: List[str] = []
    seen = set()
    state = load(path)
    for raw in candidates or ():
        name = _norm(raw)
        if not name or name in seen:
            continue
        seen.add(name)
        if is_open(_row(state, name), now=now, cooldown_s=cooldown_s):
            blocked.append(name)
        else:
            live.append(name)
    return {"live": live, "blocked": blocked}


def snapshot(
    now: Optional[float] = None,
    path: Optional[str] = None,
    cooldown_s: float = COOLDOWN_S,
) -> Dict[str, Any]:
    """全量可读状态，供 ``endpoint --health`` 与诊断使用。"""
    state = load(path)
    rows = []
    for name in sorted(state.get("endpoints") or {}):
        rows.append(status(name, now=now, path=path, cooldown_s=cooldown_s))
    return {
        "path": state_path(path),
        "threshold": THRESHOLD,
        "cooldown_s": float(cooldown_s),
        "endpoints": rows,
        "open": [r["endpoint"] for r in rows if r["open"]],
    }


def reset(
    endpoint: Optional[str] = None,
    path: Optional[str] = None,
) -> Dict[str, Any]:
    """清账：给了 endpoint 只清它，否则清全部（"我确认这个源好了"用）。"""
    target = state_path(path)
    if endpoint:
        name = _norm(endpoint)
        state = load(path)
        rows = state.setdefault("endpoints", {})
        existed = name in rows
        rows.pop(name, None)
        return {"path": target, "cleared": [name] if existed else [], "persisted": _save(state, path)}
    cleared = sorted((load(path).get("endpoints") or {}).keys())
    return {"path": target, "cleared": cleared, "persisted": _save(_blank(), path)}
