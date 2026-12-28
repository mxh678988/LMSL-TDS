# -*- coding: utf-8 -*-
"""下载意图登记（E62）：把"谁下的"从猜测变成留痕。

## 为什么需要这一层

E46 起就有一条始终没解决的边界：**ComfyUI 自带的下载按钮不归插件管**，
custom_node 拿不到那个按钮的点击，也拦不住管理器发起的下载。E53 于是改成
"拦不住就让它留痕"——审计未登记落盘，事后让用户看。但"事后看"只能回答
"这文件没人认领"，回答不了"它到底是谁下的"。

E62 补的是中间那一格：**下载动作发生时就把意图记下来**。

    E46 想做：拦住宿主按钮（做不到，插件形态不可解）
    E53 做的：事后审计出孤儿（能看见，但不知道来历）
    E62 做的：下载请求一发出就登记 repo + 文件名（知道"有人要下这个"）

三条互补：登记不阻断、不改变宿主行为，只在旁边记一笔。

## 这一层能证明什么、不能证明什么

登记的是**意图**，不是**结果**：用户点了下载，不代表文件写完了、也不代表
写下来的就是那个文件。所以证据强度分两档，与 E61 的硬/软口径一致：

| 情况 | 强度 | 理由 |
| --- | --- | --- |
| 登记时记了体积 且 与落盘文件逐字节一致 | hard | 名字 + 体积两条独立事实 |
| 只记了文件名（管理器请求体常不带体积） | soft | 只能算"有人在某时刻要下这个文件" |

soft 一律不升级成"已确认"（仍按 warn 留批次里）；另外还要过一道时间闸：
文件 mtime 明显早于登记时间，说明它不是这次下载的结果，不算命中。

## 纪律（与 sizes.py 同一套）

* **无仓库不记录**：没有 repo 就无法判断该记录何时失效，等于一条永不作废的假证据；
* **只收正数体积**：0 / 负数当"体积未知"处理，不写进记录（0 字节会让比对永远不等）；
* **source 白名单**：``browser`` / ``api`` / ``cli`` / ``log``，其它一律拒绝——
  证据链必须说得出"从哪儿知道的"；
* **坏文件降级**：JSON 损坏 → 空表，不抛；
* **有条数上限**：超出按登记时间裁剪旧的，避免日志式膨胀。

## 清理不用人手（E63）

登记表只在**写盘时**顺带整理，最多一天一次（``PRUNE_INTERVAL_S``），没有后台
定时器——插件没有可靠的常驻调度，宿主一关就没了；而"登记一笔"本身就是唯一
一定会发生的时机。

清理分两把尺子，别混：

| 场景 | 删除线 | 为什么 |
| --- | --- | --- |
| 判据有效（``TTL_DAYS``） | 30 天 | 超过就不算证据，但**照样留着**给人看 |
| 自动整理（``RETENTION_DAYS``） | 90 天 | 只删"远超有效期"的，避免后台抹掉用户还能用的记忆 |
| 手动 ``--prune`` | 30 天 | 用户明确要求清理，按证据口径删 |

时间读不出来（``at`` 坏掉）的行一律保留并单独计数（``undated``）：判不出新旧
就不替用户做删除决定。
"""

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from .errors import CatalogError

__all__ = [
    "VERSION",
    "SOURCES",
    "PRUNE_INTERVAL_S",
    "RETENTION_DAYS",
    "default_path",
    "disabled",
    "empty",
    "load",
    "save",
    "record",
    "record_many",
    "lookup",
    "prune",
    "prune_due",
    "prune_if_due",
    "save_with_prune",
    "describe",
]

VERSION = 1

_ENV_PATH = "TDS_REGISTRY_INTAKE"
_ENV_OFF = "TDS_REGISTRY_INTAKE_OFF"
_DEFAULT_NAME = "download_intents.json"
_OFF_VALUES = ("1", "true", "yes", "on")

#: 允许的来源标记：谁记的这笔账必须说得清。
#: ``browser`` 前端旁听、``api`` HTTP 调用方、``cli`` 手工登记、``log`` 日志旁听。
SOURCES: Tuple[str, ...] = ("browser", "api", "cli", "log")

#: 登记有效期（天）。过期记录不再参与判据，但不会被静默删除——
#: 用户在 ``intake`` 列表里仍能看到它，知道自己下过、且已经超期。
TTL_DAYS = 30

#: 文件 mtime 允许比登记时间早这么多秒（时钟误差 / 写入起点早于请求落账）
MTIME_TOLERANCE_S = 300

#: 记录条数上限（超出按登记时间裁旧）
MAX_ENTRIES = 5000

#: 自动整理间隔（秒）。登记表在**写盘时**顺带清理，最多一天动一次。
PRUNE_INTERVAL_S = 86400.0

#: 自动整理只删"远超有效期"的记录（90 天 = 3 倍 TTL）。
#: 过期（30 天）只是"不再算证据"，不代表用户不想再看到它；手动 ``--prune``
#: 才是按 TTL 清理的那把刀。两条口径分开，避免后台悄悄抹掉用户还能用的记忆。
RETENTION_DAYS = 90

#: 管理器请求体里可能出现的仓库/文件字段名（不同版本叫法不一样，都认）
_REPO_FIELDS = ("repository", "repo", "repo_id", "repository_id", "target")
_FILE_FIELDS = ("files", "file", "filename", "filenames", "name")


def _data_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def default_path() -> str:
    raw = (os.environ.get(_ENV_PATH) or "").strip()
    if raw:
        return raw
    return os.path.join(_data_dir(), _DEFAULT_NAME)


def disabled() -> bool:
    """是否跳过登记（A/B 对照与排障用；关掉后反查不再看意图证据）。"""
    return (os.environ.get(_ENV_OFF) or "").strip().lower() in _OFF_VALUES


def empty() -> Dict[str, Any]:
    return {"version": VERSION, "entries": [], "pruned_at": ""}


def _norm_name(raw: Any) -> str:
    """把文件名/相对路径规整成 posix 形式；挡掉穿越与绝对路径。"""
    text = str(raw or "").replace("\\", "/").strip()
    if not text:
        return ""
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise CatalogError("文件名不允许包含 '..'")
    if not parts:
        return ""
    # 只保留最后两段：管理器给的常常是 "split_files/text_encoders/clip_l.safetensors"，
    # 落到本机后目录结构未必一样，判据按"末段名 + 末两段"匹配即可。
    return "/".join(parts[-2:])


def _base(name: str) -> str:
    return str(name or "").rsplit("/", 1)[-1]


def _coerce(raw: Any) -> Dict[str, Any]:
    out = empty()
    if not isinstance(raw, dict):
        return out
    entries = raw.get("entries")
    if not isinstance(entries, list):
        return out
    for row in entries:
        if not isinstance(row, dict):
            continue
        repo = str(row.get("repo") or "").strip()
        name = str(row.get("file") or "").strip()
        if not repo or not name:
            continue
        try:
            size = int(row.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        source = str(row.get("source") or "").strip()
        out["entries"].append({
            "repo": repo,
            "file": name,
            "size": size if size > 0 else 0,
            "at": str(row.get("at") or ""),
            "source": source if source in SOURCES else "api",
        })
    # E63：整理时间戳也属于登记表状态，必须跟着一起存。丢掉它 → 每次写盘
    # 都以为"从没整理过"，变成每点一次下载就扫一遍全表。
    stamp = str(raw.get("pruned_at") or "").strip()
    if _parse_at(stamp) > 0:
        out["pruned_at"] = stamp
    return out


def load(path: Optional[str] = None) -> Dict[str, Any]:
    target = path or default_path()
    try:
        with open(target, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return empty()
    return _coerce(raw)


def save(store: Dict[str, Any], path: Optional[str] = None) -> str:
    """原子写回（临时文件 + ``os.replace``）。"""
    target = path or default_path()
    parent = os.path.dirname(os.path.abspath(target))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    payload = _coerce(store)
    payload["version"] = VERSION
    tmp = target + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, target)
    return target


def _now_iso(at: Optional[float] = None) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(at or time.time()))


def _parse_at(text: Any) -> float:
    raw = str(text or "").strip()
    if not raw:
        return 0.0
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return time.mktime(time.strptime(raw[:19], fmt))
        except (ValueError, TypeError):
            continue
    return 0.0


def record_many(
    store: Dict[str, Any],
    repo: str,
    files: Any,
    sizes: Optional[Dict[str, Any]] = None,
    source: str = "api",
    at: Optional[float] = None,
) -> Dict[str, Any]:
    """登记一次下载意图（可带多个文件），返回本次实际写入的条目。

    ``files`` 接受字符串或列表；``sizes`` 是 ``{文件名: 字节数}``。
    同一个 ``(repo, 文件)`` 重复登记只刷新时间，不追加——重复点击不该长出重复证据。
    """
    repo = str(repo or "").strip()
    if not repo:
        # 没有仓库就无法判断"这条记录什么时候该失效"，宁可不记。
        raise CatalogError("缺少仓库名，无法登记下载意图")
    tag = str(source or "api").strip()
    if tag not in SOURCES:
        raise CatalogError("未知的登记来源：{}".format(source))
    if isinstance(files, str):
        items: List[Any] = [files]
    elif isinstance(files, (list, tuple, set)):
        items = list(files)
    else:
        raise CatalogError("files 必须是文件名或文件名列表")
    stamp = float(at or time.time())
    when = _now_iso(stamp)
    # 体积表也按同一套规则归一：调用方给的是仓库原始路径（可能是
    # ``split_files/diffusion_models/x.safetensors``），而登记名只保留末两段，
    # 只按原名查会查不到，登记就白白丢掉体积这条最硬的证据。
    size_by_name: Dict[str, int] = {}
    for raw_key, raw_val in (sizes or {}).items():
        try:
            val = int(raw_val)
        except (TypeError, ValueError):
            continue
        if val <= 0:
            continue
        text = str(raw_key or "")
        size_by_name.setdefault(_base(text), val)
        try:
            size_by_name.setdefault(_norm_name(text), val)
        except CatalogError:
            continue
    written: List[Dict[str, Any]] = []
    skipped: List[str] = []
    # E63 性能：先把本批要写入的行按 (repo, 文件名) 归并，再一次性改主表。
    # 旧写法每写一行就重建一遍全表并整体排序，一批 N 行就是 N 次全表扫描 + N 次
    # 全表排序（``record_many`` 被循环调用时退化成 O(n²·log n)，5000 条登记能吃掉
    # 近三分钟）。归并后：主表只扫一遍、只在真的超容量时才排一次序。
    merged: Dict[Any, Dict[str, Any]] = {}
    for raw in items:
        try:
            name = _norm_name(raw)
        except CatalogError:
            # 单个文件名不合法不该连累整批：登记是"顺手记一笔"，不是安全检查。
            # 记不下就跳过，把它回给调用方看一眼，好过整批丢光。
            skipped.append(str(raw)[:120])
            continue
        if not name:
            skipped.append(str(raw)[:120])
            continue
        size = int(size_by_name.get(_base(name)) or size_by_name.get(name) or 0)
        row = {
            "repo": repo,
            "file": name,
            "size": size if size > 0 else 0,
            "at": when,
            "source": tag,
        }
        written.append(row)
        # 同 (repo, file) 覆盖：保留最新一次登记；批内重复出现时以最后一次为准，
        # 位置也挪到最后一次出现处（与逐条追加的旧语义保持一致）。
        key = (repo, _base(name))
        merged.pop(key, None)
        merged[key] = row
    if merged:
        kept = [
            e for e in store.get("entries") or []
            if (e.get("repo"), _base(e.get("file"))) not in merged
        ]
        kept.extend(merged.values())
        if len(kept) > MAX_ENTRIES:
            # 超容量才需要重排：先按登记时间升序，再留最新 MAX_ENTRIES 条。
            kept.sort(key=lambda e: _parse_at(e.get("at")))
            kept = kept[-MAX_ENTRIES:]
        store["entries"] = kept
    return {"recorded": written, "count": len(written), "skipped": skipped}


def record(store: Dict[str, Any], repo: str, file: str, size: int = 0,
           source: str = "api", at: Optional[float] = None) -> Dict[str, Any]:
    """单文件登记的薄封装。"""
    return record_many(
        store, repo, [file], sizes={_base(str(file)): size}, source=source, at=at
    )


def lookup(
    store: Dict[str, Any],
    name: str,
    size: Optional[int] = None,
    mtime: Optional[float] = None,
    now: Optional[float] = None,
    ttl_days: int = TTL_DAYS,
) -> Dict[str, Any]:
    """查这份文件有没有对应的下载登记。

    返回：``{hit, strength, repo, at, age_days, size_match, expired, reason}``。
    ``hit`` 只在"登记未过期 且 文件不比登记更老"时为真。
    """
    out: Dict[str, Any] = {
        "available": True,
        "hit": False,
        "strength": "",
        "repo": "",
        "at": "",
        "age_days": 0.0,
        "size_match": None,
        "expired": False,
        "reason": "",
        "file": _norm_name(name),
    }
    if not out["file"]:
        out["reason"] = "文件名不合法，跳过意图核对"
        return out
    base = _base(out["file"])
    stamp = float(now or time.time())
    ttl = max(1, int(ttl_days)) * 86400.0
    cands = [
        e for e in (store.get("entries") or [])
        if _base(e.get("file")) == base
    ]
    if not cands:
        out["reason"] = "没有该文件名的下载登记"
        return out
    cands.sort(key=lambda e: _parse_at(e.get("at")), reverse=True)
    stale = 0
    ahead = 0
    mismatch = 0
    for row in cands:
        at = _parse_at(row.get("at"))
        if at <= 0:
            continue
        age = (stamp - at) / 86400.0
        if ttl and (stamp - at) > ttl:
            stale += 1
            continue
        # 文件比登记还老：它不可能是这次下载的产物（容差 5 分钟）
        if mtime and at and (float(mtime) + MTIME_TOLERANCE_S) < at:
            ahead += 1
            continue
        declared = int(row.get("size") or 0)
        size_match: Optional[bool] = None
        if declared > 0 and size:
            size_match = int(declared) == int(size)
            if not size_match:
                # 体积明确不符：这不是那次登记要下的文件，继续看别的记录
                mismatch += 1
                continue
        out.update({
            "hit": True,
            "strength": "hard" if size_match else "soft",
            "repo": str(row.get("repo") or ""),
            "at": str(row.get("at") or ""),
            "age_days": round(age, 2),
            "size_match": size_match,
            "expired": False,
            "reason": "登记体积与落盘文件一致" if size_match
                      else "仅按文件名与登记时间命中（未记体积）",
        })
        return out
    out["expired"] = bool(stale)
    if stale:
        out["reason"] = "登记已超过 {} 天，不再作为证据（共 {} 条）".format(
            ttl_days, stale
        )
    elif ahead:
        out["reason"] = "文件比登记时间更早，不是该次下载的产物"
    elif mismatch:
        # 有登记、但体积对不上：必须说出来，否则界面会显示"无任何证据命中"，
        # 让人误以为从来没人登记过——而实际上有一条被当场否掉的登记。
        out["reason"] = "有登记但体积与落盘不符，不采信（共 {} 条）".format(mismatch)
    return out


def prune(store: Dict[str, Any], now: Optional[float] = None,
          ttl_days: int = TTL_DAYS) -> Dict[str, Any]:
    """删掉超过 ``ttl_days`` 的登记，返回 ``{removed, kept, undated}``。

    只动登记表，不碰任何权重文件；顺手把 ``pruned_at`` 记成这次的时间——
    手动清理和自动清理共用同一把尺子，否则自动那套会以为"从没整理过"。
    """
    stamp = float(now or time.time())
    ttl = max(1, int(ttl_days)) * 86400.0
    kept: List[Dict[str, Any]] = []
    removed = 0
    undated = 0
    for row in store.get("entries") or []:
        at = _parse_at(row.get("at"))
        if not at:
            # 时间读不出来的行无法判新旧：宁可留着，也不替用户下"该删"的决定。
            undated += 1
            kept.append(row)
            continue
        if (stamp - at) > ttl:
            removed += 1
            continue
        kept.append(row)
    store["entries"] = kept
    store["pruned_at"] = _now_iso(stamp)
    return {"removed": removed, "kept": len(kept), "undated": undated,
            "pruned_at": store["pruned_at"]}


def prune_due(store: Dict[str, Any], now: Optional[float] = None,
              interval_s: Optional[float] = None) -> bool:
    """是否到了自动整理的窗口（只读判断，不改任何东西）。"""
    stamp = float(now or time.time())
    gap = PRUNE_INTERVAL_S if interval_s is None else max(0.0, float(interval_s))
    last = _parse_at(store.get("pruned_at"))
    if last <= 0:
        # 老登记表没有这个字段 → 第一次写盘时整理一遍
        return True
    # 系统时间被往回调过：不能因此永久卡住（负间隔当"到期"处理）
    if last > stamp + MTIME_TOLERANCE_S:
        return True
    return (stamp - last) >= gap


def prune_if_due(
    store: Dict[str, Any],
    now: Optional[float] = None,
    interval_s: Optional[float] = None,
    retention_days: int = RETENTION_DAYS,
) -> Dict[str, Any]:
    """E63：写盘时顺带整理，一天最多一次。

    为什么挂在写盘上而不是定时器：插件没有可靠的后台调度（宿主一关就没了），
    而"登记一笔"本来就是唯一一定发生的时机；顺手多做一次线性扫描，比多养一条
    定时线程安全得多。没到期就**一点副作用都没有**（不写盘、不改 store）。
    """
    stamp = float(now or time.time())
    if not prune_due(store, now=stamp, interval_s=interval_s):
        last = _parse_at(store.get("pruned_at"))
        gap = PRUNE_INTERVAL_S if interval_s is None else max(0.0, float(interval_s))
        return {"ran": False, "removed": 0, "kept": len(store.get("entries") or []),
                "undated": 0, "pruned_at": str(store.get("pruned_at") or ""),
                "next_in_s": round(max(0.0, gap - (stamp - last)), 0)}
    res = prune(store, now=stamp, ttl_days=retention_days)
    res["ran"] = True
    res["retention_days"] = int(retention_days)
    res["next_in_s"] = round(PRUNE_INTERVAL_S if interval_s is None else float(interval_s), 0)
    return res


def save_with_prune(store: Dict[str, Any], now: Optional[float] = None,
                    force: bool = False, path: Optional[str] = None) -> Dict[str, Any]:
    """整理（到期才做，``force`` 强制）+ 一次落盘，返回整理结果与落盘路径。

    给出这个薄封装的目的是**只有一条写盘路径**：谁都不用自己拼
    ``prune`` + ``save``，也就不会出现"只存不清"或"清了没存"的半截状态。
    """
    res = prune(store, now=now) if force else prune_if_due(store, now=now)
    if force:
        # ``prune`` 本身没有 ran 字段，这里补上，调用方不必区分两条分支
        res["ran"] = True
    elif not res.get("ran"):
        return {"ran": False, "removed": 0, "kept": res.get("kept", 0),
                "undated": 0, "pruned_at": res.get("pruned_at", ""),
                "next_in_s": res.get("next_in_s", 0), "path": default_path()}
    target = save(store, path=path)
    return {**res, "path": target}


def describe(row: Dict[str, Any]) -> str:
    """一条登记的人话（CLI/日志共用）。"""
    size = int(row.get("size") or 0)
    tail = "{:.1f} GB".format(size / 1024.0 ** 3) if size >= 1024 ** 3 else (
        "{:.1f} MB".format(size / 1024.0 ** 2) if size else "体积未知"
    )
    return "{} ← {}（{}，{}，来源 {}）".format(
        row.get("file"), row.get("repo"), row.get("at"), tail,
        row.get("source") or "api",
    )


def parse_request_body(body: Any) -> List[Dict[str, Any]]:
    """从宿主/管理器风格的请求体里抽出``(repo, 文件清单)``。

    这是 E62 的关键适配点：管理器不同版本的字段名不一样，且有时把参数塞进
    ``params`` / ``data`` 子对象，有时是字符串。这里只做**保守识别**——
    抽不出来就返回空列表（宁可不记，也不要记错一条假证据）。
    """
    found: List[Dict[str, Any]] = []
    if isinstance(body, (bytes, bytearray)):
        try:
            body = body.decode("utf-8", "replace")
        except Exception:                               # noqa: BLE001
            return found
    if isinstance(body, str):
        # 宿主有的走 JSON 请求体、有的把整串塞进表单字段，两种都得认
        text = body.strip()
        if not text or text[0] not in "{[":
            return found
        try:
            body = json.loads(text)
        except (TypeError, ValueError):
            return found
    if isinstance(body, list):
        # 管理器批量下载时整个 body 就是数组
        body = {"items": body}
    if not isinstance(body, dict):
        return found
    queue = [body]
    seen = 0
    while queue and seen < 8:
        cur = queue.pop(0)
        seen += 1
        if not isinstance(cur, dict):
            continue
        repo = ""
        for field in _REPO_FIELDS:
            val = cur.get(field)
            if isinstance(val, str) and "/" in val and val.strip():
                repo = val.strip()
                break
        files: List[str] = []
        for field in _FILE_FIELDS:
            val = cur.get(field)
            if isinstance(val, str) and val.strip():
                files.append(val.strip())
            elif isinstance(val, (list, tuple)):
                files.extend(str(v).strip() for v in val if str(v).strip())
        if repo and files:
            found.append({"repo": repo, "files": files})
        for key in ("params", "data", "kwargs", "payload", "item", "items"):
            val = cur.get(key)
            if isinstance(val, dict):
                queue.append(val)
            elif isinstance(val, (list, tuple)):
                queue.extend(v for v in val if isinstance(v, dict))
    return found
