# -*- coding: utf-8 -*-
"""E60：账本字节数缓存——把"账本没记体积"从永久缺省变成一次可补的外部核对。

为什么需要这一层
----------------
E58 给同名认领加上了体积闸：账本记了 ``sizes`` 时必须逐字节一致才算认领。
但账本条目**允许不记体积**（外置目录按项目分发时常见只写 repo+files），这类
条目一律退化为 ``declared_only``（弱认领）。弱认领的后果有两条，都不轻：

* 判据侧：``declared_only`` 不去区分"同名同体积"和"只是同名"，等于把体积闸
  对这条目录整体失效；
* 冲突侧：一个文件名能被多条弱认领同时认领，E59 的 ``ambiguous`` 大半由此而来——
  "账本自己都指不实它是哪个模型"。

所以缺的不是判据，是**数据**。本模块负责把这份数据存住并叠加回目录。

一条不能越的线：体积必须来自**独立于被审计文件**的来源
------------------------------------------------------
把本地文件的 ``stat`` 大小抄进账本，下一轮"体积一致"就变成同一件事说两遍——
这是自证，比不记体积更糟：它会让一个错误的归属获得"逐字节一致"这个最强的
形式上背书。因此本模块**只提供一个写入口** ``record()``，其唯一上调方是
``catalog.backfill_sizes()``，而那里的证据来源固定为远端仓库清单
（``catalog.probe_entry`` → ``list_remote_files``）。

为了让这条线不会被后来者顺手破掉，模块内**没有任何**从本地路径取体积的能力
（不 import ``os.stat`` / ``os.path.getsize``），并有测试直查源码守着。

数据形态（``data/catalog_sizes.json``，可用环境变量 ``TDS_REGISTRY_SIZES`` 覆盖）
--------------------------------------------------------------------------------
``{"version": 1, "entries": {key: {"repo": 仓, "files": {文件名: {"size": N,
"sha256": S}}, "source": "remote", "at": 时间}}}``

* 每个条目都带 ``repo``：仓库一换，旧体积立即作废——同名文件在不同仓里是
  两个不同的东西（``ae.safetensors`` 就有无数份）；
* 只认 ``size > 0``；
* 读失败一律降级成空缓存、不抛异常：缓存是加速器，不是正确性前提。
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from .errors import CatalogError

__all__ = [
    "VERSION",
    "default_path",
    "disabled",
    "empty",
    "load",
    "save",
    "record",
    "file_sizes",
    "apply_spec",
]

VERSION = 1

_ENV_PATH = "TDS_REGISTRY_SIZES"
_ENV_OFF = "TDS_REGISTRY_SIZES_OFF"
_DEFAULT_NAME = "catalog_sizes.json"
_OFF_VALUES = ("1", "true", "yes", "on")

#: 允许的来源标记。``remote`` = 远端仓库清单（唯一自动化来源）；
#: ``manual`` = 人工按官方页面抄录。两者都必须能说出"从哪儿知道的"。
SOURCES: Tuple[str, ...] = ("remote", "manual")


def _data_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def default_path() -> str:
    """缓存文件路径：环境变量优先，否则落在包的 data 目录。"""
    raw = (os.environ.get(_ENV_PATH) or "").strip()
    if raw:
        return raw
    return os.path.join(_data_dir(), _DEFAULT_NAME)


def disabled() -> bool:
    """是否整体停用缓存（用于 A/B 对照与排障）。"""
    return (os.environ.get(_ENV_OFF) or "").strip().lower() in _OFF_VALUES


def empty() -> Dict[str, Any]:
    return {"version": VERSION, "entries": {}}


def _coerce(raw: Any) -> Dict[str, Any]:
    """把任意读到的结构收敛成合法缓存；不认识的东西一律丢弃而非报错。"""
    out = empty()
    if not isinstance(raw, dict):
        return out
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        return out
    for key, row in entries.items():
        if not isinstance(key, str) or not key.strip() or not isinstance(row, dict):
            continue
        files: Dict[str, Dict[str, Any]] = {}
        raw_files = row.get("files")
        if isinstance(raw_files, dict):
            for name, cell in raw_files.items():
                if not isinstance(name, str) or not name.strip():
                    continue
                if not isinstance(cell, dict):
                    continue
                try:
                    size = int(cell.get("size") or 0)
                except (TypeError, ValueError):
                    continue
                if size <= 0:
                    continue
                item: Dict[str, Any] = {"size": size}
                sha = cell.get("sha256")
                if isinstance(sha, str) and sha.strip():
                    item["sha256"] = sha.strip()
                files[name] = item
        if not files:
            continue
        source = str(row.get("source") or "").strip()
        out["entries"][key] = {
            "repo": str(row.get("repo") or ""),
            "files": files,
            "source": source if source in SOURCES else "remote",
            "at": str(row.get("at") or ""),
        }
    return out


def load(path: Optional[str] = None) -> Dict[str, Any]:
    """读缓存；文件缺失、权限不足、JSON 损坏一律返回空缓存（不抛）。"""
    target = path or default_path()
    try:
        with open(target, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return empty()
    return _coerce(raw)


def save(cache: Dict[str, Any], path: Optional[str] = None) -> str:
    """原子写回（同目录临时文件 + ``os.replace``），返回实际写入路径。"""
    target = path or default_path()
    parent = os.path.dirname(os.path.abspath(target))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    payload = _coerce(cache)
    payload["version"] = VERSION
    tmp = target + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, target)
    return target


def record(
    cache: Dict[str, Any],
    key: str,
    repo: str,
    sizes: Dict[str, Any],
    checksums: Optional[Dict[str, Any]] = None,
    source: str = "remote",
    at: Optional[str] = None,
) -> int:
    """把一条"外部核对到的体积"写进缓存，返回被写入的文件数。

    ``repo`` 必须给出：没有仓库的体积无法判断失效，等于一条永远不会被作废的
    假证据。``key``/``repo`` 为空、体积非正、来源不认识，一律拒收。
    """
    if not isinstance(key, str) or not key.strip():
        raise CatalogError("sizes.record: key 不能为空")
    if not isinstance(repo, str) or not repo.strip():
        raise CatalogError("sizes.record: repo 不能为空（否则无法判断体积何时作废）")
    if source not in SOURCES:
        raise CatalogError("sizes.record: 未知来源「{}」".format(source))
    if not isinstance(cache, dict):
        raise CatalogError("sizes.record: cache 必须是 dict")

    row = cache.setdefault("entries", {}).setdefault(key.strip(), {})
    row["repo"] = repo.strip()
    row["source"] = source
    row["at"] = at or row.get("at") or ""
    files: Dict[str, Dict[str, Any]] = row.get("files")
    if not isinstance(files, dict):
        files = {}
        row["files"] = files

    written = 0
    sums = checksums or {}
    for name, raw in (sizes or {}).items():
        if not isinstance(name, str) or not name.strip():
            continue
        try:
            size = int(raw or 0)
        except (TypeError, ValueError):
            continue
        if size <= 0:
            continue
        cell: Dict[str, Any] = {"size": size}
        sha = sums.get(name)
        if isinstance(sha, str) and sha.strip():
            cell["sha256"] = sha.strip()
        elif isinstance(files.get(name), dict) and files[name].get("sha256"):
            cell["sha256"] = files[name]["sha256"]
        files[name] = cell
        written += 1
    if not written and not files:
        cache.get("entries", {}).pop(key.strip(), None)
    return written


def file_sizes(cache: Dict[str, Any], key: str, repo: str) -> Dict[str, int]:
    """取某条目已核对的体积；仓库对不上就当作没有（旧体积立即作废）。"""
    if not isinstance(cache, dict):
        return {}
    row = (cache.get("entries") or {}).get(str(key))
    if not isinstance(row, dict):
        return {}
    cached_repo = str(row.get("repo") or "").strip()
    if repo and cached_repo and cached_repo != str(repo).strip():
        return {}
    out: Dict[str, int] = {}
    for name, cell in (row.get("files") or {}).items():
        if isinstance(cell, dict):
            try:
                size = int(cell.get("size") or 0)
            except (TypeError, ValueError):
                continue
            if size > 0:
                out[str(name)] = size
    return out


def _has_glob(name: str) -> bool:
    return any(ch in name for ch in "*?[")


def apply_spec(spec: Any, cache: Dict[str, Any]) -> Tuple[Any, List[str]]:
    """用缓存补齐单个条目的 ``sizes``，返回 ``(新条目, 补齐的文件名)``。

    * 条目**已声明**的体积一律优先：缓存只补缺口，不改既有值（手工校准过的
      数字不该被一次批量核对抹掉）；
    * 声明的通配名（``model-*.safetensors``）会按缓存里的具体分片名展开后补齐，
      并把展开结果固化回 ``files``——与 ``probe_entry(with_sizes(files=...))``
      的既有做法一致；缓存里一个都对不上时保持原声明不动；
    * 条目形状不认识（测试用的假对象）时原样返回，不抛。
    """
    key = str(getattr(spec, "key", "") or "")
    repo = str(getattr(spec, "repo", "") or "")
    files = [str(f) for f in (getattr(spec, "files", ()) or ())]
    if not key or not files:
        return spec, []
    cached = file_sizes(cache, key, repo)
    if not cached:
        return spec, []

    current = getattr(spec, "sizes", None)
    current = dict(current) if isinstance(current, dict) else {}

    # 通配声明（``model-*.safetensors``）按缓存里的具体分片名展开。展开结果会
    # **固化**回 files——这与 ``probe_entry(with_sizes(files=...))`` 的既有做法
    # 一致（探针拿到具体名后本来就固化），不是这里新发明的语义；不固化的后果是
    # 永远凑不齐 size_complete，补齐等于白补。缓存里一个都对不上时保持原声明。
    new_files: List[str] = []
    filled: Dict[str, int] = {}
    for name in files:
        if _has_glob(name):
            from fnmatch import fnmatchcase

            matched = sorted(n for n in cached.keys() if fnmatchcase(n, name))
            if matched:
                for hit in matched:
                    if hit not in new_files:
                        new_files.append(hit)
                continue
        if name not in new_files:
            new_files.append(name)

    for name in new_files:
        if name not in cached:
            continue
        try:
            declared = int(current.get(name) or 0)
        except (TypeError, ValueError):
            declared = 0
        if declared > 0:
            continue
        filled[name] = int(cached[name])
    if not filled and tuple(new_files) == tuple(files):
        return spec, []

    merged = dict(current)
    merged.update(filled)
    files_changed = tuple(new_files) != tuple(files)
    try:
        import dataclasses

        if dataclasses.is_dataclass(spec):
            if files_changed:
                return (
                    dataclasses.replace(spec, sizes=merged, files=tuple(new_files)),
                    sorted(filled),
                )
            return dataclasses.replace(spec, sizes=merged), sorted(filled)
    except Exception:  # noqa: BLE001 — 非 dataclass 时走下面的通用赋值路径
        pass
    try:
        setattr(spec, "sizes", merged)
        if files_changed:
            setattr(spec, "files", tuple(new_files))
        return spec, sorted(filled)
    except Exception:  # noqa: BLE001
        return spec, []
