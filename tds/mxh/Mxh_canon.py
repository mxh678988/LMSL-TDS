# -*- coding: utf-8 -*-
"""Mxh_canon —— Mxh 底层第一层（L0）：同一件东西，永远写成同一串字节。

三条规矩：
  一、同样的东西写成同样字节：键按码位升序、无空格、UTF-8、结尾不加换行；
  二、不认识的东西不瞎写：float / bytes / 自定义对象一律拒写，宁可当场报错；
  三、写完能回头对：Mxh_canon_check() 把写出的字节读回来再写一遍，与原物逐字相等才算数。

只管字节一致，不判业务对错（Mxh 底座 L0）。
"""

from __future__ import annotations

import json
from typing import Any, List

__all__ = [
    "MXH_CANON_VERSION",
    "MXH_CANON_MAXDEPTH",
    "Mxh_CanonError",
    "Mxh_canon_text",
    "Mxh_canon_bytes",
    "Mxh_canon_load",
    "Mxh_canon_check",
]

MXH_CANON_VERSION = "Mxh-canon v1"
MXH_CANON_MAXDEPTH = 64


class Mxh_CanonError(ValueError):
    """写不成确定字节：不是字节层的错，是送进来的东西本身不该这么写。"""


def _str(v: str) -> str:
    return json.dumps(v, ensure_ascii=False)


def _enc(v: Any, where: str, depth: int, seen: frozenset) -> str:
    if depth > MXH_CANON_MAXDEPTH:
        raise Mxh_CanonError("嵌套超过 {} 层（{}）".format(MXH_CANON_MAXDEPTH, where))
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, int):
        return str(int(v))
    if isinstance(v, float):
        raise Mxh_CanonError(
            "{} 是浮点数：浮点跨机器写法不一，拒写（整数值请先转 int）".format(where))
    if isinstance(v, str):
        return _str(v)
    if isinstance(v, bytes):
        raise Mxh_CanonError("{} 是字节串：请先 base64 成文本".format(where))
    if isinstance(v, (list, tuple)):
        if id(v) in seen:
            raise Mxh_CanonError("{} 里绕回自己".format(where))
        inner = seen | {id(v)}
        return "[" + ",".join(
            _enc(x, "{}[{}]".format(where, i), depth + 1, inner)
            for i, x in enumerate(v)) + "]"
    if isinstance(v, dict):
        if id(v) in seen:
            raise Mxh_CanonError("{} 里绕回自己".format(where))
        inner = seen | {id(v)}
        keys: List[str] = []
        for k in v.keys():
            if not isinstance(k, str):
                raise Mxh_CanonError(
                    "{} 的键 {!r} 不是字符串：键一律用字符串".format(where, k))
            keys.append(k)
        keys.sort()
        return "{" + ",".join(
            _str(k) + ":" + _enc(v[k], "{}.{}".format(where, k), depth + 1, inner)
            for k in keys) + "}"
    raise Mxh_CanonError(
        "{} 是 {} 类型：不认识的东西不瞎写".format(where, type(v).__name__))


def Mxh_canon_text(v: Any) -> str:
    """把东西写成那一串固定的文本；写不成抛 Mxh_CanonError。"""
    return _enc(v, "$", 0, frozenset())


def Mxh_canon_bytes(v: Any) -> bytes:
    """写出来的字节：UTF-8，无 BOM、无结尾换行。"""
    return Mxh_canon_text(v).encode("utf-8")


def Mxh_canon_load(raw: Any) -> Any:
    """把字节读回来；读不懂抛 Mxh_CanonError。"""
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = bytes(raw).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise Mxh_CanonError("这串字节不是 UTF-8：{}".format(exc))
    if not isinstance(raw, str):
        raise Mxh_CanonError("只读得回文本或字节：收到 {}".format(type(raw).__name__))
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise Mxh_CanonError("读不回来：{}".format(exc))


def Mxh_canon_check(v: Any) -> dict:
    """写一遍、读回来、再写一遍：三下都对上才算这串字节站得住。"""
    problems: List[str] = []
    try:
        one = Mxh_canon_bytes(v)
    except Mxh_CanonError as exc:
        return {"ok": False, "bytes": 0, "problems": [str(exc)]}
    try:
        back = Mxh_canon_load(one)
        two = Mxh_canon_bytes(back)
    except Mxh_CanonError as exc:
        return {"ok": False, "bytes": len(one), "problems": [str(exc)]}
    if one != two:
        problems.append("读回来再写一遍，字节变了：不是确定写法")
    return {"ok": not problems, "bytes": len(one), "problems": problems}
