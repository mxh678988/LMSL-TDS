# -*- coding: utf-8 -*-
"""Mxh_ledger —— Mxh 底层第三层（L2）：问一次留一条，只增不改。

册子长这样：
    {"kind": "Mxh-ledger", "version": ..., "count": n, "items": [条, 条, ...]}
每条：
    {"no": 序号, "at": 时刻, "prev": 上一条的印, "digest": 本条的印, "sig": 签名, "body": {...}}

四条规矩：
  一、只增不改：已有那几条一个字都不动，改就当场拒；
  二、条条相连：本条 prev 记着上一条的印，抽掉一条链就断；
  三、写盘再读回：save 完 load 回来对账，条数、印、链都得对上；
  四、留据不等于判对错：只记「发生过」，不判「该不该」。
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

from .Mxh_canon import MXH_CANON_VERSION, Mxh_canon_bytes
from .Mxh_canon import Mxh_CanonError
from .Mxh_seal import MXH_DIGEST_LEN, Mxh_digest

__all__ = [
    "MXH_LEDGER_VERSION",
    "MXH_LEDGER_KIND",
    "MXH_LEDGER_DOMAIN",
    "Mxh_LedgerError",
    "Mxh_new_ledger",
    "Mxh_ledger_add",
    "Mxh_ledger_check",
    "Mxh_ledger_save",
    "Mxh_ledger_load",
    "Mxh_ledger_text",
]

MXH_LEDGER_VERSION = "Mxh-ledger v1"
MXH_LEDGER_KIND = "mxh_ledger"
MXH_LEDGER_DOMAIN = b"Mxh\x00ledger\x00v1\x00"
MXH_CHAIN_DOMAIN = b"Mxh\x00chain\x00v1\x00"
MXH_ITEM_FIELDS = ("no", "at", "prev", "digest", "sig", "body")


class Mxh_LedgerError(ValueError):
    """册子这一层出问题：想改旧条、链断了、条数对不上。"""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def Mxh_new_ledger(domain: Any = None) -> Dict[str, Any]:
    """起一本空册。"""
    led: Dict[str, Any] = {
        "kind": MXH_LEDGER_KIND,
        "version": MXH_LEDGER_VERSION,
        "count": 0,
        "items": [],
    }
    if domain is not None:
        led["domain"] = Mxh_digest({"d": domain}, MXH_LEDGER_DOMAIN)
    return led


def _chain_digest(no: int, prev: str, body_digest: str) -> str:
    return Mxh_digest({"no": no, "prev": prev, "body": body_digest}, MXH_CHAIN_DOMAIN)


def Mxh_ledger_add(ledger: Dict[str, Any], body: Any, sig: str = "",
                   at: Optional[str] = None) -> Dict[str, Any]:
    """往后添一条，返回新册；旧册一个字不动（不就地改）。"""
    if not isinstance(ledger, dict) or ledger.get("kind") != MXH_LEDGER_KIND:
        raise Mxh_LedgerError("这不是 Mxh 册子")
    items = ledger.get("items")
    if not isinstance(items, list):
        raise Mxh_LedgerError("册子的 items 不成形")
    if ledger.get("count") != len(items):
        raise Mxh_LedgerError("条数对不上：count={} 实有 {} 条".format(ledger.get("count"), len(items)))
    try:
        body_b = Mxh_canon_bytes(body)
    except Mxh_CanonError as exc:
        raise Mxh_LedgerError("这一条写不成确定字节：{}".format(exc))
    no = len(items) + 1
    prev = items[-1]["digest"] if items else ""
    item = {
        "no": no,
        "at": at or _now(),
        "prev": prev,
        "digest": _chain_digest(no, prev, Mxh_digest(body, MXH_LEDGER_DOMAIN)),
        "sig": sig or "",
        "body": json.loads(body_b.decode("utf-8")),
    }
    out = dict(ledger)
    out["items"] = list(items) + [item]
    out["count"] = no
    return out


def Mxh_ledger_check(ledger: Any) -> dict:
    """把册子从头到尾捋一遍：条数、链、每条自己的印。"""
    problems: List[str] = []
    if not isinstance(ledger, dict):
        return {"ok": False, "count": 0, "problems": ["册子不是字典"]}
    if ledger.get("kind") != MXH_LEDGER_KIND:
        problems.append("册名不对：不是 {}".format(MXH_LEDGER_KIND))
    if ledger.get("version") != MXH_LEDGER_VERSION:
        problems.append("册版本不对：{}".format(ledger.get("version")))
    items = ledger.get("items")
    if not isinstance(items, list):
        return {"ok": False, "count": 0, "problems": problems + ["items 不成形"]}
    if ledger.get("count") != len(items):
        problems.append("条数对不上：count={} 实有 {} 条".format(ledger.get("count"), len(items)))
    prev = ""
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            problems.append("第 {} 条不是字典".format(i + 1))
            continue
        for f in MXH_ITEM_FIELDS:
            if f not in it:
                problems.append("第 {} 条缺 {} 栏".format(i + 1, f))
        if it.get("no") != i + 1:
            problems.append("第 {} 条序号不对：{}".format(i + 1, it.get("no")))
        if it.get("prev", "") != prev:
            problems.append("第 {} 条链接不上：prev={} 应为 {}".format(
                i + 1, it.get("prev"), prev or "(空)"))
        dg = it.get("digest")
        if not isinstance(dg, str) or len(dg) != MXH_DIGEST_LEN:
            problems.append("第 {} 条自己的印不成形".format(i + 1))
        else:
            try:
                want = _chain_digest(i + 1, it.get("prev", ""),
                                     Mxh_digest(it.get("body"), MXH_LEDGER_DOMAIN))
            except Mxh_CanonError as exc:
                problems.append("第 {} 条本体重写不成：{}".format(i + 1, exc))
            else:
                if want != dg:
                    problems.append("第 {} 条的印对不上：像是被改过".format(i + 1))
        prev = dg if isinstance(dg, str) else ""
    return {"ok": not problems, "count": len(items), "problems": problems}


def _dump(ledger: Any) -> str:
    try:
        return json.dumps(ledger, ensure_ascii=False, sort_keys=True, indent=1)
    except (TypeError, ValueError) as exc:
        raise Mxh_LedgerError("册子写不成文本：{}".format(exc))


def Mxh_ledger_text(ledger: Dict[str, Any]) -> str:
    """人读的册子文本。"""
    return _dump(ledger)


def Mxh_ledger_save(ledger: Dict[str, Any], path: str) -> dict:
    """写盘，再读回来对账；对不上就说对不上。"""
    chk = Mxh_ledger_check(ledger)
    if not chk["ok"]:
        return {"ok": False, "path": path, "bytes": 0, "problems": chk["problems"]}
    text = _dump(ledger)
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    back = Mxh_ledger_load(path)
    if back is None:
        return {"ok": False, "path": path, "bytes": len(text.encode("utf-8")),
                "problems": ["写完读不回来"]}
    chk2 = Mxh_ledger_check(back)
    same = _dump(back) == text
    problems = list(chk2["problems"])
    if not same:
        problems.append("读回来再写一遍，文本变了")
    return {"ok": not problems, "path": path,
            "bytes": len(text.encode("utf-8")), "count": chk2["count"],
            "problems": problems}


def Mxh_ledger_load(path: str) -> Optional[Dict[str, Any]]:
    """读盘上的册子；读不到就回 None，不编一本出来。"""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return None
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def Mxh_ledger_info() -> dict:
    return {
        "version": MXH_LEDGER_VERSION,
        "kind": MXH_LEDGER_KIND,
        "canon": MXH_CANON_VERSION,
        "fields": list(MXH_ITEM_FIELDS),
    }
