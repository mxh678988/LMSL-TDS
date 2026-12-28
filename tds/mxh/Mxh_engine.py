# -*- coding: utf-8 -*-
"""Mxh_engine —— Mxh 底层第四层（L3）：三层串成一条流水线。

一次「过一遍」干这些事：
    body ──(L0 定字节)──> bytes ──(L1 钉印)──> digest
                                        └──(有私钥)──> sig
    digest+sig+body ──(L2 留据)──> 册上多一条

三种状态照实记：
    signed    签住了（有私钥、签成了）
    unsigned  只留了据，没签（没私钥或签不成），原因写在 why 里
引擎不替人挑、不替人判：只把「过一遍」的结果钉住、留下来。
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from .Mxh_canon import MXH_CANON_VERSION, Mxh_canon_check
from .Mxh_ledger import (
    MXH_LEDGER_VERSION,
    Mxh_LedgerError,
    Mxh_ledger_add,
    Mxh_ledger_check,
    Mxh_ledger_load,
    Mxh_ledger_save,
    Mxh_new_ledger,
)
from .Mxh_seal import (
    MXH_SEAL_VERSION,
    Mxh_SealError,
    Mxh_digest,
    Mxh_fingerprint,
    Mxh_seal,
    Mxh_seal_available,
    Mxh_verify,
)

__all__ = [
    "MXH_ENGINE_VERSION",
    "MXH_ENGINE_DOMAIN",
    "Mxh_EngineError",
    "Mxh_engine_new",
    "Mxh_engine_walk",
    "Mxh_engine_verify",
    "Mxh_engine_check",
    "Mxh_engine_save",
    "Mxh_engine_load",
    "Mxh_engine_report",
]

MXH_ENGINE_VERSION = "Mxh-engine v1"
MXH_ENGINE_DOMAIN = b"Mxh\x00engine\x00v1\x00"


class Mxh_EngineError(ValueError):
    """引擎这一层：入料不合规、册子坏了、落盘对不上。"""


def Mxh_engine_new(seed: Any = None, private_key: Any = None,
                   public_key: Any = None) -> Dict[str, Any]:
    """起一个引擎：一本空册 + 手上这两把钥（没有就是空手）。"""
    eng: Dict[str, Any] = {
        "version": MXH_ENGINE_VERSION,
        "ledger": Mxh_new_ledger(seed),
        "private_key": private_key,
        "public_key": public_key,
        "sig_supported": Mxh_seal_available(),
    }
    if public_key is not None:
        try:
            eng["fp"] = Mxh_fingerprint(public_key)
        except Exception:
            eng["fp"] = ""
    return eng


def Mxh_engine_walk(engine: Dict[str, Any], body: Any,
                    at: Optional[str] = None) -> Dict[str, Any]:
    """过一遍：定字节、钉印、能签就签、留下一条。"""
    if not isinstance(engine, dict) or engine.get("version") != MXH_ENGINE_VERSION:
        raise Mxh_EngineError("这不是 Mxh 引擎")
    if not isinstance(body, dict):
        raise Mxh_EngineError("入料要是个字典：{} 不接".format(type(body).__name__))
    chk = Mxh_canon_check(body)
    if not chk["ok"]:
        raise Mxh_EngineError("入料写不成确定字节：{}".format("；".join(chk["problems"])))
    digest = Mxh_digest(body, MXH_ENGINE_DOMAIN)
    sig = ""
    why = ""
    try:
        sig = Mxh_seal(digest, engine.get("private_key")).hex()
    except Mxh_SealError as exc:
        why = str(exc)
    state = "signed" if sig else "unsigned"
    item = {
        "digest": digest,
        "sig": sig,
        "state": state,
        "bytes": chk["bytes"],
        "key_fp": engine.get("fp", ""),
        "in": body,
    }
    if why:
        item["why"] = why
    try:
        engine["ledger"] = Mxh_ledger_add(engine["ledger"], item, sig=sig, at=at)
    except Mxh_LedgerError as exc:
        raise Mxh_EngineError("留据不到册上：{}".format(exc))
    out = dict(item)
    out["no"] = engine["ledger"]["count"]
    return out


def Mxh_engine_verify(engine: Dict[str, Any], item: Dict[str, Any],
                      public_key: Any = None) -> Dict[str, Any]:
    """挑一条出来验：本条 body 还对不对得上印，签名验不验得过。"""
    if not isinstance(item, dict):
        raise Mxh_EngineError("要验的那一条不是字典")
    digest = item.get("digest")
    if item.get("state") == "unsigned":
        return {"ok": False, "state": "unsigned",
                "why": item.get("why") or "这条没签"}
    pk = public_key if public_key is not None else engine.get("public_key")
    ok, why = Mxh_verify(digest, item.get("sig"), pk)
    return {"ok": ok, "state": "signed" if ok else "moved", "why": why}


def Mxh_engine_check(engine: Dict[str, Any]) -> dict:
    """整本册过一遍，加一层：每条签住的印也要对得上。"""
    if not isinstance(engine, dict) or "ledger" not in engine:
        return {"ok": False, "count": 0, "problems": ["不是引擎或没册"]}
    chk = Mxh_ledger_check(engine["ledger"])
    problems = list(chk["problems"])
    items = engine["ledger"].get("items") or []
    for i, it in enumerate(items):
        body = it.get("body") or {}
        try:
            want = Mxh_digest(body.get("in"), MXH_ENGINE_DOMAIN)
        except Exception as exc:
            problems.append("第 {} 条算不出印：{}".format(i + 1, exc))
            continue
        if want != body.get("digest"):
            problems.append("第 {} 条的印与本体对不上".format(i + 1))
        if body.get("state") == "signed" and not body.get("sig"):
            problems.append("第 {} 条说签住了却没签名".format(i + 1))
        if body.get("state") == "unsigned" and body.get("sig"):
            problems.append("第 {} 条说没签却有签名".format(i + 1))
    return {"ok": not problems, "count": chk.get("count", 0), "problems": problems}


def Mxh_engine_save(engine: Dict[str, Any], path: str) -> dict:
    """落盘再读回对账。"""
    if not isinstance(engine, dict) or "ledger" not in engine:
        raise Mxh_EngineError("不是引擎，没册可落")
    return Mxh_ledger_save(engine["ledger"], path)


def Mxh_engine_load(path: str) -> Optional[Dict[str, Any]]:
    """从盘上读回一本册，包成引擎（手上没钥，只读不签）。"""
    led = Mxh_ledger_load(path)
    if led is None:
        return None
    eng = Mxh_engine_new()
    eng["ledger"] = led
    eng["path"] = os.path.abspath(path)
    return eng


def Mxh_engine_report(engine: Dict[str, Any]) -> str:
    """人读的账：几层、几条、几条签住、几条只记、有没有毛病。"""
    chk = Mxh_engine_check(engine)
    items = (engine.get("ledger") or {}).get("items") or []
    signed = sum(1 for it in items if (it.get("body") or {}).get("state") == "signed")
    lines = [
        "== Mxh 底座 ==",
        "层：{} / {} / {} / {}".format(
            MXH_CANON_VERSION, MXH_SEAL_VERSION, MXH_LEDGER_VERSION, MXH_ENGINE_VERSION),
        "册上 {} 条：签住 {} 条、只记 {} 条".format(len(items), signed, len(items) - signed),
        "对账：{}".format("都过" if chk["ok"] else "有问题"),
    ]
    if engine.get("fp"):
        lines.append("钥指印：{}".format(engine["fp"]))
    for p in chk["problems"]:
        lines.append("  ! " + p)
    return "\n".join(lines)
