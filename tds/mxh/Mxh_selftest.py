# -*- coding: utf-8 -*-
"""Mxh_selftest —— Mxh 底座自检：一层一层都摆出来验，没验到的照实列。

Mxh_selftest() 返回：
    {"ok": 有没有漏验的, "checked": 验过的项, "caught": 同 checked,
     "missed": 没验到的项, "problems": [...], "counts": {...}}
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, Callable, Dict, List

from .Mxh_canon import (
    MXH_CANON_MAXDEPTH,
    Mxh_CanonError,
    Mxh_canon_bytes,
    Mxh_canon_check,
    Mxh_canon_load,
    Mxh_canon_text,
)
from .Mxh_engine import (
    Mxh_EngineError,
    Mxh_engine_check,
    Mxh_engine_new,
    Mxh_engine_save,
    Mxh_engine_verify,
    Mxh_engine_walk,
)
from .Mxh_ledger import (
    Mxh_LedgerError,
    Mxh_ledger_add,
    Mxh_ledger_check,
    Mxh_ledger_load,
    Mxh_ledger_save,
    Mxh_new_ledger,
)
from .Mxh_seal import (
    MXH_DIGEST_LEN,
    MXH_SIG_LEN,
    Mxh_SealError,
    Mxh_digest,
    Mxh_seal,
    Mxh_verify,
)

__all__ = ["Mxh_selftest"]


def _keys() -> tuple:
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ed25519
    except Exception:
        return None, None
    k = ed25519.Ed25519PrivateKey.generate()
    priv = k.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub = k.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv, pub


def _raises(fn: Callable[[], Any], exc: type) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def Mxh_selftest() -> Dict[str, Any]:
    caught: List[str] = []
    missed: List[str] = []

    def look(name: str, cond: Any) -> None:
        if cond:
            caught.append(name)
        else:
            missed.append(name)

    priv, pub = _keys()
    tmpdir = tempfile.mkdtemp(prefix="mxh_")

    # ---- L0 定字节 ----
    look("键序无关", Mxh_canon_text({"b": 1, "a": 2}) == Mxh_canon_text({"a": 2, "b": 1}))
    look("中文不转义", "孟" in Mxh_canon_text({"n": "孟"}))
    look("无空格", " " not in Mxh_canon_text({"a": 1, "b": [1, 2]}))
    look("浮点拒写", _raises(lambda: Mxh_canon_bytes({"x": 1.5}), Mxh_CanonError))
    look("字节串拒写", _raises(lambda: Mxh_canon_bytes({"x": b"\x00"}), Mxh_CanonError))
    look("非文本键拒写", _raises(lambda: Mxh_canon_bytes({1: "x"}), Mxh_CanonError))
    look("对象拒写", _raises(lambda: Mxh_canon_bytes({"x": object()}), Mxh_CanonError))
    deep: Any = 1
    for _ in range(MXH_CANON_MAXDEPTH + 2):
        deep = [deep]
    look("嵌套超限拒写", _raises(lambda: Mxh_canon_bytes(deep), Mxh_CanonError))
    loop: Dict[str, Any] = {}
    loop["me"] = loop
    look("绕回自己拒写", _raises(lambda: Mxh_canon_bytes(loop), Mxh_CanonError))
    look("读回一致", Mxh_canon_load(Mxh_canon_bytes({"a": [1, "孟", True, None]})) == {"a": [1, "孟", True, None]})
    look("定字节自检过", Mxh_canon_check({"b": 2, "a": {"d": [3]}})["ok"] is True)
    look("浮点自检不过", Mxh_canon_check({"x": 1.5})["ok"] is False)

    # ---- L1 印信 ----
    d1 = Mxh_digest({"a": 1})
    look("印长 64", isinstance(d1, str) and len(d1) == MXH_DIGEST_LEN)
    look("域不同印不同", Mxh_digest({"a": 1}) != Mxh_digest({"a": 1}, b"other\x00"))
    look("改一字印就变", Mxh_digest({"a": 1}) != Mxh_digest({"a": 2}))
    look("空域拒用", _raises(lambda: Mxh_digest({"a": 1}, b""), Mxh_SealError))
    look("没私钥不签", _raises(lambda: Mxh_seal(d1, None), Mxh_SealError))
    if priv is not None:
        sig = Mxh_seal(d1, priv)
        look("签得出 64 字节", len(sig) == MXH_SIG_LEN)
        look("签得成验得过", Mxh_verify(d1, sig.hex(), pub)[0] is True)
        look("改一字验不过", Mxh_verify(Mxh_digest({"a": 2}), sig.hex(), pub)[0] is False)
        look("没公钥验不过", Mxh_verify(d1, sig.hex(), None)[0] is False)
        look("空签名验不过", Mxh_verify(d1, "", pub)[0] is False)
    else:
        for n in ("签得出 64 字节", "签得成验得过", "改一字验不过", "没公钥验不过", "空签名验不过"):
            missed.append(n + "（本机没 cryptography）")

    # ---- L2 留据 ----
    led = Mxh_new_ledger()
    look("空册过得去", Mxh_ledger_check(led)["ok"] is True)
    led2 = Mxh_ledger_add(led, {"k": "v"})
    look("添一条数对", led2["count"] == 1 and len(led2["items"]) == 1)
    look("旧册没被就地改", led["count"] == 0 and led["items"] == [])
    bad = {"kind": led2["kind"], "version": led2["version"], "count": 1,
           "items": [dict(led2["items"][0], digest="0" * 64)]}
    look("改旧条查得出", Mxh_ledger_check(bad)["ok"] is False)
    cut = {"kind": led2["kind"], "version": led2["version"], "count": 1, "items": []}
    look("条数对不上查得出", Mxh_ledger_check(cut)["ok"] is False)
    led3 = Mxh_ledger_add(led2, {"k": "w"})
    look("第二条链上第一条", led3["items"][1]["prev"] == led3["items"][0]["digest"])
    look("非册不接", _raises(lambda: Mxh_ledger_add({"kind": "x"}, {}), Mxh_LedgerError))
    p1 = os.path.join(tmpdir, "led.json")
    r1 = Mxh_ledger_save(led3, p1)
    look("落盘读回对账", r1["ok"] is True and r1["count"] == 2)
    look("盘上读得回", Mxh_ledger_load(p1) is not None)
    look("盘上没有就给空", Mxh_ledger_load(os.path.join(tmpdir, "none.json")) is None)

    # ---- L3 引擎 ----
    eng = Mxh_engine_new(private_key=priv, public_key=pub)
    one = Mxh_engine_walk(eng, {"q": "问一句"})
    look("引擎签住", one["state"] == "signed" and one["sig"] != "")
    look("引擎册上多一条", eng["ledger"]["count"] == 1)
    look("引擎整本对账过", Mxh_engine_check(eng)["ok"] is True)
    look("引擎挑一条验得过", Mxh_engine_verify(eng, {"digest": one["digest"],
                                                   "sig": one["sig"],
                                                   "state": "signed"})["ok"] is True)
    blank = Mxh_engine_new()
    two = Mxh_engine_walk(blank, {"q": "空手问一句"})
    look("没钥只留据", two["state"] == "unsigned" and two["sig"] == "" and "why" in two)
    look("空手册也对账过", Mxh_engine_check(blank)["ok"] is True)
    look("引擎入料要字典", _raises(lambda: Mxh_engine_walk(blank, [1, 2]), Mxh_EngineError))
    look("引擎拒浮点入料", _raises(lambda: Mxh_engine_walk(blank, {"x": 1.5}), Mxh_EngineError))
    p2 = os.path.join(tmpdir, "eng.json")
    r2 = Mxh_engine_save(eng, p2)
    look("引擎落盘对账", r2["ok"] is True and r2["count"] == 1)
    tampered = Mxh_new_ledger()
    tampered = Mxh_ledger_add(tampered, {"digest": "0" * 64, "sig": "", "state": "unsigned"})
    look("印对不上查得出", Mxh_engine_check(
        {"version": "Mxh-engine v1", "ledger": tampered})["ok"] is False)

    try:
        for f in os.listdir(tmpdir):
            os.remove(os.path.join(tmpdir, f))
        os.rmdir(tmpdir)
    except OSError:
        pass

    return {
        "ok": not missed,
        "version": "Mxh v1",
        "checked": caught,
        "caught": caught,
        "missed": missed,
        "problems": ["没验到：" + m for m in missed],
        "counts": {"caught": len(caught), "missed": len(missed)},
    }
