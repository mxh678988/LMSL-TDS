# -*- coding: utf-8 -*-
"""tds.mxh —— Mxh 底座（L4 门面）：外人只从这儿进，里头四层不外露。

    L0 Mxh_canon   同一件东西，永远写成同一串字节
    L1 Mxh_seal    把字节钉成印，签得住、验得回
    L2 Mxh_ledger  问一次留一条，只增不改
    L3 Mxh_engine  三层串成一条流水线

一句话：定字节 → 钉印 → 签印 → 留据 → 对账。
不判对错、不替人挑、没钥就说没钥（E1 / E52 / E53）。
"""

from __future__ import annotations

from .Mxh_canon import (
    MXH_CANON_MAXDEPTH,
    MXH_CANON_VERSION,
    Mxh_CanonError,
    Mxh_canon_bytes,
    Mxh_canon_check,
    Mxh_canon_load,
    Mxh_canon_text,
)
from .Mxh_engine import (
    MXH_ENGINE_DOMAIN,
    MXH_ENGINE_VERSION,
    Mxh_EngineError,
    Mxh_engine_check,
    Mxh_engine_load,
    Mxh_engine_new,
    Mxh_engine_report,
    Mxh_engine_save,
    Mxh_engine_verify,
    Mxh_engine_walk,
)
from .Mxh_ledger import (
    MXH_CHAIN_DOMAIN,
    MXH_LEDGER_DOMAIN,
    MXH_LEDGER_KIND,
    MXH_LEDGER_VERSION,
    Mxh_LedgerError,
    Mxh_ledger_add,
    Mxh_ledger_check,
    Mxh_ledger_load,
    Mxh_ledger_save,
    Mxh_ledger_text,
    Mxh_new_ledger,
)
from .Mxh_seal import (
    MXH_DIGEST_LEN,
    MXH_SEAL_VERSION,
    MXH_SIG_LEN,
    Mxh_SealError,
    Mxh_digest,
    Mxh_fingerprint,
    Mxh_seal,
    Mxh_seal_available,
    Mxh_seal_info,
    Mxh_verify,
)
from .Mxh_selftest import Mxh_selftest

__MXH_VERSION__ = "Mxh v1"
__VERSION__ = "v1.0"
__all__ = [
    "__MXH_VERSION__",
    "__VERSION__",
    "MXH_CANON_VERSION",
    "MXH_SEAL_VERSION",
    "MXH_LEDGER_VERSION",
    "MXH_ENGINE_VERSION",
    "MXH_CANON_MAXDEPTH",
    "MXH_DIGEST_LEN",
    "MXH_SIG_LEN",
    "MXH_LEDGER_KIND",
    "MXH_LEDGER_DOMAIN",
    "MXH_CHAIN_DOMAIN",
    "MXH_ENGINE_DOMAIN",
    "Mxh_CanonError",
    "Mxh_SealError",
    "Mxh_LedgerError",
    "Mxh_EngineError",
    "Mxh_canon_text",
    "Mxh_canon_bytes",
    "Mxh_canon_load",
    "Mxh_canon_check",
    "Mxh_digest",
    "Mxh_seal",
    "Mxh_verify",
    "Mxh_fingerprint",
    "Mxh_seal_available",
    "Mxh_seal_info",
    "Mxh_new_ledger",
    "Mxh_ledger_add",
    "Mxh_ledger_check",
    "Mxh_ledger_save",
    "Mxh_ledger_load",
    "Mxh_ledger_text",
    "Mxh_engine_new",
    "Mxh_engine_walk",
    "Mxh_engine_verify",
    "Mxh_engine_check",
    "Mxh_engine_save",
    "Mxh_engine_load",
    "Mxh_engine_report",
    "Mxh_selftest",
]
