# -*- coding: utf-8 -*-
"""Mxh_seal —— Mxh 底层第二层（L1）：把一串字节钉成印信，签得住、验得回。

干三件事：
  一、钉印：字节算摘要（域前缀 + 长度 + 字节，hex sha256）；
  二、签印：摘要用私钥签成签名（Ed25519，自带时用 cryptography，没有就明说签不了）；
  三、验印：别人拿公钥验一遍，改一个字就验不过。

红线：验不过就说验不过，不猜、不修补；没私钥就不签，交空签名并说明原因（E1 / E52）。
"""

from __future__ import annotations

import hashlib
from typing import Any, Tuple

from .Mxh_canon import MXH_CANON_VERSION, Mxh_canon_bytes

__all__ = [
    "MXH_SEAL_VERSION",
    "MXH_DIGEST_LEN",
    "MXH_SIG_LEN",
    "Mxh_SealError",
    "Mxh_digest",
    "Mxh_seal",
    "Mxh_verify",
    "Mxh_seal_available",
]

MXH_SEAL_VERSION = "Mxh-seal v1"
MXH_DIGEST_LEN = 64
MXH_SIG_LEN = 64


class Mxh_SealError(ValueError):
    """印信这一层出问题：域不合法、摘要不成形、签名长度不对。"""


def _domain(domain: Any) -> bytes:
    if isinstance(domain, str):
        domain = domain.encode("utf-8")
    if not isinstance(domain, (bytes, bytearray)):
        raise Mxh_SealError("域前缀只收文本或字节：收到 {}".format(type(domain).__name__))
    dom = bytes(domain)
    if not dom:
        raise Mxh_SealError("域前缀不能是空的：宁可写清是哪个域")
    return dom


def Mxh_digest(body: Any, domain: Any = b"Mxh\x00v1\x00", canon: bool = True) -> str:
    """把东西钉成印：域前缀 + 4 字节长度 + 本体字节，取 sha256 的 hex。"""
    dom = _domain(domain)
    if canon:
        raw = Mxh_canon_bytes(body)
    elif isinstance(body, (bytes, bytearray)):
        raw = bytes(body)
    elif isinstance(body, str):
        raw = body.encode("utf-8")
    else:
        raise Mxh_SealError("canon=False 时只收字节或文本")
    h = hashlib.sha256()
    h.update(dom)
    h.update(len(raw).to_bytes(4, "big"))
    h.update(raw)
    return h.hexdigest()


def _load_private(key: Any) -> Any:
    from cryptography.hazmat.primitives import serialization

    if isinstance(key, (bytes, bytearray)):
        return serialization.load_pem_private_key(bytes(key), password=None)
    return key


def _load_public(key: Any) -> Any:
    from cryptography.hazmat.primitives import serialization

    if isinstance(key, (bytes, bytearray)):
        return serialization.load_pem_public_key(bytes(key))
    return key


def Mxh_seal_available() -> bool:
    """这台机器上签不签得成：有 cryptography 才签得成。"""
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519  # noqa: F401
        return True
    except Exception:
        return False


def Mxh_seal(digest: Any, private_key: Any) -> bytes:
    """拿私钥把印签成签名；没私钥抛 Mxh_SealError，绝不自造一个。"""
    if not isinstance(digest, str) or len(digest) != MXH_DIGEST_LEN:
        raise Mxh_SealError("要先有一枚成形的印（{} 位 hex）".format(MXH_DIGEST_LEN))
    if private_key is None:
        raise Mxh_SealError("没有私钥就不签：给个空签名并说明原因，比造一个强")
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519
    except Exception as exc:
        raise Mxh_SealError("这台机器装不了签名（缺 cryptography）：{}".format(exc))
    try:
        k = _load_private(private_key)
        if not isinstance(k, ed25519.Ed25519PrivateKey):
            raise Mxh_SealError("私钥不是 Ed25519 的")
        return k.sign(digest.encode("utf-8"))
    except Mxh_SealError:
        raise
    except Exception as exc:
        raise Mxh_SealError("签不成：{}".format(exc))


def Mxh_verify(digest: Any, sig: Any, public_key: Any) -> Tuple[bool, str]:
    """验一遍：回 (验得过没, 为什么)。验不过是常态，如实说。"""
    if not isinstance(digest, str) or len(digest) != MXH_DIGEST_LEN:
        return False, "印不成形：{}".format(digest if isinstance(digest, str) else type(digest).__name__)
    if not sig:
        return False, "没有签名"
    if public_key is None:
        return False, "没有公钥"
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519
    except Exception as exc:
        return False, "这台机器验不了（缺 cryptography）：{}".format(exc)
    try:
        import binascii

        if isinstance(sig, str):
            txt = sig.strip()
            if len(txt) == 2 * MXH_SIG_LEN:
                try:
                    sig_b = binascii.unhexlify(txt)
                except (binascii.Error, ValueError):
                    return False, "签名不是 hex"
            else:
                sig_b = txt.encode("utf-8")
        else:
            sig_b = bytes(sig)
        if len(sig_b) != MXH_SIG_LEN:
            return False, "签名长度不对：{}".format(len(sig_b))
        raw = sig_b
        pub = _load_public(public_key)
        if not isinstance(pub, ed25519.Ed25519PublicKey):
            return False, "公钥不是 Ed25519 的"
        pub.verify(raw, digest.encode("utf-8"))
        return True, ""
    except Exception as exc:
        return False, "验不过：{}".format(exc)


def Mxh_fingerprint(public_key: Any) -> str:
    """公钥指印：换一把钥就是另一串，方便人对一眼。"""
    from cryptography.hazmat.primitives import serialization

    pub = _load_public(public_key)
    raw = pub.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return hashlib.sha256(raw).hexdigest().upper()


def Mxh_seal_info() -> dict:
    return {
        "version": MXH_SEAL_VERSION,
        "canon": MXH_CANON_VERSION,
        "digest_len": MXH_DIGEST_LEN,
        "sig_len": MXH_SIG_LEN,
        "signable": Mxh_seal_available(),
    }
