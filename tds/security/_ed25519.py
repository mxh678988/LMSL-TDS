"""纯标准库 Ed25519（RFC 8032）：TDS 零依赖环境下的签名与验签兜底。

定位
----
``tds.security.verify`` 依赖 ``cryptography`` 做 Ed25519；但本产品承诺"零第三方
依赖、可售 IP 无宿主硬依赖"，客户机上通常没有 ``cryptography``。若防护模块在
客户机上无法验签，防破解就只剩一句口号。本模块用标准库实现 Ed25519 的
签名/验签最小闭环，让完整性清单在任何 Python 3.9+ 环境都能被真实验签。

安全边界
--------
1. 只实现 RFC 8032 §5.1 的 PureEd25519，不支持 Ed25519ph / Ed25519ctx。
2. 验签为常量时间无关的纯数学实现，**不抵抗侧信道/计时攻击**；攻击者即便利用
   计时也只能得到"签名是否有效"，无法伪造签名（私钥不参与验签）。
3. **私钥解析只用于发布侧工具**（如签名脚本），绝不进入运行时主链路。
4. 公钥指纹校验仍由调用方（``verify`` / ``integrity``）强制，本模块只负责数学。
"""
from __future__ import annotations

import base64
import hashlib

__all__ = [
    "P",
    "L",
    "fingerprint_pem",
    "parse_private_key_pem",
    "parse_public_key_pem",
    "public_key_from_seed",
    "private_pem_from_seed",
    "public_pem_from_raw",
    "seed_from_passphrase",
    "sign",
    "verify",
]

#: 域参数 p = 2^255 - 19
P = 2**255 - 19
#: 基点阶 l = 2^252 + 27742317777372353535851937790883648493
L = 2**252 + 27742317777372353535851937790883648493

_D = -121665 * pow(121666, P - 2, P) % P
_SQRT_M1 = pow(2, (P - 1) // 4, P)

#: DER 前缀：PKIX SubjectPublicKeyInfo 包装的 Ed25519 公钥
_SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")
#: DER 前缀：PKCS#8 包装的 Ed25519 私钥（后接 32 字节种子）
_PKCS8_PREFIX = bytes.fromhex("302e020100300506032b657004220420")


def _inv(x: int) -> int:
    return pow(x, P - 2, P)


def _recover_x(y: int, sign: int) -> int:
    if y >= P:
        raise ValueError("y 超出域范围")
    xx = (y * y - 1) * _inv(_D * y * y + 1) % P
    x = pow(xx, (P + 3) // 8, P)
    if (x * x - xx) % P != 0:
        x = x * _SQRT_M1 % P
    if (x * x - xx) % P != 0:
        raise ValueError("不是曲线上的有效点")
    if x == 0 and sign:
        raise ValueError("非规范点编码")
    if x & 1 != sign:
        x = P - x
    return x


_BY = 4 * _inv(5) % P
_BX = _recover_x(_BY, 0)
#: 基点 B，扩展坐标 (X, Y, Z, T)
_BASE = (_BX, _BY, 1, _BX * _BY % P)
_IDENTITY = (0, 1, 1, 0)


def _add(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]):
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = (y1 - x1) * (y2 - x2) % P
    b = (y1 + x1) * (y2 + x2) % P
    c = 2 * t1 * t2 * _D % P
    d = 2 * z1 * z2 % P
    e = b - a
    f = d - c
    g = d + c
    h = b + a
    return (e * f % P, g * h % P, f * g % P, e * h % P)


def _double(p1: tuple[int, int, int, int]):
    x1, y1, z1, _t1 = p1
    a = x1 * x1 % P
    b = y1 * y1 % P
    c = 2 * z1 * z1 % P
    d = -a
    e = ((x1 + y1) * (x1 + y1) - a - b) % P
    g = d + b
    f = g - c
    h = d - b
    return (e * f % P, g * h % P, f * g % P, e * h % P)


def _mul(scalar: int, point=_BASE):
    result = _IDENTITY
    addend = point
    k = scalar % L if scalar >= 0 else scalar
    while k:
        if k & 1:
            result = _add(result, addend)
        addend = _double(addend)
        k >>= 1
    return result


def _encode(point: tuple[int, int, int, int]) -> bytes:
    x, y, z, _t = point
    zinv = _inv(z)
    x = x * zinv % P
    y = y * zinv % P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _decode(data: bytes) -> tuple[int, int, int, int]:
    if len(data) != 32:
        raise ValueError("点编码长度必须为 32 字节")
    value = int.from_bytes(data, "little")
    sign = value >> 255
    y = value & ((1 << 255) - 1)
    x = _recover_x(y, sign)
    return (x, y, 1, x * y % P)


def _sha512(data: bytes) -> bytes:
    return hashlib.sha512(data).digest()


def _clamp(seed: bytes) -> int:
    h = _sha512(seed)
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a


def public_key_from_seed(seed: bytes) -> bytes:
    """由 32 字节种子推导 32 字节公钥。"""
    if len(seed) != 32:
        raise ValueError("Ed25519 种子必须是 32 字节")
    return _encode(_mul(_clamp(seed)))


def sign(message: bytes, seed: bytes) -> bytes:
    """用 32 字节种子对消息签名，返回 64 字节签名（R || S）。"""
    if len(seed) != 32:
        raise ValueError("Ed25519 种子必须是 32 字节")
    h = _sha512(seed)
    a = _clamp(seed)
    prefix = h[32:]
    pub = _encode(_mul(a))
    r = int.from_bytes(_sha512(prefix + message), "little") % L
    r_enc = _encode(_mul(r))
    k = int.from_bytes(_sha512(r_enc + pub + message), "little") % L
    s = (r + k * a) % L
    return r_enc + s.to_bytes(32, "little")


def verify(message: bytes, signature: bytes, public_key: bytes) -> bool:
    """校验 Ed25519 签名；任何异常都返回 False（验签失败不得抛出业务异常）。"""
    try:
        if len(signature) != 64 or len(public_key) != 32:
            return False
        r_enc = signature[:32]
        s = int.from_bytes(signature[32:], "little")
        if s >= L:
            return False
        a_point = _decode(public_key)
        k = int.from_bytes(_sha512(r_enc + public_key + message), "little") % L
        left = _encode(_mul(s))
        right = _encode(_add(_decode(r_enc), _mul(k, a_point)))
        return left == right
    except Exception:
        return False


def parse_public_key_pem(pem: bytes | str) -> bytes:
    """从 PEM 中取出 32 字节 Ed25519 公钥；也接受裸 base64 或裸 32 字节。"""
    raw = pem.encode("utf-8") if isinstance(pem, str) else bytes(pem)
    if len(raw) == 32:
        return raw
    text = raw.decode("utf-8", "replace")
    if "BEGIN PUBLIC KEY" in text:
        body = text.split("-----BEGIN PUBLIC KEY-----", 1)[1]
        body = body.split("-----END PUBLIC KEY-----", 1)[0]
    else:
        body = text
    der = base64.b64decode("".join(body.split()))
    if der.startswith(_SPKI_PREFIX) and len(der) == len(_SPKI_PREFIX) + 32:
        return der[len(_SPKI_PREFIX) :]
    if len(der) == 32:
        return der
    raise ValueError("不是 Ed25519 公钥（应为 PKIX/SPKI 编码）")


def parse_private_key_pem(pem: bytes | str) -> bytes:
    """从 PKCS#8 Ed25519 私钥 PEM 取 32 字节种子（仅发布侧工具使用）。"""
    raw = pem.encode("utf-8") if isinstance(pem, str) else bytes(pem)
    if len(raw) == 32:
        return raw
    text = raw.decode("utf-8", "replace")
    if "BEGIN PRIVATE KEY" not in text:
        raise ValueError("私钥 PEM 缺少 BEGIN PRIVATE KEY 头")
    body = text.split("-----BEGIN PRIVATE KEY-----", 1)[1]
    body = body.split("-----END PRIVATE KEY-----", 1)[0]
    der = base64.b64decode("".join(body.split()))
    if not der.startswith(_PKCS8_PREFIX):
        raise ValueError("不是 Ed25519 私钥（应为 PKCS#8）")
    seed = der[len(_PKCS8_PREFIX) :]
    if len(seed) != 32:
        raise ValueError("私钥种子长度异常")
    return seed


def public_pem_from_raw(public_key: bytes) -> bytes:
    """把 32 字节公钥封装成 PEM（便于写入随包公钥文件）。"""
    if len(public_key) != 32:
        raise ValueError("公钥必须是 32 字节")
    body = base64.b64encode(_SPKI_PREFIX + public_key).decode("ascii")
    chunks = [body[i : i + 64] for i in range(0, len(body), 64)]
    text = "-----BEGIN PUBLIC KEY-----\n" + "\n".join(chunks) + "\n-----END PUBLIC KEY-----\n"
    return text.encode("utf-8")


def private_pem_from_seed(seed: bytes) -> bytes:
    """把 32 字节种子封装成 PKCS#8 Ed25519 私钥 PEM（仅发布侧密钥生成使用）。"""
    if len(seed) != 32:
        raise ValueError("Ed25519 种子必须是 32 字节")
    body = base64.b64encode(_PKCS8_PREFIX + seed).decode("ascii")
    chunks = [body[i : i + 64] for i in range(0, len(body), 64)]
    text = "-----BEGIN PRIVATE KEY-----\n" + "\n".join(chunks) + "\n-----END PRIVATE KEY-----\n"
    return text.encode("utf-8")


def fingerprint_pem(pem: bytes | str) -> str:
    """公钥 PEM 的 SHA256 指纹（大写十六进制），与 verify.PUBLIC_KEY_FINGERPRINT 同口径。"""
    raw = pem.encode("utf-8") if isinstance(pem, str) else bytes(pem)
    return hashlib.sha256(raw).hexdigest().upper()


def seed_from_passphrase(passphrase: str) -> bytes:
    """把口令派生为 32 字节种子（开发态便利函数，不得用于生产密钥管理）。"""
    if not passphrase:
        raise ValueError("口令不能为空")
    return hashlib.sha256(passphrase.encode("utf-8")).digest()
