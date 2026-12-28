"""TDS 授权（License）子系统：版位、机器指纹、离线授权文件、试用期与能力闸门。

设计原则
--------
1. **离线优先**：授权文件由 Ed25519 私钥签发，客户端内置公钥即可离线验签，
   不需要联网、不需要回调服务器，符合"本地部署、隐私、零依赖"的产品人格。
2. **公钥不可替换**：内置公钥绑定 SHA256 指纹，公钥被替换即拒绝验签，
   不提供"信任任意公钥"的开关（否则就是绕过授权的后门）。
3. **签名覆盖全部字段**：授权文件里任何字段（版位/有效期/机器数/功能）被改动
   都会导致验签失败，不能靠改 JSON 提权。
4. **闸门可分级**：默认"软闸门"（返回越界告警，不中断已有工作流），
   设置 ``TDS_LICENSE_STRICT=1`` 后升级为"硬闸门"（越界抛异常）。
5. **零第三方依赖**：除可选 ``cryptography``（验签用）外仅用标准库。

版位能力矩阵见 ``EDITIONS``；授权文件格式见 ``LICENSE_FORMAT``。

CLI
---
    python -m tds.security.license status         # 当前授权状态
    python -m tds.security.license fingerprint    # 本机机器指纹
    python -m tds.security.license verify <lic>   # 校验授权文件
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

from ..mxh import MXH_CANON_VERSION, Mxh_CanonError, Mxh_canon_bytes
from .integrity import status_snippet as _integrity_snippet

#: v3.50「溯净」：授权文件签名字节也归底座写——本仓落字节只剩一种写法（E57）。
CANONICAL_BYTES_VIA = "tds.mxh.Mxh_canon_bytes"
CANONICAL_CANON = MXH_CANON_VERSION

#: v3.51「溯锚」：授权文件的签名对象的字节有了外锚——同义必同、异义必异、落出来的与锚上的字面量
#: 一字节不差；外锚在 gold.py，期望值手写，不许由被测函数算出（E58）。
CANONICAL_ANCHOR = "tds.evolution.gold.GOLD_BIZ"

try:  # 验签依赖可选：缺失时 status 仍可返回 community，仅无法验签
    from cryptography.exceptions import InvalidSignature
    # 只导入验签侧所需；签发侧的私钥导入一律在 tools/sign_*.py 与 signet.py 内局部完成，
    # 本模块连私钥名字都不持有（同 E57/E58 的「钥匙只在一处用」原则）。
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.hazmat.primitives.serialization import load_pem_public_key

    _CRYPTO_OK = True
except ImportError:  # pragma: no cover
    _CRYPTO_OK = False

LICENSE_FORMAT = "tds-license/1"

# 内置授权公钥（随 SDK 分发）。私钥仅存于 release/.sign/，永不入库。
DEFAULT_LICENSE_PUBLIC_KEY_PEM = b"""-----BEGIN PUBLIC KEY-----
MCowBQYDK2VwAyEAxZYXlQrbGX36tHyqwlFAsOknWxB/qbC35rMo3p5kKXc=
-----END PUBLIC KEY-----
"""
# 公钥指纹（PEM 的 SHA256），防公钥整体替换
LICENSE_PUBLIC_KEY_FINGERPRINT = (
    "2547220A0D693CA9A063A5429E94E34E3C04E988D5E9364EAC86E48A9B421B2C"
)

TRIAL_DAYS = 30
_TRIAL_MAC_KEY = b"TDS-TRIAL-v1::BY LAOMENG::2026"

# 版位能力矩阵：所有签发值都会被这一矩阵裁剪，签发方无法越权放大
EDITIONS: dict[str, dict[str, Any]] = {
    "community": {
        "label": "社区版",
        "max_params_b": 12,
        "max_ctx": 8192,
        "max_concurrency": 1,
        "features": [],
    },
    "pro": {
        "label": "专业版",
        "max_params_b": 1000,
        "max_ctx": 131072,
        "max_concurrency": 2,
        "features": ["cuda_graph", "kv_paging", "studio", "quant"],
    },
    "studio": {
        "label": "工作室版",
        "max_params_b": 1000,
        "max_ctx": 262144,
        "max_concurrency": 4,
        "features": ["cuda_graph", "kv_paging", "studio", "quant", "multi_machine"],
    },
    "oem": {
        "label": "OEM 授权",
        "max_params_b": 1000,
        "max_ctx": 262144,
        "max_concurrency": 32,
        "features": [
            "cuda_graph",
            "kv_paging",
            "studio",
            "quant",
            "multi_machine",
            "white_label",
        ],
    },
}

ALL_FEATURES = sorted({f for e in EDITIONS.values() for f in e["features"]})


class LicenseError(RuntimeError):
    """授权校验失败或能力越界。"""


# --------------------------------------------------------------------------- #
# 规范化与签名
# --------------------------------------------------------------------------- #
def canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    """授权文件签名对象：去掉 sig 字段后的规范化 JSON（键排序、无多余空格）。

    v3.50「溯净」：这一串签名字节也不由这里手写，改由底座 ``tds.mxh.Mxh_canon`` 写（E57）。
    换的是**写法**，不是**数**——``canonical_bytes_same`` 当场核两串逐字节相同，
    故已在盘上的授权文件照旧验得过。
    """
    body = {k: v for k, v in payload.items() if k != "sig"}
    try:
        return Mxh_canon_bytes(body)
    except Mxh_CanonError:
        # 底座拒写的那一小撮（浮点、字节串）照老写法原样写：盘上已签出去的授权文件
        # 换个写法就验不过，故这一句只留在「底座不认」的分支里（E57）。
        return json.dumps(body, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")


def canonical_bytes_same(payload: Mapping[str, Any]) -> bool:
    """底座写的签名字节，与 v3.36 之前手写的那串，逐字节相同吗（E57 的当场凭证）。"""
    body = {k: v for k, v in payload.items() if k != "sig"}
    old = json.dumps(
        body, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return old == Mxh_canon_bytes(body)


def _require_crypto() -> None:
    if not _CRYPTO_OK:
        raise LicenseError(
            "缺少 cryptography 依赖，无法验签授权文件。请安装: pip install cryptography"
        )


def load_license_public_key(pem: bytes | None = None) -> "Ed25519PublicKey":
    """加载授权公钥并强制校验指纹；指纹不符直接拒绝。"""
    _require_crypto()
    source = "内置授权公钥"
    if pem is None:
        pem = DEFAULT_LICENSE_PUBLIC_KEY_PEM
    else:
        source = "外部授权公钥"
    fp = hashlib.sha256(pem).hexdigest().upper()
    if fp != LICENSE_PUBLIC_KEY_FINGERPRINT:
        raise LicenseError(
            f"{source}指纹校验失败：期望 {LICENSE_PUBLIC_KEY_FINGERPRINT}，实际 {fp}。"
            "拒绝使用未知公钥。若为主动轮换密钥，须同步更新 "
            "LICENSE_PUBLIC_KEY_FINGERPRINT 并重新发布。"
        )
    return load_pem_public_key(pem)


def verify_license_signature(payload: Mapping[str, Any], sig_b64: str) -> bool:
    """对授权文件主体验签。"""
    key = load_license_public_key()
    try:
        signature = base64.b64decode(sig_b64, validate=True)
    except Exception:
        return False
    try:
        key.verify(signature, canonical_bytes(payload))
        return True
    except InvalidSignature:
        return False


# --------------------------------------------------------------------------- #
# 机器指纹
# --------------------------------------------------------------------------- #
def _windows_machine_guid() -> str:
    """读取 Windows MachineGuid（安装系统时生成，重装系统才会变）。"""
    try:
        import winreg  # noqa: PLC0415 - 仅 Windows 分支使用

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Cryptography",
            0,
            winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
        ) as key:
            value, _ = winreg.QueryValueEx(key, "MachineGuid")
            return str(value).strip()
    except Exception:
        return ""


def _windows_volume_serial(root: str = "C:\\") -> str:
    """读取系统盘卷序列号（不随文件系统碎片变化）。"""
    try:
        import ctypes  # noqa: PLC0415

        serial = ctypes.c_ulong(0)
        ok = ctypes.windll.kernel32.GetVolumeInformationW(
            ctypes.c_wchar_p(root),
            None,
            0,
            ctypes.byref(serial),
            None,
            None,
            None,
            0,
        )
        return format(serial.value, "08X") if ok else ""
    except Exception:
        return ""


def _posix_machine_id() -> str:
    for candidate in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            text = Path(candidate).read_text(encoding="utf-8", errors="replace").strip()
            if text:
                return text
        except Exception:
            continue
    return ""


def machine_fingerprint_parts() -> dict[str, str]:
    """采集指纹原始部件。任一部分失败的留空，不抛异常。"""
    system = platform.system()
    parts = {"node": platform.node().strip()}
    if system == "Windows":
        parts["machine_id"] = _windows_machine_guid()
        parts["volume"] = _windows_volume_serial()
    else:
        parts["machine_id"] = _posix_machine_id()
        parts["volume"] = ""
    if not any(parts.values()):
        # 极端情况下退回 MAC 地址，保证指纹始终可用
        parts["mac"] = format(platform.uname().machine or "unknown")
    return parts


def machine_fingerprint(parts: Mapping[str, str] | None = None) -> str:
    """计算 16 位大写十六进制机器指纹。

    ``parts`` 仅供测试与特殊部署传入；生产调用不传参，由本机信息推导。
    注意：指纹只用于"授权文件是否绑定这台机器"，不采集任何个人信息，
    不含用户名、路径、IP。
    """
    raw = dict(parts) if parts is not None else machine_fingerprint_parts()
    joined = "|".join(f"{k}={v}" for k, v in sorted(raw.items()))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16].upper()


# --------------------------------------------------------------------------- #
# 时间与路径
# --------------------------------------------------------------------------- #
def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse_time(value: Any) -> datetime | None:
    if value in (None, "", "never", "NEVER"):
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _fmt_time(dt: datetime | None) -> str:
    return "" if dt is None else dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def state_dir() -> Path:
    """授权与试用记录的本地状态目录（不写入安装目录，避免权限问题）。"""
    override = os.environ.get("TDS_STATE_DIR")
    if override:
        return Path(override)
    if platform.system() == "Windows":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "LMSL-TDS"
    return Path.home() / ".lmsl-tds"


def find_license_file() -> Path | None:
    """按优先级查找授权文件：环境变量 → 用户状态目录 → 安装目录。"""
    env = os.environ.get("TDS_LICENSE_FILE")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.append(state_dir() / "tds.lic")
    candidates.append(Path(__file__).resolve().parents[2] / "tds.lic")
    for path in candidates:
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


# --------------------------------------------------------------------------- #
# 授权文件
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class License:
    """一份已解析的授权文件（尚未验签，用 ``verify_license`` 校验）。"""

    serial: str
    licensee: str
    edition: str
    max_machines: int
    issued_at: str
    expires_at: str
    fingerprints: tuple[str, ...] = ()
    features: tuple[str, ...] = ()
    note: str = ""
    sig: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def label(self) -> str:
        return EDITIONS.get(self.edition, {}).get("label", self.edition or "未知版位")

    def to_payload(self) -> dict[str, Any]:
        """还原签名主体（不含 sig），供重新验签/审计使用。"""
        return {
            "format": LICENSE_FORMAT,
            "serial": self.serial,
            "licensee": self.licensee,
            "edition": self.edition,
            "max_machines": self.max_machines,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "fingerprints": list(self.fingerprints),
            "features": list(self.features),
            "note": self.note,
        }


def parse_license(data: Mapping[str, Any]) -> License:
    """把 JSON dict 解析为 License；格式不对抛 LicenseError。"""
    if not isinstance(data, Mapping):
        raise LicenseError("授权文件不是 JSON 对象")
    fmt = str(data.get("format", "")).strip()
    if fmt != LICENSE_FORMAT:
        raise LicenseError(f"授权文件格式不支持：期望 {LICENSE_FORMAT}，实际 {fmt or '空'}")
    edition = str(data.get("edition", "")).strip().lower()
    if edition not in EDITIONS:
        raise LicenseError(f"未知版位：{edition or '空'}（合法值：{', '.join(EDITIONS)}）")
    fingerprints = data.get("fingerprints") or []
    if isinstance(fingerprints, str):
        fingerprints = [fingerprints]
    features = data.get("features") or []
    if isinstance(features, str):
        features = [features]
    try:
        max_machines = int(data.get("max_machines", 1))
    except (TypeError, ValueError):
        raise LicenseError("max_machines 必须是整数") from None
    return License(
        serial=str(data.get("serial", "")).strip(),
        licensee=str(data.get("licensee", "")).strip(),
        edition=edition,
        max_machines=max_machines,
        issued_at=str(data.get("issued_at", "")).strip(),
        expires_at=str(data.get("expires_at", "")).strip(),
        fingerprints=tuple(str(x).strip().upper() for x in fingerprints if str(x).strip()),
        features=tuple(str(x).strip() for x in features if str(x).strip()),
        note=str(data.get("note", "")),
        sig=str(data.get("sig", "")),
        raw=dict(data),
    )


def load_license(path: str | Path) -> License:
    """从文件读取并解析授权文件（不验签）。"""
    p = Path(path)
    if not p.is_file():
        raise LicenseError(f"授权文件不存在: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LicenseError(f"授权文件不是合法 JSON: {exc}") from exc
    return parse_license(data)


def verify_license(
    lic: License,
    fingerprint: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """完整校验：格式 → 签名 → 机器绑定 → 有效期 → 版位裁剪。

    返回 dict（不抛异常），``ok`` 为最终结论，``reason`` 给出中文原因。
    """
    now = now or _utcnow()
    fp = (fingerprint or machine_fingerprint()).upper()
    result: dict[str, Any] = {
        "ok": False,
        "reason": "",
        "serial": lic.serial,
        "licensee": lic.licensee,
        "edition": lic.edition,
        "label": lic.label,
        "signature_ok": False,
        "machine_ok": False,
        "expired": False,
        "expires_at": lic.expires_at,
        "days_left": None,
        "max_machines": lic.max_machines,
        "machine_fingerprint": fp,
    }

    # 1) 签名（覆盖全部字段，改任何字段都会失败）
    try:
        result["signature_ok"] = verify_license_signature(lic.raw, lic.sig)
    except LicenseError as exc:
        result["reason"] = str(exc)
        return result
    if not result["signature_ok"]:
        result["reason"] = "签名校验失败：授权文件被修改，或非本工作室签发"
        return result

    # 2) 机器绑定（max_machines=0 表示不限机器，即浮动授权）
    if lic.max_machines == 0:
        result["machine_ok"] = True
    else:
        result["machine_ok"] = fp in lic.fingerprints
    if not result["machine_ok"]:
        result["reason"] = (
            f"该授权未绑定本机（本机指纹 {fp}）。请联系签发方追加机器或更换授权文件"
        )
        return result

    # 3) 有效期
    expires = _parse_time(lic.expires_at)
    if expires is not None:
        if now > expires:
            result["expired"] = True
            result["reason"] = f"授权已于 {_fmt_time(expires)} 到期"
            return result
        result["days_left"] = max(0, (expires - now).days)

    result["ok"] = True
    result["reason"] = "授权有效"
    return result


def resolve_limits(lic: License) -> dict[str, Any]:
    """按版位矩阵裁剪签发值：签发方不能越权放大能力。"""
    caps = EDITIONS[lic.edition]
    granted = set(lic.features) & set(caps["features"])
    return {
        "max_params_b": int(caps["max_params_b"]),
        "max_ctx": int(caps["max_ctx"]),
        "max_concurrency": int(caps["max_concurrency"]),
        "features": sorted(granted),
    }


# --------------------------------------------------------------------------- #
# 试用期（首次运行起算，本地记录 + HMAC 防手改）
# --------------------------------------------------------------------------- #
def _trial_mac(fingerprint: str, first_run: str) -> str:
    body = f"{fingerprint}|{first_run}".encode("utf-8")
    return hmac.new(_TRIAL_MAC_KEY, body, hashlib.sha256).hexdigest()


def trial_state(
    now: datetime | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """读取（首次则创建）试用期记录。

    ``active`` 表示试用仍在有效期；记录被篡改时 ``tampered=True`` 且按已过期处理。
    """
    now = now or _utcnow()
    path = Path(path) if path is not None else state_dir() / "trial.json"
    fp = machine_fingerprint()
    out: dict[str, Any] = {
        "active": False,
        "days_left": 0,
        "started_at": "",
        "expires_at": "",
        "tampered": False,
        "path": str(path),
    }
    data: dict[str, Any] | None = None
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = None

    if not data:
        started = now
        record = {
            "fingerprint": fp,
            "first_run": _fmt_time(started),
            "last_run": _fmt_time(now),
        }
        record["mac"] = _trial_mac(fp, record["first_run"])
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass  # 只读环境下降级为无记录试用，不阻塞启动
        out.update(
            active=True,
            days_left=TRIAL_DAYS,
            started_at=record["first_run"],
            expires_at=_fmt_time(started + timedelta(days=TRIAL_DAYS)),
        )
        return out

    first_run = str(data.get("first_run", ""))
    mac = str(data.get("mac", ""))
    if not first_run or mac != _trial_mac(str(data.get("fingerprint", "")), first_run):
        out.update(tampered=True, started_at=first_run)
        return out

    started = _parse_time(first_run)
    if started is None:
        out.update(tampered=True, started_at=first_run)
        return out

    expiry = started + timedelta(days=TRIAL_DAYS)
    out["started_at"] = _fmt_time(started)
    out["expires_at"] = _fmt_time(expiry)
    out["days_left"] = max(0, (expiry - now).days)
    out["active"] = now <= expiry
    try:  # 顺带刷新 last_run（仅记录用途，不参与判定）
        data["last_run"] = _fmt_time(now)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass
    return out


# --------------------------------------------------------------------------- #
# 状态聚合（唯一对外入口）
# --------------------------------------------------------------------------- #
def _strict() -> bool:
    return os.environ.get("TDS_LICENSE_STRICT", "").strip().lower() in {"1", "true", "yes", "on"}


def _integrity_field() -> dict[str, Any]:
    """核心代码完整性快照：只读附加字段，不参与授权判定。

    自检自身故障时返回 ``ok=True``，保证授权链路不被自检问题拖死（防护不能
    变成新的单点故障）。
    """
    try:
        return _integrity_snippet()
    except Exception as exc:  # pragma: no cover - 自检异常兜底
        return {"state": "unavailable", "ok": True, "message": f"完整性自检不可用：{exc}"}


def license_status(
    lic_path: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """聚合授权状态：licensed / trial / trial_expired / community / invalid。

    这是 UI、服务端、SDK 都该调用的唯一状态入口，返回结构稳定可 JSON 序列化。
    """
    now = now or _utcnow()
    fp = machine_fingerprint()
    status: dict[str, Any] = {
        "state": "community",
        "edition": "community",
        "label": EDITIONS["community"]["label"],
        "limits": {
            "max_params_b": EDITIONS["community"]["max_params_b"],
            "max_ctx": EDITIONS["community"]["max_ctx"],
            "max_concurrency": EDITIONS["community"]["max_concurrency"],
            "features": [],
        },
        "features": [],
        "licensee": "",
        "serial": "",
        "expires_at": "",
        "days_left": None,
        "max_machines": 0,
        "machine_fingerprint": fp,
        "license_file": "",
        "trial": {},
        "message": "",
        "strict": _strict(),
        "crypto_available": _CRYPTO_OK,
        "integrity": _integrity_field(),
    }

    path = Path(lic_path) if lic_path is not None else find_license_file()
    lic_error = ""
    if path is not None and path.is_file():
        status["license_file"] = str(path)
        try:
            lic = load_license(path)
            verdict = verify_license(lic, fingerprint=fp, now=now)
        except LicenseError as exc:
            verdict = {"ok": False, "reason": str(exc)}
        if verdict.get("ok"):
            limits = resolve_limits(lic)
            status.update(
                state="licensed",
                edition=lic.edition,
                label=lic.label,
                limits=limits,
                features=limits["features"],
                licensee=lic.licensee,
                serial=lic.serial,
                expires_at=lic.expires_at,
                days_left=verdict.get("days_left"),
                max_machines=lic.max_machines,
                message=f"{lic.label}授权有效",
            )
            return status
        lic_error = str(verdict.get("reason") or "授权无效")
        status["message"] = f"授权文件不可用：{lic_error}"
    elif lic_path is not None:
        status["message"] = f"指定授权文件不存在：{lic_path}"

    trial = trial_state(now=now)
    status["trial"] = trial
    exp = EDITIONS["pro"]
    if trial.get("active"):
        status.update(
            state="trial",
            edition="pro",
            label=f"{exp['label']}（试用）",
            limits={
                "max_params_b": exp["max_params_b"],
                "max_ctx": exp["max_ctx"],
                "max_concurrency": exp["max_concurrency"],
                "features": list(exp["features"]),
            },
            features=list(exp["features"]),
            expires_at=str(trial.get("expires_at", "")),
            days_left=trial.get("days_left"),
            message=status["message"]
            or f"专业版试用中，剩余 {trial.get('days_left')} 天",
        )
        return status

    if trial.get("tampered"):
        status["message"] = "试用记录校验失败（疑似篡改），已按社区版运行"
        status["state"] = "invalid"
    else:
        status["state"] = "invalid" if lic_error else "trial_expired"
        if not status["message"]:
            status["message"] = (
                "专业版试用已到期，已按社区版运行" if lic_error == "" else lic_error
            )
    return status


#: 完整性判定为篡改时，哪些处置档会真正压缩能力（monitor 只记录不动能力）
_DEGRADING_INTEGRITY_MODES = ("degrade", "strict")

#: 完整性段可能出现的「已被改动」状态
_TAMPERED_STATES = frozenset({"tampered", "signature_invalid", "modified"})


def _community_caps() -> dict[str, Any]:
    """社区版能力集：完整性降级时的唯一去向。"""
    ed = EDITIONS["community"]
    return {
        "edition": "community",
        "label": ed["label"],
        "state": "community",
        "max_params_b": ed["max_params_b"],
        "max_ctx": ed["max_ctx"],
        "max_concurrency": ed["max_concurrency"],
        "features": list(ed.get("features") or []),
        "strict": _strict(),
    }


def integrity_gate(status: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """核心代码完整性闸门：判定当前能力集是否必须被压回社区版。

    设计意图（防破解工厂措施的落点）：破解者想解锁付费能力，最直接的一手是改
    源码里的授权判定。此闸门把「能力集」与「核心代码指纹」绑死——源码被动过且
    验签不过时，即便授权文件合法，能力集也一律回落到社区版。默认档位 monitor
    只记录不压缩，保证开发态与未部署清单的机器不受影响。
    """
    st = dict(status) if status is not None else license_status()
    integ = st.get("integrity")
    if not isinstance(integ, Mapping):
        integ = _integrity_field()
    if not isinstance(integ, Mapping):
        integ = {}
    mode = str(integ.get("mode") or "monitor").strip().lower()
    state = str(integ.get("state") or "").strip().lower()
    tampered = bool(integ.get("tampered")) or state in _TAMPERED_STATES
    degraded = bool(tampered and mode in _DEGRADING_INTEGRITY_MODES)
    return {
        "degraded": degraded,
        "tampered": bool(tampered),
        "mode": mode,
        "state": state or "unknown",
        "message": (
            "核心代码完整性校验未通过，已回落社区版能力"
            if degraded
            else ("检测到核心代码被改动，当前为监控档，仅记录不降级" if tampered else "")
        ),
    }


def capabilities(status: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """取当前能力集（限制 + 功能），供生成链/服务端读取。

    完整性闸门命中时返回社区版能力集，并带 ``integrity_degraded=True`` 说明原因；
    否则与授权档位一致。调用方无需感知细节，读 ``features``/``max_*`` 即可。
    """
    st = dict(status) if status is not None else license_status()
    gate = integrity_gate(st)
    if gate["degraded"]:
        caps = _community_caps()
        caps["integrity_degraded"] = True
        caps["integrity_mode"] = gate["mode"]
        caps["integrity_state"] = gate["state"]
        caps["message"] = gate["message"]
        return caps
    limits = dict(st.get("limits") or {})
    return {
        "edition": st.get("edition", "community"),
        "label": st.get("label", EDITIONS["community"]["label"]),
        "state": st.get("state", "community"),
        "max_params_b": limits.get("max_params_b"),
        "max_ctx": limits.get("max_ctx"),
        "max_concurrency": limits.get("max_concurrency"),
        "features": list(st.get("features") or []),
        "strict": bool(st.get("strict")),
        "integrity_degraded": False,
    }


# --------------------------------------------------------------------------- #
# 能力闸门
# --------------------------------------------------------------------------- #
def has_feature(feature: str, status: Mapping[str, Any] | None = None) -> bool:
    return str(feature) in capabilities(status)["features"]


def require_feature(feature: str, status: Mapping[str, Any] | None = None) -> None:
    """功能闸门：无该功能时，严格模式抛 LicenseError，否则静默放行（由调用方决定降级）。"""
    if has_feature(feature, status):
        return
    caps = capabilities(status)
    gate = integrity_gate(status)
    if gate["degraded"]:
        msg = f"{gate['message']}（功能 {feature} 不可用，需恢复原始核心代码）"
    else:
        msg = (
            f"功能 {feature} 需要更高版位（当前 {caps['label']}）。"
            "升级到专业版/工作室版后可启用"
        )
    if _strict():
        raise LicenseError(msg)


def check_limits(
    params_b: float | None = None,
    ctx: int | None = None,
    concurrency: int | None = None,
    status: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """额度闸门：模型规模 / 上下文长度 / 并发数。

    返回 ``ok``、``violations``（中文说明）与 ``action``（block / warn）。
    严格模式返回 ``action=block`` 且 ``ok=False``；宽松模式 ``action=warn``，
    不中断已有工作流，只提示降级。
    """
    caps = capabilities(status)
    violations: list[str] = []
    if params_b is not None and params_b > caps["max_params_b"]:
        violations.append(
            f"模型规模 {params_b}B 超出 {caps['label']} 上限 {caps['max_params_b']}B"
        )
    if ctx is not None and ctx > caps["max_ctx"]:
        violations.append(
            f"上下文 {ctx} tokens 超出 {caps['label']} 上限 {caps['max_ctx']}"
        )
    if concurrency is not None and concurrency > caps["max_concurrency"]:
        violations.append(
            f"并发 {concurrency} 超出 {caps['label']} 上限 {caps['max_concurrency']}"
        )
    strict = _strict()
    return {
        "ok": not violations,
        "violations": violations,
        "action": "block" if (violations and strict) else ("warn" if violations else "pass"),
        "limits": {k: caps[k] for k in ("max_params_b", "max_ctx", "max_concurrency")},
        "edition": caps["edition"],
    }


def describe(status: Mapping[str, Any] | None = None) -> str:
    """给 CLI / 日志用的一行摘要。"""
    st = dict(status) if status is not None else license_status()
    caps = capabilities(st)
    exp = st.get("expires_at") or ("永久" if st.get("state") == "licensed" else "-")
    return (
        f"状态={st.get('state')} 版位={caps['label']} "
        f"模型≤{caps['max_params_b']}B 上下文≤{caps['max_ctx']} 并发≤{caps['max_concurrency']} "
        f"功能={','.join(caps['features']) or '无'} 到期={exp} | {st.get('message', '')}"
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tds-license", description="TDS 授权状态查询与校验"
    )
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("status", help="显示当前授权状态")
    sub.add_parser("fingerprint", help="显示本机机器指纹")
    verify = sub.add_parser("verify", help="校验指定授权文件")
    verify.add_argument("file")
    args = parser.parse_args(argv)

    if args.cmd == "fingerprint":
        parts = machine_fingerprint_parts()
        print(f"机器指纹: {machine_fingerprint(parts)}")
        for key in sorted(parts):
            if parts[key]:
                print(f"  {key}: {parts[key]}")
        return 0

    if args.cmd == "verify":
        try:
            lic = load_license(args.file)
        except LicenseError as exc:
            print(f"[失败] {exc}")
            return 2
        verdict = verify_license(lic)
        for key in ("ok", "reason", "edition", "label", "licensee", "serial",
                    "expires_at", "days_left", "machine_ok", "signature_ok", "machine_fingerprint"):
            print(f"{key}: {verdict.get(key)}")
        return 0 if verdict.get("ok") else 1

    status = license_status()
    print(describe(status))
    print(f"授权文件: {status.get('license_file') or '未找到'}")
    print(f"严格模式: {'开' if status.get('strict') else '关'}")
    if status.get("trial"):
        print(f"试用记录: {status['trial'].get('path')}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
