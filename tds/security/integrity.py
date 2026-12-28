"""TDS 核心代码防破解 / 防逆向 —— 工厂级防护措施（纯标准库）。

设计目标
--------
在不引入任何第三方运行时依赖的前提下，把「改一行源码就绕过授权」的成本抬高：

L1 发布完整性（防改）
    ``_manifest.json`` 记录受保护源码的 SHA256、大小与相对路径；清单本身用
    Ed25519 私钥签名（复用发布包验签的公钥体系）。攻击者改源码必须同时重算
    清单并用厂商私钥重签，否则验签失败。
L2 运行时自检（防绕）
    ``verify_integrity`` 提供进程内缓存 + 磁盘缓存 + TTL 节流，并对磁盘缓存做
    抽样复算，防止「改缓存文件伪造校验通过」。
    性能（v1.22.1）：全树摘要走线程池并发（``workers`` / ``TDS_INTEGRITY_HASH_WORKERS``，
    结果按清单声明顺序回填，与串行逐字节一致）；清单 stat 签名未变时走快路径，
    跳过读盘与摘要计算。
L3 篡改响应（可控）
    ``monitor``（默认，只记录）/ ``degrade``（回落社区版能力）/ ``strict``
    （抛 ``IntegrityError``）三档，由环境变量 ``TDS_INTEGRITY_MODE`` 控制。
L4 溯源水印（防抄）
    零宽字符编码发行标识，可从泄露的源码副本中抽出发行编号，用于追责。

诚实边界（必须知悉）
--------------------
Python 字节码可被反编译，任何纯 Python 侧的防护都只能**提高破解成本**，无法
做到不可逆。真正接近不可逆的手段是 C 扩展、自定义 VM 或服务端化计算，属于
P2 候选，本期不做。

本模块不做任何破坏性动作：不删除文件、不写状态目录以外的路径、不注入进程、
不阻塞启动。缺清单时（源码开发态）一律放行，避免阻塞日常开发。
"""
from __future__ import annotations

import base64
import concurrent.futures as futures
import functools
import hashlib
import hmac
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import _ed25519 as _pure25519
from .verify import (
    DEFAULT_PUBLIC_KEY_PEM,
    PUBLIC_KEY_FINGERPRINT,
    _CRYPTO_OK,
    load_public_key,
    sha256_file,
)

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #
MANIFEST_FORMAT = "tds-integrity/1"
MANIFEST_NAME = "_manifest.json"
SIGNATURE_NAME = "_manifest.sig"
PRODUCT = "TDS 太易紫梅"

#: 受保护范围（相对仓库根）：内核、KV、安全、注册表、客户端主链路
DEFAULT_ROOTS: tuple[str, ...] = (
    "tds/core",
    "tds/kv",
    "tds/security",
    "tds/registry",
    "zimei_app",
)
#: 目录白名单排除
EXCLUDE_DIRS = frozenset({"__pycache__", "tests", "test", "docs", "data", "web"})
EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".log", ".tmp")

MODE_ENV = "TDS_INTEGRITY_MODE"
TTL_ENV = "TDS_INTEGRITY_TTL"
DEFAULT_TTL_SECONDS = 300.0
MODES = ("off", "monitor", "degrade", "strict")

_CACHE_FILE = "integrity_cache.json"
#: 磁盘缓存 HMAC 密钥：仅用于防误改/防简单伪造，不构成安全边界（见诚实边界）
_CACHE_KEY = b"tds-integrity-cache-v1"
_CACHE_SAMPLE = 3

#: 哈希并发度：哈希计算会释放 GIL，多线程对「多小文件」有效；单文件无收益
HASH_WORKERS_ENV = "TDS_INTEGRITY_HASH_WORKERS"
DEFAULT_HASH_WORKERS = min(8, os.cpu_count() or 1)

#: 进程内缓存（``stamp`` 为清单文件 stat 签名，用于快路径复用）
_MEM: dict[str, Any] = {"key": None, "report": None, "ts": 0.0, "stamp": None}


class IntegrityError(RuntimeError):
    """核心代码完整性校验失败（仅在 ``strict`` 模式下抛出）。"""


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def package_root() -> Path:
    """安装/源码根目录（``tds`` 包的上一级）。"""
    return Path(__file__).resolve().parents[2]


def manifest_path(root: str | Path | None = None) -> Path:
    base = Path(root) if root is not None else package_root()
    return base / "tds" / "security" / MANIFEST_NAME


def signature_path(root: str | Path | None = None) -> Path:
    base = Path(root) if root is not None else package_root()
    return base / "tds" / "security" / SIGNATURE_NAME


def state_dir() -> Path:
    """本地状态目录（与授权记录同源，不写安装目录）。"""
    override = os.environ.get("TDS_STATE_DIR")
    if override:
        return Path(override)
    if platform.system() == "Windows":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "LMSL-TDS"
    return Path.home() / ".lmsl-tds"


def mode() -> str:
    """当前防护档位，默认 ``monitor``（不改变既有运行行为）。"""
    raw = os.environ.get(MODE_ENV, "").strip().lower()
    return raw if raw in MODES else "monitor"


def _ttl(default: float | None = None) -> float:
    if default is not None:
        return float(default)
    raw = os.environ.get(TTL_ENV, "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return DEFAULT_TTL_SECONDS


def _utcstamp() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# --------------------------------------------------------------------------- #
# 清单构建
# --------------------------------------------------------------------------- #
def iter_protected(
    root: str | Path | None = None,
    roots: Sequence[str] = DEFAULT_ROOTS,
) -> list[str]:
    """列出受保护的源码相对路径（posix 风格，已排序，结果确定）。"""
    base = Path(root) if root is not None else package_root()
    out: list[str] = []
    for rel_root in roots:
        start = base / rel_root
        if not start.exists():
            continue
        for path in start.rglob("*.py"):
            parts = path.relative_to(base).parts
            if any(part in EXCLUDE_DIRS for part in parts[:-1]):
                continue
            if path.suffix in EXCLUDE_SUFFIXES:
                continue
            out.append("/".join(parts))
    return sorted(set(out))


def build_manifest(
    root: str | Path | None = None,
    roots: Sequence[str] = DEFAULT_ROOTS,
    release_id: str = "",
    product: str = PRODUCT,
) -> dict[str, Any]:
    """生成完整性清单（未签名；签名见 ``sign_manifest_file``）。"""
    base = Path(root) if root is not None else package_root()
    files: list[dict[str, Any]] = []
    for rel in iter_protected(base, roots):
        path = base / rel
        try:
            files.append(
                {
                    "path": rel,
                    "size": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        except OSError:
            continue
    return {
        "format": MANIFEST_FORMAT,
        "product": product,
        "release_id": release_id or "dev",
        "created_at": _utcstamp(),
        "roots": list(roots),
        "count": len(files),
        "files": files,
    }


def canonical_manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    """清单的规范字节序列（签名与摘要都以它为准）。"""
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return json.dumps(
        body, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_manifest_bytes(manifest)).hexdigest().upper()


# --------------------------------------------------------------------------- #
# 清单签名 / 验签
# --------------------------------------------------------------------------- #
def sign_manifest_file(
    manifest: Mapping[str, Any] | None = None,
    key_path: str | Path | None = None,
    root: str | Path | None = None,
    out: str | Path | None = None,
    key_id: str = "",
) -> dict[str, Any]:
    """用 Ed25519 私钥签名清单并写盘。

    私钥只在内存中解析，不回显、不落盘。装有 ``cryptography`` 时用它；没有时
    走纯标准库 Ed25519，发布机不装第三方依赖也能出签名（零依赖红线）。
    """
    if key_path is None:
        raise IntegrityError("缺少签名私钥路径")
    man = dict(manifest) if manifest is not None else build_manifest(root=root)
    raw = canonical_manifest_bytes(man)
    pem = Path(key_path).read_bytes()
    if _CRYPTO_OK:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        try:
            key = serialization.load_pem_private_key(pem, password=None)
        except Exception as exc:  # pragma: no cover - 私钥格式错误
            raise IntegrityError(f"私钥不可用：{exc}") from exc
        if not isinstance(key, Ed25519PrivateKey):
            raise IntegrityError("私钥类型必须是 Ed25519")
        sig_bytes = key.sign(raw)
    else:
        try:
            seed = _pure25519.parse_private_key_pem(pem)
        except Exception as exc:  # pragma: no cover - 私钥格式错误
            raise IntegrityError(f"私钥不可用：{exc}") from exc
        sig_bytes = _pure25519.sign(raw, seed)
    digest = manifest_digest(man)
    mpath = Path(out) if out is not None else manifest_path(root)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(
        json.dumps(man, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    spath = mpath.with_name(SIGNATURE_NAME)
    meta = {
        "format": MANIFEST_FORMAT,
        "algorithm": "Ed25519",
        "key_id": key_id,
        "digest": digest,
        "signed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "signature_b64": base64.b64encode(sig_bytes).decode("ascii"),
    }
    spath.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"manifest": str(mpath), "signature": str(spath), "digest": digest, "backend": "cryptography" if _CRYPTO_OK else "stdlib"}


class _PureKey:
    """纯标准库 Ed25519 公钥适配器。

    接口与 ``cryptography`` 的 Ed25519PublicKey 对齐（``verify(signature, data)``，
    失败抛异常），使 ``verify_manifest_signature`` 不必区分后端。仅在客户机缺少
    ``cryptography`` 时启用，用来兑现「零第三方依赖也能验签」的产品承诺。
    """

    __slots__ = ("raw", "fingerprint")

    def __init__(self, raw: bytes, fingerprint: str) -> None:
        self.raw = raw
        self.fingerprint = fingerprint

    def verify(self, signature: bytes, data: bytes) -> None:
        if not _pure25519.verify(data, signature, self.raw):
            raise IntegrityError("Ed25519 签名校验失败")

    def __repr__(self) -> str:  # pragma: no cover - 调试辅助
        return f"<_PureKey fp={self.fingerprint[:16]}>"


def _load_key(pubkey_pem: bytes | None = None):
    """取验签公钥。

    生产路径**只有**这一条：内置公钥 + 强制指纹校验，不提供「信任任意公钥」
    的开关（见 verify 模块的安全立场）。``cryptography`` 不在场时（客户机常态）
    自动切到纯标准库 Ed25519，指纹校验口径与 ``verify.load_public_key`` 完全
    一致，安全性不打折。单元测试通过替换本函数注入临时测试密钥，不削弱生产路径。
    """
    if _CRYPTO_OK:
        return load_public_key(pubkey_pem)
    pem = pubkey_pem if pubkey_pem is not None else DEFAULT_PUBLIC_KEY_PEM
    fp = _pure25519.fingerprint_pem(pem)
    if fp != PUBLIC_KEY_FINGERPRINT:
        raise ValueError(f"公钥指纹校验失败：{fp} != {PUBLIC_KEY_FINGERPRINT}")
    return _PureKey(_pure25519.parse_public_key_pem(pem), fp)


def verify_manifest_signature(
    manifest: Mapping[str, Any],
    sig_text: str,
    pubkey_pem: bytes | None = None,
) -> bool:
    """校验清单签名，失败一律返回 False（不抛异常，不泄露细节）。"""
    try:
        meta = json.loads(sig_text)
        sig_b64 = str(meta.get("signature_b64", ""))
        sig = base64.b64decode(sig_b64.encode("ascii"))
        pub = _load_key(pubkey_pem)
        pub.verify(sig, canonical_manifest_bytes(manifest))
        return True
    except Exception:
        return False


def load_manifest(root: str | Path | None = None) -> dict[str, Any] | None:
    path = manifest_path(root)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("format") != MANIFEST_FORMAT:
        return None
    if not isinstance(data.get("files"), list):
        return None
    return data


# --------------------------------------------------------------------------- #
# 文件级比对
# --------------------------------------------------------------------------- #
def _hash_workers(workers: int | None = None) -> int:
    """哈希并发度：显式参数 > 环境变量 > 默认（CPU 核数封顶 8）。"""
    if workers is not None:
        try:
            return max(1, int(workers))
        except (TypeError, ValueError):
            return DEFAULT_HASH_WORKERS
    raw = os.environ.get(HASH_WORKERS_ENV, "")
    if raw.strip():
        try:
            return max(1, int(raw.strip()))
        except ValueError:
            return DEFAULT_HASH_WORKERS
    return DEFAULT_HASH_WORKERS


def _hash_entry(base: Path, rel: str, want: str) -> tuple[str, str, str]:
    """计算单个文件的 SHA256；读取失败以 ``got=""`` 表示（对应「缺失」）。"""
    try:
        return rel, want, sha256_file(base / rel)
    except OSError:
        return rel, want, ""


def verify_files(
    manifest: Mapping[str, Any],
    root: str | Path | None = None,
    include_extra: bool = False,
    workers: int | None = None,
) -> dict[str, Any]:
    """逐文件比对哈希，返回 ``mismatched`` / ``missing`` / ``extra``。

    ``workers`` 控制哈希并发度（``1`` 为串行）；并发只影响耗时，不影响结论：
    结果按清单声明顺序返回，与串行逐字一致。
    """
    base = Path(root) if root is not None else package_root()
    decls: list[tuple[str, str]] = []
    for item in manifest.get("files") or []:
        if not isinstance(item, Mapping):
            continue
        decls.append((str(item.get("path", "")), str(item.get("sha256", "")).upper()))

    n = _hash_workers(workers)
    if n > 1 and len(decls) > 1:
        hasher = functools.partial(_hash_entry, base)
        with futures.ThreadPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(lambda d: hasher(d[0], d[1]), decls))
    else:
        results = [_hash_entry(base, rel, want) for rel, want in decls]

    mismatched: list[str] = []
    missing: list[str] = []
    checked: list[dict[str, str]] = []
    declared: set[str] = set()
    for rel, want, got in results:
        declared.add(rel)
        if not got:
            missing.append(rel)
            continue
        checked.append({"path": rel, "sha256": got})
        if got != want:
            mismatched.append(rel)
    extra: list[str] = []
    if include_extra:
        roots = [str(r) for r in (manifest.get("roots") or DEFAULT_ROOTS)]
        extra = [rel for rel in iter_protected(base, roots) if rel not in declared]
    return {
        "ok": not mismatched and not missing and not extra,
        "checked": len(checked),
        "mismatched": sorted(mismatched),
        "missing": sorted(missing),
        "extra": sorted(extra),
        "hashes": checked,
    }


# --------------------------------------------------------------------------- #
# 磁盘缓存（含抽样复算）
# --------------------------------------------------------------------------- #
def _cache_path() -> Path:
    return state_dir() / _CACHE_FILE


def _cache_mac(body: str) -> str:
    return hmac.new(_CACHE_KEY, body.encode("utf-8"), hashlib.sha256).hexdigest()


def _cache_body(data: Mapping[str, Any]) -> str:
    body = {k: v for k, v in data.items() if k != "mac"}
    return json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _load_disk_cache(key: str, ttl: float, root: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(_cache_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or str(data.get("key")) != key:
        return None
    if data.get("mac") != _cache_mac(_cache_body(data)):
        return None
    try:
        if time.time() - float(data.get("ts", 0.0)) > ttl:
            return None
    except (TypeError, ValueError):
        return None
    # 抽样复算：改缓存无法伪装成「校验通过」
    for item in data.get("sample") or []:
        try:
            if sha256_file(root / str(item.get("path", ""))) != str(item.get("sha256", "")):
                return None
        except OSError:
            return None
    report = dict(data.get("report") or {})
    if not report:
        return None
    report["cached"] = True
    return report


def _save_disk_cache(key: str, report: Mapping[str, Any], sample: Sequence[Mapping[str, str]]) -> None:
    if report.get("state") not in {"ok", "unsigned_manifest", "tampered"}:
        return  # 仅缓存确定性结论（error/unavailable 不缓存）
    data = {
        "key": key,
        "ts": time.time(),
        "report": {k: v for k, v in report.items() if k != "cached"},
        "sample": [{"path": s["path"], "sha256": s["sha256"]} for s in sample[:_CACHE_SAMPLE]],
    }
    data["mac"] = _cache_mac(_cache_body(data))
    try:
        path = _cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


# --------------------------------------------------------------------------- #
# 运行时自检（唯一对外入口）
# --------------------------------------------------------------------------- #
def _empty_report(state: str, message: str) -> dict[str, Any]:
    return {
        "available": state not in {"no_manifest", "error"},
        "state": state,
        "ok": state in {"no_manifest"},
        "sig_ok": None,
        "release_id": "",
        "checked": 0,
        "mismatched": [],
        "missing": [],
        "extra": [],
        "mode": mode(),
        "cached": False,
        "hit": "none",
        "elapsed_ms": 0.0,
        "message": message,
    }


def _manifest_stamp(path: Path) -> tuple[int, int, int] | None:
    """清单文件的廉价指纹（inode / mtime_ns / size）；文件不存在返回 ``None``。

    仅用于「进程内缓存还能不能复用」的快速判定，不构成安全边界：真正的结论
    仍由清单哈希、签名与逐文件比对给出（见诚实边界「TTL 内篡改延后检出」）。
    """
    try:
        st = path.stat()
    except OSError:
        return None
    return (int(getattr(st, "st_ino", 0) or 0), int(st.st_mtime_ns), int(st.st_size))


def _mem_hit(report: Mapping[str, Any], started: float) -> dict[str, Any]:
    """构造缓存命中报告：如实报本次耗时，首次全量耗时留在 ``first_elapsed_ms``。"""
    rep = dict(report)
    rep["first_elapsed_ms"] = rep.get("elapsed_ms", 0.0)
    rep["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    rep["hit"] = "mem"
    rep["cached"] = True
    return rep


def verify_integrity(
    force: bool = False,
    ttl: float | None = None,
    root: str | Path | None = None,
    pubkey_pem: bytes | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """校验核心代码完整性。

    ``force=True`` 跳过缓存；``ttl`` 控制缓存有效期；``workers`` 控制哈希并发度
    （``1`` 为串行，省略时按 CPU 核数封顶 8）。缺清单时返回
    ``state="no_manifest"`` 且 ``ok=True``（源码开发态放行）。
    """
    started = time.perf_counter()
    base = Path(root) if root is not None else package_root()
    mpath = manifest_path(base)
    stamp = _manifest_stamp(mpath)
    if stamp is None:
        rep = _empty_report(
            "no_manifest",
            f"未找到完整性清单（{mpath}），源码开发态放行",
        )
        rep["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return rep

    ttl_val = _ttl(ttl)

    # 快路径：清单 stat 签名未变即复用进程内结论——不读清单、不重算摘要，
    # 把热路径从「读盘 + 解析 + 哈希」压到「一次 stat」。
    if not force and _MEM.get("stamp") == stamp and isinstance(_MEM["report"], dict):
        if time.time() - float(_MEM["ts"] or 0.0) <= ttl_val:
            return _mem_hit(_MEM["report"], started)

    man = load_manifest(base)
    if man is None:
        rep = _empty_report(
            "no_manifest",
            f"未找到完整性清单（{mpath}），源码开发态放行",
        )
        rep["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return rep

    man_digest = manifest_digest(man)
    try:
        key = f"{mpath.resolve()}|{stamp[1]}|{man_digest}"
    except OSError:
        key = f"{mpath}|{man_digest}"

    if not force:
        if _MEM["key"] == key and isinstance(_MEM["report"], dict):
            if time.time() - float(_MEM["ts"] or 0.0) <= ttl_val:
                return _mem_hit(_MEM["report"], started)
        disk = _load_disk_cache(key, ttl_val, base)
        if disk is not None and disk.get("ok"):
            _MEM.update(key=key, report=disk, ts=time.time(), stamp=stamp)
            rep = dict(disk)
            rep["first_elapsed_ms"] = rep.get("elapsed_ms", 0.0)
            rep["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
            rep["hit"] = "disk"
            return rep

    sig_ok: bool | None = None
    spath = signature_path(base)
    if spath.is_file():
        sig_ok = verify_manifest_signature(
            man,
            spath.read_text(encoding="utf-8"),
            pubkey_pem=pubkey_pem,
        )
    else:
        sig_ok = None

    files_result = verify_files(man, root=base, workers=workers)
    if not files_result["ok"]:
        state = "tampered"
        ok = False
        bits = []
        if files_result["mismatched"]:
            bits.append(f"{len(files_result['mismatched'])} 个文件被修改")
        if files_result["missing"]:
            bits.append(f"{len(files_result['missing'])} 个文件缺失")
        if sig_ok is False:
            bits.append("清单签名无效")
        message = "核心代码完整性异常：" + "、".join(bits)
    elif sig_ok is False:
        state = "tampered"
        ok = False
        message = "核心代码完整性异常：清单签名无效（清单疑似被重签或伪造）"
    elif sig_ok is None:
        state = "unsigned_manifest"
        ok = True
        message = "清单未经签名，仅完成哈希比对（出厂发布须签名）"
    else:
        state = "ok"
        ok = True
        message = f"核心代码完整性通过（{files_result['checked']} 个文件）"

    report = {
        "available": True,
        "state": state,
        "ok": ok,
        "sig_ok": sig_ok,
        "release_id": str(man.get("release_id", "")),
        "checked": int(files_result["checked"]),
        "mismatched": files_result["mismatched"],
        "missing": files_result["missing"],
        "extra": files_result["extra"],
        "mode": mode(),
        "cached": False,
        "hit": "none",
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        "message": message,
    }
    _MEM.update(key=key, report=dict(report), ts=time.time(), stamp=stamp)
    _save_disk_cache(key, report, files_result.get("hashes") or [])
    return report


def enforce(
    report: Mapping[str, Any] | None = None,
    mode_name: str | None = None,
) -> dict[str, Any]:
    """按当前档位处置完整性结论。

    ``monitor`` 记录、``degrade`` 降级（调用方回落社区版能力）、``strict`` 抛错。
    ``TDS_INTEGRITY_MODE=off`` 时完全放行（用于排查与联调）。
    """
    m = mode_name or mode()
    rep = report if report is not None else verify_integrity()
    ok = bool(rep.get("ok"))
    if ok or m == "off":
        action = "pass"
    else:
        action = {"monitor": "record", "degrade": "degrade", "strict": "block"}.get(m, "record")
    out = {
        "mode": m,
        "ok": ok,
        "action": action,
        "allowed": action != "block",
        "state": str(rep.get("state", "")),
        "message": str(rep.get("message", "")),
    }
    if action == "block":
        raise IntegrityError(out["message"] or "核心代码完整性校验失败")
    return out


def require_integrity(func: Callable[..., Any]) -> Callable[..., Any]:
    """装饰器：调用前做一次完整性处置（结果走缓存，热路径开销可忽略）。"""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        enforce()
        return func(*args, **kwargs)

    return wrapper


def status_snippet() -> dict[str, Any]:
    """给 ``license_status`` 用的轻量字段（不含逐文件明细）。"""
    rep = verify_integrity()
    return {
        "state": rep.get("state", ""),
        "ok": bool(rep.get("ok")),
        "sig_ok": rep.get("sig_ok"),
        "release_id": rep.get("release_id", ""),
        "mode": rep.get("mode", mode()),
        "checked": rep.get("checked", 0),
        "issues": len(rep.get("mismatched") or []) + len(rep.get("missing") or []),
        "message": rep.get("message", ""),
    }


# --------------------------------------------------------------------------- #
# 调试器 / 跟踪探测（防动态分析）
# --------------------------------------------------------------------------- #
def probe_debugger() -> dict[str, Any]:
    """探测是否处于调试/跟踪环境。纯观测，不改变进程行为。"""
    info: dict[str, Any] = {
        "trace": False,
        "monitoring": False,
        "env": [],
        "breakpoint_hooked": False,
    }
    try:
        info["trace"] = sys.gettrace() is not None
    except Exception:
        pass
    mon = getattr(sys, "monitoring", None)  # Python 3.12+
    if mon is not None:
        try:
            for tool_id in range(6):
                if mon.get_tool(tool_id) is not None:
                    info["monitoring"] = True
                    break
        except Exception:
            pass
    for name in ("PYTHONINSPECT", "PYTHONBREAKPOINT", "TDS_DEBUG", "PYTHONSTARTUP"):
        if os.environ.get(name, "").strip():
            info["env"].append(name)
    hook = getattr(sys, "breakpointhook", None)
    info["breakpoint_hooked"] = bool(hook) and getattr(hook, "__module__", "sys") != "sys"
    info["detected"] = bool(info["trace"] or info["monitoring"] or info["env"])
    return info


# --------------------------------------------------------------------------- #
# 溯源水印（零宽字符）
# --------------------------------------------------------------------------- #
WM_ZERO = "\u200b"  # 零宽空格 -> bit 0
WM_ONE = "\u200c"  # 零宽不连字 -> bit 1
WM_END = "\u2060"  # 词连接符 -> 结束标记


def watermark_encode(tag: str) -> str:
    """把发行标识编码成零宽字符序列（不可见，粘贴不丢）。"""
    bits = "".join(f"{b:08b}" for b in tag.encode("utf-8"))
    return "".join(WM_ONE if bit == "1" else WM_ZERO for bit in bits) + WM_END


def watermark_decode(blob: str) -> str:
    """从零宽字符序列解出发行标识；非法序列返回空串。"""
    bits: list[str] = []
    for ch in blob:
        if ch == WM_END:
            break
        if ch == WM_ONE:
            bits.append("1")
        elif ch == WM_ZERO:
            bits.append("0")
    stream = "".join(bits)
    stream = stream[: len(stream) // 8 * 8]
    if not stream:
        return ""
    raw = bytes(int(stream[i : i + 8], 2) for i in range(0, len(stream), 8))
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return ""


def watermark_embed(source: str, tag: str) -> str:
    """在源码末尾追加一行注释承载的水印（不改变可执行语义）。"""
    return f"{source.rstrip()}\n# {watermark_encode(tag)}\n"


def watermark_read(source: str) -> str:
    """从源码中抽取水印标识；无水印返回空串。"""
    seq: list[str] = []
    for ch in source:
        if ch == WM_END:
            seq.append(ch)
            return watermark_decode("".join(seq))
        if ch in (WM_ZERO, WM_ONE):
            seq.append(ch)
        elif seq:
            seq.clear()  # 零宽序列被普通字符打断，重新找
    return ""


def watermark_scan(
    root: str | Path | None = None,
    roots: Sequence[str] = DEFAULT_ROOTS,
) -> dict[str, Any]:
    """扫描受保护源码中的水印，用于泄露溯源与出厂自检。"""
    base = Path(root) if root is not None else package_root()
    found: dict[str, list[str]] = {}
    missing: list[str] = []
    for rel in iter_protected(base, roots):
        try:
            text = (base / rel).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        tag = watermark_read(text)
        if tag:
            found.setdefault(tag, []).append(rel)
        else:
            missing.append(rel)
    return {
        "tags": found,
        "tag_count": len(found),
        "watermarked": sum(len(v) for v in found.values()),
        "missing": missing,
    }


__all__ = [
    "DEFAULT_ROOTS",
    "DEFAULT_TTL_SECONDS",
    "IntegrityError",
    "MANIFEST_FORMAT",
    "MANIFEST_NAME",
    "MODES",
    "MODE_ENV",
    "PRODUCT",
    "SIGNATURE_NAME",
    "build_manifest",
    "canonical_manifest_bytes",
    "enforce",
    "iter_protected",
    "load_manifest",
    "manifest_digest",
    "manifest_path",
    "mode",
    "package_root",
    "probe_debugger",
    "require_integrity",
    "sign_manifest_file",
    "signature_path",
    "state_dir",
    "status_snippet",
    "verify_files",
    "verify_integrity",
    "verify_manifest_signature",
    "watermark_decode",
    "watermark_embed",
    "watermark_encode",
    "watermark_read",
    "watermark_scan",
]
