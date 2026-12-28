"""TDS 安全模块：发布包签名校验 + 商业授权（License）+ 核心代码完整性防护。

两套密钥体系，互不复用
----------------------
1. **发布签名**（``verify``）：证明 wheel/发布包由 BY LAOMENG 网络工作室签发且未被篡改。
2. **商业授权**（``license``）：证明某台机器获得了某个版位（社区版/专业版/工作室版/OEM）。

典型用法
--------
    # 发布包校验
    from tds.security import verify_wheel
    assert verify_wheel("tds_core-0.3.0-py3-none-any.whl", "xxx.whl.sig")["ok"]

    # 授权状态与闸门
    from tds.security import license_status, capabilities, check_limits, require_feature
    status = license_status()
    caps = capabilities(status)
    verdict = check_limits(params_b=32, ctx=32768, concurrency=1, status=status)

CLI
---
    python -m tds.security.verify <wheel> <sig> [--pubkey <pem>]
    python -m tds.security.license status
    python -m tds.security.license fingerprint
"""
from .license import (  # noqa: F401
    ALL_FEATURES,
    EDITIONS,
    LICENSE_FORMAT,
    LICENSE_PUBLIC_KEY_FINGERPRINT,
    TRIAL_DAYS,
    License,
    LicenseError,
    canonical_bytes,
    capabilities,
    check_limits,
    describe,
    find_license_file,
    has_feature,
    license_status,
    integrity_gate,
    load_license,
    machine_fingerprint,
    machine_fingerprint_parts,
    parse_license,
    require_feature,
    resolve_limits,
    state_dir,
    trial_state,
    verify_license,
    verify_license_signature,
)
from .verify import (
    DEFAULT_PUBLIC_KEY_PEM,
    PUBLIC_KEY_FINGERPRINT,
    load_public_key,
    parse_sig_file,
    sha256_bytes,
    sha256_file,
    verify_wheel,
)
from .verify import verify_signature as verify_release_signature
# 兼容旧名：历史测试与外部脚本按 verify_signature 引用
verify_signature = verify_release_signature

from .integrity import (  # noqa: E402,F401
    DEFAULT_ROOTS,
    IntegrityError,
    MANIFEST_FORMAT,
    build_manifest,
    canonical_manifest_bytes,
    enforce,
    load_manifest,
    manifest_digest,
    manifest_path,
    mode as integrity_mode,
    probe_debugger,
    require_integrity,
    sign_manifest_file,
    status_snippet,
    verify_files,
    verify_integrity,
    verify_manifest_signature,
    watermark_decode,
    watermark_embed,
    watermark_encode,
    watermark_read,
    watermark_scan,
)

__all__ = [
    # 发布签名
    "DEFAULT_PUBLIC_KEY_PEM",
    "PUBLIC_KEY_FINGERPRINT",
    "load_public_key",
    "parse_sig_file",
    "sha256_bytes",
    "sha256_file",
    "verify_release_signature",
    "verify_signature",
    "verify_wheel",
    # 商业授权
    "ALL_FEATURES",
    "EDITIONS",
    "LICENSE_FORMAT",
    "LICENSE_PUBLIC_KEY_FINGERPRINT",
    "TRIAL_DAYS",
    "License",
    "LicenseError",
    "canonical_bytes",
    "capabilities",
    "check_limits",
    "describe",
    "integrity_gate",
    "find_license_file",
    "has_feature",
    "license_status",
    "load_license",
    "machine_fingerprint",
    "machine_fingerprint_parts",
    "parse_license",
    "require_feature",
    "resolve_limits",
    "state_dir",
    "trial_state",
    "verify_license",
    "verify_license_signature",
    # 核心代码防破解 / 防逆向（完整性 + 调试探测 + 水印）
    "DEFAULT_ROOTS",
    "IntegrityError",
    "MANIFEST_FORMAT",
    "build_manifest",
    "canonical_manifest_bytes",
    "enforce",
    "integrity_mode",
    "load_manifest",
    "manifest_digest",
    "manifest_path",
    "probe_debugger",
    "require_integrity",
    "sign_manifest_file",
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
