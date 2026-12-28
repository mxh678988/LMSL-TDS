"""软件画像探测：Python / 深度学习运行时 / 驱动 / ComfyUI 版本。

设计约束
--------
1. 只依赖标准库；torch / CUDA 探测通过子进程隔离，**不在本解释器内
   import 任何深度学习框架**（registry 可在纯净解释器中运行）；
2. 全部通道失败时不抛错，回退为 unknown，由上层按保守策略处理；
3. 版本信息仅用于"软件要求匹配"（如 CUDA 可用性、驱动下限），
   不构成任何宿主模块引用。

与 hardware.probe_hardware() 互补：硬件画像回答"有什么设备"，
本模块回答"运行环境支持什么"。
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

_SMI_DRIVER_QUERY = "--query-gpu=driver_version"
_SMI_TIMEOUT_S = 8.0


@dataclass
class SoftwareProfile:
    """软件/运行环境画像。

    source 记录 torch 数据的探测来源（``subprocess`` / ``local`` / ``unknown``）。
    各版本字段为 unknown 表示未探测到（不臆测版本号）。
    """

    python_version: str = ""
    platform_name: str = ""
    torch_version: str = "unknown"
    torch_cuda: str = "unknown"      # torch 编译/运行使用的 CUDA 版本
    driver_version: str = "unknown"  # NVIDIA 驱动版本
    comfyui_version: str = "unknown"
    source: str = "unknown"

    # ---- 便捷视图 ----

    @property
    def has_torch(self) -> bool:
        return self.torch_version not in ("", "unknown")

    @property
    def has_cuda(self) -> bool:
        return bool(self.torch_cuda) and self.torch_cuda not in ("", "unknown", "None")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        parts = [
            "Python {}".format(self.python_version or "?"),
            "platform {}".format(self.platform_name or "?"),
        ]
        if self.has_torch:
            parts.append("torch {}".format(self.torch_version))
            if self.has_cuda:
                parts.append("cuda {}".format(self.torch_cuda))
        if self.driver_version != "unknown":
            parts.append("driver {}".format(self.driver_version))
        if self.comfyui_version != "unknown":
            parts.append("ComfyUI {}".format(self.comfyui_version))
        return " | ".join(parts)


# --------------------------------------------------------------------------
# 探测通道
# --------------------------------------------------------------------------


def _probe_torch_via_subprocess(host_python: str) -> tuple:
    """在宿主 Python 解释器中探测 torch 版本与 CUDA（隔离，不污染本解释器）。

    返回 (torch_version, torch_cuda)；任何失败返回 ("unknown", "unknown")。
    """
    if not host_python:
        return "unknown", "unknown"
    code = (
        "import torch; "
        "print(torch.__version__); "
        "print(getattr(torch.version, 'cuda', None) or '')"
    )
    try:
        proc = subprocess.run(
            [host_python, "-c", code],
            capture_output=True,
            text=True,
            timeout=_SMI_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown", "unknown"
    if proc.returncode != 0:
        return "unknown", "unknown"
    lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        return "unknown", "unknown"
    version = lines[0]
    cuda = lines[1] if len(lines) > 1 else ""
    return version, cuda


def _probe_torch_local() -> tuple:
    """在本解释器中探测 torch（宿主恰好与 SDK 同解释器时的快捷通道）。"""
    try:
        import torch  # type: ignore

        return torch.__version__, getattr(torch.version, "cuda", None) or ""
    except Exception:
        return "unknown", "unknown"


def _probe_driver_version() -> str:
    """通过 nvidia-smi 读取驱动版本；失败返回 unknown。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "unknown"
    try:
        proc = subprocess.run(
            [exe, _SMI_DRIVER_QUERY, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=_SMI_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if proc.returncode != 0 or not proc.stdout.strip():
        return "unknown"
    return proc.stdout.strip().splitlines()[0].strip()


# --------------------------------------------------------------------------
# 对外入口
# --------------------------------------------------------------------------

_CACHE: Optional[SoftwareProfile] = None


def probe_software(
    refresh: bool = False,
    host_python: Optional[str] = None,
    comfyui_version: Optional[str] = None,
) -> SoftwareProfile:
    """探测并返回软件画像。

    Parameters
    ----------
    refresh:
        True 时绕过进程内缓存重新探测。
    host_python:
        宿主解释器路径（可选）。提供时优先在宿主解释器内探测 torch；
        缺省时尝试本解释器内探测。
    comfyui_version:
        宿主 ComfyUI 版本号（可选）；缺省读环境变量 TDS_COMFYUI_VERSION。
    """
    global _CACHE
    if _CACHE is not None and not refresh:
        return _CACHE

    python_version = platform.python_version()
    platform_name = "{} {}".format(platform.system(), platform.release())

    torch_version, torch_cuda = "unknown", "unknown"
    source = "unknown"
    if host_python:
        torch_version, torch_cuda = _probe_torch_via_subprocess(host_python)
        source = "subprocess"
    if torch_version in ("", "unknown"):
        torch_version, torch_cuda = _probe_torch_local()
        source = "local"
    if torch_version in ("", "unknown"):
        source = "unknown"

    profile = SoftwareProfile(
        python_version=python_version,
        platform_name=platform_name,
        torch_version=torch_version or "unknown",
        torch_cuda=torch_cuda or "unknown",
        driver_version=_probe_driver_version(),
        comfyui_version=(
            comfyui_version
            or os.environ.get("TDS_COMFYUI_VERSION", "")
            or "unknown"
        ),
        source=source,
    )
    _CACHE = profile
    return profile
