# -*- coding: utf-8 -*-
"""TDS 版本单一真源解析。

独立成模块的原因：``tds/__init__.py`` 与 ``tds/api.py`` 都需要版本号，而
``api.py`` 被 ``__init__.py`` 导入，若两者互相引用会形成循环导入。历史上
``api.py`` 结尾手写 ``__version__ = "0.1.0"`` 长期漂移（pyproject 已是 0.3.0），
导致 ``repr(TDSRuntime())`` 打印出的版本与实际打包版本不一致。抽到本模块后，
两处都从这里取，物理上只剩一个赋值点。

本模块不导入任何 tds 内部模块，可被安全地最早导入。
"""
from __future__ import annotations

# 兜底常量：仅当元数据与 pyproject.toml 都读不到时使用（如冻结包内被裁剪）。
# 权威来源始终是 pyproject.toml，本常量不需要跟着每个版本手改。
FALLBACK_VERSION = "0.3.0"


def resolve_version() -> str:
    """解析 SDK 版本，单一真源 = 同级 pyproject.toml。

    优先级：已安装包元数据（pip 安装后最准）→ pyproject.toml → 兜底常量。
    历史问题：pyproject 写 0.3.0 而 ``__version__`` 停在 0.1.0，两者各自手写、
    长期漂移；改为运行时解析后，冻结包与源码树不会再出现版本口径分歧。
    """
    try:
        from importlib.metadata import version as _dist_version
        return str(_dist_version("tds-core"))
    except Exception:                                  # noqa: BLE001
        pass

    try:
        import re
        from pathlib import Path
        _py = Path(__file__).resolve().parent.parent / "pyproject.toml"
        _text = _py.read_text(encoding="utf-8")
        # 仅取 [project] 段内的 version，避免误命中 [tool.*] 下的相似键
        _m = re.search(r"^\[project\][^\[]*?^version\s*=\s*[\"']([^\"']+)[\"']",
                       _text, re.M | re.S)
        if _m:
            return _m.group(1)
    except Exception:                                  # noqa: BLE001
        pass

    return FALLBACK_VERSION


__all__ = ["FALLBACK_VERSION", "resolve_version"]
