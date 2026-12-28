# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BY LAOMENG 网络工作室（孟祥辉）
"""SDK 预留接口层：硬件/软件探测 → 模型匹配 → 上下文预算 → 预测器 编排。

定位
----
面向宿主与未来五大分支（LLM / 模型填喂 / 多模态 / 文字交互 / 终端桌面）的
**稳定编排入口**。宿主在初始化阶段调用一次 SetupEngine 即可获得：

    1. 本机硬件画像（显存/内存/算力）；
    2. 软件/运行环境画像（Python/torch/CUDA/驱动/ComfyUI 版本）；
    3. 按画像与需求匹配的可运行模型列表（显存可行性 + 太极适配评分）；
    4. 上下文预算自动建议（auto）与手动覆盖（manual）一键切换；
    5. 太极·域转移预测器单例（两仪 × 四象 × 八卦 × 三才）。

接口契约（v1）
--------------
所有方法返回 JSON 友好 dict 或 dataclass.to_dict()，不依赖宿主类型；
探测失败一律 fail-soft 回退 unknown/空列表，不抛宿主异常。

设计约束
--------
- 零第三方依赖；不触发模型下载、不 import torch；
- 目录默认读 registry.catalog（可注入替换），硬件默认 probe_hardware。
"""
from __future__ import annotations

import os
import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import TDSConfig
from .kv.context_mode import ContextModeController, ContextResolution
from .kv.context_budget import ContextBudget, suggest_context
from .kv.taiji_predictor import TaijiPrediction, get_taiji_predictor
from .registry.catalog import ModelSpec, load_catalog
from .registry.hardware import HardwareProfile, probe_hardware
from .registry.local_scan import merge_catalogs, scan_local_models
from .registry.matcher import MatchRequirement, ModelMatch, match_models
from .registry.software import SoftwareProfile, probe_software
from .security import license as _license


def default_models_dir() -> str:
    """推导 ComfyUI ``models`` 目录；不存在返回空串。"""
    here = os.path.dirname(os.path.abspath(__file__))       # .../custom_nodes/TDS/tds
    root = os.path.dirname(os.path.dirname(os.path.dirname(here)))   # .../ComfyUI
    cand = os.path.join(root, "models")
    return cand if os.path.isdir(cand) else ""


#: 授权核心不可用时的兜底版位（与 tds.security.license.EDITIONS["community"] 同值）
_COMMUNITY_CAPS: Dict[str, Any] = {
    "state": "community",
    "edition": "community",
    "label": "社区版",
    "max_params_b": 12,
    "max_ctx": 8192,
    "max_concurrency": 1,
    "features": [],
}


def edition_caps() -> Dict[str, Any]:
    """当前版位能力。

    授权模块异常（缺 cryptography、授权文件损坏）时回退社区版而不是抛错：
    SDK 是宿主初始化入口，不能因为授权读不出来就让工作流起不来。
    """
    try:
        status = _license.license_status()
        caps = _license.capabilities(status)
        out = {
            "state": status.get("state", "community"),
            "edition": caps["edition"],
            "label": caps["label"],
            "max_params_b": caps["max_params_b"],
            "max_ctx": caps["max_ctx"],
            "max_concurrency": caps["max_concurrency"],
            "features": list(caps["features"]),
        }
        if out["max_params_b"] is None:
            out["max_params_b"] = _COMMUNITY_CAPS["max_params_b"]
        return out
    except Exception:                                       # noqa: BLE001
        return dict(_COMMUNITY_CAPS)


def license_info() -> Dict[str, Any]:
    """当前授权概要（版位能力 + 授权状态 + 提示语）。

    与 ``edition_caps()`` 的区别：这里额外带上 state / message / 到期信息，
    宿主可直接拿去渲染"剩余 N 天"之类的提示；能力裁剪仍以 edition_caps 为准。
    """
    caps = edition_caps()
    try:
        status = _license.license_status()
    except Exception:                                        # noqa: BLE001
        status = {}
    caps["message"] = status.get("message", "")
    caps["expires_at"] = status.get("expires_at", "")
    caps["days_left"] = status.get("days_left")
    caps["licensee"] = status.get("licensee", "")
    caps["serial"] = status.get("serial", "")
    return caps


def _cap_ctx_budget(budget: ContextBudget, cap: Optional[int]) -> ContextBudget:
    """按版位上限裁剪上下文预算。

    裁剪必须落在 ``basis`` 里（``+license_cap``），否则用户看到"上限 8K"会误判为
    显存不足；这是真实的能力边界，不是估算误差。显存本来就更紧时不改动。
    """
    if not cap:
        return budget
    changed = False
    for name in ("safe_ctx_tokens", "max_ctx_tokens"):
        val = getattr(budget, name, None)
        if val and val > cap:
            setattr(budget, name, cap)
            changed = True
    if changed:
        basis = budget.basis or "hardware"
        if "license_cap" not in basis:
            budget.basis = basis + "+license_cap"
    return budget


def _cap_ctx_resolution(res: ContextResolution, cap: Optional[int]) -> ContextResolution:
    """按版位上限裁剪上下文决议，并在 reason 里写明是版位而非显存限制。"""
    if not cap or not res.ctx_tokens or res.ctx_tokens <= cap:
        return res
    note = "已按%s上限裁剪至 %d" % (
        edition_caps()["label"], cap)
    res.ctx_tokens = cap
    res.reason = (res.reason + "；" if res.reason else "") + note
    if res.source:
        res.source = res.source + "+license_cap"
    return res


def _count_status(matches: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """按三态可行性统计匹配结果条数。"""
    counts: Dict[str, int] = {}
    for item in matches:
        status = str(item.get("status") or item.get("verdict_level") or "unknown")
        counts[status] = counts.get(status, 0) + 1
    return counts


@dataclass
class SetupResult:
    """一次 setup 全链编排结果（JSON 友好）。"""

    hardware: Dict[str, Any] = field(default_factory=dict)
    software: Dict[str, Any] = field(default_factory=dict)
    matches: List[Dict[str, Any]] = field(default_factory=list)
    #: 全量评估结果（不受展示用 top_k 截断），供宿主对"人工选定模型"逐条判定
    evaluations: List[Dict[str, Any]] = field(default_factory=list)
    context: Optional[Dict[str, Any]] = None
    predictor: Dict[str, Any] = field(default_factory=dict)
    catalog: Dict[str, Any] = field(default_factory=dict)
    #: 当前版位能力（模型/上下文/并发/功能位），供宿主 UI 与闸门共用
    license: Dict[str, Any] = field(default_factory=dict)
    #: 版位闸门结果：被拦下的模型数/清单与原因（社区版 12B 上限等）
    license_gate: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SetupEngine:
    """SDK 预留编排引擎（线程安全）。"""

    def __init__(
        self,
        config: Optional[TDSConfig] = None,
        catalog: Optional[Dict[str, ModelSpec]] = None,
        host_python: Optional[str] = None,
        comfyui_version: Optional[str] = None,
        models_dir: Optional[str] = None,
        scan_local: bool = True,
    ):
        self.cfg = config or TDSConfig()
        self._models_dir = models_dir if models_dir is not None else default_models_dir()
        self._scan_local = bool(scan_local)
        base = catalog if catalog is not None else load_catalog()
        # 显式注入的目录不做本地扫描；走默认/内置目录时补齐本地权重体积
        self._local_count = 0
        if catalog is None and self._scan_local and self._models_dir:
            local = scan_local_models(self._models_dir)
            self._local_count = len(local)
            base = merge_catalogs(base, local)
        self._base_catalog_size = len(base) - self._local_count
        self._catalog = base
        self._host_python = host_python
        self._comfyui_version = comfyui_version
        self._hardware: Optional[HardwareProfile] = None
        self._software: Optional[SoftwareProfile] = None
        self._controller = ContextModeController(mode="auto")
        self._predictor = get_taiji_predictor()
        self._lock = threading.RLock()

    # ---- 1. 硬件 / 软件探测 ----

    def probe_all(self, refresh: bool = False) -> SetupResult:
        """探测硬件与软件画像，返回当前全链快照。"""
        with self._lock:
            if self._hardware is None or refresh:
                self._hardware = probe_hardware(refresh=refresh)
            if self._software is None or refresh:
                self._software = probe_software(
                    refresh=refresh,
                    host_python=self._host_python,
                    comfyui_version=self._comfyui_version,
                )
            return SetupResult(
                hardware=self._hardware.to_dict(),
                software=self._software.to_dict(),
            )

    def hardware_profile(self) -> HardwareProfile:
        """硬件画像（懒探测）。"""
        with self._lock:
            if self._hardware is None:
                self._hardware = probe_hardware()
            return self._hardware

    def software_profile(self) -> SoftwareProfile:
        """软件画像（懒探测）。"""
        with self._lock:
            if self._software is None:
                self._software = probe_software(
                    host_python=self._host_python,
                    comfyui_version=self._comfyui_version,
                )
            return self._software

    # ---- 2. 模型匹配 ----

    def scan_models(self, models_dir: Optional[str] = None) -> int:
        """重新扫描本地模型目录并并入目录，返回新增/更新条目数。"""
        target = models_dir if models_dir is not None else self._models_dir
        if not target:
            return 0
        with self._lock:
            local = scan_local_models(target)
            self._local_count = len(local)
            self._catalog = merge_catalogs(self._catalog, local)
            return len(local)

    def _context_candidate(self) -> Optional[ModelSpec]:
        """挑选用于上下文预算计算的条目：优先具备完整 KV 维度的条目。"""
        items = list(self._catalog.values())
        if not items:
            return None
        kv_ready = [
            s for s in items
            if getattr(s, "needs_kv", False)
            and int(getattr(s, "layers", 0) or 0) > 0
            and int(getattr(s, "kv_heads", 0) or 0) > 0
            and int(getattr(s, "head_dim", 0) or 0) > 0
        ]
        pool = kv_ready or items
        return sorted(pool, key=lambda s: getattr(s, "key", ""))[0]

    def catalog_specs(self) -> Dict[str, ModelSpec]:
        """返回当前已发现条目 ``{key: ModelSpec}``（浅拷贝，调用方可安全遍历）。

        宿主用途：把工作流里**人工选定的模型文件名**反查回目录条目，
        以便判断该选择是否已被可行性评估覆盖（见 lmsl-smart-offload 桥接层）。
        返回的是同一批 spec 对象引用，请勿原地修改。
        """
        with self._lock:
            return dict(self._catalog)

    def match_models(
        self,
        req: Optional[MatchRequirement] = None,
    ) -> List[ModelMatch]:
        """按硬件/需求匹配可运行模型，返回评分降序列表。"""
        hw = self.hardware_profile()
        return match_models(hw, list(self._catalog.values()), req)

    # ---- 3. 上下文预算与模式 ----

    def license_info(self) -> Dict[str, Any]:
        """当前版位能力（模型规模/上下文/并发/功能位）。"""
        return edition_caps()

    def check_model(self, spec_key: str) -> Dict[str, Any]:
        """单模型版位闸门：规模是否超出当前版位上限。

        模型条目未标注 ``params_b`` 时不做判定（宁可放行也不臆测规模），
        这类条目在返回值里以 ``params_b=0`` 体现，宿主可自行提示"规模未知"。
        """
        caps = edition_caps()
        spec = self._catalog.get(spec_key)
        params_b = float(getattr(spec, "params_b", 0.0) or 0.0)
        limit = caps.get("max_params_b")
        base = {
            "key": spec_key,
            "params_b": params_b,
            "limit": limit,
            "label": caps.get("label", ""),
            "edition": caps.get("edition", "community"),
        }
        if params_b <= 0:
            base.update({"ok": True, "known": False,
                         "message": "模型规模未知，未做版位判定"})
            return base
        ok = limit is None or params_b <= float(limit)
        base.update({
            "ok": ok,
            "known": True,
            "message": "" if ok else "模型规模 %gB 超出%s上限 %sB" % (
                params_b, caps.get("label", "当前版位"), limit),
        })
        return base

    def _mark_license(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """对全量评估结果逐条补 ``license_ok``（不删条目，宿主自行决定如何展示）。"""
        for item in items:
            gate = self.check_model(str(item.get("key", "")))
            item["license_ok"] = bool(gate["ok"])
            if not gate["ok"]:
                item["license_note"] = gate["message"]
        return items

    def _gate_matches(
        self, items: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """按版位闸门切分匹配结果，并给每条结果补 ``license_ok`` 标记。

        推荐清单里被拦下的模型不是"跑不动"，而是"当前版位不允许"，
        因此保留 reason 说明，前端/宿主才能给出升级引导而非误报显存不足。
        """
        allowed: List[Dict[str, Any]] = []
        blocked: List[Dict[str, Any]] = []
        for item in items:
            gate = self.check_model(str(item.get("key", "")))
            item["license_ok"] = bool(gate["ok"])
            if not gate["ok"]:
                note = gate["message"]
                item["reason"] = (item.get("reason", "") + "；" if item.get("reason") else "") + note
                item["license_note"] = note
                blocked.append(item)
            else:
                allowed.append(item)
        return allowed, blocked

    def suggest_context(self, spec_key: str) -> ContextBudget:
        """按当前硬件显存为指定模型建议上下文（再按版位上限裁剪）。"""
        if spec_key not in self._catalog:
            raise KeyError("未命中模型条目「{}」".format(spec_key))
        hw = self.hardware_profile()
        budget_mb = hw.free_vram_mb if hw.free_vram_mb > 0 else hw.total_vram_mb
        budget = suggest_context(
            self._catalog[spec_key],
            vram_budget_mb=float(budget_mb),
            reserve_mb=float(self.cfg.reserve_mb),
            chunk_tokens=int(self.cfg.chunk_tokens),
        )
        return _cap_ctx_budget(budget, edition_caps()["max_ctx"])

    def set_context_mode(self, mode: str, manual_ctx_tokens: Optional[int] = None) -> str:
        """自动 / 手动一键转换。返回实际生效模式。"""
        return self._controller.switch(mode, manual_ctx_tokens)

    def get_context_setting(self, spec_key: Optional[str] = None) -> ContextResolution:
        """当前模式下产出上下文设置建议。

        manual 模式不依赖模型条目，直接返回手动指定值；
        auto 模式需模型条目（spec_key）与硬件显存方可计算。
        """
        if self._controller.mode == "manual":
            return _cap_ctx_resolution(self._controller.resolve(None), edition_caps()["max_ctx"])
        if spec_key is None or spec_key not in self._catalog:
            return ContextResolution(
                mode="auto",
                ctx_tokens=None,
                source="",
                reason="缺少模型条目，auto 模式未就绪",
            )
        hw = self.hardware_profile()
        budget_mb = hw.free_vram_mb if hw.free_vram_mb > 0 else hw.total_vram_mb
        return _cap_ctx_resolution(
            self._controller.resolve(
                self._catalog[spec_key],
                vram_budget_mb=float(budget_mb),
                reserve_mb=float(self.cfg.reserve_mb),
            ),
            edition_caps()["max_ctx"],
        )

    # ---- 4. 太极预测器 ----

    def predict_domain(
        self,
        last_domain: Optional[str] = None,
        pressure_ratio: float = 0.0,
    ) -> TaijiPrediction:
        """太极·域转移预测（两仪×四象×八卦×三才）。"""
        return self._predictor.predict(last_domain, pressure_ratio)

    def observe_domain(self, domain: str) -> None:
        """记录一次域访问到太极预测器。"""
        self._predictor.observe(domain)

    # ---- 汇总 ----

    def setup(self, refresh: bool = False) -> SetupResult:
        """一键全链编排：探测 → 匹配 → 上下文 → 预测器快照。"""
        result = self.probe_all(refresh=refresh)
        hw = self.hardware_profile()
        budget_mb = hw.free_vram_mb if hw.free_vram_mb > 0 else hw.total_vram_mb
        result.matches = [m.to_dict() for m in self.match_models()]
        # 统计口径：对全量可行集统计，不受展示用 top_k 截断影响；
        # 评估集额外保留 oom 条目，宿主才能对"人工选定但放不下"的模型给出告警
        all_matches = self.match_models(
            MatchRequirement(top_k=0, include_infeasible=True)
        )
        result.evaluations = [m.to_dict() for m in all_matches]
        feasible = [m for m in all_matches if m.status != "oom"]
        result.license = edition_caps()
        # 版位闸门：推荐清单剔除超出版位上限的模型，全量评估仅打标记（不删条目）
        allowed, blocked = self._gate_matches(result.matches)
        result.matches = allowed
        result.evaluations = self._mark_license(result.evaluations)
        result.license_gate = {
            "label": result.license.get("label", ""),
            "edition": result.license.get("edition", "community"),
            "max_params_b": result.license.get("max_params_b"),
            "blocked": len(blocked),
            "blocked_keys": [b.get("key", "") for b in blocked][:20],
            "message": (blocked[0].get("license_note", "") if blocked else ""),
        }
        result.catalog = {
            "total": len(self._catalog),
            "builtin_or_injected": max(0, len(self._catalog) - self._local_count),
            "local": self._local_count,
            "models_dir": self._models_dir,
            "evaluated": len(all_matches),
            "status_counts": _count_status([m.to_dict() for m in all_matches]),
            "feasible": len(feasible),
        }

        spec = self._context_candidate()
        if spec is not None:
            res = self._controller.resolve(
                spec,
                vram_budget_mb=float(budget_mb),
                reserve_mb=float(self.cfg.reserve_mb),
            )
            payload = res.to_dict()
            payload["basis_spec"] = getattr(spec, "key", "")
            payload["basis_domain"] = getattr(spec, "domain", "")
            result.context = payload
        result.predictor = {
            "engine": "taiji",
            "window": self._predictor.cfg.window,
            "observed": len(self._predictor._history),
        }
        return result


# --------------------------------------------------------------------------- #
# 进程级单例：宿主只需一处初始化，避免重复扫描磁盘与重复探测 GPU
# --------------------------------------------------------------------------- #
_ENGINE_LOCK = threading.Lock()
_ENGINE: Optional[SetupEngine] = None


def get_setup_engine(**kwargs: Any) -> SetupEngine:
    """返回进程级 SetupEngine 单例（首次调用时按 kwargs 构建）。"""
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                _ENGINE = SetupEngine(**kwargs)
    return _ENGINE


def reset_setup_engine() -> None:
    """丢弃单例（测试或宿主环境变更后重新探测时使用）。"""
    global _ENGINE
    with _ENGINE_LOCK:
        _ENGINE = None

