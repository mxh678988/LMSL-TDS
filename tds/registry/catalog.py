"""模型目录：声明式元数据，可外部注入。

设计原则
--------
1. **不内嵌任何权重文件，也不硬编码校验和**：条目只描述"去哪儿取、取哪几个
   文件"，真实体积与哈希一律由远端 API 动态解析（见 ``probe_entry``）；
2. 内置条目仅为**骨架**（``verified=False``），未经 ``probe_entry`` 校验前不得
   视为可用；校验通过后回填体积并置 ``verified=True``；
3. 支持通过环境变量 ``TDS_REGISTRY_CATALOG`` 指向的 JSON 追加/覆盖条目，
   便于按项目随包分发自有目录，而不污染引擎内置默认值。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, replace
from fnmatch import fnmatchcase
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import arch as _arch
from . import sizes as sizes_mod
from .errors import CatalogError
from .remote import DownloadError, list_remote_files, resolve_endpoint

DOMAINS: Tuple[str, ...] = ("text_encoder", "diffusion", "vae", "llm", "other")
_ENV_CATALOG = "TDS_REGISTRY_CATALOG"


@dataclass
class ModelSpec:
    """一个可获取的模型条目。

    显存估算相关字段（params_b / quant_bits / layers / ...）**允许留空**：
    留空时由文件体积直接推导权重占用，不做参数规模反推，避免臆测。
    """

    key: str
    repo: str
    files: Tuple[str, ...]
    domain: str = "other"
    params_b: float = 0.0
    quant_bits: int = 0
    ctx_tokens: int = 0
    layers: int = 0
    kv_heads: int = 0
    head_dim: int = 0
    #: 注意力头数（估算 prefill 期注意力临时量用；KV 估算只用 kv_heads）
    heads: int = 0
    #: 滑窗注意力窗口（0=无滑窗）；与 pattern 共同决定 KV 与临时量增长口径
    sliding_window: int = 0
    #: 每隔多少层保留一层全局注意力（<2 视为无周期性全局层）
    sliding_window_pattern: int = 0
    #: 词表大小：用于估算 lm_head logits 工作区（O(ctx × vocab)）
    vocab_size: int = 0
    #: 隐藏层维度：量化部署时 embedding/lm_head 常保留 16bit，需按参数量补差
    hidden_size: int = 0
    #: 词表矩阵份数：0=未声明（按 1 份）、1=embed 与 lm_head 共享、2=各存一份。
    #: untied 架构（llama/qwen/mistral 系）必须为 2，否则 4bit 会少算一个词表规模。
    word_table_copies: int = 0
    sizes: Dict[str, int] = field(default_factory=dict)
    checksums: Dict[str, str] = field(default_factory=dict)
    tags: Tuple[str, ...] = ()
    note: str = ""
    verified: bool = False
    #: 架构维度来源：空 / "config"（远端 config.json）/ "size"（体积反推参数量）
    arch_source: str = ""

    def __post_init__(self) -> None:
        if not self.key or not str(self.key).strip():
            raise CatalogError("ModelSpec.key 不能为空")
        if not self.repo or not str(self.repo).strip():
            raise CatalogError("ModelSpec[{}].repo 不能为空".format(self.key))
        if not self.files:
            raise CatalogError("ModelSpec[{}].files 不能为空".format(self.key))
        if self.domain not in DOMAINS:
            raise CatalogError(
                "ModelSpec[{}].domain 非法：{}（可选 {}）".format(
                    self.key, self.domain, "/".join(DOMAINS)
                )
            )
        self.files = tuple(self.files)
        self.tags = tuple(self.tags)

    # ---- 体积 ----

    @property
    def total_size_bytes(self) -> int:
        """已知体积之和；存在未解析文件时只返回已知部分。"""
        return sum(int(self.sizes.get(f, 0) or 0) for f in self.files)

    @property
    def size_complete(self) -> bool:
        """是否所有文件体积均已解析。"""
        return bool(self.files) and all(
            int(self.sizes.get(f, 0) or 0) > 0 for f in self.files
        )

    @property
    def needs_kv(self) -> bool:
        """是否需要 KV Cache 估算（文本编码器 / 语言模型按上下文占用显存）。"""
        return self.domain in ("text_encoder", "llm")

    # ---- 序列化 ----

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["files"] = list(self.files)
        data["tags"] = list(self.tags)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelSpec":
        if not isinstance(data, dict):
            raise CatalogError("目录条目必须是 JSON 对象")
        payload = dict(data)
        for key in ("files", "tags"):
            if key in payload and payload[key] is not None:
                payload[key] = tuple(payload[key])
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(payload) - allowed
        if unknown:
            raise CatalogError("条目含未知字段：{}".format(", ".join(sorted(unknown))))
        return cls(**payload)

    def with_sizes(
        self,
        sizes: Dict[str, int],
        checksums: Optional[Dict[str, str]] = None,
        verified: bool = True,
        files: Optional[Sequence[str]] = None,
    ) -> "ModelSpec":
        """回填远端体积与摘要，返回新实例（保留原实例不变）。

        ``files`` 用于通配符展开后把具体分片名固化到条目上，后续下载直接可用。
        """
        merged = dict(self.sizes)
        merged.update({k: int(v or 0) for k, v in sizes.items()})
        sums = dict(self.checksums)
        if checksums:
            sums.update({k: str(v) for k, v in checksums.items() if v})
        return replace(
            self,
            files=tuple(files) if files else self.files,
            sizes=merged,
            checksums=sums,
            verified=verified,
        )

    def with_arch(self, arch: Dict[str, int]) -> "ModelSpec":
        """用远端架构维度补缺（**不覆盖**条目已显式声明的值）。

        显式声明优先：运维手工校准过的层数不该被一次 probe 抹掉。
        """
        patch: Dict[str, Any] = {}
        for field_name in _ARCH_FIELDS:
            current = int(getattr(self, field_name, 0) or 0)
            incoming = int(arch.get(field_name, 0) or 0)
            if current <= 0 and incoming > 0:
                patch[field_name] = incoming
        if not patch:
            return self
        return replace(self, **patch)


# --------------------------------------------------------------------------
# 内置目录（外置数据文件）
# --------------------------------------------------------------------------
# 目录数据存放在 data/builtin_catalog.json：仓库名与文件名为**公开分发源标识**，
# 属数据字段，不构成任何宿主模块引用；与引擎代码解耦后可整体替换
# （直接编辑该文件，或用环境变量 TDS_REGISTRY_CATALOG 指向外部 JSON 覆盖同名 key）。
# 内置条目一律未校验（verified=False），可用性以 probe_entry() 的远端清单为准。

_BUILTIN_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "builtin_catalog.json"
)


def _builtin() -> Dict[str, ModelSpec]:
    if not os.path.isfile(_BUILTIN_PATH):
        raise CatalogError("内置目录数据缺失：{}".format(_BUILTIN_PATH))
    return {spec.key: spec for spec in _load_external(_BUILTIN_PATH)}


_CATALOG: Optional[Dict[str, ModelSpec]] = None


def _load_external(path: str) -> List[ModelSpec]:
    """从 JSON 文件读取条目列表（内置目录与外部注入共用此通道）。"""
    if not os.path.isfile(path):
        raise CatalogError("目录文件不存在：{}".format(path))
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise CatalogError("目录文件解析失败：{} ({})".format(path, exc)) from exc
    items = raw.get("models") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise CatalogError("目录格式应为 {\"models\": [...]} 或直接为数组")
    return [ModelSpec.from_dict(item) for item in items]


def _overlay_sizes(
    catalog: Dict[str, ModelSpec], cache: Optional[Dict[str, Any]] = None
) -> Dict[str, ModelSpec]:
    """把已核对的体积叠加到目录条目上（E60）。

    只补缺口：条目自己声明的体积永远优先——手工校准过的数字不该被一次批量
    核对抹掉；缓存仓库与条目仓库不一致时 ``sizes.file_sizes`` 直接返回空，
    旧体积立即作废。缓存读失败已在 ``sizes.load`` 内降级为空缓存，这里不再
    兜底，避免把"账本坏了"伪装成"账本没记体积"。
    """
    if sizes_mod.disabled():
        return catalog
    payload = sizes_mod.load() if cache is None else cache
    if not (payload.get("entries") or {}):
        return catalog
    out: Dict[str, ModelSpec] = {}
    for key, spec in catalog.items():
        patched, _filled = sizes_mod.apply_spec(spec, payload)
        out[key] = patched
    return out


def load_catalog(
    path: Optional[str] = None, force: bool = False, with_sizes: bool = True
) -> Dict[str, ModelSpec]:
    """返回目录副本；首次调用时按 内置 → 外部覆盖 → 体积缓存叠加 的顺序合并。"""
    global _CATALOG
    if _CATALOG is not None and not force and path is None:
        return dict(_CATALOG)

    catalog = _builtin()
    external = path or os.environ.get(_ENV_CATALOG)
    if external:
        for spec in _load_external(external):
            catalog[spec.key] = spec
    if with_sizes:
        catalog = _overlay_sizes(catalog)
    if path is None:
        _CATALOG = catalog
    return dict(catalog)


def backfill_sizes(
    keys: Optional[Sequence[str]] = None,
    endpoint: Optional[str] = None,
    persist: bool = True,
    dry_run: bool = False,
    probe: Optional[Any] = None,
    cache_path: Optional[str] = None,
    with_arch: bool = False,
) -> Dict[str, Any]:
    """把缺失的条目体积按**远端清单**补齐并写入体积缓存（E60）。

    为什么必须走远端：账本的体积是用来**核对本地文件**的独立证据。若从本地
    文件 ``stat`` 反填账本，"体积一致"就变成同一句话的两份副本——越是错的
    归属越容易通过校验。所以这里唯一的取证路径是 ``probe_entry``（远端文件
    清单），不提供任何"照本地抄"的开关。

    行为约定：
      * 只处理 ``size_complete`` 为假的条目（或显式 ``keys``）；已完整的条目不碰；
      * 单条失败只记 ``failed``，不影响其余条目，也不删已有缓存数据；
      * ``dry_run=True`` 只比对、不写盘；``persist=False`` 只写内存缓存对象；
      * 声明里含通配符（``model-*.safetensors``）时，probe 会展开成具体分片名，
        这些名字及其体积一并入缓存，后续同名认领即可命中。
    """
    import time as _time

    cache = sizes_mod.load(cache_path)
    catalog = load_catalog()
    wanted: List[str] = []
    unknown: List[str] = []
    if keys:
        for key in keys:
            key = str(key or "").strip()
            if not key:
                continue
            if key in catalog:
                wanted.append(key)
            else:
                unknown.append(key)
    else:
        wanted = [k for k, s in sorted(catalog.items()) if not s.size_complete]

    already: List[str] = []
    filled: Dict[str, List[str]] = {}
    failed: List[Dict[str, str]] = []
    filled_bytes = 0
    probe_fn = probe or probe_entry
    stamp = _time.strftime("%Y-%m-%d %H:%M:%S")

    for key in wanted:
        spec = catalog[key]
        if keys is None and spec.size_complete:
            already.append(key)
            continue
        try:
            probed = probe_fn(spec, endpoint, with_arch=with_arch) if probe is None else probe_fn(spec)
        except (CatalogError, DownloadError) as exc:
            failed.append({"key": key, "reason": str(exc)})
            continue
        except Exception as exc:  # noqa: BLE001 — 单条异常不拖垮整批
            failed.append({"key": key, "reason": "{}: {}".format(type(exc).__name__, exc)})
            continue
        sizes = getattr(probed, "sizes", {}) or {}
        sums = getattr(probed, "checksums", {}) or {}
        if dry_run:
            names = sorted(n for n, v in sizes.items() if int(v or 0) > 0)
            if names:
                filled[key] = names
                filled_bytes += sum(int(sizes[n]) for n in names)
            continue
        written = sizes_mod.record(
            cache, key, str(getattr(spec, "repo", "") or ""), sizes,
            checksums=sums, source="remote", at=stamp,
        )
        if written:
            filled[key] = sorted(n for n, v in sizes.items() if int(v or 0) > 0)
            filled_bytes += sum(int(v or 0) for v in sizes.values())

    report: Dict[str, Any] = {
        "path": sizes_mod.default_path() if cache_path is None else cache_path,
        "disabled": sizes_mod.disabled(),
        "dry_run": bool(dry_run),
        "candidates": len(wanted),
        "already": already,
        "unknown": unknown,
        "filled": filled,
        "filled_files": sum(len(v) for v in filled.values()),
        "filled_bytes": filled_bytes,
        "failed": failed,
        "persisted": False,
        "save_error": "",
    }
    if not dry_run and persist and filled:
        try:
            report["path"] = sizes_mod.save(cache, cache_path)
            report["persisted"] = True
        except OSError as exc:
            report["save_error"] = str(exc)
    return report


def get(key: str) -> ModelSpec:
    catalog = load_catalog()
    if key not in catalog:
        raise CatalogError(
            "未命中条目「{}」；可用：{}".format(key, ", ".join(sorted(catalog)))
        )
    return catalog[key]


def list_entries(domain: Optional[str] = None) -> List[ModelSpec]:
    items = sorted(load_catalog().values(), key=lambda s: (s.domain, s.key))
    if domain:
        items = [s for s in items if s.domain == domain]
    return items


def register(spec: ModelSpec, override: bool = False) -> ModelSpec:
    """运行时注册条目；已存在同名条目时需显式 override=True。"""
    global _CATALOG
    catalog = load_catalog()
    if spec.key in catalog and not override:
        raise CatalogError("条目「{}」已存在，如需替换请传 override=True".format(spec.key))
    catalog[spec.key] = spec
    _CATALOG = catalog
    return spec


_REMOTE_CACHE: Dict[str, Dict[str, int]] = {}
#: 架构配置缓存：同一 (端点, 仓库) 只拉一次 config.json
_ARCH_CACHE: Dict[str, Dict[str, int]] = {}
#: 需要架构维度的域：只对自回归 LLM 生效。
#: text_encoder（T5/CLIP）没有增量式 KV Cache，若用 ``2×layers×kv_heads×head_dim×ctx``
#: 去算它，会把激活当成缓存虚增占用；因此不回填其层数，维持"KV=0"的既有口径。
#: vae / diffusion 同理不拉 config，省一次请求。
_ARCH_DOMAINS: Tuple[str, ...] = ("llm",)


def clear_remote_cache() -> None:
    """清空进程内远端清单与架构配置缓存（诊断 / 强制刷新时使用）。"""
    _REMOTE_CACHE.clear()
    _ARCH_CACHE.clear()


def expand_files(
    files: Sequence[str], remote_files: Dict[str, Any]
) -> List[str]:
    """把条目声明中的通配符按远端清单展开为具体文件名（纯函数）。

    支持 ``model-*.safetensors`` 这类写法，用于分片权重：一处声明即可覆盖
    ``model-00001-of-00004.safetensors`` 等全部稿，避免手工维护分片清单。
    不含通配符的名字必须命中远端清单，否则视为声明错误（交由调用方报错）。
    """
    out: List[str] = []
    for name in files:
        if any(ch in name for ch in "*?["):
            matched = sorted(n for n in remote_files if fnmatchcase(n, name))
            if not matched:
                raise CatalogError("通配声明「{}」未匹配到任何远端文件".format(name))
            out.extend(matched)
        else:
            out.append(name)
    # 去重且保持顺序，防止 glob 与显式名重复计入体积
    seen = set()
    uniq = []
    for name in out:
        if name not in seen:
            seen.add(name)
            uniq.append(name)
    return uniq


def _arch_for(repo: str, endpoint: Optional[str]) -> Dict[str, int]:
    """取仓库架构维度（带缓存）；失败返回空 dict，由调用方决定是否降级。"""
    cache_key = "{}|{}".format(resolve_endpoint(endpoint), repo)
    if cache_key in _ARCH_CACHE:
        return dict(_ARCH_CACHE[cache_key])
    try:
        arch = _arch.fetch_arch(repo, endpoint=endpoint)
    except DownloadError:
        arch = {}
    _ARCH_CACHE[cache_key] = dict(arch)
    return dict(arch)


#: 参与"架构维度是否被补齐"判断的字段（顺序固定，用于比较前后快照）
_ARCH_FIELDS: tuple = (
    "layers",
    "kv_heads",
    "head_dim",
    "heads",
    "hidden_size",
    "ctx_tokens",
    "vocab_size",
    "sliding_window",
    "sliding_window_pattern",
    "word_table_copies",
)


def _arch_sig(spec: ModelSpec) -> tuple:
    """架构维度快照：字段集中一处维护，新增维度不必再改比较点。"""
    return tuple(int(getattr(spec, name, 0) or 0) for name in _ARCH_FIELDS)


def probe_entry(
    spec: ModelSpec, endpoint: Optional[str] = None, with_arch: bool = True
) -> ModelSpec:
    """按远端实际清单回填体积；文件缺失即抛 CatalogError。

    * 仅解析条目声明的文件，不触发任何权重下载；
    * 同一 (端点, 仓库) 在一次进程内只查询一次远端，避免批量排名时重复请求；
    * ``with_arch=True`` 时额外拉一次 ``config.json`` 补齐 layers / kv_heads /
      head_dim / ctx_tokens（拉不到就留空，不报错、不臆测）；参数量缺省时由
      "体积 ÷ 位宽"反推名义值，使 ``lower_quant`` / ``pick_smaller`` 建议可用。
    """
    cache_key = "{}|{}".format(resolve_endpoint(endpoint), spec.repo)
    remote_files = _REMOTE_CACHE.get(cache_key)
    if remote_files is None:
        remote_files = list_remote_files(spec.repo, endpoint)
        _REMOTE_CACHE[cache_key] = remote_files

    declared = expand_files(spec.files, remote_files)
    missing = [f for f in declared if f not in remote_files]
    if missing:
        raise CatalogError(
            "仓库 {} 缺少声明的文件：{}".format(spec.repo, ", ".join(missing))
        )
    sizes = {f: int(remote_files[f].get("size", 0) or 0) for f in declared}
    sums = {
        f: remote_files[f]["sha256"]
        for f in declared
        if remote_files[f].get("sha256")
    }
    out = spec.with_sizes(sizes, checksums=sums, verified=True, files=declared)

    sources: List[str] = []
    if with_arch and out.domain in _ARCH_DOMAINS:
        arch = _arch_for(spec.repo, endpoint)
        if arch:
            before = _arch_sig(out)
            out = out.with_arch(arch)
            if _arch_sig(out) != before:
                sources.append("config")

    if out.params_b <= 0 and out.quant_bits > 0 and out.size_complete:
        params_b = _arch.params_b_from_size(out.total_size_bytes, out.quant_bits)
        if params_b > 0:
            out = replace(out, params_b=round(params_b, 3))
            sources.append("size")

    if sources:
        out = replace(out, arch_source="+".join(sources))
    return out
