"""本地模型目录扫描：把磁盘上已有的权重转成可参与匹配的目录条目。

定位
----
``catalog`` 内置条目是**远端骨架**（未校验、无体积），必须联网 ``probe_entry``
才能得到 footprint；而宿主初始化阶段往往不希望触网。本模块补上另一半：
直接扫描 ComfyUI ``models/`` 下的本地权重文件，用**真实文件体积**构造
``ModelSpec``，使 ``matcher`` 的显存可行性判定在离线状态下就有意义。

口径
----
* 权重体积 = 文件字节数（最可靠，不依赖参数规模反推）；
* ``repo`` 字段对本地条目填 ``local:<相对目录>``，语义为"本机已存在，无需下载"；
* ``verified=True`` 表示"体积已由本地文件确认"，与远端校验和无关；
* 不读取文件内容、不计哈希、不触网，仅 ``stat``。

设计约束
--------
- 零第三方依赖；
- 默认只处理权重扩展名，跳过目录、隐藏文件与超深路径；
- 单次扫描有文件数上限，避免超大模型仓库拖慢宿主启动。
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .arch import parse_arch_config, params_b_from_size
from .catalog import DOMAINS, ModelSpec

#: 视为权重文件的扩展名（小写）
WEIGHT_EXTS: Tuple[str, ...] = (
    ".safetensors",
    ".sft",
    ".ckpt",
    ".pt",
    ".pth",
    ".bin",
    ".gguf",
    ".onnx",
)

#: 目录名 → 领域映射；未命中归 other。键统一小写比较。
_DIR_DOMAIN = {
    "checkpoints": "diffusion",
    "diffusion_models": "diffusion",
    "unet": "diffusion",
    "diffusers": "diffusion",
    "text_encoders": "text_encoder",
    "clip": "text_encoder",
    "clip_vision": "text_encoder",
    "transformers": "text_encoder",
    "vae": "vae",
    "vae_approx": "vae",
    "gguf": "llm",
}

#: 这些目录体量大且与显存加载无关，默认跳过（LoRA/嵌入按需单独扫）
_SKIP_ALWAYS = ("embeddings", "hypernetworks", "configs", "hub", "_dl_stage")

DEFAULT_MAX_FILES = 2000
DEFAULT_MAX_DEPTH = 3

#: 已知 LLM 架构的 KV 维度（公开模型配置：layers / kv_heads / head_dim）。
#: 仅对 ``llm`` 域生效——文本编码器只做前向，不产生自回归 KV Cache，故不填。
#: 键为文件名中的小写特征串，按顺序匹配首个命中项。
_KV_ARCH: Tuple[Tuple[str, int, int, int], ...] = (
    ("qwen2.5-7b", 28, 4, 128),
    ("qwen2.5-3b", 36, 2, 128),
    ("qwen2.5-14b", 48, 8, 128),
    ("qwen2.5-1.5b", 28, 2, 128),
    ("qwen3-4b", 36, 8, 128),
    ("qwen3-8b", 36, 8, 128),
    ("llama-3-8b", 32, 8, 128),
    ("llama-3.1-8b", 32, 8, 128),
    ("llama-3-70b", 80, 8, 128),
)


#: 分片权重命名：``model-00001-of-00005.safetensors``（HF / ComfyUI 通用）
#: 兼容两种真实写法：HF ``model-00001-of-00005.safetensors`` 与
#: LLaMA 官方 ``consolidated.00-of-02.pth``（点号分隔）。
_SHARD_RE = re.compile(
    r"^(?P<prefix>.+?)[.-](?P<idx>\d{1,6})-of-(?P<total>\d{1,6})"
    r"\.(?:safetensors|sft|bin|pt|pth)$",
    re.IGNORECASE,
)

#: safetensors 张量 dtype → 每元素位数（用于反推当前量化位宽）
_DTYPE_BITS = {
    "F64": 64,
    "F32": 32,
    "I32": 32,
    "F16": 16,
    "BF16": 16,
    "I16": 16,
    "F8_E4M3": 8,
    "F8_E5M2": 8,
    "F8_E4M3FN": 8,
    "F8_E5M2FNUZ": 8,
    "I8": 8,
    "U8": 8,
    "BOOL": 1,
}

#: 单次读取的 safetensors 头上限（防超大 header 拖慢扫描）
_HEADER_LIMIT = 64 * 1024 * 1024


def shard_group(name: str) -> Optional[Tuple[str, int, int]]:
    """识别分片文件名，返回 ``(前缀, 序号, 总数)``；非分片返回 None。"""
    got = _SHARD_RE.match(name)
    if not got:
        return None
    return got.group("prefix"), int(got.group("idx")), int(got.group("total"))


def safetensors_bits(path: str) -> int:
    """按 safetensors header 统计主体 dtype 的位宽（按元素数加权众数）。

    只读文件头不读权重：header 记录每个张量的 dtype 与 shape，足以判断这份
    权重是 bf16 还是 fp8/4bit 打包。任何异常返回 0（调用方据此跳过量化建议），
    绝不按文件名里的 "q4"/"fp8" 猜位宽。
    """
    try:
        with open(path, "rb") as fh:
            raw = fh.read(8)
            if len(raw) != 8:
                return 0
            header_len = int.from_bytes(raw, "little")
            if header_len <= 1 or header_len > _HEADER_LIMIT:
                return 0
            header = json.loads(fh.read(header_len).decode("utf-8", "replace"))
    except (OSError, ValueError):
        return 0
    if not isinstance(header, dict):
        return 0
    weights: Dict[int, int] = {}
    for key, meta in header.items():
        if key == "__metadata__" or not isinstance(meta, dict):
            continue
        bits = _DTYPE_BITS.get(str(meta.get("dtype", "")).upper())
        if not bits:
            continue
        shape = meta.get("shape") or []
        count = 1
        for dim in shape:
            try:
                count *= int(dim)
            except (TypeError, ValueError):
                count = 0
                break
        weights[bits] = weights.get(bits, 0) + max(count, 1)
    if not weights:
        return 0
    return max(weights.items(), key=lambda kv: kv[1])[0]


def local_arch_of(dir_path: str) -> Dict[str, int]:
    """读同目录 ``config.json`` 解析架构维度；无文件或解析失败返回空字典。

    与远端 ``fetch_arch`` 同一套 ``parse_arch_config`` 口径，区别只是读本地，
    因此离线环境也能拿到 layers / kv_heads / head_dim / ctx_tokens / vocab_size。
    """
    path = os.path.join(dir_path, "config.json")
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        return {}
    dims = parse_arch_config(payload)
    return {k: v for k, v in dims.items() if v}


def infer_kv_arch(name: str, domain: str) -> Optional[Tuple[int, int, int]]:
    """按文件名推断 LLM 的 (layers, kv_heads, head_dim)；未知返回 None。"""
    if domain != "llm":
        return None
    low = name.lower()
    for token, layers, kv_heads, head_dim in _KV_ARCH:
        if token in low:
            return layers, kv_heads, head_dim
    return None


def _domain_of(rel_dir: str, name: str) -> str:
    """按最近一级目录名推断领域。"""
    parts = [p for p in rel_dir.replace("\\", "/").split("/") if p and p != "."]
    for part in reversed(parts):
        domain = _DIR_DOMAIN.get(part.lower())
        if domain is not None:
            return domain
    if name.lower().endswith(".gguf"):
        return "llm"
    return "other"


def _iter_weight_files(
    root: str,
    max_depth: int,
    skip_dirs: Sequence[str],
) -> Iterable[Tuple[str, str, int]]:
    """遍历权重文件，产出 (相对路径, 文件名, 字节数)。"""
    skip = {s.lower() for s in skip_dirs}
    stack: List[Tuple[str, int]] = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            if name.startswith("."):
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    if depth + 1 > max_depth or name.lower() in skip:
                        continue
                    stack.append((entry.path, depth + 1))
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
                if not name.lower().endswith(WEIGHT_EXTS):
                    continue
                size = entry.stat(follow_symlinks=False).st_size
            except OSError:
                continue
            if size <= 0:
                continue
            rel = os.path.relpath(entry.path, root).replace("\\", "/")
            yield rel, name, int(size)


def scan_local_models(
    models_dir: str,
    max_files: int = DEFAULT_MAX_FILES,
    max_depth: int = DEFAULT_MAX_DEPTH,
    skip_dirs: Sequence[str] = _SKIP_ALWAYS,
) -> Dict[str, ModelSpec]:
    """扫描本地模型目录，返回 ``{key: ModelSpec}``。

    Parameters
    ----------
    models_dir:
        ComfyUI ``models`` 目录绝对路径；不存在或不可读时返回空字典（fail-soft）。
    max_files:
        最多收录的条目数，防止超大仓库拖慢启动。
    max_depth:
        相对 ``models_dir`` 的最大递归深度。
    skip_dirs:
        跳过的目录名（默认跳过 embeddings 等不参与加载体积估算的目录）。

    Notes
    -----
    **分片归并**：``model-00001-of-00005.safetensors`` 这类切片属于同一个模型，
    逐文件成条目会把 12B 权重拆成 5 份分别判定"装得下"，是典型的假阳性。
    这里按"目录 + 分片前缀"归并为一条，体积求和；非分片的单文件仍按文件成条
    （与原语义一致）。

    **架构与位宽**：同目录有 ``config.json`` 时按其真实字段补齐 layers /
    kv_heads / head_dim / ctx_tokens / vocab_size；safetensors 头能读出主体
    dtype 时补 ``quant_bits`` 并按体积反推 ``params_b``——这两项正是
    ``degrade_hint`` 生成降量化建议的前提，缺了会"看起来能算其实给不出建议"。
    """
    if not models_dir or not os.path.isdir(models_dir):
        return {}

    # 1) 收集文件，按 "目录 + 分片前缀" 分组（非分片各成一组）
    groups: Dict[str, List[Tuple[str, str, int]]] = {}
    for rel, name, size in _iter_weight_files(models_dir, max_depth, skip_dirs):
        shard = shard_group(name)
        rel_dir = os.path.dirname(rel).replace("\\", "/")
        if shard:
            group_key = (rel_dir + "/" if rel_dir else "") + shard[0]
        else:
            group_key = rel
        groups.setdefault(group_key, []).append((rel, name, size))

    # 根目录名兜底：扫描 ``models/text_encoders`` 这类目录时，文件常放在
    # ``gemma-3-4b-it/model`` 这种不含领域关键词的子目录里，只看最近一级目录名
    # 会判成 other，导致拿不到 config.json 维度、也不算量位宽——E28 的滑窗 KV
    # 与词表补差就永远用不上。
    root_domain = _domain_of(os.path.basename(os.path.normpath(models_dir)), "")

    specs: Dict[str, ModelSpec] = {}
    for group_key, members in groups.items():
        if len(specs) >= max_files:
            break
        members.sort(key=lambda item: item[0])
        rel, name, _ = members[0]
        rel_dir = os.path.dirname(rel) or "."
        domain = _domain_of(rel_dir, name)
        if domain == "other" and root_domain != "other":
            domain = root_domain
        total = sum(size for _, _, size in members)
        files = tuple(item[1] for item in members)
        arch = infer_kv_arch(name, domain)
        dims: Dict[str, int] = {}
        quant_bits = 0
        if domain in ("llm", "text_encoder"):
            dims = local_arch_of(os.path.join(models_dir, rel_dir))
            if not dims and arch:
                dims = {"layers": arch[0], "kv_heads": arch[1], "head_dim": arch[2]}
            elif arch and not dims.get("layers"):
                dims.update({"layers": arch[0], "kv_heads": arch[1], "head_dim": arch[2]})
            if name.lower().endswith((".safetensors", ".sft")):
                quant_bits = safetensors_bits(os.path.join(models_dir, rel))
        params_b = 0.0
        if quant_bits and total > 0:
            params_b = round(params_b_from_size(total, quant_bits), 3)
        note = "本地已存在权重：{}".format(rel)
        if len(members) > 1:
            note = "本地已存在权重：{}（{} 个分片合计）".format(rel_dir, len(members))
        try:
            specs["local:" + group_key] = ModelSpec(
                key="local:" + group_key,
                repo="local:" + rel_dir,
                files=files,
                domain=domain if domain in DOMAINS else "other",
                sizes={item[1]: item[2] for item in members},
                tags=("local", domain),
                note=note,
                verified=True,
                params_b=params_b,
                quant_bits=quant_bits,
                layers=int(dims.get("layers", 0) or 0),
                kv_heads=int(dims.get("kv_heads", 0) or 0),
                head_dim=int(dims.get("head_dim", 0) or 0),
                heads=int(dims.get("heads", 0) or 0),
                ctx_tokens=int(dims.get("ctx_tokens", 0) or 0),
                vocab_size=int(dims.get("vocab_size", 0) or 0),
                hidden_size=int(dims.get("hidden_size", 0) or 0),
                sliding_window=int(dims.get("sliding_window", 0) or 0),
                sliding_window_pattern=int(dims.get("sliding_window_pattern", 0) or 0),
                word_table_copies=int(dims.get("word_table_copies", 0) or 0),
            )
        except Exception:  # fail-soft：单条异常不影响整体扫描
            continue
    return specs


def merge_catalogs(
    base: Optional[Dict[str, ModelSpec]],
    extra: Optional[Dict[str, ModelSpec]],
) -> Dict[str, ModelSpec]:
    """合并目录：``extra`` 优先覆盖同名 key，返回新字典。"""
    merged: Dict[str, ModelSpec] = dict(base or {})
    for key, spec in (extra or {}).items():
        merged[key] = spec
    return merged
