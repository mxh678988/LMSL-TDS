"""架构元数据解析：从远端 ``config.json`` 提取 KV 估算所需的维度。

为什么单独成模块
----------------
以前目录条目要手工填 ``layers`` / ``kv_heads`` / ``head_dim`` / ``ctx_tokens``，
一旦漏填，``estimate_kv_mb`` 直接返回 0，``shrink_ctx`` 建议就永远不出现——
"看起来能算，其实算不出来"比报错更危险。这里把"读远端真配置"做成一条独立
通道，让条目只声明 repo + 文件，维度自动补齐。

原则
----
* 只认远端 ``config.json`` 里**真实存在的键**，缺键即返回 0，不做任何按模型名
  推测的"常识补全"（同名不同版本层数不同的坑太多）；
* 顶层的 ``text_config`` / ``llm_config`` / ``language_config`` 优先于外层字段，
  以适配多模态仓库把语言模型配置下嵌的写法；
* ``num_key_value_heads`` 缺省时按 MHA 处理（kv_heads = num_attention_heads），
  这是 transformers 的官方语义，不是猜测；
* 参数量不做参数表硬编码，只用"体积 ÷ 位宽"反推名义值，并标注来源。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

from .remote import DownloadError, file_url, http_get_json

#: 各维度在 config.json 里的候选键（按优先级排列，取第一个为正整数的键）
_KEYS_LAYERS: tuple = (
    "num_hidden_layers",
    "num_layers",
    "n_layer",
    "n_layers",
    "num_transformer_layers",
)
_KEYS_HEADS: tuple = ("num_attention_heads", "n_head", "n_heads", "num_heads")
_KEYS_KV_HEADS: tuple = (
    "num_key_value_heads",
    "num_kv_heads",
    "n_kv_heads",
    "kv_heads",
)
_KEYS_HIDDEN: tuple = ("hidden_size", "n_embd", "d_model", "dim")
_KEYS_HEAD_DIM: tuple = ("head_dim", "attention_head_size", "kv_channels")
_KEYS_VOCAB: tuple = (
    "vocab_size",
    "padded_vocab_size",
    "n_vocab",
)
_KEYS_CTX: tuple = (
    "max_position_embeddings",
    "n_positions",
    "seq_length",
    "max_seq_len",
    "max_sequence_length",
)
#: 滑窗注意力（gemma-2/3、mistral 等）：窗口内层只保留窗口大小的 KV，
#: 每 ``sliding_window_pattern`` 层保留一层全局注意力。
_KEYS_SLIDING: tuple = ("sliding_window", "sliding_window_size", "attention_window")
_KEYS_SLIDING_PATTERN: tuple = ("sliding_window_pattern", "swa_pattern", "layer_pattern")
#: 滑窗开关：transformers 的 ``use_sliding_window``。Qwen2/2.5 系 config 里
#: ``sliding_window`` 字段存在但 ``use_sliding_window=false``（占位，不生效），
#: 无条件采用会把 DeepSeek-R1-Distill-Qwen-7B 的 KV 按 4096 截断、
#: 对 131072 上限的实际 full attention 低估 30 倍以上。缺该字段时保持旧行为
#: （mistral / gemma-2 等老配置根本没有这个开关，滑窗是默认生效的）。
_KEYS_USE_SLIDING: tuple = ("use_sliding_window", "use_sliding")
#: 词表矩阵是否与 lm_head 共享（transformers 语义：True=共享，即只有一份矩阵）
_KEYS_TIE: tuple = ("tie_word_embeddings",)
_KEYS_MODEL_TYPE: tuple = ("model_type", "architecture", "architectures")
#: 多模态仓库把语言模型配置下嵌到这些键，取用时优先于外层
_NESTED_KEYS: tuple = ("text_config", "llm_config", "language_config", "text_config_dict")

#: 各架构 ``tie_word_embeddings`` 的库内默认值（config.json 省略该键时使用）。
#: 依据 transformers 各 ``*Config`` 的默认：gemma 系默认共享，llama/qwen 系默认不共享。
#: 只列已确认的架构；未列出的按 E28 老口径（1 份）处理，不臆造第二份。
_TIE_DEFAULT_TRUE: frozenset = frozenset(
    {
        "gemma",
        "gemma2",
        "gemma3",
        "gemma3_text",
        "recurrent_gemma",
        "paligemma",
        "t5",
        "mt5",
    }
)
_TIE_DEFAULT_FALSE: frozenset = frozenset(
    {
        "llama",
        "mistral",
        "mixtral",
        "qwen2",
        "qwen2_5",
        "qwen2_5_vl",
        "qwen3",
        "qwen3_moe",
        "phi3",
        "phi",
        "internlm2",
        "deepseek_v2",
        "deepseek_v3",
        "baichuan",
        "glm4",
    }
)


def _as_pos_int(value: Any) -> int:
    """仅接受正整数字面量；bool / 字符串 / 浮点一律视为无效（防止 true→1）。"""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value if value > 0 else 0
    return 0


def _pick(payload: Dict[str, Any], keys: Iterable[str]) -> int:
    for key in keys:
        got = _as_pos_int(payload.get(key))
        if got:
            return got
    return 0


def _as_bool(value: Any):
    """三态布尔：True / False / None(未声明)。

    需要三态而不是 ``bool()``：``use_sliding_window`` 缺省（老配置）与显式 false
    的处理完全不同——前者沿用滑窗，后者必须关掉滑窗。``bool(None)`` 会把两者
    混成同一个值，正是这类"看起来对"的默认值造成口径 bug。
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    if isinstance(value, int):
        return bool(value)
    return None


def _layers_of(payload: Dict[str, Any]) -> int:
    return _pick(payload, _KEYS_LAYERS)


def _model_type_of(payload: Dict[str, Any]) -> str:
    """取 ``model_type``（兼容 ``architectures`` 列表）；取不到返回空串。"""
    for key in _KEYS_MODEL_TYPE:
        raw = payload.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip().lower()
        if isinstance(raw, (list, tuple)) and raw:
            first = raw[0]
            if isinstance(first, str) and first.strip():
                # "LlamaForCausalLM" → "llama"（仅用于默认值查表，做保守归一）
                name = first.strip().lower()
                for suffix in ("forcausallm", "formaskedlm", "formultimodalcausallm", "model"):
                    if name.endswith(suffix):
                        name = name[: -len(suffix)]
                        break
                return name
    return ""


def word_table_copies_of(sources: Iterable[Dict[str, Any]]) -> int:
    """词表矩阵份数：``1``=embed 与 lm_head 共享，``2``=各存一份。

    判定顺序：显式 ``tie_word_embeddings``（嵌套配置优先）→ 按 ``model_type``
    查库内默认 → 兜底 1 份（与 E28 口径一致，不凭空加第二份）。

    为什么要区分：量化部署时 embedding/lm_head 不进 bitsandbytes 的 Linear 量化，
    每份按 16bit 常驻。Llama/Qwen 系默认 untied，两份矩阵；gemma 系默认 tied，
    只算一份。E28 的补差只按一份写死，untied 模型会系统性漏掉一整个词表规模。
    """
    for src in sources:
        if not isinstance(src, dict):
            continue
        for key in _KEYS_TIE:
            raw = src.get(key)
            if isinstance(raw, bool):
                return 1 if raw else 2
    model_type = ""
    for src in sources:
        if isinstance(src, dict):
            model_type = _model_type_of(src)
            if model_type:
                break
    if model_type in _TIE_DEFAULT_FALSE:
        return 2
    if model_type in _TIE_DEFAULT_TRUE:
        return 1
    return 1


def parse_arch_config(payload: Any) -> Dict[str, int]:
    """把 HF ``config.json`` 归一化为架构维度字典（含 vocab_size）。

    返回 ``{layers, heads, kv_heads, head_dim, hidden_size, ctx_tokens,
    vocab_size, sliding_window, sliding_window_pattern, word_table_copies}``。

    ``word_table_copies`` 是词表矩阵份数（1=embed 与 lm_head 共享，2=各存一份），
   4bit 量化部署时词表不进 Linear 量化、每份按 16bit 常驻，份数直接决定补差规模。

    缺失项一律为 0（调用方据此判断"算不出来"，而不是拿 0 去算出一个假数）。
    """
    if not isinstance(payload, dict):
        return {
            "layers": 0,
            "heads": 0,
            "kv_heads": 0,
            "head_dim": 0,
            "hidden_size": 0,
            "ctx_tokens": 0,
            "vocab_size": 0,
            "sliding_window": 0,
            "sliding_window_pattern": 0,
            "word_table_copies": 1,
        }

    # 多模态仓库：语言塔配置藏在嵌套 dict 里，且嵌套层可能有自己的层数
    sources = []
    for nest in _NESTED_KEYS:
        inner = payload.get(nest)
        if isinstance(inner, dict) and _layers_of(inner):
            sources.append(inner)
    sources.append(payload)

    layers = 0
    heads = 0
    kv_heads = 0
    head_dim = 0
    hidden = 0
    ctx = 0
    vocab = 0
    sw = 0
    sw_pattern = 0
    use_sw = None
    for src in sources:
        layers = layers or _pick(src, _KEYS_LAYERS)
        heads = heads or _pick(src, _KEYS_HEADS)
        kv_heads = kv_heads or _pick(src, _KEYS_KV_HEADS)
        head_dim = head_dim or _pick(src, _KEYS_HEAD_DIM)
        hidden = hidden or _pick(src, _KEYS_HIDDEN)
        ctx = ctx or _pick(src, _KEYS_CTX)
        vocab = vocab or _pick(src, _KEYS_VOCAB)
        sw = sw or _pick(src, _KEYS_SLIDING)
        sw_pattern = sw_pattern or _pick(src, _KEYS_SLIDING_PATTERN)
        if use_sw is None:
            for key in _KEYS_USE_SLIDING:
                flag = _as_bool(src.get(key))
                if flag is not None:
                    use_sw = flag
                    break

    if not head_dim and heads and hidden:
        # 只有整除时才认定为 head_dim，否则说明这组字段不是同一套口径
        if hidden % heads == 0:
            head_dim = hidden // heads

    if not kv_heads and heads:
        kv_heads = heads  # 未声明 key/value 分组即标准 MHA
    if kv_heads > heads > 0:
        kv_heads = 0  # 数据自相矛盾，宁可算不出来也不给假数
    if sw_pattern < 2:
        sw_pattern = 0  # 1 或缺失都表示"没有周期性全局层"，不臆造分层
    if use_sw is False:
        # 显式关闭滑窗：config 里那个 sliding_window 只是占位值，不生效。
        # 若继续采用，KV 会按窗口截断，长上下文反而算得更少（低估 = 假安全）。
        sw = 0
        sw_pattern = 0

    return {
        "layers": layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "hidden_size": hidden,
        "ctx_tokens": ctx,
        "vocab_size": vocab,
        "sliding_window": sw,
        "sliding_window_pattern": sw_pattern,
        "word_table_copies": word_table_copies_of(sources),
    }


def params_b_from_size(size_bytes: int, quant_bits: int) -> float:
    """由权重体积与量化位宽反推名义参数量（单位 B）。

    用于"换更小模型"建议需要参数量、而条目未声明参数量时；与
    ``estimate.weights_mb_from_params`` 互逆，保证两侧口径一致。
    """
    if size_bytes <= 0 or quant_bits <= 0:
        return 0.0
    bits = float(size_bytes) * 8.0
    return bits / float(quant_bits) / 1e9


def fetch_arch(
    repo: str, endpoint: Optional[str] = None, revision: str = "main"
) -> Dict[str, int]:
    """拉取仓库 ``config.json`` 并解析；网络/格式异常统一抛 ``DownloadError``。"""
    url = file_url(repo, "config.json", revision=revision, endpoint=endpoint)
    return parse_arch_config(http_get_json(url))


__all__ = [
    "DownloadError",
    "fetch_arch",
    "params_b_from_size",
    "parse_arch_config",
    "word_table_copies_of",
]
