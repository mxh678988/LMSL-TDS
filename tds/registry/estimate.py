"""显存占用估算与可行性判定。

估算口径
--------
* **权重**：优先由文件体积直接推导（``bytes / 1024^2``）——这是最可靠的口径，
  不依赖参数规模反推；仅当体积未知时才用 ``params_b × quant_bits`` 兜底；
* **KV Cache**：``2 × layers × kv_heads × head_dim × ctx × dtype_bytes``；
* **工作区**：按经验系数折算（注意力中间张量、编解码缓冲等），默认 15%。

注意：工作区与 KV 的经验系数属于**待实测校准**的保守估计，Phase0 出图实测后
应以实测峰值回填；本模块不声称其为精确值。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

MB = 1024.0 * 1024.0

#: 工作区经验系数（占权重比）—— E27/E28 实测后的**短上下文兜底**，不再是主项
DEFAULT_ACTIVATION_RATIO = 0.15

#: 滑窗之外注意力临时量的系数（MB / (每 token × 每维)）—— E28 实测标定。
#:
#: E28 在 4B(bf16)/12B(nf4) 上各扫 4~5 个上下文（一次加载、逐档 reset 峰值），
#: 扣掉权重/KV(滑窗口径)/logits 后残余项在窗口边界 1024 以上随上下文**线性**增长，
#: 斜率除以模型维度 heads×head_dim：4B(dim 2048) 四点 5.97e-5~6.15e-5，
#: 12B(dim 4096) 8.11e-5。取实测上包络 8.1e-5：对 4B 偏保守约 +35%（4096 档预测
#: 495 MB / 实测 369 MB），对 12B 贴合（2048 档预测 340 MB / 实测 340 MB）；
#: 12B@4096 真实 OOM 时预估 11.1 GB（占 95%），落在 tight 档而非 ok 档，方向正确。
#:
#: E31 用 file_size 口径的权重（4B bf16 = 8202 MB，而非标称 4.0B 反算的 7629 MB）
#: 重新对账：账本比实测 allocated 高 134~214 MB（1.2%~1.8%），比实测 reserved 只在
#: 5632 tok 之上低 42~102 MB——那点缺口正是 FRAGMENT_* 预留要补的量。也就是说
#: E29 曾记的"4K 外注意力低估 6%"是权重口径混用造成的假象，系数本身偏保守而非偏低。
#: 真正的隐患在无 file_size 的条目：params_b 若取标称值会整体偏低约 7%。
WS_ATTN_DIM_TOKEN_MB = 8.1e-5

#: lm_head 输出张量的元素字节数（bf16/fp16 均为 2）。
DEFAULT_LOGITS_BYTES = 2.0
#: KV 元素默认字节数（bf16）
DEFAULT_KV_DTYPE_BYTES = 2
#: 判定档位阈值：占用 ≤ 预算×OK_FACTOR 记为 ok，≤ 预算 记为 tight
OK_FACTOR = 0.85
#: 缩窗建议的 ctx 对齐粒度（token）
CTX_STEP = 128
#: 缩窗建议的最低可用 ctx，低于此值不建议再缩
MIN_CTX_TOKENS = 1024

#: 未显式指定上下文时的**默认评估点**。不拿模型声明的 ``max_position_embeddings``
#: 当评估点：gemma-3 声明 131072，按声明值算等于拿 128K 的 logits（16 GB）去判
#: 12GB 卡，任何模型都必判 oom，账本失去意义。默认按 4K 判（本地创作/推理的
#: 常见档位），声明上限另存于 ``Footprint.declared_ctx`` 供展示。
DEFAULT_EVAL_CTX = 4096

#: 估算系数的实测标定上限。E28 的注意力瞬时量只在 4096 以内有实测点位，
#: 超过该点位的估算属于外推，必须显式标注（``Footprint.extrapolated``），
#: 不能让调用方把外推值当实测精度使用。
CALIBRATED_MAX_CTX = 4096
#: 碎片与分配器缓存池的定量预留（E31 真机实测，见 docs/direction2_e31.md）。
#: gemma-3-4b-it bf16 在 12GB 卡上扫 4608/5120/5632/5888 tok，成功点的
#: ``reserved - allocated`` 为 135 / 100 / 303 / 256 MB（占峰值 0.87%~2.57%）。
#: 这部分既不在账本三项和里，也不在 torch 的 allocated 峰值里，但确实向驱动要走了显存：
#: 6144 tok 失败瞬间 reserved 12024 / allocated 9092，差的 2.9 GB 就是分配器
#: 在压满时留下的不可用块。取 2.5% 预算、下限 192 MB、上限 512 MB。
FRAGMENT_RATIO = 0.025
FRAGMENT_FLOOR_MB = 192.0
FRAGMENT_CEIL_MB = 512.0

#: 降量化候选档位（从高到低，优先保留质量）
CANDIDATE_QUANT_BITS = (8, 6, 5, 4)
#: "换更小模型"建议的实用下限（B）：低于此规模在本地已无实用价值，
#: 与其建议"改用 0.7B"，不如如实说明换模型救不了、直接走卸载。
MIN_SENSIBLE_PARAMS_B = 1.0

#: 参数量口径标记：``calibrated`` = 由体积/架构配置反推，对应真实权重；
#: ``nominal`` = README 等处的取整标称值；``none`` = 无参数量信息。
#:
#: **这里刻意不做"乘 1.075 补偏低"的全局修正。** E31 记下"无 file_size 的条目
#: 参数法偏低约 7%"确实存在（gemma-3-4b-it 标称 4.0B / 体积折合 4.30B），但那是
#: **单点误差**：gemma-3-12b 的标称 12B 与实测 nf4 权重 7438 MB 恰好吻合，
#: 对全部条目乘同一个系数会把已标定的实测点整体顶高 8%（12B 从 7438 变成 7716，
#: 直接把 E28 的标定精度作废）。用单点推广到全体，是拿新偏差换旧偏差。
#:
#: 正确的修法是**在数据层拿到架构维度后按 config 推导**（params/layers/hidden/
#: intermediate/vocab 逐项相加），而不是在消费层乘一个经验系数。该路径需要
#: 访问仓库 ``config.json``，离线环境下无法完成，因此当前只做**口径透明化**：
#: 标称值照样参与估算，但必须在画像里标名，让用户知道误差可能达 ±10%。
PARAMS_CALIBRATED_SOURCES = ("size", "config")


@dataclass
class Footprint:
    """一次加载的显存画像（单位 MB）。"""

    weights_mb: float = 0.0
    kv_mb: float = 0.0
    workspace_mb: float = 0.0
    total_mb: float = 0.0
    basis: str = ""          # 权重估算依据：file_size / params / unknown
    complete: bool = False   # 依据是否完整（体积全解析）
    ctx_tokens: int = 0      # 本次评估所用的上下文长度
    declared_ctx: int = 0    # 模型配置声明的最大上下文（catalog 口径）
    extrapolated: bool = False  # 评估点是否超出实测标定范围
    batch: int = 1           # 并发序列数（KV 按此倍数计入，见 estimate_kv_mb）
    #: 权重是否按"标称参数量"口径估值（basis == "params" 且未经标定）。
    #: 标称值可能偏离真实权重 ±10%（gemma-3-4b 标称 4.0B / 实测 4.30B），
    #: 调用方展示时必须注明口径，不能让用户把估数当实测。
    params_adjusted: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Verdict:
    """可行性判定结果。"""

    level: str               # ok / tight / oom / unknown
    fits: bool
    budget_mb: float
    required_mb: float
    headroom_mb: float
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def weights_mb_from_size(size_bytes: int) -> float:
    return float(size_bytes) / MB


def word_table_copies_default(copies: Any) -> int:
    """把条目/调用方给的份数归一为 1 或 2；缺省（0/None/非法）按 1 份。

    1 份对应 ``tie_word_embeddings=True``（gemma 系默认），2 份对应 untied
    （llama/qwen/mistral 系默认）。缺省取 1 是刻意保持 E28 口径不变，
    避免把已有账本整体抬高；untied 模型由 ``arch.word_table_copies_of`` 识别后显式置 2。
    """
    try:
        value = int(copies or 0)
    except (TypeError, ValueError):
        return 1
    return 2 if value >= 2 else 1


def _copies_of(spec: Any) -> int:
    return word_table_copies_default(getattr(spec, "word_table_copies", 0))


def params_b_basis(spec: Any) -> Tuple[float, str]:
    """取参与估算的参数量及其口径，返回 ``(params_b, basis)``。

    ``basis`` 三态：

    * ``"calibrated"`` —— 条目已声明 ``arch_source`` 为 ``size``/``config``，
      该 ``params_b`` 对应真实权重，**原样返回**；
    * ``"nominal"`` —— 只有标称值（README 取整数字），**原样返回但标记口径**：
      标称值可能偏低约 7%（gemma-3-4b 标称 4.0B / 实测 4.30B），但同一系数并
      不适用于全部条目（gemma-3-12b 标称值即等于实测），故不在消费层乘系数，
      只做口径透明化，把修正留到数据层按 config 推导；
    * ``"none"`` —— 没有任何参数量信息，返回 0，调用方须按 unknown 处理。

    这是**唯一**的参数量入口：``estimate_footprint``、``degrade_hint`` 等所有
    消费方都必须走这里。E31 的教训是"同一笔账在三处各算一遍"必然分叉——把
    系数补在一处、漏在另一处，就会出现"账本按放大后算，降量化建议按放大前算"
    的假节省。
    """
    raw = float(getattr(spec, "params_b", 0.0) or 0.0)
    if raw <= 0:
        return 0.0, "none"
    source = str(getattr(spec, "arch_source", "") or "").strip().lower()
    # catalog 会把多个来源拼成 "config+size"，因此按分隔符拆开逐段判断，
    # 不能整串精确匹配（否则组合来源会被误判成未标定）。
    parts = [p for p in source.replace(",", "+").split("+") if p]
    if parts and all(p in PARAMS_CALIBRATED_SOURCES for p in parts):
        return raw, "calibrated"
    return raw, "nominal"


def weights_mb_from_params(
    params_b: float,
    quant_bits: int,
    vocab_size: int = 0,
    hidden_size: int = 0,
    word_table_copies: int = 1,
) -> float:
    """按参数量与位宽估算权重占用（MB）。

    ``vocab_size`` / ``hidden_size`` 都给到时，额外补上**未量化的 embedding /
    lm_head**：bitsandbytes 的 nf4/fp4 与 transformers 的默认量化路径只量化
    Linear，词表矩阵仍留 16bit。E28 实测 gemma-3-12b nf4 权重驻留 7438 MB，
    纯 4bit 名义值只有 6093 MB，差的 1345 MB 正是 262208×3840 的 16bit 词表矩阵；
    不补这一块，4bit 会系统性低估一个词表规模。

    ``word_table_copies`` 为矩阵份数：gemma 系 embed/lm_head 共享（1 份），
    llama/qwen 系各自独立（2 份）。E29 已知偏差"4bit 低估 2.5%（Llama 不共享）"
    正来自这里——只按 1 份补差，untied 模型漏掉整整一个词表规模。
    """
    if params_b <= 0 or quant_bits <= 0:
        return 0.0
    body_bytes = params_b * 1e9 * (quant_bits / 8.0)
    tail_bytes = quant_tail_bytes(
        params_b, quant_bits, vocab_size, hidden_size, word_table_copies
    )
    return (body_bytes + tail_bytes) / MB


def quant_tail_bytes(
    params_b: float,
    quant_bits: int,
    vocab_size: int,
    hidden_size: int,
    word_table_copies: int = 1,
) -> float:
    """未量化 embedding / lm_head 相对"同样按 quant_bits 打包"的额外字节数。

    只在 ``0 < quant_bits < 16`` 且维度齐全时生效；词表矩阵总量按名义参数量封顶，
    避免异常 config（如多模态仓库把视觉词表塞进 vocab_size）把权重算爆。
    """
    if params_b <= 0 or quant_bits <= 0 or quant_bits >= 16:
        return 0.0
    if vocab_size <= 0 or hidden_size <= 0:
        return 0.0
    copies = word_table_copies_default(word_table_copies)
    tail_params = min(
        float(vocab_size) * float(hidden_size) * copies, float(params_b) * 1e9
    )
    return tail_params * (DEFAULT_LOGITS_BYTES - quant_bits / 8.0)


def quant_tail_ratio(
    params_b: float,
    quant_bits: int,
    vocab_size: int,
    hidden_size: int,
    word_table_copies: int = 1,
) -> float:
    """词表矩阵补差相对量化主体的比例（供"换更小模型"反解沿用同一口径）。"""
    if params_b <= 0 or quant_bits <= 0:
        return 0.0
    body = params_b * 1e9 * (quant_bits / 8.0)
    if body <= 0:
        return 0.0
    return (
        quant_tail_bytes(
            params_b, quant_bits, vocab_size, hidden_size, word_table_copies
        )
        / body
    )


def _norm_batch(batch: Any) -> int:
    """把并发序列数归一为正整数；非法或 <1 一律按 1（单序列）。

    刻意**不**把 batch 缺省当作 0 或"未知"：0 会让 KV 项凭空消失，比按 1 算更危险。
    """
    try:
        value = int(batch or 0)
    except (TypeError, ValueError):
        return 1
    return value if value >= 1 else 1


def estimate_kv_mb(
    layers: int,
    kv_heads: int,
    head_dim: int,
    ctx_tokens: int,
    dtype_bytes: int = DEFAULT_KV_DTYPE_BYTES,
    sliding_window: int = 0,
    sliding_window_pattern: int = 0,
    batch: int = 1,
) -> float:
    """KV Cache 显存；任一维度缺失即返回 0（不臆测）。

    滑窗模型（E28 实测确认）：每 ``pattern`` 层保留一层全局注意力，其余层只缓存
    最近 ``sliding_window`` 个 token。gemma-3-4b（34 层/窗口 1024/pattern 6 →
    5 全局 + 29 局部）实测 KV 在 2048/4096 上为 156/196 MB，与本式 156/196 完全
    吻合；按无滑窗的线性式会高估到 272/544 MB。

    ``batch`` 为**同时驻留的序列数**：每条序列各有一份 KV，故整项直接乘 ``batch``。
    这是 decode 期间的稳态占用，不是瞬时峰值——并发 4 跑 4B@4K 时 KV 从 196 MB
    涨到 784 MB，早期账本按单序列算会把这类配置判成"装得下"。
    """
    if min(layers, kv_heads, head_dim, ctx_tokens) <= 0:
        return 0.0
    per_layer = 2.0 * kv_heads * head_dim * dtype_bytes / MB
    if sliding_window > 0 and sliding_window_pattern > 1 and layers > 1:
        n_global = max(1, layers // sliding_window_pattern)
        n_local = layers - n_global
        local_tokens = min(ctx_tokens, sliding_window)
        per_seq = per_layer * (n_global * ctx_tokens + n_local * local_tokens)
    else:
        per_seq = per_layer * layers * ctx_tokens
    return per_seq * _norm_batch(batch)


def estimate_attn_transient_mb(
    ctx_tokens: int,
    heads: int,
    head_dim: int,
    sliding_window: int = 0,
) -> float:
    """prefill 期注意力临时量（logits 之外的那部分工作区）。

    E28 扫点结论：这一项只在**超出滑窗**的部分随上下文线性增长，斜率正比于模型
    维度（``heads × head_dim``），窗口以内近似为常数（4B@256~1024 仅 3~10 MB）。
    系数属于实测上包络，见 :data:`WS_ATTN_DIM_TOKEN_MB`；任一维度缺失返回 0。
    """
    if ctx_tokens <= 0 or heads <= 0 or head_dim <= 0:
        return 0.0
    over = ctx_tokens - max(0, int(sliding_window))
    if over <= 0:
        return 0.0
    return WS_ATTN_DIM_TOKEN_MB * heads * head_dim * over


def estimate_logits_mb(
    ctx_tokens: int, vocab_size: int, elem_bytes: float = DEFAULT_LOGITS_BYTES
) -> float:
    """prefill 阶段 lm_head 输出张量的显存（``ctx × vocab × elem_bytes``）。

    这一项只与词表和上下文有关，与参数量无关：gemma-3 词表 262208，4K 上下文
    就要 2.1 GB、32K 要 16 GB，实测（E27）4B 模型 4K prefill 激活 2425 MB 中
    约 89% 由它贡献。任一维度缺失即返回 0，不臆测。
    """
    if ctx_tokens <= 0 or vocab_size <= 0 or elem_bytes <= 0:
        return 0.0
    return float(ctx_tokens) * float(vocab_size) * float(elem_bytes) / MB


def resolve_eval_ctx(spec: Any, ctx_tokens: Optional[int] = None) -> int:
    """解析本次评估用的上下文长度。

    显式传入优先；否则取 ``min(声明上限, DEFAULT_EVAL_CTX)``——声明上限更小时
    不越界（4K 模型不会被按 8K 算），声明上限更大时也不按声明值判死
    （128K 模型不会被按 128K 的 logits 判 oom）。
    """
    if ctx_tokens is not None and int(ctx_tokens) > 0:
        return int(ctx_tokens)
    declared = int(getattr(spec, "ctx_tokens", 0) or 0)
    if declared > 0:
        return min(declared, DEFAULT_EVAL_CTX)
    return DEFAULT_EVAL_CTX


def estimate_footprint(
    spec: Any,
    ctx_tokens: Optional[int] = None,
    activation_ratio: Optional[float] = None,
    batch: int = 1,
) -> Footprint:
    """给出条目的显存画像。

    ``spec`` 需具备 files / sizes / params_b / quant_bits / layers / kv_heads /
    head_dim 字段（即 ModelSpec 契约），此处按鸭子类型使用，避免循环导入。

    ``batch`` 只放大 **KV**（每条序列一份，decode 稳态），不动权重与工作区：
    权重全局共享一份，而 logits 等瞬时量出现在单条 prefill 内。因此
    ``batch=4`` 表示"同时服务 4 条序列"，而不是"一次 prefill 4 条"。
    """
    size_bytes = int(getattr(spec, "total_size_bytes", 0) or 0)
    params_adjusted = False
    if size_bytes > 0:
        weights = weights_mb_from_size(size_bytes)
        basis = "file_size" if getattr(spec, "size_complete", False) else "file_size_partial"
    else:
        # 参数量口径统一走 params_b_basis：标称值原样使用但标记参数、已标定值不加标记
        params_b, params_src = params_b_basis(spec)
        params_adjusted = params_src == "nominal"
        weights = weights_mb_from_params(
            params_b,
            int(getattr(spec, "quant_bits", 0) or 0),
            int(getattr(spec, "vocab_size", 0) or 0),
            int(getattr(spec, "hidden_size", 0) or 0),
            _copies_of(spec),
        )
        basis = "params" if weights > 0 else "unknown"

    declared_ctx = int(getattr(spec, "ctx_tokens", 0) or 0)
    ctx = resolve_eval_ctx(spec, ctx_tokens)
    sw = int(getattr(spec, "sliding_window", 0) or 0)
    sw_pattern = int(getattr(spec, "sliding_window_pattern", 0) or 0)
    n_batch = _norm_batch(batch)
    kv = 0.0
    if getattr(spec, "needs_kv", False):
        kv = estimate_kv_mb(
            int(getattr(spec, "layers", 0) or 0),
            int(getattr(spec, "kv_heads", 0) or 0),
            int(getattr(spec, "head_dim", 0) or 0),
            ctx,
            sliding_window=sw,
            sliding_window_pattern=sw_pattern,
            batch=n_batch,
        )

    ratio = DEFAULT_ACTIVATION_RATIO if activation_ratio is None else max(
        0.0, float(activation_ratio)
    )
    # 工作区 = max(权重比例兜底, logits + 滑窗之外随上下文线性增长的注意力临时量)
    #
    # E27 只用了 logits 一项（比例兜底仍覆盖短上下文）；E28 扫点发现 logits 之外
    # 还有一项与"超出滑窗的 token 数 × 模型维度"成正比的临时量，在 4B/12B 上都被
    # 实测复现，长上下文下不可忽略（12B@4096 预测差 1 GB 量级）。两部分同时计入，
    # 比例兜底保留原值不动，避免短上下文反而变乐观。
    logits = estimate_logits_mb(ctx, int(getattr(spec, "vocab_size", 0) or 0))
    attn = estimate_attn_transient_mb(
        ctx,
        int(getattr(spec, "heads", 0) or 0),
        int(getattr(spec, "head_dim", 0) or 0),
        sliding_window=sw,
    )
    workspace = max(weights * ratio, logits + attn)
    total = weights + kv + workspace
    return Footprint(
        weights_mb=round(weights, 2),
        kv_mb=round(kv, 2),
        workspace_mb=round(workspace, 2),
        total_mb=round(total, 2),
        basis=basis,
        complete=(basis == "file_size"),
        ctx_tokens=ctx,
        declared_ctx=declared_ctx,
        extrapolated=ctx > CALIBRATED_MAX_CTX,
        batch=n_batch,
        params_adjusted=params_adjusted,
    )


#: ``basis`` 的可信度排序（数字越小越可信），合并多条目时取**最弱**的一条。
#: 一条 unknown 混在十条已标定里，整账仍然是"缺依据"——不能拿缺项的总和去判死。
_BASIS_RANK = {
    "file_size": 0,
    "file_size_partial": 1,
    "params": 2,
    "unknown": 3,
}


def combine_footprints(
    footprints: List[Footprint], concurrent: bool = False
) -> Footprint:
    """把多个条目"同时驻留"的画像合并成一套总账（单位 MB）。

    口径按 ComfyUI 真实加载行为定，逐项说明：

    * **权重求和**：每个模型的权重都常驻显存，前后执行不会互相释放；
      单条判 ok、合起来爆掉，正是"单模型账本"最大的盲区。
    * **KV 求和**：需要 KV 的条目（``text_encoder`` / ``llm``）各自持有序列缓存。
    * **工作区默认取最大单条**，而非求和：工作区是 prefill / 采样的瞬时临时量，
      ComfyUI 里文本编码器与扩散模型是**顺序**执行的，峰值不同时出现，求和会把
      顺序执行凭空多算几 GB 而被判死。``concurrent=True`` 表示宿主确实会并发
      推理（多路并行服务），此时才求和。
    * **依据取最弱**：任一条 ``basis`` 为 unknown 则整账 unknown；有一条体积不全
      则整账 ``complete=False``（结论偏乐观，调用方须提示）。
    * ``ctx_tokens`` / ``declared_ctx`` / ``batch`` 取各条最大值，仅供展示；
      真正的逐条上下文各自已在 ``estimate_footprint`` 里解析过。
    """
    if not footprints:
        raise ValueError("combine_footprints 至少需要一个条目画像")
    weights = sum(float(fp.weights_mb) for fp in footprints)
    kv = sum(float(fp.kv_mb) for fp in footprints)
    if concurrent:
        workspace = sum(float(fp.workspace_mb) for fp in footprints)
    else:
        workspace = max(float(fp.workspace_mb) for fp in footprints)
    basis = max(
        (str(fp.basis or "unknown") for fp in footprints),
        key=lambda b: _BASIS_RANK.get(b, _BASIS_RANK["unknown"]),
    )
    return Footprint(
        weights_mb=round(weights, 2),
        kv_mb=round(kv, 2),
        workspace_mb=round(workspace, 2),
        total_mb=round(weights + kv + workspace, 2),
        basis=basis,
        complete=all(bool(fp.complete) for fp in footprints),
        ctx_tokens=max((int(fp.ctx_tokens or 0) for fp in footprints), default=0),
        declared_ctx=max((int(fp.declared_ctx or 0) for fp in footprints), default=0),
        extrapolated=any(bool(fp.extrapolated) for fp in footprints),
        batch=max((_norm_batch(fp.batch) for fp in footprints), default=1),
        params_adjusted=any(bool(fp.params_adjusted) for fp in footprints),
    )


def max_ctx_within_budget(
    spec: Any,
    target_mb: float,
    ctx_now: int = 0,
    step: int = CTX_STEP,
    batch: int = 1,
) -> int:
    """反解"总占用不超过 ``target_mb``"的最大上下文长度。

    与 :func:`estimate_footprint` 同源：KV 走滑窗口径、工作区同时计 logits 与
    滑窗之外的注意力临时量，因此不会出现"建议缩到 N 之后仍然爆"的假承诺。
    占用随上下文单调不减，直接二分，不依赖任何线性假设。

    ``batch`` 必须与判档时一致：并发 N 条序列时 KV 是 N 份，按单序列反解出的
    上下文在真机上会直接爆掉。

    返回 0 有两种可能，调用方须区别对待：``target_mb`` 或 ``ctx_now`` 非法，
    或**权重本身体积已超目标**（此时缩窗救不回来，反解不出任何可用上下文）。
    注意 0 不是"评估 0 token 的占用"，别把它再喂回 :func:`estimate_footprint`。

    与 :func:`judge` 同口径：目标预算先扣碎片预留，否则"建议缩到 N"会给出
    一个真机上仍会 OOM 的 N。
    """
    start = int(ctx_now or getattr(spec, "ctx_tokens", 0) or 0)
    if start <= 0 or target_mb <= 0:
        return 0
    target_mb = usable_budget_mb(target_mb)
    n_batch = _norm_batch(batch)
    lo, hi = 0, start
    if estimate_footprint(spec, ctx_tokens=hi, batch=n_batch).total_mb <= target_mb:
        return hi
    for _ in range(24):
        mid = (lo + hi) // 2
        if estimate_footprint(spec, ctx_tokens=mid, batch=n_batch).total_mb <= target_mb:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1:
            break
    return int(lo // step * step)


def fragment_reserve_mb(budget_mb: float) -> float:
    """为碎片与分配器缓存池预留的量（MB）。

    预算越紧张，分配器的碎片占比越高（E31 实测 5888 tok 时 reserved 已顶到
    12226 MB，allocated 只 11970），因此按预算比例给，并设下限与上限：
    下限保证 8GB 卡也有 192 MB 兜底，上限避免 80GB 卡凭空吞掉几百 MB 判定余量。
    """
    try:
        budget = float(budget_mb or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if budget <= 0:
        return 0.0
    return min(FRAGMENT_CEIL_MB, max(FRAGMENT_FLOOR_MB, budget * FRAGMENT_RATIO))


def usable_budget_mb(budget_mb: float) -> float:
    """扣掉碎片预留后可给账本使用的预算（MB）。预算非法时返回 0。"""
    try:
        budget = float(budget_mb or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if budget <= 0:
        return 0.0
    return max(0.0, budget - fragment_reserve_mb(budget))


def judge(footprint: Footprint, budget_mb: float) -> Verdict:
    """按可用预算判定档位。预算 <= 0 或依据缺失时给 unknown，不硬判。

    判档用的是**扣除碎片预留后的可用预算**（:func:`usable_budget_mb`）：
    E31 实测表明账本三项和与"能真正分配出去的量"之间恒有一个百分级缺口，
    不扣就会把"理论刚好装下"判成可装，落到真机上正好卡在 OOM 边界。
    """
    if budget_mb <= 0:
        return Verdict("unknown", False, 0.0, footprint.total_mb, 0.0, "无可用显存预算")
    if footprint.basis == "unknown":
        return Verdict(
            "unknown",
            False,
            budget_mb,
            footprint.total_mb,
            0.0,
            "缺少体积与参数量信息，无法估算",
        )

    reserve = fragment_reserve_mb(budget_mb)
    usable = usable_budget_mb(budget_mb)
    headroom = usable - footprint.total_mb
    if footprint.total_mb <= usable * OK_FACTOR:
        level, fits = "ok", True
        reason = "预算充足，余量 {:.0f} MB（已预留碎片 {:.0f} MB）".format(headroom, reserve)
    elif footprint.total_mb <= usable:
        level, fits = "tight", True
        # E28 实测：gemma-3-12b nf4@4096 预占 11.1 GB / 12 GB 时，PyTorch 已分配
        # 11.29 GiB 且还有 539 MiB reserved-but-unallocated（碎片）后 OOM。
        # 该档属于"理论可装、实测可能爆"，文案必须点明，不能只说"可装"。
        reason = "理论可装但余量仅 {:.0f} MB（已扣碎片 {:.0f} MB），实测仍可能 OOM".format(
            headroom, reserve
        )
    else:
        level, fits = "oom", False
        reason = "超出可用预算 {:.0f} MB（已扣碎片 {:.0f} MB）".format(-headroom, reserve)
    if footprint.batch > 1:
        # 并发数直接决定 KV 份数，结论里必须写出来：同一模型 batch=1 判 ok、
        # batch=4 判 oom 是两个完全不同的答案，只给档位会让人误以为是估算变了。
        reason += "（含 {} 条并发序列的 KV）".format(footprint.batch)
    if footprint.extrapolated:
        # 超出实测标定范围（CALIBRATED_MAX_CTX 以内只有 4B/12B 的实测点位），
        # 长上下文项是外推值，必须让调用方看得见，不能当实测精度用。
        reason += "（上下文 {} 超出实测标定范围 {}，估算为外推值）".format(
            footprint.ctx_tokens, CALIBRATED_MAX_CTX
        )
    if not footprint.complete:
        reason += "（体积未完全解析，结论偏乐观）"
    return Verdict(
        level, fits, round(budget_mb, 2), footprint.total_mb, round(headroom, 2), reason
    )


# --------------------------------------------------------------------------- #
# 容量不足时的降级建议
# --------------------------------------------------------------------------- #
@dataclass
class Hint:
    """一条可执行的降级建议。

    ``action`` 取值固定为：``lower_quant`` / ``shrink_ctx`` / ``lower_batch`` /
    ``pick_smaller`` / ``offload`` / ``unknown``，宿主可据此做本地化文案与交互分支。
    """

    action: str
    detail: str
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"action": self.action, "detail": self.detail}
        out.update(self.data)
        return out


def kv_mb_per_token(
    layers: int,
    kv_heads: int,
    head_dim: int,
    dtype_bytes: int = DEFAULT_KV_DTYPE_BYTES,
) -> float:
    """单个 token 的 KV Cache 占用量（MB）。任一维度缺失时返回 0（不臆测）。"""
    if layers <= 0 or kv_heads <= 0 or head_dim <= 0 or dtype_bytes <= 0:
        return 0.0
    return 2.0 * layers * kv_heads * head_dim * dtype_bytes / MB


def _fit_total(weights: float, ws_ratio: float, kv: float) -> float:
    return weights * (1.0 + max(0.0, ws_ratio)) + max(0.0, kv)


def degrade_hint(
    spec: Any,
    footprint: Footprint,
    budget_mb: float,
    ok_factor: float = OK_FACTOR,
) -> List[Hint]:
    """在占用超出 ok 档时，给出按优先级排列的可执行降级动作。

    口径与 :func:`judge` 完全同源（同样使用 ``OK_FACTOR`` 与工作区系数），
    因此"建议执行后是否真的能过"可以直接用同一套公式复算，不存在第二套账。

    不做猜测：参数量、KV 维度、量化位宽任一缺失时，对应建议直接省略，
    而不是给一个看起来合理的数字。
    """
    if budget_mb <= 0:
        return [Hint("unknown", "无可用显存预算，无法给出降级建议")]
    if footprint.basis == "unknown":
        return [Hint("unknown", "缺少体积与参数量信息，无法给出降级建议")]

    # 与 judge 同口径：目标预算同样扣掉碎片预留，否则"降完之后刚好过 ok 档"
    # 在真机上仍可能爆（E31 实测碎片/缓存池占峰值 0.87%~2.57%）。
    target = usable_budget_mb(budget_mb) * float(ok_factor)
    if footprint.total_mb <= target:
        return []

    weights = float(footprint.weights_mb)
    ws_ratio = (footprint.workspace_mb / weights) if weights > 0 else 0.0
    kv_now = float(footprint.kv_mb)
    # 以 footprint 实际评估的上下文为准：评估点可能已被 clamp 到 DEFAULT_EVAL_CTX，
    # 若这里仍取 spec 声明的 128K，会出现"kv_now 是 4K 的账、文案却说从 128K 缩"的混账。
    ctx_now = int(getattr(footprint, "ctx_tokens", 0) or 0) or resolve_eval_ctx(spec)
    batch_now = _norm_batch(getattr(footprint, "batch", 1))
    params_b, _params_src = params_b_basis(spec)
    bits_now = int(getattr(spec, "quant_bits", 0) or 0)
    vocab = int(getattr(spec, "vocab_size", 0) or 0)
    hidden = int(getattr(spec, "hidden_size", 0) or 0)
    copies = _copies_of(spec)
    # 词表矩阵补差的相对比例：换位宽/换规模时沿用同一口径，避免"降位宽后
    # 词表那块凭空消失"而给出装得下的假承诺。份数必须与 footprint 同源，
    # 否则 untied 模型会出现"账本按 2 份、建议按 1 份"的两套账。
    tail_ratio = (
        quant_tail_ratio(params_b, bits_now, vocab, hidden, copies) if bits_now else 0.0
    )
    needs_kv = bool(getattr(spec, "needs_kv", False))
    has_kv_dims = min(
        int(getattr(spec, "layers", 0) or 0),
        int(getattr(spec, "kv_heads", 0) or 0),
        int(getattr(spec, "head_dim", 0) or 0),
    ) > 0

    hints: List[Hint] = []

    # 1) 降量化：通常收益最大且不损失功能，优先建议
    #    若没有任何档位能**单独**过 ok 档，仍要给最低档的组合建议——否则大模型
    #    会连"降量化能省多少"都不提示，用户只看到一句干巴巴的卸载建议。
    if params_b > 0 and bits_now > min(CANDIDATE_QUANT_BITS):
        best = None          # 能单独过 ok 档的最高质量档（CANDIDATE 从高到低）
        weakest = None       # 最低可用档（作为"仍需配合其它手段"的组合建议）
        for bits in CANDIDATE_QUANT_BITS:
            if bits >= bits_now:
                continue
            w = weights_mb_from_params(params_b, bits, vocab, hidden, copies)
            if w <= 0:
                continue
            total = _fit_total(w, ws_ratio, kv_now)
            if weakest is None or bits < weakest[0]:
                weakest = (bits, w, total)
            if total <= target and best is None:
                best = (bits, w, total)
        if best is not None:
            bits, w, total = best
            saved = weights - w
            hints.append(
                Hint(
                    "lower_quant",
                    "量化位宽由 {}bit 降至 {}bit，权重约省 {:.0f} MB".format(
                        bits_now, bits, saved
                    ),
                    {
                        "from_bits": bits_now,
                        "to_bits": bits,
                        "weights_mb": round(w, 2),
                        "saved_mb": round(saved, 2),
                        "fit_total_mb": round(total, 2),
                        "fits_alone": True,
                    },
                )
            )
        elif weakest is not None and weakest[2] < footprint.total_mb:
            bits, w, total = weakest
            saved = weights - w
            hints.append(
                Hint(
                    "lower_quant",
                    "量化位宽由 {}bit 降至 {}bit，权重约省 {:.0f} MB；"
                    "仍超预算 {:.0f} MB，须再配合缩窗或分层卸载".format(
                        bits_now, bits, saved, total - target
                    ),
                    {
                        "from_bits": bits_now,
                        "to_bits": bits,
                        "weights_mb": round(w, 2),
                        "saved_mb": round(saved, 2),
                        "fit_total_mb": round(total, 2),
                        "fits_alone": False,
                        "remaining_gap_mb": round(total - target, 2),
                    },
                )
            )

    # 2) 缩上下文：仅对需要 KV 的条目有意义，且缩到 MIN_CTX_TOKENS 以下不建议
    #    反解走 estimate_footprint 本身（KV 含滑窗、工作区含长上下文临时量），
    #    因此给出的 max_ctx 在"同一套账"下确实能过。
    if needs_kv and has_kv_dims and kv_now > 0:
        max_ctx = max_ctx_within_budget(spec, target, ctx_now, batch=batch_now)
        if max_ctx >= MIN_CTX_TOKENS and (ctx_now <= 0 or max_ctx < ctx_now):
            at_max = estimate_footprint(spec, ctx_tokens=max_ctx, batch=batch_now)
            hints.append(
                Hint(
                    "shrink_ctx",
                    "上下文由 {} 缩至 {} token 可容纳（KV 约 {:.0f} MB）".format(
                        ctx_now or 0, max_ctx, at_max.kv_mb
                    ),
                    {
                        "from_ctx": ctx_now,
                        "max_ctx_tokens": max_ctx,
                        "kv_mb": round(at_max.kv_mb, 2),
                        "fit_total_mb": round(at_max.total_mb, 2),
                    },
                )
            )

    # 3) 降并发：单条上下文不变、只减少同时驻留的序列数
    #    反解同样走 estimate_footprint（batch 只放大 KV），因此给出的条数
    #    在"同一套账"下确实能过；并发 1 都过不了时不给这条，免得暗示"降并发就能救"。
    if batch_now > 1 and needs_kv and has_kv_dims and kv_now > 0:
        best_batch = 0
        lo_b, hi_b = 1, batch_now
        while lo_b <= hi_b:
            mid_b = (lo_b + hi_b) // 2
            total_b = estimate_footprint(spec, ctx_tokens=ctx_now, batch=mid_b).total_mb
            if total_b <= target:
                best_batch = mid_b
                lo_b = mid_b + 1
            else:
                hi_b = mid_b - 1
        if 1 <= best_batch < batch_now:
            at_batch = estimate_footprint(spec, ctx_tokens=ctx_now, batch=best_batch)
            hints.append(
                Hint(
                    "lower_batch",
                    "并发序列由 {} 条降至 {} 条可容纳（KV 由 {:.0f} MB 降至 {:.0f} MB）".format(
                        batch_now, best_batch, kv_now, at_batch.kv_mb
                    ),
                    {
                        "from_batch": batch_now,
                        "max_batch": best_batch,
                        "kv_mb": round(at_batch.kv_mb, 2),
                        "fit_total_mb": round(at_batch.total_mb, 2),
                        "fits_alone": True,
                    },
                )
            )

    # 4) 换更小模型：反解当前量化位宽下的参数量上限
    #    必须扣掉 KV 与工作区，否则在长上下文下会给出"装得下却仍爆"的假承诺。
    if params_b > 0 and bits_now > 0:
        max_weights = max(0.0, target - kv_now) / (1.0 + max(0.0, ws_ratio))
        # 与 weights_mb_from_params 同源换算：params_b × 1e9 × bits/8 = 主体字节数，
        # 再乘 (1 + tail_ratio) 计入词表矩阵补差（当前模型的实测比例）。
        max_params = (max_weights * MB) / (
            1e9 * (max(1, bits_now) / 8.0) * (1.0 + max(0.0, tail_ratio))
        )
        if MIN_SENSIBLE_PARAMS_B <= max_params < params_b:
            hints.append(
                Hint(
                    "pick_smaller",
                    "同量化位宽下 {}B 超出容量；含 KV 与工作区后，"
                    "{:.1f}B 以内条目才能留出安全余量".format(
                        ("%g" % params_b), max_params
                    ),
                    {
                        "max_params_b": round(max_params, 2),
                        "current_params_b": params_b,
                        "quant_bits": bits_now,
                        "kv_mb_deducted": round(kv_now, 2),
                    },
                )
            )

    # 5) 卸载：以上都无法闭合缺口时，退到分层卸载
    #    组合建议（fits_alone=False）不算闭合缺口，仍要提示卸载兜底。
    gap = footprint.total_mb - target
    closable = any(
        h.action in ("lower_quant", "shrink_ctx", "lower_batch", "pick_smaller")
        and h.data.get("fits_alone", True)
        for h in hints
    )
    if not closable or gap > weights * 0.5:
        detail = "缺口 {:.0f} MB，建议启用分层卸载（部分权重驻留 CPU，按需换入）".format(gap)
        if not closable and kv_now > weights * 0.3:
            # 大头被 KV 吃掉时，缩窗/换小模型都闭合不了，得把原因说清楚，
            # 否则用户会以为"再换个小模型就行了"。
            detail += "；KV 已占 {:.0f} MB，缩窗与换小模型均不足以闭合".format(kv_now)
        hints.append(
            Hint(
                "offload",
                detail,
                {"gap_mb": round(gap, 2)},
            )
        )

    return hints

