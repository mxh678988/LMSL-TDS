"""加载决策：可用预算 → 显存画像 → 可行性判定 / 候选排序。

这是 registry 与调度层（tds.core）之间的接缝：
调度层关心的是"给定预算，这个模型装不装得下、装哪一档"，
本模块把硬件实测值与配置预算合并为保守可用预算，再对条目逐一出结论。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

from . import catalog as _catalog
from .estimate import (
    OK_FACTOR,
    Footprint,
    Verdict,
    combine_footprints,
    degrade_hint,
    estimate_footprint,
    judge,
    usable_budget_mb,
)
from .hardware import HardwareProfile, probe_hardware

#: 无配置时的兜底预算（MB）——沿用引擎默认（12G 卡 - 1500 预留 = 10788）
#: 注意：这是**已扣预留**的可用上限，不再是"总显存"口径。
FALLBACK_BUDGET_MB = 10788
#: 预留的**默认推导值**：仅用于解释 10788 的来源（12288 - 1500）。
#: 它已在 ``vram_budget_mb`` 里被扣过一次，任何调用点都不得再扣第二次。
FALLBACK_RESERVE_MB = 1500


def budget_mb(
    config: Optional[Any] = None,
    hw: Optional[HardwareProfile] = None,
    use_live: bool = True,
) -> float:
    """可用预算 = min(配置预算, 实测空闲)。两条来源都已是"可用"口径。

    口径（E33 统一，见 docs/direction2_e33.md）：

    * 配置预算 ``TDSConfig.vram_budget_mb`` 默认 12288 - 1500 = 10788，
      **预留已扣**（config.py 注释自证），此处不得再减 ``reserve_mb``；
    * 实测空闲 ``profile.free_vram_mb`` 是驱动已排除当前占用（桌面/驱动常驻/
      其它进程）之后的余量，本身就是"现在能要到的量"，同样不必再扣预留；
    * 取二者较小者，得到"既不超配置上限、也不超当前真实余量"的保守预算。

    因此 E33 之前 ``min(cfg, free) - reserve`` 的双扣（9288 = 10788 - 1500）
    是口径错误：它把同一份 1500 MB 扣了两次。
    """
    if config is not None:
        cfg_budget = float(getattr(config, "vram_budget_mb", FALLBACK_BUDGET_MB))
    else:
        cfg_budget = float(FALLBACK_BUDGET_MB)
    cfg_budget = max(0.0, cfg_budget)

    candidates = [cfg_budget]
    if use_live:
        profile = hw or probe_hardware(refresh=True)
        if profile.free_vram_mb > 0:
            candidates.append(float(profile.free_vram_mb))
    return max(0.0, min(candidates))


def _as_spec(item: Union[str, Any], probe: bool = False, endpoint: Optional[str] = None) -> Any:
    spec = _catalog.get(item) if isinstance(item, str) else item
    if probe:
        spec = _catalog.probe_entry(spec, endpoint=endpoint)
    return spec



def _sibling_variants(
    spec: Any,
    domain: str,
    budget: float,
    ctx_tokens: Optional[int] = None,
    resolved: Optional[Dict[str, Any]] = None,
    batch: int = 1,
) -> List[Dict[str, Any]]:
    """同族的其它变体（如 ``*.fp16`` 与 ``*.fp8`` 同属一个 stem）。

    只保留"可能真的救得了"的候选：
    * 已探到体积且在当前预算下同样不可行的兄弟直接剔除（换了等于没换）；
    * 体积未探到的兄弟保留，但以 ``needs_probe=True`` 标注，不臆测其更省。

    ``resolved`` 为本次已探测到的条目的快照（key → spec）。传入后兄弟一律以探测
    结果为准，避免"刚 probe 完却仍提示体积待探测"的自相矛盾。
    """
    key = str(getattr(spec, "key", "") or "")
    if "." not in key:
        return []
    stem = key.rsplit(".", 1)[0] + "."
    out: List[Dict[str, Any]] = []
    for raw in _catalog.list_entries(domain=domain or None):
        other = (resolved or {}).get(str(getattr(raw, "key", "") or ""), raw)
        okey = str(getattr(other, "key", "") or "")
        if not okey or okey == key or not okey.startswith(stem):
            continue
        ofp = estimate_footprint(other, ctx_tokens=ctx_tokens, batch=batch)
        ovd = judge(ofp, budget)
        if ovd.level != "unknown" and not ovd.fits:
            continue
        out.append(
            {
                "key": okey,
                "total_mb": round(ofp.total_mb, 2) if ovd.level != "unknown" else None,
                "needs_probe": ovd.level == "unknown",
            }
        )
    return out


def hints_for(
    spec: Any,
    footprint: Footprint,
    budget: float,
    ctx_tokens: Optional[int] = None,
    resolved: Optional[Dict[str, Any]] = None,
    batch: int = 1,
) -> List[Dict[str, Any]]:
    """汇总单条目的降级建议：算术级建议 + 同族变体提示。"""
    hints = [h.to_dict() for h in degrade_hint(spec, footprint, budget)]
    variants = _sibling_variants(
        spec,
        str(getattr(spec, "domain", "") or ""),
        budget,
        ctx_tokens=ctx_tokens,
        resolved=resolved,
        batch=batch,
    )
    if variants:
        parts = []
        for v in variants:
            if v["needs_probe"]:
                parts.append("{}（体积待探测）".format(v["key"]))
            else:
                parts.append("{}（{:g} MB，本机可装）".format(v["key"], v["total_mb"] or 0.0))
        hints.append(
            {
                "action": "pick_variant",
                "detail": "同族可替换条目：{}".format("、".join(parts)),
                "candidates": [v["key"] for v in variants],
                "needs_probe": any(v["needs_probe"] for v in variants),
            }
        )
    return hints


def plan(
    item: Union[str, Any],
    config: Optional[Any] = None,
    hw: Optional[HardwareProfile] = None,
    ctx_tokens: Optional[int] = None,
    probe: bool = False,
    endpoint: Optional[str] = None,
    batch: int = 1,
) -> Dict[str, Any]:
    """对单个条目给出加载方案。

    Returns
    -------
    dict: ``{key, domain, weight_basis, footprint, verdict, hints, budget_mb,
    hardware, spec}``

    ``hints`` 仅在不可行（``verdict.fits`` 为假）时给出降级动作建议，可行时为空列表，
    宿主可直接把 ``hints[0]`` 展示为"怎么办"的下一步。
    """
    spec = _as_spec(item, probe=probe, endpoint=endpoint)
    profile = hw or probe_hardware(refresh=True)
    budget = budget_mb(config=config, hw=profile, use_live=True)
    footprint: Footprint = estimate_footprint(spec, ctx_tokens=ctx_tokens, batch=batch)
    verdict: Verdict = judge(footprint, budget)
    return {
        "key": getattr(spec, "key", "?"),
        "domain": getattr(spec, "domain", "other"),
        "weight_basis": footprint.basis,
        "footprint": footprint.to_dict(),
        "verdict": verdict.to_dict(),
        "hints": hints_for(
            spec,
            footprint,
            budget,
            ctx_tokens=ctx_tokens,
            resolved={str(getattr(spec, "key", "")): spec},
            batch=batch,
        )
        if not verdict.fits
        else [],
        "budget_mb": round(budget, 2),
        "hardware": profile.summary(),
        "spec": spec,
    }


def _siblings_for(
    spec: Any, ctx_tokens: Optional[int], batch: int
) -> List[Tuple[Any, Footprint]]:
    """同族（同 stem）的其它变体及其画像，交给调用方按组合总账自行取舍。

    与 ``_sibling_variants`` 的区别：后者按"整机预算能否单独装下"过滤，而组合
    场景下主条目的可用额度只剩"预算 - 辅助条目合计"，拿整机预算筛会留下根本
    装不下的候选。这里只做同族枚举与画像。

    **体积未探测的变体也要返回**（画像 total_mb 为 0）：把它们悄悄丢掉，就会
    说出"无同族更省的变体"这种假断言——实际是"有变体但还没测体积"，调用方
    应当提示去 --probe，而不是宣告没有替代品。
    """
    key = str(getattr(spec, "key", "") or "")
    if "." not in key:
        return []
    stem = key.rsplit(".", 1)[0] + "."
    domain = str(getattr(spec, "domain", "") or "")
    out: List[Tuple[Any, Footprint]] = []
    for raw in _catalog.list_entries(domain=domain or None):
        okey = str(getattr(raw, "key", "") or "")
        if not okey or okey == key or not okey.startswith(stem):
            continue
        out.append((raw, estimate_footprint(raw, ctx_tokens=ctx_tokens, batch=batch)))
    return out


#: 生成主体条目：删掉它等于废掉整个工作流，因此组合取舍时一律受保护。
#: 辅助条目（text_encoder / vae / clip …）才是可以裁剪或降精度的地方。
_BODY_DOMAINS = ("diffusion", "llm")


def _is_body_entry(spec: Any) -> bool:
    """该条目是否为"生成主体"（扩散模型 / 主 LLM）。"""
    return str(getattr(spec, "domain", "") or "") in _BODY_DOMAINS


#: 变体替换的"有效收益"门槛：低于此值的体积差异视为同档（fp8/fp4 之外还有
#: 重打包、元数据等噪声，两个变体可能只差几十 MB）。"换个模型只省 22 MB"对用户
#: 是纯噪音，还会让人误以为已经优化到位，所以不达门槛一律不建议替换。
MIN_SWAP_GAIN_MB = 64.0
MIN_SWAP_GAIN_RATIO = 0.01


def _worth_swap(from_mb: float, to_mb: float) -> bool:
    """替换是否值得建议：绝对与相对收益双门槛，避免"省 22 MB 换个模型"。"""
    saved = float(from_mb) - float(to_mb)
    if saved <= 0:
        return False
    return saved >= MIN_SWAP_GAIN_MB and saved >= float(from_mb) * MIN_SWAP_GAIN_RATIO


def minimal_to_fit(
    specs: List[Any],
    fps: List[Footprint],
    budget: float,
    concurrent: bool = False,
    ctx_tokens: Optional[int] = None,
    batch: int = 1,
) -> Dict[str, Any]:
    """把"这组条目最多能压到多少"算出来（功能完整的下界）。

    取舍建议回答的是"怎么改"，但用户拿到 OOM 后最想知道的往往是**下限在哪**：
    即便把每个条目都换成同族最省的那一档，还需要卸载多少？如果最省的一档都装不下，
    再去纠结"换 fp8 试试"就是白费功夫。这里把这件事一次算清：

    * 逐条在同族变体里挑 ``total_mb`` 最小的**已探测**项（含自身），不做任何臆测；
    * 体积未探测的变体不计入（列出待探测清单），避免"没测过就当更省"的假结论；
    * 用 :func:`combine_footprints` + :func:`judge` 同源复算，因此碎片预留与
      ``OK_FACTOR`` 与其它判档完全一致。

    注意本函数**只换变体、不删条目**：它回答的是"功能全保时能压到多少"，删条目属于
    取舍（见 :func:`_set_hints`），两者不能混为一谈。
    """
    target = usable_budget_mb(budget) * float(OK_FACTOR)
    # 只对"占得上份量"的条目报目录缺口：368 MB 的 VAE 本来就不该有低精度版，
    # 对它喊"未收录变体"纯属噪音。
    noise_floor = max(512.0, target * 0.05)
    swaps: List[Dict[str, Any]] = []
    unpriced: List[str] = []
    no_variant: List[str] = []
    picked: List[Footprint] = []
    for spec, fp in zip(specs, fps):
        best_fp, best_key = fp, None
        siblings = _siblings_for(spec, ctx_tokens, batch)
        if not siblings and fp.total_mb >= noise_floor:
            # 同族一个变体都没有：多半是目录还没收录它的 GGUF/nf4 版本。
            # 这是"目录缺口"，与"有变体但都更贵"必须分开说，否则用户会以为
            # 已经没有更省的选择了。
            no_variant.append(str(getattr(spec, "key", "?") or "?"))
        for cand, cfp in siblings:
            ckey = str(getattr(cand, "key", "?") or "?")
            if cfp.total_mb <= 0:
                unpriced.append(ckey)
                continue
            if _worth_swap(best_fp.total_mb, cfp.total_mb):
                best_fp, best_key = cfp, ckey
        picked.append(best_fp)
        if best_key:
            swaps.append(
                {
                    "from_key": str(getattr(spec, "key", "?") or "?"),
                    "to_key": best_key,
                    "from_mb": round(fp.total_mb, 2),
                    "to_mb": round(best_fp.total_mb, 2),
                    "saved_mb": round(fp.total_mb - best_fp.total_mb, 2),
                }
            )
    minimal = combine_footprints(picked, concurrent=concurrent)
    verdict = judge(minimal, budget)
    return {
        "footprint": minimal.to_dict(),
        "verdict": verdict.to_dict(),
        "swaps": swaps,
        "unpriced_siblings": unpriced,
        "no_variant_keys": no_variant,
        "gap_mb": 0.0 if verdict.fits else round(minimal.total_mb - target, 2),
        "headroom_mb": round(target - minimal.total_mb, 2),
        "changed": bool(swaps),
    }


def _set_hints(
    specs: List[Any],
    fps: List[Footprint],
    combined: Footprint,
    budget: float,
    concurrent: bool,
    ctx_tokens: Optional[int] = None,
    batch: int = 1,
) -> List[Dict[str, Any]]:
    """组合超预算时的取舍建议。

    **主条目的判定不看占用大小，而看它是不是"生成主体"**：``diffusion`` / ``llm``
    这类条目删掉就等于废掉整个工作流，而 t5xxl-fp16 有 10 GB、常常比主模型还大，
    按"谁大就砍谁"会得出"砍掉主模型、留下编码器"这种废方案。所以：

    * 主体条目（diffusion / llm）一律**受保护**，不参与移除；
    * 其余（text_encoder / vae / clip …）为辅助条目，才是可动刀的部分；
    * 没有任何主体条目时（例如单跑一个编码器）才退化为"占用最大者受保护"。

    在此前提下按"能力损失从小到大"尝试：

    1. 某个主体单独就超额度 → 组合无解，只能换同族更省的变体，实在没有才卸载；
    2. 把某个辅助条目换成同族更省的变体（t5xxl.fp16 → fp8，保住功能）；
    3. 移除代价最小的单个辅助条目（丢功能但省得更多，作为备选一同给出）；
    4. 单条移除不够 → 贪心多移除；
    5. 都闭合不了 → 分层卸载兜底。

    所有判定都走 :func:`combine_footprints` + :func:`judge` 同源口径，``saved_mb``
    一律取"总账实际下降量"（而不是条目自身占用），因此建议可以用同一套公式复算。
    """
    hints: List[Dict[str, Any]] = []
    n = len(fps)
    if n == 0:
        return hints
    if n == 1:
        # 只有一条时不存在"取舍"，直接复用单条目的算术级建议
        # （降量化 / 缩窗 / 换小模型 / 卸载），不要拿组合逻辑硬套。
        return [h.to_dict() for h in degrade_hint(specs[0], fps[0], budget)]

    bodies = [i for i in range(n) if _is_body_entry(specs[i])]
    if bodies:
        protected = set(bodies)
        primary = max(bodies, key=lambda i: fps[i].total_mb)
    else:
        primary = max(range(n), key=lambda i: fps[i].total_mb)
        protected = {primary}
    aux = [i for i in range(n) if i not in protected]
    aux_total = sum(fps[i].total_mb for i in aux)
    target = usable_budget_mb(budget) * float(OK_FACTOR)
    pkey = str(getattr(specs[primary], "key", "?"))

    def _comb(sub_fps: List[Footprint]) -> Footprint:
        return combine_footprints(sub_fps, concurrent=concurrent)

    # ---- 1) 主体条目自己就超额度：辅助条目再怎么砍都挪不开这块占用 ----
    over = [i for i in sorted(protected, key=lambda k: -fps[k].total_mb)
            if not judge(fps[i], budget).fits]
    if over:
        idx = over[0]
        okey = str(getattr(specs[idx], "key", "?"))
        siblings = _siblings_for(specs[idx], ctx_tokens, batch)
        best = None  # (total_after, cand, cfp)
        unpriced: List[str] = []
        for cand, cfp in siblings:
            if cfp.total_mb <= 0:
                unpriced.append(str(getattr(cand, "key", "?")))
                continue
            trial = list(fps)
            trial[idx] = cfp
            total_after = _comb(trial).total_mb
            if total_after <= target and (best is None or total_after < best[0]):
                best = (total_after, cand, cfp)
        if best is not None:
            total_after, cand, cfp = best
            hints.append(
                {
                    "action": "pick_variant",
                    "detail": "主条目 {} 单条即需 {:.0f} MB，超出可用额度；换为 {}"
                    "（{:.0f} MB）后组合合计 {:.0f} MB 可容纳".format(
                        okey,
                        fps[idx].total_mb,
                        getattr(cand, "key", "?"),
                        cfp.total_mb,
                        total_after,
                    ),
                    "from_key": okey,
                    "to_key": getattr(cand, "key", "?"),
                    "saved_mb": round(combined.total_mb - total_after, 2),
                    "fit_total_mb": round(total_after, 2),
                }
            )
            return hints
        detail = (
            "主条目 {} 单条即需 {:.0f} MB，超出整机可用额度 {:.0f} MB；"
            "需换更低精度（GGUF/nf4）或启用分层卸载（部分权重驻留 CPU）".format(
                okey, fps[idx].total_mb, max(0.0, target)
            )
        )
        if unpriced:
            # 同族有变体但体积没测过：只能说"未判定"，不能说"没有更省的"
            detail += "；同族另有 {} 体积未探测，加 --probe 后重算可判定是否更省".format(
                "、".join(unpriced)
            )
        hints.append(
            {
                "action": "offload",
                "detail": detail,
                "gap_mb": round(fps[idx].total_mb - target, 2),
                "primary_key": okey,
                "unpriced_siblings": unpriced,
            }
        )
        return hints

    if not aux:
        # 全是主体条目、每条单独都能装但合起来装不下：没有辅助条目可动刀，
        # 只能靠卸载或减并发序列，别硬凑"删掉某条"的方案。
        hints.append(
            {
                "action": "offload",
                "detail": "{} 条主体条目单独均可装下，合起来超预算 {:.0f} MB，且无辅助条目"
                "可裁剪；建议分层卸载或降低并发序列数".format(
                    len(bodies), combined.total_mb - target
                ),
                "gap_mb": round(combined.total_mb - target, 2),
                "primary_key": pkey,
            }
        )
        return hints

    # ---- 2) 先试"换同族更省的辅助变体"：保住工作流功能，只降精度或换小号 ----
    # 必须排在"删条目"之前：删掉 T5 编码器确实省得更多，但 FLUX 就跑不起来了，
    # 那不是用户要的方案；而"移除永远比替换省得更多"意味着替换能闭合时移除也能
    # 闭合，先给替换不会漏掉可行解，只是把代价更小的那个排在前面。
    best_repl = None  # (total_after, aux_index, cand, cfp)
    for i in aux:
        for cand, cfp in _siblings_for(specs[i], ctx_tokens, batch):
            if cfp.total_mb <= 0 or not _worth_swap(fps[i].total_mb, cfp.total_mb):
                continue
            trial = list(fps)
            trial[i] = cfp
            total_after = _comb(trial).total_mb
            if total_after <= target and (best_repl is None or total_after < best_repl[0]):
                best_repl = (total_after, i, cand, cfp)
    if best_repl is not None:
        total_after, i, cand, cfp = best_repl
        hints.append(
            {
                "action": "pick_variant",
                "detail": "把 {}（{:.0f} MB）换为同族更省的 {}（{:.0f} MB），"
                "组合合计 {:.0f} MB 可容纳且不丢功能".format(
                    getattr(specs[i], "key", "?"),
                    fps[i].total_mb,
                    getattr(cand, "key", "?"),
                    cfp.total_mb,
                    total_after,
                ),
                "from_key": getattr(specs[i], "key", "?"),
                "to_key": getattr(cand, "key", "?"),
                "saved_mb": round(combined.total_mb - total_after, 2),
                "fit_total_mb": round(total_after, 2),
            }
        )

    # ---- 3) 移除代价最小的单个辅助条目（丢功能但省得更多，作备选一并给出）----
    best_drop = None  # (total_after, aux_index, combined)
    for i in aux:
        sub = _comb([fps[j] for j in range(n) if j != i])
        if sub.total_mb <= target and (
            best_drop is None or sub.total_mb > best_drop[0]
        ):
            # 取"移除后总账最小"的那条 = 砍掉最占地方的那条才是真省
            best_drop = (sub.total_mb, i, sub)
    if best_drop is not None:
        sub_total, idx, sub = best_drop
        hints.append(
            {
                "action": "drop_item",
                "detail": "移除 {}（{:.0f} MB）后组合合计 {:.0f} MB，可容纳{}".format(
                    getattr(specs[idx], "key", "?"),
                    fps[idx].total_mb,
                    sub_total,
                    "（会丢掉该条能力，仅在确实不需要时采用）" if hints else "",
                ),
                "keys": [getattr(specs[idx], "key", "?")],
                "saved_mb": round(combined.total_mb - sub_total, 2),
                "fit_total_mb": round(sub_total, 2),
                "removed_count": 1,
            }
        )

    if hints:
        return hints

    # ---- 4) 贪心多移除辅助条目：单条都不够时，按"移除后总账最小"逐步砍 ----
    remain = list(aux)
    removed: List[int] = []
    while remain:
        # 每步砍掉"移除后总账最小"的那条，比自己按大小排序更贴实际结果
        best_step = None
        for i in remain:
            trial_idx = [j for j in range(n) if j in remain and j != i]
            sub = _comb([fps[primary]] + [fps[j] for j in trial_idx])
            if best_step is None or sub.total_mb < best_step[0]:
                best_step = (sub.total_mb, i, sub)
        sub_total, i, sub = best_step
        remain.remove(i)
        removed.append(i)
        if sub_total <= target:
            hints.append(
                {
                    "action": "drop_item",
                    "detail": "单条移除不足以闭合，至少需移除 {} 条辅助条目：{}"
                    "（合计占 {:.0f} MB），剩余组合 {:.0f} MB".format(
                        len(removed),
                        "、".join(str(getattr(specs[k], "key", "?")) for k in removed),
                        sum(fps[k].total_mb for k in removed),
                        sub_total,
                    ),
                    "keys": [str(getattr(specs[k], "key", "?")) for k in removed],
                    "saved_mb": round(combined.total_mb - sub_total, 2),
                    "fit_total_mb": round(sub_total, 2),
                    "removed_count": len(removed),
                }
            )
            return hints

    # ---- 5) 都闭合不了：如实给出缺口与主导项，退到分层卸载 ----
    gap = combined.total_mb - target
    hints.append(
        {
            "action": "offload",
            "detail": "缺口 {:.0f} MB；主条目 {} 已占 {:.0f} MB，辅助条目合计 {:.0f} MB，"
            "砍条或换变体均不足以闭合，建议启用分层卸载（部分权重驻留 CPU，按需换入）".format(
                gap, pkey, fps[primary].total_mb, aux_total
            ),
            "gap_mb": round(gap, 2),
            "primary_key": pkey,
        }
    )
    # 辅助条目反成负担时，额外给一条"分阶段换出"提示：顺序执行时完全可以把
    # 辅助条目跑完再换出（ComfyUI 的文本编码器天然是前置步骤），没必要全驻留。
    if aux_total >= fps[primary].total_mb * 0.2:
        hints.append(
            {
                "action": "offload",
                "detail": "辅助条目合计 {:.0f} MB 占比不低，可在编码阶段结束后换出权重"
                "（顺序执行不必全程驻留）".format(aux_total),
                "gap_mb": 0.0,
                "aux_total_mb": round(aux_total, 2),
            }
        )
    return hints


def plan_set(
    items: List[Union[str, Any]],
    config: Optional[Any] = None,
    hw: Optional[HardwareProfile] = None,
    ctx_tokens: Optional[int] = None,
    probe: bool = False,
    endpoint: Optional[str] = None,
    batch: int = 1,
    concurrent: bool = False,
) -> Dict[str, Any]:
    """对"同时驻留的一组条目"给出联合判档（工作流级账本）。

    单条判档回答的是"这个模型装不装得下"，但真实工作流同时加载文本编码器 +
    扩散模型 + VAE，单条都 ok、合起来爆掉才是最常见的翻车方式。本函数把各条
    画像按 :func:`combine_footprints` 的口径合并后，用**同一个** :func:`judge`
    判档，因此碎片预留、``OK_FACTOR``、外推标记、并发 KV 四套口径与单条完全同源，
    不会出现"单条按 A 口径、组合按 B 口径"的两套账。

    ``concurrent=True`` 表示宿主会并发推理（工作区求和）；默认按顺序执行取
    最大单条工作区，见 :func:`combine_footprints`。

    Returns
    -------
    dict: ``{keys, count, duplicate_keys, items, footprint, verdict, hints,
    budget_mb, hardware}``
    """
    if not items:
        raise ValueError("plan_set 至少需要一个条目")
    specs: List[Any] = []
    duplicates: List[str] = []
    seen = set()
    for item in items:
        spec = _as_spec(item, probe=probe, endpoint=endpoint)
        key = str(getattr(spec, "key", "") or "")
        if key in seen:
            # 同一条目重复传入不叠加占用（权重只有一份），但必须如实告知被去重，
            # 否则用户以为"写了 3 条就该占 3 份"，回头对不上账。
            duplicates.append(key)
            continue
        seen.add(key)
        specs.append(spec)

    profile = hw or probe_hardware(refresh=True)
    budget = budget_mb(config=config, hw=profile, use_live=True)
    fps: List[Footprint] = []
    rows: List[Dict[str, Any]] = []
    for spec in specs:
        fp = estimate_footprint(spec, ctx_tokens=ctx_tokens, batch=batch)
        fps.append(fp)
        rows.append(
            {
                "key": getattr(spec, "key", "?"),
                "domain": getattr(spec, "domain", "other"),
                "footprint": fp.to_dict(),
                "verdict": judge(fp, budget).to_dict(),
            }
        )
    combined = combine_footprints(fps, concurrent=concurrent)
    verdict = judge(combined, budget)
    return {
        "keys": [r["key"] for r in rows],
        "count": len(rows),
        "duplicate_keys": duplicates,
        "items": rows,
        "concurrent": bool(concurrent),
        "weight_basis": combined.basis,
        "footprint": combined.to_dict(),
        "verdict": verdict.to_dict(),
        "hints": []
        if verdict.fits
        else _set_hints(
            specs, fps, combined, budget, concurrent,
            ctx_tokens=ctx_tokens,
            batch=batch,
        ),
        # 下限只有"装不下"时才有意义：装得下时报"最小可达"只会诱导用户白白降精度。
        "minimal": None
        if verdict.fits
        else minimal_to_fit(
            specs, fps, budget, concurrent, ctx_tokens=ctx_tokens, batch=batch
        ),
        "budget_mb": round(budget, 2),
        "hardware": profile.summary(),
    }


def rank(
    domain: Optional[str] = None,
    config: Optional[Any] = None,
    hw: Optional[HardwareProfile] = None,
    ctx_tokens: Optional[int] = None,
    probe: bool = False,
    endpoint: Optional[str] = None,
    batch: int = 1,
) -> List[Dict[str, Any]]:
    """对目录（可按 domain 过滤）逐条判定并排序。

    排序键：可行优先 → 占用从小到大（同档内优先选省显存的那一份）。
    """
    profile = hw or probe_hardware(refresh=True)
    budget = budget_mb(config=config, hw=profile, use_live=True)
    rows: List[Dict[str, Any]] = []
    resolved: Dict[str, Any] = {}
    # 先完成探测与收集，再逐条出结论：这样"同族变体"能拿到本次探测到的真实体积，
    # 不会出现"刚 probe 完却仍提示体积待探测"的自相矛盾。
    pending: List[Any] = []
    for spec in _catalog.list_entries(domain=domain):
        if probe:
            try:
                spec = _catalog.probe_entry(spec, endpoint=endpoint)
            except Exception as exc:  # 单条失败不阻断整体排名，如实标注
                rows.append(
                    {
                        "key": spec.key,
                        "domain": spec.domain,
                        "verdict": {
                            "level": "unknown", "fits": False, "reason": "远端校验失败：{}".format(exc),
                            "budget_mb": round(budget, 2), "required_mb": 0.0, "headroom_mb": 0.0,
                        },
                        "hints": [],
                        "footprint": {},
                        "spec": spec,
                    }
                )
                continue
        resolved[str(getattr(spec, "key", ""))] = spec
        pending.append(spec)

    for spec in pending:
        footprint = estimate_footprint(spec, ctx_tokens=ctx_tokens, batch=batch)
        verdict = judge(footprint, budget)
        rows.append(
            {
                "key": spec.key,
                "domain": spec.domain,
                "verdict": verdict.to_dict(),
                "hints": hints_for(
                    spec, footprint, budget, ctx_tokens=ctx_tokens,
                    resolved=resolved, batch=batch,
                )
                if not verdict.fits
                else [],
                "footprint": footprint.to_dict(),
                "spec": spec,
            }
        )
    rows.sort(key=lambda r: (not r["verdict"]["fits"], r["footprint"].get("total_mb", 0.0)))
    return rows


def recommend(
    domain: str,
    config: Optional[Any] = None,
    hw: Optional[HardwareProfile] = None,
    ctx_tokens: Optional[int] = None,
    probe: bool = False,
    endpoint: Optional[str] = None,
    batch: int = 1,
) -> Optional[Dict[str, Any]]:
    """在指定域内挑一条最优可行项；全部不可行时返回 None。"""
    for row in rank(
        domain=domain, config=config, hw=hw, ctx_tokens=ctx_tokens,
        probe=probe, endpoint=endpoint, batch=batch,
    ):
        if row["verdict"]["fits"]:
            return row
    return None
