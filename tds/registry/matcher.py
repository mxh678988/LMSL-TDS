"""模型匹配器：按硬件/软件画像与需求匹配可运行模型。

流程
----
1. 预算 = 需求显存上限（缺省取硬件可用显存）；
2. 逐个条目估算 footprint 并用 estimate.judge 判定档位，剔除不可行；
3. 太极适配度评分 = 档位得分 × 需求匹配加成（域/标签命中），降序排列。

设计约束
--------
- 零第三方依赖；只读消费目录与估算，不触发下载；
- 体积未解析的条目按 params/quant 兜底；仍缺失时按 unknown 保守处理，
  可列出但置末位（不臆测可行性）。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .estimate import estimate_footprint, judge

# 档位得分：ok > tight > unknown（unknown 可列出但排后）
_LEVEL_SCORE = {"ok": 1.0, "tight": 0.6, "unknown": 0.3, "oom": 0.0}


@dataclass
class MatchRequirement:
    """匹配需求过滤条件。全部可选，缺省 = 只看显存可行性。"""

    domain: Optional[str] = None       # 按目录 domain 过滤（text_encoder/diffusion/vae/llm/other）
    tags: Tuple[str, ...] = ()         # 命中任一标签即加匹配分
    max_vram_mb: float = 0.0           # 显存预算上限；0 = 取硬件可用显存
    reserve_mb: float = 0.0            # 额外预留（防 OOM 抖动）
    top_k: int = 8                     # 返回条数上限
    #: 是否保留确定放不下（oom）的条目。推荐清单不保留；
    #: 宿主做"人工选型体检"时需要全量评估，否则 oom 条目会凭空消失被误判为未知。
    include_infeasible: bool = False


@dataclass
class ModelMatch:
    """单条匹配结果。"""

    key: str
    domain: str
    score: float
    verdict_level: str
    fits: bool
    footprint_mb: float
    headroom_mb: float
    reason: str = ""
    #: 三态可行性：ok / tight / unknown（体积未知，未被否决）/ oom
    status: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _score_spec(
    spec: Any,
    req: MatchRequirement,
    budget_mb: float,
) -> Optional[ModelMatch]:
    """对单条目录计算评分；明确放不下（oom）返回 None。"""
    fp = estimate_footprint(spec, ctx_tokens=getattr(spec, "ctx_tokens", 0) or None)
    verdict = judge(fp, budget_mb)
    # oom：确定放不下。推荐清单直接剔除；显式要求全量评估时保留并标记 oom
    if verdict.level == "oom" and not req.include_infeasible:
        return None

    base = _LEVEL_SCORE.get(verdict.level, 0.3)
    score = base
    tags = set(req.tags)
    if req.domain and req.domain == getattr(spec, "domain", ""):
        score += 0.2
    if tags and tags.intersection(set(getattr(spec, "tags", ()))):
        score += 0.1
    if not getattr(spec, "verified", False) and verdict.level == "unknown":
        score -= 0.05  # 未校验且依据缺失，末位

    return ModelMatch(
        key=getattr(spec, "key", "?"),
        domain=getattr(spec, "domain", "other"),
        score=round(score, 4),
        verdict_level=verdict.level,
        fits=verdict.fits,
        footprint_mb=round(verdict.required_mb, 2),
        headroom_mb=round(verdict.headroom_mb, 2),
        reason=verdict.reason,
        status=verdict.level,
    )


def match_models(
    hardware: Any,
    specs: Sequence[Any],
    req: Optional[MatchRequirement] = None,
) -> List[ModelMatch]:
    """按硬件画像匹配可运行模型，返回评分降序列表（最多 top_k 条）。

    hardware: 具备 total_vram_mb / free_vram_mb 属性的画像（HardwareProfile）。
    specs:    ModelSpec 序列（或等价鸭子类型）。
    """
    requirement = req or MatchRequirement()
    free = float(getattr(hardware, "free_vram_mb", 0) or 0)
    total = float(getattr(hardware, "total_vram_mb", 0) or 0)
    if requirement.max_vram_mb > 0:
        budget = requirement.max_vram_mb
    elif free > 0:
        budget = free
    else:
        budget = total
    budget = max(0.0, budget - requirement.reserve_mb)

    matches: List[ModelMatch] = []
    for spec in specs:
        if requirement.domain and requirement.domain != getattr(spec, "domain", ""):
            continue
        hit = _score_spec(spec, requirement, budget)
        if hit is not None:
            matches.append(hit)
    # 排序：档位分优先；同分时按余量升序（越贴近预算利用率越高），
    # 避免 3MB 级近似模型凭"余量最大"霸占推荐位
    matches.sort(key=lambda m: (m.score, -m.headroom_mb), reverse=True)
    limit = requirement.top_k if requirement.top_k and requirement.top_k > 0 else len(matches)
    return matches[:limit]
