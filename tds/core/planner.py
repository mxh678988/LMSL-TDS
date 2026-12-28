"""预取计划器：预扫描 + Belady 近似排序 + 计划生成。"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from ..config import TDSConfig
from .storage import Tier


@dataclass
class PlanItem:
    block_id: str
    action: str          # prefetch / pin / demote / evict
    target_tier: Tier
    priority: float = 0.0


@dataclass
class Plan:
    items: List[PlanItem] = field(default_factory=list)

    def summary(self) -> str:
        if not self.items:
            return "Plan(empty)"
        by_action: Dict[str, int] = {}
        for it in self.items:
            by_action[it.action] = by_action.get(it.action, 0) + 1
        return "Plan(" + ", ".join(f"{k}={v}" for k, v in by_action.items()) + ")"


class Planner:
    """产出预取/保护/淘汰计划。"""

    def __init__(self, config: TDSConfig):
        self.cfg = config

    def scan_model_usage(self, graph) -> List[str]:
        """预扫描执行图，返回模型/块使用序列。

        具体解析由适配层提供（例如 ComfyUI 的 prompt 执行图）。
        骨架返回空序列。
        """
        return []

    def rank_by_next_use(self, seq: List[str], history: Dict[str, int]) -> List[Tuple[str, int]]:
        """按"下次使用距离"排序（Belady 近似：距离越近越优先保护）。"""
        ranked: List[Tuple[str, int]] = []
        for i, block_id in enumerate(seq):
            distance = i - history.get(block_id, -1)
            ranked.append((block_id, distance))
        ranked.sort(key=lambda kv: kv[1])
        return ranked

    def plan(self, profile, blocks=None, pressure="low",
             current_step: int = 0, keep_steps_fn=None) -> Plan:
        """结合任务画像 + 阴阳标签 + 四象压力，产出调度计划。

        规则组合（非枚举）：
          - 乾坤域 → 永久 pin
          - 阳（distance <= keep_steps）→ pin（驻留快层）
          - 阴（distance >  keep_steps）→ demote（下沉一层）
          - 四象覆盖：frozen→全部 evict；high→不预取；critical→仅保活；low→可预取
        """
        plan = Plan()
        items = plan.items
        append = items.append
        make = PlanItem

        # 1) 系统域（乾坤）永久保护
        if profile is not None and getattr(profile, "primary", None) == "qian":
            append(make("sys", "pin", Tier.VRAM, 1.0))

        if not blocks:
            return plan

        # 循环外求值：压力分支与预取开关在整轮计划里恒定，避免逐块重复属性查找。
        prefetch_on = pressure == "low" and bool(self.cfg.prefetch_enabled)

        # 2) 压力覆盖：frozen / high / critical 对全部非常驻块是同一动作，
        #    与逐块判定等价，但可省掉每块的 distance 计算与分支。
        if pressure == "frozen" or pressure == "high" or pressure == "critical":
            if pressure == "frozen":
                evict_action, evict_tier, evict_prio = "evict", Tier.SSD, 0.0
            else:
                evict_action, evict_tier, evict_prio = "demote", Tier.RAM, 0.2
            for b in blocks:
                if b.pinned:
                    append(make(b.id, "pin", Tier.VRAM, 1.0))
                else:
                    append(make(b.id, evict_action, evict_tier, evict_prio))
            return plan

        # 3) 常规路径：keep_steps 只依赖域名，按域缓存，避免逐块回调。
        ks_cache: Dict[str, int] = {}
        for b in blocks:
            # 常驻块不受压力影响
            if b.pinned:
                append(make(b.id, "pin", Tier.VRAM, 1.0))
                continue

            dom = b.domain
            if dom in ks_cache:
                keep_steps = ks_cache[dom]
            else:
                keep_steps = keep_steps_fn(dom) if keep_steps_fn is not None else 1
                ks_cache[dom] = keep_steps

            if current_step - b.last_used_step <= keep_steps:
                append(make(b.id, "pin", Tier.VRAM, 1.0))
                if prefetch_on:
                    append(make(b.id, "prefetch", Tier.VRAM, 0.5))
            else:
                append(make(b.id, "demote", Tier.RAM, 0.2))

        return plan
