"""上下文设置模式控制器：自动 / 手动 一键转换。

语义
----
- **auto**：按硬件显存自动计算上下文（suggest_context），宿主无需关心数值；
- **manual**：由用户/宿主显式指定上下文 token 数，覆盖自动计算；
- ``switch()`` 一键切换，线程安全、幂等；切换后立即影响 resolve() 结果。

设计约束
--------
- 零第三方依赖；不触碰宿主状态，仅产出"设置建议"供上层应用；
- 缺 spec / 预算时 auto 模式返回 ctx_tokens=None（未就绪），不臆测。
"""
from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional

from .context_budget import ContextBudget, suggest_context


@dataclass
class ContextResolution:
    """一次上下文设置决策结果。"""

    mode: str                          # auto / manual
    ctx_tokens: Optional[int]          # 最终建议；None = 未就绪
    source: str = ""                   # hardware / manual
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ContextModeController:
    """自动 / 手动上下文模式控制器。

    ``budget_fn`` 可注入自定义预算函数（默认为 suggest_context），
    便于宿主替换估算口径而不改动控制器逻辑。
    """

    def __init__(
        self,
        mode: str = "auto",
        manual_ctx_tokens: Optional[int] = None,
        budget_fn: Optional[Callable[..., ContextBudget]] = None,
    ):
        self._lock = threading.RLock()
        self._mode = "auto" if mode == "auto" else "manual"
        self._manual_ctx = manual_ctx_tokens
        self._budget_fn = budget_fn or suggest_context

    # ---- 模式 ----

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    def switch(self, mode: str, manual_ctx_tokens: Optional[int] = None) -> str:
        """一键转换模式：auto <-> manual。

        manual 模式下可一并传入覆盖值；auto 模式忽略 manual_ctx_tokens。
        返回实际生效模式，幂等。
        """
        with self._lock:
            target = "auto" if mode == "auto" else "manual"
            if target == "manual" and manual_ctx_tokens is not None:
                self._manual_ctx = int(manual_ctx_tokens)
            self._mode = target
            return self._mode

    def set_manual_ctx(self, ctx_tokens: int) -> None:
        """设置手动覆盖值（不切换模式）。"""
        with self._lock:
            self._manual_ctx = int(ctx_tokens)

    # ---- 决策 ----

    def resolve(
        self,
        spec: Any = None,
        vram_budget_mb: Optional[float] = None,
        reserve_mb: float = 0.0,
    ) -> ContextResolution:
        """产出当前模式下的上下文设置建议。

        auto 模式需 spec + vram_budget_mb；缺失时返回未就绪（不臆测）。
        """
        with self._lock:
            if self._mode == "manual":
                return ContextResolution(
                    mode="manual",
                    ctx_tokens=self._manual_ctx,
                    source="manual",
                    reason="用户/宿主手动指定",
                )
            if spec is None or vram_budget_mb is None:
                return ContextResolution(
                    mode="auto",
                    ctx_tokens=None,
                    source="",
                    reason="缺少模型条目或显存预算，自动计算未就绪",
                )
            budget = self._budget_fn(
                spec, float(vram_budget_mb), reserve_mb=reserve_mb
            )
            if budget.basis == "unbounded":
                return ContextResolution(
                    mode="auto",
                    ctx_tokens=None,
                    source="unbounded",
                    reason=(
                        "该条目无 KV Cache 维度（非文本解码类），"
                        "上下文长度不受显存约束"
                    ),
                )
            if budget.basis == "no_budget":
                # 权重+工作区+预留就已经吃掉全部预算，连 1 token 的 KV 都放不下。
                # 只报 "余量 -1195.6 MB" 会让人误以为显存坏了，这里把分项列出来，
                # 用户一眼能看出是"预留/工作区过大"还是"模型太大"。
                return ContextResolution(
                    mode="auto",
                    ctx_tokens=0,
                    source="hardware",
                    reason=(
                        "显存预算不足：可用 {} MB − 权重 {} MB − 工作区 {} MB "
                        "− 预留 {} MB = {} MB < 0，KV 无空间".format(
                            round(float(vram_budget_mb), 1),
                            round(budget.weights_mb, 1),
                            round(budget.workspace_mb, 1),
                            round(float(reserve_mb or 0.0), 1),
                            round(budget.headroom_mb, 1),
                        )
                    ),
                )
            return ContextResolution(
                mode="auto",
                ctx_tokens=budget.safe_ctx_tokens,
                source="hardware",
                reason=(
                    "自动计算：max={} safe={} 余量 {} MB".format(
                        budget.max_ctx_tokens,
                        budget.safe_ctx_tokens,
                        round(budget.headroom_mb, 1),
                    )
                ),
            )
