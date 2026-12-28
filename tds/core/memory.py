"""显存预算、水位监控与压力保护。"""
from dataclasses import dataclass

from ..config import TDSConfig


@dataclass
class VramState:
    """某时刻显存快照（由适配层填充真实值）。"""
    total_mb: int
    used_mb: int
    free_mb: int = 0
    fragmentation_mb: int = 0
    # 这份快照是不是「真读到了」。
    # 适配器读不到显存时（无 CUDA、引擎无查询接口、查询抛错）历史上返回全 0
    # 且不加任何标记，上层据此把「没读到」当成「实测 0 MB」写进报表；更要紧的是
    # usage_ratio 恒为 0，等于静默关掉了显存压力保护。故显式记一个可用性标记，
    # 约定：ok=False 时 total_mb/used_mb/free_mb 一律不具实测含义，不得参与统计。
    ok: bool = True

    @property
    def usage_ratio(self) -> float:
        return self.used_mb / self.total_mb if self.total_mb else 0.0

    @property
    def usage_mb(self) -> int:
        """已用显存的别名（历史调用点使用的命名，等价于 used_mb）。

        早期 benchmark/chat 等调用点写成 ``vram.usage_mb``，而字段实名是
        ``used_mb``；由于读取处包在 ``except`` 里，AttributeError 被静默吞掉，
        显存指标长期恒为 0。这里补别名保持两种命名都可用。
        """
        return self.used_mb


class MemoryManager:
    """显存预算与压力保护。"""

    def __init__(self, config: TDSConfig):
        self.cfg = config

    def effective_budget(self) -> int:
        """可用预算 = ``vram_budget_mb``（该字段已是扣预留后的口径）。

        E33 统一口径：``TDSConfig.vram_budget_mb`` 默认 10788 就是
        12288 - reserve_mb(1500)，预留已经扣在里面。早期这里再减一次
        ``reserve_mb``（9288），属于同一笔预留扣两次，与 registry 的
        ``planner.budget_mb`` 一起造成"配置说 10788、实际按 9288 判"的口径分裂。
        """
        return max(0, self.cfg.vram_budget_mb)

    @staticmethod
    def _usable(state) -> bool:
        """快照是否具备实测含义：ok 为真且总容量为正。"""
        if state is None or not getattr(state, "ok", True):
            return False
        return int(getattr(state, "total_mb", 0) or 0) > 0

    def under_pressure(self, state: VramState) -> bool:
        """是否处于显存压力状态。

        读不到快照时返回 True（保守）：此前 usage_ratio 因 total_mb=0 恒为 0，
        直接判成"没压力"，等于把"没读到显存"当成"显存空着"，与不变量 86-1
        不许假成功相悖。未知按有压力处理，宁可少分配也不静默放开。
        """
        if not self._usable(state):
            return True
        return state.usage_ratio >= self.cfg.pressure_ratio

    def can_fit(self, size_mb: float, state: VramState) -> bool:
        """是否还有空间放下指定大小的块（含预留）。快照不可用时不放行。"""
        if not self._usable(state):
            return False
        headroom = state.total_mb - state.used_mb - self.cfg.reserve_mb
        return size_mb <= headroom
