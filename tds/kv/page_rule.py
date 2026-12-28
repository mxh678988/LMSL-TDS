"""九宫页律：KV 页级自主调度规则（E12）。

背景
====
现有分页（``page_manager``）的页级决策是 **域级** 的：紫梅两仪×八卦域序 +
主辅星 + 冷热时间戳。它能回答"该淘汰哪个域"，但回答不了同一域内部
"哪一页更该留"——而一条域段（例如 4 页 = 512 token）内部的价值分布并不均匀：

* 段首页承载前缀复用点（system prompt / 图像条件 / 上下文起点），
  每次续写都从它开始读，会被反复重放；
* 段中页只在预测命中且序列回到该段时才用；
* 段尾页是 **一次性** 的：自回归一旦越过它，除非回退或重放整段，
  否则再也不需要。

LRU / 域序都是把这三类页一视同仁，等于用"域"这一维近似"页价值"这一维。

本模块做的是把「页在段内的位置」这一维补上，并用 E10 的实测成本把
"页价值"直接折算成微秒，让淘汰与预取都按 **价值密度（µs/MB）** 排序，
而不是按近似序数。

设计逻辑（与 TDS 其余模块同源）
==============================
1. **三才定住（天/地/人）**：按 offset 排序、按域分组后，段首为天位、
   段末为人位、其余为地位。位是页的"出身"，不随访问变化。
2. **三档定量（阳/和/阴）**：按价值密度分高/中/低三档。
   三才 × 三档 = **九宫**，每宫给一个动作（镇/守/察/引/舍/逐）。
3. **价值可算**：``value_us = p_use × replay_cost_us``，
   ``replay_cost_us = capacity_tokens × bytes_per_token ÷ 带宽``（E10 实测口径：
   fp16 12288 B/tok、H2D 10.8 GB/s → 128 token 页重放约 145.6 µs）。
   密度再除以页占用的 MB，得到"每 MB 显存换回多少微秒"。
4. **账本自证**：每页/每域累计 hit / replay / saved_us，可导出 top-N 与
   总账，用于判断规则是真省事还是纯添乱（对应 reasoner 的 efficacy 账本）。
5. **旁路零阻塞**：纯函数决策，不碰 torch、不做 IO，任何异常由调用方降级为
   既有策略；默认关闭，``TDS_PAGE_RULE=1`` 或 config 打开才生效。

九宫表
======
=========  ===========  ===========  ===========
位置/档      阳（高）      和（中）      阴（低）
=========  ===========  ===========  ===========
天（段首）    镇（永驻）    守（保活）    察（观望）
地（段中）    引（预取）    守（保活）    舍（先淘汰）
人（段尾）    守（保活）    舍（次淘汰）   逐（最先淘汰）
=========  ===========  ===========  ===========

淘汰优先级：逐 > 舍(人) > 察 > 舍(地) > 守 > 引 > 镇；同宫内按真实访问时间
（``hard_step``）与访问计数升序，保证"同样没用"时先杀更冷的那一页。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "PageRuleConfig",
    "PageView",
    "PageRuleDecision",
    "PageRuleEngine",
    "GONG_ZHEN",
    "GONG_SHOU",
    "GONG_CHA",
    "GONG_YIN",
    "GONG_SHE",
    "GONG_ZHU",
    "ROLE_TIAN",
    "ROLE_DI",
    "ROLE_REN",
    "get_page_rule_engine",
    "reset_page_rule_engine",
]

# ---- 三才位 ----
ROLE_TIAN = "tian"   # 天位：段首页（前缀复用点）
ROLE_DI = "di"       # 地位：段中页
ROLE_REN = "ren"     # 人位：段尾页（一次性）

# ---- 九宫动作 ----
GONG_ZHEN = "zhen"   # 镇：永驻，不参与普通淘汰
GONG_SHOU = "shou"   # 守：保活，预算紧张时才动
GONG_CHA = "cha"     # 察：观望，可淘汰但留一手
GONG_YIN = "yin"     # 引：预取，值得从 RAM 换回显存
GONG_SHE = "she"     # 舍：优先淘汰
GONG_ZHU = "zhu"     # 逐：最先淘汰

# 宫 → 淘汰优先级（越小越先杀）
_EVICT_RANK: Dict[str, int] = {
    GONG_ZHU: 0,
    GONG_SHE: 1,
    GONG_CHA: 2,
    GONG_SHOU: 3,
    GONG_YIN: 4,
    GONG_ZHEN: 9,
}

# 宫 → 是否值得预取（RAM → VRAM）
# 镇宫（已在 VRAM 的守卫页）与守/引的区别：decide 只为守、引两宫生成
# 预取候选（镇宫只 keep），故候选集合必须与 decide 逐字同源，否则热路径
# 的轻量排名会多出镇宫页，造成新旧口径不等价。
_PREFETCH_CAND = {GONG_SHOU, GONG_YIN}
_PREFETCHABLE = _PREFETCH_CAND

# 九宫表：位 × 档 → 宫
_GONG_TABLE: Dict[str, Tuple[str, str, str]] = {
    #             阳(高)     和(中)     阴(低)
    ROLE_TIAN: (GONG_ZHEN, GONG_SHOU, GONG_CHA),
    ROLE_DI:   (GONG_YIN,  GONG_SHOU, GONG_SHE),
    ROLE_REN:  (GONG_SHOU, GONG_SHE,  GONG_ZHU),
}

_TIER_YANG, _TIER_HE, _TIER_YIN = 0, 1, 2

# 成本折算的标称页大小（与 page_manager 默认页大小一致）
_DEFAULT_PAGE_TOKENS = 128


@dataclass(slots=True)
class PageRuleConfig:
    """九宫页律配置。

    成本口径默认取 E10 实测值（RTX 3060 12GB / Qwen2.5-0.5B / fp16），
    真实部署应由调用方传入实测的 ``bytes_per_token`` 与带宽。
    """

    enabled: bool = False
    bytes_per_token: int = 12288          # E10：fp16 KV = 12288 B/token
    h2d_gb_per_s: float = 10.8            # E10：H2D 有效带宽
    # 三才先验的使用概率
    p_head: float = 0.60                  # 段首：前缀复用
    p_body_pred: float = 1.00             # 段中 × 预测置信
    p_body_unpred: float = 0.15           # 段中（未命中预测域）
    p_tail: float = 0.05                  # 段尾：一次性
    active_bonus: float = 0.50            # 当前活跃域加成
    # 价值密度阈值（µs / MB）
    hi_density: float = 40.0
    lo_density: float = 12.0
    prefetch_cap_pages: int = 64          # 单次决策最多给出的预取页数
    audit_pages: int = 4096               # 账本最多记录的页数
    audit_domains: int = 64               # 账本最多记录的域数


@dataclass(frozen=True, slots=True)
class PageView:
    """页的只读快照（由调用方从 PageTable 投影，避免本模块依赖 torch）。"""

    page_id: str
    domain: str
    offset: int
    capacity_tokens: int
    nbytes: int
    in_vram: bool = True
    hard_step: int = 0
    access_count: int = 0


@dataclass(slots=True)
class PageRuleDecision:
    """一次页级决策的结论（全部字段可审计、可直接打印）。"""

    ready: bool = False
    reason: str = ""
    gong: Dict[str, str] = field(default_factory=dict)         # page_id → 宫
    role: Dict[str, str] = field(default_factory=dict)         # page_id → 位
    density: Dict[str, float] = field(default_factory=dict)    # page_id → µs/MB
    value_us: Dict[str, float] = field(default_factory=dict)   # page_id → 价值(µs)
    evict_order: List[str] = field(default_factory=list)       # 建议淘汰顺序
    prefetch: List[str] = field(default_factory=list)          # 建议预取（RAM 中）
    keep: List[str] = field(default_factory=list)              # 建议保活
    replay_cost_us: float = 0.0                                # 单页重放成本
    pred_domain: Optional[str] = None
    confidence: float = 0.0

    def gong_of(self, page_id: str) -> Optional[str]:
        return self.gong.get(page_id)

    def summary(self) -> Dict[str, Any]:
        """压缩成一行可打印结论（日志/审计用）。"""
        hist: Dict[str, int] = {}
        for g in self.gong.values():
            hist[g] = hist.get(g, 0) + 1
        return {
            "ready": self.ready,
            "pred": self.pred_domain,
            "conf": round(self.confidence, 3),
            "pages": len(self.gong),
            "gong": hist,
            "evict": len(self.evict_order),
            "prefetch": len(self.prefetch),
            "replay_us": round(self.replay_cost_us, 2),
            "reason": self.reason,
        }


class PageRuleEngine:
    """九宫页律引擎：页位判定 + 价值量化 + 九宫定策 + 账本。"""

    def __init__(self, config: Optional[PageRuleConfig] = None) -> None:
        self.cfg = config or PageRuleConfig()
        self._decisions = 0
        self._hits = 0
        self._replays = 0
        self._evicted = 0
        self._prefetched = 0
        self._saved_us = 0.0
        self._wasted_us = 0.0
        self._page_hits: Dict[str, int] = {}
        self._page_replays: Dict[str, int] = {}
        self._page_saved: Dict[str, float] = {}
        self._domain_hits: Dict[str, int] = {}
        # 上一轮给出的决策，用于事后核销（预取是否被真的用上）
        self._last_decision: Optional[PageRuleDecision] = None
        self._last_prefetch: List[str] = []
        self._last_prefetch_step = -1

    # ---- 成本口径 ----

    @property
    def replay_cost_us(self) -> float:
        """标称页（128 token）重放成本（µs）：把一页 KV 从 RAM 搬回显存的时间。"""
        return self.page_replay_cost_us(_DEFAULT_PAGE_TOKENS)

    def page_replay_cost_us(self, capacity_tokens: int) -> float:
        bps = max(1e-9, float(self.cfg.h2d_gb_per_s) * 1e9)
        return float(capacity_tokens) * float(self.cfg.bytes_per_token) / bps * 1e6

    # ---- 主入口 ----

    def decide(
        self,
        pages: Sequence[PageView],
        *,
        step: int = 0,
        active_domain: Optional[str] = None,
        pred_domain: Optional[str] = None,
        confidence: float = 0.0,
        ready: bool = False,
        cap_pages: Optional[int] = None,
    ) -> PageRuleDecision:
        """给出一次页级决策。

        pages: 同一层页表的页快照（VRAM + RAM 均可传入，按 in_vram 区分）。
        决策只读快照，不改任何页状态。
        """
        if not self.cfg.enabled or not pages:
            return PageRuleDecision(ready=False, reason="disabled" if not self.cfg.enabled else "empty")

        self._decisions += 1
        conf = max(0.0, min(1.0, float(confidence or 0.0)))
        pred = pred_domain if ready else None
        roles = self._assign_roles(pages)
        out = PageRuleDecision(
            ready=True, pred_domain=pred, confidence=conf,
            replay_cost_us=self.replay_cost_us,
        )

        prefetch_cap = int(cap_pages if cap_pages is not None else self.cfg.prefetch_cap_pages)
        candidates: List[Tuple[float, str, int, int]] = []  # (密度, pid, hard_step, access)

        for p in pages:
            role = roles.get(p.page_id, ROLE_DI)
            p_use = self._use_prob(role, p.domain, pred, conf, active_domain)
            cost_us = self.page_replay_cost_us(p.capacity_tokens)
            value = p_use * cost_us
            mb = max(1e-6, float(p.nbytes) / (1024.0 * 1024.0))
            density = value / mb
            gong = self._gong(role, density)

            out.role[p.page_id] = role
            out.gong[p.page_id] = gong
            out.value_us[p.page_id] = round(value, 3)
            out.density[p.page_id] = round(density, 3)

            if gong == GONG_ZHEN:
                out.keep.append(p.page_id)
            elif gong in (GONG_SHOU, GONG_YIN):
                out.keep.append(p.page_id)
                if not p.in_vram and gong in _PREFETCH_CAND:
                    candidates.append((-density, p.page_id, p.hard_step, p.access_count))
            if gong in (GONG_ZHU,):
                out.evict_order.append(p.page_id)

        # 预取：按密度降序，限量
        candidates.sort()
        out.prefetch = [c[1] for c in candidates[:max(0, prefetch_cap)]]

        # 淘汰顺序：宫优先级 → 真实访问时间 → 访问计数（全页参与，含 VRAM 内页）
        hard = {p.page_id: p.hard_step for p in pages}
        access = {p.page_id: p.access_count for p in pages}
        out.evict_order = sorted(
            (p.page_id for p in pages),
            key=lambda pid: (
                _EVICT_RANK.get(out.gong.get(pid, GONG_SHE), 5),
                hard.get(pid, 0),
                access.get(pid, 0),
            ),
        )

        out.reason = "pred={} conf={:.2f} pages={} 镇/守/引={} 淘汰候选={}".format(
            pred or "-", conf, len(pages), len(out.keep), len(out.evict_order))

        self._last_decision = out
        self._last_prefetch = list(out.prefetch)
        self._last_prefetch_step = step
        return out

    def gong_map(
        self,
        pages: Sequence[PageView],
        *,
        active_domain: Optional[str] = None,
        pred_domain: Optional[str] = None,
        confidence: float = 0.0,
        ready: bool = False,
    ) -> Dict[str, str]:
        """结构段：只算 page_id → 宫（E9-4 淘汰序缓存用）。

        与 decide 的 out.gong 逐字同源：三才定位 → 使用概率 → 重放成本 →
        价值密度 → 宫。差别只有两点，都不影响宫的取值：
        ① 不写 role / value_us / density 诊断字典（decide 里存的是 round 后
        的值，而宫判定用的是 round 前的密度，故跳过 round 不改变宫）；
        ② 不生成预取候选、不做淘汰排序（那两件事依赖 in_vram / hard_step /
        access_count，属层内易变量）。

        因此返回值只依赖（页结构、活跃域、预测证据、配置阈值），与层内易变量
        无关，可跨步、跨层复用：淘汰路径每层只需按本层 in_vram 过滤后取宫序
        最小者，不必每步重算一遍全表密度。
        """
        if not self.cfg.enabled or not pages:
            return {}
        conf = max(0.0, min(1.0, float(confidence or 0.0)))
        pred = pred_domain if ready else None
        roles = self._assign_roles(pages)
        gong: Dict[str, str] = {}
        for p in pages:
            role = roles.get(p.page_id, ROLE_DI)
            cost_us = self.page_replay_cost_us(p.capacity_tokens)
            value = self._use_prob(role, p.domain, pred, conf, active_domain) * cost_us
            mb = max(1e-6, float(p.nbytes) / (1024.0 * 1024.0))
            gong[p.page_id] = self._gong(role, value / mb)
        # 与 decide 同口径记一次页律裁决：E9-4 起淘汰路径改走 gong_map，
        # 若不计入，stats 里的 decisions 会归零，外部观测会误判页律未生效。
        self._decisions += 1
        return gong

    def prefetch_rank(
        self,
        pages: Sequence[PageView],
        *,
        active_domain: Optional[str] = None,
        pred_domain: Optional[str] = None,
        confidence: float = 0.0,
        ready: bool = False,
    ) -> List[int]:
        """按价值密度降序给出「可预取页的 offset 序列」（E9-3 热路径轻量口径）。

        与 decide 的 out.prefetch 同源同序：同为保证 _PREFETCHABLE 宫的页按
        密度降序。差别只有一处 —— 本方法**不按 in_vram 过滤**，而是把排名
        整体返回，由调用方按本层 RAM 页过滤后取前 cap。

        这样拆分的依据：密度 = 使用概率 × 重放成本 / 字节数，三项都只依赖
        （位、域、预测证据、页容量），层间完全一致；层间真正不同的只有
        in_vram / hard_step / access_count。原实现在 24 层里各算一遍全表密度，
        实测量 18.3us/层、0.44ms/步（占 prepare 17%），其中层间重复部分占大头。
        排名按步缓存后，逐层只付一次「查 in_vram + 取前 cap」的线性过滤。
        """
        if not self.cfg.enabled or not pages:
            return []
        conf = max(0.0, min(1.0, float(confidence or 0.0)))
        pred = pred_domain if ready else None
        roles = self._assign_roles(pages)
        ranked: List[Tuple[float, str, int]] = []
        for p in pages:
            role = roles.get(p.page_id, ROLE_DI)
            cost_us = self.page_replay_cost_us(p.capacity_tokens)
            value = self._use_prob(role, p.domain, pred, conf, active_domain) * cost_us
            mb = max(1e-6, float(p.nbytes) / (1024.0 * 1024.0))
            density = value / mb
            if self._gong(role, density) not in _PREFETCH_CAND:
                continue
            # 与 decide 的 candidates.sort() 同序：(-density, page_id, hard_step, access)
            ranked.append((-density, p.page_id, p.offset))
        ranked.sort()
        return [item[2] for item in ranked]

    # ---- 位 / 档 / 宫 ----

    def _assign_roles(self, pages: Sequence[PageView]) -> Dict[str, str]:
        """三才定位：按域分组、组内按 offset 排序，首=天、末=人、中=地。

        跨域混排时以域为段界；单页段归天（前缀价值优先于一次性）。
        """
        roles: Dict[str, str] = {}
        by_domain: Dict[str, List[PageView]] = {}
        for p in pages:
            by_domain.setdefault(p.domain or "qita", []).append(p)
        for group in by_domain.values():
            group = sorted(group, key=lambda x: x.offset)
            n = len(group)
            if n == 1:
                roles[group[0].page_id] = ROLE_TIAN
                continue
            roles[group[0].page_id] = ROLE_TIAN
            roles[group[-1].page_id] = ROLE_REN
            for p in group[1:-1]:
                roles[p.page_id] = ROLE_DI
        return roles

    def _use_prob(
        self,
        role: str,
        domain: str,
        pred: Optional[str],
        conf: float,
        active: Optional[str],
    ) -> float:
        """三才使用概率：位先验 × 预测证据，再叠加活跃域加成。"""
        if role == ROLE_TIAN:
            p = self.cfg.p_head
        elif role == ROLE_REN:
            p = self.cfg.p_tail
        else:
            if pred and domain == pred:
                p = self.cfg.p_body_pred * conf
            elif domain == (active or ""):
                # 当前活跃域的中段页：本步之后仍在同一段内续写的概率不低
                p = max(self.cfg.p_body_unpred, self.cfg.p_body_pred * conf * 0.6)
            else:
                p = self.cfg.p_body_unpred
        if active and domain == active:
            p *= 1.0 + self.cfg.active_bonus
        return max(0.0, min(1.0, p))

    def _gong(self, role: str, density: float) -> str:
        if density >= self.cfg.hi_density:
            tier = _TIER_YANG
        elif density >= self.cfg.lo_density:
            tier = _TIER_HE
        else:
            tier = _TIER_YIN
        return _GONG_TABLE.get(role, _GONG_TABLE[ROLE_DI])[tier]

    # ---- 账本 ----

    def note_hit(self, page_id: str) -> None:
        """记一次页真实访问（命中驻留页）。"""
        self._hits += 1
        if len(self._page_hits) < self.cfg.audit_pages or page_id in self._page_hits:
            self._page_hits[page_id] = self._page_hits.get(page_id, 0) + 1
        dom = self._domain_of(page_id)
        self._domain_hits[dom] = self._domain_hits.get(dom, 0) + 1

    def note_replay(self, page_id: str, capacity_tokens: int = 0) -> None:
        """记一次 RAM → VRAM 重放（有成本、也可能是白搬）。"""
        self._replays += 1
        if len(self._page_replays) < self.cfg.audit_pages or page_id in self._page_replays:
            self._page_replays[page_id] = self._page_replays.get(page_id, 0) + 1
        if capacity_tokens:
            cost = self.page_replay_cost_us(capacity_tokens)
            self._saved_us += cost
            if len(self._page_saved) < self.cfg.audit_pages or page_id in self._page_saved:
                self._page_saved[page_id] = self._page_saved.get(page_id, 0.0) + cost
            if page_id not in self._last_prefetch:
                self._wasted_us += cost

    def note_evict(self, n: int = 1) -> None:
        self._evicted += n

    def note_prefetch(self, n: int = 1) -> None:
        self._prefetched += n

    @staticmethod
    def _domain_of(page_id: str) -> str:
        # page_id 形如 layer12_p3：域信息不在 id 内，账本按 id 前缀统计即可
        return page_id.split("_p", 1)[0]

    def top_pages(self, by: str = "saved", n: int = 10) -> List[Tuple[str, float]]:
        if by == "hits":
            src: Dict[str, float] = {k: float(v) for k, v in self._page_hits.items()}
        elif by == "replays":
            src = {k: float(v) for k, v in self._page_replays.items()}
        else:
            src = dict(self._page_saved)
        return sorted(src.items(), key=lambda kv: -kv[1])[:max(1, n)]

    def stats(self) -> Dict[str, Any]:
        eff = (self._saved_us - self._wasted_us)
        return {
            "enabled": self.cfg.enabled,
            "decisions": self._decisions,
            "hits": self._hits,
            "replays": self._replays,
            "prefetched": self._prefetched,
            "evicted": self._evicted,
            "saved_us": round(self._saved_us, 1),
            "wasted_us": round(self._wasted_us, 1),
            "net_us": round(eff, 1),
            "replay_cost_us": round(self.replay_cost_us, 2),
            "prefetch_precision": round(
                (self._saved_us / (self._saved_us + self._wasted_us)), 4
            ) if (self._saved_us + self._wasted_us) > 0 else None,
            "top_pages": self.top_pages("saved", 5),
            "last": self._last_decision.summary() if self._last_decision else None,
        }

    def reset(self) -> None:
        self.__init__(self.cfg)  # type: ignore[misc]


# ---- 单例 ----

_ENGINE: Optional[PageRuleEngine] = None


def get_page_rule_engine(config: Optional[PageRuleConfig] = None) -> PageRuleEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = PageRuleEngine(config)
    elif config is not None:
        _ENGINE.cfg = config
    return _ENGINE


def reset_page_rule_engine() -> None:
    global _ENGINE
    _ENGINE = None
    # E9-4：引擎重建意味着阈值/先验可能已改，淘汰路径的宫位缓存必须同时失效。
    # 深键只比较配置数值，cfg 对象级替换在数值相同时无法被发现，故在此显式清空。
    try:
        from tds.kv import page_manager as _pm

        _pm._PAGE_RULE_GONG.update({"sig": None, "key": None, "ok": False,
                                    "step": -1, "struct": None})
    except Exception:  # noqa: BLE001 - 清缓存失败不得影响引擎重置
        pass
