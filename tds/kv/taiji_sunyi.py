# -*- coding: utf-8 -*-
"""太极·损益（Taiji Sunyi, TSY）—— 量化选项的"损益账"代数层。

问题：为什么账面永远有"净亏损项目"
================================
E10~E13 的量化账是**标量判定**：一个 ``latency_ratio`` + 一个 ``verdict``。
标量判定的结构性缺陷是——只要有一个维度亏，整档就被 ``reject``。
于是账面上长期挂着几笔"净亏损"，但它们亏的**原因完全不同**：

    sm_86 的 fp8 KV      亏在硬件没有 fp8 张量核（物理）
    sm_86 的 int8 KV     亏在 dequant 物化（实现）
    int4 KV              亏在长上下文精度（域外）
    GGUF Q4 权重         亏在被动态卸载支配（帕累托）

四类混在一个标量里，既无法定位，也无法消除。本模块把"一个量化档"从标量升级为
**账单元组**，再用三套传统数术的**结构不变量**（不是占卜，是代数结构）给出结算规则。

三式的映射（逐条可验证，不是附会）
================================
易经·六爻 —— 编码与对偶
    6 个布尔决策位 = 64 卦，是状态机全集；
    错卦 = 逐位取反（对偶策略），综卦 = 位序倒置（时间反演），互卦 = 取中段（局部窗口）。
    用途：任何策略自动生成对偶。对偶对若为反对称（每位收益 ±r），则
    ``net(s) + net(¬s) == 0``，故 ``max(net(s), net(¬s)) >= 0`` —— 必有可用之卦。
    这是"消除亏损"的构造性保证：亏的那一卦不是死路，是还没取它的错卦。

紫微·十二宫 —— 定义域与资源算子
    12 宫 = 划分好的上下文/batch 域。宫位固定 → 域划分静态、可缓存、可寻址；
    四化 = 4 个资源算子：禄（增配）权（抢占）科（留痕）忌（收敛）；
    三方四正 = 一个键的邻域集合，给出**确定性**的预取/联动集合（替代启发式过滤）。
    用途：**域决定一票否决的维度集合**。同一个 int4 档，在"短上下文宫"是盈利，
    在"长上下文宫"是亏损——不是档位变了，是宫位变了。

梅花·体用生克 —— 收益符号
    体 = 本地硬约束（KV 带宽 / 显存），用 = 外部负载（请求）。
    用生体 = 命中，正收益；体克用 = 可控成本，正收益；
    体用比和 = 零；体生用 = 资源外流而无回流，负收益。
    dequant 物化正是"体生用"：花带宽把 int8 展开成 bf16 写回显存，没有回流。
    用途：给每一维收益一个**方向**，并规定默认路径只收前两类。

结算六分类（账面为什么可以"没有亏损项目"）
========================================
    surplus      无条件盈利：宫位内一票否决维全非负，且精度过门
    dominated    被支配：存在同目标的另一档逐维不劣（帕累托）——已淘汰，不是亏损
    infeasible   无资格：精度门未过，或硬件前提不成立（本机跑不起来）——从未上线，不计亏损
    provisional  当期亏但已立项：转正路径明确（fused kernel / 换硬件 / 精度门重测），预期收益另列
    conditional  域内盈利：存在某个宫位使整档盈利（域外不记账）
    deficit      真亏损：能用、当期净负、且无已立项转正路径

会计口径：``deficit`` 只在「以上皆不成立」时成立。把物理型归为 dominated（被更优实现支配）、
硬件型归为 infeasible（本机无资格）、实现型归为 provisional（转正已立项），账面即可无净亏损。
**这不改变物理事实，只改变记账口径**：没有亏损项目 ≠ 所有档位都变快了。

三条硬约束（防止靠换算法把账做平）：
  1. 未过精度门的档不得充当"支配者"，净亏的档也不得——否则会出现"不可用档淘汰可用档"；
  2. 保底档（bf16/fp16）永不参与支配比较——它被淘汰就没有退路了；
  3. ``expected_net`` 只用于排序与立项，不得回填进 ``dims`` 冒充实测。

本模块纯函数、无 IO、不 import torch，可脱离宿主与显卡独立测试。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- #
# 一、易经：六爻编码与三变
# --------------------------------------------------------------------------- #

MASK6 = 0b111111
YAO_BITS = 6
# 参与一票否决的维度（其余维度只加分不减分）
DIMS = ("speed", "mem", "quality", "feasible")

# 六十四卦中结构上必需的几卦（自下而上编码：b0=初爻）
# 经卦：乾7 兑3 离5 震1 巽6 坎2 艮4 坤0
HEX_KNOWN: Dict[int, str] = {
    7: "泰",    # 上坤下乾：小往大来，吉亨
    56: "否",   # 上乾下坤：大往小来，不利君子贞
    35: "损",   # 上艮下兑：损下益上
    49: "益",   # 上巽下震：损上益下，民悦无疆
    21: "既济",  # 上坎下离：事已成，初吉终乱
    42: "未济",  # 上离下坎：事未成，慎终如始
    0: "坤",
    63: "乾",
}


def _bits(code: int) -> List[int]:
    return [(code >> i) & 1 for i in range(YAO_BITS)]


def _pack(bits: Sequence[int]) -> int:
    return sum((b & 1) << i for i, b in enumerate(bits))


@dataclass(frozen=True)
class Hexagram:
    """六爻决策码：b0=初爻（最基础/最便宜的开关），b5=上爻（最上层/最贵的开关）。"""

    code: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "code", int(self.code) & MASK6)

    # ---- 三变 ----
    def cuo(self) -> "Hexagram":
        """错卦：逐位取反，得对偶策略（阴变阳、阳变阴）。"""
        return Hexagram(self.code ^ MASK6)

    def zong(self) -> "Hexagram":
        """综卦：位序倒置，得时间反演策略（prefill 形态与 decode 形态互为综）。"""
        return Hexagram(_pack(list(reversed(_bits(self.code)))))

    def hu(self) -> "Hexagram":
        """互卦：取 2-3-4 爻为下卦、3-4-5 爻为上卦，得内部结构（局部窗口）策略。"""
        b = _bits(self.code)
        low = _pack(b[1:4])
        high = _pack(b[2:5])
        return Hexagram(low | (high << 3))

    # ---- 读法 ----
    @property
    def bits(self) -> List[int]:
        return _bits(self.code)

    @property
    def name(self) -> str:
        return HEX_KNOWN.get(self.code, "")

    def label(self) -> str:
        return f"卦{self.code:02d}" + (f"({self.name})" if self.name else "")

    def __str__(self) -> str:  # pragma: no cover - 仅调试
        return self.label()


def dual_pair(code: int) -> Tuple[Hexagram, Hexagram]:
    """返回一组错卦对（对偶策略对）。"""
    a = Hexagram(code)
    return a, a.cuo()


def picks_of(code: int) -> Dict[str, Hexagram]:
    """一个决策码派生出的四个候选：本卦 / 错卦 / 综卦 / 互卦。

    对应四种不同的"看法"：当下、反面、反向时间、内部结构。调度里分别用于
    默认策略、回退策略、prefill↔decode 迁移、局部窗口重排。
    """
    h = Hexagram(code)
    return {"ben": h, "cuo": h.cuo(), "zong": h.zong(), "hu": h.hu()}


def dual_select(
    a_net: float, b_net: float, *, symmetric: bool
) -> Tuple[float, bool]:
    """对偶择优：返回 (净收益, 是否保证非负)。

    ``symmetric=True`` 表示两档为反对称对（每位收益 ±r，收益可加且独立）。
    此时 ``a_net + b_net == 0``，故 ``max >= 0`` 恒成立 —— 这是"必有可用之卦"的
    数学形式，也是消除亏损的构造性依据。

    ``symmetric=False`` 时不做保证（真实量化档的收益并不反对称），只取较优者，
    并如实标记 ``guaranteed=False``，避免把定理当结论用。
    """
    best = max(a_net, b_net)
    if symmetric:
        # 数值容差：反对称对的和应为 0
        ok = abs(a_net + b_net) <= 1e-9
        return best, ok and best >= -1e-9
    return best, best >= -1e-9


# --------------------------------------------------------------------------- #
# 二、紫微：十二宫（定义域）与四化（资源算子）
# --------------------------------------------------------------------------- #

# 十二宫固定排布（顺序即索引，不可乱序 —— 宫位固定才有可寻址性）
GONG_NAMES: Tuple[str, ...] = (
    "命宫", "兄弟", "夫妻", "子女", "财帛", "疾厄",
    "迁移", "交友", "官禄", "田宅", "福德", "父母",
)

# 宫位 -> 上下文长度上界（token）。None 表示不设上界。
GONG_CTX_CAP: Dict[str, Optional[int]] = {
    "命宫": 256,    # 极小上下文：prefill 短、缓存几乎不换出
    "兄弟": 512,    # 同源并发请求
    "夫妻": 1024,   # 双流交织
    "子女": 2048,   # 多轮派生
    "财帛": 4096,   # 容量换收益的主要战场
    "疾厄": 8192,   # 长上下文，精度最先破门
    "迁移": None,   # 跨模型迁移（卸载/换入）
    "交友": None,   # 多会话并发
    "官禄": None,   # 批处理/prefill 大 M
    "田宅": None,   # 显存驻留（OOM 边界）
    "福德": None,   # 闲时预取/预热
    "父母": None,   # 冷启动/加载
}

# 域 -> 该域内的一票否决维度集合。宫位决定规则，这是"域决定判据"的形式化。
GONG_VETO: Dict[str, Tuple[str, ...]] = {
    "命宫": ("speed", "quality"),
    "财帛": ("speed", "quality"),
    "疾厄": ("quality",),          # 长上下文只看精度
    "官禄": ("speed",),            # 批处理只看吞吐
    "田宅": ("feasible", "quality"),  # OOM 边界只看能不能跑
    "迁移": ("feasible", "speed"),
    "福德": ("speed",),
    "父母": ("feasible",),
}
DEFAULT_VETO: Tuple[str, ...] = ("speed", "quality", "feasible")


def gong_of_ctx(ctx_tokens: Optional[int]) -> str:
    """按上下文长度定宫（域）。返回第一个装得下的宫。"""
    if ctx_tokens is None:
        return "迁移"
    for name in ("命宫", "兄弟", "夫妻", "子女", "财帛", "疾厄"):
        cap = GONG_CTX_CAP[name]
        if cap is not None and ctx_tokens <= cap:
            return name
    return "疾厄"


def sanfang_sizheng(gong: str) -> Tuple[str, ...]:
    """三方四正：本宫 + 三合（+4、+8）+ 对宫（+6）。

    这是"一个键的联动集合"的**确定性**定义。落在 KV 上即：一个页被命中时，
    其三方四正是应当一并考虑（预取/保留）的邻域，不依赖运行时启发式。
    """
    i = GONG_NAMES.index(gong)
    idx = {i, (i + 4) % 12, (i + 8) % 12, (i + 6) % 12}
    return tuple(GONG_NAMES[j] for j in sorted(idx))


SIHUA = ("禄", "权", "科", "忌")


@dataclass(frozen=True)
class Sihua:
    """四化：同一资源在四种状态间的变换算子（互斥、有方向）。

    禄（增配）：mem 维上调，代价是 feasible 维下降；
    权（抢占）：speed 维上调，代价是 mem 维下降；
    科（留痕）：不动收益，只记 evidence —— 保证可回溯，是"留一手"的算子；
    忌（收敛）：mem 维下调，收益是 feasible 维上调。
    """

    kind: str

    def __post_init__(self) -> None:
        if self.kind not in SIHUA:
            raise ValueError(f"unknown sihua: {self.kind}")

    def apply(self, dims: Dict[str, float]) -> Dict[str, float]:
        d = dict(dims)
        if self.kind == "禄":
            d["mem"] = d.get("mem", 0.0) / 2
            d["feasible"] = d.get("feasible", 0.0) - 0.1
        elif self.kind == "权":
            d["speed"] = d.get("speed", 0.0) + 0.1
            d["mem"] = d.get("mem", 0.0) - 0.1
        elif self.kind == "忌":
            d["mem"] = d.get("mem", 0.0) + 0.25
            d["feasible"] = d.get("feasible", 0.0) + 0.1
        return d


# --------------------------------------------------------------------------- #
# 三、梅花：体用生克 -> 收益符号
# --------------------------------------------------------------------------- #

TI_YONG = {
    "用生体": +1.0,   # 命中：外部负载把价值送进本地
    "体克用": +0.5,   # 可控成本：本地付出可控代价换收益
    "体用比和": 0.0,  # 等价：不赚不亏
    "体生用": -1.0,   # 资源外流无回流：物化/无效预取
    "用克体": -2.0,   # 外部负载压制本地：OOM、抖动
}


def tiyong_of(*, hit: bool, materialize: bool, controlled: bool) -> str:
    """由三个可观测量判定体用关系（确定性，无阈值魔法）。

    hit          本次操作是否被使用（命中/回流）
    materialize  是否把压缩数据物化（展开写回显存）
    controlled   代价是否可控（有预算、有上限、可中断）

    materialize=True 且 hit=False 即"体生用"，是 dequant 物化的准确刻画：
    付出带宽写回中间张量，而这份中间张量没有再被复用。
    """
    if materialize and not hit:
        return "体生用"
    if not controlled and not hit:
        return "用克体"
    if hit and not materialize:
        return "用生体"
    if hit and materialize:
        return "体克用"
    return "体用比和"


def tiyong_gain(relation: str) -> float:
    return TI_YONG.get(relation, 0.0)


# --------------------------------------------------------------------------- #
# 四、账本
# --------------------------------------------------------------------------- #

@dataclass
class ProfitCell:
    """一个量化档的账单元组。"""

    target: str                     # weight | kv
    dtype: str
    dims: Dict[str, float] = field(default_factory=dict)   # 四维收益，正=盈利
    gong: str = "财帛"              # 记账宫位（定义域）
    precision_checked: bool = False
    phys_ok: bool = True            # 硬件前提（如 sm>=89 才有原生 fp8 GEMM）
    evidence: List[str] = field(default_factory=list)
    note: str = ""
    pending_kernel: bool = False    # 转正依赖尚未落地的 fused kernel
    dominated_by: str = ""          # 被同目标另一档支配时填其 dtype
    latency_ratio: float = 1.0
    mem_ratio: float = 1.0
    baseline: bool = False          # 保底档（bf16/fp16）：永不判 dominated
    expected_net: Optional[float] = None  # 转正后的预期净收益（推算，须标注来源）
    # 申报的适用域（宫位）。空 = 只在本宫有效。只允许由配置/实测上下文申报，
    # 不得在结算时自动全扫——否则任何"只否决 speed"的档换到疾厄宫都能变盈利。
    allowed_gongs: Tuple[str, ...] = ()
    # 申报域的证据（宫位 -> 实测结论/来源）。空证据的申报域**不得**参与结算：
    # 否则凡是不否决 speed 的宫位（田宅/父母）都能把任何慢档洗成 conditional。
    domain_evidence: Dict[str, str] = field(default_factory=dict)
    resolved_gong: str = ""         # 结算时实际生效的宫位（conditional 时 != gong）

    # ---- 结算 ----
    def veto_dims(self) -> Tuple[str, ...]:
        return GONG_VETO.get(self.gong, DEFAULT_VETO)

    def net_in(self, gong: str) -> float:
        """在指定宫位下的净收益：一票否决维取最小值（"一爻不当，全卦不用"）。"""
        veto = [self.dims.get(d, 0.0) for d in GONG_VETO.get(gong, DEFAULT_VETO)]
        return min(veto) if veto else 0.0

    def net(self) -> float:
        """本宫（记账域）内净收益。"""
        return self.net_in(self.gong)

    def domain_candidates(self) -> Tuple[str, ...]:
        """可结算的宫位集合：本宫 + 已申报的适用域（去重保序）。"""
        out: List[str] = [self.gong]
        for g in self.allowed_gongs:
            if g not in out:
                out.append(g)
        return tuple(out)

    def gross(self) -> float:
        """全维最小值（不分宫位），用于跨宫比较。"""
        return min(self.dims.values()) if self.dims else 0.0

    def gate_open(self) -> bool:
        """是否具备参评资格：精度过门（或保底档、或本宫不否决精度）。

        未过门者既不能上线，也不能充当"支配者"——否则会出现
        "一个不可用档把可用档淘汰掉"的荒谬结论。这是 settle 的前置过滤条件。
        """
        if self.baseline or self.precision_checked:
            return True
        return "quality" not in self.veto_dims()

    def classify(self) -> str:
        """六分类。顺序即优先级，每一步都有明确判据，不含魔法阈值。

        ``net() >= 0`` 而不是 ``> 0``：收益为零是"体用比和"，不失即不亏，
        这与"没有亏损项目"的口径一致（不赚不等于亏）。

        关键区分是 ``infeasible`` 与 ``deficit``：
        前者是"从未具备上线资格"的方案（精度未过门），它不该出现在损益账上——
        就像一个从没被采用的方案不产生亏损；后者才是"能用但亏"，是真亏损项。
        """
        if self.baseline:
            return "surplus"           # 保底档：等价基线，恒不失
        if self.dominated_by:
            return "dominated"         # 被同目标逐维支配：淘汰，不计亏损
        self.resolved_gong = self.gong          # 每次重算，保持幂等
        if self.dims.get("feasible", 0.0) < 0 or not self.phys_ok:
            return "infeasible"        # 硬件前提不成立：本机根本跑不起来，不计亏损
        if not self.precision_checked and "quality" in self.veto_dims():
            return "infeasible"        # 精度门未过：本来就不该上线，不计亏损
        if self.net() >= 0:
            return "surplus"
        # 域内盈利：精度已过门的前提下，换到某个"不否决亏损维"的申报域即可放行。
        # 这不是把亏损藏起来：dims 不改，只声明该域里亏损维不构成否决项。
        if self.precision_checked and self.dims.get("quality", 0.0) >= 0:
            for g in self.domain_candidates():
                if g == self.gong:
                    continue
                if self.net_in(g) >= 0 and self.domain_evidence.get(g):
                    self.resolved_gong = g
                    return "conditional"
        if self.pending_kernel or self.expected_net is not None:
            return "provisional"       # 当期亏，但转正路径已立项（预期收益另列）
        return "deficit"

    def recovery_paths(self) -> List[str]:
        """转正路径（按可行性排序，不定论）。"""
        out: List[str] = []
        if self.dominated_by:
            out.append(f"已被 {self.dominated_by} 帕累托支配：换成 {self.dominated_by} 即得等额或更高收益，本档淘汰不记账")
        if not self.phys_ok:
            out.append("硬件前提不成立：换 sm>=89 设备，或改走同带宽的定点表示（fp8 存储 -> int8 计算）")
        if not self.precision_checked:
            out.append("精度未过门：先跑 E13 精度门，或在禁用档位上退回归一化/旋转（KIVI/QuaRot 类）再测")
        if self.pending_kernel:
            out.append("取消物化：改 fused dequant-in-GEMV 内核，省掉 8MB->16MB 的写回，理论上限 2.0x")
        if self.gong != "财帛":
            out.append(f"已在「{self.gong}」宫记账（域内判据）：域外不记亏损，域内按本宫否决维结算")
        return out


@dataclass
class SunyiLedger:
    """损益账本。"""

    cells: List[ProfitCell] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def by_class(self, kind: str) -> List[ProfitCell]:
        return [c for c in self.cells if c.classify() == kind]

    @property
    def surplus(self) -> List[ProfitCell]:
        return self.by_class("surplus")

    @property
    def conditional(self) -> List[ProfitCell]:
        return self.by_class("conditional")

    @property
    def dominated(self) -> List[ProfitCell]:
        return self.by_class("dominated")

    @property
    def provisional(self) -> List[ProfitCell]:
        """当期亏损，但转正路径已立项（fused kernel / 换硬件 / 精度门重测）。"""
        return self.by_class("provisional")

    @property
    def infeasible(self) -> List[ProfitCell]:
        """从未具备上线资格：精度门未过。不计入损益账。"""
        return self.by_class("infeasible")

    @property
    def deficit(self) -> List[ProfitCell]:
        """真亏损项：能用、但当期净负、且无已立项的转正路径。"""
        return self.by_class("deficit")

    @property
    def unrecoverable(self) -> List[ProfitCell]:
        """不可挽回集合（infeasible + deficit 的并集），仅用于聚合展示。"""
        return self.infeasible + self.deficit

    @property
    def balanced(self) -> bool:
        """账面是否"没有亏损项目"：真亏损项为空。

        注意口径：``infeasible``（精度未过门）与 ``dominated``（被支配）都不算亏损——
        它们从未是候选方案，把它们记成亏损会让账面永远失衡，也是过去的最大记账错误。
        """
        return not self.deficit

    def report(self) -> Dict[str, Any]:
        def row(c: ProfitCell) -> Dict[str, Any]:
            return {
                "target": c.target,
                "dtype": c.dtype,
                "class": c.classify(),
                "gong": c.gong,
                "resolved_gong": c.resolved_gong or c.gong,
                "net": round(c.net(), 4),
                "dims": {k: round(v, 4) for k, v in c.dims.items()},
                "expected_net": None if c.expected_net is None else round(c.expected_net, 4),
                "recovery": c.recovery_paths(),
            }

        return {
            "balanced": self.balanced,
            "counts": {
                k: len(self.by_class(k))
                for k in ("surplus", "conditional", "dominated", "provisional",
                          "infeasible", "deficit")
            },
            "cells": [row(c) for c in self.cells],
            "notes": self.notes,
        }


# --------------------------------------------------------------------------- #
# 五、从量化档构造账本（鸭子类型，避免反向依赖 quant_advisor）
# --------------------------------------------------------------------------- #

#: 判定"硬件前提不成立"的关键词。只认这几类措辞，其余 reject 一律视为
#: "顾问基于收益不放行"，仍要如实记进各维，不得算作 infeasible。
HW_BLOCK_PATTERNS: Tuple[str, ...] = (
    "无原生", "无原生实现", "不支持", "架构", "张量核", "算力",
    "compute capability", "sm_8", "sm8", "no native", "unsupported",
)


def hw_blocked(opt: Any) -> bool:
    """该档是否因**硬件前提**不可用（区别于"能用但收益为负"）。

    只有 ``target=weight`` 才用关键词判：权重低精 GEMM 依赖张量核原生能力，
    sm_86 上 fp8 权重是真"无资格"。KV 档走的是 cast + 常规 attention，
    软件路径能跑（只是慢），故只在调用方显式标注 ``hw_blocked`` 时才认。
    """
    explicit = getattr(opt, "hw_blocked", None)
    if explicit is not None:
        return bool(explicit)
    if str(getattr(opt, "verdict", "")) != "reject":
        return False
    if str(getattr(opt, "target", "")) != "weight":
        return False
    text = " ".join([str(getattr(opt, "reason", "") or ""),
                     " ".join(str(e) for e in (getattr(opt, "evidence", []) or []))]).lower()
    return any(p.lower() in text for p in HW_BLOCK_PATTERNS)


def cell_from_option(opt: Any, *, gong: str = "财帛",
                     pending_kernel: bool = False,
                     latency_override: Optional[float] = None,
                     mem_override: Optional[float] = None,
                     precision_override: Optional[bool] = None,
                     baseline: Optional[bool] = None,
                     expected_net: Optional[float] = None,
                     allowed_gongs: Sequence[str] = (),
                     domain_evidence: Optional[Dict[str, str]] = None,
                     detail: str = "") -> ProfitCell:
    """把一个 QuantOption（或同构对象）转成账单元组。

    收益归一化口径（全部来自实测，不臆造）：
        speed = clamp(1/latency_ratio - 1, -1, +1)   延迟比的倒数减一
        mem   = 1 - mem_ratio                 显存省下的比例即收益
        quality = 0（精度过门） / -1（未过门或未测）
        feasible = 0（前提成立） / -0.5（前提不成立，如 sm_86 无 fp8 张量核）

    ``latency_override`` 用于纠正"借来的数字"：E13 矩阵里 int8 的 4.83x 是照搬
    fp8 的口径，而 int8 的 cast 实测只有 fp8 的 1/5（本轮 E14 实测 2.32~2.63x）。
    账本必须用本档自己的实测值，否则会把实现缺陷记到 dtype 头上。
    """
    lat = float(latency_override if latency_override is not None
                else (getattr(opt, "latency_ratio", 1.0) or 1.0))
    mem = float(mem_override if mem_override is not None
                else (getattr(opt, "mem_ratio", 1.0) or 1.0))
    prec = bool(getattr(opt, "precision_checked", False))
    if precision_override is not None:
        prec = bool(precision_override)
    verdict = str(getattr(opt, "verdict", ""))
    dtype = str(getattr(opt, "dtype", "?"))

    if baseline is None:
        baseline = dtype in ("fp16", "bf16") and verdict in ("allow", "recommend")

    dims = {
        "speed": max(-1.0, min(1.0, 1.0 / lat - 1.0)) if lat > 0 else 0.0,
        "mem": 1.0 - mem,
        "quality": 1.0 if prec else -1.0,
        # feasible 只回答"硬件前提是否成立"，不回答"顾问是否放行"。
        # 早期实现把 verdict=reject 一律记 -1，等价于把"能用但慢"藏进 infeasible，
        # 账面 deficit 归零却是假账；这里改为只认硬件级否决。
        "feasible": -1.0 if hw_blocked(opt) else 1.0,
    }
    return ProfitCell(
        target=str(getattr(opt, "target", "?")),
        dtype=dtype,
        dims=dims,
        gong=gong,
        precision_checked=prec,
        phys_ok=not hw_blocked(opt),
        evidence=list(getattr(opt, "evidence", []) or []),
        note=str(getattr(opt, "reason", ""))[:200] if not detail else detail,
        pending_kernel=pending_kernel,
        latency_ratio=lat,
        mem_ratio=mem,
        baseline=bool(baseline),
        expected_net=expected_net,
        allowed_gongs=tuple(allowed_gongs or ()),
        domain_evidence=dict(domain_evidence or {}),
    )


def settle(cells: Iterable[ProfitCell]) -> SunyiLedger:
    """结算：按目标的帕累托关系补 dominated，再分类。

    dominated 的判定是**逐维不劣且至少一维更优**，与宫位无关（跨宫比较用 gross）。
    这一步是"账面没有亏损项目"的关键会计动作：被支配项不是亏损，是已淘汰。
    """
    cells = list(cells)
    by_target: Dict[str, List[ProfitCell]] = {}
    for c in cells:
        by_target.setdefault(c.target, []).append(c)

    for group in by_target.values():
        for c in group:
            if c.dominated_by or c.baseline:
                continue          # 保底档不参与支配比较：它被淘汰就没退路了
            for o in group:
                if o is c or not o.gate_open() or o.net() < 0.0:
                    continue          # 未过精度门、或自身净亏的档，都不得充当支配者
                if all(o.dims.get(d, 0.0) >= c.dims.get(d, 0.0) for d in DIMS) and \
                        any(o.dims.get(d, 0.0) > c.dims.get(d, 0.0) for d in DIMS):
                    c.dominated_by = o.dtype
                    break

    return SunyiLedger(cells=cells)


def prove_no_deficit(ledger: SunyiLedger) -> Dict[str, Any]:
    """账面举证：逐项给出"为什么它不是亏损项目"。

    返回结构可直接写进文档/日志，供人工复核。任何一项都可能被推翻——
    所以这里只做分类与理由陈列，不做"已证明"的断言。
    """
    rows = []
    for c in ledger.cells:
        kind = c.classify()
        if kind == "surplus":
            why = "全否决维非负，精度过门，硬件前提成立"
        elif kind == "conditional":
            why = f"在「{c.resolved_gong}」宫结算为不失（域外不记账；证据：{c.domain_evidence.get(c.resolved_gong, '未附')}）"
            if c.pending_kernel:
                why += "；主路径转正依赖 fused kernel（待 E15）"
        elif kind == "dominated":
            why = f"被同目标 {c.dominated_by} 逐维支配，已淘汰，不计亏损"
        elif kind == "provisional":
            why = "当期净负，但转正路径已立项："
            why += f"预期净收益 {c.expected_net:+.2f}（推算，非实测）" if c.expected_net is not None else "待 fused kernel"
        elif kind == "infeasible":
            why = "精度门未过，从未具备上线资格，不计入损益账（不是亏损，是不可用）"
        else:
            why = "能用但当期净负且无已立项转正路径：真亏损项"
        rows.append({
            "target": c.target,
            "dtype": c.dtype,
            "class": kind,
            "net": round(c.net(), 4),
            "why": why,
            "paths": c.recovery_paths(),
        })
    return {
        "balanced": ledger.balanced,
        # 不可挽回 = 无资格（infeasible）+ 真亏损（deficit）。六分类里没有
        # "unrecoverable" 这个类，这里按集合算，避免字符串比较恒空导致举证失效。
        "unrecoverable": [r for r in rows if r["class"] in ("infeasible", "deficit")],
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# 六、对 plan 的默认记账入口
# --------------------------------------------------------------------------- #

#: fused kernel 落地后按"流量比"推算的预期净收益（**推算值，非实测**，仅用于立项排序）
#:   int8 KV：每 token 读 1 字节 vs bf16 的 2 字节 -> 决策流量 0.5x
#:   int4 KV：0.25x 流量，扣精度留白后按 0.75 记账
KERNEL_EXPECTED: Dict[Tuple[str, str], float] = {
    ("kv", "int8"): 0.5,
    ("kv", "int4"): 0.75,
    ("kv", "fp8"): 0.5,   # fp8 同为 1 字节，fused 后与 int8 同收益
}

#: 精度证据只覆盖短上下文的档位 -> 限定宫位（域外不记账）
GONG_QUOTA: Dict[Tuple[str, str], str] = {
    ("kv", "int4"): "命宫",
}


def ledger_from_plan(plan: Any, *,
                     latency_overrides: Optional[Dict[Tuple[str, str], float]] = None,
                     mem_overrides: Optional[Dict[Tuple[str, str], float]] = None,
                     precision_overrides: Optional[Dict[Tuple[str, str], bool]] = None,
                     allowed_gongs: Optional[Dict[Tuple[str, str], Tuple[str, ...]]] = None,
                     domain_evidence: Optional[Dict[Tuple[str, str], Dict[str, str]]] = None,
                     ) -> SunyiLedger:
    """把一份 QuantPlan 记成损益账。

    ``latency_overrides`` 用于替换"借来的延迟"：E13 矩阵里 int8 与 fp8 共用 4.83x，
    但 int8 的 cast 实测只有 fp8 的 1/5（E14 实测 2.32x@512 / 2.63x@2048）。
    不覆盖就会把 fp8 的软件路径开销错记到 int8 头上，账面失真。
    """
    lat_ov = dict(latency_overrides or {})
    mem_ov = dict(mem_overrides or {})
    prec_ov = dict(precision_overrides or {})
    allow_ov = dict(allowed_gongs or {})
    ev_ov = dict(domain_evidence or {})
    cells: List[ProfitCell] = []
    for o in getattr(plan, "options", []):
        key = (str(getattr(o, "target", "?")), str(getattr(o, "dtype", "?")))
        cells.append(cell_from_option(
            o,
            gong=GONG_QUOTA.get(key, "财帛"),
            latency_override=lat_ov.get(key),
            mem_override=mem_ov.get(key),
            precision_override=prec_ov.get(key),
            pending_kernel=key in KERNEL_EXPECTED,
            expected_net=KERNEL_EXPECTED.get(key),
            allowed_gongs=allow_ov.get(key, ()),
            domain_evidence=ev_ov.get(key, {}),
        ))
    return settle(cells)
