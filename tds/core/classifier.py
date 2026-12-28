"""八卦语义分类器。

将输入任务映射到八域（BAGUA_DOMAINS），产出 DomainProfile，
作为"预判预取"的输入信号。

设计原则：
- 首期：关键词/规则启发式，零依赖、低开销、可解释。
- 预留：embed_fn 接口，后续可接入轻量嵌入模型做语义相似度分类。
- 语义增强（v0.2.0）：接入太易·文枢语义层 L1 的八域读数（字义义类），
  与关键词命中数融合打分。关键词负责"字面精确命中"，语义层负责
  "同义改写召回"；两者量纲对齐（语义占比 × 关键词总命中数），
  不改变既有单域命中的判定结果，仅在关键词零命中或跨域竞争时补齐。
"""
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

from ..config import BAGUA_PRIORITY

# 语义读数权重（相对关键词总命中数的放大系数）。
# 1.0 = 语义占比占满关键词总命中数时，与"每域各命中一次"等价；
# 调大则语义更强势（易被单字噪声带偏），调小则语义只做微弱补充。
SEMANTIC_WEIGHT = 1.0

# 语义定域门槛（仅约束语义层通道，embed_fn 显式注入视为可信、不受限）：
# - SEMANTIC_MIN_LEAD：语义最高域占总语义分的比例，低于此值视为"多域平摊、
#   无明确指向"，丢弃而非靠 BAGUA_PRIORITY 平局抢主域。
# - SEMANTIC_MIN_EVIDENCE：语义最高域的原始分量下限，0.35 = 一个唯一归属单字
#   的权重（CHAR_WEIGHT），即至少要有一个明确字义证据才允许定域。
SEMANTIC_MIN_LEAD = 0.5
SEMANTIC_MIN_EVIDENCE = 0.35

# 语义读数开关（默认开）。置 0/false/off/no 时退化为纯关键词分类，
# 用于线上排障与 A/B 对照。
SEMANTIC_ENV = "TDS_BAGUA_SEMANTIC"


def _semantic_enabled() -> bool:
    """读环境开关；每次调用读取，便于测试与运行期热切换。"""
    return os.environ.get(SEMANTIC_ENV, "1").strip().lower() not in (
        "0", "false", "off", "no",
    )

# 生成类动作词：写作/生成文本类意图。仅当无图像/视频/代码内容信号时才归对话域；
# 与图像内容词（图/图片/海报/封面等）同时出现时，由图像域接管（生成图片=图像任务）。
GENERATIVE_ACTIONS = {
    "生成", "创作", "设计", "写个", "写一段", "写一个",
    "我想设计", "我想创作", "我想写", "我想生成",
    "我想写个", "我想写一段", "我想写一个",
}

# 各域关键词（首期启发式；后续由嵌入模型替代/增强）
_KEYWORDS = {
    "qian":    ["system", "你是", "角色", "规则", "你必须"],
    "duihua":  ["你好", "继续", "刚才", "上面", "接着",
                "总结", "翻译", "解释", "分析", "回答", "说明", "讨论",
                "回复", "告诉我", "你怎么看", "请帮我", "帮我",
                "怎么", "如何", "为什么", "是什么", "哪个", "推荐", "建议",
                "评价", "对比", "比较", "你觉得", "你怎么", "请分析",
                "请总结", "请解释", "请回答", "请说明", "请帮我",
                "我想知道", "我不确定", "我想", "我想了解", "我想问",
                "我想讨论", "我想分析", "我想总结", "我想翻译",
                "我想评价", "我想对比", "我想比较", "我想推荐",
                "我想建议",
                "文章", "报告", "总结", "翻译", "解释", "分析",
                "回答", "说明", "讨论", "回复", "告诉我"],
    "jiansuo": ["检索", "查一下", "文档", "知识库", "rag", "资料",
                "搜索", "查找", "查询", "检索", "查一下", "找一下"],
    "daima":   ["def ", "class ", "import ", "function", "print(",
                "return ", "if ", "for ", "while ", "try ", "except",
                "finally ", "with ", "yield ", "async ", "await",
                "lambda ", "map(", "filter(", "list(", "dict(", "set(",
                "tuple(", "str(", "int(", "float(", "bool(", "len(",
                "range(", "zip(", "enumerate(", "sorted(", "reversed(",
                "any(", "all(", "open(", "read(", "write(", "close(",
                "os.", "sys.", "json.", "csv.", "re.", "math.",
                "random.", "datetime.", "git ", "commit", "push", "pull",
                "clone", "branch", "merge", "debug", "breakpoint",
                "traceback", "exception", "error", "warning", "log",
                "logging", "test", "testing", "unit test", "mock",
                "patch", "fixture", "assert", "pytest", "unittest",
                "代码", "脚本", "程序", "函数", "调试", "报错",
                "python", "bug", "修复"],
    "tuxiang": ["图", "图片", "图像", "生图", "绘画", "comfyui", "diffusion",
                "sd", "设计图", "海报", "插画", "插图", "头像", "封面",
                "截图", "照片", "画面", "视觉效果", "视觉", "颜色",
                "色彩", "色调", "构图", "透视", "光影", "渲染",
                "风格", "风格化", "艺术", "美术", "绘画", "素描",
                "油画", "水彩", "版画", "手绘", "矢量", "像素",
                "分辨率", "高清", "4K", "图片格式", "图片转换",
                "图片编辑", "图片裁剪", "图片压缩", "图片质量",
                "图片优化", "图片修复", "图片增强", "图片处理",
                "图片分析", "图片识别", "图片分类"],
    "shipin":  ["视频", "动画", "帧", "wan", "ltx", "运镜"],
    "gongju":  ["调用", "工具", "api", "参数", "接口", "curl",
                "wget", "pip", "conda", "npm", "yarn", "docker",
                "gitlab", "github", "gitee", "bitbucket"],
    "qita":    [],
}

# ---- 关键词预算表（导入期一次，替代每次 classify 的逐词归一）----
# 1) 大小写归一：原先每次 classify 对 233 个关键词各调一次 kw.lower()（约 247 次
#    字符串分配），现提前到导入期做一次；text 侧同样 lower，命中判定逐位等价。
# 2) 顺序去重：表中存在 13 处重复关键词（duihua 域独占 10 处，如「总结」「翻译」
#    「解释」各出现两次），原实现把它们各计一分，等于给对话域加了隐藏权重，
#    属评分口径偏差；此处按出现顺序去重，保证「一个信号一分」。
# 3) 用 tuple 承载，避免运行期被外部改动影响评分稳定性。
_KEYWORDS_LOWER = {
    dom: tuple(dict.fromkeys(kw.lower() for kw in kws))
    for dom, kws in _KEYWORDS.items()
}
_GENERATIVE_LOWER = tuple(dict.fromkeys(w.lower() for w in GENERATIVE_ACTIONS))


@dataclass
class DomainProfile:
    """一次任务的域画像。"""
    scores: dict = field(default_factory=dict)
    primary: str = "qita"

    def top(self, k: int = 3):
        return sorted(self.scores.items(), key=lambda kv: kv[1], reverse=True)[:k]

    def to_dict(self) -> dict:
        return {"primary": self.primary, "scores": dict(self.scores)}


class BaguaClassifier:
    """八域语义分类器。"""

    def __init__(self, embed_fn: Optional[Callable[[str], list]] = None):
        # embed_fn 预留：输入文本 -> 向量；后续可做语义相似度分类
        self.embed_fn = embed_fn

    def classify(self, text: str, hints: Optional[dict] = None) -> DomainProfile:
        text_l = (text or "").lower()
        scores = {}
        # 关键词已归一且去重（_KEYWORDS_LOWER），此处只做成员判定；
        # 手写累加替代 sum(generator)，少一层生成器帧。
        for dom, kws in _KEYWORDS_LOWER.items():
            if not kws:
                continue
            s = 0
            for kw in kws:
                if kw in text_l:
                    s += 1
            if s:
                scores[dom] = float(s)
        # 生成类动作词：无图像/视频/代码内容信号时归对话域（写作/生成文本类），
        # 有图像等信号时不增强对话域，避免"生成图片/写个封面"被误判为对话。
        gen_hits = 0
        for kw in _GENERATIVE_LOWER:
            if kw in text_l:
                gen_hits += 1
        if gen_hits and not (scores.get("tuxiang") or scores.get("shipin") or scores.get("daima")):
            scores["duihua"] = scores.get("duihua", 0.0) + float(gen_hits)
        # 语义读数融合：语义层给的是八域占比（合计 1），先乘关键词总命中数
        # 对齐到同一量纲，再按 SEMANTIC_WEIGHT 放大。零关键词命中时基准取 1.0，
        # 使纯语义也能独立定域（同义改写召回）；关键词已定域时语义只影响次域排序。
        sem = self._semantic_scores(text or "")
        if sem:
            base = sum(scores.values()) or 1.0
            for dom, v in sem.items():
                if v <= 0.0:
                    continue
                scores[dom] = scores.get(dom, 0.0) + SEMANTIC_WEIGHT * v * base
        if hints:
            for dom, w in hints.items():
                scores[dom] = scores.get(dom, 0.0) + float(w)
        if not scores:
            scores = {"qita": 1.0}
        primary = self._pick_primary(scores)
        return DomainProfile(scores=scores, primary=primary)

    def _semantic_scores(self, text: str) -> Dict[str, float]:
        """文本 → 八域语义读数（占比合计 1）。

        两条来源，优先级从高到低：
        1. embed_fn（显式注入）：返回 dict 时按域分使用；返回 list 时按
           BAGUA_PRIORITY 顺序解释为八域向量（长度不符则忽略）。
        2. 太易·文枢语义层 L1 `domain_scores`（惰性导入，零依赖）。

        任何异常或不合法返回一律降级为空字典，绝不向上抛——分类器是可选的
        预判信号，不能因为语义层故障而阻断调度主链路。
        """
        if self.embed_fn is not None:
            try:
                out = self.embed_fn(text)
            except Exception:
                return {}
            try:
                if isinstance(out, dict):
                    return {
                        str(k): float(v) for k, v in out.items()
                        if str(k) in BAGUA_PRIORITY and float(v) > 0.0
                    }
                if isinstance(out, (list, tuple)):
                    if len(out) != len(BAGUA_PRIORITY):
                        return {}
                    return {
                        dom: float(v)
                        for dom, v in zip(BAGUA_PRIORITY, out)
                        if float(v) > 0.0
                    }
                return {}
            except (TypeError, ValueError):
                return {}
        if not _semantic_enabled():
            return {}
        try:
            from ..semantics.lexicon import domain_scores
            # 取未归一原始分：归一占比会抹掉"绝对证据量"，把「调」这类隶属
            # 三域的低信息单字平摊成 0.333/0.333/0.333 后仍能靠优先级抢走
            # 主域（实测把「给我调个闹钟提醒我喝水」判成图像域）。
            raw = domain_scores(text, normalize=False) or {}
        except Exception:
            return {}
        total = sum(raw.values())
        if total <= 0.0:
            return {}
        top = max(raw.values())
        # 主导度与绝对证据双门槛：既要某一域明显领先（非平摊），又要
        # 至少有"一个唯一归属单字"量级的证据，避免单字噪声定域。
        if top / total < SEMANTIC_MIN_LEAD or top < SEMANTIC_MIN_EVIDENCE:
            return {}
        return {str(k): v / total for k, v in raw.items() if v > 0.0}

    @staticmethod
    def _pick_primary(scores: dict) -> str:
        """分数优先；同分时按 BAGUA_PRIORITY 打破平局（重资源域优先保护）。"""
        def rank(dom: str) -> int:
            try:
                return -BAGUA_PRIORITY.index(dom)   # 越靠前，rank 越大
            except ValueError:
                return -len(BAGUA_PRIORITY)
        return max(scores.items(), key=lambda kv: (kv[1], rank(kv[0])))[0]
