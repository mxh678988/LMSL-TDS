# -*- coding: utf-8 -*-
"""TDS 太极命令行（独有命名）：`bu` 卜 / `lun` 论 / `xuan` 玄。

用法
====
    python -m tds.kv.taiji_cli bu   --seq chat,wan,chat --pressure 0.72
    python -m tds.kv.taiji_cli lun  --seq chat,wan,chat --pressure 0.72 --json
    python -m tds.kv.taiji_cli xuan --seq chat,wan,chat --pressure 0.30 --model qwen2.5:3b

子命令语义（禁止用 reason / infer / predict / explain）：
    bu   （卜）只看预测：域、置信、门限、两仪标签、三才档位、建议保活步数
    lun  （论）走律令裁决：决策链、反事实条件、规则命中
    xuan （玄）走玄机：本机 LLM 的单行诊断（合/驳），需 TDS_TAIJI_XUANJI 开启
"""
from __future__ import annotations

import argparse
import json
import sys

from .taiji_lunheng import get_taiji_lunheng
from .taiji_planner import get_taiji_planner
from .taiji_reasoner import get_taiji_reasoner
from .taiji_xuanji import XuanjiLlmReasoner, get_taiji_xuanji

DEFAULT_SEQ = ["chat", "wan", "chat"]


def _parse_seq(raw: str) -> list:
    if not raw:
        return list(DEFAULT_SEQ)
    return [x.strip() for x in raw.split(",") if x.strip()]


def _plan_last(seq: list):
    """把序列喂给规划器（预测器看历史），返回最后一次 plan。"""
    planner = get_taiji_planner()
    plan = None
    for dom in seq:
        plan = planner.plan(dom, 0.0)
    return plan


def _plan(args):
    planner = get_taiji_planner()
    seq = _parse_seq(args.seq)
    # 先把历史灌入预测器，再以最后一次为起点做正式规划
    for dom in seq[:-1]:
        planner.plan(dom, 0.0)
    return planner.plan(
        seq[-1],
        float(args.pressure),
        used_tokens=args.used,
        token_budget=args.budget,
        protected=[x.strip() for x in (args.protected or "").split(",") if x.strip()],
    ), planner


def _emit(obj, as_json: bool, lines=None) -> None:
    if as_json:
        print(json.dumps(obj, ensure_ascii=False, indent=2))
        return
    for line in (lines or []):
        print(line)


def cmd_bu(args) -> int:
    plan, _ = _plan(args)
    data = {"cmd": "bu", "plan": plan.as_dict()}
    lines = [
        "卜｜预测",
        "  域      : {}".format(plan.domain or "-"),
        "  置信/门限: {:.3f} / {:.3f}".format(plan.confidence, plan.gate),
        "  两仪/三才: {} / tier{}".format(plan.tag or "-", plan.tier),
        "  四象水位 : {}".format(plan.pressure),
        "  保活步数 : {}".format(plan.keep_steps),
        "  预算     : {} 用 / {} 限".format(plan.used_tokens, plan.budget_tokens),
        "  余量     : {}".format(plan.headroom_tokens),
    ]
    _emit(data, args.json, lines)
    return 0


def cmd_lun(args) -> int:
    plan, _ = _plan(args)
    arb = get_taiji_lunheng()
    verdict = arb.judge(plan, audit=False)
    data = {
        "cmd": "lun",
        "plan": plan.as_dict(),
        "verdict": verdict.as_dict() if verdict is not None else None,
    }
    lines = ["论｜律令裁决"]
    if verdict is None:
        lines.append("  论衡已关闭（TDS_TAIJI_LUNHENG=0），按不干预处理")
        _emit(data, args.json, lines)
        return 0
    lines.append("  结论     : {}".format(verdict.decision.value))
    lines.append("  目标     : {}".format(verdict.target or "-"))
    lines.append("  理由     : {}".format(verdict.reason or "-"))
    lines.append("  规则链   :")
    for step in verdict.steps:
        lines.append("    - {:<20} {} → {}（{}）".format(
            step.rule, step.premise, step.conclusion, step.effect))
    if verdict.counterfactuals:
        lines.append("  反事实   :")
        for cf in verdict.counterfactuals:
            lines.append("    - 若 {}，则 {}".format(cf.get("if"), cf.get("then")))
    _emit(data, args.json, lines)
    return 0


def cmd_xuan(args) -> int:
    plan, _ = _plan(args)
    verdict = get_taiji_reasoner().reason(plan)
    xuanji = get_taiji_xuanji()
    if args.model:
        xuanji.cfg.model = args.model
    if not xuanji.enabled():
        msg = ("玄机未开启：请设置 TDS_TAIJI_XUANJI=on（并确保本机端点可用：{}）"
               .format(xuanji.endpoint()))
        _emit({"cmd": "xuan", "ok": False, "error": msg}, args.json, [msg])
        return 2
    facts = XuanjiLlmReasoner.facts_from_plan(plan, verdict=verdict)
    note = xuanji.explain_sync(facts)
    data = {"cmd": "xuan", "facts": facts, "note": note.as_dict()}
    lines = [
        "玄｜LLM 诊断（{}）".format(note.model),
        "  律令结论 : {}".format(verdict.decision.value),
        "  玄机立场 : {}".format(note.stance or "-"),
        "  诊断     : {}".format(note.text or note.error or "-"),
        "  耗时     : {} ms".format(note.latency_ms),
    ]
    _emit(data, args.json, lines)
    return 0 if note.ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="taiji",
        description="TDS 太极：bu(卜) / lun(论) / xuan(玄)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--seq", default="", help="域序列，如 chat,wan,chat")
        sp.add_argument("--pressure", type=float, default=0.30,
                        help="显存水位比例 0~1")
        sp.add_argument("--used", type=int, default=None, help="已用 token")
        sp.add_argument("--budget", type=int, default=None, help="token 上限")
        sp.add_argument("--protected", default="", help="保护域，逗号分隔")
        sp.add_argument("--json", action="store_true", help="输出 JSON")

    sp_bu = sub.add_parser("bu", help="卜：只看预测")
    common(sp_bu)
    sp_bu.set_defaults(func=cmd_bu)

    sp_lun = sub.add_parser("lun", help="论：律令裁决")
    common(sp_lun)
    sp_lun.set_defaults(func=cmd_lun)

    sp_xuan = sub.add_parser("xuan", help="玄：玄机诊断")
    common(sp_xuan)
    sp_xuan.add_argument("--model", default="", help="覆盖玄机模型名")
    sp_xuan.set_defaults(func=cmd_xuan)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
