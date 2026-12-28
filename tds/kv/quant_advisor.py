"""自动量化顾问（Quant Advisor）：按本机硬件能力给出可行的量化配置，并拒绝伪收益。

设计前提（全部来自本机实测，不允许估算填充）
------------------------------------------------
1. RTX 3060 是 sm_86，**没有原生 fp8 tensor core**（需 sm_89+）。
   于是 fp8 只能是「存一半 + 每步 cast 回 fp16 再算」，cast 是额外 kernel：
   - 权重 fp8 存储 + 逐次 cast：实测 speedup 0.23~0.92×（M=1~4096），全负 → `h3_weight_fp8.json`
   - KV  fp8 存储 + 逐次 dequant：实测慢 2.56~4.83×（512~2048 tok）→ `h2_fp8_kv.json`
   这两条是 E10 没算的账（E10 只算容量与带宽，默认 dequant 免费），必须由本模块拦截。

2. bf16 与 fp16 吞吐等价（23.36 vs 23.55 TFLOPS，差 <1%），但动态范围更大 → 优先 bf16。

3. 显存装不下时，正确解法是「bf16 + 动态卸载」，不是 GGUF：
   本机实测 GGUF Q4_K_M 纯推理 ~182s，fp8 主模型（可动态卸载）~81s，反量化开销完胜省下的显存。

结论口径
--------
本模块**只产出建议，不改运行时行为**。落到实际生效需要 `apply=True`，
且要求该项 `precision_checked=True`（精度门未过的一律不得进默认路径，承接 E10 局限 3）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

from .kv_precision import DEFAULT_REPORT as KV_PRECISION_REPORT
from .kv_precision import PrecisionReport, load_report

# sm_89 起才有 fp8 GEMM 的 tensor core（Ada / Hopper）
SM_MIN_FP8_NATIVE = 89

# 实测常量（来源见每条 evidence）
EVID = {
    "h1": "temp/h1_hw.json",
    "h2_kv": "temp/h2_fp8_kv.json",
    "h3_w": "temp/h3_weight_fp8.json",
    "e10": "bench_out/bench_e10_quant.json",
    "e13": "temp/kv_precision.json",
}

# h3：权重 fp8 存储 + fp16 计算的实测加速比（<1 即亏）
WEIGHT_FP8_SPEEDUP_SM86 = {1: 0.227, 32: 0.263, 512: 0.641, 4096: 0.917}
# h2：KV fp8 存储 + dequant 的实测减速比（>1 即亏）
KV_FP8_SLOWDOWN_SM86 = {512: 2.56, 2048: 4.83}


@dataclass
class DeviceProfile:
    """硬件能力画像。probe 失败时用 fallback，且标记 source 以便上层拒用其结论。"""

    gpu_name: str = "unknown"
    sm: int = 0
    vram_total_mb: int = 0
    #: 可用（空闲）显存；``None`` = 未实测/探测失败，**不得**折叠成 0。
    #: 0 表示"实测一点都不可用"，None 表示"不知道"，两者给出的建议必须不同：
    #: 前者要提示装不下，后者只能提示容量可行性未判定，不能静默放行。
    vram_free_mb: Optional[int] = None
    bf16: bool = False
    fp16: bool = True
    int8: bool = False
    h2d_gbps: float = 0.0
    source: str = "fallback"  # probe | cache | fallback

    @property
    def fp8_gemm_native(self) -> bool:
        return self.sm >= SM_MIN_FP8_NATIVE

    @property
    def trustworthy(self) -> bool:
        """只有真探测出来的画像才允许驱动建议。"""
        return self.source == "probe" and self.sm > 0


@dataclass
class QuantOption:
    target: str          # weight | kv | activation
    dtype: str           # fp16 | bf16 | fp8 | int8 | int4
    verdict: str         # recommend | allow | reject | unverified
    reason: str
    evidence: list[str] = field(default_factory=list)
    mem_ratio: float = 1.0     # 相对 fp16 的显存占用比
    latency_ratio: float = 1.0  # 相对 fp16 的延迟比（<1 更快）
    precision_checked: bool = False

    @property
    def usable_in_default(self) -> bool:
        return self.verdict in ("recommend", "allow") and self.precision_checked


@dataclass
class QuantPlan:
    profile: DeviceProfile
    options: list[QuantOption] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def pick(self, target: str) -> QuantOption | None:
        for o in self.options:
            if o.target == target and o.verdict == "recommend":
                return o
        return None

    def rejected(self) -> list[QuantOption]:
        return [o for o in self.options if o.verdict == "reject"]

    def recommended(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for o in self.options:
            if o.verdict == "recommend":
                out.setdefault(o.target, o.dtype)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": asdict(self.profile),
            "fp8_gemm_native": self.profile.fp8_gemm_native,
            "recommended": self.recommended(),
            "options": [asdict(o) for o in self.options],
            "notes": self.notes,
        }


# --------------------------------------------------------------------------- #
# 规则引擎
# --------------------------------------------------------------------------- #

def _weight_options(p: DeviceProfile, weight_mb: int) -> list[QuantOption]:
    opts: list[QuantOption] = []

    # bf16：支持即推荐，与 fp16 等价吞吐但动态范围更优
    if p.bf16:
        opts.append(QuantOption(
            target="weight", dtype="bf16", verdict="recommend",
            reason="bf16 与 fp16 实测吞吐等价（23.36 vs 23.55 TFLOPS，差 <1%），动态范围更大，无额外代价",
            evidence=[EVID["h1"]], mem_ratio=1.0, latency_ratio=1.0,
            precision_checked=True,  # bf16 是原生精度，不涉及量化误差
        ))
    else:
        opts.append(QuantOption(
            target="weight", dtype="bf16", verdict="reject",
            reason="本机未报告 bf16 支持，回退 fp16",
            evidence=[EVID["h1"]], mem_ratio=1.0, latency_ratio=1.0,
        ))

    opts.append(QuantOption(
        target="weight", dtype="fp16", verdict="allow",
        reason="原生精度基线，恒可用",
        evidence=[EVID["h1"]], mem_ratio=1.0, latency_ratio=1.0,
        precision_checked=True,
    ))

    # fp8 权重：原生 GEMM 才推荐，否则一律拒绝（cast 开销吃掉带宽收益）
    if p.fp8_gemm_native:
        opts.append(QuantOption(
            target="weight", dtype="fp8", verdict="recommend",
            reason=f"sm_{p.sm} 具备原生 fp8 GEMM（>= sm_{SM_MIN_FP8_NATIVE}），权重带宽减半可直接兑现",
            evidence=[EVID["h1"]], mem_ratio=0.5, latency_ratio=0.6,
            precision_checked=False,  # 精度仍需单独校验
        ))
    else:
        worst = max(WEIGHT_FP8_SPEEDUP_SM86.values())
        best = min(WEIGHT_FP8_SPEEDUP_SM86.values())
        opts.append(QuantOption(
            target="weight", dtype="fp8", verdict="reject",
            reason=(f"sm_{p.sm} 无原生 fp8 GEMM，只能『存 fp8 + 每步 cast 回 fp16』，"
                    f"实测加速比 {best:.3f}~{worst:.3f}×（全 <1，即净变慢）；"
                    f"省下的显存带宽被 cast kernel 吃掉"),
            evidence=[EVID["h3_w"]], mem_ratio=0.5,
            # 延迟比取最坏档（1/最小加速比），即 decode 形态 M=1 的 4.4×
            latency_ratio=round(1.0 / best, 2),
        ))

    # int4 / GGUF：显存装不下时的候选，但本机实测不如动态卸载
    opts.append(QuantOption(
        target="weight", dtype="int4", verdict="reject",
        reason=("GGUF Q4_K_M 纯推理实测 ~182s，而 bf16/fp8 主模型走动态卸载 ~81s；"
                "反量化开销大于省下的显存收益。仅在『显存极度紧张且完全无法卸载』时才考虑"),
        evidence=[EVID["h1"]], mem_ratio=0.28, latency_ratio=2.25,
    ))
    return opts


def _kv_options(p: DeviceProfile, report: "PrecisionReport | None" = None) -> list[QuantOption]:
    """KV 量化选项。

    verdict（延迟账）与 precision_checked（精度账）是两本独立的账：
    E13 之前精度一律没测过，所以 precision_checked 恒为 False；E13 之后凡实测过门的，
    precision_checked 置 True，但本机 sm_86 因 dequant 更慢，verdict 仍是 reject。
    """
    def _v(mode: str):
        return report.verdict(mode) if report is not None else None

    def _precision_note(v) -> str:
        if v is None:
            return ""
        w = v.worst
        return (f"E13 实测（{v.grade}）：KV 相对差 {w.get('kv_rel_diff', 0) * 100:.1f}%、"
                f"top1 {w.get('top1', 0):.2f}、cos {w.get('cos', 0):.4f}、"
                f"top5 {w.get('top5_iou', 0):.2f}、KL {w.get('kl', 0):.1e}")

    def _evidence(basic: list[str]) -> list[str]:
        return basic + ([EVID["e13"]] if report is not None else [])

    int8_v, fp8_v, int4_v = _v("int8"), _v("fp8"), _v("int4")

    opts: list[QuantOption] = [QuantOption(
        target="kv", dtype="fp16", verdict="allow",
        reason="KV 原生精度基线。E10 口径 A/C 的容量与门槛收益均以此为准",
        evidence=[EVID["e10"]], mem_ratio=1.0, latency_ratio=1.0,
        precision_checked=True,
    )]

    if p.fp8_gemm_native:
        opts.append(QuantOption(
            target="kv", dtype="fp8", verdict="allow" if (fp8_v and fp8_v.passed) else "unverified",
            reason=(
                "硬件支持原生 fp8，容量收益 2×、h* 门槛降 1.85×；" +
                (_precision_note(fp8_v) + "，精度账已过" if (fp8_v and fp8_v.passed)
                 else "但生成质量未测，不得进默认路径")
            ),
            evidence=_evidence([EVID["e10"], EVID["h1"]]), mem_ratio=0.5, latency_ratio=0.9,
            precision_checked=bool(fp8_v and fp8_v.passed),
        ))
    else:
        lo, hi = min(KV_FP8_SLOWDOWN_SM86.values()), max(KV_FP8_SLOWDOWN_SM86.values())
        note = ""
        if fp8_v is not None and fp8_v.passed:
            note = f"；{_precision_note(fp8_v)} —— 亏在延迟，不亏在精度"
        elif fp8_v is not None:
            note = f"；{_precision_note(fp8_v)} —— 精度也未过门，双重不可用"
        opts.append(QuantOption(
            target="kv", dtype="fp8", verdict="reject",
            reason=(f"sm_{p.sm} 无原生 fp8，KV 需每步 dequant 后才能算 attention，"
                    f"实测 attention 慢 {lo:.2f}~{hi:.2f}×（512~2048 tok）；"
                    f"E10 的容量账仍成立，但延迟账在本机是负的" + note),
            evidence=_evidence([EVID["h2_kv"], EVID["e10"]]), mem_ratio=0.5,
            latency_ratio=round(hi, 2),
            precision_checked=bool(fp8_v and fp8_v.passed),
        ))

    note8 = f"；{_precision_note(int8_v)}" if int8_v is not None else ""
    opts.append(QuantOption(
        target="kv", dtype="int8", verdict="reject",
        reason=("int8 KV 与 fp8 同走 dequant 路径，本机无收益；且 per-channel 缩放策略与长上下文误差均未验证"
                if int8_v is None else
                "int8 KV 与 fp8 同走 dequant 路径，本机延迟账仍亏（精度账已由 E13 补齐）") + note8,
        evidence=_evidence([EVID["h2_kv"]]), mem_ratio=0.5,
        latency_ratio=round(max(KV_FP8_SLOWDOWN_SM86.values()), 2),
        precision_checked=bool(int8_v and int8_v.passed),
    ))

    if int4_v is not None:
        ok = int4_v.passed
        # int4 的延迟从未实测（E13 只测了精度）。4.83×1.5 只是按 fp8 路径外推的下限估计，
        # reason 里必须写明"非实测"，避免被下游当成实测数据引用。
        est_lat = round(max(KV_FP8_SLOWDOWN_SM86.values()) * 1.5, 2)
        if ok:
            reason = _precision_note(int4_v) + (
                f"，精度过门但延迟未测（{est_lat}× 仅为外推估计，非实测，故仍不放行默认路径）"
            )
        else:
            reason = _precision_note(int4_v) + (
                "；位宽收益最大（4×）但精度已破门，尤其长上下文"
                + "、".join(int4_v.reasons[:2])
            )
        opts.append(QuantOption(
            target="kv", dtype="int4",
            verdict=("unverified" if ok else "reject"),
            reason=reason,
            evidence=_evidence([EVID["e13"]]), mem_ratio=0.25,
            latency_ratio=1.0 if ok else est_lat,
            precision_checked=ok,
        ))
    return opts





def advise(profile: DeviceProfile, weight_mb: int = 0,
           kv_precision: PrecisionReport | None = None,
           kv_precision_path: str | Path | None = None,
           cot_len: int | None = None,
           ladder_path: str | Path | None = None) -> QuantPlan:
    """按硬件画像产出量化建议。weight_mb=0 表示不关心装不装得下。

    kv_precision: E13 精度门报告；不传时按 kv_precision_path（默认 temp/kv_precision.json）
    自动加载，加载不到则退回「精度未测」的老口径。

    cot_len: 本次 CoT 长度。给了就按「量化档位 × CoT 长度」联合标定表（P1-4）追加
    推理轮数结论 —— 同一档位在长 CoT 下需要更多轮数，选型不能只看档位高低。
    """
    plan = QuantPlan(profile=profile)

    if not profile.trustworthy:
        plan.notes.append(
            f"画像来源={profile.source}，非真机探测，结论仅供参考，不得据此改动默认配置"
        )

    report = kv_precision
    if report is None and kv_precision is None:
        report = load_report(kv_precision_path or KV_PRECISION_REPORT)

    plan.options.extend(_weight_options(profile, weight_mb))
    plan.options.extend(_kv_options(profile, report))

    # 联合标定表（P1-4）：量化档位 × CoT 长度 → 推理轮数。
    # 选型不能只看"档位越低越省"：同一档位在长 CoT 下要更多轮数，少给轮数等于把
    # 精度账悄悄挪到效果账上。gap 一律留痕，不静默按 1 轮处理。
    if cot_len is not None:
        try:
            from tds.reasoning import ladder as _ladder
            _table = _ladder.load_table(str(ladder_path) if ladder_path else None)
        except Exception as exc:  # 表不可用不得中断选型（零外部依赖原则）
            plan.notes.append(f"联合标定表不可用（{exc!r}），推理轮数未定档")
        else:
            _kv_pick = [o.dtype for o in plan.options
                        if o.target == "kv" and o.verdict == "recommend"]
            for _dtype in _kv_pick or [_ladder.BASELINE_QUANT]:
                plan.notes.append("联合标定：" + _ladder.explain(_dtype, cot_len, _table))

    if report is not None:
        if report.usable:
            plan.notes.append(
                f"E13 精度门（{report.model}）：通过档 = {', '.join(report.passed_modes) or '无'}；"
                f"无损档 = {', '.join(report.lossless_modes) or '无'}"
                "（仅代表精度账，能否启用仍看延迟账）"
            )
        else:
            plan.notes.append(
                "E13 精度报告不可用（" + "；".join(report.notes) + "），KV 量化一律按未测处理"
            )
    else:
        plan.notes.append("未找到 E13 精度实测报告，KV 量化一律按未测处理（precision_checked=False）")

    # 容量可行性：未知（None）/ 实测为 0 / 实测为正，三态必须分开报。
    # 历史缺陷：旧口径 `if weight_mb and profile.vram_free_mb` 会在画像不可用时
    # 整段静默跳过，调用方看到"没有装不下的提示"便默认装得下 —— 把"不知道"
    # 变成了隐性"可行"结论。此处显式区分，未知一律留痕。
    if weight_mb:
        free_mb = profile.vram_free_mb
        if free_mb is None:
            plan.notes.append(
                f"权重 ~{weight_mb}MB 的容量可行性**未判定**：可用显存未实测"
                f"（画像来源 source={profile.source}），请勿把『无提示』当作『装得下』"
            )
        elif free_mb <= 0:
            plan.notes.append(
                f"权重 ~{weight_mb}MB 无可用显存：实测可用 {free_mb}MB；"
                f"处置优先级 = bf16 + 动态卸载 > 分层卸载(offload) > GGUF；"
                f"不建议降精度换显存（本机实测反量化更慢）"
            )
        else:
            need_mb = weight_mb * 1.15  # 15% 运行时余量（激活/临时 buffer）
            if need_mb > free_mb:
                plan.notes.append(
                    f"权重需 ~{weight_mb}MB（含 15% 余量 {need_mb:.0f}MB）> 可用 {free_mb}MB："
                    f"处置优先级 = bf16 + 动态卸载 > 分层卸载(offload) > GGUF；"
                    f"不建议降精度换显存（本机实测反量化更慢）"
                )
            else:
                plan.notes.append(
                    f"权重 ~{weight_mb}MB 可完整驻留（可用 {free_mb}MB），无需量化换显存"
                )

    default_ok = [o for o in plan.options if o.usable_in_default]
    if not default_ok:
        plan.notes.append("没有任何选项同时满足『可行 + 精度已校验』，默认配置保持不变")
    return plan


# --------------------------------------------------------------------------- #
# 真机探测
# --------------------------------------------------------------------------- #

def probe_device(h2d_gbps: float = 0.0) -> DeviceProfile:
    """探测本机能力。无 torch / 无 CUDA 时返回 fallback 画像（source=fallback）。"""
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return DeviceProfile(source="fallback", gpu_name=f"no-torch: {exc}")

    if not torch.cuda.is_available():
        return DeviceProfile(source="fallback", gpu_name="no-cuda")

    try:
        props = torch.cuda.get_device_properties(0)
        major, minor = props.major, props.minor
        sm = major * 10 + minor
        free_b, total_b = torch.cuda.mem_get_info(0)

        def _ok(dt) -> bool:
            try:
                x = torch.zeros(8, device="cuda", dtype=dt)
                y = x + 1
                return bool(y.numel() == 8)
            except Exception:  # noqa: BLE001
                return False

        bf16 = _ok(torch.bfloat16)
        # 注意：fp16 一定能分配；int8 的"支持"指 elementwise 可用，不代表有加速 kernel
        int8 = _ok(torch.int8)

        return DeviceProfile(
            gpu_name=props.name,
            sm=sm,
            vram_total_mb=int(total_b / 1024 ** 2),
            vram_free_mb=int(free_b / 1024 ** 2),
            bf16=bf16,
            fp16=True,
            int8=int8,
            h2d_gbps=round(h2d_gbps, 2),
            source="probe",
        )
    except Exception as exc:  # noqa: BLE001
        return DeviceProfile(source="fallback", gpu_name=f"probe-error: {exc}")


def load_profile(json_path: str | Path | None = None) -> DeviceProfile:
    """优先复用探测缓存（h1_hw.json），避免每次重跑带宽测试。"""
    if json_path:
        p = Path(json_path)
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                gpu = d.get("gpu", {})
                sm_raw = str(gpu.get("sm", ""))
                sm = int(sm_raw.replace("sm_", "")) if sm_raw.startswith("sm_") else 0
                h2d = d.get("h2d", [])
                gbps = max((h.get("gbps", 0) for h in h2d), default=0.0)
                vram = d.get("vram_now", {})
                # 缓存里没有 vram_now/free_gb 时要给 None（未实测），不能补 0：
                # 补 0 会让下游把"这份缓存没记空闲显存"读成"一点显存都没有"。
                free_gb = vram.get("free_gb") if isinstance(vram, dict) else None
                return DeviceProfile(
                    gpu_name=gpu.get("name", "unknown"),
                    sm=sm,
                    vram_total_mb=int(float(gpu.get("total_vram_gb") or 0) * 1024),
                    vram_free_mb=(None if free_gb is None else int(float(free_gb) * 1024)),
                    bf16=bool(d.get("bf16_runtime")),
                    fp16=bool(d.get("dtype_support", {}).get("fp16", True)),
                    int8=bool(d.get("dtype_support", {}).get("int8")),
                    h2d_gbps=round(gbps, 2),
                    source="probe",
                )
            except Exception:  # noqa: BLE001
                pass
    return probe_device()


# --------------------------------------------------------------------------- #
# 与调度配置的接线
# --------------------------------------------------------------------------- #

def plan_from_config(cfg: Any, weight_mb: int = 0,
                     profile: DeviceProfile | None = None,
                     kv_precision_path: str | Path | None = None) -> QuantPlan | None:
    """按 TDSConfig 产出量化建议；顾问关闭时返回 None（调用方沿用原配置）。"""
    if cfg is not None and not getattr(cfg, "quant_advisor_enabled", True):
        return None
    prof = profile or probe_device()
    return advise(prof, weight_mb=weight_mb, kv_precision_path=kv_precision_path)


def _resolve_base(cfg: Any, plan: QuantPlan | None = None,
                  profile: DeviceProfile | None = None) -> dict[str, Any]:
    """决定实际生效的精度。这是「自动量化设置」的落地点。

    三档优先级（低 → 高）：
      1. 基线：bf16（支持时）或 fp16
      2. 用户显式指定 quant_weight_dtype（非 auto）
      3. 顾问建议 —— 仅在 quant_apply=True 且该项 precision_checked=True 时生效

    返回 dict: {weight, kv, applied, source, warnings}
    """
    prof = profile or (plan.profile if plan else probe_device())
    baseline = "bf16" if prof.bf16 else "fp16"
    out: dict[str, Any] = {
        "weight": baseline,
        "kv": getattr(cfg, "quant_kv_dtype", "fp16") or "fp16",
        "applied": False,
        "source": "baseline",
        "warnings": [],
    }

    if plan is None:
        plan = plan_from_config(cfg, profile=prof)
    if plan is None:
        out["source"] = "advisor-disabled"
        return out

    # 2. 用户强制指定
    forced = (getattr(cfg, "quant_weight_dtype", "auto") or "auto").strip().lower()
    if forced != "auto":
        hit = next((o for o in plan.options
                    if o.target == "weight" and o.dtype == forced), None)
        out["weight"] = forced
        out["source"] = "user-forced"
        if hit is not None and hit.verdict == "reject":
            out["warnings"].append(f"用户强制 weight={forced}，但顾问判定不可取：{hit.reason}")
        return out

    # 3. 顾问建议（需显式放开 apply）
    if not getattr(cfg, "quant_apply", False):
        out["warnings"].append("quant_apply=False，顾问仅出建议，实际精度保持基线")
        return out

    pick = plan.pick("weight")
    if pick is None:
        out["warnings"].append("顾问无可推荐的权重量化项")
        return out
    if not pick.precision_checked:
        out["warnings"].append(
            f"{pick.dtype} 未通过精度校验，拒绝自动生效（E10 局限 3）")
        return out

    out["weight"] = pick.dtype
    out["applied"] = True
    out["source"] = "advisor"
    return out


def _kv_release_ok(cfg: Any, out: dict[str, Any], plan: QuantPlan | None,
                   profile: DeviceProfile | None) -> bool:
    """KV 是否被允许低于基线精度。

    两条放行路径：用户在配置里**显式**点名了低精度 KV（fp8/int8/int4，已单独
    告警），或顾问的 kv 项通过实测精度门。除此之外一律不放行——逐层定档不得
    成为绕过精度门的后门。

    注意不能用「生效值 ≠ 基线」来判断强制：bf16 可用时配置里的默认 fp16 是
    常规基线而非用户选择，按那种写法会把 fp16 误判成强制低精度。
    """
    declared = str(getattr(cfg, "quant_kv_dtype", "") or "").strip().lower()
    if declared and declared not in ("auto", "fp16", "bf16"):
        return True
    if plan is None:
        return False
    try:
        opt = plan.pick("kv")
    except Exception:  # pragma: no cover - 顾问接口演进时的兜底
        return False
    if opt is None:
        return False
    if not getattr(opt, "precision_checked", False):
        return False
    return getattr(opt, "verdict", "reject") != "reject"


def resolve_runtime_dtypes(cfg: Any, plan: QuantPlan | None = None,
                           profile: DeviceProfile | None = None,
                           rank_plan: Any = None) -> dict[str, Any]:
    """``_resolve_base`` 的统一出口，可附带逐层定档（P0-4）。

    ``rank_plan`` 为 :class:`tds.kv.rank_budget.RankPlan`（或任何带 ``bits``
    列表的对象）。传入时：

    * 默认（不传）行为与改造前完全一致，输出里 ``kv_by_layer`` 为 None；
    * ``quant_apply=False`` 或 KV 未过实测精度门时，只在 ``warnings`` 里说明，
      **不改任何生效值**；
    * 放行时写 ``kv_by_layer``（逐层位宽）与 ``kv_by_layer_source``。
    """
    if plan is None:
        try:
            plan = plan_from_config(cfg, profile=profile)
        except Exception:  # pragma: no cover - 配置异常时退回原路径
            plan = None
    out = _resolve_base(cfg, plan=plan, profile=profile)
    out.setdefault("kv_by_layer", None)
    out.setdefault("kv_by_layer_source", "")

    if rank_plan is None:
        return out
    bits = getattr(rank_plan, "bits", None) or []
    if not bits:
        out["warnings"].append("逐层定档为空（无层数据），不生效")
        return out
    if not getattr(cfg, "quant_apply", False):
        out["warnings"].append("quant_apply=False，逐层定档仅作建议，不生效")
        return out
    if not _kv_release_ok(cfg, out, plan, profile):
        out["warnings"].append("KV 量化未通过实测精度门，逐层定档不生效（不降档）")
        return out
    out["kv_by_layer"] = [float(b) for b in bits]
    out["kv_by_layer_source"] = "rank_participation"
    out["applied"] = True
    return out


__all__ = [
    "DeviceProfile", "QuantOption", "QuantPlan",
    "advise", "probe_device", "load_profile",
    "plan_from_config", "resolve_runtime_dtypes",
    "SM_MIN_FP8_NATIVE",
]
