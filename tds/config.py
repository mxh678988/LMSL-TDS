"""全局配置与八卦八域定义。"""
import logging
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from ._winfs import file_absent, posix_unlink

# 八卦八域：语义分类索引的八个"域"
BAGUA_DOMAINS = {
    "qian":    "乾坤·系统指令与角色规则（永久驻留）",
    "duihua":  "对话·多轮上下文",
    "jiansuo": "检索·RAG 文档片段",
    "daima":   "代码·代码与结构化任务",
    "tuxiang": "图像·图像生成与编辑上下文",
    "shipin":  "视频·视频生成上下文",
    "gongju":  "工具·工具描述与调用协议",
    "qita":    "其他·冷数据",
}

YANG = "yang"  # 阳：热（近期将使用，倾向驻留最快层）
YIN = "yin"    # 阴：冷（低频/历史，倾向下沉）

# 八卦加权动态阈值：各域 keep_steps 基准值
# 对话上下文长、代码逻辑连续 → 大 keep_steps；检索短、工具短暂 → 小 keep_steps
BAGUA_KEEP_STEPS = {
    "qian":    1,    # 乾坤：系统指令，永久保护（通过 pinned 而非 keep_steps）
    "duihua":  3,    # 对话：上下文连贯，多轮复用
    "jiansuo": 2,    # 检索：片段复用率中等
    "daima":   2,    # 代码：逻辑连续，块间引用
    "tuxiang": 2,    # 图像：单次为主，偶有迭代
    "shipin":  1,    # 视频：单次生成为主
    "gongju":  1,    # 工具：短暂调用
    "qita":    1,    # 其他：默认保守
}

# 八卦域优先级（分类分数并列时的 tie-break 顺序，前 = 优先）
# 重资源域（视频/图像）优先保护，其次代码/对话；乾坤最高
BAGUA_PRIORITY = ["qian", "shipin", "tuxiang", "daima", "duihua", "jiansuo", "gongju", "qita"]

# KV Cache 分页大小配置
TDS_PAGE_SIZE_TOKENS = 128  # 每页 token 数量
TDS_PAGE_SIZE_BYTES = TDS_PAGE_SIZE_TOKENS * 2 * 64  # 每页字节数（128 tokens * 2 dims * 64 bytes per element）


@dataclass
class TDSConfig:
    """调度层配置。默认保守，避免 OOM。"""
    vram_budget_mb: int = 10788      # 可用预算上限（MB，**已扣预留**）· Phase0 实测校准 = 12288 - 1500
    reserve_mb: int = 1500           # 预留显存（仅用于解释预算来源与运行期 headroom，不得再减一次）
    chunk_tokens: int = 256          # 分层块粒度（行业默认，兼顾 I/O 与复用）
    ssd_tier_root: str = "D:\\"      # 分层 SSD 落盘区（C 盘剩余紧张，禁用）
    keep_steps: int = 1              # 默认"下次使用距离"阈值（八卦加权后将覆盖）
    prefetch_enabled: bool = False   # 预取开关（默认关闭，保守起步）
    pressure_guard: bool = True      # 显存压力保护
    pressure_ratio: float = 0.92     # 压力触发阈值（>= 即进入四象·高压力）
    frozen_ratio: float = 0.98       # 冻结阈值（>= 即进入四象·冻结）
    trace_maxlen: int = 200          # 决策轨迹环形缓冲容量（条），长跑不增长
    log_level: str = "INFO"

    # ---- 自动量化顾问（quant_advisor）：只给建议，不改行为 ----
    # 顾问按本机能力（sm / dtype / 可用显存 / H2D 带宽）判定哪些量化真能兑现收益，
    # 拒绝"看着省显存、实际更慢"的伪收益配置。
    quant_advisor_enabled: bool = True   # 顾问是否参与决策
    quant_apply: bool = False            # 顾问建议是否真正作用于运行时（默认关，要求精度已校验）
    quant_weight_dtype: str = "auto"     # auto = 由顾问按硬件定；否则强制指定
    quant_kv_dtype: str = "fp16"         # KV 精度，默认 fp16（E10 局限 3：fp8 精度未测）


# ---- 配置落地：配了就要用，否则删掉 ----
# R-05 的反面教训：字段声明了却无人读取，等于「声称有能力、实际没这回事」。
# 下面两个函数是 ssd_tier_root 与 log_level 的唯一读取方，保证配置不悬空。

_VALID_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def apply_log_level(level: Optional[str] = None, cfg: Optional[TDSConfig] = None) -> str:
    """把 log_level 真正作用到 ``tds`` 命名空间的 logger 上。

    只动 ``tds`` 这一支，不改全局 root，避免污染宿主（ComfyUI 等）的日志配置。
    非法级别不抛异常，回落 INFO 并记一条 WARNING——配置写错不该让调用方崩掉。

    Returns:
        最终生效的级别名。
    """
    raw = level if level is not None else (cfg or TDSConfig()).log_level
    name = str(raw).strip().upper()
    logger = logging.getLogger("tds")
    if name not in _VALID_LEVELS:
        logger.warning("配置 log_level=%r 非法，回落 INFO", raw)
        name = "INFO"
    logger.setLevel(getattr(logging, name))
    return name


#: 探针文件名前缀/后缀：创建、清理、自愈扫描共用，避免多处各写一份字面量
_PROBE_PREFIX = ".tds_write_probe_"
_PROBE_SUFFIX = ".tmp"


def _remove_probe(path: str, attempts: int = 12) -> bool:
    """删除探针文件，返回原路径是否**真的**空出来。

    Windows 上刚写完就删的文件会被杀软扫描/索引服务短暂持有，``os.remove``
    抛 ``PermissionError``；早先依赖 ``O_TEMPORARY`` 让 CRT 在 close 时删除，
    而 CRT 的 DeleteFile 失败是**静默**的，于是偶发留下 ``.tds_write_probe_*.tmp``
    残渣（历史门禁里"探针残留型失败"的根因）。改为显式删除 + 退避重试，
    仍删不掉就把文件改名隔离，保证原路径立刻消失。

    重试窗按 0.02s 起步递增、单次上限 0.25s、合计约 1.5s：满负荷整跑里占用
    能持续到亚秒级，8×0.02s 递增（合计 0.72s）不够。返回值一律以
    ``file_absent(path)`` 为准，不再"改名成功就宣称删掉了"——早先正是这种
    自我加冕让"返回 True 但文件还在"的残渣躲过了门禁。这里不能退回
    ``os.path.exists``：Windows 上被占用时 ``os.stat`` 抛 ``PermissionError``，
    ``os.path.exists`` 吞成 ``False``，会把没删掉当成已删掉。
    """
    for i in range(attempts):
        try:
            os.remove(path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            # 先走「只摘名字」那条路：外部扫描进程持着句柄时 os.remove 整笔失败，
            # 但带 POSIX 语义的删除仍能让名字立刻消失，不必等对方松手。
            if posix_unlink(path) and file_absent(path):
                return True
            time.sleep(min(0.02 * (i + 1), 0.25))
    stale = "{}.stale-{}".format(path, uuid.uuid4().hex[:8])
    try:
        os.replace(path, stale)
    except FileNotFoundError:
        return True
    except OSError:
        return file_absent(path)
    for _ in range(5):
        try:
            os.remove(stale)
            break
        except FileNotFoundError:
            break
        except OSError:
            time.sleep(0.12)
    return file_absent(path)


def _sweep_probe_residue(root: Path, window: float = 0.6) -> int:
    """清掉 ``root`` 里残留的探针文件，返回最后一次扫描仍剩下的个数。

    为什么需要"扫窗"而不是删完就走：探针只在"写一下 → 立刻删"之间存在几毫秒，
    满负荷整跑时这个窗口会被拉长，于是出现"本函数刚清完、另一路并发探测又写进
    一个"的竞态，目录看起来仍不干净（门禁里"探针残留型失败"的另一半原因）。
    这里在 ``window`` 时间窗内反复扫，扫干净即返回；到点仍有残留则如实报数，
    由调用方判定为不可用，而不是留一地残渣还宣称成功。
    """
    deadline = time.time() + max(window, 0.0)
    left = 0
    while True:
        try:
            pending = [p for p in root.iterdir()
                       if p.name.startswith(_PROBE_PREFIX) and p.name.endswith(_PROBE_SUFFIX)]
        except OSError:
            return 0
        left = len(pending)
        if not left:
            return 0
        for item in pending:
            _remove_probe(str(item), attempts=3)
        if time.time() >= deadline:
            return left


def ssd_tier_status(cfg: Optional[TDSConfig] = None) -> Tuple[bool, str]:
    """检查 SSD 分层落盘区是否真的可用。

    该层当前只做「声明 + 校验」，不做实际换出：落盘路径不可写时返回 (False, 原因)，
    调度器与调用方据此判断能不能把 SSD 当退路，而不是先搬过去再失败。

    Returns:
        ``(available, reason)``；available 为假时 reason 一定非空。
    """
    raw = str((cfg or TDSConfig()).ssd_tier_root).strip()
    if not raw:
        return False, "ssd_tier_root 为空，未配置落盘区"
    root = Path(raw)
    if not root.exists():
        return False, f"ssd_tier_root 不存在：{root}"
    if not root.is_dir():
        return False, f"ssd_tier_root 不是目录：{root}"
    # 探针必须唯一名：固定名在并发探测时会被对方当成自己的文件删掉。
    # 清理一律走 _remove_probe 的显式删除 + 退避重试 + 改名兜底：早先靠
    # O_TEMPORARY 让 CRT 在 close 时删，DeleteFile 失败是静默的，会偶发留残渣。
    # 先扫一遍历史残渣：本目录若本来就有前几轮留下的探针，探测再成功也说不清干净。
    _sweep_probe_residue(root)
    probe = str(root / ("%s%s%s" % (_PROBE_PREFIX, uuid.uuid4().hex[:12], _PROBE_SUFFIX)))
    flags = os.O_CREAT | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    cleaned = True
    fd = -1
    try:
        fd = os.open(probe, flags, 0o600)
        os.write(fd, b"1")
    except OSError as exc:
        return False, f"ssd_tier_root 不可写：{root}（{exc.__class__.__name__}）"
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        cleaned = _remove_probe(probe)
    if not cleaned:
        # 探针没清掉说明这个目录里的文件随时会被外部进程锁住：能写但不可靠，
        # 如实报不可用，而不是留一地残渣还宣称成功。
        return False, f"ssd_tier_root 探针无法清理（文件被占用）：{probe}"
    # 收尾再扫一遍：本进程删净了，但并发的另一路探测可能刚写进一个探针文件。
    if _sweep_probe_residue(root):
        return False, f"ssd_tier_root 探针无法清理（目录仍残留探针）：{root}"
    return True, f"ssd_tier_root 可用：{root}"
