# -*- coding: utf-8 -*-
"""E54：未登记落盘的**批量处置**——隔离与还原（dry-run 默认、二次确认才动盘）。

E53 把"宿主下载按钮拦不住"的后果变成了可见清单，但清单结尾那句"处置由你决定"其实把
用户推给了一个更难受的处境：107 份、464 GB 的孤儿，**不可能靠手点资源管理器处理**。
能力只到"看见"就等于没闭环——这一步补上处置动作。

设计取舍（全部是为了不把"看得见的用户资产"变成"看不见的已丢失资产"）：

* **只隔离，不删除**。处置 = 把文件挪到 ``models/_tds_quarantine/<批次>/<原相对路径>``，
  原名、原目录结构、体积、mtime 全部保留。删是不可逆的，而"可信度低"是一个随时会被
  推翻的判断（用户明天可能就想起来这是哪来的）；
* **dry-run 是默认值**。``plan()`` 只出方案，``apply()`` 必须显式 ``confirm=True``；
  CLI 还要再叠 ``--apply --yes``。少一层都执行不了；
* **计划指纹防偷换**。``apply()`` 不信任传入的清单，而是按同一组过滤条件**重算一遍**
  并与 ``plan_id`` 比对：文件被替换、体积变了、多出来的新孤儿，一律拒绝执行，要求重新
  dry-run。没有这一步，"确认时看到的" 和 "实际被移动的" 会悄悄不是同一批东西；
* **处置单元是组，不是文件**。一个 5 分片模型只挪走 2 片，比不挪更坏——剩下的残片会
  变成新的"散落"。审计已按组分行，处置就整行一起走；
* **不碰 repair 归档**。``*.bad-<时间戳>`` 是内容核对判坏的刻意备份，``repair-undo``
  才是它的正路。把它卷进"清理来源不明"里，等于替用户销毁了唯一的回退副本；
* **有上限**。单次 500 个文件 / 200 GB 封顶，超了就拒绝执行并要求分批。批量工具最危险
  的失败模式是"一把梭"，上限是硬刹车，不提供 force 开关；
* **还原不依赖 manifest**。隔离目录的层级本身就是原始路径，manifest 只用来显示体积与
  时间。哪怕写到一半断电，文件和还原能力都还在。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import audit as audit_mod
from . import catalog as catalog_mod
from . import intake as intake_mod
from . import provenance as provenance_mod
from . import selftest as sf

__all__ = [
    "QUARANTINE_DIR",
    "MANIFEST_NAME",
    "DISPOSABLE_KINDS",
    "KIND_TEXT",
    "MAX_FILES",
    "MAX_BYTES",
    "TRACE_KINDS",
    "TRACE_LIMIT",
    "plan",
    "split_waves",
    "apply",
    "restore",
    "list_batches",
    "describe",
]

#: 隔离区目录名（位于 ``models`` 根下）。审计会整体跳过它，否则处置动作自己会
#: 制造出新的"未登记落盘"，越清理越乱。
QUARANTINE_DIR = audit_mod.QUARANTINE_DIR

#: 批次清单文件名
MANIFEST_NAME = "manifest.json"

#: 允许处置的类别。``archived``（repair 归档）**故意不在内**。
DISPOSABLE_KINDS: Tuple[str, ...] = (
    audit_mod.KIND_UNREGISTERED,
    audit_mod.KIND_STRANDED,
    audit_mod.KIND_PARTIAL,
    audit_mod.KIND_EMPTY,
)

KIND_TEXT: Dict[str, str] = {
    audit_mod.KIND_UNREGISTERED: "来源不明",
    audit_mod.KIND_STRANDED: "散落",
    audit_mod.KIND_PARTIAL: "下载中间态",
    audit_mod.KIND_EMPTY: "0 字节残骸",
    audit_mod.KIND_ARCHIVED: "repair 归档",
}

#: 单批文件数上限：批量工具最危险的失败模式是"一把梭"
MAX_FILES = 500
#: 单批体积上限（200 GiB）
MAX_BYTES = 200 * 1024 ** 3

#: 哪些类别值得先反查来源。``empty``（0 字节残骸）没有内容可查，查了也是白读盘。
TRACE_KINDS: Tuple[str, ...] = (
    audit_mod.KIND_UNREGISTERED,
    audit_mod.KIND_STRANDED,
    audit_mod.KIND_PARTIAL,
)

#: 单次计划最多反查多少个文件（每个文件要读头部，107 份大分片约几百 MB I/O）。
#: 超出预算的文件**不进批次**——"没查清就先别动"，比"没查就按垃圾处理"安全。
TRACE_LIMIT = 200

#: 拆批命令的字符预算：超过这个长度，复制粘贴到 PowerShell 里就不现实了
_COMMAND_MAX_CHARS = 1500


def _mb(value: Any) -> float:
    try:
        return round(float(value or 0) / (1024.0 * 1024.0), 1)
    except (TypeError, ValueError):
        return 0.0


def _clip(text: Any, limit: int) -> str:
    """按字符数截断（带省略号），并压掉换行——证据要能塞进一行里显示。"""
    raw = " ".join(str(text or "").split())
    if len(raw) <= limit:
        return raw
    return raw[: max(0, limit - 1)] + "…"


def _batch_id(now: Optional[datetime] = None) -> str:
    return (now or datetime.now()).strftime("%Y%m%d-%H%M%S")


def _rel_of(row_dir: str) -> str:
    """审计行里的 ``dir`` 是给人看的（根目录记成 ``.``），这里换回相对路径。"""
    raw = str(row_dir or "")
    return "" if raw in ("", ".") else raw.replace("\\", "/")


def _abs(root: str, rel: str, name: str) -> str:
    if rel:
        return os.path.join(root, rel.replace("/", os.sep), name)
    return os.path.join(root, name)


def _norm_kinds(kinds: Optional[Iterable[str]]) -> Tuple[List[str], List[str]]:
    """归一处置类别：返回 ``(合法类别, 被拒绝的类别)``。空列表不算合法输入。"""
    got: List[str] = []
    bad: List[str] = []
    for raw in kinds or ():
        kind = str(raw or "").strip().lower()
        if not kind:
            continue
        if kind in DISPOSABLE_KINDS:
            if kind not in got:
                got.append(kind)
        else:
            if kind not in bad:
                bad.append(kind)
    return got, bad


def _shrink_dirs(dirs: Sequence[str]) -> List[str]:
    """去掉被外层父目录覆盖的子目录。

    处置的 ``dirs`` 是前缀匹配：同时传 ``unet`` 与 ``unet/sub``，实际会处置
    ``unet`` 整棵子树——体积重复计算，批次会被撑破。这里只留最外层。
    """
    kept: List[str] = []
    for raw in dirs:
        name = str(raw or "").strip().replace("\\", "/").strip("/")
        if not name or name == ".":
            continue
        if name in kept:
            continue
        if any(name == k or name.startswith(k + "/") for k in kept):
            continue
        kept = [k for k in kept if not k.startswith(name + "/")]
        kept.append(name)
    return kept


def _wave_command(
    root: str, kinds: Sequence[str], dirs: Sequence[str], include_last_copy: bool = False
) -> str:
    """给一个批次拼"复制即用"的命令（不带 --plan-id：批次本身就是小批）。"""
    parts = ["python -m tds.registry.cli dispose", '--to "{}"'.format(root)]
    for kind in kinds:
        parts.append("--kind {}".format(kind))
    for name in dirs:
        parts.append('--dir "{}"'.format(name))
    if include_last_copy:
        parts.append("--include-last-copy")
    parts.extend(["--apply", "--yes"])
    return " ".join(parts)


def split_waves(
    groups: Sequence[Dict[str, Any]],
    root: str,
    max_files: int = MAX_FILES,
    max_bytes: int = MAX_BYTES,
) -> List[Dict[str, Any]]:
    """把超上限的清单拆成若干**单批不超限**的可执行批次。

    真实盘上 464 GB 的孤儿不可能一批处置完；只回一句"超上限，请自己拆批"等于给了
    一句正确的废话。这里按"同目录不拆散 + 大块优先"贪心装箱，直接给出第 1、2、3 批
    要执行的命令；自身就超上限的目录单独列出，并说明只能抬高 --max-gb。
    """
    usable = [g for g in groups if g.get("files")]
    ordered = sorted(
        usable,
        key=lambda g: (str(g.get("dir") or ""), -int(g.get("bytes") or 0)),
    )
    waves: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None

    def _fresh() -> Dict[str, Any]:
        return {"groups": [], "dirs": [], "kinds": [], "files": 0, "bytes": 0,
                "fits": True, "reason": ""}

    for group in ordered:
        files = int(group.get("file_count") or 0)
        size = int(group.get("bytes") or 0)
        if files > max_files or size > max_bytes:
            if cur and cur["groups"]:
                waves.append(cur)
            cur = None
            over = _fresh()
            over.update({
                "groups": [group],
                "dirs": [str(group.get("dir") or "")],
                "kinds": [str(group.get("kind") or "")],
                "files": files,
                "bytes": size,
                "fits": False,
                "reason": "单个目录自身即超单批上限，需 --max-gb 抬高上限或手工拆目录",
            })
            waves.append(over)
            continue
        if cur is None:
            cur = _fresh()
        elif cur["files"] + files > max_files or cur["bytes"] + size > max_bytes:
            waves.append(cur)
            cur = _fresh()
        cur["groups"].append(group)
        cur["files"] += files
        cur["bytes"] += size
        name = str(group.get("dir") or "")
        if name not in cur["dirs"]:
            cur["dirs"].append(name)
        kind = str(group.get("kind") or "")
        if kind not in cur["kinds"]:
            cur["kinds"].append(kind)
    if cur and cur["groups"]:
        waves.append(cur)

    out: List[Dict[str, Any]] = []
    for index, wave in enumerate(waves, 1):
        dirs = _shrink_dirs(wave["dirs"])
        has_lc = any(g.get("last_copy") for g in wave["groups"])
        candidate = (
            _wave_command(root, wave["kinds"], dirs, include_last_copy=has_lc)
            if wave["fits"] else ""
        )
        # 命令太长就没法复制粘贴（真机上 15 个目录约 600 字符仍可用，按长度而不是
        # 目录个数卡阈值）；超长时退回"用 --min-mb 递进拆批"的说法，不硬塞半条命令
        command = candidate if len(candidate) <= _COMMAND_MAX_CHARS else ""
        reason = wave["reason"]
        if not command and not reason:
            reason = (
                "本批目录过多（{} 个），拼出的命令过长；请改用 --min-mb 递进拆批"
                .format(len(dirs))
            )
        out.append({
            "index": index,
            "dirs": dirs,
            "kinds": list(wave["kinds"]),
            "files": int(wave["files"]),
            "bytes": int(wave["bytes"]),
            "mb": _mb(wave["bytes"]),
            "fits": bool(wave["fits"]),
            "reason": reason,
            "command": command,
        })
    return out


def _norm_allow(paths: Optional[Iterable[str]], root: str) -> List[str]:
    """把用户给的点名清单归一成 ``dir/name``（小写、正斜杠、去重排序）。

    归一很重要：``--allow E:\\models\\unet\\a.safetensors`` 与
    ``--allow unet/a.safetensors`` 必须是同一个东西，否则用户在 Windows 上复制
    绝对路径过来，一份都对不上，却看不出是格式问题还是路径写错了。
    排序是为了让同一组点名在两次计划里得到同一个指纹。
    """
    out: set = set()
    for raw in paths or ():
        s = str(raw or "").strip().strip('"').strip("'")
        if not s:
            continue
        s = s.replace("\\", "/")
        if os.path.isabs(str(raw).strip().strip('"').strip("'")) or s.startswith("/"):
            try:
                s = os.path.relpath(os.path.abspath(str(raw).strip().strip('"')),
                                    os.path.abspath(root))
            except (ValueError, OSError):
                pass
            s = s.replace("\\", "/")
        while s.startswith("./"):
            s = s[2:]
        out.add(s.lower())
    return sorted(out)


def _plan_id(rows: Sequence[Dict[str, Any]], root: str, kinds: Sequence[str]) -> str:
    """计划指纹：类别 + (kind, dir, name, size) 的稳定序列化。

    体积进指纹是刻意的——同名文件被换成另一个体积，就是"你确认的那批"已经不在了。
    """
    digest = hashlib.sha256()
    digest.update(os.path.realpath(root).encode("utf-8", "replace"))
    digest.update(b"\x00kinds\x00")
    digest.update(",".join(sorted(kinds)).encode("utf-8", "replace"))
    for row in rows:
        for item in row.get("files") or ():
            # E66："是不是唯一副本"也进指纹：同一份文件从"主干还有"变成"主干已无"
            # （上游删了文件/换了 refs），处置的危险程度就变了，不能沿用旧确认
            line = "{}\x00{}\x00{}\x00{}\x00{}".format(
                row.get("kind"), row.get("dir"), item.get("name"),
                item.get("size"), int(bool(row.get("last_copy"))),
            )
            # E68：是"整批放开"还是"逐份点名放开"，同意书的性质不同，指纹也该不同
            line = "{}\x00{}".format(line, int(bool(row.get("last_copy_allowed"))))
            digest.update(b"\x00row\x00")
            digest.update(line.encode("utf-8", "replace"))
    return digest.hexdigest()[:32]


def _cand_dst(dst: str) -> str:
    """隔离落点重名就续 ``-2`` ``-3``，**绝不覆盖**既有隔离文件。

    E69：后缀要插在扩展名之前（``x-2.safetensors``），不能拼在最后
    （``x.safetensors-2``）——拼在后面会把扩展名毁掉，还原出来的文件
    ComfyUI 直接认不出。
    """
    if not os.path.exists(dst):
        return dst
    stem, ext = os.path.splitext(dst)
    idx = 2
    while True:
        cand = "{}-{}{}".format(stem, idx, ext)
        if not os.path.exists(cand):
            return cand
        idx += 1


def _free_batch(qbase: str, base_id: str) -> str:
    """批次名撞车就顺延（``20261029-101010-2``）。

    批次名只精确到秒，同一秒连跑两次就会撞上；撞了就换批次名，别让文件名去替
    批次让路——隔离落点一旦被改名，还原就回不到原位。
    """
    if not os.path.isdir(os.path.join(qbase, base_id)):
        return base_id
    idx = 2
    while True:
        cand = "{}-{}".format(base_id, idx)
        if not os.path.isdir(os.path.join(qbase, cand)):
            return cand
        idx += 1


def _trace_gate(
    root: str,
    rel_dir: str,
    name: str,
    size: int,
    catalog: Optional[Dict[str, Any]],
    budget_left: int,
    intake_store: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """处置前的一道**只读**问询：这份文件能不能自证来源？

    返回 ``(kept, row)``。``kept=True`` 表示"别动它"，分两种：

    * 反查给出 ``level=pass``（identity / hf_repo / ledger_family）——它能说清自己
      是谁、从哪来，属于"待确认"而不是"来源不明"，挪走等于把线索一起关进隔离区；
    * **没查清**（超出本轮反查预算 / 反查自身出错）——``unchecked=True``。这一支刻意
      也返回 True：没查过就当垃圾处理，与 E56 "结论永不作闸" 的方向相反，会害人。

    ``kept=False`` 只代表"查过了、且没有强证据"，它照旧进批次，处置口径与 E54 一致。
    本函数绝不写盘、绝不改文件，异常一律降级。
    """
    rel = "{}/{}".format(rel_dir, name) if rel_dir else name
    row: Dict[str, Any] = {
        "rel": rel,
        "name": name,
        "size": int(size),
        "mb": _mb(size),
        "verdict": provenance_mod.VERDICT_UNKNOWN,
        "verdict_text": "",
        "level": "warn",
        "labels": [],
        "advice": "",
        "unchecked": False,
        # E66：唯一副本标记。反查通过与否都要如实带上——它决定这份文件能不能一键清
        "last_copy": False,
        "last_copy_refs": [],
        "why": "",
    }
    if budget_left <= 0:
        row["unchecked"] = True
        row["why"] = "超出本轮反查预算，没查清就不动它"
        return True, row
    try:
        payload = provenance_mod.provenance(
            to=root, rel=rel, catalog=catalog, intake_store=intake_store
        )
    except Exception as exc:  # noqa: BLE001 —— 反查坏掉不能反过来把文件判成垃圾
        row["unchecked"] = True
        row["why"] = "反查出错（{}），未查清先不处置".format(exc)
        return True, row

    verdict = str(payload.get("verdict") or provenance_mod.VERDICT_UNKNOWN)
    row["verdict"] = verdict
    row["verdict_text"] = payload.get("verdict_text") or ""
    row["level"] = payload.get("level") or "warn"
    row["labels"] = list(payload.get("labels") or ())
    row["advice"] = payload.get("advice") or ""
    # E66：反查已经把"main 内还有没有这份文件"查出来了，别在这里丢掉——
    # 它不改变 verdict，但决定这份文件是不是本地唯一一份。
    hf = ((payload.get("evidence") or {}).get("hf_cache") or {})
    if hf.get("missing_in_main"):
        row["last_copy"] = True
        row["last_copy_refs"] = list(hf.get("ref_names") or ())[:3]
    if row["level"] == "pass":
        # 证据可能很长（safetensors 的 config 值能到上百字符），这里只留"够看的"：
        # 每项截断 + 整体封顶，否则 CLI/面板会被一行几百字的证据糊住。
        detail = "；".join(
            _clip(label, 48) for label in row["labels"][:2]
        )
        why = "已自证来源：{}{}".format(
            row["verdict_text"] or verdict, "（{}）".format(detail) if detail else ""
        )
        if row["last_copy"]:
            # 能说清来源 ≠ 随处可得：主干里没有这一份，重下补不回来
            why += "；但 refs/main 内已无同名文件，本地这份可能是唯一副本"
        row["why"] = _clip(why, 180)
        return True, row
    return False, row


def _traced_text(
    rows: Sequence[Dict[str, Any]], total_bytes: int, checked: int, budget: int
) -> str:
    """把"被摘出去的那些"压成一句人话，CLI/面板共用同一套措辞。"""
    if not rows:
        return "已反查 {} 份，未发现能自证来源的文件（处置口径与原来一致）".format(checked)
    proven = [r for r in rows if not r.get("unchecked")]
    pending = [r for r in rows if r.get("unchecked")]
    by_text: Dict[str, int] = {}
    for row in proven:
        key = row.get("verdict_text") or row.get("verdict") or "unknown"
        by_text[key] = by_text.get(key, 0) + 1
    parts: List[str] = []
    if proven:
        parts.append(
            "{} 份已自证来源（{}）".format(
                len(proven),
                "、".join("{} {}".format(v, k) for k, v in by_text.items()),
            )
        )
    if pending:
        parts.append("{} 份未查清（反查预算 {}）".format(len(pending), budget))
    return "其中 {} 份（{} MB）不进本批，只列待确认：{}".format(
        len(rows), _mb(total_bytes), "；".join(parts)
    )


def _last_copy_text(rows: Sequence[Dict[str, Any]], held: bool) -> str:
    """把"唯一副本"压成一句人话：为什么拦、拦了几份、放开要怎么开口子。"""
    if not rows:
        return "未发现唯一副本"
    # E68：被点名放行的与仍被拦下的必须分开算——把两类混成一个数字，用户看到
    # "106 份唯一副本"会以为一份都没放开，或反过来以为全都放开了
    held_rows = [r for r in rows if r.get("held")]
    rel_rows = [r for r in rows if r.get("allowed")]
    total = sum(int(r.get("size") or 0) for r in rows)
    # E67：两种来历分开说。路径在 HF 布局里的，是 refs/main 没了同名；散片是缓存
    # 里连同名同体积的替代都找不到。混成一句话会让用户以为都能"重下补回来"。
    def _cause(seq: Sequence[Dict[str, Any]]) -> str:
        """来历构成要按"这一段讲的是哪些行"来算。

        E68：分开算之后，"105 份本批不动"后面跟一句"106 份是散片"会让人
        对不上账——多出来那份正是刚被点名放行的。
        """
        by_hf = sum(1 for r in seq if r.get("layout") == "hf")
        by_loose = len(seq) - by_hf
        reason = []
        if by_hf:
            reason.append("{} 份的 refs/main 里已无同名文件".format(by_hf))
        if by_loose:
            reason.append(
                "{} 份在 HF 缓存里找不到同名同体积的替代、账本也没认领".format(by_loose)
            )
        return "；".join(reason) or "删了重下补不回来"

    why = _cause(held_rows or rows)
    if held_rows:
        text = (
            "另有 {} 份（{:.1f} MB）是本地唯一副本，本批不动：{}，删了重下补不回来。"
            "确认要处置请加 --include-last-copy（整批）或 --allow <相对路径>（逐份）".format(
                len(held_rows), _mb(sum(int(r.get("size") or 0) for r in held_rows)), why
            )
        )
        if rel_rows:
            text = "{}；另有 {} 份（{:.1f} MB）已按点名放行、含在本批".format(
                text,
                len(rel_rows),
                _mb(sum(int(r.get("size") or 0) for r in rel_rows)),
            )
        return text
    if rel_rows and held:
        return (
            "{} 份（{:.1f} MB）是本地唯一副本，全部已按点名放行、含在本批：{}；"
            "它们删了重下补不回来，只能靠 tds dispose --restore 从隔离区取回".format(
                len(rel_rows), _mb(total), why
            )
        )
    return (
        "{} 份（{:.1f} MB）标为本地唯一副本：{}，删了重下补不回来"
        "（已按 --include-last-copy 放进本批，执行时仍需再确认）".format(
            len(rows), _mb(total), why
        )
    )


def plan(
    to: Optional[str] = None,
    kinds: Optional[Iterable[str]] = None,
    catalog: Optional[Dict[str, Any]] = None,
    limit: int = 1000,
    dirs: Optional[Iterable[str]] = None,
    min_mb: float = 0.0,
    batch: Optional[str] = None,
    max_files: Optional[int] = None,
    max_bytes: Optional[int] = None,
    skip_traced: bool = False,
    trace_limit: Optional[int] = None,
    intake_store: Optional[Dict[str, Any]] = None,
    protect_last_copy: bool = True,
    allow: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """**只出方案，不动盘**：把审计清单按类别收成一批可执行的隔离计划。

    Parameters
    ----------
    kinds:
        必须显式给出（``unregistered`` / ``stranded`` / ``partial`` / ``empty``）。
        什么都不传等于"没说要处置什么"，直接拒绝——不做默认全选。
    dirs:
        只处置这些相对目录（前缀匹配），用于把超大清单拆成小批。
    min_mb:
        只处置不小于该体积的组，便于先清大头。
    skip_traced:
        **E57 回灌**：先跑一遍 E56 来源反查，把 ``identity`` / ``hf_repo`` /
        ``ledger_family``（即 level=pass，"这份能说清是谁下的"）的文件从批次里摘出去，
        只列进 ``traced`` 待确认名单。默认关闭，保持 E54 原有口径不变——是否相信反查
        结论去缩小处置范围，必须由人显式勾。
    trace_limit:
        本轮最多反查多少个文件，超出预算的文件同样**不进批次**（没查清就别动）。
        E62 起反查会一并核对下载登记（``intake``），因此这一步可能比原来多认出
        一些"有人下过它"的文件。
    intake_store:
        预先加载的下载登记表（E62）。不传则按默认路径读一次；批量循环里逐文件重读
        会把同一张表读几十遍，且中途被改会让结果出自两个版本。
    protect_last_copy:
        **E66 拦截层**，默认开启：落在 HF 快照里、但 ``refs/main`` 所指提交
        **已经没有同名文件**的候选，视作"本地唯一副本"，不进批次，只列进
        ``last_copy`` 名单。这类文件删了补不回——重下最新版不会把它带回来。
        它只需要 stat 与目录列举（不读内容），因此即使不开 ``skip_traced``
        也会执行；设成 False 才允许它们进批次（且仍单独成组、执行时需再确认）。
    allow:
        **E68 逐份放行**：给出具体文件的相对路径（``dir/name``，也接受绝对路径、
        反斜杠、以及不带目录的文件名），命中的唯一副本会进批次，未命中的仍拦下。
        与 ``protect_last_copy=False`` 的区别是"只放开点过名的这几份"，而不是把
        106 份一起交出去——这也是 ``--include-last-copy`` 之外更该被用的入口。

    Returns
    -------
    dict
        ``plan_id`` 供 :func:`apply` 校验；``refused=True`` 时附 ``reason``（类别非法 /
        超出上限 / 目录不可读），此时**绝不允许**执行。
    """
    started = time.monotonic()
    root = to if to is not None else sf.default_models_root()
    kinds_ok, kinds_bad = _norm_kinds(kinds)
    # 上限在调用时解析，保证测试或宿主调大 MAX_BYTES 后立即可见
    if max_files is None:
        max_files = MAX_FILES
    if max_bytes is None:
        max_bytes = MAX_BYTES
    if trace_limit is None:
        trace_limit = TRACE_LIMIT
    trace_limit = max(0, int(trace_limit))
    # E68：点名的相对路径先归一，后面每遇到一个候选取一次命中
    allow_paths = _norm_allow(allow, root)
    allow_set = set(allow_paths)
    allow_seen: set = set()
    out: Dict[str, Any] = {
        "ok": True,
        "dry_run": True,
        "available": False,
        "root": root,
        "batch": batch or _batch_id(),
        # E69：记住批次名是用户点的还是自己编的——自己编的撞车就顺延，
        # 用户点的撞车要拦下来问人，两者不能混成一种处理
        "batch_user": str(batch or "").strip(),
        "quarantine_dir": QUARANTINE_DIR,
        "kinds": kinds_ok,
        "rejected_kinds": kinds_bad,
        "dirs": [],
        "min_mb": float(min_mb or 0.0),
        "limit": int(limit),
        "plan_id": "",
        "groups": [],
        "moves": [],
        "totals": {"groups": 0, "files": 0, "bytes": 0, "mb": 0.0},
        "quarantined_files": 0,
        "quarantined_mb": 0.0,
        "limits": {"max_files": int(max_files), "max_bytes": int(max_bytes)},
        "exceeded": [],
        "waves": [],
        "wave_total": 0,
        "wave_hint": "",
        "refused": False,
        "reason": "",
        "warnings": [],
        "note": "",
        "skip_traced": bool(skip_traced),
        "trace_limit": trace_limit,
        # 反查命中（能自证来源）与"没查清"的文件都不进批次，但必须如实列出来，
        # 否则用户会以为计划已经覆盖了全部孤儿。
        "traced": {
            "count": 0,
            "mb": 0.0,
            "by_verdict": {},
            "rows": [],
            "text": "未做来源反查（--skip-traced 未开启）",
        },
        "protect_last_copy": bool(protect_last_copy),
        # E68：逐份放行清单。paths 是归一后的点名单（进 plan_id、进复算过滤条件），
        # unmatched 是"点了名但盘上没有"的条目——不报出来，用户会以为已经放过行了
        "allow": {
            "given": len(allow_paths),
            "matched": 0,
            "paths": allow_paths,
            "unmatched": [],
            "released_files": 0,
            "released_mb": 0.0,
        },
        "last_copy": {
            "count": 0,
            "mb": 0.0,
            "rows": [],
            "held": 0,
            "text": "未发现唯一副本",
        },
        "elapsed_s": 0.0,
    }

    if kinds_bad:
        out["refused"] = True
        out["reason"] = "不允许处置的类别：{}（repair 归档请用 repair-undo 还原）".format(
            "、".join(kinds_bad)
        )
        out["elapsed_s"] = round(time.monotonic() - started, 3)
        return out
    if not kinds_ok:
        out["refused"] = True
        out["reason"] = "未指定要处置的类别（unregistered/stranded/partial/empty 至少选一个）"
        out["elapsed_s"] = round(time.monotonic() - started, 3)
        return out

    try:
        report = audit_mod.audit(to=to, catalog=catalog, limit=max(1, int(limit)))
    except Exception as exc:  # noqa: BLE001 —— 处置必须 fail-soft，别把 CLI 打死
        out["ok"] = False
        out["refused"] = True
        out["reason"] = "审计不可用：{}".format(exc)
        out["elapsed_s"] = round(time.monotonic() - started, 3)
        return out

    out["available"] = bool(report.get("available"))
    out["quarantined_files"] = int(report.get("quarantined_files") or 0)
    out["quarantined_mb"] = float(report.get("quarantined_mb") or 0.0)
    if not out["available"]:
        out["refused"] = True
        out["reason"] = report.get("reason") or "落点目录不可读，无从处置"
        out["elapsed_s"] = round(time.monotonic() - started, 3)
        return out

    prefix_filter = [
        str(d or "").strip("/\\").replace("\\", "/") for d in (dirs or ()) if str(d or "").strip()
    ]
    min_bytes = max(0.0, float(min_mb or 0.0)) * 1024 * 1024
    out["dirs"] = list(prefix_filter)

    # 三阶段：先收齐候选，再按体积从大到小反查，最后按原顺序出计划。
    #
    # 为什么不按遍历顺序查：预算一旦不够（候选数 > trace_limit），"谁没查清"
    # 就由目录顺序随机决定，而真正该担心的是几个 GB 的大块头——它们既最该被
    # 说清来源，也最贵。按体积降序花预算，等于把有限预算用在大头身上，
    # "未查清"集中在小文件，风险面最小。
    pending: List[Dict[str, Any]] = []
    for row in report.get("orphans") or []:
        kind = str(row.get("kind") or "")
        if kind not in kinds_ok:
            continue
        rel = _rel_of(row.get("dir"))
        if prefix_filter and not any(
            rel == p or rel.startswith(p + "/") for p in prefix_filter
        ):
            continue
        if float(row.get("bytes") or 0) < min_bytes:
            continue
        for name in row.get("files") or ():
            path = _abs(root, rel, name)
            try:
                size = int(os.path.getsize(path))
            except OSError as exc:
                # 计划生成期间文件被删/被改名：不猜、不静默当 0，报出来
                out["warnings"].append("{} 读不到大小（{}），已从计划剔除".format(path, exc))
                continue
            pending.append({
                "kind": kind,
                "kind_text": KIND_TEXT.get(kind, kind),
                "rel": rel,
                "name": name,
                "size": size,
                "advice": row.get("advice") or "",
                "hint_key": row.get("hint_key") or "",
            })
            # E68：点名只对"盘上真有、且通过了类别/目录/体积过滤"的文件生效；
            # 命中的点名单项记下来，才好把"点了名却没有"的条目单独报出去
            if allow_set:
                rel_key = ("{}/{}".format(rel, name) if rel else name).lower()
                for p in (rel_key, name.lower()):
                    if p in allow_set:
                        pending[-1]["allow_hit"] = True
                        allow_seen.add(p)

    # E66：唯一副本拦截。只 stat + 列举 refs/snapshots 目录，不读内容，所以既不占
    # 反查预算，也在 skip_traced 关闭时照跑——默认口径恰恰最容易把这类文件当垃圾
    # 一起清掉，而它们恰恰是唯一删了补不回来的那批。
    lc_held: set = set()
    lc_rows: List[Dict[str, Any]] = []
    lc_bytes = 0
    lc_released_bytes = 0
    # E67：先按 HF 布局跑一遍廉价探针；只要有一个候选不是 HF 布局（本机绝大多数
    # 散片都是这种），才去扫缓存建索引——扫一次给整批用，别按文件重复扫。
    probes: Dict[Tuple[str, str], Dict[str, Any]] = {}
    hf_index: Optional[Dict[str, Any]] = None
    local_index: Optional[Dict[str, Any]] = None
    loose = 0
    for cand in sorted(pending, key=lambda c: int(c["size"]), reverse=True):
        path = _abs(root, cand["rel"], cand["name"])
        try:
            probe = provenance_mod.last_copy_probe(path)
        except Exception as exc:  # noqa: BLE001 —— 拦截层自己坏掉，只能降级不能连带整批
            probe = {"error": "探针异常：{}".format(exc)}
        probes[(cand["rel"], cand["name"])] = probe
        if not probe.get("error") and probe.get("layout") == "loose":
            loose += 1
    if loose:
        try:
            local_index = provenance_mod.local_volume_index(root)
        except Exception as exc:  # noqa: BLE001 —— 盘上索引读不到就当没有
            local_index = None
            out["warnings"].append("本地同名体积索引建立失败（{}）".format(exc))
        try:
            hf_index = provenance_mod.hf_cache_index(root=root)
        except Exception as exc:  # noqa: BLE001 —— 缓存扫不动就当"没对照"
            hf_index = {"hubs": [], "truncated": False, "error": str(exc)}
            out["warnings"].append("HF 缓存索引建立失败（{}），散片按未对照处理".format(exc))
        out["local_index_files"] = int((local_index or {}).get("files") or 0)
        if (local_index or {}).get("truncated"):
            # 没扫完就可能漏掉盘上那份孪生：方向上是"多拦"，不会误放，但要说清
            out["warnings"].append(
                "本地同名体积索引扫到上限仍未扫完，散片可能被当成唯一副本拦下"
            )
        out["hf_cache"] = {
            "hubs": list((hf_index or {}).get("hubs") or ()),
            "repos": int((hf_index or {}).get("repos") or 0),
            "files": int((hf_index or {}).get("files") or 0),
            "truncated": bool((hf_index or {}).get("truncated")),
        }
        if (hf_index or {}).get("truncated"):
            out["warnings"].append(
                "HF 缓存索引扫到上限仍未扫完，散片一律不下「唯一副本」结论"
            )
        # 账本只做旁证：读不到不影响结论方向，只是少一条"可重下"的豁免
        loose_catalog = catalog
        if loose_catalog is None and any(
            (p or {}).get("layout") == "loose" for p in probes.values()
        ):
            try:
                loose_catalog = catalog_mod.load_catalog()
            except Exception:  # noqa: BLE001
                loose_catalog = None
    for cand in sorted(pending, key=lambda c: int(c["size"]), reverse=True):
        path = _abs(root, cand["rel"], cand["name"])
        probe = probes.get((cand["rel"], cand["name"])) or {}
        if probe.get("error"):
            out["warnings"].append(
                "{} 唯一副本探测失败（{}），本次按非唯一副本处理".format(
                    cand["name"], probe["error"]
                )
            )
            continue
        if probe.get("layout") == "loose" and loose:
            try:
                probe = provenance_mod.last_copy_probe(
                    path,
                    hub_index=hf_index,
                    catalog=loose_catalog,
                    local_index=local_index,
                )
            except Exception as exc:  # noqa: BLE001
                probe = {"error": "探针异常：{}".format(exc)}
                out["warnings"].append(
                    "{} 散片唯一副本探测失败（{}），本次按非唯一副本处理".format(
                        cand["name"], exc
                    )
                )
                continue
            if probe.get("error"):
                out["warnings"].append(
                    "{} 散片唯一副本探测失败（{}），本次按非唯一副本处理".format(
                        cand["name"], probe["error"]
                    )
                )
                continue
        unique = probe.get("unique")
        if unique is None:
            # 没查完的不许拿来拦，也不许拿来放行：如实记一句，让面板看得见空白
            if probe.get("why"):
                out["warnings"].append(
                    "{} 唯一副本未定（{}），按非唯一副本处理".format(
                        cand["name"], probe["why"]
                    )
                )
            continue
        if not unique:
            continue
        refs = list(probe.get("ref_names") or ())
        cand["last_copy"] = True
        cand["last_copy_refs"] = refs
        cand["last_copy_why"] = str(probe.get("why") or "")
        # E68：被点名的这一份属于"用户已经逐份表态"，与"按整批开关一律放开"不同，
        # 因此单独记 allowed：它既进批次，也仍然在 last_copy 名单里留痕
        released = bool(protect_last_copy and cand.get("allow_hit"))
        if released:
            cand["last_copy_allowed"] = True
            out["allow"]["released_files"] += 1
            lc_released_bytes += int(cand["size"])
            out["allow"]["released_mb"] = _mb(lc_released_bytes)
        if protect_last_copy and not released:
            lc_held.add((cand["rel"], cand["name"]))
            lc_bytes += int(cand["size"])
        lc_rows.append({
            "rel": "{}/{}".format(cand["rel"], cand["name"])
            if cand["rel"] else cand["name"],
            "name": cand["name"],
            "size": int(cand["size"]),
            "mb": _mb(cand["size"]),
            "kind": cand["kind"],
            "kind_text": cand["kind_text"],
            "ref_names": refs,
            "commit": str(probe.get("commit") or ""),
            "revision": str(probe.get("revision") or ""),
            # E67：hf=refs/main 里已无同名文件；loose=缓存里找不到替代
            "layout": str(probe.get("layout") or ""),
            # 能进这张表就说明三层否证都过了；这个字段是给面板看的——
            # 行里没有它，界面只能靠"被拦了"倒推，读起来就跟"判不出"混在一起
            "unique": True,
            "why": str(probe.get("why") or ""),
            "local_twins": list(probe.get("local_twins") or ())[:2],
            "ledger_keys": list(probe.get("ledger_keys") or ())[:3],
            "alt_sources": list(probe.get("alt_sources") or ())[:4],
            # 这一份是被本层拦下了，还是按 --include-last-copy / --allow 放进了批次
            "held": bool(protect_last_copy and not released),
            # E68：True 表示"是被点名单独放行"，回执里要能与"整批放开"分开说
            "allowed": released,
        })
    lc_rows.sort(key=lambda r: int(r.get("size") or 0), reverse=True)
    # E68：点了名却没在盘上找到的条目必须点出来。用户复制了 5 条路径、只有 2 条生效，
    # 若只报"已放行 2 份"，剩下 3 条会被当成"也放过行了"——那是按错的假设删文件。
    allow_missing = [p for p in allow_paths if p not in allow_seen]
    out["allow"]["matched"] = len(allow_paths) - len(allow_missing)
    out["allow"]["unmatched"] = allow_missing
    if allow_missing:
        out["warnings"].append(
            "点名清单里有 {} 条未匹配到可处置文件（路径写错 / 不在所选类别或目录内 / "
            "已不在盘上）：{}".format(
                len(allow_missing),
                "、".join(allow_missing[:5]) + ("…" if len(allow_missing) > 5 else ""),
            )
        )

    kept: set = set()
    trace_used = 0
    traced_rows: List[Dict[str, Any]] = []
    traced_bytes = 0
    traced_by_verdict: Dict[str, int] = {}
    if skip_traced:
        # 反查要读头部，账本只加载一次；plan 传进来的 catalog 优先（宿主已加载时省一次）
        try:
            trace_catalog = (
                catalog if catalog is not None else catalog_mod.load_catalog()
            )
        except Exception:  # noqa: BLE001 —— 账本读不到就退化成"无同族证据"，不阻断计划
            trace_catalog = {}
        shared_intake = intake_store
        if shared_intake is None and not intake_mod.disabled():
            try:
                shared_intake = intake_mod.load()
            except Exception:  # noqa: BLE001 —— 登记表读不到就当没有，反查自身会如实标注
                shared_intake = intake_mod.empty()
        for cand in sorted(pending, key=lambda c: int(c["size"]), reverse=True):
            if cand["kind"] not in TRACE_KINDS:
                continue
            if (cand["rel"], cand["name"]) in lc_held:
                # 反正不会进批次，别为它花反查预算（读头部是最贵的一步）
                continue
            if cand.get("allow_hit"):
                # E68：点名即等于"这一份我看过了"，再花预算反查一遍只是在替用户
                # 重新做他已经做完的判断；被拦下的那些仍照常反查
                continue
            kept_it, trace_row = _trace_gate(
                root=root,
                rel_dir=cand["rel"],
                name=cand["name"],
                size=cand["size"],
                catalog=trace_catalog,
                budget_left=max(0, trace_limit - trace_used),
                intake_store=shared_intake,
            )
            if not trace_row.get("unchecked"):
                trace_used += 1
            elif not trace_row.get("why"):
                trace_row["why"] = "超出本轮反查上限（{}），未查清先不处置".format(
                    trace_limit
                )
            if not kept_it:
                continue
            kept.add((cand["rel"], cand["name"]))
            traced_rows.append(trace_row)
            traced_bytes += int(cand["size"])
            # 未查清单独记一档：混进 unknown 会被读成"查过了、没证据"，
            # 而它其实是"预算不够、没问过"，两者的处置含义完全不同。
            verdict = (
                "unchecked"
                if trace_row.get("unchecked")
                else str(trace_row.get("verdict") or "unknown")
            )
            traced_by_verdict[verdict] = traced_by_verdict.get(verdict, 0) + 1

    if kept and lc_rows:
        # 反查已摘出的那份，往往也正好是"主干里没有"的唯一副本：同一份文件在两个
        # 名单里各报一次，MB 就被算了两遍，看着像多出几十 G。以反查名单为准，去重。
        def _pair_of(row: Dict[str, Any]) -> tuple:
            rel = str(row.get("rel") or "")
            head, _, name = rel.rpartition("/")
            return head, name

        remain: List[Dict[str, Any]] = []
        for row in lc_rows:
            pair = _pair_of(row)
            if pair in kept:
                lc_held.discard(pair)
                lc_bytes -= int(row.get("size") or 0)
                continue
            remain.append(row)
        lc_rows = remain

    groups: List[Dict[str, Any]] = []
    moves: List[Dict[str, Any]] = []
    total_files = 0
    total_bytes = 0
    for cand in pending:
        if (cand["rel"], cand["name"]) in kept:
            continue
        if (cand["rel"], cand["name"]) in lc_held:
            # 唯一副本：默认口径下永不进批次（protect_last_copy=True 时）
            continue
        rel = cand["rel"]
        items = [{"name": cand["name"], "size": cand["size"], "mb": _mb(cand["size"])}]
        size = int(cand["size"])
        group = None
        for existing in groups:
            if (
                existing["kind"] == cand["kind"]
                and existing["dir"] == (rel or ".")
                and bool(existing.get("last_copy")) == bool(cand.get("last_copy"))
                and bool(existing.get("last_copy_allowed"))
                == bool(cand.get("last_copy_allowed"))
            ):
                group = existing
                break
        if group is None:
            group = {
                "kind": cand["kind"],
                "kind_text": cand["kind_text"],
                "dir": rel or ".",
                "files": [],
                "file_count": 0,
                "bytes": 0,
                "mb": 0.0,
                "advice": cand["advice"],
                "hint_key": cand["hint_key"],
                # E66：唯一副本单独成组，绝不与同目录的普通孤儿混成一行，
                # 否则"这一组"里既有能补回的、又有补不回的，人看不出差别
                "last_copy": bool(cand.get("last_copy")),
                # E68：点名放行的那些也不跟被拦下的混在一起——它们的处置理由不同
                "last_copy_allowed": bool(cand.get("last_copy_allowed")),
            }
            groups.append(group)
        group["files"].append(items[0])
        group["file_count"] = len(group["files"])
        group["bytes"] += size
        group["mb"] = _mb(group["bytes"])
        total_files += 1
        total_bytes += size
        moves.append({
            "kind": cand["kind"],
            "src": "{}/{}".format(rel, cand["name"]) if rel else cand["name"],
            "name": cand["name"],
            "size": size,
            "last_copy": bool(cand.get("last_copy")),
        })

    out["groups"] = groups
    out["moves"] = moves
    out["totals"] = {
        "groups": len(groups),
        "files": total_files,
        "bytes": total_bytes,
        "mb": _mb(total_bytes),
    }
    if skip_traced:
        traced_rows.sort(key=lambda r: int(r.get("size") or 0), reverse=True)
        out["traced"] = {
            "count": len(traced_rows),
            "mb": _mb(traced_bytes),
            "by_verdict": dict(sorted(traced_by_verdict.items())),
            "rows": traced_rows,
            "budget": trace_limit,
            "checked": trace_used,
            "text": _traced_text(traced_rows, traced_bytes, trace_used, trace_limit),
        }
    if lc_rows:
        out["last_copy"] = {
            "count": len(lc_rows),
            "mb": _mb(lc_bytes if protect_last_copy else sum(r["size"] for r in lc_rows)),
            "rows": lc_rows,
            "held": len(lc_held),
            # E68：点过名、因此已进批次的份数与体积，与 held 严格互斥
            "released": int(out["allow"]["released_files"]),
            "released_mb": out["allow"]["released_mb"],
            # E67：两种判据分开计数，面板/回执才不会把散片说成"refs/main 没了"
            "hf_count": sum(1 for r in lc_rows if r.get("layout") == "hf"),
            "loose_count": sum(1 for r in lc_rows if r.get("layout") == "loose"),
            "text": _last_copy_text(lc_rows, bool(protect_last_copy)),
        }
    out["plan_id"] = _plan_id(groups, root, kinds_ok)

    if total_files > int(max_files):
        out["exceeded"].append(
            "文件数 {} 超过单批上限 {}".format(total_files, max_files)
        )
    if total_bytes > int(max_bytes):
        out["exceeded"].append(
            "体积 {} MB 超过单批上限 {} MB".format(
                _mb(total_bytes), int(_mb(max_bytes))
            )
        )
    if out["exceeded"]:
        out["refused"] = True
        # 拒绝之后必须给出出路：把整批拆成若干单批不超限的可执行批次。
        # 这一步仍只算不搬，命令是给用户复制到终端用的。
        out["waves"] = split_waves(
            groups, root, max_files=int(max_files), max_bytes=int(max_bytes)
        )
        out["wave_total"] = len(out["waves"])
        fit = [w for w in out["waves"] if w.get("fits")]
        out["wave_hint"] = (
            "已拆成 {} 批（其中 {} 批在单批上限内），按顺序逐批执行即可".format(
                len(out["waves"]), len(fit)
            )
            if out["waves"]
            else "没有可拆的批次"
        )
        out["reason"] = "{}：{}".format(
            "；".join(out["exceeded"]),
            out["wave_hint"] if out["waves"] else "请用 --dir 或 --min-mb 递进拆批",
        )

    if not groups:
        if skip_traced and out["traced"]["count"]:
            out["note"] = "所选类别下能处置的文件都已被反查摘出（见待确认名单），本批无需执行"
        elif out["last_copy"]["held"]:
            # E67：拦下的既有 refs/main 已删的，也有缓存里找不着替代的散片，
            # 不能统一说成"refs/main 内已无同名文件"，否则用户会按错的路径去补档
            lc_info = out["last_copy"]
            hf_n = int(lc_info.get("hf_count") or 0)
            loose_n = int(lc_info.get("loose_count") or 0)
            if hf_n and loose_n:
                why = "其中 {} 份 refs/main 已无同名文件、{} 份缓存里找不着替代".format(
                    hf_n, loose_n
                )
            elif hf_n:
                why = "refs/main 内已无同名文件"
            else:
                why = "HF 缓存里找不着同名同体积的替代，账本也没认领"
            out["note"] = (
                "所选类别下能处置的 {} 份都是本地唯一副本（{}），"
                "已全部拦下，本批无需执行".format(lc_info["held"], why)
            )
        else:
            out["note"] = "所选类别下没有可处置的东西，无需执行"
    elif out["refused"] and out["waves"]:
        out["note"] = "整批被拒绝执行（未动盘）；上面已按上限拆成 {} 批，逐批执行即可".format(
            out["wave_total"]
        )
    elif out["refused"]:
        out["note"] = "计划被拒绝执行，仅作预览"
    else:
        out["note"] = "共 {} 组 {} 个文件（{} MB）将被移入隔离区 {}，确认后才动盘".format(
            len(groups), total_files, _mb(total_bytes), QUARANTINE_DIR
        )
    if skip_traced and out["traced"]["count"]:
        out["note"] = "{}；{}".format(out["note"], out["traced"]["text"])
    # 整批都被唯一副本拦下时，上面那句"已全部拦下"已经把话说完，别再复述一遍
    if out["last_copy"]["count"] and (groups or not out["last_copy"]["held"]):
        out["note"] = "{}；{}".format(out["note"], out["last_copy"]["text"])
    out["elapsed_s"] = round(time.monotonic() - started, 3)
    return out


def _filters_of(planned: Dict[str, Any]) -> Dict[str, Any]:
    """从计划里还原"生成它的那些过滤条件"，供 :func:`apply` 重算校验。"""
    limits = dict(planned.get("limits") or {})
    return {
        "kinds": list(planned.get("kinds") or ()),
        "dirs": list(planned.get("dirs") or ()),
        "min_mb": float(planned.get("min_mb") or 0.0),
        "limit": int(planned.get("limit") or 1000),
        "max_files": int(limits.get("max_files") or MAX_FILES),
        "max_bytes": int(limits.get("max_bytes") or MAX_BYTES),
        # 反查条件必须一并还原：少带一个 skip_traced，重算出的清单就比计划更大，
        # plan_id 对不上会拒绝执行——安全但会误拒；带上才是"同一批东西"的比较。
        "skip_traced": bool(planned.get("skip_traced")),
        "trace_limit": int(planned.get("trace_limit") or TRACE_LIMIT),
        # E66：少带这一项，复核出的清单会比计划多出被拦下的唯一副本，
        # plan_id 对不上——安全但会把"用户其实同意处置"误判成"内容变了"
        "protect_last_copy": bool(planned.get("protect_last_copy", True)),
        # E68：少带这一项，复核出的清单会比计划少掉"被点名的那些"，plan_id 同样对不上
        "allow": list((planned.get("allow") or {}).get("paths") or ()),
    }


def apply(
    planned: Optional[Dict[str, Any]],
    to: Optional[str] = None,
    catalog: Optional[Dict[str, Any]] = None,
    confirm: bool = False,
    batch: Optional[str] = None,
    confirm_last_copy: bool = False,
) -> Dict[str, Any]:
    """按计划执行隔离。``confirm=False`` 时**一律不执行**（返回 ok=False）。

    执行前会用同一组条件重算计划并比对 ``plan_id``：清单变了就拒绝，要求重新 dry-run。

    E66：计划里若含"本地唯一副本"（``--include-last-copy`` 放开进来的），
    ``confirm_last_copy=False`` 时整批拒绝——这类文件删了重下补不回来，不能靠
    一个 ``--yes`` 顺带带走。
    """
    out: Dict[str, Any] = {
        "ok": False,
        "applied": False,
        "dry_run": False,
        "batch": "",
        "quarantine_dir": QUARANTINE_DIR,
        "moved": [],
        "failed": [],
        "bytes": 0,
        "mb": 0.0,
        "reason": "",
        "warnings": [],
        # E68：这批里有多少份是"点名放行"的唯一副本
        "last_copy_released": 0,
    }
    if not isinstance(planned, dict) or not planned:
        out["reason"] = "缺少处置计划（先跑一次 dry-run）"
        return out
    if not confirm:
        out["reason"] = "缺少二次确认：确认后才会移动文件（当前未做任何改动）"
        return out
    if planned.get("refused"):
        out["reason"] = "计划本身已被拒绝：{}".format(planned.get("reason") or "")
        return out
    if not planned.get("moves"):
        out["reason"] = "计划为空，无需执行"
        return out

    filters = _filters_of(planned)
    root = to if to is not None else (planned.get("root") or sf.default_models_root())
    fresh = plan(to=root, catalog=catalog, batch=batch or planned.get("batch"), **filters)
    if fresh.get("refused"):
        out["reason"] = "复核未通过：{}".format(fresh.get("reason") or "")
        return out
    # 先判"唯一副本"再判指纹：两者都会拒，但前者说得清"为什么这条命比别的贵"，
    # 而"盘上内容不一致"会把人引向"重跑一遍 dry-run"——重跑完它还在，白折腾一趟
    # E68：被点名的那些已算"逐份同意"，不再要求整批开关；这里只数没点名的
    lc_groups = [
        g for g in fresh.get("groups") or ()
        if g.get("last_copy") and not g.get("last_copy_allowed")
    ]
    lc_held_now = int((fresh.get("last_copy") or {}).get("held") or 0)
    lc_held_then = int((planned.get("last_copy") or {}).get("held") or 0)
    # 计划时还不是、复核时才变成"唯一副本"的，同样要拦：上游刚把同名文件删掉，
    # 本地这份的价值是在 dry-run 之后才涨上去的，不能拿旧计划的同意书放行
    lc_appeared = lc_held_now > lc_held_then
    if not confirm_last_copy and (lc_groups or lc_appeared):
        lc_files = sum(int(g.get("file_count") or 0) for g in lc_groups) or lc_held_now
        lc_bytes = sum(int(g.get("bytes") or 0) for g in lc_groups) or sum(
            int(r.get("size") or 0)
            for r in (fresh.get("last_copy") or {}).get("rows") or ()
            if r.get("held")
        )
        lc_mb = _mb(lc_bytes)
        out["reason"] = (
            "计划含 {} 份本地唯一副本（{} MB，refs/main 内已无同名文件，删了重下补不回来）；"
            "缺 confirm_last_copy 确认，已整批拒绝，未做任何改动".format(lc_files, lc_mb)
        )
        return out
    out["last_copy_released"] = int(
        sum(int(g.get("file_count") or 0) for g in fresh.get("groups") or ()
            if g.get("last_copy") and g.get("last_copy_allowed"))
    )
    if str(fresh.get("plan_id") or "") != str(planned.get("plan_id") or ""):
        out["reason"] = (
            "盘上内容已与计划不一致（体积/文件有变动），已拒绝执行；请重新生成计划"
        )
        out["dry_run"] = True
        return out
    if not fresh.get("moves"):
        out["reason"] = "复核后已无可处置文件（可能已被移走），未做任何改动"
        return out

    qbase = os.path.join(root, QUARANTINE_DIR)
    # E69：批次目录必须独占。显式给了批次名就去核它是否已被占用——混批写入会
    # 让后一批的 manifest 把前一批覆盖掉，"这批里动过唯一副本"的留痕就没了；
    # 更糟的是前一批的文件被算到后一批名下，还原时批次语义整个错位。
    explicit = str(batch or planned.get("batch_user") or "").strip()
    pref = explicit or str(planned.get("batch") or "").strip() or _batch_id()
    if explicit:
        use_batch = pref
        tdir = os.path.join(qbase, use_batch)
        if os.path.isdir(tdir) and os.listdir(tdir):
            out["reason"] = (
                "批次名 {} 在隔离区里已被占用（{} 已存在），拒绝混批写入；"
                "请换一个批次名再执行".format(use_batch, os.path.join(QUARANTINE_DIR, use_batch))
            )
            return out
    else:
        use_batch = _free_batch(qbase, pref)
    qroot = os.path.join(qbase, use_batch)
    out["batch"] = use_batch
    total = 0
    for row in fresh.get("groups") or []:
        rel = _rel_of(row.get("dir"))
        for item in row.get("files") or ():
            name = item.get("name")
            src = _abs(root, rel, name)
            dst = _abs(qroot, rel, name)
            try:
                os.makedirs(os.path.dirname(dst) or qroot, exist_ok=True)
                final = _cand_dst(dst)
                if final != dst:
                    # 落点被迫改名 = 隔离区里已有同路径同名文件。还原时不能只靠
                    # 目录层级推原名（那样会还原成 xxx-2.safetensors），必须走
                    # 批次 manifest 里的 src。
                    out["warnings"].append(
                        "隔离落点重名，{} 改存为 {}".format(
                            os.path.basename(dst), os.path.basename(final)
                        )
                    )
                os.rename(src, final)
            except OSError as exc:
                out["failed"].append({
                    "path": src, "why": "移动失败：{}".format(exc),
                })
                continue
            total += int(item.get("size") or 0)
            out["moved"].append({
                "src": src,
                "dst": final,
                "kind": row.get("kind"),
                "size": int(item.get("size") or 0),
                # E66：批次清单里也留痕，"这批里动过唯一副本"事后可查
                "last_copy": bool(row.get("last_copy")),
                # E68：区分"整批放开"与"逐份点名放开"
                "last_copy_allowed": bool(row.get("last_copy_allowed")),
            })

    if out["moved"]:
        _write_manifest(qroot, root, use_batch, out["moved"])
    out["bytes"] = total
    out["mb"] = _mb(total)
    out["applied"] = bool(out["moved"])
    out["ok"] = bool(out["moved"]) and not out["failed"]
    if not out["moved"]:
        out["reason"] = "没有任何文件被移动（全部失败），盘上未发生变化"
    elif out["failed"]:
        out["reason"] = "部分文件移动失败：{} 个；已移动 {} 个，可还原".format(
            len(out["failed"]), len(out["moved"])
        )
    else:
        out["reason"] = "已把 {} 个文件（{} MB）移入隔离区 {}".format(
            len(out["moved"]), out["mb"], os.path.join(QUARANTINE_DIR, use_batch)
        )
        if out["last_copy_released"]:
            # 不写这一句，事后看回执会以为"这批全是普通孤儿"，而里面其实有
            # 删了补不回来的那几份——它们的还原只能靠 tds dispose --restore
            out["reason"] = "{}；其中 {} 份是点名放行的本地唯一副本".format(
                out["reason"], out["last_copy_released"]
            )
    return out


def _write_manifest(qroot: str, root: str, batch: str, moved: List[Dict[str, Any]]) -> None:
    """写批次清单。写盘失败不影响已完成移动的可还原性（目录结构即原始路径）。"""
    payload = {
        "batch": batch,
        "root": root,
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(moved),
        "bytes": sum(int(m.get("size") or 0) for m in moved),
        "items": [
            {
                "name": os.path.basename(str(m.get("src") or "")),
                "src": m.get("src"),
                "quarantine": m.get("dst"),
                "kind": m.get("kind"),
                "size": m.get("size"),
                "last_copy": bool(m.get("last_copy")),
                "last_copy_allowed": bool(m.get("last_copy_allowed")),
            }
            for m in moved
        ],
    }
    try:
        os.makedirs(qroot, exist_ok=True)
        with open(os.path.join(qroot, MANIFEST_NAME), "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
    except OSError:
        pass


def list_batches(to: Optional[str] = None) -> List[Dict[str, Any]]:
    """列出现有隔离批次（只读）。"""
    root = to if to is not None else sf.default_models_root()
    qroot = os.path.join(root, QUARANTINE_DIR)
    out: List[Dict[str, Any]] = []
    if not root or not os.path.isdir(qroot):
        return out
    for name in sorted(os.listdir(qroot)):
        bdir = os.path.join(qroot, name)
        if not os.path.isdir(bdir):
            continue
        files = 0
        size = 0
        for dirpath, _dirnames, filenames in os.walk(bdir):
            for fname in filenames:
                if dirpath == bdir and fname == MANIFEST_NAME:
                    continue
                files += 1
                try:
                    size += int(os.path.getsize(os.path.join(dirpath, fname)))
                except OSError:
                    continue
        row = {"batch": name, "files": files, "bytes": size, "mb": _mb(size)}
        if files == 0:
            # 已全部还原的批次只剩 manifest：留着是痕迹，列出来就是噪音
            continue
        try:
            with open(os.path.join(bdir, MANIFEST_NAME), "r", encoding="utf-8") as fh:
                meta = json.load(fh) or {}
            row["created"] = str(meta.get("created") or "")
        except (OSError, ValueError):
            row["created"] = ""
        out.append(row)
    return out


def _manifest_src_map(bdir: str, root: str) -> Dict[str, str]:
    """批次清单里的「隔离落点 → 原路径」映射；清单缺失/损坏一律当没有。

    E69：还原的传统依据是隔离目录层级，但落点一旦因重名被改名
    （``x-2.safetensors``），层级推出来的就是错名字。清单里记着真实原名，
    有就用它、没有才退回层级，两层依据互为兜底。
    """
    out: Dict[str, str] = {}
    try:
        with open(os.path.join(bdir, MANIFEST_NAME), "r", encoding="utf-8") as fh:
            meta = json.load(fh) or {}
    except (OSError, ValueError):
        return out
    root_norm = os.path.normcase(os.path.abspath(root))
    for item in meta.get("items") or ():
        if not isinstance(item, dict):
            continue
        q = str(item.get("quarantine") or "")
        s = str(item.get("src") or "")
        if not q or not s:
            continue
        qa = os.path.abspath(q)
        sa = os.path.abspath(s)
        # 清单是盘上的普通文件，可能被手改；原路径不在 models 根内一律不信，
        # 否则一张改过的清单就能让还原往任意位置写文件
        try:
            if os.path.commonpath([root_norm, os.path.normcase(sa)]) != root_norm:
                continue
        except ValueError:
            continue
        out[os.path.normcase(qa)] = sa
    return out


def restore(
    to: Optional[str] = None,
    batch: Optional[str] = None,
    dry_run: bool = True,
) -> Dict[str, Any]:
    """把隔离文件按原路径移回（**不覆盖**任何已存在的同名文件）。

    还原判据优先取批次 manifest 里记的原路径，其次才按隔离目录层级推 ——
    清单丢了、断电了也仍能回退，只是落点被改过名的那些要靠清单才认得出来。
    """
    root = to if to is not None else sf.default_models_root()
    qroot = os.path.join(root, QUARANTINE_DIR)
    out: Dict[str, Any] = {
        "ok": True,
        "dry_run": bool(dry_run),
        "root": root,
        "batches": [],
        "restored": [],
        "failed": [],
        "bytes": 0,
        "mb": 0.0,
        "reason": "",
        "param_error": False,
    }
    if not root or not os.path.isdir(qroot):
        out["ok"] = False
        out["param_error"] = True
        out["reason"] = "隔离区不存在（批次 {} 无处可还原）".format(batch or "<未指定>")
        return out

    # **必须点名批次**。原先"不给批次就全量还原"太像一把梭：一次误触把所有隔离文件
    # 倒回原位，还可能和各目录里的新文件打架。要全量就逐个批次来。
    raw_batch = str(batch or "").strip()
    if not raw_batch:
        out["ok"] = False
        out["param_error"] = True
        out["batches"] = [b["batch"] for b in list_batches(to=root)]
        out["reason"] = "未指定批次；现有批次：{}".format(
            "、".join(out["batches"]) or "无"
        )
        return out

    targets = [raw_batch]
    if not targets:
        out["reason"] = "没有隔离区，无需还原"
        return out

    total = 0
    for name in targets:
        bdir = os.path.join(qroot, name)
        if not os.path.isdir(bdir):
            # 点名的批次不存在 = 参数错（不是"预览里发现冲突"），CLI 要按 1 退出
            out["failed"].append({"path": bdir, "why": "批次目录不存在"})
            out["param_error"] = True
            continue
        out["batches"].append(name)
        src_map = _manifest_src_map(bdir, root)
        for dirpath, _dirnames, filenames in os.walk(bdir):
            for fname in filenames:
                if dirpath == bdir and fname == MANIFEST_NAME:
                    continue
                src = os.path.join(dirpath, fname)
                rel = os.path.relpath(src, bdir)
                # 清单认得这份隔离文件就用清单里的原路径，认不得才按层级推
                dst = src_map.get(os.path.normcase(os.path.abspath(src))) or os.path.join(root, rel)
                if os.path.exists(dst):
                    out["failed"].append({
                        "path": dst, "why": "目标已存在，不覆盖（请先自行处理同名文件）",
                    })
                    continue
                try:
                    size = int(os.path.getsize(src))
                except OSError:
                    size = 0
                if dry_run:
                    out["restored"].append({"src": src, "dst": dst, "size": size})
                    total += size
                    continue
                try:
                    os.makedirs(os.path.dirname(dst) or root, exist_ok=True)
                    os.rename(src, dst)
                except OSError as exc:
                    out["failed"].append({"path": src, "why": "移动失败：{}".format(exc)})
                    continue
                out["restored"].append({"src": src, "dst": dst, "size": size})
                total += size

    out["bytes"] = total
    out["mb"] = _mb(total)
    if not dry_run and out["failed"]:
        out["ok"] = False
    if not out["restored"] and out["failed"] and out["ok"]:
        # 一个都没还原却又没报错，是最容易让人以为"已经好了"的状态
        out["ok"] = False
    if dry_run:
        out["reason"] = "预览：{} 个文件将还原".format(len(out["restored"]))
    elif out["restored"]:
        out["reason"] = "已还原 {} 个文件（{} MB）".format(len(out["restored"]), out["mb"])
    else:
        out["reason"] = "没有文件被还原"
    return out


def _describe_waves(planned: Dict[str, Any]) -> Iterable[str]:
    """打印拆批建议：每批的体积/文件数 + 一条可直接复制的命令。"""
    waves = planned.get("waves") or ()
    if not waves:
        return
    if planned.get("wave_hint"):
        yield "  {}".format(planned["wave_hint"])
    for wave in waves[:10]:
        mark = "" if wave.get("fits") else "！"
        yield "    第 {}{} 批: {} 个文件 / {:.1f} MB（{} 个目录）".format(
            wave.get("index"),
            mark,
            int(wave.get("files") or 0),
            float(wave.get("mb") or 0.0),
            len(wave.get("dirs") or ()),
        )
        if wave.get("reason"):
            yield "        {}".format(wave["reason"])
        if wave.get("command"):
            yield "        {}".format(wave["command"])
    if len(waves) > 10:
        yield "    （其余 {} 批略，建议按体积从大到小逐批清理）".format(len(waves) - 10)


def describe(planned: Dict[str, Any]) -> Iterable[str]:
    """把计划压成若干行人话（CLI 直接打印）。"""
    if planned.get("refused"):
        yield "  处置计划: [拒绝] {}".format(planned.get("reason") or "")
        for line in _describe_waves(planned):
            yield line
        return
    totals = planned.get("totals") or {}
    yield "  处置计划: {} 组 / {} 个文件 / {} MB → 隔离区 {}/{}".format(
        int(totals.get("groups") or 0),
        int(totals.get("files") or 0),
        float(totals.get("mb") or 0.0),
        QUARANTINE_DIR,
        planned.get("batch") or "",
    )
    for row in planned.get("groups") or []:
        files = [item.get("name") for item in row.get("files") or ()]
        shown = "、".join(files[:3]) + ("…" if len(files) > 3 else "")
        mark = "唯一副本·" if row.get("last_copy") else ""
        if row.get("last_copy_allowed"):
            mark = "唯一副本·已点名放行·"
        yield "    - [{}{}] {}/{}（{:.1f} MB）".format(
            mark,
            row.get("kind_text") or row.get("kind"),
            row.get("dir") or ".",
            shown,
            float(row.get("mb") or 0.0),
        )
    if planned.get("note"):
        yield "  {}".format(planned.get("note"))
    traced = planned.get("traced") or {}
    rows = traced.get("rows") or []
    if planned.get("skip_traced"):
        yield "  来源反查: {}".format(traced.get("text") or "")
        for row in rows[:10]:
            yield "    ? {}（{:.1f} MB）{}".format(
                row.get("rel") or row.get("name"),
                float(row.get("mb") or 0.0),
                row.get("why") or "",
            )
        if len(rows) > 10:
            yield "    ? （其余 {} 项略，见 --json 的 traced.rows）".format(len(rows) - 10)
        if rows:
            yield "    这些文件仍在盘上、仍在审计清单里，只是不进本批；确认后再单独处置"
    lc = planned.get("last_copy") or {}
    lc_rows = lc.get("rows") or []
    al = planned.get("allow") or {}
    if int(al.get("given") or 0):
        # E68：点名这件事必须回一句"命中了几条"，否则用户复制 5 条路径、3 条写错，
        # 界面上看不出差别，会以为那 3 份也进了批次
        yield "  点名放行: {} / {} 条命中，放行 {} 份（{:.1f} MB）".format(
            int(al.get("matched") or 0),
            int(al.get("given") or 0),
            int(al.get("released_files") or 0),
            float(al.get("released_mb") or 0.0),
        )
        for miss in (al.get("unmatched") or ())[:5]:
            yield "    ! 未匹配: {}".format(miss)
        if len(al.get("unmatched") or ()) > 5:
            yield "    ! （其余 {} 条未匹配略，见 --json 的 allow.unmatched）".format(
                len(al["unmatched"]) - 5
            )
    if lc_rows:
        # 放开口径时 note 里已经带过同一句话了，再原样念一遍只是噪音；逐行清单才是
        # 这一段独有的信息，句子重复就省掉。
        if (lc.get("text") or "") in (planned.get("note") or ""):
            yield "  唯一副本:"
        else:
            yield "  唯一副本: {}".format(lc.get("text") or "")
        for row in lc_rows[:10]:
            refs = "、".join(row.get("ref_names") or ())
            if row.get("layout") == "loose":
                # 散片没有提交/ref 可写，写"缓存里没有同名同体积替代"才是实话
                origin = "散片 · {}".format(row.get("why") or "缓存里无同名同体积替代")
            else:
                origin = "{} · {}".format(
                    row.get("revision") or "HF 快照", refs or "无 ref"
                )
            yield "    × {}（{:.1f} MB）来自 {} · {}".format(
                row.get("rel") or row.get("name"),
                float(row.get("mb") or 0.0),
                origin,
                "本批不动"
                if row.get("held")
                else ("已按点名放行" if row.get("allowed") else "已含在本批"),
            )
        if len(lc_rows) > 10:
            yield "    × （其余 {} 项略，见 --json 的 last_copy.rows）".format(
                len(lc_rows) - 10
            )
    for warn in planned.get("warnings") or ():
        yield "    ! {}".format(warn)
