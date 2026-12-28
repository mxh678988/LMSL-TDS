"""E47：账本漂移的坏文件归档式修复（``--repair``）。

E43~E46 把"本地文件与账本登记不符"这件事判出来了，但判完只会说"删掉该目录后
重下"——让用户拿刀。E47 补上自动处置，原则只有三条：

1. **只动有证据的文件**：只归档 ``verdict=local_bad`` 条目里**实际哈希比对不符**
   的那些文件；``missing``（本地缺分片）、``unverifiable``（账本没摘要）、
   ``insufficient``（核不全）一律不碰——它们没有"本地这份是坏的"这个结论，
   拿它们开刀等于拿没证据的猜测删用户文件。
2. **只改名，不删除**：坏文件改名为 ``<原名>.bad-<时间戳>`` 留在原地，既让
   ComfyUI 不再加载它（后缀在扩展名之后，识别不到），又保留取回的可能。归档后
   同一个 ``--repair`` 可重复执行，不会二次误伤。
3. **没条件就不动手**：路径越界、改名失败、磁盘余量不够重下——任一不满足就
   整体放弃并如实报告，绝不"先删了再说"。归档不释放空间，重新下载还要再占一份，
   所以磁盘检查按"归档字节数"追加预留。
"""

from __future__ import annotations

import os
import re
import shutil
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional

from . import gate as gate_mod

#: 归档后缀。必须排在扩展名**之后**，ComfyUI 才不会把它当成可用权重加载。
ARCHIVE_TAG = ".bad-"

#: 严格识别``<原名>.bad-YYYYMMDD-HHMMSS[-N]``。只认自家格式，避免把用户
#: 恰好以``.bad-``开头的正常文件卷进回退。
_ARCHIVE_RE = re.compile(
    r"^(?P<base>.+)" + re.escape(ARCHIVE_TAG)
    + r"(?P<tag>\d{8}-\d{6})(?:-(?P<idx>\d+))?$"
)


def _tag_of(now: Optional[datetime] = None) -> str:
    return (now or datetime.now()).strftime("%Y%m%d-%H%M%S")


def _dir_index(result: Dict[str, Any]) -> Dict[str, str]:
    """``{key: matched_dir}``——从闸的 drift 报告里取"这份文件到底躺在哪个子目录"。"""
    out: Dict[str, str] = {}
    for rep in result.get("reports") or []:
        if isinstance(rep, dict) and rep.get("key"):
            out[str(rep["key"])] = str(rep.get("matched_dir") or "")
    return out


def _inside(root: str, path: str) -> bool:
    try:
        return os.path.commonpath([root, path]) == root
    except ValueError:                                   # 跨盘符
        return False


def plan(result: Optional[Dict[str, Any]], root: Optional[str] = None) -> Dict[str, Any]:
    """挑出"可以归档"的坏文件清单（不改动磁盘）。

    返回 ``targets``（可归档）、``skipped``（有迹象但拒绝动，带原因）、``bytes``。
    """
    out: Dict[str, Any] = {
        "root": None,
        "targets": [],
        "skipped": [],
        "entries": [],
        "bytes": 0,
        "reason": "",
    }
    if not isinstance(result, dict):
        out["reason"] = "未提供闸结论"
        return out
    digests = result.get("digests") or {}
    if not digests:
        out["reason"] = "闸未做内容核对（加 --checksum 或 --checksum-all）"
        return out

    resolved = root or result.get("root")
    if not resolved:
        out["reason"] = "不知道本地落点目录，拒绝猜测"
        return out
    resolved = os.path.abspath(str(resolved))
    if not os.path.isdir(resolved):
        out["reason"] = "落点目录不存在或不可读"
        return out
    out["root"] = resolved

    dirs = _dir_index(result)
    seen = set()
    for key, digest in digests.items():
        if not isinstance(digest, dict):
            continue
        if digest.get("verdict") != gate_mod.VERDICT_LOCAL_BAD:
            continue
        mismatched = digest.get("mismatched") or []
        if not mismatched:
            out["skipped"].append(
                {"key": key, "name": "", "why": "判为本地坏但没给出具体文件，拒绝动"}
            )
            continue
        rel_dir = dirs.get(key)
        if rel_dir is None:
            rel_dir = str(digest.get("dir") or "")
        base = os.path.join(resolved, rel_dir) if rel_dir else resolved
        for item in mismatched:
            name = str((item or {}).get("name") or "")
            if not name:
                out["skipped"].append({"key": key, "name": "", "why": "文件名为空"})
                continue
            path = os.path.abspath(os.path.normpath(os.path.join(base, name)))
            if not _inside(resolved, path):
                # matched_dir 来自扫描结果，正常不会越界；越界说明数据被篡改，
                # 这时候**不做**比做错强。
                out["skipped"].append(
                    {"key": key, "name": name, "why": "路径越出落点目录，拒绝操作"}
                )
                continue
            if path in seen:
                continue
            if not os.path.isfile(path):
                out["skipped"].append(
                    {"key": key, "name": name, "why": "文件已不存在（可能已处理）"}
                )
                continue
            seen.add(path)
            try:
                size = int(os.path.getsize(path))
            except OSError as exc:
                out["skipped"].append(
                    {"key": key, "name": name, "why": "读取体积失败：{}".format(exc)}
                )
                continue
            out["targets"].append(
                {
                    "key": key,
                    "name": name,
                    "path": path,
                    "bytes": size,
                    "expected": str((item or {}).get("expected") or ""),
                    "actual": str((item or {}).get("actual") or ""),
                }
            )
            out["bytes"] += size
        if any(t["key"] == key for t in out["targets"]):
            out["entries"].append(key)

    if not out["targets"] and not out["reason"]:
        out["reason"] = "没有可归档的坏文件"
    return out


def _archive_path(path: str, tag: str) -> str:
    """``<原名>.bad-<时间戳>``；重名就续 ``-2`` ``-3``，绝不覆盖既有归档。"""
    cand = "{}{}{}".format(path, ARCHIVE_TAG, tag)
    if not os.path.exists(cand):
        return cand
    idx = 2
    while True:
        cand_n = "{}-{}".format(cand, idx)
        if not os.path.exists(cand_n):
            return cand_n
        idx += 1


def archive_paths(
    paths: List[str],
    tag: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """把**已确认内容不符**的文件改名归档（E49 下载后核对专用）。

    ``repair()`` 的输入是闸结论（它靠 catalog 反推目录里哪些文件属于本条目）；
    下载后核对手上是**确切的落点路径**，再反推一遍既多余又会撞多副本歧义，所以单独
    给一个按路径归档的入口。归档规则与 :func:`repair` 完全一致（``.bad-<时间戳>``、
    重名续号、绝不覆盖），这样 ``repair-undo`` 对两种来源的归档都能一视同仁地撤回。
    """
    use_tag = tag or _tag_of()
    out: Dict[str, Any] = {
        "ok": True,
        "dry_run": bool(dry_run),
        "archive_tag": use_tag,
        "archived": [],
        "failed": [],
    }
    for path in paths or []:
        path = str(path or "")
        if not path or not os.path.isfile(path):
            out["failed"].append({"path": path, "why": "文件不存在"})
            continue
        target = _archive_path(path, use_tag)
        if dry_run:
            out["archived"].append({"path": path, "archive": target})
            continue
        try:
            os.rename(path, target)
        except OSError as exc:
            out["failed"].append({"path": path, "why": "改名失败：{}".format(exc)})
            continue
        out["archived"].append({"path": path, "archive": target})
    if out["failed"] and not out["archived"]:
        out["ok"] = False
    return out


def repair(
    result: Optional[Dict[str, Any]],
    root: Optional[str] = None,
    dry_run: bool = False,
    require_free: bool = True,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """按闸结论归档坏文件。返回真实动作清单（含 dry_run 预览）。

    ``require_free``：归档不释放空间、重下还要再占一份，所以默认要求磁盘余量
    ≥ 待归档字节；不满足就整体不动手。
    """
    p = plan(result, root=root)
    out: Dict[str, Any] = {
        "ok": True,
        "dry_run": bool(dry_run),
        "root": p["root"],
        "archive_tag": "",
        "archived": [],
        "failed": [],
        "skipped": p["skipped"],
        "entries": p["entries"],
        "bytes": p["bytes"],
        "free_bytes": None,
        "reason": p["reason"],
    }
    if p["root"] is None:
        out["ok"] = False
        return out

    if require_free:
        try:
            out["free_bytes"] = int(shutil.disk_usage(p["root"]).free)
        except OSError as exc:
            out["ok"] = False
            out["reason"] = "读磁盘余量失败：{}".format(exc)
            return out
        if p["targets"] and out["free_bytes"] < p["bytes"]:
            out["ok"] = False
            out["reason"] = (
                "磁盘余量 {:.1f} GB 小于待归档的 {:.1f} GB，归档后无法重下；"
                "先腾空间或手动确认后再修"
            ).format(out["free_bytes"] / 1073741824.0, p["bytes"] / 1073741824.0)
            return out

    if not p["targets"]:
        return out

    tag = _tag_of(now)
    out["archive_tag"] = tag
    for item in p["targets"]:
        target = _archive_path(item["path"], tag)
        row = dict(item)
        row["archive"] = target
        if dry_run:
            out["archived"].append(row)
            continue
        try:
            os.rename(item["path"], target)
        except OSError as exc:
            row["why"] = "改名失败：{}".format(exc)
            out["failed"].append(row)
            # 归档到一半就停：继续下载只会把"改名失败的那份"和新文件混在一起。
            out["ok"] = False
            out["reason"] = "改名失败，已停止（已归档的见上，可改回原名回退）"
            break
        out["archived"].append(row)

    return out


def undo(result: Dict[str, Any]) -> List[Dict[str, str]]:
    """把归档结果翻成"怎么回退"的清单（只出建议，不动磁盘）。"""
    out: List[Dict[str, str]] = []
    for row in result.get("archived") or []:
        out.append(
            {
                "name": str(row.get("name") or ""),
                "from": str(row.get("archive") or ""),
                "to": str(row.get("path") or ""),
            }
        )
    return out


def scan_archives(
    root: str,
    tag: Optional[str] = None,
    match: str = "",
) -> Dict[str, Any]:
    """列出落点目录下的归档文件（只读，不动盘）。

    ``undo()`` 只能翻当前进程内的结果，跨会话回退必须靠扫盘；这里把"能回退什么"
    与"为什么不能回退"一次说清，回退动作本身留给 :func:`undo_archives`。
    """
    out: Dict[str, Any] = {"root": None, "items": [], "skipped": [], "reason": ""}
    root_abs = os.path.abspath(str(root or ""))
    if not root or not os.path.isdir(root_abs):
        out["reason"] = "落点目录不存在或不可读"
        return out
    out["root"] = root_abs
    for dirpath, _dirnames, filenames in os.walk(root_abs):
        for fname in sorted(filenames):
            hit = _ARCHIVE_RE.match(fname)
            if not hit:
                continue
            if tag and hit.group("tag") != str(tag):
                continue
            if match and match not in fname:
                continue
            path = os.path.join(dirpath, fname)
            target = os.path.join(dirpath, hit.group("base"))
            if not _inside(root_abs, path):
                out["skipped"].append({"path": path, "why": "越出落点目录，拒绝处理"})
                continue
            try:
                size = int(os.path.getsize(path))
            except OSError as exc:
                out["skipped"].append({"path": path, "why": "读取体积失败：{}".format(exc)})
                continue
            out["items"].append(
                {
                    "path": path,
                    "name": fname,
                    "base": hit.group("base"),
                    "tag": hit.group("tag"),
                    "target": target,
                    "bytes": size,
                    "blocked": os.path.exists(target),
                }
            )
    return out


def undo_archives(
    root: str,
    tag: Optional[str] = None,
    match: str = "",
    dry_run: bool = False,
) -> Dict[str, Any]:
    """把 ``*.bad-<时间戳>`` 改回原名（**不覆盖**任何已有文件）。

    只有原名位置空着才动手：宁可留下归档让人自己判断，也不替用户覆盖任何东西。
    """
    scan = scan_archives(root, tag=tag, match=match)
    out: Dict[str, Any] = {
        "ok": True,
        "dry_run": bool(dry_run),
        "root": scan["root"],
        "restored": [],
        "skipped": list(scan["skipped"]),
        "failed": [],
        "bytes": 0,
        "reason": scan["reason"],
    }
    if scan["root"] is None:
        out["ok"] = False
        return out
    for item in scan["items"]:
        if item["blocked"]:
            out["skipped"].append(
                {"path": item["path"], "why": "原名已被占用，不覆盖：{}".format(item["base"])}
            )
            continue
        row = dict(item)
        if dry_run:
            out["restored"].append(row)
            out["bytes"] += item["bytes"]
            continue
        try:
            os.rename(item["path"], item["target"])
        except OSError as exc:
            row["why"] = "改名失败：{}".format(exc)
            out["failed"].append(row)
            out["ok"] = False
            out["reason"] = "有文件改名失败（已成功的见上）"
            continue
        out["restored"].append(row)
        out["bytes"] += item["bytes"]
    if not out["restored"] and not out["skipped"] and not out["reason"]:
        out["reason"] = "没有找到可回退的归档"
    return out


def describe(result: Dict[str, Any]) -> Iterable[str]:
    """给人看的一行一条（CLI 与界面共用）。"""
    for row in result.get("archived") or []:
        yield "{} → {}".format(row.get("path"), row.get("archive"))
    for row in result.get("failed") or []:
        yield "失败 {}：{}".format(row.get("path"), row.get("why"))
