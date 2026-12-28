# -*- coding: utf-8 -*-
"""E56：来源反查——把"账本没这条"从结论变成线索。

E53 把未登记落盘揪了出来，E54/E55 给了隔离与拆批，但整条处置链在**判断环节**上还是
个黑盒：审计只能报"这个文件没有任何条目认领"，处置前没人知道它到底是什么、谁下的、
能不能动。于是用户在 473GB 面前只有两个选项——全信，或全不信。

本模块补的是**只读反查**：给定一个孤儿文件，把仓库内外所有还能问的地方问一遍——

* ``ledger``：账本里有没有别的条目声明了同名文件（同名不同版本、多分片同族）；
* ``hf_cache``：文件是否落在 HuggingFace 缓存布局里（``models--org--name``），
  能顺着 ``refs/main`` 解出 ``repo@commit``——这是最强的"谁下的"证据；
* ``sidecar``：同茎的 ``.json`` / ``.metadata`` / ``.download.json`` 等旁证文件；
* ``embedded``：权重文件自带的头部元数据（safetensors 的 ``__metadata__``、
  GGUF 的 KV 段里的 ``general.architecture`` / ``general.basename``）；
* ``log``：宿主日志里出现过该文件名的最后几行（下载器/加载器都爱打印路径）；
* ``sibling``：同目录里被账本认领的兄弟文件（同族多分片的典型形态）。

设计取舍与 E53/E54 完全同口径：

* **只读**。反查不写、不挪、不删、不改账本；它唯一的产出是"证据清单 + 一句结论"；
* **不参与闸裁决**，``level`` 只在 ``pass`` / ``warn`` 之间取值，永不 ``block``；
* **判不了就说判不了**。所有证据都空时给 ``unknown``，绝不用文件名瞎猜一个归属——
  E45 治过的病就是"把猜的说成确定的"；
* **有界**。读头部最多 4MB、扫日志最多 2MB 尾部、单目录兄弟最多列 200 个，任何一步
  失败只降级成缺一条证据，不抛异常。
"""

from __future__ import annotations

import json
import os
import re
import struct
import time
from typing import Any, Dict, List, Optional, Tuple

from . import audit as audit_mod
from . import catalog as catalog_mod
from . import intake as intake_mod
from . import selftest as sf

__all__ = [
    "VERDICT_IDENTITY",
    "VERDICT_HF_REPO",
    "VERDICT_INTAKE",
    "VERDICT_LEDGER_FAMILY",
    "VERDICT_HINT_ONLY",
    "VERDICT_UNKNOWN",
    "provenance",
    "trace_many",
    "describe",
]

#: safetensors 头部上限：正常权重头部只有几 KB，超过这个数说明不是 safetensors
MAX_HEADER_BYTES = 4 * 1024 * 1024

#: 日志只扫尾部这么多字节，避免为了一个文件名把几百 MB 日志读穿
MAX_LOG_BYTES = 2 * 1024 * 1024

#: 每个文件最多回几条日志命中（多了没用，界面也放不下）
MAX_LOG_HITS = 3

#: 同目录兄弟最多列这么多，防止 checkpoints 根这种大平铺目录把结果撑爆
MAX_SIBLINGS = 200

#: 结论等级（**不是**闸档位，只有"证据够不够"的含义）
VERDICT_IDENTITY = "identity"
VERDICT_HF_REPO = "hf_repo"
VERDICT_INTAKE = "intake"
VERDICT_LEDGER_FAMILY = "ledger_family"
VERDICT_HINT_ONLY = "hint_only"
VERDICT_UNKNOWN = "unknown"

_VERDICT_TEXT = {
    VERDICT_IDENTITY: "文件自带元数据可证身份",
    VERDICT_HF_REPO: "HF 缓存可定位到具体仓库与提交",
    VERDICT_INTAKE: "下载登记可对应到具体仓库与文件",
    VERDICT_LEDGER_FAMILY: "账本里有同族条目可对照",
    VERDICT_HINT_ONLY: "仅有文件名相似，无实证",
    VERDICT_UNKNOWN: "无任何可追溯证据",
}

#: 结论 -> 处置建议。注意措辞：hint_only / unknown 都不是"可以删"的同义词，
#: 只是"没有证据支持它是账本里的东西"。
_ADVICE = {
    VERDICT_IDENTITY: "头部元数据已给出身份：按元数据里的模型名/架构登记进账本，或据此确认它属于哪个条目",
    VERDICT_HF_REPO: "来源链完整（repo@commit）：多半是宿主或第三方下载器下的缓存副本，确认是否与账本条目重复后再处置",
    VERDICT_INTAKE: "有下载登记可对（repo + 文件名，体积一致）：它不是凭空出现的，先按登记仓库核对是否已该入库，再决定补登或处置",
    VERDICT_LEDGER_FAMILY: "账本存在同族声明：先核对体积与分片数，确认是缺片、旧版还是命名不一致",
    VERDICT_HINT_ONLY: "只有文件名相似：不可据此认定归属，处置前请人工确认或先在隔离区观察",
    VERDICT_UNKNOWN: "毫无证据：建议先移入隔离区（可还原）观察，不要直接永久删除",
}

_HF_MARK = "models--"

#: 与权重同茎的旁证文件后缀（下载器/转换脚本会顺手留下）
_SIDECAR_SUFFIXES = (
    ".download.json",
    ".json",
    ".metadata",
    ".info",
    ".yml",
    ".yaml",
)

#: GGUF 头部的 KV 标量类型编码（官方 spec）
_GGUF_SCALAR = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}
_GGUF_STRING = 8
_GGUF_ARRAY = 9

#: 这些 KV 键能直接说明"这是什么模型"
_GGUF_KEYS = (
    "general.architecture",
    "general.name",
    "general.basename",
    "general.quantization_version",
    "general.size_label",
)


def _mb(value: Any) -> float:
    try:
        return round(float(value or 0) / (1024.0 * 1024.0), 1)
    except (TypeError, ValueError):
        return 0.0


def _human_size(value: Any) -> str:
    """给证据文字用的粗粒度体积：只到 0.1 GB / 1 MB，不带小数尾巴。"""
    try:
        n = float(value or 0)
    except (TypeError, ValueError):
        return "未知"
    if n <= 0:
        return "未知"
    for unit, scale in (("GB", 1024.0 ** 3), ("MB", 1024.0 ** 2), ("KB", 1024.0)):
        if n >= scale:
            return "{:.1f} {}".format(n / scale, unit)
    return "{} B".format(int(n))


def _safe_rel(rel: str) -> Tuple[str, str]:
    """把相对路径规整成 posix 形式，并挡掉越界访问。

    反查是只读的，但"能读任意路径"仍然是越权：../../ 会把 .ssh 之类的东西
    送进证据清单。这里只允许 models 根之下的相对路径。
    """
    raw = str(rel or "").replace("\\", "/").strip().lstrip("/")
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ValueError("相对路径不允许包含 '..'")
    if not parts:
        raise ValueError("必须给出 models 根之下的相对路径")
    return "/".join(parts), parts[-1]


def _read_safetensors_header(path: str) -> Dict[str, Any]:
    """读 safetensors 头部：张量数与 __metadata__（转换工具常写模型名/架构）。"""
    out: Dict[str, Any] = {"format": "safetensors"}
    try:
        size = os.path.getsize(path)
        if size < 8:
            out["error"] = "文件短于 8 字节，不是有效 safetensors"
            return out
        with open(path, "rb") as fh:
            (header_len,) = struct.unpack("<Q", fh.read(8))
            out["header_bytes"] = int(header_len)
            if header_len <= 0 or header_len > MAX_HEADER_BYTES or header_len + 8 > size:
                out["error"] = "头部长度异常（{} 字节），疑似截断或非 safetensors".format(
                    header_len
                )
                return out
            blob = fh.read(int(header_len))
        data = json.loads(blob.decode("utf-8", "replace"))
        if not isinstance(data, dict):
            out["error"] = "头部不是 JSON 对象"
            return out
        meta = data.get("__metadata__")
        tensors = [k for k in data.keys() if k != "__metadata__"]
        out["tensor_count"] = len(tensors)
        out["metadata"] = {
            str(k): str(v)[:160] for k, v in (meta or {}).items()
        } if isinstance(meta, dict) else {}
        return out
    except Exception as exc:  # noqa: BLE001
        out["error"] = "头部读取失败：{}".format(exc)
        return out


def _read_gguf_header(path: str) -> Dict[str, Any]:
    """读 GGUF 头部 KV 段里的 general.* 字段。

    只解到 general 相关键为止：整个 KV 段可能带几十万个分词，读完没意义。
    """
    out: Dict[str, Any] = {"format": "gguf"}
    try:
        size = os.path.getsize(path)
        if size < 24:
            out["error"] = "文件短于 24 字节，不是有效 GGUF"
            return out
        with open(path, "rb") as fh:
            if fh.read(4) != b"GGUF":
                out["error"] = "魔数不是 GGUF"
                return out
            (version,) = struct.unpack("<I", fh.read(4))
            (tensor_count,) = struct.unpack("<Q", fh.read(8))
            (kv_count,) = struct.unpack("<Q", fh.read(8))
            out["version"] = int(version)
            out["tensor_count"] = int(tensor_count)
            out["kv_count"] = int(kv_count)
            found: Dict[str, Any] = {}
            for _ in range(min(int(kv_count), 4096)):
                key = _gguf_read_string(fh)
                if key is None:
                    out["error"] = "KV 段提前结束"
                    break
                (vtype,) = struct.unpack("<I", fh.read(4))
                value = _gguf_skip_or_read(fh, int(vtype), key)
                if key in _GGUF_KEYS and value is not None:
                    found[key] = value
            out["metadata"] = found
        return out
    except Exception as exc:  # noqa: BLE001
        out["error"] = "GGUF 头部读取失败：{}".format(exc)
        return out


def _gguf_read_string(fh: Any) -> Optional[str]:
    head = fh.read(8)
    if len(head) < 8:
        return None
    (length,) = struct.unpack("<Q", head)
    if length > 1 << 20:
        return None
    raw = fh.read(int(length))
    if len(raw) < int(length):
        return None
    return raw.decode("utf-8", "replace")


def _gguf_skip_or_read(fh: Any, vtype: int, key: str) -> Any:
    """读一个 KV 值。只对感兴趣的键留值，其余按类型跳过。"""
    if vtype == _GGUF_STRING:
        raw = _gguf_read_string(fh)
        return raw
    if vtype == _GGUF_ARRAY:
        head = fh.read(12)
        if len(head) < 12:
            raise ValueError("数组头截断")
        (sub,) = struct.unpack("<I", head[:4])
        (count,) = struct.unpack("<Q", head[4:])
        if count > 1 << 24:
            raise ValueError("数组元素数异常")
        if sub == _GGUF_STRING:
            for _ in range(int(count)):
                _gguf_read_string(fh)
        elif sub in _GGUF_SCALAR:
            fmt, width = _GGUF_SCALAR[sub]
            fh.read(int(count) * width)
        else:
            raise ValueError("未知数组元素类型 {}".format(sub))
        return ["<array>", int(count)] if key in _GGUF_KEYS else None
    spec = _GGUF_SCALAR.get(vtype)
    if spec is None:
        raise ValueError("未知 KV 类型 {}".format(vtype))
    fmt, width = spec
    raw = fh.read(width)
    if len(raw) < width:
        raise ValueError("标量截断")
    value = struct.unpack(fmt, raw)[0]
    return value if key in _GGUF_KEYS else value


def _embedded_meta(path: str, name: str) -> Dict[str, Any]:
    """按扩展名挑解析器；不认识的格式明确回 unsupported，而不是空着让人误会。"""
    low = name.lower()
    if low.endswith(".safetensors"):
        return _read_safetensors_header(path)
    if low.endswith(".gguf"):
        return _read_gguf_header(path)
    if low.endswith((".ckpt", ".pt", ".pth", ".bin")):
        return {"format": low.rsplit(".", 1)[-1], "note": "该格式无统一头部，未解析内容"}
    return {"format": low.rsplit(".", 1)[-1] if "." in low else "", "note": "非权重格式"}


#: 提交号最小长度。HF 用 40 位 sha；短名（如 refs 里的分支名）不能当提交号用。
MIN_COMMIT_LEN = 8


def _is_commit_dir(name: str) -> bool:
    """目录名像不像一个提交号（只认十六进制，长度 8~64）。"""
    text = str(name or "").strip()
    if len(text) < MIN_COMMIT_LEN or len(text) > 64:
        return False
    return all(c in "0123456789abcdefABCDEF" for c in text)


def _hf_refs(base: str, limit: int = 64) -> Dict[str, str]:
    """列出 ``refs/`` 下所有引用指向的提交（``main`` 只是其中一个）。

    E65：只读 ``refs/main`` 时，一个非 main 提交的来历是空白——只能笼统说"不是最新版"，
    说不出"它其实是 PR #66 的提交"。真实缓存里 ``refs/pr/<n>`` 很常见（本机
    clip-vit-base-patch32 就有），把它读出来，off_main 才算有解释。读不到就留空，不猜。
    """
    root = os.path.join(base, "refs")
    out: Dict[str, str] = {}
    if not os.path.isdir(root):
        return out
    try:
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                full = os.path.join(dirpath, name)
                try:
                    with open(full, "r", encoding="utf-8", errors="replace") as fh:
                        commit = fh.read().strip()
                except OSError:
                    continue
                if not _is_commit_dir(commit):
                    # 分支名/短名不是提交号，不能拿来当归属
                    continue
                rel = os.path.relpath(full, root).replace(os.sep, "/")
                out[rel] = commit
                if len(out) >= limit:
                    return out
    except OSError:
        return out
    return out


def _hf_blob_snapshots(
    base: str, blob_path: str, max_dir: int = 4
) -> List[Tuple[str, str]]:
    """在 snapshots/<commit>/ 下找指向该 blob 的 ``(commit, 相对名)``。

    E64：同一个 blob 可能被多个提交同时引用（重新上传、多分支、旧快照没清），
    这正是"跨提交判不出属哪个提交"的原始形态——必须如实并列，不能只挑第一个
    就当成唯一答案。返回结果最多 ``max_dir`` 个提交。
    """
    root = os.path.join(base, "snapshots")
    if not os.path.isdir(root):
        return []
    try:
        real = os.path.realpath(blob_path)
        commits = sorted(os.listdir(root))[:max_dir]
    except OSError:
        return []
    out: List[Tuple[str, str]] = []
    for commit in commits:
        snap = os.path.join(root, commit)
        if not os.path.isdir(snap) or not _is_commit_dir(commit):
            continue
        hit = ""
        for dirpath, _dirnames, filenames in os.walk(snap):
            for name in filenames:
                full = os.path.join(dirpath, name)
                try:
                    if os.path.realpath(full) == real:
                        hit = os.path.relpath(full, snap).replace(os.sep, "/")
                        break
                except OSError:
                    continue
            if hit:
                break
        if hit:
            out.append((commit, hit))
    return out


def _hf_snapshot_name(base: str, blob_path: str, max_dir: int = 4) -> str:
    """在 snapshots/<commit>/ 下找指向该 blob 的条目名（软链优先）。"""
    pairs = _hf_blob_snapshots(base, blob_path, max_dir=max_dir)
    return pairs[0][1] if pairs else ""


def _hf_trace(path: str) -> Dict[str, Any]:
    """沿 HF 缓存布局反查 repo@commit。

    布局：<hub>/models--org--name/{refs/main, snapshots/<commit>/<file>, blobs/<sha>}。
    snapshots 里的文件通常是指向 blobs 的软链（Windows 上可能是硬链或副本），所以
    既要按软链解析，也要按"同目录同名"兜底。

    E64 修正提交号的来源：**路径优先，refs 兜底**。

    此前一律读 ``refs/main``，等于把 ``snapshots/<旧提交>/`` 下的片也算到今天头上；
    而"两份不同提交的分片在证据里长得一模一样"，恰好让 E59 的跨提交冲突检测失明
    （它看到的是同一个 revision，自然不冲突）。反过来，落盘文件若是旧提交的版本，
    也会被写成"来自最新提交"——归属错得比不归属更难发现。

    ``blobs/`` 下的文件本来就不属于某一个提交，按"哪些快照引用它"并列列出
    （``commits``）；能对上 refs/main 就优先选它，否则取第一个并标 ``ambiguous``。
    """
    out: Dict[str, Any] = {}
    try:
        parts = os.path.normpath(path).replace("\\", "/").split("/")
        idx = None
        for i, part in enumerate(parts):
            if part.startswith(_HF_MARK):
                idx = i
                break
        if idx is None:
            return out
        marker = parts[idx]
        repo = marker[len(_HF_MARK):]
        base = os.sep.join(parts[: idx + 1])
        out["repo"] = repo.replace("--", "/")
        out["hub_base"] = base
        tail = parts[idx:]

        snapshot_commit = ""
        snapshot_rel = ""
        if "snapshots" in tail:
            pos = tail.index("snapshots")
            if len(tail) > pos + 1 and _is_commit_dir(tail[pos + 1]):
                snapshot_commit = tail[pos + 1]
            if len(tail) > pos + 2:
                snapshot_rel = "/".join(tail[pos + 2:])

        ref_commit = ""
        ref = os.path.join(base, "refs", "main")
        if os.path.isfile(ref):
            try:
                with open(ref, "r", encoding="utf-8", errors="replace") as fh:
                    ref_commit = fh.read().strip()
            except OSError:
                ref_commit = ""
        if ref_commit and not _is_commit_dir(ref_commit):
            # refs 里可能是分支名/短名，那不是提交号，不能拿来做归属
            ref_commit = ""
        if ref_commit:
            out["ref_commit"] = ref_commit

        # E65：refs 全量读一遍，让"非 main 提交"能说出是哪个 ref 指过来的
        if snapshot_commit or ref_commit:
            refs_all = _hf_refs(base)
            if refs_all:
                out["refs"] = refs_all

        commit = ""
        if snapshot_commit:
            commit = snapshot_commit
            out["commit_source"] = "snapshot"
        elif ref_commit:
            commit = ref_commit
            out["commit_source"] = "refs/main"

        if "blobs" in tail:
            out["in_blobs"] = True
            out["blob_name"] = os.path.basename(path)
            pairs = _hf_blob_snapshots(base, path)
            commits: List[str] = []
            for cand, rel in pairs:
                if cand not in commits:
                    commits.append(cand)
                if not out.get("snapshot_file") and rel:
                    out["snapshot_file"] = rel
            if commits:
                out["commits"] = commits
                out["ambiguous"] = len(commits) > 1
                if ref_commit and ref_commit in commits:
                    commit = ref_commit
                else:
                    commit = commits[0]
                out["commit_source"] = "blobs-link"
        elif snapshot_rel:
            out["snapshot_file"] = snapshot_rel
            # E65：E64 的"blob 被多个快照引用"只在 blobs/ 分支里查，可用户手里的
            # 路径永远是 snapshots/<commit>/...，那段代码实际从不触发（本机实测：
            # 两个提交指向同一实体，commits 一直是 null）。按路径归属不受影响，
            # 但"这份实体还被别的提交挂过"必须单独说，不能冒充"归属未定"。
            twins = _hf_blob_snapshots(base, path)
            if len(twins) > 1:
                out["twin_commits"] = [cand for cand, _rel in twins]

        if snapshot_commit:
            out["snapshot_exists"] = os.path.isdir(
                os.path.join(base, "snapshots", snapshot_commit)
            )
        if commit:
            # E65：这个提交被哪些 ref 指过（main / pr/66 / 分支），空就是没有任何 ref
            named = [
                name for name, cand in (out.get("refs") or {}).items() if cand == commit
            ]
            if named:
                out["ref_names"] = named[:6]
            out["commit"] = commit
            out["revision"] = "{}@{}".format(out["repo"], commit[:12])
            if ref_commit and ref_commit != commit:
                # 这一片不属于 refs/main 指向的提交：如实标出来，别让面板以为是最新版
                out["off_main"] = True
                # E65：main 指向的提交里到底还有没有这个文件——"旧版本还在"和
                # "当前分支已无此文件"是两件事，处置判断不该混。
                if snapshot_commit and snapshot_rel:
                    main_snap = os.path.join(base, "snapshots", ref_commit)
                    if os.path.isdir(main_snap):
                        out["main_snapshot_present"] = True
                        same = os.path.join(main_snap, *snapshot_rel.split("/"))
                        if not os.path.lexists(same):
                            out["missing_in_main"] = True
                    else:
                        # 没拉 main 那个提交，无从比较——不能断言"已无此文件"
                        out["main_snapshot_present"] = False
        return out
    except Exception as exc:  # noqa: BLE001
        out["error"] = "HF 布局解析失败：{}".format(exc)
        return out


def last_copy_probe(
    path: str,
    hub_index: Optional[Dict[str, Any]] = None,
    catalog: Any = None,
    local_index: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """E66：只读、零内容读取的"唯一副本"探针，供处置层做拦截。

    ``_hf_trace`` 本身只做 ``stat`` 与读 ``refs/``、``snapshots/`` 目录，不读文件
    内容，因此对每个候选都跑一遍的代价远低于完整反查（后者要读头部、算指纹）。
    处置层要在**不开启** ``--skip-traced`` 的默认口径下也能知道"这份文件在 HF
    主干里已经没有了"，只能用这种廉价探针。

    返回字段固定（异常时 ``error`` 有值、其余保持 False），调用方不必再判空：

    * ``is_hf``：落在 ``models--org--name`` 布局里且解析出了提交；
    * ``off_main``：该片属于 refs/main 之外的提交；
    * ``missing_in_main``：refs/main 的提交快照里**没有**同名文件——本地这份很
      可能已是唯一副本，重下最新版补不回来；
    * ``ref_names``：把该提交指过来的 ref 名（``main`` / ``pr/66`` 等）。

    E67 把口径从"路径在不在 HF 布局里"扩到"删了还能不能拿回来"：
    ``layout="loose"`` 的散片（本机 ``models/clip_vision/*.safetensors`` 这类）不再
    一律返回空，而是拿 ``hub_index``（``hf_cache_index`` 建的同名同体积索引）与
    账本去对照。结论落在 ``unique``：

    * ``True``：缓存里没有同名同体积的替代、账本也没有认领 —— 真唯一副本；
    * ``False``：缓存有替代份或账本可重下 —— 动了也不至于绝版；
    * ``None``：没给索引 / 索引被截断 —— **不猜**，调用方自己看着办。
    """
    out: Dict[str, Any] = {
        "is_hf": False,
        "off_main": False,
        "missing_in_main": False,
        "ref_names": [],
        "commit": "",
        "repo": "",
        "revision": "",
        "error": "",
        "layout": "",
        "name": os.path.basename(os.path.normpath(str(path))),
        "size": 0,
        "unique": None,
        "why": "",
        "alt_sources": [],
        "alt_main": False,
        "ledger_keys": [],
        "local_twins": [],
    }
    try:
        hf = _hf_trace(path)
    except Exception as exc:  # noqa: BLE001 —— 探针坏掉只降级，不能反过来阻止处置
        out["error"] = "HF 布局解析失败：{}".format(exc)
        return out
    if not hf.get("revision"):
        return _loose_last_copy(path, out, hub_index, catalog, local_index)
    out.update({
        "is_hf": True,
        "layout": "hf",
        "off_main": bool(hf.get("off_main")),
        "missing_in_main": bool(hf.get("missing_in_main")),
        "ref_names": list(hf.get("ref_names") or ())[:6],
        "commit": str(hf.get("commit") or ""),
        "repo": str(hf.get("repo") or ""),
        "revision": str(hf.get("revision") or ""),
    })
    if out["missing_in_main"]:
        out["unique"] = True
        out["why"] = "refs/main 所指提交里已无同名文件"
    else:
        out["unique"] = False
        out["why"] = "refs/main 里仍挂着同名文件"
    return out


def _loose_last_copy(
    path: str,
    out: Dict[str, Any],
    hub_index: Optional[Dict[str, Any]],
    catalog: Any,
    local_index: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """散片（不在 HF 布局里）的唯一副本判定（E67）。

    判据按"最省事的否证"排序：盘上别处有没有同一份 → 缓存里有没有同一份 →
    账本能不能认领重下。任一成立就不是唯一副本；一个索引都没给/被截断，则
    ``unique=None`` 不下结论。
    """
    out["layout"] = "loose"
    try:
        out["size"] = int(os.path.getsize(path))
    except OSError as exc:
        out["error"] = "读不到体积：{}".format(exc)
        return out
    name = str(out["name"])
    size = int(out["size"])
    twin = local_twin_lookup(local_index, path, name, size)
    out["local_twins"] = list(twin.get("twins") or ())
    if twin.get("found"):
        out["unique"] = False
        out["why"] = "盘上还有 {} 份同名同体积".format(twin["found"])
        return out
    if hub_index is None:
        out["why"] = "没有缓存索引，未做对照"
        return out
    if (hub_index or {}).get("error"):
        # 索引没建起来不等于"缓存里没有"：这时断言唯一副本会把能重下的文件拦死，
        # 断言非唯一又会放过真绝版。按"没查清"处理，由调用方记一句警告。
        out["why"] = "缓存索引建立失败，未做对照"
        return out
    alt = alt_copy_lookup(hub_index, name, size)
    out["alt_sources"] = list(alt.get("sources") or ())
    out["alt_main"] = bool(alt.get("main"))
    if catalog is not None:
        try:
            specs = list(catalog.values()) if hasattr(catalog, "values") else list(catalog)
        except (TypeError, ValueError):
            specs = []
        try:
            keys, _detail = _ledger_matches(name, specs, size)
        except Exception as exc:  # noqa: BLE001 —— 账本只做旁证，坏了不影响结论方向
            out["why"] = "账本对照失败：{}".format(exc)
            keys = []
        out["ledger_keys"] = list(keys)[:6]
    if alt.get("found"):
        out["unique"] = False
        out["why"] = "缓存里有同名同体积替代（{}）".format(
            "main" if out["alt_main"] else "非 main 提交"
        )
        return out
    if out["ledger_keys"]:
        out["unique"] = False
        out["why"] = "账本认领，可重下"
        return out
    if (hub_index or {}).get("truncated"):
        out["why"] = "缓存索引未扫完，无法断言"
        return out
    out["unique"] = True
    out["why"] = alt.get("why") or "缓存里没有同名文件"
    return out


def hf_cache_roots(root: Optional[str] = None) -> List[str]:
    """可能的 HF 缓存根（也就是 ``hub`` 目录）候选，去重后按存在性返回。

    E67：处置扫的是 ``models/`` 根，而 ``models--org--name`` 布局只是 HF 缓存
    **恰好落在** models 根里时的形状。本机真机上这两者是分开的：权重散在
    ``models/clip_vision/`` 之类目录，HF 缓存躺在 ``~/.cache/huggingface/hub``。
    只看路径前缀，等于对绝大多数散片直接失明。
    """
    out: List[str] = []
    seen = set()

    def _add(path: Optional[str]) -> None:
        if not path:
            return
        try:
            real = os.path.normpath(os.path.expanduser(str(path)))
        except (TypeError, ValueError):
            return
        low = real.lower()
        if low in seen or not os.path.isdir(real):
            return
        seen.add(low)
        out.append(real)

    # 显式指定（测试/装机脚本用）：给了就只认这几个，不去碰真实用户缓存
    explicit = os.environ.get("TDS_HF_CACHE_ROOTS")
    if explicit:
        for piece in explicit.split(os.pathsep):
            _add(piece)
        return out
    for env_key in (
        "HUGGINGFACE_HUB_CACHE",
        "HF_HUB_CACHE",
        "HF_HOME",
        "TRANSFORMERS_CACHE",
    ):
        val = os.environ.get(env_key)
        if not val:
            continue
        # HF_HOME 指向的是家目录，缓存还在它下面的 hub/
        _add(os.path.join(val, "hub") if env_key == "HF_HOME" else val)
    _add(os.path.join("~", ".cache", "huggingface", "hub"))
    if root:
        try:
            with os.scandir(root) as it:
                for entry in it:
                    if not entry.is_dir():
                        continue
                    if entry.name.startswith(_HF_MARK):
                        _add(root)
                        break
                    # models/hub/models--x 这种两级布局也认
                    try:
                        with os.scandir(entry.path) as sub:
                            for child in sub:
                                if child.is_dir() and child.name.startswith(_HF_MARK):
                                    _add(entry.path)
                                    break
                    except OSError:
                        continue
        except OSError:
            pass
    return out


def hf_cache_index(
    hubs: Optional[List[str]] = None,
    root: Optional[str] = None,
    max_files: int = 20000,
) -> Dict[str, Any]:
    """扫一遍 HF 缓存的 ``snapshots/``，建"同名同体积 → 有哪些提交"的只读索引。

    E67：散片（躺在 ``models/`` 里、不带提交路径）唯一能拿来对照的就是这份索引。
    只 ``stat``，不读内容；跑到上限就停并置 ``truncated``——截断时**不许**再断言
    "这是唯一副本"，那只是一种没查完的猜测。
    """
    out: Dict[str, Any] = {
        "hubs": [],
        "repos": 0,
        "files": 0,
        "truncated": False,
        "errors": [],
        "by_key": {},
        "by_name": {},
        "main_commits": {},
    }
    for hub in hubs if hubs is not None else hf_cache_roots(root):
        if not os.path.isdir(hub):
            continue
        out["hubs"].append(hub)
        try:
            entries = sorted(os.scandir(hub), key=lambda e: e.name)
        except OSError as exc:
            out["errors"].append("{} 打不开（{}）".format(hub, exc))
            continue
        for entry in entries:
            if out["truncated"]:
                break
            if not entry.is_dir() or not entry.name.startswith(_HF_MARK):
                continue
            repo = entry.name[len(_HF_MARK):].replace("--", "/")
            out["repos"] += 1
            main_commit = ""
            ref = os.path.join(entry.path, "refs", "main")
            if os.path.isfile(ref):
                try:
                    with open(ref, "r", encoding="utf-8", errors="replace") as fh:
                        raw = fh.read().strip()
                    if _is_commit_dir(raw):
                        main_commit = raw
                        out["main_commits"][repo] = raw
                except OSError:
                    main_commit = ""
            snap_root = os.path.join(entry.path, "snapshots")
            if not os.path.isdir(snap_root):
                continue
            try:
                commits = sorted(os.scandir(snap_root), key=lambda e: e.name)
            except OSError:
                continue
            for cit in commits:
                if out["truncated"]:
                    break
                if not _is_commit_dir(cit.name):
                    continue
                for dirpath, _dirs, files in os.walk(cit.path):
                    for fname in files:
                        if out["files"] >= max_files:
                            out["truncated"] = True
                            break
                        try:
                            size = int(os.path.getsize(os.path.join(dirpath, fname)))
                        except OSError:
                            continue
                        out["files"] += 1
                        is_main = bool(main_commit) and cit.name == main_commit
                        key = (fname, size)
                        slot = out["by_key"].setdefault(key, [])
                        if len(slot) < 8:
                            slot.append({
                                "repo": repo,
                                "commit": cit.name,
                                "main": is_main,
                            })
                        out["by_name"].setdefault(fname, set()).add(size)
    # by_name 里是 set，出函数前换成可排序列表，方便面板/JSON
    out["by_name"] = {
        name: sorted(sizes) for name, sizes in sorted(out["by_name"].items())
    }
    return out


def local_volume_index(root: str, max_files: int = 50000) -> Dict[str, Any]:
    """扫一遍 ``models`` 根，登记"同名同体积"的本地份（E67）。

    散片最容易误判的方向不是"缓存里有没有"，而是"盘上别处是不是还躺着一份"：
    同一份权重被放到两个 ``checkpoints/`` 子目录很常见。把这份索引接进唯一副本
    判定，才不至于把"删一份还有一份"也算成绝版。
    """
    out: Dict[str, Any] = {
        "root": root,
        "files": 0,
        "truncated": False,
        "by_key": {},
        "errors": [],
    }
    if not root or not os.path.isdir(root):
        out["errors"].append("根目录不存在：{}".format(root))
        return out
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fname in filenames:
            if out["files"] >= max_files:
                out["truncated"] = True
                break
            full = os.path.join(dirpath, fname)
            try:
                size = int(os.path.getsize(full))
            except OSError:
                continue
            out["files"] += 1
            slot = out["by_key"].setdefault((fname, size), [])
            if len(slot) < 6:
                slot.append(full)
        if out["truncated"]:
            break
    return out


def local_twin_lookup(
    index: Optional[Dict[str, Any]], path: str, name: str, size: Optional[int]
) -> Dict[str, Any]:
    """盘上除自己以外，还有没有同名同体积的份（E67）。

    大小写不敏感地比对绝对路径，避免 Windows 上把"本文件自己"数成一份复制品。
    """
    out: Dict[str, Any] = {"found": 0, "twins": [], "truncated": False}
    if not isinstance(index, dict) or size is None:
        return out
    me = os.path.normcase(os.path.abspath(path))
    slot = (index.get("by_key") or {}).get((name, int(size))) or []
    twins = []
    for item in slot:
        try:
            cand = os.path.normcase(os.path.abspath(str(item)))
        except (TypeError, ValueError):
            continue
        if cand != me:
            twins.append(str(item))
    out["twins"] = twins[:4]
    out["found"] = len(twins)
    out["truncated"] = bool(index.get("truncated"))
    return out


def alt_copy_lookup(
    index: Optional[Dict[str, Any]], name: str, size: Optional[int]
) -> Dict[str, Any]:
    """在缓存索引里找"同名同体积"的替代份（E67）。

    只有同名**且**同体积才算数：同名不同体积的是另一份权重（不同精度/不同版本），
    拿它当替代等于骗自己"重下就有"。
    """
    out: Dict[str, Any] = {
        "found": False,
        "main": False,
        "sources": [],
        "same_name_sizes": [],
        "why": "",
    }
    if not isinstance(index, dict):
        out["why"] = "无索引"
        return out
    by_name = index.get("by_name") or {}
    out["same_name_sizes"] = list(by_name.get(name) or ())
    if size is None:
        out["why"] = "本地读不到体积"
        return out
    slot = (index.get("by_key") or {}).get((name, int(size))) or []
    if slot:
        out["found"] = True
        out["sources"] = list(slot)[:4]
        out["main"] = any(bool(s.get("main")) for s in slot)
        out["why"] = "main" if out["main"] else "off_main"
        return out
    if index.get("truncated"):
        out["why"] = "索引截断"
        return out
    out["why"] = "同名不同体积" if out["same_name_sizes"] else "缓存里没有同名文件"
    return out


def _find_log(root: str) -> str:
    """定位宿主日志：先找 models 根内的 user/comfyui.log，再找上一级（标准布局）。"""
    root = os.path.normpath(root)
    parent = os.path.dirname(root)
    for base in (root, parent):
        for rel in ("user/comfyui.log", "user/comfyui.log.1", "comfyui.log"):
            cand = os.path.join(base, *rel.split("/"))
            if os.path.isfile(cand):
                return cand
    return ""


def _log_hits(log_path: str, name: str, limit: int = MAX_LOG_HITS) -> List[str]:
    """扫日志尾部找文件名出现处。只回最后几条，够定性即可。"""
    if not log_path or not os.path.isfile(log_path):
        return []
    try:
        size = os.path.getsize(log_path)
        with open(log_path, "rb") as fh:
            if size > MAX_LOG_BYTES:
                fh.seek(size - MAX_LOG_BYTES)
            blob = fh.read()
        text = blob.decode("utf-8", "replace")
    except OSError:
        return []
    hits: List[str] = []
    needle = name.lower()
    for line in text.splitlines():
        if needle and needle in line.lower():
            hits.append(line.strip()[:240])
            if len(hits) > limit * 4:
                hits = hits[-limit * 4:]
    return hits[-limit:]


def _strip_partial(name: str) -> str:
    """去掉下载中间态后缀，得到账本可能声明的那个完整文件名。"""
    low = name.lower()
    for suf in audit_mod.PARTIAL_SUFFIXES:
        if low.endswith(suf):
            return name[: -len(suf)]
    return name


#: HF / GGUF 分片命名：``<prefix>-00001-of-00005.safetensors``。
#: 只认带总片数的这种写法——``-part1`` / ``-00001`` 无从判断族边界，硬猜会串族。
_SHARD_RE = re.compile(
    r"^(?P<prefix>.+?)-(?P<idx>\d{3,5})-of-(?P<total>\d{3,5})\.(?P<ext>[^.]+)$", re.I
)

#: 同族分片最多并列这么多，防止一个五十片的模型把面板撑爆
MAX_SHARD_MEMBERS = 64

#: 归族时最多顺带核对这么多个兄弟的体积（只 stat，不读头部，代价可忽略）
MAX_SHARD_PROBE = 64


def _shard_of(name: str) -> Optional[Dict[str, Any]]:
    """把 ``model-00002-of-00005.safetensors`` 拆成 prefix/idx/total。"""
    m = _SHARD_RE.match(str(name or ""))
    if not m:
        return None
    return {
        "prefix": m.group("prefix"),
        "idx": int(m.group("idx")),
        "total": int(m.group("total")),
        "ext": m.group("ext"),
    }


def _shard_family(dirpath: str, name: str) -> Dict[str, Any]:
    """同目录里同 prefix、同总片数的其他分片。"""
    shard = _shard_of(name)
    out: Dict[str, Any] = {
        "is_shard": bool(shard),
        "prefix": (shard or {}).get("prefix", ""),
        "idx": (shard or {}).get("idx", 0),
        "total": (shard or {}).get("total", 0),
        "files": [],
        "missing": [],
        "traced": [],
    }
    if not shard:
        return out
    try:
        entries = sorted(os.listdir(dirpath))
    except OSError:
        return out
    present = {shard["idx"]}
    for entry in entries[: MAX_SIBLINGS * 4]:
        if entry == name:
            continue
        other = _shard_of(entry)
        if not other:
            continue
        if other["prefix"] != shard["prefix"] or other["total"] != shard["total"]:
            continue
        present.add(other["idx"])
        if len(out["files"]) < MAX_SHARD_MEMBERS:
            out["files"].append(entry)
    # 缺片是"下了一半"的强线索，比"有几片"更能说明这份东西的来历
    out["missing"] = [
        i for i in range(1, shard["total"] + 1) if i not in present
    ][:MAX_SHARD_MEMBERS]
    return out


def _shard_traced(
    dirpath: str, family: Dict[str, Any], specs: List[Any]
) -> List[Dict[str, Any]]:
    """同族分片里"说得清来历"的成员。

    只做两件便宜事：``stat`` 拿体积核对账本、解析路径看是否落在 HF 快照里。
    **不读兄弟的头部**——那要么拖垮反查预算，要么让一个孤儿分片为了自证去解
    15 GB 的邻居。
    """
    out: List[Dict[str, Any]] = []
    # 同一 (缓存根, 提交) 的体积表只 stat 一次：族成员逐个重复扫快照没意义
    snap_cache: Dict[Tuple[str, str], Dict[str, int]] = {}
    for member in list(family.get("files") or [])[:MAX_SHARD_PROBE]:
        full = os.path.join(dirpath, member)
        try:
            msize = int(os.path.getsize(full))
        except OSError:
            continue
        keys, detail = _ledger_matches(
            member, specs, size=msize
        )
        if keys:
            # E59：一个分片被**多个**条目同时认领，本身就是"同名不同模型"的直接
            # 证据——体积如果有记，早就把其中一个否掉了；能同时认领说明其中至少
            # 一条没记体积。只取 keys[0] 会把另一条藏起来，让冲突检测失明，所以
            # 每个认领者的指纹都要留。
            idents: List[Dict[str, Any]] = []
            for key in keys[:4]:
                cell = detail.get(str(key)) or {}
                idents.append({
                    "key": str(key),
                    "repo": str(cell.get("repo") or ""),
                    "files": list(cell.get("files") or ()),
                    # E61：认领本身分硬软。账本记了字节数且逐字节对上才算"硬"，
                    # 只有同名（declared_only）是软认领——它连"是不是同一份权重"
                    # 都没回答，拿它替整族背书就是拿名字当证据。
                    "status": str(cell.get("status") or ""),
                    # E64：该条目对同族各片的声明体积，用于跨提交精确归属
                    "sizes": dict(cell.get("sizes") or {}),
                })
            first = idents[0]
            merged: Dict[str, int] = {}
            for ident in idents:
                merged.update(ident.get("sizes") or {})
            out.append({
                "name": member,
                "by": "ledger",
                "keys": keys[:2],
                "repo": first["repo"],
                "files": first["files"],
                "idents": idents,
                "ambiguous": len(keys) > 1,
                "strong": any(i["status"] == "size_match" for i in idents),
                "sizes": merged,
            })
            continue
        hf = _hf_trace(full)
        if hf.get("revision"):
            cache_key = (str(hf.get("hub_base") or ""), str(hf.get("commit") or ""))
            if cache_key not in snap_cache:
                snap_cache[cache_key] = _snapshot_sizes(hf, family, member)
            out.append({
                "name": member,
                "by": "hf",
                "repo": hf.get("repo") or "",
                "revision": hf.get("revision") or "",
                "commit": hf.get("commit") or "",
                "off_main": bool(hf.get("off_main")),
                # E65：同族分片也要能说清"谁的提交"、"main 里还有没有"
                "ref_names": list(hf.get("ref_names") or [])[:3],
                "missing_in_main": bool(hf.get("missing_in_main")),
                # 快照里的提交号是提交级证据，算硬。
                "strong": True,
                "sizes": dict(snap_cache[cache_key]),
            })
    return out


def _shard_strength(traced: List[Dict[str, Any]]) -> Dict[str, Any]:
    """族证据里"硬认领"与"软认领"各有几条（E61）。

    E59 只要求族内证据**彼此自洽**，没要求它**本身够硬**。真机上就吃到了：
    一个 gemma 分片仅因与某账本条目撞了 ``model-00001-of-00002`` 这个名字，
    就被当成该模型的同族证据判 pass——账本那条根本没记字节数，它连自己是不是
    那份权重都没证明。补齐体积后（E60）这个错认被体积闸拒掉了，但"补不上"
    的场景依然存在（离线、仓已删、外置账本从不记体积）。

    所以准入再加一道：**族结论至少要有一条硬认领**。全是软认领时，族证据退回
    "只是同名"，不支撑 ``ledger_family``，文件落回待人工判断（warn，仍进批次）。
    """
    hard = [i for i in traced if i.get("strong")]
    soft = [i for i in traced if not i.get("strong")]
    return {
        "hard": len(hard),
        "soft": len(soft),
        # 只有软认领＝族证据全是同名，不能当族用
        "weak_only": bool(traced) and not hard,
        "soft_keys": sorted({
            str(k) for i in soft for k in (i.get("keys") or [])
        })[:6],
    }



def _shard_identity(item: Dict[str, Any]) -> Tuple[str, str, str]:
    """把一条"同族有人被认领"的证据归成"这是哪个模型"的指纹。

    归一后的样子：
      * HF 快照：``("hf", repo, revision)``——仓与提交都相同才算同一份权重；
      * 账本条目：``("ledger", repo, 声明文件集合)``——**不拿 key 当指纹**。
        同一模型常见被登记成两个 key（别名/历史遗留），它们是同一份东西；
        而"两个模型撞了同一套分片名"恰恰是 key 不同、声明文件也不同。
        用声明文件集合 + repo 归并，前者合得起来，后者分得开。
    """
    if item.get("by") == "hf":
        return (
            "hf",
            str(item.get("repo") or ""),
            str(item.get("revision") or ""),
        )
    return (
        "ledger",
        str(item.get("repo") or ""),
        "|".join(sorted(str(f) for f in (item.get("files") or ()))),
    )


def _shard_conflict(traced: List[Dict[str, Any]]) -> Dict[str, Any]:
    """同族成员被认领的"来历"是否互相矛盾（E59）。

    E58 的准入是"族内有人被认领就算同族"。这在两种情形下会认错族：

    1. **跨提交**：同族片分别落在 HF 缓存的两个快照里（同一份权重的两个提交
       会因为重新转存/重新上传而共存），分片内容不保证逐字节相同；
    2. **同名不同模型**：``model-0000N-of-0000M`` 是全行业共用的命名，两个都是
       M 片的模型撞进同一个目录时，看名字看片数都像一家，只有账本条目能分开。

    两种情况都意味着"拿别人的自证当自己的自证"，代价是把一个来历不明的文件
    判成 pass、从而在处置侧被摘出批次。所以宁可退回不认领（warn），也不合并。
    """
    groups: Dict[str, List[str]] = {}
    for item in traced:
        name = str(item.get("name") or "")
        # 被多条账本同时认领的成员会把每个认领者都算一遍：这正是要暴露的东西，
        # 一个名字出现在两组里就说明"账本自己都指不实它是哪个模型"。
        for row in (item.get("idents") or [item]):
            sig = " / ".join(x for x in _shard_identity(row) if x)
            members = groups.setdefault(sig, [])
            if name not in members:
                members.append(name)
    out: Dict[str, Any] = {
        "conflict": len(groups) > 1,
        "groups": groups,
        "members": len(traced),
        "reason": "",
    }
    if out["conflict"]:
        out["reason"] = "同族分片分别指向 {} 种不同来历，无法确认是同一份权重".format(
            len(groups)
        )
    return out


def _shard_split(
    dirpath: str,
    family: Dict[str, Any],
    traced: List[Dict[str, Any]],
    local_name: str,
    local_size: int,
) -> Dict[str, Any]:
    """跨提交/同名不同模型时，按体积把这一族收窄到唯一来历（E64）。

    E59 的处置是"冲突就整族不认"，安全但一刀切：同一份权重的两个提交在缓存里
    并存（重新转存/重新上传）也会被判成冲突，于是明明能说清的文件反而落回
    ``unknown``。本条补的是**能判就判**：

    * 先看本片体积：某组声明了本片段字节数且与盘上一致，就是它；
    * 本片判不了（该组没记本片体积），再看整族：某组对它声明过的每一片都对得上，
      而其它组对不上，则整族归它；
    * **仍然判不了就继续拒认**。两组体积完全相同（内容不同的重传）时，体积
      这一层已经用尽，只能如实报"无法区分"，绝不按顺序取第一个。
    """
    out: Dict[str, Any] = {
        "available": False,
        "picked": "",
        "why": "",
        "candidates": [],
        "ambiguous": False,
        "reason": "",
    }
    if not traced:
        out["reason"] = "族内没有可核对的来历"
        return out

    present: Dict[str, int] = {}
    for member in [local_name] + list(family.get("files") or []):
        if member in present:
            continue
        try:
            present[member] = int(os.path.getsize(os.path.join(dirpath, member)))
        except OSError:
            continue
    if local_name not in present:
        out["reason"] = "盘上读不到本文件体积，无法按体积归属"
        return out

    groups: Dict[str, Dict[str, Any]] = {}
    for item in traced:
        for row in (item.get("idents") or [item]):
            sig = " / ".join(x for x in _shard_identity(row) if x)
            if not sig:
                continue
            cell = groups.setdefault(
                sig, {"sig": sig, "sizes": {}, "hard": 0}
            )
            for key, value in (row.get("sizes") or {}).items():
                if isinstance(value, int):
                    cell["sizes"][str(key)] = value
            # 硬认领：族成员本身够硬（HF 提交号/体积对上），或被该条目 size_match
            if row is item:
                hard = bool(item.get("strong"))
            else:
                hard = str(row.get("status") or "") == "size_match"
            if hard:
                cell["hard"] = 1

    for cell in groups.values():
        compared = ok = 0
        for member, size in present.items():
            declared = cell["sizes"].get(member)
            if declared is None:
                continue
            compared += 1
            if int(declared) == int(size):
                ok += 1
        cell["compared"] = compared
        cell["ok"] = ok
        cell["agree"] = compared > 0 and ok == compared
        cell["local_decl"] = cell["sizes"].get(local_name)

    local_pool = [
        c for c in groups.values()
        if c["hard"] and c["local_decl"] is not None
        and int(c["local_decl"]) == int(present[local_name])
    ]
    agree_pool = [c for c in groups.values() if c["hard"] and c["agree"]]
    pool, why = (local_pool, "size") if local_pool else (agree_pool, "family_size")

    out["available"] = True
    out["candidates"] = [
        {
            "sig": c["sig"],
            "hard": bool(c["hard"]),
            "compared": c["compared"],
            "ok": c["ok"],
            "local_decl": c["local_decl"],
        }
        for c in groups.values()
    ]
    if len(pool) == 1:
        winner = pool[0]
        out["picked"] = winner["sig"]
        out["why"] = why
        out["reason"] = (
            "本片体积与声明一致" if why == "size"
            else "族内 {}/{} 片体积一致".format(winner["ok"], winner["compared"])
        )
    elif not pool:
        out["ambiguous"] = True
        out["reason"] = "没有任何一族的体积能与盘上对上"
    else:
        out["ambiguous"] = True
        out["reason"] = "{} 组体积都对得上，无法区分".format(len(pool))
    return out


def _sig_text(sig: str) -> str:
    """把归属指纹压成一句话（标签用）。"""
    head, _, rest = str(sig or "").partition(" / ")
    parts = [p for p in rest.split(" / ") if p]
    if head == "hf":
        return "HF {}{}".format(parts[0] if parts else "未知仓",
                                "@" + parts[1] if len(parts) > 1 else "")
    return "账本 {}".format(parts[0] if parts else "未记仓")


def _family_sizes(name: str, sizes: Any) -> Dict[str, int]:
    """账本条目里与本文件**同族**的声明体积表（E64）。

    跨提交/同名不同模型的归属，最后一层只能靠体积：同族每片的名字唯一，账本若
    连每片字节数都记了，就能把"这一族到底是哪一份权重"算实。这里只挑同 prefix、
    同总片数的名字，避免把同目录其它模型的体积带进来当噪声。
    """
    out: Dict[str, int] = {}
    if not isinstance(sizes, dict):
        return out
    fam = _shard_of(name)
    for raw_name, raw_size in list(sizes.items())[: MAX_SHARD_MEMBERS * 2]:
        fname = str(raw_name)
        if fam:
            other = _shard_of(fname)
            if (
                not other
                or other["prefix"] != fam["prefix"]
                or other["total"] != fam["total"]
            ):
                continue
        elif fname != name:
            continue
        try:
            out[fname] = int(raw_size)
        except (TypeError, ValueError):
            continue
    return out


def _snapshot_sizes(
    hf: Dict[str, Any], family: Dict[str, Any], local: str
) -> Dict[str, int]:
    """某个提交的快照目录里，同族各片的真实体积（E64）。

    族成员通常躺在用户的 ``models/`` 里，自己不带提交信息；能代表"这个提交的
    体积表"的只有它自己的快照目录。stat 代价可忽略（跟随软链，不读内容），
    读不到就当这条提交没体积表——**不猜**。
    """
    base = str(hf.get("hub_base") or "")
    commit = str(hf.get("commit") or "")
    out: Dict[str, int] = {}
    if not base or not commit:
        return out
    snap = os.path.join(base, "snapshots", commit)
    names = [local] + [m for m in (family.get("files") or []) if m != local]
    for member in names[: MAX_SHARD_PROBE + 1]:
        try:
            out[member] = int(os.path.getsize(os.path.join(snap, member)))
        except OSError:
            continue
    return out


def _ledger_matches(
    name: str,
    specs: List[Any],
    size: Optional[int] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """账本里有没有别的条目声明了**同名**文件。

    返回 ``(认领该文件的条目 key 列表, {key: 声明细节})``。

    同名本身不足以认领，还要过体积这一关（E58）：账本记了字节数时，必须逐字节
    一致。少了这道，任何叫 ``ae.safetensors`` 的文件都会被认成 flux.vae；分片名
    ``model-00001-of-00004`` 更是重灾区——账本里 2/4/8 片是三个不同模型，而
    "第 1 片"在各自族里都叫同一个名字，只有体积能分开。

    体积对得上才是 ``size_match``；账本没记体积只能算 ``declared_only``（弱认领，
    如实标注"仅同名"）；对不上记 ``rejected``，不认领但留痕，让面板能说
    "同名但体积不符"。
    """
    keys: List[str] = []
    detail: Dict[str, Any] = {}
    rejects: List[Dict[str, Any]] = []
    for spec in specs:
        key = str(getattr(spec, "key", "") or "")
        files = [str(f) for f in (getattr(spec, "files", ()) or ())]
        if name not in files:
            continue
        sizes = getattr(spec, "sizes", {}) or {}
        declared = sizes.get(name) if isinstance(sizes, dict) else None
        try:
            declared = int(declared) if declared else None
        except (TypeError, ValueError):
            declared = None

        status = "declared_only"
        if declared and size:
            if int(size) == declared:
                status = "size_match"
            else:
                rejects.append({
                    "key": key,
                    "reason": "体积不符（账本 {} / 本地 {}）".format(
                        _human_size(declared), _human_size(int(size))
                    ),
                    "declared_size": declared,
                    "repo": str(getattr(spec, "repo", "") or ""),
                })
                continue
        keys.append(key)
        detail[key] = {
            "status": status,
            "declared_size": declared,
            "files": files[:8],
            "repo": str(getattr(spec, "repo", "") or ""),
            # E60：把"这条认领是弱认领"结构化地留出来。弱认领不去区分"同名同体积"
            # 和"只是同名"，既是判据的漏洞，也是 E59 ambiguous 的主要来源——面板与
            # 回灌侧需要能直接读出"该去补齐哪几个条目的字节数"，而不是从 status
            # 字符串里反推。
            "weak": status == "declared_only",
            # E64：同族声明体积表，供跨提交按体积精确归属
            "sizes": _family_sizes(name, getattr(spec, "sizes", {}) or {}),
        }
    if rejects:
        detail["_rejected"] = rejects
    return keys, detail


def _sidecars(dirpath: str, name: str) -> List[str]:
    """同茎旁证文件：下载器/转换脚本留下的 .json / .metadata 之类。"""
    stem = name
    for suf in audit_mod.PARTIAL_SUFFIXES:
        if stem.lower().endswith(suf):
            stem = stem[: -len(suf)]
            break
    out: List[str] = []
    base = os.path.splitext(stem)[0]
    for cand in (stem + ".json", stem + ".metadata", stem + ".info",
                 base + ".json", base + ".metadata"):
        full = os.path.join(dirpath, cand)
        if os.path.isfile(full) and cand != name:
            out.append(cand)
    for suf in _SIDECAR_SUFFIXES:
        full = os.path.join(dirpath, stem + suf)
        if os.path.isfile(full) and os.path.basename(full) not in out and stem + suf != name:
            out.append(stem + suf)
    return sorted(set(out))[:8]


def _siblings(dirpath: str, name: str, declared: set) -> Dict[str, Any]:
    """同目录里的兄弟：哪些被账本声明过、哪些同样是孤儿。

    同族多分片的典型形态是 ``model-00001-of-00004.safetensors`` 全家躺在一起，
    其中一两个被账本认领、其余没认领——这几乎百分百是"同族漏登记"。
    """
    out: Dict[str, Any] = {"total": 0, "declared": [], "truncated": False}
    try:
        entries = sorted(os.listdir(dirpath))
    except OSError:
        return out
    weights: List[str] = []
    for entry in entries[:MAX_SIBLINGS * 4]:
        if entry == name:
            continue
        full = os.path.join(dirpath, entry)
        if not os.path.isfile(full):
            continue
        if not entry.lower().endswith(tuple(e.lower() for e in sf.EXTS)):
            continue
        weights.append(entry)
    out["total"] = len(weights)
    out["truncated"] = len(weights) > MAX_SIBLINGS
    out["declared"] = [w for w in weights if w in declared][:MAX_SIBLINGS]
    return out


#: 头部里由框架/格式自动写入、**不含身份信息**的键。
#:
#: safetensors 无论哪个模型都会写 ``format=pt``，把它当"文件自带元数据可证身份"
#: 是纯幻觉——真机抽查时 gemma 分片就是靠 ``format=pt`` 被判成 identity 的，属于
#: 假证据，必须排除。
GENERIC_META_KEYS = frozenset({
    "format", "header_bytes", "tensor_count", "note", "layout", "dtype", "dtypes",
    "quantization", "quant_method", "tensor_data_end", "size", "version",
})


def _named_meta(meta: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """取出真正能指向"这一个模型"的元数据键（剔除通用键与空值）。"""
    out: Dict[str, str] = {}
    for key, value in (meta or {}).items():
        text = str(value).strip()
        if not text:
            continue
        if str(key).strip().lower() in GENERIC_META_KEYS:
            continue
        out[key] = text
    return out


def _mtime_of(path: str) -> float:
    """取 mtime；取不到返回 0（调用方按"没有时间信息"处理，不当作证据）。"""
    try:
        return float(os.stat(path).st_mtime)
    except OSError:
        return 0.0


def _intake_evidence(
    store: Optional[Dict[str, Any]],
    name: str,
    size: int,
    mtime: float,
) -> Dict[str, Any]:
    """把下载登记表折算成一格证据。

    两条纪律：
    * 登记表被 ``TDS_REGISTRY_INTAKE_OFF`` 关掉时**返回 available=False 而不是空表**，
      否则 A/B 对照里"没登记"和"登记了但没命中"会长得一模一样；
    * 登记表读不了（坏文件/权限）同样把原因带回 payload，不假装没这回事。
    """
    if intake_mod.disabled():
        return {
            "available": False,
            "hit": False,
            "strength": "",
            "repo": "",
            "at": "",
            "reason": "下载登记已通过环境变量关闭",
        }
    try:
        data = store if store is not None else intake_mod.load()
    except Exception as exc:  # noqa: BLE001
        return {
            "available": False,
            "hit": False,
            "strength": "",
            "repo": "",
            "at": "",
            "reason": "下载登记读取失败：{}".format(exc),
        }
    return intake_mod.lookup(data, name, size=size, mtime=mtime)


def _verdict_of(evidence: Dict[str, Any]) -> str:
    """按证据强弱定级。顺序即优先级：能自证 > 能溯源 > 有同族 > 只像 > 啥也没有。

    ``ledger_family`` 的准入在 E58 收紧了：只有"同名且体积对得上"或"同族分片
    有人被认领"才算。之前把"同目录里有账本文件"也当同族，等于说
    ``text_encoders/`` 下放什么都能沾 t5xxl 的光——同目录只是同一个文件夹，
    不是同一个模型。

    E61 再把"被认领"里的水分挤掉：**只有同名、账本没记字节数的认领（弱认领）
    不算认领**。它连"这是不是那份权重"都没回答，给它 pass 会让文件在处置侧被
    ``skip_traced`` 摘出批次，等于用一个名字换来"已确认"的假象。弱认领退回
    ``hint_only``（warn，仍进批次，可回滚），并提示补齐体积后即可转正。
    """
    embedded = evidence.get("embedded") or {}
    if _named_meta(embedded.get("metadata") or {}):
        return VERDICT_IDENTITY
    hf = evidence.get("hf_cache") or {}
    if hf.get("revision"):
        return VERDICT_HF_REPO
    # E62：下载登记。只有"登记时记了体积且与落盘一致"(hard) 才升级结论；
    # soft（只记了文件名）只加标签不改级——它和 E61 眼里的"弱认领"是同一类东西：
    # 说出了有人要下这个名字，但没说这就是那份权重。
    intake = evidence.get("intake") or {}
    if intake.get("hit") and intake.get("strength") == "hard":
        return VERDICT_INTAKE
    ledger = evidence.get("ledger") or {}
    if ledger.get("same_name"):
        detail = ledger.get("detail") or {}
        # E61：至少有一条是 size_match 才算"同名且体积对得上"；全是弱认领就不认。
        if any(
            (detail.get(str(k)) or {}).get("status") == "size_match"
            for k in ledger["same_name"]
        ):
            return VERDICT_LEDGER_FAMILY
    shard = evidence.get("shard") or {}
    # E59：族内证据必须自洽。跨提交/同名不同模型时退回不认领——把来历不明的
    # 文件判成 pass，会直接导致它在处置侧被摘出批次，比判 unknown 更危险。
    # E61：自洽还不够，族里至少要有一条硬认领，否则整族只是"名字撞上了"。
    # E64：冲突若已按体积收窄到唯一来历（``split.picked``），就等于自洽——
    # 跨提交并存不再一律作废；收窄不了时照旧拒认。
    strength = shard.get("strength") or {}
    conflict = shard.get("conflict") or {}
    split = shard.get("split") or {}
    if (
        shard.get("traced")
        and not strength.get("weak_only")
        and (not conflict.get("conflict") or bool(split.get("picked")))
    ):
        return VERDICT_LEDGER_FAMILY
    if (evidence.get("hint_key") or "").strip():
        return VERDICT_HINT_ONLY
    return VERDICT_UNKNOWN


def provenance(
    to: Optional[str] = None,
    rel: str = "",
    catalog: Optional[Dict[str, Any]] = None,
    log_path: Optional[str] = None,
    with_embedded: bool = True,
    intake_store: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """反查单个未登记落盘文件的来源。只读，异常一律降级。

    ``rel`` 是相对 ``models`` 根的路径（如 ``unet/foo.safetensors``）。
    """
    started = time.monotonic()
    payload: Dict[str, Any] = {
        "available": False,
        "root": to or "",
        "rel": "",
        "name": "",
        "exists": False,
        "size": 0,
        "mb": 0.0,
        "mtime": "",
        "level": "warn",
        "verdict": VERDICT_UNKNOWN,
        "verdict_text": _VERDICT_TEXT[VERDICT_UNKNOWN],
        "evidence": {},
        "labels": [],
        "advice": _ADVICE[VERDICT_UNKNOWN],
        "warnings": [],
        "elapsed_s": 0.0,
    }
    try:
        rel_posix, name = _safe_rel(rel)
    except ValueError as exc:
        payload["reason"] = str(exc)
        payload["elapsed_s"] = round(time.monotonic() - started, 3)
        return payload
    root = to or sf.default_models_root()
    payload["root"] = root
    payload["rel"] = rel_posix
    payload["name"] = name
    if not root or not os.path.isdir(root):
        payload["reason"] = "落点目录不存在或不可读，无从反查"
        payload["elapsed_s"] = round(time.monotonic() - started, 3)
        return payload

    path = os.path.join(root, *rel_posix.split("/"))
    payload["path"] = path
    if not os.path.isfile(path):
        payload["reason"] = "该路径不是已落盘的文件"
        payload["elapsed_s"] = round(time.monotonic() - started, 3)
        return payload

    try:
        stat = os.stat(path)
        payload["size"] = int(stat.st_size)
        payload["mb"] = _mb(stat.st_size)
        payload["mtime"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime))
    except OSError as exc:
        payload["warnings"].append("取文件属性失败：{}".format(exc))
    payload["exists"] = True

    try:
        raw_catalog = catalog if catalog is not None else catalog_mod.load_catalog()
        # E58：catalog 允许传 dict（{key: spec}）或已展开的 spec 序列。此前只吃 dict，
        # 传了 list 就会被下面的 except 吞掉，账本证据静默清零——调用方看不出错，
        # 只会以为"文件确实没账本记录"。宁可多认一种形状，也不要在证据上装瞎。
        specs = list(raw_catalog.values()) if hasattr(raw_catalog, "values") else list(raw_catalog)
        if not hasattr(raw_catalog, "values"):
            payload["warnings"].append("catalog 以序列传入，已按条目直接使用")
    except Exception as exc:  # noqa: BLE001
        specs = []
        payload["warnings"].append("账本加载失败（已降级为无同族证据）：{}".format(exc))

    hints = audit_mod._name_hints(specs)
    declared = set(hints.keys())
    dirpath = os.path.dirname(path)
    # 半成品名（x.safetensors.part）的 stem 才是账本里可能声明的那个名字，
    # 只按全名查会漏，和 audit 的 hints.get(stem) 口径保持一致。
    stem = _strip_partial(name)

    shard_family = _shard_family(dirpath, name)

    ledger_keys, ledger_detail = _ledger_matches(
        name, specs, size=int(payload.get("size") or 0)
    )
    evidence: Dict[str, Any] = {
        "ledger": {
            "same_name": ledger_keys,
            "detail": ledger_detail,
            # E60：被弱认领（账本没记字节数）的条目单独列出来。补齐体积后这些
            # 文件名会转成 size_match，E59 的 ambiguous 也就随之减少——把"该补谁"
            # 变成可执行清单，而不是留在状态字符串里。
            "weak": [
                str(k) for k in ledger_keys
                if (ledger_detail.get(str(k)) or {}).get("weak")
            ],
        },
        "hint_key": hints.get(name) or hints.get(stem) or "",
        "hf_cache": _hf_trace(path),
        "sidecar": _sidecars(dirpath, name),
        "sibling": _siblings(dirpath, name, declared),
        "shard": shard_family,
        "log": _log_hits(log_path if log_path is not None else _find_log(root), name),
    }
    if shard_family.get("is_shard"):
        evidence["shard"]["traced"] = _shard_traced(
            dirpath, shard_family, specs
        )
        # E59：族内证据必须彼此自洽才有资格代表这个文件。互相矛盾时保留证据原文
        # 供人核对，但不再据此认领。
        evidence["shard"]["conflict"] = _shard_conflict(
            evidence["shard"]["traced"]
        )
        # E61：族内至少一条硬认领，才允许整族背书。
        evidence["shard"]["strength"] = _shard_strength(
            evidence["shard"]["traced"]
        )
        # E64：冲突不等于判不了。按体积把族收窄到唯一来历，能判的就判，
        # 判不了的留给冲突结论拒认（面板会说明"体积也对得上/对不上"）。
        evidence["shard"]["split"] = _shard_split(
            dirpath,
            shard_family,
            evidence["shard"]["traced"],
            name,
            int(payload.get("size") or 0),
        )
    if with_embedded:
        evidence["embedded"] = _embedded_meta(path, name)

    # E62：下载意图证据（登记表可能被环境变量整体关掉，关掉就等于这格证据不存在）。
    evidence["intake"] = _intake_evidence(
        store=intake_store,
        name=name,
        size=int(payload.get("size") or 0),
        mtime=_mtime_of(path),
    )

    verdict = _verdict_of(evidence)
    payload["evidence"] = evidence
    payload["verdict"] = verdict
    payload["verdict_text"] = _VERDICT_TEXT[verdict]
    payload["advice"] = _ADVICE[verdict]
    payload["level"] = "pass" if verdict in (
        VERDICT_IDENTITY, VERDICT_HF_REPO, VERDICT_INTAKE, VERDICT_LEDGER_FAMILY
    ) else "warn"
    payload["labels"] = _labels(payload)
    payload["available"] = True
    payload["elapsed_s"] = round(time.monotonic() - started, 3)
    return payload


def _labels(payload: Dict[str, Any]) -> List[str]:
    """把证据压成中文短标签，界面/CLI 共用同一套措辞。"""
    labels: List[str] = []
    evidence = payload.get("evidence") or {}
    ledger = evidence.get("ledger") or {}
    if ledger.get("same_name"):
        detail = ledger.get("detail") or {}
        weak = list(ledger.get("weak") or [])
        # E61：同名条目可能有好几条，只要有一条体积对得上就算硬认领；
        # 不能再拿"第一条"的状态代表全部（顺序不同结论就不同）。
        hard = [
            str(k) for k in ledger["same_name"]
            if (detail.get(str(k)) or {}).get("status") == "size_match"
        ]
        if hard:
            labels.append(
                "账本同名且体积逐字节一致：{}（{}）".format(
                    ", ".join(hard[:3]),
                    _human_size((detail.get(hard[0]) or {}).get("declared_size")),
                )
            )
        else:
            labels.append(
                "账本同名声明：{}（账本未记体积，仅同名）".format(
                    ", ".join(str(k) for k in ledger["same_name"][:3])
                )
            )
            # 说清楚后果：用户看到 pass/warn 的差别，必须能自己判断要不要补数据。
            labels.append(
                "仅同名不作归属依据（弱认领），本文件退回待人工判断"
            )
        if weak:
            # 弱认领光说"账本未记体积"不够：用户无从知道这是可以修的数据缺失。
            # 把条目名和修法一起给出来（E60：tds registry sizes 补齐）。
            labels.append(
                "账本缺字节数需补齐：{}（补齐前这些声明只能算同名，"
                "不能当体积证据）".format(", ".join(weak[:3]))
            )
    elif (evidence.get("hint_key") or "").strip():
        labels.append("文件名疑似条目 {}".format(evidence["hint_key"]))
    # 被体积/片数否掉的同名条目要说出来：不说的话，用户只会看到"没证据"，
    # 却不知道我们其实查过一个很像的条目、是体积把它排除了。
    for item in (ledger.get("detail") or {}).get("_rejected") or []:
        labels.append("同名但已排除 {}（{}）".format(item.get("key"), item.get("reason")))
    shard = evidence.get("shard") or {}
    if shard.get("is_shard"):
        text = "分片 {}/{}".format(shard.get("idx"), shard.get("total"))
        if shard.get("files"):
            text += "，同族另有 {} 片".format(len(shard["files"]))
        if shard.get("missing"):
            text += "，族内缺 {}".format(
                ",".join(str(i) for i in shard["missing"][:6])
            )
        labels.append(text)
        conflict = shard.get("conflict") or {}
        split = shard.get("split") or {}
        if conflict.get("conflict") and split.get("picked"):
            # E64：能按体积收窄到唯一来历，就不再是"来历不一致"。
            # 但必须把收窄依据写出来——用户要能自己复核"凭什么归这一组"。
            labels.append(
                "同族跨提交已按体积归属：{}（{}）".format(
                    _sig_text(split["picked"]), split.get("reason") or ""
                )
            )
        elif conflict.get("conflict"):
            # 不能只说"同族有人被认领"就完事：用户看到的必须能自己复核，
            # 所以把每一种来历的代表成员列出来。
            picks = []
            for sig, members in list((conflict.get("groups") or {}).items())[:3]:
                head, _, rest = sig.partition(" / ")
                if head == "hf":
                    who = "HF " + (rest or "未知提交")
                else:
                    who = "账本 " + (rest.split(" / ")[0] or "未记仓")
                picks.append("{}（{}）".format(
                    who[:48], ", ".join(members[:2]) or "无"
                ))
            labels.append("同族分片来历不一致，不作同族依据：{}".format("；".join(picks)))
            if split.get("available"):
                # 体积这一层已经用尽，说清楚"是体积也对得上"还是"一组都对不上"，
                # 否则用户会以为我们没试过。
                labels.append("体积无法收窄到唯一来历：{}".format(
                    split.get("reason") or "未知"
                ))
        strength = shard.get("strength") or {}
        if strength.get("weak_only"):
            labels.append(
                "同族分片只有同名弱认领 {} 条（账本未记字节数），"
                "不作同族依据".format(strength.get("soft"))
            )
        for item in (shard.get("traced") or [])[:2]:
            if conflict.get("conflict") and not split.get("picked"):
                tail = "（仅参考，来历不一致）"
            elif strength.get("weak_only"):
                tail = "（仅参考，弱认领）"
            else:
                tail = ""
            if item.get("by") == "hf":
                rev = item.get("revision") or item.get("repo") or ""
                if item.get("missing_in_main"):
                    # E65：同族这片在 main 里已经没有——重下最新版不一定能补回来
                    rev += "（main 内已无此文件）"
                labels.append("同族分片 {} 在 HF 快照 {}{}".format(
                    item.get("name"),
                    rev,
                    tail,
                ))
            else:
                labels.append("同族分片 {} 被账本认领：{}{}".format(
                    item.get("name"), ", ".join(item.get("keys") or []), tail
                ))
    hf = evidence.get("hf_cache") or {}
    if hf.get("revision"):
        text = "HF 来源 {}".format(hf["revision"])
        # E64：这一片属于旧提交，就不该让人以为它来自 refs/main 指向的最新版
        if hf.get("off_main"):
            names = hf.get("ref_names") or []
            if names:
                # 说出是哪个 ref 指过来的（main 之外），比"非 main"具体
                text += "（非 main 提交，来自 {}）".format(", ".join(names[:2]))
            else:
                text += "（非 main 提交）"
        # E65：main 提交里已经没这个文件了——本地这份不可能是按 main 拉的
        if hf.get("missing_in_main"):
            text += "（refs/main 的提交内无同名文件）"
        if len(hf.get("commits") or []) > 1:
            text += "（该 blob 被 {} 个提交引用，归属需按体积区分）".format(
                len(hf["commits"])
            )
        if len(hf.get("twin_commits") or []) > 1:
            # E65：归属已由路径定下，这里只是告知"别的提交也挂过同一实体"
            text += "（同一实体被 {} 个提交引用，归属仍按路径）".format(
                len(hf["twin_commits"])
            )
        labels.append(text)
    elif hf.get("repo"):
        labels.append("位于 HF 缓存 {}（无 refs，提交未知）".format(hf["repo"]))
    intake = evidence.get("intake") or {}
    if intake.get("hit"):
        if intake.get("strength") == "hard":
            labels.append(
                "下载登记 {} 于 {}{}".format(
                    intake.get("repo"), intake.get("at"),
                    "（体积与落盘一致）" if intake.get("size_match") else "",
                )
            )
        else:
            labels.append(
                "下载登记 {} 于 {}（未记体积，仅按文件名与时间命中，"
                "不作归属依据）".format(intake.get("repo"), intake.get("at"))
            )
    elif intake.get("available") and intake.get("reason"):
        # 没命中也要说清楚是"查了没有"还是"压根没查"：前者能排除某个来源，
        # 后者什么都不能说明。两者混为一谈，用户就会把"没登记"当成"来历不明"。
        labels.append("下载登记未命中：{}".format(str(intake["reason"])[:60]))
    embedded = evidence.get("embedded") or {}
    meta = embedded.get("metadata") or {}
    named = _named_meta(meta)
    if named:
        picks = ["{}={}".format(k, str(v)[:40]) for k, v in list(named.items())[:3]]
        labels.append("头部元数据 {}".format("; ".join(picks)))
    elif meta:
        # 只有 format=pt 这类通用键：如实说"有键但无身份信息"，别让人误读成证据
        keys = ", ".join(str(k) for k in list(meta.keys())[:3])
        labels.append("头部仅通用键（{}），不含身份信息".format(keys))
    elif embedded.get("error"):
        labels.append("头部不可读（{}）".format(str(embedded["error"])[:60]))
    for item in (evidence.get("sidecar") or [])[:3]:
        labels.append("同茎旁证 {}".format(item))
    sibling = evidence.get("sibling") or {}
    if sibling.get("declared"):
        labels.append(
            "同目录另有账本文件 {} 个（仅同目录，不作同族依据）".format(
                len(sibling["declared"])
            )
        )
    for line in (evidence.get("log") or [])[:2]:
        labels.append("日志命中：{}".format(line[:80]))
    if not labels:
        labels.append("无任何证据命中")
    return labels


def trace_many(
    to: Optional[str] = None,
    rels: Optional[List[str]] = None,
    catalog: Optional[Dict[str, Any]] = None,
    log_path: Optional[str] = None,
    with_embedded: bool = True,
    limit: int = 50,
    intake_store: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """批量反查（CLI/面板一次问多个孤儿）。

    刻意不做"全目录自动批量"：反查会读头部、扫日志，对 107 个文件全量跑要几十秒，
    而处置决策通常是逐批做的。要全量请自己把清单喂进来。

    登记表在这里读一次往下传：逐文件 load 会在几十个文件时反复读盘，
    而且中途被改会让同一批结果出自两个版本的登记表。
    """
    started = time.monotonic()
    items: List[Dict[str, Any]] = []
    rels = [r for r in (rels or []) if str(r).strip()]
    shared = intake_store
    if shared is None and not intake_mod.disabled():
        try:
            shared = intake_mod.load()
        except Exception:  # noqa: BLE001
            shared = intake_mod.empty()
    for rel in rels[: max(1, int(limit))]:
        items.append(
            provenance(
                to=to, rel=rel, catalog=catalog, log_path=log_path,
                with_embedded=with_embedded, intake_store=shared,
            )
        )
    counts: Dict[str, int] = {}
    for item in items:
        verdict = str(item.get("verdict") or VERDICT_UNKNOWN)
        counts[verdict] = counts.get(verdict, 0) + 1
    root = (items[0].get("root") if items else None) or to or ""
    return {
        "available": any(item.get("available") for item in items) if items else False,
        "root": root,
        "items": items,
        "counts": counts,
        "truncated": len(rels) > max(1, int(limit)),
        "elapsed_s": round(time.monotonic() - started, 3),
    }


def describe(payload: Dict[str, Any]) -> str:
    """一段人话，供 CLI 与面板的错误位使用。不含绝对路径，避免外泄无关目录结构。"""
    if not payload.get("available"):
        return "反查不可用：{}".format(payload.get("reason") or "未知原因")
    lines = [
        "{}  {}".format(payload.get("rel") or "", "(%.1f MB)" % float(payload.get("mb") or 0)),
        "结论：{}（{}）".format(
            payload.get("verdict_text") or "", payload.get("verdict") or ""
        ),
        "建议：{}".format(payload.get("advice") or ""),
        "证据：",
    ]
    for label in payload.get("labels") or []:
        lines.append("  - {}".format(label))
    for warning in payload.get("warnings") or []:
        lines.append("注意：{}".format(warning))
    return "\n".join(lines)
