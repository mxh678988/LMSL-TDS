# -*- coding: utf-8 -*-
"""E44：内容指纹校验（补闸的最后一个盲区）。

E43 的闸靠**体积**判断账本与本地是否一致，这留下一个静默缺口：

* 上游重打包后分片数、量化位宽全不变，体积**恰好**相同，内容却换了 ——
  体积比对一路绿灯，判档数字看起来可信，拿到的却是另一份权重；
* 本地文件被同名替换、或下载工具把尾部补零补齐到声明体积，体积同样对得上。

这两种情况闸一声不响，比"拦住"更危险：错的东西被当成对的用。

本模块用远端 LFS 提供的 ``sha256`` 做内容级核对：

* **只读本地**，不联网 —— 摘要来自账本条目的 ``checksums``（由
  ``tools/e36_backfill.py --write`` 固化，见 E36/E44）；
* **抽样优先**：全量哈希 22 GB 权重代价太高，默认按"小文件全验 + 权重分片按字节
  预算"挑选，预算用完就停，没抽到的一律计入"未核"（``total - checked``），
  **绝不把"没验"说成"验过了"**（E45 修的口子正是这里：早期版本把未抽到的文件
  既不算通过也不算跳过，结论被误报成 ``ok``）；
* **永不臆测**：没有摘要、读不到文件、超预算，一律是``skipped``，不是``ok``。

判定只回答一件事：本地这份文件的字节内容，是否就是账本登记的那一份。
"""
from __future__ import annotations

import hashlib
import os
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

#: 内容与账本登记摘要一致
STATUS_OK = "digest_ok"
#: 有文件内容与登记摘要不符 —— 本地这份不是账本登记的那一份
STATUS_MISMATCH = "digest_mismatch"
#: 部分文件通过、部分被跳过（无摘要/超预算），结论不完整
STATUS_PARTIAL = "digest_partial"
#: 一个文件都没验成（无摘要、无预算、文件不存在）
STATUS_SKIPPED = "digest_skipped"
#: 条目本身没有登记任何摘要
STATUS_NO_CHECKSUM = "digest_no_checksum"

#: 校验模式：抽样 / 全量
MODE_SAMPLE = "sample"
MODE_ALL = "all"

#: 单次校验的字节预算（抽样模式）：默认 512 MB，够覆盖常见小分片与全部小文件
DEFAULT_MAX_BYTES = 512 * 1024 * 1024
#: 单次校验的时间预算（秒）：检查点式，超了不再开新文件
DEFAULT_BUDGET_S = 30.0
#: 读盘块大小：4 MB 在 NVMe 上足够跑满带宽，又不至于让单块占用过久不可中断
DEFAULT_CHUNK = 4 * 1024 * 1024

#: 分片命名：``xxx-00001-of-00003.safetensors``（只认显式声明，猜不出的当普通权重）
_SHARD_RE = re.compile(r"(?:^|[-_.])(\d+)-of-(\d+)(?=[-_.]|$)", re.IGNORECASE)

#: 权重文件后缀：这类文件才需要按字节预算抽样，配置文件一律优先验完
_WEIGHT_EXTS = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt", ".onnx")


def is_weight(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in _WEIGHT_EXTS


class BudgetExceeded(Exception):
    """时间预算用尽（内部信号，不对调用方抛出）。"""


def hash_file(
    path: str,
    chunk_size: int = DEFAULT_CHUNK,
    algo: str = "sha256",
    deadline: Optional[float] = None,
    started: Optional[float] = None,
    progress: Optional[Any] = None,
) -> Tuple[str, int]:
    """流式计算文件摘要 → ``(hexdigest, bytes_read)``。

    ``deadline`` 给出时，每读一块检查一次是否超时；超时抛 :class:`BudgetExceeded`，
    由调用方决定把这文件记为跳过（不会得到半截摘要）。

    ``progress(read_bytes, total_bytes)``（E49）：块级回调。20 GB 权重全量核要读两分钟，
    只在文件边界回报进度等于"读期间毫无动静"，CLI 上跟卡死没区别。
    """
    digest = hashlib.new(algo)
    read = 0
    t0 = started if started is not None else time.monotonic()
    total = 0
    if progress is not None:
        try:
            total = int(os.path.getsize(path))
        except OSError:
            total = 0
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
            read += len(block)
            if progress is not None:
                try:
                    progress(read, total)
                except Exception:  # noqa: BLE001 - 进度回调不许干扰核对
                    progress = None
            if deadline is not None and time.monotonic() - t0 > deadline:
                raise BudgetExceeded()
    return digest.hexdigest(), read


def shard_pos(name: str) -> Optional[Tuple[int, int]]:
    """解析分片序号 → ``(第几片, 共几片)``；不是分片返回 ``None``。

    只认 ``xxx-00001-of-00003.safetensors`` 这类**显式声明**的分片命名。猜不出来
    就不猜——把普通权重当成"首片"去优先核，会白白吃掉预算。
    """
    hit = _SHARD_RE.search(os.path.basename(str(name or "")))
    if not hit:
        return None
    try:
        idx, total = int(hit.group(1)), int(hit.group(2))
    except (TypeError, ValueError):                      # pragma: no cover
        return None
    if total <= 0 or idx <= 0:
        return None
    return idx, total


def _pick_order(names: Sequence[str], sizes: Dict[str, int]) -> List[str]:
    """抽样顺序：配置文件 → 分片首/尾 → 其余权重（体积升序）。

    为什么要单独把首尾分片提到前面（E48）：分片下载的两个高频坏法是"尾部截断补零"
    和"首片重下未覆盖"，只按体积升序挑，大分片常年排不进预算，抽样就永远抽不到
    最该看的那些文件；再叠加"结论必须全核才算过"，等于把闸变成永远拦截。
    """
    plain = [n for n in names if shard_pos(n) is None]
    shards = [n for n in names if shard_pos(n) is not None]
    small_first = sorted(plain, key=lambda n: (is_weight(n), int(sizes.get(n, 0) or 0), n))
    heads = sorted(
        [n for n in shards if shard_pos(n)[0] == 1],
        key=lambda n: (shard_pos(n)[1], int(sizes.get(n, 0) or 0), n),
    )
    tails = sorted(
        [n for n in shards if shard_pos(n)[0] == shard_pos(n)[1]],
        key=lambda n: (shard_pos(n)[1], int(sizes.get(n, 0) or 0), n),
    )
    head_tail = set(heads) | set(tails)
    middle = sorted(
        [n for n in shards if n not in head_tail],
        key=lambda n: (shard_pos(n)[1], shard_pos(n)[0], int(sizes.get(n, 0) or 0), n),
    )
    return small_first + heads + tails + middle


def pick_files(
    files: Sequence[str],
    sizes: Dict[str, int],
    mode: str = MODE_SAMPLE,
    max_bytes: int = DEFAULT_MAX_BYTES,
    guarantee_head_tail: bool = True,
) -> List[str]:
    """挑选要校验的文件（抽样）。

    排序口径见 :func:`_pick_order`：**配置文件先于权重、分片首尾先于中段、同类按
    体积升序**。理由是"上游重打包"这类变化几乎必然同时体现在小文件上，而它们的
    校验成本几乎为零；权重分片只在预算还够时才纳入。

    ``guarantee_head_tail``（E48）：首/尾分片不受"预算已满就停"的收缩限制——
    只要单个文件本身就装得进预算，它们就必须进候选；否则抽样永远覆盖不到最容易
    坏的位置（详见 :func:`_pick_order`）。
    """
    names = [str(n) for n in files]
    if mode == MODE_ALL:
        return names
    picked: List[str] = []
    spent = 0
    for name in _pick_order(names, sizes):
        cost = int(sizes.get(name, 0) or 0)
        if cost and spent + cost > max_bytes and picked:
            if guarantee_head_tail and cost <= max_bytes:
                pos = shard_pos(name)
                if pos and (pos[0] == 1 or pos[0] == pos[1]):
                    picked.append(name)
                    spent += cost
                    continue
            # 预算不够就停；但至少保留一个（最小的）文件，让抽样总有结论
            continue
        picked.append(name)
        spent += cost
    return picked


def verify_paths(
    paths: Dict[str, str],
    checksums: Dict[str, str],
    chunk_size: int = DEFAULT_CHUNK,
    progress: Optional[Any] = None,
) -> Dict[str, Any]:
    """核对**刚下完的那批文件**（E49）：入参是 name → 落点绝对路径。

    为什么不复用 :func:`verify_spec`：它是"扫目录 + 猜哪份属于本条目"，适合下载前判
    本地存量；而下载刚结束的时候，落点是**确切的**（下载器刚刚写过），再扫一遍目录
    既慢又可能撞上同名文件/多副本歧义。这里只认下载器交出的路径，核的就是刚落盘的那一份。

    抽样在这里没有意义：抽样存在的理由是"读不动全部"，而"刚下完的文件是否完整"
    恰恰是抽样最容易漏的地方（尾片截断、落盘被截）。所以本函数**全量**核。

    ``progress(name, done_bytes, total_bytes)`` 可选，用于把 GB 级读盘进度交出去——
    静默读盘两分钟在 CLI 里看起来和卡死没区别。
    """
    sums = {
        str(k): str(v).strip().lower()
        for k, v in (checksums or {}).items()
        if str(v or "").strip()
    }
    started = time.monotonic()
    rows: List[Dict[str, Any]] = []
    ok: List[str] = []
    mismatched: List[str] = []
    missing: List[str] = []
    no_checksum: List[str] = []
    read_bytes = 0

    items = []
    for name, path in (paths or {}).items():
        name = str(name)
        path = str(path or "")
        size = 0
        try:
            size = os.path.getsize(path) if path and os.path.isfile(path) else 0
        except OSError:
            size = 0
        items.append((name, path, size))
    total_bytes = sum(s for _, _, s in items)

    for name, path, size in items:
        want = sums.get(name) or sums.get(os.path.basename(name)) or ""
        if not want:
            no_checksum.append(name)
            rows.append({"name": name, "status": "no_checksum", "path": path})
            continue
        if not path or not os.path.isfile(path):
            missing.append(name)
            rows.append({"name": name, "status": "missing", "path": path})
            continue
        cb = None
        if progress:
            done_before = read_bytes

            def cb(done: int, size: int, _name=name, _base=done_before,
                   _size=size) -> None:  # noqa: ARG001
                try:
                    progress(_name, _base + done, total_bytes)
                except Exception:  # noqa: BLE001
                    pass
        try:
            got, read = hash_file(path, chunk_size=chunk_size, progress=cb)
        except OSError as exc:
            missing.append(name)
            rows.append(
                {"name": name, "status": "unreadable", "path": path, "why": str(exc)}
            )
            continue
        read_bytes += read
        if got == want:
            ok.append(name)
            rows.append({"name": name, "status": "ok", "path": path})
        else:
            mismatched.append(name)
            rows.append(
                {
                    "name": name,
                    "status": "mismatch",
                    "path": path,
                    "expected": want,
                    "actual": got,
                }
            )

    if mismatched:
        status = STATUS_MISMATCH
    elif ok and not missing and not no_checksum:
        status = STATUS_OK
    elif not ok:
        status = STATUS_NO_CHECKSUM if no_checksum else STATUS_SKIPPED
    else:
        status = STATUS_PARTIAL

    return {
        "status": status,
        "total": len(items),
        "checked": len(ok) + len(mismatched),
        "ok": ok,
        "mismatched": mismatched,
        "missing": missing,
        "no_checksum": no_checksum,
        "bytes": read_bytes,
        "total_bytes": total_bytes,
        "elapsed_s": round(time.monotonic() - started, 3),
        "files": rows,
    }


def verify_spec(
    spec: Any,
    root: Optional[str],
    matched_dir: str = "",
    mode: str = MODE_SAMPLE,
    max_bytes: int = DEFAULT_MAX_BYTES,
    budget_s: float = DEFAULT_BUDGET_S,
    chunk_size: int = DEFAULT_CHUNK,
    progress: Optional[Any] = None,
) -> Dict[str, Any]:
    """校验单条条目在本地的那份文件 → 结论字典。

    ``matched_dir`` 为条目在 models 根下的相对目录（drift 报告里的 ``matched_dir``）。

    ``progress(name, done_bytes, total_bytes)`` 可选（E52）：把**块级**读盘进度交出去，
    与 :func:`verify_paths` 同一套口径（done 是含本文件在内、跨文件的累计字节）。
    面板核对一个 20 GB 条目要读几分钟，只在结束时给结论，用户会以为卡死。
    回调里的异常一律吞掉——进度报不出去不该让核对失败。
    """
    started = time.monotonic()
    key = str(getattr(spec, "key", "") or "")
    checksums = dict(getattr(spec, "checksums", {}) or {})
    sizes = dict(getattr(spec, "sizes", {}) or {})
    files = tuple(str(f) for f in (getattr(spec, "files", ()) or ()))

    out: Dict[str, Any] = {
        "key": key,
        "status": STATUS_SKIPPED,
        "mode": mode,
        "checked": 0,
        #: 声明文件里"有摘要、理论上可核"的条数（分母，**不是**本次真核了几个）
        "total": 0,
        "passed": [],
        "mismatched": [],
        "skipped": [],
        #: E45：本地根本不存在的声明文件（体积不符的常见成因，与"坏文件"必须区分）
        "missing": [],
        #: E45：声明了但没有摘要、永远无法核的文件
        "unverifiable": [],
        #: E45：是否"全部可核文件都核过且一致"——唯一能支撑"账本过期"结论的形态
        "complete": False,
        #: E48：本次实际参与校验的文件（抽样结果留证，便于解释"为什么结论是部分通过"）
        "picked": [],
        #: E48：时间预算是否在读文件途中被打断（打断后结论必然是部分通过）
        "truncated": False,
        #: E48：本次生效的读盘时间预算（``None`` 表示全量模式不限时）
        "time_budget_s": None,
        "bytes": 0,
        "elapsed_s": 0.0,
        "reason": "",
    }

    def _done(status: str, reason: str = "") -> Dict[str, Any]:
        out["status"] = status
        out["reason"] = reason
        # 完整 = 结论为"全对"、且**核过的条数等于该核的条数**、且没有本地缺失/未核项。
        # E45 修掉的正是"核了 1/2 却报 OK"：抽样没抽到的文件既不在 passed 也不在
        # skipped 里，E44 据此判 OK，闸就跟着把"证据不全"当成"账本过期"放行。
        out["complete"] = bool(
            status == STATUS_OK
            and out["checked"] >= out["total"] > 0
            and not out["missing"]
            and not out["unverifiable"]
        )
        out["elapsed_s"] = round(time.monotonic() - started, 3)
        return out

    if not checksums:
        return _done(STATUS_NO_CHECKSUM, "条目未登记摘要（重跑 tools/e36_backfill.py --write）")
    if not root or not os.path.isdir(root):
        return _done(STATUS_SKIPPED, "未找到 models 目录")

    base = os.path.join(root, matched_dir) if matched_dir else root
    # 只校验既有摘要、又确实在声明文件里的项
    candidates = [n for n in files if checksums.get(n)]
    out["total"] = len(candidates)
    out["unverifiable"] = [n for n in files if not checksums.get(n)]
    if not candidates:
        return _done(STATUS_NO_CHECKSUM, "声明的文件均无摘要")

    # 先做一遍零成本的"在不在"盘点：体积不符的成因里，"本地缺了分片"和
    # "本地分片坏了"处置方向相反，抽样结论必须能区分这两者（E45）。
    out["missing"] = [
        n for n in candidates if not os.path.isfile(os.path.join(base, n))
    ]

    picked = pick_files(candidates, sizes, mode=mode, max_bytes=max_bytes)
    if not picked:
        picked = [min(candidates, key=lambda n: int(sizes.get(n, 0) or 0))]
    out["picked"] = list(picked)

    # E52：进度条的分母。按**盘上实际体积**算，而不是声明体积——缺片/截断时
    # 声明体积会让百分比永远到不了 100，看起来像卡在 87% 不动。
    picked_total = 0
    for name in picked:
        try:
            picked_total += max(0, os.path.getsize(os.path.join(base, name)))
        except OSError:
            pass
    if progress is not None:
        try:
            progress(picked[0] if picked else "", 0, picked_total)
        except Exception:  # noqa: BLE001
            pass

    # E48：``all`` 的语义是"我要确定结论"，不能被读盘时间预算腰斩——否则全量核对
    # 跑一半就退化成 partial，闸依旧判 insufficient，用户白等还拿不到答案。
    effective_budget = None if mode == MODE_ALL else budget_s
    out["time_budget_s"] = effective_budget

    for name in picked:
        path = os.path.join(base, name)
        if not os.path.isfile(path):
            out["skipped"].append({"name": name, "why": "本地无此文件"})
            continue
        cb = None
        if progress is not None:
            base_bytes = out["bytes"]

            def cb(done: int, size: int, _name=name, _base=base_bytes) -> None:  # noqa: ARG001
                try:
                    progress(_name, _base + done, picked_total)
                except Exception:  # noqa: BLE001 —— 进度是旁路，报不出去也要把核对做完
                    pass

        try:
            got, read = hash_file(
                path,
                chunk_size=chunk_size,
                deadline=effective_budget,
                started=started,
                progress=cb,
            )
        except BudgetExceeded:
            out["truncated"] = True
            out["skipped"].append({"name": name, "why": "超时间预算"})
            break
        except OSError as exc:
            out["skipped"].append({"name": name, "why": "读取失败：{}".format(exc)})
            continue
        out["bytes"] += read
        out["checked"] += 1
        want = str(checksums.get(name) or "").strip().lower()
        if got.lower() == want:
            out["passed"].append(name)
        else:
            out["mismatched"].append({"name": name, "expected": want, "actual": got})

    if out["mismatched"]:
        return _done(STATUS_MISMATCH, "{} 个文件内容与账本登记不符".format(len(out["mismatched"])))
    uncovered = max(0, out["total"] - out["checked"])
    if out["passed"] and not out["skipped"] and not uncovered:
        return _done(STATUS_OK)
    if out["passed"]:
        detail = "{} 个通过，{} 个跳过".format(len(out["passed"]), len(out["skipped"]))
        if uncovered:
            detail += "，{} 个未抽样核对".format(uncovered)
        return _done(STATUS_PARTIAL, detail)
    return _done(STATUS_SKIPPED, "无可校验文件（全部跳过）")


def summarize(results: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    """按状态计数。"""
    out: Dict[str, int] = {}
    for res in results:
        status = str(res.get("status") or "")
        out[status] = out.get(status, 0) + 1
    return out


def has_mismatch(results: Iterable[Dict[str, Any]]) -> bool:
    return any(str(r.get("status")) == STATUS_MISMATCH for r in results)
