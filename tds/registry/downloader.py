"""权重与配套文件的下载器。

特性
----
* 国内镜像优先：端点解析见 ``remote.resolve_endpoint``（默认 hf-mirror.com）；
* **断点续传**：残留 ``<file>.part`` 存在时以 ``Range`` 续传，服务端不支持
  Range（返回 200）时自动从头重写，不产生半包文件；
* **体积校验 + 原子落盘**：先写 ``.part``，校验通过后 ``os.replace`` 改名，
  过程中任何异常都不会污染正式目标路径；
* **幂等**：目标文件已存在且体积相符、摘要一致时直接跳过，重复调用无副作用；
* **摘要校验**：条目提供 SHA-256 时于改名落盘前逐字节校验，不符即丢弃临时
  文件并报错，杜绝静默落盘的坏权重；体积相符而摘要不符的既有文件会被重下。
"""
from __future__ import annotations

import gc
import hashlib
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence

from .errors import DownloadError, IntegrityError
from .._winfs import file_absent, posix_unlink
from .remote import _USER_AGENT, _requests, file_url, resolve_endpoint

_CHUNK = 256 * 1024
_PART_SUFFIX = ".part"


def _quarantine(path: str) -> bool:
    """把删不掉的临时文件改名挪开，让原路径立刻消失。

    Windows 上占用中的文件往往删不掉但**改名可行**（占用方持有的是原文件对象，
    改名只动目录项）。原路径一旦清空，下游就不会再把这份半包当成续传起点；
    挪走的文件由本函数再尽力删一次，删不掉也只是个后续可见的 ``.stale-*`` 垃圾，
    不会再影响正确性。
    """
    stale = "{}.stale-{}".format(path, uuid.uuid4().hex[:8])
    try:
        os.replace(path, stale)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    for i in range(3):
        try:
            os.remove(stale)
            break
        except FileNotFoundError:
            break
        except OSError:
            if i < 2:
                time.sleep(0.12)
    return True


def _discard(path: str, attempts: int = 8, delay: float = 0.15) -> bool:
    """尽力删除临时文件，返回原路径是否已**真的**空出来。

    Windows 上刚写完的文件常被短暂占着（杀软扫描、并发线程的句柄尚未回收），
    这时 ``os.remove`` 抛 ``PermissionError`` 而不是成功。占用通常几十毫秒内释放，
    所以先重试；重试不成再退一步把文件改名隔离，保证原路径不再有半包——
    绝不能吞掉异常再对外宣称"已丢弃"。

    重试窗口按 0.15s 起步递增到 ~2.5s：满负荷门禁下占用可能持续到亚秒级，
    早先 5×0.12s 的窗口在整仓并发跑时不够，曾出现"摘要校验失败后 .part 仍在"。

    首轮失败先做一次 ``gc.collect()``：占住文件的很可能是**本进程**自己漏关的
    文件对象（PyPy/CPython 都靠引用计数，异常路径上的临时句柄要等回收）。
    比干等外部进程松手更接近真因，也更便宜。

    返回一律以 ``file_absent(path)`` 收口：改名隔离成功也算真删掉，
    但绝不在文件还在时对外宣称"已丢弃"。不用 ``os.path.exists`` 是因为
    Windows 上被占用时 ``os.stat`` 抛 ``PermissionError``，它吞成 ``False``，
    会把"删不掉"误报成"已删掉"。
    """
    for i in range(attempts):
        try:
            os.remove(path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if i == 0:
                gc.collect()
            # 先走「只摘名字」那条路：外部扫描进程持着句柄时 os.remove 整笔失败，
            # 但带 POSIX 语义的删除仍能让名字立刻消失，不必等对方松手。
            if posix_unlink(path) and file_absent(path):
                return True
            if _quarantine(path):
                return True
            if i == attempts - 1:
                return file_absent(path)
            time.sleep(delay + 0.05 * i)
    return file_absent(path)


_TIMEOUT_S = 60.0

ProgressFn = Callable[[str, int, int], None]


class _Stream:
    """统一的流式读取封装（requests 优先，urllib 兜底）。"""

    def __init__(self, url: str, offset: int = 0) -> None:
        self.url = url
        self.offset = offset
        self.total = 0      # 远端总字节数（0 = 未知）
        self.start = 0      # 实际起始偏移（服务端可能忽略 Range）
        self._resp = None
        self._mode = ""

    def __enter__(self) -> "_Stream":
        headers = {"User-Agent": _USER_AGENT}
        if self.offset > 0:
            headers["Range"] = "bytes={}-".format(self.offset)

        if _requests is not None:
            try:
                resp = _requests.get(
                    self.url, headers=headers, stream=True,
                    timeout=_TIMEOUT_S, allow_redirects=True,
                )
            except Exception as exc:
                raise DownloadError("连接失败：{} ({})".format(self.url, exc)) from exc
            if resp.status_code not in (200, 206):
                code = resp.status_code
                resp.close()
                if code == 416 and self.offset > 0:
                    raise DownloadError(
                        "服务端拒绝续传区间（HTTP 416）：{}。本地 .part 可能残留了"
                        "比远端更大的旧文件，请删除后重试".format(self.url)
                    )
                raise DownloadError("HTTP {}：{}".format(code, self.url))
            self._resp, self._mode = resp, "requests"
            if resp.status_code == 206 and self.offset > 0:
                cr = resp.headers.get("Content-Range", "")
                started = _parse_range_start(cr)
                if started >= 0 and started != self.offset:
                    # 服务端返回的区间起点与请求不符，按 offset 追加会把数据写错位
                    resp.close()
                    raise DownloadError(
                        "服务端返回区间起点 {} 与请求的 {} 不符（Content-Range: {}）：{}。"
                        "继续追加会写坏文件，已中止，请删除 .part 后重试".format(
                            started, self.offset, cr, self.url)
                    )
                self.start = self.offset
                self.total = _parse_total(cr) or int(resp.headers.get("Content-Length") or 0)
            else:
                self.start = 0
                self.total = int(resp.headers.get("Content-Length") or 0)
            return self

        req = urllib.request.Request(self.url, headers=headers)
        try:
            resp = urllib.request.urlopen(req, timeout=_TIMEOUT_S)
        except urllib.error.HTTPError as exc:
            raise DownloadError("HTTP {}：{}".format(exc.code, self.url)) from exc
        except Exception as exc:
            raise DownloadError("连接失败：{} ({})".format(self.url, exc)) from exc
        self._resp, self._mode = resp, "urllib"
        status = getattr(resp, "status", resp.getcode())
        length = int(resp.headers.get("Content-Length") or 0)
        if status == 206 and self.offset > 0:
            cr = resp.headers.get("Content-Range", "")
            started = _parse_range_start(cr)
            if started >= 0 and started != self.offset:
                resp.close()
                raise DownloadError(
                    "服务端返回区间起点 {} 与请求的 {} 不符（Content-Range: {}）：{}。"
                    "继续追加会写坏文件，已中止，请删除 .part 后重试".format(
                        started, self.offset, cr, self.url)
                )
            self.start = self.offset
            self.total = _parse_total(cr) or length
        else:
            self.start = 0
            self.total = length
        return self

    def chunks(self):
        if self._mode == "requests":
            yield from self._resp.iter_content(_CHUNK)
        else:
            while True:
                data = self._resp.read(_CHUNK)
                if not data:
                    break
                yield data

    def __exit__(self, *exc_info) -> None:
        try:
            if self._resp is not None:
                if self._mode == "requests":
                    self._resp.close()
                else:
                    self._resp.close()
        except Exception:
            pass


def _parse_total(content_range: str) -> int:
    """从 ``bytes 100-999/1000`` 解析总长。"""
    if "/" not in content_range:
        return 0
    tail = content_range.rsplit("/", 1)[-1].strip()
    try:
        return int(tail)
    except ValueError:
        return 0


def _parse_range_start(content_range: str) -> int:
    """从 ``bytes 100-999/1000`` 解析起始偏移；无法解析返回 -1。"""
    m = re.match(r"\s*bytes\s+(\d+)-", content_range or "")
    return int(m.group(1)) if m else -1


def verify_file(path: str, sha256: str) -> bool:
    """校验文件 SHA-256；摘要为空或文件不存在时返回 False。"""
    if not sha256 or not os.path.isfile(path):
        return False
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest().lower() == sha256.strip().lower()


def download_file(
    repo: str,
    filename: str,
    dest_dir: str,
    endpoint: Optional[str] = None,
    revision: str = "main",
    expected_size: int = 0,
    expected_sha256: str = "",
    progress: Optional[ProgressFn] = None,
    force: bool = False,
) -> str:
    """下载单个文件到 ``dest_dir/<filename>``，返回最终绝对路径。

    Parameters
    ----------
    expected_size:
        远端已知体积（字节）；>0 时用于跳过判定与落盘后校验。
    expected_sha256:
        远端已知摘要；非空时参与跳过判定，并在改名落盘前做完整性校验。
    force:
        True 时忽略已存在的同名文件，重新下载。
    """
    dest_dir = os.path.abspath(dest_dir)
    target = os.path.join(dest_dir, filename.replace("/", os.sep))
    os.makedirs(os.path.dirname(target) or dest_dir, exist_ok=True)

    restart = False
    if not force and os.path.isfile(target):
        existing = os.path.getsize(target)
        size_ok = not expected_size or existing == expected_size
        if size_ok and (not expected_sha256 or verify_file(target, expected_sha256)):
            if progress:
                progress(filename, existing, existing)
            return target
        # 目标文件与远端声明不符（体积不对，或体积对但摘要坏）：残留 .part 无法
        # 判断来自哪一次下载，若继续按它的长度续传，会把旧版本残片和新数据拼成
        # 一个"体积恰好正确、内容错误"的文件。故一律丢弃重下。
        restart = True

    url = file_url(repo, filename, revision=revision, endpoint=endpoint)
    part = target + _PART_SUFFIX
    if (restart or force) and os.path.isfile(part):
        # 删不掉说明有别的进程正占着这个临时文件。此时若继续按它的长度续传，
        # 旧残片会和新数据拼成"体积对、内容错"的文件，所以宁可停下报错。
        if not _discard(part):
            raise DownloadError(
                "{} 的临时文件被占用，无法丢弃后重下；请关闭占用它的程序后重试".format(filename)
            )
    offset = os.path.getsize(part) if os.path.isfile(part) else 0

    with _Stream(url, offset=offset) as stream:
        if stream.start != offset:
            offset = 0  # 服务端未接受 Range，重写
        mode = "ab" if offset > 0 else "wb"
        written = offset
        with open(part, mode) as fh:
            for chunk in stream.chunks():
                if not chunk:
                    continue
                fh.write(chunk)
                written += len(chunk)
                if progress:
                    progress(filename, written, stream.total or expected_size or written)

    done = os.path.getsize(part)
    if expected_size and done != expected_size:
        raise IntegrityError(
            "{} 体积不符：期望 {} 字节，实际 {} 字节（保留 {} 以便续传）".format(
                filename, expected_size, done, part
            )
        )
    if expected_sha256 and not verify_file(part, expected_sha256):
        # 丢弃失败时不能谎称"已丢弃"：残留的 .part 会被下次调用当成可续传的
        # 半包，长度对得上就拼进新数据，最后落成一个摘要不符的文件。
        discarded = _discard(part)
        raise IntegrityError(
            "{} 摘要校验失败（期望 {}…，{}）".format(
                filename,
                expected_sha256[:12],
                "已丢弃临时文件，请重试" if discarded else "临时文件被占用未能删除，请关闭占用它的程序后重试",
            )
        )
    os.replace(part, target)
    return target


def download_spec(
    spec: Any,
    dest_dir: str,
    endpoint: Optional[str] = None,
    revision: str = "main",
    progress: Optional[ProgressFn] = None,
    force: bool = False,
) -> Dict[str, str]:
    """按条目下载全部声明文件 → ``{filename: 本地路径}``。

    用 ``spec.sizes`` 校验体积、``spec.checksums`` 校验摘要；两者缺失时仅做
    落盘（此时不保证内容正确性，调用方可先经 ``probe_entry`` 补齐）。
    """
    if not getattr(spec, "repo", None) or not getattr(spec, "files", None):
        raise DownloadError("传入对象缺少 repo/files，无法下载")
    sizes = getattr(spec, "sizes", None) or {}
    sums = getattr(spec, "checksums", None) or {}
    out: Dict[str, str] = {}
    for name in spec.files:
        out[name] = download_file(
            repo=spec.repo,
            filename=name,
            dest_dir=dest_dir,
            endpoint=endpoint,
            revision=revision,
            expected_size=int(sizes.get(name, 0) or 0),
            expected_sha256=str(sums.get(name, "") or ""),
            progress=progress,
            force=force,
        )
    return out


def endpoint_info(endpoint: Optional[str] = None) -> Dict[str, Any]:
    return {"endpoint": resolve_endpoint(endpoint)}


FailureFn = Callable[[str, str, str], None]
SuccessFn = Callable[[str], None]


def download_spec_failover(
    spec: Any,
    dest_dir: str,
    endpoints: Optional[Sequence[str]] = None,
    revision: str = "main",
    progress: Optional[ProgressFn] = None,
    force: bool = False,
    fetcher: Optional[Callable[..., Dict[str, str]]] = None,
    on_failure: Optional[FailureFn] = None,
    on_success: Optional[SuccessFn] = None,
) -> Dict[str, Any]:
    """按候选端点链依次尝试下载同一条目，第一个成功的源即停（E51）。

    为什么要到"整个条目"这一层来换源，而不是逐个文件换：一个镜像对某个仓库的坏
    通常是**仓库级**的（同步残缺、缓存污染、被劫持改写），逐文件换源的结果是把同一
    条目的不同分片从不同源拼起来，反而更难定位。所以：一个源要么把整条下对，要么
    换下一个源重来。

    Parameters
    ----------
    endpoints:
        候选链（前面的先试）。缺省时只试 :func:`resolve_endpoint` 解析出的单源，
        与 E50 之前的行为一致。
    fetcher:
        实际下载函数，默认 :func:`download_spec`；注入点用于离线单测。
    on_failure / on_success:
        成功/失败回调，签名 ``(endpoint, kind, why)`` / ``(endpoint,)``。
        本模块**不碰**任何持久化——熔断账本由调用方（CLI）记，保持下载器无状态。

    Returns
    -------
    ``{"ok", "endpoint", "paths", "attempts", "error"}``：``attempts`` 逐条记录
    "这个源因为什么被跳过"，用户能看见换源的完整理由，而不是只看到一个最终失败。
    """
    chain = [str(e).strip().rstrip("/") for e in (endpoints or []) if str(e or "").strip()]
    if not chain:
        chain = [resolve_endpoint()]
    fetch = fetcher or download_spec

    attempts: List[Dict[str, str]] = []
    for endpoint in chain:
        try:
            paths = fetch(
                spec,
                dest_dir,
                endpoint=endpoint,
                revision=revision,
                progress=progress,
                force=force,
            )
        except (DownloadError, OSError) as exc:
            kind = _kind_of(exc)
            why = "{}: {}".format(type(exc).__name__, exc)
            attempts.append({"endpoint": endpoint, "kind": kind, "error": why})
            if on_failure is not None:
                try:
                    on_failure(endpoint, kind, why)
                except Exception:  # noqa: BLE001 —— 记账失败绝不能中断换源
                    pass
            continue
        if on_success is not None:
            try:
                on_success(endpoint)
            except Exception:  # noqa: BLE001
                pass
        return {
            "ok": True,
            "endpoint": endpoint,
            "paths": dict(paths or {}),
            "attempts": attempts,
            "error": "",
        }
    last = attempts[-1]["error"] if attempts else "没有可用端点"
    return {
        "ok": False,
        "endpoint": "",
        "paths": {},
        "attempts": attempts,
        "error": last,
    }


def _kind_of(exc: BaseException) -> str:
    """把下载异常归成端点责任的三类（与 breaker 同口径，但本模块不依赖它）。"""
    if isinstance(exc, IntegrityError):
        return "content"
    text = str(exc)
    if "HTTP 404" in text or "HTTP 403" in text or "HTTP 410" in text:
        return "missing"
    if isinstance(exc, DownloadError):
        return "transport"
    return ""  # 本地错误（磁盘/权限）不记端点账

