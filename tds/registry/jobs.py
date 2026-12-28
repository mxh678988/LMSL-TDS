"""面板核对任务：把一次"核内容"变成可轮询的后台作业（E52）。

为什么非做不可
--------------
E49 的 ``verify_paths`` / E52 的 ``verify_spec`` 已经能吐出块级进度了，但面板走的是
一次性 HTTP：请求发出后浏览器只能干等，一个 20 GB 条目要读几分钟，界面全程只有
"核内容中…"——**有进度没人收**，看起来和卡死没有区别。

本模块只做一件很窄的事：接住校验函数吐出的字节进度，存成一份能被 HTTP 反复读的快照。
它不读盘、不校验、不改账本，也不判断文件好坏。

四条硬口径
----------
1. **单飞**：同一条目已有核对在跑时，再来一次只返回同一个作业，不重复读盘。
   连点两下按钮不该让磁盘读两遍。
2. **进度是旁路**：回调里任何异常都吞掉；进度丢了可以让作业照常跑完出结论。
3. **失败也要有结论**：校验抛异常时作业状态转 ``failed`` 并带上原因，
   绝不留一个永远 ``running`` 的作业让前端无限轮询。
4. **只记内存，不落盘**：作业是本次进程的临时物，重启即失效；带 TTL 清理，
   不能让长跑的面板攒出一个永不释放的字典。
"""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

__all__ = [
    "STATE_RUNNING",
    "STATE_DONE",
    "STATE_FAILED",
    "TTL_S",
    "MAX_JOBS",
    "start",
    "snapshot",
    "cancel",
    "clear",
    "active",
]

STATE_RUNNING = "running"
STATE_DONE = "done"
STATE_FAILED = "failed"

#: 作业结束后还能被读多久（秒）——足够前端拿到终态，又不至于把内存占住
TTL_S = 600.0
#: 同时在内存里的作业上限（超过就丢最老的终态作业）
MAX_JOBS = 32

_lock = threading.Lock()
_jobs: Dict[str, Dict[str, Any]] = {}
#: key → job_id，用于单飞（同一 key 同时只跑一个）
_by_key: Dict[str, str] = {}


def _now() -> float:
    return time.time()


def _pct(done: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round(min(100.0, max(0.0, done * 100.0 / total)), 1)


def _gc(now: Optional[float] = None) -> None:
    """丢掉过了 TTL 的终态作业；在跑的一律留着。"""
    clock = _now() if now is None else float(now)
    dead: List[str] = []
    for job_id, job in _jobs.items():
        if job["state"] == STATE_RUNNING:
            continue
        finished = job.get("finished_at") or job.get("started_at") or clock
        if clock - float(finished) >= TTL_S:
            dead.append(job_id)
    for job_id in dead:
        job = _jobs.pop(job_id, None) or {}
        if _by_key.get(job.get("key") or "") == job_id:
            _by_key.pop(job.get("key") or "", None)
    # 硬上限：仍超量时按开始时间丢最老的终态作业
    if len(_jobs) > MAX_JOBS:
        finished = sorted(
            (j for j in _jobs.items() if j[1]["state"] != STATE_RUNNING),
            key=lambda kv: float(kv[1].get("started_at") or 0.0),
        )
        for job_id, job in finished[: max(0, len(_jobs) - MAX_JOBS)]:
            _jobs.pop(job_id, None)
            if _by_key.get(job.get("key") or "") == job_id:
                _by_key.pop(job.get("key") or "", None)


def _payload(job: Dict[str, Any], reused: bool = False) -> Dict[str, Any]:
    """给前端的只读快照；字段名与 ``panel.verify_entry`` 的结论对齐。"""
    out = {
        "job_id": job["job_id"],
        "key": job.get("key") or "",
        "state": job["state"],
        "reused": bool(reused),
        "mode": job.get("mode") or "sample",
        "files_done": int(job.get("files_done") or 0),
        "files_total": int(job.get("files_total") or 0),
        "bytes_done": int(job.get("bytes_done") or 0),
        "bytes_total": int(job.get("bytes_total") or 0),
        "current": job.get("current") or "",
        "percent": _pct(int(job.get("bytes_done") or 0), int(job.get("bytes_total") or 0)),
        "elapsed_s": round(
            (_now() if job["state"] == STATE_RUNNING else float(job.get("finished_at") or _now()))
            - float(job.get("started_at") or _now()),
            3,
        ),
        "error": job.get("error") or "",
    }
    if job["state"] != STATE_RUNNING:
        out["result"] = job.get("result") or {}
    return out


def start(
    key: str,
    runner: Optional[Callable[[Callable[..., None]], Dict[str, Any]]] = None,
    mode: str = "sample",
    reuse: bool = True,
) -> Dict[str, Any]:
    """起一个核对作业并立刻返回快照；``runner`` 收进度回调、返回核对结论。

    ``runner`` 由调用方注入（面板传 ``panel.verify_entry`` 的偏函数，测试传假函数），
    本模块因此不依赖任何读盘细节。
    """
    name = str(key or "").strip()
    if not name:
        return {"job_id": "", "key": "", "state": STATE_FAILED, "error": "缺少条目名"}
    clock = _now()
    with _lock:
        _gc(clock)
        existing = _by_key.get(name)
        if reuse and existing:
            job = _jobs.get(existing)
            if job and job["state"] == STATE_RUNNING:
                return _payload(job, reused=True)
        job_id = uuid.uuid4().hex[:16]
        job: Dict[str, Any] = {
            "job_id": job_id,
            "key": name,
            "mode": str(mode or "sample"),
            "state": STATE_RUNNING,
            "started_at": clock,
            "finished_at": None,
            "files_done": 0,
            "files_total": 0,
            "bytes_done": 0,
            "bytes_total": 0,
            "current": "",
            "error": "",
            "result": {},
        }
        _jobs[job_id] = job
        _by_key[name] = job_id

    seen_files: List[str] = []

    def progress(file_name: str = "", done: int = 0, total: int = 0) -> None:
        # 不取锁读快照：这里只需要原子地把几个数字写下去，拿锁反而可能被轮询拖住
        try:
            job["bytes_done"] = max(int(job.get("bytes_done") or 0), int(done or 0))
            job["bytes_total"] = max(int(job.get("bytes_total") or 0), int(total or 0))
            if file_name and str(file_name) not in seen_files:
                seen_files.append(str(file_name))
                job["current"] = str(file_name)
                job["files_done"] = len(seen_files)
                job["files_total"] = max(int(job.get("files_total") or 0), len(seen_files))
        except Exception:  # noqa: BLE001 —— 进度是旁路，绝不能把核对搞挂
            pass

    def worker() -> None:
        result: Dict[str, Any] = {}
        error = ""
        try:
            if runner is None:
                raise RuntimeError("未提供核对执行器")
            result = runner(progress) or {}
        except Exception as exc:  # noqa: BLE001 —— 失败要有结论，不能让前端无限轮询
            error = "核对执行失败：{}".format(exc)
        finally:
            with _lock:
                job["finished_at"] = _now()
                if error:
                    job["state"] = STATE_FAILED
                    job["error"] = error
                else:
                    job["state"] = STATE_DONE
                    job["result"] = result
                    # 结案时收口进度：全量模式补齐到分母；抽样模式反过来把分母
                    # 收到实际读盘量——否则一个只读了 32 MB 的抽样会显示 100%，
                    # 等于对外宣称"整条都核过了"，那是假证据。
                    if job.get("mode") == "all":
                        if int(job.get("bytes_total") or 0) > 0:
                            job["bytes_done"] = int(job["bytes_total"])
                    else:
                        job["bytes_total"] = int(job.get("bytes_done") or 0)
                    job["files_done"] = int(job.get("files_total") or job.get("files_done") or 0)
                if _by_key.get(name) == job_id:
                    _by_key.pop(name, None)

    # 快照在起线程**之前**取：小条目可能瞬间跑完，等线程起来再取会返回 done，
    # 前端拿到一个"已经结束"的 job_id 反而会去追一个不存在的 running 阶段。
    snap = _payload(job)
    thread = threading.Thread(target=worker, name="tds-verify-{}".format(name[:24]), daemon=True)
    thread.start()
    return snap


def snapshot(job_id: str) -> Optional[Dict[str, Any]]:
    """按 job_id 取快照；作业不存在（或已被 TTL 清掉）返回 ``None``。"""
    target = str(job_id or "").strip()
    if not target:
        return None
    with _lock:
        _gc()
        job = _jobs.get(target)
        return _payload(dict(job)) if job else None


def active(key: Optional[str] = None) -> List[Dict[str, Any]]:
    """在跑的作业列表（诊断/测试用）。"""
    with _lock:
        rows = [
            _payload(job)
            for job in _jobs.values()
            if job["state"] == STATE_RUNNING and (not key or job.get("key") == key)
        ]
    return rows


def cancel(job_id: str) -> bool:
    """把作业标成失败并摘掉（核对函数本身无法中断，只能不再对外声称在跑）。"""
    target = str(job_id or "").strip()
    with _lock:
        job = _jobs.pop(target, None)
        if not job:
            return False
        if _by_key.get(job.get("key") or "") == target:
            _by_key.pop(job.get("key") or "", None)
        return True


def clear() -> None:
    """清空全部作业（测试用）。"""
    with _lock:
        _jobs.clear()
        _by_key.clear()
