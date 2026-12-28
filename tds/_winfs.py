# -*- coding: utf-8 -*-
"""Windows 上「先把名字摘掉」的删除原语。

为什么要单独一个模块：门禁里反复出现「文件明明写成功了，删的时候 PermissionError」——
``os.remove`` 走的是 ``DeleteFileW``，只要**任何一个**进程还开着这个文件的句柄
（杀软扫描、索引服务、本进程某个还没被回收的文件对象），它就整笔失败，文件名一直挂在那儿。
调用方于是退化成「重试 + 改名隔离」，重试窗一过照样留残渣。

Windows 10 1709 起给了另一条路：以 ``DELETE`` 权限打开句柄（共享位给全），再用
``SetFileInformationByHandle(FileDispositionInfoEx)`` 带 ``FILE_DISPOSITION_POSIX_SEMANTICS``
标记删除——语义与 POSIX ``unlink`` 一致：**名字立刻从目录里消失**，最后那个持有者也关掉句柄时
空间回收。这样"删不掉"就不再取决于别人什么时候松手。

边界（如实写在返回值里，不自我加冕）：
    * 只在 ``os.name == "nt"`` 且能拿到 kernel32 时生效，其余平台一律返回 ``False``，由调用方回落到
      ``os.remove`` 路径；
    * 对方若以**不允许删共享**的方式打开（自己 ``open()`` 没带 ``FILE_SHARE_DELETE``），
      本函数同样拿不到句柄、返回 ``False``——那是真正的占用，只能退避重试；
    * 返回值只表示"这一次调用有没有把名字摘掉"，不表示磁盘空间已回收。
"""
from __future__ import annotations

import ctypes
import os
import sys

#: ``GENERIC``/``DELETE`` 标准权限位：删除文件所需的最小权限
_DELETE = 0x00010000
#: 共享读 | 共享写 | 共享删——三个位都给，才不会与别人已开的句柄互斥
_SHARE_ALL = 0x00000007
_OPEN_EXISTING = 3
#: ``FileDispositionInfoEx`` 的信息类编号
_FILE_DISPOSITION_INFO_EX = 21
#: ``FILE_DISPOSITION_DELETE``
_FLAG_DELETE = 0x00000001
#: ``FILE_DISPOSITION_POSIX_SEMANTICS``：名字立即消失，而不是等到句柄关完
_FLAG_POSIX_SEMANTICS = 0x00000002


class _DispositionInfoEx(ctypes.Structure):
    """``SetFileInformationByHandle`` 的入参结构：只带一个 Flags 位域。"""

    _fields_ = [("Flags", ctypes.c_uint32)]


#: 门禁侧约定的删失败指纹前缀（``tools/run_full_regress.py`` 的「环境可疑」判定认它）
DIAG_PREFIX = "[unlink-diag]"

#: 可选落盘的现场文件路径：由跑口注入（``tools/run_full_regress.py`` 指到 temp 下）。
#: 不设变量就只写 stderr——内核不硬编码任何上层工具的目录结构。
DIAG_ENV_VAR = "TDS_UNLINK_DIAG"


def _winerr_text(code):
    """把 Win32 错误码翻译成门禁能认的文字（顺带保留机器可读的码值）。

    为什么要翻译而不只打数字：门禁的指纹表里既有系统措辞（「拒绝访问」/「WinError 32」）
    也有本仓自有措辞，打原文才能让两族指纹至少命中一族。
    """
    if code == 5:
        return "WinError 5 拒绝访问"
    if code == 32:
        return "WinError 32 文件被占用"
    if code in (2, 3):
        return "WinError %d 已不存在" % code
    return "WinError %r" % (code,)


def _append_diag_file(line):
    """把现场行追加到 ``DIAG_ENV_VAR`` 指到的文件；未设置或写失败一律静默。

    为什么要落盘：pytest 会捕获用例内的 stderr，现场行到不了顶层输出文本，门禁的
    「环境可疑」判定扫不到（g36 实测：17 红全部只靠业务措辞族命中，底层现场行 0 次可见）。
    跑口在跑完后按字节偏移把本轮增量回显并追加进证据文件，现场才真正进得了判定视野。
    写不进去不改变任何返回值与判定。
    """
    path = os.environ.get(DIAG_ENV_VAR, "")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8", errors="replace") as fh:
            fh.write(line)
    except Exception:
        pass


def note_delete_fail(path, stage, code=None, detail=""):
    """删失败时留一行现场（诊断用，不改任何返回值与判定）。

    为什么必须打 stderr：门禁的「环境可疑」判定扫的是整轮 pytest 输出文本，不读本仓
    自己的日志文件。这类现场原先只写 ``temp/unlink_diag.log``，门禁看不见，于是受限通道
    拉起的假红连一句提示都打不出来（g33 就是这样漏掉的）。
    为什么还要可选落盘：pytest 捕获用例内 stderr，现场行在全量跑里到不了顶层文本；
    跑口按偏移回显增量后才补上这道缝（见 ``_append_diag_file``）。
    """
    line = "%s stage=%s %s code=%r detail=%s path=%s\n" % (
        DIAG_PREFIX, stage, _winerr_text(code), code, detail, path)
    try:
        sys.stderr.write(line)
        sys.stderr.flush()
    except Exception:
        pass
    _append_diag_file(line)


def _kernel32():
    """拿 kernel32，失败返回 None（非 Windows 或受限环境）。"""
    if os.name != "nt":
        return None
    try:
        return ctypes.WinDLL("kernel32", use_last_error=True)
    except (OSError, AttributeError):
        return None


def posix_unlink(path: str) -> bool:
    """只摘名字、不等别人松手的删除；返回本次是否成功摘掉。

    Args:
        path: 要删的文件路径（目录不适用）。

    Returns:
        ``True`` 表示这次调用已把名字从目录里摘掉（此后 ``os.path.exists`` 即为假）；
        ``False`` 表示这条路走不通（非 Windows / 无权限 / 对方不允许删共享 / 文件本就不在，
        文件本就不在请由调用方按"已删掉"处理）。
    """
    k32 = _kernel32()
    if k32 is None:
        return False
    try:
        create = k32.CreateFileW
        create.restype = ctypes.c_void_p
        create.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                           ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                           ctypes.c_void_p]
        handle = create(path, _DELETE, _SHARE_ALL, None, _OPEN_EXISTING, 0, None)
        invalid = ctypes.c_void_p(-1).value
        if not handle or handle == invalid:
            note_delete_fail(path, "CreateFileW", ctypes.get_last_error() or k32.GetLastError())
            return False
        try:
            setinfo = k32.SetFileInformationByHandle
            setinfo.restype = ctypes.c_int
            setinfo.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
            info = _DispositionInfoEx(_FLAG_DELETE | _FLAG_POSIX_SEMANTICS)
            ok = setinfo(handle, _FILE_DISPOSITION_INFO_EX, ctypes.byref(info),
                         ctypes.sizeof(info))
            if not ok:
                note_delete_fail(path, "SetFileInformationByHandle",
                                 ctypes.get_last_error() or k32.GetLastError())
                # 老系统不认 Ex 版：退回 FileDispositionInfo（延迟删除），名字可能还挂着
                plain = ctypes.c_ubyte(1)
                ok = setinfo(handle, 4, ctypes.byref(plain), ctypes.sizeof(plain))
            return bool(ok)
        finally:
            k32.CloseHandle(ctypes.c_void_p(handle))
    except (AttributeError, OSError, ValueError):
        return False


def file_absent(path: str) -> bool:
    """判定「这个名字是不是真的不在了」，不被占用误导。

    为什么要这个判据：``os.path.exists`` 内部是 ``os.stat``，而 Windows 上 ``os.stat`` 对被占用
    的文件可能直接抛 ``PermissionError``，``os.path.exists`` 把它吞成 ``False``——于是"删不掉"
    被误读成"已删掉"，加固逻辑当场失效，残渣照旧留在盘上。

    这里的口径与 ``posix_unlink`` 一致：以 ``DELETE`` 权限 + 共享全开去 ``OPEN_EXISTING``。
    只有内核明确说"找不到这个名字"（``ERROR_FILE_NOT_FOUND`` / ``ERROR_PATH_NOT_FOUND``）才算不在；
    拿不到句柄的其它失败（占用、拒绝访问）一律视为**还在**，宁可让调用方继续重试也不要谎报成功。

    Args:
        path: 要判定的文件路径（目录不适用）。

    Returns:
        ``True`` 仅当文件确实不存在；``False`` 表示存在或无法证明不存在。
    """
    k32 = _kernel32()
    if k32 is None:
        # 非 Windows：stat 不会因占用失败，直接用它
        return not os.path.exists(path)
    try:
        create = k32.CreateFileW
        create.restype = ctypes.c_void_p
        create.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                           ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                           ctypes.c_void_p]
        handle = create(path, _DELETE, _SHARE_ALL, None, _OPEN_EXISTING, 0, None)
        invalid = ctypes.c_void_p(-1).value
        if handle and handle != invalid:
            k32.CloseHandle(ctypes.c_void_p(handle))
            return False
        err = ctypes.get_last_error()
        # 2 = ERROR_FILE_NOT_FOUND，3 = ERROR_PATH_NOT_FOUND
        return err in (2, 3)
    except (AttributeError, OSError, ValueError):
        return not os.path.exists(path)


def unlink_quietly(path: str) -> bool:
    """先走 ``posix_unlink``，不行再退回 ``os.remove``；返回名字是否已不在。"""
    last_exc = None
    try:
        if posix_unlink(path) and file_absent(path):
            return True
    except OSError as exc:
        last_exc = exc
    try:
        os.remove(path)
    except FileNotFoundError:
        return True
    except OSError as exc:
        last_exc = exc
    if file_absent(path):
        return True
    # 两条路都没摘掉名字：把 ``os.remove`` 的原始 Win32 错误码一并交出去。
    # 否则上层只看到一句被折叠过的结论，门禁认不出这属于删/锁族（g33 的漏报即源于此）。
    note_delete_fail(
        path,
        "unlink_quietly",
        getattr(last_exc, "winerror", None),
        detail=repr(last_exc),
    )
    return False

