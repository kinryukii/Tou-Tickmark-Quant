"""Measure the Windows job containing this CLI and its descendants."""
import ctypes
import os
import time
from ctypes import wintypes as wt


class _Basic(ctypes.Structure):
    _fields_ = [(key, ctypes.c_longlong) for key in (
        "user_time", "kernel_time", "period_user_time", "period_kernel_time"
    )] + [(key, wt.DWORD) for key in (
        "page_faults", "total_processes", "active", "terminated"
    )]


class _Io(ctypes.Structure):
    _fields_ = [(key, ctypes.c_ulonglong) for key in (
        "reads", "writes", "other", "read_bytes", "written_bytes", "other_bytes"
    )]


class _Stats(ctypes.Structure):
    _fields_ = [("basic", _Basic), ("io", _Io)]


class _Limits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
        ("flags", wt.DWORD), ("min_working_set", ctypes.c_size_t),
        ("max_working_set", ctypes.c_size_t), ("active_limit", wt.DWORD),
        ("affinity", ctypes.c_size_t), ("priority", wt.DWORD),
        ("scheduling", wt.DWORD),
    ]


class _Extended(ctypes.Structure):
    _fields_ = [("basic", _Limits), ("io", _Io)] + [
        (key, ctypes.c_size_t) for key in (
            "process_limit", "job_limit", "process_peak", "job_peak"
        )
    ]


class _Memory(ctypes.Structure):
    _fields_ = [("size", wt.DWORD), ("load", wt.DWORD)] + [
        (key, ctypes.c_ulonglong) for key in (
            "total", "available", "page", "available_page", "virtual",
            "available_virtual", "extended"
        )
    ]


class _ProcessCounters(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD)] + [
        (field, ctypes.c_size_t) for field in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]


class JobMeter:
    """Start once, before loading models. Windows job peak measures committed bytes."""
    def __init__(self):
        self.start = time.perf_counter()
        self.handle = None
        self.error = None
        if os.name != "nt":
            self.error = "Windows job accounting unavailable"
            return
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wt.LPCWSTR]
        self.kernel.CreateJobObjectW.restype = wt.HANDLE
        self.kernel.GetCurrentProcess.restype = wt.HANDLE
        self.kernel.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
        self.kernel.CloseHandle.argtypes = [wt.HANDLE]
        self.kernel.QueryInformationJobObject.argtypes = [
            wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD, ctypes.c_void_p
        ]
        self.kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_Memory)]
        handle = self.kernel.CreateJobObjectW(None, None)
        if not handle or not self.kernel.AssignProcessToJobObject(handle, self.kernel.GetCurrentProcess()):
            self.error = str(ctypes.WinError(ctypes.get_last_error()))
            if handle:
                self.kernel.CloseHandle(handle)
            return
        self.handle = handle

    def snapshot(self):
        result = {"elapsed_s": round(time.perf_counter() - self.start, 5)}
        if os.name == "nt":
            counters = _ProcessCounters()
            counters.cb = ctypes.sizeof(counters)
            fn = self.kernel.K32GetProcessMemoryInfo
            fn.argtypes = [wt.HANDLE, ctypes.POINTER(_ProcessCounters), wt.DWORD]
            if fn(self.kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                result.update(process_working_set_bytes=counters.WorkingSetSize,
                              process_peak_working_set_bytes=counters.PeakWorkingSetSize)
        if not self.handle:
            result["measurement_error"] = self.error
            return result
        limits = _Extended()
        stats = _Stats()
        for code, target in [(9, limits), (8, stats)]:
            if not self.kernel.QueryInformationJobObject(
                self.handle, code, ctypes.byref(target), ctypes.sizeof(target), None
            ):
                raise ctypes.WinError(ctypes.get_last_error())
        memory = _Memory()
        memory.size = ctypes.sizeof(memory)
        if not self.kernel.GlobalMemoryStatusEx(ctypes.byref(memory)):
            raise ctypes.WinError(ctypes.get_last_error())
        result.update(job_peak_commit_bytes=limits.job_peak, processes=stats.basic.total_processes,
                      io_read_bytes=stats.io.read_bytes, io_write_bytes=stats.io.written_bytes,
                      system_available_physical_bytes=memory.available)
        return result
