"""How much of the PC to use, also in the background, and staying awake while busy."""
from __future__ import annotations

import os
import sys
import threading

# Name -> share of the processor.
POWER_LEVELS = {"Low": 0.25, "Medium": 0.5, "High": 0.75, "Full": 1.0}


class Slots:
    """Limits how many pictures are examined at the same time, over all
    searches. The limit can change while searches are running."""

    def __init__(self, limit: int = 1):
        self.limit = limit
        self._used = 0
        self._change = threading.Condition()

    def set_limit(self, limit: int) -> None:
        with self._change:
            self.limit = max(1, limit)
            self._change.notify_all()

    def __enter__(self) -> None:
        with self._change:
            self._change.wait_for(lambda: self._used < self.limit)
            self._used += 1

    def __exit__(self, *_error) -> None:
        with self._change:
            self._used -= 1
            self._change.notify()


slots = Slots(os.cpu_count() or 1)


def threads_for(level: str) -> int:
    return max(1, round((os.cpu_count() or 4) * POWER_LEVELS[level]))


def searches_for(threads: int) -> int:
    """How many videos to search at once. Each one can use many threads."""
    return max(1, min(4, -(-threads // 3)))


def run_at_full_speed() -> None:
    """Windows slows down programs that are minimised. Ask it not to."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetProcessInformation.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD
        ]
        # 1: do not lower the speed. 4: do not make timers coarse (Windows 11).
        for mask in (1 | 4, 1):
            state = PowerThrottling(1, mask, 0)
            if kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)):
                break
    except (OSError, AttributeError):
        pass  # an older Windows, which does not slow programs down this way


def no_crash_dumps() -> None:
    """Windows may save the memory of a crashed program to disk, and send it to
    Microsoft. Ours holds the user's pictures. PrivCensored makes its own report."""
    if sys.platform != "win32":
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except (ImportError, OSError, ValueError):
            pass
        return
    import ctypes

    try:
        fail_critical_errors, no_fault_box = 0x0001, 0x0002
        ctypes.windll.kernel32.SetErrorMode(fail_critical_errors | no_fault_box)
        ctypes.windll.wer.WerSetFlags(1)  # no copy of the heap in reports
    except (OSError, AttributeError):
        pass


def stay_awake(on: bool) -> None:
    """Stop the PC from going to sleep in the middle of a search or export."""
    if sys.platform != "win32":
        return
    import ctypes

    try:
        continuous, system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ctypes.c_uint(continuous | (system_required if on else 0))
        )
    except (OSError, AttributeError):
        pass
