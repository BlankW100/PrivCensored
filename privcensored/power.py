"""Keep working at full speed in the background, and stay awake while busy."""
from __future__ import annotations

import sys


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
