"""Stop Windows from slowing this process down when its window is not in front.

Windows 11 puts background and minimized apps into "Efficiency mode": the
process drops to Idle priority and gets low-power CPU scheduling. For a
separation job that is a big slowdown. Call opt_out() once at start-up in every
process that does real work (the app and the worker).
"""

import logging
import os

LOG = logging.getLogger(__name__)


def opt_out() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetProcessInformation.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]
        handle = kernel32.GetCurrentProcess()

        # Back to Normal priority (a throttled process sits at Idle).
        kernel32.SetPriorityClass(handle, 0x00000020)

        class PowerThrottlingState(ctypes.Structure):
            _fields_ = [
                ("Version", wintypes.ULONG),
                ("ControlMask", wintypes.ULONG),
                ("StateMask", wintypes.ULONG),
            ]

        # Take control of execution-speed (0x1) and timer-resolution (0x4)
        # throttling, and set both to "off" by leaving StateMask at zero.
        state = PowerThrottlingState(1, 0x1 | 0x4, 0)
        ok = kernel32.SetProcessInformation(
            handle,
            4,  # ProcessPowerThrottling
            ctypes.byref(state),
            ctypes.sizeof(state),
        )
        if not ok:
            LOG.warning(
                "Could not opt out of power throttling (Windows error %d)",
                ctypes.get_last_error(),
            )
    except (OSError, AttributeError):
        pass
