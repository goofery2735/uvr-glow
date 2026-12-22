"""Get the graphics card back while a separation runs, without freezing the desktop.

Why this exists: another program may be working the card too, and Windows shares
the card between every program at the same priority. Measured 2026-12-10 on the
lead model with a GPU miner running: one 21.8 s slice took 817 ms, 310 ms when
this process was put first in line. Nothing about the maths changes, only who
gets the card first, so the output is the same.

Being first in line has a cost: anything else drawing on the card (the desktop,
a video, a game) waited up to 2.5 s at a time. So the model also steps aside
for a moment after every transformer block, which lets everyone else through
about every 15 ms. Measured: 342 ms per slice, other programs' worst wait
136 ms, against 78 ms with this off.

Not here any more: an earlier version also asked for NVIDIA's cuDNN attention
engine (3-6% faster). Measured 2026-12-10 on the 60 s test excerpt, cuDNN
attention inside the compiled blocks sometimes returned a whole slice of NaN
(not-a-number) values once the timing changed, which is what broke the first
full job with this setting on: 0 bad slices with cuDNN alone, with the pauses
alone, with first place alone, or with cuDNN and no compile; whole bad slices
with cuDNN plus compile plus the pauses or first place. The engine the package
picks by itself never failed, so it stays.
"""

from __future__ import annotations

import ctypes
import logging
import os
import time

LOG = logging.getLogger(__name__)

# D3DKMT_SCHEDULINGPRIORITYCLASS values.
_NORMAL = 2
_REALTIME = 5
_PAUSE_SECONDS = 0.001

_claimed = False


def claim() -> bool:
    """Put this process first in line for the graphics card. True if Windows agreed."""
    global _claimed
    if os.name != "nt":
        return False
    try:
        gdi32 = ctypes.WinDLL("gdi32")
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        setter = gdi32.D3DKMTSetProcessSchedulingPriorityClass
        setter.argtypes = [ctypes.c_void_p, ctypes.c_int]
        status = setter(kernel32.GetCurrentProcess(), _REALTIME) & 0xFFFFFFFF
    except (OSError, AttributeError) as exc:
        LOG.warning("GPU first: not available on this system (%s)", exc)
        return False
    if status != 0:
        LOG.warning("GPU first: Windows refused (status 0x%08x), running at normal priority", status)
        return False
    _claimed = True
    return True


def release() -> None:
    """Back to a normal place in line."""
    global _claimed
    if not _claimed:
        return
    try:
        gdi32 = ctypes.WinDLL("gdi32")
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        setter = gdi32.D3DKMTSetProcessSchedulingPriorityClass
        setter.argtypes = [ctypes.c_void_p, ctypes.c_int]
        setter(kernel32.GetCurrentProcess(), _NORMAL)
    except (OSError, AttributeError):
        pass
    _claimed = False


def claimed() -> bool:
    return _claimed


def _pause(_module, _inputs, _output) -> None:
    # Checked here rather than at registration, so a model kept warm between
    # jobs pauses only in a job that actually holds first place.
    if not _claimed:
        return
    import torch

    torch.cuda.synchronize()
    time.sleep(_PAUSE_SECONDS)


def _outside_compile(fn):
    """Keep the pause out of torch.compile's view.

    The hook runs inside a compiled block's call. Left visible, the compiler
    would trace it and guard on `_claimed`, so flipping first place on or off
    between jobs in a warm worker would recompile every block.
    """
    try:
        import torch._dynamo

        return torch._dynamo.disable(fn)
    except Exception:
        return fn


_PAUSE_HOOK = None


def step_aside(model) -> int:
    """Pause briefly after every transformer block of a loaded model.

    Each pause only happens while the process holds first place, because
    without it the pauses are pure cost. Safe to call on any model: one with no
    transformer blocks gets no pauses. Returns how many blocks now pause.
    """
    if model is None:
        return 0
    try:
        import torch

        if not torch.cuda.is_available():
            return 0
    except ImportError:
        return 0
    global _PAUSE_HOOK
    if _PAUSE_HOOK is None:
        _PAUSE_HOOK = _outside_compile(_pause)
    count = 0
    for module in model.modules():
        if module.__class__.__name__ != "Transformer":
            continue
        if getattr(module, "_uvr_glow_steps_aside", False):
            count += 1
            continue
        module.register_forward_hook(_PAUSE_HOOK)
        module._uvr_glow_steps_aside = True
        count += 1
    return count
