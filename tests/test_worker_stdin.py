"""The warm worker's standard input must stay usable under pythonw.exe."""

import subprocess
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent
CHILD = """
import ctypes, os, sys
sys.path.insert(0, sys.argv[1])
import worker
null = os.open(os.devnull, os.O_RDONLY)
os.dup2(null, 0)
os.close(null)
worker._refresh_std_input()
k = ctypes.WinDLL("kernel32")
k.GetStdHandle.restype = ctypes.c_void_p
k.GetFileType.argtypes = [ctypes.c_void_p]
print(k.GetFileType(k.GetStdHandle(0xFFFFFFF6)))
"""


@pytest.mark.skipif(sys.platform != "win32", reason="Windows handles")
def test_std_input_is_valid_after_the_swap_under_pythonw():
    exe = Path(sys.executable).with_name("pythonw.exe")
    out = subprocess.run(
        [str(exe), "-c", CHILD, str(APP)],
        input=b"", capture_output=True, timeout=60, creationflags=0x08000000,
    )
    # 2 is a character device (the null device); 0 means the handle is dead.
    assert out.stdout.strip() == b"2", out.stderr.decode(errors="replace")
