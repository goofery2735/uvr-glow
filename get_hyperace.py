"""Fetch the HyperACE model code from its creator and fit it to audio_separator.

The HyperACE checkpoints need a network class that audio_separator does not ship.
Its creator, pcunwa, publishes that class on Hugging Face without a licence, so
uvr-glow does not hand out copies: SETUP runs this script, which downloads one
fixed version straight from the creator, checks it is the expected file, and
writes hyperace_roformer.py with the small changes below.

    python get_hyperace.py
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

URL = (
    "https://huggingface.co/pcunwa/BS-Roformer-HyperACE/resolve/"
    "5b1f8283125d5e4a3614d0e3635a636e09c84059/v2_inst/bs_roformer.py"
)
SHA256 = "48571e20d70ea8f245cffc6afbfa279f62042e7ba16fbaa3fe43dd2cbc25e1db"
TARGET = Path(__file__).resolve().with_name("hyperace_roformer.py")

# (upstream text, replacement, how often it occurs)
CHANGES = [
    # audio_separator ships its own Attend.
    ("from models.bs_roformer.attend import", "from audio_separator.separator.uvr_lib_v5.roformer.attend import", 1),
    # No shipped config enables sage attention. This import fails either way; leave a clear error behind.
    ("    from models.bs_roformer.attend_sage import Attend as AttendSage\nexcept:\n    pass\n",
     "    from audio_separator.separator.uvr_lib_v5.roformer.attend_sage import Attend as AttendSage\n"
     "except Exception:\n"
     "    def AttendSage(*args, **kwargs):\n"
     "        raise RuntimeError('sage_attention was requested but is not available in this build')\n", 1),
    ("import torchaudio\n", "", 1),
    # Do not swallow Ctrl+C during a long transform.
    ("        except:\n", "        except RuntimeError:\n", 2),
]

INTEROP = '''

# Added by uvr-glow: audio_separator always passes zero_dc. This model has no such
# step and was trained without one, so the value is accepted and ignored.
class BSRoformerHyperACE(BSRoformer):
    def __init__(self, *, zero_dc=True, **kwargs):
        super().__init__(**kwargs)
'''


def convert(raw: bytes) -> str:
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("the downloaded HyperACE file is not the expected version")
    text = raw.decode("utf-8").replace("\r\n", "\n")
    for old, new, count in CHANGES:
        if text.count(old) != count:
            raise ValueError(f"could not apply a change to the HyperACE file: {old[:40]!r}")
        text = text.replace(old, new)
    return text.rstrip("\n") + "\n" + INTEROP


def main() -> int:
    if TARGET.exists():
        print("HyperACE support is already here.")
        return 0
    try:
        with urllib.request.urlopen(URL, timeout=60) as reply:
            text = convert(reply.read())
        part = TARGET.with_suffix(".part")
        part.write_text(text, encoding="utf-8", newline="\n")
        os.replace(part, TARGET)
    except (OSError, ValueError) as exc:
        print(f"HyperACE support could not be fetched: {exc}", file=sys.stderr)
        return 1
    print("HyperACE support fetched from its creator (pcunwa on Hugging Face).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
