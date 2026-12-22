"""Teach audio_separator to build HyperACE checkpoints.

audio_separator picks its model class with an import taken *inside*
RoformerLoader._create_bs_roformer, at call time. That makes the class
replaceable without forking the package: temporarily point the name it imports
at the reference architecture in hyperace_roformer.py.

The swap is keyed off the checkpoint's own key table, so a stock BS-RoFormer
keeps using the stock class and nothing about it changes.
"""

import ast
import threading
from pathlib import Path
from typing import Any

_INSTALLED = False
_INSTALL_LOCK = threading.Lock()
_LAST_ERROR = ""

# RoformerLoader.load_model is a public entry point but offers no hook for
# choosing a class, so the choice for the load in flight rides here. Model
# loading is sequential in a single worker process; _LOAD_LOCK, held for the
# whole load, and the try/finally keep it correct even if that stops being true.
# arch.BSRoformer becomes a plain function; audio_separator never runs an
# isinstance check against it (checked against the installed package).
_ACTIVE_HYPERACE = False
_LOAD_LOCK = threading.RLock()

# Architectures this build has an implementation for, and the marker their
# checkpoints carry in their key table.
SUPPORTED_HEADS = {"hyperace", "segmental"}

# The name audio_separator's loader is redirected to, and the one this build
# actually implements. They differ on purpose: the loader's symbol is a
# dispatcher, this build's class is a real model.
_HYPERACE_CLASS = "BSRoformerHyperACE"


def architecture_path() -> Path:
    return Path(__file__).resolve().with_name("hyperace_roformer.py")


# The verdict, kept against the file's stamp, with the reason beside it so a
# repeat ask can still say why. Every checkpoint probe asks for this once, and
# the model list probes every checkpoint, so a re-parse per ask was the single
# most expensive part of building the list. Replacing or editing the
# architecture file changes the stamp and the parse runs again.
_AVAILABLE_CACHE: dict[tuple[str, int, int], tuple[bool, str]] = {}


def available() -> bool:
    """Is the HyperACE architecture in place and complete?

    Deliberately does not import it. This runs in the GUI process while the
    model list is being built, and importing would pull in torch there for no
    reason. Parsing the file for the class definition is enough, and it cannot
    be fooled by the name appearing in a comment or a docstring, which a plain
    text search can be.

    A file that is there but will not parse is not a missing one, and
    last_error() carries which of the two it was.
    """
    global _LAST_ERROR
    path = architecture_path()
    try:
        stat = path.stat()
    except OSError as exc:
        _LAST_ERROR = f"{path.name} is missing ({type(exc).__name__}: {exc})"
        return False
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    cached = _AVAILABLE_CACHE.get(key)
    if cached is not None:
        verdict, reason = cached
        _LAST_ERROR = reason
        return verdict
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except OSError as exc:
        verdict = False
        reason = f"{path.name} could not be read ({type(exc).__name__}: {exc})"
    except (SyntaxError, ValueError) as exc:
        # The file is right there. Reporting it as missing sends the reader off
        # looking for a file they are already staring at.
        verdict = False
        reason = (
            f"{path.name} is present but could not be parsed "
            f"({type(exc).__name__}: {exc})"
        )
    else:
        verdict = any(
            isinstance(node, ast.ClassDef) and node.name == _HYPERACE_CLASS
            for node in tree.body
        )
        reason = "" if verdict else f"{path.name} does not define {_HYPERACE_CLASS}"
    _AVAILABLE_CACHE[key] = (verdict, reason)
    _LAST_ERROR = reason
    return verdict


def last_error() -> str:
    """Why support is not active. Empty when it is.

    install() writes this when the swap fails, and available() writes it when
    the architecture file is missing, unreadable, or could not be parsed, so a
    file that is present but broken never reads as one that is absent.
    """
    return _LAST_ERROR


def is_hyperace_checkpoint(model_path: str | Path) -> bool:
    import engine

    return engine.probe_checkpoint(model_path)["architecture"] in SUPPORTED_HEADS


def install() -> bool:
    """Make the HyperACE class reachable from audio_separator. Idempotent.

    Returns True when support is active, False when the pieces are missing, so
    callers can say why instead of failing later with a wall of state_dict text.
    last_error() carries the reason for a False.
    """
    global _INSTALLED, _LAST_ERROR
    with _INSTALL_LOCK:
        if _INSTALLED:
            return True
        if not available():
            # available() has already said which of the three it was: missing,
            # unreadable, or present and unparseable.
            return False
        try:
            import audio_separator.separator.uvr_lib_v5.roformer.bs_roformer as arch
            from audio_separator.separator.roformer.roformer_loader import RoformerLoader

            from hyperace_roformer import BSRoformerHyperACE
        except ImportError as exc:
            # Only a missing dependency is "not available". Anything else raised
            # by that import is a real fault in the architecture file, and
            # reporting it as absence sends the caller off fixing the wrong thing.
            _LAST_ERROR = f"{type(exc).__name__}: {exc}"
            return False

        stock = arch.BSRoformer

        def build(*args: Any, **model_args: Any):
            target = BSRoformerHyperACE if _ACTIVE_HYPERACE else stock
            return target(*args, **model_args)

        original_load_model = RoformerLoader.load_model

        def load_model(self, model_path, config, device="cpu"):
            global _ACTIVE_HYPERACE
            with _LOAD_LOCK:
                previous = _ACTIVE_HYPERACE
                try:
                    _ACTIVE_HYPERACE = is_hyperace_checkpoint(model_path)
                except Exception as exc:
                    # Guessing "not HyperACE" here builds the stock class, which
                    # then fails on the head's weights and blames the checkpoint.
                    # Say what actually went wrong instead.
                    raise RuntimeError(
                        f"could not tell whether {model_path} is a HyperACE checkpoint: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                try:
                    return original_load_model(self, model_path, config, device)
                finally:
                    _ACTIVE_HYPERACE = previous

        arch.BSRoformer = build
        RoformerLoader.load_model = load_model
        _INSTALLED = True
        _LAST_ERROR = ""
        return True
