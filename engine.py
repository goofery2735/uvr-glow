import base64
import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, TypeVar, Union, cast

import yaml

if TYPE_CHECKING:
    import numpy as np

T = TypeVar("T")

# Warnings about a file that is there but unreadable go here rather than to a
# callback: the helpers that raise them run in both processes, and none of them
# is handed a log. worker.py installs a root handler, so these land in the
# window when a run is going, and on stderr otherwise.
LOG = logging.getLogger(__name__)

# The shapes below cross module and process boundaries, so they are declared
# once here rather than described by a dictionary literal at each end. Nothing
# enforces them at runtime: this app runs on Python 3.10, where NotRequired is
# not available, so every key is listed as required and the callers that
# legitimately pass a subset say so in their own annotation. The point is that a
# renamed key shows up as a wrong argument at the call site instead of a silently
# empty field in the interface.


class Settings(TypedDict):
    """The user's settings. DEFAULT_SETTINGS is the authority for the key set."""

    model: str
    stem: str | None
    override_segment: bool
    segment_size: int
    overlap: int
    batch_size: int
    pitch_shift: int
    gpu: bool
    autocast: bool
    output_format: str
    normalization: float
    amplification: float
    output_dir: str
    blend: bool
    delimit: bool
    deep_clean: bool
    vocal_sweep: bool
    glue: bool
    glue_mode: str
    hole_fill: bool
    hole_fill_lowrank: bool
    repetition_fill: bool
    stem_restore: bool
    complement_member: bool
    cascade_fold: bool
    loudness_align: bool
    member_tta: str
    combine_resolution: str
    ensemble_members: int
    ensemble_order: list[str]
    deux_seats: str
    use_torch_compile: bool
    gpu_first: bool
    cleanup_preset: str
    combine_mode: str
    settings_version: int


class ModelInfo(TypedDict):
    """One row of list_models(), the full shape.

    The test doubles in tests/ stand in for this and carry a subset: yaml,
    stems_pretty, size_mb, architecture and unsupported_reason are absent there.
    """

    file: str
    friendly: str
    target: str | None
    stems: list[str]
    loadable: bool
    yaml: str
    stems_pretty: list[str]
    size_mb: float
    architecture: str
    unsupported_reason: str | None
    blendable: bool


class DownloadEntry(TypedDict):
    """One checkpoint/yaml pair out of models/download_checks.json."""

    friendly: str
    ckpt: str
    yaml: str


class CheckpointVerdict(TypedDict):
    architecture: Literal["unknown", "standard", "hyperace", "segmental", "fno"]
    loadable: bool
    reason: str | None


class CleanupPreset(TypedDict):
    label: str
    alpha: float
    power: float
    floor: float
    keep_low_hz: float
    max_loss_db: float | None
    add_back: float


class ModeInfo(TypedDict):
    """One row of a settings table.

    COMBINE_MODES, GLUE_MODES, TTA_MODES, COMBINE_RESOLUTIONS and DEUX_SEATS all
    carry the same three fields: the stored key, the label the interface shows
    and the phrase the log uses.
    """

    key: str
    label: str
    phrase: str


# The old name for ModeInfo, kept so an existing annotation still means the same
# shape rather than a second one that can drift.
CombineMode = ModeInfo


class TrackInfo(TypedDict):
    path: str
    name: str
    title: str
    artist: str
    album: str
    duration: float
    art: str | None


class SeparationRequest(TypedDict):
    """What the interface sends over the bridge: the UI-to-app hop.

    app.py fills in output_dir and settings, which is why SeparationJob carries
    five keys and this one carries the three the window can actually know.
    """

    input: str
    model: str | None
    stem: str | None


class SeparationJob(SeparationRequest):
    """What a run needs: the engine hop, once the bridge has filled it in.

    The interface sends only model, stem and input (see SeparationRequest), and
    app.py fills in output_dir and settings before run_separation sees it.
    """

    output_dir: str
    settings: Settings


class SeparationResult(TypedDict):
    files: list[str]
    output_dir: str
    elapsed: float
    device: str


# The log levels the bridge emits. ui/app.js maps these to its own style names.
EventLevel = Literal["info", "warn", "error"]


class _LogFn(Protocol):
    def __call__(self, message: str, level: EventLevel = "info") -> None: ...


# The messages worker.py writes to stdout and app.py pushes into the window.
# Declared here because both processes import this module, and ui/app.js
# dispatches on the same `type` values.


class LogEvent(TypedDict):
    type: Literal["log"]
    text: str
    level: EventLevel


def log_event(text: str, level: EventLevel = "info") -> LogEvent:
    """The one constructor for a log message on the bridge."""
    return {"type": "log", "text": str(text), "level": level}


class ProgressEvent(TypedDict):
    type: Literal["progress"]
    done: int
    total: int


class ActivityEvent(TypedDict):
    type: Literal["activity"]
    text: str


class TrackEvent(TypedDict):
    type: Literal["track"]
    track: TrackInfo


class DoneEvent(SeparationResult):
    type: Literal["done"]


class StoppedEvent(TypedDict):
    type: Literal["stopped"]


class ErrorEvent(TypedDict):
    type: Literal["error"]
    message: str


BridgeEvent = Union[
    LogEvent,
    ProgressEvent,
    ActivityEvent,
    TrackEvent,
    DoneEvent,
    StoppedEvent,
    ErrorEvent,
]

# The `type` tags of BridgeEvent, for checking a payload before trusting it.
BRIDGE_EVENT_TYPES = frozenset(
    {"log", "progress", "activity", "track", "done", "stopped", "error"}
)


class _ProgressFn(Protocol):
    def __call__(self, done: int, total: int) -> None: ...


class _ActivityFn(Protocol):
    def __call__(self, text: str) -> None: ...


def _noop_log(message: str, level: EventLevel = "info") -> None:
    return None


def _noop_progress(done: int, total: int) -> None:
    return None


def _noop_activity(text: str) -> None:
    return None

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
SETTINGS_PATH = APP_DIR / "settings.json"
DOWNLOAD_CHECKS = MODELS_DIR / "download_checks.json"
# Friendly names and checkpoint/config pairs for the recommended models. Only
# names live here, never weights: the files come from their creators.
KNOWN_MODELS = APP_DIR / "known_models.json"

# The schema version of settings.json, stamped into every saved file so a
# future build can tell which layout it is reading. Nothing migrates on it yet.
SETTINGS_VERSION = 5
STEM_MODEL = "htdemucs.yaml"

# The shipped defaults are the fullness-first setup: deep clean and glue on, a
# wider overlap, autocast, and torch.compile. Each of those trades time or memory
# for a fuller result, which is why they live here as values rather than as
# hidden branches.
DEFAULT_SETTINGS = {
    "model": "inst_gaboxFlowersV10.ckpt",
    "stem": "Other",
    "override_segment": False,
    "segment_size": 4000,
    "overlap": 10,
    "batch_size": 1,
    "pitch_shift": 0,
    "gpu": True,
    "autocast": True,
    "output_format": "FLAC",
    "normalization": 1.0,
    "amplification": 0.0,
    "output_dir": str(Path.home() / "Downloads"),
    # The plain average of the two best instrumental models, see _blend_run. Off
    # by default because it needs both files in the models folder.
    "blend": False,
    # Undo the mastering limiter before separating, see _delimit_input. Another
    # model file, so off until it is asked for.
    "delimit": False,
    "deep_clean": True,
    "vocal_sweep": False,
    "glue": True,
    "glue_mode": "center",
    "hole_fill": True,
    # Off, and settings-only rather than on the sheet: it is the third estimator
    # the fill can use (a truncated SVD of the band around a notch), it costs
    # real arithmetic, and the harness has not shown it beating the two cheaper
    # terms on anything yet. The key exists so it can be measured properly.
    "hole_fill_lowrank": False,
    # DSP only, and it can only rise toward what the song's other takes and the mix
    # hold, so it costs seconds and can stay on.
    "repetition_fill": True,
    # Off by default: it adds a Demucs pass and fetches that model on first use.
    "stem_restore": False,
    "complement_member": True,
    "cascade_fold": False,
    "loudness_align": True,
    "member_tta": "off",
    "combine_resolution": "single",
    "ensemble_members": 3,
    # The blend's members picked by hand, lead first. Empty means automatic:
    # the main model leads and PREFERRED_INSTRUMENTAL_MODELS fills the rest.
    "ensemble_order": [],
    "deux_seats": "vocals",
    # On, because a session usually runs more than one track and the compile is
    # paid once per model/device/precision. A single one-track run still pays it
    # for nothing. The package decides whether the combination is one it has
    # verified and says so when it is not.
    "use_torch_compile": True,
    # Off by default: it only pays when another program (a miner, say) is
    # fighting for the card, and costs a sync plus 1 ms per block otherwise.
    # Measured 2026-12-10 with a miner running, full deep-clean job on a 60 s
    # excerpt: 152.2 s off, 101.3 s on, outputs identical. See gpushare.py.
    "gpu_first": False,
    "cleanup_preset": "full",
    "combine_mode": "full",
    "settings_version": SETTINGS_VERSION,
}

# How much of the progress bar a glued single pass gives to the fold-back and
# the write once the model has returned. That work is a second or two against a
# model pass of minutes, so it gets the same sliver of the bar. Deep clean cuts
# its own bar by pass instead, and its finishing step sits alongside model passes
# of a comparable size, so it needs none of this.
FINISHING_SHARE = 0.05

# The taste dial. Deep clean always blends the instrumental trio with the lead
# model's own weight (see LEAD_WEIGHTS) and keeps the lead's phase, so a preset
# only sets how hard the vocal sweep is allowed to bite:
#
#   full      gentle subtraction, lows untouched, loss capped, some of the
#             removal put back. The default for good reason: it is the one that
#             never sounds thin.
#   balanced  medium subtraction.
#   clean     the strongest subtraction. Keeps the least bleed and the least
#             body; there for people who want it.
CLEANUP_PRESETS = {
    "full": {
        "label": "Full",
        "alpha": 0.6,
        "power": 2.5,
        "floor": 0.25,
        "keep_low_hz": 180.0,
        "max_loss_db": 1.5,
        "add_back": 0.4,
    },
    "balanced": {
        "label": "Balanced",
        "alpha": 0.8,
        "power": 2.0,
        "floor": 0.2,
        "keep_low_hz": 140.0,
        "max_loss_db": 3.0,
        "add_back": 0.2,
    },
    "clean": {
        "label": "Clean",
        "alpha": 1.0,
        "power": 2.0,
        "floor": 0.1,
        "keep_low_hz": 80.0,
        "max_loss_db": None,
        "add_back": 0.0,
    },
}
DEFAULT_CLEANUP_PRESET = "full"


def cleanup_preset(name: object) -> CleanupPreset:
    """Look up a preset by name, falling back to the default rather than raising.

    The name comes from a settings file a user can edit, so an unknown value
    must not sink a run that is otherwise fine.
    """
    key = str(name or DEFAULT_CLEANUP_PRESET).strip().lower()
    return CLEANUP_PRESETS.get(key, CLEANUP_PRESETS[DEFAULT_CLEANUP_PRESET])


# How the instrumental blend's magnitudes are combined. "full" is the
# lead-weighted soft-max deep clean has always used: it never rounds a transient
# down toward the quietest member, and it keeps the most detail. "blend" is the
# lead-weighted mean instead, which is smoother and, because a mean cannot
# outrun its quietest member, stops each model's noise floor from being carried
# through at full strength. That is the sparse-material case, where one exposed
# instrument has nothing to hide a noisy floor behind.
COMBINE_MODES: dict[str, ModeInfo] = {
    "full": {
        "key": "full",
        "label": "Full",
        "phrase": "lead-weighted soft-max",
    },
    "blend": {
        "key": "blend",
        "label": "Blend",
        "phrase": "lead-weighted mean",
    },
}
DEFAULT_COMBINE_MODE = "full"


def combine_mode(name: object) -> ModeInfo:
    """Look up a blend mode by name, falling back to the default rather than raising.

    Same reasoning as cleanup_preset: the name comes out of a settings file a
    user can edit, so an unknown value must not sink an otherwise fine run.
    """
    key = str(name or DEFAULT_COMBINE_MODE).strip().lower()
    return COMBINE_MODES.get(key, COMBINE_MODES[DEFAULT_COMBINE_MODE])


# The glue fold's three modes, mirroring the three paths through
# refine.restore_glue. "center" is the default because it puts the sides and the
# low body back while leaving the middle alone, which is the fullest result on
# this material. "gated" is the voice-safe one: it recovers shaved body in the
# middle but also refuses a wide voice on the sides. "full" is the plain
# full-band fold, kept for a run that already has no voice to worry about.
#
# The labels name the outcome, not the technique, because that is the only
# difference a listener can hear: what goes back in, and what stays out. The
# keys are the stored setting and never change; the labels and phrases are shown
# in the log and must stay word-for-word identical to ui/app.js's own list.
GLUE_MODES: dict[str, ModeInfo] = {
    "gated": {
        "key": "gated",
        "label": "Voice-safe",
        "phrase": "body in, removed voices left out",
    },
    "center": {
        "key": "center",
        "label": "Middle-safe",
        "phrase": "sides and low body in, the middle left alone",
    },
    "full": {
        "key": "full",
        "label": "Everything",
        "phrase": "everything in, voices included",
    },
}
DEFAULT_GLUE_MODE = "center"


def glue_mode(name: object) -> ModeInfo:
    """Look up a fold mode by name, falling back rather than raising."""
    key = str(name or DEFAULT_GLUE_MODE).strip().lower()
    return GLUE_MODES.get(key, GLUE_MODES[DEFAULT_GLUE_MODE])


# Test-time augmentation, the MDX-2023 winners' trick and MSST's own default:
# run the same model on a transformed copy of the input and average, which
# cancels part of each run's error. It costs one or two extra passes per member
# and it is off by default for exactly that reason.
TTA_MODES: dict[str, ModeInfo] = {
    "off": {"key": "off", "label": "Off", "phrase": "one pass per member"},
    "parity": {
        "key": "parity",
        "label": "Parity",
        "phrase": "two passes, polarity inverted",
    },
    "parity_swap": {
        "key": "parity_swap",
        "label": "Parity + swap",
        "phrase": "three passes, polarity and channels",
    },
    "offset": {
        "key": "offset",
        "label": "Offset",
        "phrase": "two passes, chunk boundaries moved",
    },
    "pitch": {
        "key": "pitch",
        "label": "Pitch",
        "phrase": "three passes, a semitone up and down",
    },
}
# Parity and swap cancel error, so those average. These two hear the song differently
# and each can catch what the other lost, so they go through the fullness combine.
TTA_PASSES = {
    "parity": ("parity",),
    "parity_swap": ("parity", "swap"),
    "offset": ("offset",),
    "pitch": ("pitch_up", "pitch_down"),
}
TTA_KEEPS_FULLEST = ("offset", "pitch")
# What the progress line calls each extra run of one model.
TTA_RUN_NAMES = {
    "parity": "flipped",
    "swap": "L/R swapped",
    "offset": "shifted",
    "pitch_up": "pitch up",
    "pitch_down": "pitch down",
}
# The live run's progress reporter, so a model pass can say which of its
# augmentation runs is going without threading it through every call.
_ACTIVE_REPORTER = None


def _mark_subrun(index: int, count: int, name: str) -> None:
    if _ACTIVE_REPORTER is not None:
        _ACTIVE_REPORTER.subrun(index, count, name)
TTA_OFFSET_SECONDS = 1.37
# 89/84 is a semitone to within 0.1 cents. Resampling moves pitch and tempo together,
# which is exactly invertible; a phase vocoder would leave its own artifacts behind.
TTA_PITCH_RATIOS = {"pitch_up": (84, 89), "pitch_down": (89, 84)}
DEFAULT_TTA = "off"


def member_tta(name: object) -> ModeInfo:
    key = str(name or DEFAULT_TTA).strip().lower()
    return TTA_MODES.get(key, TTA_MODES[DEFAULT_TTA])


# How many windows the blend is computed with. The multi-resolution path takes
# each band from the window that suits it, which costs a little more DSP than
# one resolution and no model time at all.
COMBINE_RESOLUTIONS: dict[str, ModeInfo] = {
    "single": {"key": "single", "label": "Single", "phrase": "one 4096 window"},
    "multi": {
        "key": "multi",
        "label": "Multi",
        "phrase": "8192 / 4096 / 2048 by band",
    },
}
DEFAULT_COMBINE_RESOLUTION = "single"


def combine_resolution(name: object) -> ModeInfo:
    key = str(name or DEFAULT_COMBINE_RESOLUTION).strip().lower()
    return COMBINE_RESOLUTIONS.get(key, COMBINE_RESOLUTIONS[DEFAULT_COMBINE_RESOLUTION])


# Deux's two seats. It is the one model on disk that can hold either side, and
# holding both at once has it competing with its own output inside one run, so
# it is a choice rather than a fixed answer.
DEUX_SEATS: dict[str, ModeInfo] = {
    "vocals": {"key": "vocals", "label": "Vocals", "phrase": "hunts leftovers"},
    "instrumental": {
        "key": "instrumental",
        "label": "Instrumental",
        "phrase": "joins the blend",
    },
    "both": {"key": "both", "label": "Both", "phrase": "both sides, competes once"},
}
DEFAULT_DEUX_SEATS = "vocals"


def deux_seats(name: str | None) -> ModeInfo:
    key = str(name or DEFAULT_DEUX_SEATS).strip().lower()
    return DEUX_SEATS.get(key, DEUX_SEATS[DEFAULT_DEUX_SEATS])


# The ensemble cap. Three members is the shipped default: it is enough for the
# magnitude blend to borrow usefully from models that disagree, and each further
# member is another full pass over the track. The cap exists so a folder with
# eight instrumental models in it cannot silently turn a run into an afternoon.
ENSEMBLE_MIN = 2
ENSEMBLE_MAX = 5


def ensemble_order(value: object) -> list[str]:
    """The hand-picked member files, deduplicated, in the order given."""
    if not isinstance(value, (list, tuple)):
        return []
    picked = []
    for item in value:
        name = str(item or "").strip()
        if name and name not in picked:
            picked.append(name)
    return picked[:ENSEMBLE_MAX]


def ensemble_member_cap(value: object) -> int:
    try:
        cap = int(value)
    except (TypeError, ValueError):
        return DEFAULT_SETTINGS["ensemble_members"]
    return max(ENSEMBLE_MIN, min(ENSEMBLE_MAX, cap))


# The cascade round trip. A second pass of the lead model over its own output
# re-synthesises the accompaniment a mask removed; folding a quarter of it back
# moves the result toward the model's own manifold without letting the second
# pass overrule the first.
CASCADE_FOLD_AMOUNT = 0.25
# A second pass that came back near silent is a fault, not a result, so folding
# it in is refused rather than followed.
CASCADE_MIN_ENERGY_RATIO = 0.2


# Roughly -60 dBFS. A vocal model fed an instrumental with nothing to find still
# emits a noise floor, and subtracting that is a no-op that reports a number
# which reads like a catastrophe.
NOISE_FLOOR_RMS = 1e-3


# The window thread, the reader thread and the file dialog can all touch
# settings at once; reads and the temp-file replace are serialized here.
_SETTINGS_LOCK = threading.RLock()

STEM_ALIASES = {
    "vocals": "Vocals",
    "vocal": "Vocals",
    "instrumental": "Instrumental",
    "instrument": "Instrumental",
    "inst": "Instrumental",
    "other": "Other",
    "drums": "Drums",
    "bass": "Bass",
    "guitar": "Guitar",
    "piano": "Piano",
    "music": "Music",
    "dialog": "Dialog",
    "speech": "Speech",
    "effect": "Effect",
    "sfx": "SFX",
}


def pretty_stem(name: str | None) -> str:
    if not name:
        return ""
    key = str(name).strip().lower()
    return STEM_ALIASES.get(key, str(name).strip().title())


def _keep_unreadable(path: Path) -> None:
    """Move a file that will not parse aside, so the defaults cannot bury it.

    Each backup gets its own timestamp, so a second bad file never overwrites
    the copy of the first.
    """
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(f"{path.name}.{stamp}.bak")
    try:
        path.replace(backup)
    except OSError as exc:
        # An unwritable folder is not a reason to fail the caller: the fallback
        # it asked for is still the right answer, and the warning above has
        # already named the file.
        LOG.warning(
            "Could not keep a copy of %s (%s: %s)", path, type(exc).__name__, exc
        )


def _read_json(path: str | Path, fallback: T) -> T:
    last_error: OSError | None = None
    for attempt in range(5):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except FileNotFoundError:
            # A first run has no settings file at all, and that is not worth a word.
            return fallback
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            # The file is there but its contents are broken: the caller is
            # about to write the defaults over it, so keep the bytes aside.
            LOG.warning(
                "Could not read %s (%s: %s); using the defaults instead",
                path,
                type(exc).__name__,
                exc,
            )
            _keep_unreadable(Path(path))
            return fallback
        except OSError as exc:
            # Locked or briefly unreadable (antivirus, the other process
            # mid-replace). The contents are fine, so never move the file
            # aside for this: wait a moment and try again.
            last_error = exc
            time.sleep(0.2 * (attempt + 1))
    LOG.warning(
        "Could not open %s (%s: %s); using the defaults for now, file left as is",
        path,
        type(last_error).__name__,
        last_error,
    )
    return fallback


def _merge_defaults(data: object) -> Settings:
    merged: Settings = dict(DEFAULT_SETTINGS)
    if isinstance(data, dict):
        for key, value in data.items():
            if key in merged:
                merged[key] = value
    return merged


def load_settings() -> Settings:
    with _SETTINGS_LOCK:
        return _merge_defaults(_read_json(SETTINGS_PATH, {}))


def save_settings(settings: Settings | dict) -> Settings:
    merged = _merge_defaults(settings)
    merged["settings_version"] = SETTINGS_VERSION
    with _SETTINGS_LOCK:
        _write_json_atomic(SETTINGS_PATH, merged)
    return merged


def _write_json_atomic(path, data):
    # Temp file in the same directory, then replace: a crash or a reader
    # running at the same time can never see a half-written settings.json.
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".settings-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=4)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def model_entries() -> list[DownloadEntry]:
    """Every checkpoint/config pair worth offering, named where a name is known.

    Three sources, first one wins per checkpoint: the user's own
    models/download_checks.json, the shipped known_models.json, and finally
    any .ckpt in models/ with a .yaml of the same name beside it. The last
    one means a model dropped into the folder shows up with no list to edit.
    """
    entries: list[DownloadEntry] = []
    seen: set[str] = set()

    def add(friendly: str, ckpt: str, cfg: str) -> None:
        if ckpt in seen:
            return
        seen.add(ckpt)
        entries.append({"friendly": friendly, "ckpt": ckpt, "yaml": cfg})

    checks = _read_json(DOWNLOAD_CHECKS, {})
    for friendly, files in (checks.get("roformer_download_list") or {}).items():
        for ckpt, cfg in (files or {}).items():
            add(friendly, ckpt, cfg)
    known = _read_json(KNOWN_MODELS, {})
    for friendly, files in (known if isinstance(known, dict) else {}).items():
        for ckpt, cfg in (files or {}).items():
            add(friendly, ckpt, cfg)
    try:
        found = sorted(MODELS_DIR.glob("*.ckpt"))
    except OSError:
        found = []
    for ckpt_path in found:
        cfg_path = ckpt_path.with_suffix(".yaml")
        if cfg_path.exists():
            add(ckpt_path.stem, ckpt_path.name, cfg_path.name)
    return entries


# audio_separator ships two RoFormer trunks: BSRoformer and MelBandRoformer.
# Some checkpoints add a third-party head on top of a stock trunk (the HyperACE
# segmentation head, FNO). The trunk keys all load; the extra head's keys do
# not, and the package then reports the file as corrupt and tells you to
# re-download it, which cannot possibly help. Loading with strict=False is not
# a fix either: the head is part of what the model computes, so dropping it
# silently changes the mask.
ARCH_MARKERS = (
    ("hyperace", b"segm.hyperace"),
    ("segmental", b"segm.backbone"),
    ("fno", b"fno_blocks"),
)

_ARCH_CACHE: dict[tuple[str, int, int, bool], CheckpointVerdict] = {}


def _head_supported(name):
    """Can this build construct a model with the named head?

    "hyperace" and "segmental" are the same head seen from two markers, and
    hyperace_roformer.py implements it; nothing here implements FNO.
    """
    if name == "fno":
        return False
    if name in ("hyperace", "segmental"):
        import hyperace_support

        return hyperace_support.available()
    # Unreachable today: every name that reaches here comes from ARCH_MARKERS, and
    # both of its supported entries return above. A new marker with no branch here
    # would read as "supported", so raise instead of guessing.
    raise ValueError(f"unknown architecture head: {name}")


def probe_checkpoint(path: str | Path) -> CheckpointVerdict:
    """Name a checkpoint's architecture without torch and without a device.

    A torch checkpoint is a zip and its key names live in one small entry, so
    this reads a couple of hundred kilobytes instead of hundreds of megabytes.
    Returns {architecture, loadable, reason}.
    """
    resolved = Path(path)
    try:
        stat = resolved.stat()
    except OSError:
        return {"architecture": "unknown", "loadable": True, "reason": None}
    # Support state is part of the key so a missing or restored architecture
    # file invalidates a cached verdict instead of lying about it.
    cache_key = (str(resolved), stat.st_mtime_ns, stat.st_size, _head_supported("hyperace"))
    if cache_key in _ARCH_CACHE:
        return _ARCH_CACHE[cache_key]

    import zipfile

    verdict = {"architecture": "unknown", "loadable": True, "reason": None}
    try:
        with zipfile.ZipFile(resolved) as archive:
            entry = next((n for n in archive.namelist() if n.endswith("data.pkl")), None)
            if entry is not None:
                verdict = _sniff_markers(archive.read(entry))
    except (zipfile.BadZipFile, OSError):
        # Not a zip (legacy pickle) or unreadable: let the loader decide.
        pass

    _ARCH_CACHE[cache_key] = verdict
    return verdict


def _sniff_markers(keys: bytes) -> dict:
    """The verdict for a checkpoint whose pickled key names are `keys`."""
    for name, marker in ARCH_MARKERS:
        if marker not in keys:
            continue
        supported = _head_supported(name)
        return {
            "architecture": name,
            "loadable": supported,
            "reason": None if supported else (
                f"needs the {name} mask-estimator head, which this build "
                "cannot construct"
            ),
        }
    return {"architecture": "standard", "loadable": True, "reason": None}


def is_loadable(model: ModelInfo | dict | None) -> bool:
    return bool((model or {}).get("loadable", True))


class _ModelConfigLoader(yaml.SafeLoader):
    """SafeLoader plus the one Python tag model configs use (tuples), so a config
    cannot construct arbitrary objects the way a full loader allows."""


_ModelConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node)),
)


def read_stems(yaml_path: str | Path) -> tuple[list[str], str | None, list[str]]:
    try:
        with open(yaml_path, "r", encoding="utf-8") as fh:
            cfg = yaml.load(fh, Loader=_ModelConfigLoader) or {}
    except (OSError, yaml.YAMLError) as exc:
        # A model whose config will not parse still belongs in the list: the
        # checkpoint itself may be fine, and dropping it here would read as
        # "never downloaded" rather than "one broken file".
        LOG.warning(
            "Could not read the stem list from %s (%s: %s)",
            yaml_path,
            type(exc).__name__,
            exc,
        )
        return [], None, []
    training = cfg.get("training") or {}
    inference = cfg.get("inference") or {}
    names = [str(n) for n in (inference.get("instruments") or training.get("instruments") or []) if n]
    target = training.get("target_instrument")
    target = str(target) if target else None
    ordered = ([target] + [n for n in names if n != target]) if target else names
    return ordered, target, [pretty_stem(n) for n in ordered]


def list_models() -> list[ModelInfo]:
    models = []
    for entry in model_entries():
        ckpt_path = MODELS_DIR / entry["ckpt"]
        yaml_path = MODELS_DIR / entry["yaml"]
        if not ckpt_path.exists() or not yaml_path.exists():
            continue
        # The de-limiter is a pre-step with its own switch. It never splits a
        # song, so it must not show up as a model or take a deep clean seat.
        if is_delimiter(entry["ckpt"]):
            continue
        stems, target, stems_pretty = read_stems(yaml_path)
        probe = probe_checkpoint(ckpt_path)
        models.append(
            {
                "file": entry["ckpt"],
                "friendly": entry["friendly"],
                "yaml": entry["yaml"],
                "stems": stems,
                "stems_pretty": stems_pretty,
                "target": target,
                "size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 1),
                "architecture": probe["architecture"],
                "loadable": probe["loadable"],
                "unsupported_reason": probe["reason"],
            }
        )
        models[-1]["blendable"] = blendable(models[-1])
    models.sort(key=lambda m: m["friendly"])
    return models


def get_model(model_file: str | None) -> ModelInfo | None:
    models = list_models()
    for model in models:
        if model["file"] == model_file:
            return model
    return models[0] if models else None


# The Blend sound: these two, averaged sample for sample, nothing folded back.
# Measured 2026-12-22 against the official instrumentals of six songs (overlap
# 4, no shifted pass): the average scored 9.91 dB SDR, fullness 28.1 and
# bleedless 30.4, against 9.74 / 27.7 / 28.8 for HyperACE v2 with glue. Glue
# lowered the fullness it was meant to raise, which is why Blend has none.
BLEND_MODELS = (
    ("bs_roformer_inst_hyperace", "BS Roformer | Instrumental HyperACE v2"),
    ("bs_leap_xe_inst", "BS Roformer | Leap Xe Instrumental"),
)
DELIMIT_FILE = "becruily_delimit"


def is_delimiter(file: object) -> bool:
    return DELIMIT_FILE in str(file or "").lower()


def blend_models(models: Sequence[ModelInfo] | None = None) -> tuple[list[ModelInfo], list[str]]:
    """The two models Blend averages, and the names of any that cannot be used."""
    pool = list_models() if models is None else models
    found: list[ModelInfo] = []
    missing: list[str] = []
    for fragment, name in BLEND_MODELS:
        match = next(
            (m for m in pool if fragment in str(m.get("file", "")).lower() and is_loadable(m)), None
        )
        if match is None:
            missing.append(name)
        else:
            found.append(match)
    return found, missing


def delimit_model() -> str | None:
    """The de-limiter's checkpoint name when it and its config are on disk."""
    for entry in model_entries():
        if (
            is_delimiter(entry["ckpt"])
            and (MODELS_DIR / entry["ckpt"]).exists()
            and (MODELS_DIR / entry["yaml"]).exists()
        ):
            return entry["ckpt"]
    return None


VOCAL_STEMS = {"vocals", "vocal", "voice"}
INSTRUMENTAL_STEMS = {"instrumental", "instrument", "other", "inst", "music", "no_vocals"}

# Karaoke models are trained to drop the lead voice and keep the backing
# singers. That is the opposite of what deep clean is for, so they never join
# the cleanup group. They are still selectable as the primary model.
KARAOKE_MARKERS = ("karaoke",)


def stem_role(name: str | None) -> Literal["vocals", "instrumental", "other"]:
    """Which side of the mix a stem name belongs to."""
    key = str(name or "").strip().lower()
    if key in VOCAL_STEMS:
        return "vocals"
    if key in INSTRUMENTAL_STEMS:
        return "instrumental"
    return "other"


def deep_clean_conflict(model: ModelInfo | None, stem: str | None) -> str | None:
    """Why deep clean cannot honour this pick, or None when it can.

    Deep clean always produces an instrumental. A vocals model, or a stem
    other than the instrumental, asks for something it does not make, so the
    run must fall back to a normal pass instead of quietly swapping the result.
    """
    if model and stem_role(model.get("target")) == "vocals":
        return f"{model.get('friendly') or model.get('file')} is a vocals model"
    if model and is_karaoke(model):
        return f"{model.get('friendly') or model.get('file')} is a karaoke model"
    if stem and stem_role(stem) != "instrumental":
        return f"the {pretty_stem(stem)} stem was picked"
    return None


def is_karaoke(model: ModelInfo) -> bool:
    text = f"{model.get('file', '')} {model.get('friendly', '')}".lower()
    return any(marker in text for marker in KARAOKE_MARKERS)


# Deep clean's instrumental trio, matched as filename fragments so a renamed or
# relocated file still lands. Fullness leads: it is the body-first model, and a
# blend leaning on it keeps the low-mid weight instead of thinning it. Deux is
# excluded outright, see instrumental_group.
PREFERRED_INSTRUMENTAL_MODELS = (
    "Fullness",
    "bs_roformer_inst_hyperace",
    "inst_gaboxFlowersV10",
)

# A model whose filename carries one of these never takes an instrumental seat,
# however many seats are free.
# The one model on disk that can hold either side of the mix, named once so the
# two group functions and the seat lookup all mean the same file.
DEUX_FILES = ("becruily_deux",)
EXCLUDED_INSTRUMENTAL_MODELS = DEUX_FILES

# How hard the lead model is leaned on when the trio blends, per lead. The lead
# is whichever trio model the user picked: it keeps its own phase and takes this
# share of the magnitude blend, and the other two split the rest. Fullness leads
# hardest because body is the whole point of it.
LEAD_WEIGHTS = {
    "Fullness": 0.82,
    "inst_gaboxFlowersV10": 0.60,
    "bs_roformer_inst_hyperace": 0.55,
}
DEFAULT_LEAD_WEIGHT = 0.60


def _instrumental_excluded(model, seats: str | None = None):
    """Does this model sit out the instrumental blend?

    Deux is the one shipped model that can hold either side of the mix, and
    which side it takes is a choice (see DEUX_SEATS) rather than a fixed rule: it
    is a general two-stem model and the weakest of the shipped models on
    instrumentals, so it stays out by default, but on a wider blend its fullness
    is worth measuring rather than assuming away.
    """
    name = str((model or {}).get("file", "")).lower()
    excluded = EXCLUDED_INSTRUMENTAL_MODELS
    if deux_seats(seats)["key"] in ("instrumental", "both"):
        excluded = tuple(f for f in excluded if f not in DEUX_FILES)
    return any(fragment.lower() in name for fragment in excluded)


def lead_weight(model: ModelInfo | None) -> float:
    """The blend weight for the lead model, matched on filename fragments."""
    name = str((model or {}).get("file", "")).lower()
    for fragment, weight in LEAD_WEIGHTS.items():
        if fragment.lower() in name:
            return float(weight)
    return DEFAULT_LEAD_WEIGHT


def _fragment_rank(fragments):
    """Build a rank helper that finds a model by a filename fragment.

    Returns the fragment's index, or None when the model matches none of them.
    The filename is lowercased rather than relying on the fragments already being
    lowercase, so a fragment written in any case still lands.
    """
    lowered = tuple(str(fragment).lower() for fragment in fragments)

    def rank(model):
        name = str((model or {}).get("file", "")).lower()
        for index, fragment in enumerate(lowered):
            if fragment in name:
                return index
        return None

    return rank


def _declares_stem(model, role):
    """Does this model's config list a stem on the given side of the mix?"""
    names = (model or {}).get("stems") or []
    return role in {stem_role(name) for name in names}


def blendable(model) -> bool:
    """Can this model take an instrumental seat at all, if picked by hand?

    Karaoke models, models that will not load and models built for the vocals
    side never can. Deux's default exclusion is a preference, not one of these.
    """
    if is_karaoke(model) or not is_loadable(model):
        return False
    if stem_role(model.get("target")) == "vocals":
        return False
    return _declares_stem(model, "instrumental")


def instrumental_group(
    primary: ModelInfo | None,
    models: Sequence[ModelInfo] | None = None,
    vocal_files: Sequence[str] = (),
    seats: str | None = None,
    order: Sequence[str] = (),
) -> list[ModelInfo]:
    """The instrumental trio, the chosen model first.

    The user's pick leads so its stem name, phase and ordering win. The rest of
    the trio follows PREFERRED_INSTRUMENTAL_MODELS order. Deux is kept out of the
    blend by default, see _instrumental_excluded. Any other instrumental-capable
    model is a fallback only, and a model already carrying the vocal side ranks
    last.

    A hand-picked order (the ensemble_order setting) beats all of that: those
    models lead in the order given, the first one is the lead, and a picked
    model is seated even when it would be excluded by default (Deux).
    """
    pool = list_models() if models is None else models
    primary_file = (primary or {}).get("file")
    already_vocal = {str(name) for name in vocal_files}
    picked = {file: i for i, file in enumerate(ensemble_order(order))}
    group = []
    for model in pool:
        if model.get("file") in picked:
            if blendable(model):
                group.append(model)
            continue
        if is_karaoke(model):
            continue
        # A model that cannot load would sink the whole deep-clean pass, and the
        # fallback would quietly cost the user every other model's contribution.
        if not is_loadable(model):
            continue
        # A vocals model lists an "instrument" stem too (it is the other half of
        # the pair), so the target decides: only models *for* the instrumental
        # belong in the instrumental group.
        if stem_role(model.get("target")) == "vocals":
            continue
        if not _declares_stem(model, "instrumental"):
            continue
        if _instrumental_excluded(model, seats):
            continue
        group.append(model)

    preference = _fragment_rank(PREFERRED_INSTRUMENTAL_MODELS)

    def rank(model):
        file = model["file"]
        if file in picked:
            return (-1, picked[file])
        if file == primary_file:
            return (0, 0)
        index = preference(model)
        if index is not None:
            return (1, index)
        if file in already_vocal:
            return (3, 0)
        return (2, 0)

    group.sort(key=rank)
    return group


# The vocal side of deep clean, in order of preference. The dedicated vocals
# model leads because hunting voices is the thing it was trained for; deux is a
# general 2-stem model and a good vocal detector, so it earns the second seat
# here even though it no longer feeds the instrumental blend. Matched as filename
# fragments; if one is missing the group degrades to whatever else can produce a
# vocals stem.
#
# The seat count is three, not two, because a vote is only as good as the number
# voting: with two, "they agree" rests on a single model's opinion and the second
# is there only to break ties. A third vocal-capable model on disk is picked up
# automatically, which is why this is a cap and not a fixed list. Fullness is
# deliberately absent: it is an instrumental model, and putting it on both sides
# would have it competing with itself inside one run.
PREFERRED_VOCAL_MODELS = ("bs_roformer_voc_hyperace", "becruily_deux")
MAX_VOCAL_MEMBERS = 3


def vocal_group(
    models: Sequence[ModelInfo] | None = None, seats: str | None = None
) -> list[ModelInfo]:
    """Models that hunt leftover vocals, most wanted first.

    Preference order: the named models, then dedicated vocals models, then
    anything else that still emits a vocals stem. Deux sits on the vocal side
    only now, but it earns that seat on purpose, unless it has been given the
    instrumental one instead, in which case it leaves this side rather than
    answering its own question.
    """
    pool = list_models() if models is None else models
    preference = _fragment_rank(PREFERRED_VOCAL_MODELS)
    instrumental_seat = deux_seats(seats)["key"] == "instrumental"

    def rank(model):
        index = preference(model)
        if index is not None:
            return (0, index)
        if stem_role(model.get("target")) == "vocals":
            return (1, 0)
        return (2, 0)

    candidates = [
        model
        for model in pool
        if not is_karaoke(model)
        and is_loadable(model)
        and _declares_stem(model, "vocals")
        # An instrumental model does list a vocals stem, but it is the byproduct
        # half of the pair, not something trained to find voices. Feeding it an
        # instrumental and reading that stem would be a poor vocal detector.
        and stem_role(model.get("target")) != "instrumental"
        and not (
            instrumental_seat
            and any(fragment.lower() in str(model.get("file", "")).lower() for fragment in DEUX_FILES)
        )
    ]
    candidates.sort(key=rank)
    return candidates[:MAX_VOCAL_MEMBERS]


class AcceleratorFault(RuntimeError):
    """The GPU faulted in a way that leaves the process unable to continue."""


# Signatures of a fault that poisons the accelerator context. Matched as text
# rather than by type, because engine.py must not import torch: it runs in the
# GUI process while the model list is being built, and pulling torch in there is
# exactly what this module avoids. Out-of-memory is deliberately NOT here: that
# one is recoverable, and falling back to a single model is the right answer.
_UNRECOVERABLE_FAULTS = (
    "cuda error:",
    "cudaerrorillegaladdress",
    "illegal memory access",
    "cudart error",
    "device-side assert",
    "hip error",
    "misaligned address",
)

_OUT_OF_MEMORY = ("out of memory", "cuda oom")


def _error_texts(exc):
    """Every scrap of text attached to an exception, chain and notes included.

    The audio_separator cleanup wrapper adds its own notes and re-raises, and a
    deep-clean failure arrives wrapped once more, so the useful sentence can sit
    two layers down.
    """
    seen = set()
    pending = [exc]
    while pending:
        current = pending.pop()
        if isinstance(current, str):
            yield current
            continue
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield str(current)
        pending.append(getattr(current, "__cause__", None))
        pending.append(getattr(current, "__context__", None))
        pending.extend(getattr(current, "__notes__", None) or ())


def _matches(exc, markers):
    return any(
        marker in text.lower() for text in _error_texts(exc) for marker in markers
    )


def is_accelerator_fault(exc) -> bool:
    """Did the GPU fault in a way the process cannot recover from?

    A CUDA illegal access kills the context, so every later call in the same
    process fails identically. Loading a different model, or re-running the same
    one, cannot succeed. This is the one failure where retrying is worse than
    stopping, and it is also the one where the package's own advice ("delete the
    model file and re-download it") sends you after a multi-gigabyte download
    that cannot possibly help.
    """
    if type(exc).__name__ in ("AcceleratorError", "CudaError"):
        return True
    return _matches(exc, _UNRECOVERABLE_FAULTS)


def is_out_of_memory(exc) -> bool:
    """Ran the GPU (or system RAM) out of memory. Recoverable, and worth saying so plainly.

    Python's own MemoryError carries an empty message, so it is matched by type.
    """
    seen = set()
    current = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, MemoryError):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return _matches(exc, _OUT_OF_MEMORY)


# The CUDA runtime bolts the same three sentences onto every message it raises,
# and the package raises one per cleanup step, so an uncut message fills the log
# with the same paragraph several times over.
_FAULT_BOILERPLATE = ("Search for ", "CUDA kernel errors", "For debugging consider")


def accelerator_fault_reason(exc) -> str:
    """The one clause of a GPU fault worth showing a person.

    Read through the chain rather than off the top exception, because a fault
    caught by the deep-clean guard arrives as our own wrapper with the real
    message underneath it.
    """
    texts = list(_error_texts(exc))
    for text in texts:
        marker = "CUDA error:"
        if marker not in text:
            continue
        tail = text.split(marker, 1)[1]
        for stop in _FAULT_BOILERPLATE:
            tail = tail.split(stop, 1)[0]
        return (marker + tail).strip().rstrip(";")
    for text in texts:
        cleaned = text
        for stop in _FAULT_BOILERPLATE:
            cleaned = cleaned.split(stop, 1)[0]
        line = cleaned.strip().splitlines()[0] if cleaned.strip() else ""
        if line:
            return line[:200]
    return "the accelerator reported a fault"


def _stem_names(model: ModelInfo, base_name: str) -> dict[str, str]:
    names = {}
    for name in model.get("stems") or []:
        names[name] = f"{name}_{base_name}"
    if model.get("target"):
        names.setdefault(model["target"], f"{model['target']}_{base_name}")
    return names


def _pick_stem_path(
    produced: Sequence[str] | None,
    model: ModelInfo,
    base_name: str,
    role: Literal["vocals", "instrumental"],
    output_dir: str | Path,
) -> Path | None:
    """Find the output file a model wrote for the given side of the mix.

    The package hands back a bare filename and joins the directory itself at
    write time, so a relative name has to be joined to the folder the separator
    was pointed at. Reading it straight fails with a bare "System error".
    """

    def resolve(item):
        path = Path(item)
        return path if path.is_absolute() else Path(output_dir) / path.name

    wanted = [
        (name, f"{name}_{base_name}")
        for name in (model.get("stems") or [])
        if stem_role(name) == role
    ]
    for _, target in wanted:
        for item in produced or []:
            if Path(item).stem == target:
                return resolve(item)
    for name, _ in wanted:
        for item in produced or []:
            if Path(item).stem.lower().startswith(f"{name.lower()}_"):
                return resolve(item)
    return None


class _FormatSafeSoundfile:
    """Stands in for `soundfile` inside audio_separator's common_separator.

    The package writes every stem with the input file's subtype. A float WAV
    (which deep clean's own passes produce) or an MP3 input then asks FLAC for a
    subtype it cannot store, and soundfile rejects the combination. When the
    requested subtype is invalid for the output container, fall back to the
    closest lossless one the container supports.
    """

    def __init__(self, backend):
        self._backend = backend

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def write(self, file, data, samplerate, subtype=None, endian=None, format=None, **kwargs):
        sf = self._backend
        if _is_scratch(file):
            # A deep-clean pass's stem, read back a moment later by this run and
            # then deleted. The package would store it as FLAC at the input's
            # bit depth: 16-bit for a CD rip, so every pass was rounded to 16
            # bits before the blend, and the FLAC encode cost about 0.7 s per
            # stem for a 4-minute song. Raw 32-bit float keeps every bit and
            # takes about a tenth of the time. The name keeps its extension, so
            # every lookup still finds it; readers go by the file's header.
            frames = len(data)
            channels = data.shape[1] if getattr(data, "ndim", 1) > 1 else 1
            container = "WAV" if frames * channels * 4 < 3_900_000_000 else "RF64"
            return sf.write(file, data, samplerate, subtype="FLOAT", format=container)
        container = (format or Path(str(file)).suffix.lstrip(".")).upper()
        if subtype and container in sf.available_formats() and not sf.check_format(container, subtype, endian):
            subtype = next(
                (alt for alt in ("PCM_24", "PCM_16") if sf.check_format(container, alt, endian)),
                None,
            )
        return sf.write(file, data, samplerate, subtype=subtype, endian=endian, format=format, **kwargs)


# Folders whose stems only live for the length of one run (deep clean's work
# folder and everything under it).
_SCRATCH_DIRS: "set[Path]" = set()


def _is_scratch(file) -> bool:
    if not _SCRATCH_DIRS or not isinstance(file, (str, os.PathLike)):
        return False
    try:
        target = Path(file).resolve()
    except OSError:
        return False
    return any(target.is_relative_to(root) for root in _SCRATCH_DIRS)


def _install_format_safe_soundfile() -> None:
    from audio_separator.separator import common_separator

    if not isinstance(common_separator.sf, _FormatSafeSoundfile):
        common_separator.sf = _FormatSafeSoundfile(common_separator.sf)


def _separator_class():
    """The package's Separator, told about every model this app lists.

    The package only loads names from its own lists, so a model that was simply
    dropped into the models folder showed up in the app and then failed with
    "not found in supported model files".
    """
    from audio_separator.separator import Separator

    class LocalSeparator(Separator):
        def list_supported_model_files(self):
            groups = super().list_supported_model_files()
            known = {name for models in groups.values() for m in models.values() for name in m["download_files"]}
            for entry in model_entries():
                if entry["ckpt"] in known or not (MODELS_DIR / entry["ckpt"]).exists():
                    continue
                groups["MDXC"][entry["friendly"]] = {
                    "filename": entry["ckpt"],
                    "scores": {},
                    "stems": [],
                    "target_stem": None,
                    "download_files": [entry["ckpt"], entry["yaml"]],
                }
            return groups

    return LocalSeparator


def _make_separator(settings: Settings, output_dir: str | Path, single_stem: str | None = None):
    """Build a Separator for this run. Split out so tests can stand in a fake.

    Lossless formats (WAV and FLAC) use soundfile directly rather than pydub:
    write_audio_pydub truncates every stem to int16 before handing it to ffmpeg,
    which throws away low-level room decay and quantizes every intermediate pass
    in deep clean.

    `use_torch_compile` is the package's regional compile: it traces the blocks
    a RoFormer runs over and over and leaves the rest eager, so full precision is
    kept. It only engages for a device/model/precision combination the package
    has verified, it falls back to eager with a warning when it cannot, and it
    falls back per chunk if inference fails under it. What it costs is a compile
    the first time each model loads, cached to disk after that, which is why the
    setting helps a session rather than a single run.
    """
    import logging

    _install_format_safe_soundfile()
    fmt = str(settings["output_format"]).upper()
    return _separator_class()(
        log_level=logging.INFO,
        model_file_dir=str(MODELS_DIR),
        output_dir=str(output_dir),
        output_format=fmt,
        normalization_threshold=float(settings["normalization"]),
        amplification_threshold=float(settings["amplification"]),
        output_single_stem=single_stem or None,
        use_soundfile=(fmt in ("WAV", "FLAC")),
        use_autocast=bool(settings.get("autocast")),
        use_torch_compile=bool(settings.get("use_torch_compile")),
        mdxc_params={
            "segment_size": int(settings["segment_size"]),
            "override_model_segment_size": bool(settings.get("override_segment")),
            "batch_size": int(settings["batch_size"]),
            "overlap": int(settings["overlap"]),
            "pitch_shift": int(settings["pitch_shift"]),
        },
    )


def _run_sample_rate(separator):
    """The rate the run is actually working at.

    Separator.__init__ always sets this, so a falsy value means the package
    changed shape. Stems read, glued and written at the wrong speed are worse
    than a loud failure, so raise rather than default.
    """
    rate = int(getattr(separator, "sample_rate", 0) or 0)
    if rate <= 0:
        raise RuntimeError("the separator did not report a sample rate")
    return rate


def _load_model(separator, model_file, friendly=None, force_reload=False):
    """Load a model, turning the package's hard exit into an ordinary failure.

    mdxc_separator answers an unloadable checkpoint with sys.exit(1). SystemExit
    is not an Exception, so it slips past both deep clean's fallback and the
    worker's error report: the process dies with "Engine exited with code 1" and
    the GUI is left with nothing true to show.
    """
    # The package builds the new model before it lets go of the old one, so a
    # deep-clean run switching members briefly holds two sets of weights on the
    # GPU. Let go of the old one first when it is about to be replaced anyway.
    # The weights and the maths are untouched; only the peak memory drops.
    if force_reload or getattr(separator, "_loaded_model_filename", None) != model_file:
        if getattr(separator, "model_instance", None) is not None:
            # A warm worker keeps it in RAM for the next job instead.
            _park_current(separator)
            separator.model_instance = None
            import gc

            gc.collect()
        if not force_reload and _restore_parked(separator, model_file, friendly):
            return
    try:
        separator.load_model(model_filename=model_file, force_reload=force_reload)
    except SystemExit as exc:
        name = friendly or model_file
        raise RuntimeError(f"{name} could not be loaded; the loader aborted the process") from exc
    # The pauses that let the desktop through while this run holds first place
    # on the card. They go in at load, before the first chunk compiles, so
    # turning them on later never forces a recompile; each pause does nothing
    # unless the job actually holds first place (gpushare.claim).
    if getattr(separator, "_uvr_glow_gpu_first", False):
        import gpushare

        gpushare.step_aside(getattr(getattr(separator, "model_instance", None), "model_run", None))
    instance = getattr(separator, "model_instance", None)
    if instance is not None:
        instance._uvr_glow_pool_key = _pool_key(separator, model_file)


# A warm worker (worker.py --serve) lives across jobs. Loading a model and
# compiling it costs 4 to 14 s each (measured 2026-12-10: HyperACE 5 s load +
# 9 s compile, Fullness 2.4 + 2.7 s, Flowers 1.4 + 3.4 s), and none of that
# changes between jobs. So when a job is done with a model it is moved to RAM
# ("parked") instead of thrown away, and the next job that wants the same model
# with the same settings moves it back to the card in a fraction of a second.
# The compiled kernels stay attached, so they are not compiled again. A one-shot
# worker never turns this on, so it behaves exactly as before.
_POOL: "dict[tuple, dict]" = {}
_POOL_ON = False
# The separator of the most recent job, so a warm worker can park its model
# once the job is over (run_separation has several ways out).
LAST_SEPARATOR = None
# Three deep-clean members plus one spare. Each parked model is its weights in
# RAM (290 MB to 910 MB here); the oldest one goes when a fifth arrives.
POOL_SIZE = 4


def enable_model_pool(on: bool = True) -> None:
    global _POOL_ON
    _POOL_ON = bool(on)
    if not on:
        _POOL.clear()


def _pool_key(separator, model_file) -> tuple:
    """Everything the package copies into a model instance when it builds one.

    A parked instance is only handed back to a job that would have built the
    same thing, so a changed overlap, precision, output format or stem choice
    always loads fresh.
    """
    fields = (
        "output_format", "output_bitrate", "normalization_threshold",
        "amplification_threshold", "output_single_stem", "invert_using_spec",
        "sample_rate", "use_soundfile", "use_autocast", "use_native_fp16",
        "use_torch_compile", "_uvr_glow_gpu_first",
    )
    values = tuple(repr(getattr(separator, name, None)) for name in fields)
    arch = json.dumps(getattr(separator, "arch_specific_params", None), sort_keys=True, default=str)
    return (str(model_file), str(getattr(separator, "torch_device", "")), values, arch)


def _poolable(instance) -> bool:
    try:
        import torch
    except ImportError:
        return False
    return isinstance(getattr(instance, "model_run", None), torch.nn.Module)


def _park_current(separator) -> None:
    """Move the loaded model's weights to RAM and keep it for a later job."""
    instance = getattr(separator, "model_instance", None)
    model_file = getattr(separator, "_loaded_model_filename", None)
    if not _POOL_ON or instance is None or not model_file or not _poolable(instance):
        return
    try:
        instance.model_run.to("cpu")
    except Exception as exc:
        LOG.warning("Could not keep %s in memory (%s); it will load from disk next time", model_file, exc)
        return
    # The key it was built under, not the separator's state now: a deep clean
    # hands the separator back with the job's stem choice restored, which the
    # members were never built with.
    key = getattr(instance, "_uvr_glow_pool_key", None) or _pool_key(separator, model_file)
    _POOL.pop(key, None)
    _POOL[key] = {
        "instance": instance,
        "friendly": getattr(separator, "_loaded_model_friendly_name", None),
        "vip": getattr(separator, "_loaded_model_is_uvr_vip", False),
    }
    while len(_POOL) > POOL_SIZE:
        _POOL.pop(next(iter(_POOL)))
    _free_cached_gpu_memory()


def _restore_parked(separator, model_file, friendly=None) -> bool:
    """Put a parked model back on the card. False when there is none to use."""
    if not _POOL_ON:
        return False
    entry = _POOL.pop(_pool_key(separator, model_file), None)
    if entry is None:
        return False
    instance = entry["instance"]
    started = time.perf_counter()
    try:
        instance.model_run.to(instance.torch_device)
    except Exception as exc:
        LOG.warning("Could not reuse %s from memory (%s); loading it from disk", model_file, exc)
        return False
    instance.output_dir = separator.output_dir
    instance._uvr_glow_pool_key = _pool_key(separator, model_file)
    separator.model_instance = instance
    separator.model_filename = model_file
    separator.model_filenames = [model_file]
    separator._loaded_model_filename = model_file
    separator.model_friendly_name = entry["friendly"]
    separator._loaded_model_friendly_name = entry["friendly"]
    separator.model_is_uvr_vip = entry["vip"]
    separator._loaded_model_is_uvr_vip = entry["vip"]
    LOG.info(
        "%s was still in memory from an earlier job: back on the card in %.1f s, no load or compile",
        friendly or model_file,
        time.perf_counter() - started,
    )
    return True


def park_models(separator) -> None:
    """End of a job in a warm worker: park whatever is loaded, give VRAM back."""
    if separator is None:
        return
    _park_current(separator)
    separator.model_instance = None
    separator._loaded_model_filename = None
    _free_cached_gpu_memory()


def _free_cached_gpu_memory() -> None:
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _compile_warm_up(separator) -> bool:
    """Run one silent chunk through a freshly loaded model so its compile happens now.

    The compile is triggered by the first chunk of real audio otherwise, so
    doing it while the user is still picking a file takes it off the job. The
    chunk has the shape demix will use, which is what the compile depends on;
    its output is thrown away.
    """
    instance = getattr(separator, "model_instance", None)
    if not getattr(instance, "is_torch_compiled", False) or not getattr(instance, "is_roformer", False):
        return False
    import contextlib

    import torch

    cfg = instance.model_data_cfgdict
    if getattr(instance, "override_model_segment_size", False):
        segment = instance.segment_size
    else:
        segment = cfg.inference.dim_t
    hop = getattr(cfg.model, "stft_hop_length", None) or cfg.audio.hop_length
    chunk = int(hop) * (int(segment) - 1)
    device = next(instance.model_run.parameters()).device
    part = torch.zeros((2, chunk), dtype=torch.float32, device=device)
    precision = getattr(separator, "effective_precision", None)
    if precision == "autocast" and device.type != "privateuseone":
        context = torch.autocast(device.type)
    else:
        context = contextlib.nullcontext()
    with torch.no_grad(), context:
        instance._run_roformer_model(part)
    return True


def warm_up(settings: "Settings | dict", log: "_LogFn | None" = None) -> list[str]:
    """Load (and compile) the models the next job with these settings will use.

    Called by a warm worker while the window is open and nothing is running.
    Every model ends up parked in RAM, so the card holds nothing for it while
    idle. Returns the friendly names that are now warm.
    """
    log = log or _noop_log
    settings = _merge_defaults(settings)
    if not settings.get("gpu", True):
        return []
    model = get_model(settings["model"])
    if not model or not is_loadable(model):
        return []
    try:
        import hyperace_support

        hyperace_support.install()
    except Exception:
        pass
    if settings.get("use_torch_compile") and not torch_compile_available()[0]:
        settings = {**settings, "use_torch_compile": False}
    pair, missing = blend_models() if settings.get("blend") else ([], [])
    if pair and not missing:
        wanted = [(m, None) for m in pair]
    elif settings.get("deep_clean") and not deep_clean_conflict(model, settings.get("stem")):
        members, vocal_models = _deep_clean_models(model, settings)
        wanted = [(m, None) for m in members + vocal_models]
    else:
        wanted = [(model, settings.get("stem") or None)]
    if settings.get("delimit") and delimit_model():
        wanted.insert(0, ({"file": delimit_model(), "friendly": "De-limiter"}, None))
    warm = []
    scratch = Path(tempfile.mkdtemp(prefix="uvr-glow-warm-"))
    try:
        separator = _make_separator(settings, scratch)
        _mark_gpu_first(separator, settings)
        for member, single_stem in wanted:
            if member.get("architecture") in ("hyperace", "segmental"):
                try:
                    import hyperace_support

                    if not hyperace_support.install():
                        continue
                except Exception:
                    continue
            separator.output_single_stem = single_stem
            if _pool_key(separator, member["file"]) in _POOL:
                warm.append(member["friendly"])
                continue
            started = time.perf_counter()
            _load_model(separator, member["file"], member.get("friendly"))
            _compile_warm_up(separator)
            _park_current(separator)
            separator.model_instance = None
            separator._loaded_model_filename = None
            warm.append(member["friendly"])
            log(f"Warmed {member['friendly']} in {time.perf_counter() - started:.1f} s")
    finally:
        import shutil

        shutil.rmtree(scratch, ignore_errors=True)
        _free_cached_gpu_memory()
    return warm


def _mark_gpu_first(separator, settings) -> None:
    """Tell _load_model whether models in this run get the step-aside pauses."""
    device = str(getattr(separator, "torch_device", ""))
    separator._uvr_glow_gpu_first = bool(settings.get("gpu_first")) and device.startswith("cuda")


def _read_stem(path: str | Path) -> "np.ndarray":
    import soundfile as sf

    wave, _ = sf.read(str(path), always_2d=True, dtype="float64")
    return wave.T


def _input_reference(input_path, separator, sr):
    """The mix the run started from, read straight off disk.

    The input file is the reference, not a sum of the output stems. The stems
    only add up to the input by accident: a single-target model writes its
    other half as `mix - target`, so they reconstruct the file the package
    already had in hand, and a two-output model's pair is close to it without
    being a partition of anything. Measured on three models, the stem sum
    matched the file to within 0.003% and the two produced the same glued
    result to seven decimal places, so reconstructing it bought nothing and
    cost a second stem existing at all.

    Reading the file is also the more honest reference. The package normalises
    the mix before inference and normalises each stem again on write, so when
    levelling is on the stems are the processed signal while the file is the
    raw one, and folding the raw mix back in is what the glue stage is for.

    Most recordings are 48k and the models run at 44.1k, so the file is
    resampled to the run's rate rather than refused. Reading a 48k file as
    though it were already 44.1k would play it 8.8% slow, a semitone and a half
    flat, and a fold at the wrong speed beats against the stem instead of
    sitting on it.
    """
    import soundfile as sf

    instance = getattr(separator, "model_instance", None)
    if int(getattr(instance, "pitch_shift", 0) or 0):
        return None, "a pitch shift means the file is not the signal the model heard"
    try:
        wave, file_rate = sf.read(str(input_path), always_2d=True, dtype="float64")
    except Exception as exc:
        return None, f"the input could not be read ({type(exc).__name__}: {exc})"
    wave = wave.T
    if int(file_rate) != int(sr):
        wave = _resample_reference(wave, int(file_rate), int(sr))
        if wave is None:
            return None, (
                f"the input is {int(file_rate)} Hz and the run is {int(sr)} Hz, "
                "and no clean conversion between them exists"
            )
    return wave, None


def _resample_reference(wave, file_rate, sr):
    """Bring the reference to the run's rate, or report that it cannot be done.

    A polyphase resample needs the two rates as a ratio of small integers, and
    every rate a recorder actually writes shares a factor with 44100 or 48000,
    so this covers real files. When the ratio is not rational in small terms
    the fallback is a windowed-sinc resample, which is slower but always works.
    """
    from fractions import Fraction

    import numpy as np
    from scipy import signal as sg

    ratio = Fraction(int(sr), int(file_rate)).limit_denominator(1000)
    up, down = ratio.numerator, ratio.denominator
    try:
        out = sg.resample_poly(wave, up, down, axis=-1)
    except (ValueError, MemoryError) as exc:
        LOG.info("Polyphase resample failed (%s: %s); trying windowed sinc", type(exc).__name__, exc)
        try:
            out = np.asarray(sg.resample(wave, int(sr), axis=-1))
        except (ValueError, MemoryError) as exc2:
            LOG.warning("Could not resample the reference (%s: %s)", type(exc2).__name__, exc2)
            return None
    # resample_poly rounds to a whole sample, and the fold is trimmed to the
    # stem's length downstream, so a sample of drift either way is harmless
    return np.ascontiguousarray(out)


def resample_to(wave, file_rate, sr) -> "np.ndarray | None":
    """A (channels, samples) waveform moved to another rate, or None.

    Public because the harness has to line a 48 kHz source up with the 44.1 kHz
    separation it is measuring before it can compare anything, and it should be
    the same conversion the chain uses on the input file rather than a second
    one written somewhere else.
    """
    if int(file_rate) == int(sr):
        import numpy as np

        return np.asarray(wave)
    return _resample_reference(wave, int(file_rate), int(sr))


def _reference_mix(produced, model, base_name, instrumental, output_dir):
    """Rebuild a mix out of one model's own two stems.

    Deep clean needs this and a single pass does not. It blends several models
    and throws the other members' vocals away, so there is no input file to
    read that matches what it is holding: the blend is its own thing and the
    closest thing to the mix it came from is the first member's two halves,
    which sum back to the input that member saw.

    Returns None when that member wrote only one half, or when its instrumental
    and its vocals are different lengths, because a reference of the wrong
    length is not a reference.
    """
    vocals_path = _pick_stem_path(produced, model, base_name, "vocals", output_dir)
    if vocals_path is None:
        return None
    vocals = _read_stem(vocals_path)
    n = min(instrumental.shape[1], vocals.shape[1])
    if n <= 0:
        return None
    return instrumental[:, :n] + vocals[:, :n]


def _tta_single_pass(separator, model, files, base_name, output_dir, log, input_path, sr, variant):
    """Test-time augmentation for the one-model path.

    The same trick deep clean does per member, applied to the only model a
    normal pass runs: average the estimate with the ones from the transformed
    copies of the input and write the average back over the stem, so the glue
    stage and the file list keep pointing at one file.
    """
    import numpy as np

    inst_path = _pick_stem_path(files, model, base_name, "instrumental", output_dir)
    if inst_path is None:
        log("Augmentation skipped, this model wrote no instrumental stem to average", "warn")
        return files
    direct = _read_stem(inst_path)
    work = Path(tempfile.mkdtemp(prefix="uvr-glow-tta-")).resolve()
    # Register it as scratch so the variant stems are written as float, not
    # rounded to the output format's bit depth before they are averaged.
    _SCRATCH_DIRS.add(work)
    try:
        averaged = _tta_average(
            separator, model, input_path, base_name, "instrumental", work, log, direct, variant
        )
        written = _write_final(
            separator, output_dir, inst_path.name, np.asarray(averaged).T, sr, log, input_path
        )
    finally:
        import shutil

        _SCRATCH_DIRS.discard(work)
        _point_separator_at(separator, output_dir, input_path)
        shutil.rmtree(work, ignore_errors=True)
    return [str(written) if Path(p).stem == inst_path.stem else p for p in files]


def _glue_single_pass(
    separator,
    files,
    model,
    base_name,
    output_dir,
    log,
    input_path,
    sr,
    mode=DEFAULT_GLUE_MODE,
    glue=True,
    loudness=False,
):
    """Run that same glue stage over a single pass's own instrumental.

    Deep clean blends several models, so the mix it folds back in is rebuilt
    from whichever member wrote both halves. A single pass has one model's work
    on disk and the file it came from, so the lookup is shorter here: glue the
    instrumental, write it back over itself, and hand the file list back with
    that entry swapped for whatever came out.

    The loudness match shares the same read and write rather than being a
    separate pass over the file, and it runs whether or not the fold does: the
    two stages are separate choices, and the file only wants writing once.
    """
    import numpy as np

    import refine

    inst_path = _pick_stem_path(files, model, base_name, "instrumental", output_dir)
    if inst_path is None:
        log("Glue skipped, this model wrote no instrumental stem to fold the mix into", "warn")
        return files
    instrumental = _read_stem(inst_path)
    reference = None
    reason = "no input file to fold back in"
    # Only the fold and the loudness match read the mix, so a run that asked for
    # neither (augmentation alone, with the fold and the match off) does not read
    # and resample the whole input file just to drop it.
    if input_path and (glue or loudness):
        reference, reason = _input_reference(input_path, separator, sr)

    finished = instrumental
    if glue:
        if reference is None:
            log(f"glue skipped, {reason}", "warn")
        else:
            finished = _glue_stage(instrumental, reference, sr, log, mode=mode)
    if loudness and reference is not None:
        finished, gain_db = refine.loudness_align(finished, reference, sr=sr)
        if gain_db:
            log(f"Loudness matched to the source ({gain_db:+.2f} dB)")
    finished, guard_db = refine.peak_guard(finished)
    if guard_db:
        log(f"Peak guard pulled the result {guard_db:+.2f} dB to keep it under full scale")
    if finished is instrumental and np.array_equal(finished, instrumental):
        return files
    written = _write_final(
        separator, output_dir, inst_path.name, np.asarray(finished).T, sr, log, input_path
    )
    # Same stem, possibly another extension if the package writer fell back to
    # WAV, so the list keeps pointing at the file that actually got glued.
    return [str(written) if Path(p).stem == inst_path.stem else p for p in files]


def _point_separator_at(separator, output_dir, input_path=None):
    """Aim the separator, and the model instance behind it, at one output folder.

    The package's writer resolves the filename against the instance's own copy
    of output_dir, so setting only the separator's leaves the instance aiming at
    whatever folder was last used. write_audio also looks the input up to report
    a duration, and the package clears that path the moment a separation
    finishes, so it has to be restored here or the write raises and the chosen
    format is silently lost.
    """
    separator.output_dir = str(output_dir)
    instance = getattr(separator, "model_instance", None)
    if instance is None:
        return
    if getattr(instance, "output_dir", None) is not None:
        instance.output_dir = str(output_dir)
    if input_path and not getattr(instance, "audio_file_path", None):
        instance.audio_file_path = str(input_path)


def _write_final(separator, output_dir, filename, samples_first, sr, log, input_path=None):
    """Write the finished stem with the package's own writer so FLAC/WAV/MP3
    are handled exactly as they are on a normal run."""
    instance = getattr(separator, "model_instance", None)
    if instance is None:
        # Say what actually happened. Raising inside the try below would be
        # caught by the WAV fallback and reported as a format problem.
        raise RuntimeError("no model instance to write with; the model never loaded")
    # Write under a temporary name in the same folder, then swap it in with one
    # rename: a Stop or crash mid-write leaves a stray partial file, never a
    # truncated result under the real name.
    partial = f"~partial-{os.getpid()}-{filename}"
    try:
        _point_separator_at(separator, output_dir, input_path)
        instance.write_audio(partial, samples_first)
        staged = Path(output_dir) / partial
        if staged.exists():
            written = Path(output_dir) / filename
            os.replace(staged, written)
            return written
        log(
            f"The writer reported {filename} but it is not in {output_dir}, writing WAV instead",
            "warn",
        )
    except Exception as exc:
        _discard(Path(output_dir) / partial)
        log(f"Writer fell back to WAV ({type(exc).__name__}: {exc})", "warn")
    import soundfile as sf

    fallback = Path(output_dir) / (Path(filename).stem + ".wav")
    staged = Path(output_dir) / f"~partial-{os.getpid()}-{fallback.name}"
    try:
        sf.write(str(staged), samples_first, sr)
        os.replace(staged, fallback)
    except Exception:
        _discard(staged)
        raise
    return fallback


def _discard(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _glue_stage(instrumental, reference, sr, log, prefix="", skip=None, mode=DEFAULT_GLUE_MODE):
    """Fold a little of the original mix back into the finished instrumental.

    The separation is subtractive, so the room and the low-mid body leave with
    the voice. This puts a few percent of the mix they came from back in, plus a
    gentle tilt. Both runs use it: deep clean hands over the blend, a single
    pass hands over the model's own instrumental, and neither has anything to
    fold back when no second stem was written, so it stands down rather than
    guessing.

    `mode` picks which fold, see GLUE_MODES: the default (Voice-safe) decides
    per bin whether the reference's delta is shaved body or a voice the model
    removed, Middle-safe folds only the sides and the low body and leaves the
    middle alone, and Everything folds the whole difference, which is the right
    answer only for a result that never had a voice subtracted from it.
    """
    import refine

    if reference is None:
        reason = skip or "no reference mix to fold back in"
        log(f"{prefix}glue skipped, {reason}", "warn")
        return instrumental
    fold = glue_mode(mode)
    glued = refine.restore_glue(
        instrumental,
        reference,
        sr=sr,
        gated=fold["key"] == "gated",
        center_safe=fold["key"] == "center",
    )
    added_db = refine.rms_retention_db(instrumental, glued)
    log(
        f"{prefix}glue on, {refine.GLUE_AMOUNT:.0%} of the mix folded back "
        f"({fold['label']}, {added_db:+.2f} dB energy)"
    )
    return glued


# The stem cache. Dev-only, and off unless UVR_GLOW_STEM_CACHE names a folder:
# it exists so a fullness experiment costs the DSP stages instead of another
# round of model passes, which is the difference between tuning this chain and
# guessing at it. Nothing in a normal run reads or writes it.
STEM_CACHE_ENV = "UVR_GLOW_STEM_CACHE"


def stem_cache_dir() -> Path | None:
    """Where cached model passes live, or None when caching is off."""
    raw = os.environ.get(STEM_CACHE_ENV, "").strip()
    if not raw:
        return None
    path = Path(raw)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return path


def _content_hash(path) -> str:
    """A hash of a file's contents.

    Content rather than modification time, because the interesting inputs here
    are temp files: the vocal probe and the cascade input are written fresh
    every run, so a timestamp would miss every time while the bytes are often
    identical.
    """
    import hashlib

    digest = hashlib.sha1()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return ""
    return digest.hexdigest()


def stem_cache_key(member, audio_path, base_name, variant="") -> str:
    """What makes this member's stems on this input the pass we already ran."""
    import hashlib

    model_path = MODELS_DIR / str((member or {}).get("file", ""))
    try:
        stat = model_path.stat()
        stamp = f"{stat.st_size}:{stat.st_mtime_ns}"
    except OSError:
        stamp = "missing"
    parts = [
        str((member or {}).get("file", "")),
        stamp,
        _content_hash(audio_path),
        str(base_name),
        str(variant),
        ",".join(sorted(str(s) for s in ((member or {}).get("stems") or []))),
    ]
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:20]


def _cache_restore(member, audio_path, base_name, variant, work, log):
    """Copy a cached pass's stems into the work folder, or return None.

    The stems come back under the names the pipeline already looks for, so
    everything downstream reads them exactly as it reads a live pass: the
    reference mix, the stem lookup and the glue stage cannot tell the
    difference, which is the point.
    """
    import shutil

    root = stem_cache_dir()
    if root is None:
        return None
    entry = root / stem_cache_key(member, audio_path, base_name, variant)
    if not entry.is_dir():
        return None
    names = sorted(p.name for p in entry.glob("*.wav"))
    if not names:
        return None
    try:
        for name in names:
            shutil.copyfile(entry / name, Path(work) / name)
    except OSError as exc:
        log(f"Deep clean: stem cache read failed ({type(exc).__name__}: {exc})", "warn")
        return None
    log(f"Deep clean: {member['friendly']} came from the stem cache")
    return names


class StemCacheMeta(TypedDict):
    """One cache entry's meta.json, as _cache_store writes it.

    bench_fullness replays a cache folder through read_stem_cache_meta, so the
    two ends agree on these five names.
    """

    model: str
    friendly: str
    input: str
    base_name: str
    variant: str


def read_stem_cache_meta(path: str | Path) -> StemCacheMeta | None:
    """Read one cache entry's meta.json, or None when there is nothing usable.

    A cache folder is disposable: a missing, unreadable or non-object entry is a
    miss rather than a failed run, so each of those reads as None and the caller
    skips it. Keys are left exactly as they were written, because the caller
    tests them with .get() and a filled-in default would read as a real value.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return cast(StemCacheMeta, data)


def _cache_store(member, audio_path, base_name, variant, work, produced, log):
    """Keep this pass's stems, as float WAV so the cache is format-independent."""
    import soundfile as sf

    root = stem_cache_dir()
    if root is None:
        return
    entry = root / stem_cache_key(member, audio_path, base_name, variant)
    try:
        entry.mkdir(parents=True, exist_ok=True)
        stored = 0
        for item in produced or []:
            path = Path(item)
            if not path.is_absolute():
                path = Path(work) / path.name
            if not path.exists():
                continue
            wave, rate = sf.read(str(path), always_2d=True, dtype="float32")
            sf.write(str(entry / (path.stem + ".wav")), wave, rate, subtype="FLOAT")
            stored += 1
        if stored:
            meta: StemCacheMeta = {
                "model": str(member.get("file", "")),
                "friendly": str(member.get("friendly", "")),
                "input": Path(audio_path).name,
                "base_name": str(base_name),
                "variant": str(variant),
            }
            (entry / "meta.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )
    except Exception as exc:
        log(f"Deep clean: could not cache this pass ({type(exc).__name__}: {exc})", "warn")


def _tta_pass(separator, member, audio_path, base_name, role, work, log, variant):
    """The model's estimate on one transformed copy of its input.

    Parity inversion is the trick the MDX-2023 winners wrote down and MSST ships
    as its default test-time augmentation: a model's estimate is close to odd in
    its input, so the run on the negated mix is close to the negation of the
    answer, and averaging the two cancels part of each run's error. The channel
    swap is the same argument about a stereo image that should not matter.
    Returns the estimate with the transformation undone, or None.
    """
    import numpy as np
    import soundfile as sf
    from scipy import signal

    work = Path(work)
    variant_dir = work / f"tta_{variant}"
    variant_dir.mkdir(parents=True, exist_ok=True)
    source = variant_dir / f"tta_{variant}_in.wav"
    wave, rate = sf.read(str(audio_path), always_2d=True, dtype="float64")
    if variant == "parity":
        sf.write(str(source), -wave, rate, subtype="FLOAT")
    elif variant == "swap":
        if wave.shape[1] < 2:
            return None
        sf.write(str(source), wave[:, ::-1], rate, subtype="FLOAT")
    elif variant == "offset":
        lead = np.zeros((int(rate * TTA_OFFSET_SECONDS), wave.shape[1]))
        sf.write(str(source), np.vstack([lead, wave]), rate, subtype="FLOAT")
    else:
        up, down = TTA_PITCH_RATIOS[variant]
        sf.write(str(source), signal.resample_poly(wave, up, down, axis=0), rate, subtype="FLOAT")

    # The instance keeps its own output folder, so aiming only the separator would
    # leave the stem somewhere the lookup below never checks.
    _point_separator_at(separator, variant_dir)
    produced = separator.separate(
        str(source), custom_output_names=_stem_names(member, base_name)
    )
    path = _pick_stem_path(produced, member, base_name, role, variant_dir)
    if path is None:
        log(
            f"Deep clean: {member['friendly']} returned no {role} stem on the "
            f"{variant} copy, keeping the plain estimate",
            "warn",
        )
        return None
    estimate = _read_stem(path)
    if variant == "parity":
        return -estimate
    if variant == "swap":
        return estimate[::-1, :]
    if variant == "offset":
        return estimate[:, int(_run_sample_rate(separator) * TTA_OFFSET_SECONDS) :]
    up, down = TTA_PITCH_RATIOS[variant]
    return signal.resample_poly(estimate, down, up, axis=1)


def _tta_average(separator, member, audio_path, base_name, role, work, log, direct, variant):
    """Average the direct estimate with the estimates from the transformed runs."""
    import numpy as np

    import refine

    estimates = [refine.as_channels_first(direct)]
    names = TTA_PASSES[variant]
    for index, name in enumerate(names, start=2):
        _mark_subrun(index, len(names) + 1, TTA_RUN_NAMES.get(name, name))
        estimate = _tta_pass(separator, member, audio_path, base_name, role, work, log, name)
        if estimate is not None:
            estimates.append(refine.as_channels_first(estimate))

    channels = estimates[0].shape[0]
    length = min(e.shape[1] for e in estimates)
    stack = [refine.match_channels(e[:, :length], channels) for e in estimates]
    if variant in TTA_KEEPS_FULLEST and len(stack) > 1:
        log(
            f"Deep clean: {member['friendly']} combined {len(stack)} passes "
            f"({member_tta(variant)['label']})"
        )
        return refine.combine_stems(stack, sr=_run_sample_rate(separator), mode="full", primary_weight=0.5)
    averaged = np.stack(stack).mean(axis=0)
    log(
        f"Deep clean: {member['friendly']} averaged {len(estimates)} passes "
        f"({member_tta(variant)['label']})"
    )
    return averaged


class _PassProgress:
    """Carries which step of how many alongside that step's own progress.

    Deep clean runs several models back to back and each one restarts its own
    progress at zero, so a bare percentage says nothing about how far along the
    run is. Each step owns one slice of the bar instead, so the bar climbs once
    across the whole run rather than sweeping 0 to 100 once per model. The
    activity line keeps the step's own percentage, because "pass 2/3 - 40%" is
    what says how long the model in front of you still has to run; the bar and
    its number carry the run as a whole.

    A step's slice is 1/count of the bar, which is the right answer when the
    steps are the same kind of work. It is the wrong answer when a run ends in
    something a fraction of the size of a model pass, so a step may bring its
    own `share` of the bar instead. A run that does that has to do it for every
    step, because a bar cut into equal pieces and a bar cut into unequal ones
    cannot both be described by one running offset.
    """

    def __init__(self, progress: _ProgressFn, activity: _ActivityFn) -> None:
        self._progress = progress
        self._activity = activity
        self.count = 1
        self.stage = "Separating"
        self.pass_index = 1
        self.pass_count = 1
        self._offset = 0.0
        self._size = 1.0
        self._consumed = 0.0
        self._shared = False
        # Test-time augmentation runs one model several times inside a single
        # pass. Without these the label and percentage went 0..100 once per
        # run, which looked like the pass starting over.
        self.sub_index = 1
        self.sub_count = 1
        self.sub_name = ""
        # The part of the bar everything below maps into. A pre-step takes the
        # first piece and hands the rest to the run that follows it.
        self._window = (0.0, 1.0)

    def window(self, low: float, high: float) -> None:
        self._window = (low, high)

    def subrun(self, index: int, count: int, name: str = "") -> None:
        self.sub_index = index
        self.sub_count = max(1, count)
        self.sub_name = name
        self.tick(0, 1)

    def start(
        self,
        index: int,
        count: int,
        stage: str = "Separating",
        pass_index: int | None = None,
        pass_count: int | None = None,
        share: float | None = None,
    ) -> None:
        self.count = count
        self.stage = stage
        self.sub_index = 1
        self.sub_count = 1
        self.sub_name = ""
        self.pass_index = index if pass_index is None else pass_index
        self.pass_count = count if pass_count is None else pass_count
        if share is None:
            if self._shared:
                raise ValueError("a run cannot mix shared and equal bar slices")
            self._offset = (index - 1) / count
            self._size = 1.0 / count
        else:
            self._shared = True
            # Steps arrive in order, so this one starts wherever the shares
            # handed out before it add up to. It then claims its own share, and
            # the running total is what the next step starts from.
            self._size = float(share)
            self._offset = self._consumed
            self._consumed = self._offset + self._size
        # Take this step's slice of the bar now instead of leaving it wherever
        # the last step put it: loading a model is work, and the bar should say
        # so rather than sitting still on the previous step's number.
        self._progress(round(self.fraction(0, 1) * 1000), 1000)
        self._activity(self.label())

    def own_fraction(self, done, total):
        """How far this one step is, 0..1."""
        run = max(0.0, min(1.0, float(done) / total)) if total else 0.0
        if self.sub_count <= 1:
            return run
        return ((self.sub_index - 1) + run) / self.sub_count

    def fraction(self, done, total):
        """How far the whole run is, 0..1, from one step's own progress."""
        low, high = self._window
        return low + (high - low) * self._run_fraction(done, total)

    def _run_fraction(self, done, total):
        if self.count <= 1 and not self._shared:
            return self.own_fraction(done, total)
        return self._offset + self._size * self.own_fraction(done, total)

    def tick(self, done, total):
        # A 0..1000 scale keeps the bar smooth without losing the fraction to
        # integer rounding in the worker's JSON.
        self._progress(round(self.fraction(done, total) * 1000), 1000)
        self._activity(self.label(done, total))

    def label(self, done=0, total=0):
        parts = [self.stage]
        if self.stage == "Separating" and self.pass_count > 1:
            parts.append(f"pass {self.pass_index}/{self.pass_count}")
        if self.sub_count > 1:
            run = f"run {self.sub_index}/{self.sub_count}"
            parts.append(f"{run} ({self.sub_name})" if self.sub_name else run)
        if total:
            parts.append(f"{round(self.own_fraction(done, total) * 100)}%")
        return " - ".join(parts)


def _stem_pass(separator, input_path, work, log):
    """Drums, bass and vocals from Demucs, or None, which only skips the stage.

    The result guides stem_restore rather than being mixed in, so one 4-stem model is
    enough. It is fetched on first use, and a machine that cannot reach it should still
    get its file.
    """
    folder = Path(work) / "stems"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        _point_separator_at(separator, folder)
        separator.output_single_stem = None
        _load_model(separator, STEM_MODEL, "Demucs")
        _point_separator_at(separator, folder)
        separator.separate(
            str(input_path),
            custom_output_names={name: f"shield_{name.lower()}" for name in ("Drums", "Bass", "Other", "Vocals")},
        )
        found = {
            name: _read_stem(next(folder.glob(f"shield_{name}.*")))
            for name in ("drums", "bass", "vocals")
        }
    except Exception as exc:
        log(f"Deep clean: stem protection skipped, Demucs failed: {exc}", "warn")
        return None
    return found


def _separate_member(separator, member, audio_path, base_name, role, work, log, tta="off"):
    """Run one group member and return its stem for the given side of the mix.

    Returns (stem, produced), or (None, produced) when the member wrote nothing
    for that role. produced is the separator's own return value, which the first
    instrumental pass needs in order to reconstruct the reference mix. The
    "nothing came back" log line lives here so both pass loops report it the
    same way.

    Two optional wrappers sit here rather than at the call sites, because both
    change what a "member pass" is and everything upstream should keep reading
    the same shapes: the stem cache, which serves a pass from disk instead of
    running the model, and test-time augmentation, which averages several runs
    of the same model. With augmentation on, the averaged stem replaces the
    plain one on disk, so the reference mix and the lookup below still see the
    pass they expect.
    """
    import soundfile as sf

    variant = member_tta(tta)["key"]
    cached = _cache_restore(member, audio_path, base_name, variant, work, log)
    if cached is not None:
        path = _pick_stem_path(cached, member, base_name, role, work)
        if path is not None:
            return _read_stem(path), cached

    separator.output_dir = str(work)
    separator.output_single_stem = None
    _load_model(separator, member["file"], member.get("friendly"))
    if variant != "off":
        _mark_subrun(1, len(TTA_PASSES[variant]) + 1, "normal")
    produced = separator.separate(
        str(audio_path), custom_output_names=_stem_names(member, base_name)
    )
    path = _pick_stem_path(produced, member, base_name, role, work)
    if path is None:
        log(f"Deep clean: {member['friendly']} produced no {role} stem, skipping it", "warn")
        return None, produced

    stem = _read_stem(path)
    if variant != "off":
        stem = _tta_average(
            separator, member, audio_path, base_name, role, work, log, stem, variant
        )
        averaged = Path(work) / (path.stem + ".wav")
        sf.write(str(averaged), stem.T, _run_sample_rate(separator), subtype="FLOAT")
        # The list keeps pointing at whatever actually came out, exactly as the
        # glue stage's own rewrite does, so the lookup and the reference mix
        # cannot end up reading the un-averaged pass.
        produced = [str(averaged) if Path(p).stem == path.stem else p for p in produced]

    _cache_store(member, audio_path, base_name, variant, work, produced, log)
    return stem, produced


def torch_compile_available() -> tuple[bool, str]:
    """Can torch.compile actually generate kernels in this environment?

    On Windows torch does not ship Triton, and inductor needs it to turn a traced
    graph into kernels. Without it Dynamo still traces each repeated block and
    only then gives up, so asking for compile did not merely fail to help: it
    measured 45% slower than eager on this machine (three passes over a 75 s
    excerpt: 309 s of pass time eager, 443 s with compile requested), because
    every model load paid a full trace before falling back.

    So the switch is refused rather than trusted when the environment cannot
    back it, and the reason goes in the log where a person can act on it.
    """
    try:
        import torch
    except ImportError as exc:
        return False, f"torch is not importable ({exc})"
    try:
        from packaging import version
    except ImportError:
        return False, "packaging is not installed, cannot verify the torch version"
    try:
        parsed = version.parse(torch.__version__.split("+")[0])
    except (AttributeError, ValueError) as exc:
        return False, (
            f"could not parse the torch version {torch.__version__!r} "
            f"({type(exc).__name__}: {exc})"
        )
    if parsed < version.parse("2.6"):
        return False, (
            "torch.compile needs torch 2.6 or newer "
            f"(found {torch.__version__})"
        )
    try:
        from torch.utils import _triton

        if not _triton.has_triton():
            return False, (
                "this torch has no Triton, and inductor needs it to generate kernels"
            )
    except (ImportError, AttributeError):
        try:
            import importlib.util

            if importlib.util.find_spec("triton") is None:
                return False, "Triton is not installed, and inductor needs it to generate kernels"
        except Exception as exc:
            return False, f"could not tell whether Triton is installed ({exc})"
    return True, ""


def _cascade_stage(separator, member, instrumental, sr, work, log, tta="off"):
    """Run the lead model over its own output and fold a quarter of it back.

    A mask removes the accompaniment's overtones along with the voice, and a
    second pass of the same model over the finished result re-synthesises them.
    Folding a quarter of that back moves the result toward the model's own
    manifold without letting the second pass overrule the first, and a second
    pass that came back near silent is treated as the fault it is.
    """
    import numpy as np
    import soundfile as sf

    import refine

    source = Path(work) / "cascade_in.wav"
    sf.write(str(source), np.asarray(instrumental).T, sr, subtype="FLOAT")
    try:
        again, _ = _separate_member(
            separator, member, source, "cascade", "instrumental", work, log, tta=tta
        )
    except Exception as exc:
        log(
            f"Deep clean: cascade pass failed ({type(exc).__name__}: {exc}), "
            "keeping the blend as it stands",
            "warn",
        )
        return instrumental
    if again is None:
        log("Deep clean: cascade pass returned no instrumental, keeping the blend", "warn")
        return instrumental

    current = refine.as_channels_first(instrumental)
    again = refine.match_channels(again[:, : current.shape[1]], current.shape[0])
    n = min(current.shape[1], again.shape[1])
    current, again = current[:, :n], again[:, :n]
    level_now = float(np.sqrt(np.mean(np.square(current)) + 1e-12))
    if float(np.sqrt(np.mean(np.square(again)) + 1e-12)) < CASCADE_MIN_ENERGY_RATIO * level_now:
        log("Deep clean: cascade pass came back nearly silent, keeping the blend", "warn")
        return instrumental

    folded = (1.0 - CASCADE_FOLD_AMOUNT) * current + CASCADE_FOLD_AMOUNT * again
    after = float(np.sqrt(np.mean(np.square(folded)) + 1e-12))
    log(
        f"Deep clean: cascade pass folded back at {CASCADE_FOLD_AMOUNT:.0%} "
        f"({20.0 * np.log10(after / level_now):+.2f} dB energy)"
    )
    return folded


def _deep_clean_groups(model, seats, sweep_on, order=()):
    """The full instrumental group and the vocal group a deep clean would run.

    One listing feeds both groups: each call re-reads every model's config and
    re-stats its checkpoint, and the two groups have to agree about what is on
    disk anyway.
    """
    available = list_models()
    vocal_models = vocal_group(models=available, seats=seats) if sweep_on else []
    group = instrumental_group(
        model,
        models=available,
        vocal_files=[m["file"] for m in vocal_models],
        seats=seats,
        order=ensemble_order(order),
    )
    return group, vocal_models


def _deep_clean_models(model, settings):
    """The models a deep clean with these settings loads, in the order it loads them."""
    group, vocal_models = _deep_clean_groups(
        model,
        settings.get("deux_seats"),
        bool(settings.get("vocal_sweep")),
        settings.get("ensemble_order"),
    )
    return group[: ensemble_member_cap(settings.get("ensemble_members"))], vocal_models


def _deep_clean_run(separator, model, input_path, output_dir, base_name, settings, log, reporter, started):
    """Blend the instrumental models, fold in what the vocal models can add,
    subtract what they still hear, then fold a little of the original mix back.

    The blend is a phase-coherent, lead-weighted combine leaned on the chosen
    model ("full" is the soft-max, "blend" the mean), and the subtraction is set
    by the cleanup preset, so the run aims at fullness rather than at a
    separation score. Everything lands in a temp folder until the final write,
    so a failure here leaves the output directory untouched and the caller can
    fall back.

    The fullness chain, in the order it runs:

        complement  the vocal models' other half, read off the mix itself, is an
                    instrumental estimate nothing else in this pass produced
        blend       the members' magnitudes combined onto the lead's phase
        sweep       what a vocal model still hears, subtracted with a soft mask
        cascade     an optional second pass of the lead model over the result
        glue        a fold of the original mix, gated per bin
        loudness    the level matched to the file the run started from

    Every stage is optional, every one of them says what it did, and the run
    finishes by measuring what it removed per band and how much of the mix's
    instrumental content survived. A run's log is the record of which chain
    produced the file and what it cost.
    """
    import shutil

    import numpy as np
    import soundfile as sf

    import refine

    sr = _run_sample_rate(separator)
    work = Path(tempfile.mkdtemp(prefix="uvr-glow-deepclean-"))
    scratch_root = work.resolve()
    _SCRATCH_DIRS.add(scratch_root)
    # The caller falls back to a normal pass if this raises, so hand the
    # separator back pointing where it started.
    original_output_dir = separator.output_dir
    original_single_stem = separator.output_single_stem
    residual = None
    try:
        preset = cleanup_preset(settings.get("cleanup_preset"))
        combined = combine_mode(settings.get("combine_mode"))
        resolution = combine_resolution(settings.get("combine_resolution"))
        fold = glue_mode(settings.get("glue_mode"))
        tta = member_tta(settings.get("member_tta"))
        # Raw, not resolved: the two group functions each resolve it themselves,
        # and handing them a resolved lookup would have them resolve it twice and
        # quietly fall back to the default on the second pass.
        seats = settings.get("deux_seats")
        cap = ensemble_member_cap(settings.get("ensemble_members"))
        hole_fill = bool(settings.get("hole_fill"))
        lowrank_fill = bool(settings.get("hole_fill_lowrank"))
        loudness_on = bool(settings.get("loudness_align"))
        cascade_on = bool(settings.get("cascade_fold"))
        sweep_on = bool(settings.get("vocal_sweep"))
        complement_wanted = bool(settings.get("complement_member"))
        repetition_on = bool(settings.get("repetition_fill"))
        stems_on = bool(settings.get("stem_restore"))

        log(
            f"Deep clean: preset {preset['label']}, combine {combined['label']} "
            f"({combined['phrase']}), {resolution['label'].lower()} resolution, "
            "primary model keeps its phase"
        )

        # The vocal group is the sweep's pass. The complement member rides on it
        # rather than asking for one of its own, because each vocal model is
        # another full pass over the track and nobody wants to pay for that
        # twice. Who runs has to be decided before the plan can be announced.
        group, vocal_models = _deep_clean_groups(
            model, seats, sweep_on, settings.get("ensemble_order")
        )
        complement = complement_wanted and bool(vocal_models)
        if not group:
            raise RuntimeError("no instrumental-capable model available")
        members = group[:cap]

        chain = []
        if hole_fill:
            chain.append("hole fill" + (" + low rank" if lowrank_fill else ""))
        if settings.get("glue"):
            chain.append(f"{fold['label'].lower()} glue")
        if complement:
            chain.append("complement member")
        if stems_on:
            chain.append("stem protection")
        if repetition_on:
            chain.append("repetition fill")
        if cascade_on:
            chain.append("cascade pass")
        if tta["key"] != "off":
            chain.append(f"TTA {tta['label'].lower()}")
        if loudness_on:
            chain.append("loudness match")
        log("Deep clean: fullness chain: " + (", ".join(chain) if chain else "none"))
        if complement_wanted and not sweep_on:
            log(
                "Deep clean: the complement member rides on the vocal pass, which "
                "the vocal sweep turns on; not used this run",
                "warn",
            )
        if len(group) > len(members):
            skipped = ", ".join(m["friendly"] for m in group[len(members) :])
            log(f"Deep clean: group capped at {len(members)} models, skipped {skipped}", "warn")
        log(
            f"Deep clean: {len(members)} model(s) in the group: "
            + ", ".join(m["friendly"] for m in members)
        )
        if vocal_models:
            log("Deep clean: vocal side: " + ", ".join(m["friendly"] for m in vocal_models))
        elif sweep_on:
            log("Deep clean: no vocals model available, keeping the blend as-is", "warn")

        instrumental_passes = len(members)
        vocal_passes = len(vocal_models)
        total_passes = instrumental_passes + vocal_passes
        # The steps in the order they actually run, each owning a slice of the
        # bar so it never sits at 100% while work is still going.
        steps = (
            instrumental_passes
            + 1
            + vocal_passes
            + (1 if complement else 0)
            + (1 if cascade_on else 0)
            + (1 if stems_on else 0)
            + (1 if repetition_on else 0)
            + 1
        )
        step = 0

        stems = []
        reference = None
        for position, member in enumerate(members, start=1):
            step += 1
            reporter.start(step, steps, pass_index=position, pass_count=total_passes)
            stem, produced = _separate_member(
                separator, member, input_path, base_name, "instrumental", work, log,
                tta=tta["key"],
            )
            if stem is None:
                continue
            if reference is None and settings.get("glue"):
                # Whichever pass writes both halves reconstructs the input, so
                # the first one that does is kept as the glue reference. It is
                # captured before the blend, so the glue stage folds back the
                # real mix rather than a model's idea of it.
                reference = _reference_mix(produced, member, base_name, stem, work)
            stems.append(stem)
            log(f"Deep clean: {member['friendly']} contributed an instrumental")

        if not stems:
            raise RuntimeError("no instrumental stem came back from any group member")

        step += 1
        reporter.start(step, steps, stage="Combining" if len(stems) > 1 else "Finishing")
        if len(stems) > 1:
            weight = lead_weight(members[0])
            log(
                f"Deep clean: aligning and combining {len(stems)} stems "
                f"({combined['phrase']}, {members[0]['friendly']} at {weight:.0%}, "
                "primary phase preserved)"
            )
            instrumental = refine.combine_stems(
                stems,
                sr=sr,
                mode=combined["key"],
                primary_weight=weight,
                resolution=resolution["key"],
                progress=reporter.tick,
            )
        else:
            instrumental = stems[0]

        residuals = []
        complements = []
        if vocal_models:
            # What the vocal models read. On the mix, one pass answers both
            # questions at once: what is still singing, and what the mix holds
            # that the instrumental models did not. On the blend, the residual
            # describes the signal the mask is actually applied to, which is the
            # older and more conservative pairing.
            if complement:
                source = input_path
                vox_base = f"{base_name}_voxmix"
            else:
                source = work / "deepclean_probe.wav"
                # Float32 WAV keeps the blend's full dynamic range and avoids
                # clipping or 16-bit quantisation before the models inspect it.
                sf.write(str(source), instrumental.T, sr, subtype="FLOAT")
                vox_base = "deepclean_probe"
            log(
                f"Deep clean: hunting leftover vocals with {len(vocal_models)} model(s) "
                f"reading the {'input mix' if complement else 'blend'}"
            )

            for offset, member in enumerate(vocal_models, start=1):
                step += 1
                reporter.start(
                    step,
                    steps,
                    pass_index=instrumental_passes + offset,
                    pass_count=total_passes,
                )
                found, produced = _separate_member(
                    separator, member, source, vox_base, "vocals", work, log, tta=tta["key"]
                )
                if found is not None:
                    residuals.append(found)
                    log(f"Deep clean: {member['friendly']} contributed a residual vocal estimate")
                if not complement:
                    continue
                path = _pick_stem_path(produced, member, vox_base, "instrumental", work)
                if path is None:
                    continue
                complements.append(_read_stem(path))
                log(
                    f"Deep clean: {member['friendly']} contributed a "
                    "mix-sourced instrumental"
                )

        if complement and complements:
            # The soft-max only raises a bin where the complement is genuinely
            # louder than the blend, so what the models missed comes back and
            # what they already had is left alone. The bleed the complement
            # carries is what the sweep below is for.
            step += 1
            reporter.start(step, steps, stage="Combining")
            log(
                f"Deep clean: folding {len(complements)} mix-sourced instrumental(s) "
                "into the blend"
            )
            instrumental = refine.combine_stems(
                [instrumental] + complements,
                sr=sr,
                mode=combined["key"],
                primary_weight=lead_weight(members[0]),
                resolution=resolution["key"],
            )
        elif complement:
            log(
                "Deep clean: no mix-sourced instrumental came back, keeping the blend as-is",
                "warn",
            )

        if residuals:
            if len(residuals) > 1:
                # Vote, do not average. Every member answered the same
                # question about the same bins, so they are compared bin by
                # bin and only what they all agree is vocal gets removed.
                log(
                    f"Deep clean: {len(residuals)} vocal models voting, "
                    "removing only what they all agree on"
                )
                residual = refine.combine_residuals(residuals, sr=sr)
            else:
                residual = residuals[0]

            if float(np.sqrt(np.mean(residual ** 2))) < NOISE_FLOOR_RMS:
                # Subtracting a silent residual would report a "-100 dB loss"
                # that reads like a disaster while doing nothing at all. The
                # estimate is kept anyway: a vocal model that heard nothing is
                # the strongest form of the proxy meter's premise, not the
                # absence of it.
                log("Deep clean: the vocal models found no leftover vocals to remove")
            else:
                cleaned, _ = refine.soft_mask_subtract(
                    instrumental,
                    residual,
                    sr=sr,
                    alpha=preset["alpha"],
                    power=preset["power"],
                    floor=preset["floor"],
                    keep_low_hz=preset["keep_low_hz"],
                    max_loss_db=preset["max_loss_db"],
                    add_back=preset["add_back"],
                    hole_fill=hole_fill,
                    lowrank=lowrank_fill,
                )
                summary = refine.cleanup_summary(instrumental, cleaned, residual)
                fullness = refine.fullness_metrics(instrumental, cleaned, sr=sr)
                log(
                    "Deep clean: residual vocals reduced by "
                    f"{abs(summary['residual_suppression_db'])} dB, "
                    f"music kept: {fullness['rms_ret_db']} dB overall, "
                    f"{fullness['low_ret_db']} dB lows, {fullness['crest_db']} dB crest"
                )
                instrumental = cleaned
        elif vocal_models:
            log("Deep clean: no vocal stem came back, keeping the blend as-is", "warn")

        if cascade_on:
            step += 1
            reporter.start(step, steps, stage="Refining")
            instrumental = _cascade_stage(
                separator, members[0], instrumental, sr, work, log, tta["key"]
            )

        mix, mix_reason = _input_reference(input_path, separator, sr)

        if stems_on:
            step += 1
            reporter.start(step, steps, stage="Protecting")
            found = _stem_pass(separator, input_path, work, log) if mix is not None else None
            if found is not None:
                instrumental, added_db = refine.stem_restore(
                    instrumental, found["drums"] + found["bass"], found["vocals"], mix, sr=sr
                )
                log(f"Deep clean: stem protection restored drums and bass at {added_db} dB")
            elif mix is None:
                log(f"Deep clean: stem protection skipped, {mix_reason}", "warn")

        # The final write goes through a model instance. Demucs leaves its own behind,
        # a failed load leaves none, and a fully cached run never made one, and none of
        # those should cost a finished run its file.
        if stems_on or getattr(separator, "model_instance", None) is None:
            _load_model(separator, members[0]["file"], members[0].get("friendly"))

        if repetition_on:
            step += 1
            reporter.start(step, steps, stage="Refining")
            if mix is not None:
                instrumental, repeat = refine.repetition_fill(instrumental, mix, sr=sr)
                log(
                    f"Deep clean: repetition fill found repeats across "
                    f"{repeat['repeating']:.0%} of the track, added {repeat['added_db']} dB"
                )
            else:
                log(f"Deep clean: repetition fill skipped, {mix_reason}", "warn")

        # The finishing takes the last slice, after everything that could still
        # change the signal, so the bar only reaches the top once the file is out.
        step += 1
        reporter.start(step, steps, stage="Finishing")

        if settings.get("glue"):
            instrumental = _glue_stage(
                instrumental,
                reference,
                sr,
                log,
                prefix="Deep clean: ",
                skip="the lead pass left no reference mix to fold back in",
                mode=fold["key"],
            )

        if loudness_on and mix is not None:
            instrumental, gain_db = refine.loudness_align(instrumental, mix, sr=sr)
            if gain_db:
                log(f"Deep clean: loudness matched to the source ({gain_db:+.2f} dB)")
        elif loudness_on:
            log(f"Deep clean: loudness match skipped, {mix_reason}", "warn")

        instrumental, guard_db = refine.peak_guard(instrumental)
        if guard_db:
            log(
                f"Deep clean: peak guard pulled the result {guard_db:+.2f} dB to keep "
                "it under full scale"
            )

        if mix is not None:
            profile = refine.band_removal_profile(mix, instrumental, sr=sr)
            log(
                "Deep clean: band change vs the source (dB): "
                + " / ".join(
                    f"{label} {db:+.1f}"
                    for label, db in zip(profile["labels"], profile["db"])
                )
            )
            if residual is not None:
                # The proxy meter: fullness measured only over the cells where
                # the vocal estimate hears nothing, which are the cells the mix
                # can stand in for the truth on. The coverage is how much of the
                # spectrogram that left, and the two read together or not at all.
                proxy = refine.fullness_proxy(mix, instrumental, residual, sr=sr)
                source = "the mix" if complement else "the blend"
                log(
                    f"Deep clean: fullness vs the source, proxy over "
                    f"{proxy['coverage']:.0%} of the spectrogram "
                    f"(vocal estimate from {source}): {proxy['fullness']}"
                )

        # Deep clean only ever makes an instrumental, so the name says so
        # whatever the lead model is called.
        filename = f"Instrumental_{base_name}.{str(settings['output_format']).lower()}"
        written = _write_final(
            separator, output_dir, filename, np.asarray(instrumental).T, sr, log, input_path
        )
        # Only now is the run actually finished, so only now does the bar fill.
        reporter.tick(1, 1)

        elapsed = time.time() - started
        log(f"Done in {elapsed:.1f}s")
        return {
            "files": [str(written)],
            "output_dir": str(output_dir),
            "elapsed": round(elapsed, 1),
            "device": str(getattr(separator, "torch_device", None)),
        }
    finally:
        separator.output_dir = original_output_dir
        separator.output_single_stem = original_single_stem
        # The model instance keeps its own copy of output_dir, so it has to be
        # pointed back at the real folder. Otherwise the next pass writes into
        # the temp dir that is about to be deleted, and the run looks like it
        # produced nothing.
        _point_separator_at(separator, original_output_dir)
        _SCRATCH_DIRS.discard(scratch_root)
        shutil.rmtree(work, ignore_errors=True)


def _mime_for_image(data):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:3] == b"GIF":
        return "image/gif"
    if data[:4] == b"\x00\x00\x00\x20" or data[4:8] == b"ftyp":
        return "image/avif"
    return "image/jpeg"


def _cover_art(audio, tags):
    """Album art bytes from whichever container this file happens to use."""
    pictures = getattr(audio, "pictures", None)
    if pictures:
        return bytes(pictures[0].data)
    if tags:
        for getter in (lambda: tags.getall("APIC"), lambda: tags.get("covr")):
            try:
                found = getter()
            except (AttributeError, KeyError, TypeError):
                continue
            if found:
                # an ID3 frame wraps the picture; an MP4 cover is the bytes itself
                return bytes(getattr(found[0], "data", found[0]))
    return None


# The tags a run carries from the input onto every stem it writes. Each field
# lists the names it travels under: the easy name mutagen normalises to, then
# the raw ID3 frames a WAV or AIFF falls back to, because mutagen has no easy
# wrapper for those and their tags come back as TIT2 rather than title.
TAG_FIELDS: dict[str, tuple[str, ...]] = {
    "title": ("title", "TIT2"),
    "artist": ("artist", "TPE1"),
    "album": ("album", "TALB"),
    "albumartist": ("albumartist", "TPE2"),
    "date": ("date", "TDRC", "TYER"),
    "genre": ("genre", "TCON"),
    "tracknumber": ("tracknumber", "TRCK"),
    "discnumber": ("discnumber", "TPOS"),
    "composer": ("composer", "TCOM"),
    "copyright": ("copyright", "TCOP"),
    "comment": ("comment", "COMM"),
}

# The ID3 frames the MP3 and WAV writers build. The FLAC writer converts the
# same canonical names to their Vorbis spelling, see _write_metadata.
_ID3_FRAMES = {
    "title": "TIT2",
    "artist": "TPE1",
    "album": "TALB",
    "albumartist": "TPE2",
    "date": "TDRC",
    "genre": "TCON",
    "tracknumber": "TRCK",
    "discnumber": "TPOS",
    "composer": "TCOM",
    "copyright": "TCOP",
}


def _tag_value(tags, names):
    """The first non-empty value under any of the given names, as a string.

    The easy interface hands back a list, an ID3 frame stringifies to its text,
    and a container that does not carry the field raises or returns None, so all
    three are flattened here rather than at each call site.
    """
    for name in names:
        try:
            value = tags.get(name)
        except (KeyError, ValueError, TypeError, AttributeError):
            continue
        if not value:
            continue
        if isinstance(value, list):
            value = value[0] if value else ""
        text = str(value).strip()
        if text:
            return text
    return ""


def read_metadata(source: str | Path) -> dict[str, str]:
    """The tags of the file a run started from, keyed by canonical field name."""
    import mutagen

    try:
        audio = mutagen.File(str(source), easy=True)
    except (OSError, mutagen.MutagenError) as exc:
        # "No tags" and "could not open it" both leave the stem untagged, which
        # is why the second one gets named instead of passing as the first.
        LOG.warning(
            "Could not read the tags of %s (%s: %s)", source, type(exc).__name__, exc
        )
        return {}
    if audio is None:
        return {}
    tags = getattr(audio, "tags", None)
    if not tags:
        return {}
    fields = {}
    for field, names in TAG_FIELDS.items():
        value = _tag_value(tags, names)
        if value:
            fields[field] = value
    return fields


def _read_cover_art(source):
    """Album art bytes off the input, read un-easy so APIC and covr resolve."""
    import mutagen

    try:
        audio = mutagen.File(str(source))
    except (OSError, mutagen.MutagenError) as exc:
        LOG.warning(
            "Could not read the cover art of %s (%s: %s)",
            source,
            type(exc).__name__,
            exc,
        )
        return None
    if audio is None:
        return None
    return _cover_art(audio, getattr(audio, "tags", None))


def _write_flac_metadata(path, fields, art):
    from mutagen.flac import FLAC, Picture

    audio = FLAC(str(path))
    for field, value in fields.items():
        audio[field.upper()] = [value]
    if art:
        picture = Picture()
        picture.type = 3
        picture.mime = _mime_for_image(art)
        picture.data = art
        audio.add_picture(picture)
    audio.save()


def _write_id3_metadata(path, fields, art):
    """Tag an MP3 or a WAV. WAV keeps its ID3 inside the RIFF chunk, so it needs
    the container object to save rather than a bare ID3 appended to the file."""
    from mutagen import id3

    suffix = Path(path).suffix.lower()
    if suffix == ".wav":
        from mutagen.wave import WAVE

        audio = WAVE(str(path))
        if audio.tags is None:
            audio.add_tags()
        tags = audio.tags
        close = audio.save
    else:
        try:
            tags = id3.ID3(str(path))
        except id3.ID3NoHeaderError:
            tags = id3.ID3()

        def close() -> None:
            tags.save(str(path))

    for field, value in fields.items():
        if field == "comment":
            tags.add(id3.COMM(encoding=3, lang="eng", desc="", text=value))
            continue
        frame = _ID3_FRAMES.get(field)
        if frame:
            tags.add(getattr(id3, frame)(encoding=3, text=value))
    if art:
        tags.add(
            id3.APIC(encoding=3, mime=_mime_for_image(art), type=3, desc="", data=art)
        )
    close()


def _write_metadata(path, fields, art):
    """Write the canonical fields and art onto one finished stem."""
    suffix = Path(path).suffix.lower()
    if suffix == ".flac":
        _write_flac_metadata(path, fields, art)
        return
    if suffix in (".mp3", ".wav"):
        _write_id3_metadata(path, fields, art)
        return
    raise ValueError(f"no metadata writer for {suffix or 'this file'}")


def copy_metadata(source, files, log: _LogFn | None = None) -> None:
    """Carry the source file's tags and cover art onto every stem a run wrote.

    A separation writes brand new files, so without this each stem lands with no
    artist, album or artwork and shows up as an anonymous track next to the file
    it came from. Best effort: a format mutagen cannot tag, or a source with
    nothing to copy, is reported and skipped rather than failing a run that has
    already produced good audio.
    """
    log = log or _noop_log
    targets = [Path(item) for item in files or [] if Path(item).is_file()]
    if not targets:
        return
    fields = read_metadata(source)
    art = _read_cover_art(source)
    if not fields and not art:
        return
    written = []
    for target in targets:
        try:
            _write_metadata(target, fields, art)
            written.append(target.name)
        except Exception as exc:
            log(
                f"Metadata not copied to {target.name} ({type(exc).__name__}: {exc})",
                "warn",
            )
    if written:
        pieces = []
        if fields:
            pieces.append(f"{len(fields)} tag(s)")
        if art:
            pieces.append("cover art")
        log(f"Kept the source metadata on {len(written)} stem(s): {', '.join(pieces)}")


def probe_audio(path: str | Path) -> TrackInfo:
    result = {
        "path": str(path),
        "name": Path(path).name,
        "title": Path(path).stem,
        "artist": "",
        "album": "",
        "duration": 0.0,
        "art": None,
    }
    # Outside the try, because the except clause names mutagen.MutagenError and
    # the module has to be bound before the read starts.
    import mutagen

    try:
        audio = mutagen.File(path)
        if audio is None:
            return result
        if getattr(audio, "info", None) is not None:
            result["duration"] = float(getattr(audio.info, "length", 0.0) or 0.0)
        tags = getattr(audio, "tags", None)

        result["title"] = _tag_value(tags, TAG_FIELDS["title"]) or result["title"]
        result["artist"] = _tag_value(tags, TAG_FIELDS["artist"]) or _tag_value(
            tags, TAG_FIELDS["albumartist"]
        )
        result["album"] = _tag_value(tags, TAG_FIELDS["album"])

        art = _cover_art(audio, tags)
        if art:
            encoded = base64.b64encode(art).decode("ascii")
            result["art"] = f"data:{_mime_for_image(art)};base64,{encoded}"
    except (OSError, mutagen.MutagenError) as exc:
        # A file that is missing, locked or not audio at all still has to give
        # the sheet something to show. Anything else going wrong in here is a
        # bug, and it should not hide behind an empty-looking track.
        LOG.warning("Could not read %s (%s: %s)", path, type(exc).__name__, exc)
        return result
    return result


# Long enough that a run or a bench still using its folder is never swept.
STALE_WORK_AGE = 3600


def sweep_stale_work() -> None:
    """Delete scratch folders left by runs that never reached their own cleanup.

    Stop force-kills the worker, so its finally block never runs and a deep clean
    leaves hundreds of MB in the temp folder.
    """
    import shutil

    now = time.time()
    root = Path(tempfile.gettempdir())
    for pattern in ("uvr-glow-deepclean-*", "uvr-glow-tta-*", "uvr-glow-bench-*", "uvr-glow-warm-*",
                    "uvr-glow-blend-*", "uvr-glow-delimit-*"):
        for folder in root.glob(pattern):
            try:
                if now - folder.stat().st_mtime > STALE_WORK_AGE:
                    shutil.rmtree(folder, ignore_errors=True)
            except OSError:
                continue


def hide_child_consoles() -> bool:
    """Stop child processes from opening a console, and stealing focus with it.

    uvr-glow runs windowless, but the libraries underneath do not ask for that:
    pydub spawns ffmpeg for every stem it writes (seven bare subprocess.Popen
    call sites, none of them passing any window flags) and audio_separator runs
    ffmpeg once more to report its version. Because the app itself has no
    console, each of those children gets a brand new one, and Windows gives a
    new console the foreground. A single deep-clean run writes around ten stems,
    so the result is a steady stream of windows grabbing focus.

    Patching each caller would miss the next one. subprocess.Popen is the single
    point they all pass through, so the flag goes on there.
    """
    if os.name != "nt":
        return False
    import subprocess

    if getattr(subprocess.Popen.__init__, "_uvr_hidden_console", False):
        return True

    original_init = subprocess.Popen.__init__

    def patched_init(self, *args, **kwargs) -> None:
        flags = kwargs.get("creationflags", 0)
        # CREATE_NEW_CONSOLE and DETACHED_PROCESS are the caller asking for a
        # console on purpose, so leave those alone.
        detached = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        if flags & detached:
            return original_init(self, *args, **kwargs)
        kwargs["creationflags"] = flags | subprocess.CREATE_NO_WINDOW
        return original_init(self, *args, **kwargs)

    patched_init._uvr_hidden_console = True
    patched_init.__wrapped__ = original_init
    subprocess.Popen.__init__ = patched_init
    return True


def _progress_aware_tqdm(callback: _ProgressFn):
    import io

    from tqdm import tqdm as real_tqdm

    class ReportingTqdm(real_tqdm):
        def __init__(self, *args, **kwargs) -> None:
            kwargs["file"] = io.StringIO()
            kwargs.setdefault("mininterval", 0.4)
            super().__init__(*args, **kwargs)
            self._report_total = int(self.total or 0)
            self._report_count = 0
            callback(0, self._report_total)

        def update(self, n=1):
            self._report_count += n
            callback(self._report_count, self._report_total)
            return super().update(n)

        def display(self, *args, **kwargs) -> None:
            return None

    return ReportingTqdm


# How far below full scale the de-limiter hears the song, and how many windows
# overlap over each moment. Its output can rise above full scale, because giving
# the peaks back is its whole job, so it needs the room.
DELIMIT_INPUT_DB = -12.0
DELIMIT_OVERLAP = 4
# Its config leaves out the window length the package looks for, so it is given
# here: 5 seconds, in steps of the model's 512-sample hop.
DELIMIT_SEGMENT = 431
DELIMIT_BAR_SHARE = 0.12


def _delimit_input(separator, model_file, input_path, base_name, work, log):
    """Undo the mastering limiter on the song and return the new file to separate.

    The result keeps its restored peaks by coming down in level as a whole: one
    gain for the entire song, so nothing is squashed again.
    """
    import numpy as np
    import soundfile as sf

    sr = _run_sample_rate(separator)
    wave, reason = _input_reference(input_path, separator, sr)
    if wave is None:
        raise RuntimeError(f"De-limiter: {reason}")
    gain = 10.0 ** (DELIMIT_INPUT_DB / 20.0)
    quiet = Path(work) / "delimit_in.wav"
    sf.write(str(quiet), (wave * gain).T, sr, subtype="FLOAT")

    output_dir, single_stem = separator.output_dir, separator.output_single_stem
    try:
        separator.output_dir = str(work)
        separator.output_single_stem = None
        _load_model(separator, model_file, "De-limiter")
        _point_separator_at(separator, work)
        instance = separator.model_instance
        instance.overlap = DELIMIT_OVERLAP
        instance.pitch_shift = 0
        instance.override_model_segment_size = True
        instance.segment_size = DELIMIT_SEGMENT
        produced = separator.separate(
            str(quiet), custom_output_names={"Delimit": "delimit_out", "Other": "delimit_rest"}
        )
        path = next((Path(work) / Path(p).name for p in produced or [] if Path(p).stem == "delimit_out"), None)
        if path is None:
            raise RuntimeError("De-limiter: the model wrote no result")
        out = _read_stem(path) / gain
    finally:
        separator.output_dir = output_dir
        separator.output_single_stem = single_stem

    if not np.isfinite(out).all():
        raise RuntimeError("De-limiter: the model returned broken audio")
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    drop_db = 0.0
    if peak > 0.98:
        drop_db = 20.0 * np.log10(0.98 / peak)
        out = out * (0.98 / peak)
    result = Path(work) / f"{base_name}.wav"
    sf.write(str(result), out.T, sr, subtype="FLOAT")
    room = f", whole song {drop_db:+.1f} dB to make room for them" if drop_db else ""
    log(f"De-limiter: peaks restored{room}")
    return result


# How loud the copy the Blend models hear may peak (-12 dB).
BLEND_PEAK = 0.25


def _blend_run(separator, members, input_path, output_dir, base_name, settings, stem, log, reporter, started):
    """Average the two best instrumental models and write what was asked for.

    The vocals side, when wanted, is the song minus the averaged instrumental,
    so the two add back up to the song before each file is levelled.

    member_tta is left out on purpose. Measured 2026-12-22 on three songs, the
    offset pass doubled the time and changed nothing: SDR equal to two decimals,
    fullness and bleedless within 0.1.
    """
    import shutil

    import numpy as np

    import soundfile as sf

    import refine

    sr = _run_sample_rate(separator)
    role = stem_role(stem) if stem else None
    work = Path(tempfile.mkdtemp(prefix="uvr-glow-blend-")).resolve()
    _SCRATCH_DIRS.add(work)
    original_single_stem = separator.output_single_stem
    try:
        stems = []
        # The package turns any stem that peaks over full scale down on its own,
        # by a different amount for each model, and then the song no longer
        # equals instrumental plus vocals. So the models hear a quieter copy and
        # their answers are turned back up.
        source, gain = input_path, 1.0
        mix, reason = _input_reference(input_path, separator, sr)
        if mix is not None:
            peak = float(np.max(np.abs(mix))) if mix.size else 0.0
            if peak > BLEND_PEAK:
                gain = BLEND_PEAK / peak
                source = work / "blend_input.wav"
                sf.write(str(source), np.asarray(mix).T * gain, sr, subtype="FLOAT")
        share = (1.0 - FINISHING_SHARE) / len(members)
        for index, member in enumerate(members, start=1):
            reporter.start(index, len(members) + 1, pass_index=index, pass_count=len(members), share=share)
            log(f"Blend: {member['friendly']}")
            wave, _ = _separate_member(
                separator, member, source, base_name, "instrumental", work, log
            )
            if wave is None:
                raise RuntimeError(f"Blend: {member['friendly']} wrote no instrumental")
            stems.append(refine.as_channels_first(wave) / gain)

        reporter.start(
            len(members) + 1, len(members) + 1, stage="Finishing",
            pass_index=1, pass_count=1, share=FINISHING_SHARE,
        )
        length = min(w.shape[1] for w in stems)
        channels = stems[0].shape[0]
        instrumental = np.mean([refine.match_channels(w[:, :length], channels) for w in stems], axis=0)
        if mix is not None:
            mix = refine.match_channels(mix, channels)

        results = []
        if role != "vocals":
            finished = instrumental
            if settings.get("loudness_align") and mix is not None:
                finished, gain_db = refine.loudness_align(finished, mix, sr=sr)
                if gain_db:
                    log(f"Loudness matched to the source ({gain_db:+.2f} dB)")
            results.append(("Instrumental", finished))
        if role != "instrumental":
            if mix is None and role == "vocals":
                raise RuntimeError(f"Blend cannot make the vocals: {reason}")
            if mix is None:
                log(f"Vocals skipped, {reason}", "warn")
            else:
                n = min(length, mix.shape[1])
                results.append(("Vocals", mix[:, :n] - instrumental[:, :n]))

        files = []
        extension = str(settings["output_format"]).lower()
        for name, wave in results:
            wave, guard_db = refine.peak_guard(wave)
            if guard_db:
                log(f"Peak guard pulled the {name.lower()} {guard_db:+.2f} dB to keep it under full scale")
            written = _write_final(
                separator, output_dir, f"{name}_{base_name}.{extension}",
                np.asarray(wave).T, sr, log, input_path,
            )
            files.append(str(written))
        reporter.tick(1, 1)
    finally:
        separator.output_single_stem = original_single_stem
        _point_separator_at(separator, output_dir)
        _SCRATCH_DIRS.discard(work)
        shutil.rmtree(work, ignore_errors=True)

    elapsed = time.time() - started
    log(f"Done in {elapsed:.1f}s")
    return {
        "files": files,
        "output_dir": str(output_dir),
        "elapsed": round(elapsed, 1),
        "device": str(getattr(separator, "torch_device", None)),
    }


def run_separation(
    job: SeparationJob,
    log: _LogFn | None = None,
    progress: _ProgressFn | None = None,
    activity: _ActivityFn | None = None,
) -> SeparationResult:
    """One job, start to finish. The scratch folder only fills when the
    de-limiter runs, and it goes away however the job ends."""
    import shutil

    scratch: list[Path] = []
    try:
        return _run_separation(job, log, progress, activity, scratch)
    finally:
        for folder in scratch:
            _SCRATCH_DIRS.discard(folder)
            shutil.rmtree(folder, ignore_errors=True)


def _run_separation(
    job: SeparationJob,
    log: _LogFn | None,
    progress: _ProgressFn | None,
    activity: _ActivityFn | None,
    scratch: list[Path],
) -> SeparationResult:
    log = log or _noop_log
    progress = progress or _noop_progress
    activity = activity or _noop_activity

    reporter = _PassProgress(progress, activity)
    global _ACTIVE_REPORTER
    _ACTIVE_REPORTER = reporter

    settings = _merge_defaults(job.get("settings"))

    pair: list[ModelInfo] = []
    if settings.get("blend"):
        pair, missing = blend_models()
        if missing:
            raise RuntimeError(
                "Blend needs two models and cannot find " + " or ".join(missing)
                + ". Put its files in the models folder, or pick One model instead."
            )

    wanted_model = pair[0]["file"] if pair else job.get("model") or settings["model"]
    model = pair[0] if pair else get_model(wanted_model)
    if not model:
        raise RuntimeError(
            "No model found. Put a model's .ckpt and its .yaml in the models folder."
        )
    if wanted_model and model["file"] != wanted_model:
        log(
            f"The chosen model ({wanted_model}) is not in the models folder any more; "
            f"using {model['friendly']} instead",
            "warn",
        )
    if not is_loadable(model):
        raise RuntimeError(
            f"{model['friendly']} cannot run here: it {model['unsupported_reason']}. "
            "The file itself is fine, so re-downloading it changes nothing."
        )

    input_path = job.get("input")
    if not input_path or not Path(input_path).exists():
        raise RuntimeError("Input file not found")

    output_dir = Path(job.get("output_dir") or settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    if not settings.get("gpu", True):
        # Windows drops a variable set to "", and torch then still sees the card.
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        log("GPU disabled, running on CPU")

    # Progress reporting reaches into a private module and swaps its tqdm class.
    # If a future audio_separator renames that module or stops importing tqdm
    # there, the run must still work: log it and carry on without live progress.
    try:
        import audio_separator.separator.architectures.mdxc_separator as mdxc_module

        mdxc_module.tqdm = _progress_aware_tqdm(reporter.tick)
    except Exception as exc:
        log(f"Live progress unavailable ({type(exc).__name__}: {exc}); separation still runs.", "warn")

    # Installed for every run, not only when the chosen model needs it: deep
    # clean loads the other group members too, and any of them can be HyperACE.
    # install() only swaps which class the loader imports, and the choice is made
    # per checkpoint at load time.
    hyperace_ready = False
    try:
        import hyperace_support

        hyperace_ready = hyperace_support.install()
        if not hyperace_ready:
            log(
                "HyperACE support unavailable "
                f"({hyperace_support.last_error() or 'a required piece is missing'})",
                "warn",
            )
    except Exception as exc:
        log(f"HyperACE support unavailable ({type(exc).__name__}: {exc})", "warn")

    if model.get("architecture") in ("hyperace", "segmental"):
        if not hyperace_ready:
            raise RuntimeError(
                f"{model['friendly']} needs the HyperACE architecture, which could not be installed"
            )
        log(f"HyperACE architecture enabled for {model['friendly']}")

    stem_choice = job.get("stem") or settings.get("stem")
    override_segment = bool(settings.get("override_segment"))
    base_name = Path(input_path).stem

    log("Model: " + " + ".join(m["friendly"] for m in pair or [model]))
    log(f"Input: {Path(input_path).name}")
    if override_segment:
        log(f"Segment {settings['segment_size']} (overridden) / overlap {settings['overlap']} / {settings['output_format']}")
    else:
        log(f"Segment: model default / overlap {settings['overlap']} / {settings['output_format']}")

    started = time.time()
    # The bar is the only thing on screen while torch and the checkpoints load.
    # Name the stage and leave the bar where the UI parked it: an empty track
    # with the shimmer running, rather than a placeholder width that read as
    # progress nobody had made.
    activity("Loading")
    compile_ok, compile_reason = (True, "")
    if settings.get("use_torch_compile"):
        compile_ok, compile_reason = torch_compile_available()
        if not compile_ok:
            log(
                "Triton speed-up unavailable, running at normal speed (sound not affected): "
                f"{compile_reason}",
                "warn",
            )
            settings = {**settings, "use_torch_compile": False}
    separator = _make_separator(settings, output_dir, stem_choice)
    global LAST_SEPARATOR
    LAST_SEPARATOR = separator

    device = getattr(separator, "torch_device", None)
    log(f"Device: {device}")
    _mark_gpu_first(separator, settings)
    if settings.get("gpu_first") and str(device).startswith("cuda"):
        import gpushare

        if gpushare.claim():
            log("GPU first: ahead of background GPU work, stepping aside for the desktop")

    song_path = input_path
    if settings.get("delimit"):
        delimiter = delimit_model()
        if delimiter is None:
            log("De-limiter skipped, its model is not in the models folder", "warn")
        else:
            folder = Path(tempfile.mkdtemp(prefix="uvr-glow-delimit-")).resolve()
            scratch.append(folder)
            _SCRATCH_DIRS.add(folder)
            reporter.window(0.0, DELIMIT_BAR_SHARE)
            reporter.start(1, 1, stage="De-limiting")
            input_path = str(_delimit_input(separator, delimiter, input_path, base_name, folder, log))
            reporter.window(DELIMIT_BAR_SHARE, 1.0)

    if pair:
        result = _blend_run(
            separator, pair, input_path, output_dir, base_name, settings, stem_choice, log, reporter, started
        )
        copy_metadata(song_path, result["files"], log)
        return result

    conflict = deep_clean_conflict(model, stem_choice) if settings.get("deep_clean") else None
    if conflict:
        log(f"Deep clean skipped: {conflict}, and deep clean only makes an instrumental. "
            "Running a normal pass instead.", "warn")
    deep_attempted = bool(settings.get("deep_clean") and not conflict)
    if deep_attempted:
        lead = str((model or {}).get("friendly") or (model or {}).get("file") or "")
        if model and model.get("file") not in {m.get("file") for m in _deep_clean_models(model, settings)[0]}:
            log(f"{lead} does not take part in this deep clean's instrumental blend. "
                "Turn deep clean off to hear that model on its own.", "warn")
        if not stem_choice:
            log("Deep clean only makes the instrumental. Turn it off to get the vocals file too.")
        try:
            result = _deep_clean_run(
                separator, model, input_path, output_dir, base_name, settings, log, reporter, started
            )
            copy_metadata(song_path, result.get("files"), log)
            return result
        except Exception as exc:
            if is_accelerator_fault(exc):
                # The context is gone, so the normal pass below could only fail
                # the same way, one line per model, and finish by blaming the
                # model file. Stop here and let the worker say what happened.
                raise AcceleratorFault("stopped during deep clean") from exc
            if is_out_of_memory(exc):
                # Recoverable, and a single model is the right response, so the
                # fallback still runs. Say why the plan changed.
                log(
                    "Deep clean ran the GPU out of memory; retrying as a single "
                    "model pass, which needs far less of it",
                    "error",
                )
            else:
                log(
                    f"Deep clean failed ({type(exc).__name__}: {exc}); falling back to "
                    "a normal pass. The result is one model, not the blend.",
                    "error",
                )
            # Deep clean had already cut the bar into pass-sized slices and the
            # normal pass does not claim them, so hand the whole bar back before
            # it starts, or the run finishes with the bar stuck partway.
            reporter.start(1, 1, stage="Separating", pass_index=1, pass_count=1)

    log("Loading weights")
    # force_reload only after a failed deep-clean attempt, which can leave an
    # instance built against a temp folder. A plain run gets the parked copy
    # the warm worker already compiled, instead of loading it from disk again.
    _load_model(separator, model["file"], model.get("friendly"), force_reload=deep_attempted)
    log(f"Precision: {separator.effective_precision}")
    if settings.get("use_torch_compile"):
        # The package logs the per-model verdict itself ("Using regional
        # torch.compile for ..." or why it declined), so this line only has to
        # say what was asked for and what it costs the first time.
        log(
            "Torch compile on: each model pays a compile on its first load and "
            "later runs reuse the cache; the package says if it cannot use it"
        )
    log("Separating")
    # The fold-back and the write happen after the model returns, so a bar that
    # reached the top when separation ended would be claiming work that was
    # still outstanding. The model takes the bar up to 95% and the finishing gets
    # the rest, which is roughly the share of the run it really is; if the
    # finishing ever outlasts that slice the bar waits at 95% rather than lying.
    # Still a single pass, so the headline keeps reporting pass 1 of 1.
    fold = glue_mode(settings.get("glue_mode"))
    tta = member_tta(settings.get("member_tta"))
    glued_run = bool(settings.get("glue"))
    loudness_run = bool(settings.get("loudness_align"))
    # Anything that runs the finishing step has to have claimed its slice of the
    # bar before the model starts. A share step begins wherever the shares handed
    # out before it ended, so the finishing step on its own starts from zero: the
    # bar would fill during separation and then drop to 0% for work that was
    # always going to happen.
    finishing_run = glued_run or loudness_run or tta["key"] != "off"
    if tta["key"] != "off":
        log(f"Test-time augmentation on ({tta['label']}): {tta['phrase']}")
    if finishing_run:
        reporter.start(
            1, 2, stage="Separating", pass_index=1, pass_count=1, share=1.0 - FINISHING_SHARE
        )
    outputs = separator.separate(str(input_path), custom_output_names=_stem_names(model, base_name))

    files = []
    missing = []
    for item in outputs or []:
        path = Path(item)
        if not path.is_absolute():
            path = output_dir / path.name
        if path.exists():
            files.append(str(path))
        else:
            missing.append(path.name)

    if missing:
        # A stem the package said it wrote but that is not on disk. Returning
        # [] here would hand the caller a finished run that produced nothing,
        # and the UI would show a green Done over an empty folder. Say which
        # files are missing so the run can be reported as the failure it is.
        raise RuntimeError(
            "the separation reported "
            f"{len(missing)} stem(s) that are not in {output_dir}: {', '.join(missing)}"
        )

    if finishing_run:
        # Only reached after the model has returned, so entering the step at its
        # own offset lands exactly where separation left the bar: no jump back.
        reporter.start(
            2, 2, stage="Finishing", pass_index=1, pass_count=1, share=FINISHING_SHARE
        )
        sr = _run_sample_rate(separator)
        if tta["key"] != "off":
            files = _tta_single_pass(
                separator, model, files, base_name, output_dir, log, input_path, sr, tta["key"]
            )
        files = _glue_single_pass(
            separator,
            files,
            model,
            base_name,
            output_dir,
            log,
            input_path,
            sr,
            mode=fold["key"],
            glue=glued_run,
            loudness=loudness_run,
        )
        reporter.tick(1, 1)

    copy_metadata(song_path, files, log)

    elapsed = time.time() - started
    log(f"Done in {elapsed:.1f}s")
    return {"files": files, "output_dir": str(output_dir), "elapsed": round(elapsed, 1), "device": str(device)}
