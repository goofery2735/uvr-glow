import json
import logging
import queue
import re
import sys
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nothrottle

nothrottle.opt_out()

import engine

_STATE_DICT_KEY = re.compile(r'Unexpected key\(s\) in state_dict: "([^"]+)"')


def friendly_error(exc: Exception) -> str:
    """Replace recovery advice that cannot work with something that can.

    Two cases get rewritten. A state_dict mismatch means the checkpoint carries
    a head this build does not implement, and audio_separator's advice for that
    is to delete the file and re-download it, which never helps and costs a long
    download. A GPU fault is not about the model at all, and its own advice is
    repeated three times in the raw message.
    """
    if engine.is_accelerator_fault(exc):
        return (
            "The GPU faulted and cannot be used again in this run: "
            f"{engine.accelerator_fault_reason(exc)}. That is the card or its driver, "
            "not the model file, so re-downloading the model will not help. Restart "
            "the app before trying again. If it keeps happening, turn Autocast off, "
            "or turn GPU off to run on the CPU."
        )
    if engine.is_out_of_memory(exc):
        return (
            "The GPU ran out of memory. The model file is fine and does not need "
            "re-downloading. Close anything else using the card, lower Overlap, or "
            "turn GPU off to run on the CPU."
        )
    message = f"{type(exc).__name__}: {exc}"
    if "Unexpected key(s) in state_dict" not in message:
        return message
    match = _STATE_DICT_KEY.search(message)
    first = match.group(1) if match else ""
    head = first.split(".")[0] if first else "extra"
    return (
        f"This checkpoint carries {head!r} weights that the installed audio-separator "
        "does not implement, so it cannot load here. The file is intact, and "
        "re-downloading it will not change that."
    )


def _level_of(record: logging.LogRecord) -> engine.EventLevel:
    if record.levelno >= logging.ERROR:
        return "error"
    if record.levelno >= logging.WARNING:
        return "warn"
    return "info"


TRITON_NOTE = (
    "Triton speed-up is not working right now, so this model runs at normal speed. "
    "The sound is not affected."
)
# A Triton failure can carry a compiler dump hundreds of lines long; the first
# part says what went wrong, the rest would bury the run's own log.
COMPILE_WARNING_MAX_CHARS = 600


class JsonLineHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self._triton_noted = False

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:
            # Fall back to the unformatted message rather than dropping the line.
            # This handler is the worker's only channel to the window; stderr
            # only reaches worker-stderr.log, which nobody watches live.
            message = str(getattr(record, "msg", ""))
        if not message:
            return
        compile_trouble = record.levelno >= logging.WARNING and "torch.compile" in message
        if compile_trouble and len(message) > COMPILE_WARNING_MAX_CHARS:
            message = message[:COMPILE_WARNING_MAX_CHARS].rstrip() + " ..."
        emit(engine.log_event(message, _level_of(record)))
        # The package's own wording ("regional torch.compile ...") never names
        # Triton, so add one plain line per run saying what it means.
        if compile_trouble and not self._triton_noted:
            self._triton_noted = True
            emit(engine.log_event(TRITON_NOTE, "warn"))


def emit(payload: engine.BridgeEvent) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _log_event(text: str, level: engine.EventLevel = "info") -> None:
    emit(engine.log_event(text, level))


def main() -> int:
    # Before anything can spawn a child: every ffmpeg and ffprobe call this run
    # makes would otherwise open a console window and take focus with it.
    engine.hide_child_consoles()

    if len(sys.argv) >= 2 and sys.argv[1] == "--serve":
        return serve()

    if len(sys.argv) < 2:
        emit({"type": "error", "message": "No job payload"})
        return 2

    try:
        job: engine.SeparationJob = cast(engine.SeparationJob, json.loads(sys.argv[1]))
    except Exception as exc:
        emit({"type": "error", "message": f"Bad job payload: {exc}"})
        return 2

    return 0 if run_job(job) else 1


def _install_log_handler() -> None:
    root = logging.getLogger()
    root.handlers = [JsonLineHandler()]
    root.setLevel(logging.INFO)

    for name in ("audio_separator", "audio_separator.separator", "audio_separator.separator.separator"):
        child = logging.getLogger(name)
        child.handlers = []
        child.propagate = True


def run_job(job: engine.SeparationJob) -> bool:
    """One separation, reported as JSON lines. True when it finished."""
    # A fresh handler per job, so the one-line Triton note is said once per job.
    _install_log_handler()
    try:
        result = engine.run_separation(job, log=_log_event, progress=progress, activity=activity)
    except Exception as exc:
        emit({"type": "error", "message": friendly_error(exc)})
        return False
    finally:
        import gpushare

        gpushare.release()

    emit({"type": "done", **result})
    return True


# A warm worker that has had nothing to do for this long exits, which hands
# back everything it still holds: the CUDA context (a few hundred MB of VRAM)
# and the parked models in RAM. The next job then starts cold, as before.
IDLE_EXIT_SECONDS = 10 * 60


def _read_commands(source, inbox: "queue.Queue[dict | None]") -> None:
    """Feed command lines to the main loop. None means the app has gone."""
    for raw in source:
        line = raw.strip()
        if not line:
            continue
        try:
            command = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(command, dict):
            inbox.put(command)
    inbox.put(None)


def _next_command(inbox: "queue.Queue[dict | None]", timeout: float) -> "dict | None | str":
    """The next thing worth doing: a job first, else only the newest warm-up.

    Returns "idle" when nothing arrived in time and None when the app is gone.
    """
    try:
        first = inbox.get(timeout=timeout)
    except queue.Empty:
        return "idle"
    pending = [first]
    while True:
        try:
            pending.append(inbox.get_nowait())
        except queue.Empty:
            break
    if None in pending:
        jobs = [c for c in pending[: pending.index(None)] if c.get("cmd") == "job"]
        return jobs[0] if jobs else None
    jobs = [c for c in pending if c.get("cmd") == "job"]
    if jobs:
        # Anything after the first job goes back in line, in order.
        for later in pending[pending.index(jobs[0]) + 1 :]:
            inbox.put(later)
        return jobs[0]
    return pending[-1]


def _refresh_std_input() -> None:
    """Point Windows' own standard input at whatever descriptor 0 is now.

    os.dup2 only does this for console programs. The app runs pythonw.exe, so
    Windows kept the number of the handle dup2 had closed. Windows reuses those
    numbers, and starting ffmpeg copies whatever sits there, so jobs failed now
    and then with "WinError 50" or "WinError 6", depending on what had it.
    """
    if sys.platform != "win32":
        return
    import ctypes
    import msvcrt

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.SetStdHandle.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    std_input = 0xFFFFFFF6  # STD_INPUT_HANDLE, -10
    if not kernel32.SetStdHandle(std_input, msvcrt.get_osfhandle(0)):
        raise ctypes.WinError(ctypes.get_last_error())


def serve() -> int:
    """Stay up between jobs, with the models parked in RAM.

    The app starts this when its window opens and sends it one JSON command per
    line on stdin: {"cmd": "warm", "settings": {...}} loads and compiles the
    models those settings will use, {"cmd": "job", "job": {...}} runs one
    separation exactly as the one-shot worker would. A job begins with a
    {"type": "begin"} line so the app knows which output belongs to it. The
    worker exits when the app closes its end, after IDLE_EXIT_SECONDS with
    nothing to do, and after any failed job (a fresh process is the safe place
    to start again from).
    """
    import os
    import threading

    # The commands come in on a pipe that a thread sits waiting on. On Windows
    # a pipe opened for plain (synchronous) reads is locked while that read is
    # pending, and every child process this worker starts (ffmpeg probes, the
    # package's checks) inherits standard input by duplicating that handle, so
    # the first one hung forever. Measured: a worker started by the app never
    # got past its first log line. So the pipe moves to a private copy that no
    # child sees, and standard input becomes the null device.
    private = os.dup(0)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    _refresh_std_input()
    commands = open(private, "r", encoding="utf-8", errors="replace", closefd=True)

    engine.enable_model_pool(True)
    _install_log_handler()
    inbox: "queue.Queue[dict | None]" = queue.Queue()
    threading.Thread(target=_read_commands, args=(commands, inbox), daemon=True).start()
    while True:
        command = _next_command(inbox, IDLE_EXIT_SECONDS)
        if command is None or command == "idle":
            return 0
        if command.get("cmd") == "warm":
            try:
                names = engine.warm_up(command.get("settings") or engine.load_settings(), log=_log_event)
            except Exception as exc:
                # Stay up: a job may already be queued behind this warm-up, and
                # it loads its own models anyway. If the same model is really
                # broken, the job's own load fails with the real reason.
                emit({"type": "warm", "ok": False, "message": friendly_error(exc)})
                continue
            emit({"type": "warm", "ok": True, "models": names})
        elif command.get("cmd") == "job":
            emit({"type": "begin"})
            finished = run_job(cast(engine.SeparationJob, command.get("job") or {}))
            engine.park_models(engine.LAST_SEPARATOR)
            engine.LAST_SEPARATOR = None
            if not finished:
                return 1


def progress(done: int, total: int) -> None:
    emit({"type": "progress", "done": int(done), "total": int(total)})


def activity(text: str) -> None:
    # deep clean's "pass 2/5" headline; the progress bar alone cannot say how far
    # along a multi-model run is
    emit({"type": "activity", "text": str(text)})


if __name__ == "__main__":
    sys.exit(main())
