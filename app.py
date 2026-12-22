import json
import logging
import mimetypes
import os
import secrets
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, TypedDict, cast

import webview

import nothrottle

nothrottle.opt_out()

import engine

APP_DIR = Path(__file__).resolve().parent
UI_FILE = APP_DIR / "ui" / "index.html"
WORKER = APP_DIR / "worker.py"

# What the window pushes into the interface. Each shape is a different set of
# keys, so they are separate types rather than one optional-key bag.
class OkResult(TypedDict):
    ok: bool


class ErrorResult(TypedDict):
    error: str


class CancelledResult(TypedDict):
    cancelled: bool


class TrackResult(TypedDict):
    track: engine.TrackInfo


class PathResult(TypedDict):
    path: str


class SettingsResult(TypedDict):
    settings: engine.Settings


class StateResult(TypedDict):
    models: list[engine.ModelInfo]
    settings: engine.Settings
    track: engine.TrackInfo | None
    blend_missing: list[str]
    delimit_ready: bool


class RunnerState(TypedDict):
    proc: subprocess.Popen[str] | None
    stopping: bool
    done: bool
    label: str
    # Warm worker only: the job has said "begin", so its lines are the job's.
    live: bool
    # Warm worker only: the job, kept so it can be handed to a fresh worker if
    # the warm one went away before it ever started the job.
    payload: str | None


class PlayerTrack(TypedDict):
    path: str
    name: str
    url: str


class PlayerResult(TypedDict):
    tracks: list[PlayerTrack]


def hide_console() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes

        handle = ctypes.windll.kernel32.GetConsoleWindow()
        if handle:
            ctypes.windll.user32.ShowWindow(handle, 0)
    except (OSError, AttributeError) as exc:
        # Nothing sensible to show the user here, but a silent failure means a
        # console window keeps stealing focus with no way to diagnose it.
        print(f"could not hide the console: {exc}", file=sys.stderr)


WINDOW: webview.Window | None = None
LOCK = threading.Lock()
RUNNER: RunnerState = {
    "proc": None, "stopping": False, "done": False, "label": "Separation", "live": False, "payload": None,
}
# The warm worker (worker.py --serve), whether it is running a job or waiting
# for one. It keeps torch imported and the models parked in RAM between jobs,
# which takes about 27 s of loading and compiling off every job after the first.
WARM: dict[str, subprocess.Popen[str] | None] = {"proc": None}
SPAWN_LOCK = threading.Lock()

CREATE_NO_WINDOW = 0x08000000
AUDIO_EXTENSIONS = frozenset(
    {"flac", "wav", "mp3", "m4a", "aac", "ogg", "opus", "aiff", "aif", "wma", "alac"}
)
AUDIO_TYPES = (
    "Audio (" + ";".join(f"*.{ext}" for ext in sorted(AUDIO_EXTENSIONS)) + ")",
    "All files (*.*)",
)


def push(payload: engine.BridgeEvent) -> None:
    if WINDOW is None:
        return
    try:
        WINDOW.evaluate_js(f"window.uvrGlowEvent({json.dumps(payload)})")
    except Exception as exc:
        # The bridge is a real boundary, so the guard stays. Leave a trace: this
        # is the app's only channel to the interface, and a dead window would
        # otherwise swallow every completion and error message with no sign.
        print(f"could not reach the window: {exc}", file=sys.stderr)


def push_log(text: str, level: engine.EventLevel = "info") -> None:
    """The one place a log message is wrapped, so the envelope is built once."""
    push(engine.log_event(text, level))


def _reader(proc: subprocess.Popen[str], serve: bool = False) -> None:
    for raw in proc.stdout:
        line = (raw or "").strip()
        if not line:
            continue
        if serve and not _warm_line(proc, line):
            continue
        if not line.startswith("{"):
            # Not one of ours: the engine wrote to stdout directly.
            push_log(line)
            continue
        try:
            payload: Any = json.loads(line)
        except json.JSONDecodeError:
            payload = None
        if not isinstance(payload, dict) or payload.get("type") not in engine.BRIDGE_EVENT_TYPES:
            push_log(line)
            continue
        if payload.get("type") in ("done", "error"):
            # An error the engine reported itself counts as reported: the exit
            # code that follows must not report the same failure a second time.
            with LOCK:
                if RUNNER["proc"] is proc:
                    RUNNER["done"] = True
        if serve and payload.get("type") in ("done", "error"):
            # The job is over but the worker stays up for the next one.
            with LOCK:
                _clear_runner()
        push(cast(engine.BridgeEvent, payload))

    code = proc.wait()
    with LOCK:
        if WARM["proc"] is proc:
            WARM["proc"] = None
        if RUNNER["proc"] is not proc:
            # A warm worker that timed out idle, or closed after its job ended.
            return
        stopping = RUNNER["stopping"]
        finished = RUNNER["done"]
        label = RUNNER["label"]
        never_began = serve and not RUNNER["live"]
        payload_text = RUNNER["payload"]
        _clear_runner()
    if stopping:
        push({"type": "stopped"})
    elif serve and never_began and payload_text and code == 0:
        # The warm worker went idle-out at the very moment the job arrived.
        # Nothing ran, so hand the same job to a fresh one.
        result = _run_on_warm(payload_text)
        if "error" in result:
            push_log(str(result["error"]), "error")
            push({"type": "error", "message": f"{label} failed"})
    elif not finished and code != 0:
        push_log(f"Engine exited with code {code}", "error")
        push({"type": "error", "message": f"{label} failed"})


def _clear_runner() -> None:
    RUNNER["proc"] = None
    RUNNER["stopping"] = False
    RUNNER["done"] = False
    RUNNER["live"] = False
    RUNNER["payload"] = None


def _warm_line(proc: subprocess.Popen[str], line: str) -> bool:
    """Should this line from the warm worker reach the window?

    Only a running job's lines do. Warm-up chatter between jobs would fill the
    activity log with model loads nobody asked to watch.
    """
    if line.startswith("{"):
        try:
            event = json.loads(line)
            kind = event.get("type")
        except (json.JSONDecodeError, AttributeError):
            event, kind = {}, None
        if kind == "warm" and not event.get("ok", True):
            # Say why, so a job that then fails has its cause on screen.
            push_log(f"Warm-up failed: {event.get('message') or 'no reason given'}", "warn")
            return False
        if kind == "begin":
            with LOCK:
                if RUNNER["proc"] is proc:
                    RUNNER["live"] = True
            return False
        if kind == "warm":
            return False
    with LOCK:
        return RUNNER["proc"] is proc and RUNNER["live"]


# The player decodes whole files with Web Audio, which needs them over HTTP:
# the page cannot read arbitrary disk paths. This server listens on loopback
# only and answers only for files the window was handed a token for, so it is
# not a general file server for anything else on the machine.
AUDIO_TOKENS: dict[str, Path] = {}
AUDIO_PORT = 0


class _AudioHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        token = self.path.lstrip("/").split("?", 1)[0]
        target = AUDIO_TOKENS.get(token)
        if target is None or not target.is_file():
            self.send_error(404)
            return
        size = target.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(size))
        # The page is a file:// document fetching from http://127.0.0.1, so
        # Web Audio needs this to read the bytes. The random token is the guard.
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        with open(target, "rb") as fh:
            while chunk := fh.read(1 << 20):
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return

    def log_message(self, *args: Any) -> None:
        pass


def start_audio_server() -> None:
    global AUDIO_PORT
    server = ThreadingHTTPServer(("127.0.0.1", 0), _AudioHandler)
    server.daemon_threads = True
    AUDIO_PORT = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()


AUDIO_TOKEN_LIMIT = 200


def audio_url(path: Path) -> str:
    token = secrets.token_urlsafe(16)
    with LOCK:
        AUDIO_TOKENS[token] = path
        # Oldest first (dicts keep insertion order): forget the oldest so the
        # table cannot grow for as long as the window stays open.
        while len(AUDIO_TOKENS) > AUDIO_TOKEN_LIMIT:
            AUDIO_TOKENS.pop(next(iter(AUDIO_TOKENS)))
    return f"http://127.0.0.1:{AUDIO_PORT}/{token}"


LOG_LIMIT = 2 * 1024 * 1024


def _open_log(path: Path):
    """Open a log for appending, setting the old one aside once it passes 2 MB."""
    try:
        if path.stat().st_size > LOG_LIMIT:
            path.replace(path.with_name(path.name + ".old"))
    except OSError:
        # Missing, or still held open by a running worker: keep appending.
        pass
    return open(path, "a", encoding="utf-8", errors="replace", buffering=1)


def _route_diagnostics() -> None:
    """Give warnings and prints somewhere to go under pythonw.

    The launcher runs pythonw.exe, where sys.stderr is None: every print to it
    and every logging warning would vanish. Send them to app.log instead.
    """
    if sys.stderr is None or sys.stdout is None:
        try:
            fh = _open_log(APP_DIR / "app.log")
        except OSError:
            return
        if sys.stderr is None:
            sys.stderr = fh
        if sys.stdout is None:
            sys.stdout = fh
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _open_worker(args: list[str], stdin: Any) -> subprocess.Popen[str]:
    # Crashes before the engine can log (a failed import, a missing DLL) only
    # ever reach stderr, so keep it in a file instead of discarding it.
    # Append, never truncate: the next spawn (a file pick starts a warm worker)
    # must not wipe the trace of the crash before it.
    try:
        stderr_log = _open_log(APP_DIR / "worker-stderr.log")
        stderr_log.write(f"\n--- worker {' '.join(args)} ---\n")
        stderr_log.flush()
    except OSError:
        stderr_log = subprocess.DEVNULL
    try:
        return subprocess.Popen(
            [sys.executable, str(WORKER), *args],
            cwd=str(APP_DIR),
            stdout=subprocess.PIPE,
            stderr=stderr_log,
            stdin=stdin,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            # 0x20 = NORMAL_PRIORITY_CLASS, so the worker never inherits Idle.
            creationflags=CREATE_NO_WINDOW | 0x00000020,
        )
    finally:
        # The child holds its own copy of the handle.
        if hasattr(stderr_log, "close"):
            stderr_log.close()


def _spawn(script: Path, payload: str, label: str) -> OkResult | ErrorResult:
    """Start one one-shot engine process and follow its JSON lines; one job at a time."""
    with LOCK:
        if RUNNER["proc"] is not None:
            return ErrorResult(error="Already running")
    try:
        proc = _open_worker([payload], subprocess.DEVNULL)
    except Exception as exc:
        return ErrorResult(error=f"Couldn't start the engine: {exc}")

    with LOCK:
        RUNNER["proc"] = proc
        RUNNER["stopping"] = False
        RUNNER["done"] = False
        RUNNER["label"] = label
        RUNNER["live"] = False
        RUNNER["payload"] = None
    threading.Thread(target=_reader, args=(proc,), daemon=True).start()
    return OkResult(ok=True)


def _warm_worker() -> subprocess.Popen[str]:
    """The running warm worker, started now if there is none."""
    with SPAWN_LOCK:
        proc = WARM["proc"]
        if proc is not None and proc.poll() is None:
            return proc
        proc = _open_worker(["--serve"], subprocess.PIPE)
        WARM["proc"] = proc
        threading.Thread(target=_reader, args=(proc, True), daemon=True).start()
        return proc


def _send(proc: subprocess.Popen[str], command: dict[str, Any]) -> None:
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(command) + "\n")
    proc.stdin.flush()


def prewarm(settings: engine.Settings | None = None) -> None:
    """Start the warm worker (if needed) and have it load the models these
    settings will use, while nothing is running. GPU runs only: a CPU run has
    no compile to save and needs a process that never touched the card."""
    settings = settings or engine.load_settings()
    if not settings.get("gpu", True):
        return
    with LOCK:
        if RUNNER["proc"] is not None:
            return
    try:
        _send(_warm_worker(), {"cmd": "warm", "settings": settings})
    except Exception as exc:
        print(f"could not warm the engine: {exc}", file=sys.stderr)


def _run_on_warm(payload: str, label: str = "Separation") -> OkResult | ErrorResult:
    """Hand one job to the warm worker, starting one if needed."""
    with LOCK:
        if RUNNER["proc"] is not None:
            return ErrorResult(error="Already running")
    for attempt in (1, 2):
        try:
            proc = _warm_worker()
        except Exception as exc:
            return ErrorResult(error=f"Couldn't start the engine: {exc}")
        # Claim the job before sending it, so the reader knows the "begin" line
        # that comes back is this job's.
        with LOCK:
            RUNNER["proc"] = proc
            RUNNER["stopping"] = False
            RUNNER["done"] = False
            RUNNER["label"] = label
            RUNNER["live"] = False
            RUNNER["payload"] = payload
        try:
            _send(proc, {"cmd": "job", "job": json.loads(payload)})
            return OkResult(ok=True)
        except (OSError, ValueError) as exc:
            # The worker had just exited. Forget it and try a fresh one once.
            with LOCK:
                _clear_runner()
                if WARM["proc"] is proc:
                    WARM["proc"] = None
            if attempt == 2:
                return ErrorResult(error=f"Couldn't reach the engine: {exc}")
    return ErrorResult(error="Couldn't reach the engine")


class Api:
    def get_state(self) -> StateResult:
        models = engine.list_models()
        return {
            "models": models,
            "settings": engine.load_settings(),
            "track": None,
            "blend_missing": engine.blend_models(models)[1],
            "delimit_ready": engine.delimit_model() is not None,
        }

    def _pick_path(
        self,
        dialog_type: webview.FileDialog,
        label: str,
        file_types: tuple[str, ...] = (),
    ) -> tuple[str | None, ErrorResult | CancelledResult | None]:
        """Resolve a file dialog to (path, None) or (None, problem).

        webview 6.2 returns a sequence of paths or None on both dialog types, so
        there is one shape to handle rather than two.
        """
        if WINDOW is None:
            return None, ErrorResult(error="No window")
        try:
            picked = WINDOW.create_file_dialog(dialog_type, allow_multiple=False, file_types=file_types)
        except Exception as exc:
            return None, ErrorResult(error=f"{label} dialog failed: {exc}")
        if not picked:
            return None, CancelledResult(cancelled=True)
        return picked[0], None

    def pick_file(self) -> TrackResult | ErrorResult | CancelledResult:
        path, problem = self._pick_path(webview.FileDialog.OPEN, "File", AUDIO_TYPES)
        if problem:
            return problem
        return self.load_track(path)

    def load_track(self, path: str | None) -> TrackResult | ErrorResult:
        if not path:
            return ErrorResult(error="No file given")
        target = Path(str(path))
        if not target.is_file():
            return ErrorResult(error=f"That's not a file: {target.name}")
        if target.suffix.lower().lstrip(".") not in AUDIO_EXTENSIONS:
            return ErrorResult(error=f"Can't read {target.suffix} files")
        # A file picked is a run on the way: get the engine loading now if it
        # timed out while the window sat idle.
        if WARM["proc"] is None:
            threading.Thread(target=prewarm, daemon=True).start()
        return TrackResult(track=engine.probe_audio(str(target)))

    def pick_folder(self) -> PathResult | ErrorResult | CancelledResult:
        path, problem = self._pick_path(webview.FileDialog.FOLDER, "Folder")
        if problem:
            return problem
        return PathResult(path=str(path))

    def start(self, job: engine.SeparationRequest) -> OkResult | ErrorResult:
        with LOCK:
            if RUNNER["proc"] is not None:
                return ErrorResult(error="Already running")
        settings = engine.load_settings()
        if job and job.get("model"):
            settings["model"] = job["model"]
        if job and "stem" in job:
            settings["stem"] = job["stem"]
        engine.save_settings(settings)

        payload = json.dumps({
            "model": (job or {}).get("model") or settings["model"],
            "stem": (job or {}).get("stem", settings.get("stem")),
            "input": (job or {}).get("input"),
            "output_dir": settings.get("output_dir"),
            "settings": settings,
        })

        if settings.get("gpu", True):
            return _run_on_warm(payload)
        # A CPU run hides the card from torch before it is imported, which a
        # warm worker (torch already up) cannot do, so it gets its own process.
        return _spawn(WORKER, payload, "Separation")

    def player_tracks(self, paths: list[str] | None) -> PlayerResult | ErrorResult:
        tracks: list[PlayerTrack] = []
        for raw in paths or []:
            target = Path(str(raw))
            if not target.is_file() or target.suffix.lower().lstrip(".") not in AUDIO_EXTENSIONS:
                continue
            tracks.append(PlayerTrack(path=str(target), name=target.stem, url=audio_url(target)))
        if not tracks:
            return ErrorResult(error="None of those files exist anymore")
        return PlayerResult(tracks=tracks)

    def stop(self) -> OkResult | ErrorResult:
        with LOCK:
            proc = RUNNER["proc"]
            if proc is None:
                return OkResult(ok=True)
            RUNNER["stopping"] = True
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                creationflags=CREATE_NO_WINDOW,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError:
            try:
                proc.terminate()
            except OSError as exc:
                # Reporting ok here would be a lie: the engine is still running
                # and still writing files.
                return ErrorResult(
                    error=f"could not stop the engine (pid {proc.pid}): {exc}"
                )
        return OkResult(ok=True)

    def save_settings(self, settings) -> SettingsResult:
        saved = engine.save_settings(settings or {})
        # A model or quality change means different models next run: have an
        # idle warm worker load them now. A worker that already timed out is
        # left alone; picking a file starts it again.
        if WARM["proc"] is not None:
            threading.Thread(target=prewarm, args=(saved,), daemon=True).start()
        return SettingsResult(settings=saved)

    def reset_settings(self) -> SettingsResult:
        return SettingsResult(settings=engine.save_settings({}))

    def open_output(self) -> OkResult | ErrorResult:
        settings = engine.load_settings()
        target = Path(settings.get("output_dir") or ".")
        try:
            target.mkdir(parents=True, exist_ok=True)
            os.startfile(str(target))
            return OkResult(ok=True)
        except Exception as exc:
            return ErrorResult(error=str(exc))

    def minimize(self) -> OkResult:
        if WINDOW is not None:
            WINDOW.minimize()
        return OkResult(ok=True)

    def close_window(self) -> OkResult:
        if WINDOW is not None:
            WINDOW.destroy()
        return OkResult(ok=True)


def _drop_unavailable(reason: object) -> None:
    # Silent failure here looked like "drag and drop just doesn't work"; say so
    # in the activity log instead.
    push_log(f"Drag and drop unavailable ({reason}); use the browse button.", "warn")


def register_drop(window: webview.Window) -> None:
    try:
        from webview.dom import DOMEventHandler
    except Exception as exc:
        _drop_unavailable(exc)
        return

    def on_drop(event: dict[str, Any] | None) -> None:
        try:
            files = (event or {}).get("dataTransfer", {}).get("files", []) or []
            if not files:
                return
            first = files[0] or {}
            # pywebviewFullPath is injected by pywebview's host-side handler,
            # which is the only way to learn a dropped file's real path.
            path = first.get("pywebviewFullPath") or first.get("path")
            if not path:
                push_log("Couldn't read that drop, click to pick the file instead", "warn")
                return
            api = window._js_api
            result = api.load_track(path)
            if result.get("error"):
                push_log(result["error"], "error")
            elif result.get("track"):
                push({"type": "track", "track": result["track"]})
        except Exception as exc:
            push_log(f"Drop failed: {exc}", "warn")

    def attach():
        node = None
        try:
            node = window.dom.get_element("#track-card")
        except Exception as exc:
            _drop_unavailable(exc)
            return
        if node is None:
            _drop_unavailable("#track-card not found")
            return
        try:
            # Element.on() is the real API, and it is the only thing that bumps
            # pywebview's drop-listener count. Without that count the host never
            # records the dropped file's path, so the event arrives with nothing
            # usable in it. element.events.drop is not equivalent: it exists only
            # if pywebview's reflection finds an "ondrop" property, and on
            # WebView2 it does not.
            node.on("drop", DOMEventHandler(on_drop, prevent_default=True))
        except Exception as exc:
            _drop_unavailable(exc)

    # webview.start() runs this in a thread before the window even exists, and
    # DOM.get_element (unlike DOM.create_element) does not wait for the page.
    # The DOM also discards its element cache on every load, so attach per load
    # instead of once.
    window.events.loaded += attach


APP_USER_MODEL_ID = "uvrglow.app"


def _set_app_user_model_id() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            APP_USER_MODEL_ID
        )
    except (OSError, AttributeError) as exc:
        # Taskbar grouping is cosmetic, so a failure here is not worth a dialog,
        # but it should not be invisible either.
        print(f"could not set the taskbar id: {exc}", file=sys.stderr)


def main():
    global WINDOW
    _route_diagnostics()
    _set_app_user_model_id()
    hide_console()
    engine.hide_child_consoles()
    threading.Thread(target=engine.sweep_stale_work, daemon=True).start()
    # Load and compile the models while the user is still picking a file.
    threading.Thread(target=prewarm, daemon=True).start()
    start_audio_server()
    api = Api()
    WINDOW = webview.create_window(
        "uvr-glow",
        url=str(UI_FILE),
        js_api=api,
        width=660,
        height=880,
        resizable=False,
        frameless=True,
        easy_drag=False,
        background_color="#060F13",
        text_select=True,
    )
    webview.start(register_drop, WINDOW, debug=False, icon=str(APP_DIR / "icon.ico"))


if __name__ == "__main__":
    main()
