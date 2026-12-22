"""Child processes must not open console windows.

The app runs windowless, so a child spawned without window flags gets a brand
new console, and Windows hands a new console the foreground. pydub alone spawns
ffmpeg once per written stem through a bare subprocess.Popen with no window
flags, so a deep-clean run used to steal focus around ten times.

subprocess does not keep the flags on the Popen instance, so these tests spy on
the init that the patch wraps rather than reading them back off a process.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

import engine
import worker

windows_only = pytest.mark.skipif(os.name != "nt", reason="console windows are a Windows concern")


def _spawn_with_spy(monkeypatch, **popen_kwargs):
    """Install a spy as the init that hide_child_consoles() wraps, then spawn."""
    seen = {}
    real_init = subprocess.Popen.__init__

    def spy(self, *args, **kwargs):
        seen.update(kwargs)
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "__init__", spy)
    assert engine.hide_child_consoles() is True

    proc = subprocess.Popen([sys.executable, "-c", "pass"], **popen_kwargs)
    try:
        proc.wait()
    finally:
        proc.communicate()
    return seen


@windows_only
def test_a_plain_spawn_gets_the_no_window_flag(monkeypatch):
    """This is the exact shape pydub uses: no window flags at all."""
    seen = _spawn_with_spy(monkeypatch)
    assert seen.get("creationflags", 0) & subprocess.CREATE_NO_WINDOW


@windows_only
def test_pydubs_piped_spawn_shape_gets_it_too(monkeypatch):
    seen = _spawn_with_spy(
        monkeypatch,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert seen.get("creationflags", 0) & subprocess.CREATE_NO_WINDOW


@windows_only
def test_a_callers_own_flags_survive(monkeypatch):
    seen = _spawn_with_spy(monkeypatch, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    flags = seen.get("creationflags", 0)
    assert flags & subprocess.CREATE_NO_WINDOW
    assert flags & subprocess.CREATE_NEW_PROCESS_GROUP


@windows_only
def test_a_deliberate_new_console_is_left_alone(monkeypatch):
    """A caller asking for its own console means it, so do not override it."""
    seen = _spawn_with_spy(monkeypatch, creationflags=subprocess.CREATE_NEW_CONSOLE)
    assert not seen.get("creationflags", 0) & subprocess.CREATE_NO_WINDOW


def test_installing_twice_changes_nothing():
    engine.hide_child_consoles()
    before = subprocess.Popen.__init__
    engine.hide_child_consoles()
    assert subprocess.Popen.__init__ is before


def test_the_worker_hides_children_before_any_work():
    """It has to run before audio_separator is imported and ffmpeg is called."""
    source = Path(worker.__file__).read_text(encoding="utf-8")
    # matched loosely so adding a return annotation to main() cannot break this
    body = source[source.index("def main("):]
    assert body.index("engine.hide_child_consoles()") < body.index("run_separation")


def test_the_app_hides_children_too():
    source = (Path(engine.__file__).resolve().parent / "app.py").read_text(encoding="utf-8")
    assert "engine.hide_child_consoles()" in source
