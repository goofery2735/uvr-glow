"""Drag and drop registration.

Two things were wrong at once and both had to be fixed for a drop to work:

  * app.py used node.events.drop, which only exists when pywebview's
    reflection finds an "ondrop" property. On WebView2 it does not, so the
    lookup raised AttributeError and registration died. Worse, pywebview's
    host only records a dropped file's path while its drop-listener count is
    above zero, and Element.on('drop') is the only thing that raises it, so
    nothing could ever learn a real path.
  * app.js read files[0].path, a non-standard property that does not exist in
    WebView2, and swallowed the drop.

These tests drive register_drop against a fake window, so they fail loudly if
either regresses.
"""
from pathlib import Path

import pytest

import app


class FakeLoaded:
    def __init__(self):
        self.items = []
        self.fired = False

    def __iadd__(self, item):
        self.items.append(item)
        return self

    def fire(self):
        self.fired = True
        for item in list(self.items):
            item()


class FakeNode:
    def __init__(self):
        self.registered = []

    def on(self, event, handler):
        self.registered.append((event, handler))


class FakeDom:
    def __init__(self, node):
        self._node = node
        self.selector = None

    def get_element(self, selector):
        self.selector = selector
        return self._node


class FakeEvents:
    def __init__(self):
        self.loaded = FakeLoaded()


class FakeWindow:
    def __init__(self, node=None, js_api=None):
        self.events = FakeEvents()
        self.dom = FakeDom(node)
        self._js_api = js_api


@pytest.fixture
def logs(monkeypatch):
    collected = []
    monkeypatch.setattr(app, "push", lambda payload: collected.append(payload))
    return collected


def _drop_event(path=None, name="song.flac"):
    first = {"name": name}
    if path is not None:
        first["pywebviewFullPath"] = path
    return {"dataTransfer": {"files": [first]}}


def test_registration_waits_for_the_page_to_load(logs):
    node = FakeNode()
    window = FakeWindow(node)

    app.register_drop(window)

    # webview.start() runs this before the window exists, so touching the DOM
    # now would query a page that is not there yet.
    assert node.registered == []
    assert window.dom.selector is None

    window.events.loaded.fire()
    assert window.dom.selector == "#track-card"
    assert [event for event, _ in node.registered] == ["drop"]
    assert logs == []


def test_drop_uses_the_on_api_not_the_reflection_container():
    """The exact regression: .events.drop does not exist on WebView2."""
    node = FakeNode()
    window = FakeWindow(node)
    app.register_drop(window)
    window.events.loaded.fire()

    assert node.registered[0][1].prevent_default is True

    source = Path(app.__file__).read_text(encoding="utf-8")
    # the comment above the call names the old API on purpose, so the grep has
    # to be about the call itself
    assert "node.events.drop" not in source
    assert "events.drop +=" not in source
    assert 'node.on("drop"' in source


def test_the_handler_loads_the_track_from_pywebview_full_path(logs):
    node = FakeNode()
    calls = []

    class Api:
        @staticmethod
        def load_track(path):
            calls.append(path)
            return {"track": {"name": "song.flac"}}

    window = FakeWindow(node, js_api=Api)
    app.register_drop(window)
    window.events.loaded.fire()

    handler = node.registered[0][1].callback
    handler(_drop_event("C:/music/song.flac"))

    assert calls == ["C:/music/song.flac"]
    assert any(p.get("type") == "track" for p in logs)


def test_a_drop_without_a_path_says_so_instead_of_loading_nothing(logs):
    node = FakeNode()
    calls = []

    class Api:
        @staticmethod
        def load_track(path):
            calls.append(path)
            return {"track": {"name": "x"}}

    window = FakeWindow(node, js_api=Api)
    app.register_drop(window)
    window.events.loaded.fire()

    handler = node.registered[0][1].callback
    handler(_drop_event(path=None))

    assert calls == []
    assert any("Couldn't read that drop" in p.get("text", "") for p in logs)


def test_a_missing_card_is_reported_not_swallowed(logs):
    window = FakeWindow(node=None)
    app.register_drop(window)
    window.events.loaded.fire()

    assert any("unavailable" in p.get("text", "") for p in logs)


def test_a_raising_handler_is_reported(logs):
    node = FakeNode()

    class Api:
        @staticmethod
        def load_track(path):
            raise RuntimeError("boom")

    window = FakeWindow(node, js_api=Api)
    app.register_drop(window)
    window.events.loaded.fire()

    handler = node.registered[0][1].callback
    handler(_drop_event("C:/music/song.flac"))

    assert any("Drop failed" in p.get("text", "") for p in logs)


def test_app_js_keeps_the_dragover_gate_and_drops_the_dead_path_read():
    """dragover must stay prevented or the drop never fires; files[0].path is
    not a real property in WebView2 and must not come back."""
    js = (Path(app.__file__).resolve().parent / "ui" / "app.js").read_text(encoding="utf-8")

    assert '"dragenter", "dragover"' in js
    assert "ev.preventDefault()" in js
    assert "dragover" in js and 'classList.add("dragover")' in js
    assert "files[0].path" not in js
