import json

import numpy as np

import engine
import refine


def test_fractional_shift_does_not_wrap_the_end_into_the_start():
    x = np.zeros((1, 4000))
    x[0, -50:] = 1.0  # a loud ending, silence before it
    shifted = refine.shift_fractional(x, 100.5, 44100)
    assert np.max(np.abs(shifted[0, :1000])) < 1e-3


def test_deep_clean_conflict_on_vocals_model_or_stem():
    vocals = {"file": "v.ckpt", "friendly": "V", "target": "vocals"}
    inst = {"file": "i.ckpt", "friendly": "I", "target": "instrumental"}
    assert engine.deep_clean_conflict(vocals, None)
    assert engine.deep_clean_conflict(inst, "vocals")
    assert engine.deep_clean_conflict(inst, "instrument") is None
    assert engine.deep_clean_conflict(inst, None) is None
    karaoke = {"file": "Karaoke_GaboxV2.ckpt", "friendly": "Karaoke", "target": None}
    assert "karaoke" in engine.deep_clean_conflict(karaoke, None)


def test_mp3_cover_art_is_read():
    from mutagen.id3 import APIC, ID3
    from mutagen.mp4 import MP4Cover

    tags = ID3()
    tags.add(APIC(encoding=3, mime="image/png", type=3, desc="", data=b"\x89PNGdata"))
    assert engine._cover_art(object(), tags) == b"\x89PNGdata"
    assert engine._cover_art(object(), {"covr": [MP4Cover(b"jpegdata")]}) == b"jpegdata"


def test_broken_settings_get_a_timestamped_backup(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    path.write_text("{not json", encoding="utf-8")
    assert engine._read_json(path, {}) == {}
    assert not path.exists()
    assert len(list(tmp_path.glob("settings.json.*.bak"))) == 1


def test_unreadable_settings_are_left_in_place(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"overlap": 10}), encoding="utf-8")
    real_open = open

    def locked(file, *args, **kwargs):
        if str(file) == str(path):
            raise PermissionError("locked")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", locked)
    monkeypatch.setattr(engine.time, "sleep", lambda s: None)
    assert engine._read_json(path, {}) == {}
    assert path.exists()


def test_memory_error_counts_as_out_of_memory():
    assert engine.is_out_of_memory(MemoryError())
