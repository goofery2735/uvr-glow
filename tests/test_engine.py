import json
import wave

import pytest

import engine


# --- settings contract -------------------------------------------------------

def test_defaults_keep_known_keys_and_drop_unknown_ones():
    merged = engine._merge_defaults({"model": "x.ckpt", "bogus": 1})
    assert merged["model"] == "x.ckpt"
    assert "bogus" not in merged
    assert set(merged) == set(engine.DEFAULT_SETTINGS)


def test_settings_round_trip_leaves_no_temp_file(tmp_path, monkeypatch):
    target = tmp_path / "settings.json"
    monkeypatch.setattr(engine, "SETTINGS_PATH", target)

    engine.save_settings({"model": "a.ckpt", "overlap": 12})

    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["model"] == "a.ckpt"
    assert data["overlap"] == 12
    assert data["settings_version"] == engine.SETTINGS_VERSION
    # the temp file used for the replace must not survive the call
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


def test_corrupt_settings_file_falls_back_to_defaults(tmp_path, monkeypatch):
    target = tmp_path / "settings.json"
    target.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(engine, "SETTINGS_PATH", target)

    loaded = engine.load_settings()
    assert loaded["model"] == engine.DEFAULT_SETTINGS["model"]
    assert loaded["settings_version"] == engine.SETTINGS_VERSION


def test_missing_or_corrupt_settings_keep_the_default_fold(tmp_path, monkeypatch):
    # A fresh install has no settings.json, and an unreadable one reads as an
    # empty dict. Neither carries glue_center_safe, and neither may be taken for
    # "the old centre-safe toggle was off", which lands on the full-band fold.
    target = tmp_path / "settings.json"
    monkeypatch.setattr(engine, "SETTINGS_PATH", target)

    assert engine.load_settings()["glue_mode"] == "center"

    target.write_text("{not json", encoding="utf-8")
    assert engine.load_settings()["glue_mode"] == "center"


# --- model discovery ---------------------------------------------------------

def _write_model(models_dir, stem, ckpt, yaml_text, friendly):
    (models_dir / ckpt).write_bytes(b"0")
    (models_dir / f"{stem}.yaml").write_text(yaml_text, encoding="utf-8")
    return friendly, ckpt, f"{stem}.yaml"


def _fake_models_dir(tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    checks = {"roformer_download_list": {}}
    for stem, ckpt, yaml_text, friendly in [
        ("a", "a.ckpt", "training:\n  instruments: [vocals, other]\n  target_instrument: vocals\n", "A Model"),
        ("b", "b.ckpt", "training:\n  instruments: [other]\n", "B Model"),
    ]:
        name, ckpt_file, yaml_file = _write_model(models_dir, stem, ckpt, yaml_text, friendly)
        checks["roformer_download_list"][name] = {ckpt_file: yaml_file}
    (models_dir / "download_checks.json").write_text(json.dumps(checks), encoding="utf-8")
    return models_dir


def test_list_models_reports_stems_and_target(tmp_path, monkeypatch):
    models_dir = _fake_models_dir(tmp_path)
    monkeypatch.setattr(engine, "MODELS_DIR", models_dir)
    monkeypatch.setattr(engine, "DOWNLOAD_CHECKS", models_dir / "download_checks.json")

    models = engine.list_models()
    assert [m["friendly"] for m in models] == ["A Model", "B Model"]
    first = models[0]
    assert first["stems"] == ["vocals", "other"]
    assert first["target"] == "vocals"
    assert first["stems_pretty"] == ["Vocals", "Other"]


def test_get_model_falls_back_to_first_entry(tmp_path, monkeypatch):
    models_dir = _fake_models_dir(tmp_path)
    monkeypatch.setattr(engine, "MODELS_DIR", models_dir)
    monkeypatch.setattr(engine, "DOWNLOAD_CHECKS", models_dir / "download_checks.json")

    assert engine.get_model("b.ckpt")["file"] == "b.ckpt"
    assert engine.get_model("nope.ckpt")["file"] == "a.ckpt"


def test_get_model_with_no_models_at_all_is_none(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(engine, "MODELS_DIR", empty)
    monkeypatch.setattr(engine, "DOWNLOAD_CHECKS", empty / "download_checks.json")

    assert engine.list_models() == []
    assert engine.get_model("anything.ckpt") is None


def test_missing_ckpt_is_skipped(tmp_path, monkeypatch):
    models_dir = _fake_models_dir(tmp_path)
    (models_dir / "b.ckpt").unlink()
    monkeypatch.setattr(engine, "MODELS_DIR", models_dir)
    monkeypatch.setattr(engine, "DOWNLOAD_CHECKS", models_dir / "download_checks.json")

    assert [m["file"] for m in engine.list_models()] == ["a.ckpt"]


# --- yaml / stem handling ----------------------------------------------------

def test_read_stems_puts_the_target_instrument_first(tmp_path):
    cfg = tmp_path / "m.yaml"
    cfg.write_text("training:\n  instruments: [other, vocals]\n  target_instrument: vocals\n", encoding="utf-8")

    stems, target, pretty = engine.read_stems(cfg)
    assert stems == ["vocals", "other"]
    assert target == "vocals"
    assert pretty == ["Vocals", "Other"]


def test_read_stems_survives_unreadable_yaml(tmp_path):
    cfg = tmp_path / "m.yaml"
    cfg.write_text(":\n  - [", encoding="utf-8")
    assert engine.read_stems(cfg) == ([], None, [])
    assert engine.read_stems(tmp_path / "absent.yaml") == ([], None, [])


def test_pretty_stem_aliases():
    assert engine.pretty_stem("inst") == "Instrumental"
    assert engine.pretty_stem("VOCALS") == "Vocals"
    assert engine.pretty_stem("drums") == "Drums"
    assert engine.pretty_stem("") == ""


# --- probing -----------------------------------------------------------------

def test_probe_audio_reads_a_real_file(tmp_path):
    wav = tmp_path / "tone.wav"
    with wave.open(str(wav), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(8000)
        fh.writeframes(b"\x00\x00" * 8000)

    info = engine.probe_audio(str(wav))
    assert info["name"] == "tone.wav"
    assert info["title"] == "tone"
    assert info["duration"] == pytest.approx(1.0, abs=0.05)
    assert info["art"] is None


def test_probe_audio_on_a_missing_file_does_not_raise(tmp_path):
    info = engine.probe_audio(str(tmp_path / "nope.flac"))
    assert info["name"] == "nope.flac"
    assert info["duration"] == 0.0


def test_mime_sniffing():
    assert engine._mime_for_image(b"\x89PNG\r\n\x1a\nrest") == "image/png"
    assert engine._mime_for_image(b"\xff\xd8\xff\xe0rest") == "image/jpeg"
    assert engine._mime_for_image(b"RIFF\x00\x00\x00\x00WEBP") == "image/webp"
    assert engine._mime_for_image(b"GIF89a") == "image/gif"


# --- progress plumbing -------------------------------------------------------

def test_progress_tqdm_reports_without_printing():
    pytest.importorskip("tqdm")
    seen = []
    reporter = engine._progress_aware_tqdm(lambda done, total: seen.append((done, total)))
    bar = reporter(total=4)
    bar.update(2)
    bar.update(2)

    assert seen[0] == (0, 4)
    assert seen[-1] == (4, 4)


def test_models_without_a_list_are_found_by_file_pair(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "solo.ckpt").write_bytes(b"x")
    (models_dir / "solo.yaml").write_text("training:\n  instruments: [vocals, other]\n", encoding="utf-8")
    (models_dir / "orphan.ckpt").write_bytes(b"x")
    monkeypatch.setattr(engine, "MODELS_DIR", models_dir)
    monkeypatch.setattr(engine, "DOWNLOAD_CHECKS", models_dir / "download_checks.json")
    monkeypatch.setattr(engine, "KNOWN_MODELS", tmp_path / "none.json")

    assert [m["file"] for m in engine.list_models()] == ["solo.ckpt"]
    assert engine.list_models()[0]["friendly"] == "solo"


def test_shipped_names_cover_mismatched_config_names(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "deux.ckpt").write_bytes(b"x")
    (models_dir / "config_deux.yaml").write_text("training:\n  instruments: [vocals, other]\n", encoding="utf-8")
    known = tmp_path / "known_models.json"
    known.write_text(json.dumps({"Deux": {"deux.ckpt": "config_deux.yaml"}}), encoding="utf-8")
    monkeypatch.setattr(engine, "MODELS_DIR", models_dir)
    monkeypatch.setattr(engine, "DOWNLOAD_CHECKS", models_dir / "download_checks.json")
    monkeypatch.setattr(engine, "KNOWN_MODELS", known)

    assert [m["friendly"] for m in engine.list_models()] == ["Deux"]
