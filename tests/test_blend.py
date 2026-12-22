"""Blend and the de-limiter, driven by a fake Separator (no models needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine  # noqa: E402

SR = 44100
N = SR * 2
T = np.arange(N) / SR
MUSIC = np.stack([0.3 * np.sin(2 * np.pi * 220 * T), 0.2 * np.sin(2 * np.pi * 330 * T)])
VOICE = np.stack([0.1 * np.sin(2 * np.pi * 700 * T)] * 2)
MIX = MUSIC + VOICE

HYPER = {"file": "bs_roformer_inst_hyperacev2.ckpt", "friendly": "Hyper", "stems": ["instrument", "vocals"],
         "target": "instrument", "loadable": True}
LEAP = {"file": "bs_leap_xe_inst.ckpt", "friendly": "Leap", "stems": ["other", "vocals"],
        "target": "other", "loadable": True}


class Instance:
    pitch_shift = 0
    overlap = 10
    segment_size = 4000
    override_model_segment_size = False

    def __init__(self, sep):
        self.sep = sep
        self.output_dir = sep.output_dir
        self.audio_file_path = None

    def write_audio(self, name, samples):
        sf.write(str(Path(self.output_dir) / name), samples, SR, subtype="PCM_24")


class FakeSeparator:
    sample_rate = SR
    torch_device = "cpu"
    effective_precision = "fp32"
    model_instance = None

    def __init__(self):
        self.output_dir = "."
        self.output_single_stem = None
        self.seen = []
        self.current = None

    def load_model(self, model_filename=None, force_reload=False):
        self.current = model_filename
        self.model_instance = Instance(self)

    def separate(self, path, custom_output_names=None):
        wave = sf.read(path, always_2d=True)[0].T
        self.seen.append((self.current, wave))
        # each model leaves a different amount of voice behind; the de-limiter
        # hands back something 6 dB hotter than it heard
        leak = {"bs_roformer_inst_hyperacev2.ckpt": 0.2, "bs_leap_xe_inst.ckpt": 0.0}.get(self.current)
        out = []
        for stem, name in custom_output_names.items():
            if leak is None:
                result = wave * 2 if stem == "Delimit" else wave * 0
            else:
                scale = np.abs(wave).max() / np.abs(MIX).max()
                inst = (MUSIC + leak * VOICE) * scale
                result = wave - inst if stem == "vocals" else inst
            sf.write(str(Path(self.output_dir) / f"{name}.wav"), result.T, SR, subtype="FLOAT")
            out.append(f"{name}.wav")
        return out


@pytest.fixture
def run(monkeypatch, tmp_path):
    fake = FakeSeparator()

    def make(settings, output_dir, single_stem=None):
        fake.output_dir = str(output_dir)
        fake.output_single_stem = single_stem
        return fake

    monkeypatch.setattr(engine, "_make_separator", make)
    monkeypatch.setattr(engine, "list_models", lambda: [HYPER, LEAP])
    song = tmp_path / "song.wav"
    sf.write(str(song), MIX.T, SR, subtype="FLOAT")

    def go(**settings):
        logs, bar = [], []
        result = engine.run_separation(
            {"input": str(song), "output_dir": str(tmp_path / "out"),
             "settings": {**engine.DEFAULT_SETTINGS, "loudness_align": False, "stem": None,
                          "blend": True, "use_torch_compile": False, **settings}},
            log=lambda m, level="info": logs.append(m), progress=lambda d, n: bar.append(d / n),
        )
        return result, logs, bar, fake

    return go


def read(path):
    return sf.read(path, always_2d=True)[0].T


def test_blend_is_the_plain_average_and_the_two_files_add_up_to_the_song(run):
    result, _, bar, _ = run()
    files = {Path(f).stem.split("_")[0]: read(f) for f in result["files"]}
    assert np.allclose(files["Instrumental"], MUSIC + 0.1 * VOICE, atol=1e-5)
    assert np.allclose(files["Instrumental"] + files["Vocals"], MIX, atol=1e-5)
    assert bar == sorted(bar) and bar[-1] == 1.0


@pytest.mark.parametrize("stem, wanted", [("Instrumental", ["Instrumental_song"]), ("vocals", ["Vocals_song"])])
def test_blend_writes_only_the_side_that_was_asked_for(run, stem, wanted):
    result, *_ = run(stem=stem)
    assert [Path(f).stem for f in result["files"]] == wanted


def test_blend_runs_each_model_once_whatever_the_extra_passes_say(run):
    _, _, _, fake = run(member_tta="offset", deep_clean=True)
    assert [name for name, _ in fake.seen] == [HYPER["file"], LEAP["file"]]


def test_blend_says_which_model_is_missing(run, monkeypatch):
    monkeypatch.setattr(engine, "list_models", lambda: [HYPER])
    with pytest.raises(RuntimeError, match="Leap Xe"):
        run()


def test_the_delimiter_runs_first_and_the_models_hear_its_result(run, monkeypatch, tmp_path):
    monkeypatch.setattr(engine, "delimit_model", lambda: "becruily_delimit.ckpt")
    result, logs, bar, fake = run(delimit=True)
    assert [name for name, _ in fake.seen] == ["becruily_delimit.ckpt", HYPER["file"], LEAP["file"]]
    # it hears the song 12 dB down, and what comes out is made to fit whole
    assert np.abs(fake.seen[0][1]).max() == pytest.approx(np.abs(MIX).max() * 10 ** (-12 / 20), rel=1e-4)
    assert np.abs(fake.seen[1][1]).max() <= 0.981
    assert any("De-limiter" in line for line in logs)
    assert bar == sorted(bar) and bar[-1] == 1.0
    assert all(Path(f).stem.endswith("_song") for f in result["files"])
    assert not engine._SCRATCH_DIRS


def test_a_missing_delimiter_is_said_out_loud_and_the_run_goes_on(run, monkeypatch):
    monkeypatch.setattr(engine, "delimit_model", lambda: None)
    result, logs, _, _ = run(delimit=True)
    assert len(result["files"]) == 2
    assert any("De-limiter skipped" in line for line in logs)


def test_the_delimiter_is_never_offered_as_a_model(tmp_path, monkeypatch):
    for name in ("becruily_delimit", "other_model"):
        (tmp_path / f"{name}.ckpt").write_bytes(b"x")
        (tmp_path / f"{name}.yaml").write_text("training:\n  instruments: [Other, Vocals]\n")
    monkeypatch.setattr(engine, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(engine, "DOWNLOAD_CHECKS", tmp_path / "none.json")
    monkeypatch.setattr(engine, "KNOWN_MODELS", tmp_path / "none.json")
    assert [m["file"] for m in engine.list_models()] == ["other_model.ckpt"]
    assert engine.delimit_model() == "becruily_delimit.ckpt"


def test_a_model_dropped_in_the_folder_is_known_to_the_loader(tmp_path, monkeypatch):
    import audio_separator.separator as package

    class Stock:
        def list_supported_model_files(self):
            return {"MDXC": {}}

    (tmp_path / "mine.ckpt").write_bytes(b"x")
    (tmp_path / "mine.yaml").write_text("{}")
    monkeypatch.setattr(package, "Separator", Stock)
    monkeypatch.setattr(engine, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(engine, "DOWNLOAD_CHECKS", tmp_path / "none.json")
    monkeypatch.setattr(engine, "KNOWN_MODELS", tmp_path / "none.json")
    listed = engine._separator_class()().list_supported_model_files()["MDXC"]
    assert listed["mine"]["download_files"] == ["mine.ckpt", "mine.yaml"]


def test_every_scratch_folder_the_engine_makes_is_swept_after_a_stop(tmp_path, monkeypatch):
    """Stop kills the worker before it can tidy up, so the sweep has to know
    every folder name the engine uses, and leave recent ones alone."""
    import os
    import re
    import tempfile
    import time

    source = Path(engine.__file__).read_text(encoding="utf-8")
    prefixes = set(re.findall(r'mkdtemp\(prefix="([\w-]+)"', source))
    assert {"uvr-glow-blend-", "uvr-glow-delimit-"} <= prefixes
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    old = time.time() - engine.STALE_WORK_AGE - 60
    for prefix in prefixes:
        (tmp_path / f"{prefix}old").mkdir()
        os.utime(tmp_path / f"{prefix}old", (old, old))
        (tmp_path / f"{prefix}new").mkdir()
    engine.sweep_stale_work()
    assert {f.name for f in tmp_path.iterdir()} == {f"{prefix}new" for prefix in prefixes}


def test_a_loud_song_still_splits_into_two_files_that_add_up(run, tmp_path, monkeypatch):
    """The package turns a stem down when it peaks over full scale. At real
    mastering levels that made the vocals file keep some of the music."""
    loud = MIX / np.abs(MIX).max()
    sf.write(str(tmp_path / "song.wav"), loud.T, SR, subtype="FLOAT")
    real = FakeSeparator.separate

    def separate(self, path, custom_output_names=None):
        # overshoots like a real model, then gets turned down like the package does
        names = real(self, path, custom_output_names)
        for name in names:
            file = Path(self.output_dir) / name
            wave = sf.read(file, always_2d=True)[0] * 1.3
            sf.write(str(file), wave / max(1.0, np.abs(wave).max()), SR, subtype="FLOAT")
        return names

    monkeypatch.setattr(FakeSeparator, "separate", separate)
    result, _, _, fake = run()
    files = {Path(f).stem.split("_")[0]: read(f) for f in result["files"]}
    assert max(np.abs(heard).max() for _, heard in fake.seen) <= 0.2501
    scale = 1.3 / np.abs(MIX).max()
    want = {"Instrumental": (MUSIC + 0.1 * VOICE) * scale}
    want["Vocals"] = loud - want["Instrumental"]
    for name, wave in files.items():
        guard = min(1.0, 10 ** (-1 / 20) / np.abs(want[name]).max())
        assert np.allclose(wave, want[name] * guard, atol=1e-4), name
