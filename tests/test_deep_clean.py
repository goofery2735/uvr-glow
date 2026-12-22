"""Deep clean wiring, driven by a fake Separator.

No model is loaded and no GPU is touched: the fake writes synthetic stems that
behave like the real thing (instrumental models return music plus a little
bleed, the vocals model returns the bleed), so the whole chain is exercised for
real: group selection, the blend, the vocal probe, the subtraction, the write.
"""
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import engine

SR = 22050
N = SR  # one second

# The vocal model, named once. It appears in four assertions and in
# test_model_support.py, and a rename that missed one of them would leave a
# green suite testing nothing.
VOC_HYPERACE = "bs_roformer_voc_hyperacev2.ckpt"


def _tone(freq, amp=0.3):
    return amp * np.sin(2 * np.pi * freq * np.arange(N) / SR)


def _music():
    return _tone(196) + _tone(392, 0.2)


def _voice():
    return _tone(700, 0.25)


def _err(x, target):
    n = min(len(x), len(target))
    return float(np.sqrt(np.mean((x[:n] - target[:n]) ** 2)) / (np.sqrt(np.mean(target[:n] ** 2)) + 1e-12))


def _band_level(x, lo, hi):
    """Energy in one band, for watching a single voice or a single body range."""
    window = x * np.hanning(len(x))
    spectrum = np.abs(np.fft.rfft(window))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / SR)
    return float(np.sqrt(np.sum(spectrum[(freqs > lo) & (freqs < hi)] ** 2)))


def _models():
    """Three instrumental models that bleed by different amounts, one vocal model."""
    return {
        "inst_a.ckpt": {"file": "inst_a.ckpt", "friendly": "A", "target": "Instrumental",
                        "stems": ["Instrumental", "Vocals"], "bleed": 1.0},
        "inst_b.ckpt": {"file": "inst_b.ckpt", "friendly": "B", "target": "Instrumental",
                        "stems": ["Instrumental", "Vocals"], "bleed": 0.6},
        "inst_c.ckpt": {"file": "inst_c.ckpt", "friendly": "C", "target": "other",
                        "stems": ["Other", "Vocals"], "bleed": 0.8},
        VOC_HYPERACE: {"file": VOC_HYPERACE, "friendly": "V",
                                            "target": "vocals",
                                            "stems": ["vocals", "instrument"], "bleed": 0.0},
        "becruily_deux.ckpt": {"file": "becruily_deux.ckpt", "friendly": "Deux", "target": None,
                               "stems": ["Vocals", "Instrumental"], "bleed": 0.0},
        "karaoke.ckpt": {"file": "karaoke.ckpt", "friendly": "Karaoke", "target": "Instrumental",
                         "stems": ["Instrumental", "Vocals"], "bleed": 1.0},
    }


class _FakeInstance:
    """Owns its own output_dir, exactly like CommonSeparator does.

    The real writer resolves against *this* copy, not the Separator's, which is
    what made a deep-clean failure swallow the fallback's output.
    """

    def __init__(self, separator):
        self._sep = separator
        self.output_dir = separator.output_dir
        self.audio_file_path = None

    def write_audio(self, filename, samples):
        # The real writer opens the input first to report its duration, and the
        # package clears that path the moment a separation finishes. Writing a
        # finished stem therefore needs the path put back.
        if not self.audio_file_path:
            raise RuntimeError("At least one of (y, sr), S, or path must be provided")
        target = Path(self.output_dir or ".")
        target.mkdir(parents=True, exist_ok=True)
        sf.write(str(target / filename), samples, self._sep.sample_rate)
        return True


class FakeSeparator:
    """Stands in for audio_separator.Separator, quirks included."""

    def __init__(self, models):
        self._models = models
        self.output_dir = "."
        self.sample_rate = SR
        self.torch_device = "cpu-fake"
        self.effective_precision = "fp32"
        self.output_single_stem = None
        self.model_instance = None
        self.current = None
        self.calls = []
        self.fail_on = set()
        self.hard_exit_on = set()
        # scales the vocal model's output, so a test can hand back a noise floor
        self.residual_gain = 1.0
        # scales the instrumental half, so a test can hand back a near-silent
        # second pass without touching the vocals
        self.music_gain = 1.0

    def load_model(self, model_filename=None, force_reload=False):
        if model_filename in self.fail_on:
            raise RuntimeError(f"refusing to load {model_filename}")
        if model_filename in self.hard_exit_on:
            # exactly what mdxc_separator does to a checkpoint it cannot load
            raise SystemExit(1)
        # the real loader reuses the instance when the same model is asked for
        # again, and that instance keeps whatever output_dir it was built with
        if not force_reload and self.current == model_filename and self.model_instance:
            self.calls.append(("reuse", model_filename))
            return
        self.current = model_filename
        self.calls.append(("load", model_filename))
        self.model_instance = _FakeInstance(self)

    def separate(self, audio_file_path, custom_output_names=None):
        model = self._models[self.current]
        self.calls.append(("separate", self.current, Path(audio_file_path).name))
        out_dir = Path(self.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        self.model_instance.audio_file_path = str(audio_file_path)
        # An estimator that is odd in its input and splits a stereo file into two
        # different channels. Both properties are what the tests about test-time
        # augmentation rest on: the polarity of the input decides the polarity of
        # the answer, and a swapped input gives the swapped answer back. The
        # polarity is read as a correlation against what the fake knows the mix to
        # be, which is exact, rather than as the sign of some sample, which would
        # be a coin flip per song.
        probe = None
        try:
            probe, _ = sf.read(str(audio_file_path), always_2d=True)
        except Exception:
            probe = None
        polarity = 1.0
        if probe is not None and probe.size:
            mono = probe.mean(axis=1)
            known = _music() + _voice()
            n = min(len(mono), len(known))
            if float(np.dot(mono[:n], known[:n])) < 0.0:
                polarity = -1.0
        stereo = probe is not None and probe.shape[1] > 1

        produced = []
        for name in model["stems"]:
            # the real package writes only the requested stem, and a run set to
            # one stem is the case where the glue reference has to come from
            # somewhere other than the second output file
            if self.output_single_stem and self.output_single_stem.lower() != name.lower():
                continue
            fname = (custom_output_names or {}).get(name, name) + ".wav"
            if name.lower() in engine.VOCAL_STEMS:
                wave = _voice() * self.residual_gain
            else:
                wave = (_music() + model["bleed"] * _voice()) * self.music_gain
            wave = polarity * wave
            samples = np.stack([wave, 0.5 * wave], axis=-1) if stereo else wave
            sf.write(str(out_dir / fname), samples, self.sample_rate)
            # the real package hands back a bare filename, not a full path
            produced.append(fname)
        # ...and clears the input path once the separation is done
        self.model_instance.audio_file_path = None
        return produced


@pytest.fixture
def fake(monkeypatch):
    models = _models()
    sep = FakeSeparator(models)

    def _factory(settings, output_dir, single_stem=None):
        # mirror the real _make_separator: it is the separator that carries the
        # output directory
        sep.output_dir = str(output_dir)
        sep.output_single_stem = single_stem
        return sep

    monkeypatch.setattr(engine, "_make_separator", _factory)
    monkeypatch.setattr(engine, "list_models", lambda: list(models.values()))
    monkeypatch.setattr(engine, "get_model", lambda f: models.get(f) or list(models.values())[0])
    return sep


def _job(tmp_path, model="inst_a.ckpt", deep=False, out=None, **settings):
    # The stem is model-specific, so the helper keeps it neutral unless a test
    # asks for one. Everything else follows the shipped defaults.
    settings.setdefault("stem", None)
    return {
        "model": model,
        "input": str(tmp_path / "song.wav"),
        "output_dir": str(out or (tmp_path / "out")),
        "settings": {**engine.DEFAULT_SETTINGS, "deep_clean": deep, **settings},
    }


@pytest.fixture
def song(tmp_path):
    path = tmp_path / "song.wav"
    sf.write(str(path), _music() + _voice(), SR)
    return path


def _log_lines():
    lines = []
    return lines, lambda message, level="info": lines.append((level, message))


# --- the toggle does what it says -------------------------------------------

def test_deep_clean_off_is_a_single_pass(fake, tmp_path, song):
    lines, log = _log_lines()
    result = engine.run_separation(_job(tmp_path, deep=False), log=log)

    separates = [c for c in fake.calls if c[0] == "separate"]
    assert len(separates) == 1
    assert separates[0][1] == "inst_a.ckpt"
    assert len(result["files"]) == 2  # the model's own two stems
    assert not any("Deep clean" in m for _, m in lines)


def test_deep_clean_on_runs_the_group_then_the_vocal_probe(fake, tmp_path, song):
    lines, log = _log_lines()
    result = engine.run_separation(_job(tmp_path, deep=True, vocal_sweep=True), log=log)

    loaded = [c[1] for c in fake.calls if c[0] == "load"]
    separates = [c[1] for c in fake.calls if c[0] == "separate"]

    # the chosen model leads, the instrumental group is capped at three members
    assert loaded[0] == "inst_a.ckpt"
    assert separates[:3] == ["inst_a.ckpt", "inst_b.ckpt", "inst_c.ckpt"]
    # then the vocal side: the dedicated vocals model leads, deux takes the
    # second seat because it holds up on both sides
    assert separates[3:] == [VOC_HYPERACE, "becruily_deux.ckpt"], separates
    # the karaoke model is never invited
    assert "karaoke.ckpt" not in separates
    assert any("vocal side: V, Deux" in m for _, m in lines)
    # exactly one finished file, in the real output folder
    assert len(result["files"]) == 1
    written = Path(result["files"][0])
    assert written.parent == tmp_path / "out"
    assert written.name.startswith("Instrumental_song")

    assert any("Deep clean: 3 model(s) in the group" in m for _, m in lines)
    # the fake's vocal models return a loud "voice", so the subtraction runs
    assert any("residual vocals reduced by" in m for _, m in lines)
    # the two estimates are voted on, not averaged
    assert any("2 vocal models voting" in m for _, m in lines)
    assert sum(1 for _, m in lines if "contributed a residual vocal estimate" in m) == 2


def test_deep_clean_names_the_pass_it_is_on(fake, tmp_path, song):
    """Each model restarts its own progress at zero, so the headline has to say
    which of the five passes is running, and the combine is not one of them."""
    seen = []
    engine.run_separation(
        _job(tmp_path, deep=True, vocal_sweep=True), log=lambda *a, **k: None, activity=seen.append
    )
    # three instrumental models plus deux and the vocals model
    assert "Separating - pass 1/5" in seen
    assert "Separating - pass 5/5" in seen
    assert not any("pass 6" in text for text in seen)
    # the combine is its own step, not a sixth pass
    assert "Combining" in seen


def test_a_normal_run_never_labels_a_pass(fake, tmp_path, song):
    seen = []
    engine.run_separation(
        _job(tmp_path, deep=False), log=lambda *a, **k: None, activity=seen.append
    )
    assert not any("pass" in text for text in seen)


def test_each_pass_advances_one_slice_of_the_bar():
    """Pass 2 of 3 finishing has to read as 67% of the run, not as a second
    full bar, and the activity line has to keep saying how far that pass is."""
    seen = []
    activity = []
    reporter = engine._PassProgress(
        lambda done, total: seen.append((done, total)), activity.append
    )
    reporter.start(2, 3)
    reporter.tick(0, 100)
    reporter.tick(100, 100)

    # pass 2 starts at 33% of the run and ends at 67%
    assert seen == [(333, 1000), (333, 1000), (667, 1000)], seen
    assert reporter.label(100, 100) == "Separating - pass 2/3 - 100%"
    assert activity[-1] == "Separating - pass 2/3 - 100%"


def test_the_bar_carries_the_run_and_the_label_carries_the_pass():
    """Two numbers, two jobs: the pass's own percent is what says how long the
    wait in front of you is, the bar is where the run as a whole is."""
    seen = []
    reporter = engine._PassProgress(lambda done, total: seen.append((done, total)), lambda _: None)
    reporter.start(1, 4)
    reporter.tick(30, 100)

    assert seen[-1] == (75, 1000)  # 30% of the first of four steps
    assert reporter.label(30, 100) == "Separating - pass 1/4 - 30%"


def test_the_combine_gets_its_own_slice_of_the_bar():
    seen = []
    reporter = engine._PassProgress(lambda done, total: seen.append((done, total)), lambda _: None)
    reporter.start(3, 4)
    reporter.start(4, 4, stage="Combining")

    # the combine starts where the last pass ended, not at zero and not full
    assert seen[-1] == (750, 1000)
    assert reporter.label() == "Combining"

    reporter.tick(1, 1)
    assert seen[-1] == (1000, 1000)
    assert reporter.label(1, 1) == "Combining - 100%"


def test_loading_takes_the_bar_to_zero():
    """A starting run has to read as empty rather than sitting on a placeholder."""
    seen = []
    reporter = engine._PassProgress(lambda done, total: seen.append((done, total)), lambda _: None)
    reporter.start(1, 1, stage="Loading")

    assert seen == [(0, 1000)], seen
    assert reporter.label() == "Loading"


def test_a_single_pass_is_its_own_fraction():
    seen = []
    reporter = engine._PassProgress(lambda done, total: seen.append((done, total)), lambda _: None)
    reporter.start(1, 1)
    reporter.tick(25, 100)
    assert seen[-1] == (250, 1000)


def test_deep_clean_keeps_the_combine_inside_the_bar(fake, tmp_path, song):
    """The bar must not read 100% while the blend, the glue and the write are
    still to come."""
    seen = []
    engine.run_separation(
        _job(tmp_path, deep=True),
        log=lambda *a, **k: None,
        progress=lambda done, total: seen.append(done),
    )

    assert seen[0] == 0  # the first pass starts at the bottom of the bar
    assert seen[-1] == 1000  # only once the file is written
    assert max(seen[:-1]) < 1000


def test_deep_clean_says_what_it_is_loading(fake, tmp_path, song):
    seen = []
    engine.run_separation(_job(tmp_path, deep=True), log=lambda *a, **k: None, activity=seen.append)

    assert seen[0] == "Loading"
    assert "Combining" in seen


def test_the_steps_run_in_the_order_the_bar_climbs(fake, tmp_path, song):
    """The blend happens before the vocal sweep, so its slice has to sit between
    the instrumental passes and the vocal ones rather than at the very end, and
    the bar must never go backwards."""
    bars = []
    acts = []
    engine.run_separation(
        _job(tmp_path, deep=True, vocal_sweep=True),
        log=lambda *a, **k: None,
        progress=lambda done, total: bars.append(done),
        activity=acts.append,
    )

    assert bars == sorted(bars), bars
    assert bars[-1] == 1000  # only the final tick fills it
    assert max(bars[:-1]) < 1000
    assert acts.index("Combining") < next(
        i for i, text in enumerate(acts) if text.startswith("Separating - pass 4/5")
    )


def test_hyperace_support_is_installed_even_when_a_stock_model_leads(fake, tmp_path, song, monkeypatch):
    """The group can hold a HyperACE checkpoint while the chosen model is stock.

    Installing only for the primary model meant those group members loaded with
    the stock class and the whole run fell over.
    """
    import hyperace_support

    monkeypatch.setattr(
        hyperace_support, "install", lambda: fake.calls.append(("install",)) or True
    )
    engine.run_separation(_job(tmp_path, deep=True), log=lambda *a, **k: None)

    assert fake.calls and fake.calls[0] == ("install",), fake.calls[:3]


def test_the_whole_plan_is_announced_before_any_work(fake, tmp_path, song):
    """The vocal side runs minutes after the instrumental passes start, so the
    plan has to be visible up front. Otherwise a run looks like it forgot them.
    """
    lines, log = _log_lines()
    engine.run_separation(_job(tmp_path, deep=True, vocal_sweep=True), log=log)
    messages = [message for _, message in lines]

    vocal_at = next(i for i, m in enumerate(messages) if "vocal side:" in m)
    first_work = next(i for i, m in enumerate(messages) if "contributed an instrumental" in m)
    assert vocal_at < first_work


def test_a_silent_residual_is_reported_as_nothing_to_remove(fake, tmp_path, song):
    """A noise-floor residual must not be subtracted, or the log reads as a disaster."""
    fake.residual_gain = 0.0
    lines, log = _log_lines()
    result = engine.run_separation(_job(tmp_path, deep=True, vocal_sweep=True), log=log)

    assert len(result["files"]) == 1
    assert any("found no leftover vocals" in m for _, m in lines)
    assert not any("residual vocals reduced by" in m for _, m in lines)


def test_the_full_preset_keeps_the_primary_fullness(fake, tmp_path, song):
    """The whole point of the full preset: the picked model's body survives.

    The old median across three models sat closer to a reference and sounded
    thinner for it. Fullness is the target now, so the check is energy and lows
    against the primary stem, not closeness to a clean one.
    """
    import refine

    result = engine.run_separation(
        _job(tmp_path, deep=True, cleanup_preset="full"), log=lambda *a, **k: None
    )
    written, _ = sf.read(result["files"][0], always_2d=True)

    # what the primary model alone would have handed over
    primary = _music() + 1.0 * _voice()
    metrics = refine.fullness_metrics(primary[None, :], written[:, 0][None, :], sr=SR)

    # nearly all the energy survives and the lows are essentially untouched
    assert metrics["rms_ret_db"] > -1.0, metrics
    assert metrics["low_ret_db"] > -0.5, metrics


def test_the_clean_preset_still_removes_the_bleed(fake, tmp_path, song):
    """Clean trades body for less bleed, so it must still do real cleanup."""
    result = engine.run_separation(
        _job(tmp_path, deep=True, cleanup_preset="clean", vocal_sweep=True),
        log=lambda *a, **k: None,
    )
    written, _ = sf.read(result["files"][0], always_2d=True)

    raw = _music() + 1.0 * _voice()
    assert _err(written[:, 0], _music()) < _err(raw, _music())


def test_the_full_preset_keeps_more_energy_than_clean(fake, tmp_path, song):
    """The preset table's own effect on the blend.

    The hole fill and the loudness match are both off here, and both for the
    same reason: each one deliberately closes the gap this test measures. The
    clean preset carves more, so the fill has more to put back, and the loudness
    match brings either result to the source's own level. Their own effects are
    measured in their own tests.
    """
    full = engine.run_separation(
        _job(tmp_path, deep=True, cleanup_preset="full", hole_fill=False, loudness_align=False),
        log=lambda *a, **k: None,
    )
    full_audio, _ = sf.read(full["files"][0], always_2d=True)

    clean = engine.run_separation(
        _job(
            tmp_path,
            deep=True,
            cleanup_preset="clean",
            vocal_sweep=True,
            hole_fill=False,
            loudness_align=False,
        ),
        log=lambda *a, **k: None,
    )
    clean_audio, _ = sf.read(clean["files"][0], always_2d=True)

    full_rms = float(np.sqrt(np.mean(full_audio[:, 0] ** 2)))
    clean_rms = float(np.sqrt(np.mean(clean_audio[:, 0] ** 2)))
    assert full_rms > clean_rms, (full_rms, clean_rms)


def test_the_hole_fill_puts_body_back_into_what_the_presets_carve(fake, tmp_path, song):
    """The fill is not free and it is not a no-op: it restores body the mask took
    with the voice, and the price of that body is that some of what was carved at
    the voice's own frequency comes back with it. That is this app's own
    fullness/bleed trade, measured on a run rather than asserted."""
    filled = engine.run_separation(
        _job(
            tmp_path,
            deep=True,
            cleanup_preset="clean",
            vocal_sweep=True,
            hole_fill=True,
            loudness_align=False,
        ),
        log=lambda *a, **k: None,
    )
    bare = engine.run_separation(
        _job(
            tmp_path,
            deep=True,
            cleanup_preset="clean",
            vocal_sweep=True,
            hole_fill=False,
            loudness_align=False,
            out=tmp_path / "bare",
        ),
        log=lambda *a, **k: None,
    )
    filled_audio, _ = sf.read(filled["files"][0], always_2d=True)
    bare_audio, _ = sf.read(bare["files"][0], always_2d=True)
    n = min(len(filled_audio), len(bare_audio))

    filled_rms = float(np.sqrt(np.mean(filled_audio[:n, 0] ** 2)))
    bare_rms = float(np.sqrt(np.mean(bare_audio[:n, 0] ** 2)))
    assert filled_rms > bare_rms, (filled_rms, bare_rms)
    assert _band_level(filled_audio[:n, 0], 650, 750) > _band_level(bare_audio[:n, 0], 650, 750)


# --- graceful degradation ----------------------------------------------------

def test_missing_vocal_models_still_produce_the_blend(fake, tmp_path, song):
    for key in (VOC_HYPERACE, "becruily_deux.ckpt"):
        fake._models.pop(key)
    lines, log = _log_lines()
    result = engine.run_separation(_job(tmp_path, deep=True, vocal_sweep=True), log=log)

    assert len(result["files"]) == 1
    assert any("no vocals model available" in m for _, m in lines)
    # three instrumental passes, no probe
    assert len([c for c in fake.calls if c[0] == "separate"]) == 3


def test_one_missing_vocal_model_leaves_the_other(fake, tmp_path, song):
    """The vocal side degrades to one member instead of giving up."""
    fake._models.pop("becruily_deux.ckpt")
    lines, log = _log_lines()
    result = engine.run_separation(_job(tmp_path, deep=True, vocal_sweep=True), log=log)

    assert len(result["files"]) == 1
    separates = [c[1] for c in fake.calls if c[0] == "separate"]
    assert separates[3:] == [VOC_HYPERACE], separates
    assert not any("combining" in m and "residual vocal" in m for _, m in lines)


def test_only_one_instrumental_model_skips_the_blend(fake, tmp_path, song):
    # leave a single instrumental model so the blend has nothing to combine
    for key in ("inst_b.ckpt", "inst_c.ckpt"):
        fake._models.pop(key)
    lines, log = _log_lines()
    result = engine.run_separation(_job(tmp_path, deep=True), log=log)

    assert len(result["files"]) == 1
    assert not any("aligning and combining" in m for _, m in lines)
    assert any("1 model(s) in the group" in m for _, m in lines)


def test_failure_falls_back_to_a_normal_pass(fake, tmp_path, song):
    fake.fail_on.add(VOC_HYPERACE)
    lines, log = _log_lines()
    result = engine.run_separation(_job(tmp_path, deep=True, vocal_sweep=True), log=log)

    assert any("falling back to a normal pass" in m for _, m in lines)
    # the fallback wrote the model's own stems into the real output folder
    assert len(result["files"]) == 2
    assert all(Path(f).parent == tmp_path / "out" for f in result["files"])


def test_a_member_that_hard_exits_falls_back_instead_of_killing_the_run(fake, tmp_path, song):
    """mdxc_separator answers an unloadable checkpoint with sys.exit(1).

    SystemExit is not an Exception, so without the guard it slips past deep
    clean's fallback and the worker's error report both, and the process just
    dies: the GUI shows "Engine exited with code 1" and nothing else.
    """
    fake.hard_exit_on.add(VOC_HYPERACE)
    lines, log = _log_lines()
    result = engine.run_separation(_job(tmp_path, deep=True, vocal_sweep=True), log=log)

    assert any("falling back to a normal pass" in m for _, m in lines)
    assert len(result["files"]) == 2
    assert all(Path(f).parent == tmp_path / "out" for f in result["files"])


def test_a_primary_load_that_hard_exits_reports_an_error(fake, tmp_path, song):
    """A plain run has nothing to fall back to, but it must fail with a message
    the worker can pass on, not by taking the engine process down."""
    fake.hard_exit_on.add("inst_a.ckpt")
    with pytest.raises(RuntimeError) as caught:
        engine.run_separation(_job(tmp_path, deep=False), log=lambda *a, **k: None)

    assert "could not be loaded" in str(caught.value)
    assert "A" in str(caught.value)


def test_deep_clean_leaves_no_temp_folders_behind(fake, tmp_path, song, monkeypatch):
    import tempfile

    # its own temp folder, so another run on the same PC can't be mistaken for a leak
    temp = tmp_path / "temp"
    temp.mkdir()
    made = []
    real = tempfile.mkdtemp

    def spy(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    monkeypatch.setattr(tempfile, "mkdtemp", spy)
    engine.run_separation(_job(tmp_path, deep=True), log=lambda *a, **k: None)
    assert any("uvr-glow-deepclean-" in path for path in made)
    assert not list(temp.glob("uvr-glow-*"))


# --- model roles -------------------------------------------------------------

def test_karaoke_never_joins_the_group():
    models = list(_models().values())
    group = engine.instrumental_group(models[0], models=models)
    assert "karaoke.ckpt" not in [m["file"] for m in group]
    assert group[0]["file"] == "inst_a.ckpt"


def test_deux_never_takes_an_instrumental_seat():
    """Deux is the weakest of the shipped models on instrumentals, so it is
    excluded from the blend outright, even as the chosen model."""
    models = [
        {"file": "primary.ckpt", "friendly": "P", "target": "instrument",
         "stems": ["instrument", "vocals"], "loadable": True},
        {"file": "becruily_deux.ckpt", "friendly": "Deux", "target": None,
         "stems": ["Vocals", "Instrumental"], "loadable": True},
        {"file": "Fullness.ckpt", "friendly": "Full", "target": "Instrumental",
         "stems": ["Instrumental", "Vocals"], "loadable": True},
    ]
    seated = [m["file"] for m in engine.instrumental_group(models[0], models=models)]
    assert seated == ["primary.ckpt", "Fullness.ckpt"], seated

    # ...and it does not sneak in by leading either
    as_lead = [m["file"] for m in engine.instrumental_group(models[1], models=models)]
    assert "becruily_deux.ckpt" not in as_lead, as_lead


def test_the_trio_locks_in_its_preferred_order():
    """The named trio is the whole instrumental group, the rest following in
    PREFERRED_INSTRUMENTAL_MODELS order behind whichever of them leads.

    Fullness leads that order: it is the body-first model and this app is tuned
    for fullness, so it takes the better seat over Flowers, which is the
    vocal-removal model. The two trade bleed against body."""
    models = [
        {"file": "inst_gaboxFlowersV10.ckpt", "friendly": "Flowers", "target": "Instrumental",
         "stems": ["Instrumental", "Vocals"], "loadable": True},
        {"file": "Fullness.ckpt", "friendly": "Full", "target": "Instrumental",
         "stems": ["Instrumental", "Vocals"], "loadable": True},
        {"file": "bs_roformer_inst_hyperacev2.ckpt", "friendly": "HyperACE", "target": "Instrumental",
         "stems": ["Instrumental", "Vocals"], "loadable": True},
    ]
    order = [m["file"] for m in engine.instrumental_group(models[2], models=models)]
    assert order == [
        "bs_roformer_inst_hyperacev2.ckpt",
        "Fullness.ckpt",
        "inst_gaboxFlowersV10.ckpt",
    ], order

    # whichever model leads moves to the front, the rest keep their order
    order = [m["file"] for m in engine.instrumental_group(models[1], models=models)]
    assert order[0] == "Fullness.ckpt"


def test_the_lead_weight_is_picked_per_model():
    assert engine.lead_weight({"file": "Fullness.ckpt"}) == engine.LEAD_WEIGHTS["Fullness"]
    assert (
        engine.lead_weight({"file": "inst_gaboxFlowersV10.ckpt"})
        == engine.LEAD_WEIGHTS["inst_gaboxFlowersV10"]
    )
    assert (
        engine.lead_weight({"file": "bs_roformer_inst_hyperacev2.ckpt"})
        == engine.LEAD_WEIGHTS["bs_roformer_inst_hyperace"]
    )
    assert engine.lead_weight({"file": "whatever.ckpt"}) == engine.DEFAULT_LEAD_WEIGHT


def test_the_lead_weight_reaches_the_combine(fake, tmp_path, song, monkeypatch):
    """The chosen model's weight is what the combine is actually handed, and
    the combine is the lead-weighted one so the weight is never a dead number."""
    import refine

    seen = {}
    real = refine.combine_stems

    def spy(waveforms, **kwargs):
        seen.update(kwargs)
        return real(waveforms, **kwargs)

    monkeypatch.setattr(refine, "combine_stems", spy)
    engine.run_separation(_job(tmp_path, deep=True), log=lambda *a, **k: None)

    assert seen["mode"] == "full"
    assert seen["primary_weight"] == engine.DEFAULT_LEAD_WEIGHT


def test_the_combine_mode_reaches_the_blend(fake, tmp_path, song, monkeypatch):
    """The mode the row picked is what combine_stems is handed, not a literal."""
    import refine

    seen = {}
    real = refine.combine_stems

    def spy(waveforms, **kwargs):
        seen.clear()
        seen.update(kwargs)
        return real(waveforms, **kwargs)

    monkeypatch.setattr(refine, "combine_stems", spy)
    engine.run_separation(
        _job(tmp_path, deep=True, combine_mode="blend"), log=lambda *a, **k: None
    )

    assert seen["mode"] == "blend"


def test_an_unknown_combine_mode_falls_back_instead_of_sinking_the_run(
    fake, tmp_path, song, monkeypatch
):
    import refine

    seen = {}
    real = refine.combine_stems

    def spy(waveforms, **kwargs):
        seen.clear()
        seen.update(kwargs)
        return real(waveforms, **kwargs)

    monkeypatch.setattr(refine, "combine_stems", spy)
    engine.run_separation(
        _job(tmp_path, deep=True, combine_mode="magic"), log=lambda *a, **k: None
    )

    assert seen["mode"] == engine.DEFAULT_COMBINE_MODE


def test_the_combine_mode_lookup_trims_and_falls_back():
    assert engine.combine_mode(" BLEND ")["key"] == "blend"
    assert engine.combine_mode(None)["key"] == engine.DEFAULT_COMBINE_MODE
    assert engine.combine_mode("magic")["key"] == engine.DEFAULT_COMBINE_MODE
    # the phrase is what the log says the blend is doing, so it may not be empty
    for entry in engine.COMBINE_MODES.values():
        assert entry["phrase"] and entry["label"] and entry["key"]


def test_the_real_instrumental_group_seats_fullness_over_deux():
    models = engine.list_models()
    if not models:
        pytest.skip("no models on disk")
    files = [m["file"] for m in models]
    vocal = [m["file"] for m in engine.vocal_group(models=models)]
    seated = [
        m["file"]
        for m in engine.instrumental_group(models[0], models=models, vocal_files=vocal)
    ][: engine.DEFAULT_SETTINGS["ensemble_members"]]
    if "Fullness.ckpt" in files:
        assert "Fullness.ckpt" in seated, seated
    if "becruily_deux.ckpt" in vocal:
        assert "becruily_deux.ckpt" not in seated, seated


def test_the_vocal_sweep_can_be_turned_off(fake, tmp_path, song):
    """Isolates the two stages: the blend alone versus the blend plus subtraction."""
    job = _job(tmp_path, deep=True)
    job["settings"]["vocal_sweep"] = False
    lines, log = _log_lines()
    result = engine.run_separation(job, log=log)

    separates = [c[1] for c in fake.calls if c[0] == "separate"]
    assert separates == ["inst_a.ckpt", "inst_b.ckpt", "inst_c.ckpt"], separates
    assert not any("vocal side" in m for _, m in lines)
    assert not any("hunting leftover vocals" in m for _, m in lines)
    assert len(result["files"]) == 1


# --- the glue stage ----------------------------------------------------------

def test_glue_folds_a_little_of_the_mix_back_in(fake, tmp_path, song):
    """Glue moves the file, and the fold it defaults to must not drag the vocal
    back up while it does.

    Both runs keep the loudness match off, or the level would move underneath
    the measurement and the only difference left to read would be the fold.
    """
    lines, log = _log_lines()
    plain = engine.run_separation(
        _job(
            tmp_path,
            deep=True,
            glue=False,
            out=tmp_path / "plain",
            loudness_align=False,
        ),
        log=lambda *a, **k: None,
    )
    glued = engine.run_separation(
        _job(tmp_path, deep=True, out=tmp_path / "glued", glue=True, loudness_align=False),
        log=log,
    )

    plain_audio, _ = sf.read(plain["files"][0], always_2d=True)
    glued_audio, _ = sf.read(glued["files"][0], always_2d=True)
    n = min(len(plain_audio), len(glued_audio))

    assert not np.allclose(plain_audio[:n], glued_audio[:n])
    assert any("glue on" in m for _, m in lines)
    # the fold is middle-safe, and the largest thing in the reference's
    # difference is the voice, so it must stay where it was. The couple of
    # tenths of a percent of movement left is the tilt's shoulder plus the
    # fold's soft edge, not the voice coming back.
    assert (
        _band_level(glued_audio[:n, 0], 650, 750)
        <= 1.02 * _band_level(plain_audio[:n, 0], 650, 750)
    )


def test_the_gated_fold_refuses_the_voice_a_full_fold_hands_back(fake, tmp_path, song):
    """The whole reason the gated fold exists, measured on a real run: a
    full-band fold puts the reference's difference back in unconditionally, and
    on a mix whose difference is mostly a voice that means the voice."""
    gated = engine.run_separation(
        _job(tmp_path, deep=True, glue=True, glue_mode="gated", out=tmp_path / "gated"),
        log=lambda *a, **k: None,
    )
    full = engine.run_separation(
        _job(tmp_path, deep=True, glue=True, glue_mode="full", out=tmp_path / "full"),
        log=lambda *a, **k: None,
    )
    gated_audio, _ = sf.read(gated["files"][0], always_2d=True)
    full_audio, _ = sf.read(full["files"][0], always_2d=True)
    n = min(len(gated_audio), len(full_audio))

    assert _band_level(full_audio[:n, 0], 650, 750) > _band_level(gated_audio[:n, 0], 650, 750)


def test_glue_can_be_turned_off(fake, tmp_path, song):
    lines, log = _log_lines()
    result = engine.run_separation(_job(tmp_path, deep=True, glue=False), log=log)
    assert len(result["files"]) == 1
    assert not any("glue" in m for _, m in lines)


def test_glue_degrades_when_there_is_no_reference_to_fold_in(fake, tmp_path, song):
    """When no pass wrote a second half, there is nothing to reconstruct the
    mix from and the glue stage has to stand down instead of guessing."""
    fake._models["inst_a.ckpt"]["stems"] = ["Instrumental"]
    fake._models["inst_b.ckpt"]["stems"] = ["Instrumental"]
    fake._models["inst_c.ckpt"]["stems"] = ["Other"]
    lines, log = _log_lines()
    result = engine.run_separation(_job(tmp_path, deep=True, glue=True), log=log)

    assert len(result["files"]) == 1
    assert any("glue skipped" in m for _, m in lines)
    assert not any("glue on" in m for _, m in lines)


def test_glue_runs_on_a_single_pass_too(fake, tmp_path, song):
    """The fold-back is a stage of the run, not a feature of the blend, so a
    single pass has to get it as well. It used to be dropped on the floor there
    while the toggle still claimed it was on.

    The claim that it moves the stem toward the mix is made with the full-band
    fold, because that is the fold that adds the whole difference. The default
    gated fold refuses the largest part of that difference on purpose, which is
    the next test's business.
    """
    # a model that leaves vocal behind in its instrumental, so folding a little
    # of the real mix back in has somewhere to go
    model = "inst_c.ckpt"
    lines, log = _log_lines()
    plain = engine.run_separation(
        _job(tmp_path, model=model, deep=False, loudness_align=False, out=tmp_path / "plain"),
        log=lambda *a, **k: None,
    )
    glued = engine.run_separation(
        _job(
            tmp_path,
            model=model,
            deep=False,
            glue=True,
            glue_mode="full",
            loudness_align=False,
            out=tmp_path / "glued",
        ),
        log=log,
    )

    plain_audio, _ = sf.read(plain["files"][0], always_2d=True)
    glued_audio, _ = sf.read(glued["files"][0], always_2d=True)
    n = min(len(plain_audio), len(glued_audio))

    # both of the model's stems come back, only the instrumental moved
    assert len(glued["files"]) == 2
    assert not np.allclose(plain_audio[:n], glued_audio[:n])
    assert any("glue on" in m for _, m in lines)
    # it is not a deep-clean run, so it must not borrow deep clean's label
    assert not any("Deep clean" in m for _, m in lines)

    # measured against the mix that went in, which is what the glue stage claims
    # to be putting back: the glued stem is the closer of the two
    mix = sf.read(str(song), always_2d=True)[0][:n, 0]
    assert _err(glued_audio[:n, 0], mix) < _err(plain_audio[:n, 0], mix)


def test_the_gated_fold_keeps_the_voice_band_where_the_full_fold_lifts_it(fake, tmp_path, song):
    """The difference between the two folds is measurable on a single pass: the
    gated one keeps the voice band where it is while the full-band one lifts it."""
    model = "inst_c.ckpt"
    gated = engine.run_separation(
        _job(
            tmp_path,
            model=model,
            deep=False,
            glue=True,
            glue_mode="gated",
            loudness_align=False,
            out=tmp_path / "gated",
        ),
        log=lambda *a, **k: None,
    )
    full = engine.run_separation(
        _job(
            tmp_path,
            model=model,
            deep=False,
            glue=True,
            glue_mode="full",
            loudness_align=False,
            out=tmp_path / "full",
        ),
        log=lambda *a, **k: None,
    )
    gated_audio, _ = sf.read(gated["files"][0], always_2d=True)
    full_audio, _ = sf.read(full["files"][0], always_2d=True)
    n = min(len(gated_audio), len(full_audio))

    assert _band_level(full_audio[:n, 0], 650, 750) > _band_level(gated_audio[:n, 0], 650, 750)


def test_glue_does_not_make_a_single_pass_read_as_two_passes(fake, tmp_path, song):
    """The bar is split so it can reserve room for the fold-back, but this is
    still one model running once and the headline has to keep saying so."""
    seen = []
    engine.run_separation(
        _job(tmp_path, deep=False, glue=True), log=lambda *a, **k: None, activity=seen.append
    )
    assert not any("pass" in text for text in seen)
    assert "Finishing" in seen


def test_the_glue_fold_mode_reaches_the_stage(fake, tmp_path, song, monkeypatch):
    """The setting reaches the fold, and the run says which fold it used."""
    import refine

    seen = {}
    real = refine.restore_glue

    def spy(instrumental, reference, **kwargs):
        seen.clear()
        seen.update(kwargs)
        return real(instrumental, reference, **kwargs)

    monkeypatch.setattr(refine, "restore_glue", spy)
    lines, log = _log_lines()
    engine.run_separation(
        _job(tmp_path, deep=True, glue=True, glue_mode="center"), log=log
    )

    assert seen["center_safe"] is True
    assert seen["gated"] is False
    assert any("Middle-safe" in m for _, m in lines), lines


def test_glue_defaults_to_the_center_fold(fake, tmp_path, song, monkeypatch):
    """A run with no explicit fold mode lands on the shipped default: the
    middle-safe fold, which puts the sides and the low body back while leaving
    the middle alone."""
    import refine

    seen = {}
    real = refine.restore_glue

    def spy(instrumental, reference, **kwargs):
        seen.clear()
        seen.update(kwargs)
        return real(instrumental, reference, **kwargs)

    monkeypatch.setattr(refine, "restore_glue", spy)
    lines, log = _log_lines()
    engine.run_separation(_job(tmp_path, deep=True, glue=True), log=log)

    assert seen["center_safe"] is True
    assert seen["gated"] is False
    assert any("Middle-safe" in m for _, m in lines), lines


def test_the_fold_mode_reaches_a_single_pass_too(fake, tmp_path, song, monkeypatch):
    """Glue belongs to every run, so its fold does as well."""
    import refine

    seen = {}
    real = refine.restore_glue

    def spy(instrumental, reference, **kwargs):
        seen.clear()
        seen.update(kwargs)
        return real(instrumental, reference, **kwargs)

    monkeypatch.setattr(refine, "restore_glue", spy)
    engine.run_separation(
        _job(tmp_path, deep=False, glue=True, glue_mode="center"),
        log=lambda *a, **k: None,
    )

    assert seen["center_safe"] is True
    assert seen["gated"] is False


def test_a_separating_step_keeps_climbing_to_the_top_of_its_slice():
    """The bar's job during a pass is to move, and to stop short of the top so
    the finishing slice still has somewhere to go. An even split of the two
    steps left the bar at 50% for the whole run."""
    seen = []
    reporter = engine._PassProgress(lambda done, total: seen.append(done), lambda text: None)
    reporter.start(
        1, 2, stage="Separating", pass_index=1, pass_count=1, share=1.0 - engine.FINISHING_SHARE
    )
    reporter.tick(50, 100)
    reporter.tick(100, 100)
    reporter.start(
        2, 2, stage="Finishing", pass_index=1, pass_count=1, share=engine.FINISHING_SHARE
    )
    reporter.tick(1, 1)

    assert seen == [0, 475, 950, 950, 1000], seen


def test_equal_steps_still_get_equal_slices():
    """Deep clean cuts its bar by pass, and nothing about that changed."""
    seen = []
    reporter = engine._PassProgress(lambda done, total: seen.append(done), lambda text: None)
    reporter.start(1, 4)
    reporter.tick(1, 1)
    reporter.start(2, 4)
    reporter.tick(1, 1)
    reporter.start(3, 4)
    reporter.tick(1, 1)
    reporter.start(4, 4)
    reporter.tick(1, 1)

    assert seen == [0, 250, 250, 500, 500, 750, 750, 1000], seen


def test_glue_folds_the_input_in_when_the_model_writes_one_stem(fake, tmp_path, song):
    """A model that only writes the instrumental leaves nothing to sum back
    into the mix, and the input file is the very signal the model heard, so the
    fold-back happens rather than standing down on a technicality."""
    fake._models["inst_a.ckpt"]["stems"] = ["Instrumental"]
    lines, log = _log_lines()
    result = engine.run_separation(_job(tmp_path, deep=False, glue=True), log=log)

    assert len(result["files"]) == 1
    assert any("glue on" in m for _, m in lines), lines
    assert not any("glue skipped" in m for _, m in lines), lines


def test_a_glued_run_gives_the_finishing_a_sliver_of_the_bar(fake, tmp_path, song):
    """A model pass is minutes and the fold-back is seconds, so an even split
    parks the bar at the halfway mark for the whole run and then jumps."""
    events = []
    state = {"done": 0}

    def progress(done, _total):
        state["done"] = done

    def activity(text):
        events.append((text, state["done"]))

    engine.run_separation(
        _job(tmp_path, deep=False, glue=True),
        log=lambda *a, **k: None,
        progress=progress,
        activity=activity,
    )

    bar = [done for _, done in events]
    assert bar == sorted(bar), bar  # the bar never goes backwards
    assert bar[-1] == 1000
    # the model owns 19 steps of 20, so the bar is at 95% when it hands over
    # rather than at the 50% an even split left it at
    finishing = [done for text, done in events if text.startswith("Finishing")]
    assert finishing, events
    assert finishing[0] >= 900, events


def test_glue_folds_the_input_in_when_the_run_writes_one_stem(fake, tmp_path, song):
    """A run set to one stem has no second half to sum back into the mix, and
    the original file is the very signal the model heard, so the fold-back
    happens instead of standing down."""
    lines, log = _log_lines()
    engine.run_separation(
        _job(tmp_path, deep=False, glue=True, stem="Instrumental", out=tmp_path / "on"), log=log
    )
    engine.run_separation(
        _job(tmp_path, deep=False, glue=False, stem="Instrumental", out=tmp_path / "off"),
        log=lambda *a, **k: None,
    )

    assert any("glue on" in m for _, m in lines), lines
    assert not any("glue skipped" in m for _, m in lines), lines

    glued = sf.read(str(next((tmp_path / "on").glob("Instrumental_*.wav"))))[0]
    plain = sf.read(str(next((tmp_path / "off").glob("Instrumental_*.wav"))))[0]
    assert not np.allclose(glued, plain), "the fold-back changed nothing"


def test_glue_still_stands_down_when_the_input_is_not_what_the_model_heard(
    fake, tmp_path, song, monkeypatch
):
    """A pitch shift means the model heard something the file does not hold, so
    folding the file in would be folding a different signal into the stem."""
    monkeypatch.setattr(_FakeInstance, "pitch_shift", 3, raising=False)
    lines, log = _log_lines()
    engine.run_separation(
        _job(tmp_path, deep=False, glue=True, stem="Instrumental"), log=log
    )

    assert any("glue skipped" in m for _, m in lines), lines
    assert any("pitch shift" in m for _, m in lines), lines
    assert not any("glue on" in m for _, m in lines), lines


def test_glue_resamples_a_48k_input_instead_of_standing_down(fake, tmp_path):
    """Most recordings are 48k and the models run at 44.1k, so refusing here
    quietly turned the stage off for most of the catalogue. The fold has to
    arrive at the run's rate, and at the right speed once it does."""
    from fractions import Fraction

    file_rate = 48000
    tone = 1000.0
    seconds = 2
    path = tmp_path / "song.wav"
    t = np.arange(int(file_rate * seconds)) / file_rate
    sf.write(str(path), np.column_stack([np.sin(2 * np.pi * tone * t)] * 2), file_rate)

    target = 44100
    reference, reason = engine._input_reference(str(path), fake, target)
    assert reference is not None, reason

    # the same span of time, at the run's rate
    expected = int(round(seconds * target))
    assert abs(reference.shape[1] - expected) <= 2, reference.shape

    # and still the same note. A rate mix-up would slide it a semitone and a
    # half, which is the whole reason this is not simply read straight in.
    window = reference[0] * np.hanning(reference.shape[1])
    spectrum = np.abs(np.fft.rfft(window))
    peak_hz = np.fft.rfftfreq(reference.shape[1], d=1.0 / target)[int(np.argmax(spectrum))]
    assert abs(peak_hz - tone) < 2.0, f"folded at {peak_hz:.1f} Hz, expected {tone}"

    ratio = Fraction(target, file_rate)
    assert (ratio.numerator, ratio.denominator) == (147, 160), ratio


def test_a_48k_run_glues_rather_than_skipping(fake, tmp_path):
    """End to end: the mismatched-rate input used to log a skip, and that skip is
    the whole feature being off for anyone with a 48k file."""
    file_rate = 48000
    t = np.arange(file_rate * 2) / file_rate
    path = tmp_path / "song48.wav"
    sf.write(str(path), np.column_stack([np.sin(2 * np.pi * 220 * t)] * 2), file_rate)

    lines, log = _log_lines()
    job = _job(tmp_path, deep=False, glue=True, stem="Instrumental", out=tmp_path / "o")
    job["input"] = str(path)
    engine.run_separation(job, log=log)

    assert not any("glue skipped" in m for _, m in lines), lines
    assert any("glue on" in m for _, m in lines), lines


def test_vocal_model_detection():
    """The dedicated vocals model leads, ahead of the generalist."""
    models = list(_models().values())
    assert engine.vocal_group(models=models)[0]["file"] == VOC_HYPERACE


def test_vocal_group_prefers_the_named_models():
    models = [
        {"file": "some_other_voc.ckpt", "friendly": "Other", "target": "vocals",
         "stems": ["vocals", "instrument"], "loadable": True},
        {"file": VOC_HYPERACE, "friendly": "HyperACE voc", "target": "vocals",
         "stems": ["vocals", "instrument"], "loadable": True},
        {"file": "becruily_deux.ckpt", "friendly": "Deux", "target": None,
         "stems": ["Vocals", "Instrumental"], "loadable": True},
    ]
    group = engine.vocal_group(models=models)
    # three seats, so the unnamed fallback model gets one: a vote needs a third
    # opinion to be worth more than a pair's average
    assert [m["file"] for m in group] == [
        VOC_HYPERACE,
        "becruily_deux.ckpt",
        "some_other_voc.ckpt",
    ]


def test_vocal_group_skips_karaoke_and_unloadable_members():
    models = [
        {"file": "Karaoke_GaboxV2.ckpt", "friendly": "K", "target": "Instrumental",
         "stems": ["Instrumental", "Vocals"], "loadable": True},
        {"file": "becruily_deux.ckpt", "friendly": "Deux", "target": None,
         "stems": ["Vocals", "Instrumental"], "loadable": False},
        {"file": "plain_voc.ckpt", "friendly": "P", "target": "vocals",
         "stems": ["vocals", "instrument"], "loadable": True},
    ]
    assert [m["file"] for m in engine.vocal_group(models=models)] == ["plain_voc.ckpt"]


def test_a_dedicated_vocals_model_outranks_a_general_one():
    models = [
        {"file": "generic.ckpt", "friendly": "G", "target": None,
         "stems": ["Vocals", "Instrumental"], "loadable": True},
        {"file": "dedicated.ckpt", "friendly": "D", "target": "vocals",
         "stems": ["vocals", "instrument"], "loadable": True},
    ]
    assert [m["file"] for m in engine.vocal_group(models=models)] == ["dedicated.ckpt", "generic.ckpt"]


def test_the_voice_is_capped_at_max_vocal_members():
    models = [
        {"file": f"m{i}.ckpt", "friendly": str(i), "target": "vocals",
         "stems": ["vocals", "instrument"], "loadable": True}
        for i in range(4)
    ]
    assert len(engine.vocal_group(models=models)) == engine.MAX_VOCAL_MEMBERS


def _ui():
    ui = Path(__file__).resolve().parents[1] / "ui"
    return [(ui / name).read_text(encoding="utf-8") for name in ("index.html", "app.js", "mock.js")]


def test_every_setting_the_ui_writes_is_real_and_in_the_preview():
    """A missing element makes el(...) null and breaks renderSettings outright,
    and a misspelt key saves nothing."""
    import re

    html, js, mock = _ui()
    toggles = re.findall(r'\{ id: "([\w-]+)", key: "(\w+)" \}', js)
    assert {key for _, key in toggles} >= {"delimit", "glue", "gpu", "vocal_sweep", "use_torch_compile"}
    for element, key in toggles:
        assert f'id="{element}"' in html, element
        assert key in engine.DEFAULT_SETTINGS, key
    choices = re.findall(r'renderChoice\("([\w-]+)", "([\w-]+)", \w+, "(\w+)"', js)
    assert {key for _, _, key in choices} == {"cleanup_preset", "combine_mode", "member_tta", "glue_mode"}
    for row, note, key in choices:
        assert f'id="{row}"' in html and f'id="{note}"' in html, row
        assert key in engine.DEFAULT_SETTINGS, key
    for key in ("hole_fill", "complement_member", "loudness_align"):
        assert key in js and key in engine.DEFAULT_SETTINGS, key

    preview = re.search(r"const DEFAULT_SETTINGS = \{(.*?)\n  \};", mock, re.S).group(1)
    assert set(re.findall(r"^    (\w+):", preview, re.M)) == set(engine.DEFAULT_SETTINGS)


def test_every_element_the_ui_looks_up_exists():
    import re

    html, js, _ = _ui()
    ids = set(re.findall(r'id="([\w-]+)"', html))
    assert not set(re.findall(r'\bel\("([\w-]+)"\)', js)) - ids


def test_the_sound_choice_writes_both_switches():
    """Blend, One model and Deep clean are one choice over two settings, so a
    pick has to settle both or the engine and the screen disagree."""
    _, js, _ = _ui()
    assert 'state.settings.blend = key === "blend"' in js
    assert 'state.settings.deep_clean = key === "deep"' in js


def test_the_mode_choices_match_the_engine():
    import re

    _, js, _ = _ui()
    for const, table in (
        ("PRESETS", engine.CLEANUP_PRESETS),
        ("GLUE_MODES", engine.GLUE_MODES),
        ("TTA_MODES", engine.TTA_MODES),
    ):
        block = re.search(rf"const {const} = \[(.*?)\];", js, re.S).group(1)
        assert set(re.findall(r'key: "(\w+)"', block)) == set(table), const


def test_the_glue_note_names_the_real_amount():
    import refine

    html, _, _ = _ui()
    assert f"Adds {round(refine.GLUE_AMOUNT * 100)}% of the original song back in" in html


def test_the_overlap_field_is_capped():
    """Every step of overlap multiplies the work for every model in the group,
    so the field may not offer a value that turns a run into an afternoon."""
    ui = Path(__file__).resolve().parents[1] / "ui"
    html = (ui / "index.html").read_text(encoding="utf-8")
    js = (ui / "app.js").read_text(encoding="utf-8")

    assert 'id="overlap"' in html
    assert 'max="12"' in html
    assert "const OVERLAP_MAX = 12;" in js
    assert "const OVERLAP_MIN = 2;" in js
    # the spinner's cap is not the cap: a typed value is clamped in the cast
    assert "Math.min(OVERLAP_MAX, Math.max(OVERLAP_MIN, parseInt(v, 10)))" in js
    # a clamped entry snaps back to what was stored instead of sitting there
    # disagreeing with the run about to use it
    assert 'field.addEventListener("blur"' in js
    assert "renderSettings();\n        flushPersist();" in js


def test_stem_roles():
    assert engine.stem_role("Other") == "instrumental"
    assert engine.stem_role("instrument") == "instrumental"
    assert engine.stem_role("Vocals") == "vocals"
    assert engine.stem_role("drums") == "other"


def test_real_models_on_disk_split_into_the_right_roles():
    """Guards the model-selection against the actual shipped model files."""
    models = engine.list_models()
    if not models:
        pytest.skip("no models on disk")
    files = [m["file"] for m in models]
    group = [m["file"] for m in engine.instrumental_group(models[0], models=models)]
    vocal = [m["file"] for m in engine.vocal_group(models=models)]

    for name in files:
        if "karaoke" in name.lower():
            assert name not in group
            assert name not in vocal
    # the vocal side is led by the dedicated vocals model, with deux second
    if VOC_HYPERACE in files:
        assert vocal[0] == VOC_HYPERACE, vocal
    if "becruily_deux.ckpt" in files:
        assert "becruily_deux.ckpt" in vocal, vocal
    if "bs_roformer_inst_hyperacev2.ckpt" in files:
        assert "bs_roformer_inst_hyperacev2.ckpt" in group
        # an instrumental model must never be used to hunt vocals
        assert "bs_roformer_inst_hyperacev2.ckpt" not in vocal


def test_make_separator_uses_soundfile_for_lossless_formats_and_pydub_for_mp3(
    monkeypatch, tmp_path
):
    """write_audio_pydub truncates every stem to int16 before calling ffmpeg, so
    WAV and FLAC runs must use soundfile directly."""
    import audio_separator.separator as sep_mod

    seen = []

    class DummySeparator:
        def __init__(self, **kwargs):
            seen.append(kwargs)

    monkeypatch.setattr(sep_mod, "Separator", DummySeparator)

    engine._make_separator({**engine.DEFAULT_SETTINGS, "output_format": "FLAC"}, tmp_path)
    engine._make_separator({**engine.DEFAULT_SETTINGS, "output_format": "WAV"}, tmp_path)
    engine._make_separator({**engine.DEFAULT_SETTINGS, "output_format": "MP3"}, tmp_path)

    assert seen[0]["use_soundfile"] is True
    assert seen[1]["use_soundfile"] is True
    assert seen[2]["use_soundfile"] is False


def test_torch_compile_is_on_by_default_and_can_be_turned_off(monkeypatch, tmp_path):
    """The package only compiles a device/model/precision combination it has
    verified, and it says so when it declines, so handing it the flag is safe.
    What the app has to get right is that the flag arrives either way."""
    import audio_separator.separator as sep_mod

    seen = []

    class DummySeparator:
        def __init__(self, **kwargs):
            seen.append(kwargs)

    monkeypatch.setattr(sep_mod, "Separator", DummySeparator)

    engine._make_separator(engine.DEFAULT_SETTINGS, tmp_path)
    engine._make_separator({**engine.DEFAULT_SETTINGS, "use_torch_compile": False}, tmp_path)

    assert seen[0]["use_torch_compile"] is True
    assert seen[1]["use_torch_compile"] is False
    assert engine.DEFAULT_SETTINGS["use_torch_compile"] is True


def test_the_compile_toggle_is_announced_when_it_is_on(fake, tmp_path, song, monkeypatch):
    """With a working compile available, the run says what it costs the first
    time. The availability check is patched here so this tests the announcement
    rather than the machine it happens to run on."""
    monkeypatch.setattr(engine, "torch_compile_available", lambda: (True, ""))

    lines, log = _log_lines()
    engine.run_separation(_job(tmp_path, deep=False, use_torch_compile=False), log=log)
    assert not any("Torch compile" in m for _, m in lines), lines

    lines, log = _log_lines()
    engine.run_separation(
        _job(tmp_path, deep=False, use_torch_compile=True, out=tmp_path / "compiled"), log=log
    )
    assert any("Torch compile on" in m for _, m in lines), lines


def test_torch_compile_is_refused_when_the_environment_cannot_generate_kernels(
    fake, tmp_path, song, monkeypatch
):
    """On Windows there is no Triton, and asking for compile anyway measured 45%
    slower than eager because every model load paid a trace before falling back.
    So the switch is refused with the reason, and the separator never sees it."""
    monkeypatch.setattr(
        engine, "torch_compile_available", lambda: (False, "this torch has no Triton")
    )
    seen = []
    real_factory = engine._make_separator

    def spy(settings, output_dir, single_stem=None):
        seen.append(bool(settings.get("use_torch_compile")))
        return real_factory(settings, output_dir, single_stem)

    monkeypatch.setattr(engine, "_make_separator", spy)

    lines, log = _log_lines()
    engine.run_separation(
        _job(tmp_path, deep=False, use_torch_compile=True), log=log
    )

    assert seen == [False], seen
    assert any("Triton speed-up unavailable" in m for _, m in lines), lines
    assert any("no Triton" in m for _, m in lines), lines
    assert not any("Torch compile on" in m for _, m in lines), lines


def test_the_availability_check_reads_this_environment_honestly():
    ok, reason = engine.torch_compile_available()
    if ok:
        assert reason == ""
    else:
        assert reason


def test_deep_clean_writes_a_float_probe_for_the_vocal_sweep(fake, tmp_path, song):
    """The intermediate probe handed to the vocal models must stay 32-bit float
    instead of defaulting to 16-bit PCM_16, with the complement member off so
    the vocal pass is reading the blend like it always did."""
    subtypes = []
    real_separate = fake.separate

    def spy_separate(audio_file_path, custom_output_names=None):
        if Path(audio_file_path).name == "deepclean_probe.wav":
            subtypes.append(sf.info(str(audio_file_path)).subtype)
        return real_separate(audio_file_path, custom_output_names=custom_output_names)

    fake.separate = spy_separate
    engine.run_separation(
        _job(tmp_path, deep=True, vocal_sweep=True, complement_member=False),
        log=lambda *a, **k: None,
    )

    assert subtypes == ["FLOAT", "FLOAT"]


def test_the_complement_rides_on_the_vocal_pass_and_reads_the_mix(fake, tmp_path, song):
    """With the complement member on, one vocal pass answers both questions: what
    is still singing and what the mix holds that the models did not. The models
    read the input file instead of a probe, and no extra pass is run for it."""
    sources = []
    real_separate = fake.separate

    def spy_separate(audio_file_path, custom_output_names=None):
        sources.append(Path(audio_file_path).name)
        return real_separate(audio_file_path, custom_output_names=custom_output_names)

    fake.separate = spy_separate
    lines, log = _log_lines()
    engine.run_separation(
        _job(tmp_path, deep=True, vocal_sweep=True, complement_member=True), log=log
    )

    assert "deepclean_probe.wav" not in sources
    # every pass reads the input file: the three instrumental members and the two
    # vocal models, which is exactly as many passes as the sweep costs on its own
    assert sources == ["song.wav"] * 5
    assert len([c for c in fake.calls if c[0] == "separate"]) == 5
    assert any("mix-sourced instrumental" in m for _, m in lines)
    assert any("folding 2 mix-sourced" in m for _, m in lines)
    assert any("reading the input mix" in m for _, m in lines)


def test_the_complement_member_says_when_it_has_no_pass_to_ride_on(fake, tmp_path, song):
    """It needs the vocal models, and they only run for the sweep, so a run with
    the sweep off has to say so instead of quietly doing nothing."""
    lines, log = _log_lines()
    engine.run_separation(
        _job(tmp_path, deep=True, vocal_sweep=False, complement_member=True), log=log
    )
    assert any("not used this run" in m for _, m in lines), lines


# --- the stem cache ----------------------------------------------------------


def test_the_stem_cache_serves_a_second_identical_run(fake, tmp_path, song, monkeypatch):
    """The reason the fullness chain can be tuned at all: a repeat of the same
    models on the same file costs the DSP stages instead of another round of
    model passes. Content-addressed, because the probe and the cascade input are
    written fresh every run and a timestamp would never match."""
    monkeypatch.setenv(engine.STEM_CACHE_ENV, str(tmp_path / "cache"))
    first = engine.run_separation(
        _job(tmp_path, deep=True, out=tmp_path / "one"), log=lambda *a, **k: None
    )
    passes = len([c for c in fake.calls if c[0] == "separate"])
    assert passes == 3
    entries = list((tmp_path / "cache").glob("*/meta.json"))
    assert len(entries) == 3, entries

    lines, log = _log_lines()
    second = engine.run_separation(_job(tmp_path, deep=True, out=tmp_path / "two"), log=log)

    assert len([c for c in fake.calls if c[0] == "separate"]) == passes
    assert sum(1 for _, m in lines if "came from the stem cache" in m) == 3, lines
    served, _ = sf.read(second["files"][0], always_2d=True)
    fresh, _ = sf.read(first["files"][0], always_2d=True)
    n = min(len(served), len(fresh))
    assert np.allclose(served[:n], fresh[:n], atol=2e-3)


def test_the_stem_cache_is_off_unless_the_environment_asks(fake, tmp_path, song, monkeypatch):
    monkeypatch.delenv(engine.STEM_CACHE_ENV, raising=False)
    engine.run_separation(
        _job(tmp_path, deep=True, out=tmp_path / "one"), log=lambda *a, **k: None
    )
    assert not (tmp_path / "cache").exists()
    assert engine.stem_cache_dir() is None


def test_the_harness_can_sort_a_real_cache_into_members_and_vocal_estimates(
    fake, tmp_path, song, monkeypatch
):
    """What the cache replay leans on: the instrumental members by model, and the
    vocal models' own estimates, which are the mask the proxy meter rests on."""
    import bench_fullness

    monkeypatch.setenv(engine.STEM_CACHE_ENV, str(tmp_path / "cache"))
    engine.run_separation(
        _job(tmp_path, deep=True, vocal_sweep=True, complement_member=True),
        log=lambda *a, **k: None,
    )

    cached = bench_fullness._cached_members(tmp_path / "cache", "song")
    assert sorted(cached["members"]) == ["inst_a.ckpt", "inst_b.ckpt", "inst_c.ckpt"]
    assert len(cached["vocals"]) == 2, cached["vocals"]

    residual = bench_fullness._consensus_residual(cached["vocals"], SR)
    assert residual is not None
    assert residual.shape[0] == 1
    assert float(np.max(np.abs(residual))) > 0.0


def test_resample_to_lines_a_source_up_with_the_rate_the_models_ran_at():
    """A 48k source and a 44.1k separation cannot be compared, or folded into
    each other, until something has moved one of them."""
    import refine

    x = refine.as_channels_first(_music())
    moved = engine.resample_to(x, SR, 44100)
    assert moved is not None
    assert moved.shape[1] == pytest.approx(x.shape[1] * 2.0, rel=0.01)
    assert engine.resample_to(x, SR, SR).shape == x.shape


# --- test-time augmentation ---------------------------------------------------


def test_tta_averages_the_transformed_passes(fake, tmp_path, song):
    """Parity inversion is one extra pass per member, and the average of an
    exactly odd estimator's two answers is the plain answer, so the file has to
    come out where the single-pass run put it."""
    plain = engine.run_separation(
        _job(tmp_path, deep=True, member_tta="off", loudness_align=False, out=tmp_path / "off"),
        log=lambda *a, **k: None,
    )
    plain_passes = len([c for c in fake.calls if c[0] == "separate"])
    assert plain_passes == 3
    fake.calls.clear()

    lines, log = _log_lines()
    tta = engine.run_separation(
        _job(
            tmp_path,
            deep=True,
            member_tta="parity",
            loudness_align=False,
            out=tmp_path / "parity",
        ),
        log=log,
    )
    assert len([c for c in fake.calls if c[0] == "separate"]) == 6
    assert sum(1 for _, m in lines if "averaged 2 passes" in m) == 3, lines

    plain_audio, _ = sf.read(plain["files"][0], always_2d=True)
    tta_audio, _ = sf.read(tta["files"][0], always_2d=True)
    n = min(len(plain_audio), len(tta_audio))
    assert np.allclose(plain_audio[:n], tta_audio[:n], atol=2e-3)


def test_the_swap_variant_needs_two_channels_and_says_so_by_skipping(fake, tmp_path):
    """A mono file has nothing to swap, so the swap pass stands down and the
    average is over the two runs that could happen."""
    mono = tmp_path / "mono.wav"
    sf.write(str(mono), _music() + _voice(), SR)
    lines, log = _log_lines()
    engine.run_separation(
        {
            "model": "inst_a.ckpt",
            "input": str(mono),
            "output_dir": str(tmp_path / "out"),
            "settings": {
                **engine.DEFAULT_SETTINGS,
                "deep_clean": True,
                "member_tta": "parity_swap",
                "loudness_align": False,
            },
        },
        log=log,
    )
    # three members, two passes each: the swap run never happened
    assert len([c for c in fake.calls if c[0] == "separate"]) == 6
    assert sum(1 for _, m in lines if "averaged 2 passes" in m) == 3, lines


def test_the_swap_variant_runs_its_third_pass_on_stereo(fake, tmp_path):
    stereo = tmp_path / "stereo.wav"
    left = _music() + _voice()
    sf.write(str(stereo), np.stack([left, left], axis=-1), SR)
    lines, log = _log_lines()
    engine.run_separation(
        {
            "model": "inst_a.ckpt",
            "input": str(stereo),
            "output_dir": str(tmp_path / "out"),
            "settings": {
                **engine.DEFAULT_SETTINGS,
                "deep_clean": True,
                "member_tta": "parity_swap",
                "loudness_align": False,
            },
        },
        log=log,
    )
    assert len([c for c in fake.calls if c[0] == "separate"]) == 9
    assert sum(1 for _, m in lines if "averaged 3 passes" in m) == 3, lines


# --- the cascade round trip ---------------------------------------------------


def test_the_cascade_pass_runs_the_lead_model_over_its_own_output(fake, tmp_path, song):
    """One more pass of the lead model, folded back at a fixed share, and the
    result has to move because of it."""
    plain = engine.run_separation(
        _job(tmp_path, deep=True, out=tmp_path / "plain"), log=lambda *a, **k: None
    )
    passes = len([c for c in fake.calls if c[0] == "separate"])
    assert passes == 3
    fake.calls.clear()
    lines, log = _log_lines()
    cascaded = engine.run_separation(
        _job(tmp_path, deep=True, cascade_fold=True, out=tmp_path / "cascade"), log=log
    )

    assert len([c for c in fake.calls if c[0] == "separate"]) == passes + 1
    assert any("cascade pass folded back" in m for _, m in lines), lines
    # the cascade reads its own input, not the song: that is the whole point
    assert any(c[2] == "cascade_in.wav" for c in fake.calls if c[0] == "separate")
    plain_audio, _ = sf.read(plain["files"][0], always_2d=True)
    cascaded_audio, _ = sf.read(cascaded["files"][0], always_2d=True)
    n = min(len(plain_audio), len(cascaded_audio))
    assert not np.allclose(plain_audio[:n], cascaded_audio[:n], atol=1e-4)


def test_the_cascade_refuses_a_pass_that_came_back_nearly_silent(fake, tmp_path, song):
    """A second pass that produced almost nothing is a fault, not a result, and
    folding a quarter of it in would gut the file."""
    real_separate = fake.separate

    def quiet_cascade(audio_file_path, custom_output_names=None):
        if Path(audio_file_path).name == "cascade_in.wav":
            fake.music_gain = 0.01
            try:
                return real_separate(audio_file_path, custom_output_names)
            finally:
                fake.music_gain = 1.0
        return real_separate(audio_file_path, custom_output_names)

    fake.separate = quiet_cascade
    lines, log = _log_lines()
    result = engine.run_separation(_job(tmp_path, deep=True, cascade_fold=True), log=log)
    assert result["files"]
    assert any("came back nearly silent" in m for _, m in lines), lines
    assert not any("cascade pass folded back" in m for _, m in lines), lines


# --- the run says what it did -------------------------------------------------


def test_a_run_reports_the_band_profile_and_the_pointer_to_the_chain(fake, tmp_path, song):
    lines, log = _log_lines()
    engine.run_separation(_job(tmp_path, deep=True), log=log)

    assert any("band change vs the source" in m for _, m in lines), lines
    assert any("fullness chain:" in m for _, m in lines), lines


def test_a_swept_run_reports_the_proxy_fullness_and_where_it_came_from(fake, tmp_path, song):
    """The proxy meter's premise is a vocal estimate, so the line names which
    signal produced it: the mix when the complement is on, the blend when not."""
    lines, log = _log_lines()
    engine.run_separation(
        _job(tmp_path, deep=True, vocal_sweep=True, complement_member=True), log=log
    )
    assert any("fullness vs the source, proxy over" in m for _, m in lines), lines
    assert any("vocal estimate from the mix" in m for _, m in lines), lines

    lines, log = _log_lines()
    engine.run_separation(
        _job(
            tmp_path,
            deep=True,
            vocal_sweep=True,
            complement_member=False,
            out=tmp_path / "blend",
        ),
        log=log,
    )
    assert any("vocal estimate from the blend" in m for _, m in lines), lines


def test_a_run_with_no_vocal_pass_reports_no_proxy_number(fake, tmp_path, song):
    """There is no vocal estimate to trust cells on, and inventing one would make
    the meter read whatever it liked."""
    lines, log = _log_lines()
    engine.run_separation(_job(tmp_path, deep=True, vocal_sweep=False), log=log)
    assert not any("proxy over" in m for _, m in lines), lines


def test_the_loudness_match_says_so_and_stands_down_without_a_reference(
    fake, tmp_path, song, monkeypatch
):
    lines, log = _log_lines()
    engine.run_separation(_job(tmp_path, deep=True), log=log)
    assert any("loudness matched to the source" in m for _, m in lines), lines

    monkeypatch.setattr(_FakeInstance, "pitch_shift", 2, raising=False)
    lines, log = _log_lines()
    engine.run_separation(_job(tmp_path, deep=True, out=tmp_path / "shifted"), log=log)
    assert any("loudness match skipped" in m for _, m in lines), lines
    assert not any("loudness matched to the source" in m for _, m in lines), lines


# --- the seats a settings file can move --------------------------------------


def test_deux_can_be_given_the_instrumental_seat_instead(fake, tmp_path, song):
    """Deux holds one seat or the other, never both, and the seat it holds is a
    setting because the two trades are both defensible."""
    models = list(_models().values())
    default = engine.instrumental_group(models[0], models=models)
    assert "becruily_deux.ckpt" not in [m["file"] for m in default]
    assert "becruily_deux.ckpt" in [
        m["file"] for m in engine.vocal_group(models=models)
    ]

    moved = engine.instrumental_group(models[0], models=models, seats="instrumental")
    assert "becruily_deux.ckpt" in [m["file"] for m in moved]
    # ...and it leaves the vocal side rather than answering its own question
    assert "becruily_deux.ckpt" not in [
        m["file"] for m in engine.vocal_group(models=models, seats="instrumental")
    ]

    both = engine.instrumental_group(models[0], models=models, seats="both")
    assert "becruily_deux.ckpt" in [m["file"] for m in both]
    assert "becruily_deux.ckpt" in [
        m["file"] for m in engine.vocal_group(models=models, seats="both")
    ]


def test_the_member_cap_moves_with_the_setting_and_is_clamped(fake, tmp_path, song):
    assert engine.ensemble_member_cap(4) == 4
    assert engine.ensemble_member_cap(1) == engine.ENSEMBLE_MIN
    assert engine.ensemble_member_cap(99) == engine.ENSEMBLE_MAX
    assert engine.ensemble_member_cap("junk") == engine.DEFAULT_SETTINGS["ensemble_members"]

    lines, log = _log_lines()
    engine.run_separation(
        _job(tmp_path, deep=True, ensemble_members=4, deux_seats="both"), log=log
    )
    assert len([c for c in fake.calls if c[0] == "separate"]) == 4
    assert any("4 model(s) in the group" in m for _, m in lines), lines

    lines, log = _log_lines()
    engine.run_separation(
        _job(tmp_path, deep=True, ensemble_members=2, out=tmp_path / "two"), log=log
    )
    assert any("capped at 2 models" in m for _, m in lines), lines


def test_the_low_rank_fill_is_off_until_asked_and_reaches_the_mask_when_it_is(
    fake, tmp_path, song, monkeypatch
):
    """The third estimator a carved bin can be read from: a truncated SVD of the
    band around it. It costs real arithmetic and has not earned a default, so it
    is settings-only and off, and the key has to reach the mask when it is on."""
    import refine

    seen = {}
    real = refine.soft_mask_subtract

    def spy(instrumental, residual, **kwargs):
        seen.clear()
        seen.update(kwargs)
        return real(instrumental, residual, **kwargs)

    monkeypatch.setattr(refine, "soft_mask_subtract", spy)
    engine.run_separation(
        _job(tmp_path, deep=True, vocal_sweep=True, hole_fill_lowrank=True), log=lambda *a, **k: None
    )
    assert seen["lowrank"] is True

    lines, log = _log_lines()
    engine.run_separation(
        _job(
            tmp_path,
            deep=True,
            vocal_sweep=True,
            hole_fill_lowrank=True,
            out=tmp_path / "logged",
        ),
        log=log,
    )
    assert any("hole fill + low rank" in m for _, m in lines), lines

    engine.run_separation(
        _job(tmp_path, deep=True, vocal_sweep=True, out=tmp_path / "plain"), log=lambda *a, **k: None
    )
    assert seen["lowrank"] is False


def _blend_pool():
    def model(file, target="Instrumental", stems=("Instrumental", "Vocals")):
        return {"file": file, "friendly": file, "target": target, "stems": list(stems), "loadable": True}

    return [
        model("Fullness.ckpt"),
        model("bs_roformer_inst_hyperacev2.ckpt", target="instrument", stems=("instrument", "vocals")),
        model("inst_gaboxFlowersV10.ckpt", target="Other", stems=("Other", "Vocals")),
        model("inst_gabox.ckpt"),
        model("becruily_deux.ckpt", target=None, stems=("Vocals", "Instrumental")),
        model("Karaoke_GaboxV2.ckpt"),
        model("bs_roformer_voc_hyperacev2.ckpt", target="vocals", stems=("vocals", "instrument")),
    ]


def test_hand_picked_blend_order_leads_in_the_order_given():
    pool = _blend_pool()
    order = ["becruily_deux.ckpt", "inst_gabox.ckpt", "Fullness.ckpt"]
    group = engine.instrumental_group(pool[0], models=pool, order=order)
    # deux is excluded by default, but a hand pick seats it
    assert [m["file"] for m in group[:3]] == order


def test_partial_blend_order_fills_the_rest_automatically():
    pool = _blend_pool()
    group = engine.instrumental_group(pool[0], models=pool, order=["inst_gabox.ckpt"])
    assert [m["file"] for m in group[:3]] == [
        "inst_gabox.ckpt",
        "Fullness.ckpt",
        "bs_roformer_inst_hyperacev2.ckpt",
    ]


def test_blend_order_ignores_models_that_cannot_blend():
    pool = _blend_pool()
    order = ["Karaoke_GaboxV2.ckpt", "bs_roformer_voc_hyperacev2.ckpt", "missing.ckpt", "inst_gabox.ckpt"]
    files = [m["file"] for m in engine.instrumental_group(pool[0], models=pool, order=order)]
    assert files[0] == "inst_gabox.ckpt"
    assert "Karaoke_GaboxV2.ckpt" not in files
    assert "bs_roformer_voc_hyperacev2.ckpt" not in files


def test_ensemble_order_setting_is_cleaned():
    assert engine.ensemble_order(None) == []
    assert engine.ensemble_order("Fullness.ckpt") == []
    assert engine.ensemble_order(["a", "a", " b ", ""]) == ["a", "b"]
    assert engine.DEFAULT_SETTINGS["ensemble_order"] == []
