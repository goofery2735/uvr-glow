"""Measure the fullness chain without a GPU.

Two ways in:

    synthetic   the default. Builds a known instrumental and a known vocal, fakes
                a set of models that disagree the way real ones do, and drives the
                production chain over them through engine.run_separation. The
                truth is exact there, so the numbers are the same fullness and
                bleedless the model leaderboards publish.

    cache       replays the instrumental stems a real run already produced, from a
                UVR_GLOW_STEM_CACHE folder, so the DSP can be tuned on your own
                music without paying for another round of model passes. There is
                no ground truth in that mode, so it reports the proxy meter and
                labels it as the proxy it is.

Every configuration runs the same chain, so the differences between rows are the
stages, not the material. Each row is gain matched to the truth before it is
measured, because the meter averages absolute decibels and would otherwise just
be ranking rows by level; the chain's own gain is reported beside the scores.

Usage:

    python bench_fullness.py
    python bench_fullness.py --only "hole fill"
    python bench_fullness.py --cache "%TEMP%\\uvr-glow-cache" --mix "song.flac"

The cache mode needs a run that was made with the cache on and at least one
instrumental model, which is what the loop is: run once with the cache, then
tune the tail of the chain here for as long as you like.
"""

import argparse
import contextlib
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))

import engine  # noqa: E402
import refine  # noqa: E402

SR = 22050
SECONDS = 6.0
# The rig is mastered well under full scale on purpose. A hot synthetic song
# clips at the writer's integer ceiling, and clipped audio distorts the meter
# badly enough to outrank whatever the row under test was doing.
RIG_LEVEL = 0.35


def _tone(freq, seconds=SECONDS, sr=SR, amp=0.3, phase=0.0):
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2 * np.pi * freq * t + phase)


def _percussion(seconds=SECONDS, sr=SR, seed=11):
    """A kick and a snare every half second.

    Transients are what the window choice and the body restore are arguing about,
    and a rig of sustained tones cannot tell them apart.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    out = np.zeros(len(t))
    hit = int(0.5 * sr)
    for start in range(0, len(t) - hit, hit):
        # kick: a 55 Hz thump with a fast decay
        length = int(0.12 * sr)
        span = t[start : start + length] - t[start]
        out[start : start + length] += 0.5 * np.exp(-span * 30.0) * np.sin(
            2 * np.pi * 55 * span
        )
        # snare: a broadband burst just after it
        length = int(0.05 * sr)
        out[start + int(0.25 * sr) : start + int(0.25 * sr) + length] += (
            0.25 * rng.standard_normal(length)
        )
    return out


def _instrumental(seconds=SECONDS, sr=SR, seed=7):
    """The truth, with a pad sitting right under the voice and a drum kit.

    The pad is the whole point of this rig: a separation cannot take the voice
    out of a band without taking some of what was playing there, so a truth with
    nothing under the voice would show the sweep as free and the fills as
    pointless. The drums are there because two of the stages argue about
    transients. The noise floor is light and shared, so the metric is reading
    content rather than the rig's own hiss.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    vibrato = 4 * np.sin(2 * np.pi * 0.7 * t)
    wave = (
        0.30 * np.sin(2 * np.pi * (196 + vibrato) * t)
        + 0.20 * np.sin(2 * np.pi * 392 * t)
        + 0.12 * np.sin(2 * np.pi * 784 * t)
        + 0.06 * np.sin(2 * np.pi * 1568 * t)
        # the pad under the voice, and its own second harmonic
        + 0.18 * np.sin(2 * np.pi * 700 * t + 0.9)
        + 0.06 * np.sin(2 * np.pi * 1400 * t + 0.4)
        + _percussion(seconds, sr)
        + 0.004 * rng.standard_normal(len(t))
    )
    return wave * RIG_LEVEL


def _voice(seconds=SECONDS, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    vibrato = 6 * np.sin(2 * np.pi * 5.5 * t)
    wave = 0.28 * np.sin(2 * np.pi * (700 + vibrato) * t) + 0.08 * np.sin(
        2 * np.pi * (1400 + vibrato) * t
    )
    return wave * RIG_LEVEL


class MockSeparator:
    """A separator over stems made to order, so a chain can be measured with no
    model and no GPU.

    Each member is the truth plus its own share of vocal bleed plus its own
    noise floor, which is what real members are: close agreements that differ in
    exactly the two ways the meter measures.
    """

    def __init__(self, members, truth, voice, sr=SR):
        self.members = members
        self.truth = truth
        self.voice = voice
        self.sample_rate = sr
        self.output_dir = "."
        self.output_single_stem = None
        self.model_instance = None
        self.current = None
        self.calls = []
        self._instance = None
        self.torch_device = "cpu-mock"
        self.effective_precision = "fp32"

    # the shape audio_separator's Separator presents
    def load_model(self, model_filename=None, force_reload=False):
        self.current = model_filename
        self._instance = _MockInstance(self)
        self.model_instance = self._instance

    def separate(self, audio_file_path, custom_output_names=None):
        spec = self.members[self.current]
        self.calls.append(("separate", self.current, Path(audio_file_path).name))
        out_dir = Path(self.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self._instance.audio_file_path = str(audio_file_path)
        rng = np.random.default_rng(spec["seed"])
        produced = []
        for name in spec["stems"]:
            fname = (custom_output_names or {}).get(name, name) + ".wav"
            if engine.stem_role(name) == "vocals":
                wave = spec["vocal_share"] * self.voice
            else:
                wave = self.truth + spec["bleed"] * self.voice
                # what a real separation does to the body: a touch less weight
                # below the low mids and a touch less air. This is the thing the
                # glue, the complement and the cascade exist to put back, so a
                # rig without it would score them all as pure cost.
                wave = refine.tilt_eq(
                    refine.as_channels_first(wave),
                    sr=SR,
                    low_shelf_db=-1.2,
                    high_shelf_db=-1.0,
                    low_hz=180.0,
                    high_hz=7000.0,
                )[0]
            wave = wave + spec["noise"] * rng.standard_normal(len(wave))
            # models land a few milliseconds apart, which is what the combine's
            # sub-sample alignment exists for: without this the rig would be
            # three copies of one answer and every combine mode would tie
            if spec.get("delay"):
                wave = refine.shift_fractional(wave, spec["delay"], SR)[0]
            sf.write(str(out_dir / fname), wave, self.sample_rate)
            produced.append(fname)
        self._instance.audio_file_path = None
        return produced


class _MockInstance:
    def __init__(self, separator):
        self._sep = separator
        self.output_dir = separator.output_dir
        self.audio_file_path = None

    def write_audio(self, filename, samples):
        if not self.audio_file_path:
            raise RuntimeError("no input path")
        target = Path(self.output_dir or ".")
        target.mkdir(parents=True, exist_ok=True)
        sf.write(str(target / filename), samples, self._sep.sample_rate)
        return True


def _models(bleeds=(0.16, 0.10, 0.13), noises=(0.002, 0.006, 0.004), delays=(0.0, 7.4, -5.6)):
    """Three instrumental members and one vocal model, named like the real ones
    only so the group ordering rules see something familiar.

    The bleed, the noise floor and the sub-sample delay are the three ways real
    members differ, and the first two are kept small enough that the level match
    does not dominate the meter: a member that left a third of the voice behind
    would move the level enough that every row's fullness would be reading level
    rather than spectrum.
    """
    table = {}
    names = ("Fullness.ckpt", "inst_gaboxFlowersV10.ckpt", "bs_roformer_inst_hyperacev2.ckpt")
    for index, (name, bleed, noise, delay) in enumerate(zip(names, bleeds, noises, delays)):
        table[name] = {
            "file": name,
            "friendly": f"Member {index + 1}",
            "target": "Instrumental",
            "stems": ["Instrumental", "Vocals"],
            "bleed": bleed,
            "noise": noise,
            "delay": delay,
            "vocal_share": 1.0,
            "seed": 100 + index,
        }
    vocal_name = "bs_roformer_voc_hyperacev2.ckpt"
    table[vocal_name] = {
        "file": vocal_name,
        "friendly": "Vocal model",
        "target": "vocals",
        "stems": ["vocals", "instrument"],
        "bleed": 0.0,
        "noise": 0.004,
        "delay": 3.2,
        "vocal_share": 1.0,
        "seed": 200,
    }
    return table


# Rows turn stages on one at a time, so the two newest start from off here. Stem
# protection stays off in every row: it needs a real Demucs pass.
BENCH_BASE = {"repetition_fill": False, "stem_restore": False}

# The chain, item by item, so every row is one decision rather than a mood.
CONFIGS = (
    (
        "blend only",
        {
            "hole_fill": False,
            "complement_member": False,
            "loudness_align": False,
            "glue": False,
            "glue_mode": "full",
        },
    ),
    ("gated glue", {"glue": True, "glue_mode": "gated", "hole_fill": False,
                    "complement_member": False, "loudness_align": False}),
    ("full-band glue", {"glue": True, "glue_mode": "full", "hole_fill": False,
                        "complement_member": False, "loudness_align": False}),
    ("sweep only", {"hole_fill": False, "complement_member": False,
                    "loudness_align": False, "glue": False, "vocal_sweep": True}),
    ("sweep, clean preset", {"cleanup_preset": "clean", "hole_fill": False,
                             "complement_member": False, "loudness_align": False,
                             "glue": False, "vocal_sweep": True}),
    ("sweep + hole fill", {"hole_fill": True, "complement_member": False,
                           "loudness_align": False, "glue": False, "vocal_sweep": True}),
    ("fill, clean preset", {"cleanup_preset": "clean", "hole_fill": True,
                            "complement_member": False, "loudness_align": False,
                            "glue": False, "vocal_sweep": True}),
    ("sweep + complement", {"hole_fill": False, "complement_member": True,
                            "loudness_align": False, "glue": False, "vocal_sweep": True}),
    ("cascade", {"hole_fill": False, "complement_member": False, "cascade_fold": True,
                 "loudness_align": False, "glue": False, "vocal_sweep": True}),
    ("loudness only", {"hole_fill": False, "complement_member": False,
                       "loudness_align": True, "glue": False}),
    ("multi-resolution", {"hole_fill": False, "complement_member": False,
                          "loudness_align": False, "glue": False,
                          "combine_resolution": "multi"}),
    ("repetition fill", {"hole_fill": False, "complement_member": False, "glue": False,
                         "loudness_align": False, "repetition_fill": True}),
    ("everything", {"hole_fill": True, "complement_member": True, "loudness_align": True,
                    "glue": True, "glue_mode": "gated", "vocal_sweep": True,
                    "combine_resolution": "multi"}),
)


def _measure(reference, output, sr=SR):
    """Fullness and bleedless at the reference's own level, plus the level the
    row actually landed at.

    The match is what makes the two scores comparable between rows: the meter
    averages absolute decibels, so an unmatched row is largely being ranked by
    how loud it came out. The level column is that difference, reported rather
    than hidden, because it is exactly what the loudness stage decides.
    """
    level = refine._gated_level(refine._mono(refine.as_channels_first(output)), sr) - (
        refine._gated_level(refine._mono(refine.as_channels_first(reference)), sr)
    )
    matched, _ = refine.loudness_align(output, reference, sr=sr)
    scores = refine.fullness_bleedless_multires(reference, matched, sr=sr)
    scores["level_db"] = round(float(level), 2)
    return scores


def run_synthetic(only=None, work=None):
    """Every configuration over one synthetic song, measured against the truth."""
    work = Path(work or tempfile.mkdtemp(prefix="uvr-glow-bench-"))
    truth = _instrumental()
    voice = _voice()
    mix = truth + voice
    song = work / "song.wav"
    sf.write(str(song), mix, SR)

    models = _models()
    separator = MockSeparator(models, truth, voice)
    rows = []
    table = list(models.values())
    for label, overrides in CONFIGS:
        if only and only.lower() not in label.lower():
            continue
        separator.calls.clear()
        overrides = dict(overrides)
        with _chain_on(separator, table):
            job = {
                "model": "Fullness.ckpt",
                "input": str(song),
                "output_dir": str(work / label.replace(" ", "_")),
                "settings": {
                    **engine.DEFAULT_SETTINGS,
                    **BENCH_BASE,
                    "deep_clean": True,
                    "vocal_sweep": overrides.pop("vocal_sweep", False),
                    **overrides,
                },
            }
            result = engine.run_separation(job, log=lambda *a, **k: None)
        written, _ = sf.read(result["files"][0], always_2d=True)
        rows.append((label, _measure(truth, written)))
    return rows


def _point(separator, output_dir, single_stem):
    separator.output_dir = str(output_dir)
    separator.output_single_stem = single_stem
    return separator


@contextlib.contextmanager
def _chain_on(separator, models):
    """Point the production chain at this separator, and put it back after.

    The harness is importable and the tests import it, so leaving a patched
    engine behind would quietly rewrite every later run in the same process.
    """
    saved = (engine._make_separator, engine.list_models, engine.get_model)
    engine._make_separator = (
        lambda settings, output_dir, single_stem=None: _point(separator, output_dir, single_stem)
    )
    engine.list_models = lambda: list(models)
    engine.get_model = lambda name: _pick(models, name)
    try:
        yield separator
    finally:
        engine._make_separator, engine.list_models, engine.get_model = saved


def _pick(models, name):
    for entry in models:
        if entry["file"] == name:
            return entry
    return models[0]


def _cached_members(cache_dir, base_name):
    """What a real run left in a cache folder, sorted into the two things the
    harness needs: the instrumental stems the blend is made of, and the vocal
    models' own estimates, which are what the proxy meter's mask rests on."""
    members = {}
    vocals = []
    for meta_path in Path(cache_dir).glob("*/meta.json"):
        meta = engine.read_stem_cache_meta(meta_path)
        if meta is None:
            continue
        if meta.get("variant") != "off":
            continue
        entry_base = meta.get("base_name")
        stems = {}
        for wav in sorted(meta_path.parent.glob("*.wav")):
            role = engine.stem_role(wav.stem.split("_")[0])
            stems.setdefault(role, wav)
        if entry_base == base_name and "instrumental" in stems:
            members[meta.get("model")] = stems
        elif entry_base == f"{base_name}_voxmix" and "vocals" in stems:
            vocals.append(stems["vocals"])
    return {"members": members, "vocals": vocals, "base_name": base_name}


def _consensus_residual(paths, sr):
    """One vocal estimate out of however many models left one.

    The run itself votes (a median over three or more); here a mean is enough,
    because the proxy only needs to know which cells a voice is *not* in, and
    every voter agrees about the silence.
    """
    waves = [engine._read_stem(path) for path in paths]
    if not waves:
        return None
    length = min(w.shape[1] for w in waves)
    return np.mean([w[:, :length] for w in waves], axis=0)


def run_cache(cache_dir, mix_path, only=None, truth_path=None):
    """The DSP tail over stems a real model already produced.

    Without truth_path, each row reports the proxy meter: fullness measured only
    over the cells where the vocal estimate hears nothing, plus how much of the
    spectrogram that covered. Compare those rows with each other, not against the
    leaderboard. With truth_path (a real instrumental of the same master, such as an
    official instrumental release), rows get the real fullness and bleedless scores,
    which is what the chain's constants should be tuned against.
    """
    truth = None
    if truth_path:
        truth, truth_rate = sf.read(str(truth_path), always_2d=True, dtype="float64")
        truth = truth.T
    cached = _cached_members(cache_dir, Path(mix_path).stem)
    if not cached["members"]:
        raise SystemExit(
            f"no instrumental stems for {Path(mix_path).stem!r} in {cache_dir}. "
            "Run once with UVR_GLOW_STEM_CACHE set to that folder first."
        )

    mix, mix_rate = sf.read(str(mix_path), always_2d=True, dtype="float64")
    mix = mix.T
    # The models run at their own rate and the source may not share it: every
    # cached stem was written at the separator's rate, so that is what the chain
    # has to be told it is working at.
    rate = sf.info(str(next(iter(next(iter(cached["members"].values())).values())))).samplerate
    resolver = _CacheSeparator(cached["members"], rate)
    residual = _consensus_residual(cached["vocals"], rate)
    rows = []
    for label, overrides in CONFIGS:
        if only and only.lower() not in label.lower():
            continue
        if overrides.get("vocal_sweep"):
            # the vocal half of a cached pass is keyed to the probe, which a new
            # blend will not reproduce, so the sweep cannot be replayed here
            continue
        work = Path(tempfile.mkdtemp(prefix="uvr-glow-bench-"))
        with _chain_on(resolver, resolver.model_list()):
            job = {
                "model": resolver.primary(),
                "input": str(mix_path),
                "output_dir": str(work),
                "settings": {
                    **engine.DEFAULT_SETTINGS,
                    **BENCH_BASE,
                    "deep_clean": True,
                    **{k: v for k, v in overrides.items() if k != "vocal_sweep"},
                },
            }
            result = engine.run_separation(job, log=lambda *a, **k: None)
        written, _ = sf.read(result["files"][0], always_2d=True)
        written = written.T
        # The models ran at their own rate and the source may not share it, so
        # line the two up the same way the chain lines the input file up.
        reference = engine.resample_to(mix, mix_rate, rate)
        if reference is None:
            reference = mix
        n = min(reference.shape[1], written.shape[1])
        reference, written = reference[:, :n], written[:, :n]
        if truth is not None:
            exact = engine.resample_to(truth, truth_rate, rate)
            exact = truth if exact is None else exact
            # An instrumental release is rarely sample-aligned with the album mix.
            exact = refine.align_to(written, exact, rate)
            n = min(exact.shape[1], written.shape[1])
            rows.append((label, _measure(exact[:, :n], written[:, :n], rate)))
            shutil.rmtree(work, ignore_errors=True)
            continue
        matched, gain_db = refine.loudness_align(written, reference, sr=rate)
        proxy = (
            refine.fullness_proxy(reference, matched, residual, sr=rate)
            if residual is not None
            else {"fullness": 0.0, "coverage": 0.0}
        )
        profile = refine.band_removal_profile(reference, matched, sr=rate)
        rows.append(
            (
                label,
                {
                    "fullness": proxy["fullness"],
                    "coverage": proxy["coverage"],
                    "bleedless": None,
                    "level_db": gain_db,
                    "worst_band": profile["worst_label"],
                    "worst_db": profile["worst_db"],
                },
            )
        )
        shutil.rmtree(work, ignore_errors=True)
    return rows


class _CacheSeparator:
    """Hands back stems a real run already wrote, under the names the chain asks
    for. The model is never loaded; the files are the model's own output."""

    def __init__(self, members, sample_rate):
        self.members = members
        self.sample_rate = sample_rate
        self.output_dir = "."
        self.output_single_stem = None
        self.model_instance = None
        self.current = None
        self._instance = None

    def model_list(self):
        return [
            {
                "file": name,
                "friendly": name,
                "target": "Instrumental",
                "stems": ["Instrumental", "Vocals"],
                "loadable": True,
            }
            for name in self.members
        ]

    def pick(self, name):
        for entry in self.model_list():
            if entry["file"] == name:
                return entry
        return self.model_list()[0]

    def primary(self):
        ordered = sorted(self.members, key=lambda n: (("fullness" not in n.lower()), n))
        return ordered[0]

    def load_model(self, model_filename=None, force_reload=False):
        self.current = model_filename
        self._instance = _MockInstance(self)
        self.model_instance = self._instance

    def separate(self, audio_file_path, custom_output_names=None):
        self.calls = getattr(self, "calls", [])
        self.calls.append(("separate", self.current, Path(audio_file_path).name))
        out_dir = Path(self.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self._instance.audio_file_path = str(audio_file_path)
        produced = []
        for role, source in self.members[self.current].items():
            names = custom_output_names or {}
            for stem, custom in names.items():
                if engine.stem_role(stem) != role:
                    continue
                target = out_dir / (custom + ".wav")
                shutil.copyfile(source, target)
                produced.append(target.name)
        self._instance.audio_file_path = None
        return produced


def _report(rows, heading):
    if not rows:
        print("nothing matched.")
        return
    print(heading)
    print()
    print(f"{'configuration':22s} {'fullness':>9s} {'bleedless':>10s} {'level dB':>9s}")
    for label, scores in rows:
        bleedless = scores.get("bleedless")
        bleedless_text = f"{bleedless:10.1f}" if bleedless is not None else f"{'-':>10s}"
        print(
            f"{label:22s} {scores['fullness']:9.1f} {bleedless_text} "
            f"{scores.get('level_db', 0.0):9.2f}"
        )
    print()
    print("Fullness rewards keeping content, bleedless rewards not inventing it, and")
    print("the two trade against each other by design. Scores are measured at the")
    print("reference's own level, so level is reported separately: it is how far above")
    print("or below the source the row landed before the measurement matched it.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", help="a UVR_GLOW_STEM_CACHE folder to replay")
    parser.add_argument("--mix", help="the file that cache was built from")
    parser.add_argument("--truth", help="a real instrumental of --mix, for true scores")
    parser.add_argument("--only", help="only run configurations whose name contains this")
    args = parser.parse_args(argv)

    if args.cache:
        if not args.mix:
            raise SystemExit("--cache needs --mix: the file the run started from")
        rows = run_cache(args.cache, args.mix, only=args.only, truth_path=args.truth)
        _report(
            rows,
            "Cached-stem replay against a real instrumental, so these are real scores."
            if args.truth
            else "Cached-stem replay. Proxy fullness over the cells the vocal estimate "
            "calls instrumental, so read rows against each other, not the leaderboard.",
        )
        return 0

    rows = run_synthetic(only=args.only)
    _report(
        rows,
        "Synthetic song with a known instrumental, so these are the real scores.",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
