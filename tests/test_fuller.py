"""The repetition fill, stem restore and the two fuller TTA passes."""
import numpy as np

import engine
import refine

SR = 44100


def _bar(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(SR) / SR
    tone = sum(np.sin(2 * np.pi * f * t) / (i + 1) for i, f in enumerate(rng.uniform(200, 4000, 12)))
    hit = np.exp(-t * 18) * rng.standard_normal(SR) * 0.5
    return 0.05 * (tone + hit)


def _looped(bars=16):
    """Four different one-second bars on repeat, so every bar has real other takes."""
    pattern = np.concatenate([_bar(seed) for seed in range(4)])
    wave = np.tile(pattern, bars // 4)
    return np.stack([wave, wave])


def _notch(wave, start, stop, low_hz=800.0, high_hz=2000.0):
    """Carve a band out of one stretch, the way a vocal-shaped mask would."""
    carved = wave.copy()
    freqs = np.fft.rfftfreq(refine.N_FFT, d=1.0 / SR)
    keep = (freqs < low_hz) | (freqs > high_hz)
    for ch in range(carved.shape[0]):
        z = refine._stft(carved[ch], SR, refine.N_FFT, refine.HOP)
        first = start * SR // refine.HOP
        last = stop * SR // refine.HOP
        z[:, first:last] *= keep[:, None]
        carved[ch] = refine._istft(z, SR, refine.N_FFT, refine.HOP, carved.shape[1])
    return carved


def _band_rms(wave, start, stop, low_hz=800.0, high_hz=2000.0):
    segment = wave[0, start * SR : stop * SR]
    spectrum = np.abs(np.fft.rfft(segment))
    freqs = np.fft.rfftfreq(len(segment), d=1.0 / SR)
    return float(np.sqrt(np.mean(spectrum[(freqs > low_hz) & (freqs < high_hz)] ** 2)))


def test_repetition_fill_brings_a_carved_band_back_from_other_takes():
    truth = _looped()
    carved = _notch(truth, 5, 7)
    filled, info = refine.repetition_fill(carved, truth, sr=SR)
    assert info["repeating"] > 0.5
    before = _band_rms(carved, 5, 7)
    after = _band_rms(filled, 5, 7)
    target = _band_rms(truth, 5, 7)
    assert after > before + 0.4 * (target - before)
    assert after <= target * 1.1


def test_repetition_fill_leaves_music_that_does_not_repeat_alone():
    rng = np.random.default_rng(3)
    wave = 0.05 * rng.standard_normal((2, SR * 12))
    filled, info = refine.repetition_fill(wave, wave, sr=SR)
    assert info["repeating"] == 0.0
    assert np.max(np.abs(filled - wave)) < 1e-3


def test_repetition_fill_cannot_rise_above_the_mix():
    truth = _looped()
    quiet_mix = truth * 0.25
    filled, _ = refine.repetition_fill(quiet_mix, quiet_mix, sr=SR)
    assert refine._rms(filled) <= refine._rms(quiet_mix) * 1.02


def test_stem_restore_returns_what_the_blend_lost_and_trusts_the_voice_share():
    truth = _looped()
    carved = _notch(truth, 2, 6)
    silence = np.zeros_like(truth)
    restored, added_db = refine.stem_restore(carved, truth, silence, truth, sr=SR)
    assert added_db > -60
    assert _band_rms(restored, 3, 5) > _band_rms(carved, 3, 5) * 2

    # The same stem, but the stem model calls those bins vocal: nothing should move.
    untouched, _ = refine.stem_restore(carved, truth * 0.001, truth, truth, sr=SR)
    assert refine._rms(untouched - carved) < refine._rms(carved) * 0.01


def test_new_tta_modes_are_listed_with_their_passes():
    assert engine.member_tta("pitch")["key"] == "pitch"
    assert engine.member_tta("offset")["key"] == "offset"
    assert set(engine.TTA_PASSES) == set(engine.TTA_MODES) - {"off"}


def test_pitch_resample_round_trip_is_transparent():
    from scipy import signal

    wave = _looped(4)[:, : SR * 3]
    for variant, (up, down) in engine.TTA_PITCH_RATIOS.items():
        moved = signal.resample_poly(wave, up, down, axis=1)
        back = signal.resample_poly(moved, down, up, axis=1)[:, : wave.shape[1]]
        middle = slice(SR // 2, SR * 2)
        error = refine._rms(back[:, middle] - wave[:, middle]) / refine._rms(wave[:, middle])
        # Only content above the shifted Nyquist may go missing, and there is none here.
        assert error < 0.05, variant


def test_truth_mode_scores_a_replay_against_a_real_instrumental(tmp_path, monkeypatch):
    import soundfile as sf

    import bench_fullness

    truth = _looped()
    carved = _notch(truth, 5, 7)
    voice = 0.5 * np.roll(truth, 1000, axis=1)
    mix = tmp_path / "song.wav"
    sf.write(str(mix), (truth + voice).T, SR)
    exact = tmp_path / "truth.wav"
    sf.write(str(exact), truth.T, SR)
    stem = tmp_path / "Instrumental_stem.wav"
    sf.write(str(stem), carved.T, SR)

    monkeypatch.setattr(
        bench_fullness,
        "_cached_members",
        lambda cache, base: {"members": {"Fullness.ckpt": {"instrumental": stem}}, "vocals": [], "base_name": base},
    )
    monkeypatch.setattr(bench_fullness, "CONFIGS", (("blend only", {"glue": False, "hole_fill": False}),))
    rows = bench_fullness.run_cache(tmp_path, mix, truth_path=exact)
    assert rows[0][0] == "blend only"
    assert rows[0][1]["fullness"] > 0
    assert rows[0][1]["bleedless"] is not None
