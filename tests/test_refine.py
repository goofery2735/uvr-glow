import numpy as np
import pytest
from scipy import signal

import refine


SR = 22050


def _music(seconds=4.0, sr=SR, seed=7):
    """A deterministic stand-in for a backing track."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    out = (
        0.30 * np.sin(2 * np.pi * 196 * t)
        + 0.20 * np.sin(2 * np.pi * 392 * t)
        + 0.12 * np.sin(2 * np.pi * 784 * t)
        + 0.05 * rng.standard_normal(len(t))
    )
    return out.astype(np.float64)


def _voice(seconds=4.0, sr=SR):
    """A wobbly tone well away from the music's harmonics."""
    t = np.arange(int(seconds * sr)) / sr
    vibrato = 6 * np.sin(2 * np.pi * 5.5 * t)
    out = (
        0.25 * np.sin(2 * np.pi * (700 + vibrato) * t)
        + 0.08 * np.sin(2 * np.pi * (1400 + vibrato) * t)
    )
    return out.astype(np.float64)


def _err(x, target):
    n = min(len(x), len(target))
    return float(np.sqrt(np.mean((x[:n] - target[:n]) ** 2)) / (np.sqrt(np.mean(target[:n] ** 2)) + 1e-12))


# --- the reconstruction assumption the whole mask rests on -------------------

def test_stft_istft_round_trip_is_transparent():
    x = _music()
    _, _, z = signal.stft(x, fs=SR, nperseg=refine.N_FFT, noverlap=refine.N_FFT - refine.HOP,
                          window="hann", boundary="zeros")
    _, y = signal.istft(z, fs=SR, nperseg=refine.N_FFT, noverlap=refine.N_FFT - refine.HOP,
                        window="hann", boundary=True)
    n = min(len(x), len(y))
    assert _err(y[:n], x[:n]) < 0.01


# --- alignment ---------------------------------------------------------------

@pytest.mark.parametrize("delay", [0, 37, 441, -441, 1000])
def test_estimate_lag_finds_a_known_delay(delay):
    x = _music()
    assert refine.estimate_lag(x, refine.shift(x, delay), SR) == delay


def test_shift_moves_the_signal_the_right_way():
    x = refine.as_channels_first(_music(seconds=0.5))
    late = refine.shift(x, 100)
    # sample 0 must be silent and the tail must be pushed off the end
    assert abs(late[0, 0]) < 1e-12
    assert np.allclose(late[0, 100:], x[0, :-100])
    # shifting back undoes it, except for the 100 samples pushed off the end
    back = refine.shift(late, -100)
    assert np.allclose(back[0, : x.shape[1] - 100], x[0, : x.shape[1] - 100])


def test_alignment_beats_naive_averaging():
    """Two members offset by 2 ms: aligned mean must be closer than raw mean."""
    common = _music() + 0.1 * np.sin(2 * np.pi * 300 * np.arange(len(_music())) / SR)
    a = common
    b = refine.shift(common, 44)

    naive = (a + b) / 2.0
    aligned = refine.ensemble([a, b], sr=SR, algorithm="mean")

    assert _err(aligned[0], common) < _err(naive, common)
    # once lined up, the two identical members average back to themselves
    assert _err(aligned[0], common) < 0.02


# --- the residual vote --------------------------------------------------------

def test_residual_vote_keeps_only_what_every_model_agrees_on():
    """Two members have no majority to appeal to, so the quietest bin wins and a
    bin counts as vocal only when both models saw it. That is what stops a lone
    model's false positive, which an average would have halved and passed on."""
    half = _voice().shape[0] // 2
    agreed = _voice()[:half]
    # the second half: one model is certain it is vocal, the other calls it music
    lone_tail = 0.9 * _voice()[:half]

    lone = np.concatenate([agreed, lone_tail])
    others = np.concatenate([agreed, np.zeros(half)])

    voted = refine.combine_residuals([lone, others], sr=SR)
    averaged = refine.ensemble([lone, others], sr=SR, algorithm="mean")

    # a window's worth of samples at the seam is shared between the halves, so
    # the vote is measured past it
    seam = refine.N_FFT
    tail = slice(half + seam, None)
    voted_rms = np.sqrt(np.mean(voted[0, tail] ** 2))
    averaged_rms = np.sqrt(np.mean(averaged[0, tail] ** 2))
    lone_rms = np.sqrt(np.mean(lone_tail[seam:] ** 2))

    # the lone model's content is not in the voted residual at all
    assert voted_rms < 1e-6, voted_rms
    # and the mean carries it through at half strength, into the thing that gets
    # subtracted. This is the failure the vote exists to stop.
    assert 0.3 * lone_rms < averaged_rms < 0.7 * lone_rms, (averaged_rms, lone_rms)
    # the agreed first half survives the vote
    assert _err(voted[0, :half], agreed) < 0.4


def test_three_residuals_vote_by_median():
    """With three there is a majority, so the odd model out is rejected outright
    rather than averaged in, and a bin needs two votes instead of three."""
    half = _voice().shape[0] // 2
    agreed = _voice()[:half]
    lone_tail = 0.9 * _voice()[:half]

    lone = np.concatenate([agreed, lone_tail])
    quiet = np.concatenate([agreed, np.zeros(half)])
    also_quiet = np.concatenate([agreed, np.zeros(half)])

    voted = refine.combine_residuals([lone, quiet, also_quiet], sr=SR)
    seam = refine.N_FFT
    tail = slice(half + seam, None)
    # two of three say there is no vocal here, so there is none
    assert np.sqrt(np.mean(voted[0, tail] ** 2)) < 1e-6
    assert _err(voted[0, :half], agreed) < 0.4


def test_residual_vote_still_keeps_the_agreed_vocal():
    agreed = _voice()
    out = refine.combine_residuals([agreed, agreed * 1.1, agreed * 0.9], sr=SR)
    assert _err(out[0], agreed) < 0.35


def test_residual_vote_of_one_is_a_passthrough():
    x = _voice()
    assert _err(refine.combine_residuals([x], sr=SR)[0], x) < 1e-6


def test_residual_vote_keeps_the_leads_phase():
    """The surviving vocal is the lead's own shape, not a blend of it."""
    lead = _voice()
    other = np.roll(lead, 40)
    out = refine.combine_residuals([lead, other], sr=SR)
    assert _err(out[0], lead) < 0.5
    assert _err(out[0], np.roll(lead, 40)) > _err(out[0], lead)


# --- the ensemble ------------------------------------------------------------

def test_ensemble_of_identical_members_is_that_member():
    x = _music()
    out = refine.ensemble([x, x, x], sr=SR)
    assert _err(out[0], x) < 1e-6


def test_median_rejects_one_bleeding_member():
    """The whole point of the group: the odd model out gets voted down."""
    music = _music()
    bleed_a = music + 0.35 * _voice()
    bleed_b = music + 0.35 * np.roll(_voice(), 300)

    pair = refine.ensemble([bleed_a, bleed_b], sr=SR, algorithm="median")
    trio = refine.ensemble([music, bleed_a, bleed_b], sr=SR, algorithm="median")

    err_pair = _err(pair[0], music)
    err_trio = _err(trio[0], music)
    assert err_trio < err_pair
    # and the clean member wins the vote outright on most samples
    assert err_trio < _err(bleed_a, music)
    assert err_trio < _err(bleed_b, music)


def test_two_member_median_equals_the_mean():
    a = _music()
    b = a + 0.2 * _voice()
    median = refine.ensemble([a, b], sr=SR, algorithm="median")
    mean = refine.ensemble([a, b], sr=SR, algorithm="mean")
    assert np.allclose(median, mean)


def test_ensemble_rejects_an_unknown_algorithm():
    with pytest.raises(ValueError):
        refine.ensemble([_music(), _music()], sr=SR, algorithm="magic")


def test_ensemble_of_one_is_a_passthrough():
    x = _music()
    assert np.allclose(refine.ensemble([x], sr=SR), refine.as_channels_first(x))


# --- the scalpel -------------------------------------------------------------

def test_soft_mask_recovers_music_from_music_plus_voice():
    music = _music()
    voice = _voice()
    instrumental = music + voice

    cleaned, removed = refine.soft_mask_subtract(instrumental, voice, sr=SR)

    before = _err(instrumental, music)
    after = _err(cleaned[0], music)
    assert after < before * 0.5, f"cleanup did not help: {before} -> {after}"

    # what came out should look like the voice, not like the music
    n = len(music)
    voice_corr = abs(np.corrcoef(removed[0, :n], voice[:n])[0, 1])
    music_corr = abs(np.corrcoef(removed[0, :n], music[:n])[0, 1])
    assert voice_corr > music_corr


def test_floor_prevents_punching_holes():
    music = _music()
    voice = _voice()
    instrumental = music + voice

    cleaned, _ = refine.soft_mask_subtract(instrumental, voice, sr=SR, floor=0.1)
    # nowhere may the cleanup remove more than 90% of a bin's energy
    assert np.max(np.abs(instrumental - cleaned[0])) < np.max(np.abs(instrumental))


def test_higher_power_is_gentler():
    music = _music()
    voice = _voice()
    instrumental = music + voice

    soft, _ = refine.soft_mask_subtract(instrumental, voice, sr=SR, power=1.0)
    gentle, _ = refine.soft_mask_subtract(instrumental, voice, sr=SR, power=3.0)

    removed_soft = np.sqrt(np.mean((instrumental - soft[0]) ** 2))
    removed_gentle = np.sqrt(np.mean((instrumental - gentle[0]) ** 2))
    assert removed_gentle < removed_soft


def test_silent_residual_leaves_the_instrumental_alone():
    music = _music()
    cleaned, removed = refine.soft_mask_subtract(music, np.zeros_like(music), sr=SR)
    assert _err(cleaned[0], music) < 0.01
    assert np.sqrt(np.mean(removed ** 2)) < 1e-3


def test_mismatched_channel_counts_do_not_explode():
    stereo = np.stack([_music(), _music(seed=9)])
    mono_voice = _voice()
    cleaned, _ = refine.soft_mask_subtract(stereo, mono_voice, sr=SR)
    assert cleaned.shape == stereo.shape


# --- the evidence trail ------------------------------------------------------

def test_cleanup_summary_reports_more_vocal_removed_than_music():
    music = _music()
    voice = _voice()
    instrumental = music + voice
    cleaned, _ = refine.soft_mask_subtract(instrumental, voice, sr=SR)

    summary = refine.cleanup_summary(instrumental, cleaned, voice)
    # the leftover vocal is measurably quieter after the cleanup...
    assert summary["residual_suppression_db"] < -6.0
    # ...and the instrumental only gives up a modest amount to get there
    assert -20.0 < summary["instrumental_loss_db"] < 0.0


# --- the phase-coherent combine ----------------------------------------------

def test_estimate_lag_fractional_finds_a_sub_sample_delay():
    x = _music()
    lag = refine.estimate_lag_fractional(x, refine.shift_fractional(x, 3.5, SR), SR)
    assert abs(lag - 3.5) < 0.6


def test_combine_full_keeps_more_energy_than_median():
    """Full borrows the loudest magnitude, so it does not thin the signal out."""
    music = _music()
    a = music + 0.35 * _voice()
    b = music + 0.20 * _voice()

    full = refine.combine_stems([a, b], sr=SR, mode="full")
    median = refine.combine_stems([a, b], sr=SR, mode="median")

    assert np.sqrt(np.mean(full[0] ** 2)) >= np.sqrt(np.mean(median[0] ** 2))


def test_combine_preserves_the_primary_phase():
    """Putting borrowed magnitudes on the primary's phase must not hollow it."""
    tone = _music()
    out = refine.combine_stems([tone, 0.5 * tone], sr=SR, mode="full")
    assert _err(out[0], tone) < 0.15


def test_combine_rejects_an_unknown_mode():
    with pytest.raises(ValueError):
        refine.combine_stems([_music(), _music()], sr=SR, mode="magic")


def test_combine_full_is_at_least_the_weighted_mean():
    """Full is a soft-max, so it can only add energy over the blend."""
    a = _music() + 0.30 * _voice()
    b = _music() + 0.10 * _voice()

    full = refine.combine_stems([a, b], sr=SR, mode="full")
    blend = refine.combine_stems([a, b], sr=SR, mode="blend")

    assert np.sqrt(np.mean(full[0] ** 2)) >= np.sqrt(np.mean(blend[0] ** 2))


def test_combine_full_still_respects_the_lead_weight():
    """Full is a soft-max, not a plain max: the lead's share still decides."""
    a = _music()
    b = a + 0.5 * _voice()

    heavy = refine.combine_stems([a, b], sr=SR, mode="full", primary_weight=0.95)
    even = refine.combine_stems([a, b], sr=SR, mode="full", primary_weight=0.5)

    assert _err(heavy[0], a) < _err(even[0], a)


def test_combine_reports_progress_across_its_own_work():
    """The blend is the long silence a deep clean used to sit through, so a
    caller has to be able to watch it move: one unit per alignment, per channel."""
    seen = []
    refine.combine_stems(
        [_music(), _music(seed=8), _music(seed=9)],
        sr=SR,
        mode="full",
        progress=lambda done, total: seen.append((done, total)),
    )

    # three mono members read as two alignments and one channel
    assert seen[0] == (0, 3)
    assert seen[-1] == (3, 3)
    assert [done for done, _ in seen] == sorted(done for done, _ in seen)
    assert len(set(done for done, _ in seen)) >= 3


def test_combine_without_a_progress_callback_still_runs():
    out = refine.combine_stems([_music(), _music(seed=8)], sr=SR, mode="full")
    assert out.shape[1] > 0


# --- the glue stage ----------------------------------------------------------

def test_tilt_eq_boosts_the_low_end():
    music = _music()
    out = refine.tilt_eq(music, sr=SR)

    low = refine.fullness_metrics(music, out, sr=SR, low_hz=150.0)
    assert low["low_ret_db"] > 0.0
    # a tilt, not a gain: the overall level barely moves
    assert abs(refine.fullness_metrics(music, out, sr=SR)["rms_ret_db"]) < 1.0


def test_tilt_eq_is_a_passthrough_when_both_shelves_are_flat():
    x = _music()
    flat = refine.tilt_eq(x, sr=SR, low_shelf_db=0.0, high_shelf_db=0.0)
    assert np.allclose(flat, refine.as_channels_first(x))


def test_restore_glue_moves_toward_the_reference():
    music = _music()
    voice = _voice()
    instrumental = music + 0.6 * voice   # what a model left behind
    reference = music + voice            # the mix it came from

    glued = refine.restore_glue(instrumental, reference, sr=SR)

    assert _err(glued[0], reference) < _err(instrumental, reference)


def test_restore_glue_is_subtle():
    """Eight percent is a fold-in, not a remix."""
    music = _music()
    reference = music + _voice()

    glued = refine.restore_glue(music, reference, sr=SR, amount=refine.GLUE_AMOUNT)
    added = glued[0] - music

    assert np.sqrt(np.mean(added ** 2)) < 0.2 * np.sqrt(np.mean(reference ** 2))


# --- the centre-safe fold ----------------------------------------------------


def _band_energy(x, sr, lo, hi):
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
    band = (freqs >= lo) & (freqs < hi)
    return float(np.sqrt(np.sum(np.abs(np.fft.rfft(x))[band] ** 2)) + 1e-12)


def test_center_safe_is_the_old_fold_unless_asked():
    music = _music()
    reference = music + _voice()

    default = refine.restore_glue(music, reference, sr=SR)
    explicit = refine.restore_glue(music, reference, sr=SR, center_safe=False)
    assert np.allclose(default, explicit)


def test_center_safe_glue_does_not_hand_the_centred_voice_back():
    """A full-band fold re-adds a centred lead at the fold's share, which is the
    whole reason a no-sweep run has to think about glue at all."""
    left = _music(seed=7)
    right = _music(seed=11)
    voice = _voice()
    instrumental = refine.as_channels_first(np.stack([left, right]))
    reference = refine.as_channels_first(np.stack([left + voice, right + voice]))

    full = refine.restore_glue(instrumental, reference, sr=SR, amount=0.5)
    safe = refine.restore_glue(instrumental, reference, sr=SR, amount=0.5, center_safe=True)

    # the voice sits at 700 Hz and up, so that is the band a fold would poison
    poisoned = _band_energy(full[0] - instrumental[0], SR, 500, 2000)
    kept_out = _band_energy(safe[0] - instrumental[0], SR, 500, 2000)

    assert kept_out < 0.2 * poisoned, (kept_out, poisoned)


def test_center_safe_glue_still_puts_the_sides_back():
    """The room the separation took with the voice lives in the sides, and the
    centre-safe fold is meant to keep exactly that."""
    left = _music(seed=7)
    right = _music(seed=11)
    instrumental = refine.as_channels_first(np.stack([left, right]))
    # a wider stereo picture than the instrumental carries
    reference = refine.as_channels_first(
        np.stack([left + 0.4 * _music(seed=21), right + 0.4 * _music(seed=31)])
    )

    glued = refine.restore_glue(instrumental, reference, sr=SR, amount=0.5, center_safe=True)

    def side(w):
        return w[0] - w[1]

    assert _err(side(glued), side(reference)) < _err(side(instrumental), side(reference))


def test_center_safe_glue_still_folds_the_low_body_in():
    """Protecting the centre must not cost the sub-band weight it is there for."""
    music = _music()
    body = 0.4 * np.sin(2 * np.pi * 55 * np.arange(len(music)) / SR)

    glued = refine.restore_glue(
        music, music + body, sr=SR, amount=0.5, center_safe=True
    )

    low = refine.fullness_metrics(music, glued, sr=SR, low_hz=150.0)
    assert low["low_ret_db"] > 0.0, low


def test_center_safe_glue_on_mono_has_no_side_to_fold():
    """Mono has no stereo room to put back, so only the body may return."""
    music = _music()
    voice = _voice()
    reference = music + voice

    full = refine.restore_glue(music, reference, sr=SR, amount=0.5)
    safe = refine.restore_glue(music, reference, sr=SR, amount=0.5, center_safe=True)

    poisoned = _band_energy(full[0] - music, SR, 500, 2000)
    kept_out = _band_energy(safe[0] - music, SR, 500, 2000)

    assert kept_out < 0.2 * poisoned, (kept_out, poisoned)


# --- the fullness guards on the scalpel --------------------------------------

def test_keep_low_leaves_the_low_band_alone():
    music = _music()
    voice = _voice()
    instrumental = music + voice

    cleaned, _ = refine.soft_mask_subtract(instrumental, voice, sr=SR, keep_low_hz=300.0)
    metrics = refine.fullness_metrics(instrumental, cleaned, sr=SR, low_hz=250.0)
    # the 196 Hz tone sits under the guard, so it must come through untouched
    assert metrics["low_ret_db"] > -0.5, metrics


def test_add_back_puts_part_of_the_removal_back():
    music = _music()
    voice = _voice()
    instrumental = music + voice

    hard, _ = refine.soft_mask_subtract(instrumental, voice, sr=SR)
    soft, _ = refine.soft_mask_subtract(instrumental, voice, sr=SR, add_back=0.5)

    loss_hard = np.sqrt(np.mean((instrumental - hard[0]) ** 2))
    loss_soft = np.sqrt(np.mean((instrumental - soft[0]) ** 2))
    assert loss_soft < loss_hard


def test_max_loss_caps_the_removal():
    music = _music()
    voice = _voice()
    instrumental = music + voice

    capped, _ = refine.soft_mask_subtract(instrumental, voice, sr=SR, max_loss_db=1.0)
    removed = instrumental - capped[0]
    loss_db = 20.0 * np.log10(
        np.sqrt(np.mean(removed ** 2)) / np.sqrt(np.mean(instrumental ** 2))
    )
    assert loss_db <= 1.05, loss_db


def test_fullness_metrics_read_a_plain_loss():
    music = _music()
    metrics = refine.fullness_metrics(music, music * 0.5, sr=SR)
    assert metrics["rms_ret_db"] == pytest.approx(-6.0, abs=0.5)
    assert metrics["low_ret_db"] == pytest.approx(-6.0, abs=0.5)
    assert metrics["crest_db"] == pytest.approx(0.0, abs=0.2)


# --- stereo Mid/Side, transient shield, crossover and hole filling ------------


def test_mid_side_soft_mask_preserves_the_stereo_sides_when_removing_centred_voice():
    """A centered vocal has zero Side energy, so removing it must not carve
    notches out of wide guitars or stereo pads sitting at the same frequencies
    in the Side channel."""
    t = np.arange(int(4.0 * SR)) / SR
    mid_music = _music()
    # Wide stereo guitar/pad sitting right on the voice's 700 Hz and 1400 Hz
    # frequencies, out of phase between L and R so it lives in the Side channel.
    side_pad = 0.22 * np.sin(2 * np.pi * 700 * t) + 0.10 * np.sin(2 * np.pi * 1400 * t)
    voice = _voice()

    left = mid_music + side_pad + voice
    right = mid_music - side_pad + voice
    stereo_inst = np.stack([left, right])
    stereo_res = np.stack([voice, voice])

    cleaned, _ = refine.soft_mask_subtract(stereo_inst, stereo_res, sr=SR, floor=0.1)

    orig_side = 0.5 * (stereo_inst[0] - stereo_inst[1])
    clean_side = 0.5 * (cleaned[0] - cleaned[1])
    clean_mid = 0.5 * (cleaned[0] + cleaned[1])

    # The Side channel keeps nearly all of its energy at the vocal frequencies...
    assert _err(clean_side, orig_side) < 0.05
    # ...while the centered vocal in Mid is still strongly removed.
    assert _err(clean_mid, mid_music) < _err(mid_music + voice, mid_music) * 0.5


def test_percussive_shield_protects_a_broadband_drum_transient_under_a_voice():
    """A vertical broadband drum hit landing under a sustained vocal must be
    shielded from the vocal mask so its attack is not shaved down."""
    rng = np.random.default_rng(42)
    voice = _voice()
    drums = np.zeros_like(voice)
    # Sharp broadband snare-like bursts every half second (20 ms wide)
    burst_len = int(0.020 * SR)
    for center in range(SR // 2, len(drums) - burst_len, SR // 2):
        drums[center : center + burst_len] = 0.6 * rng.standard_normal(burst_len)

    inst = _music() + drums + voice
    z_inst = refine._stft(inst, SR, refine.N_FFT, refine.HOP)
    shield = refine._percussive_shield(np.abs(z_inst), SR, refine.N_FFT)

    # The shield activates on the transient frames and stays near zero between them
    frame_peaks = shield.max(axis=0)
    assert np.max(frame_peaks) > 0.5
    assert np.median(frame_peaks) < 0.15


def test_harmonic_fill_is_silent_when_nothing_is_removed_and_active_on_notches():
    """Harmonic hole-filling may only inject overtones into midrange bins where
    the mask actually carved energy out."""
    inst = _music() + _voice()
    z_inst = refine._stft(inst, SR, refine.N_FFT, refine.HOP)

    unity_gain = np.ones_like(np.abs(z_inst))
    silent_fill = refine._harmonic_fill(
        z_inst, unity_gain, SR, refine.N_FFT, refine.HOP, len(inst)
    )
    assert np.max(np.abs(silent_fill)) == 0.0

    carved_gain = np.full_like(np.abs(z_inst), 0.2)
    active_fill = refine._harmonic_fill(
        z_inst, carved_gain, SR, refine.N_FFT, refine.HOP, len(inst)
    )
    assert np.max(np.abs(active_fill)) > 0.0


def test_combine_stems_mid_side_recovers_wide_sides_without_pulling_up_centred_bleed():
    """In stereo, borrowing Side width from a wider secondary model must not
    drag that secondary model's centered vocal bleed up in the Mid channel."""
    t = np.arange(int(4.0 * SR)) / SR
    mid_music = _music()
    wide_side = 0.25 * np.sin(2 * np.pi * 520 * t)
    voice = _voice()

    # Primary: clean Mid, but narrowed Side (only 25% of the stereo width)
    primary = np.stack([mid_music + 0.25 * wide_side, mid_music - 0.25 * wide_side])
    # Secondary: full stereo Side width, but leaks centered voice in Mid
    secondary = np.stack([mid_music + 0.5 * voice + wide_side, mid_music + 0.5 * voice - wide_side])

    combined = refine.combine_stems([primary, secondary], sr=SR, mode="full", primary_weight=0.75)

    comb_side = 0.5 * (combined[0] - combined[1])
    prim_side = 0.5 * (primary[0] - primary[1])
    # Side channel is significantly wider than the narrowed primary...
    assert refine._rms(comb_side) > 2.0 * refine._rms(prim_side)
    # ...and closer to the true wide Side.
    assert _err(comb_side, wide_side) < _err(prim_side, wide_side)


def test_band_weights_give_supporting_models_more_body_and_air_than_vocal_midrange():
    weights = np.array([0.6, 0.2, 0.2])
    shaped = refine._band_weights(weights, sr=44100, n_fft=4096)
    freqs = np.fft.rfftfreq(4096, d=1.0 / 44100)

    low_idx = int(np.argmin(np.abs(freqs - 200.0)))
    voc_idx = int(np.argmin(np.abs(freqs - 2000.0)))
    air_idx = int(np.argmin(np.abs(freqs - 10000.0)))

    # Primary holds tighter authority in the 2 kHz vocal zone than in the
    # 200 Hz body band or 10 kHz air band, so supporting models fill in body and air.
    assert shaped[0, voc_idx, 0] > shaped[0, low_idx, 0]
    assert shaped[0, voc_idx, 0] > shaped[0, air_idx, 0]
    # Weights still sum to 1.0 at every single frequency bin.
    assert np.allclose(shaped.sum(axis=0), 1.0)


def test_combine_phase_calms_midrange_excess_phase_while_keeping_bass_phase():
    t = np.arange(int(2.0 * SR)) / SR
    bass = 0.3 * np.sin(2 * np.pi * 120 * t)
    mid_clean = 0.2 * np.sin(2 * np.pi * 1500 * t)
    # Primary has extra vocal-ghost energy at 1500 Hz with a phase shift
    mid_dirty = 0.5 * np.sin(2 * np.pi * 1500 * t + 0.9)

    z_dirty = refine._stft(bass + mid_dirty, SR, refine.N_FFT, refine.HOP)
    z_clean = refine._stft(bass + 0.1 * np.sin(2 * np.pi * 120 * t + 0.7) + mid_clean, SR, refine.N_FFT, refine.HOP)

    fixed_phase = refine._combine_phase([z_dirty, z_clean], SR, refine.N_FFT)
    freqs = np.fft.rfftfreq(refine.N_FFT, d=1.0 / SR)
    bass_bin = int(np.argmin(np.abs(freqs - 120.0)))
    mid_bin = int(np.argmin(np.abs(freqs - 1500.0)))

    # Bass bin keeps the primary's exact phase
    assert np.allclose(fixed_phase[bass_bin], np.angle(z_dirty[bass_bin]), atol=1e-3)
    # 1500 Hz bin rotates away from the dirty phase toward the clean member
    dirty_diff = np.mean(np.abs(np.angle(np.exp(1j * (fixed_phase[mid_bin] - np.angle(z_dirty[mid_bin]))))))
    assert dirty_diff > 0.05


def test_restore_transients_recovers_a_shaved_attack_peak_and_leaves_steady_tones_alone():
    tone = refine.as_channels_first(_music())
    assert np.allclose(refine._restore_transients(tone, [tone], SR), tone)

    # Build a signal with sharp drum spikes that were shaved in half
    ref = tone.copy()
    spike = slice(SR, SR + int(0.005 * SR))
    ref[0, spike] *= 3.0
    shaved = tone.copy()
    shaved[0, spike] *= 1.5

    restored = refine._restore_transients(shaved, [ref], SR)
    assert np.max(np.abs(restored[0, spike])) > np.max(np.abs(shaved[0, spike]))


def test_center_safe_glue_restores_shaved_midrange_body_while_blocking_centred_vocals():
    """When a center instrument at 700 Hz lost a small slice of body, center-safe
    glue folds that shaved body back in; when the 700 Hz difference is an entire
    removed vocal, it blocks it."""
    t = np.arange(int(4.0 * SR)) / SR
    piano_700 = 0.30 * np.sin(2 * np.pi * 700 * t)
    # Separation shaved 20% off the 700 Hz center piano note
    shaved_inst = _music() + 0.80 * piano_700
    ref_with_piano = _music() + 1.00 * piano_700

    glued = refine.restore_glue(
        shaved_inst,
        ref_with_piano,
        sr=SR,
        amount=0.5,
        center_safe=True,
        low_shelf_db=0.0,
        high_shelf_db=0.0,
    )
    # The shaved 700 Hz piano body moves closer to the reference
    assert _err(glued[0], ref_with_piano) < _err(shaved_inst, ref_with_piano)

    # Tilt EQ also supports an explicit low-mid warmth bell
    warmed = refine.tilt_eq(_music(), sr=SR, low_shelf_db=0.0, high_shelf_db=0.0, warmth_db=1.5)
    assert _band_energy(warmed[0], SR, 200, 450) > _band_energy(_music(), SR, 200, 450)


# --- the fullness meter -------------------------------------------------------


def _band_gone(x, sr, lo, hi):
    """The same signal with one band removed, for a known amount of thinness."""
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
    keep = np.where((freqs >= lo) & (freqs < hi), 0.0, 1.0)
    return np.fft.irfft(np.fft.rfft(x) * keep, n=len(x))


def test_mel_filter_bank_walks_the_spectrum_in_order():
    """Every filter is a triangle with the Slaney area, and the rows climb."""
    banks = refine.mel_filter_bank(SR, 2048, 128)
    assert banks.shape == (128, 1025)
    assert np.all(banks >= 0.0)
    # the Slaney normalisation makes every filter's area 1.0 in Hz
    area = banks.sum(axis=1) * (SR / 2048.0)
    assert np.allclose(area, 1.0, atol=0.1), area[:5]
    peaks = np.argmax(banks, axis=1)
    assert np.all(np.diff(peaks) >= 0)


def test_fullness_meter_reads_a_lost_band():
    x = _music(seconds=3.0)
    thin = _band_gone(x, SR, 1000.0, 4000.0)
    same = refine.fullness_bleedless(x, x, sr=SR)
    gone = refine.fullness_bleedless(x, thin, sr=SR)
    assert same["fullness"] == 100.0
    assert same["bleedless"] == 100.0
    assert gone["fullness"] < 60.0, gone


def test_fullness_meter_is_not_gain_invariant():
    """The one property that makes loudness alignment mandatory rather than
    cosmetic: a level lift raises the score, so candidates have to be matched
    before their numbers mean anything."""
    x = _music(seconds=3.0)
    quiet = refine.fullness_bleedless(x, x * 0.5, sr=SR)
    matched = refine.fullness_bleedless(x, x, sr=SR)
    assert matched["fullness"] > quiet["fullness"]


def test_bleedless_punishes_an_addition_where_fullness_punishes_a_loss():
    """The two scores are the two halves of the same difference matrix, and this
    pins which half each one reads."""
    x = _music(seconds=3.0)
    rng = np.random.default_rng(3)
    added = refine.fullness_bleedless(x, x + 0.05 * rng.standard_normal(len(x)), sr=SR)
    lost = refine.fullness_bleedless(x, 0.5 * x, sr=SR)
    assert added["bleedless"] < lost["bleedless"]
    assert lost["fullness"] < added["fullness"]
    # a uniform loss adds nothing anywhere, so that side reads a clean 100
    assert lost["bleedless"] == 100.0


def test_fullness_multires_is_the_average_of_its_resolutions():
    x = _music(seconds=3.0)
    thin = _band_gone(x, SR, 1000.0, 4000.0)
    scores = refine.fullness_bleedless_multires(x, thin, sr=SR)
    per = [
        refine.fullness_bleedless(x, thin, sr=SR, n_fft=n_fft, hop=hop, n_mels=n_fft // 8)[
            "fullness"
        ]
        for n_fft, hop in refine.FULLNESS_MULTIRES
    ]
    assert scores["fullness"] == pytest.approx(float(np.mean(per)), abs=0.01)
    assert set(scores) == {"fullness", "bleedless"}


def test_band_removal_profile_names_the_shaved_band():
    x = _music(seconds=3.0)
    thin = _band_gone(x, SR, 1000.0, 4000.0)
    profile = refine.band_removal_profile(x, thin, sr=SR)
    assert profile["worst_db"] < -6.0, profile
    assert profile["worst_label"] == "1k-2k", profile
    # a band nobody touched must not read as a loss
    untouched = profile["db"][profile["labels"].index("0-60")]
    assert untouched > -0.5, profile


def test_fullness_proxy_only_measures_where_no_voice_is_singing():
    """The proxy's premise: a cell the vocal estimate calls instrumental is a
    cell the mix can stand in for the truth on, and coverage says how much of
    the spectrogram that left."""
    mix = _music(seconds=3.0) + 0.5 * _voice(seconds=3.0)
    voice = 0.5 * _voice(seconds=3.0)
    exact = refine.fullness_proxy(mix, mix, voice, sr=SR)
    assert exact["fullness"] == 100.0
    assert exact["coverage"] > 0.3, exact

    thin = refine.fullness_proxy(mix, 0.4 * mix, voice, sr=SR)
    assert thin["fullness"] < 60.0, thin


def test_open_frame_level_ignores_frames_the_mask_closed():
    mag = np.ones((3, 9))
    mag[0, 4] = 5.0
    open_frames = np.ones((3, 9), dtype=bool)
    open_frames[0, 3:6] = False
    level = refine._open_frame_level(mag, open_frames, 2)
    assert level.shape == mag.shape
    # the loud closed frame is skipped instead of averaged in
    assert level[0, 4] == pytest.approx(1.0, abs=1e-9)


# --- the gated fold -----------------------------------------------------------


def test_gated_glue_restores_shaved_midrange_body():
    t = np.arange(int(4.0 * SR)) / SR
    piano = 0.30 * np.sin(2 * np.pi * 700 * t)
    shaved = _music() + 0.80 * piano
    reference = _music() + 1.00 * piano
    glued = refine.restore_glue(
        shaved, reference, sr=SR, amount=0.5, gated=True, low_shelf_db=0.0, high_shelf_db=0.0
    )
    assert _err(glued[0], reference) < _err(shaved, reference)


def test_gated_glue_refuses_a_wide_voice_that_centre_safe_hands_back():
    """A purely anti-phase voice has no Mid delta at all, so a gate that only
    looks at the middle reads it as shaved body. The Side's own ratio is what
    catches it, and the side still keeps its floor of the fold."""
    t = np.arange(int(4.0 * SR)) / SR
    wide = 0.5 * np.sin(2 * np.pi * 700 * t)
    music = _music()
    inst = np.stack([music, music])
    ref = np.stack([music + wide, music - wide])

    centre = refine.restore_glue(
        inst, ref, sr=SR, amount=0.5, center_safe=True, low_shelf_db=0.0, high_shelf_db=0.0
    )
    gated = refine.restore_glue(
        inst, ref, sr=SR, amount=0.5, gated=True, low_shelf_db=0.0, high_shelf_db=0.0
    )

    assert _err(gated[0], inst[0]) < 0.75 * _err(centre[0], inst[0])
    # ...and it did fold something, so the floor is real rather than a refusal
    assert _err(gated[0], inst[0]) > 0.05 * _err(ref[0], inst[0])


# --- hole filling -------------------------------------------------------------


def test_hole_fill_repopulates_a_carved_bin_without_undoing_the_removal():
    """The mask cannot take a voice out of a band without taking some of the
    instrument playing there, which is what reads as hollow. The fill puts part
    of it back and has to stop well short of the voice."""
    t = np.arange(int(4.0 * SR)) / SR
    pad = 0.30 * np.sin(2 * np.pi * 700 * t)
    voice = 0.30 * np.sin(2 * np.pi * 700 * t + 0.4)
    inst = _music() + pad + voice
    residual = 0.9 * voice

    plain, _ = refine.soft_mask_subtract(
        inst, residual, sr=SR, alpha=0.9, power=1.5, floor=0.05, hole_fill=False
    )
    filled, _ = refine.soft_mask_subtract(
        inst, residual, sr=SR, alpha=0.9, power=1.5, floor=0.05, hole_fill=True
    )

    before = _band_energy(inst, SR, 650, 750)
    assert _band_energy(filled[0], SR, 650, 750) > _band_energy(plain[0], SR, 650, 750)
    # the mask still bit: the filled band sits well under what was there
    assert _band_energy(filled[0], SR, 650, 750) < 0.9 * before


def test_lowrank_deficit_stays_inside_its_band_and_never_goes_negative():
    mag = np.abs(refine._stft(_music() + _voice(), SR, refine.N_FFT, refine.HOP))
    removed = np.zeros_like(mag)
    freqs = np.fft.rfftfreq(refine.N_FFT, d=1.0 / SR)
    band = (freqs >= refine.HOLE_LOWRANK_LO_HZ) & (freqs <= refine.HOLE_LOWRANK_HI_HZ)
    removed[band, ::3] = 0.5

    deficit = refine._lowrank_deficit(mag, removed, SR, refine.N_FFT)
    assert np.all(deficit >= 0.0)
    assert np.allclose(deficit[~band, :], 0.0)
    assert deficit[band, :].max() > 0.0


# --- the multi-resolution combine and the body restore ------------------------


def test_combine_band_weights_sum_to_one_at_every_frequency():
    """The bands have to part the spectrum, not stack over each other, or the
    multi-resolution combine comes back with a hump in the crossovers."""
    for n_fft, _ in refine.COMBINE_BANDS:
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR)
        total = sum(
            refine.combine_band_weights(i, freqs) for i in range(len(refine.COMBINE_BANDS))
        )
        assert np.allclose(total, 1.0, atol=1e-9)


def test_combine_multi_resolution_round_trips_identical_members():
    x = refine.as_channels_first(np.stack([_music(), _music()]))
    multi = refine.combine_stems([x, x, x], sr=SR, mode="full", resolution="multi")
    assert _err(multi[0], x[0]) < 0.05


def test_restore_body_lifts_a_shaved_kick_toward_the_members():
    t = np.arange(int(2.0 * SR)) / SR
    env = np.exp(-(((np.arange(len(t)) % (SR // 2)) - 0.005 * SR) / (0.02 * SR)) ** 2)
    hit = env * np.sin(2 * np.pi * 70 * t)

    full = refine.as_channels_first(_music(seconds=2.0) + 0.8 * hit)
    shaved = refine.as_channels_first(_music(seconds=2.0) + 0.24 * hit)
    fixed = refine._restore_body(shaved, [full], SR)

    assert _band_energy(fixed[0], SR, 50, 90) > _band_energy(shaved[0], SR, 50, 90)
    # capped: it can add punch but never more than the members themselves hold
    assert _band_energy(fixed[0], SR, 50, 90) <= 1.5 * _band_energy(full[0], SR, 50, 90)
    # a steady signal has no envelope to lift and must come back untouched
    steady = refine.as_channels_first(_music(seconds=2.0))
    assert np.allclose(refine._restore_body(steady, [steady], SR), steady)


# --- loudness alignment -------------------------------------------------------


def test_loudness_align_brings_a_quiet_result_up_to_the_source():
    ref = refine.as_channels_first(_music(seconds=3.0))
    quiet = ref * 0.5
    fixed, gain_db = refine.loudness_align(quiet, ref, sr=SR)
    assert gain_db == pytest.approx(refine.LOUDNESS_MAX_GAIN_DB, abs=0.3)
    assert _band_energy(fixed[0], SR, 100, 20000) > _band_energy(quiet[0], SR, 100, 20000)


def test_loudness_align_leaves_a_matched_result_alone():
    ref = refine.as_channels_first(_music(seconds=3.0))
    same, gain_db = refine.loudness_align(ref, ref, sr=SR)
    assert gain_db == 0.0
    assert np.allclose(same, ref)


def test_loudness_align_respects_its_peak_ceiling():
    ref = refine.as_channels_first(_music(seconds=3.0))
    hot = ref / float(np.max(np.abs(ref))) * 0.99
    limited, _ = refine.loudness_align(hot, ref, sr=SR, max_gain_db=6.0, peak_dbfs=-6.0)
    assert float(np.max(np.abs(limited))) <= 10 ** (-6.0 / 20.0) + 1e-6


def test_loudness_align_needs_a_reference_that_is_playing_something():
    silence = np.zeros((1, SR))
    ref = refine.as_channels_first(_music(seconds=1.0))
    # a silent reference has no level to match, and the clip keeps this finite
    out, gain_db = refine.loudness_align(ref, silence, sr=SR)
    assert np.all(np.isfinite(out))
    assert abs(gain_db) <= refine.LOUDNESS_MAX_GAIN_DB + 1e-6


def test_peak_guard_brings_a_hot_finish_under_the_ceiling():
    """The stages that finish a run only ever add energy, and an integer format
    clips rather than complaining, so the last thing before the write has to
    know how tall the result stands."""
    hot = refine.as_channels_first(_music(seconds=2.0)) * 1.6
    guarded, gain_db = refine.peak_guard(hot)
    assert gain_db < 0.0
    assert float(np.max(np.abs(guarded))) <= 10 ** (refine.LOUDNESS_PEAK_DBFS / 20.0) + 1e-9

    # a result already under the ceiling is left exactly as it is
    safe = refine.as_channels_first(_music(seconds=2.0)) * 0.5
    untouched, gain_db = refine.peak_guard(safe)
    assert gain_db == 0.0
    assert np.array_equal(untouched, safe)


def test_loudness_align_stands_down_when_the_peak_guard_already_scaled():
    """Both apply the same ceiling, so a result the match has just brought under
    it must not be pulled down twice."""
    hot = refine.as_channels_first(_music(seconds=2.0)) * 1.6
    matched, _ = refine.loudness_align(hot, hot * 0.9, sr=SR)
    again, gain_db = refine.peak_guard(matched)
    assert gain_db == 0.0
    assert np.array_equal(again, matched)
