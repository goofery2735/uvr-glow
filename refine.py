"""Post-separation cleanup for uvr-glow.

Pure numpy/scipy DSP. Nothing here loads a model or touches the GPU, so the
whole module is exercised in tests with synthetic audio.

The jobs:

    combine_stems()         line several models' stems up and blend them without
                            averaging the chosen model's character away, at one
                            spectral resolution or in hand-picked bands
    ensemble()              the older sample-domain combine. No production path
                            calls it: the tests use it as the baseline the
                            phase-coherent combine is measured against
    soft_mask_subtract()    find what a vocal model still hears inside an
                            instrumental, and pull it out without gutting the
                            music, refilling the carved bins from what the mask
                            itself removed
    restore_glue()          fold a little of the original mix back in, then tilt
                            it, so the result stops reading as clinical. Three
                            folds: the whole band, the centre-safe one that
                            leaves the middle of the mix alone, and the gated
                            one that decides per bin whether the reference's
                            delta is shaved body or a removed voice
    loudness_align()        match the result's level to the file it came from,
                            because a quieter result reads as a thinner one

    fullness_bleedless()    the MVSEP-style meter: how much the estimate lost
                            (Fullness) and how much it invented (Bleedless),
                            the same scores the model leaderboards publish
    fullness_proxy()        the same meter over the cells a real run can trust,
                            where the vocal estimate says nothing is singing
    band_removal_profile()  which octave a stage shaved, in dB

The combine is phase-coherent and leaned on the first (primary) waveform: the
other members contribute their magnitudes, the primary keeps its phase. That
matters because a per-sample median across three models that disagree on phase
lands on a middle that belongs to none of them, which is what reads as flat.

Convention: every waveform is (channels, samples), float. Audio arriving from
audio_separator is written as (samples, channels), so transpose at that border.
"""

from typing import TypedDict

import numpy as np
import numpy.typing as npt
from scipy import ndimage, signal

# Analysis window for the cleanup mask. 75% overlap keeps the STFT/ISTFT round
# trip transparent, so the only thing that changes is what the mask removes.
N_FFT = 4096
HOP = 1024

# Subtraction defaults, for calling soft_mask_subtract without a preset. They
# match the "clean" entry in engine.CLEANUP_PRESETS; a run always passes that
# table's values explicitly, so these are the standalone default and the
# definition lives in engine.py. power > 1 means the mask only bites where the
# residual is strong relative to the instrumental, which is what stops a guitar
# the vocal model misheard from being carved out. floor caps how much of any
# single bin can be removed, so nothing ever punches a hole.
MASK_ALPHA = 1.0
MASK_POWER = 2.0
MASK_FLOOR = 0.1

# Stereo Mid/Side protection for the cleanup mask. Lead vocals live almost
# entirely in the Mid channel, while panned guitars, synth pads and room width
# live in the Side channel. Running the full center mask on L/R carves notches
# out of the sides wherever a centered vocal sat, so the Side channel gets a
# gentler scale and a higher floor.
SIDE_MASK_SCALE = 0.45
SIDE_MASK_FLOOR = 0.55

# Harmonic-percussive transient shield for soft_mask_subtract. Vocals are
# horizontal (sustained over time), drum hits are vertical (broadband spikes).
# Below PERC_SHIELD_MAX_HZ (staying clear of high-frequency vocal sibilants),
# vertical broadband spikes are shielded from the vocal mask so snare and kick
# attacks are not rounded off when a syllable lands on a beat.
PERC_SHIELD_MAX_HZ = 4500.0
PERC_SHIELD_MARGIN = 1.4

# Subtle harmonic hole-filling for notched midrange bins. Where the vocal mask
# carves energy out of the 280..2400 Hz midrange, gentle 2nd/3rd harmonics
# synthesized from the clean 100..360 Hz fundamental band repopulate the notch
# with in-key instrumental overtones and zero vocal bleed.
HARMONIC_LOW_LO_HZ = 100.0
HARMONIC_LOW_HI_HZ = 360.0
HARMONIC_FILL_LO_HZ = 280.0
HARMONIC_FILL_HI_HZ = 2400.0
HARMONIC_FILL_AMOUNT = 0.06

# The glue stage. A separation is subtractive, so the room, the low-mid body
# and the glue that held the mix together all leave with the voice, and what is
# left reads as clinical. Folding a few percent of the reference mix back
# restores the ambience, and a gentle shelf plus a low-mid warmth bell puts back
# the weight, chest and air a mask takes off. Both are deliberately small: the
# point is body, not the vocal coming back.
GLUE_AMOUNT = 0.10
GLUE_LOW_SHELF_DB = 1.0
GLUE_HIGH_SHELF_DB = 0.8
GLUE_LOW_HZ = 160.0
GLUE_WARMTH_HZ = 300.0
GLUE_HIGH_HZ = 8000.0

# The centre-safe fold. Above GLUE_CENTER_HZ the fold carries the sides in full,
# and in the Mid channel it gates each time-frequency bin by how small the
# reference-to-instrumental difference is: bins where the model removed a loud
# centered vocal are blocked, while bins where an existing center instrument was
# only slightly shaved get their body back.
GLUE_CENTER_HZ = 160.0
GLUE_MID_SAFE_RATIO = 0.45

# The gated fold. It is the centre-safe idea carried into both components: the
# same ratio test, run in the Mid against the Mid and in the Side against the
# Side, so a centred lead is blocked in the middle and a wide-doubled one is
# caught on the sides where centre-safe hands it back. The Side never folds less
# than this share of its delta, because where a model took the wide backing out
# with the wide voice there is nothing left to tell them apart and this app
# would rather leave a little vocal than thin the image out.
GLUE_GATE_SIDE_MIX = 0.5

# How hard the "full" combine leans toward the loudest member. 1.0 is the
# weighted mean ("blend"); the limit is the max. 4 keeps the transients a mean
# rounds off while the weights still decide which model's body leads. The Side
# channel uses a higher exponent because stereo width lives on the sides and
# centered vocal bleed does not.
FULL_POWER = 4.0
SIDE_FULL_POWER = 6.0
SIDE_PRIMARY_CAP = 0.55

# Frequency-crossover tilt and midrange donor-phase fixing inside combine_stems.
# Supporting models get a larger voice in the <750 Hz body band and >6000 Hz air
# band, while the primary model holds tighter authority in the 1000..4500 Hz
# vocal-formant band. In 500..5000 Hz bins where the primary carries excess
# magnitude over the cleanest member, phase blends smoothly toward that cleaner
# member to calm Mel-Band phase grain without losing magnitude fullness.
CROSSOVER_BODY_HZ = 750.0
CROSSOVER_AIR_HZ = 6000.0
CROSSOVER_TILT = 0.28
PHASE_FIX_LO_HZ = 500.0
PHASE_FIX_HI_HZ = 5000.0
PHASE_FIX_STRENGTH = 0.35

# Fast-attack transient recovery after the 4096-sample STFT combine.
TRANSIENT_FAST_MS = 4.0
TRANSIENT_SLOW_MS = 45.0
TRANSIENT_THRESHOLD = 1.25
TRANSIENT_MAX_GAIN = 1.25

# The body envelope restore. A 4096-sample combine and a mask both round off the
# kick, and the kick is most of what "thin" means on a full-range system. The
# low band's slow envelope is lifted back toward the loudest member's own, capped
# so this can only ever put punch back and never invent it.
BODY_LO_HZ = 45.0
BODY_HI_HZ = 130.0
BODY_ENVELOPE_MS = 45.0
BODY_MAX_GAIN = 1.4

# The multi-resolution combine. One window for the whole spectrum forces one
# trade: long enough for a coherent bass, short enough not to smear a snare. The
# bands take the window each one wants and the crossovers are the same smooth
# shoulders the shelves use, chosen so the three weights sum to exactly one at
# every frequency and the reconstruction stays a partition.
COMBINE_LOW_HZ = 500.0
COMBINE_AIR_HZ = 6000.0
COMBINE_BANDS = ((8192, 2048), (4096, 1024), (2048, 512))

# The fullness meter: MVSEP's Fullness and Bleedless scores, computed the way
# ZFTurbo's MSST utils/metrics.py computes them, because that is the yardstick
# the model leaderboards publish and a comparison against a published number is
# the only comparison worth making. A mel-scale magnitude spectrogram difference
# in dB, where a negative cell is content the estimate lost and a positive cell
# is content it invented: Fullness penalises the average miss, Bleedless the
# average addition.
#
# One property to respect before trusting any comparison: the score is NOT gain
# invariant. It averages absolute dB differences, so lifting a candidate by a
# decibel lifts its Fullness with it. Candidates have to be level matched before
# their scores mean anything, which is what loudness_align below is for.
FULLNESS_N_FFT = 4096
FULLNESS_HOP = 1024
FULLNESS_N_MELS = 512
FULLNESS_TOP_DB = 80.0
FULLNESS_MULTIRES = ((2048, 512), (4096, 1024), (8192, 2048))
FULLNESS_AMP_FLOOR = 1e-10

# The proxy meter, for a real run where nobody has the true instrumental. A cell
# counts as instrumental-only when the vocal estimate sits this far under the
# mix *and* the mix is loud enough there to mean something. On those cells the
# mix is the instrumental, near enough to measure against.
FULLNESS_PROXY_RES_RATIO = 0.15
FULLNESS_PROXY_MIX_FLOOR = 1e-4

# The band removal profile. Coarse on purpose: what a person needs from it is
# which octave got shaved, not a curve.
PROFILE_BANDS = (
    (0.0, 60.0),
    (60.0, 120.0),
    (120.0, 250.0),
    (250.0, 500.0),
    (500.0, 1000.0),
    (1000.0, 2000.0),
    (2000.0, 4000.0),
    (4000.0, 8000.0),
    (8000.0, 16000.0),
    (16000.0, None),
)
PROFILE_WINDOW = 32768

# The hole fill. A vocal mask takes the accompaniment's overtones with it, and
# the three terms below put back what the mask removed, each one capped so a
# hole can only ever be partly refilled and nothing is synthesised where nothing
# was taken.
#
#   envelope   the accompaniment's own magnitude, smoothed across frequency, is
#              the level the carved bins were sitting near
#   temporal   the same bin in nearby frames the mask left open is the level it
#              would have continued at
#   low-rank   the magnitude spectrogram of a band is close to low rank, so a
#              truncated SVD of the surviving cells estimates the missing ones
HOLE_ENV_SIGMA = 6.0
HOLE_FILL_MAX = 0.35
HOLE_TEMPORAL_FRAMES = 3
HOLE_TEMPORAL_MAX = 0.25
HOLE_LOWRANK_LO_HZ = 280.0
HOLE_LOWRANK_HI_HZ = 2400.0
HOLE_LOWRANK_RANK = 8
HOLE_LOWRANK_ITERS = 4
HOLE_LOWRANK_MAX = 0.3

# Loudness alignment. A separation that comes back 1.5 dB quieter than the file
# it came from reads as thinner even when its spectrum is identical, so the
# output is matched to the source it was made from. The level is a gated
# percentile of short frame RMS rather than BS.1770 loudness: the standard's
# K-weighting coefficients are only published for 48 kHz and re-deriving them is
# a project of its own, while what this stage has to answer is only "is the
# result quieter than what it came from", and a robust percentile answers that.
LOUDNESS_FRAME_MS = 100.0
LOUDNESS_PERCENTILE = 60.0
LOUDNESS_FLOOR_DB = -60.0
LOUDNESS_MAX_GAIN_DB = 3.0
LOUDNESS_PEAK_DBFS = -1.0

_EPS = 1e-8


def as_channels_first(wave: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Normalize array-like audio to (channels, samples) float64.

    A 2-D array whose second axis is short is treated as (samples, channels):
    real audio never has eight or fewer samples.
    """
    arr = np.asarray(wave, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim == 2 and arr.shape[1] <= 8 and arr.shape[0] > arr.shape[1]:
        arr = arr.T
    return np.ascontiguousarray(arr)


def _mono(wave):
    return wave.mean(axis=0) if wave.shape[0] > 1 else wave[0]


def _rms(x):
    if x.size == 0:
        return _EPS
    return float(np.sqrt(np.mean(np.square(x))) + _EPS)


def _lag_window(reference, other, sr, max_lag_seconds, probe_seconds):
    """The correlation and the slice of it a lag search is allowed to look at.

    Returns (corr, center, lo, hi), or None when the two signals are too short
    or too silent to say anything. Both lag estimators below share this, and
    differ only in how they pick the peak out of the window.
    """
    ref = _mono(as_channels_first(reference))
    oth = _mono(as_channels_first(other))
    n = min(len(ref), len(oth), int(sr * probe_seconds))
    if n < 16:
        return None
    ref = ref[:n] - ref[:n].mean()
    oth = oth[:n] - oth[:n].mean()
    if not np.any(ref) or not np.any(oth):
        return None

    corr = signal.fftconvolve(ref, oth[::-1], mode="full")
    center = len(oth) - 1
    max_lag = max(1, int(sr * max_lag_seconds))
    lo = max(0, center - max_lag)
    hi = min(len(corr), center + max_lag + 1)
    return corr, center, lo, hi


def estimate_lag(reference, other, sr, max_lag_seconds=0.1, probe_seconds=30.0):
    """Samples that `other` arrives late by, relative to `reference`.

    Positive means `other` trails and has to be pulled earlier to line up.
    Only the first `probe_seconds` are correlated: models with different
    internal chunking land a few milliseconds apart, and that offset is stable
    over a track.
    """
    window = _lag_window(reference, other, sr, max_lag_seconds, probe_seconds)
    if window is None:
        return 0
    corr, center, lo, hi = window
    peak = int(np.argmax(np.abs(corr[lo:hi]))) + lo - center
    # A peak at k means ref[j] ~ oth[j - k], so oth leads by k, i.e. it is late
    # by -k.
    return -peak


def shift(wave, delay):
    """Move `wave` in time by `delay` samples (positive = later), zero filled."""
    x = as_channels_first(wave)
    if delay == 0:
        return x.copy()
    out = np.zeros_like(x)
    n = x.shape[1]
    if delay > 0:
        if delay < n:
            out[:, delay:] = x[:, : n - delay]
    else:
        d = -delay
        if d < n:
            out[:, : n - d] = x[:, d:]
    return out


def align_to(reference, other, sr, max_lag_seconds=0.1):
    """`other` nudged so it lines up with `reference`."""
    return shift(other, -estimate_lag(reference, other, sr, max_lag_seconds))


def estimate_lag_fractional(reference, other, sr, max_lag_seconds=0.1, probe_seconds=30.0):
    """Like estimate_lag, but sub-sample.

    Different architectures reconstruct a few milliseconds apart and the true
    offset is rarely a whole number of samples. Rounding it leaves phase error
    that comb-filters the average, so the peak is interpolated instead.

    The peak is found on the signed correlation. A stem is never phase-inverted
    relative to the input it came from, so the right peak is a positive one, and
    taking the absolute value let an anti-phase side lobe outrank it: on a
    dense mix the correlation at the true offset was 0.89 while the strongest
    magnitude in the window sat at -0.10, seven milliseconds away, and the
    caller shifted the signal onto that instead. Nothing in the window was
    louder than nothing, so the guard below falls back to no shift at all.
    """
    window = _lag_window(reference, other, sr, max_lag_seconds, probe_seconds)
    if window is None:
        return 0.0
    corr, center, lo, hi = window
    peaks = corr[lo:hi]
    idx = int(np.argmax(peaks)) + lo
    # Nothing in the window lines up with anything. Shifting by a lag the data
    # does not support is worse than not shifting at all, so stand down.
    if peaks.max() <= _EPS:
        return 0.0

    # A parabola through the peak and its neighbours: its apex is the real lag.
    if 0 < idx < len(corr) - 1:
        y0, y1, y2 = corr[idx - 1], corr[idx], corr[idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if denom != 0.0:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) <= 1.0:
                idx = idx + delta
    return -float(idx - center)


def shift_fractional(wave, delay, sr):
    """Move `wave` by a possibly fractional number of samples, zero filled."""
    x = as_channels_first(wave)
    if delay == 0:
        return x.copy()
    n = x.shape[1]
    # A phase ramp alone is a circular shift: the end would wrap round into
    # the start. Pad with silence past the shift (plus room for the
    # fractional part's ringing) so what falls off one end lands in the
    # padding, then trim back to the original length.
    pad = int(np.ceil(abs(float(delay)))) + 256
    size = n + pad
    ramp = np.exp(-2j * np.pi * np.fft.rfftfreq(size, d=1.0 / sr) * (float(delay) / sr))
    out = np.empty_like(x)
    for ch in range(x.shape[0]):
        out[ch] = np.fft.irfft(np.fft.rfft(x[ch], n=size) * ramp, n=size)[:n]
    return out


def align_to_fractional(reference, other, sr, max_lag_seconds=0.1):
    """`other` nudged onto `reference` with sub-sample precision."""
    lag = estimate_lag_fractional(reference, other, sr, max_lag_seconds)
    return shift_fractional(other, -lag, sr)


def _match_channels(wave, channels):
    if wave.shape[0] == channels:
        return wave
    if wave.shape[0] == 1:
        return np.repeat(wave, channels, axis=0)
    return np.repeat(wave[:1], channels, axis=0)


def match_channels(wave, channels: int) -> np.ndarray:
    """`wave` as (channels, samples) with the requested channel count.

    Public only because engine.py averages test-time-augmentation estimates that
    a mono model can hand back narrower than the mix it was fed.
    """
    return _match_channels(as_channels_first(wave), channels)


def _stft(x, sr, n_fft, hop):
    """The analysis transform, with the one window this module ever uses."""
    return signal.stft(
        x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann", boundary="zeros"
    )[2]


def _istft(spec, sr, n_fft, hop, length):
    """The synthesis transform, padded or trimmed back to `length`.

    The round trip loses a tail of samples at the edges, and every caller wants
    a signal exactly as long as it put in, so the fixup lives here rather than
    being repeated at each call site.
    """
    wave = signal.istft(
        spec, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann", boundary=True
    )[1]
    if len(wave) < length:
        wave = np.pad(wave, (0, length - len(wave)))
    return wave[:length]


def _pad_to_length(waves):
    """Zero-pad every member to the longest one."""
    length = max(w.shape[1] for w in waves)
    return [
        np.pad(w, ((0, 0), (0, length - w.shape[1]))) if w.shape[1] < length else w
        for w in waves
    ]


def ensemble(waveforms, sr=44100, algorithm="median", max_lag_seconds=0.1):
    """Combine several models' stems into one.

    Members are aligned to the first waveform before combining. Averaging stems
    that start a few milliseconds apart comb-filters the result, which sounds
    like the models disagreeing when really the plumbing did.

    "median" needs three or more members to reject an outlier; with two it
    degenerates to the mean, which is the correct behaviour anyway.
    """
    waves = [as_channels_first(w) for w in waveforms if w is not None]
    if not waves:
        raise ValueError("ensemble needs at least one waveform")
    if len(waves) == 1:
        return waves[0]

    ref = waves[0]
    channels = ref.shape[0]
    aligned = [ref] + [
        _match_channels(align_to(ref, w, sr, max_lag_seconds), channels) for w in waves[1:]
    ]

    padded = np.stack(_pad_to_length(aligned))

    if algorithm == "mean":
        return padded.mean(axis=0)
    if algorithm == "median":
        return np.median(padded, axis=0)
    raise ValueError(f"unknown ensemble algorithm: {algorithm}")


def _band_weights(weights, sr, n_fft):
    """Shape member weights across frequency so each band gets what it needs.

    A single scalar weight forces one trade across the whole spectrum: a clean
    lead thins the 120..750 Hz body and rounds off >6 kHz air, while a body-heavy
    lead holds onto vocal formants in 1..4.5 kHz. Tilting the weights by band
    lets supporting members fill in low-mid warmth and top-end transients while
    the lead keeps tighter authority over the vocal midrange.

    The shift scales with w0 * (1 - w0), so w0=0 and w0=1 stay exact and a higher
    primary_weight always dominates a lower one at every frequency.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or len(w) < 2:
        return w.reshape((-1, 1, 1))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    low_body = 1.0 / (1.0 + np.power(freqs / max(CROSSOVER_BODY_HZ, _EPS), 4.0))
    high_air = 1.0 / (1.0 + np.power(max(CROSSOVER_AIR_HZ, _EPS) / np.maximum(freqs, _EPS), 4.0))
    vocal_band = np.clip(1.0 - low_body - high_air, 0.0, 1.0)
    # Negative in the body/air bands (supporting models get a bigger voice
    # there), positive in the vocal band (the primary holds tighter control).
    contour = 0.5 * vocal_band - (low_body + 0.7 * high_air)
    w0 = float(w[0])
    span = CROSSOVER_TILT * w0 * (1.0 - w0)
    w0_curve = np.clip(w0 + span * contour, 0.0, 1.0)

    out = np.empty((len(w), len(freqs), 1), dtype=np.float64)
    out[0, :, 0] = w0_curve
    rest_sum = float(np.sum(w[1:]))
    if rest_sum > _EPS:
        shares = w[1:] / rest_sum
    else:
        shares = np.full(len(w) - 1, 1.0 / (len(w) - 1), dtype=np.float64)
    out[1:, :, 0] = shares[:, None] * (1.0 - w0_curve)[None, :]
    return out


def _combine_phase(specs, sr, n_fft):
    """The primary's phase, with midrange vocal-ghost bins calmed by cleaner members.

    Fullness-tuned Mel-Band models carry the richest magnitude body, but in the
    500..5000 Hz vocal zone their phase can stay grainy where a vocal was
    removed. Where the primary's magnitude sits well above the quietest member
    in that band, blending the complex unit phasor toward the cleaner member
    smooths the phase grain while keeping 100% of the combined magnitude and
    leaving bass and treble transient phases untouched.
    """
    z0 = specs[0]
    if len(specs) < 2:
        return np.angle(z0)
    mags = np.stack([np.abs(z) for z in specs])
    mag0 = mags[0]
    other_mags = mags[1:]
    min_idx = np.argmin(other_mags, axis=0)
    other_specs = np.stack(specs[1:])
    z_clean = np.take_along_axis(other_specs, min_idx[None, ...], axis=0)[0]
    mag_clean = np.abs(z_clean)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    lo_gate = 1.0 / (1.0 + np.power(max(PHASE_FIX_LO_HZ, _EPS) / np.maximum(freqs, _EPS), 4.0))
    hi_gate = 1.0 / (1.0 + np.power(freqs / max(PHASE_FIX_HI_HZ, _EPS), 4.0))
    band = (lo_gate * hi_gate)[:, None]

    excess = np.clip((mag0 - mag_clean) / (mag0 + _EPS), 0.0, 1.0)
    audible = (mag_clean > 1e-5).astype(np.float64)
    blend = PHASE_FIX_STRENGTH * band * excess * audible

    u0 = z0 / (mag0 + _EPS)
    u_clean = z_clean / (mag_clean + _EPS)
    return np.angle((1.0 - blend) * u0 + blend * u_clean)


def _combine_magnitude(specs, mode, weights, power=FULL_POWER, sr=None, n_fft=None):
    mags = np.stack([np.abs(z) for z in specs])
    if mode == "full":
        # Lead-weighted soft-max. Fuller than a mean because it never rounds a
        # transient down toward the quietest member, but the weights still
        # decide whose body leads, so the lead weight is not a dead number.
        if weights is None:
            return mags.max(axis=0)
        if sr is not None and n_fft is not None and np.asarray(weights).ndim == 1:
            w = _band_weights(weights, sr, n_fft)
        else:
            w = np.asarray(weights, dtype=np.float64).reshape((-1,) + (1,) * (mags.ndim - 1))
        return np.power(np.sum(w * np.power(mags, power), axis=0), 1.0 / power)
    if mode == "blend":
        if sr is not None and n_fft is not None and np.asarray(weights).ndim == 1:
            w = _band_weights(weights, sr, n_fft)
            return np.sum(w * mags, axis=0)
        return np.tensordot(weights, mags, axes=(0, 0))
    if mode == "agree":
        # The consensus, and the arity decides which one. Two members have no
        # majority to appeal to: their median is their mean, which is the thing
        # being avoided, so the quietest wins and a bin counts as vocal only when
        # both models saw it. Three or more can actually vote, and a median
        # throws out the odd model out instead of averaging it in. Taking the
        # minimum with three would be wrong in the other direction: one
        # under-detecting model would veto real vocals everywhere.
        if len(specs) < 3:
            return mags.min(axis=0)
        return np.median(mags, axis=0)
    raise ValueError(f"unknown combine mode: {mode}")


def _restore_transients(combined, aligned_members, sr):
    """Put back fast drum and pluck attacks that a 4096-sample STFT window rounds off.

    A 93 ms STFT frame spreads a 4 ms snare or kick transient across the window
    when magnitudes are blended. Comparing a fast (4 ms) RMS envelope to a slow
    (45 ms) body envelope locates real transient spikes in the aligned stems and
    restores any crest that the spectral combine shaved down, while leaving
    steady tones completely untouched.
    """
    n = combined.shape[1]
    fast_win = max(3, int(round(sr * (TRANSIENT_FAST_MS / 1000.0))))
    slow_win = max(fast_win + 2, int(round(sr * (TRANSIENT_SLOW_MS / 1000.0))))
    if n < slow_win:
        return combined

    def crest_ratio(wave_1d):
        sq = np.square(wave_1d)
        fast = np.sqrt(np.maximum(ndimage.uniform_filter1d(sq, size=fast_win, mode="nearest"), 0.0) + _EPS)
        slow = np.sqrt(np.maximum(ndimage.uniform_filter1d(sq, size=slow_win, mode="nearest"), 0.0) + _EPS)
        return fast / slow

    out = combined.copy()
    for ch in range(combined.shape[0]):
        comb_ratio = crest_ratio(combined[ch])
        ref_ratio = np.max(np.stack([crest_ratio(w[ch]) for w in aligned_members]), axis=0)
        active = (ref_ratio > TRANSIENT_THRESHOLD) & (ref_ratio > comb_ratio)
        gain = np.ones_like(comb_ratio)
        gain[active] = np.clip(
            np.power(ref_ratio[active] / (comb_ratio[active] + _EPS), 0.7),
            1.0,
            TRANSIENT_MAX_GAIN,
        )
        out[ch] = combined[ch] * gain
    return out


def combine_residuals(
    residuals,
    sr=44100,
    max_lag_seconds=0.1,
    n_fft=N_FFT,
    hop=HOP,
):
    """Turn several models' "there is still vocal here" estimates into one.

    Every member ran on the same instrumental, so they are all answering the
    same question about the same bins and they can be compared bin by bin. What
    comes out is the consensus, and the arity decides its shape: with two models
    the quietest member wins per bin, so a bin counts as vocal only when both saw
    it; with three or more it is a median, which throws the odd model out.

    The average is the wrong combinator here, and provably so. Averaging two
    estimates halves a lone model's false positive rather than vetoing it, and
    halves its musical-noise flicker along with it, so the artifact survives at
    half strength and still lands in the output. A consensus cannot do that: a
    bin only one model believes in stays at the level the others call music, and
    `soft_mask_subtract` then has almost nothing to remove there.

    The error is deliberately asymmetric. Disagreement leaves vocal in, which
    is the recoverable mistake. Agreement removes music, which is not. That
    suits a listener who would rather have a little vocal than a thin
    instrumental, and it is the opposite trade to the one that maximises a
    separation score.

    The first member's phase is kept, so the surviving vocal is the lead's idea
    of its own shape rather than a blend nobody sang.
    """
    waves = [as_channels_first(w) for w in residuals if w is not None]
    if not waves:
        raise ValueError("combine_residuals needs at least one waveform")
    if len(waves) == 1:
        return waves[0]

    ref = waves[0]
    channels = ref.shape[0]
    aligned = [ref] + [
        _match_channels(align_to_fractional(ref, w, sr, max_lag_seconds), channels)
        for w in waves[1:]
    ]
    aligned = _pad_to_length(aligned)

    out = np.zeros((channels, aligned[0].shape[1]), dtype=np.float64)
    length = out.shape[1]
    for ch in range(channels):
        specs = [_stft(w[ch], sr, n_fft, hop) for w in aligned]
        mag = _combine_magnitude(specs, "agree", None)
        # the first member's phase carrying the agreed magnitude
        spec = mag * np.exp(1j * np.angle(specs[0]))
        out[ch] = _istft(spec, sr, n_fft, hop, length)
    return out


def combine_stems(
    waveforms,
    sr=44100,
    mode="full",
    primary_weight=0.6,
    max_lag_seconds=0.1,
    n_fft=N_FFT,
    hop=HOP,
    resolution="single",
    progress=None,
):
    """Blend several models' stems, keeping the first one's voice.

    The first waveform is the primary: its phase is preserved (with midrange
    vocal-ghost bins calmed by cleaner members), so its transient shape, stereo
    image and tone survive, and the other members add magnitude. When the input
    is stereo, the combine runs in Mid/Side space so wide guitars, pads and room
    ambience in the Side channel can borrow the fullest stereo width across the
    group without pulling centered vocal bleed up in the Mid channel. `mode`:

        "full"    lead-weighted soft-max magnitude. Fuller than blend and the
                  one that never rounds a transient toward the quietest member,
                  while the lead still takes the largest share.
        "blend"   primary-weighted magnitude mean. Smoother, a touch cleaner.
        "median"  the old per-sample median, for anyone who wants it.

    `resolution` decides how many windows the blend is computed with. "single"
    uses `n_fft` for the whole spectrum, which forces one trade between a
    coherent low end and a transient that is not smeared. "multi" runs the same
    blend at 8192, 4096 and 2048 samples and takes each band from the window
    that suits it, with crossovers that sum to exactly one so the three bands
    reconstruct the signal instead of stacking on top of each other.

    Members are aligned to the primary with sub-sample precision first, or the
    blend comb-filters.

    `progress(done, total)` is called as each member is aligned and each channel
    is folded, so a caller can keep a bar moving through what is the longest
    single step of a deep clean instead of watching it park on one number.
    """
    waves = [as_channels_first(w) for w in waveforms if w is not None]
    if not waves:
        raise ValueError("combine_stems needs at least one waveform")
    if len(waves) == 1:
        return waves[0]

    multi = resolution == "multi"
    resolutions = COMBINE_BANDS if multi else ((n_fft, hop),)

    ref = waves[0]
    channels = ref.shape[0]
    # One unit per alignment and one per component per resolution: the
    # alignments walk every member and the transform work is where the time
    # sits, so the two together cover the whole step rather than reporting only
    # at its ends.
    components = 2 if channels == 2 else channels
    total_units = max(1, (len(waves) - 1) + len(resolutions) * components)
    done = 0

    def report():
        if progress is not None:
            progress(done, total_units)

    report()
    aligned = [ref]
    for w in waves[1:]:
        aligned.append(
            _match_channels(align_to_fractional(ref, w, sr, max_lag_seconds), channels)
        )
        done += 1
        report()

    length = max(w.shape[1] for w in aligned)
    aligned = _pad_to_length(aligned)

    if mode == "median":
        result = ensemble(aligned, sr=sr, algorithm="median")
        done = total_units
        report()
        return result
    if mode not in ("full", "blend"):
        raise ValueError(f"unknown combine mode: {mode}")

    # Both modes lean on the lead: "blend" as a weighted mean, "full" as a
    # weighted soft-max. The lead's share is never a dead number.
    others = max(1, len(aligned) - 1)
    weights = np.array(
        [primary_weight] + [(1.0 - primary_weight) / others] * others, dtype=np.float64
    )
    weights /= weights.sum()

    # The side channel gives the lead less of the say, so the widest member can
    # fill the image in without dragging centered bleed up with it. A lead
    # already at or above the cap is left alone: it was chosen, and taking its
    # own sides away would be the combine overruling the pick.
    side_p = (
        min(float(primary_weight), SIDE_PRIMARY_CAP)
        if primary_weight <= 0.85
        else float(primary_weight)
    )
    side_weights = np.array(
        [side_p] + [(1.0 - side_p) / others] * others, dtype=np.float64
    )
    side_weights /= side_weights.sum()

    out = np.zeros((channels, length), dtype=np.float64)
    folded = [np.zeros(length, dtype=np.float64) for _ in range(components)]
    for index, (band_fft, band_hop) in enumerate(resolutions):
        spectra = _combined_spectra(
            aligned, mode, weights, side_weights, sr, band_fft, band_hop
        )
        if multi:
            band_weights = combine_band_weights(
                index, np.fft.rfftfreq(band_fft, d=1.0 / sr)
            )[:, None]
        else:
            band_weights = None
        for component, spec in enumerate(spectra):
            if band_weights is not None:
                spec = spec * band_weights
            folded[component] += _istft(spec, sr, band_fft, band_hop, length)
            done += 1
            report()

    if channels == 2:
        out[0] = folded[0] + folded[1]
        out[1] = folded[0] - folded[1]
    else:
        for ch in range(channels):
            out[ch] = folded[ch]

    out = _restore_transients(out, aligned, sr)
    return _restore_body(out, aligned, sr)


def _combined_spectra(aligned, mode, weights, side_weights, sr, n_fft, hop):
    """The blended complex spectrum at one resolution, per component.

    Two components for a stereo pair (Mid and Side, which the caller folds back
    into L/R once every band has been summed), one per channel otherwise.
    """
    if aligned[0].shape[0] == 2:
        specs_mid = [_stft(0.5 * (w[0] + w[1]), sr, n_fft, hop) for w in aligned]
        specs_side = [_stft(0.5 * (w[0] - w[1]), sr, n_fft, hop) for w in aligned]
        mid = _combine_magnitude(
            specs_mid, mode, weights, power=FULL_POWER, sr=sr, n_fft=n_fft
        ) * np.exp(1j * _combine_phase(specs_mid, sr, n_fft))
        side = _combine_magnitude(
            specs_side, mode, side_weights, power=SIDE_FULL_POWER, sr=sr, n_fft=n_fft
        ) * np.exp(1j * _combine_phase(specs_side, sr, n_fft))
        return [mid, side]

    spectra = []
    for ch in range(aligned[0].shape[0]):
        specs = [_stft(w[ch], sr, n_fft, hop) for w in aligned]
        spectra.append(
            _combine_magnitude(specs, mode, weights, power=FULL_POWER, sr=sr, n_fft=n_fft)
            * np.exp(1j * _combine_phase(specs, sr, n_fft))
        )
    return spectra


def _percussive_shield(mag_inst, sr, n_fft):
    """Locate broadband vertical drum transients so the vocal mask leaves them alone.

    Vocals are horizontal ridges (sustained over time, narrow in frequency) while
    kick, snare and clap hits are vertical ridges (1..2 frames wide, spanning
    hundreds of Hz). A vertical median filter keeps the drum spike and rejects
    the vocal harmonic; a horizontal median filter does the opposite.

    Two guards stop background noise from masquerading as a drum hit: an energy
    floor ignores quiet bins, and a broadband frame gate requires the vertical
    excess to span across frequency in that frame rather than sitting on a lone
    noise bin.
    """
    n_bins, n_frames = mag_inst.shape
    if n_frames < 5 or n_bins < 17:
        return np.zeros_like(mag_inst)
    t_win = min(9, n_frames if n_frames % 2 == 1 else n_frames - 1)
    harm = ndimage.median_filter(mag_inst, size=(1, t_win))
    perc = ndimage.median_filter(mag_inst, size=(17, 1))

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    freq_gate = (1.0 / (1.0 + np.power(freqs / max(PERC_SHIELD_MAX_HZ, _EPS), 6.0)))[:, None]

    floor_mag = float(np.sqrt(np.mean(np.square(mag_inst)))) + _EPS
    excess = np.maximum(0.0, perc - PERC_SHIELD_MARGIN * harm) * freq_gate
    bin_shield = np.square(excess) / (
        np.square(harm) + np.square(excess) + np.square(0.5 * floor_mag)
    )
    # A real drum transient lights up a vertical column of bins at once; a lone
    # noise fluctuation does not.
    frame_flux = np.mean(excess, axis=0, keepdims=True) / (0.25 * floor_mag)
    frame_gate = np.clip(frame_flux * frame_flux, 0.0, 1.0)
    return bin_shield * frame_gate


def _harmonic_fill(z_inst, gain, sr, n_fft, hop, length):
    """Synthesize subtle low-mid overtones into midrange bins notched by the mask.

    When a loud vocal is carved out of the 280..2400 Hz midrange, the overtones
    of the instruments playing behind the voice leave with it. The 100..360 Hz
    fundamental band of the instrumental is clean of vocal bleed, so gently
    saturating that band generates in-key 2nd and 3rd harmonics of the actual
    music playing at that moment. Gating the result by (1 - gain) means energy
    is only ever added back into bins the mask actually carved.
    """
    removed_share = 1.0 - gain
    if np.max(removed_share) <= 1e-4:
        return np.zeros_like(z_inst)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    low_band = (
        1.0
        / (1.0 + np.power(max(HARMONIC_LOW_LO_HZ, _EPS) / np.maximum(freqs, _EPS), 4.0))
        / (1.0 + np.power(freqs / max(HARMONIC_LOW_HI_HZ, _EPS), 4.0))
    )
    low_wave = _istft(z_inst * low_band[:, None], sr, n_fft, hop, length)
    rms = _rms(low_wave)
    if rms <= 1e-6:
        return np.zeros_like(z_inst)

    normed = low_wave / rms
    # Asymmetric soft saturation: tanh supplies odd (3rd) harmonics and the
    # squared term supplies even (2nd) harmonics of the fundamental band.
    excited = (np.tanh(2.2 * normed) + 0.25 * np.tanh(np.square(normed)) - normed) * rms
    z_exc = _stft(excited, sr, n_fft, hop)

    mid_band = (
        1.0
        / (1.0 + np.power(max(HARMONIC_FILL_LO_HZ, _EPS) / np.maximum(freqs, _EPS), 4.0))
        / (1.0 + np.power(freqs / max(HARMONIC_FILL_HI_HZ, _EPS), 4.0))
    )[:, None]

    mag_inst = np.abs(z_inst)
    mag_exc = np.abs(z_exc)
    cap_mag = HARMONIC_FILL_AMOUNT * removed_share * mid_band * mag_inst
    fill_mag = np.minimum(mag_exc * mid_band * removed_share, cap_mag)
    return fill_mag * np.exp(1j * np.angle(z_exc))


def _subtract_component(
    inst_1d,
    res_1d,
    sr,
    n_fft,
    hop,
    alpha,
    power,
    floor,
    keep_low,
    length,
    hole_fill=True,
    lowrank=False,
):
    z_inst = _stft(inst_1d, sr, n_fft, hop)
    z_res = _stft(res_1d, sr, n_fft, hop)
    mag_inst = np.abs(z_inst)
    ratio = np.clip(np.abs(z_res) / (mag_inst + _EPS), 0.0, 1.0)
    gain = np.maximum(1.0 - alpha * np.power(ratio, power), floor)
    shield = _percussive_shield(mag_inst, sr, n_fft)
    gain = gain + shield * (1.0 - gain)
    if keep_low is not None:
        gain[keep_low, :] = 1.0
    fill = _harmonic_fill(z_inst, gain, sr, n_fft, hop, length)
    if hole_fill:
        # The harmonic term only repopulates the low-mid overtones of a notch.
        # The hole fill estimates the carved bins themselves, from the level
        # their neighbours and their own open frames still hold.
        fill = fill + _hole_fill(z_inst, gain, sr, n_fft, hop, length, lowrank=lowrank)
    return _istft(z_inst * gain + fill, sr, n_fft, hop, length)


def soft_mask_subtract(
    instrumental,
    residual,
    sr=44100,
    n_fft=N_FFT,
    hop=HOP,
    alpha=MASK_ALPHA,
    power=MASK_POWER,
    floor=MASK_FLOOR,
    keep_low_hz=0.0,
    max_loss_db=None,
    add_back=0.0,
    hole_fill=True,
    lowrank=False,
):
    """Pull `residual` out of `instrumental` with a soft spectral mask.

    Straight subtraction also removes the instrumental energy the vocal model
    mistook for a voice, and that is what makes hard cleanup sound hollow. Here
    each bin's gain is

        1 - alpha * (|residual| / |instrumental|) ** power,  floored

    so a bin only loses energy in proportion to how sure the model is that a
    voice lives there. The instrumental keeps its own phase.

    When the signal is stereo, the mask runs in Mid/Side space instead of Left/
    Right. Lead vocals sit in the Mid channel while wide guitars, pads and room
    ambience sit in the Side channel; masking L/R directly lets a centered vocal
    carve notches out of the stereo sides. In Mid/Side, the Mid channel gets the
    full cleanup and the Side channel gets a gentler scale and higher floor.

    Six guards keep it from gutting the music:

        Mid/Side      stereo sides are shielded from center vocal subtraction.
        HPSS shield   broadband vertical drum transients are protected.
        harmonic fill notched midrange bins get subtle low-mid overtones back.
        hole fill     the carved bins are partly refilled from the levels their
                      neighbours and their own open frames still hold.
        keep_low_hz   nothing below this frequency is ever attenuated, because
                      that is where bass and body live and vocal models leak.
        max_loss_db   the broadband loss is capped, so no mask can over-reach.
        add_back      0..1 of the mask's removal is put back, for when the
                      subtraction is right but the result is too thin.

    Returns (cleaned, removed), both (channels, samples).
    """
    inst = as_channels_first(instrumental)
    res = as_channels_first(residual)
    n = min(inst.shape[1], res.shape[1])
    if n <= 0:
        raise ValueError("instrumental and residual share no samples")
    inst = inst[:, :n]
    res = _match_channels(res[:, :n], inst.shape[0])

    keep_low = np.fft.rfftfreq(n_fft, d=1.0 / sr) < keep_low_hz if keep_low_hz > 0 else None

    cleaned = np.zeros_like(inst)
    if inst.shape[0] == 2:
        mid_inst = 0.5 * (inst[0] + inst[1])
        side_inst = 0.5 * (inst[0] - inst[1])
        mid_res = 0.5 * (res[0] + res[1])
        side_res = 0.5 * (res[0] - res[1])

        mid_clean = _subtract_component(
            mid_inst, mid_res, sr, n_fft, hop, alpha, power, floor, keep_low, n,
            hole_fill=hole_fill, lowrank=lowrank,
        )
        side_alpha = alpha * SIDE_MASK_SCALE
        side_floor = max(floor, SIDE_MASK_FLOOR)
        side_clean = _subtract_component(
            side_inst,
            side_res,
            sr,
            n_fft,
            hop,
            side_alpha,
            power + 0.5,
            side_floor,
            keep_low,
            n,
            hole_fill=hole_fill,
            lowrank=lowrank,
        )
        cleaned[0] = mid_clean + side_clean
        cleaned[1] = mid_clean - side_clean
    else:
        for ch in range(inst.shape[0]):
            cleaned[ch] = _subtract_component(
                inst[ch], res[ch], sr, n_fft, hop, alpha, power, floor, keep_low, n,
                hole_fill=hole_fill, lowrank=lowrank,
            )

    if add_back > 0.0:
        removed = inst - cleaned
        cleaned = inst - (1.0 - float(add_back)) * removed

    if max_loss_db is not None:
        removed = inst - cleaned
        cap = _rms(inst) * (10.0 ** (float(max_loss_db) / 20.0))
        current = _rms(removed)
        if current > cap:
            cleaned = inst - removed * (cap / current)

    return cleaned, inst - cleaned


def tilt_eq(
    wave,
    sr=44100,
    low_shelf_db=GLUE_LOW_SHELF_DB,
    high_shelf_db=GLUE_HIGH_SHELF_DB,
    warmth_db=0.0,
    low_hz=GLUE_LOW_HZ,
    warmth_hz=GLUE_WARMTH_HZ,
    high_hz=GLUE_HIGH_HZ,
    n_fft=N_FFT,
    hop=HOP,
):
    """A gentle low/high shelf (and optional low-mid warmth bell) in the STFT domain.

    Zero-phase by construction, so the tilt that is meant to put weight back
    cannot smear the transients it is protecting. Each band's edge is a smooth
    curve rather than a brick wall, so there is no ripple at the corner.
    """
    x = as_channels_first(wave)
    if low_shelf_db == 0.0 and high_shelf_db == 0.0 and warmth_db == 0.0:
        return x.copy()

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    low_lin = 10.0 ** (float(low_shelf_db) / 20.0)
    high_lin = 10.0 ** (float(high_shelf_db) / 20.0)
    # gain ** (1 / (1 + (f/fc)**4)): the full shelf well past the corner, unity
    # well before it, and a smooth shoulder between the two.
    low_gain = low_lin ** (1.0 / (1.0 + np.power(freqs / max(low_hz, _EPS), 4.0)))
    high_gain = high_lin ** (
        1.0 / (1.0 + np.power(max(high_hz, _EPS) / np.maximum(freqs, _EPS), 4.0))
    )
    gain = low_gain * high_gain
    if warmth_db != 0.0:
        warmth_lin = 10.0 ** (float(warmth_db) / 20.0)
        log_dist = np.log2(np.maximum(freqs, _EPS) / max(warmth_hz, _EPS))
        warmth_bell = warmth_lin ** (1.0 / (1.0 + np.power(log_dist / 0.75, 4.0)))
        gain = gain * warmth_bell

    out = np.empty_like(x)
    for ch in range(x.shape[0]):
        z = _stft(x[ch], sr, n_fft, hop)
        out[ch] = _istft(z * gain[:, None], sr, n_fft, hop, x.shape[1])
    return out


def _mid_side(stereo):
    """The Mid and Side of a two-channel array, each half the sum or difference."""
    return 0.5 * (stereo[0] + stereo[1]), 0.5 * (stereo[0] - stereo[1])


def _vocal_ducked_mid_fold(inst_mid, delta_mid, sr, corner_hz, n_fft=N_FFT, hop=HOP):
    """Fold the Mid difference where it is shaved body, block it where it is voice.

    Below `corner_hz` the Mid difference is bass body and passes in full. Above
    `corner_hz`, a bin where `|delta_mid| >> |inst_mid|` is a vocal the model
    removed and must stay out, whereas a bin where `|delta_mid|` is a small
    fraction of `|inst_mid|` is an existing center instrument (snare body, piano,
    guitar) that the separation slightly thinned. Gating each bin by that ratio
    restores shaved midrange body in the center without handing the vocal back.

    The ratio decision itself lives in `_fold_gate`, because the gated fold
    applies the same judgement to both channels of the stereo image.
    """
    z_delta = _stft(delta_mid, sr, n_fft, hop)
    gain = _fold_gate(inst_mid, delta_mid, sr, corner_hz, n_fft, hop, z_delta=z_delta)
    return _istft(z_delta * gain, sr, n_fft, hop, len(delta_mid))


def _center_safe_delta(instrumental, reference, sr, amount):
    """The fold the reference would add, minus centred vocal bins above the body.

    The fold is what the reference has and the instrumental does not, so it is
    taken as a difference first and split second. Filtering the difference keeps
    the stage the same small correction it always was: the split decides *where*
    the correction is allowed to land, not how big it is.

    Above GLUE_CENTER_HZ the Side channel folds in full, while the Mid channel
    is spectrally gated by `_vocal_ducked_mid_fold`: bins where a loud centered
    vocal was removed are blocked, and bins where an existing center instrument
    lost a sliver of midrange body are let through.

    A mono pair has no side to fold, so it uses the vocal-ducked Mid fold on its
    own.
    """
    delta = reference - instrumental
    channels = delta.shape[0]
    if channels != 2:
        inst_mono = instrumental.mean(axis=0)
        delta_mono = delta.mean(axis=0)
        safe_mid = _vocal_ducked_mid_fold(inst_mono, delta_mono, sr, GLUE_CENTER_HZ)
        return instrumental + amount * safe_mid[None, :]
    inst_mid, _ = _mid_side(instrumental)
    mid, side = _mid_side(delta)
    safe_mid = _vocal_ducked_mid_fold(inst_mid, mid, sr, GLUE_CENTER_HZ)
    out = np.empty_like(delta)
    out[0] = instrumental[0] + amount * (safe_mid + side)
    out[1] = instrumental[1] + amount * (safe_mid - side)
    return out


def restore_glue(
    instrumental,
    reference,
    sr=44100,
    amount=GLUE_AMOUNT,
    center_safe=False,
    gated=False,
    **tilt,
):
    """Fold a little of the reference mix back into the instrumental.

    The reference is the input the model saw, and the instrumental came out of
    that same input, so the two are synchronous by construction and are mixed
    as they are. There is deliberately no offset search here.

    There used to be one, over a 100ms window, borrowed from the ensemble code
    that genuinely needs it because separate model runs land milliseconds
    apart. On a dense mix that window is full of side lobes, and the search
    settled on one 7.4ms away, where the correlation was -0.10 while the true
    offset sat at 0.89. Folding the mix in 7.4ms out of phase comb-filters the
    whole thing, which is exactly the distorted, phasey sound this stage is
    supposed to be curing. Nothing is gained by searching for an offset that
    cannot exist, so it does not search.

    Both the fold and the tilt are small on purpose: the aim is the room and the
    low-mid body, not the vocal coming back up.

    Three modes, and only one of them is right for a given run:

        default       the whole band, for a result that already had a voice
                      subtracted and can afford the fold
        center_safe   keeps the middle of the mix out of it above GLUE_CENTER_HZ
                      and folds the sides plus the low body. It assumes the
                      voice is centred, which is the one thing usually true; a
                      wide-doubled or hard-panned vocal still comes back with
                      the sides
        gated         the ratio test run in both components, so a removed voice
                      is blocked in the middle and on the sides too, and shaved
                      body in the middle is recovered instead of given up

    Returns the glued waveform, (channels, samples).
    """
    inst = as_channels_first(instrumental)
    ref = _match_channels(as_channels_first(reference), inst.shape[0])
    n = inst.shape[1]
    if ref.shape[1] < n:
        ref = np.pad(ref, ((0, 0), (0, n - ref.shape[1])))
    ref = ref[:, :n]

    amount = float(np.clip(amount, 0.0, 1.0))
    if gated:
        mixed = _gated_delta(inst, ref, sr, amount)
    elif center_safe:
        mixed = _center_safe_delta(inst, ref, sr, amount)
    else:
        mixed = (1.0 - amount) * inst + amount * ref
    return tilt_eq(mixed, sr=sr, **tilt)


def _retention_db(inst, out):
    """Energy retention between two mono signals, in dB, unrounded."""
    n = min(len(inst), len(out))
    if n <= 0:
        return 0.0
    return float(20.0 * np.log10(_rms(out[:n]) / _rms(inst[:n])))


def fullness_metrics(original, processed, sr=44100, low_hz=250.0):
    """How much body the processing kept, in dB. No reference stem needed.

    These are the honest proxies for "full" when nobody can listen in a test:
    overall energy retention, low-band retention (bass and warmth), and crest
    retention (transients and peaks). A subtractive pass always loses some, so
    the numbers are read as a floor to stay above, not a score to maximise.
    """
    inst = _mono(as_channels_first(original))
    out = _mono(as_channels_first(processed))
    n = min(len(inst), len(out))
    if n <= 0:
        return {"rms_ret_db": 0.0, "low_ret_db": 0.0, "crest_db": 0.0}
    inst, out = inst[:n], out[:n]

    rms_ret = _retention_db(inst, out)
    crest_ret = 20.0 * np.log10(
        (np.max(np.abs(out)) / _rms(out)) / (np.max(np.abs(inst)) / _rms(inst))
    )

    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    low = freqs < low_hz

    def low_energy(x):
        return float(np.sqrt(np.sum(np.square(np.abs(np.fft.rfft(x))[low]))) + _EPS)

    low_ret = 20.0 * np.log10(low_energy(out) / low_energy(inst))
    return {
        "rms_ret_db": round(float(rms_ret), 2),
        "low_ret_db": round(float(low_ret), 2),
        "crest_db": round(float(crest_ret), 2),
    }


def rms_retention_db(original, processed) -> float:
    """Energy retention alone, in dB, to the same two places as the meter above.

    fullness_metrics computes the low-band and crest readings with a pair of
    full-length rFFTs, and they are worth it for the sweep's log line. The glue
    stage quotes the energy term and nothing else, so it asks for the energy
    term and nothing else.
    """
    return round(
        _retention_db(_mono(as_channels_first(original)), _mono(as_channels_first(processed))), 2
    )


class CleanupSummary(TypedDict):
    residual_suppression_db: float
    instrumental_loss_db: float


def cleanup_summary(instrumental, cleaned, residual) -> CleanupSummary:
    """Measured evidence for the log, in dB.

    residual_suppression_db: how much quieter the leftover vocal estimate is
    once the cleanup has run. More negative is better; 0 means it did nothing.
    instrumental_loss_db: how much of the instrumental went with it. Some loss
    is unavoidable and expected, since the voice was part of that signal.
    """
    inst = _mono(as_channels_first(instrumental))
    out = _mono(as_channels_first(cleaned))
    res = _mono(as_channels_first(residual))
    n = min(len(inst), len(out), len(res))
    if n <= 0:
        return {"residual_suppression_db": 0.0, "instrumental_loss_db": 0.0}
    removed = inst[:n] - out[:n]
    leftover = res[:n] - removed
    return {
        "residual_suppression_db": round(20.0 * np.log10(_rms(leftover) / _rms(res[:n])), 1),
        "instrumental_loss_db": round(20.0 * np.log10(_rms(removed) / _rms(inst[:n])), 1),
    }


# ---------------------------------------------------------------------------
# The fullness meter
# ---------------------------------------------------------------------------


def _hz_to_mel(freqs):
    """Slaney's mel scale.

    Reproduced rather than approximated because the meter is only worth having
    if its numbers can be held against the published ones, and those were
    computed through librosa's default filter bank, which is Slaney and not HTK.
    """
    f = np.asarray(freqs, dtype=np.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    linear = f / f_sp
    return np.where(
        f >= min_log_hz,
        min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep,
        linear,
    )


def _mel_to_hz(mels):
    m = np.asarray(mels, dtype=np.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        m >= min_log_mel,
        min_log_hz * np.exp(logstep * (m - min_log_mel)),
        f_sp * m,
    )


def mel_filter_bank(sr, n_fft, n_mels):
    """librosa.filters.mel at its defaults: Slaney scale, Slaney norm, area of 0.5."""
    fmax = float(sr) / 2.0
    points = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(fmax), n_mels + 2))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    banks = np.zeros((n_mels, len(freqs)), dtype=np.float64)
    fdiff = np.diff(points)
    ramps = points[:, None] - freqs[None, :]
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        banks[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (points[2:] - points[:n_mels])
    return banks * enorm[:, None]


def _mel_magnitude(wave, sr, n_fft, hop, n_mels):
    """The mel magnitude spectrogram of a signal, mono folded."""
    x = _mono(as_channels_first(wave))
    return mel_filter_bank(sr, n_fft, n_mels) @ np.abs(_stft(x, sr, n_fft, hop))


def _mel_db(mel, top_db=FULLNESS_TOP_DB):
    """Magnitudes to dB, floored `top_db` under this signal's own peak.

    The floor is per signal, exactly as the reference implementation does it.
    It is what keeps a quiet passage's noise floor from counting as content the
    estimate invented.
    """
    db = 20.0 * np.log10(np.maximum(mel, FULLNESS_AMP_FLOOR))
    if db.size == 0:
        return db
    return np.maximum(db, float(db.max()) - float(top_db))


def _bleed_full_scores(diff):
    """The two scores out of a dB difference matrix, estimate minus reference.

    Negative cells are content the estimate lost and positive cells are content
    it invented, so Fullness is set by the average miss and Bleedless by the
    average addition. A matrix with nothing on one side scores 100 for that
    side, which is what "there was nothing wrong in that direction" means here.
    """
    values = diff.reshape(-1)
    positive = values[values > 0.0]
    negative = values[values < 0.0]
    bleedless = 100.0 / (float(positive.mean()) + 1.0) if positive.size else 100.0
    fullness = 100.0 / (-float(negative.mean()) + 1.0) if negative.size else 100.0
    return {"fullness": round(fullness, 2), "bleedless": round(bleedless, 2)}


def fullness_bleedless(
    reference,
    estimate,
    sr=44100,
    n_fft=FULLNESS_N_FFT,
    hop=FULLNESS_HOP,
    n_mels=FULLNESS_N_MELS,
    top_db=FULLNESS_TOP_DB,
):
    """How much the estimate lost (Fullness) and invented (Bleedless).

    `reference` is the truth and `estimate` is the candidate, both
    (channels, samples) and both level matched. See the constants block for why
    level matching is not optional.

    This is MVSEP's own pair of scores, so a run's numbers can be held against
    the leaderboard's. Their one real limitation is worth restating: it is an
    average over cells, so a single missing instrument in a busy mix barely
    moves it, while a uniformly shaved octave moves it a lot. That is the right
    bias for this app, whose failure mode is an octave of body going missing.
    """
    if reference is None or estimate is None:
        raise ValueError("the meter needs both a reference and an estimate")
    ref_db = _mel_db(_mel_magnitude(reference, sr, n_fft, hop, n_mels), top_db)
    est_db = _mel_db(_mel_magnitude(estimate, sr, n_fft, hop, n_mels), top_db)
    frames = min(ref_db.shape[1], est_db.shape[1])
    if frames < 1:
        return {"fullness": 100.0, "bleedless": 100.0}
    return _bleed_full_scores(est_db[:, :frames] - ref_db[:, :frames])


def fullness_bleedless_multires(reference, estimate, sr=44100):
    """The same pair averaged over three window sizes.

    One window is a compromise: 4096 samples resolves the low body and smears a
    snare. Three of them, with the mel count derived per window the way the
    reference implementation derives it, measures both ends.
    """
    scores = [
        fullness_bleedless(reference, estimate, sr, n_fft=n_fft, hop=hop, n_mels=n_fft // 8)
        for n_fft, hop in FULLNESS_MULTIRES
    ]
    return {
        "fullness": round(float(np.mean([s["fullness"] for s in scores])), 2),
        "bleedless": round(float(np.mean([s["bleedless"] for s in scores])), 2),
    }


def fullness_proxy(
    mix,
    output,
    residual,
    sr=44100,
    n_fft=FULLNESS_N_FFT,
    hop=FULLNESS_HOP,
    n_mels=FULLNESS_N_MELS,
    top_db=FULLNESS_TOP_DB,
):
    """Fullness when nobody has the true instrumental, plus how much of the
    spectrogram that number rests on.

    A real run has no ground truth. It does have the vocal models, and where a
    vocal model hears nothing, the mix *is* the instrumental. So the meter runs
    over those cells only, and `coverage` reports the share of the spectrogram
    that survived the test. Read the two together: a high score over 8% of the
    cells is a much weaker statement than the same score over 70% of them.

    This is a proxy and is named like one everywhere it is reported.
    """
    if mix is None or output is None or residual is None:
        raise ValueError("the proxy meter needs the mix, the output and the residual")
    mix_mel = _mel_magnitude(mix, sr, n_fft, hop, n_mels)
    out_mel = _mel_magnitude(output, sr, n_fft, hop, n_mels)
    res_mel = _mel_magnitude(residual, sr, n_fft, hop, n_mels)

    frames = min(mix_mel.shape[1], out_mel.shape[1], res_mel.shape[1])
    if frames < 1:
        return {"fullness": 100.0, "coverage": 0.0}
    mix_mel, out_mel, res_mel = mix_mel[:, :frames], out_mel[:, :frames], res_mel[:, :frames]

    quiet = res_mel < FULLNESS_PROXY_RES_RATIO * mix_mel
    audible = mix_mel > FULLNESS_PROXY_MIX_FLOOR
    cells = quiet & audible
    if not cells.any():
        return {"fullness": 100.0, "coverage": 0.0}

    diff = _mel_db(out_mel, top_db) - _mel_db(mix_mel, top_db)
    scores = _bleed_full_scores(diff[cells])
    return {"fullness": scores["fullness"], "coverage": round(float(cells.mean()), 3)}


def _band_label(low, high, sr):
    """A readable name for a profile band, clamped to what the rate can carry."""
    nyquist = float(sr) / 2.0
    low = min(float(low), nyquist)
    if high is None or float(high) >= nyquist:
        return f"{low / 1000:.0f}k+" if low >= 1000 else f"{low:.0f}+"
    high = min(float(high), nyquist)
    if low >= 1000:
        return f"{low / 1000:.0f}k-{high / 1000:.0f}k"
    if high >= 1000:
        return f"{low:.0f}-{high / 1000:.0f}k"
    return f"{low:.0f}-{high:.0f}"


def _band_energies(wave, sr, bands=PROFILE_BANDS, window=PROFILE_WINDOW):
    """Energy per band, summed over half-overlapped windows.

    A whole-file FFT would be one transform instead of hundreds, but on a
    four-minute file it is a hundred-megabyte allocation for a diagnostic line,
    and Welch averaging is the cheaper and steadier answer.
    """
    x = _mono(as_channels_first(wave))
    if x.size == 0:
        return [0.0] * len(bands)
    window = int(min(window, max(1024, x.size)))
    step = max(1, window // 2)
    win = np.hanning(window)
    freqs = np.fft.rfftfreq(window, d=1.0 / sr)
    power = np.zeros(len(freqs), dtype=np.float64)
    for start in range(0, max(1, x.size - window + 1), step):
        frame = x[start : start + window]
        if frame.size < window:
            frame = np.pad(frame, (0, window - frame.size))
        power += np.square(np.abs(np.fft.rfft(frame * win)))
    out = []
    nyquist = float(sr) / 2.0
    for low, high in bands:
        if low >= nyquist:
            out.append(0.0)
            continue
        edge = nyquist + 1.0 if high is None else min(float(high), nyquist + 1.0)
        cells = (freqs >= low) & (freqs < edge)
        out.append(float(round(10.0 * np.log10(float(power[cells].sum()) + _EPS), 1)))
    return out


def band_removal_profile(reference, processed, sr=44100, bands=PROFILE_BANDS):
    """How far each band moved between two signals, in dB.

    The point is to answer "where did it go thin" on a real track without
    guessing at a shelf. Negative means the band lost energy.
    """
    if reference is None or processed is None:
        raise ValueError("a removal profile needs both sides")
    before = _band_energies(reference, sr, bands)
    after = _band_energies(processed, sr, bands)
    db = [float(round(a - b, 2)) for a, b in zip(after, before)]
    labels = [_band_label(low, high, sr) for low, high in bands]
    worst = int(np.argmin(db)) if db else 0
    return {
        "labels": labels,
        "db": db,
        "worst_db": db[worst] if db else 0.0,
        "worst_label": labels[worst] if labels else "",
    }


def loudness_align(
    processed,
    reference,
    sr=44100,
    max_gain_db=LOUDNESS_MAX_GAIN_DB,
    peak_dbfs=LOUDNESS_PEAK_DBFS,
):
    """Match the result's level to the file it came from.

    A separation that lands quieter than its source reads as thinner even when
    its spectrum is identical, and a meter that averages absolute dB differences
    scores it lower besides. So the result is brought to the source's level,
    within a few decibels, and no louder than a peak ceiling allows.

    The level is a gated percentile of short frame RMS, not BS.1770 loudness.
    The standard only publishes K-weighting coefficients for 48 kHz and
    re-deriving them at 44.1 kHz is a project of its own, while the question
    here is only whether the result came back quieter than what it was made
    from. A robust percentile answers that question and nothing pretends it is
    a broadcast meter.

    Returns (wave, applied_gain_db).
    """
    out = as_channels_first(processed)
    ref = _mono(as_channels_first(reference))
    level_ref = _gated_level(ref, sr)
    level_out = _gated_level(_mono(out), sr)
    gain_db = float(np.clip(level_ref - level_out, -max_gain_db, max_gain_db))
    if not np.isfinite(gain_db) or abs(gain_db) < 1e-3:
        return out, 0.0

    gain = 10.0 ** (gain_db / 20.0)
    ceiling = 10.0 ** (float(peak_dbfs) / 20.0)
    peak = float(np.max(np.abs(out))) * gain
    if peak > ceiling and peak > 0.0:
        gain *= ceiling / peak
    return out * gain, round(float(20.0 * np.log10(gain)), 2)


def peak_guard(wave, ceiling_dbfs=LOUDNESS_PEAK_DBFS) -> tuple[np.ndarray, float]:
    """Bring a finished waveform under a peak ceiling, and say by how much.

    The stages that finish a run all add energy: the fold puts a share of the mix
    back, the tilt lifts the low end and the air, and the body restore lifts the
    kick. On material that was already mastered near full scale that can push the
    result past it, and an integer format clips there rather than complaining.
    The loudness match applies the same ceiling for the same reason; this is the
    one that runs whether or not a reference was available to match against.

    Returns (wave, applied_gain_db).
    """
    out = as_channels_first(wave)
    ceiling = 10.0 ** (float(ceiling_dbfs) / 20.0)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak <= ceiling or peak <= 0.0:
        return out, 0.0
    gain = ceiling / peak
    return out * gain, round(float(20.0 * np.log10(gain)), 2)


def _frame_levels_db(x, sr, frame_ms=LOUDNESS_FRAME_MS):
    win = max(16, int(sr * frame_ms / 1000.0))
    step = max(1, win // 4)
    if x.size < win:
        return np.asarray([20.0 * np.log10(_rms(x))])
    levels = [
        20.0 * np.log10(_rms(x[start : start + win]))
        for start in range(0, max(1, x.size - win + 1), step)
    ]
    return np.asarray(levels)


def _gated_level(x, sr, percentile=LOUDNESS_PERCENTILE, floor_db=LOUDNESS_FLOOR_DB):
    """The level of what is actually playing, ignoring the gaps.

    An unweighted whole-file RMS is dragged down by silence and by a quiet
    intro, so the frame levels are filtered to the ones above a floor and a
    percentile of those is taken. The percentile rather than the mean because a
    mix has loud and quiet sections and the loud ones are what it sounds like.
    """
    levels = _frame_levels_db(x, sr)
    if levels.size == 0:
        return -120.0
    loud = levels[levels > floor_db]
    if loud.size == 0:
        return float(levels.max())
    return float(np.percentile(loud, percentile))


# ---------------------------------------------------------------------------
# The rest of the fullness chain
# ---------------------------------------------------------------------------


def _fold_gate(inst_mid, delta_mid, sr, corner_hz, n_fft=N_FFT, hop=HOP, z_delta=None):
    """Per bin: 1 where the reference's delta is shaved body, 0 where it is voice.

    The judgement is a ratio, and it is made against whatever content is in the
    component it is applied to: a bin whose delta is a small fraction of what
    survived is body the model shaved, and a bin whose delta dwarfs what
    survived is something the model took out whole, which above the corner is a
    voice. Below the corner everything passes, because that is bass body and
    vocal models leak there rather than subtract.

    `z_delta` lets a caller that has to transform the same signal anyway hand its
    spectrum in. Every caller does: the gate multiplies the delta's own spectrum,
    so transforming it here as well put two full-length FFTs per gated component
    through the window for nothing.
    """
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    low_pass = (1.0 / (1.0 + np.power(freqs / max(corner_hz, _EPS), 4.0)))[:, None]
    z_inst = _stft(inst_mid, sr, n_fft, hop)
    if z_delta is None:
        z_delta = _stft(delta_mid, sr, n_fft, hop)
    ratio = np.abs(z_delta) / (GLUE_MID_SAFE_RATIO * np.abs(z_inst) + _EPS)
    body_gate = 1.0 / (1.0 + np.power(ratio, 4.0))
    return low_pass + (1.0 - low_pass) * body_gate


def _gated_delta(instrumental, reference, sr, amount):
    """The fold with the ratio test applied in each stereo component.

    Centre-safe folds the sides wholesale above the corner, so a wide-doubled or
    hard-panned voice arrives back with them: the one case its own docstring
    admits it cannot handle. Running the same judgement in the Side channel
    catches that, because there the voice's delta *is* the side content and
    dwarfs what the model left, so it is read as a removal rather than as body.

    The side keeps a floor of the fold regardless. Where a model took the wide
    backing with the wide voice there is nothing in the Side to tell them apart,
    and this app's stated error is to leave a little vocal rather than thin the
    instrumental out, so ambiguity folds rather than refuses.
    """
    delta = reference - instrumental
    channels = delta.shape[0]
    length = delta.shape[1]
    if channels != 2:
        inst_mono = instrumental.mean(axis=0)
        delta_mono = delta.mean(axis=0)
        z_delta = _stft(delta_mono, sr, N_FFT, HOP)
        gate = _fold_gate(inst_mono, delta_mono, sr, GLUE_CENTER_HZ, z_delta=z_delta)
        safe = _istft(z_delta * gate, sr, N_FFT, HOP, length)
        return instrumental + amount * safe[None, :]

    inst_mid, inst_side = _mid_side(instrumental)
    mid, side = _mid_side(delta)
    z_mid = _stft(mid, sr, N_FFT, HOP)
    z_side = _stft(side, sr, N_FFT, HOP)
    mid_gate = _fold_gate(inst_mid, mid, sr, GLUE_CENTER_HZ, z_delta=z_mid)
    side_gate = _fold_gate(inst_side, side, sr, GLUE_CENTER_HZ, z_delta=z_side)
    side_gate = 1.0 - GLUE_GATE_SIDE_MIX * (1.0 - side_gate)
    safe_mid = _istft(z_mid * mid_gate, sr, N_FFT, HOP, length)
    safe_side = _istft(z_side * side_gate, sr, N_FFT, HOP, length)
    out = np.empty_like(delta)
    out[0] = instrumental[0] + amount * (safe_mid + safe_side)
    out[1] = instrumental[1] + amount * (safe_mid - safe_side)
    return out


def _open_frame_level(mag, open_frames, frames):
    """The level a bin holds in nearby frames the mask left open.

    Frames the mask closed are skipped rather than counted at their own level:
    a bin the mask is removing energy from is by definition not evidence of what
    the accompaniment was doing there, and counting it would put the voice back.
    """
    n_bins, n_frames = mag.shape
    if n_frames < 3 or frames < 1:
        return mag.copy()
    padded = np.pad(mag, ((0, 0), (frames, frames)), mode="edge")
    padded_open = np.pad(
        open_frames, ((0, 0), (frames, frames)), mode="constant", constant_values=False
    )
    total = np.zeros_like(mag)
    count = np.zeros_like(mag)
    for offset in range(1, frames + 1):
        for start in (frames - offset, frames + offset):
            moved = padded[:, start : start + n_frames]
            moved_open = padded_open[:, start : start + n_frames]
            total += np.where(moved_open, moved, 0.0)
            count += moved_open.astype(np.float64)
    return np.where(count > 0.0, total / np.maximum(count, 1.0), mag)


def _lowrank_deficit(mag, removed, sr, n_fft, rank=HOLE_LOWRANK_RANK, iters=HOLE_LOWRANK_ITERS):
    """How far the removed cells sit under a low-rank reading of the band.

    A magnitude spectrogram over a couple of octaves is close to low rank, so a
    truncated SVD of the cells the mask left alone estimates the ones it took.
    This is the cheapest honest member of the inpainting family: the published
    instance-optimised methods (Janssen-TF, DPAI) are either Matlab with LTFAT
    or minutes of GPU time per gap, and neither belongs in a desktop pass.

    Returns a non-negative deficit with the same shape as `mag`, zero outside
    the band and wherever the mask removed nothing.
    """
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    band = (freqs >= HOLE_LOWRANK_LO_HZ) & (freqs <= HOLE_LOWRANK_HI_HZ)
    out = np.zeros_like(mag)
    if int(band.sum()) < rank * 2 or mag.shape[1] < 2:
        return out

    block = mag[band, :]
    open_frames = removed[band, :] <= 1e-3
    if not open_frames.any():
        return out
    seed = _open_frame_level(block, open_frames, HOLE_TEMPORAL_FRAMES)
    filled = np.where(open_frames, block, np.maximum(seed, 0.0))
    for _ in range(max(1, iters)):
        u, s, vt = np.linalg.svd(filled, full_matrices=False)
        recon = (u[:, :rank] * s[:rank]) @ vt[:rank]
        filled = np.where(open_frames, block, np.maximum(recon, 0.0))
    out[band, :] = np.maximum(filled - block, 0.0)
    return out


def _hole_fill(z_inst, gain, sr, n_fft, hop, length, lowrank=False):
    """Put part of a mask's removal back, from what the mask left standing.

    Three estimators of what a carved bin was doing, each one drawn from data
    the mask did not touch:

        envelope   the accompaniment's own magnitude, smoothed across frequency
        temporal   the same bin in nearby frames the mask left open
        low rank   a truncated SVD of the band's surviving cells

    Each contributes a deficit, the deficits are weighted, and the whole thing is
    scaled by (1 - gain) so nothing is synthesised where the mask removed
    nothing. The phase is the instrumental's own, exactly as the combine and the
    subtraction both do it, so this adds magnitude without inventing a new
    waveform to disagree with the one underneath.
    """
    removed = 1.0 - gain
    if float(np.max(removed)) <= 1e-4:
        return np.zeros_like(z_inst)
    mag = np.abs(z_inst)
    open_frames = removed <= 1e-3

    envelope = ndimage.gaussian_filter1d(mag, sigma=HOLE_ENV_SIGMA, axis=0, mode="nearest")
    temporal = _open_frame_level(mag, open_frames, HOLE_TEMPORAL_FRAMES)

    deficit = HOLE_FILL_MAX * np.maximum(envelope - mag, 0.0) + HOLE_TEMPORAL_MAX * np.maximum(
        temporal - mag, 0.0
    )
    if lowrank:
        deficit = deficit + HOLE_LOWRANK_MAX * _lowrank_deficit(mag, removed, sr, n_fft)
    return removed * deficit * np.exp(1j * np.angle(z_inst))


def _band_envelope(x, sr, low_hz, high_hz, n_fft=N_FFT, hop=HOP):
    """A signal's content in one band, plus that band's RMS envelope.

    One transform rather than two: the band is a difference of the same smooth
    shoulders the shelves use, so it comes out of a single gain curve, and the
    envelope is a running RMS on the band signal. Doing it as two lowpass calls
    cost another full transform per member per channel, which on a four-minute
    file is seconds for a stage that only lifts a kick.
    """
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    band_gain = 1.0 / (1.0 + np.power(freqs / max(high_hz, _EPS), 4.0)) - 1.0 / (
        1.0 + np.power(freqs / max(low_hz, _EPS), 4.0)
    )
    band = _istft(_stft(x, sr, n_fft, hop) * band_gain[:, None], sr, n_fft, hop, len(x))
    win = max(3, int(round(sr * (BODY_ENVELOPE_MS / 1000.0))))
    env = np.sqrt(
        np.maximum(ndimage.uniform_filter1d(band * band, size=win, mode="nearest"), 0.0) + _EPS
    )
    return band, env


def _restore_body(combined, aligned_members, sr):
    """Lift the low band's slow envelope back toward the loudest member's.

    A 4096-sample combine rounds a kick's leading edge and a mask takes the rest
    of it, and the kick is most of what "thin" means on anything with a woofer.
    The correction is envelope-only, capped, and smoothed in time before it is
    applied, so it can add punch but never chatter or invent a hit.

    The target is taken from the members' mono fold, because the kick is the one
    part of a mix that is nearly always in the middle, and reading it once
    instead of once per channel keeps this cheap.
    """
    n = combined.shape[1]
    win = max(3, int(round(sr * (BODY_ENVELOPE_MS / 1000.0))))
    if n < win or not aligned_members:
        return combined

    reference = np.max(
        np.stack(
            [
                _band_envelope(_mono(w), sr, BODY_LO_HZ, BODY_HI_HZ)[1]
                for w in aligned_members
            ]
        ),
        axis=0,
    )

    out = combined.copy()
    for ch in range(combined.shape[0]):
        band, env = _band_envelope(combined[ch], sr, BODY_LO_HZ, BODY_HI_HZ)
        if float(np.max(np.abs(band))) <= 1e-6:
            continue
        gain = np.clip(reference / (env + _EPS), 1.0, BODY_MAX_GAIN)
        # a running mean of the gain keeps the correction from stepping between
        # frames, which would be audible as chatter on a sustained low note
        gain = ndimage.uniform_filter1d(gain, size=win, mode="nearest")
        out[ch] = combined[ch] + (gain - 1.0) * band
    return out


COMBINE_BAND_EDGES = (
    (0.0, COMBINE_LOW_HZ),
    (COMBINE_LOW_HZ, COMBINE_AIR_HZ),
    (COMBINE_AIR_HZ, None),
)


def combine_band_weights(index, freqs):
    """One resolution's share of the spectrum, and the three shares sum to one.

    Written as a partition rather than three independent shelves so the bands
    reconstruct exactly: the outer two bands are single shoulders and the middle
    band is whatever the two shoulders leave. Which edge of a band its shoulder
    sits on is the whole trick, and getting it backwards is what makes a
    multi-resolution combine come back with its low end counted three times.
    """
    low, high = COMBINE_BAND_EDGES[index]
    f = np.maximum(freqs, _EPS)
    if index == 0:
        # the low band is everything under its upper edge
        return 1.0 / (1.0 + np.power(f / max(high, _EPS), 4.0))
    if index == len(COMBINE_BAND_EDGES) - 1:
        # the air band is everything over its lower edge
        return 1.0 / (1.0 + np.power(max(low, _EPS) / f, 4.0))
    # the middle band is the gap between two lowpasses at its own two edges
    upper = 1.0 / (1.0 + np.power(f / max(high, _EPS), 4.0))
    lower = 1.0 / (1.0 + np.power(f / max(low, _EPS), 4.0))
    return np.clip(upper - lower, 0.0, 1.0)


# Songs repeat, so a bar a vocal carved can often be read back from another take of
# the same bar. Frames are compared on a stack of log-mel slices spanning about a
# second and a half, which is what tells a real repeat from a bar that only sounds
# alike for one instant.
REPEAT_MELS = 40
REPEAT_STRIDE = 1
REPEAT_MAX_QUERIES = 16000
REPEAT_CONTEXT = (-32, -16, 0, 16, 32)
REPEAT_MIN_GAP_S = 1.5
REPEAT_DONOR_GAP_S = 0.4
REPEAT_DONORS = 7
REPEAT_MIN_DONORS = 2
REPEAT_TAKE_MARGIN = 0.08
REPEAT_SHORTLIST = 96
REPEAT_SIM_LOW = 0.75
REPEAT_SIM_HIGH = 0.93
REPEAT_AMOUNT = 0.75
REPEAT_LOW_HZ = 60.0
REPEAT_HIGH_HZ = 16000.0
STEM_RESTORE_AMOUNT = 0.8


def _repeat_mel(mono, sr, n_fft, hop):
    mag = np.abs(_stft(mono, sr, n_fft, hop)).astype(np.float32)
    mel = mel_filter_bank(sr, n_fft, REPEAT_MELS).astype(np.float32) @ mag
    mel = np.log1p(1000.0 * mel / max(float(mel.max()), _EPS))
    return mel - mel.mean(axis=1, keepdims=True)


def _repeat_view(mel, frames):
    """Unit vectors describing about 1.5 s around each query frame."""
    last = mel.shape[1] - 1
    stacked = np.concatenate([mel[:, np.clip(frames + c, 0, last)] for c in REPEAT_CONTEXT], axis=0).T
    stacked /= np.linalg.norm(stacked, axis=1, keepdims=True) + 1e-6
    return stacked


def repetition_matches(mono, mix_mono, sr=44100, n_fft=N_FFT, hop=HOP):
    """For each query frame, the frames that hold another take of the same moment.

    Returns (donors, confidence, stride, frames): donors is queries x REPEAT_DONORS
    in STFT frames, and confidence is 0 where the music does not really repeat.
    """
    mel = _repeat_mel(mono, sr, n_fft, hop)
    total = mel.shape[1]
    stride = max(REPEAT_STRIDE, int(np.ceil(total / REPEAT_MAX_QUERIES)))
    frames = np.arange(0, total, stride)
    # Each view covers the other's blind spot: a carved hole makes the instrumental
    # look unlike its own repeats, and a vocal line makes the mix look unlike them.
    # Either one recognising the bar is enough, because the frames with holes are the
    # ones this stage exists for.
    held = _repeat_view(mel, frames)
    whole = _repeat_view(_repeat_mel(mix_mono, sr, n_fft, hop), frames)
    count = len(frames)
    donors = np.zeros((count, REPEAT_DONORS), dtype=np.int64)
    confidence = np.zeros(count, dtype=np.float32)
    min_gap = int(REPEAT_MIN_GAP_S * sr / (hop * stride))
    donor_gap = int(REPEAT_DONOR_GAP_S * sr / (hop * stride))
    if count <= 2 * min_gap + REPEAT_SHORTLIST:
        return donors, confidence, stride, total

    for start in range(0, count, 256):
        stop = min(count, start + 256)
        block = np.maximum(held[start:stop] @ held.T, whole[start:stop] @ whole.T)
        for row in range(stop - start):
            query = start + row
            sim = block[row]
            sim[max(0, query - min_gap) : query + min_gap + 1] = -1.0
            shortlist = np.argpartition(sim, -REPEAT_SHORTLIST)[-REPEAT_SHORTLIST:]
            shortlist = shortlist[np.argsort(sim[shortlist])[::-1]]
            # Neighbouring frames of one repeat all score alike, so insist on
            # separate takes or the median is one take voting several times.
            picked = []
            for candidate in shortlist:
                # Past the real takes the list is only near misses from the same take.
                if sim[candidate] <= 0 or sim[candidate] < sim[shortlist[0]] - REPEAT_TAKE_MARGIN:
                    break
                if all(abs(int(candidate) - other) >= donor_gap for other in picked):
                    picked.append(int(candidate))
                    if len(picked) == REPEAT_DONORS:
                        break
            if len(picked) >= REPEAT_MIN_DONORS:
                # A chorus may only return twice, so short lists repeat their takes
                # to fill the row; the median still reads every take that exists.
                donors[query] = frames[(picked * REPEAT_DONORS)[:REPEAT_DONORS]]
                score = float(np.mean(sim[picked]))
                span = max(REPEAT_SIM_HIGH - REPEAT_SIM_LOW, _EPS)
                level = np.clip((score - REPEAT_SIM_LOW) / span, 0.0, 1.0)
                confidence[query] = level * level * (3.0 - 2.0 * level)
    return donors, confidence, stride, total


def repetition_fill(instrumental, mix, sr=44100, n_fft=N_FFT, hop=HOP, amount=REPEAT_AMOUNT):
    """Rebuild carved bins from other takes of the same bar.

    The donor is the median magnitude across the takes, so a hole that only exists
    under this one vocal line is outvoted by the takes without it. Each bin can only
    rise toward that median and never above the mix, so this restores what the
    separation removed rather than adding anything the song does not hold, and it
    fades out wherever the music does not truly repeat. The phase comes from the mix,
    which is the only place the true phase of a carved bin survives.

    Returns (filled, info), with info holding repeating (the share of the track that
    found real repeats) and added_db (the fill's level against the instrumental).
    """
    inst = as_channels_first(instrumental)
    reference = as_channels_first(mix)
    n = min(inst.shape[1], reference.shape[1])
    inst = inst[:, :n]
    reference = _match_channels(reference[:, :n], inst.shape[0])

    donors, confidence, stride, total = repetition_matches(_mono(inst), _mono(reference), sr, n_fft, hop)
    if float(confidence.max(initial=0.0)) <= 0.0:
        return inst.copy(), {"repeating": 0.0, "added_db": -100.0}

    frames = np.arange(total)
    query = np.minimum(frames // stride, len(confidence) - 1)
    frame_confidence = confidence[query]
    offset = frames - query * stride
    active = np.flatnonzero(frame_confidence > 0)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    band = ((freqs >= REPEAT_LOW_HZ) & (freqs <= REPEAT_HIGH_HZ)).astype(np.float32)

    filled = np.zeros_like(inst)
    for ch in range(inst.shape[0]):
        z = _stft(inst[ch], sr, n_fft, hop)
        z_mix = _stft(reference[ch], sr, n_fft, hop)
        mag = np.abs(z).astype(np.float32)
        take = np.zeros_like(mag)
        for start in range(0, len(active), 512):
            chunk = active[start : start + 512]
            index = np.clip(donors[query[chunk]] + offset[chunk][:, None], 0, total - 1)
            take[:, chunk] = np.median(mag[:, index], axis=2)
        room = np.maximum(np.minimum(take, np.abs(z_mix).astype(np.float32)) - mag, 0.0)
        delta = amount * room * frame_confidence[None, :] * band[:, None]
        delta = ndimage.gaussian_filter1d(delta, sigma=1.0, axis=1, mode="nearest")
        filled[ch] = _istft(z + delta * np.exp(1j * np.angle(z_mix)), sr, n_fft, hop, n)

    added = _rms(filled - inst) / max(_rms(inst), _EPS)
    return filled, {
        "repeating": float(np.mean(frame_confidence > 0.5)),
        "added_db": round(20.0 * float(np.log10(max(added, 1e-5))), 1),
    }


def stem_restore(instrumental, stems, vocals, mix, sr=44100, n_fft=N_FFT, hop=HOP,
                 amount=STEM_RESTORE_AMOUNT):
    """Give back drums and bass the blend lost, using a stem model as the map.

    `stems` is the stem model's drums and bass, summed. A bin only rises where that
    model holds more than the blend does, only as far as the mix allows, and only in
    proportion to how much of the bin the stem model gives to them rather than to the
    voice, so a stem model's weaker separation cannot leak into the result.

    Returns (restored, added_db).
    """
    inst = as_channels_first(instrumental)
    n = min(inst.shape[1], as_channels_first(stems).shape[1], as_channels_first(vocals).shape[1],
            as_channels_first(mix).shape[1])
    inst = inst[:, :n]
    held = _match_channels(as_channels_first(stems)[:, :n], inst.shape[0])
    voice = _match_channels(as_channels_first(vocals)[:, :n], inst.shape[0])
    reference = _match_channels(as_channels_first(mix)[:, :n], inst.shape[0])

    restored = np.zeros_like(inst)
    for ch in range(inst.shape[0]):
        z = _stft(inst[ch], sr, n_fft, hop)
        z_held = _stft(held[ch], sr, n_fft, hop)
        held_mag = np.abs(z_held)
        voice_mag = np.abs(_stft(voice[ch], sr, n_fft, hop))
        cap = np.minimum(held_mag, np.abs(_stft(reference[ch], sr, n_fft, hop)))
        share = held_mag ** 2 / (held_mag ** 2 + voice_mag ** 2 + _EPS)
        delta = amount * share * np.maximum(cap - np.abs(z), 0.0)
        restored[ch] = _istft(z + delta * np.exp(1j * np.angle(z_held)), sr, n_fft, hop, n)
    added = _rms(restored - inst) / max(_rms(inst), _EPS)
    return restored, round(20.0 * float(np.log10(max(added, 1e-5))), 1)
