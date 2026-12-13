"""Short-time measurements of an audio signal, for placing cuts.

Everything here is about the sound itself: no words, no project data.

Conventions
-----------
* Levels are dBFS of the *mean square*: 0 dB is a full-scale square wave, a
  full-scale sine is -3.01 dB. Digital silence is clamped to ``MIN_DB``.
* The analysis runs on a frame grid of step ``hop_s`` (default 5 ms). Frame
  ``i`` is centred on ``t = i * hop_s`` and "owns" the span
  ``[t - hop_s/2, t + hop_s/2)``. A run of frames ``[i0, i1)`` therefore covers
  ``[(i0 - 0.5) * hop_s, (i1 - 0.5) * hop_s]`` (clamped to the signal).
* ``x`` is float audio in [-1, 1], shape ``(n,)`` or ``(n, channels)``;
  multi-channel input is analysed as the channel mean.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# --------------------------------------------------------------------------
# Analysis grid and bands
# --------------------------------------------------------------------------
DEFAULT_HOP_S = 0.005
LEVEL_WIN_S = 0.020   # Hann window for level_db and hf_db (≈13 ms effective)
LEVEL_LOW_CUT_HZ = 200.0  # level_db is the *speech band* above this. Below it
#                       live rumble (handling, desk thumps, wind, HVAC) and mains
#                       hum, which fluctuate by 10+ dB in pauses and would drive
#                       activity; voiced speech keeps its F1 harmonics above it.
#                       Filtering is done per STFT frame on purpose: any linear
#                       high-pass in the time domain smears loud speech into the
#                       neighbouring silence, which at 50-60 dB SNR lands above
#                       the floor and pulls onsets early.
HF_CUTOFF_HZ = 2500.0  # hf_db measures the band above this (fricatives, breaths)
MIN_DB = -120.0       # clamp for digital silence (no -inf / NaN anywhere)
_EPS = 10.0 ** (MIN_DB / 10.0)
_CHUNK_FRAMES = 4096  # frames per FFT batch (bounds memory, ~10 MB)

# --------------------------------------------------------------------------
# Voicing (periodicity)
# --------------------------------------------------------------------------
VOICING_WIN_S = 0.040    # needs ≥ 2 pitch periods of a low male voice
VOICING_HOP_FRAMES = 2   # computed every 2 frames (10 ms), then interpolated
VOICING_LO_HZ = 200.0    # band used for periodicity; drops mains hum and
VOICING_HI_HZ = 4000.0   # the noisy top end (harmonics carry the period)
F0_MIN_HZ = 70.0         # pitch search range
F0_MAX_HZ = 400.0

# --------------------------------------------------------------------------
# Noise floor tracking ("minimum statistics" on blocks)
# --------------------------------------------------------------------------
FLOOR_BLOCK_S = 0.25      # level percentiles are taken per block of this length
FLOOR_BLOCK_PCT = 10.0    # ... at this percentile (the block's quiet moments)
FLOOR_REF_SPAN_S = 10.0   # a block is "abnormally quiet" (dropout, near-silent
FLOOR_REF_PCT = 10.0      # clip head, gated mic) when its value lies more than
FLOOR_OUTLIER_DB = 12.0   # FLOOR_OUTLIER_DB below the FLOOR_REF_PCT percentile of
#                           the block values within ± FLOOR_REF_SPAN_S; such blocks
#                           do not teach the floor (it is interpolated across them)
FLOOR_VOICED_QUIET = 0.6  # a block whose quietest FLOOR_QUIET_FRAC of frames have
FLOOR_QUIET_FRAC = 0.2    # this mean voicing is measuring speech minima (vowel
#                           decays, voiced consonants), not noise: it does not teach
#                           the floor, which is interpolated across it ...
FLOOR_MIN_UNVOICED = 0.15  # ... unless fewer than this fraction of the blocks
#                           within ± FLOOR_REF_SPAN_S are left (periodic background)
FLOOR_MAX_RISE_DB = 6.0   # the floor never rises more than this above that same
#                           reference: in long fluent speech no block reaches the
#                           floor, and without the cap it would climb to the
#                           speech minima (clipping real tails inside speech).
#                           The ± 10 s span keeps a pause inside the reference
#                           through 15-20 s of fluent speech (± 5 s let the floor
#                           climb 20 dB on real read speech); the price is that
#                           room tone rising faster than ~6 dB in 10 s would be
#                           followed late, hence the exception below
FLOOR_STEADY_DB = 6.0     # ... the cap does not apply within ± FLOOR_SPAN_S of a
#                           block that is plainly room tone: unvoiced, not an
#                           outlier, and steady (its 10th-90th percentile spread
#                           ≤ this; noise measures ~2 dB, speech 15+). There the
#                           floor is measured, not guessed (drift, camera AGC)
FLOOR_SPAN_S = 1.5        # floor = min of the block values within ± this: speech
#                           cannot lift it while it pauses briefly every ~3 s; a
#                           drift of r dB/s is followed with a lag of ≈ r × span
FLOOR_SMOOTH_S = 0.25     # ... then a moving average of ± this (no staircase,
#                           short enough not to smear steps)
FLOOR_NOISE_BAND_DB = 6.0  # frames within ± this of the current estimate are the
FLOOR_BIAS_ITER = 3        # "noise" frames whose median level the floor is moved
#                           to (iterated: the raw floor starts below the noise)
DIGITAL_SILENCE_DB = -100.0  # frames below are ignored when learning the floor
FLOOR_MIN_DB = -96.0      # floor never goes below this (≈16-bit dither level)

# --------------------------------------------------------------------------
# Activity (hysteresis relative to the local floor)
# --------------------------------------------------------------------------
START_DB = 9.0     # a run must somewhere reach floor + START_DB ...
STOP_DB = 3.0      # ... and extends while the level stays ≥ floor + STOP_DB
HF_START_DB = 9.0  # the same on the >2.5 kHz band against its own floor, so
HF_STOP_DB = 3.0   # weak unvoiced sounds (s, ş, f, h, breaths) are caught even
#                    where the speech band hardly moves. A lower HF stop (2 dB)
#                    catches weak fricative onsets in loud room tone a few ms
#                    sooner but lets HF noise flicker keep real pauses active
TRAIL_FRAMES = 2   # the stop test also passes on the power mean of the last
#                    TRAIL_FRAMES frames (tails only; onsets use raw frames)
BRIDGE_MAX_S = 0.010  # after a run has triggered, dips below the stop level of
#                       up to this are bridged (noise in decaying tails); longer
#                       ones (stop closures ≥ ~15 ms) stay visible. Never applied
#                       before a run's first frame, so noise cannot pull onsets early

# --------------------------------------------------------------------------
# Speech level
# --------------------------------------------------------------------------
SPEECH_VOICING_MIN = 0.6     # frames counted as voiced speech ...
SPEECH_ABOVE_FLOOR_DB = 12.0  # ... and at least this far above the floor
SPEECH_PCT = 75.0            # speech_db = this percentile of their level
SPEECH_MIN_FRAMES = 20       # fewer voiced frames → fall back (see analyze)
SPEECH_DEFAULT_ABOVE_FLOOR_DB = 30.0  # fallback when there is no speech at all

# --------------------------------------------------------------------------
# Valleys and quiet points
# --------------------------------------------------------------------------
VALLEY_SMOOTH_FRAMES = 3   # power moving average before searching a valley
VALLEY_TIE_DB = 0.5        # flat minima: return the middle of the flat bottom
QUIET_WIN_S = 0.002        # short-term energy window for quiet_point
QUIET_ZC_SNAP_S = 0.001    # zero-crossing search distance around the minimum


@dataclass(frozen=True, eq=False)
class Features:
    """Frame-wise measurements of one signal (see module docstring)."""

    sr: int               # sample rate of the analysed signal
    hop_s: float          # frame step, seconds (exact: hop samples / sr)
    level_db: np.ndarray  # float32[n] speech-band level (≥ LEVEL_LOW_CUT_HZ), dBFS
    hf_db: np.ndarray     # float32[n] level of the band above HF_CUTOFF_HZ, dBFS
    voicing: np.ndarray   # float32[n] 0..1 periodicity; meaningless when inactive
    floor_db: np.ndarray  # float32[n] local noise floor of level_db, dBFS
    speech_db: float      # typical level of voiced speech (vowel nuclei), dBFS
    active: np.ndarray    # bool[n] sound clearly above the floor
    hf_floor_db: np.ndarray  # float32[n] local noise floor of hf_db, dBFS
    duration: float       # signal length, seconds

    @property
    def n(self) -> int:
        return int(self.level_db.shape[0])

    def time(self, i: int) -> float:
        """Centre time (s) of frame ``i``."""
        return float(i) * self.hop_s

    def index(self, t: float) -> int:
        """Frame whose span contains time ``t`` (s), clamped to [0, n-1]."""
        if self.n == 0:
            return 0
        return int(min(max(int(np.floor(t / self.hop_s + 0.5)), 0), self.n - 1))

    def edge(self, i: int) -> float:
        """Left edge (s) of frame ``i``'s span, clamped to [0, duration]."""
        return float(min(max((i - 0.5) * self.hop_s, 0.0), self.duration))


@dataclass(frozen=True)
class Run:
    """A maximal run of frames, described so callers can tell what it is."""

    start: float        # s, left edge of the first frame (clipped to the query)
    end: float          # s, right edge of the last frame (clipped to the query)
    i0: int             # first frame
    i1: int             # one past the last frame
    peak_db: float      # max level_db in the run, dBFS
    mean_db: float      # power mean of level_db in the run, dBFS
    voicing: float      # mean voicing 0..1
    hf_ratio_db: float  # HF energy / broadband energy over the run, dB (≤ ~0)

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Valley:
    t: float          # s, centre of the chosen frame
    level_db: float   # smoothed level there, dBFS
    depth_db: float   # below the lower of the two flanking peaks, dB (≥ 0)


# --------------------------------------------------------------------------
# Small array helpers
# --------------------------------------------------------------------------
def _mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 2:
        x = x.mean(axis=1)
    elif x.ndim != 1:
        raise ValueError("audio must have shape (n,) or (n, channels)")
    return x.astype(np.float64, copy=False)


def _to_db(power: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(power, _EPS))


def _next_pow2(n: int) -> int:
    return 1 << max(0, int(np.ceil(np.log2(max(n, 1)))))


def mask_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and end (exclusive) indices of the True runs of a bool array."""
    m = np.asarray(mask, dtype=np.int8)
    d = np.diff(np.concatenate(([0], m, [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _fill_gaps(mask: np.ndarray, max_len: int) -> np.ndarray:
    """Set interior False runs of length ≤ max_len to True."""
    if max_len <= 0 or not mask.any():
        return mask
    s, e = mask_runs(~mask)
    interior = (s > 0) & (e < mask.size) & (e - s <= max_len)
    out = mask.copy()
    d = np.zeros(mask.size + 1, dtype=np.int32)
    np.add.at(d, s[interior], 1)
    np.add.at(d, e[interior], -1)
    out |= np.cumsum(d)[:-1] > 0
    return out


def _hysteresis(on: np.ndarray, trigger: np.ndarray) -> np.ndarray:
    """Runs of ``on`` that contain at least one ``trigger`` frame."""
    s, e = mask_runs(on)
    if s.size == 0:
        return np.zeros_like(on)
    cs = np.concatenate(([0], np.cumsum(trigger & on)))
    keep = cs[e] - cs[s] > 0
    d = np.zeros(on.size + 1, dtype=np.int32)
    np.add.at(d, s[keep], 1)
    np.add.at(d, e[keep], -1)
    return np.cumsum(d)[:-1] > 0


def _trailing_bridge(core: np.ndarray, on: np.ndarray, max_gap: int) -> np.ndarray:
    """Extend triggered runs (``core``) forward across gaps ≤ max_gap into
    further ``on`` frames, repeatedly; never extend a run backwards."""
    if max_gap <= 0 or not core.any():
        return core
    merged = _hysteresis(_fill_gaps(on, max_gap), core)
    s, e = mask_runs(merged)
    first_core = np.flatnonzero(core)
    s = first_core[np.searchsorted(first_core, s)]
    d = np.zeros(core.size + 1, dtype=np.int32)
    np.add.at(d, s, 1)
    np.add.at(d, e, -1)
    return np.cumsum(d)[:-1] > 0


def _trail_db(db: np.ndarray, k: int) -> np.ndarray:
    """Power mean of frames i-k+1 .. i, in dB (frames before 0 count as frame 0)."""
    if k <= 1 or db.size == 0:
        return db
    p = np.power(10.0, np.concatenate((np.full(k - 1, db[0]), db)) / 10.0)
    c = np.concatenate(([0.0], np.cumsum(p)))
    return _to_db((c[k:] - c[:-k]) / k)


def _moving_mean(v: np.ndarray, half: int) -> np.ndarray:
    if half <= 0 or v.size == 0:
        return v.copy()
    p = np.pad(v, half, mode="edge")
    c = np.concatenate(([0.0], np.cumsum(p)))
    return (c[2 * half + 1:] - c[: -(2 * half + 1)]) / (2 * half + 1)


# --------------------------------------------------------------------------
# Spectral passes
# --------------------------------------------------------------------------
def _frames(x: np.ndarray, win: int, hop: int, n_frames: int) -> np.ndarray:
    """(n_frames, win) view; frame i is centred on sample i*hop."""
    half = win // 2
    need = (n_frames - 1) * hop + win
    right = max(0, need - half - x.size)
    mode = "reflect" if x.size > max(half, right) else "constant"
    xp = np.pad(x, (half, right), mode=mode)
    return sliding_window_view(xp, win)[::hop][:n_frames]


def _band_levels(x: np.ndarray, sr: int, hop: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean-square power of the speech band (≥ LEVEL_LOW_CUT_HZ) and of the HF
    band (≥ HF_CUTOFF_HZ) of each Hann-windowed frame (window-weighted mean
    square, via Parseval)."""
    win = max(8, int(round(LEVEL_WIN_S * sr)))
    nfft = _next_pow2(win)
    w = np.hanning(win + 2)[1:-1]  # strictly positive taps
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    parse = np.full(freqs.size, 2.0)  # Parseval weights for a one-sided spectrum
    parse[0] = 1.0
    if nfft % 2 == 0:
        parse[-1] = 1.0
    norm = nfft * float(np.sum(w * w))
    wb = np.where(freqs >= LEVEL_LOW_CUT_HZ, parse, 0.0) / norm
    wh = np.where(freqs >= HF_CUTOFF_HZ, parse, 0.0) / norm
    k0 = int(np.argmax(wb > 0)) if wb.any() else freqs.size
    fr = _frames(x, win, hop, n)
    bb = np.zeros(n)
    hf = np.zeros(n)
    for a in range(0, n, _CHUNK_FRAMES):
        b = min(n, a + _CHUNK_FRAMES)
        spec = np.fft.rfft(fr[a:b] * w, nfft, axis=1)[:, k0:]
        p = spec.real ** 2 + spec.imag ** 2
        bb[a:b] = p @ wb[k0:]
        hf[a:b] = p @ wh[k0:]
    return bb, hf


def _voicing(x: np.ndarray, sr: int, hop: int, n: int) -> np.ndarray:
    """Periodicity 0..1 per frame: the peak of the band-limited normalised
    autocorrelation in the pitch-lag range, corrected for the window's own
    autocorrelation (Boersma 1993). Computed every VOICING_HOP_FRAMES frames."""
    win = max(16, int(round(VOICING_WIN_S * sr)))
    vhop = hop * VOICING_HOP_FRAMES
    lag_lo = max(1, int(np.floor(sr / F0_MAX_HZ)))
    lag_hi = min(int(np.ceil(sr / F0_MIN_HZ)), (win * 2) // 3)
    nfft = _next_pow2(win + lag_hi + 1)
    nv = (n - 1) // VOICING_HOP_FRAMES + 1
    w = np.hanning(win + 2)[1:-1]
    wf = np.fft.rfft(w, nfft)
    rw = np.fft.irfft(np.abs(wf) ** 2, nfft)[: lag_hi + 1]
    rw = rw / rw[0]
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    band = ((freqs >= VOICING_LO_HZ) & (freqs <= VOICING_HI_HZ)).astype(np.float64)
    fr = _frames(x, win, vhop, nv)
    v = np.zeros(nv)
    corr = rw[lag_lo: lag_hi + 1]
    for a in range(0, nv, _CHUNK_FRAMES):
        b = min(nv, a + _CHUNK_FRAMES)
        spec = np.fft.rfft(fr[a:b] * w, nfft, axis=1)
        p = (spec.real ** 2 + spec.imag ** 2) * band
        r = np.fft.irfft(p, nfft, axis=1)[:, : lag_hi + 1]
        r0 = r[:, 0]
        ok = r0 > _EPS * win
        rn = r[:, lag_lo:] / (np.where(ok, r0, 1.0)[:, None] * corr)
        v[a:b] = np.where(ok, rn.max(axis=1), 0.0)
    v = np.clip(v, 0.0, 1.0)
    if nv == 1:
        return np.full(n, v[0])
    return np.interp(np.arange(n), np.arange(nv) * VOICING_HOP_FRAMES, v)


def _blocks(track: np.ndarray, blk: int, fill: float) -> np.ndarray:
    nb = -(-track.size // blk)
    v = np.full(nb * blk, fill)
    v[: track.size] = track
    return v.reshape(nb, blk)


def _speech_blocks(level: np.ndarray, voicing: np.ndarray, hop_s: float) -> np.ndarray:
    """bool per floor block: its quiet moments are voiced (speech minima)."""
    blk = max(1, int(round(FLOOR_BLOCK_S / hop_s)))
    lv = _blocks(level, blk, np.inf)
    vc = _blocks(voicing, blk, 0.0)
    order = np.argsort(lv, axis=1)
    k = max(1, int(round(FLOOR_QUIET_FRAC * blk)))
    quiet_v = np.take_along_axis(vc, order[:, :k], axis=1).mean(axis=1)
    voiced = quiet_v >= FLOOR_VOICED_QUIET
    span = int(round(FLOOR_REF_SPAN_S / FLOOR_BLOCK_S))
    left = _moving_mean((~voiced).astype(float), span)
    return voiced & (left >= FLOOR_MIN_UNVOICED)


def _track_floor(db: np.ndarray, hop_s: float, exclude: np.ndarray | None = None) -> np.ndarray:
    """Local noise floor of a frame-level track (dB).

    1. Per block of FLOOR_BLOCK_S take the FLOOR_BLOCK_PCT percentile: the
       quiet moments of that block (digitally silent frames are ignored).
       Blocks flagged in ``exclude`` (speech minima, see _speech_blocks) are
       skipped; the floor is interpolated across them.
    2. Drop abnormally quiet blocks (see FLOOR_OUTLIER_DB): a short stretch much
       quieter than its surroundings (near-silent clip head, dropout, gated
       microphone) must not define the floor of its surroundings.
    3. Minimum over ±FLOOR_SPAN_S, capped at FLOOR_MAX_RISE_DB above the
       long-window reference unless steady room tone is in reach (see
       FLOOR_STEADY_DB), light smoothing, interpolation to frames.
    4. Percentile/minimum statistics sit below the typical noise level, so the
       median excess of the noise frames over that raw floor is added back: the
       result is the typical (median) level of noise frames."""
    n = db.size
    if n == 0:
        return db.copy()
    blk = max(1, int(round(FLOOR_BLOCK_S / hop_s)))
    nb = -(-n // blk)
    v = np.full(nb * blk, np.nan)
    v[:n] = np.where(db < DIGITAL_SILENCE_DB, np.nan, db)
    v = v.reshape(nb, blk)
    cnt = np.sum(~np.isnan(v), axis=1)
    s = np.sort(v, axis=1)  # NaNs sort last
    k = np.clip(np.floor(FLOOR_BLOCK_PCT / 100.0 * (cnt - 1)).astype(int), 0, blk - 1)
    q = s[np.arange(nb), k]
    k90 = np.clip(np.floor(0.9 * (cnt - 1)).astype(int), 0, blk - 1)
    spread = s[np.arange(nb), k90] - q
    q[cnt < max(1, min(blk, 3))] = np.nan
    idx = np.arange(nb)
    valid = ~np.isnan(q)
    if exclude is not None and (valid & ~exclude).any():
        valid &= ~exclude
    if not valid.any():
        return np.full(n, FLOOR_MIN_DB)
    q = np.interp(idx, idx[valid], q[valid])
    ref_span = int(round(FLOOR_REF_SPAN_S / FLOOR_BLOCK_S))
    ref = None
    if nb > 1 and ref_span > 0:
        qp = np.pad(np.where(valid, q, np.nan), ref_span, constant_values=np.nan)
        ref = np.nanpercentile(sliding_window_view(qp, 2 * ref_span + 1), FLOOR_REF_PCT, axis=1)
        valid &= q >= ref - FLOOR_OUTLIER_DB
        if valid.any():
            q = np.interp(idx, idx[valid], q[valid])
    span = max(0, int(round(FLOOR_SPAN_S / FLOOR_BLOCK_S)))
    steady = (valid & (spread <= FLOOR_STEADY_DB)).astype(float)
    if span:
        qp = np.pad(q, span, mode="edge")
        q = sliding_window_view(qp, 2 * span + 1).min(axis=1)
        steady = sliding_window_view(np.pad(steady, span), 2 * span + 1).max(axis=1)
    if ref is not None:
        q = np.where(steady > 0, q, np.minimum(q, ref + FLOOR_MAX_RISE_DB))
    q = _moving_mean(q, int(round(FLOOR_SMOOTH_S / FLOOR_BLOCK_S)))
    centres = (idx + 0.5) * blk - 0.5
    raw = np.interp(np.arange(n), centres, q)
    live = db >= DIGITAL_SILENCE_DB
    bias = 0.0
    for _ in range(FLOOR_BIAS_ITER):  # re-centre the noise band on the estimate
        d = db - (raw + bias)
        noise = live & (d < FLOOR_NOISE_BAND_DB) & (d > -FLOOR_NOISE_BAND_DB)
        if not noise.any():
            break
        bias = max(0.0, bias + float(np.median(d[noise])))
    return np.maximum(raw + bias, FLOOR_MIN_DB)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def analyze(x: np.ndarray, sr: int, *, hop_s: float = DEFAULT_HOP_S) -> Features:
    """Measure level, HF level, voicing, noise floor and activity of ``x``.

    ``x``: float audio in [-1, 1], shape (n,) or (n, channels); ``sr`` in Hz.
    The frame step is rounded to whole samples (``Features.hop_s`` is exact).
    """
    xm = _mono(x)
    if xm.size:
        xm = xm - xm.mean()
    hop = max(1, int(round(hop_s * sr)))
    hop_exact = hop / sr
    n = (xm.size - 1) // hop + 1 if xm.size else 0
    if n == 0:
        z = np.zeros(0, np.float32)
        return Features(sr, hop_exact, z, z, z, z, MIN_DB, np.zeros(0, bool), z, 0.0)

    bb, hf = _band_levels(xm, sr, hop, n)
    level = _to_db(bb)
    hfdb = _to_db(hf)
    voicing = _voicing(xm, sr, hop, n)
    speechy = _speech_blocks(level, voicing, hop_exact)
    floor = _track_floor(level, hop_exact, speechy)
    hf_floor = _track_floor(hfdb, hop_exact, speechy)

    m_bb = level - floor
    m_hf = hfdb - hf_floor
    # stop test also on a trailing power average: one noisy frame cannot end a
    # decaying tail early, and onsets (decided on the raw frames) do not move
    on = ((np.maximum(m_bb, _trail_db(level, TRAIL_FRAMES) - floor) >= STOP_DB)
          | (np.maximum(m_hf, _trail_db(hfdb, TRAIL_FRAMES) - hf_floor) >= HF_STOP_DB))
    trig = (m_bb >= START_DB) | (m_hf >= HF_START_DB)
    active = _trailing_bridge(_hysteresis(on, trig), on, int(round(BRIDGE_MAX_S / hop_exact)))

    voiced = active & (voicing >= SPEECH_VOICING_MIN) & (m_bb >= SPEECH_ABOVE_FLOOR_DB)
    if np.count_nonzero(voiced) >= SPEECH_MIN_FRAMES:
        speech_db = float(np.percentile(level[voiced], SPEECH_PCT))
    elif np.count_nonzero(active) >= SPEECH_MIN_FRAMES:
        speech_db = float(np.percentile(level[active], 90.0))
    else:
        speech_db = float(np.median(floor)) + SPEECH_DEFAULT_ABOVE_FLOOR_DB

    f32 = np.float32
    return Features(
        sr=int(sr),
        hop_s=hop_exact,
        level_db=level.astype(f32),
        hf_db=hfdb.astype(f32),
        voicing=voicing.astype(f32),
        floor_db=floor.astype(f32),
        speech_db=speech_db,
        active=active,
        hf_floor_db=hf_floor.astype(f32),
        duration=xm.size / sr,
    )


def _frame_range(f: Features, t0: float, t1: float) -> tuple[int, int]:
    """Frames [a, b) whose spans intersect [t0, t1]."""
    if f.n == 0 or t1 < t0:
        return 0, 0
    a = f.index(t0)
    b = f.index(t1) + 1
    return a, b


def run_stats(f: Features, a: int, b: int, start: float, end: float) -> Run:
    """Describe frames [a, b) as a Run spanning [start, end] seconds."""
    lv = f.level_db[a:b].astype(np.float64)
    p_bb = np.power(10.0, lv / 10.0)
    p_hf = np.power(10.0, f.hf_db[a:b].astype(np.float64) / 10.0)
    return Run(
        start=float(start),
        end=float(end),
        i0=int(a),
        i1=int(b),
        peak_db=float(lv.max()),
        mean_db=float(_to_db(np.array([p_bb.mean()]))[0]),
        voicing=float(f.voicing[a:b].mean()),
        hf_ratio_db=float(10.0 * np.log10(max(p_hf.sum(), _EPS) / max(p_bb.sum(), _EPS))),
    )


def runs(f: Features, t0: float, t1: float, *, mask: np.ndarray | None = None) -> list[Run]:
    """Maximal runs of ``f.active`` (or of ``mask``, bool[n]) that intersect
    [t0, t1] seconds, clipped to it. Runs are found on the whole signal first,
    so a run that continues past t0/t1 is clipped, not split."""
    m = f.active if mask is None else np.asarray(mask, dtype=bool)
    if m.shape != (f.n,):
        raise ValueError("mask must be bool[n]")
    a, b = _frame_range(f, t0, t1)
    if b <= a:
        return []
    s, e = mask_runs(m)
    sel = (e > a) & (s < b)
    out: list[Run] = []
    for rs, re_ in zip(s[sel], e[sel]):
        i0, i1 = max(int(rs), a), min(int(re_), b)
        start = max(f.edge(int(rs)), t0)
        end = min(f.edge(int(re_)), t1)
        if end <= start:
            continue
        out.append(run_stats(f, i0, i1, start, end))
    return out


def smoothed_level(f: Features, frames: int = VALLEY_SMOOTH_FRAMES) -> np.ndarray:
    """level_db after a moving average of ``frames`` frames in the power domain."""
    if f.n == 0:
        return np.zeros(0)
    p = np.power(10.0, f.level_db.astype(np.float64) / 10.0)
    return _to_db(_moving_mean(p, max(0, frames // 2)))


def deepest_valley(f: Features, lo: float, hi: float) -> Valley:
    """Lowest point of the smoothed level in [lo, hi] seconds and its depth below
    the lower of the highest points on either side of it inside the window
    (0 when the minimum sits at a window edge, i.e. there is no dip). On a flat
    bottom (within VALLEY_TIE_DB) the middle of the flat stretch is returned."""
    a, b = _frame_range(f, lo, hi)
    if b <= a:
        t = min(max(lo, 0.0), f.duration)
        return Valley(t, MIN_DB, 0.0)
    sm = smoothed_level(f)[a:b]
    k = int(np.argmin(sm))
    low = sm[k]
    flat = sm <= low + VALLEY_TIE_DB
    s, e = mask_runs(flat)
    j = int(np.searchsorted(e, k, side="right"))
    k_mid = (int(s[j]) + int(e[j]) - 1) // 2
    left = float(sm[: k + 1].max())
    right = float(sm[k:].max())
    depth = max(0.0, min(left, right) - float(low))
    return Valley(f.time(a + k_mid), float(sm[k_mid]), depth)


def quiet_point(x: np.ndarray, sr: int, t: float, *, radius_s: float = 0.010) -> float:
    """Best sample-accurate cut time (s) within ``t ± radius_s``.

    Picks the sample with the lowest short-term energy (QUIET_WIN_S window,
    all channels summed), then snaps to the nearest zero crossing of the
    channel mean within QUIET_ZC_SNAP_S (if any). The returned time is
    ``k / sr`` and means "cut between samples k-1 and k"."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x2 = x[:, None]
    elif x.ndim == 2:
        x2 = x
    else:
        raise ValueError("audio must have shape (n,) or (n, channels)")
    n = x2.shape[0]
    if n < 2:
        return 0.0
    c = int(round(t * sr))
    r = max(0, int(round(radius_s * sr)))
    lo = min(max(1, c - r), n - 1)
    hi = min(max(lo, c + r), n - 1)
    half = max(1, int(round(QUIET_WIN_S * sr)) // 2)
    a = max(0, lo - half)
    b = min(n, hi + half + 1)
    e = np.sum(x2[a:b] ** 2, axis=1)
    cs = np.concatenate(([0.0], np.cumsum(e)))
    ks = np.arange(lo, hi + 1)
    w0 = np.clip(ks - half - a, 0, b - a)
    w1 = np.clip(ks + half + 1 - a, 0, b - a)
    energy = (cs[w1] - cs[w0]) / np.maximum(w1 - w0, 1)
    kmin = int(ks[int(np.argmin(energy))])
    m = x2.mean(axis=1)
    z = max(1, int(round(QUIET_ZC_SNAP_S * sr)))
    zs = np.arange(max(lo, kmin - z), min(hi, kmin + z) + 1)
    prev, cur = m[zs - 1], m[zs]
    cross = (np.sign(prev) != np.sign(cur)) | (cur == 0.0)
    if cross.any():
        cand = zs[cross]
        cost = np.abs(m[cand - 1]) + np.abs(m[cand])
        best = cand[np.lexsort((np.abs(cand - kmin), cost))[0]]
    else:
        best = kmin
    return float(best) / sr
