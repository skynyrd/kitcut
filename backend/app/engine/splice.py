"""Joining two pieces of audio, and judging how audible a join is.

``crossfade_join`` overlaps the end of ``a`` with the start of ``b``:

1. Alignment. The last ``F`` samples of ``a`` (the fade) are compared with
   ``b[d : d + F]`` for every ``d`` in ``[0, 2S]`` (``S`` = search radius in
   samples) by weighted normalised cross-correlation (the waveform-similarity
   technique of WSOLA time-stretchers); the best match wins, with a slight
   preference for the nominal alignment ``d = S``. On noise the choice is
   arbitrary but harmless (the fade law below follows whatever correlation
   the chosen overlap has); a fixed alignment instead can land on an
   anti-correlated overlap of voiced sound, where any fade dips.
2. Fade law from the correlation ``r`` measured on the chosen overlap: with
   ``o(u) = sin(pi (u - 1/2)) / 2`` and
   ``e(u) = sqrt((1 - 2 (1 - r) o^2) / (2 (1 + r)))`` the gains are
   ``g_a = e - o`` (1 -> 0) and ``g_b = e + o`` (0 -> 1). They keep
   ``g_a^2 + g_b^2 + 2 r g_a g_b = 1``: the expected power through the join is
   constant for material of correlation ``r``. At ``r = 1`` this is a
   raised-cosine equal-gain fade (``g_a + g_b = 1``), at ``r = 0`` an
   equal-power fade (``g_a^2 + g_b^2 = 1``), smoothly blended in between.

Sample accounting (``La = len(a)``, ``Lb = len(b)``, ``F`` = fade samples,
``d`` = ``info.b_offset``)::

    y[0 : La-F]     = a[0 : La-F]                       (unchanged)
    y[La-F : La]    = g_a * a[La-F : La] + g_b * b[d : d+F]
    y[La : ]        = b[d+F : ]                         (unchanged)
    len(y)          = La - F + Lb - d
    b[j], j >= d    ends up at y[j + La - F - d]  (= j + info.b_to_out)
    b[0 : d]        is not used

So ``a`` keeps its timing; ``b`` moves by ``-info.shift`` samples relative
to the nominal ``d = S``. To join a cut point ``ta`` of the left source to a
cut point ``tb`` of the right source with the fade centred on both, pass
``a`` ending ``F/2`` samples after ``ta`` and ``b`` starting ``S + F/2``
samples before ``tb``; with shift 0 both cut points land on
``y[La - F/2]``, and ``b``'s material arrives ``shift`` samples earlier
(``shift > 0``) or later (``shift < 0``) than that.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ALIGN_PENALTY = 0.05    # score = corr - ALIGN_PENALTY * |shift| / S: among
#                         near-equal matches prefer the nominal alignment
LAW_GAIN_RHO = 0.95     # info.law labels: "equal-gain" at r ≥ this,
LAW_POWER_RHO = 0.05    # "equal-power" at r ≤ this, else "blend"

ROUGH_HALF_S = 0.005    # seam_roughness statistic: the largest sample-to-
#                         sample jump (first difference, channels combined)
#                         within ± this of a point
ROUGH_CONTEXT_S = 0.25  # reference = median of the statistic over ± this
#                         around the seam (excluding the seam window)


@dataclass(frozen=True)
class JoinInfo:
    fade: int           # F, overlap length in samples
    search: int         # S, alignment search radius in samples
    b_offset: int       # d, first sample of b used (0..2S; nominal S)
    shift: int          # d - S: > 0 means b's material arrives earlier
    correlation: float  # normalised cross-correlation of the overlap at d (-1..1)
    rho: float          # correlation used by the fade law, clipped to [0, 1]
    law: str            # "equal-power", "blend", "equal-gain" (or "none": F = 0)
    a_kept: int         # y[:a_kept] == a[:a_kept]  (= La - F)
    b_to_out: int       # b[j] (j >= d) is y[j + b_to_out]  (= La - F - d)
    length: int         # len(y)


def _as2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 1:
        return x[:, None]
    if x.ndim == 2:
        return x
    raise ValueError("audio must have shape (n,) or (n, channels)")


def fade_gains(n: int, rho: float) -> tuple[np.ndarray, np.ndarray]:
    """Fade-out and fade-in gains (g_a, g_b) over n samples for correlation rho."""
    if n <= 0:
        return np.zeros(0), np.zeros(0)
    r = float(np.clip(rho, 0.0, 1.0))
    u = (np.arange(n) + 0.5) / n
    o = 0.5 * np.sin(np.pi * (u - 0.5))
    e = np.sqrt(np.maximum(1.0 - 2.0 * (1.0 - r) * o * o, 0.0) / (2.0 * (1.0 + r)))
    return e - o, e + o


def _ncc(ta: np.ndarray, bw: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted NCC of ta (F, ch) against every window of bw (m+F-1, ch)."""
    F = ta.shape[0]
    win = sliding_window_view(bw, F, axis=0)  # (m, ch, F)
    tw = (ta * w[:, None]).T                  # (ch, F)
    num = np.einsum("mcf,cf->m", win, tw)
    eb = np.einsum("mcf,f->m", win * win, w)
    ea = float(np.sum(ta * ta * w[:, None]))
    den = np.sqrt(np.maximum(ea * eb, 0.0))
    out = np.zeros_like(num)
    ok = den > 1e-30
    out[ok] = num[ok] / den[ok]
    return np.clip(out, -1.0, 1.0)


def crossfade_join(a: np.ndarray, b: np.ndarray, sr: int, *, fade_s: float,
                   search_s: float = 0.004) -> tuple[np.ndarray, JoinInfo]:
    """Join the end of ``a`` to the start of ``b`` with an aligned crossfade of
    ``fade_s`` seconds (see the module docstring for alignment, fade law and
    exactly which samples end up where). ``a`` and ``b``: float arrays of
    shape (n,) or (n, channels), same channel count. The fade is shortened
    to fit short inputs and the search radius to what ``b`` can offer."""
    a2, b2 = _as2d(a), _as2d(b)
    if a2.shape[1] != b2.shape[1]:
        raise ValueError("a and b must have the same number of channels")
    dtype = np.result_type(a2.dtype, b2.dtype, np.float32)
    La, Lb = a2.shape[0], b2.shape[0]
    F = int(min(max(int(round(fade_s * sr)), 0), La, Lb))
    S = int(min(max(int(round(search_s * sr)), 0), max((Lb - F) // 2, 0)))

    if F == 0:
        d = S
        y = np.concatenate([a2, b2[d:]], axis=0).astype(dtype)
        info = JoinInfo(0, S, d, 0, 0.0, 0.0, "none", La, La - d, y.shape[0])
        return (y[:, 0] if np.ndim(a) == 1 and np.ndim(b) == 1 else y), info

    ta = a2[La - F:].astype(np.float64)
    w = np.hanning(F + 2)[1:-1]
    ncc = _ncc(ta, b2[: 2 * S + F].astype(np.float64), w)
    shifts = np.arange(ncc.size) - S
    score = ncc - ALIGN_PENALTY * np.abs(shifts) / max(S, 1)
    d = int(np.argmax(score))
    corr = float(ncc[d])
    rho = float(np.clip(corr, 0.0, 1.0))
    law = "equal-gain" if rho >= LAW_GAIN_RHO else ("equal-power" if rho <= LAW_POWER_RHO else "blend")

    ga, gb = fade_gains(F, rho)
    mix = ta * ga[:, None] + b2[d: d + F].astype(np.float64) * gb[:, None]
    y = np.concatenate([a2[: La - F], mix.astype(dtype), b2[d + F:]], axis=0).astype(dtype)
    info = JoinInfo(F, S, d, d - S, corr, rho, law, La - F, La - F - d, y.shape[0])
    return (y[:, 0] if np.ndim(a) == 1 and np.ndim(b) == 1 else y), info


def _jumps(y: np.ndarray) -> np.ndarray:
    """Per sample k: size of the step y[k] - y[k-1] (Euclidean over channels)."""
    y2 = _as2d(y).astype(np.float64)
    d = np.zeros(y2.shape[0])
    if y2.shape[0] > 1:
        d[1:] = np.sqrt(np.sum(np.diff(y2, axis=0) ** 2, axis=1))
    return d


def seam_roughness(y: np.ndarray, sr: int, at: int) -> float:
    """How much the sample-to-sample jumps near sample ``at`` exceed those of
    the surrounding audio, in dB (≈ 0 for a seamless join; a hard cut through
    a waveform typically scores 6-40 dB). Statistic: the largest first
    difference within ± ROUGH_HALF_S; reference: the median of the same
    statistic over ± ROUGH_CONTEXT_S around ``at``, excluding the seam
    window. Amplitude ratio in dB (20 log10)."""
    e = _jumps(y)
    n = e.size
    if n == 0:
        return 0.0
    at = int(min(max(at, 0), n - 1))
    h = max(1, int(round(ROUGH_HALF_S * sr)))
    seam = float(e[max(0, at - h): min(n, at + h + 1)].max())
    c0 = max(0, at - int(round(ROUGH_CONTEXT_S * sr)))
    c1 = min(n, at + int(round(ROUGH_CONTEXT_S * sr)) + 1)
    ctx = e[c0:c1]
    if ctx.size < 2 * h + 2:
        return 0.0
    mx = sliding_window_view(ctx, 2 * h + 1).max(axis=1)  # centre = c0 + h + k
    centres = c0 + h + np.arange(mx.size)
    ref_vals = mx[np.abs(centres - at) > 2 * h]
    if ref_vals.size == 0:
        return 0.0
    ref = float(np.median(ref_vals))
    return float(20.0 * np.log10(max(seam, 1e-15) / max(ref, 1e-15)))
