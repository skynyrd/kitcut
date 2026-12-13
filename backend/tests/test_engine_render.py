"""Tests for app.engine.render: the plan -> soundtrack renderer.

Sources are synthetic with exact answers: every source sample carries its own
address (clip number and sample index coded into its float32 value), so any
output sample outside a crossfade can be traced back to the source sample it
came from. The expected positions are computed here independently with
Python fractions straight from the timing model in the brief/module docstring.
"""
from __future__ import annotations

import math
import wave
from fractions import Fraction

import numpy as np
import pytest

from app.engine import plan as P
from app.engine.audio_io import WavReader, WavWriter, read_wav, write_wav
from app.engine.render import (ArraySource, WavSource, _layout, audition, out_to_src, render,
                               render_to_wav, seam_times)

SR = 48000
FD30, FD2997, FD25, FD60 = (1, 30), (1001, 30000), (1, 25), (1, 60)
CLIP_SAMPLES = 20 * SR  # < 2**20: every sample of a coded clip has its own address


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def coded(clip_no: int, n: int, ch: int = 1) -> np.ndarray:
    """Index-coded clip: sample i of clip c has the value ((c << 20) + i + 1) / 2**24
    (exact in float32); channel 2 carries the negative."""
    k = (clip_no << 20) + np.arange(n, dtype=np.int64) + 1
    v = (k / 2.0**24).astype(np.float32)
    return np.stack([v, -v], axis=1)[:, :ch] if ch > 1 else v[:, None]


def decode_address(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = np.rint(v.astype(np.float64) * 2.0**24).astype(np.int64) - 1
    return k >> 20, k & ((1 << 20) - 1)


def make_plan(pieces, fds, seq_fd, deltas, xfades) -> P.EditPlan:
    """pieces: [(clip_id, v_in, n)] in playing order; one delta/xfade per seam."""
    segs = []
    for clip, v_in, n in pieces:
        s = P.Segment(clip, v_in, n, 0.0, 0.0, 0.0, 0.0)
        s.a_in, s.a_out = P.p_in(s, fds[clip]), P.p_out(s, fds[clip], seq_fd)
        s.src_start, s.src_end = s.a_in, s.a_out
        segs.append(s)
    seams = []
    for j, (d, xf) in enumerate(zip(deltas, xfades)):
        segs[j].a_out += d
        segs[j + 1].a_in += d
        kind = "junction" if segs[j].clip_id != segs[j + 1].clip_id else "pause"
        seams.append(P.Seam(left=j, kind=kind, delta=d, xfade=xf))
    plan = P.EditPlan(segs, seams, dict(fds), seq_fd)
    assert P.problems(segs, seams, plan.fds, seq_fd, plan.params) == []
    return plan


def random_reel(seed: int, clip_fds: dict, seq_fd, n_pieces: int, *, min_n=6, max_n=40,
                xfades=(0.0, 0.004, 0.010, 0.0237, 0.0301), delta_aligned=False) -> P.EditPlan:
    """Pieces taken in order from several clips (runs of 1-3 pieces per clip),
    gaps of 1-30 source frames, random sub-frame deltas and crossfades."""
    rng = np.random.default_rng(seed)
    clips = list(clip_fds)
    nxt = {c: 3 for c in clips}  # next free source frame (leave room for fades before a_in)
    pieces = []
    while len(pieces) < n_pieces:
        c = clips[int(rng.integers(len(clips)))]
        fd = clip_fds[c]
        for _ in range(int(rng.integers(1, 4))):
            if len(pieces) == n_pieces:
                break
            n = int(rng.integers(min_n, max_n))
            v_in = nxt[c]
            pieces.append((c, v_in, n))
            p_out = Fraction(v_in * fd[0], fd[1]) + Fraction(n * seq_fd[0], seq_fd[1])
            nxt[c] = math.ceil(p_out / Fraction(*fd)) + int(rng.integers(1, 30))
    half = 0.5 * P.frame_s(seq_fd)
    if delta_aligned:
        deltas = [int(rng.integers(-int(half * SR), int(half * SR))) / SR for _ in pieces[1:]]
    else:
        deltas = [float(rng.uniform(-0.999, 0.999) * half) for _ in pieces[1:]]
    xf = [float(rng.choice(xfades)) for _ in pieces[1:]]
    return make_plan(pieces, clip_fds, seq_fd, deltas, xf)


def coded_source(plan: P.EditPlan, ch: int = 1, sr: int = SR) -> tuple[ArraySource, dict]:
    nums = {c: i + 1 for i, c in enumerate(sorted({s.clip_id for s in plan.segments}))}
    return ArraySource({c: coded(k, CLIP_SAMPLES, ch) for c, k in nums.items()}, sr), nums


def reference(plan: P.EditPlan, sr: int = SR):
    """The timing model, evaluated independently with fractions: total
    samples, per segment (first output sample, end, clip, exact source offset
    in samples), per seam (left index) the crossfade's output sample range."""
    segs = plan.segments
    num, den = plan.seq_fd
    by_left = {m.left: m for m in plan.seams}
    total = Fraction(sum(s.n for s in segs) * num, den)
    L = round(total * sr)
    taus, cum = [], 0
    for j in range(len(segs) - 1):
        cum += segs[j].n
        taus.append(Fraction(cum * num, den) + Fraction(by_left[j].delta))
    K = [round(t * sr) for t in taus]
    bounds = [0] + K + [L]
    out_segs = []
    for i, s in enumerate(segs):
        off = (Fraction(s.a_in) - (taus[i - 1] if i else 0)) * sr  # source sample - output sample
        out_segs.append((bounds[i], bounds[i + 1], s.clip_id, off))
    fades = {}
    for j in range(len(segs) - 1):
        F = round(Fraction(by_left[j].xfade) * sr)
        fades[j] = (K[j] - (F - F // 2), K[j] + F // 2)  # odd F: the extra sample before the seam
    return L, out_segs, fades, taus


def expected_plain(plan, nums, ch, sr=SR):
    """(mask of output samples outside crossfades, expected values there)."""
    L, segs, fades, _ = reference(plan, sr)
    exp = np.zeros((L, ch), dtype=np.float32)
    mask = np.zeros(L, dtype=bool)
    for k0, k1, clip, off in segs:
        frac = off - math.floor(off)
        assert frac != Fraction(1, 2)  # no rounding ties in these plans
        src = np.arange(k0, k1) + round(off)  # == round(k + off) for every k
        assert src.min() >= 0 and src.max() < CLIP_SAMPLES
        exp[k0:k1] = coded(nums[clip], CLIP_SAMPLES, ch)[src]
        mask[k0:k1] = True
    for a, b in fades.values():
        mask[max(a, 0):max(b, 0)] = False
    return mask, exp


def window_of(full: np.ndarray, a: int, b: int) -> np.ndarray:
    """Samples [a, b) of a full render, silence outside it."""
    out = np.zeros((b - a, full.shape[1]), np.float32)
    lo, hi = max(a, 0), min(b, full.shape[0])
    if lo < hi:
        out[lo - a: hi - a] = full[lo:hi]
    return out


# --------------------------------------------------------------------------
# outside crossfades: bit-exact, sample-exact
# --------------------------------------------------------------------------
REELS = {
    "30fps one clip, +/- deltas": dict(clip_fds={"a": FD30}, seq_fd=FD30, n_pieces=12),
    "30fps, deltas on whole samples": dict(clip_fds={"a": FD30, "b": FD30}, seq_fd=FD30, n_pieces=12,
                                            delta_aligned=True),
    "30/29.97/25/60 fps clips on a 30 fps timeline": dict(
        clip_fds={"a": FD30, "b": FD2997, "c": FD25, "d": FD60}, seq_fd=FD30, n_pieces=24),
    "30/29.97/25 fps clips on a 29.97 timeline": dict(
        clip_fds={"a": FD2997, "b": FD30, "c": FD25}, seq_fd=FD2997, n_pieces=16),
    "butt joins only": dict(clip_fds={"a": FD30, "b": FD2997}, seq_fd=FD30, n_pieces=12, xfades=(0.0,)),
}


@pytest.mark.parametrize("name", list(REELS))
@pytest.mark.parametrize("ch", [1, 2])
def test_outside_crossfades_every_sample_is_the_predicted_source_sample(name, ch):
    for seed in range(3):
        plan = random_reel(seed, **REELS[name])
        src, nums = coded_source(plan, ch)
        y = render(plan, src)
        L = reference(plan)[0]
        num, den = plan.seq_fd
        assert y.shape == (L, ch) and y.dtype == np.float32
        assert L == round(Fraction(sum(s.n for s in plan.segments) * num, den) * SR)
        mask, exp = expected_plain(plan, nums, ch)
        assert mask.mean() > 0.9
        assert np.array_equal(y[mask], exp[mask])
        # the trace back: every plain sample names its clip and source sample
        clip_no, idx = decode_address(y[mask, 0])
        assert set(np.unique(clip_no)) <= set(nums.values())
        assert np.all(idx < CLIP_SAMPLES)
        if ch == 2:
            assert np.array_equal(y[mask, 1], -y[mask, 0])


def test_both_signs_of_delta_and_both_kinds_of_join_are_covered():
    plan = random_reel(0, **REELS["30/29.97/25/60 fps clips on a 30 fps timeline"])
    d = [m.delta for m in plan.seams]
    x = [m.xfade for m in plan.seams]
    assert min(d) < 0 < max(d) and 0.0 in x and max(x) > 0
    assert {m.kind for m in plan.seams} == {"pause", "junction"}


def test_no_drift_over_a_long_reel():
    """A 40-minute reel of 2000 pieces at 29.97 on a 29.97 timeline: the seam
    samples are still exactly round(tau * sr), the length round(total * sr)."""
    rng = np.random.default_rng(5)
    fd = FD2997
    pieces, v = [], 0
    for _ in range(2000):
        n = int(rng.integers(30, 60))
        pieces.append(("a", v, n))
        v += n + int(rng.integers(1, 20))
    deltas = [float(rng.uniform(-0.016, 0.016)) for _ in pieces[1:]]
    plan = make_plan(pieces, {"a": fd}, fd, deltas, [0.01] * (len(pieces) - 1))
    lay = _layout(plan, SR)
    L, segs, fades, taus = reference(plan)
    assert lay.length == L
    assert lay.seam_at == [round(t * SR) for t in taus]
    assert all(abs(k / SR - float(t)) <= 0.5 / SR for k, t in zip(lay.seam_at, taus))
    assert lay.shift == [round(off) for _, _, _, off in segs]
    worst = max(abs(sh - off) for sh, (_, _, _, off) in zip(lay.shift, segs))
    assert worst <= Fraction(1, 2)


def test_sound_position_comes_from_a_in_not_from_the_picture():
    """A later planner may offset a piece's sound against its picture (inside
    a_in/a_out). The renderer follows a_in, whatever v_in says."""
    plan = random_reel(6, {"a": FD30, "b": FD2997}, FD30, 8)
    src, nums = coded_source(plan, 1)
    base = render(plan, src)
    seg = plan.segments[3]
    seg.a_in += 0.003
    seg.a_out += 0.003
    assert P.problems(plan.segments, plan.seams, plan.fds, plan.seq_fd) != []  # not allowed by today's planner
    y = render(plan, src)
    mask, exp = expected_plain(plan, nums, 1)
    assert np.array_equal(y[mask], exp[mask])
    lay = _layout(plan, SR)
    k = np.arange(lay.fade_lo[2] + lay.fade_n[2], lay.fade_lo[3])  # segment 3 outside its fades
    assert np.array_equal(decode_address(y[k, 0])[1] - decode_address(base[k, 0])[1], np.full(k.size, 144))
    other = np.ones(y.shape[0], bool)
    other[lay.fade_lo[2]: lay.fade_lo[3] + lay.fade_n[3]] = False
    assert np.array_equal(y[other], base[other])  # nothing else moved


# --------------------------------------------------------------------------
# inside crossfades
# --------------------------------------------------------------------------
@pytest.mark.parametrize("xfade", [0.010, 0.020])
def test_crossfade_keeps_the_level_of_uncorrelated_noise(xfade):
    """Two uncorrelated noises of equal level: the level through the join
    (power averaged over 160 joins, 2.5 ms windows) stays within +/-0.5 dB."""
    rng = np.random.default_rng(11)
    noise = (0.1 * rng.standard_normal(60 * SR)).astype(np.float32)
    pieces, v = [], 3
    for _ in range(161):
        pieces.append(("a", v, 6))
        v += 6 + 4  # 4 frames removed: the two sides are unrelated noise
    deltas = [float(d) for d in rng.uniform(-0.016, 0.016, len(pieces) - 1)]
    plan = make_plan(pieces, {"a": FD30}, FD30, deltas, [xfade] * 160)
    y = render(plan, ArraySource({"a": noise}, SR))[:, 0]
    lay = _layout(plan, SR)
    win = int(0.0025 * SR)
    span = int(0.040 * SR)
    prof = []
    for K in lay.seam_at:
        seg = y[K - span: K + span].astype(np.float64)
        prof.append(np.convolve(seg ** 2, np.ones(win) / win, mode="valid"))
    level = 10 * np.log10(np.mean(prof, axis=0) / 0.01)
    assert np.max(np.abs(level)) <= 0.5, np.max(np.abs(level))


@pytest.mark.parametrize("delta", [0.0, 0.0123, -0.0151])
@pytest.mark.parametrize("xfade", [0.0, 0.005, 0.030])
def test_null_edit_is_transparent(delta, xfade):
    """One continuous signal cut and rejoined at the same point (nothing
    removed) comes out as the original, within float32 rounding."""
    rng = np.random.default_rng(2)
    t = np.arange(CLIP_SAMPLES) / SR
    x = (0.3 * np.sin(2 * np.pi * 173.3 * t) + 0.05 * rng.standard_normal(t.size)).astype(np.float32)
    plan = make_plan([("a", 0, 40), ("a", 40, 25), ("a", 65, 50)], {"a": FD30}, FD30,
                     [delta, -delta / 2], [xfade, xfade])
    y = render(plan, ArraySource({"a": x}, SR))[:, 0]
    assert y.size == 115 * 1600
    assert np.max(np.abs(y - x[: y.size])) <= 1e-6


@pytest.mark.parametrize("fd,removed,freq", [(FD30, 15, 100.0), (FD25, 25, 100.0), (FD30, 3, 250.0)])
@pytest.mark.parametrize("xfade", [0.0, 0.010, 0.025])
def test_phase_matched_sine_has_no_discontinuity(fd, removed, freq, xfade):
    """A sine cut where the removed span is a whole number of periods: the
    largest sample-to-sample step of the result is that of the sine itself."""
    t = np.arange(CLIP_SAMPLES) / SR
    x = (0.5 * np.sin(2 * np.pi * freq * t + 0.3)).astype(np.float32)
    assert (Fraction(removed * fd[0], fd[1]) * Fraction(freq)).denominator == 1
    plan = make_plan([("a", 0, 30), ("a", 30 + removed, 30), ("a", 60 + 2 * removed, 30)],
                     {"a": fd}, fd, [0.0071, -0.0113], [xfade, xfade])
    y = render(plan, ArraySource({"a": x}, SR))[:, 0]
    step_sine = np.max(np.abs(np.diff(x[: SR].astype(np.float64))))
    step_out = np.max(np.abs(np.diff(y.astype(np.float64))))
    assert step_out <= step_sine * (1 + 1e-5) + 1e-7, (step_out, step_sine)


def test_crossfade_is_the_splice_fade_law_on_the_whole_overlap():
    """Inside the overlap the result is splice.fade_gains(F, rho) applied to
    the two sides at their own (unshifted) positions."""
    from app.engine.splice import crossfade_join, fade_gains
    rng = np.random.default_rng(4)
    x = (0.2 * rng.standard_normal(CLIP_SAMPLES)).astype(np.float32)
    plan = make_plan([("a", 0, 30), ("a", 40, 30)], {"a": FD30}, FD30, [0.0042], [0.0125])
    y = render(plan, ArraySource({"a": x}, SR))[:, 0]
    lay = _layout(plan, SR)
    lo, F = lay.fade_lo[0], lay.fade_n[0]
    assert F == 600 and lo == lay.seam_at[0] - 300
    left = x[lo + lay.shift[0]: lo + F + lay.shift[0]]
    right = x[lo + lay.shift[1]: lo + F + lay.shift[1]]
    _, info = crossfade_join(left, right, SR, fade_s=F / SR, search_s=0.0)
    ga, gb = fade_gains(F, info.rho)
    assert info.shift == 0
    assert np.allclose(y[lo: lo + F], ga * left + gb * right, atol=1e-7)


# --------------------------------------------------------------------------
# windows, files, auditions
# --------------------------------------------------------------------------
def test_window_equals_the_same_slice_of_the_full_render():
    plan = random_reel(7, {"a": FD30, "b": FD2997}, FD30, 14)
    src, _ = coded_source(plan, 2)
    rng = np.random.default_rng(1)
    noisy = ArraySource({c: (0.1 * rng.standard_normal((CLIP_SAMPLES, 2))).astype(np.float32)
                         for c in ("a", "b")}, SR)
    lay = _layout(plan, SR)
    for source in (src, noisy):
        full = render(plan, source)
        L = full.shape[0]
        windows = [(int(a), int(a) + int(n)) for a, n in zip(rng.integers(0, L, 60), rng.integers(1, SR, 60))]
        for lo, F in zip(lay.fade_lo, lay.fade_n):  # starting / ending / both inside a crossfade
            if F:
                windows += [(lo + F // 3, lo + F // 3 + SR // 3), (lo - SR // 5, lo + F // 2),
                            (lo + 1, lo + F - 1), (lo + F - 1, lo + F + 7)]
        windows += [(-SR // 3, SR // 7), (L - SR // 9, L + SR // 4)]
        for a, b in windows:
            assert np.array_equal(render(plan, source, t0=a / SR, t1=b / SR), window_of(full, a, b)), (a, b)
        # outside the plan: silence
        assert np.array_equal(render(plan, source, t0=-0.5, t1=0.25)[: SR // 2], np.zeros((SR // 2, 2)))
        assert np.array_equal(render(plan, source, t0=-0.5, t1=0.25)[SR // 2:], full[: SR // 4])
        assert render(plan, source, t0=1.0, t1=1.0).shape == (0, 2)
    with pytest.raises(ValueError):
        render(plan, src, t0=2.0, t1=1.0)


@pytest.mark.parametrize("block_s", [0.0137, 0.5, 30.0])
def test_render_to_wav_equals_render(tmp_path, block_s):
    plan = random_reel(3, {"a": FD30, "b": FD25}, FD30, 10)
    rng = np.random.default_rng(3)
    src = ArraySource({c: np.clip(0.12 * rng.standard_normal((CLIP_SAMPLES, 2)), -0.7, 0.7).astype(np.float32)
                       for c in ("a", "b")}, SR)
    full = render(plan, src)
    p = tmp_path / "out.wav"
    info = render_to_wav(plan, src, p, block_s=block_s)
    with wave.open(str(p)) as w:  # a standard file: 24-bit PCM
        assert (w.getsampwidth(), w.getnchannels(), w.getframerate(), w.getnframes()) == (3, 2, SR, full.shape[0])
    back, sr = read_wav(p)
    assert sr == SR and back.shape == full.shape
    assert np.max(np.abs(back - full)) <= 2.0**-24  # 24-bit rounding, nothing else
    assert info["samples"] == full.shape[0] and info["duration_s"] == full.shape[0] / SR
    assert info["peak_db"] == pytest.approx(20 * np.log10(float(np.max(np.abs(full)))), abs=1e-9)
    assert info["clipped"] == 0


@pytest.mark.parametrize("bits", [16, 24])
def test_render_to_wav_passes_16_and_24_bit_sources_through_unchanged(tmp_path, bits):
    """Outside crossfades the written file holds the source's own samples."""
    plan = random_reel(4, {"a": FD30}, FD30, 6)
    rng = np.random.default_rng(bits)
    full_scale = 2.0 ** (bits - 1)
    q = np.clip(np.round(0.1 * rng.standard_normal(CLIP_SAMPLES) * full_scale), -full_scale, full_scale - 1)
    x = q / full_scale  # exactly the values a 16- or 24-bit file holds
    src = ArraySource({"a": x.astype(np.float32)}, SR)
    p = tmp_path / "o.wav"
    assert render_to_wav(plan, src, p, block_s=0.3)["clipped"] == 0
    back, _ = read_wav(p)
    full = render(plan, src)[:, 0]
    lay = _layout(plan, SR)
    plain = np.ones(full.size, bool)
    for lo, F in zip(lay.fade_lo, lay.fade_n):
        plain[lo: lo + F] = False
    assert np.array_equal(back[plain], full[plain])
    for i in range(len(plan.segments)):
        k = np.flatnonzero(plain[lay.start[i]: lay.end[i]]) + lay.start[i]
        assert np.array_equal(back[k], x.astype(np.float32)[k + lay.shift[i]])


def test_render_to_wav_reports_clipping(tmp_path):
    x = np.full((SR * 4, 1), 0.9, np.float32)
    x[SR: SR + 100] = 1.5
    plan = make_plan([("a", 0, 60)], {"a": FD30}, FD30, [], [])
    info = render_to_wav(plan, ArraySource({"a": x}, SR), tmp_path / "c.wav")
    assert info["clipped"] == 100
    assert info["peak_db"] == pytest.approx(20 * np.log10(1.5), abs=1e-6)
    back, _ = read_wav(tmp_path / "c.wav")
    assert back.max() == pytest.approx(1 - 2.0**-23)


def test_audition_is_the_slice_and_reports_the_seam():
    plan = random_reel(9, {"a": FD30, "b": FD2997}, FD30, 12)
    src, _ = coded_source(plan, 2)
    full = render(plan, src)
    lay = _layout(plan, SR)
    times = seam_times(plan)
    for j, m in enumerate(plan.seams):
        snip, pos = audition(plan, src, j, pre_s=0.5, post_s=0.75)
        K = lay.seam_at[m.left]
        k0, k1 = max(0, K - SR // 2), min(full.shape[0], K + int(0.75 * SR))
        assert np.array_equal(snip, full[k0:k1])
        assert pos == (K - k0) / SR
        assert abs((k0 / SR + pos) - times[j]) <= 0.5 / SR
    snip, pos = audition(plan, src, 0)  # default 1.5 s each side: cut at the start
    assert pos == lay.seam_at[0] / SR and np.array_equal(snip, full[: lay.seam_at[0] + int(1.5 * SR)])
    last = len(plan.seams) - 1
    snip, pos = audition(plan, src, last, pre_s=1.0, post_s=60.0)
    k0 = max(0, lay.seam_at[last] - SR)
    assert np.array_equal(snip, full[k0:]) and pos == (lay.seam_at[last] - k0) / SR


def test_seam_times_and_out_to_src_follow_the_timing_model():
    plan = random_reel(12, {"a": FD30, "b": FD2997, "c": FD25}, FD30, 15)
    src, nums = coded_source(plan, 1)
    y = render(plan, src)
    _, segs, fades, taus = reference(plan)
    by_left = {m.left: j for j, m in enumerate(plan.seams)}
    times = seam_times(plan)
    for left, j in by_left.items():
        assert times[j] == float(taus[left])
    mask, _ = expected_plain(plan, nums, 1)
    rng = np.random.default_rng(0)
    inv = {v: k for k, v in nums.items()}
    for k in rng.choice(np.flatnonzero(mask), 300, replace=False):
        clip, s = out_to_src(plan, k / SR)
        c, idx = decode_address(y[k: k + 1, 0])
        assert clip == inv[int(c[0])]
        assert round(s * SR) == int(idx[0])  # the source second heard, to the sample
    clip, s = out_to_src(plan, 0.0)
    assert (clip, s) == (plan.segments[0].clip_id, plan.segments[0].a_in)
    seg_last = plan.segments[-1]
    total = float(Fraction(sum(x.n for x in plan.segments) * plan.seq_fd[0], plan.seq_fd[1]))
    assert out_to_src(plan, total) == (seg_last.clip_id, pytest.approx(seg_last.a_out, abs=1e-9))
    for left, j in by_left.items():  # just after an audio seam: the incoming piece, from its a_in
        clip, s = out_to_src(plan, times[j] + 1e-7)
        assert clip == plan.segments[left + 1].clip_id
        assert s == pytest.approx(plan.segments[left + 1].a_in + 1e-7, abs=1e-12)
    with pytest.raises(ValueError):
        out_to_src(plan, -0.001)
    with pytest.raises(ValueError):
        out_to_src(plan, total + 0.001)


# --------------------------------------------------------------------------
# edges
# --------------------------------------------------------------------------
def test_single_segment():
    plan = make_plan([("a", 37, 50)], {"a": FD2997}, FD30, [], [])
    src, nums = coded_source(plan, 2)
    y = render(plan, src)
    a0 = round(Fraction(plan.segments[0].a_in) * SR)
    assert y.shape == (round(Fraction(50, 30) * SR), 2)
    assert np.array_equal(y, coded(1, CLIP_SAMPLES, 2)[a0: a0 + y.shape[0]])
    assert seam_times(plan) == []
    assert out_to_src(plan, 1.0) == ("a", pytest.approx(37 * 1001 / 30000 + 1.0, abs=1e-12))


def test_empty_plan(tmp_path):
    plan = P.EditPlan([], [], {}, FD30)
    src = ArraySource({}, SR, channels=2)
    assert render(plan, src).shape == (0, 2)
    assert render(plan, src, t0=0.0, t1=0.5).shape == (SR // 2, 2)  # silence
    info = render_to_wav(plan, src, tmp_path / "e.wav")
    assert info == {"duration_s": 0.0, "samples": 0, "peak_db": float("-inf"), "clipped": 0}
    assert read_wav(tmp_path / "e.wav")[0].shape == (0, 2)
    assert seam_times(plan) == []
    with pytest.raises(IndexError):
        audition(plan, src, 0)
    with pytest.raises(ValueError):
        out_to_src(plan, 0.0)


def test_broken_seam_lists_are_refused():
    plan = random_reel(1, {"a": FD30}, FD30, 4)
    src, _ = coded_source(plan)
    plan.seams.pop()
    with pytest.raises(ValueError, match="no seam after"):
        render(plan, src)
    plan = random_reel(1, {"a": FD30}, FD30, 4)
    plan.seams.append(P.Seam(left=0, kind="pause"))
    with pytest.raises(ValueError, match="two seams"):
        render(plan, src)


def test_seams_listed_out_of_order_are_found_by_their_left_index():
    plan = random_reel(2, {"a": FD30, "b": FD25}, FD30, 8)
    src, _ = coded_source(plan, 1)
    full = render(plan, src)
    times = seam_times(plan)
    plan.seams.reverse()
    assert np.array_equal(render(plan, src), full)
    assert seam_times(plan) == times[::-1]
    K = _layout(plan, SR).seam_at[plan.seams[0].left]
    snip, pos = audition(plan, src, 0)
    k0 = max(0, K - int(1.5 * SR))
    assert np.array_equal(snip, full[k0: K + int(1.5 * SR)]) and pos == (K - k0) / SR


def test_seam_at_the_very_start_and_end_of_clips():
    """The outgoing clip ends at its last sample and its fade needs audio
    beyond it; the incoming clip starts at sample 0 and its fade (and, with a
    negative delta, its sound) needs audio before 0: silence is read, no
    exception, and no step larger than the material itself."""
    n_a = 3 * SR  # clip "a" is exactly 90 frames long
    t = np.arange(CLIP_SAMPLES) / SR
    a = (0.5 * np.sin(2 * np.pi * 220 * t[:n_a])).astype(np.float32)
    b = (0.4 * np.sin(2 * np.pi * 330 * t + 1.0)).astype(np.float32)
    c = (0.45 * np.sin(2 * np.pi * 97 * t + 2.0)).astype(np.float32)
    fds = {"a": FD30, "b": FD30, "c": FD30}
    for delta in (0.012, -0.015, 0.0):
        for xfade in (0.0, 0.010, 0.030):
            plan = make_plan([("a", 60, 30), ("b", 0, 45), ("c", 0, 10)], fds, FD30,
                             [delta, -0.0105], [xfade, xfade])
            assert plan.segments[0].a_out > 3.0 - 1e-9 - max(0.0, -delta) and plan.segments[2].a_in < 0
            y = render(plan, ArraySource({"a": a, "b": b, "c": c}, SR))[:, 0]
            assert np.all(np.isfinite(y)) and y.shape[0] == 85 * 1600
            for K in _layout(plan, SR).seam_at:
                around = y[max(K - SR // 20, 0): K + SR // 20].astype(np.float64)
                # no click above the material's own amplitude
                assert np.max(np.abs(np.diff(around))) <= 0.5 + 1e-6, (delta, xfade, K)
            assert np.max(np.abs(y)) <= 0.5 * np.sqrt(2) + 1e-6


@pytest.mark.parametrize("deltas", [(0.0, 0.0), (0.0166, -0.0166), (-0.0166, 0.0166), (0.01666, -0.01666)])
def test_segments_shorter_than_their_crossfades(deltas):
    """A one-frame segment (or a zero-length one: the deltas can eat it) between
    two 60 ms crossfades: the fades are shortened to share it, never overlap,
    and a null edit stays transparent."""
    pieces = [("a", 0, 20), ("a", 20, 1), ("a", 21, 20), ("a", 41, 2), ("a", 43, 20)]
    xf = [0.060, 0.060, 0.080, 0.002]
    plan = make_plan(pieces, {"a": FD30}, FD30, [deltas[0], deltas[1], 0.004, -0.003], xf)
    lay = _layout(plan, SR)
    regions = sorted((lo, lo + F) for lo, F in zip(lay.fade_lo, lay.fade_n) if F)
    assert all(b0 <= a1 for (_, b0), (a1, _) in zip(regions, regions[1:]))  # no overlap
    for j, (lo, F) in enumerate(zip(lay.fade_lo, lay.fade_n)):
        assert lay.start[j] <= lo and lo + F <= lay.end[j + 1]  # inside the two segments it joins
        assert F <= round(xf[j] * SR) and lo == lay.seam_at[j] - (F - F // 2)  # shortened, still centred
    assert lay.fade_n[3] == round(0.002 * SR)  # untouched where there is room
    t = np.arange(CLIP_SAMPLES) / SR
    x = (0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
    y = render(plan, ArraySource({"a": x}, SR))[:, 0]
    assert np.max(np.abs(y - x[: y.size])) <= 1e-6  # contiguous pieces: a null edit
    rng = np.random.default_rng(0)
    noise = (0.1 * rng.standard_normal(CLIP_SAMPLES)).astype(np.float32)
    plan2 = make_plan([(c, v + 5 * i, n) for i, (c, v, n) in enumerate(pieces)], {"a": FD30}, FD30,
                      [deltas[0], deltas[1], 0.004, -0.003], xf)
    src = ArraySource({"a": noise}, SR)
    y2 = render(plan2, src)
    assert np.all(np.isfinite(y2)) and np.max(np.abs(y2)) <= np.max(np.abs(noise)) * np.sqrt(2)
    full = y2
    for a in range(lay.seam_at[0] - 900, lay.seam_at[1] + 900, 97):  # windows across the squeezed fades
        assert np.array_equal(render(plan2, src, t0=a / SR, t1=(a + 333) / SR), full[a: a + 333])


def test_seams_that_cross_in_a_broken_plan_do_not_break_the_render():
    """Deltas beyond half a frame (refused by plan.problems) can put a seam
    before the previous one: the piece in between is then not heard, nothing
    else changes, and windows are still slices of the whole."""
    segs = [P.Segment("a", 0, 30, 0.0, 1.03, 0.0, 0.0), P.Segment("a", 40, 1, 40 / 30 + 0.03, 41 / 30 - 0.03, 0.0, 0.0),
            P.Segment("a", 50, 30, 50 / 30 - 0.03, 80 / 30, 0.0, 0.0)]
    seams = [P.Seam(0, "pause", delta=0.03, xfade=0.01), P.Seam(1, "pause", delta=-0.03, xfade=0.01)]
    plan = P.EditPlan(segs, seams, {"a": FD30}, FD30)
    assert P.problems(segs, seams, plan.fds, plan.seq_fd) != []
    src, _ = coded_source(plan, 1)
    y = render(plan, src)
    lay = _layout(plan, SR)
    assert y.shape[0] == 61 * 1600 and lay.seam_at[0] == lay.seam_at[1] and lay.fade_n == [0, 0]
    assert lay.start == sorted(lay.start)
    for a in range(lay.seam_at[0] - 500, lay.seam_at[0] + 500, 37):
        assert np.array_equal(render(plan, src, t0=a / SR, t1=(a + 100) / SR), y[a: a + 100])


# --------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------
@pytest.mark.parametrize("bits", [16, 24, 32, "float"])
@pytest.mark.parametrize("ch", [1, 2])
def test_wav_source_reads_like_an_array_source(tmp_path, bits, ch):
    rng = np.random.default_rng(ch)
    data = {c: np.clip(0.3 * rng.standard_normal((SR * 2 + 17, ch)), -1, 1) for c in ("a", "b")}
    paths = {}
    for c, x in data.items():
        paths[c] = tmp_path / f"{c}.wav"
        if bits == "float":
            write_wav(paths[c], x, SR, float_format=True)
        elif bits == 32:
            q = np.round(x * 2**31 * 0.999).astype("<i4")  # 32-bit integer PCM (write_wav has no such mode)
            with wave.open(str(paths[c]), "wb") as w:
                w.setnchannels(ch), w.setsampwidth(4), w.setframerate(SR)
                w.writeframes(q.tobytes())
        else:
            write_wav(paths[c], x, SR, bits=bits)
    arrays = {c: read_wav(p)[0] for c, p in paths.items()}
    asrc = ArraySource(arrays, SR)
    with WavSource(paths) as wsrc:
        assert (wsrc.sr, wsrc.channels) == (SR, ch) and wsrc.frames("a") == SR * 2 + 17
        for a, b in [(0, 100), (-50, 50), (SR * 2, SR * 2 + 100), (-10, SR * 3), (500, 500), (-30, -10),
                     (SR * 3, SR * 3 + 5), (12345, 54321)]:
            for c in ("a", "b"):
                w = wsrc.read(c, a / SR, b / SR)
                assert w.dtype == np.float32 and w.shape == (b - a, ch)
                assert np.array_equal(w, asrc.read(c, a / SR, b / SR)), (c, a, b)
        plan = random_reel(5, {"a": FD30, "b": FD2997}, FD30, 6, max_n=12)
        assert np.array_equal(render(plan, wsrc), render(plan, asrc))


def test_sources_put_mono_clips_on_every_channel(tmp_path):
    rng = np.random.default_rng(8)
    mono = 0.2 * rng.standard_normal(SR)
    stereo = 0.2 * rng.standard_normal((SR, 2))
    write_wav(tmp_path / "m.wav", mono, SR, bits=24)
    write_wav(tmp_path / "s.wav", stereo, SR, bits=24)
    with WavSource({"m": tmp_path / "m.wav", "s": tmp_path / "s.wav"}) as src:
        assert src.channels == 2
        x = src.read("m", 0.1, 0.2)
        assert x.shape == (4800, 2) and np.array_equal(x[:, 0], x[:, 1])
        asrc = ArraySource({"m": read_wav(tmp_path / "m.wav")[0], "s": read_wav(tmp_path / "s.wav")[0]}, SR)
        assert np.array_equal(asrc.read("m", 0.1, 0.2), x)
    write_wav(tmp_path / "r.wav", mono, 44100)
    with pytest.raises(ValueError, match="one sample rate"):
        WavSource({"m": tmp_path / "m.wav", "r": tmp_path / "r.wav"})
    with pytest.raises(ValueError):
        ArraySource({"a": np.zeros((10, 2)), "b": np.zeros((10, 3))}, SR)


def test_wav_writer_streams_and_patches(tmp_path):
    rng = np.random.default_rng(0)
    x = np.clip(0.5 * rng.standard_normal((10001, 3)), -1, 1)
    for bits in (16, 24):
        p = tmp_path / f"w{bits}.wav"
        with WavWriter(p, SR, 3, bits=bits) as w:  # frame count not known up front
            for k in range(0, x.shape[0], 999):
                w.write(x[k: k + 999])
        ref = tmp_path / f"r{bits}.wav"
        write_wav(ref, x, SR, bits=bits)
        assert np.array_equal(read_wav(p)[0], read_wav(ref)[0])
        with WavReader(p) as r:
            assert (r.frames, r.channels, r.bits) == (10001, 3, bits)
    p = tmp_path / "f.wav"
    with WavWriter(p, SR, 1, float_format=True, frames=5) as w:
        w.write(np.arange(5) / 10)
    assert np.array_equal(read_wav(p)[0], (np.arange(5) / 10).astype(np.float32))
