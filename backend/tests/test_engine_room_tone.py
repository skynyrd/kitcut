"""Room tone in place of a breath (``Seam.patches``, ``PlanParams.room_tone``).

The renderer: a patch changes what a clip's samples are wherever they are
read (plain copies and crossfade material alike), sample-exactly and the same
for any window. Checked against a reference that applies the patches to the
whole clip first, written here from the module docstring.

The planner: where breaths are removed and the pause would be too short, the
breaths' time stays and their sound is replaced by room tone from a quiet
stretch nearby. Checked against the synthetic scenes' truth: what was replaced
held a breath and no word, what replaces it holds nothing but room tone at the
room's level and colour, and the joins neither step nor bump.
"""
from __future__ import annotations

import json
import wave
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest

from app import planning
from app.engine import features as F
from app.engine import plan as P
from app.engine import planner as PL
from app.engine import render as R
from app.engine.audio_io import read_wav
from app.engine.splice import fade_gains
from app.models import CutParams, PlanSettings
from tests.engine_synth import (Scene, SceneBuilder, Talk, TalkWord, _word_span, audible_span, audit_plan,
                                close_breath_talk, talk_project, talk_scene)
from tests.engine_synth import heard as synth_heard
from tests.test_engine_render import coded, make_plan, random_reel

SR = 48000
FD30 = (1, 30)


def db(p) -> float:
    return float(10.0 * np.log10(max(float(p), 1e-30)))


def power(y) -> float:
    return float(np.mean(np.asarray(y, dtype=np.float64) ** 2))


# --------------------------------------------------------------------------
# The reference: a clip's sound with its patches applied, whole
# --------------------------------------------------------------------------
def patched_reference(x: np.ndarray, patches: list[P.Patch], sr: int) -> np.ndarray:
    """x (n, ch) float32 with every patch applied as the render module
    docstring says (computed in float64 in the same order, then float32).
    Patch times here are whole samples, so rounding is not in question."""
    x = np.asarray(x, dtype=np.float32)
    y = x.copy()
    for q in patches:
        S, E = round(q.start * sr), round(q.end * sr)
        fi, fo = round(q.fade_in * sr), round(q.fade_out * sr)
        if fi + fo > E - S:
            fi, fo = (E - S) * fi // (fi + fo), (E - S) * fo // (fi + fo)
        A = [S] + [round(a * sr) for a, _ in q.pieces]
        C = [round(q.tone * sr)] + [round(t * sr) for _, t in q.pieces]
        J = round(q.join * sr) if q.pieces else 0
        T = np.zeros((E - S, x.shape[1]))
        for k in range(len(A)):
            lo, hi = A[k], (A[k + 1] + J if k + 1 < len(A) else E)
            t = x[C[k]: C[k] + (hi - lo)].astype(np.float64)
            g = np.ones(hi - lo)
            if J:
                fall, rise = fade_gains(J, 0.0)
                if k > 0:
                    g[:J] *= rise
                if k + 1 < len(A):
                    g[hi - lo - J:] *= fall
            if J and (k > 0 or k + 1 < len(A)):
                t = t * g[:, None]
            T[lo - S: hi - S] += t
        gx, gt = np.zeros(E - S), np.ones(E - S)
        if fi:
            fall, rise = fade_gains(fi, 0.0)
            gx[:fi], gt[:fi] = fall, rise
        if fo:
            fall, rise = fade_gains(fo, 0.0)
            gx[E - S - fo:], gt[E - S - fo:] = rise, fall
        y[S:E] = (x[S:E].astype(np.float64) * gx[:, None] + T * gt[:, None]).astype(np.float32)
    return y


def s(k: int) -> float:
    """Sample k in seconds (exactly round-trips through round(t * SR))."""
    return k / SR


def patched_plan(ch: int = 1):
    """Two pieces of clip "a" (0-4 s and 6.667-10 s, crossfade 30 ms at the
    seam) and room tone: a plain patch, one in three pieces, one over the left
    piece's crossfade material and one over the right piece's."""
    plan = make_plan([("a", 0, 120), ("a", 200, 100)], {"a": FD30}, FD30, [0.004], [0.030])
    patches = [
        P.Patch("a", s(48000), s(72000), s(576000), s(720), s(720)),
        P.Patch("a", s(96000), s(139200), s(624000), s(480), s(960),
                [[s(110400), s(672000)], [s(124800), s(700000)]], s(720)),
        P.Patch("a", s(190000), s(194500), s(750000), s(600), s(240)),
        P.Patch("a", s(319000), s(321500), s(800000), s(300), s(300)),
    ]
    plan.seams[0].patches = patches
    assert P.problems(plan.segments, plan.seams, plan.fds, plan.seq_fd, plan.params) == []
    x = coded(1, 20 * SR, ch)
    return plan, x, patches


# --------------------------------------------------------------------------
# Renderer
# --------------------------------------------------------------------------
@pytest.mark.parametrize("ch", [1, 2])
def test_render_applies_patches_exactly_everywhere(ch):
    """Rendering with patches gives exactly the samples of rendering the same
    cuts from the clip with its patches applied beforehand: in the plain
    copies and in the crossfade material on both sides of the seam."""
    plan, x, patches = patched_plan(ch)
    got = R.render(plan, R.ArraySource({"a": x}, SR))
    plain = P.EditPlan(plan.segments, [P.Seam(**{**m.to_dict(), "patches": []}) for m in plan.seams],
                       plan.fds, plan.seq_fd)
    want = R.render(plain, R.ArraySource({"a": patched_reference(x, patches, SR)}, SR))
    assert got.tobytes() == want.tobytes()
    # and something did change, in both pieces and in the crossfade
    lay = R._layout(plan, SR)
    diff = np.flatnonzero(np.any(got != R.render(plain, R.ArraySource({"a": x}, SR)), axis=1))
    assert diff.size > 0.9 * (72000 - 48000 + 139200 - 96000)
    lo, n = lay.fade_lo[0], lay.fade_n[0]
    assert np.any((diff >= lo) & (diff < lo + n))


def test_windows_wav_and_audition_match_the_whole(tmp_path):
    plan, x, patches = patched_plan(2)
    src = R.ArraySource({"a": x}, SR)
    whole = R.render(plan, src)
    lay = R._layout(plan, SR)
    edges = []
    for q in patches:
        for i in (0, 1):
            off = lay.shift[i]
            S, E = round(q.start * SR) - off, round(q.end * SR) - off
            Fi, Fo = round(q.fade_in * SR), round(q.fade_out * SR)
            edges += [S - 1, S, S + 1, S + Fi // 2, S + Fi, E - Fo, E - Fo // 2, E - 1, E, E + 1]
            edges += [round(a * SR) - off + d for a, _ in q.pieces for d in (0, 7, round(q.join * SR) - 1)]
    edges += [lay.fade_lo[0] + d for d in (0, 3, lay.fade_n[0] // 2, lay.fade_n[0] - 1)]
    edges = sorted(e for e in set(edges) if 0 <= e <= lay.length)
    rng = np.random.default_rng(3)
    for _ in range(150):
        k0, k1 = sorted(rng.choice(edges, 2))
        w = R.render(plan, src, t0=k0 / SR, t1=k1 / SR)
        assert w.tobytes() == whole[k0:k1].tobytes(), (k0, k1)
    snip, at = R.audition(plan, src, 0, pre_s=1.5, post_s=1.5)
    K = lay.seam_at[0]
    assert snip.tobytes() == whole[K - 72000: K + 72000].tobytes() and at == 1.5
    # the WAV in blocks that start and end inside patches, fades and piece joins
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    R.render_to_wav(plan, src, a, block_s=0.0137)
    R.render_to_wav(plan, src, b, block_s=30.0)
    assert a.read_bytes() == b.read_bytes()
    with wave.open(str(a)) as w:
        assert (w.getsampwidth(), w.getnchannels(), w.getnframes()) == (3, 2, whole.shape[0])
    back, _ = read_wav(a)
    assert np.max(np.abs(back - whole)) <= 2.0**-24  # 24-bit rounding, nothing else


@pytest.mark.parametrize("seed", range(4))
def test_random_reels_with_patches(seed):
    """Random plans of three clips with random patches on their pause seams
    (some over crossfade material, some in pieces): the render equals the
    reference, and random windows equal the whole."""
    rng = np.random.default_rng(seed + 40)
    plan = random_reel(seed, {"a": FD30, "b": (1001, 30000), "c": (1, 25)}, FD30, 18)
    clips = {c: coded(k + 1, 20 * SR) for k, c in enumerate("abc")}
    by_clip: dict[str, list] = {}
    for m in plan.seams:
        if m.kind != "pause":
            continue
        L, Rr = plan.segments[m.left], plan.segments[m.left + 1]
        lo, hi = round(L.a_in * SR) + 1, round(Rr.a_out * SR) - 1
        for _ in range(int(rng.integers(1, 3))):
            n = int(rng.integers(200, 9000))
            S = int(rng.integers(lo, max(lo + 1, hi - n)))
            E = min(S + n, hi)
            if E - S < 100 or any(S < e and b < E for b, e in by_clip.get(L.clip_id, [])):
                continue
            fi, fo = int(rng.integers(0, (E - S) // 3)), int(rng.integers(0, (E - S) // 3))
            C = int(rng.integers(0, 20 * SR - 3 * n)) if rng.random() < 0.5 else S + n + 500
            if C < E and S < C + 3 * n:
                C = E + 1000
            pieces, J = [], 0
            if E - S > 3000 and rng.random() < 0.5:  # two more pieces, from further on
                J = int(rng.integers(1, 300))
                a1 = S + fi + int(rng.integers(J, (E - S - fi - fo) // 3))
                a2 = a1 + J + int(rng.integers(J, (E - S - fi - fo) // 3))
                if a2 + J <= E - fo:
                    pieces = [[s(a1), s(C + 2 * n + 10)], [s(a2), s(C + n + 5)]]
                else:
                    J = 0
            q = P.Patch(L.clip_id, s(S), s(E), s(C), s(fi), s(fo), pieces, s(J))
            if P.problems(plan.segments, plan.seams, plan.fds, plan.seq_fd) == [] and not \
                    P._patch_problems(q, L, Rr):
                m.patches.append(q)
                by_clip.setdefault(L.clip_id, []).append((S, E))
    assert P.problems(plan.segments, plan.seams, plan.fds, plan.seq_fd) == []
    assert sum(len(m.patches) for m in plan.seams) >= 3
    src = R.ArraySource(clips, SR)
    whole = R.render(plan, src)
    plain = P.EditPlan(plan.segments, [P.Seam(**{**m.to_dict(), "patches": []}) for m in plan.seams],
                       plan.fds, plan.seq_fd)
    ref = {c: patched_reference(x, [q for m in plan.seams for q in m.patches if q.clip_id == c], SR)
           for c, x in clips.items()}
    assert whole.tobytes() == R.render(plain, R.ArraySource(ref, SR)).tobytes()
    L = whole.shape[0]
    for _ in range(40):
        k0 = int(rng.integers(0, L))
        k1 = min(L, k0 + int(rng.integers(1, 30000)))
        assert R.render(plan, src, t0=k0 / SR, t1=k1 / SR).tobytes() == whole[k0:k1].tobytes()


def test_equal_power_fades_keep_the_level_of_unrelated_noise():
    """The clip's sound and the tone are unrelated noise: through the fades and
    the joins between pieces the expected power stays put (equal power). An
    equal-gain fade would dip by 3 dB in the middle (shown on the same noise)."""
    ch, n = 48, 12 * SR
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, ch)).astype(np.float32) * 0.1
    F_, J = 4800, 4800
    q = P.Patch("a", s(96000), s(240000), s(360000), s(F_), s(F_),
                [[s(140000), s(420000)], [s(190000), s(500000)]], s(J))
    plan = make_plan([("a", 0, 330), ("a", 340, 20)], {"a": FD30}, FD30, [0.0], [0.0])
    plan.seams[0].patches = [q]
    assert P.problems(plan.segments, plan.seams, plan.fds, plan.seq_fd) == []
    y = R.render(plan, R.ArraySource({"a": x}, SR))[:96000 + 150000].astype(np.float64)
    pw = np.mean(y ** 2, axis=1)  # power per sample, over 48 independent channels
    ref = 0.01
    k = 960  # 20 ms
    lv = [db(np.mean(pw[i:i + k]) / ref) for i in range(96000 - 4800, 240000 + 4800 - k, k // 2)]
    assert max(abs(v) for v in lv) < 0.35, (min(lv), max(lv))
    # the same fades with equal gain (1 - u, u) dip in the middle
    u = (np.arange(F_) + 0.5) / F_
    a, b = x[96000:96000 + F_].astype(np.float64), x[360000:360000 + F_].astype(np.float64)
    mid = np.mean(((1 - u)[:, None] * a + u[:, None] * b)[F_ // 2 - 240: F_ // 2 + 240] ** 2)
    assert db(mid / ref) < -2.7
    fall, rise = fade_gains(F_, 0.0)
    assert np.allclose(fall ** 2 + rise ** 2, 1.0, atol=1e-12)


class CountingSource:
    """A long clip made up on the fly (nothing held), counting every read."""

    def __init__(self, seconds: float, sr: int = SR):
        self.sr, self.channels, self.n = sr, 1, int(seconds * sr)
        self.reads: list[int] = []

    def read(self, clip_id: str, start_s: float, end_s: float) -> np.ndarray:
        a, b = round(start_s * self.sr), round(end_s * self.sr)
        self.reads.append(b - a)
        k = np.arange(a, b)
        return (np.sin(k * 0.01) * 0.1 * ((k >= 0) & (k < self.n))).astype(np.float32)[:, None]


def test_tone_reads_do_not_grow_with_the_clip(tmp_path):
    """Pieces of a 20-minute clip around a patch whose tone lies 30 and 60 s
    away: a window reads that window and the tone for it, nothing more; the
    WAV reads block by block."""
    plan = make_plan([("a", 8970, 120), ("a", 9200, 60)], {"a": FD30}, FD30, [0.0], [0.02])
    q = P.Patch("a", 300.0, 302.0, 330.0, 0.015, 0.015, [[301.0, 360.0]], 0.015)
    plan.seams[0].patches = [q]
    assert P.problems(plan.segments, plan.seams, plan.fds, plan.seq_fd) == []
    src = CountingSource(20 * 60)
    w = R.render(plan, src, t0=1.5, t1=2.2)  # source 300.5-301.2 s
    n = round(0.7 * SR)
    assert w.shape[0] == n and np.any(w != 0)
    assert max(src.reads) <= n and sum(src.reads) <= n + round(0.515 * SR) + round(0.2 * SR)
    src.reads.clear()
    R.render_to_wav(plan, src, tmp_path / "x.wav", block_s=0.5)
    assert max(src.reads) <= SR // 2


# --------------------------------------------------------------------------
# The plan
# --------------------------------------------------------------------------
def test_problems_find_bad_patches():
    plan, _, patches = patched_plan()
    segs, fds = plan.segments, plan.fds

    def bad(*qs, params=None, kind="pause"):
        seams = [P.Seam(**{**plan.seams[0].to_dict(), "patches": list(qs), "kind": kind})]
        return " | ".join(P.problems(segs, seams, fds, FD30, params))

    ok = patches[0]
    assert bad(ok) == ""
    assert "room tone in a plan without room tone" in bad(ok, params=P.PlanParams(room_tone=False))
    assert bad(ok, params=P.PlanParams()) == ""
    assert "junction" in bad(ok, kind="junction")
    assert "not the seam's" in bad(P.Patch("b", ok.start, ok.end, ok.tone, 0.01, 0.01))
    assert "outside the seam's pieces" in bad(P.Patch("a", 9.9, 10.5, 12.0, 0.01, 0.01))
    assert "do not fit" in bad(P.Patch("a", 1.0, 1.02, 12.0, 0.015, 0.015))
    assert "empty stretch" in bad(P.Patch("a", 1.0, 1.0, 12.0, 0.0, 0.0))
    assert "overlaps the stretch" in bad(P.Patch("a", 1.0, 1.5, 1.2, 0.01, 0.01))
    assert "before the clip's start" in bad(P.Patch("a", 1.0, 1.5, -0.1, 0.01, 0.01))
    assert "patches overlap" in bad(ok, P.Patch("a", ok.end - 0.1, ok.end + 0.2, 15.0, 0.01, 0.01))
    assert "loop" in bad(P.Patch("a", 2.0, 2.9, 13.0, 0.01, 0.01, [[2.3, 13.1]], 0.015))
    assert "follow one another" in bad(P.Patch("a", 2.0, 2.9, 13.0, 0.01, 0.01, [[2.5, 14.0], [2.4, 15.0]],
                                               0.015))
    assert "follow one another" in bad(P.Patch("a", 2.0, 2.9, 13.0, 0.05, 0.01, [[2.03, 14.0]], 0.015))
    assert "follow one another" in bad(P.Patch("a", 2.0, 2.9, 13.0, 0.01, 0.05, [[2.84, 14.0]], 0.015))


def test_patches_survive_to_dict_and_back():
    plan, _, _ = patched_plan()
    d = plan.to_dict()
    json.dumps(d)
    seams = [P.Seam(**m) for m in d["seams"]]
    assert seams == plan.seams and all(isinstance(q, P.Patch) for q in seams[0].patches)
    assert seams[0].patches[1].tone_spans() == plan.seams[0].patches[1].tone_spans()


def test_tone_spans():
    q = P.Patch("a", 2.0, 3.0, 10.0, 0.01, 0.01, [[2.3, 20.0], [2.6, 30.0]], 0.02)
    assert np.allclose(q.tone_spans(), [(10.0, 10.32), (20.0, 20.32), (30.0, 30.4)], rtol=0, atol=1e-12)
    assert P.Patch("a", 2.0, 3.0, 10.0, 0.01, 0.01).tone_spans() == [(10.0, 11.0)]


def test_plan_params_turn_room_tone_off_for_the_clips_own_sound():
    ps = PlanSettings()
    assert planning.plan_params(ps).room_tone is True
    assert planning.plan_params(ps, subframe_audio=True).room_tone is True
    assert planning.plan_params(ps, subframe_audio=False).room_tone is False
    assert P.PlanParams().room_tone is True


# --------------------------------------------------------------------------
# The planner
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def talk(seed: int, room: float):
    tk = talk_scene(seed, room)
    return tk, F.analyze(tk.scene.x, tk.scene.sr)


def plan_of(tk, f, p, prm=None, adjust=None):
    prm = prm or P.PlanParams()
    cp = PL.plan_clip(p, f, prm, fd=FD30, audio=tk.scene.x, adjust=adjust)
    assert P.problems(cp.segments, cp.seams, {p.id: FD30}, FD30, prm) == []
    return cp


def as_played(cp, p, x, sr) -> np.ndarray:
    """A clip's sound (n,) or (n, ch) as the plan plays it (its patches applied), in source time."""
    a = x if x.ndim == 2 else x[:, None]
    lay = R._layout(P.EditPlan(cp.segments, cp.seams, {p.id: FD30}, FD30), sr)
    return R._read(R.ArraySource({p.id: a}, sr), p.id, 0, a.shape[0], sr, lay).astype(np.float64)


def patches_of(cp):
    return [(m, q) for m in cp.seams for q in m.patches]


@pytest.mark.parametrize("room", [-65.0, -50.0])
def test_room_tone_replaces_breaths_and_nothing_else(room):
    """Per patch, from the scene's separate speech and room stems: the stretch
    held a breath (6 dB or more over the room inside it); as played, nothing
    of it is left (the speech stem's patched interior is 40 dB under the room,
    any 20 ms of the whole stretch, fades included, 6 dB under it), no word
    is touched, the tone holds nothing but room tone, and the stretch plays at
    the room's own level there (within 2 dB)."""
    n = 0
    for seed in (100, 101, 102, 103, 104):
        tk, f = talk(seed, room)
        sc, sr = tk.scene, tk.scene.sr
        p = talk_project(tk, seed=seed)
        cp = plan_of(tk, f, p)
        a = audit_plan(tk, p, cp.segments, cp.seams, set())
        assert a.clipped == [] and a.leaks == [] and a.breath_in == [] and a.breath_unflagged == []
        assert a.patched_words == [] and a.unclean_tone == []
        fg, xx = as_played(cp, p, sc.speech, sr)[:, 0], as_played(cp, p, sc.x, sr)[:, 0]
        w = int(0.02 * sr)
        for m, q in patches_of(cp):
            n += 1
            assert "room_tone" in m.flags
            assert "short_pause" not in m.flags or m.pause < 0.5 * m.target_pause
            S, E = round(q.start * sr), round(q.end * sr)
            i0, i1 = S + round(q.fade_in * sr), E - round(q.fade_out * sr)
            room_p = power(sc.noise[S:E])
            assert db(power(sc.speech[i0:i1]) / room_p) >= 6.0, (seed, m.key)
            assert db(power(fg[i0:i1]) / room_p) < -40.0, (seed, m.key)
            assert max(db(power(fg[j:j + w]) / room_p) for j in range(S, E - w + 1, w // 2)) < -6.0
            assert abs(db(power(xx[i0:i1]) / power(sc.noise[i0:i1]))) < 2.0, (seed, m.key)
    assert n >= 8


def octave_db(y: np.ndarray, sr: int) -> np.ndarray:
    n = 512
    w = np.hanning(n)
    S = np.mean([np.abs(np.fft.rfft(y[i:i + n] * w)) ** 2 for i in range(0, len(y) - n + 1, n // 2)], axis=0)
    f = np.fft.rfftfreq(n, 1 / sr)
    return np.array([db(S[(f >= c / 2 ** 0.5) & (f < c * 2 ** 0.5)].sum()) for c in (250, 500, 1000, 2000, 4000)])


def test_tone_matches_the_room_in_level_and_colour():
    """Octave bands 250 Hz-4 kHz of each patch's interior as played against
    the room tone that was there (the scene's room stem): no band is off by
    more than 3 dB in any patch of 0.25 s or more, and over all patches the
    bands are off by less than 0.5 dB on average (no tilt)."""
    diffs = []
    for seed in (100, 101, 102, 103, 104, 105):
        tk, f = talk(seed, -55.0)
        sc, sr = tk.scene, tk.scene.sr
        p = talk_project(tk, seed=seed)
        cp = plan_of(tk, f, p)
        xx = as_played(cp, p, sc.x, sr)[:, 0]
        for _, q in patches_of(cp):
            i0, i1 = round((q.start + q.fade_in) * sr), round((q.end - q.fade_out) * sr)
            if i1 - i0 < 0.25 * sr:
                continue
            d = octave_db(xx[i0:i1], sr) - octave_db(sc.noise[i0:i1].astype(np.float64), sr)
            assert np.all(np.abs(d) < 3.0), (seed, q, d)
            diffs.append(d)
    assert len(diffs) >= 6
    assert np.all(np.abs(np.mean(diffs, axis=0)) < 0.5), np.mean(diffs, axis=0)


@pytest.mark.parametrize("room", [-65.0, -50.0])
def test_patch_edges_neither_step_nor_bump(room):
    """In the render: the largest sample-to-sample step inside a patch's fades
    is no larger than 1.5 x the largest one in the 50 ms outside them on
    either side, and the 30 ms around each fade's middle stays within 3 dB
    of the room alone there (fades with nothing but room tone on both
    sides)."""
    checked = 0
    for seed in range(100, 108):
        tk, f = talk(seed, room)
        sc, sr = tk.scene, tk.scene.sr
        p = talk_project(tk, seed=seed)
        cp = plan_of(tk, f, p)
        plan = P.EditPlan(cp.segments, cp.seams, {p.id: FD30}, FD30)
        y = R.render(plan, R.ArraySource({p.id: sc.x}, sr))[:, 0].astype(np.float64)
        plain = P.EditPlan(cp.segments, [P.Seam(**{**m.to_dict(), "patches": []}) for m in cp.seams],
                           {p.id: FD30}, FD30)
        yn = R.render(plain, R.ArraySource({p.id: sc.noise}, sr))[:, 0].astype(np.float64)
        lay = R._layout(plan, sr)
        d = np.abs(np.diff(y))
        k50, h15 = int(0.05 * sr), int(0.015 * sr)

        def room_only(a, b):  # nothing but room tone there (no speech, no breath)
            return db(power(y[a:b]) / power(yn[a:b])) < 1.0

        for m, q in patches_of(cp):
            for i in (m.left, m.left + 1):
                S, E = round(q.start * sr) - lay.shift[i], round(q.end * sr) - lay.shift[i]
                Fi, Fo = round(q.fade_in * sr), round(q.fade_out * sr)
                for a, b in ((S, S + Fi), (E - Fo, E)):
                    if a - k50 < lay.start[i] or b + k50 > lay.end[i]:
                        continue  # not heard here, or too close to the cut
                    if not (room_only(a - k50, a - 1) and room_only(b + 1, b + k50)):
                        continue  # a word or a breath next to it
                    checked += 1
                    around = max(d[a - k50:a - 1].max(), d[b + 1:b + k50].max())
                    assert d[a - 1:b + 1].max() <= 1.5 * around, (seed, m.key, a, b)
                    c = (a + b) // 2
                    assert abs(db(power(y[c - h15:c + h15]) / power(yn[c - h15:c + h15]))) < 3.0, (seed, m.key)
    assert checked >= 10


def short_talk(seed: int) -> Talk:
    """1.2-1.4 s: a word, 50 ms, an inhale of 0.35 s, 40 ms, a word: no room
    tone anywhere but right next to the sound."""
    b = SceneBuilder(sr=16000, seed=seed)
    k0 = len(b.events)
    s0, e0 = b.word(0.08, level_db=-16.0, n_syl=2, f0=140.0)
    ev0 = [ev for ev in b.events[k0:] if ev.kind in ("syllable", "fricative", "burst")]
    br = b.breath(e0 + 0.05, 0.35, level_db=-33.0)
    k1 = len(b.events)
    s1, e1 = b.word(e0 + 0.44, level_db=-16.0, n_syl=2, f0=140.0)
    ev1 = [ev for ev in b.events[k1:] if ev.kind in ("syllable", "fricative", "burst")]
    sc = b.render(e1 + 0.08, room_db=-55.0)
    ws = [TalkWord(" a.", s0, e0, *_word_span(sc, ev0), "sentence"),
          TalkWord(" b.", s1, e1, *_word_span(sc, ev1), "sentence")]
    return Talk(sc, ws, [br], [])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_quiet_stretch_no_patch(seed):
    """A very short clip whose only quiet lies right next to the sound: asked
    for a long pause, the seam finds no room tone, says why, and is cut
    exactly as without room tone."""
    tk = short_talk(seed)
    f = F.analyze(tk.scene.x, tk.scene.sr)
    p = talk_project(tk, seed=seed, cut_params=CutParams(speech_min_silence_ms=200, pad_ms=60))
    base = plan_of(tk, f, p)
    assert len(base.seams) == 1
    adj = {base.seams[0].key: P.SeamAdjust(pause=0.45)}
    on = plan_of(tk, f, p, adjust=adj)
    off = plan_of(tk, f, p, P.PlanParams(room_tone=False), adjust=adj)
    m = on.seams[0]
    assert m.patches == [] and "no_room_tone" in m.flags and "room_tone" not in m.flags
    assert [s.to_dict() for s in on.segments] == [s.to_dict() for s in off.segments]
    assert m.pause == off.seams[0].pause and m.xfade == off.seams[0].xfade
    ev = PL.explain_seam(p, f, P.PlanParams(), m.key, fd=FD30, audio=tk.scene.x, adjust=adj)
    assert ev["room_tone"]["reason"].startswith("no stretch of room tone")


def test_room_tone_level_changes_halfway():
    """The room gets 10 dB louder halfway through (inside a word): each patch
    takes its tone from its own side and plays at the room's level there."""
    n = 0
    for seed in (100, 101, 102):
        tk0, _ = talk(seed, -62.0)
        sc, sr = tk0.scene, tk0.scene.sr
        mid = sc.x.size / sr / 2
        w = min(tk0.words, key=lambda w: abs(0.5 * (w.a0 + w.a1) - mid))
        t_step = 0.5 * (w.a0 + w.a1)
        g = np.where(np.arange(sc.x.size) / sr < t_step, 1.0, 10 ** 0.5)
        noise = sc.noise * g
        tk = Talk(Scene(sr, sc.speech + noise, sc.speech, noise, sc.fg_pow, sc.floor_pow * g ** 2, sc.events),
                  tk0.words, tk0.breaths, tk0.clicks)
        f = F.analyze(tk.scene.x, sr)
        p = talk_project(tk, seed=seed)
        cp = plan_of(tk, f, p)
        a = audit_plan(tk, p, cp.segments, cp.seams, set())
        assert a.patched_words == [] and a.unclean_tone == [] and a.clipped == []
        xx = as_played(cp, p, tk.scene.x, sr)[:, 0]
        for _, q in patches_of(cp):
            n += 1
            assert all(t1 <= t_step if q.start < t_step else t0 >= t_step for t0, t1 in q.tone_spans()), \
                (seed, q, t_step)
            i0, i1 = round((q.start + q.fade_in) * sr), round((q.end - q.fade_out) * sr)
            assert abs(db(power(xx[i0:i1]) / power(noise[i0:i1]))) < 2.0
    assert n >= 4


def test_stereo_each_channel_gets_its_own_room_tone():
    """Planned on one channel, played on two with different room tone: in
    each channel the breath is gone and the stretch plays at that channel's
    room level."""
    n = 0
    for seed in (100, 101):
        tk, f = talk(seed, -55.0)
        sc, sr = tk.scene, tk.scene.sr
        n2 = sc.noise[::-1].copy()  # other room tone, same level and colour
        x2 = np.stack([sc.x, 0.8 * sc.speech + n2], axis=1)
        fg2 = np.stack([sc.speech, 0.8 * sc.speech], axis=1)
        p = talk_project(tk, seed=seed)
        cp = plan_of(tk, f, p)
        xx, fg = as_played(cp, p, x2, sr), as_played(cp, p, fg2, sr)
        for _, q in patches_of(cp):
            n += 1
            i0, i1 = round((q.start + q.fade_in) * sr), round((q.end - q.fade_out) * sr)
            for c, nz in enumerate((sc.noise, n2)):
                assert abs(db(power(xx[i0:i1, c]) / power(nz[i0:i1]))) < 2.0
                assert db(power(fg[i0:i1, c]) / power(nz[i0:i1])) < -40.0
            assert not np.array_equal(xx[i0:i1, 0], xx[i0:i1, 1])
    assert n >= 3


@lru_cache(maxsize=None)
def close(seed: int, room: float):
    tk = close_breath_talk(seed, room)
    return tk, F.analyze(tk.scene.x, tk.scene.sr)


@pytest.mark.parametrize("seed", [0, 1])
def test_a_user_pause_longer_than_the_quiet_is_reached_with_room_tone(seed):
    """Pauses of 0.2-0.3 s of quiet next to a breath of 0.3-0.45 s, asked to
    be 0.6 s: with room tone each comes within 45 ms of it; without, they stay
    short (the breaths are removed)."""
    tk, f = close(seed, -55.0)
    p = talk_project(tk, seed=seed)
    base = plan_of(tk, f, p)
    adj = {m.key: P.SeamAdjust(pause=0.6) for m in base.seams if m.target_pause >= 0.3}
    assert len(adj) >= 6
    on = plan_of(tk, f, p, adjust=adj)
    off = plan_of(tk, f, p, P.PlanParams(room_tone=False), adjust=adj)
    for pl in (on, off):
        a = audit_plan(tk, p, pl.segments, pl.seams, set())
        assert a.clipped == [] and a.breath_in == [] and a.breath_unflagged == [] and a.patched_words == []
    for m in on.seams:
        if m.key in adj:
            assert abs(m.pause - 0.6) < 0.045 and "room_tone" in m.flags and "adjusted" in m.flags, m
    assert sum(m.pause < 0.45 for m in off.seams if m.key in adj) >= len(adj) - 1


def test_breaths_kept_are_never_replaced():
    """breaths="keep" in the reel: no room tone. A seam told to keep its
    breaths in a reel that removes them keeps what keep mode keeps (the inhale
    into the right speech, heard as it is, never replaced); whatever else room
    tone replaced there stays replaced, so its pause is not shorter and nothing
    more is removed than without the choice; nothing changes elsewhere."""
    tk, f = talk(101, -55.0)
    p = talk_project(tk, seed=101)
    keep = plan_of(tk, f, p, P.PlanParams(breaths="keep"))
    assert not any(m.patches or "room_tone" in m.flags or "no_room_tone" in m.flags for m in keep.seams)
    base = plan_of(tk, f, p)
    patched = [m for m in base.seams if m.patches]
    assert len(patched) >= 3
    all_patches = lambda pl: [q for m in pl.seams for q in m.patches]  # noqa: E731
    inhales = [ev for ev in tk.breaths if not ev.meta.get("exhale")]
    n_kept = n_tone = 0
    for m in patched:
        adj = plan_of(tk, f, p, adjust={m.key: P.SeamAdjust(breaths="keep")})
        for a, b in zip(base.seams, adj.seams):
            if a.key != m.key:
                assert a.patches == b.patches and a.to_dict() == b.to_dict()
                continue
            assert "adjusted" in b.flags
            assert b.pause >= a.pause - 1e-9 and b.removed_s <= a.removed_s + 1e-9, (a, b)
            L, R = adj.segments[a.left], adj.segments[a.left + 1]
            mine = [ev for ev in inhales if L.src_end - 0.05 <= ev.start and ev.end <= R.src_start + 0.3]
            for ev in mine:
                sp = tk.audible(ev, 3.0)
                assert synth_heard(sp, adj.segments, all_patches(adj)) >= synth_heard(sp, keep.segments,
                                                                                    all_patches(keep)) - 1e-9
            n_kept += "breath_kept" in b.flags
            if not mine:  # nothing for it to keep: as without the choice
                n_tone += 1
                assert b.patches == a.patches and b.pause == a.pause
    assert n_kept >= 2 and n_tone >= 1


def test_both_subframe_settings():
    """subframe_audio=False (sound joins on picture frames) plans room tone
    just as well when asked to; the app's plan for the clips' own sound
    (planning.plan_params) asks for none."""
    tk, f = talk(101, -55.0)
    p = talk_project(tk, seed=101)
    on = plan_of(tk, f, p, P.PlanParams(subframe_audio=False))
    assert any(m.patches for m in on.seams)
    assert all(abs(m.delta) < 1e-9 for m in on.seams)
    a = audit_plan(tk, p, on.segments, on.seams, set())
    assert a.clipped == [] and a.patched_words == [] and a.unclean_tone == []
    off = plan_of(tk, f, p, planning.plan_params(PlanSettings(), subframe_audio=False))
    assert not any(m.patches or "room_tone" in m.flags or "no_room_tone" in m.flags for m in off.seams)
    rendered = plan_of(tk, f, p, planning.plan_params(PlanSettings(), subframe_audio=True))
    assert any(m.patches for m in rendered.seams)


def test_replanning_gives_the_same_patches():
    """The same patches after re-planning: with the clip's analysis memo warm
    or cold (a fresh analysis), after an adjustment of another seam, and in a
    reel after a change in another clip."""
    tk, f = talk(102, -55.0)
    p = talk_project(tk, seed=102)
    a = plan_of(tk, f, p)
    ref = [m.to_dict() for m in a.seams]
    assert any(m["patches"] for m in ref)
    assert [m.to_dict() for m in plan_of(tk, f, p).seams] == ref
    f2 = F.analyze(tk.scene.x, tk.scene.sr)  # a new analysis object: nothing memoised for it
    assert [m.to_dict() for m in plan_of(tk, f2, p).seams] == ref
    other = next(m for m in a.seams if not m.patches)
    b = plan_of(tk, f, p, adjust={other.key: P.SeamAdjust(pause=other.pause + 0.1)})
    for x, y in zip(a.seams, b.seams):
        if x.key != other.key:
            assert x.patches == y.patches
    tk2, f3 = talk(103, -55.0)
    p2 = talk_project(tk2, seed=103, clip_id="clip2")
    ins = [PL.ClipInput(p, f, FD30, None, tk.scene.x), PL.ClipInput(p2, f3, FD30, None, tk2.scene.x)]
    r1 = PL.plan_reel(ins, P.PlanParams())
    p2b = talk_project(tk2, seed=103, clip_id="clip2", removed={5, 6})
    r2 = PL.plan_reel([ins[0], PL.ClipInput(p2b, f3, FD30, None, tk2.scene.x)], P.PlanParams())
    mine = [m for m in r1.seams if r1.segments[m.left].clip_id == p.id and m.kind != "junction"]
    mine2 = [m for m in r2.seams if r2.segments[m.left].clip_id == p.id and m.kind != "junction"]
    assert [m.patches for m in mine] == [m.patches for m in mine2] == [m.patches for m in a.seams]


def test_explain_seam_says_what_room_tone_did():
    tk, f = talk(101, -55.0)
    p = talk_project(tk, seed=101)
    cp = plan_of(tk, f, p)
    m = next(m for m in cp.seams if m.patches)
    ev = PL.explain_seam(p, f, P.PlanParams(), m.key, fd=FD30, audio=tk.scene.x)
    rt = ev["room_tone"]
    assert rt["pause"] > rt["base_pause"] and rt["replaced"] and len(rt["patches"]) == len(m.patches)
    assert ev["chosen"]["patches"] == [[q.start, q.end, q.tone, q.fade_in, q.fade_out] for q in m.patches]
    json.dumps(ev)


def test_no_word_ending_is_replaced():
    """Word endings that look like breaths (aspirated, devoiced, whispered)
    and pauses asked to be long enough that room tone is used: no patch
    reaches into a word or its ending."""
    from tests.test_engine_word_endings import ENDINGS, project as ending_project, scene as ending_scene

    n = 0
    for kind in ENDINGS:
        for seed in range(3):
            es, f = ending_scene(kind, seed, -60.0)
            p = ending_project(es, regions_cover_endings=False, give_regions=True)
            base = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=es.scene.x)
            adj = {m.key: P.SeamAdjust(pause=1.2) for m in base.seams}
            for pl in (base, PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=es.scene.x, adjust=adj)):
                assert P.problems(pl.segments, pl.seams, {p.id: FD30}, FD30, P.PlanParams()) == []
                spans = [(s, e) for s, e in es.words] + [sp for ev in es.endings
                                                          if (sp := audible_span(es.scene, ev, 0.0)) is not None]
                for m, q in patches_of(pl):
                    n += 1
                    for a, b in spans:
                        assert q.end <= a or q.start >= b, (kind, seed, m.key, q, (a, b))
    assert n >= 10


def test_heard_counts_only_what_room_tone_leaves():
    seg = SimpleNamespace(a_in=0.0, a_out=10.0)
    q = P.Patch("a", 2.0, 3.0, 5.0, 0.1, 0.2)
    from tests.engine_synth import heard
    assert heard((1.0, 4.0), [seg]) == pytest.approx(3.0)
    assert heard((1.0, 4.0), [seg], [q]) == pytest.approx(3.0 - 0.7)
    assert heard((2.2, 2.6), [seg], [q]) == 0.0


def stuck_talk(seed: int):
    tk = close_breath_talk(seed, -55.0, lead_gap_s=(0.0, 0.02), trail_gap_s=(0.0, 0.04), stuck_s=(0.01, 0.03))
    return tk, F.analyze(tk.scene.x, tk.scene.sr)


def test_a_breath_stuck_to_the_word_that_a_seam_removes_is_replaced():
    """An inhale running into the word hides the word's start: a seam told to
    remove it keeps the cut and the pause it had with the breath, and room tone
    takes the place of the breath's sound up to the word (into the word no
    further than the breath itself reaches: what it hid is lost either way).
    Without room tone it is cut at the transition, the pause losing the
    breath's time, and a pause left short says so."""
    n = 0
    for seed in (0, 1):
        tk, f = stuck_talk(seed)
        p = talk_project(tk, seed=seed)
        base = plan_of(tk, f, p)
        for m in base.seams:
            if "breath_kept" not in m.flags:
                continue
            n += 1
            adj = {m.key: P.SeamAdjust(breaths="remove")}
            on = plan_of(tk, f, p, adjust=adj)
            m1 = next(x for x in on.seams if x.key == m.key)
            assert m1.patches and {"room_tone", "adjusted"} <= set(m1.flags) and "breath_kept" not in m1.flags
            assert (on.segments[m.left].a_out, on.segments[m.left + 1].a_in, m1.delta, m1.xfade, m1.pause,
                    m1.removed_s) == (base.segments[m.left].a_out, base.segments[m.left + 1].a_in, m.delta,
                                      m.xfade, m.pause, m.removed_s)
            a = audit_plan(tk, p, on.segments, on.seams, set())
            assert a.clipped == [] and a.unclean_tone == []
            for i, _, a0, _, key, ov in a.patched_words:
                ev = min(tk.breaths, key=lambda e: abs(e.end - a0))
                assert key == m.key and ov <= ev.end - a0 + 1e-3, (seed, m.key, ov, ev.end - a0)
            off = plan_of(tk, f, p, P.PlanParams(room_tone=False), adjust=adj)
            m0 = next(x for x in off.seams if x.key == m.key)
            assert m0.patches == [] and off.segments[m.left + 1].a_in > base.segments[m.left + 1].a_in + 0.1
            assert m0.pause >= 0.5 * m0.target_pause or "short_pause" in m0.flags
    assert n >= 2


def test_a_stuck_breath_without_room_tone_for_it_says_so(monkeypatch):
    """No room tone found to take a removed stuck breath's place: it is cut at
    the transition, as without room tone, and the seam says why (flag
    no_room_tone, the reason in its evidence)."""
    tk, f = stuck_talk(0)
    p = talk_project(tk, seed=0)
    base = plan_of(tk, f, p)
    m = next(x for x in base.seams if "breath_kept" in x.flags)
    adj = {m.key: P.SeamAdjust(breaths="remove")}
    off = plan_of(tk, f, p, P.PlanParams(room_tone=False), adjust=adj)
    monkeypatch.setattr(PL, "_find_tone", lambda *a, **k: (None, [], "no quiet stretch to take it from"))
    res = PL._plan(p, f, P.PlanParams(), FD30, None, None, tk.scene.x, adj, explain=True)
    m1 = next(x for x in res.plan.seams if x.key == m.key)
    assert m1.patches == [] and "no_room_tone" in m1.flags and "adjusted" in m1.flags
    assert res.plan.segments[m.left + 1].a_in == off.segments[m.left + 1].a_in and m1.pause == next(
        x for x in off.seams if x.key == m.key).pause
    why = res.evidence[m.key]["room_tone"]["reason"]
    assert "transition" in why and "no quiet stretch to take it from" in why
