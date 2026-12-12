"""Seam identity, user adjustments and hand-made cuts."""
from functools import lru_cache

import numpy as np
import pytest

from app.engine import features as F
from app.engine import plan as P
from app.engine import planner as PL
from app.models import CutRegion, CutSource
from tests.engine_synth import audit_plan, talk_project, talk_scene

FD30 = (1, 30)
SQ = 1 / 30
REMOVED = frozenset({9, 10, 21, 33, 34, 35})


@lru_cache(maxsize=None)
def scene(seed=1, room=-60.0):
    tk = talk_scene(seed, room)
    return tk, F.analyze(tk.scene.x, tk.scene.sr)


def project(seed=1, removed=REMOVED, **kw):
    tk, f = scene(seed)
    return tk, f, talk_project(tk, removed=set(removed), seed=seed, **kw)


def plan(p, f, tk, params=None, adjust=None, explain=False):
    if explain:
        return PL._plan(p, f, params or P.PlanParams(), FD30, None, None, tk.scene.x, adjust, explain=True)
    return PL.plan_clip(p, f, params or P.PlanParams(), fd=FD30, audio=tk.scene.x, adjust=adjust)


def ok(pl, p, params=None):
    assert P.problems(pl.segments, pl.seams, {p.id: FD30}, FD30, params or P.PlanParams()) == []


def pick(pl, ev=None, need_gap=0.3):
    """A pause seam between speech on both sides with some removed material."""
    for m in pl.seams:
        L, R = pl.segments[m.left], pl.segments[m.left + 1]
        if m.kind == "pause" and "nonspeech" not in m.flags and R.a_in - L.a_out > need_gap \
                and m.left > 0 and m.left + 2 < len(pl.segments):
            if ev is None or not ev[m.key]["room_limited"]:
                return m
    raise AssertionError("no suitable seam")


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------
def test_keys_unique_and_stable_across_settings():
    tk, f, p = project()
    variants = [P.PlanParams(feel=fe) for fe in P.Feel] + [
        P.PlanParams(breaths="keep"), P.PlanParams(subframe_audio=False), P.PlanParams(max_delta_frames=0.25),
        P.PlanParams(tail_share=0.3, quiet_db=6.0)]
    keys = None
    for prm in variants:
        pl = plan(p, f, tk, prm)
        ok(pl, p, prm)
        k = [m.key for m in pl.seams]
        assert len(set(k)) == len(k)
        assert keys is None or k == keys
        keys = k
    # the key is the removed region as given
    cuts = {(round(c.start, 3), round(c.end, 3)) for c in p.cuts}
    assert any(tuple(round(int(x) / 1000, 3) for x in k.split(":")[1].split("-")) in cuts for k in keys)


# ---------------------------------------------------------------------------
# Adjustments
# ---------------------------------------------------------------------------
def test_pause_adjustment():
    tk, f, p = project()
    res = plan(p, f, tk, explain=True)
    base = res.plan
    m = pick(base, res.evidence)
    want = round(0.6 * m.pause, 3)
    adj = {m.key: P.SeamAdjust(pause=want)}
    pl = plan(p, f, tk, adjust=adj)
    ok(pl, p)
    m2 = next(x for x in pl.seams if x.key == m.key)
    assert "adjusted" in m2.flags
    assert m2.target_pause == pytest.approx(want)
    assert abs(m2.pause - want) <= 1.5 * SQ
    # the pause measured on the true words
    a = audit_plan(tk, p, pl.segments, pl.seams, set(REMOVED))
    meas = next(v for s, v in a.pauses if s.key == m.key)
    assert abs(meas - want) <= 1.5 * SQ + 0.025
    assert a.clipped == [] and a.leaks == [] and a.breath_in == []
    # other seams: their own source positions are unchanged
    for k, (s0, s1) in enumerate(zip(base.segments, pl.segments)):
        if k not in (m.left, m.left + 1):
            assert (s0.a_in, s0.a_out) == (s1.a_in, s1.a_out)
    assert base.segments[m.left].a_in == pl.segments[m.left].a_in
    assert base.segments[m.left + 1].a_out == pytest.approx(pl.segments[m.left + 1].a_out, abs=1e-9)
    assert pl.stats["unused_adjust"] == []


@pytest.mark.parametrize("frames", [2, -2, 5])
def test_left_frames(frames):
    tk, f, p = project()
    base = plan(p, f, tk)
    m = pick(base)
    pl = plan(p, f, tk, adjust={m.key: P.SeamAdjust(left_frames=frames)})
    ok(pl, p)
    L0, L1 = base.segments[m.left], pl.segments[m.left]
    assert L1.n == L0.n + frames and L1.v_in == L0.v_in
    assert L1.a_out - L0.a_out == pytest.approx(frames * SQ, abs=1e-9)
    m1 = next(x for x in pl.seams if x.key == m.key)
    assert "adjusted" in m1.flags
    for k, (s0, s1) in enumerate(zip(base.segments, pl.segments)):
        if k != m.left:
            assert s0 == s1


@pytest.mark.parametrize("frames", [2, -2, -4])
def test_right_frames(frames):
    tk, f, p = project()
    base = plan(p, f, tk)
    m = pick(base)
    pl = plan(p, f, tk, adjust={m.key: P.SeamAdjust(right_frames=frames)})
    ok(pl, p)
    R0, R1 = base.segments[m.left + 1], pl.segments[m.left + 1]
    assert R1.v_in == R0.v_in + frames
    assert R1.a_in - R0.a_in == pytest.approx(frames * SQ, abs=1e-9)
    assert R1.a_out == pytest.approx(R0.a_out, abs=1e-9)  # its end stays
    for k, (s0, s1) in enumerate(zip(base.segments, pl.segments)):
        if k != m.left + 1:
            assert s0 == s1


def test_breaths_adjustment_keeps_one_seams_inhale():
    """breaths="keep" on one seam keeps the inhale before its right speech; no other seam changes."""
    for seed in (0, 1, 2, 3):
        tk, f, p = project(seed)
        res = plan(p, f, tk, explain=True)
        base = res.plan
        for m in base.seams:
            st = res.evidence[m.key].get("stages") or {}
            right = st.get("right") or []
            if m.kind == "pause" and len(right) > 1 and right[1]["kept"] and right[1]["kept"][-1][2] == "breath" \
                    and "breath_kept" not in m.flags:
                pl = plan(p, f, tk, adjust={m.key: P.SeamAdjust(breaths="keep")})
                ok(pl, p)
                m1 = next(x for x in pl.seams if x.key == m.key)
                assert "breath_kept" in m1.flags and "adjusted" in m1.flags
                br = right[1]["kept"][-1]
                assert pl.segments[m.left + 1].a_in <= br[0] + 1e-6
                for k, (s0, s1) in enumerate(zip(base.segments, pl.segments)):
                    if k not in (m.left, m.left + 1):
                        assert s0 == s1
                return
    pytest.fail("no seam with a removable inhale in the test scenes")


def test_unknown_adjustments_are_reported():
    tk, f, p = project()
    base = plan(p, f, tk)
    pl = plan(p, f, tk, adjust={"gone:1-2": P.SeamAdjust(pause=1.0), base.seams[2].key: P.SeamAdjust()})
    assert pl.stats["unused_adjust"] == ["gone:1-2"]
    assert pl.segments == base.segments
    assert "adjusted" not in pl.seams[2].flags  # an empty adjustment changes nothing


def test_adjustments_survive_a_change_of_feel():
    tk, f, p = project()
    m = pick(plan(p, f, tk))
    adj = {m.key: P.SeamAdjust(left_frames=3)}
    for fe in P.Feel:
        prm = P.PlanParams(feel=fe)
        base = plan(p, f, tk, prm)
        pl = plan(p, f, tk, prm, adjust=adj)
        ok(pl, p, prm)
        L0 = next(s for s in base.segments if s.src_end == base.segments[m.left].src_end)
        assert pl.segments[m.left].n == L0.n + 3
        assert pl.stats["unused_adjust"] == []


def test_clamps_against_neighbours_and_edges():
    tk, f, p = project()
    base = plan(p, f, tk)
    for m in base.seams:
        for adj in (P.SeamAdjust(left_frames=500), P.SeamAdjust(right_frames=-500),
                    P.SeamAdjust(left_frames=-500), P.SeamAdjust(right_frames=500),
                    P.SeamAdjust(left_frames=500, right_frames=-500)):
            pl = plan(p, f, tk, adjust={m.key: adj})
            ok(pl, p)
            L, R = pl.segments[m.left], pl.segments[m.left + 1]
            assert L.n >= 1 and R.n >= 1
            assert P.p_out(L, FD30, FD30) <= P.p_in(R, FD30) + 1e-9
            assert P.p_in(pl.segments[0], FD30) >= 0.0
            last = pl.segments[-1]
            assert P.p_out(last, FD30, FD30) <= p.duration + 1e-9


def test_clamp_against_a_tiny_neighbour():
    """A single kept word between two removed ones: moving the edges around it
    never empties it or makes it overlap."""
    tk, f, p = project(removed=set())
    w = tk.words[21]
    mid = 0.5 * (w.a0 + w.a1)
    c1 = CutRegion(id="a", start=round(tk.words[19].a1 + 0.02, 3), end=round(mid - 0.05, 3))
    c2 = CutRegion(id="b", start=round(mid + 0.05, 3), end=round(tk.words[23].a0 - 0.02, 3))
    p.cuts = sorted([c for c in p.cuts if c.end < c1.start - 0.1 or c.start > c2.end + 0.1] + [c1, c2],
                    key=lambda c: c.start)
    base = plan(p, f, tk)
    ok(base, p)
    k = next(i for i, s in enumerate(base.segments) if abs(s.src_start - c1.end) < 1e-6)
    tiny = base.segments[k]
    assert tiny.n <= 4
    assert "choppy" in next(m for m in base.seams if m.left == k).flags
    before = next(m for m in base.seams if m.left == k - 1)
    after = next(m for m in base.seams if m.left == k)
    adj = {before.key: P.SeamAdjust(right_frames=200), after.key: P.SeamAdjust(left_frames=-200)}
    pl = plan(p, f, tk, adjust=adj)
    ok(pl, p)
    t = pl.segments[k]
    assert t.n >= 1
    assert P.p_out(pl.segments[k - 1], FD30, FD30) <= P.p_in(t, FD30) + 1e-9
    assert P.p_out(t, FD30, FD30) <= P.p_in(pl.segments[k + 1], FD30) + 1e-9
    # an edge moved into the word is the user's call: it shows in the score
    assert min(m.score for m in pl.seams if m.key in adj) < 0.6


# ---------------------------------------------------------------------------
# Hand-made cuts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("feel", list(P.Feel))
def test_manual_cut_edges_stay_put(feel):
    tk, f, p = project(removed=set())
    # the user cut out words 12-13 with their own (rough) times, and a pause by hand
    w0, w1 = tk.words[12], tk.words[13]
    u0, u1 = round(w0.a0 - 0.033, 3), round(w1.a1 + 0.041, 3)
    g0, g1 = tk.words[30].a1 + 0.05, tk.words[31].a0 - 0.05
    manual = [CutRegion(id="m1", start=u0, end=u1, source=CutSource.manual),
              CutRegion(id="m2", start=round(g0, 3), end=round(g1, 3), source=CutSource.manual)]
    auto = [c for c in p.cuts if c.end < u0 - 0.2 or c.start > u1 + 0.2]
    auto = [c for c in auto if c.end < g0 - 0.2 or c.start > g1 + 0.2]
    p.cuts = sorted(auto + manual, key=lambda c: c.start)
    prm = P.PlanParams(feel=feel)
    pl = plan(p, f, tk, prm)
    ok(pl, p, prm)
    for c in manual:
        m = next(x for x in pl.seams if x.key == P.cut_key(p.id, c.start, c.end))
        assert "manual" in m.flags
        L, R = pl.segments[m.left], pl.segments[m.left + 1]
        assert abs(L.a_out - c.start) <= 0.5 * SQ + 1e-9
        assert abs(R.a_in - c.end) <= 0.5 * SQ + 1e-9


def test_manual_cut_that_clips_a_word_scores_low():
    tk, f, p = project(removed=set())
    w = tk.words[15]
    c = CutRegion(id="m", start=round(w.a0 + 0.1, 3), end=round(tk.words[16].a1 - 0.05, 3), source=CutSource.manual)
    p.cuts = sorted([x for x in p.cuts if x.end < c.start - 0.2 or x.start > c.end + 0.2] + [c], key=lambda x: x.start)
    pl = plan(p, f, tk)
    ok(pl, p)
    m = next(x for x in pl.seams if x.key == P.cut_key(p.id, c.start, c.end))
    assert "manual" in m.flags
    assert m.score < 0.6
    L = pl.segments[m.left]
    assert abs(L.a_out - c.start) <= 0.5 * SQ + 1e-9  # not "repaired"


def test_seam_count_and_review_stats_with_adjustments():
    tk, f, p = project()
    base = plan(p, f, tk)
    m = pick(base)
    pl = plan(p, f, tk, adjust={m.key: P.SeamAdjust(left_frames=-40)})
    ok(pl, p)
    assert pl.stats["n_review"] == sum(1 for x in pl.seams if x.score < 0.6)
    assert np.isclose(pl.stats["output_s"], sum(s.n for s in pl.segments) * SQ, atol=1e-3)
