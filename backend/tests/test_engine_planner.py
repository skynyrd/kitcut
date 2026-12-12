"""The cut planner (engine/planner.py) against synthetic speech with exact truth.

Each clip is a talk scene (sentences of words with fricative onsets and tails,
word-internal and word-final stops, inhales, exhales and clicks in the
pauses, room tone at three levels). The project gets recogniser-like word
times (true boundaries jittered by up to ±80 ms, in some runs with a
systematic early end), automatic silence cuts made exactly like the app makes
them, and removed words: fillers inside a phrase, a false start and a repeated
take. The plan is then audited against the truth (``engine_synth.audit_plan``).
"""
import time
from functools import lru_cache

import numpy as np
import pytest

from app.engine import features as F
from app.engine import plan as P
from app.engine import planner as PL
from tests.engine_synth import audit_plan, speech_scene, talk_project, talk_scene

FD30 = (1, 30)
ROOMS = (-65.0, -55.0, -45.0)
SEEDS = (0, 1, 2, 3)


@lru_cache(maxsize=None)
def scene(seed: int, room: float):
    tk = talk_scene(seed, room)
    return tk, F.analyze(tk.scene.x, tk.scene.sr)


def removals(tk, seed: int) -> set[int]:
    """Three fillers inside phrases, a false start (the first two words of a
    sentence) and a repeated take (a whole sentence)."""
    rng = np.random.default_rng(seed)
    n = len(tk.words)
    out: set[int] = set()
    cand = [i for i in range(2, n - 2) if tk.words[i - 1].cls == "phrase" and tk.words[i].cls == "phrase"]
    out |= {int(i) for i in rng.choice(cand, 3, replace=False)}
    starts = [i + 1 for i in range(n - 3) if tk.words[i].cls == "sentence"]
    s = int(rng.choice(starts[:-1]))
    out |= {s, s + 1}
    s2 = int(rng.choice([x for x in starts if abs(x - s) > 12] or starts))
    e2 = s2
    while tk.words[e2].cls != "sentence":
        e2 += 1
    out |= set(range(s2, e2 + 1))
    return out


def run(seed, room, *, params=None, bias=0.0, removed=None, **kw):
    tk, f = scene(seed, room)
    rem = removals(tk, seed) if removed is None else removed
    p = talk_project(tk, removed=rem, seed=seed, end_bias_s=bias, **kw)
    prm = params or P.PlanParams()
    res = PL._plan(p, f, prm, FD30, None, None, tk.scene.x, None, explain=True)
    return tk, f, p, rem, res


def no_problems(plan, p, fd=FD30, params=None):
    return P.problems(plan.segments, plan.seams, {p.id: fd}, fd, params or P.PlanParams())


# ---------------------------------------------------------------------------
# Ground truth over seeds and noise floors
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("room", ROOMS)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("bias", [0.0, -0.05])
def test_ground_truth(seed, room, bias):
    tk, f, p, rem, res = run(seed, room, bias=bias)
    plan = res.plan
    assert no_problems(plan, p) == []
    a = audit_plan(tk, p, plan.segments, plan.seams, rem)
    assert a.clipped == [], "kept speech clipped"
    assert a.leaks == [], "removed speech audible"
    assert a.breath_in == [], "a seam point inside a breath"
    assert a.breath_unflagged == [], "a breath survived without breath_kept"
    assert len(plan.seams) >= 8
    # reported pause == the pause measured from the true words
    for m, meas in a.pauses:
        assert abs(meas - m.pause) <= 0.025, (m.key, meas, m.pause)
    # pauses on target wherever the zones had the material
    half = 1.5 * P.frame_s(FD30)
    for m in plan.seams:
        ev = res.evidence[m.key]
        if m.kind != "pause" or set(m.flags) & {"short_pause", "breath_kept", "nonspeech"} or ev["room_limited"]:
            continue
        assert abs(m.pause - m.target_pause) <= half + 1e-9, (m.key, m.pause, m.target_pause)


def test_breaths_go_where_quiet_allows():
    """Over all runs most breaths in the cut gaps are removed; every one kept is flagged."""
    gap = kept = 0
    for room in ROOMS:
        for seed in SEEDS:
            tk, f, p, rem, res = run(seed, room)
            a = audit_plan(tk, p, res.plan.segments, res.plan.seams, rem)
            gap += a.gap_breaths
            kept += a.gap_breaths_kept
            assert a.breath_unflagged == []
    assert gap >= 40
    assert kept <= 0.4 * gap


def test_keep_breaths_keeps_inhales_before_speech():
    """breaths="keep": an inhale directly before the right speech stays (whole),
    and no seam point is inside a breath."""
    prm = P.PlanParams(breaths="keep")
    kept_before = 0
    for seed in SEEDS:
        tk, f, p, rem, res = run(seed, -60.0, params=prm)
        plan = res.plan
        assert no_problems(plan, p, params=prm) == []
        a = audit_plan(tk, p, plan.segments, plan.seams, rem)
        assert a.breath_in == [] and a.clipped == [] and a.leaks == []
        kept_before += a.gap_breaths_kept
    assert kept_before >= 3


@pytest.mark.parametrize("room_tone", [False, True])
def test_feels_scale_the_pauses(room_tone):
    """With room tone more pauses reach the most their source allows (the
    quiet and the breaths in it), whatever the feel: there the medians may
    tie, the pauses as a whole still grow with the feel."""
    out = {}
    for feel in P.Feel:
        prm = P.PlanParams(feel=feel, room_tone=room_tone)
        tk, f, p, rem, res = run(1, -60.0, params=prm)
        assert no_problems(res.plan, p, params=prm) == []
        a = audit_plan(tk, p, res.plan.segments, res.plan.seams, rem)
        assert a.clipped == [] and a.leaks == [] and a.breath_in == []
        out[feel] = sorted(m.pause for m in res.plan.seams if m.kind == "pause")
    t, b, n = (out[x] for x in (P.Feel.tight, P.Feel.balanced, P.Feel.natural))
    if not room_tone:
        assert np.median(t) < np.median(b) < np.median(n)
    else:
        assert np.median(t) < np.median(b) <= np.median(n)
        assert np.mean(t) < np.mean(b) < np.mean(n)
        assert len(t) == len(b) == len(n)
        assert all(x <= y + 1e-9 <= z + 2e-9 for x, y, z in zip(t, b, n))


def test_targets_follow_the_speakers_rhythm():
    for seed in SEEDS:  # always ordered, measured or not
        tg = run(seed, -60.0)[4].plan.stats["targets"]
        assert tg["sentence"]["target_s"] >= tg["clause"]["target_s"] >= tg["phrase"]["target_s"]
    tk, f, p, rem, res = run(1, -60.0)
    tg = res.plan.stats["targets"]
    # sentence pauses in the scene are 0.5-1.4 s, clause pauses 0.25-0.7 s
    assert tg["sentence"]["source"] == "measured" and tg["clause"]["source"] == "measured"
    assert 0.3 <= tg["sentence"]["target_s"] <= 0.75
    assert tg["clause"]["target_s"] < tg["sentence"]["target_s"]
    assert tg["phrase"]["target_s"] < tg["clause"]["target_s"]


# ---------------------------------------------------------------------------
# Plan rules, determinism, frame grid
# ---------------------------------------------------------------------------
def test_deterministic():
    a = run(3, -55.0)[4].plan
    b = run(3, -55.0)[4].plan
    assert [s.to_dict() for s in a.segments] == [s.to_dict() for s in b.segments]
    assert [m.to_dict() for m in a.seams] == [m.to_dict() for m in b.seams]
    assert a.stats == b.stats


@pytest.mark.parametrize("seed", [0, 2])
def test_segments_stay_inside_window_and_media(seed):
    tk, f = scene(seed, -60.0)
    dur = tk.scene.x.size / tk.scene.sr
    p = talk_project(tk, removed=removals(tk, seed), seed=seed, src_in=1.3, src_out=dur - 2.1)
    n_frames = int(np.floor((dur - 0.5) * 30))  # the video is shorter than the audio
    plan = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, n_frames=n_frames, audio=tk.scene.x)
    assert no_problems(plan, p) == []
    for s in plan.segments:
        assert P.p_in(s, FD30) >= 1.3 - 1e-9
        assert P.p_out(s, FD30, FD30) <= min(dur - 2.1, n_frames / 30) + 1e-9
        assert s.v_in * FD30[0] / FD30[1] == pytest.approx(P.p_in(s, FD30))
    for m in plan.seams:
        assert abs(m.delta) <= 0.5 / 30 + 1e-9


def test_subframe_audio_off():
    prm = P.PlanParams(subframe_audio=False)
    tk, f, p, rem, res = run(0, -60.0, params=prm)
    plan = res.plan
    assert no_problems(plan, p, params=prm) == []
    assert all(m.delta == 0.0 for m in plan.seams)
    for s in plan.segments:  # audio exactly on the frame grid
        assert s.a_in == pytest.approx(P.p_in(s, FD30), abs=1e-9)
        assert s.a_out == pytest.approx(P.p_out(s, FD30, FD30), abs=1e-9)
    a = audit_plan(tk, p, plan.segments, plan.seams, rem)
    assert a.clipped == [] and a.leaks == [] and a.breath_in == []
    # cut points still in quiet material wherever a quiet frame boundary exists
    m = PL._acoustic(f, prm)
    loud = []
    for sm in plan.seams:
        if sm.kind != "pause":
            continue
        L, R = plan.segments[sm.left], plan.segments[sm.left + 1]
        ev = res.evidence[sm.key]
        for t, side in ((L.a_out, "left"), (R.a_in, "right")):
            lo, hi = ev["sides"][side]["lo"], ev["sides"][side]["hi"]
            grid = [k / 30 for k in range(int(np.ceil(lo * 30)), int(np.floor(hi * 30)) + 1)]
            quiet = [g for g in grid if m.cost[m.idx(g)] < 10.0]
            if quiet and m.cost[m.idx(t)] >= 10.0:
                loud.append((sm.key, side, t))
    assert loud == []


def test_seam_stats():
    tk, f, p, rem, res = run(1, -55.0)
    st = res.plan.stats
    assert set(st["kinds"]) == set(P.SEAM_KINDS)
    assert sum(st["kinds"].values()) == len(res.plan.seams)
    assert st["n_review"] == sum(1 for m in res.plan.seams if m.score < 0.6)
    out = sum(s.n for s in res.plan.segments) / 30
    assert st["output_s"] == pytest.approx(out, abs=1e-3)
    assert st["removed_s"] == pytest.approx(st["input_s"] - out, abs=1e-3)


def test_seam_text_and_keys():
    tk, f, p, rem, res = run(0, -60.0)
    plan = res.plan
    keys = [m.key for m in plan.seams]
    assert len(set(keys)) == len(keys)
    for m in plan.seams:
        L, R = plan.segments[m.left], plan.segments[m.left + 1]
        assert m.key == P.cut_key(p.id, L.src_end, R.src_start)
        if "nonspeech" not in m.flags:
            assert m.left_text and m.right_text
        assert 0.0 <= m.score <= 1.0
        assert m.xfade >= 0.004 - 1e-12
    assert any(m.removed_text for m in plan.seams)


def test_explain_seam():
    tk, f, p, rem, res = run(0, -60.0)
    m = res.plan.seams[3]
    ev = PL.explain_seam(p, f, P.PlanParams(), m.key, fd=FD30, audio=tk.scene.x)
    for k in ("hints", "eA", "sB", "units", "obstacles", "sides", "chosen", "score_parts", "stages", "target"):
        assert k in ev
    assert ev["chosen"]["a_out"] == pytest.approx(res.plan.segments[m.left].a_out, abs=1e-4)
    assert PL.explain_seam(p, f, P.PlanParams(), 3, fd=FD30)["key"] == m.key
    with pytest.raises(KeyError):
        PL.explain_seam(p, f, P.PlanParams(), "nope", fd=FD30)


# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------
def test_speed_five_minutes_eighty_cuts():
    sc = speech_scene(1, -60.0, duration=300.0)
    f = F.analyze(sc.x, sc.sr)
    from app.models import CutRegion, Project
    rng = np.random.default_rng(0)
    starts = np.sort(rng.choice(np.arange(2.0, 296.0, 0.5), 80, replace=False))
    cuts = [CutRegion(id=f"c{i}", start=float(s), end=float(s + rng.uniform(0.2, 0.45)))
            for i, s in enumerate(starts)]
    p = Project(id="long", name="long", source_filename="x.mp4", duration=300.0, fps=30.0, cuts=cuts)
    t0 = time.perf_counter()  # cold: includes building the acoustic map (breaths, speech units, costs)
    PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=sc.x)
    cold = time.perf_counter() - t0
    t0 = time.perf_counter()  # warm: the map is memoised per Features object (a change of cut or feel)
    plan = PL.plan_clip(p, f, P.PlanParams(feel=P.Feel.tight), fd=FD30, audio=sc.x)
    warm = time.perf_counter() - t0
    assert len(plan.seams) >= 70
    assert cold < 0.2, cold
    assert warm < 0.1, warm
