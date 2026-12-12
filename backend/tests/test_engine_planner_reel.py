"""Reels: clips of different frame rates on one timeline, junction seams."""
from functools import lru_cache

import numpy as np
import pytest

from app.engine import features as F
from app.engine import plan as P
from app.engine import planner as PL
from tests.engine_synth import audit_plan, talk_project, talk_scene

FD30, FD25, FD60, FD2997 = (1, 30), (1, 25), (1, 60), (1001, 30000)


@lru_cache(maxsize=None)
def clip(seed: int, room: float = -60.0, n_words: int = 30):
    tk = talk_scene(seed, room, n_words=n_words)
    return tk, F.analyze(tk.scene.x, tk.scene.sr)


def clip_input(seed: int, fd, cid: str, removed=frozenset({5, 6}), silence_cuts=True, cut_params=None):
    tk, f = clip(seed)
    p = talk_project(tk, clip_id=cid, fps=fd[1] / fd[0], seed=seed, removed=set(removed),
                     silence_cuts=silence_cuts, cut_params=cut_params)
    return tk, p, PL.ClipInput(project=p, feats=f, fd=fd, audio=tk.scene.x)


def reel(fds, adjust=None, params=None, silence_cuts=True, cut_params=None):
    tks, ps, cis = [], [], []
    for i, fd in enumerate(fds):
        tk, p, ci = clip_input(i, fd, f"c{i}", silence_cuts=silence_cuts, cut_params=cut_params)
        tks.append(tk)
        ps.append(p)
        cis.append(ci)
    plan = PL.plan_reel(cis, params or P.PlanParams(), adjust=adjust)
    return tks, ps, plan


def check_reel(tks, ps, plan, params=None):
    assert P.problems(plan.segments, plan.seams, plan.fds, plan.seq_fd, params or P.PlanParams()) == []
    # each clip's own seams against its truth
    for tk, p in zip(tks, ps):
        idx = [i for i, s in enumerate(plan.segments) if s.clip_id == p.id]
        segs = [plan.segments[i] for i in idx]
        seams = [P.Seam(**{**m.to_dict(), "left": m.left - idx[0]}) for m in plan.seams
                 if m.kind != "junction" and m.left in idx]
        a = audit_plan(tk, p, segs, seams, {5, 6})
        assert a.clipped == [] and a.leaks == [] and a.breath_in == []
    junctions = [m for m in plan.seams if m.kind == "junction"]
    assert len(junctions) == len(ps) - 1
    for j, m in enumerate(junctions):
        assert m.delta == 0.0
        assert m.key == P.junction_key(ps[j].id, ps[j + 1].id)
        L, R = plan.segments[m.left], plan.segments[m.left + 1]
        assert L.clip_id == ps[j].id and R.clip_id == ps[j + 1].id
        assert 0.0 <= m.xfade <= 0.040 + 1e-9
    keys = [m.key for m in plan.seams]
    assert len(set(keys)) == len(keys)


@pytest.mark.parametrize("fds", [(FD30, FD25), (FD25, FD30, FD25), (FD30, FD60), (FD2997, FD25, FD60)])
def test_mixed_rate_reel(fds):
    tks, ps, plan = reel(fds)
    check_reel(tks, ps, plan)
    assert plan.seq_fd == fds[0]
    assert plan.fds == {f"c{i}": fd for i, fd in enumerate(fds)}
    # picture on the timeline grid, sound as long as picture
    sq = P.frame_s(plan.seq_fd)
    for s in plan.segments:
        assert P.p_out(s, plan.fds[s.clip_id], plan.seq_fd) - P.p_in(s, plan.fds[s.clip_id]) == pytest.approx(s.n * sq)
    st = plan.stats
    assert st["kinds"]["junction"] == len(fds) - 1
    assert st["output_s"] == pytest.approx(sum(s.n for s in plan.segments) * sq, abs=1e-3)
    assert set(st["clips"]) == {p.id for p in ps}


def test_sixty_fps_clip_on_a_thirty_fps_timeline():
    tk, f = clip(4)
    p = talk_project(tk, clip_id="c60", fps=60.0, seed=4, removed={5, 6})
    plan = PL.plan_clip(p, f, P.PlanParams(), fd=FD60, seq_fd=FD30, audio=tk.scene.x)
    assert P.problems(plan.segments, plan.seams, {"c60": FD60}, FD30, P.PlanParams()) == []
    a = audit_plan(tk, p, plan.segments, plan.seams, {5, 6})
    assert a.clipped == [] and a.leaks == [] and a.breath_in == []
    # a 60 fps source can start on any of its frames: the right sides use the finer grid
    assert any(s.v_in % 2 for s in plan.segments)


def test_junction_pause_and_adjustments():
    tks, ps, plan = reel((FD30, FD25), silence_cuts=False)
    j = next(m for m in plan.seams if m.kind == "junction")
    assert j.target_pause > 0
    # nothing is cut at the clips' ends: the junction pause is all the room tone there
    d0 = tks[0].scene.x.size / tks[0].scene.sr
    expect = (d0 - tks[0].words[-1].a1) + tks[1].words[0].a0
    assert j.pause == pytest.approx(expect, abs=0.04)
    assert j.xfade == 0.0 and "no_material" in j.flags  # nothing beyond the clips' ends to fade with
    key = j.key
    L0, R0 = plan.segments[j.left], plan.segments[j.left + 1]
    # move the left clip's end 3 frames earlier and the right clip's start 2 timeline frames later
    _, _, plan2 = reel((FD30, FD25), adjust={key: P.SeamAdjust(left_frames=-3, right_frames=2)},
                       silence_cuts=False)
    j2 = next(m for m in plan2.seams if m.kind == "junction")
    L1, R1 = plan2.segments[j2.left], plan2.segments[j2.left + 1]
    assert "adjusted" in j2.flags
    assert L1.n == L0.n - 3 and L1.v_in == L0.v_in
    assert P.p_in(R1, FD25) - P.p_in(R0, FD25) == pytest.approx(2 / 30, abs=0.5 / 25 + 1e-9)
    assert P.p_out(R1, FD25, FD30) == pytest.approx(P.p_out(R0, FD25, FD30), abs=1 / 30 + 1e-9)
    assert j2.pause < j.pause - 0.1
    assert plan2.stats["unused_adjust"] == []
    assert P.problems(plan2.segments, plan2.seams, plan2.fds, plan2.seq_fd, P.PlanParams()) == []
    # clamped at the clips' edges: the window start and end cannot be passed
    _, _, plan4 = reel((FD30, FD25), adjust={key: P.SeamAdjust(left_frames=+40, right_frames=-40)},
                       silence_cuts=False)
    j4 = next(m for m in plan4.seams if m.kind == "junction")
    L4, R4 = plan4.segments[j4.left], plan4.segments[j4.left + 1]
    assert P.p_out(L4, FD30, FD30) <= ps[0].duration + 1e-9 and L4.n >= L0.n
    assert R4.v_in == 0
    assert P.problems(plan4.segments, plan4.seams, plan4.fds, plan4.seq_fd, P.PlanParams()) == []
    # unknown keys are reported, nothing changes
    _, _, plan3 = reel((FD30, FD25), adjust={"nope": P.SeamAdjust(pause=1.0)}, silence_cuts=False)
    assert plan3.stats["unused_adjust"] == ["nope"]
    assert [s.to_dict() for s in plan3.segments] == [s.to_dict() for s in plan.segments]


@pytest.mark.parametrize("trim_edges", [False, True])
def test_clips_start_and_end_on_speech_not_on_the_padding_of_a_silence_cut(trim_edges):
    """Without edge trimming the app's silence cuts leave their padding (80 ms)
    at the start and the end of a clip: a few frames of picture before the jump
    to the first word. Those speechless pieces are dropped, so every clip of
    the reel starts just before its first word and ends just after its last
    one, and the junction pause runs from the last kept speech to the first.
    With edge trimming (the default) the clip's head and tail are cut up to a
    lead-in / lead-out: the same holds, with no padding piece to drop."""
    from app.models import CutParams

    tks, ps, plan = reel((FD30, FD25), cut_params=CutParams(trim_edges=trim_edges))
    j = next(m for m in plan.seams if m.kind == "junction")
    assert 0.25 < j.pause < 0.65  # near the sentence target, not 80 ms + 80 ms of padding
    for tk, p in zip(tks, ps):
        segs = [sg for sg in plan.segments if sg.clip_id == p.id]
        kept_words = [(w.start, w.end) for sgm in p.segments for w in sgm.words if not w.removed]
        for sg in (segs[0], segs[-1]):
            assert sg.n * P.frame_s(plan.seq_fd) > 0.3  # not a few frames of room tone
            assert any(sg.a_in <= (a + b) / 2 <= sg.a_out for a, b in kept_words)
        first_word, last_word = min(a for a, _ in kept_words), max(b for _, b in kept_words)
        assert 0.0 <= first_word - segs[0].a_in < 0.6     # a short lead-in, not the whole silence
        assert 0.0 <= segs[-1].a_out - last_word < 0.6
    if not trim_edges:
        assert plan.stats["clips"][ps[0].id]["dropped_pieces"] >= 2
    else:
        for p in ps:
            assert min(p.cuts, key=lambda c: c.start).start == 0.0  # the head is cut from the very start


def test_a_speechless_end_piece_the_user_placed_by_hand_stays():
    from app.models import CutParams, CutSource

    # the edge left untrimmed (as a user can set it): a padding piece before the first cut
    tk, p, ci = clip_input(0, FD30, "c0", cut_params=CutParams(trim_edges=False))
    first = min(p.cuts, key=lambda c: c.start)
    assert first.start < 0.5  # the cut of the leading silence, with its padding in front
    first.source = CutSource.manual
    plan = PL.plan_reel([ci], P.PlanParams())
    assert plan.segments[0].src_end == pytest.approx(first.start, abs=1e-6)  # the piece before the hand-made cut is kept


def test_junction_pause_adjustment():
    # untrimmed clip ends: the room tone at the ends is trimmed to the asked pause
    tks, ps, plan = reel((FD30, FD30), silence_cuts=False)
    j = next(m for m in plan.seams if m.kind == "junction")
    _, _, plan2 = reel((FD30, FD30), adjust={j.key: P.SeamAdjust(pause=0.4)}, silence_cuts=False)
    j2 = next(m for m in plan2.seams if m.kind == "junction")
    assert j2.target_pause == pytest.approx(0.4)
    assert abs(j2.pause - 0.4) <= 1.5 / 30 + 1e-9
    assert "adjusted" in j2.flags
    assert P.problems(plan2.segments, plan2.seams, plan2.fds, plan2.seq_fd, P.PlanParams()) == []
    # only the two clip ends move
    for k, (a, b) in enumerate(zip(plan.segments, plan2.segments)):
        if k == j.left:
            assert a.v_in == b.v_in and b.n < a.n
        elif k == j.left + 1:
            assert b.v_in > a.v_in and P.p_out(a, FD30, FD30) == pytest.approx(P.p_out(b, FD30, FD30))
        else:
            assert (a.v_in, a.n, a.a_in, a.a_out) == (b.v_in, b.n, b.a_in, b.a_out)
    # trimmed clips (their ends are cuts): the two clip ends give up their room tone
    tks, ps, plan = reel((FD30, FD30))
    j = next(m for m in plan.seams if m.kind == "junction")
    _, _, plan3 = reel((FD30, FD30), adjust={j.key: P.SeamAdjust(pause=0.1)})
    j3 = next(m for m in plan3.seams if m.kind == "junction")
    assert j3.pause < j.pause
    assert abs(j3.pause - 0.1) <= 1.5 / 30 + 1e-9
    assert plan3.segments[j3.left].n < plan.segments[j.left].n
    assert plan3.segments[j3.left + 1].v_in > plan.segments[j.left + 1].v_in
    assert P.problems(plan3.segments, plan3.seams, plan3.fds, plan3.seq_fd, P.PlanParams()) == []
    # never into the speech: asking for no pause at all keeps the decay and the pre-roll
    _, _, plan0 = reel((FD30, FD30), adjust={j.key: P.SeamAdjust(pause=0.0)})
    j0 = next(m for m in plan0.seams if m.kind == "junction")
    assert 0.05 <= j0.pause <= j3.pause + 1e-9


def test_reel_of_one_and_of_none():
    tks, ps, plan = reel((FD25,))
    assert plan.seq_fd == FD25
    assert all(m.kind != "junction" for m in plan.seams)
    empty = PL.plan_reel([], P.PlanParams())
    assert empty.segments == [] and empty.seams == []
    # an empty plan's statistics carry the keys of any other plan
    assert set(empty.stats) == set(plan.stats)
    assert empty.stats["input_s"] == empty.stats["output_s"] == 0.0 and empty.stats["clips"] == {}
