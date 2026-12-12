"""The flag level_jump: the voice itself is clearly louder or softer after a
cut than before it (a retake closer to the microphone, a clip recorded with
another gain).

Synthetic talks (engine_synth.talk_scene: each word ±3 dB around the
speaker's level, each syllable ±3 dB around its word) with a known step:
everything after the middle of one sentence pause that the plan cuts (voice
and room tone alike, as with another recording gain) made louder or softer.
The cut there is flagged, no other cut of the talk is; the same talks without
a step are next to never flagged; a join between two clips recorded at
different gains is flagged, one between clips at the same gain is not.
"""
import numpy as np
import pytest

from app import cuts as cutlib
from app.engine import features as F
from app.engine import plan as P
from app.engine import planner as PL
from app.models import CutParams
from tests.engine_synth import close_breath_talk, talk_project, talk_scene
from tests.test_engine_planner import removals, scene

FD30 = (1, 30)


def plan_of(tk, x, f, removed=frozenset(), explain=False):
    p = talk_project(tk, seed=0, removed=set(removed))
    return PL._plan(p, f, P.PlanParams(), FD30, None, None, x, None, explain=explain)


def step_point(tk, pl) -> tuple[float, P.Seam]:
    """The middle of the sentence pause nearest the talk's middle that the plan
    cuts, and that cut."""
    dur = tk.scene.x.size / tk.scene.sr
    best = None
    for i, w in enumerate(tk.words[:-1]):
        if w.cls != "sentence":
            continue
        mid = 0.5 * (w.end + tk.words[i + 1].start)
        for m in pl.seams:
            if pl.segments[m.left].a_out <= mid <= pl.segments[m.left + 1].a_in:
                if best is None or abs(mid - dur / 2) < abs(best[0] - dur / 2):
                    best = (mid, m)
    assert best is not None
    return best


@pytest.mark.parametrize("gain", [-12.0, 12.0])
def test_a_gain_step_is_flagged_at_its_cut_and_nowhere_else(gain):
    wrong, steps = [], []
    for seed in range(4):
        for room in (-65.0, -55.0):
            tk, f = scene(seed, room)
            mid, m = step_point(tk, plan_of(tk, tk.scene.x, f).plan)
            x = tk.scene.x.copy()
            x[int(round(mid * tk.scene.sr)):] *= 10 ** (gain / 20)
            res = plan_of(tk, x, F.analyze(x, tk.scene.sr), explain=True)
            flagged = [s.key for s in res.plan.seams if "level_jump" in s.flags]
            if flagged != [m.key]:
                wrong.append((seed, room, m.key, flagged))
            steps.append((seed, room, res.evidence[m.key].get("level")))
    assert wrong == []
    for seed, room, lv in steps:
        # measured over the kept audio next to the cut: the step's direction, at least half its size
        assert np.sign(lv["after"] - lv["before"]) == np.sign(gain)
        assert abs(lv["after"] - lv["before"]) >= 0.5 * abs(gain), (seed, room, lv)


def test_next_to_never_flagged_without_a_step():
    """Fifteen talks at three room levels, with and without removed words
    (fillers inside a phrase, a false start, a repeated take): the voice level
    differs from word to word, never by a step. None of their 321 cuts is
    flagged (over sixty such talks, 6 of 1370 cuts); the measure the flag had
    before (the speech 0.3 s either side of the cut) flagged 51 of these 321."""
    n = flagged = 0
    for seed in range(5):
        for room in (-65.0, -55.0, -45.0):
            tk, f = scene(seed, room)
            for rem in (frozenset(), frozenset(removals(tk, seed))):
                pl = plan_of(tk, tk.scene.x, f, rem).plan
                n += len(pl.seams)
                flagged += sum("level_jump" in m.flags for m in pl.seams)
    assert n >= 300
    assert flagged <= 0.01 * n, (flagged, n)


def two_clips(seed: int, room: float, gain: float):
    """A reel of two talks, the second recorded ``gain`` dB louder (voice and room tone)."""
    out = []
    for k, (s, g) in enumerate(((seed, 0.0), (seed + 100, gain))):
        tk = talk_scene(s, room, n_words=30)
        x = tk.scene.x * 10 ** (g / 20)
        p = talk_project(tk, clip_id=f"c{k}", seed=seed)
        out.append(PL.ClipInput(project=p, feats=F.analyze(x, tk.scene.sr), fd=FD30, audio=x))
    return PL.plan_reel(out, P.PlanParams())


def test_a_join_between_clips_of_different_gain_is_flagged():
    """Where the first clip ends on a short piece (a word or two after its last
    cut) its voice is measured on as much of its kept sound as is heard before
    the join (seeds 3 and 4 end that way)."""
    for seed in range(6):
        for gain, want in ((0.0, False), (-12.0, True), (12.0, True)):
            jn = [m for m in two_clips(seed, -60.0, gain).seams if m.kind == "junction"]
            assert len(jn) == 1
            assert ("level_jump" in jn[0].flags) == want, (seed, gain, jn[0].flags)


def test_a_part_without_words_gives_no_verdict():
    """The voice detector took a stretch of a pause for speech (no words there):
    the kept piece it leaves next to the cut is not voice, quiet as it is, and
    the cut is not flagged for it."""
    n = 0
    for seed, room in ((0, -65.0), (1, -55.0)):
        tk = close_breath_talk(seed, room, n_sentences=4, lead_gap_s=(0.0, 0.02), trail_gap_s=(0.0, 0.04),
                               silence_s=(2.2, 2.4), stuck_s=(0.01, 0.03))
        f = F.analyze(tk.scene.x, tk.scene.sr)
        p = talk_project(tk, seed=seed, silence_cuts=False)
        dur = tk.scene.x.size / tk.scene.sr
        regs = sorted([(max(0.0, w.a0 - 0.03), min(dur, w.a1 + 0.03)) for w in tk.words]
                      + [(tk.words[3].a1 + 0.5, tk.words[3].a1 + 1.7)])
        p.cut_params = CutParams()
        p.silences = cutlib.recompute_auto(p, regs, p.cut_params)
        p.cuts = cutlib.build_auto_cuts(p.silences, p.cut_params)
        res = PL._plan(p, f, P.PlanParams(), FD30, None, None, tk.scene.x, None, explain=True)
        for m in res.plan.seams:
            if "nonspeech" in m.flags:
                n += 1
                assert "level_jump" not in m.flags
                lv = res.evidence[m.key].get("level")
                assert lv["before"] is None or lv["after"] is None
    assert n >= 2
