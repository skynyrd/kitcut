"""The cut planner on unusual material and unusual cut lists."""
from functools import lru_cache

import numpy as np
import pytest

from app.engine import features as F
from app.engine import plan as P
from app.engine import planner as PL
from app.models import CutRegion, CutSource, Project, Segment as MSeg, Word
from tests.engine_synth import SceneBuilder, audit_plan, talk_project, talk_scene

FD30 = (1, 30)
SQ = 1 / 30


@lru_cache(maxsize=None)
def scene(seed=0, room=-60.0, **kw):
    tk = talk_scene(seed, room, **kw)
    return tk, F.analyze(tk.scene.x, tk.scene.sr)


def ok(pl, p, params=None):
    assert P.problems(pl.segments, pl.seams, {p.id: FD30}, FD30, params or P.PlanParams()) == []


def clean(tk, p, pl, removed=frozenset()):
    a = audit_plan(tk, p, pl.segments, pl.seams, set(removed))
    assert a.clipped == [] and a.leaks == [] and a.breath_in == [] and a.breath_unflagged == []
    return a


# ---------------------------------------------------------------------------
# Kept pieces without speech
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def broll_scene(noise_db: float):
    """Words, 5 s of steady noise (music, b-roll sound), words."""
    b = SceneBuilder(sr=16000, seed=7)
    t = 0.5
    words = []
    for i in range(4):
        s, e = b.word(t, level_db=-16.0, n_syl=2)
        words.append((s, e))
        t = e + 0.15
    n0 = t + 0.6
    b.steady_noise(n0, 5.0, level_db=noise_db)
    t = n0 + 5.0 + 0.6
    for i in range(4):
        s, e = b.word(t, level_db=-16.0, n_syl=2)
        words.append((s, e))
        t = e + 0.15
    sc = b.render(t + 0.5, room_db=-62.0)
    return sc, words, n0, F.analyze(sc.x, sc.sr)


def broll_project(sc, words, cuts):
    ws = [Word(text=f" w{i}" + ("." if i in (3, 7) else ""), start=round(s, 3), end=round(e, 3))
          for i, (s, e) in enumerate(words)]
    return Project(id="b", name="b", source_filename="b.mp4", duration=sc.x.size / sc.sr, fps=30.0,
                   segments=[MSeg(id=0, start=ws[0].start, end=ws[-1].end, text="x", words=ws)], cuts=cuts)


@pytest.mark.parametrize("noise_db", [-30.0, -55.0])
def test_broll_piece_between_speech(noise_db):
    sc, words, n0, f = broll_scene(noise_db)
    c1 = CutRegion(id="c1", start=round(words[3][1] + 0.25, 3), end=round(n0 + 0.4, 3))
    c2 = CutRegion(id="c2", start=round(n0 + 4.6, 3), end=round(words[4][0] - 0.25, 3))
    p = broll_project(sc, words, [c1, c2])
    pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=sc.x)
    ok(pl, p)
    assert len(pl.segments) == 3 and len(pl.seams) == 2
    mid = pl.segments[1]
    # the b-roll edges stay near the given times (quietest point within the search)
    assert abs(mid.a_in - c1.end) <= 0.25 + SQ
    assert abs(mid.a_out - c2.start) <= 0.25 + SQ
    for m in pl.seams:
        assert "nonspeech" in m.flags
        if noise_db > -40:  # loud throughout: nothing quiet at the b-roll edges
            assert "no_quiet" in m.flags and m.score < 0.8
    # the speech pieces are not clipped
    assert pl.segments[0].a_out >= words[3][1]
    assert pl.segments[2].a_in <= words[4][0]


def test_noise_pieces_on_both_sides_of_a_cut():
    """A cut inside the b-roll: both sides are pieces without speech."""
    sc, words, n0, f = broll_scene(-30.0)
    c1 = CutRegion(id="c1", start=round(words[3][1] + 0.25, 3), end=round(n0 + 0.4, 3))
    cm = CutRegion(id="cm", start=round(n0 + 2.0, 3), end=round(n0 + 3.0, 3))
    c2 = CutRegion(id="c2", start=round(n0 + 4.6, 3), end=round(words[4][0] - 0.25, 3))
    p = broll_project(sc, words, [c1, cm, c2])
    pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=sc.x)
    ok(pl, p)
    assert len(pl.seams) == 3
    m = pl.seams[1]
    assert m.key == P.cut_key("b", cm.start, cm.end)
    # deep inside steady noise the local floor IS the noise: a join there is as
    # quiet as the material allows, so this seam need not say no_quiet
    assert "nonspeech" in m.flags
    L, R = pl.segments[1], pl.segments[2]
    assert abs(L.a_out - cm.start) <= 0.25 + SQ and abs(R.a_in - cm.end) <= 0.25 + SQ


# ---------------------------------------------------------------------------
# Unusual cut lists
# ---------------------------------------------------------------------------
def test_no_transcript():
    tk, f = scene(0)
    p = talk_project(tk, seed=0, words=False)
    pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=tk.scene.x)
    ok(pl, p)
    assert len(pl.seams) >= 5
    clean(tk, p, pl)
    assert all(m.target_pause > 0 for m in pl.seams)


def test_no_cuts():
    tk, f = scene(0)
    p = talk_project(tk, seed=0, silence_cuts=False)
    pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=tk.scene.x)
    ok(pl, p)
    assert len(pl.segments) == 1 and pl.seams == []
    s = pl.segments[0]
    assert s.v_in == 0 and s.a_in == 0.0
    assert P.p_out(s, FD30, FD30) <= p.duration + 1e-9
    assert p.duration - P.p_out(s, FD30, FD30) < SQ


def test_cuts_at_the_very_start_and_end():
    tk, f = scene(1)
    p = talk_project(tk, seed=1, silence_cuts=False)
    w0, wn = tk.words[0], tk.words[-1]
    p.cuts = [CutRegion(id="h", start=0.0, end=round(w0.a0 - 0.2, 3)),
              CutRegion(id="t", start=round(wn.a1 + 0.2, 3), end=round(p.duration, 3))]
    pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=tk.scene.x)
    ok(pl, p)
    assert len(pl.segments) == 1 and pl.seams == []
    s = pl.segments[0]
    # placed like half a seam: some lead before the first word, some tail after the last
    assert 0.03 <= w0.a0 - s.a_in <= 0.45
    assert 0.04 <= s.a_out - wn.a1 <= 0.45
    clean(tk, p, pl)


def test_adjacent_cuts_leave_a_tiny_piece_without_speech():
    tk, f = scene(1)
    p = talk_project(tk, seed=1, silence_cuts=False)
    k = max(range(5, len(tk.words) - 5), key=lambda i: tk.words[i + 1].a0 - tk.words[i].a1)  # the longest pause
    a, b = tk.words[k].a1 + 0.08, tk.words[k + 1].a0 - 0.08
    m1 = round(0.5 * (a + b), 3)
    p.cuts = [CutRegion(id="x", start=round(a, 3), end=m1 - 0.02), CutRegion(id="y", start=m1 + 0.02, end=round(b, 3))]
    pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=tk.scene.x)
    ok(pl, p)
    # the 40 ms piece is dropped: one seam instead of a flash of room tone
    assert len(pl.seams) == 1
    assert pl.stats["dropped_pieces"] == 1
    clean(tk, p, pl)


def _lone_word(tk):
    """A word with a pause on both sides, and silence cuts around it as the app
    makes them (here 50 ms of each pause is kept next to the speech)."""
    ws = tk.words
    k = max(range(3, len(ws) - 3), key=lambda i: min(ws[i].a0 - ws[i - 1].a1, ws[i + 1].a0 - ws[i].a1))
    cuts = [CutRegion(id="x", start=round(ws[k - 1].a1 + 0.05, 3), end=round(ws[k].a0 - 0.05, 3)),
            CutRegion(id="y", start=round(ws[k].a1 + 0.05, 3), end=round(ws[k + 1].a0 - 0.05, 3))]
    assert all(c.end - c.start > 0.1 for c in cuts) and ws[k].a1 - ws[k].a0 < 0.8
    return k, cuts


def _misplace(p, tk, k):
    """The recogniser puts word k so early that its centre lies in the cut before it."""
    w, t = p.segments[0].words[k], tk.words[k]
    shift = 0.5 * (t.a1 - t.a0) + 0.1
    w.start, w.end = round(t.a0 - shift, 3), round(t.a1 - shift, 3)
    assert p.cuts[0].start < 0.5 * (w.start + w.end) < p.cuts[0].end


def test_a_word_the_recogniser_misplaced_is_not_dropped_with_its_piece():
    tk, f = scene(1)
    p = talk_project(tk, seed=1, silence_cuts=False)
    k, p.cuts = _lone_word(tk)
    _misplace(p, tk, k)
    pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=tk.scene.x)
    ok(pl, p)
    # the piece holds speech that can be heard, and the word reaching into it is kept
    assert pl.stats["dropped_pieces"] == 0 and len(pl.seams) == 2
    mid = pl.segments[1]
    assert mid.a_in <= tk.words[k].a0 and tk.words[k].a1 <= mid.a_out
    clean(tk, p, pl)


def test_what_is_left_of_a_removed_word_goes_with_its_piece():
    tk, f = scene(1)
    p = talk_project(tk, seed=1, silence_cuts=False)
    k, p.cuts = _lone_word(tk)
    _misplace(p, tk, k)
    p.segments[0].words[k].removed = True
    pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=tk.scene.x)
    ok(pl, p)
    assert pl.stats["dropped_pieces"] == 1 and len(pl.seams) == 1
    out, in_ = pl.segments[0].a_out, pl.segments[1].a_in
    assert out <= tk.words[k].a0 and tk.words[k].a1 <= in_
    clean(tk, p, pl, removed={k})


def test_an_adjustment_for_a_seam_gone_with_its_piece_is_reported_unused():
    """Two cuts leave 100 ms of a long pause, and the recogniser puts the next
    word there: the piece holds no speech of its own and is dropped once the
    seams around it are placed, so the cut before it is no seam of the plan.
    An adjustment stored for that cut is reported unused."""
    tk, f = scene(1)
    p = talk_project(tk, seed=1, silence_cuts=False)
    ws = tk.words
    k = max(range(3, len(ws) - 3), key=lambda i: ws[i + 1].a0 - ws[i].a1)  # the longest pause
    mid = 0.5 * (ws[k].a1 + ws[k + 1].a0)
    p.cuts = [CutRegion(id="x", start=round(ws[k].a1 + 0.05, 3), end=round(mid - 0.05, 3)),
              CutRegion(id="y", start=round(mid + 0.05, 3), end=round(ws[k + 1].a0 - 0.05, 3))]
    w = p.segments[0].words[k + 1]
    w.start, w.end = round(mid - 0.04, 3), round(mid + 0.04, 3)
    gone = P.cut_key(p.id, p.cuts[0].start, p.cuts[0].end)
    pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=tk.scene.x, adjust={gone: P.SeamAdjust(pause=0.3)})
    ok(pl, p)
    assert pl.stats["dropped_pieces"] == 1
    assert [m.key for m in pl.seams] == [P.cut_key(p.id, p.cuts[0].start, p.cuts[1].end)]
    assert pl.stats["unused_adjust"] == [gone]


def test_split_clip_window():
    tk, f = scene(2)
    dur = tk.scene.x.size / tk.scene.sr
    lo = round(0.5 * (tk.words[8].a1 + tk.words[9].a0), 3)
    hi = round(0.5 * (tk.words[40].a1 + tk.words[41].a0), 3)
    p = talk_project(tk, seed=2, removed={20, 21}, src_in=lo, src_out=hi)
    pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=tk.scene.x)
    ok(pl, p)
    assert P.p_in(pl.segments[0], FD30) >= lo - 1e-9
    assert P.p_out(pl.segments[-1], FD30, FD30) <= hi + 1e-9
    assert hi < dur
    clean(tk, p, pl, {20, 21})


def test_removed_region_with_only_a_breath():
    for seed in range(6):
        tk, f = scene(seed)
        inh = [ev for ev in tk.breaths if ev.kind == "breath" and ev.start > 1.0]
        if inh:
            break
    ev = inh[0]
    p = talk_project(tk, seed=seed, silence_cuts=False)
    p.cuts = [CutRegion(id="br", start=round(ev.start, 3), end=round(ev.end, 3))]
    pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=tk.scene.x)
    ok(pl, p)
    assert len(pl.seams) == 1
    m = pl.seams[0]
    sp = tk.audible(ev, 3.0)
    L, R = pl.segments
    assert not (sp[0] + 0.002 < L.a_out < sp[1] - 0.002) and not (sp[0] + 0.002 < R.a_in < sp[1] - 0.002)
    kept = max(0.0, min(sp[1], L.a_out) - max(sp[0], L.a_in)) + max(0.0, min(sp[1], R.a_out) - max(sp[0], R.a_in))
    assert kept < 0.01 or "breath_kept" in m.flags
    clean(tk, p, pl)


def test_silence_cut_with_a_click_in_the_gap():
    found = 0
    for seed in range(4):
        tk, f = scene(seed)
        p = talk_project(tk, seed=seed)
        pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=tk.scene.x)
        ok(pl, p)
        clean(tk, p, pl)
        for ck in tk.clicks:
            sp = tk.audible(ck, 3.0)
            if sp is None:
                continue
            for m in pl.seams:
                L, R = pl.segments[m.left], pl.segments[m.left + 1]
                if L.src_end <= sp[0] and sp[1] <= R.src_start:  # the click was in this cut gap
                    found += 1
                    for t in (L.a_out, R.a_in):
                        assert not (sp[0] < t < sp[1])
                    xf = m.xfade / 2
                    assert sp[0] >= L.a_out + xf - 1e-3 and sp[1] <= R.a_in - xf + 1e-3, (m.key, sp)
    assert found >= 3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_continuous_speech_with_a_word_removed(seed):
    tk, f = scene(seed, -60.0, connected=1.0)
    # a word inside a phrase, joined to both neighbours
    k = next(i for i in range(4, len(tk.words) - 2)
             if tk.words[i - 1].cls == "phrase" and tk.words[i].cls == "phrase"
             and tk.words[i].a0 - tk.words[i - 1].a1 < 0.02 and tk.words[i + 1].a0 - tk.words[i].a1 < 0.02)
    p = talk_project(tk, seed=seed, removed={k})
    pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=tk.scene.x)
    ok(pl, p)
    m = next(x for x in pl.seams if x.removed_text and f"w{k}" in x.removed_text)
    assert m.kind == "tight"
    assert {"tight", "mid_speech"} <= set(m.flags)
    assert m.score < 0.6
    assert m.xfade <= 0.010 + 1e-9
    a = audit_plan(tk, p, pl.segments, pl.seams, {k})
    assert a.clipped == [] and a.breath_in == []
    ev = PL.explain_seam(p, f, P.PlanParams(), m.key, fd=FD30)
    assert ev["tightL"] or ev["tightR"]


def test_word_removed_at_sentence_start_and_the_take_repeated():
    """A false start and a repeated sentence (the common YouTube edit)."""
    tk, f = scene(3)
    starts = [i + 1 for i in range(len(tk.words) - 3) if tk.words[i].cls == "sentence"]
    s = starts[1]
    e = s
    while tk.words[e].cls != "sentence":
        e += 1
    rem = {starts[0], starts[0] + 1} | set(range(s, e + 1))
    p = talk_project(tk, seed=3, removed=rem)
    pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=tk.scene.x)
    ok(pl, p)
    clean(tk, p, pl, rem)
    assert any(m.removed_text and len(m.removed_text.split()) >= 4 for m in pl.seams)
