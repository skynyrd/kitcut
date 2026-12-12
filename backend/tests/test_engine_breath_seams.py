"""Breaths right next to a word.

A breath parted from the word by a dip, however short, goes: the cut lies in
the dip, clear of both, and is flagged ``breath_close`` but scored only by how
it sounds. A breath leading into or trailing a removed word goes with it.
Only a breath that nothing parts from the word stays (``breath_kept``).
breaths="keep" keeps the inhales before the words, and a seam's own breaths
setting overrides either mode."""
from functools import lru_cache
from types import SimpleNamespace

import pytest

from app.engine import features as F
from app.engine import plan as P
from app.engine import planner as PL
from tests.engine_synth import audit_plan, close_breath_talk, talk_project
from tests.engine_synth import heard as synth_heard

FD30 = (1, 30)
ROOMS = (-65.0, -50.0)
SEEDS = (0, 1)


@lru_cache(maxsize=None)
def scene(seed: int, room: float, kind: str = "close"):
    """kind: "close" (inhales end 0-20 ms before the next word starts,
    exhales start 0-40 ms after the word ends, counted from the first and last
    non-zero samples; 200-300 ms of silence besides the breaths), "short"
    (the same with only 80-150 ms of silence) or "stuck" (inhales ending
    abruptly 10-30 ms into the next word)."""
    tk = close_breath_talk(seed, room, lead_gap_s=(0.0, 0.02), trail_gap_s=(0.0, 0.04),
                           silence_s=(0.08, 0.15) if kind == "short" else (0.2, 0.3),
                           stuck_s=(0.01, 0.03) if kind == "stuck" else None)
    return tk, F.analyze(tk.scene.x, tk.scene.sr)


def vad_regions(tk):
    """Speech regions as the app's voice detector gives them: the words with
    30 ms of padding, silences under 100 ms bridged."""
    dur = tk.scene.x.size / tk.scene.sr
    out = []
    for w in tk.words:
        a, b = max(0.0, w.a0 - 0.03), min(dur, w.a1 + 0.03)
        if out and a - out[-1][1] < 0.1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(round(a, 3), round(b, 3)) for a, b in out]


def project(tk, seed, removed=frozenset(), regions=False):
    p = talk_project(tk, removed=set(removed), seed=seed)
    if regions:
        p.speech_regions = vad_regions(tk)
    return p


def plan(tk, f, p, params=None, adjust=None, explain=False):
    prm = params or P.PlanParams()
    if explain:
        return PL._plan(p, f, prm, FD30, None, None, tk.scene.x, adjust, explain=True)
    pl = PL.plan_clip(p, f, prm, fd=FD30, audio=tk.scene.x, adjust=adjust)
    assert P.problems(pl.segments, pl.seams, {p.id: FD30}, FD30, prm) == []
    return pl


def removed_by_breaths(tk) -> set[int]:
    """In turn: the word an inhale leads into, the word an exhale trails
    (close_breath_talk's pauses cycle inhale / exhale / both)."""
    out = set()
    for j in range(len(tk.words) // 4 - 1):
        if j % 3 == 0:
            out.add(4 * j + 4)
        elif j % 3 == 1:
            out.add(4 * j + 3)
    return out


def heard(tk, pl, ev) -> float:
    """Seconds of a breath's sound (3 dB over the room tone) in the kept
    audio, crossfades included; where a room tone patch replaces it (inside
    the patch, outside its fades) it is not heard."""
    sp = tk.audible(ev, 3.0)
    fo = {m.left: m.xfade / 2 for m in pl.seams}
    fi = {m.left + 1: m.xfade / 2 for m in pl.seams}
    patches = [q for m in pl.seams for q in m.patches]
    return sum(synth_heard(sp, [SimpleNamespace(a_in=s.a_in - fi.get(k, 0.0), a_out=s.a_out + fo.get(k, 0.0))],
                           patches)
               for k, s in enumerate(pl.segments))


def whole(a):
    assert a.clipped == [], a.clipped
    assert a.leaks == [], a.leaks
    assert a.breath_in == [], a.breath_in


# ---------------------------------------------------------------------------
# (a) a breath parted from a kept word by a dip goes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("room", ROOMS)
def test_breath_next_to_a_kept_word_goes(room, regions):
    for seed in SEEDS:
        tk, f = scene(seed, room)
        p = project(tk, seed, regions=regions)
        pl = plan(tk, f, p)
        a = audit_plan(tk, p, pl.segments, pl.seams, set())
        whole(a)
        assert a.gap_breaths == len(tk.breaths)  # every breath lies in a cut gap
        for ev in tk.breaths:
            assert heard(tk, pl, ev) <= 0.003, (seed, ev.start, ev.meta, heard(tk, pl, ev))
        assert not any("breath_kept" in m.flags for m in pl.seams)


# ---------------------------------------------------------------------------
# (b) a breath by a removed word goes with it
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("room", ROOMS)
def test_breath_by_a_removed_word_goes_with_it(room, regions):
    """Little silence besides the breath, so keeping it would come closer to
    the pause target: it goes all the same, and with it every bit of the
    removed word."""
    for seed in SEEDS:
        tk, f = scene(seed, room, "short")
        rem = removed_by_breaths(tk)
        p = project(tk, seed, rem, regions=regions)
        pl = plan(tk, f, p)
        a = audit_plan(tk, p, pl.segments, pl.seams, rem)
        whole(a)
        # the breaths within 0.1 s of a removed word
        near = []
        for ev in tk.breaths:
            b0, b1 = tk.audible(ev, 3.0)
            if any(min(abs(tk.words[i].a0 - b1), abs(b0 - tk.words[i].a1)) < 0.1 for i in rem):
                near.append(ev)
        assert len(near) >= 4
        for ev in near:
            assert heard(tk, pl, ev) <= 0.003, (seed, ev.start, ev.meta, heard(tk, pl, ev))


# ---------------------------------------------------------------------------
# (c) a tight cut by a breath is flagged and scored by how it sounds
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("room_tone", [False, True])
@pytest.mark.parametrize("room", ROOMS)
def test_close_cut_is_flagged_and_scored_by_its_sound(room, room_tone):
    """Without room tone most of these pauses end in a close cut; with it, most
    keep their breaths' time instead (their sound replaced), and the close
    cuts left must hold to the same."""
    prm = P.PlanParams(room_tone=room_tone)
    n_close = n_tone = 0
    for seed in SEEDS:
        tk, f = scene(seed, room)
        p = project(tk, seed)
        res = plan(tk, f, p, params=prm, explain=True)
        assert P.problems(res.plan.segments, res.plan.seams, {p.id: FD30}, FD30, prm) == []
        for m in res.plan.seams:
            n_tone += "room_tone" in m.flags
            if "breath_close" not in m.flags:
                continue
            n_close += 1
            ev = res.evidence[m.key]
            assert "breath_kept" not in m.flags
            # the boundary is quiet (next to no edge penalty), and only a pause
            # much too short (both breaths of a pause gone) sends it to review
            assert ev["score_parts"].get("edge", 1.0) >= 0.9, (m.key, ev["score_parts"])
            assert m.score >= prm.review_below or "short_pause" in m.flags, (m.key, m.score, m.flags)
    assert (n_tone if room_tone else n_close) >= 10, (n_close, n_tone)


# ---------------------------------------------------------------------------
# (a) a breath that nothing parts from the word stays with it
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("room", ROOMS)
def test_breath_stuck_to_a_word_stays_with_it(room):
    """An inhale running into the word: no cut between them (it would land in
    the breath and take the word's start hidden under it); the breath is kept
    and flagged where the planner tells it from the word, or kept as the
    word's start where it cannot. A seam told to remove its breath keeps the
    pause and the cut as they are, with room tone in place of the breath's
    sound (but for what of it lies inside the word); without room tone it cuts
    at the transition, and says so where that leaves the pause short."""
    n_kept = 0
    for seed in SEEDS:
        tk, f = scene(seed, room, "stuck")
        p = project(tk, seed)
        res = plan(tk, f, p, explain=True)
        pl = res.plan
        a = audit_plan(tk, p, pl.segments, pl.seams, set())
        whole(a)
        for ev in tk.breaths:
            if ev.meta.get("exhale"):
                continue
            sp = tk.audible(ev, 3.0)
            assert heard(tk, pl, ev) >= sp[1] - sp[0] - 0.03, (seed, sp)
        for b0, b1, key, _ in a.breath_unflagged:
            # kept without the flag only where the planner took it for the word's start
            assert not any(x[1] > b0 and x[0] < b1 for x in res.evidence[key]["breaths"]), (seed, key)
        for m in pl.seams:
            if "breath_kept" not in m.flags:
                continue
            n_kept += 1
            R = pl.segments[m.left + 1]
            w = min((w for w in tk.words if w.a0 >= R.src_start - 0.1), key=lambda w: w.a0)
            ev = min((e for e in tk.breaths if not e.meta.get("exhale")), key=lambda e: abs(e.end - w.a0))
            remove = {m.key: P.SeamAdjust(breaths="remove")}
            adj = plan(tk, f, p, adjust=remove)
            m1 = next(x for x in adj.seams if x.key == m.key)
            assert "breath_kept" not in m1.flags and {"adjusted", "room_tone"} <= set(m1.flags)
            assert (m1.pause, m1.removed_s) == (m.pause, m.removed_s)
            assert heard(tk, adj, ev) <= tk.audible(ev, 3.0)[1] - w.a0 + 0.006, (seed, m.key)
            same_elsewhere(pl, adj, m)
            off = plan(tk, f, p, P.PlanParams(room_tone=False), adjust=remove)
            m0 = next(x for x in off.seams if x.key == m.key)
            assert "breath_kept" not in m0.flags and "adjusted" in m0.flags
            assert off.segments[m.left + 1].a_in > R.a_in + 0.1
            assert m0.pause >= 0.5 * m0.target_pause or "short_pause" in m0.flags
    assert n_kept >= 2


# ---------------------------------------------------------------------------
# (d) breaths="keep" and per-seam adjustments
# ---------------------------------------------------------------------------
def inhale_seams(tk, pl):
    """(seam, inhale) for every seam whose right speech an inhale leads into."""
    out = []
    for ev in tk.breaths:
        if ev.meta.get("exhale"):
            continue
        sp = tk.audible(ev, 3.0)
        for m in pl.seams:
            L, R = pl.segments[m.left], pl.segments[m.left + 1]
            if L.src_end <= sp[1] and R.src_start >= sp[0] - 0.05 and R.a_in < sp[1] + 0.1:
                out.append((m, sp))
    return out


def kept_inhales(tk, f, p, keep):
    """The plan with breaths="keep" and its seams that kept the inhale before
    their right speech, with the inhale's sound."""
    pl = plan(tk, f, p, keep)
    whole(audit_plan(tk, p, pl.segments, pl.seams, set()))
    pairs = inhale_seams(tk, pl)
    assert len(pairs) >= 4
    kept = [(m, sp) for m, sp in pairs if pl.segments[m.left + 1].a_in <= sp[0] + 0.002]
    assert len(kept) >= len(pairs) - 1, (len(kept), len(pairs))
    return pl, kept


def same_elsewhere(pl0, pl1, m):
    """Only the two pieces of seam m changed (to rounding)."""
    assert len(pl0.segments) == len(pl1.segments)
    for k, (s0, s1) in enumerate(zip(pl0.segments, pl1.segments)):
        if k not in (m.left, m.left + 1):
            assert (s0.v_in, s0.n, s0.src_start, s0.src_end) == (s1.v_in, s1.n, s1.src_start, s1.src_end)
            assert (s0.a_in, s0.a_out) == pytest.approx((s1.a_in, s1.a_out), abs=1e-9)


@pytest.mark.parametrize("room", ROOMS)
def test_keep_mode_keeps_the_inhales_and_a_seam_can_keep_its_own(room):
    keep = P.PlanParams(breaths="keep")
    for seed in SEEDS:
        tk, f = scene(seed, room)
        p = project(tk, seed)
        pl, kept = kept_inhales(tk, f, p, keep)
        for m, sp in kept:
            assert "breath_kept" in m.flags
        # with breaths="remove", a seam told to keep its inhale does; nothing else changes
        m, sp = kept[0]
        base = plan(tk, f, p)
        adj = plan(tk, f, p, adjust={m.key: P.SeamAdjust(breaths="keep")})
        m1 = next(x for x in adj.seams if x.key == m.key)
        assert "breath_kept" in m1.flags and "adjusted" in m1.flags
        assert adj.segments[m.left + 1].a_in <= sp[0] + 0.002
        same_elsewhere(base, adj, m)
        whole(audit_plan(tk, p, adj.segments, adj.seams, set()))


@pytest.mark.parametrize("room", ROOMS)
def test_a_seam_told_to_remove_its_inhale_does_in_keep_mode(room):
    keep = P.PlanParams(breaths="keep")
    for seed in SEEDS:
        tk, f = scene(seed, room)
        p = project(tk, seed)
        pl, kept = kept_inhales(tk, f, p, keep)
        m, sp = kept[0]
        adj = plan(tk, f, p, keep, adjust={m.key: P.SeamAdjust(breaths="remove")})
        m1 = next(x for x in adj.seams if x.key == m.key)
        assert "breath_kept" not in m1.flags and "adjusted" in m1.flags
        assert heard(tk, adj, next(ev for ev in tk.breaths if tk.audible(ev, 3.0) == sp)) <= 0.003
        same_elsewhere(pl, adj, m)
        whole(audit_plan(tk, p, adj.segments, adj.seams, set()))


def test_keep_never_shortens_the_pause_nor_removes_more():
    """Every cut of a few talks (words removed; breaths and clicks in the
    pauses, room tone in place of some; breaths right next to and stuck to the
    words), told to keep its breaths one cut at a time in a reel that removes
    them: its pause is never shorter and no more is removed than without the
    choice, but for the frame grid: keeping an inhale can move pause time from
    one side of the cut to the other, and the two sides round to the frame
    differently (at most one frame)."""
    from tests.test_engine_planner import removals, scene as talk

    sq = P.frame_s(FD30)
    cases = [(talk(seed, -55.0), removals(talk(seed, -55.0)[0], seed)) for seed in range(4)]
    cases += [(scene(seed, -50.0, kind), set()) for seed in SEEDS for kind in ("close", "stuck")]
    n = 0
    for (tk, f), rem in cases:
        p = project(tk, 0, rem)
        base = plan(tk, f, p)
        for m in base.seams:
            n += 1
            m1 = next(x for x in plan(tk, f, p, adjust={m.key: P.SeamAdjust(breaths="keep")}).seams
                      if x.key == m.key)
            assert m1.pause >= m.pause - sq - 1e-6, (m.key, m.pause, m1.pause, m.flags, m1.flags)
            assert m1.removed_s <= m.removed_s + sq + 1e-6, (m.key, m.removed_s, m1.removed_s)
    assert n >= 60


def test_remove_after_a_part_without_words_keeps_a_natural_pause():
    """The voice detector took a stretch of a pause for speech (no words there),
    and the inhale after it runs into the next word (kept with it): told to
    remove that breath, the seam keeps its pause and cut, room tone in place of
    the breath's sound, and removes no more than before (it used to cut at the
    transition and lose the breath's time: next to a part without words the
    pause is not judged, so nothing said so)."""
    from app import cuts as cutlib
    from app.models import CutParams

    n = 0
    for room in (-65.0, -55.0):
        tk = close_breath_talk(2, room, n_sentences=4, lead_gap_s=(0.0, 0.02), trail_gap_s=(0.0, 0.04),
                               silence_s=(2.2, 2.4), stuck_s=(0.01, 0.03))
        f = F.analyze(tk.scene.x, tk.scene.sr)
        p = talk_project(tk, seed=2, silence_cuts=False)
        dur = tk.scene.x.size / tk.scene.sr
        regs = sorted([(max(0.0, w.a0 - 0.03), min(dur, w.a1 + 0.03)) for w in tk.words]
                      + [(tk.words[3].a1 + 0.5, tk.words[3].a1 + 1.7)])
        p.cut_params = CutParams()
        p.silences = cutlib.recompute_auto(p, regs, p.cut_params)
        p.cuts = cutlib.build_auto_cuts(p.silences, p.cut_params)
        base = plan(tk, f, p)
        for m in base.seams:
            if not {"nonspeech", "breath_kept"} <= set(m.flags):
                continue
            n += 1
            adj = plan(tk, f, p, adjust={m.key: P.SeamAdjust(breaths="remove")})
            m1 = next(x for x in adj.seams if x.key == m.key)
            assert {"adjusted", "room_tone"} <= set(m1.flags) and "breath_kept" not in m1.flags
            assert (m1.pause, m1.removed_s) == (m.pause, m.removed_s)
            w = tk.words[4]
            ev = min((e for e in tk.breaths if not e.meta.get("exhale")), key=lambda e: abs(e.end - w.a0))
            assert heard(tk, adj, ev) <= tk.audible(ev, 3.0)[1] - w.a0 + 0.006
            same_elsewhere(base, adj, m)
    assert n == 2
