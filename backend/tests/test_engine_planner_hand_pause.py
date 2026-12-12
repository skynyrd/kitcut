"""A pause asked for by hand at one cut (``SeamAdjust.pause``).

It is the pause that cut leaves, as ``Seam.pause`` measures it, not a target
for the automatic placement. Asked for the pause a cut has plus k frames, the
cut gets exactly that when the material allows (on one frame grid every
pause is a whole number of frames from another); otherwise the nearest pause
it can have, flagged ``pause_limited``: on the asked side of the pause it has,
never past the asked one, with which way and what stops each side in the
plan's statistics and in the cut's evidence. Every other cut stays exactly
where it was, and frames and breaths asked for at the same cut still apply.

Each cut of a few synthetic talks is asked for one, two and three frames
more and less, one cut at a time: cuts between words, next to breaths (kept,
removed, replaced by room tone), next to removed words, inside speech, next
to a part without speech, placed by hand, and the junction of two clips.
"""
from fractions import Fraction
from functools import lru_cache

import pytest

from app.engine import features as F
from app.engine import plan as P
from app.engine import planner as PL
from app.models import CutKind, CutRegion, CutSource
from tests.engine_synth import audit_plan, close_breath_talk, talk_project, talk_scene
from tests.test_engine_planner_reel import FD25, FD30, reel

SQ = 1 / 30
TOL = 2e-4  # Seam.pause is rounded to 0.1 ms
KS = (1, -1, 2, -2, 3, -3)
REMOVED = frozenset({9, 10, 21, 33, 34, 35})
WHY = {"breath", "click", "removed", "all", "edge", "words", "kept", "tight", "manual", "nonspeech", "piece"}


@lru_cache(maxsize=None)
def scene(kind: str, seed: int):
    """talk: words, some removed; room: removed breaths replaced by room tone;
    close: breaths right next to the words."""
    if kind == "close":
        tk = close_breath_talk(seed, -55.0)
    else:
        tk = talk_scene(seed, -55.0 if kind == "room" else -60.0)
    return tk, F.analyze(tk.scene.x, tk.scene.sr)


def project(kind: str, seed: int):
    tk, f = scene(kind, seed)
    return tk, f, talk_project(tk, seed=seed, removed=set(REMOVED) if kind == "talk" else set())


def plan(tk, f, p, adjust=None, prm=None):
    prm = prm or P.PlanParams()
    pl = PL.plan_clip(p, f, prm, fd=FD30, audio=tk.scene.x, adjust=adjust)
    assert P.problems(pl.segments, pl.seams, {p.id: FD30}, FD30, prm) == []
    return pl


def seam(pl, key):
    return next(m for m in pl.seams if m.key == key)


def unchanged_but(base, pl, j: int, fds=None, seq_fd=FD30, grid: bool = True):
    """Every piece and every cut as in ``base`` but the cut after piece j: its
    two pieces keep their other ends (the cuts next to it stay put). Without
    one grid, the first frame of a clip of another frame rate moves its first
    piece's frame lattice: the pieces and cuts of that clip may move by under
    a frame (and only them)."""
    fds = fds or {}
    assert len(pl.segments) == len(base.segments)
    moved = None if grid else base.segments[j + 1].clip_id
    if moved is not None and Fraction(*fds[moved]) == Fraction(*seq_fd):
        moved = None
    sq = P.frame_s(seq_fd)
    for i, (a, b) in enumerate(zip(base.segments, pl.segments)):
        fd = fds.get(a.clip_id, seq_fd)
        if a.clip_id == moved and i != j:
            assert b.clip_id == moved and abs(P.p_out(a, fd, seq_fd) - P.p_out(b, fd, seq_fd)) < sq
            assert abs(a.a_in - b.a_in) < sq if i != j + 1 else True
        elif i == j:
            assert (a.clip_id, a.v_in, a.a_in) == (b.clip_id, b.v_in, b.a_in)
        elif i == j + 1:
            assert P.p_out(a, fd, seq_fd) == P.p_out(b, fd, seq_fd) and a.a_out == b.a_out
        else:
            assert a == b
    for a, b in zip(base.seams, pl.seams):
        if a.left != j:
            da, db = a.to_dict(), b.to_dict()
            # a neighbouring piece that got short can make the next cut choppy
            for d in (da, db):
                d.pop("score")
                d["flags"] = [x for x in d["flags"] if x != "choppy"]
            if base.segments[a.left].clip_id == moved:
                assert abs(da.pop("pause") - db.pop("pause")) < sq
                assert abs(da.pop("removed_s") - db.pop("removed_s")) < sq
                for d in (da, db):
                    d.pop("delta")
                    d.pop("xfade")
                    d.pop("patches")
            assert da == db


def outcome(base, pl, key: str, k: int, sq: float = SQ, grid: bool = True, **kw) -> str:
    """The cut ``key`` asked for its pause in ``base`` plus k frames: exactly
    that, or limited, flagged and on the asked side. Nothing else moved.
    Returns "exact", "longer" or "shorter" (the way it is limited). Without
    one ``grid`` (a clip of another frame rate moves by its own frames) a
    pause within half a frame of the asked one, not flagged, counts as exact."""
    m0, m = seam(base, key), seam(pl, key)
    want = m0.pause + k * sq
    lim = pl.stats.get("pause_limits", {}).get(key)
    assert "adjusted" in m.flags
    if abs(m.pause - want) <= TOL or not grid and abs(m.pause - want) <= 0.5 * sq + TOL and lim is None:
        assert "pause_limited" not in m.flags and lim is None, (key, k)
        res = "exact"
    else:
        assert "pause_limited" in m.flags, (key, k, m0.pause, want, m.pause)
        res = "longer" if k > 0 else "shorter"
        assert lim["way"] == res and lim["pause"] == pytest.approx(m.pause, abs=TOL)
        assert lim["asked"] == pytest.approx(max(0.0, want), abs=TOL)
        assert set(lim["why"]) == {"left", "right"} and set(lim["why"].values()) <= WHY
        # never the wrong way, short of the asked pause (past it, it would not be limited)
        if k > 0:
            assert m0.pause - TOL <= m.pause <= want - 1e-3, (key, k, m0.pause, m.pause)
        else:
            assert want + 1e-3 <= m.pause <= m0.pause + TOL, (key, k, m0.pause, m.pause)
    unchanged_but(base, pl, m0.left, grid=grid, **kw)
    return res


@pytest.mark.parametrize("kind,seed", [("talk", 1), ("talk", 2), ("talk", 3), ("room", 101), ("close", 0),
                                       ("close", 1)])
def test_every_cut_a_few_frames_either_way(kind, seed):
    tk, f, p = project(kind, seed)
    base = plan(tk, f, p)
    seen = set()
    for m in base.seams:
        for k in KS:
            want = m.pause + k * SQ
            if want < 0:
                continue
            pl = plan(tk, f, p, adjust={m.key: P.SeamAdjust(pause=want)})
            seen.add(outcome(base, pl, m.key, k))
    assert "exact" in seen


def test_the_kinds_of_cuts_covered():
    """The talks above hold every kind of cut this is about."""
    flags, modes = set(), set()
    for kind, seed in [("talk", 1), ("talk", 2), ("room", 101), ("close", 0)]:
        tk, f, p = project(kind, seed)
        res = PL._plan(p, f, P.PlanParams(), FD30, None, None, tk.scene.x, None, explain=True)
        for m in res.plan.seams:
            flags |= set(m.flags)
            sides = res.evidence[m.key]["sides"]
            modes |= {sides["left"]["mode"], sides["right"]["mode"]}
            if m.patches:
                flags.add("patched")
    # (no level_jump: these talks have no step in the voice's level, and the flag places nothing)
    assert {"room_tone", "patched", "breath_close", "tight"} <= flags
    assert {"pause", "close", "tight"} <= modes


def test_the_pause_it_has_changes_nothing():
    tk, f, p = project("talk", 1)
    base = plan(tk, f, p)
    for m in base.seams:
        pl = plan(tk, f, p, adjust={m.key: P.SeamAdjust(pause=m.pause)})
        assert pl.segments == base.segments
        m1 = seam(pl, m.key)
        assert m1.pause == m.pause and m1.delta == m.delta and "pause_limited" not in m1.flags


def test_limits_both_ways_say_what_stops_them():
    """No pause at all: down to the decay and the pre-roll every cut keeps
    next to the words (or a breath kept with them), never into the words. Five
    seconds: as far as the quiet next to the words goes."""
    prm = P.PlanParams()
    tk, f, p = project("talk", 1)
    res = PL._plan(p, f, prm, FD30, None, None, tk.scene.x, None, explain=True)
    base = res.plan
    ways = {}
    for m in base.seams:
        for want in (0.0, 5.0):
            adj = {m.key: P.SeamAdjust(pause=want)}
            pl = plan(tk, f, p, adjust=adj)
            m1 = seam(pl, m.key)
            lim = pl.stats.get("pause_limits", {}).get(m.key)
            if want == 0.0:
                assert m1.pause <= m.pause + TOL
                if lim is None:
                    assert m1.pause <= 0.5 * SQ + TOL
                else:
                    assert lim["way"] == "shorter" and m1.pause > 0.5 * SQ
                    ways.setdefault("shorter", set()).update(lim["why"].values())
                    sides = res.evidence[m.key]["sides"]
                    if set(lim["why"].values()) == {"words"} and sides["left"]["mode"] == sides["right"]["mode"] \
                            == "pause" and "breath_close" not in m1.flags:  # (a cut next to a breath may be closer)
                        assert m1.pause >= min(m.pause, prm.tail_min_s + prm.lead_min_s) - TOL
            else:
                assert lim is not None and lim["way"] == "longer" and m1.pause >= m.pause - TOL
                ways.setdefault("longer", set()).update(lim["why"].values())
            # the cut's evidence says the same
            ev = PL.explain_seam(p, f, P.PlanParams(), m.key, fd=FD30, audio=tk.scene.x, adjust=adj)["pause_by_hand"]
            assert ev["asked"] == want and ev["pause"] == pytest.approx(m1.pause, abs=TOL)
            assert ev["automatic"] == pytest.approx(m.pause, abs=TOL)
            assert ev["limited"] == (lim["way"] if lim else None)
            if lim:
                assert ev["why"] == lim["why"]
            # never into the words, whatever was asked
            a = audit_plan(tk, p, pl.segments, pl.seams, set(REMOVED))
            assert a.clipped == [] and a.leaks == []
    assert ways["shorter"] <= {"words", "kept", "tight"} and "words" in ways["shorter"]
    assert ways["longer"] <= {"breath", "click", "removed", "all", "edge", "tight"}
    assert {"breath", "removed", "all"} <= ways["longer"]


def test_frames_and_breaths_go_on_top_of_the_asked_pause():
    tk, f, p = project("talk", 1)
    base = plan(tk, f, p)
    done = 0
    for m in base.seams:
        want = m.pause + 2 * SQ
        only = plan(tk, f, p, adjust={m.key: P.SeamAdjust(pause=want)})
        if abs(seam(only, m.key).pause - want) > TOL:
            continue
        both = plan(tk, f, p, adjust={m.key: P.SeamAdjust(pause=want, left_frames=1, right_frames=-1)})
        L0, R0 = only.segments[m.left], only.segments[m.left + 1]
        L1, R1 = both.segments[m.left], both.segments[m.left + 1]
        assert (L1.v_in, L1.n) == (L0.v_in, L0.n + 1) and R1.v_in == R0.v_in - 1
        assert seam(both, m.key).pause == pytest.approx(want + 2 * SQ, abs=TOL)
        done += 1
    assert done >= 5
    # breaths kept at one cut: the pause is counted from that cut as it is with them
    tk, f, p = project("room", 101)
    base = plan(tk, f, p)
    for m in [x for x in base.seams if x.patches][:2]:
        keep = plan(tk, f, p, adjust={m.key: P.SeamAdjust(breaths="keep")})
        for k in (1, -1, 2, -2):
            want = seam(keep, m.key).pause + k * SQ
            pl = plan(tk, f, p, adjust={m.key: P.SeamAdjust(pause=want, breaths="keep")})
            outcome(keep, pl, m.key, k)
            assert seam(pl, m.key).patches == []


def one_sided(seed: int = 1):
    """A talk where one cut starts at the end of b-roll (nothing but picture
    before it: the left side has no speech to measure from) and ends next to
    words."""
    tk, f, p = project("talk", seed)
    gap = max(range(len(tk.words) - 1), key=lambda i: tk.words[i + 1].a0 - tk.words[i].a1
              if not {i, i + 1} & REMOVED else 0.0)
    a, b = tk.words[gap].a1, tk.words[gap + 1].a0
    mid = round(0.5 * (a + b), 3)
    cuts = [c for c in p.cuts if c.end < a or c.start > b]
    cuts += [CutRegion(id="broll", start=round(a + 0.1, 3), end=mid, kind=CutKind.nonspeech),
             CutRegion(id="pause", start=mid, end=round(b - 0.1, 3))]
    p.cuts = sorted(cuts, key=lambda c: c.start)
    return tk, f, p, P.cut_key(p.id, round(a + 0.1, 3), round(b - 0.1, 3))


def test_a_cut_with_speech_on_one_side_only():
    tk, f, p, key = one_sided()
    res = PL._plan(p, f, P.PlanParams(), FD30, None, None, tk.scene.x, None, explain=True)
    base = res.plan
    sides = res.evidence[key]["sides"]
    assert (sides["left"]["mode"], sides["right"]["mode"]) == ("free", "pause")
    assert "nonspeech" in seam(base, key).flags
    got = {outcome(base, plan(tk, f, p, adjust={key: P.SeamAdjust(pause=seam(base, key).pause + k * SQ)}), key, k)
           for k in KS}
    assert "exact" in got
    # far beyond: limited, the side without speech says so
    pl = plan(tk, f, p, adjust={key: P.SeamAdjust(pause=5.0)})
    lim = pl.stats["pause_limits"][key]
    assert lim["way"] == "longer" and lim["why"]["left"] == "nonspeech"


def test_a_cut_placed_by_hand_in_the_editor():
    tk, f, p = project("talk", 1)
    w0, w1 = tk.words[12], tk.words[13]
    c = CutRegion(id="m1", start=round(w0.a0 - 0.033, 3), end=round(w1.a1 + 0.041, 3), source=CutSource.manual)
    p.cuts = sorted([x for x in p.cuts if x.end < c.start - 0.2 or x.start > c.end + 0.2] + [c],
                    key=lambda x: x.start)
    key = P.cut_key(p.id, c.start, c.end)
    base = plan(tk, f, p)
    assert "manual" in seam(base, key).flags
    for k in KS:
        pl = plan(tk, f, p, adjust={key: P.SeamAdjust(pause=seam(base, key).pause + k * SQ)})
        if outcome(base, pl, key, k) != "exact":
            assert set(pl.stats["pause_limits"][key]["why"].values()) == {"manual"}


@pytest.mark.parametrize("fds,silence_cuts", [((FD30, FD30), True), ((FD30, FD30), False),
                                              ((FD30, FD25), True), ((FD30, FD25, FD30), True)])
def test_a_junction_a_few_frames_either_way(fds, silence_cuts):
    _, _, base = reel(fds, silence_cuts=silence_cuts)
    sq = P.frame_s(base.seq_fd)
    seen = set()
    for j in [m for m in base.seams if m.kind == "junction"]:
        for k in KS:
            _, _, pl = reel(fds, adjust={j.key: P.SeamAdjust(pause=j.pause + k * sq)}, silence_cuts=silence_cuts)
            assert P.problems(pl.segments, pl.seams, pl.fds, pl.seq_fd, P.PlanParams()) == []
            seen.add(outcome(base, pl, j.key, k, sq, grid=len(set(fds)) == 1, fds=base.fds, seq_fd=base.seq_fd))
    assert "exact" in seen


def test_junction_limits():
    """A junction keeps the decay after the last word and the pre-roll before
    the next (its crossfade is long); it lengthens over the quiet beyond them."""
    prm = P.PlanParams()
    _, _, base = reel((FD30, FD30))
    j = next(m for m in base.seams if m.kind == "junction")
    _, _, pl = reel((FD30, FD30), adjust={j.key: P.SeamAdjust(pause=0.0)})
    m = seam(pl, j.key)
    lim = pl.stats["pause_limits"][j.key]
    assert lim == {"way": "shorter", "pause": m.pause, "asked": 0.0, "why": {"left": "words", "right": "words"}}
    assert prm.tail_min_s + prm.lead_min_s - SQ < m.pause <= prm.tail_min_s + prm.lead_min_s + SQ
    assert "pause_limited" in m.flags
    unchanged_but(base, pl, j.left)
    _, _, pl = reel((FD30, FD30), adjust={j.key: P.SeamAdjust(pause=5.0)})
    m = seam(pl, j.key)
    lim = pl.stats["pause_limits"][j.key]
    assert lim["way"] == "longer" and m.pause > j.pause and set(lim["why"].values()) <= WHY
    # frames on top of a junction's pause
    want = j.pause + 2 * SQ
    _, _, only = reel((FD30, FD30), adjust={j.key: P.SeamAdjust(pause=want)})
    _, _, both = reel((FD30, FD30), adjust={j.key: P.SeamAdjust(pause=want, left_frames=-1, right_frames=1)})
    assert seam(only, j.key).pause == pytest.approx(want, abs=TOL)
    assert seam(both, j.key).pause == pytest.approx(want - 2 * SQ, abs=TOL)
    assert both.segments[j.left].n == only.segments[j.left].n - 1
    assert both.segments[j.left + 1].v_in == only.segments[j.left + 1].v_in + 1


def test_no_pause_asked_no_change():
    """The plan without any pause asked for by hand is the automatic one,
    statistics included (nothing about limits in them)."""
    tk, f, p = project("talk", 1)
    base = plan(tk, f, p)
    assert "pause_limits" not in base.stats
    m = base.seams[3]
    pl = plan(tk, f, p, adjust={m.key: P.SeamAdjust(left_frames=1)})
    assert "pause_limits" not in pl.stats
    _, _, r = reel((FD30, FD30))
    assert "pause_limits" not in r.stats
