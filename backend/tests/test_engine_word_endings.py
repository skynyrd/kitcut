"""Word endings that sound like breaths (synthetic audio, fixed seeds).

The release and aspiration of a final stop after its closure, a long devoiced
final consonant and a whispered final syllable are breath-like noise right
after a word, but they are part of it: the breath finder does not report them,
and the planner keeps them with the word and counts the pause from their end.
Real breaths around them still go: a faint exhale after a word, an inhale
running into the next word, a breath standing free in a pause.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pytest

from app import cuts as cutlib
from app.engine import features as F
from app.engine import plan as P
from app.engine import planner as PL
from app.engine.breaths import find_breaths
from app.models import CutParams, Project, Segment as MSeg, Word
from tests.engine_synth import Event, Scene, SceneBuilder, VOWELS, audible_span, heard, peak_above_floor_db

FD30 = (1, 30)
ENDINGS = ("aspirated", "devoiced", "whispered")
ROOMS = (-65.0, -55.0)


@dataclass
class EndingScene:
    scene: Scene
    words: list[tuple[float, float]]  # voiced part of each word (start, end)
    endings: list[Event]              # what follows each word (an ending, or an exhale)
    breaths: list[Event]              # inhales before words and breaths standing free in pauses


def ending_scene(kind: str, seed: int, room: float, *, n: int = 8, speech_db: float = -16.0,
                 slow_whisper: bool = False) -> EndingScene:
    """n words, each followed by ``kind``, then a pause of 0.7-1.0 s holding an
    inhale running into the next word (after every third word) or a breath
    standing free (after the next ones).

    aspirated: final stop (closure 30-100 ms, burst) whose release runs into
    0.12-0.25 s of aspiration that starts at its loudest and falls 25-40 dB;
    devoiced: a 0.15-0.3 s voiceless final consonant starting in the vowel's
    decay; whispered: a whispered final syllable (vowel-shaped noise with an
    attack of 8-15 ms, as the voice stops in the vowel's decay or released
    from a final stop; with ``slow_whisper`` an attack of 40-60 ms after a
    30-60 ms gap: a sound only the voice detector can tell from a breath);
    exhale: a faint exhale 20-120 ms after the word (a breath)."""
    b = SceneBuilder(seed=seed)
    rng = np.random.default_rng(seed + 31)
    t = 0.5
    words, ends, brs = [], [], []
    for i in range(n):
        lvl = speech_db + rng.uniform(-2, 2)
        n_syl = int(rng.integers(1, 3))
        k0 = len(b.events)
        if kind == "aspirated":
            b.word(t, level_db=lvl, n_syl=n_syl, final_stop=True)
            burst = b.events[-1]
            ev = b.voiceless(burst.start + 0.003, rng.uniform(0.12, 0.25), level_db=lvl - rng.uniform(8, 14),
                             attack=0.003, fall_db=rng.uniform(25, 40))
        elif kind == "devoiced":
            b.word(t, level_db=lvl, n_syl=n_syl)
            sy = [e for e in b.events if e.kind == "syllable"][-1]
            ev = b.voiceless(sy.end - 0.6 * sy.meta["decay"], rng.uniform(0.15, 0.3), level_db=lvl - rng.uniform(12, 18),
                             attack=0.01, hold=rng.uniform(0.03, 0.08), fall_db=rng.uniform(20, 30))
        elif kind == "whispered":
            stop = not slow_whisper and i % 2 == 1  # a stop consonant before the whispered vowel (-ti, -ki)
            b.word(t, level_db=lvl, n_syl=n_syl, final_stop=stop)
            sy = [e for e in b.events if e.kind == "syllable"][-1]
            if slow_whisper:
                t0, at = sy.end + rng.uniform(0.03, 0.06), rng.uniform(0.04, 0.06)
            elif stop:
                t0, at = b.events[-1].start + 0.003, rng.uniform(0.008, 0.015)
            else:  # the vowel goes on whispered as the voice stops
                t0, at = sy.end - 0.5 * sy.meta["decay"], rng.uniform(0.008, 0.015)
            ev = b.voiceless(t0, at + 0.08 + rng.uniform(0.08, 0.12), level_db=lvl - rng.uniform(10, 15),
                             attack=at, hold=0.08, fall_db=30.0, vowel=str(rng.choice(list(VOWELS))))
        else:  # exhale
            _, e = b.word(t, level_db=lvl, n_syl=n_syl)
            ev = b.breath(e + rng.uniform(0.02, 0.12), rng.uniform(0.25, 0.45), level_db=lvl - rng.uniform(18, 24),
                          exhale=True)
        sy = [e for e in b.events if e.kind == "syllable"][-1]
        words.append((b.events[k0].start, sy.end))
        ends.append(ev)
        t = ev.end + rng.uniform(0.7, 1.0)
        if i % 3 == 1:
            bd = rng.uniform(0.2, 0.35)
            brs.append(b.breath(t - bd - rng.uniform(0.0, 0.02), bd, level_db=lvl - rng.uniform(14, 22)))
        elif i % 3 == 2:
            bd = rng.uniform(0.2, 0.3)
            brs.append(b.breath(0.5 * (ev.end + t) - bd / 2, bd, level_db=lvl - rng.uniform(14, 22),
                                exhale=bool(i % 2)))
    return EndingScene(b.render(t + 0.6, room_db=room), words, ends, brs)


@lru_cache(maxsize=None)
def scene(kind: str, seed: int, room: float, slow_whisper: bool = False):
    es = ending_scene(kind, seed, room, slow_whisper=slow_whisper)
    return es, F.analyze(es.scene.x, es.scene.sr)


def project(es: EndingScene, *, regions_cover_endings: bool, give_regions: bool) -> Project:
    """Recogniser-like words (voiced part ± 30 ms) and the app's automatic
    silence cuts from voice-detector-like regions (words ± 30 ms; with
    ``regions_cover_endings`` up to the end of each ending, else missing it).
    ``give_regions``: the project keeps the regions (``speech_regions``)."""
    rng = np.random.default_rng(5)
    dur = es.scene.x.size / es.scene.sr
    ws = [Word(text=f" w{i}" + ("." if i % 3 == 2 else ""), start=round(s + rng.uniform(-0.03, 0.03), 3),
               end=round(e + rng.uniform(-0.03, 0.03), 3)) for i, (s, e) in enumerate(es.words)]
    p = Project(id="clip", name="clip", source_filename="s.mp4", duration=dur, fps=30.0,
                segments=[MSeg(id=0, start=ws[0].start, end=ws[-1].end,
                               text="".join(w.text for w in ws).strip(), words=ws)])
    regs = [(max(0.0, s - 0.03), min(dur, (ev.end if regions_cover_endings else e) + 0.03))
            for (s, e), ev in zip(es.words, es.endings)]
    params = CutParams()
    p.silences = cutlib.recompute_auto(p, regs, params)
    p.cut_params = params
    p.cuts = cutlib.build_auto_cuts(p.silences, params)
    if give_regions:
        p.speech_regions = regs
    return p


def plan(es, f, p):
    pl = PL.plan_clip(p, f, P.PlanParams(), fd=FD30, audio=es.scene.x)
    assert P.problems(pl.segments, pl.seams, {p.id: FD30}, FD30, P.PlanParams()) == []
    return pl


def overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def check_breaths_go(es: EndingScene, pl, extra: list[Event] = ()) -> None:
    """Every audible breath that lay in a cut gap is out of the result (cut
    away or its sound replaced by room tone), or its seam says it was kept
    (``breath_kept``: no room to cut it away)."""
    segs, seams = pl.segments, pl.seams
    for ev in list(es.breaths) + list(extra):
        sp = audible_span(es.scene, ev, 3.0)
        if sp is None or peak_above_floor_db(es.scene, ev) < 9.0:
            continue
        for m in seams:
            L, R = segs[m.left], segs[m.left + 1]
            if overlap(sp, (L.src_end, R.src_start)) <= 0.0:
                continue
            for t in (L.a_out, R.a_in):
                assert not (sp[0] + 0.002 < t < sp[1] - 0.002), ("seam point inside a breath", sp, m.key)
            kept = heard(sp, (L, R), m.patches)  # (room tone over a breath: its sound is gone)
            assert kept <= 0.01 or "breath_kept" in m.flags, ("breath kept", sp, m.key, kept)


# ---------------------------------------------------------------------------
# The breath finder
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("room", ROOMS)
@pytest.mark.parametrize("kind", ENDINGS)
def test_breath_finder_leaves_word_endings_alone(kind, room):
    for seed in range(3):
        es, f = scene(kind, seed, room)
        found = find_breaths(f)
        for ev in es.endings:
            sp = audible_span(es.scene, ev, 3.0)
            hit = [(d.start, d.end) for d in found if overlap(sp, (d.start, d.end)) > 0.02]
            assert hit == [], (kind, seed, sp, hit)
        # the inhales and the breaths standing free in the pauses are still found
        for ev in es.breaths:
            sp = audible_span(es.scene, ev, 3.0)
            assert any(overlap(sp, (d.start, d.end)) >= 0.5 * (sp[1] - sp[0]) for d in found), (kind, seed, sp)


@pytest.mark.parametrize("room", ROOMS)
def test_breath_finder_still_finds_a_faint_exhale_after_a_word(room):
    for seed in range(3):
        es, f = scene("exhale", seed, room)
        found = find_breaths(f)
        for ev in list(es.endings) + list(es.breaths):
            sp = audible_span(es.scene, ev, 3.0)
            assert any(overlap(sp, (d.start, d.end)) >= 0.5 * (sp[1] - sp[0]) for d in found), (seed, sp)


# ---------------------------------------------------------------------------
# The planner
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("regions", ["missing_endings", "none", "covering_endings"])
@pytest.mark.parametrize("kind", ENDINGS)
def test_planner_keeps_word_endings_and_counts_the_pause_from_their_end(kind, regions):
    """The voice detector's regions miss the endings (and the cuts start inside
    them), are not kept with the project, or cover the endings: either way
    each ending stays whole with its word, the pause is counted from the
    ending's end, and the real breaths go."""
    pauses = 0
    for seed in range(3):
        es, f = scene(kind, seed, -60.0)
        p = project(es, regions_cover_endings=regions == "covering_endings", give_regions=regions != "none")
        pl = plan(es, f, p)
        segs, seams = pl.segments, pl.seams
        fade_out = {m.left: m.xfade / 2 for m in seams}
        for i, ((s, e), ev) in enumerate(zip(es.words, es.endings)):
            k = next(k for k, sg in enumerate(segs) if sg.a_in <= 0.5 * (s + e) <= sg.a_out)
            L = segs[k]
            sp = audible_span(es.scene, ev, 0.0)
            assert sp[1] <= L.a_out - fade_out.get(k, 0.0) + 0.003, (kind, seed, i, sp, L.a_out)
            m = next((m for m in seams if m.left == k), None)
            if m is not None and m.kind == "pause" and i + 1 < len(es.words):
                R = segs[k + 1]
                meas = (L.a_out - sp[1]) + (es.words[i + 1][0] - R.a_in)
                assert abs(meas - m.pause) <= 0.03, (kind, seed, i, meas, m.pause)
                pauses += 1
        check_breaths_go(es, pl)
    assert pauses >= 12


def test_planner_removes_a_faint_exhale_after_a_word():
    for seed in range(3):
        es, f = scene("exhale", seed, -60.0)
        for give in (False, True):
            p = project(es, regions_cover_endings=False, give_regions=give)
            pl = plan(es, f, p)
            # the exhales after the last word lie in the clip's tail, not in a cut gap
            check_breaths_go(es, pl, extra=es.endings[:-1])


def test_speech_regions_keep_a_breathlike_ending_with_its_word():
    """A whispered final syllable that rises slowly after a short gap sounds
    like a breath to the breath finder; lying inside the voice detector's
    speech, it is kept with the word (and the pause counted from its end)."""
    kept_by_regions = pauses = 0
    for seed in range(3):
        es, f = scene("whispered", seed, -60.0, slow_whisper=True)
        found = find_breaths(f)
        p = project(es, regions_cover_endings=True, give_regions=True)
        pl = plan(es, f, p)
        segs, seams = pl.segments, pl.seams
        fade_out = {m.left: m.xfade / 2 for m in seams}
        for i, ((s, e), ev) in enumerate(zip(es.words, es.endings)):
            sp = audible_span(es.scene, ev, 0.0)
            k = next(k for k, sg in enumerate(segs) if sg.a_in <= 0.5 * (s + e) <= sg.a_out)
            L = segs[k]
            assert sp[1] <= L.a_out - fade_out.get(k, 0.0) + 0.003, (seed, sp, L.a_out)
            m = next((m for m in seams if m.left == k), None)
            if m is not None and m.kind == "pause" and i + 1 < len(es.words):
                meas = (L.a_out - sp[1]) + (es.words[i + 1][0] - segs[k + 1].a_in)
                assert abs(meas - m.pause) <= 0.03, (seed, i, meas, m.pause)
                pauses += 1
            if any(overlap(sp, (d.start, d.end)) >= 0.5 * (sp[1] - sp[0]) for d in found):
                kept_by_regions += 1
        check_breaths_go(es, pl)
    assert pauses >= 12
    assert kept_by_regions >= 6  # most of them only the regions tell from breaths
