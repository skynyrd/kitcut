"""Dead air and clip edges.

* `deadair.SoundMeter`: a long stretch without speech is dead air (quiet) or
  has sound in it (b-roll), judged on synthetic scenes against the clip's own
  floor and speech level: room tone, one cough, one creak, hum, music,
  laughter, typing, a running machine, quiet speech the detector missed; at
  different recording levels and in very quiet and very noisy rooms.
* `cuts.classify` / `cuts.build_auto_cuts`: dead air is cut like a pause, the
  head and tail of a clip are trimmed to a lead-in / lead-out, each behaviour
  can be switched off, and with both off everything is exactly as before
  (the old functions are kept below as the reference).
* Through the API (speech detection stubbed, the meter stubbed or real): the
  new cuts are ordinary automatic cuts — a deleted one stays restored through
  settings changes and comes back on reset; reel defaults; stored old
  settings; split halves; seconds removed by kind.
"""
from __future__ import annotations

import random
import uuid
import wave
from functools import lru_cache

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import cuts as cutlib
from app import deadair
from app import main as main_mod
from app import storage
from app.engine import features as F
from app.main import app
from app.models import (
    CutKind,
    CutMode,
    CutParams,
    CutRegion,
    CutSource,
    Project,
    Reel,
    Segment,
    SilenceGap,
    SilenceKind,
    Word,
)
from tests.engine_synth import SceneBuilder, _raised

# ---------------------------------------------------------------------------
# The meter on synthetic scenes
# ---------------------------------------------------------------------------

GAP = (5.0, 15.0)  # the stretch without speech, between two runs of talk
DUR = 20.0


def _talk(b: SceneBuilder, rng, speech_db: float, t0: float, t1: float) -> list[tuple[float, float]]:
    spans = []
    t = t0
    while True:
        s, e = b.word(t, level_db=speech_db + rng.uniform(-2, 2), n_syl=int(rng.integers(1, 4)),
                      f0=rng.uniform(100, 140))
        spans.append((s, e))
        t = e + rng.uniform(0.10, 0.30)
        if t > t1 - 0.5:
            return spans


def _note(b: SceneBuilder, t0: float, dur: float, level_db: float, f0: float) -> None:
    """A plucked harmonic note (music)."""
    n = int(dur * b.sr)
    t = np.arange(n) / b.sr
    sig = sum((0.6**k) * np.sin(2 * np.pi * f0 * (k + 1) * t + k) for k in range(6))
    sig = sig / np.sqrt(np.mean(sig**2))
    env = np.exp(-t / (dur * 0.8))
    na = int(0.01 * b.sr)
    env[:na] *= _raised(na)
    env[-1] = 0.0
    b._add(t0, sig, env, level_db, "music")


def _fill_room(b, rng, lv):
    pass


def _fill_cough(b, rng, lv):  # one cough: two noise bursts, 0.5 s in all
    b.burst(9.6, 0.25, level_db=lv["event"])
    b.burst(9.9, 0.18, level_db=lv["event"] - 6)


def _fill_creak(b, rng, lv):  # one creak: irregular clicks over 0.6 s
    t = 8.0
    while t < 8.6:
        b.click(t, level_db=lv["event"], style="single")
        t += rng.uniform(0.015, 0.06)


def _fill_music(b, rng, lv):  # notes all through the stretch
    notes = [196, 220, 247, 262, 294, 330, 349, 392]
    t = GAP[0] + 0.1
    while t < GAP[1] - 0.2:
        _note(b, t, 0.45, lv["music"], notes[int(rng.integers(0, len(notes)))])
        t += 0.4


def _fill_laughter(b, rng, lv):  # "ha ha ha" bursts with short pauses
    t = GAP[0] + 0.4
    while t < GAP[1] - 1.0:
        for _ in range(int(rng.integers(4, 7))):
            ev = b.syllable(t, level_db=lv["laugh"], f0=rng.uniform(200, 260), vowel="a",
                            attack=0.01, sustain=rng.uniform(0.06, 0.1), decay=0.05)
            b.breath(ev.end, 0.06, level_db=lv["laugh"] - 10)
            t = ev.end + rng.uniform(0.06, 0.1)
        t += rng.uniform(0.3, 0.6)


def _fill_typing(b, rng, lv):  # keystrokes every 0.12-0.3 s
    t = GAP[0] + 0.3
    while t < GAP[1] - 0.3:
        b.click(t, level_db=lv["typing"], style="smack")
        t += rng.uniform(0.12, 0.3)


def _fill_machine(b, rng, lv):  # a machine running for 7 s of the 10
    b.steady_noise(GAP[0] + 1.0, 7.0, level_db=lv["event"] - 6)


def _fill_quiet_speech(b, rng, lv):  # a few words only 6 dB over the room
    t = 8.0
    while t < 11.0:
        _s, e = b.word(t, level_db=lv["quiet"], n_syl=2, f0=rng.uniform(100, 140))
        t = e + rng.uniform(0.1, 0.25)


FILLS = {
    "room": _fill_room,
    "cough": _fill_cough,
    "creak": _fill_creak,
    "music": _fill_music,
    "laughter": _fill_laughter,
    "typing": _fill_typing,
    "machine": _fill_machine,
    "quiet_speech": _fill_quiet_speech,
}
DEAD_AIR = {"room", "cough", "creak"}  # everything else is not dead air

ROOMS = {  # (room tone, speech) RMS dBFS
    "normal": (-60.0, -16.0),
    "very_quiet": (-88.0, -20.0),
    "very_noisy": (-38.0, -16.0),
}


def _levels(room: float, speech: float) -> dict:
    """Event levels: clearly over the room, below the speech."""
    return dict(event=max(room + 25, speech - 15), music=max(room + 18, speech - 14),
                laugh=speech - 6, typing=max(room + 22, speech - 22), quiet=room + 6)


@lru_cache(maxsize=None)
def scene(fill: str, room: str = "normal", hum: bool = False, gain_db: float = 0.0, seed: int = 3):
    """(features, stretch start, stretch end): talk, a 10 s stretch holding
    `fill`, talk. The stretch runs between the speech detector's likely edges
    (the words ± 30 ms)."""
    room_db, speech_db = ROOMS[room]
    rng = np.random.default_rng(seed)
    b = SceneBuilder(seed=seed)
    before = _talk(b, rng, speech_db, 0.4, GAP[0])
    after = _talk(b, rng, speech_db, GAP[1], DUR)
    FILLS[fill](b, rng, _levels(room_db, speech_db))
    sc = b.render(DUR, room_db=room_db, hum_db=room_db + 6 if hum else None)
    x = (sc.x * 10 ** (gain_db / 20)).astype(np.float32)
    return F.analyze(x, sc.sr), before[-1][1] + 0.03, after[0][0] - 0.03


def measure(fill: str, **kw) -> deadair.StretchSound:
    f, s, e = scene(fill, **kw)
    return deadair.SoundMeter(f).measure(s, e, 2.5)


@pytest.mark.parametrize("fill", list(FILLS))
def test_quiet_or_sound_in_a_normal_room(fill):
    m = measure(fill)
    assert m.dead_air == (fill in DEAD_AIR), m


@pytest.mark.parametrize("fill", ["room", "cough", "music", "typing", "quiet_speech"])
@pytest.mark.parametrize("room", ["very_quiet", "very_noisy"])
def test_quiet_or_sound_in_very_quiet_and_very_noisy_rooms(room, fill):
    m = measure(fill, room=room)
    assert m.dead_air == (fill in DEAD_AIR), m


@pytest.mark.parametrize("fill", list(FILLS))
def test_the_recording_level_does_not_matter(fill):
    """The same scene 24 dB quieter is judged the same way (everything is
    measured against the clip's own floor and speech level)."""
    loud, soft = measure(fill), measure(fill, gain_db=-24.0)
    assert soft.dead_air == loud.dead_air
    assert soft.sound_share == pytest.approx(loud.sound_share, abs=0.03)
    assert soft.voiced_s == pytest.approx(loud.voiced_s, abs=0.05)


@pytest.mark.parametrize("fill", ["room", "cough", "music", "typing"])
def test_mains_hum_is_part_of_the_room(fill):
    assert measure(fill, hum=True).dead_air == (fill in DEAD_AIR)


def test_one_cough_fills_a_few_blocks_and_sound_fills_most():
    cough, typing, music = measure("cough"), measure("typing"), measure("music")
    assert cough.sound_share < 0.15 and cough.sound_run_s < 1.0 and cough.voiced_s == 0
    assert typing.sound_share > 0.9 and typing.voiced_s == 0  # sound, not voice
    assert music.sound_share > 0.9 and music.voiced_s > 5


def test_quiet_speech_is_protected_by_its_voicing():
    """Words 6 dB over the room are not loud enough to count as sound, but
    they are voiced: the stretch is not dead air."""
    m = measure("quiet_speech")
    assert m.sound_share < 0.1
    assert m.voiced_s >= deadair.VOICED_TOTAL_S
    assert not m.dead_air


def test_a_stretch_outside_the_audio_is_not_judged():
    f, _s, _e = scene("room")
    meter = deadair.SoundMeter(f)
    assert meter.measure(DUR + 1, DUR + 12, 2.5) is None
    assert meter.dead_air(DUR + 1, DUR + 12, 2.5) is None


def test_meter_for_unreadable_audio_is_none(tmp_path):
    bad = tmp_path / "audio.wav"
    bad.write_bytes(b"not a wav")
    assert deadair.meter_for(bad) is None
    assert deadair.meter_for(tmp_path / "missing.wav") is None


def _write_wav(path, x: np.ndarray, sr: int) -> None:
    y = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(y.tobytes())


# ---------------------------------------------------------------------------
# classify / build_auto_cuts
# ---------------------------------------------------------------------------


def _old_classify(gaps, params):
    broll_min = params.broll_min_ms / 1000
    return [
        SilenceGap(start=s, end=e,
                   kind=SilenceKind.nonspeech if (e - s) >= broll_min else SilenceKind.speech)
        for s, e in gaps
    ]


def _old_build(gaps, params):
    """`build_auto_cuts` as it was: (start, end, kind) of each cut."""
    pad = params.pad_ms / 1000
    speech_min = params.speech_min_silence_ms / 1000
    broll_min = params.broll_min_ms / 1000
    broll_keep = params.broll_keep_ms / 1000
    out = []
    for g in gaps:
        d = g.end - g.start
        if params.mode == CutMode.uniform or g.kind == SilenceKind.speech:
            if d < speech_min:
                continue
            cs, ce = g.start + pad, g.end - pad
        else:
            if params.keep_nonspeech or d < broll_min:
                continue
            cs, ce = g.start + broll_keep / 2, g.end - broll_keep / 2
        if ce - cs > 0.02:
            out.append((round(cs, 3), round(ce, 3), g.kind.value))
    return out


def _cuts(gaps, params):
    return [(c.start, c.end, c.kind.value) for c in cutlib.build_auto_cuts(gaps, params)]


class FakeMeter:
    """Quiet wherever a stretch lies inside one of `quiet`; unmeasured inside
    `unknown`; sound elsewhere. Speech the detector missed at `voices`."""

    def __init__(self, quiet=(), unknown=(), voices=()):
        self.quiet, self.unknown, self.voices = list(quiet), list(unknown), list(voices)
        self.asked: list[tuple[float, float]] = []

    def dead_air(self, s, e, run_min_s):
        self.asked.append((s, e))
        if any(a <= s and e <= b for a, b in self.unknown):
            return None
        return any(a <= s and e <= b for a, b in self.quiet)

    def speech_evidence(self, s, e, *, speech_before, speech_after):
        self.asked.append((s, e))
        return [(max(a, s), min(b, e)) for a, b in self.voices if a < e and b > s]


def _project(speech, duration=30.0, **kw) -> Project:
    p = Project(id="p_" + uuid.uuid4().hex[:6], name="clip", source_filename="s.mp4",
                duration=duration, fps=25.0, **kw)
    p.speech_regions = list(speech)
    return p


def _random_case(rng: random.Random):
    dur = rng.uniform(5, 60)
    t, speech = rng.uniform(0, 3) if rng.random() < 0.7 else 0.0, []
    while t < dur:
        e = min(dur, t + rng.uniform(0.2, 6))
        speech.append((round(t, 3), round(e, 3)))
        t = e + rng.choice([rng.uniform(0.05, 1.5), rng.uniform(1.5, 12)])
    params = CutParams(
        mode=rng.choice(list(CutMode)),
        speech_min_silence_ms=rng.choice([100, 400, 900]),
        pad_ms=rng.choice([0, 80, 250]),
        broll_min_ms=rng.choice([1000, 2500, 6000]),
        broll_keep_ms=rng.choice([0, 1500, 3000]),
        keep_nonspeech=rng.random() < 0.5,
    )
    return dur, speech, params


def test_with_both_switched_off_everything_is_as_before():
    rng = random.Random(11)
    for _ in range(300):
        dur, speech, params = _random_case(rng)
        params = params.model_copy(update={"cut_dead_air": False, "trim_edges": False})
        lo = rng.choice([0.0, rng.uniform(0, dur / 2)])
        hi = rng.choice([None, rng.uniform(dur / 2, dur)])
        p = _project(speech, dur, src_in=lo, src_out=hi)
        meter = FakeMeter(quiet=[(0, dur)])
        gaps = cutlib.nonspeech_gaps(speech, dur)
        new = cutlib.recompute_auto(p, speech, params, meter)
        assert new == _old_classify(gaps, params)
        assert _cuts(new, params) == _old_build(new, params)
        assert meter.asked == []


def test_stored_silences_rebuild_exactly_under_the_new_defaults():
    """Clips saved before this change have only `speech` / `nonspeech`
    silences; their automatic cuts (rebuilt to tell hand edits apart) must
    come out exactly as they were, whatever the new switches say."""
    rng = random.Random(5)
    for _ in range(300):
        dur, speech, params = _random_case(rng)
        gaps = _old_classify(cutlib.nonspeech_gaps(speech, dur), params)
        for extra in ({}, {"cut_dead_air": False}, {"trim_edges": False}):
            assert _cuts(gaps, params.model_copy(update=extra)) == _old_build(gaps, params)


def test_old_stored_settings_load_with_the_new_switches_on():
    old = {"mode": "adaptive", "vad_threshold": 0.5, "speech_min_silence_ms": 400, "pad_ms": 80,
           "broll_min_ms": 2500, "broll_keep_ms": 1500, "keep_nonspeech": True}
    p = CutParams.model_validate(old)
    assert p.keep_nonspeech is True
    assert p.cut_dead_air is True and p.trim_edges is True
    assert (p.lead_in_ms, p.lead_out_ms) == (300, 400)
    assert CutParams.model_validate({**old, "keep_nonspeech": False}).keep_nonspeech is False


SPEECH = [(2.0, 5.0), (6.0, 9.0), (19.0, 22.0), (23.0, 26.0)]  # duration 30
# gaps: (0, 2) head, (5, 6) pause, (9, 19) long, (22, 23) pause, (26, 30) tail
OLD_CUTS = [(0.08, 1.92, "speech"), (5.08, 5.92, "speech"), (22.08, 22.92, "speech")]  # both off
DEFAULT_CUTS = [
    (0.0, 1.7, "head"),
    (5.08, 5.92, "speech"),
    (9.08, 18.92, "dead_air"),
    (22.08, 22.92, "speech"),
    (26.4, 30.0, "tail"),
]


def _classified(speech=SPEECH, duration=30.0, params=None, meter=None, **kw):
    p = _project(speech, duration, **kw)
    params = params or CutParams()
    gaps = cutlib.recompute_auto(p, speech, params, meter)
    return gaps, _cuts(gaps, params)


def test_defaults_trim_the_edges_and_cut_dead_air_like_a_pause():
    gaps, cuts = _classified(meter=FakeMeter(quiet=[(9, 19)]))
    assert [g.kind.value for g in gaps] == ["head", "speech", "dead_air", "speech", "tail"]
    assert cuts == DEFAULT_CUTS


def test_a_long_gap_with_sound_stays_b_roll():
    gaps, cuts = _classified(meter=FakeMeter(quiet=[]))
    assert gaps[2].kind == SilenceKind.nonspeech
    assert (9.08, 18.92, "dead_air") not in cuts and len(cuts) == 4  # kept (keep_nonspeech)
    # keep_nonspeech off: cut down to broll_keep, as before; still b-roll
    _gaps, cuts = _classified(params=CutParams(keep_nonspeech=False), meter=FakeMeter(quiet=[]))
    assert (9.75, 18.25, "nonspeech") in cuts


def test_unmeasured_long_gaps_stay_b_roll():
    gaps, _ = _classified(meter=FakeMeter(unknown=[(0, 30)]))
    assert gaps[2].kind == SilenceKind.nonspeech
    gaps, _ = _classified(meter=None)
    assert gaps[2].kind == SilenceKind.nonspeech


def test_dead_air_with_keep_nonspeech_off_is_still_cut_like_a_pause():
    _gaps, cuts = _classified(params=CutParams(keep_nonspeech=False), meter=FakeMeter(quiet=[(9, 19)]))
    assert (9.08, 18.92, "dead_air") in cuts


def test_switches_turn_each_behaviour_off():
    m = FakeMeter(quiet=[(0, 30)])
    _g, cuts = _classified(params=CutParams(cut_dead_air=False), meter=m)
    assert [c[2] for c in cuts] == ["head", "speech", "speech", "tail"]
    _g, cuts = _classified(params=CutParams(trim_edges=False), meter=m)
    # the 2 s head is a pause again, the 4 s tail b-roll (kept), as before
    assert cuts == [(0.08, 1.92, "speech"), (5.08, 5.92, "speech"), (9.08, 18.92, "dead_air"),
                    (22.08, 22.92, "speech")]
    # with edge trimming off, a long quiet head or tail is not dead air either
    # (that would trim it after all, just with less lead)
    gaps, cuts = _classified(speech=[(4.0, 5.0), (6.0, 9.0)], duration=20.0,
                             params=CutParams(trim_edges=False), meter=m)
    assert [g.kind.value for g in gaps] == ["nonspeech", "speech", "nonspeech"]
    assert cuts == [(5.08, 5.92, "speech")]


def test_leads_are_settings():
    _g, cuts = _classified(params=CutParams(lead_in_ms=1000, lead_out_ms=0), meter=FakeMeter())
    assert cuts[0] == (0.0, 1.0, "head") and cuts[-1] == (26.0, 30.0, "tail")


def test_uniform_mode_still_cuts_every_gap():
    m = FakeMeter(quiet=[(9, 19)])
    _g, cuts = _classified(params=CutParams(mode=CutMode.uniform), meter=m)
    assert cuts == DEFAULT_CUTS
    _g, cuts = _classified(params=CutParams(mode=CutMode.uniform), meter=FakeMeter())
    assert (9.08, 18.92, "nonspeech") in cuts  # a gap with sound too, like before
    _g, cuts = _classified(params=CutParams(mode=CutMode.uniform, trim_edges=False, cut_dead_air=False),
                           meter=m)
    assert cuts == [(0.08, 1.92, "speech"), (5.08, 5.92, "speech"), (9.08, 18.92, "nonspeech"),
                    (22.08, 22.92, "speech"), (26.08, 29.92, "nonspeech")]


def test_speech_from_the_first_to_the_last_moment_has_no_head_or_tail():
    gaps, cuts = _classified(speech=[(0.0, 5.0), (6.0, 30.0)], meter=FakeMeter())
    assert [g.kind.value for g in gaps] == ["speech"]
    assert cuts == [(5.08, 5.92, "speech")]


def test_a_clip_without_speech_is_left_whole():
    for speech in ([], [(40.0, 41.0)]):  # none at all / none inside the clip
        gaps, cuts = _classified(speech=speech, meter=FakeMeter(quiet=[(0, 99)]))
        assert [g.kind.value for g in gaps] == ["nonspeech"]
        assert cuts == []


def test_one_word():
    gaps, cuts = _classified(speech=[(4.0, 4.5)], duration=10.0, meter=FakeMeter(quiet=[(0, 10)]))
    assert [g.kind.value for g in gaps] == ["head", "tail"]
    assert cuts == [(0.0, 3.7, "head"), (4.9, 10.0, "tail")]


def test_short_edges_are_trimmed_to_the_lead_and_shorter_ones_left():
    _g, cuts = _classified(speech=[(0.5, 9.7)], duration=10.0, meter=FakeMeter())
    assert cuts == [(0.0, 0.2, "head")]  # 0.3 s tail: within the lead-out


def test_speech_the_detector_missed_stops_the_trimming():
    """Quiet words before the first detected speech / after the last: the
    head ends where they start (minus the lead-in), the tail starts where they
    end (plus the lead-out); the rest of the gap, holding them, is kept."""
    m = FakeMeter(voices=[(0.9, 1.3), (27.0, 28.5)])
    gaps, cuts = _classified(meter=m)
    assert [(g.start, g.end, g.kind.value) for g in gaps] == [
        (0.0, 0.9, "head"), (0.9, 2.0, "nonspeech"), (5.0, 6.0, "speech"), (9.0, 19.0, "nonspeech"),
        (22.0, 23.0, "speech"), (26.0, 28.5, "nonspeech"), (28.5, 30.0, "tail")]
    assert cuts == [(0.0, 0.6, "head"), (5.08, 5.92, "speech"), (22.08, 22.92, "speech"),
                    (28.9, 30.0, "tail")]
    # uniform mode cuts every gap whatever it holds: the edges are trimmed whole
    _g, cuts = _classified(params=CutParams(mode=CutMode.uniform), meter=m)
    assert cuts[0] == (0.0, 1.7, "head") and cuts[-1] == (26.4, 30.0, "tail")
    # at the very edge of the clip: nothing to trim there
    gaps, cuts = _classified(meter=FakeMeter(voices=[(0.0, 0.5), (29.0, 30.0)]))
    assert gaps[0].kind == SilenceKind.nonspeech and gaps[-1].kind == SilenceKind.nonspeech
    assert [c[2] for c in cuts] == ["speech", "speech"]


def test_speech_the_detector_missed_inside_a_long_gap_is_kept_with_its_leads():
    """A quiet word in the middle of a long quiet gap: the word, with the
    lead-in before it and the lead-out after it, stays; the long quiet pieces
    on either side are dead air, cut like a pause."""
    m = FakeMeter(quiet=[(0, 30)], voices=[(12.0, 12.5)])
    gaps, cuts = _classified(meter=m)
    assert [(g.start, g.end, g.kind.value) for g in gaps][2:5] == [
        (9.0, 11.78, "dead_air"), (11.78, 12.82, "nonspeech"), (12.82, 19.0, "dead_air")]
    assert (9.08, 11.7, "dead_air") in cuts and (12.9, 18.92, "dead_air") in cuts
    kept_before, kept_after = 12.0 - 11.7, 12.9 - 12.5  # the lead-in / lead-out, as at the edges
    assert (round(kept_before, 6), round(kept_after, 6)) == (0.3, 0.4)
    # a piece shorter than the b-roll length next to it is not dead air: kept with the word
    gaps, cuts = _classified(meter=FakeMeter(quiet=[(0, 30)], voices=[(10.0, 10.5)]))
    assert [(g.start, g.end, g.kind.value) for g in gaps][2:4] == [
        (9.0, 10.82, "nonspeech"), (10.82, 19.0, "dead_air")]
    assert (10.9, 18.92, "dead_air") in cuts
    # with sound around the word, the whole gap stays b-roll
    gaps, _ = _classified(meter=FakeMeter(quiet=[], voices=[(12.0, 12.5)]))
    assert [(g.start, g.end, g.kind.value) for g in gaps][2] == (9.0, 19.0, "nonspeech")
    # dead air off: nothing is looked for or split
    m = FakeMeter(quiet=[(0, 30)], voices=[(12.0, 12.5)])
    gaps, _ = _classified(params=CutParams(cut_dead_air=False, trim_edges=False), meter=m)
    assert [(g.start, g.end, g.kind.value) for g in gaps][2] == (9.0, 19.0, "nonspeech")


def test_the_real_meter_finds_quiet_speech_at_the_edges():
    f, s, e = scene("quiet_speech")  # quiet words at 8..11 s
    meter = deadair.SoundMeter(f)
    ev = meter.speech_evidence(s, e, speech_before=True, speech_after=False)
    assert ev and 7.8 < ev[0][0] < 8.3 and 10.5 < ev[-1][1] < 11.6
    f, s, e = scene("cough")  # a cough, a creak: no evidence
    assert deadair.SoundMeter(f).speech_evidence(s, e, speech_before=True, speech_after=True) == []
    f, s, e = scene("creak")
    assert deadair.SoundMeter(f).speech_evidence(s, e, speech_before=True, speech_after=True) == []


def test_edges_follow_the_source_window_of_a_split_half():
    speech = [(2.0, 5.0), (12.0, 14.0), (16.0, 18.0), (25.0, 28.0)]
    gaps, cuts = _classified(speech=speech, meter=FakeMeter(quiet=[(0, 30)]), src_in=10.0, src_out=20.0)
    kinds = {(g.start, g.end): g.kind.value for g in gaps}
    assert kinds[(5.0, 12.0)] == "head" and kinds[(18.0, 25.0)] == "tail"
    assert (5.0, 11.7, "head") in cuts and (18.4, 25.0, "tail") in cuts
    # window edges inside speech: no head, no tail
    gaps, _ = _classified(speech=speech, meter=FakeMeter(), src_in=13.0, src_out=17.0)
    assert {g.kind.value for g in gaps} <= {"speech", "nonspeech", "dead_air"}


def test_a_library_clip_keeps_its_trim():
    p = _project(SPEECH, asset_id="asset1")
    gaps = cutlib.recompute_auto(p, SPEECH, CutParams(), FakeMeter(quiet=[(0, 30)]))
    assert gaps == _old_classify(cutlib.nonspeech_gaps(SPEECH, 30.0), CutParams())


def test_new_kinds_are_cut_kinds_and_only_nonspeech_is_b_roll():
    assert {k.value for k in SilenceKind} <= {k.value for k in CutKind}
    for k in ("dead_air", "head", "tail"):
        CutRegion(id="x", start=0, end=1, kind=k)  # accepted when sent back by the UI


# ---------------------------------------------------------------------------
# Seconds removed by kind
# ---------------------------------------------------------------------------


def _with_cuts(cuts, words=(), **kw) -> Project:
    p = _project([], 30.0, **kw)
    p.cuts = [CutRegion(id=f"c{i}", start=s, end=e, kind=k, source=src) for i, (s, e, k, src) in enumerate(cuts)]
    if words:
        ws = [Word(text=f" w{i}", start=s, end=e, removed=r) for i, (s, e, r) in enumerate(words)]
        p.segments = [Segment(id=0, start=ws[0].start, end=ws[-1].end, text="x", words=ws)]
    return p


def test_removed_seconds_by_kind_add_up_to_the_removed_time():
    p = _with_cuts(
        [(0.0, 1.7, "head", "auto"), (5.08, 5.92, "speech", "auto"), (9.08, 18.92, "dead_air", "auto"),
         (12.0, 14.0, "speech", "manual"), (26.4, 30.0, "tail", "auto"), (20.0, 21.0, "nonspeech", "auto")],
        words=[(2.0, 2.5, False), (2.5, 3.0, True), (3.0, 3.5, False), (5.5, 6.5, True)],
    )
    stats = cutlib.project_stats(p)
    by = stats["removed_by_kind"]
    assert set(by) == {"manual", "words", "speech", "nonspeech", "dead_air", "head", "tail"}
    assert by["manual"] == 2.0  # counted once, for the hand-made cut
    assert by["dead_air"] == pytest.approx(9.84 - 2.0, abs=0.01)
    assert by["words"] == pytest.approx(1.5)
    assert by["speech"] == pytest.approx(0.42, abs=0.01)  # what the words did not remove already
    assert by["head"] == 1.7 and by["tail"] == 3.6 and by["nonspeech"] == 1.0
    assert sum(by.values()) == pytest.approx(stats["removed_s"], abs=0.03)


def test_removed_seconds_count_only_the_window():
    p = _with_cuts([(5.0, 11.7, "head", "auto"), (18.4, 25.0, "tail", "auto")], src_in=10.0, src_out=20.0)
    by = cutlib.project_stats(p)["removed_by_kind"]
    assert by["head"] == pytest.approx(1.7) and by["tail"] == pytest.approx(1.6)


def test_reel_totals_by_kind():
    a = _with_cuts([(0.0, 1.0, "head", "auto"), (10.0, 15.0, "dead_air", "auto")])
    b = _with_cuts([(0.0, 2.0, "head", "auto"), (20.0, 22.0, "nonspeech", "auto")])
    reel = Reel(id="r1", name="r", clip_ids=[a.id, b.id])
    tl = cutlib.reel_timeline(reel, [a, b])
    by = tl["totals"]["removed_by_kind"]
    assert by["head"] == 3.0 and by["dead_air"] == 5.0 and by["nonspeech"] == 2.0
    assert tl["totals"]["removed_s"] == pytest.approx(10.0)
    assert tl["clips"][0]["stats"]["removed_by_kind"]["dead_air"] == 5.0


# ---------------------------------------------------------------------------
# Through the API: hand edits, reel defaults, stored settings, split halves
# ---------------------------------------------------------------------------


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def api(monkeypatch):
    """VAD gives SPEECH; the meter finds (9, 19) quiet unless told otherwise."""
    state = {"speech": SPEECH, "meter": FakeMeter(quiet=[(9, 19)])}
    monkeypatch.setattr(main_mod.vad, "detect_speech", lambda audio, th: list(state["speech"]))
    monkeypatch.setattr(main_mod.deadair, "meter_for", lambda audio: state["meter"])
    return state


def _new_clip(reel_id=None, **kw) -> str:
    cid = "da_" + uuid.uuid4().hex[:8]
    d = storage.ensure_project_dir(cid)
    (d / "source.mp4").write_bytes(b"fake-video")
    storage.audio_path(cid).write_bytes(b"fake-wav")
    storage.save_project(Project(id=cid, name="talk", source_filename="source.mp4", reel_id=reel_id,
                                 duration=30.0, fps=25.0, **kw))
    return cid


def _put_params(client, cid, **kw) -> dict:
    r = client.put(f"/api/projects/{cid}/cut-params", json=CutParams(**kw).model_dump(mode="json"))
    assert r.status_code == 200, r.text
    return r.json()


def _api_cuts(payload, source=None):
    return [(round(c["start"], 3), round(c["end"], 3), c["kind"]) for c in sorted(payload["cuts"], key=lambda c: c["start"])
            if source is None or c["source"] == source]


def test_api_defaults_and_stats(client, api):
    cid = _new_clip()
    r = client.put(f"/api/projects/{cid}/cut-params", json={})
    assert r.status_code == 200, r.text
    body = r.json()
    assert _api_cuts(body) == DEFAULT_CUTS
    assert [s["kind"] for s in body["silences"]] == ["head", "speech", "dead_air", "speech", "tail"]
    by = body["stats"]["removed_by_kind"]
    assert by["dead_air"] == pytest.approx(9.84) and by["head"] == 1.7 and by["tail"] == 3.6
    assert by["speech"] == pytest.approx(1.68)
    assert sum(by.values()) == pytest.approx(body["stats"]["removed_s"], abs=0.02)
    assert body["cut_params"]["cut_dead_air"] is True and body["cut_params"]["trim_edges"] is True


def test_api_both_off_gives_the_old_cuts(client, api):
    cid = _new_clip()
    body = _put_params(client, cid, cut_dead_air=False, trim_edges=False)
    assert _api_cuts(body) == OLD_CUTS


def test_api_deleted_dead_air_cut_stays_restored_until_reset(client, api):
    cid = _new_clip()
    body = _put_params(client, cid)
    cuts = [c for c in body["cuts"] if c["kind"] != "dead_air"]
    r = client.put(f"/api/projects/{cid}/cuts", json=cuts)
    assert r.status_code == 200
    # a settings change regenerates the other cuts but leaves the restored stretch alone
    body = _put_params(client, cid, pad_ms=120)
    assert _api_cuts(body) == [(0.0, 1.7, "head"), (5.12, 5.88, "speech"), (22.12, 22.88, "speech"),
                               (26.4, 30.0, "tail")]
    assert body["stats"]["removed_by_kind"]["dead_air"] == 0
    body = _put_params(client, cid, pad_ms=120, lead_in_ms=500)
    assert not any(c[2] == "dead_air" for c in _api_cuts(body))
    # reset brings it back, under the current settings
    r = client.post(f"/api/projects/{cid}/cuts/reset")
    assert (9.12, 18.88, "dead_air") in _api_cuts(r.json())


def test_api_deleted_head_and_resized_tail_stay_the_users(client, api):
    cid = _new_clip()
    body = _put_params(client, cid)
    cuts = [c for c in body["cuts"] if c["kind"] != "head"]
    tail = next(c for c in cuts if c["kind"] == "tail")
    tail["start"] = 28.0  # keep more after the last word
    client.put(f"/api/projects/{cid}/cuts", json=cuts)
    body = _put_params(client, cid, lead_in_ms=100, lead_out_ms=100)
    got = _api_cuts(body)
    assert not any(k == "head" for _s, _e, k in got)
    assert (28.0, 30.0, "tail") in got  # the user's tail, untouched
    assert _api_cuts(body, "manual") == [(28.0, 30.0, "tail")]
    r = client.post(f"/api/projects/{cid}/cuts/reset")
    got = _api_cuts(r.json())
    assert got[0] == (0.0, 1.9, "head") and got[-1] == (26.1, 30.0, "tail")


def test_api_switching_off_and_on_again(client, api):
    cid = _new_clip()
    _put_params(client, cid)
    body = _put_params(client, cid, cut_dead_air=False)
    assert not any(k == "dead_air" for *_r, k in _api_cuts(body))
    body = _put_params(client, cid)
    assert _api_cuts(body) == DEFAULT_CUTS


def test_api_a_gap_with_sound_and_no_measurements(client, api):
    api["meter"] = FakeMeter(quiet=[])
    cid = _new_clip()
    assert not any(k == "dead_air" for *_r, k in _api_cuts(_put_params(client, cid)))
    api["meter"] = None  # audio that cannot be measured: by length, as before
    assert not any(k == "dead_air" for *_r, k in _api_cuts(_put_params(client, cid, pad_ms=100)))


def test_api_reel_default_turns_both_off_for_every_clip(client, api):
    r = client.post("/api/reels", json={"name": "r"})
    assert r.status_code == 200, r.text
    rid = r.json()["reel"]["id"]
    a, b = _new_clip(reel_id=rid), _new_clip(reel_id=rid)
    reel = storage.load_reel(rid)
    reel.clip_ids = [a, b]
    storage.save_reel(reel)
    off = CutParams(cut_dead_air=False, trim_edges=False).model_dump(mode="json")
    r = client.put(f"/api/reels/{rid}/cut-params", json=off)
    assert r.status_code == 200, r.text
    assert storage.load_reel(rid).default_cut_params.trim_edges is False
    for cid in (a, b):
        p = storage.load_project(cid)
        assert [(c.start, c.end, c.kind.value) for c in p.cuts] == OLD_CUTS
    r = client.put(f"/api/reels/{rid}/cut-params", json=CutParams().model_dump(mode="json"))
    tl = client.get(f"/api/reels/{rid}/timeline").json()
    assert tl["totals"]["removed_by_kind"]["dead_air"] == pytest.approx(2 * 9.84)
    assert tl["totals"]["removed_by_kind"]["head"] == pytest.approx(3.4)


def test_api_clip_saved_before_keeps_its_cuts_until_settings_are_applied(client, api):
    """A clip processed by the old code: silences speech/nonspeech, params
    without the new fields, a pause the user deleted. Reading it changes
    nothing; applying settings again adds the trims and the dead-air cut and
    keeps the deleted pause restored."""
    cid = _new_clip()
    old_params = {"mode": "adaptive", "vad_threshold": 0.5, "speech_min_silence_ms": 400, "pad_ms": 80,
                  "broll_min_ms": 2500, "broll_keep_ms": 1500, "keep_nonspeech": True}
    p = storage.load_project(cid)
    p.cut_params = CutParams.model_validate(old_params)
    p.speech_regions, p.speech_threshold = list(SPEECH), 0.5
    p.silences = _old_classify(cutlib.nonspeech_gaps(SPEECH, 30.0), p.cut_params)
    p.cuts = [CutRegion(id="auto-a", start=0.08, end=1.92), CutRegion(id="auto-b", start=5.08, end=5.92)]
    storage.save_project(p)  # the 22..23 pause was deleted by hand
    body = client.get(f"/api/projects/{cid}/cuts").json()
    assert _api_cuts(body) == [(0.08, 1.92, "speech"), (5.08, 5.92, "speech")]
    body = _put_params(client, cid)
    assert _api_cuts(body) == [(0.0, 1.7, "head"), (5.08, 5.92, "speech"), (9.08, 18.92, "dead_air"),
                               (26.4, 30.0, "tail")]


def test_api_split_halves_trim_at_the_split_and_merge_back(client, api):
    r = client.post("/api/reels", json={"name": "r"})
    rid = r.json()["reel"]["id"]
    cid = _new_clip(reel_id=rid)
    reel = storage.load_reel(rid)
    reel.clip_ids = [cid]
    storage.save_reel(reel)
    whole = _api_cuts(_put_params(client, cid))
    r = client.post(f"/api/projects/{cid}/split", json={"t": 14.0})
    assert r.status_code == 200, r.text
    twin = storage.load_reel(rid).clip_ids[1]
    left = _put_params(client, cid)
    right = _put_params(client, twin)
    assert (9.4, 19.0, "tail") in _api_cuts(left)  # the split falls in the quiet stretch
    assert (9.0, 18.7, "head") in _api_cuts(right)
    assert left["stats"]["removed_by_kind"]["tail"] == pytest.approx(14.0 - 9.4)
    assert right["stats"]["removed_by_kind"]["head"] == pytest.approx(18.7 - 14.0)
    r = client.post(f"/api/reels/{rid}/merge", json={"left_id": cid})
    assert r.status_code == 200, r.text
    merged = _put_params(client, cid)
    assert _api_cuts(merged) == whole
    assert storage.load_project(cid).restored_spans == []


def test_api_real_audio_end_to_end(client, monkeypatch):
    """The real meter on a real WAV: talk, 10 s of room tone, talk, 10 s of
    music, talk. The quiet stretch is cut like a pause, the music kept."""
    rng = np.random.default_rng(1)
    b = SceneBuilder(seed=1)
    w1 = _talk(b, rng, -16.0, 0.6, 5.0)
    w2 = _talk(b, rng, -16.0, 15.0, 20.0)
    w3 = _talk(b, rng, -16.0, 30.0, 35.0)
    notes = [220, 262, 330, 392]
    t = 20.6
    while t < 29.5:
        _note(b, t, 0.45, -30.0, notes[int(rng.integers(0, 4))])
        t += 0.4
    sc = b.render(36.0, room_db=-60.0)
    speech = [(max(0.0, s - 0.03), e + 0.03) for s, e in w1 + w2 + w3]
    monkeypatch.setattr(main_mod.vad, "detect_speech", lambda audio, th: speech)
    cid = _new_clip()
    _write_wav(storage.audio_path(cid), sc.x, sc.sr)
    p = storage.load_project(cid)
    p.duration = 36.0
    storage.save_project(p)
    body = _put_params(client, cid)
    kinds = {s["kind"] for s in body["silences"]}
    quiet = next(s for s in body["silences"] if s["start"] < 10 < s["end"])
    music = next(s for s in body["silences"] if s["start"] < 25 < s["end"])
    assert quiet["kind"] == "dead_air" and music["kind"] == "nonspeech", body["silences"]
    assert {"head", "tail"} <= kinds
    cut = next(c for c in body["cuts"] if c["kind"] == "dead_air")
    assert cut["start"] == pytest.approx(quiet["start"] + 0.08, abs=1e-3)
    assert not any(c["start"] < 25 < c["end"] for c in body["cuts"])
    assert body["stats"]["removed_by_kind"]["dead_air"] > 8.0
