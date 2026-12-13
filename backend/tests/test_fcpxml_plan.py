"""The plan-driven Final Cut export (`fcpxml_plan`).

Plans are made by hand with `plan.Segment` / `plan.Seam` and checked with
`plan.problems`. Media probing is stubbed as in the older export's tests.
Every document is checked for well-formedness and, when KITCUT_FCPXML_DTD
names Apple's FCPXML 1.10 DTD, for validity (`tests/fcpxml_dtd.py`).
"""
from __future__ import annotations

import math
import random
import time
import wave
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from app import cuts as cutlib
from app import fcpxml
from app import fcpxml_plan as FP
from app.engine import plan as P
from app.models import CutRegion, Project, Reel, Segment, Word
from tests.fcpxml_dtd import check_doc, require_dtd
from tests.test_fcpxml_frames import random_clip

TC: dict[str, str] = {}
FRAMES: dict[str, int] = {}
RATE = 48000


@pytest.fixture(autouse=True)
def stub_media(monkeypatch):
    TC.clear()
    FRAMES.clear()
    monkeypatch.setattr(fcpxml.ffmpeg_utils, "start_timecode", lambda src: TC.get(str(src)))
    monkeypatch.setattr(fcpxml.ffmpeg_utils, "video_frame_count",
                        lambda src: FRAMES.get(str(src), 10**7))
    monkeypatch.setattr(fcpxml, "_sfx_source", lambda: Path("/fake/Air Swipe 05.wav"))
    monkeypatch.setattr(fcpxml.ffmpeg_utils, "probe",
                        lambda src: {"duration": 0.5, "audio_rate": 44100})


# ── helpers ─────────────────────────────────────────────────────────────────

def T(s: str) -> Fraction:
    """'N/Ds' or 'Ns' -> exact seconds."""
    assert s.endswith("s"), s
    n, _, d = s[:-1].partition("/")
    return Fraction(int(n), int(d or 1))


def clip(cid: str, fps: float, *, dur: float = 600.0, tc: str | None = None, frames: int | None = None,
         cuts=(), segments=()) -> Project:
    if tc:
        TC[f"/fake/{cid}.mov"] = tc
    if frames:
        FRAMES[f"/fake/{cid}.mov"] = frames
    return Project(id=cid, name=cid, source_filename=f"{cid}.mov", duration=dur, width=1920,
                   height=1080, fps=fps, audio_rate=RATE, language="en", cuts=list(cuts),
                   segments=list(segments))


def pairs(*clips: Project) -> list[tuple[Project, Path]]:
    return [(c, Path(f"/fake/{c.id}.mov")) for c in clips]


def make_plan(pieces, fds, deltas=None, xfades=None, params=None) -> P.EditPlan:
    """pieces: (clip id, first source frame, timeline frames); the timeline grid
    is the first clip's. Seams get the given deltas / crossfades."""
    seq_fd = fds[pieces[0][0]]
    segs = []
    for cid, v_in, n in pieces:
        s = P.Segment(cid, v_in, n, 0.0, 0.0, 0.0, 0.0)
        s.a_in, s.a_out = P.p_in(s, fds[cid]), P.p_out(s, fds[cid], seq_fd)
        s.src_start, s.src_end = s.a_in, s.a_out
        segs.append(s)
    seams = []
    for i in range(len(segs) - 1):
        d = deltas[i] if deltas else 0.0
        x = xfades[i] if xfades else 0.0
        segs[i].a_out += d
        segs[i + 1].a_in += d
        kind = "junction" if segs[i].clip_id != segs[i + 1].clip_id else "pause"
        seams.append(P.Seam(left=i, kind=kind, delta=d, xfade=x))
    params = params or P.PlanParams()
    assert P.problems(segs, seams, fds, seq_fd, params) == []
    return P.EditPlan(segs, seams, dict(fds), seq_fd, params)


def write_wav(path: Path, seconds: Fraction, rate: int = RATE, channels: int = 2) -> Path:
    n = round(seconds * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0" * (2 * channels * n))
    return path


def export(reel_clips, plan, soundtrack=None, titles=None, **opts) -> FP.PlanExport:
    reel = Reel(id="r", name="reel", clip_ids=[c.id for c, _ in reel_clips])
    out = FP.export_reel_from_plan(reel, reel_clips, plan, FP.ExportOptions(**opts), soundtrack=soundtrack,
                                   titles=titles)
    check_doc(out.xml)
    return out


def spine(xml: str) -> list[ET.Element]:
    return list(ET.fromstring(xml).find(".//spine"))


def spine_clips(xml: str) -> list[ET.Element]:
    return [el for el in spine(xml) if el.tag == "asset-clip"]


def fades(el: ET.Element) -> tuple[Fraction, Fraction, ET.Element | None]:
    """(fade in, fade out, the adjust-volume element) of an asset-clip."""
    vol = el.find("adjust-volume")
    if vol is None:
        return Fraction(0), Fraction(0), None
    fi = vol.find("param/fadeIn")
    fo = vol.find("param/fadeOut")
    return (T(fi.get("duration")) if fi is not None else Fraction(0),
            T(fo.get("duration")) if fo is not None else Fraction(0), vol)


def audio_range(el: ET.Element) -> tuple[Fraction, Fraction]:
    """The clip's sound on the TIMELINE: offset + (audioStart - start)."""
    off, start, dur = T(el.get("offset")), T(el.get("start")), T(el.get("duration"))
    a0 = T(el.get("audioStart")) if el.get("audioStart") else start
    ad = T(el.get("audioDuration")) if el.get("audioDuration") else dur
    return off + a0 - start, off + a0 - start + ad


FD25, FD30, FD2997, FD5994 = (100, 2500), (100, 3000), (1001, 30000), (1001, 60000)


def small_plan(deltas=None, xfades=(0.02, 0.05)):
    """Three pieces of a 25 fps clip whose media starts at timecode 01:00:00:00."""
    a = clip("a", 25.0, tc="01:00:00:00")
    plan = make_plan([("a", 0, 100), ("a", 175, 60), ("a", 300, 50)], {"a": FD25},
                     deltas=deltas, xfades=xfades)
    return pairs(a), plan


# ── the frame grid is the older export's ───────────────────────────────────

def _old_grids(xml: str) -> dict[str, tuple]:
    root = ET.fromstring(xml)
    fmts = {f.get("id"): f.get("frameDuration") for f in root.iter("format")}
    out = {}
    for a in root.find("resources").iter("asset"):
        if not a.get("id").startswith("a"):
            continue
        tcf = {el.get("tcFormat") for el in root.find(".//spine") if el.get("ref") == a.get("id")}
        out[a.get("id")] = (T(fmts[a.get("format")]), T(a.get("start")), T(a.get("duration")), tcf)
    return out


@pytest.mark.parametrize("reel_spec", [
    [(25.0, None, None)],
    [(29.97, None, 3000)],
    [(29.97, "01:00:00:00", None)],
    [(29.97, "00:59:58;02", 5000)],  # drop-frame timecode
    [(30.0, "00:59:58;02", None)],   # "30" fps file with a DF timecode: the true 29.97 grid
    [(30.0, None, None)],
    [(59.94, "00:59:58;02", None)],
    [(59.94, None, 7000)],
    [(30.0, None, None), (59.94, "00:59:58;02", 4000), (25.0, "01:00:00:00", None), (29.97, None, None)],
])
def test_clip_grid_is_the_older_exports_grid(reel_spec):
    rng = random.Random(len(reel_spec))
    clips = []
    for k, (fps, tc, frames) in enumerate(reel_spec):
        c = random_clip(rng, f"g{k}", fps, dur=37.3, sub_frame=False)
        if tc:
            TC[f"/fake/{c.id}.mov"] = tc
        if frames:
            FRAMES[f"/fake/{c.id}.mov"] = frames
        else:
            FRAMES[f"/fake/{c.id}.mov"] = 0  # no stream count: derived from the duration
        clips.append(c)
    reel = Reel(id="r", name="r", clip_ids=[c.id for c in clips])
    old = _old_grids(fcpxml.build_reel_fcpxml(reel, pairs(*clips), transitions=False))
    for idx, c in enumerate(clips):
        g = FP.clip_grid(c, Path(f"/fake/{c.id}.mov"))
        fd, start, dur, tcf = old[f"a{idx}"]
        assert Fraction(*g.fd) == fd
        assert g.t0 * fd == start
        assert g.n_frames * fd == dur
        assert tcf == {g.tcfmt}
    # the timeline grid is the first clip's
    seq = ET.fromstring(fcpxml.build_reel_fcpxml(reel, pairs(*clips), transitions=False))
    first = spine_clips(ET.tostring(seq, encoding="unicode"))
    sd = Fraction(*FP.clip_grid(clips[0], Path(f"/fake/{clips[0].id}.mov")).fd)
    assert all((T(el.get("duration")) / sd).denominator == 1 for el in first)


# ── exact attributes of a small plan in each mode ──────────────────────────

def test_clips_mode_with_fades_exact():
    rc, plan = small_plan()
    out = export(rc, plan, transitions=False)
    assert out.warnings == []
    els = spine_clips(out.xml)
    assert [(e.get("offset"), e.get("start"), e.get("duration"), e.get("tcFormat")) for e in els] == [
        ("0/2500s", "9000000/2500s", "10000/2500s", "NDF"),
        ("10000/2500s", "9017500/2500s", "6000/2500s", "NDF"),
        ("16000/2500s", "9030000/2500s", "5000/2500s", "NDF"),
    ]
    assert all(e.get("audioStart") is None and e.get("srcEnable") is None for e in els)
    got = [fades(e)[:2] for e in els]
    # xfade / 2 on each side of each seam
    assert got == [(0, Fraction(1, 100)), (Fraction(1, 100), Fraction(1, 40)), (Fraction(1, 40), 0)]
    vol = els[1].find("adjust-volume")
    assert vol.get("amount") is None and vol.find("param").get("name") == "amount"
    assert [(f.tag, f.get("type")) for f in vol.find("param")] == [("fadeIn", "easeIn"), ("fadeOut", "easeOut")]
    assert 'version="1.9"' in out.xml


def test_clips_mode_fades_have_a_floor_of_one_millisecond():
    rc, plan = small_plan(xfades=(0.0, 0.0011))
    els = spine_clips(export(rc, plan, transitions=False).xml)
    assert fades(els[0])[1] == Fraction(1, 1000)
    assert fades(els[1])[:2] == (Fraction(1, 1000), Fraction(1, 1000))  # 0.55 ms rounds up to the floor


def test_clips_mode_without_fades_is_plain_cuts():
    rc, plan = small_plan()
    els = spine_clips(export(rc, plan, fades=False, transitions=False).xml)
    assert all(len(e) == 0 and e.get("audioStart") is None for e in els)


def test_split_edits_exact():
    rc, plan = small_plan(deltas=(0.007, -0.004), xfades=(0.02, 0.05))
    out = export(rc, plan, split_edits=True, transitions=False)
    assert out.warnings == []
    els = spine_clips(out.xml)
    assert [(e.get("audioStart"), e.get("audioDuration")) for e in els] == [
        ("3600s", "4017/1000s"),          # ends 7 ms + 10 ms after its cut at 4 s
        ("3606997/1000s", "303/125s"),    # starts 7 - 10 ms before its first frame, ends -4 + 25 ms after its last
        ("3611971/1000s", "2029/1000s"),  # starts -4 - 25 ms before its first frame
    ]
    # the picture is untouched
    assert [e.get("start") for e in els] == ["9000000/2500s", "9017500/2500s", "9030000/2500s"]
    assert [fades(e)[:2] for e in els] == [
        (0, Fraction(1, 50)), (Fraction(1, 50), Fraction(1, 20)), (Fraction(1, 20), 0)]
    # on the timeline the two sounds overlap by exactly xfade, centred on cut + delta
    (l0, l1), (r0, r1), (s0, s1) = (audio_range(e) for e in els)
    assert (r0, l1) == (Fraction(3997, 1000), Fraction(4017, 1000))
    assert (s0, r1) == (Fraction(6371, 1000), Fraction(6421, 1000))
    assert (l0, s1) == (0, Fraction(42, 5))  # the outer edges carry no offset


def test_split_edits_at_2997_land_on_the_sample_grid():
    a = clip("a", 29.97, tc="00:59:58;02")  # drop frame
    plan = make_plan([("a", 0, 120), ("a", 210, 90)], {"a": FD2997}, deltas=(0.0071,), xfades=(0.0102,))
    els = spine_clips(export(pairs(a), plan, split_edits=True, transitions=False).xml)
    t0 = fcpxml._timecode_frames("00:59:58;02", 30)[0]
    cd = Fraction(1001, 30000)
    cut_left = (t0 + 120) * cd
    delta, ext = Fraction(341, RATE), Fraction(245, RATE)  # 7.1 ms and 5.1 ms in whole samples
    assert T(els[0].get("audioStart")) + T(els[0].get("audioDuration")) == cut_left + delta + ext
    assert T(els[1].get("audioStart")) == (t0 + 210) * cd + delta - ext
    assert fades(els[0])[1] == fades(els[1])[0] == 2 * ext
    (l0, l1), (r0, r1) = (audio_range(e) for e in els)
    assert l1 - r0 == 2 * ext and (l1 + r0) / 2 == 120 * cd + delta


def test_split_edits_without_fades_cut_the_sound_at_the_audio_seam():
    rc, plan = small_plan(deltas=(0.007, -0.004))
    els = spine_clips(export(rc, plan, split_edits=True, fades=False, transitions=False).xml)
    (l0, l1), (r0, r1), (s0, s1) = (audio_range(e) for e in els)
    assert l1 == r0 == Fraction(4007, 1000) and r1 == s0 == Fraction(6396, 1000)
    assert all(e.find("adjust-volume") is None for e in els)


def test_rendered_mode_exact(tmp_path):
    rc, plan = small_plan(deltas=(0.007, -0.004))
    wav = write_wav(tmp_path / "reel soundtrack.wav", Fraction(42, 5))
    out = export(rc, plan, soundtrack=wav, audio="rendered", transitions=False)
    assert out.warnings == []
    els = spine_clips(out.xml)
    assert all(e.get("srcEnable") == "video" and e.find("adjust-volume") is None for e in els)
    snd = [e.find("asset-clip") for e in els]
    assert [(s.get("ref"), s.get("lane"), s.get("offset"), s.get("start"), s.get("duration")) for s in snd] == [
        ("rSnd", "-1", "3600s", "0s", "4s"),
        ("rSnd", "-1", "3607s", "4s", "12/5s"),
        ("rSnd", "-1", "3612s", "32/5s", "2s"),
    ]
    root = ET.fromstring(out.xml)
    asset = root.find(".//asset[@id='rSnd']")
    assert (asset.get("start"), asset.get("duration"), asset.get("audioRate"), asset.get("audioChannels")) == (
        "0s", "42/5s", "48000", "2")
    assert asset.find("media-rep").get("src") == "file://" + str(wav.resolve()).replace(" ", "%20")
    assert root.find(".//format[@id='rSndF']") is not None


def silent_reel():
    """a (sound), b (an original without any sound stream), a again: two
    junctions with a sub-frame offset and a crossfade each."""
    a = clip("a", 25.0, tc="01:00:00:00")
    b = clip("b", 25.0)
    b.audio_rate = None
    plan = make_plan([("a", 0, 100), ("b", 0, 150), ("a", 175, 60)], {"a": FD25, "b": FD25},
                     deltas=(0.007, -0.004), xfades=(0.02, 0.05))
    return pairs(a, b), plan


@pytest.mark.parametrize("split", [False, True])
def test_a_clip_without_sound_claims_none_in_clips_mode(split):
    rc, plan = silent_reel()
    out = export(rc, plan, split_edits=split, transitions=False)
    root = ET.fromstring(out.xml)
    a, b = root.find(".//asset[@id='a0']"), root.find(".//asset[@id='a1']")
    assert (a.get("hasAudio"), a.get("audioSources"), a.get("audioChannels"), a.get("audioRate")) == (
        "1", "1", "2", "48000")
    assert b.get("hasVideo") == "1" and b.get("hasAudio") == "0"
    assert {"audioSources", "audioChannels", "audioRate"}.isdisjoint(b.attrib)
    els = spine_clips(out.xml)
    assert [e.get("ref") for e in els] == ["a0", "a1", "a0"]
    # its piece has no sound to fade, to move or to give a role
    silent = els[1]
    assert len(silent) == 0 and {"audioStart", "audioDuration", "audioRole", "srcEnable"}.isdisjoint(silent.attrib)
    # its neighbours keep theirs, exactly as next to a clip with sound
    rc2, plan2 = silent_reel()
    rc2[1][0].audio_rate = RATE
    with_sound = spine_clips(export(rc2, plan2, split_edits=split, transitions=False).xml)
    for k in (0, 2):
        assert fades(els[k])[:2] == fades(with_sound[k])[:2] != (0, 0)
        assert (els[k].get("audioStart"), els[k].get("audioDuration")) == (
            with_sound[k].get("audioStart"), with_sound[k].get("audioDuration"))
    assert (els[0].get("audioStart") is not None) == split


def test_a_clip_without_sound_in_rendered_mode_is_the_soundtracks_silence(tmp_path):
    rc, plan = silent_reel()
    total = sum(s.n for s in plan.segments) * Fraction(1, 25)
    wav = write_wav(tmp_path / "s.wav", total)
    out = export(rc, plan, soundtrack=wav, audio="rendered", transitions=True)
    assert out.warnings == []
    root = ET.fromstring(out.xml)
    b = root.find(".//asset[@id='a1']")
    assert b.get("hasAudio") == "0" and {"audioSources", "audioChannels", "audioRate"}.isdisjoint(b.attrib)
    els = spine_clips(out.xml)
    # like every piece: picture only, the soundtrack under it
    assert all(e.get("srcEnable") == "video" and e.find("asset-clip").get("ref") == "rSnd" for e in els)
    # the reel's timeline rate does not come from a clip without sound
    first_silent = [(rc[1][0], rc[1][1]), (rc[0][0], rc[0][1])]
    plan = make_plan([("b", 0, 150), ("a", 175, 60)], {"a": FD25, "b": FD25})
    out = export(first_silent, plan, transitions=False)
    assert ET.fromstring(out.xml).find(".//sequence").get("audioRate") == "48k"


def test_a_clip_without_sound_passes_the_dtd(tmp_path):
    require_dtd()
    rc, plan = silent_reel()
    total = sum(s.n for s in plan.segments) * Fraction(1, 25)
    wav = write_wav(tmp_path / "s.wav", total)
    for audio in ("clips", "rendered"):
        for split in (False, True):
            for tr in (True, False):
                out = export(rc, plan, soundtrack=wav, audio=audio, split_edits=split, transitions=tr)
                assert 'hasAudio="0"' in out.xml


def test_version_is_declared_as_asked():
    rc, plan = small_plan()
    assert '<fcpxml version="1.11">' in export(rc, plan, version="1.11").xml


# ── mixed frame rates ───────────────────────────────────────────────────────

def mixed_reel():
    """A 30 fps timeline with a 25 fps clip (timecode 01:00:00:00) and a
    59.94 fps clip (drop-frame timecode)."""
    a = clip("a", 30.0)
    b = clip("b", 25.0, tc="01:00:00:00")
    c = clip("c", 59.94, tc="00:59:58;02")
    fds = {"a": FD30, "b": FD25, "c": FD5994}
    pieces = [("a", 0, 90), ("a", 120, 45), ("b", 100, 75), ("b", 300, 31), ("c", 601, 60), ("c", 900, 47)]
    deltas = (0.004, -0.011, 0.0, 0.009, -0.016)
    plan = make_plan(pieces, fds, deltas=deltas, xfades=(0.012, 0.03, 0.01, 0.0, 0.02))
    return pairs(a, b, c), plan


@pytest.mark.parametrize("mode", [dict(), dict(split_edits=True), dict(fades=False)])
def test_mixed_rates_pieces(mode):
    rc, plan = mixed_reel()
    out = export(rc, plan, transitions=False, **mode)
    els = spine_clips(out.xml)
    sd = Fraction(1, 30)
    pos = Fraction(0)
    for el, seg in zip(els, plan.segments, strict=True):
        g = FP.clip_grid(*next(p for p in rc if p[0].id == seg.clip_id))
        cd = Fraction(*g.fd)
        assert el.get("ref") == f"a{[p[0].id for p in rc].index(seg.clip_id)}"
        assert T(el.get("offset")) == pos
        assert T(el.get("start")) == (g.t0 + seg.v_in) * cd
        assert T(el.get("duration")) == seg.n * sd
        assert el.get("tcFormat") == g.tcfmt
        pos += seg.n * sd
    assert [g.tcfmt for g in (FP.clip_grid(*p) for p in rc)] == ["NDF", "NDF", "DF"]
    if mode.get("split_edits"):
        for i, m in enumerate(plan.seams):
            l1 = audio_range(els[i])[1]
            r0 = audio_range(els[i + 1])[0]
            cut = T(els[i + 1].get("offset"))
            assert abs((l1 + r0) / 2 - cut - Fraction(m.delta)) <= Fraction(1, 2 * RATE)
            assert l1 - r0 == fades(els[i])[1] == fades(els[i + 1])[0] >= Fraction(1, 1000)
    else:
        assert all(el.get("audioStart") is None for el in els)


def test_mixed_rates_rendered_tiles(tmp_path):
    rc, plan = mixed_reel()
    total = sum(s.n for s in plan.segments) * Fraction(1, 30)
    out = export(rc, plan, soundtrack=write_wav(tmp_path / "s.wav", total), audio="rendered", transitions=False)
    assert_tiles(out.xml, total)


# ── the rendered soundtrack tiles the timeline ─────────────────────────────

def assert_tiles(xml: str, total: Fraction, transition_after: set[int] = frozenset()):
    """Each soundtrack piece sits exactly under its parent's picture, and in
    the soundtrack the pieces follow each other without gap or overlap, to the
    sample (except where a transition trimmed the picture)."""
    els = spine_clips(xml)
    pieces = []
    for el in els:
        (snd,) = [x for x in el if x.get("ref") == "rSnd"]
        assert snd.get("lane") == "-1" and el.get("srcEnable") == "video"
        p_off, p_start, p_dur = T(el.get("offset")), T(el.get("start")), T(el.get("duration"))
        tl = p_off + T(snd.get("offset")) - p_start  # where the sound starts on the timeline
        assert tl == p_off
        pieces.append((tl, T(snd.get("start")), T(snd.get("duration")), p_dur))
    assert pieces[0][1] == 0
    for k, ((tl, s, d, pd), nxt) in enumerate(zip(pieces, pieces[1:] + [None])):
        if k in transition_after:
            continue
        assert d == pd
        if nxt is None:
            assert s + d == total
            continue
        assert tl + d == nxt[0]          # on the timeline: abutting
        assert s + d == nxt[1]           # in the soundtrack: abutting
        for rate in (44100, 48000, 96000):  # ... and so on every sample grid
            assert round((s + d) * rate) == round(nxt[1] * rate)


@pytest.mark.parametrize("seed", range(6))
def test_rendered_pieces_tile_the_soundtrack(tmp_path, seed):
    rng = random.Random(seed)
    rates = [(25.0, FD25), (29.97, FD2997), (30.0, FD30), (59.94, FD5994)]
    chosen = [rng.choice(rates) for _ in range(rng.randint(1, 3))]
    clips_ = [clip(f"t{seed}_{i}", fps, tc=rng.choice([None, "01:00:00:00"])) for i, (fps, _) in enumerate(chosen)]
    fds = {c.id: fd for c, (_, fd) in zip(clips_, chosen)}
    pieces = []
    for c in clips_:
        v = rng.randint(0, 30)
        for _ in range(rng.randint(2, 12)):
            n = rng.randint(1, 200)
            pieces.append((c.id, v, n))
            v += n + rng.randint(1, 50)  # leave a gap (the timeline grid may be finer)
            v = max(v, int(Fraction(v)))
    sd = Fraction(*fds[clips_[0].id])
    # pieces must not overlap in a clip whose grid is coarser than the timeline's
    fixed = []
    for cid, v, n in pieces:
        cd = Fraction(*fds[cid])
        if fixed and fixed[-1][0] == cid:
            pv, pn = fixed[-1][1], fixed[-1][2]
            v = max(v, int(-(-(pv * cd + pn * sd) // cd)))
        fixed.append((cid, v, n))
    plan = make_plan(fixed, fds)
    total = sum(n for _, _, n in fixed) * sd
    out = export(pairs(*clips_), plan, soundtrack=write_wav(tmp_path / "s.wav", total),
                 audio="rendered", transitions=False)
    assert_tiles(out.xml, total)


def test_rendered_transition_crossfades_the_soundtrack(tmp_path):
    """At a clip junction the Slide trims 3 frames off both pieces; the
    outgoing soundtrack runs on under the transition and fades out while the
    incoming one fades in, each in sync with its own picture."""
    a, b = clip("a", 25.0), clip("b", 25.0)
    plan = make_plan([("a", 0, 100), ("a", 150, 50), ("b", 10, 80)], {"a": FD25, "b": FD25})
    total = Fraction(230, 25)
    out = export(pairs(a, b), plan, soundtrack=write_wav(tmp_path / "s.wav", total), audio="rendered")
    nodes = spine(out.xml)
    assert [n.tag for n in nodes] == ["asset-clip", "asset-clip", "transition", "asset-clip"]
    els = spine_clips(out.xml)
    fd = Fraction(1, 25)
    half = fcpxml.TRANSITION_FRAMES // 2
    snd = [[x for x in el if x.get("ref") == "rSnd"][0] for el in els]
    # piece 1: trimmed by 3 frames at its end; its sound runs 3 frames on, fading out
    assert T(els[1].get("duration")) == 47 * fd
    assert T(snd[1].get("start")) == 100 * fd and T(snd[1].get("duration")) == 50 * fd
    assert fades(snd[1])[:2] == (0, half * fd)
    # piece 2: starts 3 frames later in its source and in the soundtrack, fading in
    assert T(els[2].get("start")) == 13 * fd and T(els[2].get("offset")) == 147 * fd
    assert T(snd[2].get("start")) == 153 * fd and T(snd[2].get("duration")) == 77 * fd
    assert fades(snd[2])[:2] == (half * fd, 0)
    # in sync: soundtrack time minus plan position of the picture's frame is constant
    assert T(snd[2].get("start")) - (150 * fd + (13 - 10) * fd) == 0
    # the swipe sound moves off the soundtrack's lane
    sfx = [x for x in els[1] if x.get("ref") == "rSfx"]
    assert len(sfx) == 1 and sfx[0].get("lane") == "-2"
    assert_tiles(out.xml, total, transition_after={1})


# ── fades never exceed the piece ───────────────────────────────────────────

@pytest.mark.parametrize("split", [False, True])
def test_fades_never_exceed_the_piece(split):
    rng = random.Random(41 + split)
    for trial in range(25):
        fps, fd = rng.choice([(25.0, FD25), (29.97, FD2997), (59.94, FD5994)])
        c = clip(f"f{trial}", fps)
        pieces, v = [], 0
        for _ in range(rng.randint(2, 9)):
            n = rng.choice([1, 2, 3, rng.randint(1, 60)])
            pieces.append((c.id, v, n))
            v += n + rng.randint(1, 20)
        lim = float(Fraction(*fd)) / 2
        deltas = [rng.uniform(-lim, lim) * 0.999 if split else 0.0 for _ in pieces[1:]]
        xf = [rng.choice([0.0, 0.001, 0.02, 0.4, 3.0]) for _ in pieces[1:]]
        plan = make_plan(pieces, {c.id: fd}, deltas=deltas, xfades=xf)
        out = export(pairs(c), plan, split_edits=split, transitions=False)
        for el in spine_clips(out.xml):
            fi, fo, _ = fades(el)
            a0, a1 = audio_range(el)
            assert fi <= (a1 - a0) / 2 and fo <= (a1 - a0) / 2
            assert fi + fo <= a1 - a0
            if not split:
                assert fi + fo <= T(el.get("duration"))
            for f in (fi, fo):
                assert f == 0 or f >= Fraction(1, 1000)
        sd = Fraction(*fd)
        share = 4 if split else 2  # fade = xfade (split) or xfade / 2, at most half a piece
        too_long = [j for j, x in enumerate(xf)
                    if Fraction(x) / 2 > min(pieces[j][2], pieces[j + 1][2]) * sd / share + Fraction(1, RATE)]
        if too_long:
            (w,) = [w for w in out.warnings if w.code == "fade_clamped"]
            assert set(too_long) <= set(w.items)


# ── warnings and refusals ──────────────────────────────────────────────────

def test_sub_frame_offsets_are_reported_when_not_expressed():
    rc, plan = small_plan(deltas=(0.007, 0.0))
    for kw in (dict(), dict(fades=False)):
        out = export(rc, plan, transitions=False, **kw)
        (w,) = out.warnings
        assert w.code == "delta_not_expressed" and w.items == [0] and "1 seam" in str(w)
        # the sound stays with the picture
        assert all(e.get("audioStart") is None for e in spine_clips(out.xml))
    assert export(rc, plan, split_edits=True, transitions=False).warnings == []


def test_piece_past_the_last_frame_is_shortened():
    a = clip("a", 25.0, frames=320)
    plan = make_plan([("a", 0, 100), ("a", 290, 50)], {"a": FD25})
    out = export(pairs(a), plan, transitions=False)
    assert [w.code for w in out.warnings] == ["past_media_end"] and out.warnings[0].items == [1]
    last = spine_clips(out.xml)[-1]
    assert T(last.get("start")) + T(last.get("duration")) == Fraction(320, 25)


def test_soundtrack_of_the_wrong_length_is_reported(tmp_path):
    rc, plan = small_plan()
    out = export(rc, plan, soundtrack=write_wav(tmp_path / "s.wav", Fraction(8)), audio="rendered")
    assert [w.code for w in out.warnings] == ["soundtrack_length"]


def test_refusals(tmp_path):
    rc, plan = small_plan()
    reel = Reel(id="r", name="r", clip_ids=["a"])
    with pytest.raises(ValueError, match="soundtrack"):
        FP.export_reel_from_plan(reel, rc, plan, FP.ExportOptions(audio="rendered"))
    with pytest.raises(ValueError, match="audio mode"):
        FP.export_reel_from_plan(reel, rc, plan, FP.ExportOptions(audio="mixed"))
    other = clip("z", 25.0)
    with pytest.raises(ValueError, match="not in the reel"):
        FP.export_reel_from_plan(reel, pairs(other), plan)
    stale = make_plan([("a", 0, 100)], {"a": FD30})  # made for another frame rate
    with pytest.raises(ValueError, match="grid"):
        FP.export_reel_from_plan(reel, rc, stale)
    broken = small_plan()[1]
    broken.segments[1].a_in += 0.01  # sound slid against its picture
    with pytest.raises(ValueError, match="not sound"):
        FP.export_reel_from_plan(reel, rc, broken)


# ── transitions and subtitles ──────────────────────────────────────────────

def test_no_fades_or_split_at_a_transition_seam():
    a, b = clip("a", 25.0), clip("b", 25.0)
    plan = make_plan([("a", 0, 100), ("a", 150, 50), ("b", 10, 80)], {"a": FD25, "b": FD25},
                     deltas=(0.006, 0.01), xfades=(0.02, 0.02))
    for kw in (dict(), dict(split_edits=True)):
        out = export(pairs(a, b), plan, **kw)
        els = spine_clips(out.xml)
        assert fades(els[1])[1] == 0 and fades(els[2])[0] == 0  # the junction carries the Slide
        assert fades(els[0])[1] > 0 and fades(els[1])[0] > 0    # the plain seam is faded
        if kw:
            assert audio_range(els[1])[1] == T(els[2].get("offset"))
            assert audio_range(els[2])[0] == T(els[2].get("offset"))
            assert out.warnings == []
        else:  # only the plain seam's offset goes unexpressed
            assert [w.items for w in out.warnings] == [[0]]


def test_opted_in_cut_gets_a_transition():
    a = clip("a", 25.0, cuts=[CutRegion(id="c1", start=4.0, end=6.0, transition=True),
                              CutRegion(id="c2", start=8.0, end=9.0)])
    plan = make_plan([("a", 0, 100), ("a", 150, 50), ("a", 225, 60)], {"a": FD25})
    out = export(pairs(a), plan)
    nodes = spine(out.xml)
    assert [n.tag for n in nodes] == ["asset-clip", "transition", "asset-clip", "asset-clip"]
    assert T(nodes[1].get("offset")) == Fraction(97 - 3, 25)


def test_opted_in_cut_inside_removed_words_keeps_its_transition():
    """Removed words (4.131-5.355 s) swallow the start of a cut the user opted
    into a transition for (4.166-4.313 s), so the kept interval no longer ends
    where that cut starts. The older export matched the two and drops the
    transition; the plan export asks whether the cut starts in the removed
    gap between the two pieces, and keeps it."""
    words = [Word(text=" bir", start=3.6, end=4.1), Word(text=" iki", start=4.131, end=4.7, removed=True),
             Word(text=" üç", start=4.75, end=5.355, removed=True), Word(text=" dört", start=5.4, end=5.9)]
    a = clip("a", 25.0, dur=10.0, cuts=[CutRegion(id="c1", start=4.166, end=4.313, transition=True)],
             segments=[Segment(id=0, start=3.6, end=5.9, text="bir iki üç dört", words=words)])
    rc = pairs(a)
    reel = Reel(id="r", name="reel", clip_ids=["a"])
    assert cutlib.project_kept(a) == [(0.0, 4.131), (5.355, 10.0)]
    old = fcpxml.build_reel_fcpxml(reel, rc, "title", True)
    assert "<transition " not in old
    plan = plan_from_old_export(reel, rc)
    assert [(s.src_start, s.src_end) for s in plan.segments] == [(0.0, 4.131), (5.355, 10.0)]
    nodes = spine(export(rc, plan).xml)
    assert [n.tag for n in nodes] == ["asset-clip", "transition", "asset-clip"]


def plan_from_old_export(reel: Reel, rc) -> P.EditPlan:
    """The plan that reproduces the older export's cut points exactly."""
    xml = fcpxml.build_reel_fcpxml(reel, rc, transitions=False)
    grids = [FP.clip_grid(c, s) for c, s in rc]
    sd = Fraction(*grids[0].fd)
    kept = {f"a{i}": iter(cutlib.project_kept(c)) for i, (c, _s) in enumerate(rc)}
    segs, fds = [], {c.id: g.fd for (c, _s), g in zip(rc, grids)}
    for el in spine_clips(xml):
        i = int(el.get("ref")[1:])
        c, g = rc[i][0], grids[i]
        cd = Fraction(*g.fd)
        v_in = T(el.get("start")) / cd - g.t0
        n = T(el.get("duration")) / sd
        assert v_in.denominator == 1 and n.denominator == 1
        s = P.Segment(c.id, int(v_in), int(n), 0.0, 0.0, *next(kept[el.get("ref")]))
        s.a_in, s.a_out = P.p_in(s, g.fd), P.p_out(s, g.fd, grids[0].fd)
        segs.append(s)
    seams = [P.Seam(left=i, kind="junction" if segs[i].clip_id != segs[i + 1].clip_id else "pause")
             for i in range(len(segs) - 1)]
    assert P.problems(segs, seams, fds, grids[0].fd) == []
    return P.EditPlan(segs, seams, fds, grids[0].fd)


def _reel_with_subtitles(rates, seed, tcs=None):
    rng = random.Random(seed)
    clips_ = []
    for k, fps in enumerate(rates):
        c = random_clip(rng, f"o{seed}_{k}", fps, dur=24.0, sub_frame=False, segments=True)
        c.cuts = [x.model_copy(update={"transition": rng.random() < 0.5}) for x in c.cuts]
        if tcs and tcs[k]:
            TC[f"/fake/{c.id}.mov"] = tcs[k]
        clips_.append(c)
    disabled = [clips_[0].id] if len(clips_) > 2 else []
    return Reel(id="r", name="reel", clip_ids=[c.id for c in clips_], disabled_junctions=disabled), pairs(*clips_)


@pytest.mark.parametrize("rates,tcs", [
    ((25.0, 25.0, 25.0), None),
    ((29.97, 29.97), ("00:59:58;02", "01:00:00;00")),
    ((30.0,), None),
    ((59.94, 59.94), (None, "10:00:00;00")),
])
@pytest.mark.parametrize("subtitle_mode", ["title", "captions"])
@pytest.mark.parametrize("transitions", [True, False])
def test_same_edit_as_the_older_export(rates, tcs, subtitle_mode, transitions):
    """With fades off and the older export's cut points, the plan export writes
    the very same document: pieces, offsets, titles, transitions, swipe sounds."""
    for seed in range(3):
        reel, rc = _reel_with_subtitles(rates, seed + 17 * len(rates), tcs)
        plan = plan_from_old_export(reel, rc)
        old = fcpxml.build_reel_fcpxml(reel, rc, subtitle_mode, transitions)
        new = FP.build_reel_fcpxml_from_plan(
            reel, rc, plan, FP.ExportOptions(fades=False, subtitle_mode=subtitle_mode, transitions=transitions))
        check_doc(new)
        assert new == old
        if transitions:
            assert "<transition " in new


@pytest.mark.parametrize("rates", [(30.0, 59.94, 25.0, 29.97), (25.0, 30.0, 59.94)])
def test_mixed_rate_edit_matches_the_older_export(rates):
    """Mixed frame rates: the same pieces, transitions and swipe sounds; the
    same titles, except that
    * a title running over a piece's edge now ends exactly at the piece's
      edge, where the older export rounded the kept boundary instead (at most
      one timeline frame inside the piece);
    * a piece of another frame rate than the timeline's that follows a
      transition ends on its planned cut (less the next transition's half) to
      within 1 ms, where the older export could end up to a frame early; the
      head under the transition gives instead, and later offsets follow."""
    shifted_pieces = 0
    for seed in range(3):
        reel, rc = _reel_with_subtitles(rates, seed + 5)
        plan = plan_from_old_export(reel, rc)
        old = fcpxml.build_reel_fcpxml(reel, rc, "title", True)
        out = FP.export_reel_from_plan(reel, rc, plan, FP.ExportOptions(fades=False))
        check_doc(out.xml)
        assert out.warnings == []
        grids = {c.id: FP.clip_grid(c, s) for c, s in rc}
        sd = Fraction(*grids[rc[0][0].id].fd)
        o_nodes, n_nodes = spine(old), spine(out.xml)
        assert [n.tag for n in o_nodes] == [n.tag for n in n_nodes]
        pos, k = Fraction(0), -1
        for i, (o, n) in enumerate(zip(o_nodes, n_nodes)):
            if o.tag == "transition":
                assert {**o.attrib, "offset": None} == {**n.attrib, "offset": None}
                assert T(n.get("offset")) == pos - 3 * sd
                continue
            k += 1
            seg = plan.segments[k]
            g = grids[seg.clip_id]
            cd = Fraction(*g.fd)
            assert T(n.get("offset")) == pos
            pos += T(n.get("duration"))
            after = i > 0 and o_nodes[i - 1].tag == "transition"
            before = i + 1 < len(o_nodes) and o_nodes[i + 1].tag == "transition"
            if o.attrib != {**n.attrib, "offset": o.get("offset")}:
                # only a piece after a transition, on another grid, may differ
                assert after and cd != sd
                shifted_pieces += 1
                o_in, n_in = T(o.get("start")) - g.t0 * cd, T(n.get("start")) - g.t0 * cd
                o_end, n_end = o_in + T(o.get("duration")), n_in + T(n.get("duration"))
                planned_end = seg.v_in * cd + seg.n * sd - (3 * sd if before else 0)
                assert n_in >= o_in and o_end < planned_end
                assert abs(n_end - planned_end) <= Fraction(1, 1000) < planned_end - o_end
                assert n_in - o_in <= Fraction(1, 4)
                # the same swipe sound; a title entirely inside the head that
                # went under the transition goes with it
                assert [x.tag for x in o if x.tag != "title"] == [x.tag for x in n if x.tag != "title"]
                ot = [x.find(".//text-style").text for x in o if x.tag == "title"]
                nt = [x.find(".//text-style").text for x in n if x.tag == "title"]
                assert nt == ot[len(ot) - len(nt):]
                continue
            assert [(x.tag, x.attrib) for x in o if x.tag != "title"] == \
                   [(x.tag, x.attrib) for x in n if x.tag != "title"]
            ot = [x for x in o if x.tag == "title"]
            nt = [x for x in n if x.tag == "title"]
            assert [x.find(".//text-style").text for x in ot] == [x.find(".//text-style").text for x in nt]
            lo, hi = T(o.get("start")), T(o.get("start")) + T(o.get("duration"))
            for a, b in zip(ot, nt):
                a0, a1 = T(a.get("offset")), T(a.get("offset")) + T(a.get("duration"))
                b0, b1 = T(b.get("offset")), T(b.get("offset")) + T(b.get("duration"))
                assert a0 == b0 or (abs(a0 - b0) <= sd and b0 < a0 and b0 - lo < sd)
                assert a1 == b1 or (abs(a1 - b1) <= sd and b1 > a1 and hi - b1 < sd)
    assert shifted_pieces > 0


def test_subtitles_follow_the_planned_picture():
    """A piece the planner made longer than its kept interval keeps its title
    up to its own cut."""
    words = [Word(text="merhaba", start=1.0, end=1.5), Word(text=" dünya", start=1.6, end=2.4)]
    a = clip("a", 25.0, segments=[Segment(id=0, start=1.0, end=2.4, text="merhaba dünya", words=words)])
    plan = make_plan([("a", 0, 55), ("a", 100, 20)], {"a": FD25})
    plan.segments[0].src_end = 2.0  # kept interval ended earlier; the plan keeps 0.2 s of pause
    els = spine_clips(export(pairs(a), plan, transitions=False).xml)
    (title,) = els[0].findall("title")
    assert T(title.get("offset")) == 1 and T(title.get("duration")) == Fraction(6, 5)
    assert title.find(".//text-style").text == "merhaba dünya"


@pytest.mark.parametrize("audio", ["clips", "rendered"])
def test_quotes_in_words_and_names_keep_the_document_readable(tmp_path, audio):
    """A double quote in a word, a clip name, the reel name or the soundtrack's
    file name must not end the attribute it is written into."""
    text = 'Sonra "evet" dedi & <güldü>'
    words = [Word(text=" " + t, start=1 + k * 0.5, end=1.4 + k * 0.5) for k, t in enumerate(text.split())]
    a = clip("a", 25.0, segments=[Segment(id=0, start=1.0, end=3.4, text=text, words=words)])
    a.name = 'Çekim "son" & <2>\x0b'
    plan = make_plan([("a", 0, 100), ("a", 200, 50)], {"a": FD25})
    reel = Reel(id="r", name='Reel "bir" & <iki>', clip_ids=["a"])
    snd = write_wav(tmp_path / 'ses "son" & <2>.wav', Fraction(6)) if audio == "rendered" else None
    out = FP.export_reel_from_plan(reel, pairs(a), plan, FP.ExportOptions(audio=audio, transitions=False), soundtrack=snd)
    check_doc(out.xml)
    root = ET.fromstring(out.xml)
    (title,) = root.iter("title")
    assert title.get("name") == text
    assert " ".join(title.find(".//text-style").text.split()) == text
    assert root.find(".//asset[@id='a0']").get("name") == 'Çekim "son" & <2>'
    assert root.find(".//project").get("name") == 'Reel "bir" & <iki> (kitcut)'
    assert [c.get("name") for c in spine_clips(out.xml)] == ['Çekim "son" & <2> 1', 'Çekim "son" & <2> 2']
    if snd is not None:
        assert root.find(".//asset[@id='rSnd']").get("name") == 'ses "son" & <2>'


# ── size ────────────────────────────────────────────────────────────────────

def test_three_hundred_seams_export_quickly(tmp_path):
    rng = random.Random(9)
    a = clip("a", 29.97, tc="00:59:58;02", segments=[
        Segment(id=i, start=i * 1.7, end=i * 1.7 + 1.5, text=f"cümle {i}") for i in range(400)])
    b = clip("b", 25.0, segments=[Segment(id=i, start=i * 2.0, end=i * 2.0 + 1.8, text=f"s{i}") for i in range(300)])
    pieces, v = [], {"a": 0, "b": 0}
    for k in range(301):
        cid = "a" if k < 200 else "b"
        n = rng.randint(14, 70)
        pieces.append((cid, v[cid], n))
        v[cid] += n + rng.randint(3, 30) + (2 if cid == "b" else 0)
    lim = 1001 / 30000 / 2
    plan = make_plan(pieces, {"a": FD2997, "b": FD25},
                     deltas=[rng.uniform(-lim, lim) * 0.99 for _ in range(300)],
                     xfades=[rng.uniform(0.0, 0.03) for _ in range(300)])
    total = sum(n for _, _, n in pieces) * Fraction(1001, 30000)
    wav = write_wav(tmp_path / "s.wav", total)
    rc = pairs(a, b)
    reel = Reel(id="r", name="r", clip_ids=["a", "b"])
    for opts in (FP.ExportOptions(split_edits=True), FP.ExportOptions(audio="rendered"), FP.ExportOptions()):
        t = time.perf_counter()
        out = FP.export_reel_from_plan(reel, rc, plan, opts, soundtrack=wav)
        elapsed = time.perf_counter() - t
        assert elapsed < 0.5, elapsed
        assert len(spine_clips(out.xml)) == 301 and out.xml.count("<title ") > 200
        check_doc(out.xml)


# ── every mode against the DTD ─────────────────────────────────────────────

def test_every_mode_passes_the_dtd(tmp_path):
    require_dtd()
    rc, plan = mixed_reel()
    a = rc[0][0]
    a.segments = [Segment(id=0, start=0.5, end=3.5, text="bir iki üç"),
                  Segment(id=1, start=3.9, end=5.0, text="dört")]
    a.cuts = [CutRegion(id="x", start=3.0, end=4.0, transition=True)]
    total = sum(s.n for s in plan.segments) * Fraction(1, 30)
    wav = write_wav(tmp_path / "s.wav", total)
    for audio in ("clips", "rendered"):
        for fades_ in (True, False):
            for split in (False, True):
                for sub in ("title", "captions"):
                    for tr in (True, False):
                        for version in ("1.9", "1.10", "1.11"):
                            out = export(rc, plan, soundtrack=wav, audio=audio, fades=fades_,
                                         split_edits=split, subtitle_mode=sub, transitions=tr, version=version)
                            if tr:
                                assert "<transition " in out.xml


def test_pieces_of_one_kept_interval_never_get_an_opted_in_transition():
    """The planner may split a kept interval (e.g. to drop a breath); the cut
    after that interval does not belong to the seam between its pieces."""
    a = clip("a", 25.0, cuts=[CutRegion(id="c1", start=8.0, end=9.0, transition=True)])
    plan = make_plan([("a", 0, 100), ("a", 110, 90), ("a", 225, 60)], {"a": FD25})
    for s in plan.segments[:2]:
        s.src_start, s.src_end = 0.0, 8.0
    plan.segments[2].src_start, plan.segments[2].src_end = 9.0, 11.4
    nodes = spine(export(pairs(a), plan).xml)
    assert [n.tag for n in nodes] == ["asset-clip", "asset-clip", "transition", "asset-clip"]


# ── a transition into footage of another frame rate ────────────────────────

FD23976, FD50 = (1001, 24000), (100, 5000)
FPS = {FD25: 25.0, FD30: 30.0, FD2997: 29.97, FD5994: 59.94, FD23976: 23.976, FD50: 50.0}
# clip grid, timeline grid -> source frames from the plan's in point of the
# piece after the transition to its first frame shown (the half-transition
# alone needs ceil(3 timeline frames / clip frame)), and where that piece
# ends against its planned cut (seconds; + is later)
RATE_PAIRS = {
    "29.97 on 30": (FD2997, FD30, 3, Fraction(1, 10000)),
    "30 on 29.97": (FD30, FD2997, 4, -Fraction(1, 7500)),
    "25 on 30": (FD25, FD30, 5, 0),            # 3 would do for the transition
    "30 on 25": (FD30, FD25, 6, 0),            # 4 would do
    "59.94 on 30": (FD5994, FD30, 6, Fraction(1, 10000)),
    "23.976 on 29.97": (FD23976, FD2997, 4, 0),  # 3 would do
    "50 on 25": (FD50, FD25, 6, 0),
}
SOUND_MODES = [dict(fades=False), dict(), dict(split_edits=True), dict(split_edits=True, fades=False),
               dict(audio="rendered")]


def junction_into(clip_fd, seq_fd, b_lengths=(90, 50, 70)):
    """Two pieces of clip a (on the timeline's grid), a junction transition,
    pieces of clip b (on `clip_fd`) joined by ordinary seams with sub-frame
    deltas and crossfades, another junction transition, one piece of clip c."""
    a, c = clip("a", FPS[seq_fd]), clip("c", FPS[seq_fd])
    b = clip("b", FPS[clip_fd], tc="01:00:00:00")
    sd, cd = Fraction(*seq_fd), Fraction(*clip_fd)
    pieces = [("a", 0, 60), ("a", 80, 40)]
    v = 17
    for n in b_lengths:
        pieces.append(("b", v, n))
        v = math.ceil((v * cd + n * sd) / cd) + 9
    pieces.append(("c", 10, 60))
    deltas = [0.0 if x[0] != y[0] else float(d * sd) for (x, y), d in  # within half a timeline frame
              zip(zip(pieces, pieces[1:]), [0.12, 0.0, -0.18, 0.27, 0.0, 0.0])]
    xfades = [0.0 if x[0] != y[0] else f for (x, y), f in
              zip(zip(pieces, pieces[1:]), [0.02, 0.0, 0.03, 0.012, 0.0, 0.0])]
    plan = make_plan(pieces, {"a": seq_fd, "b": clip_fd, "c": seq_fd}, deltas=deltas, xfades=xfades)
    return pairs(a, b, c), plan


class Shown:
    """One exported spine piece against its segment, in source seconds."""

    def __init__(self, el, seg, grid, sd, tl, tr, plan_pos):
        cd = Fraction(*grid.fd)
        self.el, self.seg, self.cd, self.tl, self.tr, self.plan_pos = el, seg, cd, tl, tr, plan_pos
        self.off, self.dur = T(el.get("offset")), T(el.get("duration"))
        self.src_in = T(el.get("start")) - grid.t0 * cd
        self.in_f = self.src_in / cd
        self.end = self.src_in + self.dur
        self.p_in = seg.v_in * cd
        self.head = self.p_in + (3 * sd if tl else 0)
        self.planned_end = self.p_in + seg.n * sd - (3 * sd if tr else 0)
        assert self.in_f.denominator == 1 and (self.dur / sd).denominator == 1

    def heard_at(self, t):
        """Source second this piece plays at timeline position t."""
        return self.src_in + (t - self.off)


def shown(out, rc, plan) -> list[Shown]:
    grids = {c.id: FP.clip_grid(c, s) for c, s in rc}
    sd = Fraction(*plan.seq_fd)
    nodes = spine(out.xml)
    els = [n for n in nodes if n.tag == "asset-clip"]
    after = [i > 0 and nodes[i - 1].tag == "transition" for i, n in enumerate(nodes) if n.tag == "asset-clip"]
    before = after[1:] + [False]
    res, plan_pos = [], Fraction(0)
    for el, seg, tl, tr in zip(els, plan.segments, after, before, strict=True):
        res.append(Shown(el, seg, grids[seg.clip_id], sd, tl, tr, plan_pos))
        plan_pos += seg.n * sd
    return res


def soundtrack_ranges(ps: list[Shown]) -> list[tuple[Fraction, Fraction]]:
    out = []
    for p in ps:
        (snd,) = [x for x in p.el if x.get("ref") == "rSnd"]
        assert T(snd.get("offset")) == T(p.el.get("start"))  # under the piece's first frame
        out.append((T(snd.get("start")), T(snd.get("start")) + T(snd.get("duration"))))
    return out


def check_sound(mode, ps, plan, total, shift_of=lambda p: Fraction(0)):
    """The sound of every mode against the plan. `shift_of(p)`: how far the
    piece's picture ends from its planned cut (+ later)."""
    sd = Fraction(*plan.seq_fd)
    if mode.get("audio") == "rendered":
        snd = soundtrack_ranges(ps)
        assert snd[0][0] == 0 and snd[-1][1] == total
        for p, (s0, s1) in zip(ps, snd):
            # each stretch ends at the plan position of the segment's end
            assert s1 == p.plan_pos + p.seg.n * sd
            # in sync with the picture, but for how far the picture's end is off
            assert s0 - (p.plan_pos + p.src_in - p.p_in) == -shift_of(p)
        for i, p in enumerate(ps[:-1]):
            if not p.tr:  # every seam without a transition: abutting, to the sample
                assert snd[i][1] == snd[i + 1][0]
        return
    for i, (p, q) in enumerate(zip(ps, ps[1:])):
        if p.tr:
            continue
        m = plan.seams[i]
        cut = q.off
        l1 = audio_range(p.el)[1]
        r0 = audio_range(q.el)[0]
        if mode.get("split_edits"):
            centre = (l1 + r0) / 2
            assert abs(centre - cut - Fraction(m.delta)) <= Fraction(1, 2 * RATE)
            # both sounds meet at the plan's points: exactly but for the
            # rounding of delta to a sample and how far the picture's end is off
            e1 = p.heard_at(centre) - Fraction(p.seg.a_out)
            e2 = q.heard_at(centre) - Fraction(q.seg.a_in)
            assert abs(e1 - shift_of(p)) <= Fraction(1, 2 * RATE) and abs(e2) <= Fraction(1, 2 * RATE)
        else:
            assert l1 == cut == r0


@pytest.mark.parametrize("pair", list(RATE_PAIRS))
def test_a_piece_after_a_transition_ends_on_its_planned_cut(tmp_path, pair):
    """With mixed frame rates the piece after a transition cannot always take
    the first in point the half-transition allows: it starts on its clip's
    grid and lasts whole timeline frames, and its end is a planned seam. The
    head (under the transition) gives instead, so the end is the planned cut
    to within 1 ms, in every sound mode."""
    clip_fd, seq_fd, head, late = RATE_PAIRS[pair]
    for lengths in ((90, 50, 70), (40,)):  # (40,): one piece with a transition on both sides
        rc, plan = junction_into(clip_fd, seq_fd, lengths)
        sd = Fraction(*seq_fd)
        total = sum(s.n for s in plan.segments) * sd
        wav = write_wav(tmp_path / "s.wav", total)
        for mode in SOUND_MODES:
            out = export(rc, plan, soundtrack=wav, **mode)
            assert "transition_shift" not in [w.code for w in out.warnings]
            ps = shown(out, rc, plan)
            assert [p.tl for p in ps] == [False, False, True] + [False] * (len(lengths) - 1) + [True]
            b1 = ps[2]
            assert b1.in_f - b1.seg.v_in == head
            assert b1.end - b1.planned_end == late
            for p in ps:
                assert p.src_in >= p.head
                assert p.src_in - p.head <= min(Fraction(1, 4), p.seg.n * sd / 3)
                if p.cd == sd or not p.tl:  # on the timeline's grid, or no transition before: exact
                    assert p.end == p.planned_end and (p.src_in == p.head or p.cd != sd)
                assert abs(p.end - p.planned_end) <= Fraction(1, 1000)
            check_sound(mode, ps, plan, total, shift_of=lambda p: p.end - p.planned_end)


@pytest.mark.parametrize("clip_fd,seq_fd,n,first,loss", [
    # 24 source frames (a second) would be needed for whole 25 fps frames to end on the cut
    (FD23976, FD25, 90, 3, 4 * Fraction(1, 25) - 3 * Fraction(1001, 24000)),
    # fits from 5 source frames in, but that is more than a third of a 20-frame piece
    (FD25, FD5994, 20, 2, 5 * Fraction(1001, 60000) - 2 * Fraction(1, 25)),
])
def test_a_piece_that_cannot_end_on_its_cut_is_reported(tmp_path, clip_fd, seq_fd, n, first, loss):
    """When no in point within reach lets the piece end on its planned cut, it
    keeps the first one the transition allows, ends on the last whole
    timeline frame before the cut, and the warning says what it loses. The
    soundtrack still abuts at every seam without a transition (its sound
    runs ahead of the picture by that much)."""
    rc, plan = junction_into(clip_fd, seq_fd, (n, 50, 70))
    sd = Fraction(*seq_fd)
    total = sum(s.n for s in plan.segments) * sd
    wav = write_wav(tmp_path / "s.wav", total)
    for mode in SOUND_MODES:
        out = export(rc, plan, soundtrack=wav, **mode)
        (w,) = [w for w in out.warnings if w.code == "transition_shift"]
        assert w.items == [2] and w.amounts == [float(loss)]
        assert f"piece 3 by {float(loss) * 1000:.1f} ms" in str(w)
        ps = shown(out, rc, plan)
        b1 = ps[2]
        assert b1.in_f - b1.seg.v_in == first and b1.src_in - b1.head < b1.cd
        assert b1.planned_end - b1.end == loss and 0 < loss < sd
        check_sound(mode, ps, plan, total, shift_of=lambda p: p.end - p.planned_end)
    # with room for the shift the same pair fits
    if n == 20:
        rc, plan = junction_into(clip_fd, seq_fd, (30, 50, 70))
        out = export(rc, plan)
        assert "transition_shift" not in [w.code for w in out.warnings]
        b1 = shown(out, rc, plan)[2]
        assert b1.in_f - b1.seg.v_in == 5 and b1.end - b1.planned_end == -Fraction(1, 5000)


# ── titles from the built subtitles ────────────────────────────────────────

def cue(start, end, *lines: str) -> FP.TitleCue:
    return FP.TitleCue(Fraction(start), Fraction(end), lines)


def placed(xml: str) -> list[tuple[int, Fraction, Fraction, ET.Element]]:
    """Every title or caption as (index of the spine clip it hangs off, where
    it starts and ends on the timeline, the element), in timeline order."""
    out = []
    for i, el in enumerate(spine_clips(xml)):
        for t in el:
            if t.tag in ("title", "caption"):
                start = T(el.get("offset")) + T(t.get("offset")) - T(el.get("start"))
                out.append((i, start, start + T(t.get("duration")), t))
    return sorted(out, key=lambda x: x[1])


def check_titles(xml: str, sd: Fraction) -> None:
    """On the timeline grid, in lane 1, one after the other, each starting on
    a frame its parent shows."""
    els = spine_clips(xml)
    prev = Fraction(0)
    for i, a, b, t in placed(xml):
        assert t.get("lane") == "1"
        assert (a / sd).denominator == 1 and (b / sd).denominator == 1 and b > a >= prev
        off = T(els[i].get("offset"))
        assert off <= a < off + T(els[i].get("duration"))
        prev = b


def cut_reel():
    """A 25 fps clip (timecode 01:00:00:00) in three pieces: plan seconds
    0-4, 4-6 and 6-8.4. The first cut carries a transition (the pieces lose
    3 frames each side of it: timeline frames 0-97, 97-144, 144-204), the
    second is plain."""
    a = clip("a", 25.0, tc="01:00:00:00", cuts=[CutRegion(id="c1", start=4.0, end=6.0, transition=True),
                                               CutRegion(id="c2", start=8.0, end=9.0)])
    return pairs(a), make_plan([("a", 0, 100), ("a", 150, 50), ("a", 225, 60)], {"a": FD25})


CUT_REEL_CUES = (
    cue("1", "2", "bir", "iki"),
    cue("3", "3.96", "üç"),            # ends on frames the transition trims: at the cut
    cue("3.96", "4.08", "dört"),       # entirely on trimmed frames: left out
    cue("4.08", "5", "beş"),           # starts on trimmed frames: at the cut
    cue("5.6", "6.6", "altı"),         # over the plain cut: one title on the piece it starts in
    cue("6.56", "7", "yedi"),          # would start before the one before ends
    cue("7.2", "7.6"),                 # not translated
    cue("8", "8.4", "sekiz"),          # ends with the video
)


@pytest.mark.parametrize("audio", ["clips", "rendered"])
@pytest.mark.parametrize("subtitle_mode", ["title", "captions"])
def test_one_title_per_cue_exact(tmp_path, audio, subtitle_mode):
    rc, plan = cut_reel()
    wav = write_wav(tmp_path / "s.wav", Fraction(210, 25)) if audio == "rendered" else None
    out = export(rc, plan, soundtrack=wav, audio=audio, subtitle_mode=subtitle_mode,
                 titles=FP.TitleTrack("tr", CUT_REEL_CUES))
    nodes = spine(out.xml)
    assert [n.tag for n in nodes] == ["asset-clip", "transition", "asset-clip", "asset-clip"]
    assert T(nodes[1].get("offset")) == Fraction(94, 25)
    els = spine_clips(out.xml)
    assert [(T(e.get("offset")) * 25, T(e.get("duration")) * 25) for e in els] == [(0, 97), (97, 47), (144, 60)]
    got = [(i, a * 25, b * 25, t.find(".//text-style").text, t.get("name"), T(t.get("offset")))
           for i, a, b, t in placed(out.xml)]
    assert got == [
        (0, 25, 50, "bir\niki", "bir iki", Fraction(3601)),
        (0, 75, 97, "üç", "üç", Fraction(3603)),
        (1, 97, 119, "beş", "beş", Fraction(90153, 25)),
        (1, 134, 159, "altı", "altı", Fraction(90190, 25)),      # reaches past its piece (ends at 144)
        (2, 159, 169, "yedi", "yedi", Fraction(90240, 25)),
        (2, 194, 204, "sekiz", "sekiz", Fraction(90275, 25)),
    ]
    assert out.titles == 6
    check_titles(out.xml, Fraction(1, 25))
    tag = "title" if subtitle_mode == "title" else "caption"
    assert {t.tag for *_x, t in placed(out.xml)} == {tag}
    if subtitle_mode == "title":
        two = placed(out.xml)[0][3]
        one = placed(out.xml)[1][3]
        # a two-line title sits one line higher
        assert two.find("param").get("value") != one.find("param").get("value")
        assert ET.fromstring(out.xml).find(".//effect[@id='r3']") is not None
    else:
        assert all(t.get("role") == "iTT?captionFormat=ITT.tr" for *_x, t in placed(out.xml))
    # the titles come right after the sound's fades and before anything else hanging off a piece
    for el in els:
        kids = [k.tag for k in el]
        subs = [k for k, tg in enumerate(kids) if tg == tag]
        if subs:
            assert subs == list(range(subs[0], subs[0] + len(subs)))
            assert all(tg == "adjust-volume" for tg in kids[:subs[0]])
    assert [(w.code, w.message) for w in out.warnings if w.code.startswith("subtitles")] == [
        ("subtitles_without_text", "1 of 8 subtitles have no text yet (not translated) and were left out"),
        ("subtitles_on_trimmed_frames",
         "1 subtitle(s) lie entirely on frames that transitions trim away and were left out"),
    ]


def test_titles_over_clip_junctions_with_mixed_rates():
    """A 30 fps timeline with 25 fps and 59.94 fps footage: every title lies
    exactly where its cue is in the plan, on the piece showing its first frame."""
    rc, plan = mixed_reel()  # timeline frames 0-90-135-210-241-301-348
    cues = (cue("2", "3", "a0 to the cut"), cue("4", "5", "over the junction into b"),
            cue("5.5", "6", "b"), cue("7.9", "8.5", "over the junction into c"), cue("10.5", "11", "c"))
    out = export(rc, plan, transitions=False, titles=FP.TitleTrack("en", cues))
    grid_c = FP.clip_grid(*rc[2])
    got = [(i, a * 30, b * 30, T(t.get("offset"))) for i, a, b, t in placed(out.xml)]
    assert got == [
        (0, 60, 90, Fraction(2)),
        (1, 120, 150, Fraction(5)),
        (2, 165, 180, Fraction(90100, 25) + 1),
        (3, 237, 255, Fraction(90300, 25) + Fraction(27, 30)),
        (5, 315, 330, (grid_c.t0 + 900) * Fraction(1001, 60000) + Fraction(14, 30)),
    ]
    check_titles(out.xml, Fraction(1, 30))
    assert out.titles == 5 and not [w for w in out.warnings if w.code.startswith("subtitles")]


def where_shown(ps: list[Shown], plan: P.EditPlan, t: Fraction, end: bool) -> int:
    """The timeline frame showing plan time `t` (for an end: the moment
    before it) through the exported piece of the plan's segment that holds
    it, on that piece; read from the document."""
    sd = Fraction(*plan.seq_fd)
    k = max(i for i, p in enumerate(ps) if (p.plan_pos < t if end else p.plan_pos <= t) or i == 0)
    p = ps[k]
    at = p.off + (p.p_in + (t - p.plan_pos) - p.src_in)
    frame = math.floor(at / sd + Fraction(1, 2))
    return min(max(frame, p.off / sd), (p.off + p.dur) / sd)


@pytest.mark.parametrize("seed", range(6))
def test_titles_follow_the_picture_through_transitions(seed):
    """Random cues on mixed frame rates with transitions: each title spans
    the frames that show its cue, never overlaps the one before, and each
    cue is either a title or counted as left out."""
    rng = random.Random(seed)
    rc, plan = mixed_reel()
    sd = Fraction(1, 30)
    total = sum(s.n for s in plan.segments)
    cues, t = [], 0
    while True:
        t += rng.randint(0, 8)
        n = rng.randint(1, 40)
        if t + n > total:
            break
        cues.append(cue(t * sd, (t + n) * sd, *(["söz"] if rng.random() < 0.9 else [])))
        t += n
    for tr in (False, True):
        out = export(rc, plan, transitions=tr, titles=FP.TitleTrack("tr", tuple(cues)))
        check_titles(out.xml, sd)
        ps = shown(out, rc, plan)
        titles = placed(out.xml)
        left = {w.code: int(w.message.split()[0]) for w in out.warnings if w.code.startswith("subtitles")}
        assert len(titles) + sum(left.values()) == len(cues) == out.titles + sum(left.values())
        prev, it = 0, iter(titles)
        for c in cues:
            if not c.lines:
                continue
            a = max(where_shown(ps, plan, c.start, False), prev)
            b = where_shown(ps, plan, c.end, True)
            if b <= a:
                continue
            _i, a2, b2, _t = next(it)
            assert (a2 / sd, b2 / sd) == (a, b)
            prev = b
        assert next(it, None) is None
        if not tr:  # nothing trimmed: every cue with text is a title, exactly where it is in the plan
            assert [(a, b) for _i, a, b, _t in titles] == [(c.start, c.end) for c in cues if c.lines]


def test_an_empty_track_writes_no_titles():
    rc, plan = cut_reel()
    a = rc[0][0]
    a.segments = [Segment(id=0, start=0.5, end=3.5, text="bir iki üç")]
    out = export(rc, plan, titles=FP.TitleTrack("tr"))
    assert placed(out.xml) == [] and out.titles == 0
    assert ET.fromstring(out.xml).find(".//effect[@name='Basic Title']") is None
    # without a track: the transcript's segments, as before
    out = export(rc, plan)
    assert out.titles == 1 and [t.find(".//text-style").text for *_x, t in placed(out.xml)] == ["bir iki üç"]


def test_cue_titles_pass_the_dtd(tmp_path):
    require_dtd()
    rc, plan = mixed_reel()
    total = sum(s.n for s in plan.segments) * Fraction(1, 30)
    wav = write_wav(tmp_path / "s.wav", total)
    cues = (cue("0", "1.5", "İlk satır", "ikinci satır"), cue("4", "5", 'a "quote" & <tag>'),
            cue("5", "5.5"), cue("7.9", "8.5", "son"))
    for audio in ("clips", "rendered"):
        for sub in ("title", "captions"):
            for tr in (True, False):
                for version in ("1.9", "1.10", "1.11"):
                    out = export(rc, plan, soundtrack=wav, audio=audio, subtitle_mode=sub, transitions=tr,
                                 version=version, titles=FP.TitleTrack("tr", cues))
                    assert out.titles == 3
