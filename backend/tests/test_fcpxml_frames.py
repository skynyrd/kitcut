"""FCPXML edit points land on the frame nearest to each kept boundary.

Both exporters used to place the out point at round(start) + round(length),
up to a full frame off. These property-style tests drive random kept intervals
(including sub-frame cuts) through `build_fcpxml` and `build_reel_fcpxml` and
check, exactly (rational time), that:
  * in point is within half a source frame of the kept start,
  * out point (start + duration) is within half a frame of the kept end — the
    source frame for the single-clip exporter, the sequence frame in a reel
    (a timeline duration is whole sequence frames, so that is the finest
    reachable grid; equal to half a source frame when the rates match),
  * timeline offsets are gapless and monotonic, durations > 0, consecutive
    pieces of a source never overlap, nothing runs past the media.
"""
import random
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from app import cuts as cutlib
from app import fcpxml
from app.models import CutRegion, Project, Reel, Segment, Word

RATES = [25.0, 29.97, 30.0, 59.94]
TC: dict[str, str] = {}  # source path -> start timecode (default none)
FRAMES: dict[str, int] = {}  # source path -> true video frame count


@pytest.fixture(autouse=True)
def stub_media(monkeypatch):
    TC.clear()
    FRAMES.clear()
    monkeypatch.setattr(fcpxml.ffmpeg_utils, "start_timecode", lambda src: TC.get(str(src)))
    monkeypatch.setattr(
        fcpxml.ffmpeg_utils, "video_frame_count", lambda src: FRAMES.get(str(src), 10**7)
    )
    monkeypatch.setattr(fcpxml, "_sfx_source", lambda: Path("/fake/Air Swipe 05.wav"))
    monkeypatch.setattr(
        fcpxml.ffmpeg_utils, "probe", lambda src: {"duration": 0.5, "audio_rate": 44100}
    )


def T(s: str) -> Fraction:
    """'N/Ds' or 'Ns' → exact seconds."""
    assert s.endswith("s"), s
    n, _, d = s[:-1].partition("/")
    return Fraction(int(n), int(d or 1))


def frame(fps: float, tc: str | None = None) -> Fraction:
    fd = fcpxml._frame_duration(fps)
    if tc and ";" in tc:
        fd = (1001, 60000) if round(fps) >= 50 else (1001, 30000)
    return Fraction(*fd)


def random_clip(rng, cid, fps, *, dur=40.0, min_keep=0.15, keep_hi=2.5, cut_lo=0.0005,
                sub_frame=True, segments=False) -> Project:
    cuts, t, i = [], 0.0, 0
    while True:
        s = t + rng.uniform(min_keep, keep_hi)
        tiny = sub_frame and rng.random() < 0.35
        e = s + (rng.uniform(cut_lo, 0.03) if tiny else rng.uniform(0.07, 1.2))
        if e > dur - 0.5:
            break
        cuts.append(CutRegion(id=f"c{i}", start=s, end=e))
        t, i = e, i + 1
    segs = []
    if segments:
        t = 0.0
        while t < dur - 1:
            st, en = t + rng.uniform(0.0, 0.8), t + rng.uniform(1.0, 4.0)
            segs.append(Segment(id=len(segs), start=st, end=min(en, dur), text=f"w{len(segs)}",
                                words=[Word(text=f"w{len(segs)}", start=st, end=min(en, dur))]))
            t = en
    return Project(id=cid, name=cid, source_filename=f"{cid}.mov", duration=dur, width=1920,
                   height=1080, fps=fps, audio_rate=48000, language="en", cuts=cuts,
                   segments=segs)


def spine_clips(xml: str) -> list[ET.Element]:
    root = ET.fromstring(xml)
    return [el for el in root.find(".//spine") if el.tag == "asset-clip"]


def check_timeline(clips: list[ET.Element], first_offset: Fraction, grid: Fraction) -> None:
    pos = first_offset
    for el in clips:
        off, dur = T(el.get("offset")), T(el.get("duration"))
        assert off == pos, "timeline must be gapless and monotonic"
        assert dur > 0
        assert (dur / grid).denominator == 1 and ((off - first_offset) / grid).denominator == 1
        pos = off + dur


@pytest.mark.parametrize(
    "fps,tc",
    [(f, tc) for f in RATES for tc in (None, "01:00:00:00")]
    # drop-frame anchors (29.97/59.94, and a "30" fps DJI-style file with a DF
    # timecode, which exports on the true 29.97 grid)
    + [(29.97, "00:59:58;02"), (59.94, "00:59:58;02"), (30.0, "00:59:58;02")],
)
def test_single_clip_edit_points_within_half_frame(fps, tc):
    rng = random.Random(int(fps * 100) + len(tc or ""))
    for trial in range(12):
        p = random_clip(rng, f"s{trial}", fps)
        src = Path(f"/fake/{p.id}.mov")
        if tc:
            TC[str(src)] = tc
        cd = frame(fps, tc)
        t0 = fcpxml._timecode_frames(tc, round(fps))[0] * cd if tc else Fraction(0)
        kept = cutlib.project_kept(p)
        clips = spine_clips(fcpxml.build_fcpxml(p, src))
        assert len(clips) == len(kept)  # every piece ≥ min_keep survives
        check_timeline(clips, t0, cd)
        prev_out = None
        for el in clips:
            s, e = kept[int(el.get("name")[4:]) - 1]
            start, dur = T(el.get("start")), T(el.get("duration"))
            assert (start / cd).denominator == 1  # on the source's frame grid
            in_src, out_src = start - t0, start - t0 + dur
            assert abs(in_src - Fraction(s)) <= cd / 2
            assert abs(out_src - Fraction(e)) <= cd / 2
            if prev_out is not None:
                assert in_src >= prev_out  # consecutive pieces never overlap
            prev_out = out_src


def _reel_errors(clips_in: list[Project], transitions=False):
    reel = Reel(id="r", name="r", clip_ids=[c.id for c in clips_in])
    pairs = [(c, Path(f"/fake/{c.id}.mov")) for c in clips_in]
    xml = fcpxml.build_reel_fcpxml(reel, pairs, transitions=transitions)
    return xml, spine_clips(xml)


def check_reel(clips_in: list[Project], *, out_tol_frames=Fraction(1, 2)):
    """Reel without transitions: every kept piece emitted, in order; per-piece
    in/out errors; gapless offsets on the sequence grid; no source overlap."""
    tcs = [TC.get(f"/fake/{c.id}.mov") for c in clips_in]
    sd = frame(clips_in[0].fps, tcs[0])
    _xml, els = _reel_errors(clips_in)
    check_timeline(els, Fraction(0), sd)
    by_ref: dict[str, list[ET.Element]] = {}
    for el in els:
        by_ref.setdefault(el.get("ref"), []).append(el)
    for idx, c in enumerate(clips_in):
        cd = frame(c.fps, tcs[idx])
        t0 = fcpxml._timecode_frames(tcs[idx], round(c.fps))[0] * cd if tcs[idx] else 0
        kept = cutlib.project_kept(c)
        mine = by_ref[f"a{idx}"]
        assert len(mine) == len(kept)
        prev_out = None
        for el, (s, e) in zip(mine, kept):
            start, dur = T(el.get("start")), T(el.get("duration"))
            assert (start / cd).denominator == 1
            in_src, out_src = start - t0, start - t0 + dur
            assert abs(in_src - Fraction(s)) <= cd / 2, (c.fps, s, in_src)
            assert abs(out_src - Fraction(e)) <= sd * out_tol_frames, (c.fps, e, out_src)
            if prev_out is not None:
                assert in_src >= prev_out
            prev_out = out_src


@pytest.mark.parametrize("fps", RATES)
def test_reel_same_rate_edit_points_within_half_frame(fps):
    rng = random.Random(int(fps * 100))
    for trial in range(6):
        clips = [random_clip(rng, f"r{trial}_{k}", fps) for k in range(3)]
        if trial % 2:
            for c in clips:  # anchored sources too (DF for 29.97/59.94)
                TC[f"/fake/{c.id}.mov"] = "01:00:00;00" if round(fps) in (30, 60) and fps % 1 else "01:00:00:00"
        check_reel(clips)


@pytest.mark.parametrize(
    "rates",
    [
        (30.0, 59.94, 25.0, 29.97),  # 30 timeline: coarser, finer and incommensurate clips
        (59.94, 30.0, 25.0),
        (25.0, 30.0, 59.94),
        (29.97, 30.0, 29.97),
    ],
)
def test_reel_mixed_rates_edit_points(rates):
    """Clip grid ≠ sequence grid: in within half a CLIP frame; out within half
    a SEQUENCE frame (the finest the timeline can express). Cuts here are ≥ a
    couple of frames; sub-frame cuts are covered by the degenerate test."""
    rng = random.Random(sum(int(r * 100) for r in rates))
    for trial in range(6):
        clips = [
            random_clip(rng, f"m{trial}_{k}", fps, sub_frame=False)
            for k, fps in enumerate(rates)
        ]
        check_reel(clips)


@pytest.mark.parametrize("rates", [(25.0,), (59.94, 30.0, 25.0), (30.0, 59.94, 29.97)])
def test_degenerate_pieces_never_overlap_or_vanish_into_negative(rates):
    """Sub-frame kept pieces and cuts: pieces that round to nothing are
    dropped; the rest have positive length, never overlap in the source, stay
    inside the media, and the timeline stays gapless — single clip and reel."""
    rng = random.Random(7)
    for trial in range(10):
        clips = [
            random_clip(
                rng, f"d{trial}_{k}", fps, dur=12.0, min_keep=0.0005, keep_hi=0.12, cut_lo=0.0002
            )
            for k, fps in enumerate(rates)
        ]
        # a short asset: the last kept piece must be clamped, not overrun
        FRAMES[f"/fake/{clips[-1].id}.mov"] = int(11.97 * float(frame(clips[-1].fps)) ** -1)
        sd = frame(clips[0].fps)
        for transitions in (False, True):
            _xml, els = _reel_errors(clips, transitions=transitions)
            check_timeline(els, Fraction(0), sd)
            for idx, c in enumerate(clips):
                cd = frame(c.fps)
                end = FRAMES.get(f"/fake/{c.id}.mov", 10**7) * cd
                prev = None
                for el in (x for x in els if x.get("ref") == f"a{idx}"):
                    start, dur = T(el.get("start")), T(el.get("duration"))
                    assert dur > 0 and start + dur <= end
                    if prev is not None:
                        assert start >= prev
                    prev = start + dur
        single = clips[-1]
        els = spine_clips(fcpxml.build_fcpxml(single, Path(f"/fake/{single.id}.mov")))
        cd = frame(single.fps)
        check_timeline(els, Fraction(0), cd)
        prev = None
        for el in els:
            start, dur = T(el.get("start")), T(el.get("duration"))
            assert dur > 0 and start + dur <= FRAMES[f"/fake/{single.id}.mov"] * cd
            if prev is not None:
                assert start >= prev
            prev = start + dur


def test_out_point_is_nearest_frame_not_start_plus_rounded_length():
    """Kept 0.056..0.156 s at 25 fps = frames 1.4..3.9. Old: round(1.4) +
    round(2.5) = 1 + 2 → out at frame 3 (0.9 frame early). Now: out = frame 4."""
    p = Project(id="o", name="o", source_filename="o.mov", duration=1.0, fps=25.0,
                cuts=[CutRegion(id="a", start=0.0, end=0.056),
                      CutRegion(id="b", start=0.156, end=1.0)])
    (el,) = spine_clips(fcpxml.build_fcpxml(p, Path("/fake/o.mov")))
    reel_el = [x for x in _reel_errors([p])[1]]
    cd = Fraction(1, 25)
    for clip_el in (el, *reel_el):
        assert T(clip_el.get("start")) == 1 * cd
        assert T(clip_el.get("start")) + T(clip_el.get("duration")) == 4 * cd


def test_mixed_rate_transitions_handles_sfx_and_subtitles():
    """Mixed reel (30 fps timeline, 59.94 + 25 fps clips) with clip junctions
    and an opted-in internal cut-join: Slide centered on each edit, at least
    `half` sequence frames of handle trimmed off both sides, swipe SFX at the
    transition's first frame, subtitles on the sequence grid inside their own
    clip and never overlapping across an edit."""
    half = fcpxml.TRANSITION_FRAMES // 2
    rng = random.Random(3)
    a = random_clip(rng, "ta", 30.0, dur=12.0, sub_frame=False, segments=True)
    b = random_clip(rng, "tb", 59.94, dur=12.0, sub_frame=False, segments=True)
    c = random_clip(rng, "tc", 25.0, dur=12.0, sub_frame=False, segments=True)
    for clip in (a, b, c):
        clip.cuts = [x.model_copy(update={"transition": True}) for x in clip.cuts]
    sd = Fraction(1, 30)
    xml, _ = _reel_errors([a, b, c], transitions=True)
    spine = list(ET.fromstring(xml).find(".//spine"))
    els = [x for x in spine if x.tag == "asset-clip"]
    check_timeline(els, Fraction(0), sd)

    kept = {f"a{i}": cutlib.project_kept(p) for i, p in enumerate((a, b, c))}
    grids = {"a0": Fraction(1, 30), "a1": Fraction(1001, 60000), "a2": Fraction(1, 25)}
    seen = {k: 0 for k in kept}
    pieces = []  # (element, s, e, cd)
    for el in els:
        ref = el.get("ref")
        s, e = kept[ref][seen[ref]]
        seen[ref] += 1
        pieces.append((el, s, e, grids[ref]))

    n_trans = 0
    for k, node in enumerate(spine):
        if node.tag != "transition":
            continue
        n_trans += 1
        assert T(node.get("duration")) == fcpxml.TRANSITION_FRAMES * sd
        nxt = spine[k + 1]
        prv = spine[k - 1]
        assert T(node.get("offset")) == T(nxt.get("offset")) - half * sd  # centered
        # handles: the trimmed-off media is ≥ half seq frames on both sides
        pi = next(i for i, p in enumerate(pieces) if p[0] is nxt)
        el_b, s_b, _e_b, cd_b = pieces[pi]
        el_a, _s_a, e_a, cd_a = pieces[pi - 1]
        assert el_a is prv
        untrimmed_in = fcpxml._nearest(Fraction(s_b) / cd_b) * cd_b
        assert T(el_b.get("start")) - untrimmed_in >= half * sd
        out_a = T(el_a.get("start")) + T(el_a.get("duration"))
        assert Fraction(e_a) - out_a >= half * sd - sd / 2
        # SFX hangs off the outgoing clip at the transition's first frame
        sfx = [x for x in el_a if x.get("ref") == "rSfx"]
        assert len(sfx) == 1
        local = T(sfx[0].get("offset"))
        assert (local / sd).denominator == 1
        on_timeline = T(el_a.get("offset")) + local - T(el_a.get("start"))
        assert abs(on_timeline - T(node.get("offset"))) <= sd / 2
    assert n_trans >= 3  # junctions + internal joins

    # subtitles: seq grid, inside their parent, ordered without overlap
    prev_end = Fraction(-1)
    for el in els:
        p_start, p_dur, p_off = T(el.get("start")), T(el.get("duration")), T(el.get("offset"))
        for title in (x for x in el if x.tag == "title"):
            off, dur = T(title.get("offset")), T(title.get("duration"))
            assert dur > 0 and (off / sd).denominator == 1 and (dur / sd).denominator == 1
            assert p_start <= off and off + dur <= p_start + p_dur
            tl = p_off + off - p_start
            assert tl >= prev_end
            prev_end = tl + dur


def test_single_clip_subtitles_snap_inside_their_clip():
    rng = random.Random(11)
    p = random_clip(rng, "sub", 29.97, dur=20.0, segments=True)
    cd = Fraction(1001, 30000)
    els = spine_clips(fcpxml.build_fcpxml(p, Path("/fake/sub.mov")))
    kept = cutlib.project_kept(p)
    n = 0
    for el in els:
        s, e = kept[int(el.get("name")[4:]) - 1]
        start, dur = T(el.get("start")), T(el.get("duration"))
        for title in (x for x in el if x.tag == "title"):
            n += 1
            off, tdur = T(title.get("offset")), T(title.get("duration"))
            assert start <= off and off + tdur <= start + dur
            seg = next(
                sg for sg in p.segments if sg.text == title.find(".//text-style").text
            )
            assert abs(off - Fraction(max(seg.start, s))) <= cd / 2 or off == start
            assert abs(off + tdur - Fraction(min(seg.end, e))) <= cd / 2 or off + tdur == start + dur
    assert n > 0
