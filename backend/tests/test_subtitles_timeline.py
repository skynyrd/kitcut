"""Subtitle timing follows the finished video exactly: `pieces_from_cuts`
and `pieces_from_plan` must put every kept piece where the Final Cut
exporters (`fcpxml.build_reel_fcpxml`, `fcpxml_plan.export_reel_from_plan`)
put it.

Random reels (same and mixed frame rates, drop-frame timecodes, sub-frame
cuts, split clips, short media) go through both `subtitles.pieces_from_cuts`
and `fcpxml.build_reel_fcpxml(..., transitions=False)`; every piece's
timeline offset, source in point and length must equal the exporter's
`offset`, `start` and `duration` attributes, compared as exact rationals
turned into the same floats. Random edit plans are compared with the plan
export the same way. Transitions are not modelled by the subtitles yet, so
the exporters run without them."""

from __future__ import annotations

import random
from fractions import Fraction
from pathlib import Path

import pytest

from app import fcpxml, llm
from app import fcpxml_plan as FP
from app import subtitles as sub
from app.engine import plan as P
from app.models import Project, Reel
from tests import stub_claude
from tests.test_fcpxml_frames import T, frame, random_clip, spine_clips

TC: dict[str, str] = {}
FRAMES: dict[str, int] = {}


@pytest.fixture(autouse=True)
def stub_media(monkeypatch):
    stub_claude.clean_env(monkeypatch)
    monkeypatch.setenv("KITCUT_LLM", "off")
    monkeypatch.setattr(llm, "_status_cache", None)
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


def compare(clips) -> list[sub.Piece]:
    pairs = [(c, Path(f"/fake/{c.id}.mov")) for c in clips]
    reel = Reel(id="r", name="r", clip_ids=[c.id for c in clips])
    els = spine_clips(fcpxml.build_reel_fcpxml(reel, pairs, transitions=False))
    pieces = sub.pieces_from_cuts(pairs)
    assert len(pieces) == len(els)
    for p, el in zip(pieces, els):
        idx = int(el.get("ref")[1:])
        c = clips[idx]
        assert p.clip_id == c.id
        tc = TC.get(f"/fake/{c.id}.mov")
        cd = frame(c.fps, tc)
        t0 = fcpxml._timecode_frames(tc, round(c.fps))[0] * cd if tc else Fraction(0)
        off, start, dur = T(el.get("offset")), T(el.get("start")), T(el.get("duration"))
        assert p.out_start == float(off)
        assert p.src_in == float(start - t0)
        assert p.src_out == float(start - t0 + dur)
    # the timeline frame is the exporter's sequence frame
    seq = sub.sequence_frame(pairs)
    root_fmt = fcpxml.build_reel_fcpxml(reel, pairs, transitions=False)
    assert f'frameDuration="{seq[0]}/{seq[1]}s"' in root_fmt
    return pieces


RATE_SETS = [
    (25.0, 25.0, 25.0),
    (29.97, 29.97),
    (30.0, 59.94, 25.0, 29.97),
    (59.94, 30.0, 25.0),
    (25.0, 30.0, 59.94),
    (23.976, 24.0, 29.97),
]


@pytest.mark.parametrize("rates", RATE_SETS)
def test_pieces_match_the_exporter(rates):
    rng = random.Random(sum(int(r * 100) for r in rates))
    for trial in range(8):
        clips = [
            random_clip(rng, f"t{trial}_{k}", fps, sub_frame=trial % 2 == 0, segments=True,
                        dur=rng.uniform(20, 60))
            for k, fps in enumerate(rates)
        ]
        if trial % 4 == 1:  # timecoded sources, drop-frame where the rate has one
            for c in clips:
                df = round(c.fps) in (30, 60) and c.fps % 1
                TC[f"/fake/{c.id}.mov"] = "00:59:58;02" if df else "01:00:00:00"
        if trial % 4 == 2:  # a 30 fps file with a drop-frame timecode (DJI style) first
            TC[f"/fake/{clips[0].id}.mov"] = "00:59:58;02"
        if trial % 4 == 3:  # the last clip's media is shorter than its transcript says
            c = clips[-1]
            FRAMES[f"/fake/{c.id}.mov"] = int((c.duration - 0.7) / float(frame(c.fps)))
        if trial == 5:  # split clips: windows into one longer source
            clips[0].src_in, clips[0].src_out = 3.2, clips[0].duration - 4.1
        compare(clips)


def test_degenerate_pieces_match_too():
    rng = random.Random(11)
    for trial in range(10):
        clips = [
            random_clip(rng, f"d{trial}_{k}", fps, dur=12.0, min_keep=0.0005, keep_hi=0.12, cut_lo=0.0002)
            for k, fps in enumerate((59.94, 30.0, 25.0))
        ]
        compare(clips)


def test_hundreds_of_cuts_do_not_drift():
    """Summing float piece lengths drifts; the exact layout does not: the
    last piece of a 45-minute reel with ~1,500 cuts sits exactly where the
    exporter puts it."""
    rng = random.Random(3)
    clips = [random_clip(rng, f"long{k}", fps, dur=900.0, sub_frame=False)
             for k, fps in enumerate((29.97, 25.0, 59.94))]
    pieces = compare(clips)
    assert len(pieces) > 1000


def test_cached_probe_gives_the_same_layout_without_the_source_file():
    rng = random.Random(5)
    clips = [random_clip(rng, f"c{k}", fps) for k, fps in enumerate((29.97, 25.0))]
    TC[f"/fake/{clips[0].id}.mov"] = "00:59:58;02"
    with_src = sub.pieces_from_cuts([(c, Path(f"/fake/{c.id}.mov")) for c in clips])
    # probing cached the timecode and frame count on the clips
    without = sub.pieces_from_cuts([(c, None) for c in clips])
    assert with_src == without


@pytest.mark.parametrize("rates", [(29.97, 25.0), (59.94, 30.0, 25.0)])
def test_words_land_inside_their_piece_on_the_timeline(rates):
    rng = random.Random(len(rates))
    clips = [random_clip(rng, f"w{k}", fps, segments=True) for k, fps in enumerate(rates)]
    pairs = [(c, Path(f"/fake/{c.id}.mov")) for c in clips]
    pieces = sub.pieces_from_cuts(pairs)
    words = sub.output_words(pairs, pieces)
    assert words
    prev = -1.0
    for w in words:
        p = pieces[w.piece]
        assert p.clip_id == w.clip_id
        assert p.src_in - 1e-9 <= w.src_start <= w.src_end <= p.src_out + 1e-9
        assert w.start == pytest.approx(p.out_start + (w.src_start - p.src_in), abs=1e-9)
        assert p.out_start - 1e-9 <= w.start <= w.end <= p.out_end + 1e-9
        assert w.start >= prev
        prev = w.start
    # the cues built on them stay inside the video
    cues = sub.build_cues(words, sub.CueRules(), "en", frame_s=float(frame(clips[0].fps)),
                          timeline_end=pieces[-1].out_end)
    assert cues[-1].end <= pieces[-1].out_end + 1e-9


# ---- the edit plan ------------------------------------------------------------------------------


def plan_clip(cid: str, fps: float, dur: float) -> Project:
    return Project(id=cid, name=cid, source_filename=f"{cid}.mov", duration=dur, width=1920, height=1080,
                   fps=fps, audio_rate=48000, language="tr")


def random_plan(rng, clips) -> P.EditPlan:
    """Pieces in reel order, each clip's running forward without overlapping
    (on its own frame grid, lengths in timeline frames), seams with sound
    shifted by small deltas (which do not move the picture)."""
    pairs = [(c, Path(f"/fake/{c.id}.mov")) for c in clips]
    grids = {c.id: fcpxml.clip_grid(c, src) for c, src in pairs}
    seq_fd = grids[clips[0].id].fd
    sd = Fraction(*seq_fd)
    segs = []
    for c in clips:
        cd = Fraction(*grids[c.id].fd)
        end = Fraction(int(c.duration * 1000), 1000) - 1
        t = Fraction(0)
        while True:
            v_in = -(-(t + Fraction(rng.randint(0, 40), 25)) // cd)  # ceil: first frame at or after
            n = rng.randint(1, 160)
            if v_in * cd + n * sd > end:
                break
            s = P.Segment(c.id, v_in, n, 0.0, 0.0, 0.0, 0.0)
            s.a_in, s.a_out = P.p_in(s, grids[c.id].fd), P.p_out(s, grids[c.id].fd, seq_fd)
            s.src_start, s.src_end = s.a_in, s.a_out
            segs.append(s)
            t = v_in * cd + n * sd
    seams = []
    limit = 0.5 * float(sd)
    for i in range(len(segs) - 1):
        d = rng.uniform(-limit, limit) * rng.choice([0, 1])
        segs[i].a_out += d
        segs[i + 1].a_in += d
        kind = "junction" if segs[i].clip_id != segs[i + 1].clip_id else "pause"
        seams.append(P.Seam(left=i, kind=kind, delta=d))
    fds = {cid: g.fd for cid, g in grids.items()}
    assert P.problems(segs, seams, fds, seq_fd, P.PlanParams()) == []
    return P.EditPlan(segs, seams, fds, seq_fd)


def compare_plan(clips, plan, media_frames=None) -> list[sub.Piece]:
    pairs = [(c, Path(f"/fake/{c.id}.mov")) for c in clips]
    reel = Reel(id="r", name="r", clip_ids=[c.id for c in clips])
    out = FP.export_reel_from_plan(reel, pairs, plan, FP.ExportOptions(transitions=False))
    els = spine_clips(out.xml)
    pieces = sub.pieces_from_plan(plan, media_frames)
    assert len(pieces) == len(els) == len(plan.segments)
    for p, el in zip(pieces, els):
        c = clips[int(el.get("ref")[1:])]
        assert p.clip_id == c.id
        g = fcpxml.clip_grid(c, Path(f"/fake/{c.id}.mov"))
        t0 = g.t0 * Fraction(*g.fd)
        off, start, dur = T(el.get("offset")), T(el.get("start")), T(el.get("duration"))
        assert p.out_start == float(off)
        assert p.src_in == float(start - t0)
        assert p.src_out == float(start - t0 + dur)
    return pieces


PLAN_RATES = [(25.0,), (29.97, 29.97), (30.0, 59.94, 25.0, 29.97), (59.94, 30.0, 25.0), (23.976, 24.0, 29.97)]


@pytest.mark.parametrize("rates", PLAN_RATES)
def test_plan_pieces_match_the_plan_export(rates):
    rng = random.Random(sum(int(r * 100) for r in rates) + 1)
    for trial in range(6):
        clips = [plan_clip(f"p{trial}_{k}", fps, rng.uniform(15, 60)) for k, fps in enumerate(rates)]
        if trial % 3 == 1:  # timecoded sources, drop-frame where the rate has one
            for c in clips:
                df = round(c.fps) in (30, 60) and c.fps % 1
                TC[f"/fake/{c.id}.mov"] = "00:59:58;02" if df else "01:00:00:00"
        if trial % 3 == 2:  # a 30 fps file with a drop-frame timecode first: the 29.97 grid
            TC[f"/fake/{clips[0].id}.mov"] = "00:59:58;02"
        compare_plan(clips, random_plan(rng, clips))


def test_plan_pieces_stop_at_the_last_frame_like_the_export():
    rng = random.Random(8)
    for trial in range(6):
        clips = [plan_clip(f"m{trial}_{k}", fps, 30.0) for k, fps in enumerate((29.97, 25.0, 59.94))]
        plan = random_plan(rng, clips)
        # the last piece of every clip reaches past its media's real end
        frames = {}
        for c in clips:
            mine = [s for s in plan.segments if s.clip_id == c.id]
            fd = plan.fds[c.id]
            last = mine[-1]
            frames[c.id] = last.v_in + max(1, int((Fraction(last.n * plan.seq_fd[0], plan.seq_fd[1])
                                                    / Fraction(*fd)) // 2))
            FRAMES[f"/fake/{c.id}.mov"] = frames[c.id]
        pieces = compare_plan(clips, plan, frames)
        assert sub.pieces_from_plan(plan) != pieces  # without the frame counts it would differ


def test_plan_and_cut_layouts_agree_when_the_plan_follows_the_cuts():
    """A plan whose pieces are the exporter's frame-rounded kept pieces lays
    the words out exactly as the cut list does."""
    rng = random.Random(2)
    clips = [random_clip(rng, f"f{k}", fps, segments=True) for k, fps in enumerate((29.97, 25.0))]
    pairs = [(c, Path(f"/fake/{c.id}.mov")) for c in clips]
    by_cuts = sub.pieces_from_cuts(pairs)
    seq_fd = sub.sequence_frame(pairs)
    fds = {c.id: fcpxml.clip_grid(c, src).fd for c, src in pairs}
    segs = []
    for p in by_cuts:
        cd, sd = Fraction(*fds[p.clip_id]), Fraction(*seq_fd)
        v_in = round(Fraction(p.src_in) / cd)
        n = round((Fraction(p.src_out) - Fraction(p.src_in)) / sd)
        segs.append(P.Segment(p.clip_id, v_in, n, 0.0, 0.0, 0.0, 0.0))
    plan = P.EditPlan(segs, [], fds, seq_fd)
    assert sub.pieces_from_plan(plan) == by_cuts
    assert sub.output_words(pairs, sub.pieces_from_plan(plan)) == sub.output_words(pairs, by_cuts)
