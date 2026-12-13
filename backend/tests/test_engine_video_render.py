"""video_render: the finished picture is frame-exact and the sound is in sync.

Real encodes throughout: coded sources (``video_synth``: every frame carries
its index as a block code) encoded as long-GOP files (H.264 with B-frames and
a 2 s GOP, open-GOP HEVC, MPEG-TS starting at 1.4 s, an MP4 trimmed with an
edit list, a rotated phone clip, 25 / 29.97 / 60 fps and a variable frame
rate), hand-made plans checked with ``plan.problems``, and every frame of
every finished file decoded and compared with what the picture rule names
(``video_synth.expected_codes``, which works from the frames ffmpeg decodes,
not from the packets the renderer reads).
"""
from __future__ import annotations

import dataclasses
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from app.engine import video_render
from app.engine.video_render import VideoOptions, VideoRenderError, render_video
from tests import video_synth as vs

pytestmark = pytest.mark.skipif(not vs.HAVE_FFMPEG, reason="ffmpeg not installed")

LOSSLESS = VideoOptions(quality="lossless")
SR = 48000


@pytest.fixture(scope="module")
def srcs(tmp_path_factory):
    return vs.shared_sources(tmp_path_factory)


@pytest.fixture(scope="module")
def outdir(tmp_path_factory):
    return tmp_path_factory.mktemp("video-out")


def fds(srcs):
    return {k: v.fd for k, v in srcs.items()}


def paths(srcs):
    return {k: v.path for k, v in srcs.items()}


def check_frames(out: Path, plan, srcs, f0: int = 0, f1: int | None = None) -> vs.Decoded:
    dec = vs.decode_frames(out)
    want = vs.expected_codes(plan, srcs, f0, f1)
    got = vs.read_codes(dec)
    assert len(got) == len(want)
    bad = [(i, g, w) for i, (g, w) in enumerate(zip(got, want)) if g != w]
    assert not bad, f"{len(bad)} of {len(want)} frames wrong, first: {bad[:5]}"
    return dec


# --------------------------------------------------------------------------
# Same-rate clips: long GOP, B-frames, open GOP, MPEG-TS, edit lists
# --------------------------------------------------------------------------
SAME_RATE = [
    ("a", 0, 5),            # the first frame of the file (a keyframe)
    ("e", 58, 4),           # HEVC across a keyframe whose leading frames need the GOP before
    ("a", 37, 1),           # one frame between keyframes
    ("a", 60, 4),           # starts on a keyframe
    ("f", 59, 3),           # MPEG-TS (first frame at 1.4 s), across a keyframe
    ("a", 100, 2), ("a", 104, 1), ("a", 107, 3), ("a", 111, 1), ("a", 113, 2),   # many short pieces
    ("a", 117, 1), ("a", 119, 2), ("a", 121, 1), ("a", 122, 1),                  # (one over the keyframe at 120)
    ("g", 0, 3),            # trimmed MP4: its first frame is mid-GOP, behind an edit list
    ("g", 20, 2), ("g", 25, 3),
    ("e", 0, 3), ("e", 90, 2), ("e", 299, 1),     # HEVC: first and last frames
    ("f", 0, 2), ("f", 100, 5), ("f", 299, 1),    # TS: first and last frames
    ("a", 10, 3),           # back to an earlier part of a clip
    ("g", 260, 1),          # the last frame of the trimmed file
    ("a", 299, 1),          # the last frame of the file
]
CLICKS = [0.5, 1.2345, 1.8]  # seconds of the finished video (58 frames = 1.933 s)


@pytest.fixture(scope="module")
def same_rate(srcs, outdir):
    plan = vs.make_plan(SAME_RATE, fds(srcs))
    n = sum(s.n for s in plan.segments)
    L = round(Fraction(n, 30) * SR)
    track = vs.click_track(outdir / "clicks.wav", L, SR, CLICKS)
    out = outdir / "same_rate.mp4"
    seen = []
    rep = render_video(plan, paths(srcs), track, out, options=LOSSLESS,
                       progress=lambda f, m: seen.append(f))
    return plan, out, rep, track, seen


def test_same_rate_every_frame(same_rate, srcs):
    plan, out, rep, _track, seen = same_rate
    check_frames(out, plan, srcs)
    assert rep.frames == sum(s.n for s in plan.segments)
    assert rep.warnings == []
    assert seen == sorted(seen) and seen[-1] == 1.0


def test_frame_count_rate_and_duration_exact(same_rate):
    plan, out, rep, _track, _seen = same_rate
    n = sum(s.n for s in plan.segments)
    info = vs.stream_info(out)
    v, a = info["video"], info["audio"]
    assert int(v["nb_read_packets"]) == n
    assert v["r_frame_rate"] == "30/1" and v["avg_frame_rate"] == "30/1"
    assert Fraction(v["start_time"]) == 0
    assert int(v["duration_ts"]) * Fraction(v["time_base"]) == Fraction(n, 30)
    assert rep.duration_s == pytest.approx(n / 30)
    # the sound starts with frame 0 and is exactly as long as the picture (to the sample)
    assert Fraction(a["start_time"]) == 0
    assert int(a["duration_ts"]) * Fraction(a["time_base"]) == Fraction(round(Fraction(n, 30) * SR), SR)
    assert v["color_space"] == "bt709" and v["color_transfer"] == "bt709" and v["color_primaries"] == "bt709"


def test_click_lands_on_its_time(same_rate):
    """A click placed at a known time of the soundtrack is heard at that time
    of the finished file (decoded as a player decodes it: AAC priming removed
    through the edit list)."""
    _plan, out, _rep, _track, _seen = same_rate
    got = vs.find_clicks(vs.decode_audio(out, SR), SR)
    assert len(got) == len(CLICKS)
    err = [abs(g - c) for g, c in zip(got, CLICKS)]
    assert max(err) < 0.0001, err   # well within a millisecond (measured: a few microseconds)


def test_range_render_equals_slice_of_full(same_rate, srcs, outdir):
    """frames=(f0, f1) gives exactly frames f0..f1-1 of the full render, and its
    sound (the soundtrack of that range) starts with its frame f0."""
    plan, full_out, _rep, track, _seen = same_rate
    f0, f1 = 7, 50  # both inside segments
    x, sr = vs.read_wav_range(track, round(Fraction(f0, 30) * SR), round(Fraction(f1, 30) * SR))
    part_track = outdir / "clicks_part.wav"
    vs.write_wav(part_track, x, sr, bits=24)
    out = outdir / "same_rate_part.mp4"
    rep = render_video(plan, paths(srcs), part_track, out, options=LOSSLESS, frames=(f0, f1))
    assert rep.frames == f1 - f0
    part = check_frames(out, plan, srcs, f0, f1)
    full = vs.decode_frames(full_out)
    assert np.array_equal(part.frames, full.frames[f0:f1])
    info = vs.stream_info(out)
    assert int(info["video"]["nb_read_packets"]) == f1 - f0
    assert Fraction(info["audio"]["start_time"]) == 0
    got = vs.find_clicks(vs.decode_audio(out, SR), SR)
    want = [c - f0 / 30 for c in CLICKS if f0 / 30 < c < f1 / 30]
    assert len(got) == len(want) and max(abs(g - w) for g, w in zip(got, want)) < 0.0001


# --------------------------------------------------------------------------
# Other frame rates on a 30 fps timeline, variable frame rate
# --------------------------------------------------------------------------
MIXED_RATES = [
    ("b", 0, 7), ("c", 0, 10), ("d", 0, 5), ("v", 0, 10),
    ("b", 10, 12), ("c", 59, 3), ("d", 119, 3), ("v", 45, 20),   # around keyframes and VFR gaps
    ("b", 49, 3), ("b", 52, 6), ("c", 100, 40), ("d", 125, 4), ("v", 118, 5),
    ("b", 248, 1), ("c", 290, 9), ("d", 585, 4), ("v", 195, 10),  # near the ends
]


@pytest.fixture(scope="module")
def mixed_rates(srcs, outdir):
    plan = vs.make_plan(MIXED_RATES, fds(srcs))
    out = outdir / "mixed_rates.mp4"
    rep = render_video(plan, paths(srcs), None, out, options=LOSSLESS)
    return plan, out, rep


def test_other_rates_and_vfr_every_frame(mixed_rates, srcs):
    plan, out, rep = mixed_rates
    dec = check_frames(out, plan, srcs)
    assert len(dec.frames) == sum(s.n for s in plan.segments)
    assert any("variable frame rate" in w for w in rep.warnings)
    assert "audio" not in vs.stream_info(out)


def test_other_rates_pick_what_the_rule_says(mixed_rates, srcs):
    """Spot checks of the rule itself: 25 fps on 30 repeats every 6th frame,
    60 fps on 30 takes every other one, 29.97 on 30 stays on its own frames."""
    plan, out, _rep = mixed_rates
    codes = vs.read_codes(vs.decode_frames(out))
    assert [c[1] for c in codes[:7]] == [0, 1, 1, 2, 3, 4, 5]          # b: floor(25 j / 30 + 1/4)
    assert [c[1] for c in codes[17:22]] == [0, 2, 4, 6, 8]             # d: 2 j
    assert [c[1] for c in codes[7:17]] == list(range(10))             # c: 29.97 within 1/4 frame of 30


def test_range_of_mixed_rates_equals_slice(mixed_rates, srcs, outdir):
    plan, full_out, _rep = mixed_rates
    f0, f1 = 25, 90
    out = outdir / "mixed_part.mp4"
    render_video(plan, paths(srcs), None, out, options=LOSSLESS, frames=(f0, f1))
    part = check_frames(out, plan, srcs, f0, f1)
    assert np.array_equal(part.frames, vs.decode_frames(full_out).frames[f0:f1])


def test_timeline_at_2997(srcs, outdir):
    plan = vs.make_plan([("c", 3, 20), ("b", 30, 10), ("c", 200, 15)], fds(srcs), seq_fd=(1001, 30000))
    out = outdir / "t2997.mov"  # QuickTime container
    n = sum(s.n for s in plan.segments)
    L = round(Fraction(n * 1001, 30000) * SR)
    track = vs.click_track(outdir / "clicks2997.wav", L, SR, [0.7])
    render_video(plan, paths(srcs), track, out, options=LOSSLESS)
    check_frames(out, plan, srcs)
    info = vs.stream_info(out)
    assert info["video"]["r_frame_rate"] == "30000/1001"
    assert int(info["video"]["nb_read_packets"]) == n
    assert int(info["video"]["duration_ts"]) * Fraction(info["video"]["time_base"]) == Fraction(n * 1001, 30000)
    assert int(info["audio"]["duration_ts"]) == L
    got = vs.find_clicks(vs.decode_audio(out, SR), SR)
    assert len(got) == 1 and abs(got[0] - 0.7) < 0.0001


# --------------------------------------------------------------------------
# Sizes, shapes, rotation
# --------------------------------------------------------------------------
def contain_rect(w: int, h: int, W: int = 320, H: int = 180) -> tuple[float, float, float, float]:
    s = min(W / w, H / h)
    return ((W - w * s) / 2, (H - h * s) / 2, w * s, h * s)


def test_clips_of_different_size_and_rotation(srcs, outdir):
    plan = vs.make_plan([("a", 0, 3), ("q", 0, 3), ("r", 0, 3), ("a", 10, 2), ("r", 30, 3), ("q", 40, 3)],
                        fds(srcs))
    out = outdir / "sizes.mp4"
    render_video(plan, paths(srcs), None, out, options=LOSSLESS)
    dec = vs.decode_frames(out)
    assert (dec.width, dec.height) == (320, 180)
    want = vs.expected_codes(plan, srcs)
    clip_src = {s.clip: s for s in srcs.values()}
    for i, (frame, w) in enumerate(zip(dec.frames, want)):
        src = clip_src[w[0]]
        rect = contain_rect(*src.size)
        assert vs.read_code(frame, rect) == w, f"frame {i}"
        x0, x1 = int(rect[0]), int(rect[0] + rect[2])
        if x0 > 4:  # the bars are black
            assert frame[:, : x0 - 2].max() <= 20 and frame[:, x1 + 2:].max() <= 20


def test_default_size_follows_the_first_clip_upright(srcs, outdir):
    plan = vs.make_plan([("r", 5, 4), ("a", 0, 3)], fds(srcs))
    out = outdir / "portrait.mp4"
    rep = render_video(plan, paths(srcs), None, out, options=LOSSLESS)
    assert (rep.width, rep.height) == (180, 320)
    dec = vs.decode_frames(out)
    assert (dec.width, dec.height) == (180, 320)
    assert vs.read_codes(dec)[:4] == [(8, k) for k in range(5, 9)]
    assert vs.read_code(dec.frames[6], contain_rect(320, 180, 180, 320)) == (1, 2)


@pytest.mark.parametrize("cover_y", [0.0, 1.0])
def test_cover_keeps_the_chosen_part(srcs, outdir, cover_y):
    """A square clip in a 16:9 frame with fit="cover": scaled to 320x320 and
    the top (cover_y=0) or bottom (cover_y=1) 180 rows kept."""
    plan = vs.make_plan([("q", 10, 3)], fds(srcs))
    out = outdir / f"cover{cover_y}.mp4"
    render_video(plan, paths(srcs), None, out,
                 options=VideoOptions(quality="lossless", width=320, height=180, fit="cover", cover_y=cover_y))
    dec = vs.decode_frames(out)
    for j, frame in enumerate(dec.frames):
        bits = vs.code_bits(10 + j, 9)
        if cover_y == 0.0:  # grid rows 0 and 1 (y 0..160 of the 320-high picture)
            assert vs.read_bits(frame, (0, 0, 320, 320), (8, 4), range(16)) == bits[:16]
        else:  # rows 2 and 3 (y 160..320), shifted up by 140
            assert vs.read_bits(frame, (0, -140, 320, 320), (8, 4), range(16, 32)) == bits[16:]


# --------------------------------------------------------------------------
# The end of the media
# --------------------------------------------------------------------------
def test_segment_past_the_last_frame_holds_it(srcs, outdir):
    plan = vs.make_plan([("a", 290, 15), ("b", 245, 10)], fds(srcs))
    out = outdir / "past_end.mp4"
    rep = render_video(plan, paths(srcs), None, out, options=LOSSLESS)
    codes = vs.read_codes(vs.decode_frames(out))
    assert codes == vs.expected_codes(plan, srcs)
    assert codes[:15] == [(1, k) for k in range(290, 300)] + [(1, 299)] * 5
    # 25 fps on 30: floor(245 + 25 j / 30 + 1/4), held at 249 from j = 6
    assert codes[15:] == [(2, k) for k in (245, 246, 246, 247, 248, 249, 249, 249, 249, 249)]
    assert len(rep.warnings) == 2 and all("past the last frame" in w for w in rep.warnings)


def test_segment_starting_after_the_last_frame_is_an_error(srcs, outdir):
    plan = vs.make_plan([("a", 300, 2)], fds(srcs))
    out = outdir / "after_end.mp4"
    with pytest.raises(VideoRenderError, match="after the last frame"):
        render_video(plan, paths(srcs), None, out, options=LOSSLESS)
    assert not out.exists()
    assert not [p for p in outdir.iterdir() if p.name.startswith(".after_end")]


def test_lossy_encode_keeps_the_frames(srcs, outdir):
    """A lossy encode (draft quality) gives the same frames."""
    plan = vs.make_plan([("e", 50, 15), ("a", 200, 10), ("b", 30, 10)], fds(srcs))
    out = outdir / "lossy.mp4"
    rep = render_video(plan, paths(srcs), None, out, options=VideoOptions(quality="draft"))
    assert rep.encoder in ("libx264", "h264_videotoolbox")  # VideoToolbox on a Mac
    check_frames(out, plan, srcs)


@pytest.mark.parametrize("wrong_key, attempts", [(120, [0, 1]), (240, [0, 1, 2])])
def test_a_seek_that_lands_late_is_retried(srcs, outdir, monkeypatch, wrong_key, attempts):
    """If the decoder's seek lands after the needed frames (as it does for some
    containers), the frames are recognised as missing and the run is decoded
    again from further back: 3 s earlier, then from the start. Simulated by
    giving frames 61..119 of clip a a keyframe that is too late."""
    real = video_render._probe_media

    def probe(path):
        m = real(path)
        if Path(path).name != srcs["a"].path.name:
            return m
        keys = list(m.key_pts)
        keys[61:120] = [m.pts[wrong_key]] * 59
        return dataclasses.replace(m, key_pts=keys)

    seen = []
    real_decoder = video_render._Render._decoder

    def decoder(self, run, pos, attempt):
        seen.append(attempt)
        return real_decoder(self, run, pos, attempt)

    monkeypatch.setattr(video_render, "_probe_media", probe)
    monkeypatch.setattr(video_render._Render, "_decoder", decoder)
    plan = vs.make_plan([("a", 70, 10)], fds(srcs))
    out = outdir / f"retry{wrong_key}.mp4"
    render_video(plan, paths(srcs), None, out, options=LOSSLESS)
    assert seen == attempts
    check_frames(out, plan, srcs)
