"""video_render: burned-in subtitles, overlays (picture and sound), cancel,
failures and colour (HDR), with real ffmpeg encodes.

Pictures are compared with a render of the same plan without the extra
(lossless, so every pixel the extra did not touch is identical), which shows
on exactly which frames and where it appears.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from app.engine import video_render
from app.engine.video_render import (
    BurnCue,
    Overlay,
    SubtitleStyle,
    VideoOptions,
    VideoRenderCancelled,
    VideoRenderError,
    render_video,
)
from tests import video_synth as vs

pytestmark = pytest.mark.skipif(not vs.HAVE_FFMPEG, reason="ffmpeg not installed")

LOSSLESS = VideoOptions(quality="lossless")
SR = 48000
N = 45  # frames of the plain plan below (1.5 s at 30 fps)


@pytest.fixture(scope="module")
def srcs(tmp_path_factory):
    return vs.shared_sources(tmp_path_factory)


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("video-extras")


@pytest.fixture(scope="module")
def plain(srcs, work):
    """One clip, 45 frames, and its render without extras (luma and RGB)."""
    plan = vs.make_plan([("a", 0, N)], {"a": (1, 30)})
    out = work / "plain.mp4"
    render_video(plan, {"a": srcs["a"].path}, None, out, options=LOSSLESS)
    return plan, vs.decode_frames(out).frames.astype(int), vs.decode_frames(out, pix_fmt="rgb24").frames.astype(int)


def changed(a: np.ndarray, b: np.ndarray, thr: int = 40) -> tuple[int, int, int, int] | None:
    """(x0, x1, y0, y1) inclusive bounding box of the pixels that differ by
    more than thr, or None."""
    d = np.abs(a - b)
    if d.ndim == 3:
        d = d.max(axis=2)
    ys, xs = np.nonzero(d > thr)
    return (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())) if xs.size else None


# --------------------------------------------------------------------------
# Subtitles
# --------------------------------------------------------------------------
CUES = [
    BurnCue(0.1, 0.5, ("xxxxxxxxxx",)),               # frames 3..14 (0.1 s is frame 3 exactly)
    BurnCue(0.51, 0.7, ('x{\\N},\'ş"x',)),            # 16..20: braces, a backslash before N, comma, quotes
    BurnCue(0.8, 1.0, ("ğüşıöçİĞÜŞ",)),               # 24..29: Turkish letters
    BurnCue(1.0, 1.2, ("one", "two")),                # 30..35: two lines, right after the previous cue
    BurnCue(1.2, 1.4, ("a\\nb\\hc{}d\\\\e",)),         # 36..41: more backslashes (13 characters)
    BurnCue(1.4, 1.45, ("xxxxxxxxxxxxx",)),           # 42..43: 13 x for comparison
    BurnCue(2.0, 3.0, ("after the end",)),            # not in the video
]
CUE_FRAMES = [(3, 15), (16, 21), (24, 30), (30, 36), (36, 42), (42, 44)]


def _mono_font() -> str | None:
    """A monospaced font libass can find here (macOS: Menlo), or None."""
    if sys.platform == "darwin":
        return "Menlo"
    if shutil.which("fc-match") is None:
        return None
    r = subprocess.run(["fc-match", "-f", "%{family}", "DejaVu Sans Mono"], capture_output=True, text=True)
    return "DejaVu Sans Mono" if "DejaVu Sans Mono" in r.stdout else None


MONO_FONT = _mono_font()
MONO = SubtitleStyle(font=MONO_FONT or "monospace", bold=False, size=0.1)


@pytest.fixture(scope="module")
def subtitled(srcs, work, plain):
    plan, _y, _rgb = plain
    out = work / "subs.mp4"
    rep = render_video(plan, {"a": srcs["a"].path}, None, out, options=LOSSLESS, subtitles=CUES, style=MONO)
    return out, rep


def test_subtitles_on_exactly_their_frames(plain, subtitled):
    _plan, base, _rgb = plain
    out, rep = subtitled
    sub = vs.decode_frames(out).frames.astype(int)
    assert len(sub) == N and rep.warnings == []
    on = {F for a, b in CUE_FRAMES for F in range(a, b)}
    for F in range(N):
        box = changed(sub[F], base[F])
        assert (box is not None) == (F in on), f"frame {F}: {box}"
        if box is not None:  # bottom centre of the frame
            assert box[2] > 120 and box[3] < 180 and abs((box[0] + box[1]) / 2 - 160) < 4


@pytest.mark.skipif(MONO_FONT is None, reason="no known monospaced font")
def test_subtitle_text_survives_as_written(plain, subtitled):
    """In a monospaced font, text of n characters is n cells wide: the odd
    characters are drawn as themselves (an unescaped "{...}" would vanish as
    an override tag, "\\N" would break the line), Turkish letters have their
    marks, and the two-line cue has two lines."""
    _plan, base, _rgb = plain
    out, _rep = subtitled
    sub = vs.decode_frames(out).frames.astype(int)
    box = {a: changed(sub[a], base[a]) for a, _b in CUE_FRAMES}
    width = {a: b[1] - b[0] for a, b in box.items()}
    height = {a: b[3] - b[2] for a, b in box.items()}
    assert abs(width[16] - width[3]) <= 2 and abs(width[24] - width[3]) <= 2       # 10 cells each
    assert abs(width[36] - width[42]) <= 2 and width[36] > width[3] + 20           # 13 cells each
    assert height[24] > height[3] + 6                                              # accents above, cedillas below
    assert height[30] > 1.6 * height[3] and width[30] < 0.4 * width[3]              # "one" over "two"


def test_subtitles_in_a_range_render(srcs, work, plain, subtitled):
    plan, _y, _rgb = plain
    out, _rep = subtitled
    part = work / "subs_part.mp4"
    render_video(plan, {"a": srcs["a"].path}, None, part, options=LOSSLESS, subtitles=CUES, style=MONO,
                 frames=(10, 40))
    assert np.array_equal(vs.decode_frames(part).frames, vs.decode_frames(out).frames[10:40])


# --------------------------------------------------------------------------
# Overlays: pictures
# --------------------------------------------------------------------------
GIF_COLOURS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]


@pytest.fixture(scope="module")
def picture_overlays(srcs, work, plain):
    plan, _y, _rgb = plain
    ring = np.zeros((64, 64, 4), np.uint8)
    ring[..., 0], ring[..., 3] = 255, 255
    ring[16:48, 16:48, 3] = 0  # a transparent hole
    vs.rgba_png(work / "ring.png", ring)
    frames = []
    for c in GIF_COLOURS:  # left half coloured, right half transparent
        f = np.zeros((40, 40, 4), np.uint8)
        f[:, :20, :3], f[:, :20, 3] = c, 255
        frames.append(f)
    vs.rgba_gif(work / "anim.gif", frames, 10)
    ovs = [
        Overlay(work / "ring.png", 0.2, 0.3, x=0.25, y=0.5, w=0.2),                 # 64x64 at (48, 58), frames 6..14
        Overlay(work / "anim.gif", 0.5, 1.0, x=0.75, y=0.3, w=0.15, loop=True),     # 48x48 at (216, 30), from 15
        Overlay(work / "anim.gif", 0.51, 1.0, x=0.75, y=0.76, w=0.15),              # 48x48 at (216, 112), from 16
    ]
    out = work / "pictures.mp4"
    rep = render_video(plan, {"a": srcs["a"].path}, None, out, options=LOSSLESS, overlays=ovs)
    return ovs, out, rep


def gif_frame_at(F: int, start_s: Fraction, loop: bool) -> int | None:
    """Which GIF frame (10 fps, 4 frames) finished frame F shows: the last
    one at or before F/30 + 1/120 seconds, None once a non-looping GIF ended."""
    m = Fraction(F, 30) + Fraction(1, 120) - start_s
    k = int(m * 10)
    if not loop and k >= 4:
        return None
    return k % 4


def colour_name(p: np.ndarray) -> int:
    return min(range(len(GIF_COLOURS)), key=lambda i: np.abs(np.array(GIF_COLOURS[i]) - p).sum())


def test_still_overlay_position_size_and_transparency(plain, picture_overlays):
    _plan, _y, base = plain
    _ovs, out, _rep = picture_overlays
    rgb = vs.decode_frames(out, pix_fmt="rgb24").frames.astype(int)
    for F in range(N):
        region = (slice(40, 140), slice(0, 160))
        box = changed(rgb[F][region], base[F][region])
        if 6 <= F < 15:  # [first frame at/after 0.2 s, first at/after 0.5 s)
            assert box == (48, 111, 58 - 40, 121 - 40), f"frame {F}"
            assert np.abs(rgb[F, 62, 52] - (255, 0, 0)).max() <= 6                  # the ring is red
            assert np.array_equal(rgb[F, 80:100, 70:90], base[F, 80:100, 70:90])  # the hole shows the clip
        else:
            assert box is None, f"frame {F}"


def test_gif_overlay_frames_looping_and_end(plain, picture_overlays):
    _plan, _y, base = plain
    _ovs, out, rep = picture_overlays
    rgb = vs.decode_frames(out, pix_fmt="rgb24").frames.astype(int)
    for F in range(N):
        for start, loop, y0 in ((Fraction(1, 2), True, 30), (Fraction(51, 100), False, 112)):
            region = (slice(y0 - 5, y0 + 53), slice(160, 320))
            box = changed(rgb[F][region], base[F][region])
            want = gif_frame_at(F, start, loop) if F >= (15 if loop else 16) else None
            if want is None:
                assert box is None, f"frame {F}"
                continue
            # the left half only (its scaled edge may touch one more column)
            assert box[0] == 216 - 160 and box[1] in (239 - 160, 240 - 160) and box[2:] == (5, 52), (F, box)
            assert colour_name(rgb[F, y0 + 24, 216 + 12]) == want, f"frame {F}"
            assert np.array_equal(rgb[F, y0:y0 + 48, 244:264], base[F, y0:y0 + 48, 244:264])  # transparent half
    assert any("disappears" in w for w in rep.warnings)


def test_overlays_in_a_range_render(srcs, work, plain, picture_overlays):
    plan, _y, _rgb = plain
    ovs, out, _rep = picture_overlays
    part = work / "pictures_part.mp4"
    render_video(plan, {"a": srcs["a"].path}, None, part, options=LOSSLESS, overlays=ovs, frames=(10, 40))
    assert np.array_equal(vs.decode_frames(part).frames, vs.decode_frames(out).frames[10:40])


def test_silent_video_overlay_with_transparency(srcs, work, plain):
    """A QuickTime video with an alpha channel and no sound (10 fps, 4
    frames): 80x80 at (120, 50), frames 9..20 (0.3 s to 0.7 s), each finished
    frame showing the overlay frame on screen then, the transparent half
    showing the clip; the video stays silent."""
    plan, _y, base = plain
    frames = []
    for c in GIF_COLOURS:
        f = np.zeros((40, 40, 4), np.uint8)
        f[:, :20, :3], f[:, :20, 3] = c, 255
        frames.append(f)
    clip = vs.rgba_video(work / "alpha.mov", frames, 10)
    out = work / "alpha_over.mp4"
    rep = render_video(plan, {"a": srcs["a"].path}, None, out, options=LOSSLESS,
                       overlays=[Overlay(clip, 0.3, 0.4, x=0.5, y=0.5, w=0.25)])
    assert rep.warnings == [] and not rep.has_audio and "audio" not in vs.stream_info(out)
    rgb = vs.decode_frames(out, pix_fmt="rgb24").frames.astype(int)
    for F in range(N):
        box = changed(rgb[F], base[F])
        if not 9 <= F < 21:
            assert box is None, f"frame {F}"
            continue
        assert box[0] == 120 and box[1] in (159, 160) and box[2:] == (50, 129), (F, box)
        want = int((Fraction(F, 30) + Fraction(1, 120) - Fraction(3, 10)) * 10)
        assert colour_name(rgb[F, 90, 140]) == want, f"frame {F}"
        assert np.array_equal(rgb[F, 50:130, 164:200], base[F, 50:130, 164:200])


# --------------------------------------------------------------------------
# Overlays: video and sound
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sound_overlays(srcs, work, plain):
    plan, _y, _rgb = plain
    L = round(Fraction(N, 30) * SR)
    vs.write_wav(work / "hum.wav", vs.tone(L, SR, 300, 0.2), SR, bits=24)                 # the soundtrack
    clip = vs.coded_video_with_tone(work / "insert.mp4", clip=11, frames=60, fps=30, w=160, h=90,
                                    tone_hz=1000, amp=0.25)
    vs.write_wav(work / "beep.wav", vs.tone(round(0.3 * SR), SR, 2000, 0.3), SR, bits=24)
    ovs = [Overlay(clip, 0.4, 0.6, media_start_s=0.5, mode="full", duck_db=12),     # frames 12..29, its 15..32
           Overlay(work / "beep.wav", 1.1, 0.3)]                                      # sound only
    out = work / "sound.mp4"
    rep = render_video(plan, {"a": srcs["a"].path}, work / "hum.wav", out, options=LOSSLESS, overlays=ovs)
    return out, rep, L


def test_video_overlay_full_frame_from_its_media_start(plain, sound_overlays):
    out, rep, _L = sound_overlays
    codes = vs.read_codes(vs.decode_frames(out))
    assert codes == [(1, F) for F in range(12)] + [(11, F + 3) for F in range(12, 30)] + [(1, F) for F in range(30, N)]
    assert rep.warnings == []


def test_overlay_sound_level_timing_and_ducking(sound_overlays):
    out, _rep, L = sound_overlays
    info = vs.stream_info(out)["audio"]
    assert int(info["duration_ts"]) == L and Fraction(info["start_time"]) == 0
    y = vs.decode_audio(out, SR)

    def db(x: float) -> float:
        return 20 * np.log10(x)

    hum = vs.tone_level(y, SR, 300, 0.05, 0.3)
    assert abs(db(hum / 0.2)) < 0.2
    assert abs(db(vs.tone_level(y, SR, 300, 0.5, 0.9) / hum) + 12) < 0.3      # ducked by 12 dB
    assert abs(db(vs.tone_level(y, SR, 300, 1.15, 1.45) / hum)) < 0.2         # and back
    assert abs(db(vs.tone_level(y, SR, 1000, 0.45, 0.95) / 0.25)) < 0.3      # the insert's own sound
    assert abs(db(vs.tone_level(y, SR, 2000, 1.15, 1.35) / 0.3)) < 0.3       # the sound-only overlay
    assert vs.tone_level(y, SR, 1000, 0.05, 0.35) < 0.003 and vs.tone_level(y, SR, 1000, 1.05, 1.45) < 0.003
    # onsets and ends: half amplitude 1 ms inside each edge (2 ms fades), measured within 0.3 ms
    for f, t0, t1 in ((1000, 0.4, 1.0), (2000, 1.1, 1.4)):
        env = vs.tone_envelope(y, SR, f)
        full = float(np.median(env[int((t0 + 0.05) * SR): int((t1 - 0.05) * SR)]))
        above = np.nonzero(env[int((t0 - 0.05) * SR): int((t1 + 0.05) * SR)] > full / 2)[0] / SR + t0 - 0.05
        assert abs(above[0] - (t0 + 0.001)) < 0.0003, (f, above[0])
        assert abs(above[-1] - (t1 - 0.001)) < 0.0003, (f, above[-1])
    # the ducking ramps: 80 ms before the start and after the end
    env = vs.tone_envelope(y, SR, 300, 0.01)
    assert abs(env[int(0.30 * SR)] / 0.2 - 1) < 0.02 and abs(env[int(0.36 * SR)] / 0.2 - 0.626) < 0.03
    assert abs(env[int(1.04 * SR)] / 0.2 - 0.626) < 0.03 and abs(env[int(1.10 * SR)] / 0.2 - 1) < 0.02


# --------------------------------------------------------------------------
# Cancel and failures
# --------------------------------------------------------------------------
def leftovers(folder: Path, stem: str) -> list[str]:
    return [p.name for p in folder.iterdir() if stem in p.name]


def test_cancel_stops_quickly_and_leaves_nothing(srcs, work):
    pieces = []
    for i in range(40):  # many decoder runs: three clips in turn
        c = "aeb"[i % 3]
        pieces.append((c, 5 + 6 * i, 4))
    plan = vs.make_plan(pieces, {k: srcs[k].fd for k in "aeb"})
    out = work / "cancelled.mp4"
    flag = threading.Event()
    when: list[float] = []

    def progress(f: float, _msg: str) -> None:
        if f >= 0.3 and not flag.is_set():
            when.append(time.monotonic())
            flag.set()

    with pytest.raises(VideoRenderCancelled):
        render_video(plan, {k: srcs[k].path for k in "aeb"}, None, out,
                     options=VideoOptions(quality="good"), progress=progress, is_cancelled=flag.is_set)
    latency = time.monotonic() - when[0]
    assert latency < 1.0, latency
    assert leftovers(work, "cancelled") == []
    assert vs.ffmpeg_children() == []


def test_unreadable_source_is_a_clear_error(srcs, work):
    junk = work / "junk.mp4"
    junk.write_bytes(os.urandom(50_000))
    plan = vs.make_plan([("a", 0, 5), ("x", 0, 5)], {"a": (1, 30), "x": (1, 30)})
    out = work / "failed.mp4"
    with pytest.raises(VideoRenderError, match="junk.mp4"):
        render_video(plan, {"a": srcs["a"].path, "x": junk}, None, out, options=LOSSLESS)
    assert leftovers(work, "failed") == []
    assert vs.ffmpeg_children() == []


def test_encoder_failure_reports_ffmpeg_and_cleans_up(srcs, work):
    plan = vs.make_plan([("a", 0, 30)], {"a": (1, 30)})
    track = vs.click_track(work / "short.wav", SR, SR, [0.5])
    out = work / "badenc.mp4"
    with pytest.raises(VideoRenderError) as exc:
        render_video(plan, {"a": srcs["a"].path}, track, out, options=VideoOptions(audio_bitrate="lots"))
    assert "ffmpeg said" in str(exc.value) and exc.value.detail
    assert leftovers(work, "badenc") == []
    assert vs.ffmpeg_children() == []


# --------------------------------------------------------------------------
# Colour
# --------------------------------------------------------------------------
DECODE_BT709 = "scale=in_color_matrix=bt709:in_range=tv:out_range=pc"


@pytest.fixture(scope="module")
def hlg(work):
    return vs.hlg_source(work / "hlg.mp4")


def tags(path: Path) -> tuple[str, str, str, str, str]:
    v = vs.stream_info(path)["video"]
    return v["codec_name"], v["pix_fmt"], v["color_transfer"], v["color_primaries"], v["color_space"]


def test_hdr_is_tone_mapped_to_sdr(hlg, work):
    """An HLG clip made from SDR patches (BT.2408 placement) comes back as
    those patches: greys within 2/255, skin and red within 5/255 (8-bit RGB;
    measured 0, 0, 3 and 1)."""
    plan = vs.make_plan([("h", 0, 10)], {"h": (1, 30)})
    out = work / "hdr_sdr.mp4"
    rep = render_video(plan, {"h": hlg}, None, out, options=LOSSLESS)
    assert tags(out) == ("h264", "yuv420p", "bt709", "bt709", "bt709")
    assert any("tone-mapped" in w for w in rep.warnings)
    rgb = vs.decode_frames(out, pix_fmt="rgb24", vf=DECODE_BT709).frames[5].astype(float)
    got = vs.patch_values(rgb)
    for want, g, tol in zip(vs.PATCHES, got, (2, 2, 5, 5)):
        assert np.abs(g - want).max() <= tol, (want, g)


def test_hdr_kept_as_10_bit_hevc(hlg, work):
    plan = vs.make_plan([("h", 0, 10)], {"h": (1, 30)})
    out = work / "hdr_keep.mp4"
    rep = render_video(plan, {"h": hlg}, None, out, options=VideoOptions(colour="keep", quality="draft"))
    assert tags(out) == ("hevc", "yuv420p10le", "arib-std-b67", "bt2020", "bt2020nc")
    assert rep.encoder in ("libx265", "hevc_videotoolbox")
    assert int(vs.stream_info(out)["video"]["nb_read_packets"]) == 10


def test_keep_with_mixed_colour_falls_back_to_sdr(hlg, srcs, work):
    plan = vs.make_plan([("h", 0, 5), ("a", 0, 5)], {"h": (1, 30), "a": (1, 30)})
    out = work / "hdr_mixed.mp4"
    rep = render_video(plan, {"h": hlg, "a": srcs["a"].path}, None, out,
                       options=VideoOptions(colour="keep", quality="draft"))
    assert tags(out) == ("h264", "yuv420p", "bt709", "bt709", "bt709")
    assert any("differ" in w for w in rep.warnings)
    assert vs.read_codes(vs.decode_frames(out))[5:] == [(1, k) for k in range(5)]


def test_without_tone_mapping_filters_a_tagged_conversion_with_warning(hlg, work, monkeypatch):
    monkeypatch.setattr(video_render, "_has_tonemap", lambda: False)
    plan = vs.make_plan([("h", 0, 5)], {"h": (1, 30)})
    out = work / "hdr_fallback.mp4"
    rep = render_video(plan, {"h": hlg}, None, out, options=LOSSLESS)
    assert tags(out) == ("h264", "yuv420p", "bt709", "bt709", "bt709")
    assert any("cannot tone-map" in w for w in rep.warnings)
    grey = vs.patch_values(vs.decode_frames(out, pix_fmt="rgb24", vf=DECODE_BT709).frames[2].astype(float))[0]
    assert 90 < grey.mean() < 150  # a picture, not black or white (its exact look is not specified)
