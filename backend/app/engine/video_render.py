"""The finished video: an edit plan (``engine.plan``) rendered with ffmpeg,
frame-exactly, with its soundtrack, burned-in subtitles and overlays.

The picture
-----------
Finished frame ``F`` is shown at ``F * seq_fd`` seconds (``seq_fd`` = the
plan's timeline frame, exact fraction). Segment ``i`` covers finished frames
``N_i .. N_i + n_i - 1`` (``N_i`` = the sum of ``n`` of the earlier
segments); its ``j``-th frame shows the source picture on screen at source
second ``t = v_in * fd + j * seq_fd`` (``fd`` = the clip's frame, exact).
Source second 0 is the clip's first video frame (``audio_io.media_start``),
so ``t`` is measured from the first frame's presentation time.

* A clip at the timeline's own rate with a constant frame rate shows source
  frames ``v_in, v_in + 1, ...``: frame ``k`` is the ``k``-th frame in
  presentation order of the video stream, counted from 0.
* Any other clip (another rate, or a variable frame rate) shows the last
  frame whose presentation time, measured from the first frame's, is at or
  before ``t + fd / 4`` (the quarter frame lets timestamps that are rounded a
  hair late still count).
* A segment that asks for picture past the last frame of its file holds that
  last frame for the frames it is short (the finished video keeps its length,
  so everything after it stays in sync) and says so in the warnings. A
  segment that starts after the last frame is an error.

Every computation of times and frame numbers is exact (``Fraction`` and
integer timestamps); floats are only written into ffmpeg arguments, with
microsecond precision, and then always with at least a quarter of a frame
of room on either side of the decision they feed (frame windows and cue
edges sit half-way between frames), so rounding cannot move a frame.

How frames are found
--------------------
Each source's frame list (presentation timestamps of the packets ffmpeg does
not discard, which is what its decoder outputs) and keyframes are read once
with ffprobe (packet headers only, nothing is decoded) and kept in a small
cache. The finished frames are grouped into *runs*: consecutive pieces of one
clip that go forward through it with gaps small enough that decoding through
the gap costs less than starting a new decoder. One decoder per run:

    ffmpeg -copyts -noaccurate_seek -ss <keyframe> -i src
           -vf select=<time windows of the frames needed>,showinfo,<fit>,<colour>
           -frames:v <frames in the windows> -f rawvideo pipe:1

It starts at the keyframe the first needed frame depends on (decoding from
there is what makes long-GOP sources with B-frames and open GOPs exact),
passes only the frames inside the windows on, logs each one's timestamp
(``showinfo``) and stops after the last window (ffmpeg would otherwise hold
its last frames back until it had decoded the rest of the file). Nothing
relies on where ffmpeg's seek lands (it lands after the target for some
containers, e.g. MPEG-TS, or for open-GOP HEVC): every frame read from the
pipe is identified by its logged timestamp before it is used. A needed frame that does not arrive restarts the decoder from further
back (3 s earlier, then from the start of the file); a frame that cannot be
decoded at all is an error. Frames shown on several finished frames (a 25 fps
clip on a 30 fps timeline) are written several times; unneeded frames inside a
window are dropped. The finished frames go through a pipe, in playing order,
into a single encoder process, whose input is raw video at the constant rate
``1 / seq_fd``: its frame ``F`` has the timestamp ``F * seq_fd`` exactly.

Sound and sync
--------------
The soundtrack (``render.render_to_wav``) starts with frame 0 and is muxed
as it is (AAC). Its length is made exactly ``L = round(f1 * seq_fd * sr) -
round(f0 * seq_fd * sr)`` samples (the same window rule as ``render.render``)
by padding or trimming, with a warning when it was off by more than 1 ms. The
MP4/MOV movie timescale is set to a common multiple of the video timescale
and the sample rate, so the edit lists that hide the AAC encoder's priming
and the B-frame delay are exact (with the default 1 ms timescale the sound's
length would be rounded to the millisecond): in the finished file the video
starts at 0 and lasts ``frames * seq_fd`` exactly, the sound starts at 0 and
lasts ``L / sr`` exactly (within half a sample of the picture). Overlay sound
is mixed into the soundtrack beforehand, sample-exactly, in numpy.

Processes
---------
One encoder and one decoder run at a time (``workers=2``, the default and the
minimum); with more workers, the decoders of the next runs are started early
so that their start-up and seek overlap with the current run (only for
sources up to about 2 megapixels, to keep memory bounded). Python holds one
frame at a time. Cancelling kills every ffmpeg started here within about
0.1 s; a failure does the same. The result is written under a temporary name
next to ``out`` and renamed at the end; temporary files go to a hidden work
folder next to it and are removed in every case.
"""
from __future__ import annotations

import bisect
import collections
import functools
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from ..ffmpeg_utils import _low_priority, available_encoders
from .audio_io import AudioIOError, WavReader, WavWriter, decode_from_first_frame, media_start
from .plan import EditPlan

__all__ = [
    "BurnCue",
    "Overlay",
    "RenderReport",
    "SubtitleStyle",
    "VideoOptions",
    "VideoRenderCancelled",
    "VideoRenderError",
    "render_video",
]

FITS = ("contain", "cover")
CODECS = ("h264", "hevc")
QUALITIES = ("draft", "good", "high", "lossless")
COLOURS = ("sdr", "keep")
OVERLAY_MODES = ("over", "full")

TIME_TOL = Fraction(1, 1_000_000)  # seconds: cue/overlay times this close to a frame time count as on it
DUCK_RAMP_S = Fraction(8, 100)     # length of the ducking ramps, seconds
OVERLAY_EDGE_S = Fraction(2, 1000)  # fade at both ends of an overlay's sound (no clicks), seconds
HDR_WHITE_NITS = 203               # HDR reference white (BT.2408): becomes SDR white when tone-mapping
HDR_PEAK_NITS = 1000               # assumed peak of HDR sources (typical HLG / PQ grading)
# Tone mapping (mobius curve, in linear light relative to the reference white): below this
# fraction of reference white the picture is left as it is, above it the HDR highlights up to
# the peak are rolled off smoothly into what is left of the SDR range. 0.7 keeps greys, skin
# and saturated colours within about 3/255 of what the same scene shot in SDR gives, and puts SDR
# white at about 93 %; lower values darken the SDR range, higher ones clip highlights harder.
TONEMAP_KNEE = Fraction(7, 10)
HDR_TRANSFERS = ("arib-std-b67", "smpte2084")
# Starting a decoder costs about this long (process start, opening the file):
# within a run, a gap in the source is decoded through when that is cheaper.
DECODER_START_S = 0.1
DECODE_PIXELS_PER_S = 1.0e9        # rough software decoding speed (pixels per second) for that estimate
PREFETCH_MAX_PIXELS = 2_200_000    # sources larger than this are not decoded ahead (memory)
SEEK_BACK_S = 3.0                  # second attempt: seek this much earlier than the keyframe


# --------------------------------------------------------------------------
# Public types
# --------------------------------------------------------------------------
class VideoRenderError(RuntimeError):
    """The video could not be rendered: ffmpeg failed (``detail`` holds the end
    of its own message), a source is unusable, or the plan asks for something
    the sources cannot give."""

    def __init__(self, message: str, detail: str = ""):
        super().__init__(message + (f"\nffmpeg said:\n{detail}" if detail else ""))
        self.message = message
        self.detail = detail


class VideoRenderCancelled(VideoRenderError):
    """The render was stopped through ``is_cancelled``; nothing was left behind."""


@dataclass(frozen=True)
class VideoOptions:
    width: int | None = None      # finished frame size, pixels; None: the first clip's displayed size, made even
    height: int | None = None
    fit: str = "contain"          # a clip of another shape: "contain" (bars) | "cover" (fill, crop the overflow)
    cover_x: float = 0.5          # with "cover": which part is kept, 0 = left/top edge, 1 = right/bottom edge
    cover_y: float = 0.5
    codec: str = "h264"           # "h264" | "hevc"
    quality: str = "high"         # "draft" | "good" | "high" | "lossless" (lossless: software only)
    hardware: bool | None = None  # None: VideoToolbox when this ffmpeg has it (macOS), else software
    colour: str = "sdr"           # "sdr": 8-bit BT.709 | "keep": HDR kept as 10-bit HEVC when all clips share it
    audio_bitrate: str = "256k"   # AAC; the soundtrack is not otherwise changed


@dataclass(frozen=True)
class BurnCue:
    """A subtitle drawn into the picture: visible from the first finished frame
    at or after ``start_s`` up to, not including, the first frame at or after
    ``end_s`` (finished-video seconds)."""

    start_s: float
    end_s: float
    lines: tuple[str, ...]


@dataclass(frozen=True)
class SubtitleStyle:
    """How burned-in subtitles look. Sizes are fractions of the frame height
    (side margins: of the frame width), so the look does not depend on the
    resolution. Colours are "#RRGGBB"; alphas are opacities (1 = opaque).
    Defaults: clean bottom lines, white, a thin dark outline, a soft shadow,
    no box."""

    font: str = "Helvetica Neue"
    size: float = 0.055            # font size (line height), fraction of the frame height
    bold: bool = True
    colour: str = "#FFFFFF"
    bottom_margin: float = 0.08    # from the bottom edge to the bottom of the text, fraction of the frame height
    side_margin: float = 0.06      # left and right, fraction of the frame width
    outline: float = 0.0022        # outline width, fraction of the frame height (0: none)
    outline_colour: str = "#000000"
    shadow: float = 0.002          # shadow offset, fraction of the frame height (0: none)
    shadow_colour: str = "#000000"
    shadow_alpha: float = 0.45
    box: bool = False              # an opaque box behind the text instead of outline and shadow
    box_colour: str = "#000000"
    box_alpha: float = 0.6
    box_padding: float = 0.012     # fraction of the frame height


@dataclass(frozen=True)
class Overlay:
    """A picture, GIF or video shown over the main picture, and/or its sound.
    Visible from the first finished frame at or after ``start_s`` up to, not
    including, the first one at or after ``start_s + duration_s``; its sound
    plays over exactly that time, at the sample. The overlay's media time
    ``media_start_s`` (seconds from its first video frame; from its first
    sample for sound files) plays at ``start_s``."""

    path: Path
    start_s: float                 # finished-video seconds
    duration_s: float
    media_start_s: float = 0.0     # where in the overlay's own media to start (videos, GIFs, sounds)
    mode: str = "over"             # "over": a box at (x, y) of width w | "full": the whole frame (contain, on black)
    x: float = 0.5                 # centre of the box, fractions of the frame
    y: float = 0.5
    w: float = 0.4                 # width of the box, fraction of the frame width (height follows the shape)
    volume: float = 1.0            # the overlay's own sound, linear gain (0: silent)
    duck_db: float = 0.0           # lower the soundtrack by this many dB while the overlay plays
    loop: bool = False             # a short GIF/video/sound repeats until duration_s is over


@dataclass
class RenderReport:
    path: Path
    frames: int                    # frames written
    duration_s: float              # frames * seq_fd
    width: int
    height: int
    fps: str                       # frame rate as "num/den"
    encoder: str                   # ffmpeg encoder used
    elapsed_s: float               # wall-clock time of the render
    has_audio: bool
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Small exact helpers
# --------------------------------------------------------------------------
def _frac(x: float | int | str | Fraction) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(x)


def _round_half_even(x: Fraction) -> int:
    return round(x)  # Fraction.__round__: exact, halves to even


def _first_frame_at(t_s: float | Fraction, fd: Fraction) -> int:
    """First frame whose time (``F * fd``) is at or after ``t_s`` seconds; a
    time within TIME_TOL after a frame time counts as on it (``0.1`` is a
    hair above 3/30 in binary)."""
    return math.ceil((_frac(t_s) - TIME_TOL) / fd)


def _even(v: int | float | Fraction) -> int:
    return max(2, int(round(v)) // 2 * 2)


def _seconds_arg(x: Fraction) -> str:
    """Seconds for an ffmpeg argument (microseconds; callers keep half a
    frame of room, so this rounding cannot move a frame)."""
    return f"{float(x):.6f}"


def _seconds_floor_arg(x: Fraction) -> str:
    """Seconds for an ffmpeg argument, rounded down to the microsecond (for a
    value that ffmpeg rounds up to a frame: the result is never past it)."""
    q = math.floor(x * 1_000_000)
    sign, q = ("-", -q) if q < 0 else ("", q)
    return f"{sign}{q // 1_000_000}.{q % 1_000_000:06d}"


def _filter_value(s: str) -> str:
    """Escape a filter option value for a filter graph: first for the option
    parser (\\ ' :), then for the graph parser (\\ ' [ ] , ;)."""
    s = re.sub(r"([\\':])", r"\\\1", s)
    return re.sub(r"([\\'\[\],;])", r"\\\1", s)


def _rate(fd: Fraction) -> Fraction:
    return 1 / fd


def _rate_arg(fd: Fraction) -> str:
    r = _rate(fd)
    return f"{r.numerator}/{r.denominator}"


# --------------------------------------------------------------------------
# ffmpeg capabilities
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _filters() -> frozenset[str]:
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return frozenset()
    names = set()
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and "->" in parts[2]:
            names.add(parts[1])
    return frozenset(names)


def _has_tonemap() -> bool:
    return {"zscale", "tonemap"} <= _filters()


@functools.lru_cache(maxsize=4)
def _videotoolbox_works(encoder: str) -> bool:
    """macOS: can this ffmpeg really encode with ``encoder`` (a VideoToolbox
    encoder)? Tried once on a tiny picture. (Not exercised on Linux.)"""
    if sys.platform != "darwin" or encoder not in available_encoders():
        return False
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=256x256:r=30:d=0.2",
           "-c:v", encoder, "-b:v", "1M", "-f", "null", "-"]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _ffprobe_json(args: list[str], what: Path) -> dict:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", *args, "-of", "json"], capture_output=True, text=True)
    except OSError as exc:
        raise VideoRenderError(f"cannot run ffprobe: {exc}") from exc
    if out.returncode != 0:
        raise VideoRenderError(f"cannot read {what.name}", out.stderr.strip()[-2000:])
    try:
        return json.loads(out.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise VideoRenderError(f"cannot read {what.name}: ffprobe gave no usable answer") from exc


def _fraction_field(v) -> Fraction | None:
    """An ffprobe number ("0.040000", "1/25", "N/A") as an exact fraction."""
    if v is None:
        return None
    s = str(v).strip()
    if not s or s == "N/A":
        return None
    try:
        if "/" in s:
            a, b = s.split("/", 1)
            return Fraction(int(a), int(b)) if int(b) else None
        if ":" in s:
            a, b = s.split(":", 1)
            return Fraction(int(a), int(b)) if int(b) else None
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def _rotation(stream: dict) -> int:
    """Display rotation of a video stream in degrees (0, 90, 180, 270), as the
    display matrix (or the old ``rotate`` tag) gives it."""
    rot = None
    for sd in stream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                rot = float(sd["rotation"])
            except (TypeError, ValueError):
                pass
    if rot is None:
        try:
            rot = float((stream.get("tags") or {}).get("rotate", 0))
        except (TypeError, ValueError):
            rot = 0.0
    return int(round(rot)) % 360


def _display_size(w: int, h: int, sar: Fraction, rotation: int) -> tuple[int, int]:
    """Displayed size of a picture: pixel aspect applied, turned by the rotation."""
    dw = int(round(w * sar)) if sar and sar != 1 else w
    return (h, dw) if rotation % 180 == 90 else (dw, h)


def _bit_depth(stream: dict) -> int:
    pf = str(stream.get("pix_fmt") or "")
    m = re.search(r"p(\d\d)", pf)
    if m:
        return int(m.group(1))
    try:
        return int(stream.get("bits_per_raw_sample") or 8)
    except (TypeError, ValueError):
        return 8


# --------------------------------------------------------------------------
# Sources: frame list, keyframes, geometry, colour
# --------------------------------------------------------------------------
@dataclass
class _Media:
    """What the renderer knows about one source video file."""

    path: Path
    stream: int                  # index of the video stream used
    codec: str
    width: int                   # coded size, pixels
    height: int
    disp_w: int                  # displayed size (pixel aspect and rotation applied), pixels
    disp_h: int
    rotation: int                # degrees
    tb: Fraction                 # seconds per timestamp tick
    fmt_start: Fraction          # container start, seconds (what ffmpeg's -ss counts from)
    pts: list[int]               # every frame's presentation timestamp, in presentation order (ticks)
    rel: list[int]               # pts - pts[0]: frame times from the first frame (ticks)
    index: dict[int, int]        # pts -> frame number
    key_pts: list[int | None]    # per frame: timestamp of the keyframe to start decoding from (None: the start)
    step: int | None             # constant frame step in ticks (None: variable frame rate)
    last_dur: int                # duration of the last frame, ticks
    pix_fmt: str
    bit_depth: int
    color_space: str
    color_transfer: str
    color_primaries: str
    color_range: str
    pixels: int                  # coded pixels per frame
    no_pts: bool = False         # frame times came from decoding (the packets had none)

    @property
    def n(self) -> int:
        return len(self.pts)

    @property
    def hdr(self) -> bool:
        return self.color_transfer in HDR_TRANSFERS

    @property
    def end_s(self) -> Fraction:
        """End of the picture (after the last frame's duration), seconds from the first frame."""
        return (self.rel[-1] + self.last_dur) * self.tb

    def frame_at(self, t: Fraction) -> int:
        """The last frame whose time from the first frame is at or before ``t`` seconds (0 if none)."""
        bound = math.floor(t / self.tb)
        return max(bisect.bisect_right(self.rel, bound) - 1, 0)

    def colour_key(self) -> tuple[str, str, str, str]:
        return (self.color_transfer, self.color_primaries, self.color_space, self.color_range)


_MEDIA_CACHE: "collections.OrderedDict[tuple, _Media]" = collections.OrderedDict()
_MEDIA_CACHE_MAX = 16
_MEDIA_LOCK = threading.Lock()


def _probe_media(path: Path) -> _Media:
    """Probe a source (cached by path, size and modification time)."""
    path = Path(path)
    try:
        st = path.stat()
    except OSError as exc:
        raise VideoRenderError(f"source not found: {path}") from exc
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    with _MEDIA_LOCK:
        if key in _MEDIA_CACHE:
            _MEDIA_CACHE.move_to_end(key)
            return _MEDIA_CACHE[key]
    m = _probe_media_uncached(path)
    with _MEDIA_LOCK:
        _MEDIA_CACHE[key] = m
        while len(_MEDIA_CACHE) > _MEDIA_CACHE_MAX:
            _MEDIA_CACHE.popitem(last=False)
    return m


def _probe_media_uncached(path: Path) -> _Media:
    info = _ffprobe_json(["-show_streams", "-show_format", str(path)], path)
    video = [s for s in info.get("streams", []) if s.get("codec_type") == "video"
             and not int((s.get("disposition") or {}).get("attached_pic", 0))]
    if not video:
        raise VideoRenderError(f"{path.name} has no video stream")
    s = video[0]
    idx = int(s["index"])
    tb = _fraction_field(s.get("time_base"))
    if not tb:
        raise VideoRenderError(f"{path.name}: the video stream has no time base")
    fmt_start = _fraction_field((info.get("format") or {}).get("start_time")) or Fraction(0)
    w, h = int(s.get("width") or 0), int(s.get("height") or 0)
    if w <= 0 or h <= 0:
        raise VideoRenderError(f"{path.name}: the video stream has no picture size")
    sar = _fraction_field(s.get("sample_aspect_ratio")) or Fraction(1)
    rot = _rotation(s)
    dw, dh = _display_size(w, h, sar, rot)

    # packet headers (nothing decoded): presentation/decoding timestamps and flags, in decoding order
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", str(idx), "-show_entries",
                              "packet=pts,dts,flags", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    except OSError as exc:
        raise VideoRenderError(f"cannot run ffprobe: {exc}") from exc
    if out.returncode != 0:
        raise VideoRenderError(f"cannot read the frames of {path.name}", out.stderr.strip()[-2000:])
    packets: list[tuple[int | None, int | None, str]] = []
    for line in out.stdout.splitlines():
        parts = line.split(",")
        if len(parts) < 3:
            continue
        pts = int(parts[0]) if parts[0].lstrip("-").isdigit() else None
        dts = int(parts[1]) if parts[1].lstrip("-").isdigit() else None
        packets.append((pts, dts, parts[2]))
    has_b = int(s.get("has_b_frames") or 0) > 0
    no_pts = any(p is None and "D" not in f for p, _d, f in packets)
    if no_pts and not has_b:  # no reordering: presentation time = decoding time
        packets = [(d if p is None else p, d, f) for p, d, f in packets]
        no_pts = any(p is None and "D" not in f for p, _d, f in packets)

    key_of: dict[int, int | None] = {}
    if no_pts:
        # rare (raw streams, some AVI): take the times from the decoded frames; such a
        # source is always decoded from its start
        fr = _ffprobe_json(["-select_streams", str(idx), "-show_entries", "frame=best_effort_timestamp",
                            str(path)], path).get("frames", [])
        shown = sorted({int(f["best_effort_timestamp"]) for f in fr
                        if str(f.get("best_effort_timestamp", "N/A")).lstrip("-").isdigit()})
        key_of = {p: None for p in shown}
    else:
        cur: tuple[int, int] | None = None   # (pts, dts) of the last keyframe in decoding order
        prev: tuple[int, int] | None = None
        for pts, dts, flags in packets:
            if "K" in flags and pts is not None:
                prev, cur = cur, (pts, dts if dts is not None else pts)
            if "D" in flags or pts is None:
                continue
            if cur is None:
                key = None
            elif pts < cur[0]:  # shown before its keyframe (open GOP): may need the GOP before
                key = prev[0] if prev else None
            else:
                key = cur[0]
            key_of[pts] = key
        shown = sorted(key_of)
    if not shown:
        raise VideoRenderError(f"{path.name}: no video frames found")
    rel = [p - shown[0] for p in shown]
    deltas = [b - a for a, b in zip(rel, rel[1:])]
    step: int | None
    if deltas:
        med = sorted(deltas)[len(deltas) // 2]
        step = med if all(abs(d - med) <= 1 for d in deltas) else None
        last_dur = med
    else:
        rate = _fraction_field(s.get("avg_frame_rate")) or _fraction_field(s.get("r_frame_rate")) or Fraction(30)
        last_dur = max(1, round(1 / (rate * tb)))
        step = last_dur
    return _Media(
        path=path, stream=idx, codec=str(s.get("codec_name") or ""), width=w, height=h, disp_w=dw, disp_h=dh,
        rotation=rot, tb=tb, fmt_start=fmt_start, pts=shown, rel=rel,
        index={p: k for k, p in enumerate(shown)}, key_pts=[key_of[p] for p in shown], step=step,
        last_dur=last_dur, pix_fmt=str(s.get("pix_fmt") or ""), bit_depth=_bit_depth(s),
        color_space=str(s.get("color_space") or "unknown"), color_transfer=str(s.get("color_transfer") or "unknown"),
        color_primaries=str(s.get("color_primaries") or "unknown"),
        color_range=str(s.get("color_range") or ("pc" if str(s.get("pix_fmt", "")).startswith("yuvj") else "tv")),
        pixels=w * h, no_pts=no_pts)


# --------------------------------------------------------------------------
# Which source frame every finished frame shows
# --------------------------------------------------------------------------
@dataclass
class _Run:
    """Consecutive finished frames decoded by one decoder: one clip, forward."""

    clip: str
    demand: list[list[int]]       # [source frame, how many finished frames show it], frames increasing


def _picture(plan: EditPlan, medias: Mapping[str, _Media], f0: int, f1: int) -> tuple[list[tuple[str, int]], list[str]]:
    """(clip, source frame) for finished frames f0 .. f1-1, and warnings."""
    seq = Fraction(*plan.seq_fd)
    out: list[tuple[str, int]] = []
    warnings: list[str] = []
    N = 0
    for i, s in enumerate(plan.segments):
        a, b = N, N + int(s.n)
        N = b
        lo, hi = max(a, f0), min(b, f1)
        if lo >= hi:
            continue
        m = medias[s.clip_id]
        fd = Fraction(*plan.fds[s.clip_id])
        start = int(s.v_in) * fd
        index_mode = fd == seq and m.step is not None and not m.no_pts
        if (index_mode and s.v_in >= m.n) or (not index_mode and start + fd / 4 >= m.end_s):
            raise VideoRenderError(
                f"segment {i} (clip {s.clip_id!r}) starts at source frame {s.v_in}, after the last frame of "
                f"{m.path.name} ({m.n} frames)")
        tol = fd / 4
        past = 0
        for F in range(lo, hi):
            j = F - a
            if index_mode:
                k = int(s.v_in) + j
                if k >= m.n:
                    k = m.n - 1
                    past += 1
            else:
                t = start + j * seq + tol
                k = m.frame_at(t)
                if t >= m.end_s:
                    past += 1
            out.append((s.clip_id, k))
        if past:
            warnings.append(
                f"segment {i} (clip {s.clip_id!r}) runs {past} frame(s) past the last frame of {m.path.name}; "
                f"that last frame is held for them so that everything after stays in sync")
    return out, warnings


def _runs(picks: list[tuple[str, int]], medias: Mapping[str, _Media]) -> list[_Run]:
    """Group the finished frames into decoder runs. A run continues through a
    forward gap in its clip while decoding the gap costs less than starting a
    new decoder at the keyframe before the next frame."""
    runs: list[_Run] = []
    for clip, k in picks:
        r = runs[-1] if runs else None
        if r is not None and r.clip == clip:
            last = r.demand[-1][0]
            if k == last:
                r.demand[-1][1] += 1
                continue
            if k > last:
                m = medias[clip]
                gap_s = (m.rel[k] - m.rel[last]) * m.tb
                key = m.key_pts[k]
                preroll_s = (m.pts[k] - key) * m.tb if key is not None else m.rel[k] * m.tb
                start_s = Fraction(DECODER_START_S) * Fraction(DECODE_PIXELS_PER_S) / m.pixels \
                    * (m.step * m.tb if m.step else Fraction(1, 30))
                if gap_s <= preroll_s + start_s:
                    r.demand.append([k, 1])
                    continue
        runs.append(_Run(clip, [[k, 1]]))
    return runs


def _windows(m: _Media, frames: list[int]) -> list[tuple[Fraction, Fraction, int]]:
    """Time windows (container seconds, as ffmpeg's ``t`` gives them with
    -copyts) that contain exactly the given frames' neighbourhoods, and how
    many source frames each holds: each window runs from half-way before its
    first frame to half-way after its last, so no rounding can drop or add a
    frame at its edges. Frames closer than 4 frames apart share a window
    (unneeded ones inside are dropped after identification)."""
    out: list[tuple[int, int]] = []
    for k in frames:
        if out and k - out[-1][1] <= 4:
            out[-1] = (out[-1][0], k)
        else:
            out.append((k, k))
    res = []
    for a, b in out:
        lo = Fraction(m.pts[a - 1] + m.pts[a], 2) if a > 0 else m.pts[a] - Fraction(m.last_dur, 2)
        hi = Fraction(m.pts[b] + m.pts[b + 1], 2) if b + 1 < m.n else m.pts[b] + Fraction(m.last_dur, 2)
        res.append((lo * m.tb, hi * m.tb, b - a + 1))
    return res


# --------------------------------------------------------------------------
# Geometry and colour of each clip
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class _Geometry:
    scale_w: int
    scale_h: int
    pad: tuple[int, int] | None   # (x, y) of the picture inside the frame ("contain")
    crop: tuple[int, int] | None  # (x, y) of the frame inside the picture ("cover")


def _fit(dw: int, dh: int, W: int, H: int, fit: str, cx: float, cy: float) -> _Geometry:
    """Where a dw x dh picture goes in a W x H frame. All sizes even (4:2:0)."""
    if (dw, dh) == (W, H):
        return _Geometry(W, H, None, None)
    if fit == "cover":
        s = max(Fraction(W, dw), Fraction(H, dh))
        sw, sh = max(W, _even(math.ceil(dw * s))), max(H, _even(math.ceil(dh * s)))
        x = int(round((sw - W) * min(max(cx, 0.0), 1.0))) // 2 * 2
        y = int(round((sh - H) * min(max(cy, 0.0), 1.0))) // 2 * 2
        return _Geometry(sw, sh, None, (min(x, sw - W), min(y, sh - H)))
    s = min(Fraction(W, dw), Fraction(H, dh))
    sw, sh = min(W, _even(dw * s)), min(H, _even(dh * s))
    return _Geometry(sw, sh, ((W - sw) // 4 * 2, (H - sh) // 4 * 2), None)


_MATRIX = {  # ffprobe colour space -> scale's colour matrix names
    "bt709": "bt709", "bt470bg": "bt601", "smpte170m": "bt601", "fcc": "fcc", "smpte240m": "smpte240m",
    "bt2020nc": "bt2020", "bt2020c": "bt2020",
}
_ZSCALE_MATRIX = {"bt709": "709", "bt470bg": "470bg", "smpte170m": "170m", "bt2020nc": "2020_ncl",
                  "bt2020c": "2020_cl"}
_ZSCALE_PRIM = {"bt709": "709", "bt2020": "2020", "bt470bg": "470bg", "smpte170m": "170m", "smpte432": "smpte432",
                "smpte431": "smpte431"}


@dataclass(frozen=True)
class _ColourPlan:
    hdr_out: tuple[str, str, str, str] | None  # (transfer, primaries, space, range) kept, or None: SDR BT.709
    tonemap: bool                             # this ffmpeg can tone-map (zscale + tonemap)

    @property
    def pix_fmt(self) -> str:
        return "yuv420p10le" if self.hdr_out else "yuv420p"

    def frame_bytes(self, w: int, h: int) -> int:
        """Bytes of one raw 4:2:0 frame (two bytes per sample for 10-bit)."""
        return w * h * 3 // 2 * (2 if self.hdr_out else 1)


def _source_filters(m: _Media, W: int, H: int, opts: VideoOptions, cp: _ColourPlan) -> str:
    """Filters turning a decoded (auto-rotated) source frame into a finished
    frame: fit, colour, pixel format."""
    g = _fit(m.disp_w, m.disp_h, W, H, opts.fit, opts.cover_x, opts.cover_y)
    out: list[str] = []
    rng = "pc" if m.color_range == "pc" else "tv"
    if cp.hdr_out is not None:
        out.append(f"scale={g.scale_w}:{g.scale_h}")
    elif m.hdr:
        if cp.tonemap:
            prim = _ZSCALE_PRIM.get(m.color_primaries, "2020")
            mat = _ZSCALE_MATRIX.get(m.color_space, "2020_ncl")
            peak = Fraction(HDR_PEAK_NITS, HDR_WHITE_NITS)
            out.append(f"scale={g.scale_w}:{g.scale_h}")
            # p= as well as pin=: zscale otherwise takes the output primaries from the frame's own
            # tags, and finds no conversion when those are missing
            out.append(f"zscale=tin={m.color_transfer}:min={mat}:pin={prim}:rin={'full' if rng == 'pc' else 'limited'}"
                       f":p={prim}:t=linear:npl={HDR_WHITE_NITS}")
            out.append("format=gbrpf32le")
            out.append("zscale=p=709")
            out.append(f"tonemap=tonemap=mobius:param={float(TONEMAP_KNEE)}:desat=0:peak={float(peak):.6f}")
            out.append("zscale=t=709:m=709:r=limited")
            out.append("format=yuv420p")
        else:
            # no tone mapping in this ffmpeg: a plain colour-space conversion (looks flat)
            out.append(f"scale={g.scale_w}:{g.scale_h}")
            out.append(f"colorspace=all=bt709:iall=bt2020:itrc=bt2020-10:irange={rng}:range=tv:format=yuv420p")
    else:
        space = m.color_space if m.color_space in _MATRIX else ("bt709" if m.height >= 720 else "smpte170m")
        out.append(f"scale={g.scale_w}:{g.scale_h}:in_color_matrix={_MATRIX[space]}:out_color_matrix=bt709"
                   f":in_range={rng}:out_range=tv")
    if g.pad:
        out.append(f"pad={W}:{H}:{g.pad[0]}:{g.pad[1]}:color=black")
    if g.crop:
        out.append(f"crop={W}:{H}:{g.crop[0]}:{g.crop[1]}")
    out.append("setsar=1")
    out.append(f"format={cp.pix_fmt}")
    return ",".join(out)


# --------------------------------------------------------------------------
# Subtitles (.ass for libass)
# --------------------------------------------------------------------------
_WORD_JOINER = "\u2060"  # zero width: separates a literal backslash from what follows


def _ass_text(lines: Sequence[str]) -> str:
    """Cue lines as ASS dialogue text that libass shows exactly as written: a
    backslash is followed by an invisible word joiner (so ``\\N``, ``\\h``,
    ``\\{`` in the text stay letters), braces are escaped (``\\{`` ``\\}``),
    line breaks inside a line also break, lines are joined by ``\\N``."""
    out = []
    for line in lines:
        for part in str(line).replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            part = part.replace("\\", "\\" + _WORD_JOINER)
            part = part.replace("{", "\\{").replace("}", "\\}")
            out.append(part)
    return "\\N".join(out)


def _ass_colour(rgb: str, opacity: float = 1.0) -> str:
    s = rgb.lstrip("#")
    if len(s) != 6 or any(c not in "0123456789abcdefABCDEF" for c in s):
        raise ValueError(f"colour must be #RRGGBB, not {rgb!r}")
    r, g, b = s[0:2], s[2:4], s[4:6]
    a = 255 - int(round(min(max(opacity, 0.0), 1.0) * 255))
    return f"&H{a:02X}{b}{g}{r}".upper()


def _ass_time_cs(cs: int) -> str:
    cs = max(cs, 0)
    h, rest = divmod(cs, 360000)
    m, rest = divmod(rest, 6000)
    s, c = divmod(rest, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def _ass_document(cues: Sequence[BurnCue], style: SubtitleStyle, W: int, H: int, fd: Fraction,
                  f0: int, nframes: int) -> str:
    """The .ass file. Its clock is not the video's: before the ``ass`` filter
    frame ``F`` (counted from the start of the render) is re-timed to
    ``F / 10`` seconds, so frame ``F`` is ``10 F`` centiseconds, and a cue on
    frames ``[a, b)`` runs from ``10 a - 5`` to ``10 b - 5`` cs: half-way
    between frames, so libass's millisecond rounding cannot move an edge."""
    font = style.font.replace(",", " ")
    size = max(1, int(round(style.size * H)))
    outline = round(style.outline * H, 2)
    shadow = round(style.shadow * H, 2)
    if style.box:
        border_style, outline_col, back_col = 3, _ass_colour(style.box_colour, style.box_alpha), \
            _ass_colour(style.shadow_colour, style.shadow_alpha)
        outline = round(style.box_padding * H, 2)
        shadow = 0
    else:
        border_style, outline_col, back_col = 1, _ass_colour(style.outline_colour), \
            _ass_colour(style.shadow_colour, style.shadow_alpha)
    head = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {W}",
        f"PlayResY: {H}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: None",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{font},{size},{_ass_colour(style.colour)},{_ass_colour(style.colour)},{outline_col},"
        f"{back_col},{-1 if style.bold else 0},0,0,0,100,100,0,0,{border_style},{outline},{shadow},2,"
        f"{int(round(style.side_margin * W))},{int(round(style.side_margin * W))},"
        f"{int(round(style.bottom_margin * H))},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for c in cues:
        a = _first_frame_at(c.start_s, fd) - f0
        b = _first_frame_at(c.end_s, fd) - f0
        a, b = max(a, 0), min(b, nframes)
        if a >= b or not c.lines:
            continue
        head.append(f"Dialogue: 0,{_ass_time_cs(10 * a - 5)},{_ass_time_cs(10 * b - 5)},Default,,0,0,0,,"
                    f"{_ass_text(c.lines)}")
    return "\n".join(head) + "\n"


# --------------------------------------------------------------------------
# Overlays
# --------------------------------------------------------------------------
_IMAGE_CODECS = {"png", "mjpeg", "jpegls", "webp", "bmp", "tiff", "jpeg2000", "jpegxl", "ppm", "pgm", "qoi", "heif"}


@dataclass
class _OverlayMedia:
    kind: str                  # "still" | "animated" | "sound"
    has_audio: bool
    disp_w: int
    disp_h: int
    duration_s: Fraction | None
    v0: Fraction               # first video frame, container seconds
    fmt_start: Fraction
    is_gif: bool
    decoder: str | None        # decoder to use for the picture (VP8/VP9 with alpha: libvpx)


def _probe_overlay(path: Path) -> _OverlayMedia:
    if not Path(path).is_file():
        raise VideoRenderError(f"overlay not found: {path}")
    info = _ffprobe_json(["-show_streams", "-show_format", str(path)], Path(path))
    fmt = info.get("format") or {}
    streams = info.get("streams", [])
    video = [s for s in streams if s.get("codec_type") == "video"
             and not int((s.get("disposition") or {}).get("attached_pic", 0))]
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    fmt_start = _fraction_field(fmt.get("start_time")) or Fraction(0)
    dur = _fraction_field(fmt.get("duration"))
    if not video:
        if not has_audio:
            raise VideoRenderError(f"overlay {Path(path).name} has neither picture nor sound")
        return _OverlayMedia("sound", True, 0, 0, dur, fmt_start, fmt_start, False, None)
    s = video[0]
    w, h = int(s.get("width") or 0), int(s.get("height") or 0)
    if w <= 0 or h <= 0:
        raise VideoRenderError(f"overlay {Path(path).name} has no picture size")
    dw, dh = _display_size(w, h, _fraction_field(s.get("sample_aspect_ratio")) or Fraction(1), _rotation(s))
    codec = str(s.get("codec_name") or "")
    fname = str(fmt.get("format_name") or "")
    is_gif = codec == "gif"
    still = codec in _IMAGE_CODECS and ("image2" in fname or fname.endswith("_pipe") or fname == "webp_pipe")
    if is_gif or codec == "apng":
        cnt = _ffprobe_json(["-select_streams", str(s["index"]), "-count_packets", "-show_entries",
                             "stream=nb_read_packets", str(path)], Path(path)).get("streams", [{}])
        still = int((cnt[0] if cnt else {}).get("nb_read_packets") or 0) <= 1
    decoder = None
    if codec in ("vp8", "vp9") and str((s.get("tags") or {}).get("alpha_mode", "")) == "1":
        want = "libvpx-vp9" if codec == "vp9" else "libvpx"
        decoder = want
    if still:
        return _OverlayMedia("still", has_audio, dw, dh, None, Fraction(0), fmt_start, False, decoder)
    sdur = _fraction_field(s.get("duration")) or dur
    try:
        v0 = media_start(path).video_s
    except (AudioIOError, OSError, ValueError, KeyError, TypeError):
        v0 = None
    if v0 is None:
        v0 = _fraction_field(s.get("start_time")) or fmt_start
    return _OverlayMedia("animated", has_audio, dw, dh, sdur, Fraction(v0), fmt_start, is_gif, decoder)


# --------------------------------------------------------------------------
# Process bookkeeping
# --------------------------------------------------------------------------
_SHOWINFO_PTS = re.compile(r"\bn:\s*\d+\s+pts:\s*(-?\d+)")
_SHOWINFO_TB = re.compile(r"config in time_base:\s*(\d+)/(\d+)")


class _Proc:
    """One ffmpeg process with its stderr read in a thread: the last lines are
    kept for error messages, and ``showinfo`` frame timestamps (decoders) are
    passed on through a queue."""

    def __init__(self, cmd: list[str], *, stdin=None, stdout=None, timestamps: bool = False):
        self.cmd = cmd
        self.tail: collections.deque[str] = collections.deque(maxlen=25)
        self.pts: queue.Queue | None = queue.Queue() if timestamps else None
        self.tb: Fraction | None = None
        self.killed = False
        try:
            self.p = subprocess.Popen(_low_priority(cmd), stdin=stdin, stdout=stdout, stderr=subprocess.PIPE,
                                      bufsize=0)
        except OSError as exc:
            raise VideoRenderError(f"cannot run ffmpeg: {exc}") from exc
        self._t = threading.Thread(target=self._read_stderr, daemon=True)
        self._t.start()

    def _read_stderr(self) -> None:
        try:
            for raw in iter(self.p.stderr.readline, b""):
                line = raw.decode("utf-8", "replace").rstrip()
                if self.pts is not None:
                    m = _SHOWINFO_PTS.search(line)
                    if m:
                        self.pts.put(int(m.group(1)))
                        continue
                    m = _SHOWINFO_TB.search(line)
                    if m and int(m.group(2)):
                        self.tb = Fraction(int(m.group(1)), int(m.group(2)))
                        continue
                    if "Parsed_showinfo" in line:
                        continue
                if line.strip():
                    self.tail.append(line)
        except (OSError, ValueError):
            pass
        finally:
            if self.pts is not None:
                self.pts.put(None)

    def message(self) -> str:
        self._t.join(timeout=2)
        lines = [ln for ln in self.tail if not ln.lstrip().startswith(("Stream #", "Metadata", "Duration"))]
        return "\n".join(lines[-12:])

    def kill(self) -> None:
        self.killed = True
        if self.p.poll() is None:
            try:
                self.p.kill()
            except OSError:
                pass
        for f in (self.p.stdin, self.p.stdout):
            try:
                if f:
                    f.close()
            except OSError:
                pass
        try:
            self.p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        self._t.join(timeout=2)


class _Stopped(Exception):
    """The render is being stopped (cancel or failure elsewhere)."""


def _set_pipe_size(fileobj, size: int) -> None:
    """Linux: a bigger pipe for raw frames (fewer wake-ups per frame)."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import fcntl
        fcntl.fcntl(fileobj.fileno(), 1031, min(size, 1 << 20))  # F_SETPIPE_SZ
    except (OSError, ValueError, ImportError):
        pass


# --------------------------------------------------------------------------
# The render
# --------------------------------------------------------------------------
class _Render:
    def __init__(self, plan: EditPlan, sources: Mapping[str, Path], soundtrack: Path | None, out: Path,
                 options: VideoOptions, frames: tuple[int, int] | None, subtitles: Sequence[BurnCue],
                 style: SubtitleStyle, overlays: Sequence[Overlay],
                 progress: Callable[[float, str], None] | None, is_cancelled: Callable[[], bool] | None,
                 workers: int | None):
        self.plan = plan
        self.sources = {k: Path(v) for k, v in sources.items()}
        self.soundtrack = Path(soundtrack) if soundtrack is not None else None
        self.out = Path(out)
        self.opts = options
        self.frames_arg = frames
        self.cues = list(subtitles)
        self.style = style
        self.overlays = list(overlays)
        self._progress_cb = progress
        self._cancelled_cb = is_cancelled
        self.workers = 2 if workers is None else int(workers)
        self.warnings: list[str] = []
        self.overlay_media: dict[str, _OverlayMedia] = {}
        self.procs: set[_Proc] = set()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.error: BaseException | None = None
        self.done = 0            # finished frames written to the encoder
        self.last_fraction = 0.0
        self.t_start = time.monotonic()
        tag = uuid.uuid4().hex[:8]
        self.tmp_out = self.out.with_name(f".{self.out.stem}.{tag}.part{self.out.suffix or '.mp4'}")
        self.work = self.out.with_name(f".{self.out.name}.{tag}.work")

    # -- callbacks ---------------------------------------------------------
    def progress(self, fraction: float, message: str) -> None:
        fraction = min(max(fraction, self.last_fraction), 1.0)
        self.last_fraction = fraction
        if self._progress_cb is not None:
            self._progress_cb(fraction, message)

    def check_cancel(self) -> None:
        if self._cancelled_cb is not None and self._cancelled_cb():
            raise VideoRenderCancelled("the render was cancelled")

    # -- processes ---------------------------------------------------------
    def spawn(self, cmd: list[str], **kw) -> _Proc:
        with self.lock:
            if self.stop.is_set():
                raise _Stopped()
            if len([p for p in self.procs if p.p.poll() is None]) >= self.workers:
                raise RuntimeError("process limit exceeded")  # a bug: never more than `workers`
            p = _Proc(cmd, **kw)
            self.procs.add(p)
            return p

    def release(self, p: _Proc) -> None:
        p.kill()
        with self.lock:
            self.procs.discard(p)

    def kill_all(self) -> None:
        self.stop.set()
        with self.lock:
            procs = list(self.procs)
        for p in procs:
            p.kill()
        with self.lock:
            self.procs.clear()

    def run_tool(self, cmd: list[str], what: str) -> None:
        """Run a short ffmpeg job to completion (counted, cancellable)."""
        p = self.spawn(cmd, stdout=subprocess.DEVNULL)
        try:
            while p.p.poll() is None:
                try:
                    p.p.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    self.check_cancel()
            if p.p.returncode != 0:
                raise VideoRenderError(f"ffmpeg failed while {what}", p.message())
        finally:
            self.release(p)

    # -- main --------------------------------------------------------------
    def run(self) -> RenderReport:
        try:
            self.work.mkdir(parents=True, exist_ok=False)
            report = self._run()
            os.replace(self.tmp_out, self.out)
            report.path = self.out
            self.progress(1.0, "Done")
            return report
        except BaseException:
            self.kill_all()
            self.tmp_out.unlink(missing_ok=True)
            raise
        finally:
            self.kill_all()
            shutil.rmtree(self.work, ignore_errors=True)

    def _run(self) -> RenderReport:
        plan, opts = self.plan, self.opts
        self._validate()
        seq = Fraction(*plan.seq_fd)
        self.seq = seq
        total = sum(int(s.n) for s in plan.segments)
        f0, f1 = self.frames_arg if self.frames_arg is not None else (0, total)
        if not (0 <= f0 < f1 <= total):
            raise ValueError(f"frames {self.frames_arg} outside the plan's {total} frames")
        self.f0, self.f1, self.total = int(f0), int(f1), total
        self.nframes = self.f1 - self.f0

        # sources
        self.progress(0.0, "Reading the sources")
        used: list[str] = []
        acc = 0
        for s in plan.segments:
            if acc < self.f1 and acc + int(s.n) > self.f0 and s.clip_id not in used:
                used.append(s.clip_id)
            acc += int(s.n)
        first_clip = plan.segments[0].clip_id
        if first_clip not in used:
            used.insert(0, first_clip)
        self.medias: dict[str, _Media] = {}
        for i, cid in enumerate(used):
            self.check_cancel()
            self.medias[cid] = _probe_media(self.sources[cid])
            self.progress(0.03 * (i + 1) / len(used), "Reading the sources")
        for cid in used:
            m = self.medias[cid]
            if m.step is None:
                self.warnings.append(f"clip {cid!r} ({m.path.name}) has a variable frame rate: its frames are "
                                     "placed by their own timestamps")
            if m.no_pts:
                self.warnings.append(f"clip {cid!r} ({m.path.name}) has no frame timestamps in its packets: "
                                     "its frames were timed by decoding it, and it is decoded from its start")

        # frame size and colour
        fm = self.medias[first_clip]
        W, H = opts.width, opts.height
        if W is None and H is None:
            W, H = fm.disp_w, fm.disp_h
        elif W is None:
            W = int(round(Fraction(H) * fm.disp_w / fm.disp_h))
        elif H is None:
            H = int(round(Fraction(W) * fm.disp_h / fm.disp_w))
        if W % 2 or H % 2:
            if opts.width is not None or opts.height is not None:
                self.warnings.append(f"frame size {W}x{H} made even (4:2:0 video needs even sizes)")
            W, H = W // 2 * 2, H // 2 * 2
        if W < 2 or H < 2:
            raise ValueError(f"bad frame size {W}x{H}")
        self.W, self.H = W, H
        self.cp = self._colour_plan([self.medias[c] for c in used if c in {s.clip_id for s in plan.segments}])
        self.frame_bytes = self.cp.frame_bytes(W, H)

        # which frame where
        picks, warns = _picture(plan, self.medias, self.f0, self.f1)
        self.warnings += warns
        self.runs = _runs(picks, self.medias)

        # encoder choice, sound, subtitles, overlays
        self.encoder_name, enc_args = self._encoder()
        self.check_cancel()
        audio = self._prepare_audio()
        self.check_cancel()
        ass = self._prepare_subtitles()
        ov_inputs, ov_graph = self._prepare_overlays(audio is not None)
        self.progress(0.05, "Rendering")

        # the encoder
        cmd = self._encoder_command(enc_args, audio, ass, ov_inputs, ov_graph)
        self.enc = self.spawn(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        _set_pipe_size(self.enc.p.stdin, self.frame_bytes)

        pump = threading.Thread(target=self._pump_safe, daemon=True)
        pump.start()
        while pump.is_alive():
            pump.join(0.1)
            try:
                self.check_cancel()
            except VideoRenderCancelled:
                self.kill_all()
                pump.join()
                raise
            self.progress(0.05 + 0.9 * self.done / max(self.nframes, 1), "Rendering")
        if self.error is not None:
            if isinstance(self.error, BrokenPipeError) or self.enc.p.poll() not in (None, 0):
                self.enc.p.wait()
                raise VideoRenderError("ffmpeg failed while encoding the video", self.enc.message())
            raise self.error
        try:
            self.enc.p.stdin.close()
        except OSError:
            pass
        self.progress(0.95, "Finishing")
        while self.enc.p.poll() is None:
            try:
                self.enc.p.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                self.check_cancel()
        if self.enc.p.returncode != 0:
            raise VideoRenderError("ffmpeg failed while encoding the video", self.enc.message())
        self.release(self.enc)
        self._verify(audio)
        return RenderReport(
            path=self.out, frames=self.nframes, duration_s=float(self.nframes * seq), width=W, height=H,
            fps=_rate_arg(seq), encoder=self.encoder_name, elapsed_s=time.monotonic() - self.t_start,
            has_audio=audio is not None, warnings=list(self.warnings))

    # -- checks ------------------------------------------------------------
    def _validate(self) -> None:
        o = self.opts
        if o.fit not in FITS:
            raise ValueError(f"fit must be one of {FITS}")
        if o.codec not in CODECS:
            raise ValueError(f"codec must be one of {CODECS}")
        if o.quality not in QUALITIES:
            raise ValueError(f"quality must be one of {QUALITIES}")
        if o.colour not in COLOURS:
            raise ValueError(f"colour must be one of {COLOURS}")
        if self.workers < 2:
            raise ValueError("workers must be at least 2 (an encoder and a decoder run together)")
        for ov in self.overlays:
            if ov.mode not in OVERLAY_MODES:
                raise ValueError(f"overlay mode must be one of {OVERLAY_MODES}")
            if not ov.duration_s > 0:
                raise ValueError(f"overlay {Path(ov.path).name}: duration must be positive")
        segs = self.plan.segments
        if not segs:
            raise VideoRenderError("the edit plan has no pieces")
        seq = self.plan.seq_fd
        if len(seq) != 2 or seq[0] <= 0 or seq[1] <= 0:
            raise VideoRenderError(f"bad timeline frame {seq}")
        for i, s in enumerate(segs):
            if s.clip_id not in self.plan.fds:
                raise VideoRenderError(f"segment {i}: no frame grid for clip {s.clip_id!r}")
            if s.clip_id not in self.sources:
                raise VideoRenderError(f"segment {i}: no source file for clip {s.clip_id!r}")
            if int(s.n) <= 0 or int(s.v_in) < 0:
                raise VideoRenderError(f"segment {i}: plays {s.n} frames from frame {s.v_in}")
        if self.soundtrack is not None and not self.soundtrack.is_file():
            raise VideoRenderError(f"soundtrack not found: {self.soundtrack}")
        if not self.out.parent.is_dir():
            raise VideoRenderError(f"folder not found: {self.out.parent}")

    def _colour_plan(self, medias: list[_Media]) -> _ColourPlan:
        tonemap = _has_tonemap()
        hdr = [m for m in medias if m.hdr]
        keep = None
        if self.opts.colour == "keep" and hdr:
            keys = {m.colour_key() for m in medias}
            if len(hdr) == len(medias) and len(keys) == 1:
                keep = keys.pop()
                if self.opts.codec != "hevc":
                    self.warnings.append("colour='keep' writes 10-bit HEVC; the codec was switched from "
                                         f"{self.opts.codec} to hevc")
            else:
                self.warnings.append("colour='keep' needs every clip to have the same HDR colour; the clips "
                                     "differ, so the video is made in SDR (BT.709)")
        if keep is None:
            for m in hdr:
                if tonemap:
                    self.warnings.append(f"{m.path.name} is HDR ({m.color_transfer}); it was tone-mapped to SDR")
                else:
                    self.warnings.append(f"{m.path.name} is HDR ({m.color_transfer}) and this ffmpeg cannot "
                                         "tone-map (no zscale/tonemap filters); it was converted to BT.709 without "
                                         "tone mapping and may look washed out")
        return _ColourPlan(keep, tonemap)

    # -- encoder -----------------------------------------------------------
    def _encoder(self) -> tuple[str, list[str]]:
        o = self.opts
        hevc = o.codec == "hevc" or self.cp.hdr_out is not None
        ten = self.cp.hdr_out is not None
        hw = o.hardware
        if o.quality == "lossless":
            if hw:
                self.warnings.append("lossless needs the software encoder; hardware encoding was not used")
            hw = False
        vt_name = "hevc_videotoolbox" if hevc else "h264_videotoolbox"
        if hw is None:
            hw = sys.platform == "darwin" and vt_name in available_encoders() and _videotoolbox_works(vt_name)
        elif hw and not _videotoolbox_works(vt_name):
            self.warnings.append("hardware encoding is not available in this ffmpeg; the software encoder was used")
            hw = False
        if hw:
            # macOS VideoToolbox (not exercised by the Linux tests): constant bit rate target from
            # the picture size and rate, as bits per pixel per frame
            bpp = {"draft": 0.05, "good": 0.08, "high": 0.12}[o.quality] * (0.6 if hevc else 1.0)
            rate = int(self.W * self.H * float(_rate(self.seq)) * bpp)
            args = ["-c:v", vt_name, "-b:v", str(max(rate, 500_000)), "-allow_sw", "1"]
            if hevc:
                args += ["-tag:v", "hvc1"]
                if ten:
                    args += ["-profile:v", "main10"]
            else:
                args += ["-profile:v", "high"]
            return vt_name, args
        if hevc:
            preset, crf = {"draft": ("ultrafast", 26), "good": ("fast", 23), "high": ("medium", 20),
                           "lossless": ("ultrafast", 0)}[o.quality]
            params = "log-level=error" + (":lossless=1" if o.quality == "lossless" else "")
            args = ["-c:v", "libx265", "-preset", preset, "-x265-params", params, "-tag:v", "hvc1"]
            if o.quality != "lossless":
                args += ["-crf", str(crf)]
            return "libx265", args
        preset, crf = {"draft": ("veryfast", 23), "good": ("faster", 20), "high": ("medium", 18),
                       "lossless": ("ultrafast", 0)}[o.quality]
        args = ["-c:v", "libx264", "-preset", preset]
        args += ["-qp", "0"] if o.quality == "lossless" else ["-crf", str(crf)]
        return "libx264", args

    def _colour_tags(self) -> list[str]:
        if self.cp.hdr_out is not None:
            trc, prim, space, rng = self.cp.hdr_out
            return ["-color_primaries", prim, "-color_trc", trc, "-colorspace", space, "-color_range", rng]
        return ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]

    def _encoder_command(self, enc_args: list[str], audio: tuple[Path, int, int] | None, ass: Path | None,
                         ov_inputs: list[list[str]], ov_graph: list[str]) -> list[str]:
        seq = self.seq
        cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", self.cp.pix_fmt, "-s", f"{self.W}x{self.H}",
               "-framerate", _rate_arg(seq), *self._colour_tags(), "-i", "pipe:0"]
        if audio is not None:
            cmd += ["-i", str(audio[0])]
        for args in ov_inputs:
            cmd += args
        graph: list[str] = []
        v = "0:v"
        if ov_graph:
            graph += ov_graph
            v = "vov"
        if ass is not None:
            graph.append(f"[{v}]settb=1/10,setpts=N,ass=filename={_filter_value(str(ass))},"
                         f"settb={seq.numerator}/{seq.denominator},setpts=N[vsub]")
            v = "vsub"
        if graph:
            graph.append(f"[{v}]format={self.cp.pix_fmt}[vout]")
            v = "[vout]"
        else:
            v = "0:v"
        if audio is not None:
            graph.append(f"[1:a]atrim=end_sample={audio[1]},apad=whole_len={audio[1]}[aout]")
        if graph:
            cmd += ["-filter_complex", ";".join(graph)]
        cmd += ["-map", v]
        if audio is not None:
            cmd += ["-map", "[aout]", "-c:a", "aac", "-b:a", self.opts.audio_bitrate]
        cmd += enc_args
        pix = self.cp.pix_fmt
        if self.encoder_name.endswith("videotoolbox") and self.cp.hdr_out is not None:
            pix = "p010le"
        cmd += ["-pix_fmt", pix, *self._colour_tags(), "-fps_mode", "passthrough"]
        # exact edit lists: the movie timescale divides into both the video and the sound
        r = _rate(seq)
        vts = r.numerator
        while vts < 10000:
            vts *= 2
        mts = vts if audio is None else math.lcm(vts, audio[2])
        if mts > 2**31 - 1:
            mts = vts
        fmt = "mov" if self.out.suffix.lower() == ".mov" else "mp4"
        cmd += ["-video_track_timescale", str(vts), "-movie_timescale", str(mts), "-movflags", "+faststart",
                "-f", fmt, str(self.tmp_out)]
        return cmd

    # -- sound -------------------------------------------------------------
    def _audio_len(self, sr: int) -> int:
        """Samples of the finished sound: the render window rule of
        ``render.render`` (round(t1 sr) - round(t0 sr))."""
        return _round_half_even(self.f1 * self.seq * sr) - _round_half_even(self.f0 * self.seq * sr)

    def _soundtrack_info(self) -> tuple[int, int, int | None]:
        """(sample rate, channels, samples or None) of the soundtrack."""
        try:
            r = WavReader(self.soundtrack)
            r.close()
            return r.sr, r.channels, r.frames
        except (AudioIOError, OSError):
            pass
        info = _ffprobe_json(["-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels,duration",
                              str(self.soundtrack)], self.soundtrack).get("streams", [])
        if not info:
            raise VideoRenderError(f"the soundtrack {self.soundtrack.name} has no sound")
        sr = int(info[0].get("sample_rate") or 48000)
        d = _fraction_field(info[0].get("duration"))
        return sr, int(info[0].get("channels") or 2), (round(d * sr) if d is not None else None)

    def _prepare_audio(self) -> tuple[Path, int, int] | None:
        """(file, samples, sample rate) of the sound to mux, or None (silent)."""
        # overlays that add sound, and overlays that only duck the soundtrack
        mixes = [(ov, om) for ov in self.overlays
                 if (ov.volume > 0 or ov.duck_db > 0)
                 and ((om := self._overlay_media(ov)).has_audio and ov.volume > 0
                      or ov.duck_db > 0 and self.soundtrack is not None)]
        if self.soundtrack is None and not mixes:
            return None
        if self.soundtrack is not None:
            sr, ch, have = self._soundtrack_info()
        else:
            sr, ch, have = 48000, 2, None
        L = self._audio_len(sr)
        if self.soundtrack is not None and have is not None and abs(have - L) > max(1, sr // 1000):
            diff = Fraction(have - L, sr) * 1000
            self.warnings.append(f"the soundtrack is {abs(float(diff)):.1f} ms {'longer' if diff > 0 else 'shorter'} "
                                 f"than the picture; it was {'cut' if diff > 0 else 'padded with silence'} to fit")
        if not mixes:
            return self.soundtrack, L, sr
        return self._mix(mixes, sr, ch, L), L, sr

    def _overlay_media(self, ov: Overlay) -> _OverlayMedia:
        key = str(Path(ov.path))
        if key not in self.overlay_media:
            self.overlay_media[key] = _probe_overlay(Path(ov.path))
        return self.overlay_media[key]

    def _mix(self, mixes: list[tuple[Overlay, _OverlayMedia]], sr: int, ch: int, L: int) -> Path:
        """Soundtrack + overlay sounds, ducked, as a 24-bit WAV of exactly L samples."""
        t_r = self.f0 * self.seq
        base_path: Path | None = None
        if self.soundtrack is not None:
            try:
                WavReader(self.soundtrack).close()
                base_path = self.soundtrack
            except (AudioIOError, OSError):
                base_path = self.work / "soundtrack.wav"
                self.progress(0.03, "Reading the soundtrack")
                self.run_tool(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(self.soundtrack), "-vn",
                               "-c:a", "pcm_f32le", "-f", "wav", str(base_path)], "reading the soundtrack")
        items: list[tuple[Overlay, WavReader | None, int, int, int]] = []
        for n, (ov, om) in enumerate(mixes):
            self.check_cancel()
            self.progress(0.03 + 0.02 * n / len(mixes), "Mixing overlay sound")
            reader = None
            if om.has_audio and ov.volume > 0:
                wav = self.work / f"overlay{n}.wav"
                try:
                    decode_from_first_frame(Path(ov.path), wav, ["-ar", str(sr), "-ac", str(ch), "-c:a",
                                                                  "pcm_f32le", "-f", "wav"])
                except AudioIOError as exc:
                    raise VideoRenderError(f"cannot read the sound of overlay {Path(ov.path).name}",
                                           str(exc)) from exc
                reader = WavReader(wav)
            # samples of the finished sound (from the render's first frame) where the overlay starts and ends
            ka = _round_half_even((_frac(ov.start_s) - t_r) * sr)
            kb = _round_half_even((_frac(ov.start_s) + _frac(ov.duration_s) - t_r) * sr)
            src0 = _round_half_even(_frac(ov.media_start_s) * sr)
            items.append((ov, reader, ka, kb, src0))
        ramp = max(1, _round_half_even(DUCK_RAMP_S * sr))
        edge = max(1, _round_half_even(OVERLAY_EDGE_S * sr))
        out = self.work / "mix.wav"
        clipped = 0
        base = WavReader(base_path) if base_path is not None else None
        try:
            for ov, r, ka, kb, src0 in items:
                if r is not None and not ov.loop and r.frames - src0 < kb - ka and kb > 0 and ka < L:
                    short = Fraction(kb - ka - max(r.frames - src0, 0), sr)
                    self.warnings.append(f"the sound of overlay {Path(ov.path).name} ends {float(short):.2f} s before "
                                         "its duration is over")
            block = 1 << 16
            with WavWriter(out, sr, ch, bits=24, frames=L) as w:
                for k0 in range(0, L, block):
                    k1 = min(k0 + block, L)
                    n = k1 - k0
                    y = base.read(k0, k1) if base is not None else np.zeros((n, ch), np.float32)
                    if y.shape[1] != ch:
                        y = np.repeat(y[:, :1], ch, axis=1)
                    y = y.astype(np.float64)
                    gain = np.ones(n)
                    k = np.arange(k0, k1)
                    for ov, _r, ka, kb, _src0 in items:
                        if ov.duck_db > 0:
                            g = 10.0 ** (-float(ov.duck_db) / 20.0)
                            gk = np.ones(n)
                            inside = (k >= ka) & (k < kb)
                            gk[inside] = g
                            down = (k >= ka - ramp) & (k < ka)
                            ph = (k[down] - (ka - ramp)) / ramp  # 0 -> 1 over the ramp
                            gk[down] = 1.0 + (g - 1.0) * 0.5 * (1 - np.cos(np.pi * ph))
                            up = (k >= kb) & (k < kb + ramp)
                            ph = (k[up] - kb) / ramp
                            gk[up] = g + (1.0 - g) * 0.5 * (1 - np.cos(np.pi * ph))
                            gain = np.minimum(gain, gk)
                    y *= gain[:, None]
                    for ov, r, ka, kb, src0 in items:
                        a, b = max(ka, k0), min(kb, k1)
                        if a >= b or r is None:
                            continue
                        s = self._overlay_samples(r, src0 + (a - ka), b - a, ov.loop)
                        pos = np.arange(a, b)
                        env = np.minimum(1.0, np.minimum((pos - ka + 0.5) / edge, (kb - pos - 0.5) / edge))
                        env = 0.5 * (1 - np.cos(np.pi * np.clip(env, 0.0, 1.0)))
                        y[a - k0: b - k0] += s * (float(ov.volume) * env)[:, None]
                    clipped += w.write(y)
                    if self.stop.is_set():
                        raise _Stopped()
                    self.check_cancel()
        finally:
            if base is not None:
                base.close()
            for _ov, r, *_ in items:
                if r is not None:
                    r.close()
        if clipped:
            self.warnings.append(f"the mixed sound went over full scale on {clipped} sample values; they were "
                                 "clipped (lower an overlay's volume)")
        return out

    @staticmethod
    def _overlay_samples(r: WavReader, start: int, n: int, loop: bool) -> np.ndarray:
        """n samples of an overlay's sound from ``start`` (silence past its end,
        or from its beginning again when looping)."""
        if not loop or r.frames <= 0 or start + n <= r.frames:
            return r.read(start, start + n).astype(np.float64)
        parts, pos, left = [], start, n
        while left > 0:
            pos = pos % r.frames if pos >= r.frames else pos
            take = min(left, r.frames - pos)
            parts.append(r.read(pos, pos + take))
            pos += take
            left -= take
        return np.concatenate(parts).astype(np.float64)

    # -- subtitles ---------------------------------------------------------
    def _prepare_subtitles(self) -> Path | None:
        if not self.cues:
            return None
        if "ass" not in _filters():
            raise VideoRenderError("this ffmpeg has no 'ass' filter (libass): subtitles cannot be burned in")
        doc = _ass_document(self.cues, self.style, self.W, self.H, self.seq, self.f0, self.nframes)
        if "Dialogue:" not in doc:
            return None
        path = self.work / "subtitles.ass"
        path.write_text(doc, encoding="utf-8")
        return path

    # -- overlays ----------------------------------------------------------
    def _prepare_overlays(self, has_audio_input: bool) -> tuple[list[list[str]], list[str]]:
        """ffmpeg inputs and filter-graph pieces for the overlay pictures."""
        seq, W, H = self.seq, self.W, self.H
        t_r = self.f0 * seq
        inputs: list[list[str]] = []
        graph: list[str] = []
        idx = 2 if has_audio_input else 1
        cur = "0:v"
        ten = self.cp.hdr_out is not None
        yuva = "yuva420p10le" if ten else "yuva420p"
        n = 0
        for ov in self.overlays:
            om = self._overlay_media(ov)
            a_full = _first_frame_at(ov.start_s, seq)
            b_full = _first_frame_at(_frac(ov.start_s) + _frac(ov.duration_s), seq)
            if b_full > self.total and a_full < self.total:
                self.warnings.append(f"overlay {Path(ov.path).name} runs past the end of the video; it was cut short")
            if om.kind == "sound":
                continue
            a, b = max(a_full - self.f0, 0), min(b_full - self.f0, self.nframes)
            if a >= b:
                continue
            path = Path(ov.path)
            pre = ["-i", str(path)] if om.decoder is None else ["-c:v", om.decoder, "-i", str(path)]
            if om.kind == "still":
                inputs.append(pre)
                chain = f"[{idx}:v]"
            else:
                media_from = om.v0 - om.fmt_start + _frac(ov.media_start_s)
                ss = max(media_from - Fraction(1, 2), Fraction(0))
                args = []
                if om.is_gif:
                    args += ["-ignore_loop", "0" if ov.loop else "1"]
                elif ov.loop:
                    args += ["-stream_loop", "-1"]
                if ss > 0:
                    args += ["-ss", _seconds_arg(ss)]
                inputs.append(args + pre)
                # media time m plays at finished time start_s + (m - media_start_s), here relative to the
                # render. Each finished frame shows the overlay frame on screen a quarter of a frame after
                # its time (the same tolerance as the picture rule), so a frame that falls on a frame time
                # is not lost to rounding: shift every overlay timestamp a quarter frame earlier and let
                # the fps filter take, for each frame time, the last frame at or before it.
                off = (ss + om.fmt_start - om.v0 + _frac(ov.start_s) - t_r - _frac(ov.media_start_s)
                       - seq / 4)
                if not ov.loop and om.duration_s is not None:
                    left = om.duration_s - _frac(ov.media_start_s)
                    if left < _frac(ov.duration_s) - seq:
                        self.warnings.append(f"overlay {path.name} ends {float(_frac(ov.duration_s) - left):.2f} s "
                                             "before its duration is over (not looped); it disappears then")
                # settb=AVTB: microsecond timestamps, so setpts (which truncates to whole ticks) and the
                # 6-decimal offset move a frame by at most 1 us, far inside the quarter-frame margin.
                # fps: one frame per finished frame from frame a on, each the last overlay frame at or
                # before that time (round=up); trim: up to, not including, frame b. start_time is frame
                # a's time: the filter rounds it up to its first frame and measures its rounding of every
                # timestamp from there, so it must land on frame a and not one later, hence rounded down
                # to the microsecond (which moves the rounding by under 1 us, inside the margin).
                chain = (f"[{idx}:v]settb=AVTB,setpts=PTS+({_seconds_arg(off)})/TB,"
                         f"fps=fps={_rate_arg(seq)}:round=up:start_time={_seconds_floor_arg(a * seq)},"
                         f"trim=end_frame={b - a},")
            if ov.mode == "full":
                chain += (f"format=gbrap,premultiply=inplace=1,scale={W}:{H}:force_original_aspect_ratio=decrease,"
                          f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,"
                          f"scale=out_color_matrix=bt709:out_range=tv,format={yuva}")
                x = y = 0
            else:
                ow = _even(Fraction(W) * _frac(ov.w))
                oh = _even(Fraction(ow) * om.disp_h / om.disp_w)
                # top-left corner on even pixels (where the overlay filter would put it for 4:2:0 anyway)
                x = 2 * round((_frac(ov.x) * W - Fraction(ow, 2)) / 2)
                y = 2 * round((_frac(ov.y) * H - Fraction(oh, 2)) / 2)
                chain += f"scale={ow}:{oh}:out_color_matrix=bt709:out_range=tv,format={yuva}"
            graph.append(chain + f"[ov{n}]")
            lo, hi = (a - Fraction(1, 2)) * seq, (b - Fraction(1, 2)) * seq
            eof = "" if om.kind == "still" else ":eof_action=pass:repeatlast=0"
            out_label = f"v{n + 1}"
            graph.append(f"[{cur}][ov{n}]overlay=x={x}:y={y}{eof}:format={'yuv420p10' if ten else 'yuv420'}"
                         f":enable='between(t,{_seconds_arg(lo)},{_seconds_arg(hi)})'[{out_label}]")
            cur = out_label
            idx += 1
            n += 1
        if graph:
            graph[-1] = graph[-1][: -len(f"[{cur}]")] + "[vov]"
        return inputs, graph

    # -- after the encode --------------------------------------------------
    def _verify(self, audio: tuple[Path, int, int] | None) -> None:
        """The written file has exactly the frames sent and starts both
        streams at 0 (packet headers only)."""
        info = _ffprobe_json(["-count_packets", "-show_entries",
                              "stream=codec_type,nb_read_packets,start_time,duration_ts,time_base",
                              str(self.tmp_out)], self.tmp_out).get("streams", [])
        v = next((s for s in info if s.get("codec_type") == "video"), None)
        if v is None or int(v.get("nb_read_packets") or 0) != self.nframes:
            got = None if v is None else v.get("nb_read_packets")
            raise VideoRenderError(f"the encoder wrote {got} frames instead of {self.nframes}")
        if audio is not None:
            a = next((s for s in info if s.get("codec_type") == "audio"), None)
            tb = _fraction_field(a.get("time_base")) if a else None
            dts = a.get("duration_ts") if a else None
            if tb and str(dts).isdigit():
                d = int(dts) * tb
                if abs(d - Fraction(audio[1], audio[2])) > Fraction(1, 1000):
                    self.warnings.append(f"the finished sound lasts {float(d):.4f} s instead of "
                                         f"{audio[1] / audio[2]:.4f} s")

    # -- the picture pump (runs in a thread) ------------------------------
    def _pump_safe(self) -> None:
        try:
            self._pump()
        except _Stopped:
            pass
        except BaseException as exc:  # handed to the main thread
            self.error = exc

    def _pump(self) -> None:
        self.attempt0: dict[str, int] = {}
        self.ahead: dict[int, _Proc] = {}
        prefetch = max(self.workers - 2, 0)
        self.buf = bytearray(self.frame_bytes)
        for r, run in enumerate(self.runs):
            # decoders of the next runs start now, so that their start-up overlaps this run
            for q in range(r, min(r + 1 + prefetch, len(self.runs))):
                if q not in self.ahead and (q == r or self.medias[self.runs[q].clip].pixels <= PREFETCH_MAX_PIXELS):
                    nxt = self.runs[q]
                    self.ahead[q] = self._decoder(nxt, 0, self.attempt0.get(nxt.clip, 0))
            pos = 0
            attempt = self.attempt0.get(run.clip, 0)
            dec = self.ahead.pop(r)
            while True:
                try:
                    new_pos, missing = self._drain(dec, run, pos)
                finally:
                    self.release(dec)
                if new_pos == len(run.demand):
                    break
                if new_pos > pos:
                    attempt = self.attempt0.get(run.clip, 0)
                else:
                    attempt += 1
                    if attempt == 1:
                        self.attempt0[run.clip] = max(self.attempt0.get(run.clip, 0), 1)
                    if attempt > 2:
                        m = self.medias[run.clip]
                        k = run.demand[new_pos][0]
                        raise VideoRenderError(
                            f"frame {k} of {m.path.name} (at {float(m.rel[k] * m.tb):.3f} s) could not be decoded"
                            + (f"; the decoder gave the frame at {float((missing - m.pts[0]) * m.tb):.3f} s instead"
                               if missing is not None else ""))
                pos = new_pos
                dec = self._decoder(run, pos, attempt)
        for d in self.ahead.values():
            self.release(d)

    def _decoder(self, run: _Run, pos: int, attempt: int) -> _Proc:
        m = self.medias[run.clip]
        frames = [k for k, _c in run.demand[pos:]]
        k = frames[0]
        seek: Fraction | None = None
        key = m.key_pts[k]
        if not m.no_pts and attempt < 2 and key is not None:
            seek = key * m.tb - m.fmt_start + Fraction(1, 2000)
            if attempt == 1:
                seek -= Fraction(SEEK_BACK_S)
            if seek <= Fraction(1, 1000):
                seek = None
        windows = _windows(m, frames)
        terms = "+".join(f"between(t,{_seconds_arg(lo)},{_seconds_arg(hi)})" for lo, hi, _n in windows)
        # The decoder stops after exactly the frames in the windows: ffmpeg holds the last frames it
        # has written back (until more output or the end of the file), and would otherwise also decode
        # the rest of the file in the background. The last attempt (from the start of the file) has no
        # limit, in case the file shows frames its packet list did not announce.
        limit = ["-frames:v", str(sum(n for _lo, _hi, n in windows))] if attempt < 2 else []
        cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-v", "info"]
        if self.opts.hardware is not False and sys.platform == "darwin" and m.codec in ("h264", "hevc", "prores"):
            cmd += ["-hwaccel", "videotoolbox"]  # macOS only (not exercised by the Linux tests)
        cmd += ["-copyts", "-noaccurate_seek"]
        if seek is not None:
            cmd += ["-ss", _seconds_arg(seek)]
        cmd += ["-i", str(m.path), "-map", f"0:{m.stream}", "-an", "-sn", "-dn",
                "-vf", f"select='{terms}',showinfo=checksum=0,{_source_filters(m, self.W, self.H, self.opts, self.cp)}",
                "-fps_mode", "passthrough", *limit, "-flush_packets", "1", "-f", "rawvideo",
                "-pix_fmt", self.cp.pix_fmt, "pipe:1"]
        dec = self.spawn(cmd, stdout=subprocess.PIPE, timestamps=True)
        _set_pipe_size(dec.p.stdout, self.frame_bytes)
        return dec

    def _read_frame(self, dec: _Proc, name: str) -> bool:
        """Fill self.buf with the next frame; False at the end of the stream."""
        mv = memoryview(self.buf)
        got = 0
        while got < len(mv):
            if self.stop.is_set():
                raise _Stopped()
            n = dec.p.stdout.readinto(mv[got:])
            if not n:
                if got == 0:
                    return False
                raise VideoRenderError(f"the decoder of {name} stopped in the middle of a frame", dec.message())
            got += n
        return True

    def _write_frame(self) -> None:
        mv = memoryview(self.buf)
        stdin = self.enc.p.stdin
        while mv:
            if self.stop.is_set():
                raise _Stopped()
            n = stdin.write(mv)
            mv = mv[n or 0:]

    def _drain(self, dec: _Proc, run: _Run, pos: int) -> tuple[int, int | None]:
        """Pass the run's frames from ``dec`` to the encoder from ``pos`` on.
        Returns (position reached, timestamp of the frame that came instead of
        the needed one, or None)."""
        m = self.medias[run.clip]
        tb_mine = m.tb
        while pos < len(run.demand):
            k, count = run.demand[pos]
            need = m.pts[k]
            if not self._read_frame(dec, m.path.name):
                rc = dec.p.wait()
                if rc != 0 and not dec.killed:
                    raise VideoRenderError(f"ffmpeg failed while decoding {m.path.name}", dec.message())
                return pos, None
            try:
                got = dec.pts.get(timeout=30)
            except queue.Empty:
                raise VideoRenderError(f"the decoder of {m.path.name} reported no frame time",
                                       dec.message()) from None
            if got is None:
                raise VideoRenderError(f"the decoder of {m.path.name} reported no frame time", dec.message())
            if dec.tb is not None and dec.tb != tb_mine:  # another time base: compare in this stream's ticks
                got = _round_half_even(got * dec.tb / tb_mine)
            if got < need:
                continue  # inside a window but not shown
            if got > need:
                return pos, got
            for _ in range(count):
                self._write_frame()
            self.done += count
            pos += 1
        return pos, None


def render_video(plan: EditPlan, sources: Mapping[str, Path], soundtrack: Path | None, out: Path, *,
                 options: VideoOptions = VideoOptions(),
                 frames: tuple[int, int] | None = None,
                 subtitles: Sequence[BurnCue] = (), style: SubtitleStyle = SubtitleStyle(),
                 overlays: Sequence[Overlay] = (),
                 progress: Callable[[float, str], None] | None = None,
                 is_cancelled: Callable[[], bool] | None = None,
                 workers: int | None = None) -> RenderReport:
    """Render ``plan`` to the video file ``out`` (MP4, or MOV for a .mov name).

    ``sources``: clip id -> the clip's original video file. ``soundtrack``:
    the plan's rendered sound (``render.render_to_wav``), or None for a
    silent video. ``frames=(f0, f1)``: only finished frames f0 .. f1-1; the
    soundtrack is then the sound of exactly that range (``render.render(plan,
    src, t0=f0*seq_fd, t1=f1*seq_fd)``), and subtitle and overlay times stay
    finished-video seconds of the whole plan. ``progress(fraction, message)``
    is called from the calling thread, with a fraction that only grows and
    ends at 1.0. ``is_cancelled()`` is polled about every 0.1 s; when it
    returns True every ffmpeg is stopped, nothing is left behind and
    ``VideoRenderCancelled`` is raised. ``workers``: how many ffmpeg
    processes may run at once (at least 2, default 2).

    Raises VideoRenderError (with ffmpeg's message) when the video cannot be
    made, ValueError for bad arguments."""
    r = _Render(plan, sources, soundtrack, out, options, frames, subtitles, style, overlays, progress,
                is_cancelled, workers)
    return r.run()
