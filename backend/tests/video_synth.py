"""Test media for the video renderer whose frames can be identified after lossy
encoding, scaling and re-encoding.

Every frame carries a coarse block code: a grid of black and white cells
(8 x 4 for landscape pictures, 4 x 8 for portrait ones) spelling the frame's
index, a clip number and two check values. The cells are large (at 320x180
each is 40x45 pixels), so the code survives H.264/HEVC at ordinary quality
and downscaling to a third of the size; the check values reject frames that
are blends of two codes or damaged.

Sources are written by numpy (raw frames piped into ffmpeg) and encoded as
real long-GOP files (B-frames, a keyframe every 2 s). ``decode_frames``
reads a rendered file back as luma planes and ``read_codes`` turns each frame
into (clip, index) or None. ``expected_codes`` says, independently of the
renderer, which source frame every finished frame must show: it uses the
times of the frames ffmpeg *decodes* (``frame_times``), not the packet
timestamps the renderer reads.
"""
from __future__ import annotations

import bisect
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from app.engine.audio_io import read_wav, write_wav
from app.engine.plan import EditPlan, Seam, Segment, problems

HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

INDEX_BITS = 14
CLIP_BITS = 4
CHECK_A_BITS = 8
CHECK_B_BITS = 6
CELLS = INDEX_BITS + CLIP_BITS + CHECK_A_BITS + CHECK_B_BITS  # 32
WHITE, BLACK = 235, 16  # video-range luma


def _checks(index: int, clip: int) -> tuple[int, int]:
    a = (index * 151 + clip * 37 + 89) & 0xFF
    b = ((index >> 3) * 29 + clip * 11 + 5) & 0x3F
    return a, b


def code_bits(index: int, clip: int) -> list[int]:
    a, b = _checks(index, clip)
    word = index | (clip << INDEX_BITS) | (a << (INDEX_BITS + CLIP_BITS)) \
        | (b << (INDEX_BITS + CLIP_BITS + CHECK_A_BITS))
    return [(word >> i) & 1 for i in range(CELLS)]


def grid_shape(w: int, h: int) -> tuple[int, int]:
    """(columns, rows) of the code grid for a picture of w x h."""
    return (8, 4) if w >= h else (4, 8)


def luma_frame(index: int, clip: int, w: int, h: int) -> np.ndarray:
    """The coded luma plane (uint8, h x w) of one frame."""
    cols, rows = grid_shape(w, h)
    bits = code_bits(index, clip)
    y = np.empty((h, w), np.uint8)
    for c in range(CELLS):
        r, q = divmod(c, cols)
        x0, x1 = q * w // cols, (q + 1) * w // cols
        y0, y1 = r * h // rows, (r + 1) * h // rows
        y[y0:y1, x0:x1] = WHITE if bits[c] else BLACK
    return y


def yuv_frame(index: int, clip: int, w: int, h: int, *, rotate_cw: bool = False) -> bytes:
    """One yuv420p frame: the code in luma, flat chroma. ``rotate_cw``: the
    code is drawn for a w x h display and stored turned 90 degrees clockwise
    (h x w), as a camera held upright stores it next to a rotation flag."""
    y = luma_frame(index, clip, w, h)
    if rotate_cw:
        y = np.ascontiguousarray(np.rot90(y, -1))
    hh, ww = y.shape
    c = np.full((hh // 2) * (ww // 2), 128, np.uint8)
    return y.tobytes() + c.tobytes() + c.tobytes()


def read_code(y: np.ndarray, rect: tuple[float, float, float, float] | None = None,
              shape: tuple[int, int] | None = None) -> tuple[int, int] | None:
    """(clip, index) from a luma plane, reading the grid inside ``rect`` =
    (x, y, w, h) of the plane (default: all of it). None if the check values
    do not match (no code, a blend of two frames, damage)."""
    bits = read_bits(y, rect, shape)
    if bits is None:
        return None
    word = sum(b << i for i, b in enumerate(bits))
    index = word & ((1 << INDEX_BITS) - 1)
    clip = (word >> INDEX_BITS) & ((1 << CLIP_BITS) - 1)
    a = (word >> (INDEX_BITS + CLIP_BITS)) & ((1 << CHECK_A_BITS) - 1)
    b = (word >> (INDEX_BITS + CLIP_BITS + CHECK_A_BITS)) & ((1 << CHECK_B_BITS) - 1)
    return (clip, index) if (a, b) == _checks(index, clip) else None


def read_bits(y: np.ndarray, rect=None, shape=None, cells=range(CELLS)) -> list[int] | None:
    H, W = y.shape
    x0, y0, w, h = rect or (0, 0, W, H)
    cols, rows = shape or grid_shape(int(w), int(h))
    out = []
    for c in cells:
        r, q = divmod(c, cols)
        cx0, cx1 = x0 + q * w / cols, x0 + (q + 1) * w / cols
        cy0, cy1 = y0 + r * h / rows, y0 + (r + 1) * h / rows
        mx, my = (cx1 - cx0) / 4, (cy1 - cy0) / 4
        patch = y[int(round(cy0 + my)): int(round(cy1 - my)), int(round(cx0 + mx)): int(round(cx1 - mx))]
        if patch.size == 0:
            return None
        out.append(1 if float(patch.mean()) > (WHITE + BLACK) / 2 else 0)
    return out


# --------------------------------------------------------------------------
# ffmpeg helpers
# --------------------------------------------------------------------------
def run(*args: str, input: bytes | None = None) -> None:
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], input=input, capture_output=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.decode('utf-8', 'replace')[-800:]}")


def probe(*args: str) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", *args, "-of", "json"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return json.loads(r.stdout or "{}")


def x264_gop(fps: Fraction) -> tuple[str, ...]:
    """libx264 with 3 B-frames (fixed) and a keyframe every 2 s (no scene cuts)."""
    g = max(1, round(2 * fps))
    return ("-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-bf", "3", "-x264-params", "b-adapt=0",
            "-g", str(g), "-keyint_min", str(g), "-sc_threshold", "0", "-pix_fmt", "yuv420p")


X265_GOP = ("-c:v", "libx265", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-x265-params", "keyint=60:min-keyint=60:bframes=4:scenecut=0:log-level=error")  # open GOP (x265 default)


def make_source(path: Path, *, clip: int, frames: int, fps: Fraction | str | int, w: int = 320, h: int = 180,
                codec_args: tuple[str, ...] | None = None, extra: tuple[str, ...] = (), vf: str | None = None,
                rotate_cw: bool = False) -> Path:
    """A coded source: ``frames`` frames numbered from 0 at ``fps``, encoded
    with ``codec_args`` (default libx264, B-frames, 2 s GOP)."""
    fps = Fraction(fps)
    raw = b"".join(yuv_frame(k, clip, w, h, rotate_cw=rotate_cw) for k in range(frames))
    sw, sh = (h, w) if rotate_cw else (w, h)
    args = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{sw}x{sh}", "-framerate", str(fps), "-i", "pipe:0"]
    if vf:
        args += ["-vf", vf]
    args += list(codec_args or x264_gop(fps))
    run(*args, *extra, str(path), input=raw)
    return path


def frame_times(path: Path) -> list[Fraction]:
    """Presentation times (s) of the video frames ffmpeg decodes, in order,
    measured from the first one (from decoded frames, not packets)."""
    info = probe("-select_streams", "v:0", "-show_entries", "stream=time_base", str(path))
    tb = Fraction(info["streams"][0]["time_base"])
    fr = probe("-select_streams", "v:0", "-show_entries", "frame=best_effort_timestamp", str(path))["frames"]
    ts = sorted(int(f["best_effort_timestamp"]) * tb for f in fr)
    return [t - ts[0] for t in ts]


@dataclass
class Decoded:
    frames: np.ndarray  # (n, h, w) uint8 luma
    width: int
    height: int


def decode_frames(path: Path, *, pix_fmt: str = "gray", vf: str | None = None) -> Decoded:
    """All video frames of a file (no frame-rate conversion), as luma planes
    (or another packed pixel format), optionally through filters ``vf`` that
    keep the size."""
    info = probe("-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation",
                 str(path))["streams"][0]
    w, h = int(info["width"]), int(info["height"])
    rot = int(next((sd.get("rotation", 0) for sd in info.get("side_data_list") or [] if "rotation" in sd), 0))
    if rot % 180:  # ffmpeg turns the picture upright when decoding
        w, h = h, w
    ch = {"gray": 1, "rgb24": 3}[pix_fmt]
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0",
                        *(["-vf", vf] if vf else []), "-fps_mode",
                        "passthrough", "-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1"], capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode("utf-8", "replace")[-800:])
    n = len(r.stdout) // (w * h * ch)
    shape = (n, h, w) if ch == 1 else (n, h, w, ch)
    return Decoded(np.frombuffer(r.stdout[: n * w * h * ch], np.uint8).reshape(shape), w, h)


def read_codes(dec: Decoded, rect=None, shape=None) -> list[tuple[int, int] | None]:
    return [read_code(f, rect, shape) for f in dec.frames]


def stream_info(path: Path) -> dict:
    """Per codec type: the stream's fields and packet count."""
    info = probe("-count_packets", "-show_entries",
                 "stream=codec_type,codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate,time_base,"
                 "start_time,duration_ts,nb_read_packets,color_space,color_transfer,color_primaries,color_range,"
                 "sample_rate,channels", str(path))
    return {s["codec_type"]: s for s in info["streams"]}


# --------------------------------------------------------------------------
# Sources used by the tests
# --------------------------------------------------------------------------
@dataclass
class Src:
    """A test source: its file, code number, plan frame grid, the code index of
    its frame 0 and whether its frame rate is constant."""

    path: Path
    clip: int
    fd: tuple[int, int]
    first: int = 0
    cfr: bool = True
    size: tuple[int, int] = (320, 180)   # displayed size
    _times: list[Fraction] | None = field(default=None, repr=False)

    def times(self) -> list[Fraction]:
        if self._times is None:
            self._times = frame_times(self.path)
        return self._times


def vfr_expr() -> str:
    """Timestamps (1/90000 s) of the variable-frame-rate source: 30 fps with
    jitter and three gaps, as phones record."""
    return ("N*3000+if(eq(mod(N,3),1),700,0)+if(gte(N,50),1800,0)"
            "+if(gte(N,120),2500,0)+if(gte(N,200),4000,0)")


def build_sources(d: Path) -> dict[str, Src]:
    """All test sources (a few seconds each, 320x180 unless noted)."""
    d.mkdir(parents=True, exist_ok=True)
    s: dict[str, Src] = {}
    s["a"] = Src(make_source(d / "a30.mp4", clip=1, frames=300, fps=30), 1, (1, 30))
    s["b"] = Src(make_source(d / "b25.mp4", clip=2, frames=250, fps=25), 2, (1, 25))
    s["c"] = Src(make_source(d / "c2997.mp4", clip=3, frames=300, fps=Fraction(30000, 1001)), 3, (1001, 30000))
    s["d"] = Src(make_source(d / "d60.mp4", clip=4, frames=600, fps=60), 4, (1, 60))
    s["e"] = Src(make_source(d / "e_hevc.mp4", clip=5, frames=300, fps=30, codec_args=X265_GOP), 5, (1, 30))
    # MPEG-TS: the first frame is shown at 1.4 s of the container's clock
    s["f"] = Src(make_source(d / "f.ts", clip=6, frames=300, fps=30, extra=("-f", "mpegts")), 6, (1, 30))
    # trimmed without re-encoding: an edit list hides the first 39 frames of the GOP
    full = make_source(d / "g_full.mp4", clip=7, frames=300, fps=30)
    run("-ss", "1.3", "-i", str(full), "-c", "copy", str(d / "g_cut.mp4"))
    s["g"] = Src(d / "g_cut.mp4", 7, (1, 30), first=39)
    # a phone held upright: stored 320x180 turned, shown 180x320 by its rotation flag
    stored = make_source(d / "r_stored.mp4", clip=8, frames=90, fps=30, w=180, h=320, rotate_cw=True)
    run("-display_rotation", "90", "-i", str(stored), "-c", "copy", str(d / "r_rot.mp4"))
    s["r"] = Src(d / "r_rot.mp4", 8, (1, 30), size=(180, 320))
    s["q"] = Src(make_source(d / "q_square.mp4", clip=9, frames=90, fps=30, w=256, h=256), 9, (1, 30),
                 size=(256, 256))
    s["v"] = Src(make_source(d / "v_vfr.mp4", clip=10, frames=260, fps=30,
                             vf=f"settb=1/90000,setpts='{vfr_expr()}'",
                             extra=("-fps_mode", "passthrough", "-enc_time_base", "1/90000",
                                    "-video_track_timescale", "90000")),
                 10, (1, 30), cfr=False)
    return s


_SHARED: dict[str, dict[str, Src]] = {}


def shared_sources(tmp_path_factory) -> dict[str, Src]:
    """The test sources, built once per test session (pass pytest's
    ``tmp_path_factory``)."""
    if "sources" not in _SHARED:
        _SHARED["sources"] = build_sources(tmp_path_factory.mktemp("video-sources"))
    return _SHARED["sources"]


# --------------------------------------------------------------------------
# Plans and what they must show
# --------------------------------------------------------------------------
def make_plan(pieces: list[tuple[str, int, int]], fds: dict[str, tuple[int, int]],
              seq_fd: tuple[int, int] = (1, 30)) -> EditPlan:
    """A sound plan (``problems() == []``) from (clip, v_in, n) pieces: sound
    cut with the picture."""
    segs, seams = [], []
    sq = Fraction(*seq_fd)
    for i, (c, v, n) in enumerate(pieces):
        fd = Fraction(*fds[c])
        a, b = float(v * fd), float(v * fd + n * sq)
        segs.append(Segment(c, v, n, a, b, a, b))
        if i:
            seams.append(Seam(i - 1, "junction" if pieces[i - 1][0] != c else "pause"))
    plan = EditPlan(segs, seams, {c: fds[c] for c, _v, _n in pieces}, seq_fd)
    bad = problems(plan.segments, plan.seams, plan.fds, plan.seq_fd)
    assert bad == [], bad
    return plan


def expected_codes(plan: EditPlan, srcs: dict[str, Src], f0: int = 0, f1: int | None = None
                   ) -> list[tuple[int, int]]:
    """(clip, index) every finished frame must show, by the picture rule:
    same-rate constant-rate clips by frame number, the others by the decoded
    frames' times (the last frame at or before t + fd/4), clamped to the last
    frame."""
    seq = Fraction(*plan.seq_fd)
    out = []
    for s in plan.segments:
        src = srcs[s.clip_id]
        fd = Fraction(*plan.fds[s.clip_id])
        times = src.times()
        for j in range(s.n):
            if fd == seq and src.cfr:
                k = min(s.v_in + j, len(times) - 1)
            else:
                k = bisect.bisect_right(times, s.v_in * fd + j * seq + fd / 4) - 1
            out.append((src.clip, src.first + k))
    return out[f0: f1]


# --------------------------------------------------------------------------
# Sound
# --------------------------------------------------------------------------
def burst(t: np.ndarray, f: float = 2000.0) -> np.ndarray:
    """A tone burst with a 0.8 ms Gaussian envelope ("click"), centred at t = 0."""
    return np.exp(-0.5 * (t / 0.0008) ** 2) * np.cos(2 * np.pi * f * t)


def read_wav_range(path: Path, a: int, b: int) -> tuple[np.ndarray, int]:
    """Samples [a, b) of a WAV file and its sample rate."""
    x, sr = read_wav(path)
    return x[a:b], sr


def click_track(path: Path, n: int, sr: int, clicks_s: list[float], ch: int = 2) -> Path:
    t = np.arange(n) / sr
    x = sum(0.5 * burst(t - c) for c in clicks_s) + 0.0005 * np.random.default_rng(1).standard_normal(n)
    write_wav(path, np.stack([x] * ch, axis=1), sr, bits=24)
    return path


def find_clicks(y: np.ndarray, sr: int, f: float = 2000.0) -> list[float]:
    """Centres (s) of the bursts in y: complex matched filter (envelope), parabolic peak."""
    y = np.asarray(y, np.float64)
    if y.ndim == 2:
        y = y.mean(axis=1)
    t = np.arange(-int(0.005 * sr), int(0.005 * sr) + 1) / sr
    ref = np.exp(-0.5 * (t / 0.0008) ** 2) * np.exp(2j * np.pi * f * t)
    c = np.abs(np.convolve(y, np.conj(ref[::-1]), mode="same"))
    out, i, thr = [], 0, 0.5 * c.max() if c.size else 1.0
    while i < c.size:
        if c[i] > thr:
            m = i + int(np.argmax(c[i: i + int(0.01 * sr)]))
            a, b, d = c[m - 1], c[m], c[m + 1]
            out.append((m + 0.5 * (a - d) / (a - 2 * b + d)) / sr)
            i = m + int(0.01 * sr)
        else:
            i += 1
    return out


def decode_audio(path: Path, sr: int = 48000) -> np.ndarray:
    """The sound of a file as float64 (n, channels), at sr, as a player plays it."""
    info = probe("-select_streams", "a:0", "-show_entries", "stream=channels", str(path))["streams"][0]
    ch = int(info["channels"])
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ar", str(sr),
                        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"], capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode("utf-8", "replace")[-800:])
    return np.frombuffer(r.stdout, "<f4").reshape(-1, ch).astype(np.float64)


def tone_level(y: np.ndarray, sr: int, f: float, t0: float, t1: float) -> float:
    """Amplitude of the f Hz component of y over [t0, t1) seconds."""
    y = np.asarray(y, np.float64)
    if y.ndim == 2:
        y = y.mean(axis=1)
    a, b = int(round(t0 * sr)), int(round(t1 * sr))
    seg = y[a:b]
    t = np.arange(a, b) / sr
    return float(2 * np.abs(np.sum(seg * np.exp(-2j * np.pi * f * t))) / max(len(seg), 1))


def tone_envelope(y: np.ndarray, sr: int, f: float, win_s: float = 0.001) -> np.ndarray:
    """Per-sample amplitude of the f Hz component (demodulated, smoothed over win_s)."""
    y = np.asarray(y, np.float64)
    if y.ndim == 2:
        y = y.mean(axis=1)
    t = np.arange(len(y)) / sr
    z = y * np.exp(-2j * np.pi * f * t)
    n = max(1, int(round(win_s * sr)))
    k = np.ones(n) / n
    return 2 * np.abs(np.convolve(z, k, mode="same"))


def tone(n: int, sr: int, f: float, amp: float, ch: int = 2) -> np.ndarray:
    x = amp * np.sin(2 * np.pi * f * np.arange(n) / sr)
    return np.stack([x] * ch, axis=1)


# --------------------------------------------------------------------------
# Overlay media
# --------------------------------------------------------------------------
def rgba_png(path: Path, rgba: np.ndarray) -> Path:
    """A PNG with alpha from an (h, w, 4) uint8 array."""
    h, w, _ = rgba.shape
    run("-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-i", "pipe:0", "-frames:v", "1",
        "-c:v", "png", "-pix_fmt", "rgba", str(path), input=np.ascontiguousarray(rgba, np.uint8).tobytes())
    return path


def rgba_gif(path: Path, frames: list[np.ndarray], fps: int) -> Path:
    """An animated GIF (one palette, transparency where alpha < 128) from
    (h, w, 4) uint8 frames at ``fps`` frames per second."""
    h, w, _ = frames[0].shape
    raw = b"".join(np.ascontiguousarray(f, np.uint8).tobytes() for f in frames)
    run("-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "pipe:0",
        "-filter_complex", "split[a][b];[a]palettegen=reserve_transparent=1:stats_mode=full[p];"
        "[b][p]paletteuse=alpha_threshold=128:dither=none", "-gifflags", "-offsetting-transdiff",
        "-loop", "0", str(path), input=raw)
    return path


def rgba_video(path: Path, frames: list[np.ndarray], fps: int) -> Path:
    """A silent QuickTime video with transparency (Animation codec, ARGB)
    from (h, w, 4) uint8 frames at ``fps`` frames per second."""
    h, w, _ = frames[0].shape
    raw = b"".join(np.ascontiguousarray(f, np.uint8).tobytes() for f in frames)
    run("-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "pipe:0",
        "-c:v", "qtrle", "-pix_fmt", "argb", str(path), input=raw)
    return path


def coded_video_with_tone(path: Path, *, clip: int, frames: int, fps: int, w: int, h: int,
                          tone_hz: float, amp: float, sr: int = 48000) -> Path:
    """A coded video (H.264) with a stereo AAC tone of ``amp`` starting with
    its first frame and lasting as long."""
    raw = b"".join(yuv_frame(k, clip, w, h) for k in range(frames))
    wav = path.with_suffix(".tone.wav")
    n = round(Fraction(frames, fps) * sr)
    write_wav(wav, tone(n, sr, tone_hz, amp), sr, bits=24)
    run("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "pipe:0",
        "-i", str(wav), *x264_gop(Fraction(fps)), "-c:a", "aac", "-b:a", "256k", "-shortest", str(path),
        input=raw)
    wav.unlink()
    return path


# --------------------------------------------------------------------------
# HDR
# --------------------------------------------------------------------------
PATCHES = [(128, 128, 128), (64, 64, 64), (200, 150, 120), (180, 60, 50)]  # SDR RGB: greys, skin, red


def patch_frame(w: int = 320, h: int = 180) -> np.ndarray:
    """(h, w, 3) RGB: the PATCHES as vertical bars of equal width."""
    img = np.zeros((h, w, 3), np.uint8)
    for i, c in enumerate(PATCHES):
        img[:, i * w // len(PATCHES): (i + 1) * w // len(PATCHES)] = c
    return img


def patch_values(rgb: np.ndarray) -> list[np.ndarray]:
    """Mean RGB of the middle of each patch bar of an (h, w, 3) frame."""
    h, w, _ = rgb.shape
    out = []
    for i in range(len(PATCHES)):
        cx = (2 * i + 1) * w // (2 * len(PATCHES))
        out.append(rgb[h // 2 - 10: h // 2 + 10, cx - 10: cx + 10].reshape(-1, 3).mean(axis=0))
    return out


def hlg_source(path: Path, frames: int = 30, fps: int = 30) -> Path:
    """A 10-bit HLG / BT.2020 HEVC clip of the SDR patches, converted the way
    BT.2408 places SDR in HLG (SDR white at the HDR reference white, 203 cd/m2)."""
    raw = patch_frame().tobytes() * frames
    run("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "320x180", "-framerate", str(fps), "-i", "pipe:0",
        "-vf", "format=gbrp,zscale=tin=709:pin=709:p=709:t=linear:npl=203,format=gbrpf32le,"
        "zscale=p=2020:t=arib-std-b67:m=2020_ncl:r=limited:npl=203,format=yuv420p10le",
        "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error",
        "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc",
        "-color_range", "tv", str(path), input=raw)
    return path


# --------------------------------------------------------------------------
# Processes
# --------------------------------------------------------------------------
def ffmpeg_children() -> list[int]:
    """PIDs of running ffmpeg/ffprobe processes whose parent is this process."""
    me = os.getpid()
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            stat = (p / "stat").read_text()
        except OSError:
            continue
        comm = stat[stat.index("(") + 1: stat.rindex(")")]
        fields = stat[stat.rindex(")") + 2:].split()
        if fields and fields[0] != "Z" and int(fields[1]) == me and comm.startswith(("ffmpeg", "ffprobe", "nice")):
            out.append(int(p.name))
    return out
