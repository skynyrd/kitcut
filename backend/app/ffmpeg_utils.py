from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path


class FFmpegError(RuntimeError):
    pass


def _creation_time(value: str | None) -> float | None:
    """A container `creation_time` tag (ISO 8601, UTC by the QuickTime/MP4
    convention) as epoch seconds. Cameras with an unset clock write 1904/1970
    dates; those (and anything unparsable) count as no tag at all."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace(" ", "T"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if dt.year < 1990:
        return None
    return dt.timestamp()


def _fraction(value: str | None) -> float | None:
    if not value:
        return None
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            den_f = float(den)
            return float(num) / den_f if den_f else None
        return float(value)
    except (ValueError, ZeroDivisionError):
        return None


def probe(path: Path) -> dict:
    """Return basic media metadata via ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-of", "json",
        str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise FFmpegError(out.stderr.strip() or "ffprobe failed")

    data = json.loads(out.stdout or "{}")
    fmt = data.get("format", {})
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = None
    if fmt.get("duration"):
        duration = _fraction(fmt["duration"])
    elif video and video.get("duration"):
        duration = _fraction(video["duration"])

    # recording time: the container tag, else the video stream's own tag
    created = _creation_time((fmt.get("tags") or {}).get("creation_time"))
    if created is None and video:
        created = _creation_time((video.get("tags") or {}).get("creation_time"))

    return {
        "duration": duration,
        "width": video.get("width") if video else None,
        "height": video.get("height") if video else None,
        "fps": _fraction(video.get("avg_frame_rate")) if video else None,
        "has_audio": audio is not None,
        "audio_rate": int(audio["sample_rate"])
        if audio and audio.get("sample_rate")
        else None,
        "creation_time": created,  # epoch seconds, or None when untagged
    }


def start_timecode(path: Path) -> str | None:
    """Source start timecode (e.g. '21:26:54;13'), or None. Final Cut anchors
    an asset's media timeline to this, so clip in/out points must be relative
    to it — otherwise FCP reports 'no respective media'."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format_tags=timecode:stream_tags=timecode",
        "-of", "default=nw=1:nk=1",
        str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True)
    for line in out.stdout.splitlines():
        line = line.strip()
        if line and ":" in line:
            return line
    return None


_COUNT_EDGE_PACKETS = 24  # packets looked at from the start of the video (more than any codec reorders)


def _shown_packets(path: Path) -> int | None:
    """How many video frames of the file a player shows: its video packets
    without the ones the container says to drop after decoding. One pass over
    the packets; nothing is decoded."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=flags", "-of", "csv=p=0", str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        return None
    shown = sum(1 for line in out.stdout.splitlines() if line.strip() and "D" not in line)
    return shown or None


def video_frame_count(path: Path) -> int | None:
    """Exact number of video frames from stream metadata. The container/format
    duration can run longer than the video stream (audio padding, DJI &c.), so a
    frame count derived from it over-declares and trips FCP's 'no respective
    media'. Returns None when the stream doesn't report a usable count.

    A file that was trimmed without re-encoding (QuickTime, Photos, `ffmpeg -c
    copy`) still holds the frames that were trimmed away, and its own count
    includes them: an edit list tells players not to show them. Frame numbers
    count the frames that are shown, so for such a file those are counted
    instead (`_shown_packets`). It is recognised by a frame marked "drop" among
    the first or the last ones, or by a stream that is shorter or longer than
    its frames."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        # the stream's own numbers, the first packets, and the packets from the last keyframe on
        "-read_intervals", f"%+#{_COUNT_EDGE_PACKETS},99999999%",
        "-show_entries", "stream=nb_frames,duration,avg_frame_rate:packet=flags",
        "-of", "json", str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True)
    try:
        info = json.loads(out.stdout or "{}")
    except ValueError:
        info = {}
    streams = info.get("streams") or []
    val = str(streams[0].get("nb_frames", "")) if streams else ""
    if not val:  # nothing came back (an ffprobe that refuses to look at the packets this way): ask plainly
        plain = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames",
             "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
        val = plain.stdout.strip()
    count = int(val) if val.isdigit() and int(val) > 0 else None
    if count is None:
        return None
    hidden = any("D" in str(pkt.get("flags", "")) for pkt in info.get("packets") or [])
    if not hidden and streams:
        try:
            length = Fraction(str(streams[0]["duration"])) * Fraction(str(streams[0]["avg_frame_rate"]))
            hidden = abs(length - count) >= Fraction(1, 2)
        except (KeyError, ValueError, ZeroDivisionError):
            pass
    if hidden:
        return _shown_packets(path) or count
    return count


def extract_audio(src: Path, dst: Path, sample_rate: int = 16000) -> Path:
    """Extract mono PCM WAV suitable for Whisper + silence analysis.

    Sample 0 is the moment of the file's first video frame, the time zero of
    frame numbers and of the Final Cut export; in audio-only files it is the
    first audio sample (``engine.audio_io.decode_from_first_frame``, shared
    with the render audio). Files whose sound and picture start together come
    out exactly as before. Before this, sample 0 was the first decoded audio sample, so in a
    file whose sound starts later or earlier than its picture every word time
    was off by that offset. audio.wav files made then are not redone: such a
    clip keeps the old word times until it is analysed again, and meanwhile
    its render audio (made the new way) is off from them by the offset; its
    export is no worse than before.

    A video without any sound stream (a screen recording, b-roll from a
    camera set not to record sound) is silent: it gets digital silence as long
    as its picture (`picture_length`), rounded to the nearest sample. A file
    that has a sound stream ffmpeg cannot decode is an error, as before.

    Written under a temporary name and renamed into place, so a reader (the
    waveform, speech detection) never sees a half-written file and a failed
    run leaves no truncated WAV behind."""
    from .engine.audio_io import AudioIOError, decode_from_first_frame, write_silence

    dst.parent.mkdir(parents=True, exist_ok=True)
    # still ends in the destination's suffix: ffmpeg picks the container by it
    tmp = dst.with_name(f"{dst.stem}.{uuid.uuid4().hex[:8]}.part{dst.suffix}")
    try:
        try:
            decode_from_first_frame(src, tmp, ["-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le"])
        except AudioIOError as e:
            # looked at only once decoding failed: files with sound pay nothing for it
            length = picture_length(src) if not has_sound_stream(src) else None
            if length is None:
                raise FFmpegError(str(e) or "ffmpeg audio extraction failed") from e
            write_silence(tmp, round(length * sample_rate), sample_rate)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def has_sound_stream(path: Path) -> bool:
    """Does the file have a sound stream (decodable or not)? True when that
    cannot be told (ffprobe fails): only a file known to have none is silent."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0",
         str(path)], capture_output=True, text=True)
    return out.returncode != 0 or bool(out.stdout.strip())


def picture_length(path: Path) -> Fraction | None:
    """Seconds the file's picture lasts: its frames (`video_frame_count`)
    times the duration of a frame at the video stream's average frame rate;
    the stream's own duration, then the file's, when the frames cannot be
    counted. None without a video stream (cover art does not count)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,avg_frame_rate,duration:stream_disposition=attached_pic:format=duration",
         "-of", "json", str(path)], capture_output=True, text=True)
    try:
        info = json.loads(out.stdout or "{}")
    except ValueError:
        return None
    video = next((s for s in info.get("streams") or [] if s.get("codec_type") == "video"
                  and not int((s.get("disposition") or {}).get("attached_pic", 0))), None)
    if out.returncode != 0 or video is None:
        return None
    frames = video_frame_count(path)
    try:
        rate = Fraction(str(video.get("avg_frame_rate")))
    except (ValueError, ZeroDivisionError):
        rate = Fraction(0)
    if frames and rate > 0:
        return frames / rate
    for value in (video.get("duration"), (info.get("format") or {}).get("duration")):
        try:
            if value is not None and Fraction(str(value)) > 0:
                return Fraction(str(value))
        except (ValueError, ZeroDivisionError):
            continue
    return None


def ffmpeg_reason(message: str) -> str:
    """The line of an ffmpeg error output that says what went wrong: the last
    one that is not one of the generic closing lines ("Conversion failed!",
    "Error opening output files: ...") or a stream description, without the
    "[aist#0:1/none @ 0x...]" prefix. The last line when none is left."""
    lines = [ln for ln in message.strip().splitlines() if ln.strip()]
    generic = ("Conversion failed", "Error opening output file", "Error initializing", "Error while opening",
               "Error while filtering", "Error opening input file", "Consider increasing")
    for line in reversed(lines):
        text = line.strip()
        if line[:1].isspace() or text.startswith(("Stream #", "Input #", "Output #", "Metadata", "Duration")):
            continue
        if text.startswith("[") and "] " in text:
            text = text.split("] ", 1)[1].strip()
        if text and not text.startswith(generic):
            return text
    return lines[-1].strip() if lines else "ffmpeg failed"


# ---- Playback proxies -------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def available_encoders() -> frozenset[str]:
    """Names of the encoders this ffmpeg build has (`ffmpeg -encoders`)."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return frozenset()
    names = set()
    for line in out.stdout.splitlines():
        parts = line.split()
        # rows look like " V....D libx264   libx264 H.264 / AVC ..."
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] in "VAS":
            names.add(parts[1])
    return frozenset(names)


def proxy_uses_hardware() -> bool:
    """macOS with VideoToolbox: the hardware H.264 encoder does the proxies."""
    return sys.platform == "darwin" and "h264_videotoolbox" in available_encoders()


def proxy_concurrency() -> int:
    """How many proxies to encode at once. KITCUT_PROXY_JOBS overrides.

    VideoToolbox (Apple Silicon) keeps 2 encodes in flight on its media
    engine, leaving the CPU to decoding and transcription (not measured here:
    the numbers below are from Linux). The software encoder is CPU-bound and
    x264 already spreads one encode over all cores: measured on 4 cores with
    six 2-minute 720p clips, one at a time with 4 threads and two at a time
    with 2 threads each both took 92 s in all, but one at a time had the first
    proxy after 16 s instead of 28 s. So: one encode per 8 cores, at most
    three (x264 gains little from more than ~8 threads on 720p)."""
    env = os.environ.get("KITCUT_PROXY_JOBS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    if proxy_uses_hardware():
        return 2
    return max(1, min(3, (os.cpu_count() or 2) // 8))


def _proxy_video_args(bitrate: str) -> list[str]:
    if proxy_uses_hardware():
        # macOS only (not exercised by the Linux test suite): a 4K 10-bit HEVC
        # source transcodes in seconds on the media engine
        return ["-c:v", "h264_videotoolbox", "-b:v", bitrate]
    # Software H.264: "veryfast" is ~6x realtime for 720p on 2 cores; the CRF
    # keeps quiet talking-head shots small and the cap bounds busy ones.
    # Threads are split between the encodes running at the same time.
    threads = max(1, (os.cpu_count() or 2) // proxy_concurrency())
    return [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-maxrate", bitrate, "-bufsize", "8M", "-threads", str(threads),
    ]


def _low_priority(cmd: list[str]) -> list[str]:
    """Run under `nice` so proxy encodes yield the CPU to transcription and to
    the UI's own requests. (The proxy is a convenience; transcription is what
    the user waits for.)"""
    nice = shutil.which("nice")
    return [nice, "-n", "10", *cmd] if nice else cmd


PROXY_MARK = "kitcut-proxy-2"  # in the comment tag of proxies whose picture starts at time zero


def _proxy_start(src: Path) -> tuple[list[str], list[str], bool]:
    """How a proxy of `src` gets its picture and its sound to start with the
    first video frame: the sound's `-map` arguments, its filter arguments, and
    whether the two starts could be measured at all.

    The sound is lined up exactly as the analysis and render audio are
    (`engine.audio_io.decode_from_first_frame`): sound that starts before the
    first frame loses that much, sound that starts after it gets that much
    silence in front."""
    from .engine.audio_io import START_TOL_S, AudioIOError, media_start

    plain = ["-map", "0:a:0?"]  # '?': no failure when the source has no audio
    try:
        st = media_start(src)
    except (AudioIOError, OSError, ValueError, KeyError, TypeError):
        return plain, [], False
    if st.video_s is None:
        return plain, [], False
    if st.audio_stream is None:
        return [], [], True  # no sound at all
    if st.audio_s is None or not st.audio_rate:
        return ["-map", f"0:{st.audio_stream}"], ["-af", "asetpts=PTS-STARTPTS"], True
    off = st.offset_s  # how much later the sound starts than the picture
    if off < -START_TOL_S:
        chain = f"atrim=start_sample={round(-off * st.audio_rate)},asetpts=PTS-STARTPTS"
    elif off > START_TOL_S:
        chain = f"asetpts=PTS-STARTPTS,adelay={round(off * st.audio_rate)}S:all=1"
    else:
        chain = "asetpts=PTS-STARTPTS"
    return ["-map", f"0:{st.audio_stream}"], ["-af", chain], True


def proxy_is_exact(path: Path) -> bool:
    """Was this proxy built with its picture starting at time zero? (Older
    ones start with whichever of the original's sound and picture comes
    first, the picture's gap filled with repeated frames.)"""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format_tags=comment", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True)
    return out.returncode == 0 and PROXY_MARK in out.stdout


def build_proxy(src: Path, dst: Path, height: int = 720, bitrate: str = "4M") -> Path:
    """Build a lightweight preview proxy: 8-bit H.264 + AAC in a 16:9 box of the
    given height, faststart, with a keyframe every 0.5s for snappy scrubbing.

    Its time zero is the original's first video frame, like every time kitcut
    stores about a clip: the frames are the original's, one for one, starting
    at 0, and the sound is lined up with them (`_proxy_start`). So the moment
    `t` of the clip is at `t` of the proxy, also when the original's sound
    starts before its picture. Such a proxy carries PROXY_MARK.

    Hardware-encoded via VideoToolbox on macOS when this ffmpeg has it, else
    software x264 (see `_proxy_video_args`); either way at low CPU priority.
    Preview-only — export still references the camera original."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    box_w = round(height * 16 / 9)
    sound_map, sound_filter, measured = _proxy_start(src)
    scale = f"scale={box_w}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2"
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(src),
        "-map", "0:v:0",
        *sound_map,
        "-dn",  # drop mapped data streams
        "-write_tmcd", "0",  # stop the mp4 muxer synthesizing an iPhone timecode track
        "-vf", scale + (",setpts=PTS-STARTPTS" if measured else ""),
        *_proxy_video_args(bitrate),
        "-pix_fmt", "yuv420p",
        "-force_key_frames", "expr:gte(t,n_forced*0.5)",
        *sound_filter,
        "-c:a", "aac",
        "-b:a", "128k",
        *(["-metadata", f"comment={PROXY_MARK}"] if measured else []),
        "-movflags", "+faststart",
        str(dst),
    ]
    out = subprocess.run(_low_priority(cmd), capture_output=True, text=True)
    if out.returncode != 0:
        raise FFmpegError(out.stderr.strip() or "ffmpeg proxy build failed")
    return dst


def extract_thumb(src: Path, dst: Path, at: float, height: int = 270) -> Path:
    """Grab one downscaled frame (library-card thumbnail) at `at` seconds."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-ss", f"{max(0.0, at):.3f}",
        "-i", str(src),
        "-frames:v", "1",
        "-vf", f"scale=-2:{height}",
        str(dst),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise FFmpegError(out.stderr.strip() or "ffmpeg thumbnail failed")
    return dst


def silent_audio(dst: Path, duration: float, sample_rate: int = 16000) -> Path:
    """Generate a silent mono PCM WAV (stand-in `audio.wav` for clips whose
    source has no audio stream, so reel-audio concat never 404s)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "lavfi",
        "-t", f"{max(0.01, duration):.3f}",
        "-i", f"anullsrc=r={sample_rate}:cl=mono",
        "-c:a", "pcm_s16le",
        str(dst),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise FFmpegError(out.stderr.strip() or "ffmpeg silent audio failed")
    return dst


def concat_audio(
    parts: list[Path],
    dst: Path,
    sample_rate: int = 16000,
    windows: list[tuple[float, float | None]] | None = None,
) -> Path:
    """Concatenate equal-format WAVs (mono PCM) into one PCM WAV, in order.

    Inputs are the per-clip `audio.wav` files (all extracted with the same
    settings), so the concat demuxer joins them cleanly; we re-encode to PCM to
    keep the output uniform regardless of source quirks.

    `windows` (one `(src_in, src_out)` per part, `None` end = full) slices each
    part to its trim window; when any window is non-trivial the sample-accurate
    `atrim` filter graph is used instead of the concat demuxer."""
    if not parts:
        raise FFmpegError("no audio parts to concatenate")
    dst.parent.mkdir(parents=True, exist_ok=True)

    if windows is not None and any(lo > 0 or hi is not None for lo, hi in windows):
        cmd = ["ffmpeg", "-y"]
        for p in parts:
            cmd += ["-i", str(p)]
        filters: list[str] = []
        for i, (lo, hi) in enumerate(windows):
            trim = f"atrim=start={max(0.0, lo):.6f}"
            if hi is not None:
                trim += f":end={hi:.6f}"
            filters.append(f"[{i}:a]{trim},asetpts=PTS-STARTPTS[a{i}]")
        joined = "".join(f"[a{i}]" for i in range(len(parts)))
        filters.append(f"{joined}concat=n={len(parts)}:v=0:a=1[out]")
        cmd += [
            "-filter_complex", ";".join(filters),
            "-map", "[out]",
            "-ac", "1",
            "-ar", str(sample_rate),
            "-c:a", "pcm_s16le",
            str(dst),
        ]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode != 0:
            raise FFmpegError(out.stderr.strip() or "ffmpeg windowed concat failed")
        return dst
    listing = "".join(f"file '{p.resolve().as_posix()}'\n" for p in parts)
    tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
    try:
        tmp.write(listing)
        tmp.close()
        cmd = [
            "ffmpeg",
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", tmp.name,
            "-ac", "1",
            "-ar", str(sample_rate),
            "-c:a", "pcm_s16le",
            str(dst),
        ]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode != 0:
            raise FFmpegError(out.stderr.strip() or "ffmpeg audio concat failed")
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return dst
