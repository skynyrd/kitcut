"""Audio in and out for the cut engine.

* ``decode``: any file ffmpeg can read (video or audio) -> float32 samples.
* ``read_wav`` / ``write_wav``: WAV files without ffmpeg (stdlib ``wave`` for
  16/24-bit PCM, a small RIFF reader/writer for 32-bit float, which ``wave``
  does not support).
* ``WavReader`` / ``WavWriter``: the same formats by range and block by block,
  for files too long to hold in memory (ranged reads seek in the file; the
  writer streams and can write its header before the data).

Sample arrays are float32 in [-1, 1], shape ``(n,)`` for mono and
``(n, channels)`` otherwise.
"""
from __future__ import annotations

import json
import logging
import os
import re
import struct
import subprocess
import wave
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

log = logging.getLogger("kitcut.audio_io")


class AudioIOError(RuntimeError):
    pass


_WAVE_FORMAT_PCM = 1
_WAVE_FORMAT_IEEE_FLOAT = 3
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE


# --------------------------------------------------------------------------
# ffmpeg
# --------------------------------------------------------------------------
def _channels(path: Path) -> int:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=channels",
        "-of", "json",
        str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise AudioIOError(out.stderr.strip() or "ffprobe failed")
    streams = json.loads(out.stdout or "{}").get("streams", [])
    if not streams or not streams[0].get("channels"):
        raise AudioIOError(f"no audio stream in {path}")
    return int(streams[0]["channels"])


def decode(path: str | Path, sr: int = 16000, mono: bool = True,
           start: float | None = None, duration: float | None = None) -> np.ndarray:
    """Decode the first audio stream of ``path`` with ffmpeg, resampled to
    ``sr`` Hz. ``mono`` takes the mean of the channels (not ffmpeg's -3 dB
    downmix, which lifts dual-mono material by 3 dB); otherwise all channels
    are kept. ``start``/``duration`` (s) select a part of the file (input
    seeking: sample-accurate for audio). Returns float32 in [-1, 1], shape
    (n,) if ``mono`` else (n, channels) (also for a one-channel file)."""
    path = Path(path)
    if not path.exists():
        raise AudioIOError(f"file not found: {path}")
    ch = _channels(path)
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if start is not None and start > 0:
        cmd += ["-ss", f"{start:.6f}"]
    cmd += ["-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{max(duration, 0.0):.6f}"]
    cmd += ["-vn", "-map", "0:a:0", "-ac", str(ch), "-ar", str(int(sr)),
            "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode != 0:
        raise AudioIOError(out.stderr.decode("utf-8", "replace").strip() or "ffmpeg failed")
    y = np.frombuffer(out.stdout, dtype="<f4")
    y = y[: (y.size // ch) * ch].reshape(-1, ch)
    if mono:
        y = y.mean(axis=1, dtype=np.float64)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------
# WAV
# --------------------------------------------------------------------------
def _riff_chunks(data: bytes):
    """Yield (id, payload) for the chunks of a RIFF/WAVE file."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioIOError("not a RIFF/WAVE file")
    pos = 12
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = struct.unpack_from("<I", data, pos + 4)[0]
        yield cid, data[pos + 8: pos + 8 + size]
        pos += 8 + size + (size & 1)


def _wav_format(data: bytes) -> tuple[int, int, int, int, bytes]:
    """(format tag, channels, sample rate, bits per sample, sample bytes)."""
    fmt = None
    samples = None
    for cid, payload in _riff_chunks(data):
        if cid == b"fmt " and len(payload) >= 16:
            fmt = payload
        elif cid == b"data":
            samples = payload
    if fmt is None or samples is None:
        raise AudioIOError("WAV file without fmt or data chunk")
    tag, ch, sr, _, _, bits = struct.unpack_from("<HHIIHH", fmt, 0)
    if tag == _WAVE_FORMAT_EXTENSIBLE and len(fmt) >= 26:
        tag = struct.unpack_from("<H", fmt, 24)[0]  # first 2 bytes of the sub-format GUID
    return tag, ch, sr, bits, samples


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read 16/24/32-bit integer PCM or 32-bit float WAV. Returns (x, sr) with
    x float32 in [-1, 1], shape (n,) for mono, (n, channels) otherwise."""
    data = Path(path).read_bytes()
    tag, ch, sr, bits, raw = _wav_format(data)
    if ch < 1:
        raise AudioIOError("WAV file without channels")
    if tag == _WAVE_FORMAT_IEEE_FLOAT and bits == 32:
        x = np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<f4")
        x = np.clip(np.nan_to_num(x), -1.0, 1.0)
    elif tag == _WAVE_FORMAT_PCM and bits == 16:
        x = np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2") / 32768.0
    elif tag == _WAVE_FORMAT_PCM and bits == 24:
        b = np.frombuffer(raw[: len(raw) // 3 * 3], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v / float(1 << 23)
    elif tag == _WAVE_FORMAT_PCM and bits == 32:
        x = np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<i4") / float(1 << 31)
    else:
        raise AudioIOError(f"unsupported WAV format: tag {tag}, {bits} bits")
    x = np.asarray(x, dtype=np.float32)
    x = x[: (x.size // ch) * ch]
    return (x if ch == 1 else x.reshape(-1, ch)), int(sr)


def write_wav(path: str | Path, x: np.ndarray, sr: int, *, bits: int = 16,
              float_format: bool = False) -> None:
    """Write ``x`` (float, shape (n,) or (n, channels), clipped to [-1, 1]) as
    16- or 24-bit PCM, or as 32-bit float when ``float_format`` is set.
    PCM is rounded to the nearest step (no dither)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[1] < 1:
        raise AudioIOError("audio must have shape (n,) or (n, channels)")
    ch = x.shape[1]
    x = np.clip(np.nan_to_num(x), -1.0, 1.0)
    path = Path(path)
    if float_format:
        payload = x.astype("<f4").tobytes()
        fmt = struct.pack("<HHIIHH", _WAVE_FORMAT_IEEE_FLOAT, ch, int(sr), int(sr) * ch * 4, ch * 4, 32)
        fmt += struct.pack("<H", 0)  # cbSize: non-PCM formats carry it
        fact = struct.pack("<I", x.shape[0])
        body = (b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
                + b"fact" + struct.pack("<I", len(fact)) + fact
                + b"data" + struct.pack("<I", len(payload)) + payload)
        if len(payload) & 1:
            body += b"\x00"
        path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
        return
    if bits == 16:
        q = np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2")
        payload = q.tobytes()
    elif bits == 24:
        q = np.clip(np.round(x * float(1 << 23)), -(1 << 23), (1 << 23) - 1).astype(np.int32)
        b = q.reshape(-1).astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3]
        payload = np.ascontiguousarray(b).tobytes()
    else:
        raise AudioIOError("bits must be 16 or 24 (or use float_format)")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(bits // 8)
        w.setframerate(int(sr))
        w.writeframes(payload)


# --------------------------------------------------------------------------
# WAV by range / block by block
# --------------------------------------------------------------------------
_RIFF_MAX = 0xFFFFFFFF


class WavReader:
    """Ranged reads from a WAV file (16/24/32-bit integer PCM or 32-bit float,
    RIFF or RF64) without loading it: only the header is parsed on opening,
    and ``read(start, stop)`` reads exactly the bytes of those sample frames.

    Attributes: ``sr`` (Hz), ``channels``, ``bits`` (per sample),
    ``float_format``, ``frames`` (sample frames in the file), ``data_offset``
    (bytes from the start of the file to sample frame 0)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fd: int | None = os.open(self.path, os.O_RDONLY)
        try:
            self._parse_header()
        except Exception:
            self.close()
            raise

    # -- header ------------------------------------------------------------
    def _pread(self, n: int, offset: int) -> bytes:
        assert self._fd is not None, "reader is closed"
        return os.pread(self._fd, n, offset)

    def _parse_header(self) -> None:
        file_size = os.fstat(self._fd).st_size
        head = self._pread(12, 0)
        if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
            raise AudioIOError(f"not a RIFF/WAVE file: {self.path}")
        rf64_data_size = None
        fmt = None
        data_offset = data_size = None
        pos = 12
        while pos + 8 <= file_size:
            cid, size = struct.unpack("<4sI", self._pread(8, pos))
            if cid == b"ds64" and size >= 16:
                rf64_data_size = struct.unpack("<QQ", self._pread(16, pos + 8))[1]
            elif cid == b"fmt " and size >= 16:
                fmt = self._pread(min(size, 64), pos + 8)
            elif cid == b"data":
                data_offset = pos + 8
                data_size = size
                if head[:4] == b"RF64" and size == _RIFF_MAX and rf64_data_size is not None:
                    data_size = rf64_data_size
                if size == _RIFF_MAX and rf64_data_size is None:
                    data_size = file_size - data_offset  # streamed file without final sizes
                if fmt is not None:
                    break
                size = data_size  # fmt after data (unusual): keep looking
            pos += 8 + size + (size & 1)
        if fmt is None or data_offset is None:
            raise AudioIOError(f"WAV file without fmt or data chunk: {self.path}")
        tag, ch, sr, _, _, bits = struct.unpack_from("<HHIIHH", fmt, 0)
        if tag == _WAVE_FORMAT_EXTENSIBLE and len(fmt) >= 26:
            tag = struct.unpack_from("<H", fmt, 24)[0]
        if ch < 1:
            raise AudioIOError("WAV file without channels")
        if not ((tag == _WAVE_FORMAT_PCM and bits in (16, 24, 32))
                or (tag == _WAVE_FORMAT_IEEE_FLOAT and bits == 32)):
            raise AudioIOError(f"unsupported WAV format: tag {tag}, {bits} bits")
        self.sr = int(sr)
        self.channels = int(ch)
        self.bits = int(bits)
        self.float_format = tag == _WAVE_FORMAT_IEEE_FLOAT
        self.block_align = self.channels * self.bits // 8
        self.data_offset = int(data_offset)
        avail = max(0, min(int(data_size), file_size - self.data_offset))
        self.frames = avail // self.block_align

    # -- samples -----------------------------------------------------------
    def read(self, start: int, stop: int) -> np.ndarray:
        """Sample frames [start, stop) as float32 (stop - start, channels) in
        [-1, 1] (float files: as stored, NaN/inf replaced by 0). Frames before 0
        or beyond the end of the file come back as silence. Integer PCM is
        scaled exactly as ``read_wav`` scales it."""
        start, stop = int(start), int(stop)
        if stop < start:
            raise ValueError("stop < start")
        out = np.zeros((stop - start, self.channels), dtype=np.float32)
        a, b = max(start, 0), min(stop, self.frames)
        if a >= b:
            return out
        raw = self._pread((b - a) * self.block_align, self.data_offset + a * self.block_align)
        out[a - start: b - start] = self._decode(raw).reshape(-1, self.channels)
        return out

    def _decode(self, raw: bytes) -> np.ndarray:
        if self.float_format:
            return np.nan_to_num(np.frombuffer(raw, dtype="<f4"), nan=0.0, posinf=0.0, neginf=0.0)
        if self.bits == 16:
            return np.multiply(np.frombuffer(raw, dtype="<i2"), np.float32(1.0 / 32768.0), dtype=np.float32)
        if self.bits == 24:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            w = np.zeros((b.shape[0], 4), dtype=np.uint8)
            w[:, 1:] = b  # little-endian int32 holding v << 8: sign comes for free
            return np.multiply(w.view("<i4")[:, 0], np.float32(1.0 / 2**31), dtype=np.float32)
        return (np.frombuffer(raw, dtype="<i4") / float(1 << 31)).astype(np.float32)

    # -- lifetime ----------------------------------------------------------
    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "WavReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass


def wav_info(path: str | Path) -> WavReader:
    """Header of a WAV file (a closed ``WavReader``: ``sr``, ``channels``,
    ``bits``, ``float_format``, ``frames``, ``data_offset``)."""
    r = WavReader(path)
    r.close()
    return r


class WavWriter:
    """Write a WAV file block by block: 16- or 24-bit integer PCM (rounded to
    the nearest step, clipped, no dither) or 32-bit float. Give ``frames`` (the
    total number of sample frames) when it is known: the header is then final
    from the start and the file can go to a pipe; otherwise the header is
    patched on ``close`` (needs a seekable file). ``write`` returns how many
    sample values (all channels counted) had to be clipped to fit."""

    def __init__(self, path: str | Path, sr: int, channels: int, *, bits: int = 24,
                 float_format: bool = False, frames: int | None = None):
        if channels < 1:
            raise AudioIOError("channels must be >= 1")
        if not float_format and bits not in (16, 24):
            raise AudioIOError("bits must be 16 or 24 (or use float_format)")
        self.path = Path(path)
        self.sr, self.channels = int(sr), int(channels)
        self.bits = 32 if float_format else int(bits)
        self.float_format = bool(float_format)
        self.block_align = self.channels * self.bits // 8
        self.frames_written = 0
        self._declared = frames
        self._f = open(self.path, "wb")
        try:
            self._f.write(self._header(frames if frames is not None else 0))
        except Exception:
            self._f.close()
            raise

    def _header(self, frames: int) -> bytes:
        data = frames * self.block_align
        tag = _WAVE_FORMAT_IEEE_FLOAT if self.float_format else _WAVE_FORMAT_PCM
        fmt = struct.pack("<HHIIHH", tag, self.channels, self.sr, self.sr * self.block_align,
                          self.block_align, self.bits)
        extra = b""
        if self.float_format:
            fmt += struct.pack("<H", 0)
            extra = b"fact" + struct.pack("<II", 4, frames & _RIFF_MAX)
        riff = 4 + 8 + len(fmt) + len(extra) + 8 + data + (data & 1)
        if riff > _RIFF_MAX:
            raise AudioIOError("WAV file would exceed 4 GiB (RF64 is not written)")
        return (b"RIFF" + struct.pack("<I", riff) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
                + extra + b"data" + struct.pack("<I", data))

    def write_bytes(self, raw: bytes | memoryview) -> None:
        """Append sample frames already in this file's format (interleaved,
        little-endian), copied as they are."""
        if len(raw) % self.block_align:
            raise AudioIOError("not a whole number of sample frames")
        n = len(raw) // self.block_align
        if self._declared is not None and self.frames_written + n > self._declared:
            raise AudioIOError("more frames than declared")
        self._f.write(raw)
        self.frames_written += n

    def write(self, x: np.ndarray) -> int:
        """Append sample frames (float, shape (n,) or (n, channels))."""
        x = np.asarray(x)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or x.shape[1] != self.channels:
            raise AudioIOError(f"expected shape (n, {self.channels}), got {x.shape}")
        if self._declared is not None and self.frames_written + x.shape[0] > self._declared:
            raise AudioIOError("more frames than declared")
        clipped = 0
        # float32 input is scaled in float32 (exact: a power-of-two scale), anything else in float64
        work = np.float32 if x.dtype == np.float32 else np.float64
        step = max(1, (1 << 18) // self.channels)  # convert in pieces: temporaries stay small
        for k in range(0, x.shape[0], step):
            part = x[k: k + step]
            if self.float_format:
                payload = np.nan_to_num(part.astype("<f4"))
            else:
                full = float(1 << (self.bits - 1))
                q = np.nan_to_num(part.astype(work), copy=False)
                q *= work(full)
                np.rint(q, out=q)
                lo, hi = -full, full - 1.0
                clipped += int(np.count_nonzero((q < lo) | (q > hi)))
                np.clip(q, lo, hi, out=q)
                if self.bits == 16:
                    payload = q.astype("<i2")
                else:
                    payload = np.ascontiguousarray(q.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3])
            self._f.write(memoryview(payload).cast("B"))
        self.frames_written += x.shape[0]
        return clipped

    def close(self) -> None:
        if self._f.closed:
            return
        try:
            data = self.frames_written * self.block_align
            if data & 1:
                self._f.write(b"\x00")
            if self._declared is None or self._declared != self.frames_written:
                if self._declared is not None and not self._f.seekable():
                    raise AudioIOError("fewer frames written than declared")
                self._f.seek(0)
                self._f.write(self._header(self.frames_written))
        finally:
            self._f.close()

    def __enter__(self) -> "WavWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def prepend_silence(path: str | Path, frames: int) -> None:
    """Put ``frames`` sample frames of digital silence in front of the sound of
    a WAV file (16/24-bit PCM or 32-bit float). The file is rewritten through
    a temporary file; its own samples are copied byte for byte."""
    path = Path(path)
    if frames <= 0:
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.pad")
    try:
        with WavReader(path) as r, WavWriter(tmp, r.sr, r.channels, bits=r.bits, float_format=r.float_format,
                                             frames=frames + r.frames) as w:
            step = max(1, (1 << 20) // r.block_align)
            zeros = bytes(min(frames, step) * r.block_align)
            for k in range(0, frames, step):
                w.write_bytes(zeros[: min(step, frames - k) * r.block_align])
            for k in range(0, r.frames, step):
                n = min(step, r.frames - k)
                w.write_bytes(r._pread(n * r.block_align, r.data_offset + k * r.block_align))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_silence(path: str | Path, frames: int, sr: int, *, channels: int = 1, bits: int = 16) -> None:
    """A WAV file of exactly ``frames`` sample frames of digital silence."""
    frames = max(0, int(frames))
    with WavWriter(path, sr, channels, bits=bits, frames=frames) as w:
        step = max(1, (1 << 20) // w.block_align)
        zeros = bytes(min(frames, step) * w.block_align)
        for k in range(0, frames, step):
            w.write_bytes(zeros[: min(step, frames - k) * w.block_align])


def is_digital_silence(path: str | Path) -> bool:
    """Is every sample of the WAV file exactly zero (an empty file counts)?
    Read block by block and stops at the first sample that is not, which in
    any recording with sound comes within the first block."""
    with WavReader(path) as r:
        step = max(1, (1 << 20) // r.block_align)
        for k in range(0, r.frames, step):
            n = min(step, r.frames - k)
            raw = r._pread(n * r.block_align, r.data_offset + k * r.block_align)
            if np.frombuffer(raw, dtype=np.uint8).any():
                # integer PCM: zero is all zero bytes; a float file may hold -0.0
                if not r.float_format or np.any(r.read(k, k + n)):
                    return False
    return True


# --------------------------------------------------------------------------
# Time zero: decoded sound starts with the first video frame
# --------------------------------------------------------------------------
START_TOL_S = 0.0005  # sound and picture starting closer than this count as together

_MAPPING = re.compile(r"Stream #0:(\d+)\S* -> #0:0\b")  # ffmpeg's report of the stream it chose


@dataclass(frozen=True)
class MediaStart:
    """Where a file's sound and picture start on the container's timeline
    (presentation timestamps after edit lists and decoder sample skipping)."""

    audio_stream: int | None   # index of the audio stream ffmpeg decodes
    audio_rate: int | None     # its sample rate, Hz
    audio_s: Fraction | None   # seconds: its first decoded sample
    video_s: Fraction | None   # seconds: the first video frame (None: no video)

    @property
    def offset_s(self) -> Fraction:
        """How much later the sound starts than the picture (0 without video)."""
        if self.audio_s is None or self.video_s is None:
            return Fraction(0)
        return self.audio_s - self.video_s


def _ffprobe(args: list[str]) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", *args, "-of", "json"], capture_output=True, text=True)
    if out.returncode != 0:
        raise AudioIOError(out.stderr.strip() or "ffprobe failed")
    return json.loads(out.stdout or "{}")


def _time_base(s: dict) -> Fraction | None:
    try:
        num, den = (int(v) for v in str(s.get("time_base", "")).split("/"))
        return Fraction(num, den) if den else None
    except ValueError:
        return None


def media_start(src: str | Path, audio_stream: int | None = None) -> MediaStart:
    """Measure where the sound and the picture of ``src`` start.

    Picture: the first video stream that is not cover art; its start is the
    smallest presentation timestamp among its first packets that the demuxer
    does not mark for discarding (the first frame shown, B-frames included;
    skipped packets in front of it, as an edit list leaves them, are passed
    over).
    Sound: ``audio_stream`` (default: the one ffmpeg chooses on its own:
    default disposition, then most channels, then lowest index); its start is
    the timestamp of its first decoded frame, i.e. after encoder priming that
    the container marks for skipping has been dropped."""
    info = _ffprobe(["-show_entries",
                     "stream=index,codec_type,channels,sample_rate,time_base:stream_disposition=default,attached_pic",
                     str(src)])
    streams = info.get("streams", [])
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    video = [s for s in streams if s.get("codec_type") == "video"
             and not int((s.get("disposition") or {}).get("attached_pic", 0))]
    if audio_stream is None and audio:
        audio_stream = int(max(audio, key=lambda s: (int((s.get("disposition") or {}).get("default", 0)),
                                                     int(s.get("channels") or 0), -int(s["index"])))["index"])
    a_s = v_s = rate = None
    a_info = next((s for s in audio if int(s["index"]) == audio_stream), None)
    if a_info is not None and _time_base(a_info) is not None:
        rate = int(a_info.get("sample_rate") or 0) or None
        a_s = _first_sound_s(src, audio_stream, _time_base(a_info))
    if video and _time_base(video[0]) is not None:
        v_s = _first_picture_s(src, int(video[0]["index"]), _time_base(video[0]))
    return MediaStart(audio_stream, rate, a_s, v_s)


# How many packets of a stream are read from the start of the file to find its
# first sample or frame that is played. An edit list (a clip trimmed without
# re-encoding) can put any number of skipped packets in front of it, so the
# window grows until something is found or the stream ends.
_PROBE_PACKETS = (64, 1024, 16384)
_REORDER_PACKETS = 32  # a frame shown earlier can come this many packets later (B-frames)


def _first_sound_s(src: str | Path, stream: int, tb: Fraction) -> Fraction | None:
    """Timestamp of the first decoded frame of an audio stream (packets the
    container marks for skipping decode to nothing)."""
    for n in _PROBE_PACKETS:
        rows = _ffprobe(["-select_streams", str(stream), "-read_intervals", f"%+#{n}", "-show_entries",
                         "packet=flags:frame=best_effort_timestamp,pts", str(src)]).get("packets_and_frames", [])
        for r in rows:
            if r.get("type") == "frame":
                ts = r.get("best_effort_timestamp", r.get("pts"))
                if ts is not None:
                    return int(ts) * tb
        if sum(1 for r in rows if r.get("type") == "packet") < n:
            break  # that was the whole stream
    return None


def _first_picture_s(src: str | Path, stream: int, tb: Fraction) -> Fraction | None:
    """Smallest presentation timestamp among the packets of a video stream
    that are not marked for discarding: the first frame shown."""
    for n in _PROBE_PACKETS:
        packets = _ffprobe(["-select_streams", str(stream), "-read_intervals", f"%+#{n}",
                            "-show_entries", "packet=pts,flags", str(src)]).get("packets", [])
        shown = [(k, int(p["pts"])) for k, p in enumerate(packets)
                 if p.get("pts") is not None and "D" not in str(p.get("flags", ""))]
        whole = len(packets) < n
        if shown and (whole or shown[0][0] + _REORDER_PACKETS <= len(packets)):
            return min(pts for _k, pts in shown) * tb
        if whole:
            break
    return None


_checked_filters = False


def _check_filters() -> None:
    """Fail clearly when this ffmpeg lacks what the alignment relies on:
    atrim's start_sample (drop that many decoded samples, counted from the
    first) and asetpts."""
    global _checked_filters
    if _checked_filters:
        return
    for name, needs in (("atrim", "start_sample"), ("asetpts", "expr")):
        out = subprocess.run(["ffmpeg", "-hide_banner", "-h", f"filter={name}"], capture_output=True, text=True)
        if needs not in out.stdout:
            raise AudioIOError(f"this ffmpeg has no '{name}' filter with a '{needs}' option: cannot line the "
                               "sound up with the first video frame")
    _checked_filters = True


def decode_from_first_frame(src: str | Path, dst: str | Path, output_args: list[str]) -> MediaStart:
    """Decode the sound of ``src`` into the file ``dst`` with
    ``ffmpeg -nostdin -y -i src -vn <output_args> dst`` such that sample 0 of
    ``dst`` is the moment the first video frame is shown. The one place where
    kitcut's sound files get their time zero: the analysis audio
    (``ffmpeg_utils.extract_audio``) and the render audio
    (``render.ensure_render_wav``) both come through here, so they share it.

    * Sound and picture starting together (within START_TOL_S), or no video
      at all (audio-only files, cover art): the plain command's output is
      kept as it is, byte for byte what kitcut always produced.
    * Otherwise the plain command loses the offset: its sample 0 is the
      first decoded audio sample, wherever that is.
      Sound that starts later: that much digital silence is put in front of
      the plain decode, at ``dst``'s rate (rounded to the nearest sample).
      Sound that starts earlier: the same stream (the one ffmpeg chose, as it
      reports) is decoded again with
      ``-af atrim=start_sample=N,asetpts=PTS-STARTPTS``, which drops its first
      N decoded samples (N = the offset at the stream's own rate, counted from
      its first sample, as a player plays it) and starts what is left at
      timestamp 0, so no ffmpeg version has a gap to fill by itself. The
      result's length is checked against the plain decode.

    Returns what was measured (``offset_s`` is what was corrected, or what was
    left alone when below the tolerance). When the starts cannot be measured
    (ffprobe fails on a file ffmpeg decoded), the plain output is kept and a
    warning is logged. Raises AudioIOError when decoding fails."""
    src, dst = Path(src), Path(dst)
    plain = ["ffmpeg", "-nostdin", "-y", "-i", str(src), "-vn", *output_args, str(dst)]
    out = subprocess.run(plain, capture_output=True, text=True)
    if out.returncode != 0:
        raise AudioIOError(out.stderr.strip() or "ffmpeg audio extraction failed")
    chosen = _MAPPING.search(out.stderr)
    try:
        start = media_start(src, int(chosen.group(1)) if chosen else None)
    except (AudioIOError, OSError, ValueError, KeyError, TypeError) as exc:
        # the sound itself decoded fine: keep it as kitcut always made it
        log.warning("could not measure where the sound and the picture of %s start (%s); the sound is kept "
                    "as decoded, from its first sample", src.name, exc)
        return MediaStart(None, None, None, None)
    if (start.video_s is None or start.audio_s is None or not start.audio_rate
            or abs(start.offset_s) < START_TOL_S):
        return start
    if start.offset_s > 0:
        prepend_silence(dst, round(start.offset_s * wav_info(dst).sr))
        return start
    _check_filters()
    drop = round(-start.offset_s * start.audio_rate)  # decoded samples before the first frame
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.align")
    fixed = ["ffmpeg", "-nostdin", "-y", "-i", str(src), "-vn", "-map", f"0:{start.audio_stream}",
             "-af", f"atrim=start_sample={drop},asetpts=PTS-STARTPTS", *output_args, "-f", "wav", str(tmp)]
    try:
        out = subprocess.run(fixed, capture_output=True, text=True)
        if out.returncode != 0:
            raise AudioIOError(out.stderr.strip() or "ffmpeg audio extraction failed")
        # The trim must have dropped exactly `drop` samples: compare with the plain decode. The
        # tolerance (resampler rounding; measured 0-1 samples) is half the smallest offset that is
        # corrected, so a filter that dropped nothing, or twice as much, cannot pass.
        plain_n, got = wav_info(dst), wav_info(tmp)
        want = plain_n.frames - round(Fraction(drop * got.sr, start.audio_rate))
        if abs(got.frames - max(want, 0)) > max(2, round(got.sr * START_TOL_S / 2)):
            raise AudioIOError(f"aligning {src.name} to its first video frame: expected {want} samples "
                               f"after dropping {drop}, ffmpeg gave {got.frames}")
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return start
