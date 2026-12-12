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
import os
import struct
import subprocess
import wave
from pathlib import Path

import numpy as np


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
