"""Audio in and out for the cut engine.

* ``decode``: any file ffmpeg can read (video or audio) -> float32 samples.
* ``read_wav`` / ``write_wav``: WAV files without ffmpeg (stdlib ``wave`` for
  16/24-bit PCM, a small RIFF reader/writer for 32-bit float, which ``wave``
  does not support).

Sample arrays are float32 in [-1, 1], shape ``(n,)`` for mono and
``(n, channels)`` otherwise.
"""
from __future__ import annotations

import json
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
