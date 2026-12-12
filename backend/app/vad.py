from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

_SR = 16000


def _read_wav_16k_mono(path: Path) -> np.ndarray | None:
    """kitcut's own extraction (`ffmpeg_utils.extract_audio`: 16 kHz mono 16-bit
    PCM) read straight from disk. Returns None for anything else, so the caller
    falls back to a full decoder."""
    try:
        with wave.open(str(path), "rb") as w:
            if (
                w.getframerate() != _SR
                or w.getnchannels() != 1
                or w.getsampwidth() != 2
            ):
                return None
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError, OSError):
        return None
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _decode_16k_mono(path: Path) -> np.ndarray:
    """Any other audio/video file, decoded by the ffmpeg CLI kitcut already needs."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
         "-ar", str(_SR), "-f", "s16le", "-"],
        capture_output=True,
    )
    if out.returncode != 0:
        raise RuntimeError(
            out.stderr.decode(errors="replace").strip() or "ffmpeg audio decode failed"
        )
    return np.frombuffer(out.stdout, dtype="<i2").astype(np.float32) / 32768.0


def detect_speech(
    audio_path: Path, threshold: float = 0.5
) -> list[tuple[float, float]]:
    """Voiced-speech [start, end] regions via Silero VAD (bundled in
    faster-whisper). Robust to background music/noise where energy-based
    silence detection fails. Higher `threshold` = stricter (less speech)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    # The extracted WAV needs no decoder at all, and anything else goes through
    # the ffmpeg CLI: VAD no longer depends on the installed PyAV version
    # (faster-whisper's own decode_audio breaks on newer PyAV releases).
    audio = _read_wav_16k_mono(audio_path)
    if audio is None:
        audio = _decode_16k_mono(audio_path)
    opts = VadOptions(
        threshold=threshold,
        min_speech_duration_ms=80,
        min_silence_duration_ms=100,
        speech_pad_ms=30,
    )
    ts = get_speech_timestamps(audio, opts, sampling_rate=_SR)
    return [(d["start"] / _SR, d["end"] / _SR) for d in ts]
