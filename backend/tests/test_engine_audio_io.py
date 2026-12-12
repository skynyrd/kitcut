"""Tests for app.engine.audio_io (WAV round trips, ffmpeg decoding)."""
from __future__ import annotations

import shutil
import subprocess
import wave

import numpy as np
import pytest

from app.engine.audio_io import AudioIOError, decode, read_wav, write_wav

SR = 48000


def _signal(n: int, ch: int) -> np.ndarray:
    t = np.arange(n) / SR
    x = np.stack([0.5 * np.sin(2 * np.pi * (220 + 110 * c) * t) for c in range(ch)], axis=1)
    x[0] = 1.0  # full scale positive
    x[1] = -1.0  # full scale negative
    return x[:, 0] if ch == 1 else x


@pytest.mark.parametrize("bits,tol", [(16, 1.0 / 32768), (24, 1.0 / (1 << 23))])
@pytest.mark.parametrize("ch", [1, 2])
def test_pcm_round_trip(tmp_path, bits, tol, ch):
    x = _signal(4800, ch)
    p = tmp_path / f"t{bits}_{ch}.wav"
    write_wav(p, x, SR, bits=bits)
    with wave.open(str(p)) as w:  # a standard file
        assert (w.getsampwidth(), w.getnchannels(), w.getframerate()) == (bits // 8, ch, SR)
    y, sr = read_wav(p)
    assert sr == SR and y.dtype == np.float32 and y.shape == x.shape
    assert np.max(np.abs(y - x)) <= tol


@pytest.mark.parametrize("ch", [1, 3])
def test_float_round_trip(tmp_path, ch):
    x = _signal(4801, ch) * 0.9  # odd length
    p = tmp_path / "f.wav"
    write_wav(p, x, SR, float_format=True)
    y, sr = read_wav(p)
    assert sr == SR and y.shape == x.shape
    assert np.array_equal(y, x.astype(np.float32))


def test_write_clips_and_rejects_bad_input(tmp_path):
    p = tmp_path / "c.wav"
    write_wav(p, np.array([2.0, -2.0, np.nan]), 16000)
    y, _ = read_wav(p)
    assert y[0] == pytest.approx(32767 / 32768) and y[1] == -1.0 and y[2] == 0.0
    with pytest.raises(AudioIOError):
        write_wav(p, np.zeros(10), 16000, bits=12)
    with pytest.raises(AudioIOError):
        write_wav(p, np.zeros((2, 2, 2)), 16000)
    (tmp_path / "junk.wav").write_bytes(b"not a wav file at all")
    with pytest.raises(AudioIOError):
        read_wav(tmp_path / "junk.wav")


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                  reason="ffmpeg not installed")


@needs_ffmpeg
def test_decode_resamples_downmixes_and_seeks(tmp_path):
    n = SR * 2
    t = np.arange(n) / SR
    left = 0.5 * np.sin(2 * np.pi * 440 * t)
    right = 0.25 * np.sin(2 * np.pi * 440 * t)
    src = tmp_path / "src.wav"
    write_wav(src, np.stack([left, right], 1), SR, bits=24)

    y = decode(src)  # mono, 16 kHz
    assert y.dtype == np.float32 and y.ndim == 1
    assert abs(y.size - 2 * 16000) <= 2
    rms = np.sqrt(np.mean(y[1000:-1000] ** 2))
    assert rms == pytest.approx(0.375 / np.sqrt(2), rel=0.02)  # channel average

    st = decode(src, sr=SR, mono=False)
    assert st.shape == (n, 2)
    assert np.max(np.abs(st - np.stack([left, right], 1))) < 1e-4

    mono_src = tmp_path / "mono.wav"
    write_wav(mono_src, left, SR)
    assert decode(mono_src, sr=SR, mono=False).shape == (n, 1)
    assert decode(mono_src, sr=SR).shape == (n,)

    part = decode(src, sr=SR, mono=False, start=0.5, duration=0.25)
    assert part.shape == (SR // 4, 2)
    k = SR // 2
    assert np.max(np.abs(part[:, 0] - left[k: k + SR // 4])) < 1e-4


@needs_ffmpeg
def test_decode_video_container(tmp_path):
    """Audio from a video file (the app's real input)."""
    src = tmp_path / "clip.mp4"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1",
           "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=48000:duration=1",
           "-shortest", "-c:v", "libx264", "-c:a", "aac", "-y", str(src)]
    if subprocess.run(cmd, capture_output=True).returncode != 0:
        pytest.skip("ffmpeg cannot encode h264/aac here")
    y = decode(src, sr=16000)
    assert y.ndim == 1 and 15000 <= y.size <= 17500
    spec = np.abs(np.fft.rfft(y[2000:14000]))
    freqs = np.fft.rfftfreq(12000, 1 / 16000)
    assert abs(freqs[np.argmax(spec)] - 1000) < 5


def test_decode_errors(tmp_path):
    with pytest.raises(AudioIOError):
        decode(tmp_path / "missing.wav")
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"garbage" * 10)
    if shutil.which("ffmpeg"):
        with pytest.raises(AudioIOError):
            decode(bad)
