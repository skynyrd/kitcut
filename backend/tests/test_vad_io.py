"""VAD input decoding: kitcut's own 16 kHz mono WAV is read without any decoder
library; anything else is left to the ffmpeg fallback."""
import wave

import numpy as np

from app import vad


def _write(path, sr=16000, channels=1, width=2, n=1600):
    data = (np.sin(np.arange(n * channels) / 7.0) * 12000).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(sr)
        w.writeframes(data.tobytes() if width == 2 else bytes(n * channels * width))
    return data


def test_reads_kitcut_extraction_directly(tmp_path):
    p = tmp_path / "audio.wav"
    data = _write(p)
    x = vad._read_wav_16k_mono(p)
    assert x is not None and x.dtype == np.float32 and len(x) == len(data)
    assert np.allclose(x, data.astype(np.float32) / 32768.0)


def test_other_formats_fall_through(tmp_path):
    assert vad._read_wav_16k_mono(_write_path(tmp_path, "sr.wav", sr=48000)) is None
    assert vad._read_wav_16k_mono(_write_path(tmp_path, "st.wav", channels=2)) is None
    assert vad._read_wav_16k_mono(_write_path(tmp_path, "w24.wav", width=3)) is None
    assert vad._read_wav_16k_mono(tmp_path / "missing.wav") is None
    junk = tmp_path / "junk.wav"
    junk.write_bytes(b"not a wav file")
    assert vad._read_wav_16k_mono(junk) is None


def _write_path(tmp_path, name, **kw):
    p = tmp_path / name
    _write(p, **kw)
    return p
