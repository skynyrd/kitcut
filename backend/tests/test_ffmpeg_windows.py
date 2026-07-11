"""Windowed reel-audio concat (phase 21). Uses the real ffmpeg binary (these
tests are what guarantee the atrim graph is right); skipped when absent."""
import shutil

import pytest

from app import ffmpeg_utils

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg not installed",
)


def test_concat_audio_slices_windows(tmp_path):
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    ffmpeg_utils.silent_audio(a, 2.0)
    ffmpeg_utils.silent_audio(b, 3.0)
    out = tmp_path / "out.wav"
    # a sliced to [0.5, 1.5] (1s) + b full (3s) → 4s
    ffmpeg_utils.concat_audio([a, b], out, windows=[(0.5, 1.5), (0.0, None)])
    meta = ffmpeg_utils.probe(out)
    assert abs(meta["duration"] - 4.0) < 0.05


def test_concat_audio_trivial_windows_uses_plain_concat(tmp_path):
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    ffmpeg_utils.silent_audio(a, 1.0)
    ffmpeg_utils.silent_audio(b, 1.0)
    out = tmp_path / "out.wav"
    ffmpeg_utils.concat_audio([a, b], out, windows=[(0.0, None), (0.0, None)])
    meta = ffmpeg_utils.probe(out)
    assert abs(meta["duration"] - 2.0) < 0.05
