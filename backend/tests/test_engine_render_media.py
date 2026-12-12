"""ensure_render_wav: decoding clips for the renderer, and "time zero".

The plan's source seconds are measured on the analysis audio
(``ffmpeg_utils.extract_audio``: 16 kHz mono). The render WAV must have the
same sample 0. Test media are built with ffmpeg so that the audio stream
starts late or early against the container/video (``-itsoffset``: an MP4/MOV
edit list or shifted Matroska timestamps) or carries AAC encoder priming,
with tone bursts ("clicks") at known stream times; the bursts are located in
both extractions by matched filtering with sub-sample interpolation.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from app import ffmpeg_utils
from app.engine.audio_io import AudioIOError, WavReader, read_wav, wav_info, write_wav
from app.engine.render import WavSource, ensure_render_wav

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="ffmpeg not installed")

CLICKS_S = (0.75, 1.5, 2.25)  # burst centres, seconds of the audio stream's own time


def burst(t: np.ndarray) -> np.ndarray:
    """A 2 kHz tone burst with a 0.8 ms Gaussian envelope (survives AAC and 16 kHz)."""
    return np.exp(-0.5 * (t / 0.0008) ** 2) * np.cos(2 * np.pi * 2000.0 * t)


def click_wav(path: Path, sr: int, bits: int = 24, ch: int = 1) -> Path:
    t = np.arange(int(3.0 * sr)) / sr
    x = sum(0.5 * burst(t - c) for c in CLICKS_S)
    write_wav(path, np.stack([x] * ch, axis=1) if ch > 1 else x, sr, bits=bits)
    return path


def find_clicks(y: np.ndarray, sr: int) -> list[float]:
    """Centres (s) of the bursts in y: matched filter, parabolic peak."""
    y = np.asarray(y, np.float64)
    if y.ndim == 2:
        y = y.mean(axis=1)
    k = np.arange(-int(0.005 * sr), int(0.005 * sr) + 1)
    c = np.correlate(y, burst(k / sr), mode="same")
    out, i, thr = [], 0, 0.5 * c.max()
    while i < c.size:
        if c[i] > thr:
            m = i + int(np.argmax(c[i: i + int(0.01 * sr)]))
            a, b, d = c[m - 1], c[m], c[m + 1]
            out.append((m + 0.5 * (a - d) / (a - 2 * b + d)) / sr)
            i = m + int(0.01 * sr)
        else:
            i += 1
    return out


def ffmpeg(*args: str) -> None:
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], capture_output=True, text=True)
    if r.returncode:
        pytest.skip(f"ffmpeg cannot build this test file here: {r.stderr[-300:]}")


def start_times(path: Path) -> dict[str, float]:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time",
                        "-of", "json", str(path)], capture_output=True, text=True)
    return {s["codec_type"]: float(s.get("start_time", "nan")) for s in json.loads(r.stdout)["streams"]}


@pytest.fixture(scope="module")
def media(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("timezero")
    a48 = click_wav(d / "clicks48.wav", 48000)
    a44 = click_wav(d / "clicks44.wav", 44100, bits=16, ch=2)
    vid = d / "v.mp4"
    ffmpeg("-f", "lavfi", "-i", "color=c=gray:s=64x64:r=30:d=3.5", "-c:v", "libx264", str(vid))
    files = {
        # name: (inputs, codecs, extension)
        "mp4 aac": (["-i", str(vid), "-i", str(a48)], ["-c:a", "aac", "-b:a", "192k"], "mp4"),
        "mp4 aac, audio 0.5 s late": (["-i", str(vid), "-itsoffset", "0.5", "-i", str(a48)],
                                      ["-c:a", "aac", "-b:a", "192k"], "mp4"),
        "mp4 aac, audio 0.25 s early": (["-i", str(vid), "-itsoffset", "-0.25", "-i", str(a48)],
                                        ["-c:a", "aac", "-b:a", "192k"], "mp4"),
        "mp4 aac 44.1k stereo, audio 0.3 s late": (["-i", str(vid), "-itsoffset", "0.3", "-i", str(a44)],
                                                   ["-c:a", "aac", "-b:a", "192k"], "mp4"),
        "mov pcm16, audio 0.5 s late": (["-i", str(vid), "-itsoffset", "0.5", "-i", str(a48)],
                                        ["-c:a", "pcm_s16le"], "mov"),
        "mov pcm24 44.1k, video 0.5 s late": (["-itsoffset", "0.5", "-i", str(vid), "-i", str(a44)],
                                              ["-c:a", "pcm_s24le"], "mov"),
        "mkv aac (priming at negative time)": (["-i", str(vid), "-i", str(a48)],
                                               ["-c:a", "aac", "-b:a", "192k"], "mkv"),
    }
    out = {}
    for i, (name, (inputs, codecs, ext)) in enumerate(files.items()):
        p = d / f"m{i}.{ext}"
        ffmpeg(*inputs, "-map", "0:v", "-map", "1:a", "-c:v", "copy", *codecs, str(p))
        out[name] = p
    m4a = d / "a.m4a"
    ffmpeg("-i", str(a48), "-c:a", "aac", "-b:a", "192k", str(m4a))
    out["m4a aac (audio only)"] = m4a
    return out


@pytest.mark.parametrize("name", [
    "mp4 aac", "mp4 aac, audio 0.5 s late", "mp4 aac, audio 0.25 s early", "mp4 aac 44.1k stereo, audio 0.3 s late",
    "mov pcm16, audio 0.5 s late", "mov pcm24 44.1k, video 0.5 s late", "mkv aac (priming at negative time)",
    "m4a aac (audio only)"])
def test_render_wav_has_the_analysis_audio_time_zero(media, tmp_path, name):
    """A click lands at the same time in the analysis extraction (16 kHz
    mono) and in the render WAV (48 kHz, all channels): within one 16 kHz
    sample (measured: within 0.01 of one)."""
    src = media[name]
    a16 = ffmpeg_utils.extract_audio(src, tmp_path / "analysis.wav")
    y16, sr16 = read_wav(a16)
    r48 = ensure_render_wav(src, tmp_path / "render.wav", sr=48000)
    with WavSource({"c": r48}) as ws:
        y48 = ws.read_samples("c", 0, ws.frames("c"))
        assert ws.sr == 48000
    c16, c48 = find_clicks(y16, sr16), find_clicks(y48, 48000)
    assert len(c16) == len(c48) == len(CLICKS_S), (c16, c48)
    for t16, t48 in zip(c16, c48):
        assert abs(t48 - t16) <= 1.0 / 16000, (name, c16, c48)
    assert abs(y48.shape[0] / 48000 - y16.shape[0] / sr16) <= 1.0 / 16000


def test_time_zero_is_the_first_audio_sample_not_the_video_start(media, tmp_path):
    """What plain extraction does (ffmpeg 6.1 measured; recorded here so a
    change of behaviour is noticed): sample 0 of both extractions is the
    first audio sample ffmpeg decodes, wherever the audio stream starts
    against the video. This test describes, it does not endorse: the app's
    picture positions count from the video's frame 0, so an audio stream that
    starts late (or a video that starts late) puts sound and picture out of
    sync by that offset everywhere in the app. Not corrected here."""
    # audio stream 0.5 s after the video: the click (container time 1.25 s,
    # video-relative 1.25 s) is found at stream time 0.75 s: offset dropped
    p = media["mov pcm16, audio 0.5 s late"]
    st = start_times(p)
    assert st["video"] == 0.0 and st["audio"] == pytest.approx(0.5)
    r = ensure_render_wav(p, tmp_path / "late.wav")
    assert find_clicks(read_wav(r)[0], 48000) == pytest.approx(list(CLICKS_S), abs=2e-5)
    # video 0.5 s after the audio: clicks at container time; against the
    # video's own frame 0 the sound is then 0.5 s early
    p = media["mov pcm24 44.1k, video 0.5 s late"]
    st = start_times(p)
    assert st["video"] == pytest.approx(0.5) and st["audio"] == 0.0
    r = ensure_render_wav(p, tmp_path / "vlate.wav")
    assert find_clicks(read_wav(r)[0], 48000) == pytest.approx(list(CLICKS_S), abs=2e-5)
    # audio starting 0.25 s before the container start: the part before 0 is
    # dropped and the rest is on container time
    p = media["mp4 aac, audio 0.25 s early"]
    r = ensure_render_wav(p, tmp_path / "early.wav")
    assert find_clicks(read_wav(r)[0], 48000) == pytest.approx([c - 0.25 for c in CLICKS_S], abs=2e-5)
    # AAC priming in Matroska (no edit list): the 1024 priming samples are
    # decoded as sound, so everything arrives 21.3 ms late
    p = media["mkv aac (priming at negative time)"]
    r = ensure_render_wav(p, tmp_path / "mkv.wav")
    assert find_clicks(read_wav(r)[0], 48000) == pytest.approx([c + 1024 / 48000 for c in CLICKS_S], abs=2e-5)


def test_ensure_render_wav_keeps_channels_and_depth_and_decodes_once(tmp_path):
    a44 = click_wav(tmp_path / "s24.wav", 44100, bits=24, ch=2)
    dst = tmp_path / "cache" / "r.wav"
    assert ensure_render_wav(a44, dst, sr=48000) == dst
    with WavReader(dst) as r:
        assert (r.sr, r.channels, r.bits, r.float_format) == (48000, 2, 24, False)
        assert abs(r.frames - 3 * 48000) <= 1
        x = r.read(0, r.frames)
    back, sr = read_wav(dst)  # ffmpeg's extensible header, read both ways alike
    assert sr == 48000 and np.array_equal(back, x)
    assert [p.name for p in dst.parent.iterdir()] == ["r.wav"]  # no temporary left behind

    st = dst.stat()
    ensure_render_wav(a44, dst, sr=48000)  # fresh: not decoded again
    assert dst.stat().st_mtime_ns == st.st_mtime_ns and dst.stat().st_ino == st.st_ino
    later = st.st_mtime_ns + 2_000_000_000
    os.utime(a44, ns=(later, later))  # the source changed
    ensure_render_wav(a44, dst, sr=48000)
    assert dst.stat().st_ino != st.st_ino or dst.stat().st_mtime_ns != st.st_mtime_ns
    ensure_render_wav(a44, dst, sr=44100)  # another rate asked for
    assert wav_info(dst).sr == 44100

    m16 = click_wav(tmp_path / "m16.wav", 48000, bits=16)
    ensure_render_wav(m16, tmp_path / "m16r.wav")
    with WavReader(tmp_path / "m16r.wav") as r:
        assert (r.channels, r.bits) == (1, 16)
        assert np.array_equal(r.read(0, r.frames)[:, 0], read_wav(m16)[0])  # 48k 16-bit: bit-exact copy

    f32 = tmp_path / "f.wav"
    write_wav(f32, 0.25 * np.ones((4800, 2)), 48000, float_format=True)
    ensure_render_wav(f32, tmp_path / "fr.wav")
    with WavReader(tmp_path / "fr.wav") as r:
        assert (r.channels, r.float_format) == (2, True)

    aac = tmp_path / "a.m4a"
    ffmpeg("-i", str(m16), "-c:a", "aac", str(aac))
    ensure_render_wav(aac, tmp_path / "ar.wav")
    with wave.open(str(tmp_path / "ar.wav")) as w:
        assert w.getsampwidth() == 2  # lossy source: 16-bit


def test_ensure_render_wav_errors(tmp_path):
    with pytest.raises(AudioIOError):
        ensure_render_wav(tmp_path / "missing.mp4", tmp_path / "x.wav")
    vid = tmp_path / "silent.mp4"
    ffmpeg("-f", "lavfi", "-i", "color=c=gray:s=64x64:r=30:d=0.5", "-c:v", "libx264", str(vid))
    with pytest.raises(AudioIOError):
        ensure_render_wav(vid, tmp_path / "x.wav")
    assert not (tmp_path / "x.wav").exists()
