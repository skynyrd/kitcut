"""Time zero of kitcut's sound files: sample 0 is the first video frame.

Test media: a 30 fps picture whose frame 15 (0.5 s after the first frame) is
white, and a sound with a tone burst ("click") built to sound on that frame,
muxed so that the sound stream starts later or earlier than the picture
(``-itsoffset`` on either input: MP4/MOV edit lists, shifted Matroska and
MPEG-TS timestamps), with and without AAC encoder priming.

The truth for "where a player plays the click" is the container's own
presentation timeline: every decoded audio frame and every decoded video
frame carries a presentation timestamp, after the container's timing
metadata (edit lists, stream start times, priming marked for skipping) has
been applied, and players schedule sound and picture by exactly these
timestamps. So: decode the sound at its own rate without any processing,
check that this is exactly the sequence of decoded frames (sample counts
add up), find the click's sample, and give it the timestamp of the frame it
is in plus its place inside that frame; subtract the timestamp of the first
decoded video frame. This uses per-frame timestamps of decoded frames, not the
stream start times or packet timestamps the implementation measures, and
does not assume where any decoder output starts. The tests assert this
property, not numbers of one ffmpeg version: the click lands where the
container says, within one 16 kHz sample (62.5 us), in both extractions.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from app import ffmpeg_utils
from app.engine.audio_io import START_TOL_S, media_start, read_wav, write_wav
from app.engine.render import ensure_render_wav

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="ffmpeg not installed")

FPS = 30
MARK = 15            # the white frame
MARK_S = MARK / FPS  # 0.5 s after the first frame
TOL = 1.0 / 16000    # one 16 kHz sample


def burst(t: np.ndarray, f: float = 2000.0) -> np.ndarray:
    return np.exp(-0.5 * (t / 0.0008) ** 2) * np.cos(2 * np.pi * f * t)


def find_clicks(y: np.ndarray, sr: int, f: float = 2000.0) -> list[float]:
    """Centres (s) of the bursts in y: complex matched filter (the envelope,
    so it cannot slip by a carrier period), parabolic peak."""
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


def run(*args: str) -> None:
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], capture_output=True, text=True)
    if r.returncode:
        pytest.skip(f"ffmpeg cannot build this test file here: {r.stderr[-300:]}")


def probe_json(*args: str) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", *args, "-of", "json"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# --------------------------------------------------------------------------
# media
# --------------------------------------------------------------------------
def picture(d: Path) -> Path:
    p = d / "picture.mp4"
    if not p.exists():
        run("-f", "lavfi", "-i", f"color=c=black:s=64x64:r={FPS}:d=3",
            "-vf", f"drawbox=c=white:t=fill:enable='eq(n,{MARK})'", "-c:v", "libx264", str(p))
    return p


def sound(d: Path, name: str, click_s: float, *, sr: int = 48000, ch: int = 1, f: float = 2000.0,
          dur: float = 3.0) -> Path:
    """A sound whose own time click_s carries the burst (plus faint noise, so
    no part of it is digital silence)."""
    t = np.arange(int(dur * sr)) / sr
    x = 0.5 * burst(t - click_s, f) + 0.001 * np.random.default_rng(0).standard_normal(t.size)
    p = d / f"{name}.wav"
    write_wav(p, np.stack([x] * ch, axis=1) if ch > 1 else x, sr, bits=16)
    return p


def mux(d: Path, name: str, ext: str, *, audio_late: float = 0.0, video_late: float = 0.0,
        acodec: str = "aac", sr: int = 48000, extra: tuple[str, ...] = ()) -> Path:
    """Picture + sound in a container; the sound stream starts audio_late
    seconds after the picture (negative: before), or the picture starts
    video_late seconds after the sound. The click is meant to sound on the
    white frame."""
    click = MARK_S - audio_late + video_late
    a = sound(d, f"{name}_snd", click, sr=sr)
    out = d / f"{name}.{ext}"
    v_in = (["-itsoffset", str(video_late)] if video_late else []) + ["-i", str(picture(d))]
    a_in = (["-itsoffset", str(audio_late)] if audio_late else []) + ["-i", str(a)]
    run(*v_in, *a_in, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", acodec, *extra, str(out))
    return out


# --------------------------------------------------------------------------
# the truth: the container's presentation timeline
# --------------------------------------------------------------------------
def first_video_frame_s(src: Path) -> tuple[Fraction, Fraction]:
    """(timestamp of the first decoded video frame, of the white one), s."""
    info = probe_json("-select_streams", "v:0", "-show_entries", "stream=time_base", str(src))
    tb = Fraction(info["streams"][0]["time_base"])
    frames = probe_json("-select_streams", "v:0", "-show_entries", "frame=best_effort_timestamp",
                        str(src))["frames"]
    ts = sorted(int(f["best_effort_timestamp"]) * tb for f in frames)
    return ts[0], ts[MARK]


def click_container_s(src: Path, stream: int, f: float = 2000.0) -> list[Fraction]:
    """Container time of every click of audio stream ``stream``: the first
    decoded frame's timestamp plus the click's sample index over the rate, as
    a player plays decoded sound back to back from its first timestamp. Every
    later frame's own timestamp must agree with that to within the
    container's timestamp step and 1 ms (Matroska keeps whole milliseconds),
    i.e. there are no gaps for a player to resync on."""
    info = probe_json("-select_streams", str(stream), "-show_entries", "stream=time_base,sample_rate", str(src))
    tb, sr = Fraction(info["streams"][0]["time_base"]), int(info["streams"][0]["sample_rate"])
    frames = probe_json("-select_streams", str(stream), "-show_entries", "frame=best_effort_timestamp,nb_samples",
                        str(src))["frames"]
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-map", f"0:{stream}",
                        "-ac", "1", "-c:a", "pcm_f32le", "-f", "f32le", "-"], capture_output=True)
    y = np.frombuffer(r.stdout, "<f4")
    counts = [int(fr["nb_samples"]) for fr in frames]
    assert y.size == sum(counts)  # the plain decode is exactly the decoded frames, in order
    t0 = int(frames[0]["best_effort_timestamp"]) * tb
    starts = np.cumsum([0] + counts)
    for fr, n in zip(frames, starts):
        assert abs(int(fr["best_effort_timestamp"]) * tb - (t0 + Fraction(int(n), sr))) <= tb + Fraction(1, 1000)
    return [t0 + Fraction(c * sr) / sr for c in find_clicks(y, sr, f)]


def truth(src: Path, stream: int, f: float = 2000.0) -> list[float]:
    """Where a player plays the clicks, seconds after the first video frame."""
    v0, _ = first_video_frame_s(src)
    return [float(c - v0) for c in click_container_s(src, stream, f)]


def old_analysis(src: Path, dst: Path) -> Path:
    """The analysis extraction as it was before time zero was fixed."""
    subprocess.run(["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                    str(dst)], capture_output=True, check=True)
    return dst


def old_render(src: Path, dst: Path, codec: str = "pcm_s16le") -> Path:
    """The render extraction as it was before time zero was fixed."""
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-vn", "-ar", "48000",
                    "-c:a", codec, "-rf64", "auto", "-f", "wav", str(dst)], capture_output=True, check=True)
    return dst


def chosen_stream(src: Path) -> int:
    """The audio stream ffmpeg picks by itself (from its own report)."""
    r = subprocess.run(["ffmpeg", "-nostdin", "-i", str(src), "-vn", "-t", "0.1", "-f", "null", "-"],
                       capture_output=True, text=True)
    return int(re.search(r"Stream #0:(\d+)\S* -> #0:0", r.stderr).group(1))


def extract_both(src: Path, d: Path, tag: str) -> tuple[list[float], list[float]]:
    a16 = ffmpeg_utils.extract_audio(src, d / f"{tag}.analysis.wav")
    r48 = ensure_render_wav(src, d / f"{tag}.render.wav")
    y16, sr16 = read_wav(a16)
    y48, sr48 = read_wav(r48)
    assert (sr16, sr48) == (16000, 48000)
    return find_clicks(y16, sr16), find_clicks(y48, sr48)


# --------------------------------------------------------------------------
# where the click lands
# --------------------------------------------------------------------------
CASES = {
    # name: (extension, mux options)
    "mp4 AAC, sound 0.4 s late": ("mp4", dict(audio_late=0.4)),
    "mp4 AAC, sound 0.3 s early": ("mp4", dict(audio_late=-0.3)),
    "mp4 AAC, picture 0.4 s late": ("mp4", dict(video_late=0.4)),
    "mov PCM, sound 0.4 s late": ("mov", dict(audio_late=0.4, acodec="pcm_s16le")),
    "mov PCM, sound 0.3 s early": ("mov", dict(audio_late=-0.3, acodec="pcm_s16le")),
    "mov AAC 44.1k, picture 0.25 s late": ("mov", dict(video_late=0.25, sr=44100)),
    "mkv AAC, together (priming before 0)": ("mkv", dict()),
    "mkv AAC, sound 0.4 s late": ("mkv", dict(audio_late=0.4)),
    "mkv AAC, sound 0.3 s early": ("mkv", dict(audio_late=-0.3)),
    "mkv PCM, sound 0.3 s early": ("mkv", dict(audio_late=-0.3, acodec="pcm_s16le")),
    "MPEG-TS AAC, both start late, sound 0.2 s later": ("ts", dict(audio_late=0.2)),
    # a long skipped stretch in front of the sound (an edit list trims the first second) plus a real offset
    "mp4 AAC, sound 1 s early, picture 0.4 s late": ("mp4", dict(audio_late=-1.0, video_late=0.4)),
    "mov PCM, sound 1 s early, picture 0.4 s late": ("mov", dict(audio_late=-1.0, video_late=0.4, acodec="pcm_s16le")),
}


@pytest.fixture(scope="module")
def media(tmp_path_factory) -> tuple[Path, dict[str, Path]]:
    d = tmp_path_factory.mktemp("timezero")
    return d, {name: mux(d, f"c{i}", ext, **opts) for i, (name, (ext, opts)) in enumerate(CASES.items())}


@pytest.mark.parametrize("name", list(CASES))
def test_click_lands_where_the_container_plays_it(media, name):
    d, files = media
    src = files[name]
    k = chosen_stream(src)
    (expected,) = truth(src, k)
    # the media are what they claim: the container plays the click on the white frame
    v0, mark = first_video_frame_s(src)
    assert mark - v0 == Fraction(MARK, FPS)
    assert abs(expected - MARK_S) <= 0.0015, expected  # within the containers' timestamp rounding
    c16, c48 = extract_both(src, d, f"case{list(CASES).index(name)}")
    assert len(c16) == len(c48) == 1
    assert abs(c16[0] - expected) <= TOL, (c16, expected)
    assert abs(c48[0] - expected) <= TOL, (c48, expected)
    assert abs(c16[0] - c48[0]) <= TOL


# --------------------------------------------------------------------------
# the preview proxy has the same time zero
# --------------------------------------------------------------------------
def frame_levels(src: Path) -> np.ndarray:
    """Mean brightness of every decoded video frame, in the order shown."""
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-map", "0:v:0", "-fps_mode",
                        "passthrough", "-vf", "scale=8:8", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                       capture_output=True)
    assert r.returncode == 0, r.stderr
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, 64).mean(axis=1)


def old_proxy(src: Path, dst: Path) -> Path:
    """The proxy as it was built before its time zero was fixed."""
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
                    "-dn", "-write_tmcd", "0", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-movflags", "+faststart", str(dst)], capture_output=True, check=True)
    return dst


@pytest.mark.parametrize("name", list(CASES))
def test_a_proxy_shows_every_frame_at_its_own_time_and_plays_the_click_on_the_white_one(media, name):
    """Second `t` of a clip is second `t` of its proxy: the original's frames
    one for one with the first at time zero, the sound lined up with them."""
    d, files = media
    src = files[name]
    proxy = ffmpeg_utils.build_proxy(src, d / f"proxy{list(CASES).index(name)}.mp4", height=72)
    assert ffmpeg_utils.proxy_is_exact(proxy)
    was, now = frame_levels(src), frame_levels(proxy)
    assert now.size == was.size  # no frame repeated to fill a gap, none dropped
    assert int(np.argmax(now)) == int(np.argmax(was)) == MARK
    assert now[MARK] > 200 and np.delete(now, MARK).max() < 60
    assert first_video_frame_s(proxy) == (0, Fraction(MARK, FPS))
    (expected,) = truth(src, chosen_stream(src))
    (got,) = truth(proxy, chosen_stream(proxy))
    assert abs(got - expected) <= TOL, (got, expected)
    st = media_start(proxy)
    assert st.video_s == 0 and abs(st.offset_s) < START_TOL_S  # both start at zero


def test_a_proxy_built_the_old_way_is_told_apart(media):
    """What the mark is for: built the old way from an original whose picture
    starts after its sound, a proxy begins with repeated frames, so every
    frame is late."""
    d, files = media
    src = files["mp4 AAC, picture 0.4 s late"]
    old = old_proxy(src, d / "old_proxy.mp4")
    assert not ffmpeg_utils.proxy_is_exact(old)
    assert int(np.argmax(frame_levels(old))) == MARK + round(0.4 * FPS)
    assert not ffmpeg_utils.proxy_is_exact(src)  # nor is any other file


def test_a_proxy_of_a_silent_film_and_of_several_sound_streams(tmp_path):
    """No sound: the picture alone, from time zero. Two sound streams: the one
    kitcut analyses (the one ffmpeg chooses), lined up by its own start."""
    silent = tmp_path / "silent.mp4"
    run("-itsoffset", "0.3", "-i", str(picture(tmp_path)), "-c", "copy", str(silent))
    proxy = ffmpeg_utils.build_proxy(silent, tmp_path / "silent_proxy.mp4", height=72)
    assert ffmpeg_utils.proxy_is_exact(proxy)
    assert first_video_frame_s(proxy) == (0, Fraction(MARK, FPS))
    assert media_start(proxy).audio_stream is None

    a1 = sound(tmp_path, "s1", MARK_S)
    a2 = sound(tmp_path, "s2", 1.0 - 0.3, ch=2)  # container time 1.0
    two = tmp_path / "two.mp4"
    run("-i", str(picture(tmp_path)), "-i", str(a1), "-itsoffset", "0.3", "-i", str(a2),
        "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "copy", "-c:a", "aac",
        "-disposition:a:0", "0", "-disposition:a:1", "default", str(two))
    assert chosen_stream(two) == 2
    proxy = ffmpeg_utils.build_proxy(two, tmp_path / "two_proxy.mp4", height=72)
    info = probe_json("-show_entries", "stream=codec_type,channels", str(proxy))
    assert [(st["codec_type"], st.get("channels")) for st in info["streams"]] == [("video", None), ("audio", 2)]
    (expected,) = truth(two, 2)
    (got,) = truth(proxy, chosen_stream(proxy))
    assert abs(expected - 1.0) <= 0.0015 and abs(got - expected) <= TOL


def test_a_proxy_is_still_built_when_the_starts_cannot_be_measured(tmp_path, monkeypatch):
    """Then it is the plain proxy kitcut always built, without the mark."""
    from app.engine import audio_io
    src = mux(tmp_path, "late", "mp4", video_late=0.4)

    def broken(args):
        raise audio_io.AudioIOError("ffprobe: cannot read this")

    monkeypatch.setattr(audio_io, "_ffprobe", broken)
    proxy = ffmpeg_utils.build_proxy(src, tmp_path / "proxy.mp4", height=72)
    monkeypatch.undo()
    assert proxy.exists() and not ffmpeg_utils.proxy_is_exact(proxy)
    assert frame_levels(proxy).size >= frame_levels(src).size


@pytest.mark.parametrize("ext,acodec", [("mp4", "aac"), ("mov", "aac"), ("mov", "pcm_s16le")])
def test_ordinary_files_come_out_byte_for_byte_as_before(tmp_path, ext, acodec):
    """Sound and picture starting together: both extractions are exactly
    what the plain commands made before."""
    src = mux(tmp_path, "plain", ext, acodec=acodec)
    st = media_start(src)
    assert st.video_s is not None and abs(st.offset_s) < START_TOL_S
    new = ffmpeg_utils.extract_audio(src, tmp_path / "new16.wav")
    assert new.read_bytes() == old_analysis(src, tmp_path / "old16.wav").read_bytes()
    new = ensure_render_wav(src, tmp_path / "new48.wav")
    assert new.read_bytes() == old_render(src, tmp_path / "old48.wav").read_bytes()


def test_audio_only_files_keep_the_first_audio_sample_as_zero(tmp_path):
    """No video (raw AAC with its priming, an mp3 with cover art): exactly
    as before."""
    wav = sound(tmp_path, "s", 0.5)
    adts = tmp_path / "a.aac"
    run("-i", str(wav), "-c:a", "aac", str(adts))
    cover = tmp_path / "cover.png"
    run("-f", "lavfi", "-i", "color=c=red:s=32x32:d=0.04", "-frames:v", "1", str(cover))
    mp3 = tmp_path / "a.mp3"
    run("-i", str(wav), "-i", str(cover), "-map", "0:a", "-map", "1:v", "-c:a", "libmp3lame", "-c:v", "png",
        "-disposition:v:0", "attached_pic", str(mp3))
    m4a_late = tmp_path / "late.m4a"
    run("-itsoffset", "0.3", "-i", str(wav), "-c:a", "aac", str(m4a_late))
    for src in (adts, mp3, m4a_late):
        st = media_start(src)
        assert st.video_s is None, src
        new = ffmpeg_utils.extract_audio(src, tmp_path / "n16.wav")
        assert new.read_bytes() == old_analysis(src, tmp_path / "o16.wav").read_bytes(), src
        new = ensure_render_wav(src, tmp_path / f"n48_{src.suffix}.wav")
        assert new.read_bytes() == old_render(src, tmp_path / "o48.wav").read_bytes(), src


@pytest.mark.parametrize("default_on", [1, 2])
def test_several_audio_streams_use_the_stream_ffmpeg_chooses(tmp_path, default_on):
    """Two sound streams starting at different times, with their clicks at
    different moments (mono, starting with the picture, click on the white
    frame; stereo, starting 0.3 s late, click 1 s after the first frame).
    The stream ffmpeg picks by itself (here: the one marked default) is the
    one decoded, and its own start is the one corrected."""
    a1 = sound(tmp_path, "s1", MARK_S)
    a2 = sound(tmp_path, "s2", 1.0 - 0.3, ch=2)  # container time 1.0
    src = tmp_path / f"two{default_on}.mp4"
    run("-i", str(picture(tmp_path)), "-i", str(a1), "-itsoffset", "0.3", "-i", str(a2),
        "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "copy", "-c:a", "aac",
        "-disposition:a:0", "default" if default_on == 1 else "0",
        "-disposition:a:1", "default" if default_on == 2 else "0", str(src))
    k = chosen_stream(src)
    assert k == default_on
    assert media_start(src).audio_stream == k  # the fallback rule, used if ffmpeg's report cannot be read
    st = media_start(src, k)
    a16 = ffmpeg_utils.extract_audio(src, tmp_path / "a16.wav")
    y16, _ = read_wav(a16)
    (expected,) = truth(src, k)
    assert abs(expected - (MARK_S if k == 1 else 1.0)) <= 0.0015  # the click of the chosen stream
    (got,) = find_clicks(y16, 16000)
    assert abs(got - expected) <= TOL
    if k == 1:
        assert abs(st.offset_s) < START_TOL_S  # nothing to correct: byte for byte as before
        assert a16.read_bytes() == old_analysis(src, tmp_path / "o16.wav").read_bytes()
    else:
        assert float(st.offset_s) > 0.25


def test_the_start_is_found_behind_any_number_of_skipped_packets(tmp_path):
    """The first second of the sound is trimmed by an edit list: more skipped
    packets than the first look reads. The start is still measured."""
    src = mux(tmp_path, "trim", "mp4", audio_late=-1.0, video_late=0.4)
    st = media_start(src)
    assert st.audio_s is not None and st.video_s is not None
    assert abs(float(st.offset_s) + 0.4) < 0.002


def test_when_the_starts_cannot_be_measured_the_sound_is_kept_as_decoded(tmp_path, monkeypatch, caplog):
    """ffprobe failing on a file ffmpeg decodes must not fail the import:
    the plain decode is kept (what kitcut always made) and the log says so."""
    from app.engine import audio_io
    src = mux(tmp_path, "late", "mov", audio_late=0.4, acodec="pcm_s16le")

    def broken(args):
        raise audio_io.AudioIOError("ffprobe: cannot read this")

    monkeypatch.setattr(audio_io, "_ffprobe", broken)
    with caplog.at_level("WARNING", logger="kitcut.audio_io"):
        new = ffmpeg_utils.extract_audio(src, tmp_path / "new16.wav")
    assert new.read_bytes() == old_analysis(src, tmp_path / "old16.wav").read_bytes()
    assert "could not measure" in caplog.text and "late.mov" in caplog.text


def test_a_missing_filter_option_fails_clearly(monkeypatch):
    """An ffmpeg whose atrim lacks start_sample is refused with a message
    that says what is missing (rather than producing misaligned audio)."""
    from app.engine import audio_io

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout="Unknown filter 'atrim'.\n", stderr="")

    monkeypatch.setattr(audio_io, "_checked_filters", False)
    monkeypatch.setattr(audio_io.subprocess, "run", fake_run)
    with pytest.raises(audio_io.AudioIOError, match="atrim.*start_sample"):
        audio_io._check_filters()


def test_a_trim_that_drops_the_wrong_number_of_samples_is_caught(tmp_path, monkeypatch):
    """The trimmed decode is checked against the plain one: if a filter
    dropped twice as many samples as asked (as a different reading of
    start_sample would), extraction fails instead of shifting every cut."""
    from app.engine import audio_io
    src = mux(tmp_path, "early", "mkv", audio_late=-0.3, acodec="pcm_s16le")
    assert media_start(src).offset_s < -0.25
    real_run = subprocess.run

    def doubled(cmd, **kw):
        cmd = [re.sub(r"start_sample=(\d+)", lambda m: f"start_sample={2 * int(m.group(1))}", c) for c in cmd]
        return real_run(cmd, **kw)

    monkeypatch.setattr(audio_io.subprocess, "run", doubled)
    with pytest.raises(audio_io.AudioIOError, match="first video frame"):
        audio_io.decode_from_first_frame(src, tmp_path / "x.wav", ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
    assert not list(tmp_path.glob(".x.wav.*"))  # no temporary file left behind
