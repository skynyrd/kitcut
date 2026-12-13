"""How many frames a clip has (`ffmpeg_utils.video_frame_count`).

Frame numbers count the frames a player shows, from the first one. A file
that was trimmed without re-encoding still holds the frames that were trimmed
away (an edit list hides them) and its own count includes them; the count
kitcut plans and exports with must not.
"""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import pytest

from app import fcpxml, ffmpeg_utils
from app.models import Project

FRAMES = 300  # 10 s at 30 fps
CUT_AT_S = 1.3  # not on a keyframe: the frames from the keyframe before it stay in the file, hidden


def run(*args: str) -> None:
    out = subprocess.run(["ffmpeg", "-v", "error", "-y", *args], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def probe(path: Path, *entries: str) -> str:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", *entries,
                          "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def own_count(path: Path) -> int:
    """What the file's video stream says about itself."""
    return int(probe(path, "-show_entries", "stream=nb_frames"))


def shown(path: Path) -> int:
    """The frames a decoder puts out: what a player shows."""
    return int(probe(path, "-count_frames", "-show_entries", "stream=nb_read_frames"))


def _atoms(buf: bytes, start: int, end: int):
    i = start
    while i + 8 <= end:
        size, kind = struct.unpack(">I4s", buf[i:i + 8])
        head = 8
        if size == 1:
            size, head = struct.unpack(">Q", buf[i + 8:i + 16])[0], 16
        elif size == 0:
            size = end - i
        yield kind, i + head, i + size
        i += size


def _child(buf: bytes, span: tuple[int, int], kind: bytes) -> tuple[int, int]:
    return next((a, b) for k, a, b in _atoms(buf, *span) if k == kind)


def end_edit_early(src: Path, dst: Path, keep: float) -> Path:
    """`src` with the edit of its video track ending early: only the first
    `keep` of what it showed is shown, every frame stays in the file (what
    trimming the end in QuickTime leaves behind)."""
    buf = bytearray(src.read_bytes())
    moov = _child(buf, (0, len(buf)), b"moov")
    for kind, a, b in _atoms(buf, *moov):
        if kind != b"trak":
            continue
        hdlr = _child(buf, _child(buf, (a, b), b"mdia"), b"hdlr")
        if bytes(buf[hdlr[0] + 8:hdlr[0] + 12]) != b"vide":
            continue
        elst = _child(buf, _child(buf, (a, b), b"edts"), b"elst")
        version, entries = buf[elst[0]], struct.unpack(">I", buf[elst[0] + 4:elst[0] + 8])[0]
        assert version == 0 and entries == 1  # one edit, 32-bit fields: what ffmpeg writes for a short file
        at = elst[0] + 8
        length = struct.unpack(">I", buf[at:at + 4])[0]
        buf[at:at + 4] = struct.pack(">I", int(length * keep))
        dst.write_bytes(buf)
        return dst
    raise AssertionError("no video track with an edit list")


@pytest.fixture(scope="module")
def films(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("frame_count")
    full = d / "full.mp4"
    run("-f", "lavfi", "-i", f"testsrc2=size=160x90:rate=30:duration={FRAMES // 30}",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={FRAMES // 30}",
        "-c:v", "libx264", "-preset", "ultrafast", "-g", "60", "-bf", "2", "-pix_fmt", "yuv420p",
        "-c:a", "aac", str(full))
    out = {"full": full}
    for name, args in {
        "start.mp4": ["-ss", str(CUT_AT_S), "-i", str(full), "-c", "copy"],
        "start.mov": ["-ss", str(CUT_AT_S), "-i", str(full), "-c", "copy"],
        "start_and_length.mp4": ["-ss", str(CUT_AT_S), "-t", "5", "-i", str(full), "-c", "copy"],
        # cut on the way out: the file starts later but hides nothing
        "written_from_later.mp4": ["-i", str(full), "-ss", str(CUT_AT_S), "-t", "5", "-c", "copy"],
        "silent.mp4": ["-i", str(full), "-an", "-c", "copy"],
        "full.mkv": ["-i", str(full), "-c", "copy"],
        "sound.m4a": ["-i", str(full), "-vn", "-c", "copy"],
    }.items():
        run(*args, str(d / name))
        out[name.replace(".mp4", "")] = d / name
    out["end"] = end_edit_early(full, d / "end.mp4", 0.7)
    out["both"] = end_edit_early(out["start"], d / "both.mp4", 0.6)
    out["end_inside_last_frame"] = end_edit_early(full, d / "end_inside.mp4", 0.9967)
    return out


@pytest.mark.parametrize("name", ["start", "start.mov", "start_and_length", "end", "both"])
def test_a_file_trimmed_without_re_encoding_counts_the_frames_it_shows(films, name):
    path = films[name]
    assert shown(path) < own_count(path)  # the file really holds frames it does not show
    assert ffmpeg_utils.video_frame_count(path) == shown(path)


def test_the_trimmed_files_show_what_was_asked_for(films):
    # (so that the test above measures what it says)
    first_shown = round(CUT_AT_S * 30)
    assert ffmpeg_utils.video_frame_count(films["start"]) == FRAMES - first_shown
    assert ffmpeg_utils.video_frame_count(films["end"]) == pytest.approx(FRAMES * 0.7, abs=1)


@pytest.mark.parametrize("name", ["full", "silent", "written_from_later", "end_inside_last_frame"])
def test_a_file_that_shows_all_its_frames_reports_its_own_count(films, name):
    path = films[name]
    assert ffmpeg_utils.video_frame_count(path) == own_count(path) == shown(path)


@pytest.mark.parametrize("name", ["full", "silent", "written_from_later"])
def test_an_ordinary_file_is_not_read_through(films, name, monkeypatch):
    def never(path):
        raise AssertionError("every packet of an ordinary file was read")

    monkeypatch.setattr(ffmpeg_utils, "_shown_packets", never)
    assert ffmpeg_utils.video_frame_count(films[name]) == own_count(films[name])


def test_no_count_when_the_file_has_none(films, tmp_path):
    assert ffmpeg_utils.video_frame_count(films["full.mkv"]) is None  # (the caller goes by the duration)
    assert ffmpeg_utils.video_frame_count(films["sound.m4a"]) is None
    assert ffmpeg_utils.video_frame_count(tmp_path / "not there.mp4") is None


def test_the_stream_count_stands_when_the_packets_cannot_be_counted(films, monkeypatch):
    monkeypatch.setattr(ffmpeg_utils, "_shown_packets", lambda path: None)
    assert ffmpeg_utils.video_frame_count(films["start"]) == own_count(films["start"])


def test_a_count_cached_before_hidden_frames_were_left_out_is_read_again(films):
    src = films["start"]
    st = src.stat()
    clip = Project(id="fc_a", name="A", source_filename=src.name, duration=8.7, width=160, height=90, fps=30.0,
                   audio_rate=48000, nb_frames=own_count(src), start_tc=None,
                   probe_fp=[int(st.st_size), int(st.st_mtime)])  # as stored by earlier versions
    assert fcpxml._probe_meta(clip, src) == (None, shown(src))
    assert clip.nb_frames == shown(src)
    assert clip.probe_fp == [int(st.st_size), int(st.st_mtime), fcpxml.PROBE_VERSION]


def test_a_count_read_this_way_is_kept(films, monkeypatch):
    src = films["start"]
    st = src.stat()
    clip = Project(id="fc_b", name="B", source_filename=src.name, duration=8.7, width=160, height=90, fps=30.0,
                   audio_rate=48000, nb_frames=123, start_tc="01:00:00:00",
                   probe_fp=[int(st.st_size), int(st.st_mtime), fcpxml.PROBE_VERSION])

    def never(path):
        raise AssertionError("the file was probed again")

    monkeypatch.setattr(ffmpeg_utils, "video_frame_count", never)
    monkeypatch.setattr(ffmpeg_utils, "start_timecode", never)
    assert fcpxml._probe_meta(clip, src) == ("01:00:00:00", 123)
