"""The Final Cut import kit (`tools/fcp_import_kit.py`).

* Its files write the very constructs and numbers the plan export writes for
  the same edit (so what the user reports about the kit holds for kitcut).
* End to end, with ffmpeg: the media, soundtrack and documents it makes are
  what it says, small, valid, and point at the media wherever it was put.
"""
from __future__ import annotations

import array
import importlib.util
import shutil
import subprocess
import sys
import wave
from fractions import Fraction
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET

import pytest

from app import fcpxml
from app import fcpxml_plan as FP
from app.models import Project, Reel
from tests.fcpxml_dtd import check_doc
from tests.test_fcpxml_plan import T, audio_range, make_plan, write_wav

KIT_PATH = Path(__file__).resolve().parents[2] / "tools" / "fcp_import_kit.py"


def load_kit():
    spec = importlib.util.spec_from_file_location("fcp_import_kit", KIT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kit = load_kit()
FPS = {"25": 25.0, "2997": 29.97}
FRAMES = {"25": 300, "2997": 360}


@pytest.fixture(autouse=True)
def stub_media(monkeypatch):
    monkeypatch.setattr(fcpxml.ffmpeg_utils, "start_timecode", lambda src: None)
    monkeypatch.setattr(fcpxml.ffmpeg_utils, "video_frame_count",
                        lambda src: FRAMES["2997" if "2997" in str(src) else "25"])
    monkeypatch.setattr(fcpxml, "_sfx_source", lambda: None)


def kit_media(tmp_path: Path) -> dict:
    out = {}
    for key, _label, fd in kit.RATES:
        snd = write_wav(tmp_path / f"soundtrack_{key}.wav", kit.timeline_length(fd), channels=1)
        out[key] = {"clip": tmp_path / f"clip_{key}.mov", "soundtrack": snd, "frames": FRAMES[key]}
    return out


def kit_projects(xml: str) -> dict[str, list[ET.Element]]:
    root = ET.fromstring(xml)
    return {p.find("sequence").get("format")[1:]: list(p.find(".//spine")) for p in root.iter("project")}


def export_like_kit(q: dict, key: str, media: dict) -> list[ET.Element]:
    """The plan export's spine for the kit's edit at rate `key`, with the
    options that correspond to question `q`."""
    fd = dict((k, f) for k, _l, f in kit.RATES)[key]
    clip = Project(id=f"clip_{key}", name=f"clip_{key}", source_filename="x.mov", duration=12.0,
                   width=640, height=360, fps=FPS[key], audio_rate=48000, language="tr")
    pieces = [(clip.id, v, n) for v, n in kit.pieces_for(fd)]
    xf = float(q.get("xfade", 0))
    d = float(q.get("delta", 0))
    plan = make_plan(pieces, {clip.id: fd}, deltas=[d, d], xfades=[xf, xf])
    opts = {"plain": dict(fades=False), "fades": dict(), "split": dict(split_edits=True),
            "rendered": dict(audio="rendered")}[q["kind"]]
    reel = Reel(id="r", name="r", clip_ids=[clip.id])
    out = FP.export_reel_from_plan(reel, [(clip, media[key]["clip"])], plan,
                                   FP.ExportOptions(transitions=False, version=q.get("version", "1.9"), **opts),
                                   soundtrack=media[key]["soundtrack"])
    check_doc(out.xml)
    assert out.warnings == []
    assert f'<fcpxml version="{q.get("version", "1.9")}">' in out.xml
    return list(ET.fromstring(out.xml).find(".//spine"))


TIME_ATTRS = ("offset", "start", "duration", "audioStart", "audioDuration")


def shape(el: ET.Element) -> tuple:
    """What Final Cut reads from a spine item, without names and ids."""
    times = tuple((a, T(el.get(a)) if el.get(a) else None) for a in TIME_ATTRS)
    other = tuple((a, el.get(a)) for a in ("tcFormat", "srcEnable", "lane", "format", "audioRole"))
    kids = []
    for c in el:
        if c.tag == "adjust-volume":
            kids.append(("adjust-volume", tuple((f.tag, f.get("type"), T(f.get("duration"))) for f in c.find("param"))))
        else:
            kids.append(shape(c))
    return (el.tag,) + times + other + tuple(kids)


@pytest.mark.parametrize("q", [q for q in kit.QUESTIONS if q["kind"] in ("plain", "fades", "rendered")
                               or q["file"].startswith("q4")], ids=lambda q: q["file"])
def test_kit_writes_what_the_export_writes(tmp_path, q):
    media = kit_media(tmp_path)
    xml = check_doc(kit.document(q, media))
    projects = kit_projects(xml)
    assert set(projects) == {"25", "2997"}
    for key, spine in projects.items():
        assert [shape(e) for e in spine] == [shape(e) for e in export_like_kit(q, key, media)]


def test_kit_split_edit_of_whole_frames(tmp_path):
    """Q3: the sound changes 2 frames before cut 1 and 2 frames after cut 2,
    with the same audioStart/audioDuration arithmetic as the export."""
    (q,) = [q for q in kit.QUESTIONS if q["file"].startswith("q3")]
    xml = check_doc(kit.document(q, kit_media(tmp_path)))
    for key, spine in kit_projects(xml).items():
        f = Fraction(*dict((k, fd) for k, _l, fd in kit.RATES)[key])
        e1, e2, e3 = spine
        cut1, cut2 = T(e2.get("offset")), T(e3.get("offset"))
        assert audio_range(e1) == (0, cut1 - 2 * f)
        assert audio_range(e2) == (cut1 - 2 * f, cut2 + 2 * f)
        assert audio_range(e3) == (cut2 + 2 * f, cut2 + T(e3.get("duration")))
        assert all(e.find("adjust-volume") is None for e in spine)


def test_kit_audio_only_transition(tmp_path):
    (q,) = [q for q in kit.QUESTIONS if q["kind"] == "audio_transition"]
    xml = check_doc(kit.document(q, kit_media(tmp_path)))
    for key, spine in kit_projects(xml).items():
        f = Fraction(*dict((k, fd) for k, _l, fd in kit.RATES)[key])
        assert [e.tag for e in spine] == ["asset-clip", "transition", "asset-clip", "transition", "asset-clip"]
        for i in (1, 3):
            tr = spine[i]
            assert [c.tag for c in tr] == ["filter-audio"]  # sound only
            assert T(tr.get("offset")) == T(spine[i + 1].get("offset")) - 3 * f
            assert T(tr.get("duration")) == 6 * f
    assert 'uid="FFAudioTransition"' in xml


def test_kit_soundtrack_is_the_planned_sound():
    """The rendered soundtrack is as long as the timeline, and every click sits
    where its source second plays on the timeline."""
    for key, _label, fd in kit.RATES:
        f = Fraction(*fd)
        pcm = kit.soundtrack_audio(fd, Fraction(1, 100))
        assert abs(Fraction(len(pcm), 48000) - kit.timeline_length(fd)) <= Fraction(1, 96000)
        pos, expect = Fraction(0), []
        for v, n in kit.pieces_for(fd):
            src0 = v * f
            for k in range(12):
                if src0 <= k < src0 + n * f:
                    expect.append(-(-(pos + k - src0) * 48000 // 1))  # ceil
            pos += n * f
        clicks = [j for j in range(len(pcm)) if pcm[j] > 20000]
        assert clicks == expect, key


ffmpeg_missing = shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None


@pytest.mark.skipif(ffmpeg_missing, reason="needs ffmpeg and ffprobe")
def test_kit_end_to_end(tmp_path):
    out = tmp_path / "kitcut fcp test şğ"  # spaces and Turkish letters in the path
    r = subprocess.run([sys.executable, str(KIT_PATH), "--out", str(out)], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr
    names = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert names == sorted(
        ["README.txt", "media/clip_25.mov", "media/clip_2997.mov", "media/soundtrack_25.wav",
         "media/soundtrack_2997.wav"] + [q["file"] + ".fcpxml" for q in kit.QUESTIONS])
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    assert total < 8_000_000, total

    for q in kit.QUESTIONS:
        xml = check_doc((out / (q["file"] + ".fcpxml")).read_text(encoding="utf-8"))
        root = ET.fromstring(xml)
        assert root.get("version") == q.get("version", "1.9")
        for rep in root.iter("media-rep"):
            src = rep.get("src")
            assert src.startswith("file:///") and Path(unquote(src[len("file://"):])).is_file()
        for a in root.iter("asset"):
            if a.get("hasVideo"):  # declared length = the true video frame count
                key = a.get("id")[1:]
                n = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                    "stream=nb_frames", "-of", "default=nw=1:nk=1",
                                    str(out / "media" / f"clip_{key}.mov")],
                                   capture_output=True, text=True).stdout.strip()
                fd = dict((k, f) for k, _l, f in kit.RATES)[key]
                assert T(a.get("duration")) == int(n) * Fraction(*fd)

    readme = (out / "README.txt").read_text(encoding="utf-8")
    assert "Answer sheet" in readme and all(q["file"] in readme for q in kit.QUESTIONS)

    for key, _label, fd in kit.RATES:
        # the clip's sound arrives bit-exact: a click on every whole second
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out / "media" / f"clip_{key}.mov"),
                              "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-"],
                             capture_output=True).stdout
        pcm = array.array("h", raw)
        if sys.byteorder != "little":
            pcm.byteswap()
        assert pcm == kit.clip_audio()
        assert [j for j in range(len(pcm)) if pcm[j] > 20000] == [k * 48000 for k in range(12)]
        with wave.open(str(out / "media" / f"soundtrack_{key}.wav")) as w:
            assert (w.getframerate(), w.getnchannels()) == (48000, 1)
            assert abs(Fraction(w.getnframes(), 48000) - kit.timeline_length(fd)) <= Fraction(1, 96000)
