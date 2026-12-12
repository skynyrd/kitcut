"""A video without any sound stream (b-roll, a screen recording) is a normal
clip that happens to be silent: it is added, processed and exported like any
other clip, nothing listens for words in it, nothing cuts it automatically,
and wherever sound is made its sound is digital silence exactly as long as
its picture. A sound stream that is digital silence from start to end (a
camera with its microphone off) is treated the same way. A sound stream that
cannot be decoded is still an error, said in plain words.

Real files are made with ffmpeg (tiny pictures, synthetic speech from
tests/engine_synth.py); the recogniser and the speech detector are stand-ins
that know each talking clip's true words and record what they were asked."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import threading
import time
import wave
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import (cuts as cutlib, ffmpeg_utils, main as main_mod, pipeline, plan_api, planning, proofread_api,
                 shorts_api, sources, storage, subtitles_api)
from app.engine import audio_io
from app.engine.audio_io import write_wav
from app.models import CutParams, CutRegion, Project, ProjectStatus, Segment, Word
from tests.engine_synth import talk_scene
from tests.fcpxml_dtd import dtd_errors

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="ffmpeg not installed")

FPS = 25
SR = 48000


def ffmpeg(*args: str) -> None:
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]


def picture(rate: str, frames: int) -> list[str]:
    return ["-f", "lavfi", "-i", f"testsrc=s=64x36:r={rate}", "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]


@pytest.fixture(scope="module")
def shoot(tmp_path_factory):
    """TALK1/TALK2.mov: speech (48 kHz mono PCM) over a test picture at 25 fps;
    BROLL.mp4: 150 frames at 25 fps without any sound stream; NTSC.mp4: 157
    frames at 30000/1001 without sound; ZEROS.mov: 120 frames with a stereo
    sound stream of digital silence; BAD.mkv: a sound stream no decoder
    knows."""
    d = tmp_path_factory.mktemp("shoot")
    talks = {}
    for name, seed in (("TALK1.mov", 21), ("TALK2.mov", 22)):
        talk = talk_scene(seed, -60.0, n_words=12)
        speech = d / f"{name}.speech.wav"
        write_wav(speech, talk.scene.x.astype(np.float32), talk.scene.sr, bits=16)
        frames = int(talk.scene.x.size / talk.scene.sr * FPS)
        ffmpeg(*picture(str(FPS), frames)[:4], "-i", str(speech), *picture(str(FPS), frames)[4:],
               "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(d / name))
        talks[name] = talk
    ffmpeg(*picture(str(FPS), 150), str(d / "BROLL.mp4"))
    ffmpeg(*picture("30000/1001", 157), str(d / "NTSC.mp4"))
    ffmpeg(*picture(str(FPS), 120)[:4], "-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=stereo",
           *picture(str(FPS), 120)[4:], "-t", "4.8", "-c:a", "pcm_s16le", str(d / "ZEROS.mov"))
    ffmpeg(*picture(str(FPS), 100)[:4], "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={SR}",
           *picture(str(FPS), 100)[4:], "-t", "4", "-c:a", "pcm_s16le", str(d / "good.mkv"))
    data = (d / "good.mkv").read_bytes()
    k = data.index(b"A_PCM/INT/LIT")
    (d / "BAD.mkv").write_bytes(data[:k] + b"A_ZZZ/INT/LIT" + data[k + 13:])  # a codec nobody decodes
    return SimpleNamespace(dir=d, talks=talks)


# ---------------------------------------------------------------------------
# Extraction: the analysis sound of a picture without sound
# ---------------------------------------------------------------------------
class TestExtraction:
    @pytest.mark.parametrize("name, frames, rate", [("BROLL.mp4", 150, Fraction(25)),
                                                    ("NTSC.mp4", 157, Fraction(30000, 1001))])
    def test_no_sound_stream_is_silence_as_long_as_the_picture(self, shoot, tmp_path, name, frames, rate):
        src = shoot.dir / name
        assert ffmpeg_utils.probe(src)["audio_rate"] is None
        assert ffmpeg_utils.has_sound_stream(src) is False
        assert ffmpeg_utils.picture_length(src) == frames / rate
        out = ffmpeg_utils.extract_audio(src, tmp_path / "audio.wav")
        with wave.open(str(out)) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
            assert w.getnframes() == round(frames / rate * 16000)  # 96000 and 83817: to the nearest sample
            assert set(w.readframes(w.getnframes())) == {0}
        assert audio_io.is_digital_silence(out)
        assert [p.name for p in tmp_path.iterdir()] == ["audio.wav"]  # nothing half-written left

    def test_a_sound_stream_that_cannot_be_decoded_is_still_an_error(self, shoot, tmp_path):
        src = shoot.dir / "BAD.mkv"
        assert ffmpeg_utils.has_sound_stream(src) is True
        with pytest.raises(ffmpeg_utils.FFmpegError):
            ffmpeg_utils.extract_audio(src, tmp_path / "audio.wav")
        assert list(tmp_path.iterdir()) == []

    def test_ffmpegs_reason_is_the_line_that_says_what_went_wrong(self):
        err = ("ffmpeg version 6.1.1 Copyright (c) 2000-2023 the FFmpeg developers\n"
               "  configuration: --prefix=/usr\n"
               "[matroska,webm @ 0x55] Unknown/unsupported AVCodecID A_ZZZ/INT/LIT.\n"
               "Input #0, matroska,webm, from 'BAD.mkv':\n"
               "  Stream #0:1: Audio: none, 48000 Hz, 1 channels\n"
               "[aist#0:1/none @ 0x5569] Decoding requested, but no decoder found for: none\n"
               "[aost#0:0/pcm_s16le @ 0x55] Error initializing a simple filtergraph\n"
               "Error opening output file o.wav.\n"
               "Error opening output files: Invalid argument\n")
        assert ffmpeg_utils.ffmpeg_reason(err) == "Decoding requested, but no decoder found for: none"
        assert ffmpeg_utils.ffmpeg_reason("moov atom not found") == "moov atom not found"
        assert ffmpeg_utils.ffmpeg_reason("Conversion failed!") == "Conversion failed!"

    def test_what_is_silent_by_nature(self, shoot, tmp_path):
        p = Project(id="x", name="x", source_filename="s.mov", audio_rate=None)
        broll = ffmpeg_utils.extract_audio(shoot.dir / "BROLL.mp4", tmp_path / "broll.wav")
        assert sources.no_sound(p, broll) == "no_track"
        zeros = ffmpeg_utils.extract_audio(shoot.dir / "ZEROS.mov", tmp_path / "zeros.wav")
        p.audio_rate = SR
        assert sources.no_sound(p, zeros) == "silent_track"
        talk = ffmpeg_utils.extract_audio(shoot.dir / "TALK1.mov", tmp_path / "talk.wav")
        assert sources.no_sound(p, talk) is None
        # one step above silence anywhere, even in the very last sample, is sound
        x = np.zeros(200_000, dtype=np.float32)
        x[-1] = 1 / 32768
        write_wav(tmp_path / "last.wav", x, 16000, bits=16)
        assert sources.no_sound(p, tmp_path / "last.wav") is None
        write_wav(tmp_path / "float.wav", -0.0 * np.ones(1000, dtype=np.float32), 16000, float_format=True)
        assert sources.no_sound(p, tmp_path / "float.wav") == "silent_track"
        (tmp_path / "junk.wav").write_bytes(b"not a wav")
        assert sources.no_sound(p, tmp_path / "junk.wav") is None  # whatever reads it next says why


# ---------------------------------------------------------------------------
# Cuts: a clip silent by nature is kept whole
# ---------------------------------------------------------------------------
class TestKeptWhole:
    SETTINGS = [CutParams(), CutParams(mode="uniform"), CutParams(keep_nonspeech=False),
                CutParams(mode="uniform", keep_nonspeech=False, trim_edges=True, cut_dead_air=True)]

    @pytest.mark.parametrize("params", SETTINGS)
    def test_no_automatic_cut_under_any_settings(self, params):
        silent = Project(id="s", name="s", source_filename="s.mov", duration=6.0, no_sound="no_track")
        assert cutlib.recompute_auto(silent, [], params) == []
        cutlib.reconcile_cuts(silent, [], params)
        assert silent.cuts == [] and cutlib.project_kept(silent) == [(0.0, 6.0)]
        # a hand cut stays
        silent.cuts = [CutRegion(id="h", start=2.0, end=3.0, source="manual")]
        cutlib.reconcile_cuts(silent, cutlib.recompute_auto(silent, [], params), params)
        assert [(c.start, c.end) for c in silent.cuts] == [(2.0, 3.0)]

    def test_done_without_words(self):
        """Nothing is left to transcribe in a clip that was through the
        recogniser without a word found, in one that is silent by nature and
        in a library clip; a clip being transcribed again keeps showing the
        words it has."""
        def clip(status, words=False, **more):
            segs = [Segment(id=0, start=0.0, end=1.0, text="bir", words=[Word(text=" bir", start=0.0, end=1.0)])]
            return Project(id="x", name="X.mp4", source_filename="X.mp4", duration=6.0, status=status,
                           segments=segs if words else [], **more)

        assert cutlib.is_transcribed(clip(ProjectStatus.transcribed))                 # nothing was said in it
        assert cutlib.is_transcribed(clip(ProjectStatus.transcribed, no_sound="no_track"))
        assert cutlib.is_transcribed(clip(ProjectStatus.transcribed, asset_id="a1"))  # from the library
        assert cutlib.is_transcribed(clip(ProjectStatus.transcribing, words=True))    # again: its words stay
        assert cutlib.is_transcribed(clip(ProjectStatus.error, words=True))
        for status in (ProjectStatus.created, ProjectStatus.transcribing, ProjectStatus.error):
            assert not cutlib.is_transcribed(clip(status))

    def test_a_clip_with_sound_and_long_pauses_is_cut_as_before(self):
        params = CutParams(mode="uniform", keep_nonspeech=False)
        talk = Project(id="t", name="t", source_filename="t.mov", duration=6.0)
        gaps = cutlib.recompute_auto(talk, [(1.0, 2.0), (4.5, 5.0)], params)
        assert gaps and cutlib.build_auto_cuts(gaps, params)  # the 2.5 s pause and the edges are cut


# ---------------------------------------------------------------------------
# Through the app: folder, upload, processing, plan, sound, exports
# ---------------------------------------------------------------------------
class Recogniser:
    """Stands in for the speech recogniser and the speech detector: a talking
    clip gets its true words and speech, and every call is recorded by clip
    name."""

    def __init__(self, talks):
        self.talks = talks
        self.asr: list[str] = []
        self.vad: list[str] = []
        self.gate: threading.Event | None = None
        self.started = threading.Event()

    def _talk(self, audio):
        p = storage.load_project(Path(audio).parent.name)
        return p.name, self.talks.get(p.name)

    def transcribe(self, audio, model_size="small", language=None, progress=None, initial_prompt=None):
        name, talk = self._talk(audio)
        self.asr.append(name)
        self.started.set()
        if self.gate is not None:
            self.gate.wait(30)
        if talk is None:
            raise RuntimeError(f"the recogniser was given {name}")
        words = [Word(text=w.text, start=round(w.a0, 3), end=round(w.a1, 3)) for w in talk.words]
        return {"language": "tr", "aligned": False,
                "segments": [Segment(id=0, start=words[0].start, end=words[-1].end,
                                     text="".join(w.text for w in words).strip(), words=words)]}

    def detect_speech(self, audio, threshold=0.5):
        name, talk = self._talk(audio)
        self.vad.append(name)
        if talk is None:
            return []
        return [(max(0.0, w.a0 - 0.03), w.a1 + 0.03) for w in talk.words]


def isolate_app(mp: pytest.MonkeyPatch, root: Path, rec: Recogniser) -> None:
    media = root / "media"
    mp.setattr(storage, "MEDIA_DIR", media)
    mp.setattr(storage, "REELS_DIR", media / "reels")
    mp.setattr(storage, "LIBRARY_DIR", media / "library")
    mp.setattr(storage, "UPLOADS_DIR", root / "uploads")
    mp.setenv("KITCUT_EXPORT_DIR", str(root / "exports"))
    mp.setenv("KITCUT_LLM", "off")
    mp.setattr(main_mod, "transcribe", rec.transcribe)
    mp.setattr(main_mod.vad, "detect_speech", rec.detect_speech)
    mp.setattr(main_mod, "_enqueue_proxy", lambda cid: None)


def fresh_state(mp: pytest.MonkeyPatch) -> None:
    for mod, name in ((planning, "_plans"), (planning, "_features")):
        mp.setattr(mod, name, OrderedDict())
    for mod, name in ((planning, "_warming"), (planning, "_pictures"), (plan_api, "_export_jobs"),
                      (plan_api, "_video_jobs"), (pipeline, "_runs"), (proofread_api, "_jobs"),
                      (subtitles_api, "_build_jobs"), (main_mod, "_autoclean_jobs")):
        mp.setattr(mod, name, {})
    for name in dir(shorts_api):
        if name.endswith("_jobs") and isinstance(getattr(shorts_api, name), dict):
            mp.setattr(shorts_api, name, {})


def wait_run(client, reel_id: str, limit: float = 120.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < limit:
        st = client.get(f"/api/reels/{reel_id}/process").json()
        if st["state"] != "running":
            return st
        time.sleep(0.05)
    raise AssertionError("the run did not end")


def wait_job(client, reel_id: str, started: dict, which: str, limit: float = 180.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < limit:
        job = client.get(f"/api/reels/{reel_id}/export").json()[which]
        if job and job["id"] == started["job_id"] and job["state"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError("the job did not end")


def copy_in(shoot, folder: Path, names: list[str]) -> Path:
    folder.mkdir(parents=True)
    for i, n in enumerate(names):
        shutil.copy(shoot.dir / n, folder / n)
        os.utime(folder / n, (1_700_000_000 + 60 * i,) * 2)  # running order: the order given
    return folder


def by_name(items, name):
    return next(x for x in items if x["name"] == name)


def pcm(body: bytes) -> tuple[np.ndarray, int]:
    """(int16 samples [n, channels], rate) of a 16-bit WAV held in memory."""
    with wave.open(io.BytesIO(body)) as w:
        assert w.getsampwidth() == 2
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, w.getnchannels())
        return x, w.getframerate()


def total_samples(plan: dict, sr: int) -> int:
    return round(sum(p["frames"] for p in plan["pieces"]) * Fraction(*plan["frame"]) * sr)


def sound_span(plan: dict, clip_id: str, sr: int) -> tuple[int, int]:
    """Output samples [a, b) where the clip's one piece is heard: from the
    sound join before it to the one after it (the reel's ends without one)."""
    k = next(i for i, p in enumerate(plan["pieces"]) if p["clip_id"] == clip_id)
    at = {s["left_piece"]: s["at"] for s in plan["seams"]}
    a = round(Fraction(at[k - 1]) * sr) if k > 0 else 0
    b = round(Fraction(at[k]) * sr) if k in at else total_samples(plan, sr)
    return a, b


def settle() -> None:
    """Let the full-quality sound decoded in the background finish (it writes
    into the data folder, which is switched between tests)."""
    for t in list(planning._warming.values()):
        t.join(60)


@pytest.fixture(scope="class")
def world(shoot, tmp_path_factory):
    """One reel made from a folder of TALK1, BROLL, TALK2 and processed, kept
    for every test of the class (re-pointed at its data folder for each test,
    after the per-test folders of conftest)."""
    root = tmp_path_factory.mktemp("world")
    rec = Recogniser(shoot.talks)
    mp = pytest.MonkeyPatch()
    isolate_app(mp, root, rec)
    fresh_state(mp)
    folder = copy_in(shoot, root / "card", ["TALK1.mov", "BROLL.mp4", "TALK2.mov"])
    with TestClient(main_mod.app) as client:
        r = client.post("/api/reels/from-folder", json={"path": str(folder), "name": "Folder"})
        assert r.status_code == 200, r.text
        reel = r.json()["reel"]["id"]
        run = wait_run(client, reel)
        ids = {c["name"]: c["id"] for c in client.get(f"/api/reels/{reel}").json()["clips"]}
        w = SimpleNamespace(client=client, reel=reel, run=run, ids=ids, rec=rec, root=root, mp=mp, shoot=shoot)
        settle()
        yield w
        settle()
    mp.undo()


@pytest.fixture
def w(world, monkeypatch):
    isolate_app(monkeypatch, world.root, world.rec)
    yield world
    settle()


class TestFolder:
    def test_it_is_processed_with_the_others_without_a_recogniser(self, w):
        run = w.run
        assert run["state"] == "done"
        assert [(c["name"], c["stage"], c["error"], c["no_sound"]) for c in run["clips"]] == [
            ("TALK1.mov", "done", None, None), ("BROLL.mp4", "done", None, "no_track"),
            ("TALK2.mov", "done", None, None)]
        # nothing listened for words or speech in it
        assert sorted(w.rec.asr) == ["TALK1.mov", "TALK2.mov"]
        assert "BROLL.mp4" not in w.rec.vad
        # the reel-wide steps neither failed nor waited for it
        assert {s["name"]: s["state"] for s in run["reel_steps"]} == {
            "proofread": "skipped", "autoclean": "done", "subtitles": "done"}
        assert all(s["error"] is None for s in run["reel_steps"])
        p = w.client.get(f"/api/projects/{w.ids['BROLL.mp4']}").json()
        assert (p["status"], p["error"], p["no_sound"], p["audio_rate"], p["segments"], p["language"]) == (
            "transcribed", None, "no_track", None, [], None)
        assert p["cuts"] == [] and p["silences"] == [] and p["speech_regions"] == []

    def test_the_clip_list_says_which_clips_have_words(self, w):
        clips = w.client.get(f"/api/reels/{w.reel}").json()["clips"]
        assert [(c["name"], c["transcribed"], c["has_words"]) for c in clips] == [
            ("TALK1.mov", True, True), ("BROLL.mp4", True, False), ("TALK2.mov", True, True)]

    def test_every_screen_gets_its_state(self, w):
        clips = w.client.get(f"/api/reels/{w.reel}").json()["clips"]
        broll = by_name(clips, "BROLL.mp4")
        assert (broll["transcribed"], broll["no_sound"], broll["status"]) == (True, "no_track", "transcribed")
        assert [c["no_sound"] for c in clips if c["name"] != "BROLL.mp4"] == [None, None]
        idle = w.client.get(f"/api/reels/{w.reel}/process").json()
        assert by_name(idle["clips"], "BROLL.mp4")["no_sound"] == "no_track"
        for url in (f"/api/reels/{w.reel}/transcript", f"/api/reels/{w.reel}/timeline"):
            c = by_name(w.client.get(url).json()["clips"], "BROLL.mp4")
            assert (c["transcribed"], c["no_sound"]) == (True, "no_track"), url
        plan = w.client.get(f"/api/reels/{w.reel}/plan").json()
        assert by_name(plan["clips"], "BROLL.mp4")["no_sound"] == "no_track"

    def test_it_is_in_the_plan_whole(self, w):
        plan = w.client.get(f"/api/reels/{w.reel}/plan").json()
        assert plan["skipped"] == []
        mine = [p for p in plan["pieces"] if p["clip_id"] == w.ids["BROLL.mp4"]]
        assert [(p["src_frame"], p["frames"]) for p in mine] == [(0, 150)]
        # the joins on either side: straight cuts (it has nothing before its
        # first frame or after its last to fade through), no room tone made up
        k = plan["pieces"].index(mine[0])
        joins = [s for s in plan["seams"] if s["left_piece"] in (k - 1, k)]
        assert [(s["kind"], s["xfade"]) for s in joins] == [("junction", 0.0), ("junction", 0.0)]
        rp = planning.build(w.reel)
        assert all(not m.patches for m in rp.plan.seams if m.left in (k - 1, k))

    @pytest.mark.parametrize("quality", ["full", "draft"])
    def test_its_sound_is_silence_of_exactly_its_frames(self, w, quality):
        plan = w.client.get(f"/api/reels/{w.reel}/plan").json()
        assert plan["sound"]["quality"] == "full"
        r = w.client.get(f"/api/reels/{w.reel}/plan/audio?v={plan['tag']}&q={quality}")
        assert r.status_code == 200, r.text
        x, sr = pcm(r.content)
        assert sr == (48000 if quality == "full" else 16000)
        assert len(x) == total_samples(plan, sr)
        a, b = sound_span(plan, w.ids["BROLL.mp4"], sr)
        assert abs((b - a) - 6 * sr) <= 0.01 * sr  # its 150 frames, give or take the joins' sub-frame offsets
        assert not x[a:b].any()
        # the talking clips around it are heard
        assert np.abs(x[:a]).max() > 1000 and np.abs(x[b:]).max() > 1000

    def test_its_waveform_is_flat(self, w):
        cid = w.ids["BROLL.mp4"]
        r = w.client.get(f"/api/reels/{w.reel}/peaks?clips={cid}")
        assert r.status_code == 200, r.text
        assert len(r.json()["max"]) == 300 and set(r.json()["max"]) == set(r.json()["min"]) == {0}
        whole = w.client.get(f"/api/reels/{w.reel}/peaks").json()
        assert max(whole["max"]) > 0 and len(whole["max"]) == sum(
            len(w.client.get(f"/api/reels/{w.reel}/peaks?clips={c}").json()["max"]) for c in w.ids.values())

    def test_any_cut_settings_keep_it_whole_and_a_hand_cut_stays(self, w):
        cid = w.ids["BROLL.mp4"]
        uniform = {**CutParams().model_dump(), "mode": "uniform", "keep_nonspeech": False}
        r = w.client.put(f"/api/reels/{w.reel}/cut-params?apply=all", json=uniform)
        assert r.status_code == 200, r.text
        assert storage.load_project(cid).cuts == []
        assert storage.load_project(w.ids["TALK1.mov"]).cut_params.mode.value == "uniform"
        cut = {"id": "hand", "start": 2.0, "end": 3.0, "source": "manual"}
        r = w.client.put(f"/api/projects/{cid}/cuts", json=[cut])
        assert r.status_code == 200, r.text
        r = w.client.put(f"/api/reels/{w.reel}/cut-params?apply=all", json=CutParams().model_dump())
        assert r.status_code == 200, r.text
        assert [(c.start, c.end) for c in storage.load_project(cid).cuts] == [(2.0, 3.0)]
        plan = w.client.get(f"/api/reels/{w.reel}/plan").json()
        assert [(p["src_frame"], p["frames"]) for p in plan["pieces"] if p["clip_id"] == cid] == [
            (0, 50), (75, 75)]
        assert w.client.post(f"/api/reels/{w.reel}/cuts/reset").status_code == 200
        assert storage.load_project(cid).cuts == []

    @pytest.mark.parametrize("sound", ["clips", "rendered"])
    def test_final_cut_export(self, w, sound):
        started = w.client.post(f"/api/reels/{w.reel}/export/final-cut", json={"sound": sound}).json()
        job = wait_job(w.client, w.reel, started, "job")
        assert job["state"] == "done", job["error"]
        xml = Path(job["result"]["fcpxml"]).read_text()
        assert dtd_errors(xml) is None
        root = ET.fromstring(xml)
        assets = {a.get("name"): a for a in root.iter("asset")}
        b = assets["BROLL.mp4"]
        assert (b.get("hasVideo"), b.get("hasAudio")) == ("1", "0")
        assert {"audioSources", "audioChannels", "audioRate"}.isdisjoint(b.attrib)
        t = assets["TALK1.mov"]
        assert (t.get("hasAudio"), t.get("audioRate"), t.get("audioChannels")) == ("1", "48000", "2")
        ref = b.get("id")
        spine = root.find(".//spine")
        pieces = [el for el in spine.iter("asset-clip") if el.get("ref") == ref]
        assert pieces
        for el in pieces:
            if sound == "clips":
                assert el.find("adjust-volume") is None
                # what is connected to it is the transition's swipe sound, which is not its own
                assert [c.get("ref") for c in el.findall("asset-clip")] in ([], ["rSfx"])
                assert {"audioStart", "audioDuration", "audioRole", "srcEnable"}.isdisjoint(el.attrib)
            else:  # picture only, over its stretch of the rendered soundtrack: silence there
                assert el.get("srcEnable") == "video" and el.find("asset-clip").get("ref") == "rSnd"
        if sound == "rendered":
            x, sr = audio_io.read_wav(job["result"]["soundtrack"])
            plan = w.client.get(f"/api/reels/{w.reel}/plan").json()
            assert len(x) == total_samples(plan, sr)
            a, b2 = sound_span(plan, w.ids["BROLL.mp4"], sr)
            assert not x[a:b2].any() and np.abs(x).max() > 0.03

    def test_video_export_is_in_sync_and_silent_there(self, w):
        started = w.client.post(f"/api/reels/{w.reel}/export/video", json={"quality": "draft"}).json()
        job = wait_job(w.client, w.reel, started, "video", limit=300)
        assert job["state"] == "done", job["error"]
        video = Path(job["result"]["video"])
        plan = w.client.get(f"/api/reels/{w.reel}/plan").json()
        frames = sum(p["frames"] for p in plan["pieces"])
        assert job["result"]["frames"] == frames
        probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                                "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(video)],
                               capture_output=True, text=True, check=True)
        assert int(probe.stdout.strip()) == frames
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:a", "-f", "s16le", "-ac", "2",
                              "-ar", str(SR), "-"], capture_output=True, check=True).stdout
        x = np.frombuffer(raw, dtype="<i2").reshape(-1, 2)
        assert abs(len(x) - frames * SR // FPS) <= 1024  # the encoder's last block
        a, b = sound_span(plan, w.ids["BROLL.mp4"], SR)
        # the encoder's own smearing reaches a few milliseconds into it from the talk around
        assert np.abs(x[a + 2400:b - 2400]).max() <= 1
        assert np.abs(x[:a]).max() > 1000

    def test_a_short_over_it_is_silent(self, w):
        plan = w.client.get(f"/api/reels/{w.reel}/plan").json()
        piece = next(p for p in plan["pieces"] if p["clip_id"] == w.ids["BROLL.mp4"])
        r = w.client.post(f"/api/reels/{w.reel}/shorts", json={
            "start": piece["out_start"] + 0.4, "end": piece["out_end"] - 0.4, "title": "b-roll", "subtitles": False})
        assert r.status_code == 200, r.text
        sid = r.json()["short"]["id"]
        r = w.client.post(f"/api/reels/{w.reel}/shorts/{sid}/render", json={"width": 90, "height": 160,
                                                                             "quality": "draft"})
        assert r.status_code == 200, r.text
        t0 = time.time()
        while time.time() - t0 < 240:
            job = w.client.get(f"/api/reels/{w.reel}/shorts").json()["render_job"]
            if job and job["id"] == r.json()["job_id"] and job["state"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert job["state"] == "done", job["error"]
        video = Path(job["result"]["video"])
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:a", "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
        x = np.frombuffer(raw, dtype="<i2")
        assert len(x) > 0 and np.abs(x).max() <= 1
        assert job["result"]["frames"] >= 5.2 * FPS - 1

    def test_processing_again_leaves_it_as_it_is(self, w):
        w.rec.asr.clear()
        r = w.client.post(f"/api/reels/{w.reel}/process", json={})
        assert r.status_code == 200, r.text
        run = wait_run(w.client, w.reel)
        assert by_name(run["clips"], "BROLL.mp4")["note"] == "already processed"
        assert w.rec.asr == []


def test_upload_alone(shoot, tmp_path, monkeypatch):
    rec = Recogniser(shoot.talks)
    isolate_app(monkeypatch, tmp_path, rec)
    fresh_state(monkeypatch)
    with TestClient(main_mod.app) as client:
        reel = client.post("/api/reels", json={"name": "Screen"}).json()["reel"]["id"]
        with open(shoot.dir / "BROLL.mp4", "rb") as f:
            r = client.post(f"/api/reels/{reel}/videos", files=[("files", ("SCREEN.mp4", f, "video/mp4"))])
        assert r.status_code == 200, r.text
        assert client.post(f"/api/reels/{reel}/process", json={}).status_code == 200
        run = wait_run(client, reel)
        assert [(c["name"], c["stage"], c["error"], c["no_sound"]) for c in run["clips"]] == [
            ("SCREEN.mp4", "done", None, "no_track")]
        # nothing for the reel-wide steps: skipped, not failed
        assert [(s["name"], s["state"], s["error"]) for s in run["reel_steps"]] == [
            ("proofread", "skipped", None), ("autoclean", "skipped", None), ("subtitles", "skipped", None)]
        assert rec.asr == [] and rec.vad == []
        plan = client.get(f"/api/reels/{reel}/plan").json()
        assert [(p["src_frame"], p["frames"]) for p in plan["pieces"]] == [(0, 150)]
        assert plan["seams"] == []
        r = client.get(f"/api/reels/{reel}/peaks")
        assert r.status_code == 200 and set(r.json()["max"]) == {0}


def test_it_does_not_wait_in_line_for_the_recogniser(shoot, tmp_path, monkeypatch):
    """While the recogniser works on another reel's clip, a reel of a clip
    without sound is processed to the end."""
    rec = Recogniser(shoot.talks)
    rec.gate = threading.Event()
    isolate_app(monkeypatch, tmp_path, rec)
    fresh_state(monkeypatch)
    try:
        with TestClient(main_mod.app) as client:
            busy = client.post("/api/reels/from-folder", json={"path": str(copy_in(shoot, tmp_path / "a",
                                                                                    ["TALK1.mov"]))}).json()
            assert rec.started.wait(30)
            quiet = client.post("/api/reels/from-folder", json={"path": str(copy_in(shoot, tmp_path / "b",
                                                                                     ["BROLL.mp4"]))}).json()
            run = wait_run(client, quiet["reel"]["id"], limit=30)
            assert [(c["stage"], c["no_sound"]) for c in run["clips"]] == [("done", "no_track")]
            assert client.get(f"/api/reels/{busy['reel']['id']}/process").json()["state"] == "running"
            rec.gate.set()
            assert wait_run(client, busy["reel"]["id"])["state"] == "done"
    finally:
        rec.gate.set()


def test_a_digital_silence_track_is_kept_whole_too(shoot, tmp_path, monkeypatch):
    rec = Recogniser(shoot.talks)
    isolate_app(monkeypatch, tmp_path, rec)
    fresh_state(monkeypatch)
    with TestClient(main_mod.app) as client:
        r = client.post("/api/reels/from-folder", json={"path": str(copy_in(shoot, tmp_path / "card",
                                                                             ["TALK1.mov", "ZEROS.mov"]))})
        reel = r.json()["reel"]["id"]
        run = wait_run(client, reel)
        assert [(c["name"], c["stage"], c["no_sound"]) for c in run["clips"]] == [
            ("TALK1.mov", "done", None), ("ZEROS.mov", "done", "silent_track")]
        assert rec.asr == ["TALK1.mov"] and "ZEROS.mov" not in rec.vad
        cid = by_name(run["clips"], "ZEROS.mov")["id"]
        p = storage.load_project(cid)
        assert (p.audio_rate, p.cuts, p.segments) == (SR, [], [])
        plan = client.get(f"/api/reels/{reel}/plan").json()
        assert [(x["src_frame"], x["frames"]) for x in plan["pieces"] if x["clip_id"] == cid] == [(0, 120)]
        # it has a sound track (silent): Final Cut is told so
        started = client.post(f"/api/reels/{reel}/export/final-cut", json={"sound": "clips"}).json()
        job = wait_job(client, reel, started, "job")
        assert job["state"] == "done", job["error"]
        zeros = next(a for a in ET.parse(job["result"]["fcpxml"]).getroot().iter("asset")
                     if a.get("name") == "ZEROS.mov")
        assert (zeros.get("hasAudio"), zeros.get("audioRate")) == ("1", "48000")


def test_a_sound_that_cannot_be_read_keeps_the_clip_out_in_plain_words(shoot, tmp_path, monkeypatch):
    rec = Recogniser(shoot.talks)
    isolate_app(monkeypatch, tmp_path, rec)
    fresh_state(monkeypatch)
    with TestClient(main_mod.app) as client:
        r = client.post("/api/reels/from-folder", json={"path": str(copy_in(shoot, tmp_path / "card",
                                                                             ["TALK1.mov", "BAD.mkv"]))})
        reel = r.json()["reel"]["id"]
        run = wait_run(client, reel)
        talk, bad = run["clips"]
        assert (talk["stage"], bad["stage"]) == ("done", "error")
        assert bad["error"].startswith("The sound of “BAD.mkv” cannot be read: ")
        assert "\n" not in bad["error"] and "ffmpeg version" not in bad["error"]
        assert bad["error"] != "The sound of “BAD.mkv” cannot be read: Error opening output files: Invalid argument"
        assert bad["no_sound"] is None and rec.asr == ["TALK1.mov"]
        # the plan leaves it out and says why
        plan = client.get(f"/api/reels/{reel}/plan").json()
        assert [(s["name"], s["reason"]) for s in plan["skipped"]] == [
            ("BAD.mkv", f"it could not be processed: {bad['error']}")]
        assert {p["clip_id"] for p in plan["pieces"]} == {talk["id"]}
        # what is asked of the whole reel leaves it as it is instead of failing
        peaks = client.get(f"/api/reels/{reel}/peaks")
        assert peaks.status_code == 200 and any(peaks.json()["max"])
        settings = storage.load_reel(reel).default_cut_params.model_dump()
        r = client.put(f"/api/reels/{reel}/cut-params", json={**settings, "pad_ms": 120})
        assert r.status_code == 200, r.text
        assert client.post(f"/api/reels/{reel}/cuts/reset").status_code == 200
        assert storage.load_project(talk["id"]).cut_params.pad_ms == 120
        # what is asked of it alone answers with the plain message
        r = client.post(f"/api/projects/{bad['id']}/cuts/reset")
        assert r.status_code == 422 and r.json()["detail"] == bad["error"]
        r = client.get(f"/api/reels/{reel}/audio")
        assert r.status_code == 422 and r.json()["detail"] == bad["error"]


def test_a_clip_left_in_error_by_an_earlier_run_is_processed_again(shoot, tmp_path, monkeypatch):
    rec = Recogniser(shoot.talks)
    isolate_app(monkeypatch, tmp_path, rec)
    fresh_state(monkeypatch)
    real = ffmpeg_utils.extract_audio

    def as_before(src, dst, sample_rate=16000):  # what extraction did with no sound stream before
        if not ffmpeg_utils.has_sound_stream(Path(src)):
            raise ffmpeg_utils.FFmpegError("Error opening output files: Invalid argument")
        return real(src, dst, sample_rate)

    with TestClient(main_mod.app) as client:
        monkeypatch.setattr(ffmpeg_utils, "extract_audio", as_before)
        r = client.post("/api/reels/from-folder", json={"path": str(copy_in(shoot, tmp_path / "card",
                                                                             ["BROLL.mp4", "TALK1.mov"]))})
        reel = r.json()["reel"]["id"]
        run = wait_run(client, reel)
        assert [c["stage"] for c in run["clips"]] == ["error", "done"]
        cid = run["clips"][0]["id"]
        # the clip's own transcription failed too: the clip is in an error state
        with pytest.raises(ffmpeg_utils.FFmpegError):
            main_mod.transcribe_clip(cid, "small", None, lambda *a: None, lambda: False)
        p = storage.load_project(cid)
        assert p.status == ProjectStatus.error and "cannot be read" in p.error
        assert client.get(f"/api/reels/{reel}/process").json()["state"] != "running"

        monkeypatch.setattr(ffmpeg_utils, "extract_audio", real)
        assert client.post(f"/api/reels/{reel}/process", json={}).status_code == 200
        run = wait_run(client, reel)
        assert [(c["stage"], c["error"], c["no_sound"]) for c in run["clips"]] == [
            ("done", None, "no_track"), ("skipped", None, None)]
        p = storage.load_project(cid)
        assert (p.status, p.error, p.no_sound) == (ProjectStatus.transcribed, None, "no_track")
        assert rec.asr == ["TALK1.mov"]
        plan = client.get(f"/api/reels/{reel}/plan").json()
        assert plan["skipped"] == [] and plan["pieces"][0]["clip_id"] == cid
