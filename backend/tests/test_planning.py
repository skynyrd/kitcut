"""The edit plan in the app (app/planning.py, app/plan_api.py): the plan of a
reel and what the interface gets, the finished sound as a byte stream, the
feel and per-cut changes, the Final Cut export, and what happens while an
original's drive is unplugged.

Two short clips with real picture and sound are made with ffmpeg; their
speech is synthetic (tests/engine_synth.py), their words and silence cuts are
the truth of that speech."""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import shutil
import struct
import subprocess
import threading
import time
import wave
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote, unquote, urlparse

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import ffmpeg_utils, plan_api, planning, sources, storage, subtitle_store, subtitles
from app import main as main_mod
from app.engine import plan as P
from app.engine import render
from app.engine.audio_io import write_wav
from app.jobs import JobState, jobs
from app.models import PlanSettings, Reel
from tests.engine_synth import talk_project, talk_scene
from tests.fcpxml_dtd import dtd_errors

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="ffmpeg not installed")

FPS = 30
REEL = "reel1"
REEL_NAME = "Deneme: ışık / gölge"
ENQUEUE_PROXY = main_mod._enqueue_proxy  # the real one; the tests' world has none running


def ffmpeg(*args: str) -> None:
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]


@pytest.fixture(scope="module")
def footage(tmp_path_factory):
    """Two clips of about ten seconds: 64x36 picture at 30 fps, uncompressed
    48 kHz sound (the first mono, the second stereo with a quieter right
    channel), and each clip's sound as the app extracts it for analysis."""
    d = tmp_path_factory.mktemp("shoot")
    clips = []
    for name, seed, stereo in (("C0001.mov", 21, False), ("C0002.mov", 22, True)):
        talk = talk_scene(seed, -60.0, n_words=18)
        x = talk.scene.x.astype(np.float32)
        frames = int(len(x) / talk.scene.sr * FPS)
        speech = d / f"{name}.speech.wav"
        write_wav(speech, x, talk.scene.sr, bits=16)
        video = d / name
        sound = ["-af", "pan=stereo|c0=c0|c1=0.5*c0"] if stereo else ["-ac", "1"]
        ffmpeg("-f", "lavfi", "-i", f"testsrc=s=64x36:r={FPS}", "-i", str(speech), "-frames:v", str(frames),
               "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
               *sound, "-ar", "48000", "-c:a", "pcm_s16le", str(video))
        analysis = d / f"{name}.analysis.wav"
        ffmpeg_utils.extract_audio(video, analysis)
        clips.append(SimpleNamespace(path=video, talk=talk, stereo=stereo, frames=frames, analysis=analysis))
    return clips


def add_clip(clip, cid: str, *, seed: int = 0, with_audio: bool = True, link: Path | None = None):
    p = talk_project(clip.talk, clip_id=cid, fps=float(FPS), seed=seed)
    p.name = p.source_filename = clip.path.name
    p.width, p.height, p.audio_rate, p.reel_id = 64, 36, 48000, REEL
    storage.ensure_project_dir(cid)
    storage.source_path(cid, clip.path.suffix).symlink_to(link or clip.path)
    if with_audio:
        shutil.copy(clip.analysis, storage.audio_path(cid))
    storage.save_project(p)
    return p


@pytest.fixture
def world(footage, monkeypatch, tmp_path):
    """A reel of the two clips in the test's own data folder, and a client."""
    exports = tmp_path / "exports"
    monkeypatch.setenv("KITCUT_EXPORT_DIR", str(exports))
    monkeypatch.setenv("KITCUT_LLM", "off")
    monkeypatch.setattr(planning, "_plans", OrderedDict())
    monkeypatch.setattr(planning, "_features", OrderedDict())
    monkeypatch.setattr(planning, "_warming", {})
    monkeypatch.setattr(planning, "_pictures", {})
    monkeypatch.setattr(plan_api, "_export_jobs", {})
    monkeypatch.setattr(plan_api, "_video_jobs", {})
    monkeypatch.setattr(main_mod, "_enqueue_proxy", lambda cid: None)
    # the originals live on a "drive" that can be unplugged: a folder that goes away
    drive, away = tmp_path / "drive", tmp_path / "drive.unplugged"
    drive.mkdir()
    ids = ["clip1", "clip2"]
    for cid, clip in zip(ids, footage):
        os.link(clip.path, drive / clip.path.name)
        add_clip(clip, cid, link=drive / clip.path.name)
    storage.save_reel(Reel(id=REEL, name=REEL_NAME, clip_ids=ids))
    warm: list[threading.Thread] = []
    real_warm = planning.warm_sound

    def warm_sound(rp):
        t = real_warm(rp)
        if t is not None:
            warm.append(t)
        return t

    monkeypatch.setattr(planning, "warm_sound", warm_sound)

    def unplug():
        drive.rename(away)

    def replug():
        away.rename(drive)

    with TestClient(main_mod.app) as client:
        w = SimpleNamespace(client=client, ids=ids, footage=footage, exports=exports, unplug=unplug,
                            replug=replug, warm=warm)
        w.plan = lambda: client.get(f"/api/reels/{REEL}/plan").json()
        yield w
        for t in warm:  # nothing of this test may still be writing when its folder goes
            t.join(30)


def settle(w) -> None:
    for t in w.warm:
        t.join(30)


def pcm16(body: bytes) -> tuple[np.ndarray, int]:
    """(samples [n, channels], rate) of a 16-bit WAV held in memory."""
    assert body[:4] == b"RIFF" and body[8:12] == b"WAVE" and body[12:16] == b"fmt " and body[36:40] == b"data"
    fmt, ch, sr, _, block, bits = struct.unpack_from("<HHIIHH", body, 20)
    assert (fmt, bits, block) == (1, 16, 2 * ch)
    n = struct.unpack_from("<I", body, 40)[0]
    assert struct.unpack_from("<I", body, 4)[0] == 36 + n and len(body) == 44 + n
    return np.frombuffer(body[44:], dtype="<i2").reshape(-1, ch), sr


def own_sound(path: Path) -> np.ndarray:
    """A clip's sound as a plain decode gives it, as int16 [n, channels]."""
    ch = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
                             "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout.strip())
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype="<i2").reshape(-1, ch)


def wait_export(client, started: dict, limit: float = 60.0, which: str = "job") -> dict:
    t0 = time.time()
    while time.time() - t0 < limit:
        job = client.get(f"/api/reels/{REEL}/export").json()[which]
        if job and job["id"] == started["job_id"] and job["state"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError("the export did not end")


def wait_video(client, started: dict, limit: float = 120.0) -> dict:
    return wait_export(client, started, limit, which="video")


# ---------------------------------------------------------------------------
# The plan and what the interface gets
# ---------------------------------------------------------------------------
class TestPlan:
    def test_pieces_tile_the_video(self, world):
        plan = world.plan()
        ps = plan["pieces"]
        fd = plan["frame"][0] / plan["frame"][1]
        assert plan["frame"] == [100, 3000] and len(ps) >= 5
        assert ps[0]["out_start"] == 0
        for a, b in zip(ps, ps[1:]):
            assert a["out_end"] == b["out_start"]
        assert ps[-1]["out_end"] == plan["duration"]
        for p in ps:
            assert abs((p["out_end"] - p["out_start"]) - p["frames"] * fd) < 2e-6
            assert abs(p["src_start"] - p["src_frame"] * fd) < 1e-6
            assert abs((p["src_end"] - p["src_start"]) - p["frames"] * fd) < 2e-6
        assert sum(p["frames"] for p in ps) * fd == pytest.approx(plan["duration"], abs=1e-6)
        # pieces of a clip stay in the clip's order and inside it
        for cid, clip in zip(world.ids, world.footage):
            mine = [p for p in ps if p["clip_id"] == cid]
            assert mine and all(a["src_end"] <= b["src_start"] + 1e-6 for a, b in zip(mine, mine[1:]))
            assert mine[-1]["src_frame"] + mine[-1]["frames"] <= clip.frames
        assert [c["id"] for c in plan["clips"]] == world.ids
        assert [c["frame"] for c in plan["clips"]] == [[100, 3000]] * 2
        assert plan["clips"][0]["out_start"] == 0 and plan["clips"][1]["out_end"] == plan["duration"]
        assert plan["skipped"] == []

    def test_one_cut_between_every_two_pieces(self, world):
        plan = world.plan()
        seams, ps = plan["seams"], plan["pieces"]
        fd = plan["frame"][0] / plan["frame"][1]
        assert [s["left_piece"] for s in seams] == list(range(len(ps) - 1))
        assert [s["kind"] for s in seams].count("junction") == 1
        for s in seams:
            assert s["cut_at"] == ps[s["left_piece"] + 1]["out_start"]
            assert abs(s["at"] - s["cut_at"]) <= fd / 2 + 1e-6  # the sound join, within half a frame of the picture's
            assert s["left_clip"] == ps[s["left_piece"]]["clip_id"]
            assert s["right_clip"] == ps[s["left_piece"] + 1]["clip_id"]
            assert 0.0 <= s["score"] <= 1.0 and s["review"] == (s["score"] < 0.6)
            assert s["adjust"] is None
        inner = [s for s in seams if s["kind"] != "junction"]
        assert len(inner) >= 4 and all(s["left_text"] and s["right_text"] for s in inner)
        stats = plan["stats"]
        assert stats["cuts"] == len(seams) and stats["to_review"] == sum(s["review"] for s in seams)
        assert stats["output_s"] == pytest.approx(plan["duration"], abs=1e-3)
        assert stats["input_s"] > stats["output_s"] and stats["removed_s"] == pytest.approx(
            stats["input_s"] - stats["output_s"], abs=1e-3)
        assert stats["adjusted"] == 0 and stats["unused_adjust"] == []

    def test_the_plan_is_remembered_until_something_changes(self, world, monkeypatch):
        planning.build(REEL)  # reads every clip's frame count and stores it on the clip ...
        first = planning.build(REEL)  # ... so the plan is made once more, and then remembered
        calls = []
        real = planning.planner.plan_reel
        monkeypatch.setattr(planning.planner, "plan_reel", lambda *a, **k: calls.append(1) or real(*a, **k))
        again = planning.build(REEL)
        assert again.plan is first.plan and again.tag == first.tag and calls == []
        # an edit in the editor: three words removed from the first clip
        p = storage.load_project("clip1")
        for w in p.segments[0].words[4:7]:
            w.removed = True
        storage.save_project(p)
        edited = planning.build(REEL)
        assert calls == [1] and edited.tag != first.tag
        assert sum(s.n for s in edited.plan.segments) < sum(s.n for s in first.plan.segments)
        assert any(m.removed_text for m in edited.plan.seams)
        # undone: the same plan as at first (a new object, the same tag)
        p = storage.load_project("clip1")
        for w in p.segments[0].words:
            w.removed = False
        storage.save_project(p)
        assert planning.build(REEL).tag == first.tag
        # the plan with sound joins on picture frames is kept separately
        on_frames = planning.build(REEL, subframe_audio=False)
        assert all(m.delta == 0 for m in on_frames.plan.seams)
        assert any(m.delta != 0 for m in planning.build(REEL).plan.seams)

    def test_room_tone_changes_the_tag(self):
        """Room tone changes the sound without moving a cut: the tag (the
        address of the preview sound, the name of an export) has to follow it,
        or a browser would keep playing the sound it has."""
        segs = [P.Segment("c", 0, 30, 0.0, 1.0, 0.0, 1.0), P.Segment("c", 60, 30, 2.0, 3.0, 2.0, 3.0)]

        def tag(*patches):
            seam = P.Seam(left=0, kind="pause", xfade=0.01, pause=0.3, target_pause=0.3, patches=list(patches))
            return planning._tag(P.EditPlan(segs, [seam], {"c": (1, 30)}, (1, 30), P.PlanParams(), {}), [])

        plain = tag()
        tone = tag(P.Patch("c", 0.5, 0.8, 5.0, 0.015, 0.015))
        assert plain == tag() and tone == tag(P.Patch("c", 0.5, 0.8, 5.0, 0.015, 0.015))
        others = [
            tag(P.Patch("c", 0.5, 0.8, 6.0, 0.015, 0.015)),  # the tone from somewhere else
            tag(P.Patch("c", 0.5, 0.7, 5.0, 0.015, 0.015)),  # a shorter stretch
            tag(P.Patch("c", 0.5, 0.8, 5.0, 0.004, 0.015)),  # another fade
            tag(P.Patch("c", 0.5, 0.8, 5.0, 0.015, 0.015, [[0.65, 7.0]], 0.015)),  # in two pieces
        ]
        assert len({plain, tone, *others}) == 6

    def test_a_clip_that_is_not_processed_yet_is_left_out_not_fatal(self, world):
        storage.audio_path("clip2").unlink()
        plan = world.plan()
        assert [c["id"] for c in plan["clips"]] == ["clip1"]
        assert plan["skipped"] == [{"clip_id": "clip2", "name": "C0002.mov", "reason": "not processed yet"}]
        assert {p["clip_id"] for p in plan["pieces"]} == {"clip1"}
        # an export must not leave it out: its sound is extracted then
        rp = planning.build(REEL, extract=True)
        assert [p.id for p in rp.clips] == world.ids and rp.skipped == []
        assert storage.audio_path("clip2").exists()
        assert world.plan()["skipped"] == []

    def test_a_reel_without_clips(self, world):
        storage.save_reel(Reel(id="empty", name="Empty"))
        plan = world.client.get("/api/reels/empty/plan").json()
        assert plan["pieces"] == [] and plan["seams"] == [] and plan["duration"] == 0
        assert plan["stats"]["cuts"] == 0 and plan["stats"]["input_s"] == 0
        assert world.client.get("/api/reels/empty/plan/audio").status_code == 404

    def test_unknown_reel(self, world):
        c = world.client
        assert c.get("/api/reels/nope/plan").status_code == 404
        assert c.get("/api/reels/nope/plan/audio").status_code == 404
        assert c.put("/api/reels/nope/plan/settings", json={"feel": "tight"}).status_code == 404
        assert c.put("/api/reels/nope/plan/seams", json={"key": "a:1-2", "pause": 0.3}).status_code == 404
        assert c.get("/api/reels/nope/plan/seams/explain", params={"key": "a:1-2"}).status_code == 404
        assert c.post("/api/reels/nope/export/final-cut", json={}).status_code == 404
        assert c.get("/api/reels/nope/export").status_code == 404

    def test_older_reel_files_get_the_default_settings(self):
        reel = Reel.model_validate({"id": "r", "name": "Old", "clip_ids": ["a"]})
        assert reel.plan_settings == PlanSettings(feel="balanced", breaths="remove") and reel.seam_adjust == {}

    def test_explaining_a_cut(self, world):
        plan = world.plan()
        inner = next(s for s in plan["seams"] if s["kind"] == "pause")
        r = world.client.get(f"/api/reels/{REEL}/plan/seams/explain", params={"key": inner["key"]})
        assert r.status_code == 200
        body = r.json()
        assert body["key"] == inner["key"] and body["kind"] == "pause" and "chosen" in body
        # the voice's level either side of the cut (the interface says which way a marked step goes)
        assert set(body["level"]) >= {"before", "after"}
        assert all(v is None or isinstance(v, float) for v in (body["level"]["before"], body["level"]["after"]))
        junction = next(s for s in plan["seams"] if s["kind"] == "junction")
        r = world.client.get(f"/api/reels/{REEL}/plan/seams/explain", params={"key": junction["key"]})
        assert r.status_code == 400
        assert world.client.get(f"/api/reels/{REEL}/plan/seams/explain", params={"key": "x:1-2"}).status_code == 404


# ---------------------------------------------------------------------------
# Feel, breaths and changes to single cuts
# ---------------------------------------------------------------------------
class TestSettings:
    def test_feel_changes_the_pauses(self, world):
        c = world.client
        balanced = world.plan()
        tight = c.put(f"/api/reels/{REEL}/plan/settings", json={"feel": "tight"}).json()
        natural = c.put(f"/api/reels/{REEL}/plan/settings", json={"feel": "natural"}).json()
        assert tight["settings"]["feel"] == "tight" and natural["settings"]["feel"] == "natural"
        assert tight["duration"] < balanced["duration"] < natural["duration"]
        assert len({tight["tag"], balanced["tag"], natural["tag"]}) == 3
        assert storage.load_reel(REEL).plan_settings.feel == "natural"
        back = c.put(f"/api/reels/{REEL}/plan/settings", json={"feel": "balanced"}).json()
        assert back["tag"] == balanced["tag"]

    def test_only_what_is_sent_changes(self, world):
        c = world.client
        c.put(f"/api/reels/{REEL}/plan/settings", json={"feel": "tight"})
        body = c.put(f"/api/reels/{REEL}/plan/settings", json={"breaths": "keep"}).json()
        assert body["settings"] == {"feel": "tight", "breaths": "keep"}
        assert c.put(f"/api/reels/{REEL}/plan/settings", json={}).json()["settings"] == body["settings"]

    def test_unknown_values_are_refused(self, world):
        c = world.client
        assert c.put(f"/api/reels/{REEL}/plan/settings", json={"feel": "loud"}).status_code == 422
        assert c.put(f"/api/reels/{REEL}/plan/settings", json={"breaths": "some"}).status_code == 422
        assert storage.load_reel(REEL).plan_settings == PlanSettings()


class TestSeamAdjust:
    def seam(self, plan, kind="pause"):
        # the cut with the most removed there: room to make its pause longer
        return max((s for s in plan["seams"] if s["kind"] == kind), key=lambda s: s["removed_s"])

    def test_a_longer_pause_at_one_cut(self, world):
        c = world.client
        plan = world.plan()
        seam = self.seam(plan)
        want = round(seam["pause"] + 0.2, 3)
        body = c.put(f"/api/reels/{REEL}/plan/seams", json={"key": seam["key"], "pause": want}).json()
        fd = plan["frame"][0] / plan["frame"][1]
        now = next(s for s in body["seams"] if s["key"] == seam["key"])
        assert now["adjust"] == {"pause": want, "left_frames": 0, "right_frames": 0, "breaths": None}
        assert "adjusted" in now["flags"]
        assert abs(now["pause"] - want) <= 1.5 * fd
        assert abs((body["duration"] - plan["duration"]) - (now["pause"] - seam["pause"])) <= 1.5 * fd
        others = [(s["key"], s["pause"]) for s in plan["seams"] if s["key"] != seam["key"]]
        assert [(s["key"], s["pause"]) for s in body["seams"] if s["key"] != seam["key"]] == others
        assert body["stats"]["adjusted"] == 1 and body["tag"] != plan["tag"]
        assert storage.load_reel(REEL).seam_adjust == {seam["key"]: now["adjust"]}

    def test_a_pause_the_cut_cannot_have_says_so(self, world):
        c = world.client
        plan = world.plan()
        seam = self.seam(plan)
        assert all(s["pause_limit"] is None for s in plan["seams"])
        most = planning.MAX_ADJUST_PAUSE_S
        body = c.put(f"/api/reels/{REEL}/plan/seams", json={"key": seam["key"], "pause": most}).json()
        now = next(s for s in body["seams"] if s["key"] == seam["key"])
        assert "pause_limited" in now["flags"] and seam["pause"] <= now["pause"] < most
        lim = now["pause_limit"]
        assert lim["way"] == "longer" and lim["asked"] == most
        assert lim["pause"] == pytest.approx(now["pause"], abs=1e-3) and set(lim["why"]) == {"left", "right"}
        assert [s["pause_limit"] for s in body["seams"] if s["key"] != seam["key"]] == [None] * (len(body["seams"]) - 1)
        # the cut's explanation says the same
        ex = c.get(f"/api/reels/{REEL}/plan/seams/explain", params={"key": seam["key"]}).json()["pause_by_hand"]
        assert ex["limited"] == "longer" and ex["why"] == lim["why"]
        assert ex["automatic"] == pytest.approx(seam["pause"], abs=1e-3)

    @pytest.mark.parametrize("bad", ["NaN", "Infinity"])
    def test_a_pause_must_be_a_number(self, world, bad):
        c = world.client
        plan = world.plan()
        key = self.seam(plan)["key"]
        r = c.put(f"/api/reels/{REEL}/plan/seams", content='{"key": "%s", "pause": %s}' % (key, bad),
                  headers={"Content-Type": "application/json"})
        assert r.status_code == 400 and "number of seconds" in r.json()["detail"]
        with pytest.raises(planning.PlanError, match="number of seconds"):
            planning.adjust_seam(REEL, key, {"pause": float(bad.replace("Infinity", "inf"))})
        assert storage.load_reel(REEL).seam_adjust == {} and world.plan()["tag"] == plan["tag"]

    def test_changes_add_up_and_can_be_taken_back(self, world):
        c = world.client
        plan = world.plan()
        key = self.seam(plan)["key"]
        url = f"/api/reels/{REEL}/plan/seams"
        c.put(url, json={"key": key, "pause": 0.5})
        body = c.put(url, json={"key": key, "right_frames": 2, "breaths": "keep"}).json()
        now = next(s for s in body["seams"] if s["key"] == key)
        assert now["adjust"] == {"pause": 0.5, "left_frames": 0, "right_frames": 2, "breaths": "keep"}
        # the automatic pause again, the rest stays
        body = c.put(url, json={"key": key, "pause": None}).json()
        now = next(s for s in body["seams"] if s["key"] == key)
        assert now["adjust"] == {"pause": None, "left_frames": 0, "right_frames": 2, "breaths": "keep"}
        # everything back: nothing stored, the first plan again
        body = c.put(url, json={"key": key, "reset": True}).json()
        assert body["tag"] == plan["tag"] and storage.load_reel(REEL).seam_adjust == {}
        # a change that changes nothing is not stored either
        c.put(url, json={"key": key, "left_frames": 0})
        assert storage.load_reel(REEL).seam_adjust == {}

    def test_an_adjusted_cut_keeps_its_pause_when_the_feel_changes(self, world):
        c = world.client
        plan = world.plan()
        seam = self.seam(plan)
        want = round(seam["pause"] + 0.2, 3)
        a = c.put(f"/api/reels/{REEL}/plan/seams", json={"key": seam["key"], "pause": want}).json()
        b = c.put(f"/api/reels/{REEL}/plan/settings", json={"feel": "tight"}).json()
        pa = next(s for s in a["seams"] if s["key"] == seam["key"])["pause"]
        pb = next(s for s in b["seams"] if s["key"] == seam["key"])["pause"]
        assert abs(pa - pb) <= 1.5 / FPS

    def test_the_join_between_two_clips_can_be_adjusted_too(self, world):
        plan = world.plan()
        seam = self.seam(plan, "junction")
        body = world.client.put(f"/api/reels/{REEL}/plan/seams", json={"key": seam["key"], "left_frames": -3}).json()
        now = next(s for s in body["seams"] if s["key"] == seam["key"])
        assert now["adjust"]["left_frames"] == -3
        assert body["duration"] == pytest.approx(plan["duration"] - 3 / FPS, abs=1e-5)

    def test_limits_and_refusals(self, world):
        c = world.client
        plan = world.plan()
        key = self.seam(plan)["key"]
        url = f"/api/reels/{REEL}/plan/seams"
        body = c.put(url, json={"key": key, "pause": 99, "left_frames": 100000, "right_frames": -100000}).json()
        now = next(s for s in body["seams"] if s["key"] == key)
        assert now["adjust"]["pause"] == planning.MAX_ADJUST_PAUSE_S
        assert now["adjust"]["left_frames"] == planning.MAX_ADJUST_FRAMES
        assert now["adjust"]["right_frames"] == -planning.MAX_ADJUST_FRAMES
        assert c.put(url, json={"key": key, "pause": -1}).json()["stats"]["adjusted"] == 1
        assert storage.load_reel(REEL).seam_adjust[key]["pause"] == 0.0
        assert c.put(url, json={"key": "nope:1-2", "pause": 0.3}).status_code == 404
        assert c.put(url, json={"key": key, "breaths": "maybe"}).status_code == 422
        assert c.put(url, json={"pause": 0.3}).status_code == 422

    def test_an_adjustment_whose_cut_is_gone_is_reported_and_can_be_reset(self, world):
        c = world.client
        plan = world.plan()
        seam = next(s for s in plan["seams"] if s["kind"] == "pause" and s["left_clip"] == "clip1")
        c.put(f"/api/reels/{REEL}/plan/seams", json={"key": seam["key"], "pause": 0.5})
        # the cut disappears: the editor restores that pause
        p = storage.load_project("clip1")
        a, b = (int(v) / 1000 for v in seam["key"].split(":")[1].split("-"))
        p.cuts = [cut for cut in p.cuts if not (abs(cut.start - a) < 0.002 and abs(cut.end - b) < 0.002)]
        storage.save_project(p)
        body = world.plan()
        assert seam["key"] not in [s["key"] for s in body["seams"]]
        assert body["stats"]["unused_adjust"] == [seam["key"]]
        body = c.put(f"/api/reels/{REEL}/plan/seams", json={"key": seam["key"], "reset": True}).json()
        assert body["stats"]["unused_adjust"] == [] and storage.load_reel(REEL).seam_adjust == {}


# ---------------------------------------------------------------------------
# The finished sound as a byte stream
# ---------------------------------------------------------------------------
class TestPicture:
    def test_every_clip_says_where_its_picture_is(self, world):
        clips = world.plan()["clips"]
        for c, clip in zip(clips, world.footage):
            pic = c["picture"]
            # no proxy yet: the original, whose picture and sound start together
            assert pic["kind"] == "original" and pic["zero"] == 0.0
            assert pic["url"] == f"/api/projects/{c['id']}/proxy?v={pic['v']}"
            r = world.client.get(pic["url"], headers={"Range": "bytes=0-99"})
            assert r.status_code == 206 and r.content == clip.path.read_bytes()[:100]
        assert clips[0]["picture"]["v"] != clips[1]["picture"]["v"]

    def late_original(self, clip_id: str, tmp_path: Path) -> Path:
        """Give the clip an original whose sound starts a quarter of a second
        before its first frame."""
        both, late = tmp_path / "both.mp4", tmp_path / "late.mp4"
        ffmpeg("-f", "lavfi", "-i", f"testsrc=s=64x36:r={FPS}:d=2",
               "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
               "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(both))
        ffmpeg("-itsoffset", "0.25", "-i", str(both), "-i", str(both), "-map", "0:v", "-map", "1:a", "-c", "copy",
               str(late))
        real = Path(os.path.realpath(storage.find_source(clip_id)))
        real.unlink()  # a link to the shared footage: replace it, do not write through it
        shutil.copy(late, real)
        return real

    def old_proxy(self, clip_id: str) -> Path:
        """The clip's proxy as kitcut built it before proxies started at the
        first video frame."""
        proxy = storage.proxy_path(clip_id)
        ffmpeg("-i", str(storage.find_source(clip_id)), "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264",
               "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(proxy))
        return proxy

    def test_an_original_whose_picture_starts_after_its_sound(self, world, tmp_path):
        before = planning.clip_picture("clip1")
        self.late_original("clip1", tmp_path)
        pic = planning.clip_picture("clip1")
        # its clock starts with the sound: the first frame is a quarter of a second in
        assert pic["kind"] == "original" and pic["zero"] == pytest.approx(0.25, abs=0.002)
        assert pic["v"] != before["v"]
        # the proxy kitcut builds of it starts with the first frame
        main_mod._build_proxy_blocking("clip1")
        proxy = planning.clip_picture("clip1")
        assert proxy["kind"] == "proxy" and proxy["zero"] == 0.0
        assert proxy["v"] != pic["v"] and proxy["url"].endswith(proxy["v"])  # a new address for the new file
        assert world.plan()["clips"][0]["picture"] == proxy
        assert world.plan()["clips"][1]["picture"]["kind"] == "original"

    def test_an_older_proxy_is_built_again_when_its_original_calls_for_it(self, world, tmp_path):
        # picture and sound of the original start together: the older proxy is as good as a new one
        fine = self.old_proxy("clip2")
        stamp = fine.stat().st_mtime_ns
        assert not planning.proxy_checked("clip2")  # not looked at yet
        assert not planning.proxy_is_stale("clip2") and planning.proxy_checked("clip2")
        main_mod._build_proxy_blocking("clip2")
        assert fine.stat().st_mtime_ns == stamp and not ffmpeg_utils.proxy_is_exact(fine)  # left alone
        assert planning.clip_picture("clip2")["zero"] == 0.0
        # the original's picture starts after its sound: the older proxy shows every frame late
        self.late_original("clip1", tmp_path)
        late = self.old_proxy("clip1")
        assert planning.proxy_is_stale("clip1") and not planning.proxy_checked("clip1")
        waiting = planning.clip_picture("clip1")
        assert waiting["kind"] == "proxy"  # shown meanwhile
        main_mod._build_proxy_blocking("clip1")
        assert ffmpeg_utils.proxy_is_exact(late)
        assert not planning.proxy_is_stale("clip1") and planning.proxy_checked("clip1")
        pic = planning.clip_picture("clip1")
        assert pic["kind"] == "proxy" and pic["zero"] == 0.0 and pic["v"] != waiting["v"]

    def test_an_older_proxy_waits_for_its_drive(self, world, tmp_path, monkeypatch):
        self.late_original("clip1", tmp_path)
        self.old_proxy("clip1")
        world.unplug()
        calls = []
        real = planning._measure_zero
        monkeypatch.setattr(planning, "_measure_zero", lambda path: calls.append(Path(path).name) or real(path))
        for _ in range(3):
            assert planning.clip_picture("clip1")["kind"] == "proxy"
            assert not planning.proxy_is_stale("clip1") and not planning.proxy_checked("clip1")  # cannot tell yet
        assert calls == ["proxy.mp4"]  # nothing is measured over and over meanwhile
        main_mod._build_proxy_blocking("clip1")  # nothing to build from
        assert not ffmpeg_utils.proxy_is_exact(storage.proxy_path("clip1"))
        world.replug()
        assert planning.proxy_is_stale("clip1") and calls == ["proxy.mp4"]
        planning._pictures.clear()  # and that is remembered across a restart
        monkeypatch.setattr(planning, "_original_late", lambda cid: pytest.fail("asked again"))
        assert planning.proxy_is_stale("clip1") and calls == ["proxy.mp4"]

    def test_which_clips_are_queued_for_a_proxy(self, world, monkeypatch):
        queued = []

        async def fake(cid):
            queued.append(cid)
            main_mod._proxy_inflight.discard(cid)

        monkeypatch.setattr(main_mod, "_schedule_proxy", fake)

        def enqueue(*ids) -> list[str]:
            async def go():
                for cid in ids:
                    ENQUEUE_PROXY(cid)
                await asyncio.sleep(0)

            queued.clear()
            asyncio.run(go())
            return list(queued)

        assert enqueue("clip1", "clip2", "nobody") == ["clip1", "clip2"]  # no proxy yet
        main_mod._build_proxy_blocking("clip1")
        assert enqueue("clip1", "clip2") == ["clip2"]  # built and looked at
        planning._pictures.clear()  # the server starts again
        assert enqueue("clip1", "clip2") == ["clip1", "clip2"]  # to be looked at once more
        stamp = storage.proxy_path("clip1").stat().st_mtime_ns
        main_mod._build_proxy_blocking("clip1")
        assert storage.proxy_path("clip1").stat().st_mtime_ns == stamp  # which builds nothing
        assert enqueue("clip1", "clip2") == ["clip2"]

    def test_measured_once_per_file(self, world, monkeypatch):
        calls = []
        real = planning._measure_zero
        monkeypatch.setattr(planning, "_measure_zero", lambda path: calls.append(Path(path).name) or real(path))
        first = world.plan()["clips"]
        assert sorted(calls) == ["C0001.mov", "C0002.mov"]
        assert world.plan()["clips"] == first and len(calls) == 2
        # after a restart it is read from the clip's folder, not measured again
        planning._pictures.clear()
        assert world.plan()["clips"] == first and len(calls) == 2
        note = json.loads((storage.project_dir("clip1") / "picture.json").read_text())
        assert note["facts"] == {"zero": 0.0} and Path(note["file"]).name == "C0001.mov"
        # another file under the same name is measured afresh
        proxy = storage.proxy_path("clip2")
        shutil.copy(world.footage[0].path, proxy)
        assert world.plan()["clips"][1]["picture"]["kind"] == "proxy" and len(calls) == 3
        os.utime(proxy, ns=(1, 1))
        assert world.plan()["clips"][1]["picture"]["v"] != first[1]["picture"]["v"] and len(calls) == 4
        # a note that cannot be read is no obstacle
        planning._pictures.clear()
        (storage.project_dir("clip1") / "picture.json").write_text("{not json")
        assert world.plan()["clips"][0] == first[0] and len(calls) == 5

    def test_a_file_that_cannot_be_measured_counts_from_its_start(self, world, monkeypatch):
        def broken(path, *a):
            raise planning.audio_io.AudioIOError("no")

        monkeypatch.setattr(planning.audio_io, "media_start", broken)
        assert [c["picture"]["zero"] for c in world.plan()["clips"]] == [0.0, 0.0]

    def test_nothing_to_show_while_the_drive_is_unplugged(self, world):
        shutil.copy(world.footage[1].path, storage.proxy_path("clip2"))
        world.unplug()
        clips = world.plan()["clips"]
        assert clips[0]["picture"] is None and clips[0]["source_missing"]
        assert clips[1]["picture"]["kind"] == "proxy"  # a proxy that was built keeps showing

    def test_a_built_proxy_is_looked_at_right_away(self, world, monkeypatch):
        looks = []
        real = ffmpeg_utils.proxy_is_exact
        monkeypatch.setattr(ffmpeg_utils, "proxy_is_exact", lambda path: looks.append(Path(path).name) or real(path))
        main_mod._build_proxy_blocking("clip1")
        assert storage.proxy_path("clip1").exists() and looks == ["proxy.mp4"]
        pic = world.plan()["clips"][0]["picture"]
        assert pic["kind"] == "proxy" and pic["zero"] == 0.0 and looks == ["proxy.mp4"]  # not when the plan asks
        assert planning.proxy_checked("clip1") and not planning.proxy_checked("clip2")

    def test_the_two_halves_of_a_split_clip_share_what_is_known(self, world):
        main_mod._build_proxy_blocking("clip1")
        r = world.client.post("/api/projects/clip1/split", json={"t": 4.0})
        assert r.status_code == 200, r.text
        twin = next(c["id"] for c in world.plan()["clips"] if c["id"] not in ("clip1", "clip2"))
        assert storage.proxy_path(twin).is_symlink()
        a, b = planning.clip_picture("clip1"), planning.clip_picture(twin)
        assert (b["kind"], b["zero"], b["v"]) == (a["kind"], a["zero"], a["v"]) == ("proxy", 0.0, a["v"])
        assert b["url"] == f"/api/projects/{twin}/proxy?v={b['v']}" and planning.proxy_checked(twin)


@pytest.fixture
def meme(world):
    """A short video in the library, trimmed to 2.5 s of it."""
    r = world.client.post("/api/library", files=[("files", ("Bruh.mov", world.footage[0].path.read_bytes(),
                                                            "video/quicktime"))])
    assert r.status_code == 200, r.text
    asset = r.json()[0]
    r = world.client.put(f"/api/library/{asset['id']}", json={"trim_in": 1.0, "trim_out": 3.5})
    assert r.status_code == 200, r.text
    return r.json()


def put_overlay(world, **fields) -> dict:
    r = world.client.post(f"/api/reels/{REEL}/overlays", json=fields)
    assert r.status_code == 200, r.text
    return r.json()["overlay"]


class TestOverlaysInThePlan:
    def put(self, world, **fields) -> dict:
        return put_overlay(world, **fields)

    def rows(self, world) -> list[dict]:
        return world.plan()["overlays"]

    def test_an_overlay_lies_where_its_moment_is_shown(self, world, meme):
        plan = world.plan()
        assert plan["overlays"] == []
        piece = [p for p in plan["pieces"] if p["clip_id"] == "clip2"][1]
        at = piece["src_start"] + 0.5
        ov = self.put(world, asset_id=meme["id"], clip_id="clip2", at=at, x=0.8, y=0.2, w=0.3, duck_db=9)
        row, = self.rows(world)
        assert row["id"] == ov["id"] and row["clip_id"] == "clip2" and row["at"] == at
        assert row["out_start"] == pytest.approx(piece["out_start"] + 0.5, abs=2e-6)
        assert row["resolved"] == {"asset_in": 1.0, "duration": 2.5}  # the asset's trim
        assert row["out_end"] == pytest.approx(row["out_start"] + 2.5, abs=2e-6)
        assert (row["moved"], row["moved_s"], row["hidden"]) == (False, 0.0, None)
        assert (row["x"], row["y"], row["w"], row["duck_db"], row["mode"], row["loop"]) == (0.8, 0.2, 0.3, 9, "over", False)
        assert row["duration"] is None and row["asset_in"] is None  # as stored: the asset's own values
        assert row["asset"] == {
            "name": "Bruh", "kind": "video", "duration": meme["duration"], "width": 64, "height": 36,
            "has_audio": True, "media_url": f"/api/library/{meme['id']}/media",
            "thumb_url": f"/api/library/{meme['id']}/thumb"}
        assert world.client.get(row["asset"]["media_url"]).status_code == 200

    def test_it_plays_on_across_cuts_to_the_end_of_the_video_at_most(self, world, meme):
        plan = world.plan()
        first, last = plan["pieces"][0], plan["pieces"][-1]
        self.put(world, asset_id=meme["id"], clip_id=first["clip_id"], at=first["src_end"] - 0.2, duration=4.0)
        self.put(world, asset_id=meme["id"], clip_id=last["clip_id"], at=last["src_end"] - 0.3, duration=4.0)
        early, late = self.rows(world)
        assert early["out_start"] == pytest.approx(first["out_end"] - 0.2, abs=2e-6)
        assert early["out_end"] == pytest.approx(early["out_start"] + 4.0, abs=2e-6)  # over the cut and beyond
        assert late["out_start"] == pytest.approx(plan["duration"] - 0.3, abs=2e-6)
        assert late["out_end"] == plan["duration"]

    def test_a_moment_that_was_cut_starts_at_the_next_kept_one(self, world, meme):
        mine = [p for p in world.plan()["pieces"] if p["clip_id"] == "clip1"]
        a, b = mine[0], mine[1]
        assert b["src_start"] - a["src_end"] > 0.3  # the silence that was cut between them
        at = a["src_end"] + 0.1
        self.put(world, asset_id=meme["id"], clip_id="clip1", at=at)
        row, = self.rows(world)
        assert row["out_start"] == b["out_start"] == a["out_end"]
        assert row["moved"] and row["moved_s"] == pytest.approx(b["src_start"] - at, abs=2e-6) and row["hidden"] is None
        # before the first kept moment of the clip: at its start in the video
        self.put(world, asset_id=meme["id"], clip_id="clip2", at=0.0)
        rows = self.rows(world)
        assert [r["clip_id"] for r in rows] == ["clip1", "clip2"]  # in the order they start
        clip2 = next(c for c in world.plan()["clips"] if c["id"] == "clip2")
        assert rows[1]["out_start"] == clip2["out_start"] and rows[1]["moved"]

    def test_hidden_when_it_cannot_be_shown(self, world, meme):
        last = [p for p in world.plan()["pieces"] if p["clip_id"] == "clip1"][-1]
        window_end = storage.load_project("clip1").window()[1]
        assert window_end - last["src_end"] > 0.5  # the end of the clip is cut
        self.put(world, asset_id=meme["id"], clip_id="clip1", at=last["src_end"] + 0.2)
        shown = self.put(world, asset_id=meme["id"], clip_id="clip2", at=3.0)
        rows = self.rows(world)
        assert [r["id"] for r in rows][0] == shown["id"]  # the ones that are shown come first
        gone = rows[1]
        assert gone["out_start"] is None and gone["out_end"] is None and not gone["moved"]
        assert gone["hidden"] == planning.HIDDEN_CUT
        # its clip is not in the plan (not processed yet)
        storage.audio_path("clip2").unlink()
        rows = {r["clip_id"]: r for r in self.rows(world)}
        assert rows["clip2"]["hidden"] == planning.HIDDEN_NO_CLIP and rows["clip2"]["out_start"] is None
        # its file was taken out of the library behind kitcut's back
        shutil.rmtree(storage.asset_dir(meme["id"]))
        rows = self.rows(world)
        assert {r["hidden"] for r in rows} == {planning.HIDDEN_NO_ASSET} and all(r["asset"] is None for r in rows)

    def test_a_still_image_and_a_set_length(self, world, tmp_path):
        png = tmp_path / "ok.png"
        ffmpeg("-f", "lavfi", "-i", "color=c=red:s=32x32", "-frames:v", "1", str(png))
        r = world.client.post("/api/library", files=[("files", ("ok.png", png.read_bytes(), "image/png"))])
        asset = r.json()[0]
        self.put(world, asset_id=asset["id"], clip_id="clip1", at=1.0)
        self.put(world, asset_id=asset["id"], clip_id="clip1", at=2.0, duration=0.75, mode="full")
        a, b = self.rows(world)
        assert a["asset"]["kind"] == "image" and a["resolved"] == {"asset_in": 0.0, "duration": 3.0}
        assert b["resolved"]["duration"] == 0.75 and b["out_end"] - b["out_start"] == pytest.approx(0.75, abs=2e-6)
        assert b["mode"] == "full" and b["duration"] == 0.75

    def test_placing_one_or_renaming_the_reel_costs_no_plan(self, world, meme, monkeypatch):
        planning.build(REEL)
        first = planning.build(REEL)
        calls = []
        real = planning.planner.plan_reel
        monkeypatch.setattr(planning.planner, "plan_reel", lambda *a, **k: calls.append(1) or real(*a, **k))
        ov = self.put(world, asset_id=meme["id"], clip_id="clip1", at=1.0)
        r = world.client.put(f"/api/reels/{REEL}/name", json={"name": "Yeni ad"})
        assert r.status_code == 200, r.text
        now = planning.build(REEL)
        assert calls == [] and now.plan is first.plan and now.tag == first.tag
        assert now.reel.name == "Yeni ad" and [o.id for o in now.reel.overlays] == [ov["id"]]
        assert first.reel.name == REEL_NAME and first.reel.overlays == []  # what was handed out earlier is not changed
        # moving it: still the same plan, the overlay somewhere else
        r = world.client.put(f"/api/reels/{REEL}/overlays/{ov['id']}", json={"at": 2.0})
        assert r.status_code == 200, r.text
        body = world.client.get(f"/api/reels/{REEL}/plan/overlays").json()
        assert calls == [] and body["tag"] == first.tag and [o["at"] for o in body["overlays"]] == [2.0]
        assert body["overlays"] == world.plan()["overlays"]
        # what does move a cut still makes a new plan
        world.client.put(f"/api/reels/{REEL}/plan/settings", json={"feel": "tight"})
        assert calls == [1]
        assert world.client.get(f"/api/reels/{REEL}/plan/overlays").json()["tag"] != first.tag

    def test_the_overlays_of_an_unknown_reel(self, world):
        assert world.client.get("/api/reels/nope/plan/overlays").status_code == 404


class TestSound:
    def test_the_whole_file(self, world):
        plan = world.plan()
        assert plan["sound"] == {"url": f"/api/reels/{REEL}/plan/audio?v={plan['tag']}&q=full", "quality": "full",
                                 "sample_rate": 48000}
        r = world.client.get(plan["sound"]["url"])
        assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
        assert r.headers["accept-ranges"] == "bytes" and int(r.headers["content-length"]) == len(r.content)
        y, sr = pcm16(r.content)
        assert sr == 48000 and y.shape[1] == 2
        assert len(y) == round(plan["duration"] * sr)  # exactly as long as the picture

    def test_inside_every_piece_the_sound_is_the_clips_own_in_step_with_the_picture(self, world):
        plan = world.plan()
        y, sr = pcm16(world.client.get(plan["sound"]["url"]).content)
        own = {cid: own_sound(clip.path) for cid, clip in zip(world.ids, world.footage)}
        checked = 0
        for p in plan["pieces"]:
            if p["out_end"] - p["out_start"] < 0.5:
                continue
            n = int((p["out_end"] - p["out_start"] - 0.4) * sr)
            k_out, k_src = round((p["out_start"] + 0.2) * sr), round((p["src_start"] + 0.2) * sr)
            x = own[p["clip_id"]][k_src:k_src + n].astype(int)
            x = np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x  # one channel plays on both, at full level
            assert np.abs(y[k_out:k_out + n].astype(int) - x).max() <= 1, f"piece {p['index']}"
            checked += 1
        assert checked >= 5
        # the stereo clip's channels stay where they were
        last = plan["pieces"][-1]
        seg = y[round((last["out_start"] + 0.2) * sr):round((last["out_end"] - 0.2) * sr)].astype(int)
        assert np.abs(seg[:, 0]).max() > 1000 and np.abs(seg[:, 1] - seg[:, 0] / 2).max() <= 2

    def test_any_byte_range_is_that_part_of_the_file(self, world):
        plan = world.plan()
        url = plan["sound"]["url"]
        full = world.client.get(url).content
        size = len(full)
        rnd = random.Random(3)
        spans = [(0, 0), (0, 43), (40, 47), (44, 44), (45, 1000), (size - 1, size - 1), (size - 9, size - 1)]
        spans += [(a, a + rnd.randrange(1, 400000)) for a in (rnd.randrange(0, size - 400001) for _ in range(12))]
        for a, b in spans:
            r = world.client.get(url, headers={"Range": f"bytes={a}-{b}"})
            assert r.status_code == 206 and r.headers["content-range"] == f"bytes {a}-{b}/{size}", (a, b)
            assert r.content == full[a:b + 1], (a, b)
        r = world.client.get(url, headers={"Range": f"bytes={size - 5000}-"})
        assert r.status_code == 206 and r.content == full[-5000:]
        r = world.client.get(url, headers={"Range": f"bytes=100-{size + 999}"})
        assert r.status_code == 206 and r.content == full[100:] and r.headers["content-range"] == f"bytes 100-{size - 1}/{size}"
        r = world.client.get(url, headers={"Range": "bytes=-777"})
        assert r.status_code == 206 and r.content == full[-777:]
        r = world.client.get(url, headers={"Range": f"bytes={size}-"})
        assert r.status_code == 416 and r.headers["content-range"] == f"bytes */{size}"
        # several ranges at once are not served as such: the whole file comes back
        r = world.client.get(url, headers={"Range": "bytes=0-9,20-29"})
        assert r.status_code == 200 and r.content == full

    def test_an_address_always_means_the_same_bytes(self, world):
        c = world.client
        plan = world.plan()
        settle(world)
        assert c.get(plan["sound"]["url"], headers={"Range": "bytes=0-99"}).status_code == 206
        changed = c.put(f"/api/reels/{REEL}/plan/settings", json={"feel": "tight"}).json()
        r = c.get(plan["sound"]["url"], headers={"Range": "bytes=0-99"})
        assert r.status_code == 409 and "load the plan again" in r.json()["detail"]
        assert c.get(changed["sound"]["url"], headers={"Range": "bytes=0-99"}).status_code == 206
        # without tag and quality: whatever is current
        assert c.get(f"/api/reels/{REEL}/plan/audio", headers={"Range": "bytes=0-99"}).status_code == 206

    def test_a_clip_without_sound_is_silent(self, world):
        p = storage.load_project("clip2")
        p.audio_rate = None  # as read when a clip without a sound stream is added
        storage.save_project(p)
        plan = world.plan()
        y, sr = pcm16(world.client.get(plan["sound"]["url"]).content)
        first2 = next(p for p in plan["pieces"] if p["clip_id"] == "clip2")
        assert not y[round((first2["out_start"] + 0.1) * sr):].any()
        assert y[:round(first2["out_start"] * sr)].any()

    def test_sound_is_decoded_ahead_once_per_original(self, world):
        plan = world.plan()  # starts decoding in the background
        settle(world)
        wavs = sorted(planning.sound_dir().glob("*.wav"))
        assert len(wavs) == 2 and not list(planning.sound_dir().glob(".*"))  # nothing half-written
        before = [w.stat().st_mtime_ns for w in wavs]
        world.plan()
        world.client.get(plan["sound"]["url"], headers={"Range": "bytes=0-99999"})
        settle(world)
        assert sorted(planning.sound_dir().iterdir()) == wavs
        assert [w.stat().st_mtime_ns for w in wavs] == before  # decoded once, not again
        # the two halves of a split clip are one original: one decoded file
        half = storage.load_project("clip1").model_copy(update={"id": "clip1b"})
        storage.ensure_project_dir("clip1b")
        storage.source_path("clip1b", ".mov").symlink_to(storage.find_source("clip1"))
        assert planning.clip_render_wav(half) == planning.clip_render_wav(storage.load_project("clip1"))


class TestRanges:
    def test_parse_range(self):
        f = planning.parse_range
        assert f(None, 100) is None and f("", 100) is None and f("items=0-5", 100) is None
        assert f("bytes=0-9,20-29", 100) is None
        assert f("bytes=0-", 100) == (0, 100) and f("bytes=5-9", 100) == (5, 10)
        assert f("bytes=5-999", 100) == (5, 100) and f("bytes=-10", 100) == (90, 100)
        assert f("bytes=-999", 100) == (0, 100) and f("bytes=99-99", 100) == (99, 100)
        # not a range at all: ignored, the whole file is sent
        for odd in ("bytes=9-5", "bytes=a-b", "bytes=-", "bytes=5", "bytes=5-9-", "bytes=1.5-9"):
            assert f(odd, 100) is None, odd
        # a range, but not of this file
        for outside in ("bytes=100-", "bytes=500-600", "bytes=-0"):
            with pytest.raises(ValueError):
                f(outside, 100)

    def test_wav_header(self):
        h = planning.wav_header(48000, 48000, 2)
        assert len(h) == planning.WAV_HEADER_BYTES
        assert struct.unpack_from("<I", h, 40)[0] == 48000 * 4 and struct.unpack_from("<I", h, 4)[0] == 36 + 48000 * 4
        # longer than a WAV header can say (about 6 hours): the sizes are capped, not wrapped around
        big = planning.wav_header(2 ** 31, 48000, 2)
        assert struct.unpack_from("<I", big, 4)[0] == 0xFFFFFFFF


# ---------------------------------------------------------------------------
# While an original's drive is unplugged
# ---------------------------------------------------------------------------
class TestUnplugged:
    def test_decoded_sound_keeps_playing_and_the_plan_stays(self, world):
        plan = world.plan()
        settle(world)  # both clips decoded
        full = world.client.get(plan["sound"]["url"]).content
        world.unplug()
        gone = world.plan()
        assert gone["tag"] == plan["tag"] and gone["sound"]["quality"] == "full"
        assert [c["source_missing"] for c in gone["clips"]] == [True, True]
        assert world.client.get(gone["sound"]["url"]).content == full

    def test_without_decoded_sound_the_preview_is_a_draft(self, world):
        plan = planning.payload(planning.build(REEL))  # (nothing decoded yet)
        world.unplug()
        draft = world.plan()
        assert draft["tag"] == plan["tag"]
        assert draft["sound"] == {"url": f"/api/reels/{REEL}/plan/audio?v={plan['tag']}&q=draft", "quality": "draft",
                                  "sample_rate": 16000}
        body = world.client.get(draft["sound"]["url"]).content
        y, sr = pcm16(body)
        assert sr == 16000 and y.shape[1] == 2 and len(y) == round(plan["duration"] * sr) and y.any()
        # the full sound cannot be made now: refused, not answered with other bytes
        r = world.client.get(f"/api/reels/{REEL}/plan/audio?v={plan['tag']}&q=full")
        assert r.status_code == 409
        # plugged in again: the plan offers the full sound; a draft that was playing stays the same draft
        world.replug()
        assert world.plan()["sound"]["quality"] == "full"
        r = world.client.get(draft["sound"]["url"], headers={"Range": "bytes=1000-1999"})
        assert r.status_code == 206 and r.content == body[1000:2000]


class TestSoundLeftovers:
    def test_startup_clears_half_written_and_unused_sound_only(self, world):
        world.plan()
        settle(world)  # both clips decoded
        folder = planning.sound_dir()
        kept = sorted(f.name for f in folder.iterdir())
        assert len(kept) == 2
        (folder / ".0123456789abcdef0123.wav.4242.part").write_bytes(b"half")
        (folder / "0123456789abcdef0123.wav").write_bytes(b"of a clip that is gone")
        world.unplug()  # originals that are away are still in use
        planning.clear_leftovers()
        assert sorted(f.name for f in folder.iterdir()) == kept
        world.replug()
        assert world.plan()["sound"]["quality"] == "full"


# ---------------------------------------------------------------------------
# Export to Final Cut
# ---------------------------------------------------------------------------
class TestExport:
    def test_project_with_the_finished_soundtrack(self, world):
        c = world.client
        plan = world.plan()
        started = c.post(f"/api/reels/{REEL}/export/final-cut", json={}).json()
        job = wait_export(c, started)
        assert job["state"] == "done", job["error"]
        res = job["result"]
        folder = world.exports / "Deneme_ ışık _ gölge"
        assert res["folder"] == str(folder) == c.get(f"/api/reels/{REEL}/export").json()["folder"]
        xml, snd = Path(res["fcpxml"]), Path(res["soundtrack"])
        assert xml == folder / "Deneme_ ışık _ gölge.fcpxml" and snd.parent == folder
        assert snd.name == f"Deneme_ ışık _ gölge sound {plan['tag'][:8]}.wav"
        assert sorted(f.name for f in folder.iterdir()) == sorted([xml.name, snd.name])  # nothing half-written left
        assert res["sound"] == "rendered" and res["transitions"] is True and res["tag"] == plan["tag"]
        assert res["duration"] == plan["duration"] and res["cuts"] == len(plan["seams"])
        assert res["clipped"] == 0 and res["peak_db"] < 0 and res["warnings"] == []
        text = xml.read_text(encoding="utf-8")
        assert dtd_errors(text) is None
        refs = [unquote(urlparse(u).path) for u in _srcs(text)]
        assert str(snd) in refs
        assert all(Path(r).exists() for r in refs), [r for r in refs if not Path(r).exists()]
        # the soundtrack is the preview's sound: 48 kHz stereo, 24-bit
        with wave.open(str(snd)) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (48000, 2, 3)
            raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.uint8).reshape(-1, 3)
        v = (raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8)
             | (raw[:, 2].astype(np.int8).astype(np.int32) << 16)).reshape(-1, 2)
        y, _ = pcm16(c.get(plan["sound"]["url"]).content)
        assert len(v) == len(y) and np.abs(np.rint(v / 256.0).astype(np.int64) - y).max() <= 1

    def test_project_with_the_clips_own_sound(self, world):
        c = world.client
        started = c.post(f"/api/reels/{REEL}/export/final-cut", json={"sound": "clips", "transitions": False}).json()
        job = wait_export(c, started)
        assert job["state"] == "done", job["error"]
        res = job["result"]
        assert res["soundtrack"] is None and res["sound"] == "clips" and res["peak_db"] is None
        text = Path(res["fcpxml"]).read_text(encoding="utf-8")
        assert dtd_errors(text) is None
        assert len(_srcs(text)) == 2 and "<transition" not in text
        # its cuts sit on picture frames: nothing the project could not express
        assert [w["code"] for w in res["warnings"]] == []

    def test_unknown_sound_mode_is_refused(self, world):
        assert world.client.post(f"/api/reels/{REEL}/export/final-cut", json={"sound": "mp3"}).status_code == 422
        with pytest.raises(planning.PlanError):
            planning.export_final_cut(REEL, sound="mp3")

    def test_one_export_at_a_time(self, world, monkeypatch):
        gate, entered = threading.Event(), threading.Event()
        real = planning.export_final_cut

        def slow(*a, **k):
            entered.set()
            gate.wait(20)
            return real(*a, **k)

        monkeypatch.setattr(planning, "export_final_cut", slow)
        c = world.client
        first = c.post(f"/api/reels/{REEL}/export/final-cut", json={}).json()
        assert entered.wait(10)
        second = c.post(f"/api/reels/{REEL}/export/final-cut", json={"sound": "clips"}).json()
        assert second == {"job_id": first["job_id"], "already_running": True}
        # a title language the reel has no subtitles in is refused all the same
        for code, detail in (("de", "there are no German subtitles for titles: build the subtitles first"),
                             ("xx", "unknown subtitle language 'xx'")):
            r = c.post(f"/api/reels/{REEL}/export/final-cut", json={"subtitles": code})
            assert r.status_code == 400 and r.json()["detail"] == detail
        running = c.get(f"/api/reels/{REEL}/export").json()["job"]
        assert running["state"] == "running" and running["result"] is None
        gate.set()
        assert wait_export(c, first)["state"] == "done"

    def test_nothing_to_export(self, world):
        storage.save_reel(Reel(id="empty", name="Empty"))
        with pytest.raises(planning.PlanError, match="nothing to export"):
            planning.export_final_cut("empty")

    def test_unplugged_after_processing_still_exports(self, world):
        c = world.client
        world.plan()
        settle(world)
        for cid in world.ids:  # read while the drive was connected (the processing run does this)
            assert storage.load_project(cid).probe_fp is not None
        world.unplug()
        job = wait_export(c, c.post(f"/api/reels/{REEL}/export/final-cut", json={}).json())
        assert job["state"] == "done", job["error"]
        assert Path(job["result"]["soundtrack"]).is_file()

    def test_unplugged_before_the_sound_was_decoded_says_what_to_do(self, world):
        c = world.client
        planning.build(REEL)  # frame counts read; no sound decoded
        world.unplug()
        job = wait_export(c, c.post(f"/api/reels/{REEL}/export/final-cut", json={}).json())
        assert job["state"] == "error"
        assert job["error"].startswith("source missing: reconnect the drive")
        assert not world.exports.exists() or not any(world.exports.rglob("*.fcpxml"))
        # the clips' own sound needs no decoding: that export still works
        job = wait_export(c, c.post(f"/api/reels/{REEL}/export/final-cut", json={"sound": "clips"}).json())
        assert job["state"] == "done", job["error"]

    def test_names(self):
        f = planning.safe_filename
        assert f("Vlog 12: İstanbul / Kadıköy?") == "Vlog 12_ İstanbul _ Kadıköy_"
        assert f("  ..  ") == "kitcut" and f("", "r1") == "r1" and f("a\tb\nc") == "a_b_c"
        assert len(f("x" * 500)) == 120


# ---------------------------------------------------------------------------
# The finished video
# ---------------------------------------------------------------------------
def streams(path: Path) -> dict[str, dict]:
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                          "stream=codec_type,codec_name,width,height,r_frame_rate,nb_read_frames,sample_rate,"
                          "channels,start_time,duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)
    found = json.loads(out.stdout)["streams"]
    assert sorted(st["codec_type"] for st in found) == ["audio", "video"]
    return {st["codec_type"]: st for st in found}


class TestRenderVideo:
    FOLDER = "Deneme_ ışık _ gölge"

    def test_the_video_is_what_the_preview_plays(self, world):
        c = world.client
        plan = world.plan()
        started = c.post(f"/api/reels/{REEL}/export/video", json={"quality": "draft"}).json()
        job = wait_video(c, started)
        assert job["state"] == "done", job["error"]
        assert job["kind"] == "render" and job["cancelled"] is False and job["progress"] == 1.0
        res = job["result"]
        folder = world.exports / self.FOLDER
        video = folder / f"{self.FOLDER}.mp4"
        assert res["folder"] == str(folder) and res["video"] == str(video)
        assert [f.name for f in folder.iterdir()] == [video.name]  # nothing half-written, no soundtrack left
        frames = sum(p["frames"] for p in plan["pieces"])
        assert (res["frames"], res["duration"], res["tag"]) == (frames, plan["duration"], plan["tag"])
        assert (res["width"], res["height"], res["fps"]) == (64, 36, 30.0)
        assert (res["quality"], res["codec"], res["cuts"], res["overlays"]) == ("draft", "h264", len(plan["seams"]), 0)
        assert res["size_bytes"] == video.stat().st_size > 1000 and res["elapsed"] >= 0 and res["encoder"]
        assert res["clipped"] == 0 and res["peak_db"] < 0 and res["warnings"] == []
        st = streams(video)
        v, a = st["video"], st["audio"]
        assert (v["codec_name"], v["width"], v["height"], v["r_frame_rate"]) == ("h264", 64, 36, "30/1")
        assert int(v["nb_read_frames"]) == frames
        assert float(v["start_time"]) == 0.0 and float(a["start_time"]) == 0.0
        assert float(v["duration"]) == pytest.approx(plan["duration"], abs=1e-3)
        assert (a["codec_name"], a["sample_rate"], a["channels"]) == ("aac", "48000", 2)
        assert float(a["duration"]) == pytest.approx(plan["duration"], abs=1e-3)
        # its sound is the preview's sound (as close as AAC keeps it), in step with it
        y, sr = pcm16(c.get(plan["sound"]["url"]).content)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
        got = np.frombuffer(raw, dtype="<i2").reshape(-1, 2)
        assert sr == 48000 and 0 <= len(got) - len(y) < 2048  # (a decoder adds the last AAC frame's padding)
        for ch in (0, 1):
            assert np.corrcoef(got[:len(y), ch], y[:, ch])[0, 1] > 0.98
        best = max(range(-40, 41), key=lambda k: float(np.dot(got[2000 + k:50000 + k, 0].astype(float),
                                                              y[2000:50000, 0].astype(float))))
        assert best == 0

        # the Final Cut export and the render are told apart, side by side
        fc = wait_export(c, c.post(f"/api/reels/{REEL}/export/final-cut", json={"sound": "clips"}).json())
        body = c.get(f"/api/reels/{REEL}/export").json()
        assert body["job"]["id"] == fc["id"] and body["job"]["kind"] == "export"
        assert body["video"]["id"] == job["id"] and body["video"]["result"]["video"] == str(video)

        # a second render replaces the file
        before = video.stat().st_mtime_ns
        job2 = wait_video(c, c.post(f"/api/reels/{REEL}/export/video", json={"quality": "draft"}).json())
        assert job2["state"] == "done" and job2["id"] != job["id"]
        assert video.stat().st_mtime_ns != before
        assert sorted(f.suffix for f in folder.iterdir()) == [".fcpxml", ".mp4"]

    def test_what_the_renderer_is_given(self, world, meme, monkeypatch):
        plan = world.plan()
        piece = [p for p in plan["pieces"] if p["clip_id"] == "clip2"][1]
        put_overlay(world, asset_id=meme["id"], clip_id="clip2", at=piece["src_start"] + 0.5, x=0.8, y=0.2, w=0.3,
                    volume=0.5, duck_db=9, loop=True)
        last = [p for p in plan["pieces"] if p["clip_id"] == "clip1"][-1]
        put_overlay(world, asset_id=meme["id"], clip_id="clip1", at=last["src_end"] + 0.2)  # cut out: not shown
        seen: dict = {}

        def fake(plan_, originals, soundtrack, out, **kw):
            with wave.open(str(soundtrack)) as w:
                seen["sound"] = (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes())
            seen.update(plan=plan_, originals=dict(originals), soundtrack=Path(soundtrack), out=Path(out), kw=kw)
            kw["progress"](0.5, "Rendering")
            Path(out).write_bytes(b"a video")
            return planning.video_render.RenderReport(
                path=Path(out), frames=7, duration_s=7 / 30, width=64, height=36, fps="30000/1001", encoder="fake",
                elapsed_s=0.26, has_audio=True, warnings=["clip1 ends 2 frames early: its last frame is held"])

        monkeypatch.setattr(planning.video_render, "render_video", fake)
        told: list[tuple[float, str]] = []
        res = planning.export_video(REEL, quality="good", codec="hevc", progress=lambda f, m: told.append((f, m)),
                                    is_cancelled=lambda: False)
        rp = planning.build(REEL)
        folder = world.exports / self.FOLDER
        assert seen["plan"] is rp.plan
        assert seen["originals"] == {cid: storage.find_source(cid) for cid in world.ids}
        assert seen["out"] == folder / f"{self.FOLDER}.mp4"
        # the soundtrack: the finished sound, next to the video while it is made, gone afterwards
        assert seen["sound"] == (48000, 2, 3, planning.sound_frames(rp.plan, 48000))
        assert seen["soundtrack"].parent == folder and seen["soundtrack"].name.startswith(".")
        assert not seen["soundtrack"].exists()
        assert [f.name for f in folder.iterdir()] == [f"{self.FOLDER}.mp4"]
        opts = seen["kw"]["options"]
        assert (opts.quality, opts.codec, opts.width, opts.height) == ("good", "hevc", None, None)
        assert seen["kw"]["is_cancelled"]() is False
        # the overlay that is shown, where the preview shows it
        row = world.plan()["overlays"][0]
        ov, = seen["kw"]["overlays"]
        assert ov.path == storage.find_asset_source(meme["id"]) and ov.path.exists()
        assert ov.start_s == row["out_start"] == pytest.approx(piece["out_start"] + 0.5, abs=2e-6)
        assert ov.duration_s == pytest.approx(2.5, abs=2e-6) and ov.media_start_s == 1.0
        assert (ov.mode, ov.x, ov.y, ov.w, ov.volume, ov.duck_db, ov.loop) == ("over", 0.8, 0.2, 0.3, 0.5, 9, True)
        assert res["overlays"] == 1
        assert res["warnings"] == [
            {"code": "overlay_left_out", "message": f"“Bruh” is not in the video: {planning.HIDDEN_CUT}"},
            {"code": "render", "message": "clip1 ends 2 frames early: its last frame is held"}]
        assert (res["frames"], res["fps"], res["encoder"], res["elapsed"]) == (7, 29.97003, "fake", 0.3)
        assert res["size_bytes"] == 7
        # progress only grows, and the renderer's own goes on from where the preparation stopped
        fractions = [f for f, _ in told]
        assert fractions == sorted(fractions) and fractions[0] > 0
        assert told[-1] == (pytest.approx(0.15 + 0.85 * 0.5), "rendering")

    def test_an_overlay_whose_file_is_gone_is_left_out(self, world, meme):
        put_overlay(world, asset_id=meme["id"], clip_id="clip1", at=1.0)
        storage.find_asset_source(meme["id"]).unlink()  # the library still lists it; its file is gone
        shown, left_out = planning.render_overlays(planning.build(REEL))
        assert shown == [] and left_out == [f"“Bruh” is not in the video: {planning.HIDDEN_NO_ASSET}"]

    def test_stopping_before_and_while_it_renders(self, world, monkeypatch):
        c = world.client
        gate, entered = threading.Event(), threading.Event()
        real = planning.export_video

        def slow(*a, **k):
            entered.set()
            gate.wait(20)
            return real(*a, **k)

        monkeypatch.setattr(planning, "export_video", slow)
        first = c.post(f"/api/reels/{REEL}/export/video", json={}).json()
        assert entered.wait(10)
        assert c.post(f"/api/reels/{REEL}/export/video", json={"quality": "draft"}).json() == {
            "job_id": first["job_id"], "already_running": True}
        running = c.get(f"/api/reels/{REEL}/export").json()["video"]
        assert running["state"] == "running" and running["result"] is None and running["cancelled"] is False
        assert c.post(f"/api/jobs/{first['job_id']}/cancel").status_code == 200
        gate.set()
        job = wait_video(c, first)
        assert (job["state"], job["error"], job["cancelled"], job["result"]) == (
            "error", "the render was stopped", True, None)
        assert not world.exports.exists()  # nothing was written

        # stopped by the renderer itself, in the middle: the soundtrack made for it is removed too
        def stopped(plan_, originals, soundtrack, out, **kw):
            assert Path(soundtrack).is_file()
            raise planning.video_render.VideoRenderCancelled("the render was cancelled")

        monkeypatch.setattr(planning.video_render, "render_video", stopped)
        with pytest.raises(planning.ExportStopped):
            real(REEL)
        assert list((world.exports / self.FOLDER).iterdir()) == []

    def test_a_failed_render_says_why_and_leaves_nothing(self, world, monkeypatch):
        def broken(plan_, originals, soundtrack, out, **kw):
            raise planning.video_render.VideoRenderError("ffmpeg failed while encoding", "Unknown encoder 'x'")

        monkeypatch.setattr(planning.video_render, "render_video", broken)
        c = world.client
        job = wait_video(c, c.post(f"/api/reels/{REEL}/export/video", json={}).json())
        assert job["state"] == "error" and job["cancelled"] is False
        assert job["error"].startswith("ffmpeg failed while encoding") and "Unknown encoder 'x'" in job["error"]
        assert list((world.exports / self.FOLDER).iterdir()) == []

    def test_an_unplugged_original_says_what_to_do(self, world):
        c = world.client
        world.plan()
        settle(world)  # (the sound is decoded: the picture is what cannot be read)
        world.unplug()
        job = wait_video(c, c.post(f"/api/reels/{REEL}/export/video", json={}).json())
        assert job["state"] == "error" and job["cancelled"] is False
        assert job["error"].startswith("source missing: reconnect the drive to render “C0001.mov” (")
        assert not world.exports.exists()

    def test_what_cannot_be_rendered(self, world):
        c = world.client
        assert c.post(f"/api/reels/{REEL}/export/video", json={"quality": "lossless"}).status_code == 422
        assert c.post(f"/api/reels/{REEL}/export/video", json={"codec": "prores"}).status_code == 422
        assert c.post("/api/reels/nope/export/video", json={}).status_code == 404
        with pytest.raises(planning.PlanError, match="quality"):
            planning.export_video(REEL, quality="best")
        with pytest.raises(planning.PlanError, match="format"):
            planning.export_video(REEL, codec="vp9")
        storage.save_reel(Reel(id="empty", name="Empty"))
        with pytest.raises(planning.PlanError, match="nothing to render"):
            planning.export_video("empty")

    def test_what_a_killed_export_left_behind_is_cleared(self, world):
        folder = world.exports / self.FOLDER
        (folder / f".{self.FOLDER}.mp4.0a1b2c3d.work").mkdir(parents=True)
        (folder / f".{self.FOLDER}.mp4.0a1b2c3d.work" / "overlay0.wav").write_bytes(b"x")
        leftovers = [f".{self.FOLDER}.0a1b2c3d.part.mp4", ".tmpk3j2h1.sound.wav", f".{self.FOLDER}.fcpxml.part",
                     f".{self.FOLDER} sound 0123abcd.wav.part"]
        kept = [f"{self.FOLDER}.mp4", f"{self.FOLDER}.fcpxml", f"{self.FOLDER} sound 0123abcd.wav", ".DS_Store",
                "notes.part", ".my own notes"]
        for name in leftovers + kept:
            (folder / name).write_bytes(b"x")
        (world.exports / "a file, not a folder").write_bytes(b"x")
        planning.clear_export_leftovers()
        assert sorted(f.name for f in folder.iterdir()) == sorted(kept)
        assert (world.exports / "a file, not a folder").exists()


# ---------------------------------------------------------------------------
# Subtitles: timed on the plan, written next to the exports, burned into the video
# ---------------------------------------------------------------------------
def speak_turkish(world, *more: str) -> None:
    for cid in world.ids:
        p = storage.load_project(cid)
        p.language = "tr"
        storage.save_project(p)
    if more:
        r = world.client.put(f"/api/reels/{REEL}/subtitles/settings", json={"languages": ["tr", *more]})
        assert r.status_code == 200, r.text


def build_subtitles(world) -> dict:
    c = world.client
    r = c.post(f"/api/reels/{REEL}/subtitles/build", json={"translate": False})
    assert r.status_code == 200, r.text
    t0 = time.time()
    while time.time() - t0 < 30:
        body = c.get(f"/api/reels/{REEL}/subtitles").json()
        if body["job"] and body["job"]["id"] == r.json()["job_id"] and body["job"]["state"] in ("done", "error"):
            assert body["job"]["state"] == "done", body["job"]
            return body
        time.sleep(0.02)
    raise AssertionError("the subtitles were not built")


def shown_from(plan: dict, clip_id: str, a: float, b: float) -> float | None:
    """Where the first kept moment of source seconds [a, b) of a clip is in
    the finished video (None: all of it is cut)."""
    for piece in plan["pieces"]:
        lo, hi = max(a, piece["src_start"]), min(b, piece["src_end"])
        if piece["clip_id"] == clip_id and lo < hi:
            return piece["out_start"] + (lo - piece["src_start"])
    return None


class TestSubtitlesOnThePlan:
    FOLDER = TestRenderVideo.FOLDER

    def first_words(self, plan: dict) -> list[tuple[dict, float]]:
        """Every stored cue with the moment its first word starts in the finished video."""
        out = []
        for cue in subtitle_store.load(REEL)["source"]["cues"]:
            cid, seg, idx = cue["refs"][0].split(":")
            w = storage.load_project(cid).segments[int(seg)].words[int(idx)]
            at = shown_from(plan, cid, w.start, w.end)
            assert at is not None
            out.append((cue, at))
        return out

    def test_cues_appear_with_their_words_in_the_finished_video(self, world):
        speak_turkish(world)
        subs = build_subtitles(world)
        plan = world.plan()
        assert subs["out_of_date"] == {"stale": False, "reasons": []}
        assert subs["frame"] == plan["frame"]
        tag = planning.subtitle_tag(REEL)
        assert tag is not None and subtitle_store.load(REEL)["built_from"]["timeline"] == tag
        fd = plan["frame"][0] / plan["frame"][1]
        pairs = self.first_words(plan)
        assert len(pairs) >= 6 and {c["refs"][0].split(":")[0] for c, _ in pairs} == set(world.ids)
        prev_end, on_time = -1.0, 0
        for cue, at in pairs:
            assert 0 <= cue["start"] < cue["end"] <= plan["duration"] + 1e-6
            if cue["start"] > prev_end + 2 * fd + 1e-6:  # not held back by the cue before it
                # the first frame at or after 80 ms before its first word
                assert cue["start"] == pytest.approx(math.ceil(max(0.0, at - 0.08) / fd - 1e-6) * fd, abs=fd + 1e-4)
                on_time += 1
            prev_end = cue["end"]
        assert on_time >= 4
        # the cut list's own layout would put the later cues somewhere else
        subtitle_store.build_reel_subtitles(REEL, translate=False)
        late = [abs(cue["start"] - at) for cue, at in self.first_words(plan)][-3:]
        assert min(late) > 3 * fd

    def test_a_changed_edit_marks_them_out_of_date_and_an_export_times_them_again(self, world):
        c = world.client
        speak_turkish(world)
        build_subtitles(world)
        before = c.get(f"/api/reels/{REEL}/subtitles/tr.srt")
        assert "x-subtitles-out-of-date" not in before.headers
        r = c.put(f"/api/reels/{REEL}/plan/settings", json={"feel": "tight"})
        assert r.status_code == 200, r.text
        assert c.get(f"/api/reels/{REEL}/subtitles").json()["out_of_date"] == {
            "stale": True, "reasons": ["the edit changed"]}
        assert c.get(f"/api/reels/{REEL}/subtitles/tr.srt").headers["x-subtitles-out-of-date"] == "1"
        job = wait_export(c, c.post(f"/api/reels/{REEL}/export/final-cut", json={}).json())
        assert job["state"] == "done", job["error"]
        folder = world.exports / self.FOLDER
        srt = folder / f"{self.FOLDER}.tr.srt"
        assert job["result"]["subtitles"] == [{"lang": "tr", "name": "Turkish", "path": str(srt)}]
        assert sorted(f.suffix for f in folder.iterdir()) == [".fcpxml", ".srt", ".wav"]
        # timed again, on the edit as it is now, and kept
        now = c.get(f"/api/reels/{REEL}/subtitles").json()
        assert now["out_of_date"] == {"stale": False, "reasons": []}
        after = c.get(f"/api/reels/{REEL}/subtitles/tr.srt")
        assert "x-subtitles-out-of-date" not in after.headers
        assert srt.read_text(encoding="utf-8") == after.text != before.text
        assert after.text.count(" --> ") == len(now["tracks"]["tr"]["cues"]) > 0
        plan = world.plan()
        fd = plan["frame"][0] / plan["frame"][1]
        cue, at = self.first_words(plan)[0]
        assert cue["start"] == pytest.approx(math.ceil(max(0.0, at - 0.08) / fd - 1e-6) * fd, abs=fd + 1e-4)

    def test_an_export_laid_out_differently_gets_its_own_timing(self, world):
        c = world.client
        speak_turkish(world)
        build_subtitles(world)
        stored = c.get(f"/api/reels/{REEL}/subtitles/tr.srt").text
        # the clips' own sound in Final Cut: every cut on a whole frame, so pieces start and end elsewhere
        own = planning.build(REEL, subframe_audio=False)
        assert planning.subtitle_timeline(own).tag != planning.subtitle_tag(REEL)
        job = wait_export(c, c.post(f"/api/reels/{REEL}/export/final-cut", json={"sound": "clips"}).json())
        assert job["state"] == "done", job["error"]
        written = Path(job["result"]["subtitles"][0]["path"]).read_text(encoding="utf-8")
        assert written != stored and written.count(" --> ") == stored.count(" --> ")
        # its cues are timed on its own pieces
        pieces = planning.payload(own)["pieces"]
        cue = subtitle_store.load(REEL)["source"]["cues"][-1]
        cid, seg, idx = cue["refs"][0].split(":")
        w = storage.load_project(cid).segments[int(seg)].words[int(idx)]
        at = shown_from({"pieces": pieces}, cid, w.start, w.end)
        h, m, rest = written.strip().split("\n\n")[-1].split("\n")[1].split(" --> ")[0].split(":")
        start = int(h) * 3600 + int(m) * 60 + float(rest.replace(",", "."))
        assert start == pytest.approx(max(0.0, at - 0.08), abs=2.5 / FPS)
        # what is stored (and shown in the app) stays as it was: timed on the preview's plan
        assert c.get(f"/api/reels/{REEL}/subtitles").json()["out_of_date"] == {"stale": False, "reasons": []}
        assert c.get(f"/api/reels/{REEL}/subtitles/tr.srt").text == stored

    def test_only_a_change_of_the_picture_layout_counts(self, world):
        speak_turkish(world)
        build_subtitles(world)
        tag, layout = world.plan()["tag"], planning.subtitle_tag(REEL)
        audio = storage.audio_path("clip1")
        os.utime(audio, ns=(audio.stat().st_atime_ns, audio.stat().st_mtime_ns + 5_000_000_000))
        assert world.plan()["tag"] != tag  # the sound may have changed: the preview loads it again
        assert planning.subtitle_tag(REEL) == layout  # the pieces lie where they lay
        assert world.client.get(f"/api/reels/{REEL}/subtitles").json()["out_of_date"]["stale"] is False

    def test_without_subtitles_an_export_writes_none(self, world):
        c = world.client
        job = wait_export(c, c.post(f"/api/reels/{REEL}/export/final-cut", json={"sound": "clips"}).json())
        assert job["state"] == "done" and job["result"]["subtitles"] == []
        assert [f.suffix for f in (world.exports / self.FOLDER).iterdir()] == [".fcpxml"]
        assert c.get(f"/api/reels/{REEL}/subtitles").json()["built"] is False  # and none were built on the side

    def fake_renderer(self, monkeypatch) -> dict:
        seen: dict = {}

        def fake(plan_, originals, soundtrack, out, **kw):
            seen.update(kw)
            Path(out).write_bytes(b"a video")
            return planning.video_render.RenderReport(
                path=Path(out), frames=7, duration_s=7 / 30, width=64, height=36, fps="30/1", encoder="fake",
                elapsed_s=0.1, has_audio=True)

        monkeypatch.setattr(planning.video_render, "render_video", fake)
        return seen

    def test_cues_are_burned_in_on_their_frames_and_written_as_srt(self, world, monkeypatch):
        speak_turkish(world)
        subs = build_subtitles(world)
        seen = self.fake_renderer(monkeypatch)
        res = planning.export_video(REEL, burn_subtitles="tr")
        cues = subs["tracks"]["tr"]["cues"]
        burned = seen["subtitles"]
        assert [b.lines for b in burned] == [tuple(c["lines"]) for c in cues] and len(burned) >= 6
        fd = Fraction(100, 3000)
        for b, c in zip(burned, cues):
            for got, stored in ((b.start_s, c["start"]), (b.end_s, c["end"])):
                frames = Fraction(got) / fd
                assert abs(frames - round(frames)) < Fraction(1, 10**9)  # on a frame, not a rounded time near it
                assert got == pytest.approx(stored, abs=1e-4)
        folder = world.exports / self.FOLDER
        srt = folder / f"{self.FOLDER}.tr.srt"
        assert res["burned_subtitles"] == "tr" and res["warnings"] == []
        assert res["subtitles"] == [{"lang": "tr", "name": "Turkish", "path": str(srt)}]
        assert srt.read_text(encoding="utf-8") == world.client.get(f"/api/reels/{REEL}/subtitles/tr.srt").text
        assert sorted(f.name for f in folder.iterdir()) == sorted([srt.name, f"{self.FOLDER}.mp4"])
        # without burning in: the file is still written, nothing is drawn
        res = planning.export_video(REEL)
        assert seen["subtitles"] == [] and res["burned_subtitles"] is None and len(res["subtitles"]) == 1

    def test_a_language_without_subtitles_cannot_be_burned_in(self, world, monkeypatch):
        seen = self.fake_renderer(monkeypatch)
        with pytest.raises(planning.PlanError, match="there are no Turkish subtitles"):
            planning.export_video(REEL, burn_subtitles="tr")  # never built
        speak_turkish(world)
        build_subtitles(world)
        with pytest.raises(planning.PlanError, match="there are no English subtitles"):
            planning.export_video(REEL, burn_subtitles="en")  # built, but not in that language
        assert seen == {} and not world.exports.exists()
        c = world.client
        job = wait_video(c, c.post(f"/api/reels/{REEL}/export/video", json={"burn_subtitles": "en"}).json())
        assert job["state"] == "error" and job["error"].startswith("there are no English subtitles")

    def test_cues_without_a_translation_are_reported(self, world, monkeypatch):
        speak_turkish(world, "en")
        subs = build_subtitles(world)  # Claude is off: nothing is translated
        n = len(subs["tracks"]["tr"]["cues"])
        assert subs["tracks"]["en"]["counts"]["untranslated"] == n
        seen = self.fake_renderer(monkeypatch)
        res = planning.export_video(REEL, burn_subtitles="en")
        assert seen["subtitles"] == []
        assert res["warnings"] == [{
            "code": "subtitles_untranslated",
            "message": f"{n} of {n} English subtitles are not translated yet and are missing in the video"}]
        assert [f["lang"] for f in res["subtitles"]] == ["tr"]  # no empty file for the other language

    def test_clips_that_cannot_be_planned_keep_the_cut_lists_layout(self, world):
        speak_turkish(world)
        for cid in world.ids:
            storage.audio_path(cid).unlink()  # (as stored by a version that did not keep the analysis sound)
        assert planning.reel_subtitle_timeline(REEL) is None and planning.subtitle_tag(REEL) is None
        subs = build_subtitles(world)
        assert len(subs["tracks"]["tr"]["cues"]) >= 6 and subs["out_of_date"]["stale"] is False
        assert subtitle_store.load(REEL)["built_from"]["timeline"] is None


def final_cut_titles(xml: str) -> list[tuple[int, int, str]]:
    """The project's titles as (first timeline frame, frame after the last, text)."""
    from xml.etree import ElementTree as ET

    def t(v: str) -> Fraction:
        n, _, d = v[:-1].partition("/")
        return Fraction(int(n), int(d or 1))

    out = []
    for el in ET.fromstring(xml).find(".//spine"):
        for title in el.findall("title"):
            a = t(el.get("offset")) + t(title.get("offset")) - t(el.get("start"))
            b = a + t(title.get("duration"))
            assert (a * FPS).denominator == 1 and (b * FPS).denominator == 1
            out.append((int(a * FPS), int(b * FPS), title.find(".//text-style").text))
    return sorted(out)


class TestTitlesFromTheSubtitles:
    """The Final Cut project's titles are the built subtitles of one language."""

    def export(self, world, **body) -> dict:
        c = world.client
        r = c.post(f"/api/reels/{REEL}/export/final-cut", json={"transitions": False, **body})
        assert r.status_code == 200, r.text
        job = wait_export(c, r.json())
        assert job["state"] == "done", job["error"]
        return job["result"]

    def test_one_title_per_cue_on_its_frames(self, world):
        speak_turkish(world, "en")
        build_subtitles(world)  # Claude is off: the English cues have no text yet
        res = self.export(world)
        cues = subtitle_store.load(REEL)["tracks"]["tr"]["cues"]
        assert len(cues) >= 6
        assert res["titles"] == {"from": "subtitles", "lang": "tr", "name": "Turkish", "count": len(cues)}
        got = final_cut_titles(Path(res["fcpxml"]).read_text(encoding="utf-8"))
        assert got == [(round(c["start"] * FPS), round(c["end"] * FPS), "\n".join(c["lines"])) for c in cues]
        assert not [w for w in res["warnings"] if w["code"].startswith("subtitles")]

    def test_the_choices(self, world):
        c = world.client
        url = f"/api/reels/{REEL}/export/final-cut"
        # nothing built: a language is refused at once, the default is the transcript
        r = c.post(url, json={"subtitles": "tr"})
        assert r.status_code == 400
        assert r.json()["detail"] == "there are no Turkish subtitles for titles: build the subtitles first"
        res = self.export(world)
        assert res["titles"]["from"] == "transcript" and res["titles"]["count"] > 0
        speak_turkish(world, "en")
        build_subtitles(world)
        n = len(subtitle_store.load(REEL)["tracks"]["tr"]["cues"])
        # English: none translated, so no titles, and the warning says why
        res = self.export(world, subtitles="en")
        assert res["titles"] == {"from": "subtitles", "lang": "en", "name": "English", "count": 0}
        assert final_cut_titles(Path(res["fcpxml"]).read_text(encoding="utf-8")) == []
        assert {"code": "subtitles_without_text",
                "message": f"{n} of {n} subtitles have no text yet (not translated) and were left out"} \
            in res["warnings"]
        # none at all
        res = self.export(world, subtitles=None)
        text = Path(res["fcpxml"]).read_text(encoding="utf-8")
        assert res["titles"] is None and "<title " not in text and "Basic Title" not in text
        assert dtd_errors(text) is None
        # the first subtitle language by default, and by name
        assert self.export(world)["titles"]["lang"] == "tr"
        assert self.export(world, subtitles="tr")["titles"]["count"] == n
        # a language the reel has no subtitles in
        for code, message in (("de", "there are no German subtitles for titles: the subtitles are in Turkish, "
                                     "English"),
                              ("xx", "unknown subtitle language 'xx'")):
            r = c.post(url, json={"subtitles": code})
            assert r.status_code == 400 and r.json()["detail"] == message
            with pytest.raises(planning.PlanError, match=message):
                planning.export_final_cut(REEL, sound="clips", subtitles=code)
        r = c.put(f"/api/reels/{REEL}/subtitles/settings", json={"languages": ["en", "tr"]})
        assert r.status_code == 200, r.text
        assert self.export(world)["titles"]["lang"] == "en"  # (timed again, with the order as set now)

    def test_out_of_date_subtitles_are_made_again_and_it_says_so(self, world):
        speak_turkish(world)
        build_subtitles(world)
        p = storage.load_project("clip1")
        word = next(w for w in p.segments[0].words if not w.removed)
        word.text = " Kırmızıbalık"
        storage.save_project(p)
        res = self.export(world)
        (note,) = [w for w in res["warnings"] if w["code"] == "subtitles_out_of_date"]
        assert note["message"].startswith("The subtitles were out of date (the transcript or the cuts changed in: ")
        text = Path(res["fcpxml"]).read_text(encoding="utf-8")
        assert "Kırmızıbalık" in text
        assert res["titles"]["count"] == len(subtitle_store.load(REEL)["tracks"]["tr"]["cues"])
        # a different edit alone only moves them: nothing to say
        r = world.client.put(f"/api/reels/{REEL}/plan/settings", json={"feel": "tight"})
        assert r.status_code == 200, r.text
        res = self.export(world)
        assert not [w for w in res["warnings"] if w["code"] == "subtitles_out_of_date"]

    def test_without_subtitles_the_project_is_as_before(self, world):
        from app import fcpxml_plan

        for sound in ("clips", "rendered"):
            res = self.export(world, sound=sound)
            assert res["titles"]["from"] == "transcript" and res["titles"]["count"] > 0
            rp = planning.build(REEL, subframe_audio=(sound == "rendered"))
            pairs = [(p, storage.find_source(p.id)) for p in rp.clips]
            options = fcpxml_plan.ExportOptions(audio=sound, fades=True, split_edits=False, transitions=False)
            snd = Path(res["soundtrack"]) if res["soundtrack"] else None
            before = fcpxml_plan.export_reel_from_plan(rp.reel, pairs, rp.plan, options, soundtrack=snd)
            assert Path(res["fcpxml"]).read_text(encoding="utf-8") == before.xml
        assert world.client.get(f"/api/reels/{REEL}/subtitles").json()["built"] is False


def translate_by_hand(world, leave: int | None = None) -> list[dict]:
    """Every English cue translated in the Subtitles screen (Claude is off in these
    tests), except cue `leave`, which the user leaves without a translation."""
    c = world.client
    for k, cue in enumerate(subtitle_store.load(REEL)["tracks"]["en"]["cues"]):
        if k != leave:
            r = c.put(f"/api/reels/{REEL}/subtitles/en/cues/{cue['id']}",
                      json={"text": f"Checked by hand, number {k}."})
            assert r.status_code == 200, r.text
    return subtitle_store.load(REEL)["tracks"]["en"]["cues"]


def srt_rows(text: str) -> list[tuple[int, int, str]]:
    """(start ms, end ms, text) of an .srt file."""
    def ms(stamp: str) -> int:
        h, m, rest = stamp.split(":")
        s, milli = rest.split(",")
        return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(milli)

    out = []
    for block in text.strip().split("\n\n"):
        _n, times, *lines = block.split("\n")
        a, b = times.split(" --> ")
        out.append((ms(a), ms(b), "\n".join(lines)))
    return out


class TestTitlesWithTheClipsOwnSound:
    """With the clips' own sound the Final Cut project lays the edit out on
    whole frames (its own plan): its titles are still the stored subtitles cue
    for cue, only timed where their words lie in that plan."""

    export = TestTitlesFromTheSubtitles.export

    def words_on_the_export(self) -> dict[str, subtitles.SubWord]:
        own = planning.build(REEL, subframe_audio=False)
        assert planning.subtitle_timeline(own).tag != planning.subtitle_tag(REEL)  # another layout indeed
        return {w.ref: w for w in subtitles.output_words(own.clips, subtitles.pieces_from_plan(own.plan))}

    def test_the_stored_cues_on_the_exports_own_frames(self, world):
        c = world.client
        speak_turkish(world, "en")
        build_subtitles(world)
        en = translate_by_hand(world, leave=2)
        stored = subtitle_store.load(REEL)
        side = subtitle_store.sidecar_path(REEL).read_bytes()
        words = self.words_on_the_export()
        n = len(stored["tracks"]["tr"]["cues"])
        assert n >= 6
        for lang in ("tr", "en"):
            res = self.export(world, sound="clips", subtitles=lang)
            got = final_cut_titles(Path(res["fcpxml"]).read_text(encoding="utf-8"))
            cues = [x for x in stored["tracks"][lang]["cues"] if x["lines"]]
            # cue for cue what the Subtitles screen shows: the same cues, lines, hand translations
            assert [t for _a, _b, t in got] == ["\n".join(x["lines"]) for x in cues]
            assert res["titles"]["count"] == len(got) == (n if lang == "tr" else n - 1)
            notes = [w for w in res["warnings"] if w["code"].startswith("subtitles")]
            # the cue the user left untranslated is left out, and the export says so
            assert notes == ([] if lang == "tr" else [{"code": "subtitles_without_text", "message": (
                f"1 of {n} subtitles have no text yet (not translated) and were left out")}])
            # each one appears with its first word as this project's plan places it (80 ms before, on
            # the next frame) unless the one before holds it back, never overlapping, never empty
            src = {x["id"]: x for x in stored["source"]["cues"]}
            prev_b = None
            for (a, b, _t), cue in zip(got, cues):
                w = words[src[cue["id"]]["refs"][0]]
                nominal = max(0, math.ceil((w.start - 0.08) * FPS - 1e-6))
                assert a == (nominal if prev_b is None or nominal >= prev_b + 2 else prev_b + 2)
                assert b > a
                prev_b = b
            # the .srt files next to the project are the same cues, timed as its titles
            assert [f["lang"] for f in res["subtitles"]] == ["en", "tr"]
            path = next(f["path"] for f in res["subtitles"] if f["lang"] == lang)
            rows = srt_rows(Path(path).read_text(encoding="utf-8"))
            assert [t for _a, _b, t in rows] == [t for _a, _b, t in got]
            assert [a for a, _b, _t in rows] == [round(a * 1000 / FPS) for a, _b, _t in got]
            if lang == "tr":
                assert [b for _a, b, _t in rows] == [round(b * 1000 / FPS) for _a, b, _t in got]
            screen = srt_rows(c.get(f"/api/reels/{REEL}/subtitles/{lang}.srt").text)
            assert [t for _a, _b, t in screen] == [t for _a, _b, t in rows] and screen != rows
        assert en[2]["lines"] == [] and "untranslated" in en[2]["flags"]
        # the export read them and stored nothing
        assert subtitle_store.sidecar_path(REEL).read_bytes() == side

    def test_never_grouped_again(self, world):
        """Stored cues a build on the project's own plan would group otherwise
        (here two cues the stored subtitles hold as one) are the titles as stored."""
        speak_turkish(world, "en")
        build_subtitles(world)
        translate_by_hand(world)
        path = subtitle_store.sidecar_path(REEL)
        side = json.loads(path.read_text(encoding="utf-8"))
        src = side["source"]["cues"]
        a, b = src[1], src[2]
        refs = a["refs"] + b["refs"]
        cid = subtitles.cue_id(refs[0], refs[-1])
        src[1:3] = [{**a, "id": cid, "end": b["end"], "slot_end": b["slot_end"], "refs": refs,
                     "lines": [a["text"], b["text"]], "text": f"{a['text']} {b['text']}"}]
        for lang, track in side["tracks"].items():
            x, y = track["cues"][1], track["cues"][2]
            lines = [x["text"], y["text"]] if lang == "tr" else ["Two cues as one, checked by hand."]
            track["cues"][1:3] = [{**x, "id": cid, "end": y["end"], "lines": lines, "text": " ".join(lines)}]
        path.write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
        assert world.client.get(f"/api/reels/{REEL}/subtitles").json()["out_of_date"]["stale"] is False
        for lang in ("tr", "en"):
            res = self.export(world, sound="clips", subtitles=lang)
            got = [t for _a, _b, t in final_cut_titles(Path(res["fcpxml"]).read_text(encoding="utf-8"))]
            assert got == ["\n".join(x["lines"]) for x in side["tracks"][lang]["cues"]]
        assert got[1] == "Two cues as one, checked by hand."

    def test_its_files_are_named_apart_and_leave_the_others_alone(self, world):
        """Files that share a name share a timeline: this project and the
        subtitle files timed for it do not replace the subtitle files of the
        finished video, nor the project with the finished sound."""
        speak_turkish(world)
        build_subtitles(world)
        first = self.export(world, sound="rendered", subtitles="tr")
        folder = Path(first["folder"])
        base = Path(first["fcpxml"]).stem
        assert [Path(f["path"]).name for f in first["subtitles"]] == [f"{base}.tr.srt"]
        before = {f.name: f.read_bytes() for f in folder.iterdir()}
        assert set(before) == {f"{base}.fcpxml", f"{base}.tr.srt", Path(first["soundtrack"]).name}
        # (the video's subtitle files have the same name and the same times)
        assert srt_rows(before[f"{base}.tr.srt"].decode()) == srt_rows(
            world.client.get(f"/api/reels/{REEL}/subtitles/tr.srt").text)

        res = self.export(world, sound="clips", subtitles="tr")
        own = base + planning.CLIPS_SOUND_NAME
        assert own == f"{base} (clips sound)"
        assert Path(res["fcpxml"]) == folder / f"{own}.fcpxml"
        assert [Path(f["path"]) for f in res["subtitles"]] == [folder / f"{own}.tr.srt"]
        assert {f.name for f in folder.iterdir()} == set(before) | {f"{own}.fcpxml", f"{own}.tr.srt"}
        # what was there is byte for byte what it was
        assert {name: (folder / name).read_bytes() for name in before} == before
        # and the new subtitle file is not a copy: it is timed on this project's own frames
        rows = srt_rows((folder / f"{own}.tr.srt").read_text(encoding="utf-8"))
        got = final_cut_titles(Path(res["fcpxml"]).read_text(encoding="utf-8"))
        assert [(a, t) for a, _b, t in rows] == [(round(a * 1000 / FPS), t) for a, _b, t in got]
        assert rows != srt_rows(before[f"{base}.tr.srt"].decode())

        # the other way round: the finished sound again leaves the clips-sound files alone
        mine = {name: (folder / name).read_bytes() for name in (f"{own}.fcpxml", f"{own}.tr.srt")}
        self.export(world, sound="rendered", subtitles="tr")
        assert {name: (folder / name).read_bytes() for name in mine} == mine
        assert (folder / f"{base}.tr.srt").read_bytes() == before[f"{base}.tr.srt"]

    def test_out_of_date_for_the_preview_they_are_made_again_and_it_says_so(self, world):
        c = world.client
        speak_turkish(world)
        build_subtitles(world)
        p = storage.load_project("clip1")
        word = next(w for w in p.segments[0].words if not w.removed)
        word.text = " Kırmızıbalık"
        storage.save_project(p)
        res = self.export(world, sound="clips")
        (note,) = [w for w in res["warnings"] if w["code"] == "subtitles_out_of_date"]
        assert note["message"].startswith("The subtitles were out of date (the transcript or the cuts changed in: ")
        # made again on the preview's plan and kept, as a rendered export does: the Subtitles
        # screen then shows what the titles show
        assert c.get(f"/api/reels/{REEL}/subtitles").json()["out_of_date"] == {"stale": False, "reasons": []}
        cues = subtitle_store.load(REEL)["tracks"]["tr"]["cues"]
        got = [t for _a, _b, t in final_cut_titles(Path(res["fcpxml"]).read_text(encoding="utf-8"))]
        assert got == ["\n".join(x["lines"]) for x in cues] and "Kırmızıbalık" in " ".join(got)
        # a different edit alone only moves them: nothing to say
        r = c.put(f"/api/reels/{REEL}/plan/settings", json={"feel": "tight"})
        assert r.status_code == 200, r.text
        res = self.export(world, sound="clips")
        assert not [w for w in res["warnings"] if w["code"] == "subtitles_out_of_date"]
        assert c.get(f"/api/reels/{REEL}/subtitles").json()["out_of_date"] == {"stale": False, "reasons": []}
        cues = subtitle_store.load(REEL)["tracks"]["tr"]["cues"]
        got = [t for _a, _b, t in final_cut_titles(Path(res["fcpxml"]).read_text(encoding="utf-8"))]
        assert got == ["\n".join(x["lines"]) for x in cues]

    def test_an_empty_track(self, world):
        speak_turkish(world)
        for cid in world.ids:  # every word hidden from the subtitles (the picture keeps them)
            p = storage.load_project(cid)
            for s in p.segments:
                for w in s.words:
                    w.hidden = True
            storage.save_project(p)
        build_subtitles(world)
        assert subtitle_store.load(REEL)["tracks"]["tr"]["cues"] == []
        for sound in ("clips", "rendered"):
            res = self.export(world, sound=sound, subtitles="tr")
            text = Path(res["fcpxml"]).read_text(encoding="utf-8")
            assert res["titles"]["count"] == 0 and "<title " not in text and dtd_errors(text) is None
            assert res["subtitles"] == [] and not [w for w in res["warnings"] if w["code"].startswith("subtitles")]


class TestStoppingTheServer:
    def test_running_jobs_are_asked_to_stop_and_waited_for(self, monkeypatch):
        ended_at: list[float] = []

        def work(progress, is_cancelled):
            while not is_cancelled():
                time.sleep(0.01)
            time.sleep(0.3)  # tidying up
            ended_at.append(time.monotonic())
            raise RuntimeError("stopped")

        with TestClient(main_mod.app):
            running, done = jobs.create("render"), jobs.create("export")
            done.state = JobState.done
            thread = threading.Thread(target=lambda: asyncio.run(jobs.run(running, work)))
            thread.start()
            while running.state.value != "running":
                time.sleep(0.01)
        # the client is closed: the server went through its shutdown, which waited for the job
        closed_at = time.monotonic()
        assert running.cancel_requested and not done.cancel_requested
        assert ended_at and ended_at[0] <= closed_at
        thread.join(10)
        assert running.state.value == "error"

    def test_a_job_that_does_not_stop_is_not_waited_for_for_ever(self, monkeypatch):
        monkeypatch.setattr(main_mod, "STOP_WAIT_S", 0.2)
        gate = threading.Event()
        with TestClient(main_mod.app):
            stuck = jobs.create("transcribe")
            thread = threading.Thread(target=lambda: asyncio.run(jobs.run(stuck, lambda p, c: gate.wait(20))))
            thread.start()
            while stuck.state.value != "running":
                time.sleep(0.01)
            t0 = time.monotonic()
        assert 0.15 < time.monotonic() - t0 < 2.0 and stuck.cancel_requested and stuck.state.value == "running"
        gate.set()
        thread.join(10)


class TestOlderExportNames:
    """The older exports download a file named after the video: a name with
    ı, ş or ğ used to break the answer (header values are Latin-1)."""

    def test_reel_export_with_turkish_letters(self, world):
        r = world.client.get(f"/api/reels/{REEL}/export/fcpxml")
        assert r.status_code == 200 and "<fcpxml" in r.text
        cd = r.headers["content-disposition"]
        assert 'filename="Deneme__isik___golge.fcpxml"' in cd
        assert "filename*=UTF-8''" + quote("Deneme__ışık___gölge.fcpxml", safe="") in cd

    def test_clip_export_with_turkish_letters(self, world):
        p = storage.load_project("clip1")
        p.name = "İlk çekim ğ"
        storage.save_project(p)
        r = world.client.get("/api/projects/clip1/export/fcpxml")
        assert r.status_code == 200 and "<fcpxml" in r.text
        cd = r.headers["content-disposition"]
        assert 'filename="Ilk_cekim_g.fcpxml"' in cd
        assert "filename*=UTF-8''" + quote("İlk_çekim_ğ.fcpxml", safe="") in cd


def _srcs(xml: str) -> list[str]:
    import re
    return re.findall(r'src="(file://[^"]+)"', xml)


class TestReveal:
    def test_only_exported_files(self, world, monkeypatch):
        opened = []
        monkeypatch.setattr(plan_api.subprocess, "Popen", lambda cmd, **k: opened.append(cmd))
        monkeypatch.setattr(plan_api.shutil, "which", lambda name: "/usr/bin/xdg-open")
        monkeypatch.setattr(plan_api.sys, "platform", "linux")
        c = world.client
        world.exports.mkdir()
        f = world.exports / "a.fcpxml"
        f.write_text("x")
        assert c.post("/api/reveal", json={"path": str(f)}).json() == {"opened": True, "path": str(f)}
        assert opened == [["/usr/bin/xdg-open", str(world.exports)]]
        assert c.post("/api/reveal", json={"path": "/etc/passwd"}).status_code == 400
        assert c.post("/api/reveal", json={"path": str(world.exports / ".." / "x")}).status_code == 400
        assert c.post("/api/reveal", json={"path": str(world.exports / "gone.fcpxml")}).status_code == 404
        monkeypatch.setattr(plan_api.sys, "platform", "darwin")
        c.post("/api/reveal", json={"path": str(f)})
        assert opened[-1] == ["open", "-R", str(f)]
        assert len(opened) == 2
