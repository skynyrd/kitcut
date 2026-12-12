"""Shorts (app/shorts.py, app/shorts_api.py): vertical clips of the valuable
moments of a reel's finished video.

Two clips with real picture and sound are made with ffmpeg. Their speech is
synthetic (tests/engine_synth.py) with Turkish words in sentences; their
picture tells every frame apart: a grey band at the top whose level is the
source frame number (mod 24), below it the left third red, the middle green
and the right third blue, so the crop of a vertical short can be seen too.
Claude is the test stand-in (tests/stub_claude.py), never the real one."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import threading
import time
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import ffmpeg_utils, llm, plan_api, planning, shorts, shorts_api, storage, subtitles
from app import main as main_mod
from app.engine import plan as P
from app.engine import render, video_render
from app.engine.audio_io import WavReader, write_wav
from app.models import Reel
from tests import stub_claude
from tests.engine_synth import talk_project, talk_scene
from tests.test_planning import ffmpeg, put_overlay, streams

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="ffmpeg not installed")

FPS = 30
REEL = "reel1"
W0, H0 = 192, 108
BAND = 27  # rows of the grey band that tells the frame
LEVEL = 8  # grey steps per frame
VOCAB = ("bugün", "size", "çok", "önemli", "bir", "şey", "anlatacağım", "ışık", "gölge", "kamera", "değişiyor",
         "güzel", "işte", "öğrendim", "çalışırken", "doğru", "yanlış", "ılık", "üzüm", "şimdi", "iğne", "görüntü",
         "sonra", "kısa", "ilginç", "özellikle", "gerçekten", "ışığı")


def tr_cap(word: str) -> str:
    return {"i": "İ", "ı": "I"}.get(word[0], word[0].upper()) + word[1:]


def picture() -> str:
    """The lavfi source of the test picture (see the module docstring)."""
    band = f"16+mod(N,24)*{LEVEL}"

    def channel(inside: str) -> str:
        return f"'if(lt(Y,{BAND}),{band},if({inside},210,25))'"

    return (f"nullsrc=s={W0}x{H0}:r={FPS},format=rgb24,geq=r={channel('lt(X,64)')}"
            f":g={channel('between(X,64,127)')}:b={channel('gte(X,128)')}")


@pytest.fixture(scope="module")
def footage(tmp_path_factory):
    """Two clips of about 16 s: 192x108 at 30 fps (lossless), uncompressed 48
    kHz sound (the first mono, the second stereo), and each clip's sound as
    the app extracts it for analysis."""
    d = tmp_path_factory.mktemp("shoot")
    clips = []
    for name, seed, stereo in (("C0001.mov", 21, False), ("C0002.mov", 22, True)):
        talk = talk_scene(seed, -60.0, n_words=30)
        x = talk.scene.x.astype(np.float32)
        frames = int(len(x) / talk.scene.sr * FPS)
        speech = d / f"{name}.speech.wav"
        write_wav(speech, x, talk.scene.sr, bits=16)
        video = d / name
        sound = ["-af", "pan=stereo|c0=c0|c1=0.5*c0"] if stereo else ["-ac", "1"]
        ffmpeg("-f", "lavfi", "-i", picture(), "-i", str(speech), "-frames:v", str(frames),
               "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-pix_fmt", "yuv420p",
               *sound, "-ar", "48000", "-c:a", "pcm_s16le", str(video))
        analysis = d / f"{name}.analysis.wav"
        ffmpeg_utils.extract_audio(video, analysis)
        clips.append(SimpleNamespace(path=video, talk=talk, stereo=stereo, frames=frames, analysis=analysis))
    return clips


def turkish(p, talk, offset: int) -> None:
    """Turkish words in sentences instead of the synthetic "w1 w2" (same times)."""
    words = p.segments[0].words
    for i, (w, tw) in enumerate(zip(words, talk.words, strict=True)):
        base = VOCAB[(i * 5 + offset) % len(VOCAB)]
        if i == 0 or talk.words[i - 1].cls == "sentence":
            base = tr_cap(base)
        w.text = " " + base + {"sentence": ".", "clause": ","}.get(tw.cls, "")
    p.segments[0].text = "".join(w.text for w in words).strip()
    p.language = "tr"


def add_clip(clip, cid: str, *, offset: int, link: Path):
    p = talk_project(clip.talk, clip_id=cid, fps=float(FPS), seed=0)
    p.name = p.source_filename = clip.path.name
    p.width, p.height, p.audio_rate, p.reel_id = W0, H0, 48000, REEL
    turkish(p, clip.talk, offset)
    storage.ensure_project_dir(cid)
    storage.source_path(cid, clip.path.suffix).symlink_to(link)
    shutil.copy(clip.analysis, storage.audio_path(cid))
    storage.save_project(p)
    return p


@pytest.fixture
def world(footage, monkeypatch, tmp_path):
    """A reel of the two clips in the test's own data folder, and a client."""
    exports = tmp_path / "exports"
    monkeypatch.setenv("KITCUT_EXPORT_DIR", str(exports))
    monkeypatch.setenv("KITCUT_LLM", "off")
    monkeypatch.setattr(llm, "_status_cache", None)
    monkeypatch.setattr(planning, "_plans", OrderedDict())
    monkeypatch.setattr(planning, "_features", OrderedDict())
    monkeypatch.setattr(planning, "_warming", {})
    monkeypatch.setattr(planning, "_pictures", {})
    monkeypatch.setattr(plan_api, "_export_jobs", {})
    monkeypatch.setattr(plan_api, "_video_jobs", {})
    monkeypatch.setattr(shorts_api, "_propose_jobs", {})
    monkeypatch.setattr(shorts_api, "_render_jobs", {})
    monkeypatch.setattr(main_mod, "_enqueue_proxy", lambda cid: None)
    drive, away = tmp_path / "drive", tmp_path / "drive.unplugged"
    drive.mkdir()
    ids = ["clip1", "clip2"]
    for k, (cid, clip) in enumerate(zip(ids, footage, strict=True)):
        os.link(clip.path, drive / clip.path.name)
        add_clip(clip, cid, offset=11 * k, link=drive / clip.path.name)
    storage.save_reel(Reel(id=REEL, name="Kısa: ışık", clip_ids=ids))
    warm: list[threading.Thread] = []
    real_warm = planning.warm_sound

    def warm_sound(rp):
        t = real_warm(rp)
        if t is not None:
            warm.append(t)
        return t

    monkeypatch.setattr(planning, "warm_sound", warm_sound)
    with TestClient(main_mod.app) as client:
        w = SimpleNamespace(client=client, ids=ids, footage=footage, exports=exports, tmp=tmp_path,
                            unplug=lambda: drive.rename(away), replug=lambda: away.rename(drive))
        w.plan = lambda: client.get(f"/api/reels/{REEL}/plan").json()
        w.shorts = lambda: client.get(f"/api/reels/{REEL}/shorts").json()
        yield w
        for t in warm:
            t.join(30)


FOLDER = "Kısa_ ışık"


def layout() -> shorts.Layout:
    return shorts.Layout(planning.build(REEL))


def make(world, f0: int, f1: int, **fields) -> dict:
    """A short made by hand over finished frames f0 .. f1-1."""
    r = world.client.post(f"/api/reels/{REEL}/shorts", json={"start": f0 / FPS, "end": f1 / FPS, **fields})
    assert r.status_code == 200, r.text
    return r.json()["short"]


def row(world, short_id: str) -> dict:
    return next(r for r in world.shorts()["shorts"] if r["id"] == short_id)


def pieces_of(lay: shorts.Layout, clip_id: str) -> list:
    return lay.by_clip[clip_id]


def shown_at(plan: dict, clip_id: str, t: float) -> int | None:
    """The finished frame that shows source second `t` of a clip (None: cut)."""
    for p in plan["pieces"]:
        if p["clip_id"] == clip_id and p["src_start"] - 1e-6 <= t < p["src_end"] - 1e-6:
            return round((p["out_start"] + t - p["src_start"]) * FPS)
    return None


def ends_at(plan: dict, clip_id: str, t: float) -> int | None:
    """The finished frame position where source second `t` of a clip ends (None: cut)."""
    for p in plan["pieces"]:
        if p["clip_id"] == clip_id and p["src_start"] + 1e-6 < t <= p["src_end"] + 1e-6:
            return round((p["out_start"] + t - p["src_start"]) * FPS)
    return None


def next_kept(plan: dict, clip_id: str, t: float) -> int:
    return min(round(p["out_start"] * FPS) for p in plan["pieces"] if p["clip_id"] == clip_id and p["src_start"] > t)


def last_kept(plan: dict, clip_id: str, t: float) -> int:
    return max(round(p["out_end"] * FPS) for p in plan["pieces"] if p["clip_id"] == clip_id and p["src_end"] < t)


def set_cuts(world, clip_id: str, cuts: list) -> None:
    r = world.client.put(f"/api/projects/{clip_id}/cuts", json=[c if isinstance(c, dict) else c.model_dump()
                                                                for c in cuts])
    assert r.status_code == 200, r.text


def add_cut(world, clip_id: str, a: float, b: float) -> None:
    p = storage.load_project(clip_id)
    set_cuts(world, clip_id, [*p.cuts, {"id": f"hand{a:.3f}", "start": a, "end": b, "source": "manual"}])


def find_word(clip_id: str, t: float):
    """(segment id, word index, word) of the clip's word around source second `t`."""
    p = storage.load_project(clip_id)
    for seg in p.segments:
        for i, w in enumerate(seg.words):
            if w.start <= t <= w.end:
                return seg.id, i, w
    raise AssertionError(f"no word at {t}")


def remove_words(world, clip_id: str, refs: list[tuple[int, int]]) -> None:
    r = world.client.put(f"/api/projects/{clip_id}/removed-words", json={"removed": refs})
    assert r.status_code == 200, r.text


# ---------------------------------------------------------------------------
# Where they are kept, and the settings
# ---------------------------------------------------------------------------
class TestSidecarAndSettings:
    def test_the_sidecar_is_not_a_reel_and_goes_with_it(self, world):
        s = make(world, 30, 120)
        path = shorts.sidecar_path(REEL)
        assert path == storage.REELS_DIR / f"{REEL}.shorts.json" and path.is_file()
        data = json.loads(path.read_text())
        assert "id" not in data and "name" not in data and [x["id"] for x in data["shorts"]] == [s["id"]]
        assert [r.id for r in storage.list_reels()] == [REEL]
        assert [r["id"] for r in world.client.get("/api/reels").json()] == [REEL]
        assert world.client.delete(f"/api/reels/{REEL}").status_code == 200
        assert not path.exists()
        assert world.client.get(f"/api/reels/{REEL}/shorts").status_code == 404
        assert world.client.post(f"/api/reels/{REEL}/shorts", json={"start": 1, "end": 5}).status_code == 404

    def test_a_broken_sidecar_reads_as_empty(self, world):
        path = shorts.sidecar_path(REEL)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{not json")
        assert world.shorts()["shorts"] == []
        path.write_text(json.dumps({"settings": {"min_s": 1, "max_s": 2, "count": "x"},
                                    "shorts": [{"id": "a"}, "b", {"id": "c", "start": {"clip_id": "clip1", "t": 1},
                                                                  "end": {"clip_id": "clip1", "t": 4}}]}))
        body = world.shorts()
        assert body["settings"] == shorts.DEFAULT_SETTINGS  # (values out of range: the defaults)
        assert [r["id"] for r in body["shorts"]] == ["c"]

    def test_settings(self, world):
        body = world.shorts()
        lay = layout()
        assert body["settings"] == {"min_s": 15.0, "max_s": 60.0, "count": None}
        assert body["count"] == {"auto": 3, "effective": 3}  # about 40 s of video: the least
        assert body["duration"] == pytest.approx(lay.total / FPS, abs=1e-6)
        assert Fraction(*body["frame"]) == Fraction(1, FPS)
        assert body["shorts"] == [] and body["proposal"] is None
        assert body["propose_job"] is None and body["render_job"] is None
        assert body["llm"]["enabled"] is False and body["llm"]["available"] is False
        assert body["spoken"] == "tr" and body["folder"] == str(world.exports / FOLDER / "shorts")

        def put(**b):
            return world.client.put(f"/api/reels/{REEL}/shorts/settings", json=b)

        r = put(count=5, min_s=20)
        assert r.status_code == 200, r.text
        assert r.json()["settings"] == {"min_s": 20.0, "max_s": 60.0, "count": 5}
        assert r.json()["count"] == {"auto": 3, "effective": 5}
        assert put(max_s=90).json()["settings"] == {"min_s": 20.0, "max_s": 90.0, "count": 5}  # the others stay
        r = put(count=None)  # back to automatic
        assert r.json()["settings"]["count"] is None and r.json()["count"]["effective"] == 3
        for bad, message in (({"min_s": 2}, "min_s must be between 3 and 120"),
                             ({"min_s": 121}, "min_s must be between 3 and 120"),
                             ({"max_s": 181}, "max_s must be between 5 and 180"),
                             ({"min_s": 60, "max_s": 64}, "max_s must be at least 5 s more than min_s"),
                             ({"count": 0}, "count must be between 1 and 20"),
                             ({"count": 21}, "count must be between 1 and 20"),
                             ({"min_s": None}, "min_s must be a number")):
            r = put(**bad)
            assert (r.status_code, r.json()["detail"]) == (400, message), bad
        assert put(count=2.5).status_code == 422 and put(min_s="kısa").status_code == 422
        assert world.shorts()["settings"] == {"min_s": 20.0, "max_s": 90.0, "count": None}  # nothing refused was kept
        with pytest.raises(shorts.ShortsError, match="unknown setting 'length'"):
            shorts.update_settings(REEL, {"length": 3})
        assert [shorts.auto_count(s) for s in (0, 40, 299, 301, 600, 900, 1200, 7200)] == [3, 3, 3, 3, 5, 8, 10, 10]


# ---------------------------------------------------------------------------
# A short is attached to the footage: it follows the edit
# ---------------------------------------------------------------------------
class TestFollowingTheEdit:
    def test_a_short_made_by_hand_lies_where_it_was_made(self, world):
        lay = layout()
        p1 = pieces_of(lay, "clip1")
        f0, f1 = p1[1].f + 10, p1[2].f + 20  # across a cut
        s = make(world, f0, f1, title="  Işık ve gölge  ", hook="Bunu bilmiyordun")
        sd = Fraction(1, FPS)
        assert s["frames"] == [f0, f1]
        assert (s["out_start"], s["out_end"], s["duration"]) == (round(f0 / FPS, 6), round(f1 / FPS, 6),
                                                                 round((f1 - f0) / FPS, 6))
        assert s["start"] == {"clip_id": "clip1", "t": round(float(p1[1].src + 10 * sd), 6)}
        assert s["end"] == {"clip_id": "clip1", "t": round(float(p1[2].src + 20 * sd), 6)}
        assert (s["title"], s["hook"], s["origin"], s["edited"], s["crop_x"], s["subtitles"], s["language"],
                s["language_auto"], s["hidden"], s["number"], s["render"], s["score"]) == (
            "Işık ve gölge", "Bunu bilmiyordun", "manual", False, 0.5, True, "tr", True, None, 1, None, None)
        assert (s["start_moved"], s["end_moved"]) == (False, False)
        words = shorts.video_words(lay.rp)
        inside = [w.text for w in words if f0 / FPS <= (w.start + w.end) / 2 < f1 / FPS]
        assert inside and s["text"] == " ".join(inside)
        # stored with the original it comes from (to be found again after a split)
        stored = shorts.load(REEL)["shorts"][0]
        assert stored["start"]["source"] == stored["end"]["source"] == os.path.realpath(storage.find_source("clip1"))

    def test_a_cut_taken_back_inside_it(self, world):
        lay = layout()
        p1 = pieces_of(lay, "clip1")
        s = make(world, p1[1].f + 10, p1[2].f + 20)
        gap = (float(p1[1].end(lay.sd)), float(p1[2].src))  # what the cut between the two pieces took out
        p = storage.load_project("clip1")
        keep = [c for c in p.cuts if c.end <= gap[0] - 0.01 or c.start >= gap[1] + 0.01]
        assert len(keep) < len(p.cuts)
        set_cuts(world, "clip1", keep)
        plan = world.plan()
        r = row(world, s["id"])
        assert r["frames"] == [shown_at(plan, "clip1", s["start"]["t"]), ends_at(plan, "clip1", s["end"]["t"])]
        assert gap[1] - gap[0] > 0.1
        assert r["duration"] == pytest.approx(s["duration"] + gap[1] - gap[0], abs=1e-4)  # the pause is back in it
        assert (r["start_moved"], r["end_moved"], r["hidden"]) == (False, False, None)
        assert r["text"] == s["text"]  # the same words

    def test_its_first_and_last_words_removed(self, world):
        lay = layout()
        words = shorts.video_words(lay.rp)
        clip1 = [w for w in words if w.clip_id == "clip1"]
        first, last = clip1[6], clip1[14]
        # it starts and ends in the middle of a word
        f0 = round((first.start + first.end) / 2 * FPS)
        f1 = round((last.start + last.end) / 2 * FPS)
        s = make(world, f0, f1)
        a, b = s["start"]["t"], s["end"]["t"]
        seg_a, i_a, w_a = find_word("clip1", a)
        seg_b, i_b, w_b = find_word("clip1", b)
        assert w_a.text.strip() == first.text and w_b.text.strip() == last.text
        remove_words(world, "clip1", [(seg_a, i_a), (seg_b, i_b)])
        plan = world.plan()
        assert shown_at(plan, "clip1", a) is None and ends_at(plan, "clip1", b) is None  # both moments are cut
        r = row(world, s["id"])
        assert r["frames"] == [next_kept(plan, "clip1", a), last_kept(plan, "clip1", b)]
        assert (r["start_moved"], r["end_moved"], r["hidden"]) == (True, True, None)
        assert first.text not in r["text"].split()[:1] and r["text"].split()[-1] != last.text
        # put back: where it was
        remove_words(world, "clip1", [])
        r = row(world, s["id"])
        assert (r["frames"], r["start_moved"], r["end_moved"]) == ([f0, f1], False, False)

    def test_its_clip_taken_out_of_the_reel_and_put_back(self, world):
        lay = layout()
        p1, p2 = pieces_of(lay, "clip1"), pieces_of(lay, "clip2")
        inside = make(world, p2[1].f + 5, p2[2].f + 40)
        across = make(world, p1[-1].f + 30, p2[0].f + 20)  # from the end of clip1 into clip2
        c = world.client
        assert c.delete(f"/api/reels/{REEL}/videos/clip2").status_code == 200
        rows = {r["id"]: r for r in world.shorts()["shorts"]}
        assert (rows[inside["id"]]["hidden"], rows[inside["id"]]["frames"], rows[inside["id"]]["number"]) == (
            shorts.HIDDEN_START_CLIP, None, None)
        assert rows[across["id"]]["hidden"] == shorts.HIDDEN_END_CLIP
        reel = storage.load_reel(REEL)
        reel.clip_ids = ["clip1", "clip2"]
        storage.save_reel(reel)
        rows = {r["id"]: r for r in world.shorts()["shorts"]}
        assert rows[inside["id"]]["frames"] == inside["frames"] and rows[inside["id"]]["hidden"] is None
        assert rows[across["id"]]["frames"] == across["frames"]
        # the clip it starts in goes: hidden again, for that reason
        assert c.delete(f"/api/reels/{REEL}/videos/clip1").status_code == 200
        assert row(world, across["id"])["hidden"] == shorts.HIDDEN_START_CLIP

    def test_clips_reordered_so_that_its_end_comes_first(self, world):
        lay = layout()
        p1, p2 = pieces_of(lay, "clip1"), pieces_of(lay, "clip2")
        across = make(world, p1[-1].f + 30, p2[0].f + 20)
        inside = make(world, p2[1].f, p2[2].f + 30)
        c = world.client
        assert c.put(f"/api/reels/{REEL}/order", json={"clip_ids": ["clip2", "clip1"]}).status_code == 200
        body = world.shorts()
        rows = {r["id"]: r for r in body["shorts"]}
        assert rows[across["id"]]["hidden"] == shorts.HIDDEN_ORDER
        plan = world.plan()
        assert rows[inside["id"]]["frames"] == [shown_at(plan, "clip2", inside["start"]["t"]),
                                                ends_at(plan, "clip2", inside["end"]["t"])]
        assert rows[inside["id"]]["frames"][0] < inside["frames"][0]  # clip2 now plays first
        assert [r["id"] for r in body["shorts"]] == [inside["id"], across["id"]]  # hidden ones last
        assert c.put(f"/api/reels/{REEL}/order", json={"clip_ids": ["clip1", "clip2"]}).status_code == 200
        assert row(world, across["id"])["frames"] == across["frames"]

    def test_everything_or_nearly_everything_of_it_cut(self, world):
        lay = layout()
        p1 = pieces_of(lay, "clip1")
        whole = make(world, p1[2].f + 5, p1[2].f + 45)
        nearly = make(world, p1[3].f + 10, p1[3].f + 70)
        add_cut(world, "clip1", float(p1[2].src) - 0.05, float(p1[2].end(lay.sd)) + 0.05)
        a = nearly["start"]["t"]
        add_cut(world, "clip1", a + 0.4, nearly["end"]["t"] + 0.3)  # leaves about 0.4 s of it
        rows = {r["id"]: r for r in world.shorts()["shorts"]}
        assert (rows[whole["id"]]["hidden"], rows[whole["id"]]["frames"]) == (shorts.HIDDEN_CUT, None)
        assert rows[nearly["id"]]["hidden"] == shorts.HIDDEN_SHORT
        with pytest.raises(planning.PlanError, match="cannot be rendered: everything between its start and"):
            shorts.render_short(REEL, whole["id"])

    def test_room_tone_at_a_cut_inside_it_makes_its_file_out_of_date(self, world):
        lay = layout()
        plan = lay.rp.plan
        inside = next(m for m in plan.seams if m.kind != "junction")
        other = next(m for m in reversed(plan.seams) if m.kind != "junction" and m.left > inside.left + 3)
        f0 = lay.pieces[inside.left].f + lay.pieces[inside.left].n - 10
        f1 = lay.pieces[inside.left + 1].f + 10
        before = lay.range_tag(f0, f1)
        cid = plan.segments[other.left].clip_id
        other.patches.append(P.Patch(clip_id=cid, start=1.0, end=1.1, tone=3.0, fade_in=0.01, fade_out=0.01))
        assert lay.range_tag(f0, f1) == before  # a cut elsewhere in the video
        cid = plan.segments[inside.left].clip_id
        inside.patches.append(P.Patch(clip_id=cid, start=1.0, end=1.1, tone=3.0, fade_in=0.01, fade_out=0.01))
        one = lay.range_tag(f0, f1)
        assert one != before
        inside.patches[-1] = P.Patch(clip_id=cid, start=1.0, end=1.1, tone=3.5, fade_in=0.01, fade_out=0.01)
        assert lay.range_tag(f0, f1) not in (before, one)

    def test_a_split_and_a_merge_in_the_middle_of_it(self, world):
        lay = layout()
        p1 = pieces_of(lay, "clip1")
        s = make(world, p1[1].f + 10, p1[3].f + 20)
        t_split = float(p1[2].src) + 0.5
        c = world.client
        r = c.post("/api/projects/clip1/split", json={"t": t_split})
        assert r.status_code == 200, r.text
        twin = storage.load_reel(REEL).clip_ids[1]
        plan = world.plan()
        got = row(world, s["id"])
        assert got["hidden"] is None
        assert got["frames"] == [shown_at(plan, "clip1", s["start"]["t"]), ends_at(plan, twin, s["end"]["t"])]
        assert got["text"] == s["text"]
        # changed while split: its end is stored on the second half, found again after the merge
        r = c.put(f"/api/reels/{REEL}/shorts/{s['id']}", json={"end": got["out_end"] - 1.0})
        assert r.status_code == 200, r.text
        assert r.json()["short"]["end"]["clip_id"] == twin
        assert c.post(f"/api/reels/{REEL}/merge", json={"left_id": "clip1"}).status_code == 200
        assert storage.load_reel(REEL).clip_ids == ["clip1", "clip2"]
        plan = world.plan()
        got = row(world, s["id"])
        assert got["hidden"] is None and got["end"]["clip_id"] == twin
        assert got["frames"][1] == ends_at(plan, "clip1", got["end"]["t"])


# ---------------------------------------------------------------------------
# Made and changed by hand
# ---------------------------------------------------------------------------
class TestByHand:
    def test_making_one_and_what_is_refused(self, world, monkeypatch):
        c = world.client
        lay = layout()
        url = f"/api/reels/{REEL}/shorts"
        s = make(world, 0, 150)
        words = shorts.video_words(lay.rp)
        assert s["title"] == " ".join(w.text for w in words[:6]).strip(" ,;:")  # its first words
        assert s["start"] == {"clip_id": "clip1", "t": round(float(lay.pieces[0].src), 6)}
        for body, message in (({"start": 5, "end": 5}, "the end of a short must come after its start"),
                              ({"start": 5, "end": 5.9}, "a short must be at least 1 s long"),
                              ({"start": 5, "end": 900}, "end 900 s lies outside the video"),
                              ({"start": -1, "end": 3}, "start -1 s lies outside the video"),
                              ({"start": 1, "end": 4, "crop_x": 1.5}, "crop_x must be a number from 0"),
                              ({"start": 1, "end": 4, "language": "xx"}, "unknown subtitle language 'xx'")):
            r = c.post(url, json=body)
            assert r.status_code == 400 and r.json()["detail"].startswith(message), (body, r.text)
        assert c.post(url, json={"start": 1}).status_code == 422
        monkeypatch.setattr(shorts, "MAX_SHORT_S", 10.0)
        r = c.post(url, json={"start": 1, "end": 12})
        assert r.status_code == 400 and r.json()["detail"].startswith("a short can be at most 10 s long")
        assert len(world.shorts()["shorts"]) == 1

    def test_changing_and_deleting_one(self, world):
        c = world.client
        s = make(world, 60, 400, title="Eski")
        url = f"/api/reels/{REEL}/shorts/{s['id']}"
        r = c.put(url, json={"title": "Yeni başlık", "hook": "İzle!", "crop_x": 0.25, "subtitles": False,
                             "language": "EN"})
        assert r.status_code == 200, r.text
        got = r.json()["short"]
        assert (got["title"], got["hook"], got["crop_x"], got["subtitles"], got["language"], got["language_auto"],
                got["edited"], got["frames"]) == ("Yeni başlık", "İzle!", 0.25, False, "en", False, True, [60, 400])
        assert got["updated_at"] >= got["created_at"] and r.json()["shorts"][0]["id"] == s["id"]
        got = c.put(url, json={"start": 3.0}).json()["short"]  # one end alone: the other stays
        assert got["frames"] == [90, 400]
        got = c.put(url, json={"end": 10.0, "language": None}).json()["short"]
        assert got["frames"] == [90, 300] and (got["language"], got["language_auto"]) == ("tr", True)
        for body, message in (({"start": 12.0}, "the end of a short must come after its start"),
                              ({"crop_x": None}, "crop_x cannot be empty"),
                              ({"title": 5}, None)):
            r = c.put(url, json=body)
            assert r.status_code in (400, 422) and (message is None or r.json()["detail"] == message), r.text
        assert c.put(f"/api/reels/{REEL}/shorts/nope", json={"title": "x"}).status_code == 404
        assert c.delete(url).status_code == 200
        assert world.shorts()["shorts"] == []
        assert c.delete(url).status_code == 404
        with pytest.raises(shorts.ShortsError, match="'origin' cannot be changed"):
            shorts.update_short(REEL, s["id"], {"origin": "claude"})

    def test_numbered_in_playing_order(self, world):
        late = make(world, 600, 700, title="Sonra")
        early = make(world, 100, 200, title="Önce")
        same_start = make(world, 100, 160, title="Kısa olan")
        body = world.shorts()
        assert [(r["id"], r["number"]) for r in body["shorts"]] == [
            (same_start["id"], 1), (early["id"], 2), (late["id"], 3)]


# ---------------------------------------------------------------------------
# The finished video's sentences, and the edges of a proposed short
# ---------------------------------------------------------------------------
def sw(text: str, start: float, end: float) -> subtitles.SubWord:
    return subtitles.SubWord(text, start, end, lang="tr")


class TestSentencesAndEdges:
    def test_sentences_end_where_the_subtitles_find_sentence_ends(self):
        words = [sw("Bugün", 0.0, 0.4), sw("geldim.", 0.5, 0.9), sw("Işık", 1.5, 1.8), sw("değişti.", 1.9, 2.3),
                 sw("ama", 2.5, 2.7), sw("biraz.", 2.8, 3.0), sw("3", 3.5, 3.7), sw("kere", 3.8, 4.0)]
        got = shorts.sentences(words, "tr")
        assert [(s.number, s.first, s.last, s.text) for s in got] == [
            (1, 0, 1, "Bugün geldim."), (2, 2, 5, "Işık değişti. ama biraz."), (3, 6, 7, "3 kere")]
        assert (got[1].start, got[1].end) == (1.5, 3.0)
        assert shorts.transcript_lines(got)[1] == "[2] 0:01.5-0:03.0 Işık değişti. ama biraz."
        assert shorts._clock(3725.44) == "1:02:05.4"

    def test_a_long_run_without_sentence_ends_is_split_at_a_clause(self):
        words, t = [], 0.0
        for i in range(60):  # 30 s of speech, a comma after word 24
            words.append(sw(f"kelime{i}" + ("," if i == 24 else ""), t, t + 0.4))
            t += 0.5
        got = shorts.sentences(words, "tr")
        assert [(s.first, s.last) for s in got][0] == (0, 24)
        assert all(s.end - s.start <= shorts.MAX_SENTENCE_S for s in got)
        assert [w for s in got for w in range(s.first, s.last + 1)] == list(range(60))

    def test_the_edges_lead_and_tail(self):
        sd = Fraction(1, 30)
        words = [sw("a", 1.00, 1.50), sw("b", 2.00, 2.50), sw("c", 2.60, 3.10), sw("d", 3.20, 3.50),
                 sw("e", 5.00, 5.40)]
        # alone: a quarter second before, half a second after, on whole frames
        assert shorts.snap_frames(words, 1, 3, sd, 300) == (math.floor((2.0 - 0.25) * 30), math.ceil((3.5 + 0.5) * 30))
        # a neighbour close by: half the gap at most, never into it
        tight = [sw("a", 1.00, 1.90), sw("b", 2.00, 2.50), sw("c", 2.55, 2.70)]
        f0, f1 = shorts.snap_frames(tight, 1, 1, sd, 300)
        assert (f0, f1) == (math.floor(1.95 * 30), math.ceil(2.525 * 30))
        assert f0 / 30 >= 1.90 and f1 / 30 <= 2.55 and f0 / 30 <= 2.0 and f1 / 30 >= 2.5
        # the very start and end of the video
        assert shorts.snap_frames([sw("a", 0.1, 0.5)], 0, 0, sd, 20) == (0, 20)
        # touching words: the short still holds all of its own
        touching = [sw("a", 1.0, 2.013), sw("b", 2.013, 3.0), sw("c", 3.0, 3.5)]
        f0, f1 = shorts.snap_frames(touching, 1, 1, sd, 300)
        assert f0 / 30 <= 2.013 and f1 / 30 >= 3.0


# ---------------------------------------------------------------------------
# Proposals from Claude (the stand-in)
# ---------------------------------------------------------------------------
@pytest.fixture
def claude(world, tmp_path, monkeypatch):
    """The stand-in for the `claude` command, recording every call."""
    keep = {k: os.environ[k] for k in ("KITCUT_EXPORT_DIR", "KITCUT_MEMES_DIR") if k in os.environ}
    stub_claude.clean_env(monkeypatch)
    for k, v in keep.items():
        monkeypatch.setenv(k, v)
    exe = stub_claude.install(tmp_path)
    monkeypatch.setenv("KITCUT_CLAUDE_BIN", str(exe))
    monkeypatch.setenv("KITCUT_STUB_MODE", "ok")
    record = tmp_path / "calls.jsonl"
    monkeypatch.setenv("KITCUT_STUB_RECORD", str(record))
    monkeypatch.setattr(llm, "_status_cache", None)

    def answer(items: list[dict]) -> None:
        monkeypatch.setenv("KITCUT_STUB_OUTPUT", json.dumps({"shorts": items}))

    def calls() -> list[dict]:
        if not record.exists():
            return []
        return [json.loads(line) for line in record.read_text().splitlines()]

    return SimpleNamespace(answer=answer, calls=calls, record=record)


def wait_job(world, started: dict, which: str, limit: float = 60.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < limit:
        job = world.shorts()[which]
        if job and job["id"] == started["job_id"] and job["state"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError("the job did not end")


def propose(world) -> dict:
    r = world.client.post(f"/api/reels/{REEL}/shorts/propose")
    assert r.status_code == 200, r.text
    job = wait_job(world, r.json(), "propose_job")
    job["started"] = r.json()
    return job


def moment(first: int, last: int, title: str, score: float = 0.8, **more) -> dict:
    return {"first": first, "last": last, "title": title, "hook": f"{title}: izle", "why": "It stands alone.",
            "score": score, **more}


def video_sentences() -> tuple[list, list]:
    words = shorts.video_words(planning.build(REEL))
    return words, shorts.sentences(words, "tr")


def span(sents, a: int, b: int) -> float:
    return sents[b - 1].end - sents[a - 1].start


class TestProposals:
    def test_what_claude_is_asked(self, world, claude):
        # a word the user removed, and a word a cut took out, are not in the transcript
        p = storage.load_project("clip1")
        removed, cut = p.segments[0].words[8], p.segments[0].words[20]
        removed.text, cut.text = " kaldırılan", " kesilen"
        removed.removed = True
        storage.save_project(p)
        add_cut(world, "clip1", cut.start - 0.02, cut.end + 0.02)
        claude.answer([])
        job = propose(world)
        assert job["state"] == "done", job["error"]
        call, = claude.calls()
        args, stdin = call["args"], call["stdin"]
        assert args[args.index("--system-prompt") + 1] == shorts.SYSTEM_PROMPT
        assert json.loads(args[args.index("--json-schema") + 1]) == shorts.SCHEMA
        words, sents = video_sentences()
        n = len(sents)
        assert stdin.startswith(
            "Choose the 3 best moments of this video for short vertical videos (fewer if fewer really work on their "
            "own). Each moment must last between 15 and 59 seconds, measured from the start time of its first "
            f"sentence to the end time of its last sentence. Use only sentence numbers from 1 to {n}. Write the "
            "titles and hooks in Turkish.\n\nTRANSCRIPT of the finished video (")
        lines = stdin.split("\n\n", 1)[1].splitlines()[1:]
        assert len(lines) == n and n >= 6
        texts = []
        for k, line in enumerate(lines, 1):
            head, text = line.split(" ", 2)[:2], line.split(" ", 2)[2]
            assert head[0] == f"[{k}]"
            a, b = head[1].split("-")
            sa = int(a.split(":")[0]) * 60 + float(a.split(":")[1])
            sb = int(b.split(":")[0]) * 60 + float(b.split(":")[1])
            assert sa == pytest.approx(sents[k - 1].start, abs=0.051) and sb == pytest.approx(sents[k - 1].end,
                                                                                           abs=0.051)
            assert text.endswith(".") or k == n  # whole sentences
            texts.append(text)
        assert " ".join(texts) == " ".join(w.text for w in words)  # every word of the finished video, in order
        assert "kaldırılan" not in stdin and "kesilen" not in stdin
        assert "Bugün" in stdin and "ışık" in stdin  # Turkish letters as they are
        summary = job["result"]
        assert (summary["proposed"], summary["sentences"], summary["words"], summary["parts"], summary["asked"]) == (
            0, n, len(words), 1, 3)
        assert summary["llm"]["used"] is True
        assert summary["warnings"] == ["Claude proposed no usable moments; the shorts were left as they were."]
        assert world.shorts()["proposal"]["sentences"] == n

    def test_good_moments_are_stored_on_whole_frames_around_their_words(self, world, claude):
        shorts.update_settings(REEL, {"min_s": 4, "max_s": 20})
        words, sents = video_sentences()
        pairs = [(k, k + 1) for k in range(1, len(sents)) if 5 <= span(sents, k, k + 1) <= 18]
        (a1, b1), (a2, b2) = pairs[0], pairs[2]
        claude.answer([moment(a2, b2, "İkinci: ışığın sırrı", 0.7), moment(a1, b1, "Birinci", 0.9)])
        job = propose(world)
        assert job["state"] == "done", job["error"]
        assert job["started"] == {"job_id": job["id"]}  # nothing to warn about
        assert job["kind"] == "shorts_propose" and job["result"]["proposed"] == 2
        assert job["result"]["warnings"] == [] and job["result"]["rejected"] == []
        body = world.shorts()
        total = layout().total
        got = body["shorts"]
        assert [(r["title"], r["number"], r["origin"], r["edited"], r["score"]) for r in got] == [
            ("Birinci", 1, "claude", False, 0.9), ("İkinci: ışığın sırrı", 2, "claude", False, 0.7)]
        assert got[1]["hook"] == "İkinci: ışığın sırrı: izle" and got[1]["why"] == "It stands alone."
        for r, (a, b) in zip(got, [(a1, b1), (a2, b2)], strict=True):
            i0, i1 = sents[a - 1].first, sents[b - 1].last
            f0, f1 = r["frames"]
            first, last = words[i0], words[i1]
            assert f0 / FPS <= first.start + 1e-9 and f1 / FPS >= last.end - 1e-9  # all of its words
            assert first.start - f0 / FPS <= shorts.LEAD_S + 1 / FPS  # a short lead ...
            assert f1 / FPS - last.end <= shorts.TAIL_S + 1 / FPS  # ... and tail
            if i0 > 0:
                assert f0 / FPS >= words[i0 - 1].end - 1e-9  # nothing of the word before
                gap = first.start - words[i0 - 1].end
                assert first.start - f0 / FPS <= min(shorts.LEAD_S, gap / 2) + 1 / FPS
            if i1 + 1 < len(words):
                assert f1 / FPS <= words[i1 + 1].start + 1e-9  # nor of the word after
            assert 0 <= f0 < f1 <= total
            assert r["text"] == " ".join(s.text for s in sents[a - 1:b])
            assert r["duration"] == pytest.approx((f1 - f0) / FPS, abs=1e-6)

    def test_what_is_wrong_in_an_answer_is_left_out(self, world, claude):
        shorts.update_settings(REEL, {"min_s": 4, "max_s": 20, "count": 2})
        words, sents = video_sentences()
        n = len(sents)
        pairs = [(k, k + 1) for k in range(1, n) if 5 <= span(sents, k, k + 1) <= 18]
        (a, b), (c, d), (e, f) = pairs[0], pairs[2], pairs[4]
        short_one = next(k for k in range(1, n + 1) if span(sents, k, k) < 3.0)
        claude.answer([
            moment(a, b, "İyi", 0.9),
            moment(a, b, "Aynısı", 0.5),                    # the same range again, less good
            moment(b, a, "Ters", 0.9),                      # reversed
            moment(n, n + 3, "Dışarıda", 0.9),              # beyond the last sentence
            moment(c, d, "  ", 0.9),                        # no title
            moment(c, d, "Puansız", "yüksek"),              # no score
            {"first": "on", "last": d, "title": "Harf", "hook": "x", "why": "", "score": 0.5},
            moment(short_one, short_one, "Kısa", 0.9),      # too short
            moment(1, n, "Uzun", 0.9),                      # too long
            moment(c, d, "İkinci", 0.8),
            moment(e, f, "Üçüncü", 0.7),                    # one more than asked for
        ])
        job = propose(world)
        res = job["result"]
        assert job["state"] == "done" and res["proposed"] == 2
        assert [r["title"] for r in world.shorts()["shorts"]] == ["İyi", "İkinci"]
        rejected = res["rejected"]
        assert f"moment 3: sentences {b} to {a} are in the wrong order" in rejected
        assert f"moment 4: sentences {n} to {n + 3} are outside 1 to {n}" in rejected
        assert f"moment 5 (sentences {c} to {d}) has no title" in rejected
        assert f"moment 6 (sentences {c} to {d}): score 'yüksek' is not a number" in rejected
        assert "moment 7: sentence numbers 'on' to" in " ".join(rejected)
        assert any(x.startswith("“Aynısı” (sentences") and x.endswith("is the same range as “İyi”") for x in rejected)
        assert any(x.startswith("“Kısa” (sentences") and x.endswith("is shorter than 4 s") for x in rejected)
        assert any(x.startswith(f"“Uzun” (sentences 1 to {n}, ") and x.endswith("is longer than 20 s")
                   for x in rejected)
        assert len(rejected) == 8
        assert res["warnings"][0] == "Claude proposed 3 usable moments; the 2 best were kept."
        assert res["warnings"][1].startswith("8 of Claude's moments were left out: moment 3: sentences")

    def test_proposing_again_keeps_what_the_user_made_or_changed(self, world, claude):
        shorts.update_settings(REEL, {"min_s": 4, "max_s": 20, "count": 5})
        words, sents = video_sentences()
        pairs = [(k, k + 1) for k in range(1, len(sents)) if 5 <= span(sents, k, k + 1) <= 18]
        x, y, z, m = pairs[0], pairs[2], pairs[4], pairs[-1]
        claude.answer([moment(*x, "X"), moment(*y, "Y"), moment(*z, "Z")])
        assert propose(world)["result"]["proposed"] == 3
        ids = {r["title"]: r["id"] for r in world.shorts()["shorts"]}
        c = world.client
        assert c.put(f"/api/reels/{REEL}/shorts/{ids['Y']}", json={"title": "Y değişti"}).status_code == 200
        lay = layout()
        f0, f1 = shorts.snap_frames(words, sents[m[0] - 1].first, sents[m[1] - 1].last, lay.sd, lay.total)
        mine = make(world, f0, f1, title="Benim")  # exactly what a proposal of `m` would be
        claude.answer([moment(*x, "X2", 0.9), moment(*m, "M again", 0.8), moment(*y, "Y again", 0.7)])
        res = propose(world)["result"]
        assert (res["proposed"], res["kept"], res["replaced"]) == (1, 2, 2)
        got = {r["title"]: r for r in world.shorts()["shorts"]}
        assert set(got) == {"X2", "Y değişti", "Benim"}
        assert got["Y değişti"]["edited"] and got["Benim"]["origin"] == "manual" and got["Benim"]["id"] == mine["id"]
        assert "“M again” is the same range as your short “Benim”" in res["rejected"]
        assert "“Y again” is the same range as your short “Y değişti”" in res["rejected"]

    def test_a_long_transcript_is_sent_in_parts(self, world, claude, monkeypatch, tmp_path):
        shorts.update_settings(REEL, {"min_s": 3, "max_s": 30, "count": 3})
        monkeypatch.setattr(shorts, "MAX_REQUEST_WORDS", 25)
        script = tmp_path / "answer.py"
        script.write_text(
            "import re\n"
            "def answer(stdin, args):\n"
            "    lo, hi = map(int, re.search(r'sentence numbers from (\\d+) to (\\d+)', stdin).groups())\n"
            "    return {'shorts': [{'first': lo, 'last': lo + 1, 'title': f'Parça {lo}', 'hook': 'h',\n"
            "                        'why': 'w', 'score': 0.5 + lo / 100}]}\n", encoding="utf-8")
        monkeypatch.setenv("KITCUT_STUB_SCRIPT", str(script))
        words, sents = video_sentences()
        parts = shorts.make_parts(sents, 3)
        assert len(parts) == math.ceil(len(words) / 25) == 3
        assert parts[0].lo == 1 and parts[-1].hi == len(sents)
        assert all(p.hi + 1 == q.lo for p, q in zip(parts, parts[1:], strict=False))
        assert [p.count for p in parts] == [1, 1, 1]
        res = propose(world)["result"]
        calls = claude.calls()
        assert len(calls) == 3 and res["parts"] == 3 and res["llm"]["chunks"] == 3
        for p in parts:
            stdin = next(c["stdin"] for c in calls if f"from {p.lo} to {p.hi}." in c["stdin"])
            assert f"This is part {p.index + 1} of 3 of the video. Choose the 1 best moments" in stdin
            numbers = [int(line[1:line.index("]")]) for line in stdin.splitlines() if line.startswith("[")]
            assert numbers == list(range(p.lo, p.hi + 1))  # numbered as in the whole video
        assert sorted(r["title"] for r in world.shorts()["shorts"]) == sorted(f"Parça {p.lo}" for p in parts)
        assert shorts.make_parts(sents, 3, max_words=10_000) == [shorts.Part(1, len(sents), 3)]

    def test_an_answer_that_is_not_json(self, world, claude, monkeypatch):
        s = make(world, 30, 200, title="Benim")
        monkeypatch.setenv("KITCUT_STUB_MODE", "garbage")
        job = propose(world)
        assert job["state"] == "done"
        res = job["result"]
        assert res["proposed"] == 0 and res["llm"]["used"] is False
        assert res["warnings"][0].startswith("Claude was not used (") and res["warnings"][0].endswith(
            "); nothing was proposed.")
        assert [r["id"] for r in world.shorts()["shorts"]] == [s["id"]]

    def test_without_claude_nothing_is_proposed(self, world, claude, monkeypatch):
        s = make(world, 30, 200)
        monkeypatch.setenv("KITCUT_LLM", "off")
        job = propose(world)
        assert job["started"]["warning"] == ("Proposing shorts needs Claude, which cannot be used: Claude is turned "
                                             "off for kitcut (KITCUT_LLM=off).")
        assert job["state"] == "done" and job["result"]["warnings"] == [
            "Claude was not used (Claude is turned off for kitcut (KITCUT_LLM=off)); nothing was proposed."]
        monkeypatch.delenv("KITCUT_LLM")
        monkeypatch.setenv("KITCUT_CLAUDE_BIN", str(world.tmp / "nowhere" / "claude"))
        monkeypatch.setattr(llm, "_status_cache", None)
        job = propose(world)
        assert job["started"]["warning"].endswith("Claude Code is not installed (no `claude` command found).")
        assert job["result"]["warnings"][0].startswith("Claude was not used (Claude Code is not installed")
        assert claude.calls() == [] and [r["id"] for r in world.shorts()["shorts"]] == [s["id"]]
        assert world.shorts()["proposal"]["llm"]["error"].startswith("Claude Code is not installed")

    def test_stopping_a_proposal(self, world, claude, monkeypatch):
        s = make(world, 30, 200)
        monkeypatch.setenv("KITCUT_STUB_MODE", "hang")
        c = world.client
        started = c.post(f"/api/reels/{REEL}/shorts/propose").json()
        t0 = time.time()
        while not claude.calls() and time.time() - t0 < 20:
            time.sleep(0.05)
        assert claude.calls()
        assert c.post(f"/api/reels/{REEL}/shorts/propose").json() == {"job_id": started["job_id"],
                                                                       "already_running": True}
        assert c.post(f"/api/jobs/{started['job_id']}/cancel").status_code == 200
        job = wait_job(world, started, "propose_job", limit=30)
        assert (job["state"], job["error"], job["cancelled"], job["result"]) == (
            "error", "proposing shorts was stopped", True, None)
        body = world.shorts()
        assert [r["id"] for r in body["shorts"]] == [s["id"]] and body["proposal"] is None

    def test_nothing_spoken_nothing_proposed(self, world, claude):
        for cid in world.ids:
            p = storage.load_project(cid)
            for w in p.segments[0].words:
                w.removed = True
            storage.save_project(p)
        res = shorts.propose(REEL)
        assert res["warnings"] == ["There are no words in the finished video: transcribe the videos first. "
                                   "Nothing was proposed."]
        assert claude.calls() == []


# ---------------------------------------------------------------------------
# The render
# ---------------------------------------------------------------------------
def decode(path: Path, w: int, h: int) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def source_frames(plan: dict, f0: int, f1: int) -> list[tuple[str, int]]:
    """(clip, source frame) the plan shows at finished frames f0 .. f1-1."""
    out = []
    for f in range(f0, f1):
        p = next(p for p in plan["pieces"]
                 if round(p["out_start"] * FPS) <= f < round(p["out_start"] * FPS) + p["frames"])
        out.append((p["clip_id"], p["src_frame"] + f - round(p["out_start"] * FPS)))
    return out


def band_level(frame: np.ndarray) -> int:
    """The source frame (mod 24) the grey band of a decoded frame tells."""
    h = frame.shape[0]
    grey = frame[int(h * 0.03): int(h * BAND / H0 * 0.8)].astype(float).mean()
    return round((grey - 16) / LEVEL) % 24


def colour(frame: np.ndarray) -> str:
    """The colour of the part of the picture between the band and the subtitles."""
    h = frame.shape[0]
    r, g, b = frame[int(h * 0.3): int(h * 0.5)].reshape(-1, 3).astype(float).mean(axis=0)
    best = max((r, "red"), (g, "green"), (b, "blue"))
    return best[1] if best[0] > 150 and sorted((r, g, b))[1] < 80 else f"unclear {r:.0f},{g:.0f},{b:.0f}"


def text_pixels(frame: np.ndarray) -> np.ndarray:
    """Rows and columns of white subtitle pixels (below the band)."""
    h = frame.shape[0]
    low = frame[int(h * 0.3):].astype(int)
    rows, cols = np.nonzero(low.min(axis=2) > 200)
    return np.stack([rows + int(h * 0.3), cols], axis=1)


@pytest.fixture
def spy(monkeypatch, tmp_path):
    """What the video renderer is given (the soundtrack is copied before it goes)."""
    calls: list[SimpleNamespace] = []
    real = video_render.render_video

    def render_video(plan, sources_, soundtrack, out, **kw):
        copy = tmp_path / f"sound{len(calls)}.wav"
        shutil.copy(soundtrack, copy)
        calls.append(SimpleNamespace(plan=plan, sources=dict(sources_), sound=copy, soundtrack=Path(soundtrack),
                                     out=Path(out), kw=kw))
        return real(plan, sources_, soundtrack, out, **kw)

    monkeypatch.setattr(video_render, "render_video", render_video)
    return calls


@pytest.fixture
def meme(world):
    """A video in the library (the first clip itself), trimmed to 2.5 s of it."""
    r = world.client.post("/api/library", files=[("files", ("Bruh.mov", world.footage[0].path.read_bytes(),
                                                            "video/quicktime"))])
    assert r.status_code == 200, r.text
    asset = r.json()[0]
    r = world.client.put(f"/api/library/{asset['id']}", json={"trim_in": 1.0, "trim_out": 3.5})
    assert r.status_code == 200, r.text
    return r.json()


def render_job(world, short_id: str | None, **body) -> dict:
    url = f"/api/reels/{REEL}/shorts/render" if short_id is None else f"/api/reels/{REEL}/shorts/{short_id}/render"
    r = world.client.post(url, json=body)
    assert r.status_code == 200, r.text
    job = wait_job(world, r.json(), "render_job", limit=240)
    job["started"] = r.json()
    return job


class TestRender:
    def test_a_short_is_its_range_of_the_finished_video(self, world, spy):
        lay = layout()
        p1 = pieces_of(lay, "clip1")
        f0, f1 = p1[1].f + 20, p1[2].f + 30  # across a cut
        n = f1 - f0
        s = make(world, f0, f1, title="Işık ve gölge", hook="Bunu izle", crop_x=0.0, subtitles=False)
        job = render_job(world, s["id"], quality="high", width=90, height=160)
        assert job["state"] == "done", job["error"]
        assert job["kind"] == "short_render" and job["cancelled"] is False and job["progress"] == 1.0
        res = job["result"]
        folder = world.exports / FOLDER / "shorts"
        video = folder / "01 Işık ve gölge.mp4"
        assert (res["video"], res["folder"], res["file_name"], res["number"]) == (str(video), str(folder),
                                                                                 video.name, 1)
        assert sorted(f.name for f in folder.iterdir()) == [video.name]  # nothing half-written, no soundtrack
        assert (res["frames"], res["duration"], res["width"], res["height"], res["fps"]) == (
            n, round(n / FPS, 6), 90, 160, 30.0)
        assert (res["title"], res["hook"], res["quality"], res["subtitles"], res["cues"], res["overlays"],
                res["left_out"]) == ("Işık ve gölge", "Bunu izle", "high", None, 0, 0, [])
        assert (res["fade_in_s"], res["fade_out_s"], res["clipped"], res["warnings"]) == (0.02, 0.1, 0, [])
        assert res["size_bytes"] == video.stat().st_size > 1000 and res["encoder"]
        assert (res["out_start"], res["out_end"]) == (round(f0 / FPS, 6), round(f1 / FPS, 6))
        got = row(world, s["id"])["render"]
        assert got["video"] == str(video) and got["exists"] is True and got["up_to_date"] is True
        # what the renderer was given
        call, = spy
        assert call.kw["frames"] == (f0, f1) and call.kw["subtitles"] == [] and call.kw["overlays"] == []
        opts = call.kw["options"]
        assert (opts.width, opts.height, opts.fit, opts.cover_x, opts.quality) == (90, 160, "cover", 0.0, "high")
        assert call.sources == {cid: storage.find_source(cid) for cid in world.ids}
        assert call.soundtrack.parent == folder and call.soundtrack.name.startswith(".")
        assert not call.soundtrack.exists()
        # the file: exactly its frames, picture and sound from 0 and equally long
        st = streams(video)
        v, a = st["video"], st["audio"]
        assert (v["width"], v["height"], v["r_frame_rate"], int(v["nb_read_frames"])) == (90, 160, "30/1", n)
        assert float(v["start_time"]) == 0.0 and float(a["start_time"]) == 0.0
        assert float(v["duration"]) == pytest.approx(n / FPS, abs=1e-3)
        assert float(a["duration"]) == pytest.approx(n / FPS, abs=1e-3)
        assert (a["codec_name"], a["sample_rate"], a["channels"]) == ("aac", "48000", 2)
        # every frame is the planned frame, its left part filling the upright picture
        plan = world.plan()
        frames = decode(video, 90, 160)
        assert len(frames) == n
        assert [band_level(fr) for fr in frames] == [sf % 24 for _, sf in source_frames(plan, f0, f1)]
        assert {colour(fr) for fr in frames} == {"red"}
        # the sound: the finished sound of exactly these frames (as the preview plays it), faded in and out
        rp = planning.build(REEL)
        sr = 48000
        k0, k1 = round(Fraction(f0, FPS) * sr), round(Fraction(f1, FPS) * sr)
        assert k1 - k0 == n * sr // FPS
        with planning.ReelSound(rp.clips) as snd:
            plain = render.render(rp.plan, snd, t0=k0 / sr, t1=k1 / sr).astype(np.float64)
        with WavReader(call.sound) as rd:
            assert (rd.sr, rd.channels, rd.bits, rd.frames) == (sr, 2, 24, n * sr // FPS)
            sound = rd.read(0, rd.frames).astype(np.float64)
        total = len(plain)
        fi, fo = round(0.02 * sr), round(0.1 * sr)
        k = np.arange(total)
        gain = np.ones(total)
        gain[:fi] = 0.5 - 0.5 * np.cos(np.pi * (k[:fi] + 0.5) / fi)
        gain[total - fo:] = 0.5 - 0.5 * np.cos(np.pi * (total - k[total - fo:] - 0.5) / fo)
        lsb = 2.0 ** 23
        want = np.rint(plain * gain[:, None] * lsb)
        have = np.rint(sound * lsb)
        assert np.array_equal(have[fi:total - fo], np.rint(plain[fi:total - fo] * lsb))  # untouched in between
        assert np.abs(have - want).max() <= 1  # faded at both ends
        assert np.abs(plain[:fi]).max() > 0.1 and np.abs(have[0]).max() <= 1 and np.abs(have[-1]).max() <= 1
        # ... and the file's sound is it, as close as AAC keeps it, in step
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
        aac = np.frombuffer(raw, dtype="<i2").reshape(-1, 2).astype(float) / 32768
        ref = plain * gain[:, None]
        assert 0 <= len(aac) - total < 2048
        for ch in (0, 1):
            assert np.corrcoef(aac[:total, ch], ref[:, ch])[0, 1] > 0.98
        best = max(range(-40, 41), key=lambda d: float(np.dot(aac[4000 + d:total - 4000 + d, 0],
                                                                ref[4000:total - 4000, 0])))
        assert best == 0

    def test_the_crop_and_an_overlay_that_comes_along(self, world, spy, meme):
        lay = layout()
        p2 = pieces_of(lay, "clip2")
        f0, f1 = p2[2].f + 10, p2[2].f + 70
        s = make(world, f0, f1, subtitles=False)
        at = round(float(p2[2].src + 25 * lay.sd), 6)
        put_overlay(world, asset_id=meme["id"], clip_id="clip2", at=at, x=0.85, y=0.85, w=0.2)
        c = world.client
        plan = world.plan()
        want_bands = [sf % 24 for _, sf in source_frames(plan, f0, f1)]
        for crop, want in ((0.5, "green"), (1.0, "blue")):
            assert c.put(f"/api/reels/{REEL}/shorts/{s['id']}", json={"crop_x": crop}).status_code == 200
            res = shorts.render_short(REEL, s["id"], quality="draft", width=90, height=160)
            frames = decode(Path(res["video"]), 90, 160)
            assert len(frames) == f1 - f0 and {colour(fr) for fr in frames} == {want}
            assert [band_level(fr) for fr in frames] == want_bands
            if crop == 0.5:  # the overlay sits on the right of the wide picture: not in this part of it
                assert res["overlays"] == 0 and res["left_out"] == [
                    "“Bruh” is not in the short: it lies outside the part of the picture the short shows "
                    "(move the crop to show it)"]
            else:
                assert res["overlays"] == 1 and res["left_out"] == []
                ov, = spy[-1].kw["overlays"]
                geo = video_render._fit(W0, H0, 90, 160, "cover", 1.0, 0.5)
                assert ov.x == pytest.approx((0.85 * geo.scale_w - geo.crop[0]) / 90)
                assert ov.w == pytest.approx(0.2 * geo.scale_w / 90) and ov.y == pytest.approx(0.85)
                assert ov.start_s == pytest.approx((f0 + 15) / FPS, abs=1e-6)
                assert ov.start_s + ov.duration_s == pytest.approx(f1 / FPS, abs=1e-6)  # ends with the short
                # it is in the picture: the clip's own wide picture, small, its red third over the blue
                h = ov.w * 90 * H0 / W0  # its height in pixels
                left, top = (ov.x - ov.w / 2) * 90, ov.y * 160 - h / 2
                red_third = frames[30][int(top + 0.4 * h):int(top + 0.9 * h), int(left + 2):int(left + ov.w * 30 - 2)]
                r, g, b = red_third.reshape(-1, 3).astype(float).mean(axis=0)
                assert r > 150 and g < 80 and b < 80
                assert colour(frames[10]) == "blue" and frames[10][int(top + 0.4 * h):int(top + 0.9 * h),
                                                                   int(left + 2):int(left + ov.w * 30 - 2)].reshape(
                    -1, 3).astype(float).mean(axis=0)[2] > 150  # (not yet there)

    def test_which_overlays_come_along(self, world, meme):
        lay = layout()
        p2 = pieces_of(lay, "clip2")
        f0, f1 = p2[2].f + 30, p2[2].f + 150
        src = float(p2[2].src)
        put_overlay(world, asset_id=meme["id"], clip_id="clip2", at=src + 0.5, mode="full")
        put_overlay(world, asset_id=meme["id"], clip_id="clip2", at=src + 2.0, x=0.5, y=0.5, w=0.5)
        put_overlay(world, asset_id=meme["id"], clip_id="clip2", at=src + 3.5, x=0.62, y=0.5, w=0.5)
        put_overlay(world, asset_id=meme["id"], clip_id="clip2", at=src + 5.5)  # after the short
        put_overlay(world, asset_id=meme["id"], clip_id="clip1", at=1.0)  # long before it
        rp = planning.build(REEL)
        got, notes = shorts.short_overlays(rp, f0, f1, 0.5, 1080, 1920, (W0, H0))
        t0, t1 = f0 / FPS, f1 / FPS
        assert len(got) == 3
        full, mid, side = got
        assert full.mode == "full" and full.start_s == pytest.approx(t0, abs=1e-6)  # starts with the short ...
        assert full.media_start_s == pytest.approx(1.0 + (t0 - (p2[2].f / FPS + 0.5)), abs=1e-6)  # ... further in
        assert full.start_s + full.duration_s == pytest.approx(p2[2].f / FPS + 0.5 + 2.5, abs=1e-6)
        assert (mid.x, mid.y) == (pytest.approx(0.5, abs=0.01), pytest.approx(0.5))
        assert mid.w == pytest.approx(0.5 * 3414 / 1080, rel=0.01)  # the wide picture is scaled up 17.8 times
        assert mid.start_s == pytest.approx(p2[2].f / FPS + 2.0, abs=1e-6)
        assert side.start_s == pytest.approx(p2[2].f / FPS + 3.5, abs=1e-6) and side.media_start_s == 1.0
        assert side.start_s + side.duration_s == pytest.approx(t1, abs=1e-6)  # it ends with the short
        assert side.x == pytest.approx((0.62 * 3414 - 1166) / 1080, abs=1e-3)
        # (a box half as wide as the wide picture is wider than the upright one)
        assert notes == ["“Bruh” is cut off at the edge of the short's picture"] * 2

    def test_its_subtitles_are_on_screen_exactly_on_their_frames(self, world, spy):
        lay = layout()
        p1, p2 = pieces_of(lay, "clip1"), pieces_of(lay, "clip2")
        f0, f1 = p1[-1].f + 10, p2[1].f + 40  # across the join of the two clips
        s = make(world, f0, f1)
        res = shorts.render_short(REEL, s["id"], quality="good", width=180, height=320)
        call = spy[-1]
        cues = call.kw["subtitles"]
        assert call.kw["style"] == shorts.SHORT_STYLE and res["subtitles"] == "tr" and res["cues"] == len(cues) >= 3
        words = shorts.video_words(planning.build(REEL))
        inside = [w.text for w in words if f0 / FPS <= (w.start + w.end) / 2 < f1 / FPS]
        assert " ".join(" ".join(c.lines) for c in cues) == " ".join(inside)  # every word, once, in order
        for c in cues:
            assert 1 <= len(c.lines) <= 2 and all(len(line) <= 20 for line in c.lines), c.lines
            assert f0 / FPS - 1e-9 <= c.start_s < c.end_s <= f1 / FPS + 1e-9
            assert c.end_s - c.start_s <= shorts.SHORT_RULES.max_duration + 1 / FPS
        sd = Fraction(1, FPS)
        expected: set[int] = set()
        for c in cues:
            a, b = video_render._first_frame_at(c.start_s, sd), video_render._first_frame_at(c.end_s, sd)
            expected |= set(range(a - f0, b - f0))
        frames = decode(Path(res["video"]), 180, 320)
        assert len(frames) == f1 - f0
        shown = {j for j, fr in enumerate(frames) if len(text_pixels(fr)) > 15}
        assert shown == expected and len(expected) > (f1 - f0) // 2
        rows = np.concatenate([text_pixels(frames[j])[:, 0] for j in sorted(shown)])
        assert rows.min() >= 320 * 0.55 and rows.max() <= 320 * 0.73  # in the lower third, above the app's buttons

    def test_translated_subtitles_are_cut_to_the_shape(self, world, monkeypatch):
        rp = planning.build(REEL)
        f0, f1 = 300, 450
        t0, t1 = f0 / FPS, f1 / FPS
        track = {"cues": [
            {"start": t0 - 1.0, "end": t0 + 2.0, "text": "This is a rather long sentence that needs more than "
                                                          "two short lines on a phone", "lines": [], "flags": []},
            {"start": t0 + 2.0, "end": t0 + 3.0, "text": "", "lines": [], "flags": ["untranslated"]},
            {"start": t0 + 3.2, "end": t1 + 4.0, "text": "Short one.", "lines": ["Short one."], "flags": []},
            {"start": t1 + 4.0, "end": t1 + 6.0, "text": "Later.", "lines": ["Later."], "flags": []},
        ]}
        monkeypatch.setattr(planning, "timed_subtitles", lambda rp_: {"tracks": {"en": track}})
        cues, notes = shorts.short_cues(rp, [], "en", "tr", f0, f1)
        assert notes == ["1 English subtitles of this short are not translated yet and are missing"]
        assert [c.lines for c in cues][-1] == ("Short one.",)
        long = cues[:-1]
        assert len(long) >= 2 and " ".join(" ".join(c.lines) for c in long) == track["cues"][0]["text"]
        assert all(len(c.lines) <= 2 and all(len(x) <= 20 for x in c.lines) for c in long)
        assert long[0].start_s == pytest.approx(t0) and long[-1].end_s == pytest.approx(t0 + 2.0)
        assert all(a.end_s == b.start_s for a, b in zip(long, long[1:], strict=False))  # one after the other
        assert all(round(c.start_s * FPS, 6).is_integer() for c in cues)  # on frames
        assert cues[-1].start_s == pytest.approx(t0 + 3.2, abs=1 / FPS) and cues[-1].end_s == pytest.approx(t1)
        with pytest.raises(planning.PlanError, match="there are no German subtitles to put into the short"):
            shorts.short_cues(rp, [], "de", "tr", f0, f1)

    def test_stopping_it_midway_leaves_nothing(self, world):
        s = make(world, 0, 900)  # 30 s
        told: list[float] = []
        with pytest.raises(planning.ExportStopped, match="the render was stopped"):
            shorts.render_short(REEL, s["id"], quality="high", width=180, height=320,
                                progress=lambda f, m: told.append(f), is_cancelled=lambda: max(told, default=0) > 0.3)
        assert max(told) > 0.3  # the picture was under way
        assert not world.exports.exists()  # no file, no folder made for it, no soundtrack
        # stopped before it began
        with pytest.raises(planning.ExportStopped):
            shorts.render_short(REEL, s["id"], is_cancelled=lambda: True)
        assert not world.exports.exists()

    def test_an_earlier_file_stays_until_the_new_one_is_complete(self, world):
        s = make(world, 0, 150, title="Eski ad")
        first = shorts.render_short(REEL, s["id"], quality="draft", width=90, height=160)
        old = Path(first["video"])
        stamp = old.stat().st_mtime_ns
        told: list[float] = []
        with pytest.raises(planning.ExportStopped):
            shorts.render_short(REEL, s["id"], quality="draft", width=90, height=160,
                                progress=lambda f, m: told.append(f), is_cancelled=lambda: max(told, default=0) > 0.16)
        assert [f.name for f in old.parent.iterdir()] == [old.name] and old.stat().st_mtime_ns == stamp
        # the title changes: the file is out of date, then renamed by the next render
        c = world.client
        r = c.put(f"/api/reels/{REEL}/shorts/{s['id']}", json={"title": "Yeni ad"}).json()["short"]
        assert r["render"]["exists"] is True and r["render"]["up_to_date"] is False
        new = shorts.render_short(REEL, s["id"], quality="draft", width=90, height=160)
        assert Path(new["video"]).name == "01 Yeni ad.mp4" and [f.name for f in old.parent.iterdir()] == [
            "01 Yeni ad.mp4"]
        assert row(world, s["id"])["render"]["up_to_date"] is True
        # the cut inside it changes: out of date again
        p1 = pieces_of(layout(), "clip1")
        add_cut(world, "clip1", float(p1[0].src) + 1.0, float(p1[0].src) + 1.5)
        assert row(world, s["id"])["render"]["up_to_date"] is False

    def test_a_file_name_another_short_takes_over(self, world):
        a = make(world, 300, 400, title="Aynı ad")
        first = shorts.render_short(REEL, a["id"], quality="draft", width=90, height=160)
        assert Path(first["video"]).name == "01 Aynı ad.mp4"
        b = make(world, 100, 200, title="Aynı ad")  # plays first: it is number 01 now
        second = shorts.render_short(REEL, b["id"], quality="draft", width=90, height=160)
        assert second["video"] == first["video"]
        rows = {r["id"]: r for r in world.shorts()["shorts"]}
        assert rows[a["id"]]["render"] is None and rows[b["id"]]["render"]["up_to_date"] is True
        third = shorts.render_short(REEL, a["id"], quality="draft", width=90, height=160)
        assert Path(third["video"]).name == "02 Aynı ad.mp4"
        assert sorted(f.name for f in Path(third["folder"]).iterdir()) == ["01 Aynı ad.mp4", "02 Aynı ad.mp4"]

    def test_a_failed_render_says_why_and_leaves_nothing(self, world, monkeypatch):
        s = make(world, 30, 200)

        def broken(plan_, originals, soundtrack, out, **kw):
            assert Path(soundtrack).is_file()
            raise video_render.VideoRenderError("ffmpeg failed while encoding", "Unknown encoder 'x'")

        monkeypatch.setattr(video_render, "render_video", broken)
        job = render_job(world, s["id"])
        assert job["state"] == "error" and job["cancelled"] is False
        assert job["error"].startswith("ffmpeg failed while encoding") and "Unknown encoder 'x'" in job["error"]
        assert not world.exports.exists()

    def test_what_cannot_be_rendered(self, world):
        lay = layout()
        p2 = pieces_of(lay, "clip2")
        s = make(world, p2[1].f, p2[2].f + 30, title="İkinci klip")
        c = world.client
        url = f"/api/reels/{REEL}/shorts/{s['id']}/render"
        assert c.post(url, json={"quality": "best"}).status_code == 422
        assert c.post(url, json={"width": 8}).status_code == 400
        assert c.post(f"/api/reels/{REEL}/shorts/nope/render", json={}).status_code == 404
        assert c.post("/api/reels/nope/shorts/render", json={}).status_code == 404
        with pytest.raises(planning.PlanError, match="unknown video quality"):
            shorts.render_short(REEL, s["id"], quality="best")
        with pytest.raises(planning.PlanError, match="height must be a whole number of pixels from 16 to 4096"):
            shorts.render_short(REEL, s["id"], height=5000)
        # an original that cannot be read: what to do
        world.unplug()
        job = render_job(world, s["id"])
        assert job["state"] == "error"
        assert job["error"].startswith("source missing: reconnect the drive to render “C0002.mov” (")
        assert not world.exports.exists()
        world.replug()
        # a hidden short
        assert c.delete(f"/api/reels/{REEL}/videos/clip2").status_code == 200
        job = render_job(world, s["id"])
        assert job["error"] == f"“İkinci klip” cannot be rendered: {shorts.HIDDEN_START_CLIP}"

    def test_rendering_all_of_them_one_at_a_time(self, world, monkeypatch):
        lay = layout()
        p1 = pieces_of(lay, "clip1")
        b = make(world, 600, 700, title="İki")
        a = make(world, 40, 130, title="Bir: başlangıç")
        gone = make(world, p1[2].f + 5, p1[2].f + 45, title="Kesildi")
        add_cut(world, "clip1", float(p1[2].src) - 0.05, float(p1[2].end(lay.sd)) + 0.05)
        job = render_job(world, None, quality="draft", width=90, height=160)
        assert job["state"] == "done", job["error"]
        assert job["kind"] == "shorts_render" and job["progress"] == 1.0
        res = job["result"]
        assert [(x["short_id"], x["file_name"]) for x in res["rendered"]] == [
            (a["id"], "01 Bir_ başlangıç.mp4"), (b["id"], "02 İki.mp4")]
        assert res["failed"] == [] and res["skipped"] == [
            {"id": gone["id"], "title": "Kesildi", "reason": shorts.HIDDEN_CUT}]
        folder = world.exports / FOLDER / "shorts"
        assert sorted(f.name for f in folder.iterdir()) == ["01 Bir_ başlangıç.mp4", "02 İki.mp4"]
        assert int(streams(folder / "02 İki.mp4")["video"]["nb_read_frames"]) == 100

        # one render at a time per reel; stopping it
        gate, entered = threading.Event(), threading.Event()
        real = shorts.render_short

        def slow(*args, **kw):
            entered.set()
            gate.wait(20)
            return real(*args, **kw)

        monkeypatch.setattr(shorts, "render_short", slow)
        c = world.client
        first = c.post(f"/api/reels/{REEL}/shorts/{a['id']}/render", json={}).json()
        assert entered.wait(10)
        assert c.post(f"/api/reels/{REEL}/shorts/render", json={}).json() == {"job_id": first["job_id"],
                                                                              "already_running": True}
        assert c.post(f"/api/jobs/{first['job_id']}/cancel").status_code == 200
        gate.set()
        job = wait_job(world, first, "render_job")
        assert (job["state"], job["error"], job["cancelled"]) == ("error", "the render was stopped", True)
        assert sorted(f.name for f in folder.iterdir()) == ["01 Bir_ başlangıç.mp4", "02 İki.mp4"]

    def test_rendering_the_ones_asked_for_or_the_ones_not_up_to_date(self, world):
        b = make(world, 600, 700, title="İki")
        c = make(world, 900, 1000, title="Üç")
        a = make(world, 40, 130, title="Bir")
        small = {"quality": "draft", "width": 90, "height": 160}
        # the ones named, in playing order whatever order they are named in
        job = render_job(world, None, ids=[c["id"], a["id"]], **small)
        assert job["state"] == "done", job["error"]
        assert [x["short_id"] for x in job["result"]["rendered"]] == [a["id"], c["id"]]
        # where the run is travels with the job: at the end, everything done
        assert job["detail"] == {"ids": [a["id"], c["id"]], "index": 2, "rendered": [a["id"], c["id"]],
                                 "failed": [], "progress": 1.0, "message": ""}
        assert row(world, b["id"])["render"] is None
        # only the ones without an up-to-date file
        job = render_job(world, None, only_stale=True, **small)
        assert [x["short_id"] for x in job["result"]["rendered"]] == [b["id"]]
        assert job["detail"]["ids"] == [b["id"]]
        # a changed short is not up to date any more; the others are left alone
        before = {x["id"]: row(world, x["id"])["render"]["rendered_at"] for x in (a, b, c)}
        world.client.put(f"/api/reels/{REEL}/shorts/{c['id']}", json={"crop_x": 0.0})
        job = render_job(world, None, only_stale=True, **small)
        assert [x["short_id"] for x in job["result"]["rendered"]] == [c["id"]]
        after = {x["id"]: row(world, x["id"])["render"]["rendered_at"] for x in (a, b, c)}
        assert after[a["id"]] == before[a["id"]] and after[b["id"]] == before[b["id"]]
        assert after[c["id"]] > before[c["id"]]
        # nothing left to do: a run of none
        job = render_job(world, None, only_stale=True, **small)
        assert job["state"] == "done" and job["result"]["rendered"] == [] and job["detail"]["ids"] == []
        # a short that does not exist is refused before anything starts
        r = world.client.post(f"/api/reels/{REEL}/shorts/render", json={"ids": [a["id"], "sh_nope"]})
        assert (r.status_code, r.json()["detail"]) == (404, "short sh_nope not found")

    def test_the_run_says_which_short_it_is_on(self, world, monkeypatch):
        a = make(world, 40, 130, title="Bir")
        b = make(world, 600, 700, title="İki")
        gate, entered = threading.Event(), threading.Event()
        real = shorts.render_short
        seen = []

        def slow(reel_id, short_id, **kw):
            seen.append(short_id)
            if short_id == b["id"]:
                entered.set()
                gate.wait(20)
            return real(reel_id, short_id, **kw)

        monkeypatch.setattr(shorts, "render_short", slow)
        started = world.client.post(f"/api/reels/{REEL}/shorts/render",
                                    json={"quality": "draft", "width": 90, "height": 160}).json()
        assert entered.wait(60)
        job = world.shorts()["render_job"]
        assert job["state"] == "running"
        d = job["detail"]
        assert (d["ids"], d["index"], d["rendered"], d["failed"]) == ([a["id"], b["id"]], 1, [a["id"]], [])
        assert job["message"].startswith("2/2 “İki”")
        # stopped while the second renders: the first one's file stays, the job says where it was
        assert world.client.post(f"/api/jobs/{started['job_id']}/cancel").status_code == 200
        gate.set()
        job = wait_job(world, started, "render_job")
        assert (job["state"], job["cancelled"]) == ("error", True)
        assert job["detail"]["rendered"] == [a["id"]] and job["detail"]["index"] == 1
        assert row(world, a["id"])["render"]["exists"] and row(world, b["id"])["render"] is None
        assert seen == [a["id"], b["id"]]

    def test_a_short_that_fails_for_any_reason_is_reported_and_the_rest_go_on(self, world, monkeypatch):
        a = make(world, 40, 130, title="Bir")
        b = make(world, 600, 700, title="İki")
        real = shorts.render_short

        def broken(reel_id, short_id, **kw):
            if short_id == a["id"]:
                raise OSError(28, "No space left on device")
            return real(reel_id, short_id, **kw)

        monkeypatch.setattr(shorts, "render_short", broken)
        started = world.client.post(f"/api/reels/{REEL}/shorts/render",
                                    json={"quality": "draft", "width": 90, "height": 160}).json()
        job = wait_job(world, started, "render_job")
        assert job["state"] == "done", job["error"]
        failure = {"id": a["id"], "title": "Bir", "error": "[Errno 28] No space left on device"}
        assert job["detail"]["rendered"] == [b["id"]] and job["detail"]["failed"] == [failure]
        assert job["result"]["failed"] == [failure]
        assert row(world, a["id"])["render"] is None and row(world, b["id"])["render"]["exists"]

    def test_what_a_killed_render_left_behind_is_cleared(self, world):
        folder = world.exports / FOLDER / "shorts"
        (folder / ".01 Bir.mp4.0a1b2c3d.work").mkdir(parents=True)
        (folder / ".01 Bir.mp4.0a1b2c3d.work" / "overlay0.wav").write_bytes(b"x")
        leftovers = [".01 Bir.0a1b2c3d.part.mp4", ".tmpk3j2h1.sound.wav"]
        kept = ["01 Bir.mp4", "notes.part", ".DS_Store"]
        for name in leftovers + kept:
            (folder / name).write_bytes(b"x")
        (world.exports / "a file").write_bytes(b"x")
        with TestClient(main_mod.app):  # (at startup)
            pass
        assert sorted(f.name for f in folder.iterdir()) == sorted(kept)
