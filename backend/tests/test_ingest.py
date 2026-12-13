"""Folder ingest (app/ingest.py): scan order (tag vs mtime vs names), what is
skipped and why, duplicates, the from-folder endpoints, the folder chooser;
plus what happens when a clip's original is on a drive that gets unplugged
(app/sources.py)."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import ffmpeg_utils, ingest, pipeline, sources, storage, subtitle_store
from app import main as main_mod
from app.models import ProjectStatus
from tests.fakes import FakeASR, fake_media, isolate_storage

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc).timestamp()


def tag(minutes: float) -> str:
    return datetime.fromtimestamp(T0 + minutes * 60, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000000Z")


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A shoot folder whose files are described by `spec` (name → probe meta
    or an exception); ffprobe is faked from it."""
    isolate_storage(monkeypatch, tmp_path)
    root = tmp_path / "Shoot 2026-12-01"
    root.mkdir()
    spec: dict[str, object] = {}

    def probe(path):
        meta = spec.get(os.path.basename(str(path)))
        if isinstance(meta, Exception):
            raise meta
        if meta is None:
            raise AssertionError(f"probed a file the test did not expect: {path}")
        base = {"duration": 60.0, "width": 1920, "height": 1080, "fps": 25.0,
                "has_audio": True, "audio_rate": 48000, "creation_time": None}
        return {**base, **meta}

    monkeypatch.setattr(ffmpeg_utils, "probe", probe)
    monkeypatch.setattr(main_mod, "_enqueue_proxy", lambda cid: None)

    def add(name, meta=None, mtime_min=0.0, sub=None):
        d = root / sub if sub else root
        d.mkdir(exist_ok=True)
        f = d / name
        f.write_bytes(b"video bytes")
        os.utime(f, (T0 + mtime_min * 60, T0 + mtime_min * 60))
        if meta is not None:
            spec[name] = meta
        return f

    return SimpleNamespace(root=root, add=add, spec=spec, tmp=tmp_path)


def names(scan):
    return [f["name"] for f in scan["files"]]


class TestScanOrder:
    def test_creation_tag_beats_modification_time(self, folder):
        # copied in the wrong order (mtimes reversed), but the camera's tag knows
        folder.add("B.mov", {"creation_time": T0 + 60}, mtime_min=1)
        folder.add("A.mov", {"creation_time": T0 + 120}, mtime_min=0)
        scan = ingest.scan_folder(str(folder.root))
        assert names(scan) == ["B.mov", "A.mov"]
        assert [f["recorded_at_source"] for f in scan["files"]] == ["tag", "tag"]

    def test_modification_time_when_untagged(self, folder):
        folder.add("late.mp4", {}, mtime_min=5)
        folder.add("early.mp4", {}, mtime_min=1)
        scan = ingest.scan_folder(str(folder.root))
        assert names(scan) == ["early.mp4", "late.mp4"]
        assert scan["files"][0]["recorded_at"] == pytest.approx(T0 + 60)
        assert scan["files"][0]["recorded_at_source"] == "mtime"

    def test_ties_go_by_natural_filename_order(self, folder):
        for n in ("clip10.MOV", "clip2.MOV", "Clip1.MOV", "clip02b.MOV"):
            folder.add(n, {"creation_time": T0})
        scan = ingest.scan_folder(str(folder.root))
        assert names(scan) == ["Clip1.MOV", "clip2.MOV", "clip02b.MOV", "clip10.MOV"]

    def test_mixed_tagged_and_untagged(self, folder):
        folder.add("phone.mov", {"creation_time": T0 + 30 * 60}, mtime_min=90)
        folder.add("screen.mp4", {}, mtime_min=10)
        folder.add("camera.mts", {"creation_time": T0 + 20 * 60}, mtime_min=99)
        assert names(ingest.scan_folder(str(folder.root))) == ["screen.mp4", "camera.mts", "phone.mov"]

    def test_natural_key(self):
        assert sorted(["a10", "a2", "A1", "a1b"], key=ingest.natural_key) == ["A1", "a1b", "a2", "a10"]


class TestScanContents:
    def test_skips_hidden_sidecars_and_unreadable(self, folder):
        folder.add("C0001.MP4", {"duration": 120.5})
        folder.add("C0002.MP4", {"duration": 60.0}, mtime_min=1)
        folder.add(".C0003.MP4")  # hidden: never probed
        folder.add("._C0001.MP4")  # macOS resource fork on an exFAT card
        folder.add("C0001.XML")  # camera sidecar
        folder.add("C0001.LRF")  # DJI low-res sidecar
        folder.add("notes.txt")
        folder.add("broken.mov", ffmpeg_utils.FFmpegError(
            f"{folder.root}/broken.mov: Invalid data found when processing input"))
        folder.add("voice.m4v", {"width": None})
        (folder.root / "empty.mov").write_bytes(b"")
        scan = ingest.scan_folder(str(folder.root))
        assert names(scan) == ["C0001.MP4", "C0002.MP4"]
        assert scan["count"] == 2 and scan["total_duration"] == 180.5
        assert scan["name"] == "Shoot 2026-12-01"
        assert scan["ignored"] == 3  # XML, LRF, txt
        reasons = {s["name"]: s["reason"] for s in scan["skipped"]}
        assert reasons == {
            "broken.mov": "not readable as video: Invalid data found when processing input",
            "empty.mov": "empty file",
            "voice.m4v": "no video stream",
        }
        f = scan["files"][0]
        assert (f["width"], f["height"], f["fps"], f["size"]) == (1920, 1080, 25.0, 11)

    def test_recursive_only_on_request_and_never_into_hidden_folders(self, folder):
        folder.add("top.mov", {}, mtime_min=1)
        folder.add("deep.mov", {}, mtime_min=2, sub="Day 2")
        folder.add("trash.mov", {}, sub=".Trashes")
        assert names(ingest.scan_folder(str(folder.root))) == ["top.mov"]
        assert names(ingest.scan_folder(str(folder.root), recursive=True)) == ["top.mov", "Day 2/deep.mov"]

    def test_same_file_twice_is_listed_once(self, folder):
        f = folder.add("A.mov", {})
        (folder.root / "link-to-A.mov").symlink_to(f)
        assert len(ingest.scan_folder(str(folder.root))["files"]) == 1

    def test_bad_paths(self, folder):
        client = TestClient(main_mod.app)
        r = client.post("/api/folders/scan", json={"path": str(folder.root / "nope")})
        assert r.status_code == 404
        f = folder.add("A.mov", {})
        assert client.post("/api/folders/scan", json={"path": str(f)}).status_code == 400

    def test_pasted_paths_are_cleaned(self, folder):
        folder.add("A.mov", {})
        for raw in (f"  '{folder.root}'  ", f'"{folder.root}"', "file://" + str(folder.root).replace(" ", "%20")):
            assert names(ingest.scan_folder(raw)) == ["A.mov"], raw

    def test_creation_time_parsing(self):
        ct = ffmpeg_utils._creation_time
        assert ct("2026-12-01T09:00:00.000000Z") == T0
        assert ct("2026-12-01 09:00:00") == T0  # no zone: UTC, as QuickTime means it
        assert ct("2026-12-01T12:00:00+03:00") == T0
        assert ct("1970-01-01T00:00:00.000000Z") is None  # camera clock never set
        assert ct("1904-01-01T00:00:00Z") is None
        assert ct("yesterday") is None and ct(None) is None


def test_probe_reads_the_creation_tag_from_a_real_file(tmp_path):
    """The one test that runs the real ffmpeg/ffprobe: a tagged and an
    untagged file, and one ffprobe cannot read."""
    tagged = tmp_path / "tagged.mov"
    plain = tmp_path / "plain.mp4"
    for path, extra in ((tagged, ["-metadata", "creation_time=2026-12-01T09:00:00Z"]), (plain, [])):
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=10",
             "-t", "0.3", *extra, str(path)],
            check=True,
        )
    assert ffmpeg_utils.probe(tagged)["creation_time"] == T0
    assert ffmpeg_utils.probe(plain)["creation_time"] is None
    junk = tmp_path / "junk.mov"
    junk.write_bytes(b"\x00garbage" * 100)
    with pytest.raises(ffmpeg_utils.FFmpegError):
        ffmpeg_utils.probe(junk)


class TestFromFolder:
    def test_new_reel_from_folder(self, folder, monkeypatch):
        started = []
        monkeypatch.setattr(pipeline, "start", lambda reel_id, **kw: started.append((reel_id, kw)) or {"state": "running"})
        folder.add("C0002.MP4", {}, mtime_min=2)
        folder.add("C0001.MP4", {}, mtime_min=1)
        folder.add("broken.mov", ffmpeg_utils.FFmpegError("moov atom not found"))
        client = TestClient(main_mod.app)
        r = client.post("/api/reels/from-folder", json={"path": str(folder.root)})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["reel"]["name"] == "Shoot 2026-12-01"
        assert [c["name"] for c in body["clips"]] == ["C0001.MP4", "C0002.MP4"]
        assert body["added"] == 2 and body["skipped"][0]["name"] == "broken.mov"
        assert body["process"] == {"state": "running"}
        assert started == [(body["reel"]["id"], {"model_size": None, "language": None, "autoclean": True,
                                                  "proofread": True, "subtitles": True})]
        # the subtitles follow the spoken language unless asked otherwise
        assert subtitle_store.load(body["reel"]["id"])["settings"]["languages"] is None
        # symlinks to the originals, nothing copied
        for c in body["clips"]:
            src = storage.find_source(c["id"])
            assert src.is_symlink()
            assert src.resolve() == (folder.root / c["name"]).resolve()
        assert not storage.UPLOADS_DIR.exists() or not any(storage.UPLOADS_DIR.iterdir())

    def test_name_and_no_processing(self, folder, monkeypatch):
        monkeypatch.setattr(pipeline, "start", lambda *a, **k: pytest.fail("should not start"))
        folder.add("A.mov", {})
        r = TestClient(main_mod.app).post(
            "/api/reels/from-folder", json={"path": str(folder.root), "name": " Kamera ", "process": False})
        assert r.json()["reel"]["name"] == "Kamera" and r.json()["process"] is None

    def test_proofreading_and_subtitle_choices(self, folder, monkeypatch):
        started = []
        monkeypatch.setattr(pipeline, "start", lambda reel_id, **kw: started.append(kw) or {"state": "running"})
        folder.add("A.mov", {})
        client = TestClient(main_mod.app)
        r = client.post("/api/reels/from-folder", json={
            "path": str(folder.root), "proofread": False, "subtitles": True, "subtitle_languages": ["tr", "en"],
            "language": "tr"})
        assert r.status_code == 200, r.text
        assert started[-1]["proofread"] is False and started[-1]["subtitles"] is True
        assert subtitle_store.load(r.json()["reel"]["id"])["settings"]["languages"] == ["tr", "en"]
        # kept for later even when nothing is processed now
        r = client.post("/api/reels/from-folder", json={
            "path": str(folder.root), "process": False, "subtitle_languages": ["en"]})
        assert subtitle_store.load(r.json()["reel"]["id"])["settings"]["languages"] == ["en"]
        assert len(started) == 1
        # a language the subtitles do not know: refused before any reel is made
        before = len(storage.list_reels())
        r = client.post("/api/reels/from-folder", json={"path": str(folder.root), "subtitle_languages": ["xx"]})
        assert r.status_code == 400 and "unknown subtitle language" in r.json()["detail"]
        assert len(storage.list_reels()) == before and len(started) == 1

    def test_empty_folder_is_refused_without_creating_a_reel(self, folder):
        folder.add("notes.txt")
        before = len(storage.list_reels())
        r = TestClient(main_mod.app).post("/api/reels/from-folder", json={"path": str(folder.root)})
        assert r.status_code == 400 and "no readable video files" in r.json()["detail"]
        assert len(storage.list_reels()) == before

    def test_adding_a_folder_twice_skips_what_is_already_in(self, folder, monkeypatch):
        started = []
        monkeypatch.setattr(pipeline, "start", lambda reel_id, **kw: started.append(reel_id) or {})
        folder.add("A.mov", {}, mtime_min=1)
        client = TestClient(main_mod.app)
        rid = client.post("/api/reels", json={"name": "r"}).json()["reel"]["id"]
        r = client.post(f"/api/reels/{rid}/videos/from-folder", json={"path": str(folder.root)}).json()
        assert r["added"] == 1 and r["already_in_reel"] == 0
        folder.add("B.mov", {}, mtime_min=2)
        scan = client.post("/api/folders/scan", json={"path": str(folder.root), "reel_id": rid}).json()
        assert [(f["name"], f["in_reel"]) for f in scan["files"]] == [("A.mov", True), ("B.mov", False)]
        r = client.post(f"/api/reels/{rid}/videos/from-folder", json={"path": str(folder.root)}).json()
        assert r["added"] == 1 and r["already_in_reel"] == 1
        assert [c["name"] for c in r["clips"]] == ["A.mov", "B.mov"]
        r = client.post(f"/api/reels/{rid}/videos/from-folder", json={"path": str(folder.root)}).json()
        assert r["added"] == 0 and r["already_in_reel"] == 2 and r["process"] is None
        assert started == [rid, rid]  # processing started only when something was added


class TestPickFolder:
    def test_not_macos_answers_501(self, monkeypatch):
        monkeypatch.setattr(ingest.sys, "platform", "linux")
        r = TestClient(main_mod.app).post("/api/pick-folder")
        assert r.status_code == 501 and "Paste the folder path" in r.json()["detail"]

    def test_macos_chooser(self, monkeypatch):
        monkeypatch.setattr(ingest.sys, "platform", "darwin")
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return answer

        monkeypatch.setattr(ingest.subprocess, "run", fake_run)
        client = TestClient(main_mod.app)
        answer = SimpleNamespace(returncode=0, stdout="/Volumes/SSD/Shoot/\n", stderr="")
        assert client.post("/api/pick-folder").json() == {"path": "/Volumes/SSD/Shoot"}
        assert calls[0][:2] == ["osascript", "-e"] and "choose folder" in calls[0][2]
        answer = SimpleNamespace(returncode=1, stdout="", stderr="execution error: User canceled. (-128)")
        assert client.post("/api/pick-folder").json() == {"path": None}
        answer = SimpleNamespace(returncode=1, stdout="", stderr="something else")
        assert client.post("/api/pick-folder").status_code == 500


class TestUnpluggedDrive:
    """A clip whose original was on a drive that is now unplugged."""

    @pytest.fixture
    def unplugged(self, tmp_path, monkeypatch):
        isolate_storage(monkeypatch, tmp_path)
        fake_media(monkeypatch)
        monkeypatch.setattr(main_mod, "_enqueue_proxy", lambda cid: None)
        drive = tmp_path / "Volumes" / "SSD"
        drive.mkdir(parents=True)
        original = drive / "C0001.MP4"
        original.write_bytes(b"video")
        client = TestClient(main_mod.app)
        rid = client.post("/api/reels", json={"name": "r"}).json()["reel"]["id"]
        cid = client.post(f"/api/reels/{rid}/videos/from-paths",
                          json={"paths": [str(original)]}).json()["clips"][0]["id"]
        away = tmp_path / "away"
        return SimpleNamespace(client=client, rid=rid, cid=cid, drive=drive, away=away,
                               unplug=lambda: drive.rename(away), replug=lambda: away.rename(drive))

    def test_reel_and_clip_report_it(self, unplugged):
        u = unplugged
        assert u.client.get(f"/api/reels/{u.rid}").json()["clips"][0]["source_missing"] is False
        u.unplug()
        clip = u.client.get(f"/api/reels/{u.rid}").json()["clips"][0]
        assert clip["source_missing"] is True
        assert storage.find_source(u.cid) is not None  # the link is still there
        for url in (f"/api/projects/{u.cid}/video", f"/api/projects/{u.cid}/proxy"):
            r = u.client.get(url)
            assert r.status_code == 409
            assert r.json()["detail"].startswith("source missing: reconnect the drive")
            assert "C0001.MP4" in r.json()["detail"]
        u.replug()
        assert u.client.get(f"/api/reels/{u.rid}").json()["clips"][0]["source_missing"] is False
        assert u.client.get(f"/api/projects/{u.cid}/video").status_code == 200

    def test_nothing_crashes_without_audio(self, unplugged):
        u = unplugged
        u.unplug()
        peaks = u.client.get(f"/api/reels/{u.rid}/peaks")
        assert peaks.status_code == 200
        assert set(peaks.json()["max"]) == {0} and len(peaks.json()["max"]) == 500  # 10 s of silence
        r = u.client.put(f"/api/projects/{u.cid}/cut-params", json={})
        assert r.status_code == 409 and "reconnect the drive" in r.json()["detail"]
        assert u.client.put(f"/api/reels/{u.rid}/cut-params?apply=all", json={}).status_code == 200
        r = u.client.get(f"/api/reels/{u.rid}/audio")
        assert r.status_code == 409
        r = u.client.get(f"/api/reels/{u.rid}/export/fcpxml")
        assert r.status_code == 409 and "to export “C0001.MP4”" in r.json()["detail"]
        r = u.client.post(f"/api/projects/{u.cid}/prepare-audio")
        assert r.status_code == 200

    def test_audio_extracted_earlier_keeps_everything_working(self, unplugged, monkeypatch):
        u = unplugged
        sources.ensure_audio(u.cid)  # extracted while the drive was connected
        p = storage.load_project(u.cid)
        p.probe_fp, p.start_tc, p.nb_frames = [5, 0], "01:00:00:00", 300  # cached at processing time
        storage.save_project(p)
        u.unplug()
        assert u.client.get(f"/api/reels/{u.rid}/peaks").status_code == 200
        assert u.client.put(f"/api/projects/{u.cid}/cut-params", json={}).status_code == 200
        # transcription only needs the audio
        asr = FakeASR()
        monkeypatch.setattr(main_mod, "transcribe", asr)
        out = main_mod.transcribe_clip(u.cid, "small", None, lambda v, m="": None, lambda: False)
        assert out["segments"] == 1
        # the export references the original by path, with the cached timing
        # (probing the unreachable file now would return nothing)
        monkeypatch.setattr(ffmpeg_utils, "start_timecode", lambda src: pytest.fail("re-probed"))
        r = u.client.get(f"/api/reels/{u.rid}/export/fcpxml")
        assert r.status_code == 200
        assert "Volumes/SSD/C0001.MP4" in r.text

    def test_transcribing_without_audio_says_what_to_do(self, unplugged, monkeypatch):
        u = unplugged
        u.unplug()
        monkeypatch.setattr(main_mod, "transcribe", FakeASR())
        with pytest.raises(sources.SourceMissing):
            main_mod.transcribe_clip(u.cid, "small", None, lambda v, m="": None, lambda: False)
        p = storage.load_project(u.cid)
        assert p.status == ProjectStatus.error
        assert p.error.startswith("source missing: reconnect the drive (")


def test_atomic_saves_leave_no_temp_files(tmp_path, monkeypatch):
    isolate_storage(monkeypatch, tmp_path)
    from app.models import Project, Reel

    storage.save_project(Project(id="p1", name="p", source_filename="source.mov"))
    storage.save_reel(Reel(id="reel_1", name="r"))
    assert sorted(p.name for p in storage.project_dir("p1").iterdir()) == ["project.json"]
    assert sorted(p.name for p in storage.REELS_DIR.iterdir()) == ["reel_1.json"]


def test_audio_is_extracted_once_when_asked_concurrently(tmp_path, monkeypatch):
    """The pipeline and a waveform request asking for the same clip's audio at
    once share one extraction."""
    import threading

    isolate_storage(monkeypatch, tmp_path)
    audio = fake_media(monkeypatch, audio_s=0.2)
    src = tmp_path / "a.mov"
    src.write_bytes(b"v")
    clip = main_mod._create_clip_from_path(str(src))
    threads = [threading.Thread(target=sources.ensure_audio, args=(clip.id,)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert audio.calls == [clip.id]
