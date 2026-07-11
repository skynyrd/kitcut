import pytest
from fastapi.testclient import TestClient
from app.main import app
from app import main as main_mod
from app import storage
from app.models import Project, Segment, SilenceGap, Word


@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    return TestClient(app)


@pytest.fixture
def fake_ffmpeg(monkeypatch):
    """Stub every ffmpeg/ffprobe touchpoint used by upload/insert flows, so API
    tests exercise the endpoints without real media."""
    meta = {
        "duration": 2.0,
        "width": 1920,
        "height": 1080,
        "fps": 25.0,
        "has_audio": True,
        "audio_rate": 48000,
    }
    monkeypatch.setattr(main_mod.ffmpeg_utils, "probe", lambda src: dict(meta))
    monkeypatch.setattr(
        main_mod.ffmpeg_utils,
        "extract_thumb",
        lambda src, dst, at, height=270: dst.write_bytes(b"jpg") or dst,
    )
    monkeypatch.setattr(
        main_mod.ffmpeg_utils,
        "extract_audio",
        lambda src, dst, sample_rate=16000: dst.write_bytes(b"wav") or dst,
    )
    monkeypatch.setattr(main_mod, "_enqueue_proxy", lambda project_id: None)
    return meta


class TestHealth:
    """Test health endpoint."""

    def test_health_check(self, client):
        """Test GET /api/health returns OK status."""
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "ffmpeg" in data
        assert "media_dir" in data
        assert "model_dir" in data


class TestProjects:
    """Test project endpoints."""

    def test_list_projects_empty(self, client):
        """Test listing projects returns a list."""
        response = client.get("/api/projects")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)


class TestReels:
    """Test reel endpoints."""

    def test_create_reel(self, client):
        """Test creating a reel."""
        response = client.post("/api/reels", json={"name": "test_reel"})
        assert response.status_code == 200
        data = response.json()
        assert "reel" in data
        assert data["reel"]["name"] == "test_reel"
        assert "clip_ids" in data["reel"]

    def test_list_reels(self, client):
        """Test listing reels."""
        response = client.get("/api/reels")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)


class TestTransitions:
    """Per-seam transition flags: cut-join (on CutRegion) + clip-junction (on Reel)."""

    def test_cut_transition_roundtrips(self, client):
        proj = Project(
            id="t_cut_trans", name="t", source_filename="t.mov", duration=10.0
        )
        storage.save_project(proj)
        try:
            r = client.put(
                f"/api/projects/{proj.id}/cuts",
                json=[
                    {"id": "c1", "start": 4.0, "end": 5.0,
                     "source": "manual", "kind": "speech", "transition": True}
                ],
            )
            assert r.status_code == 200
            cuts = r.json()["cuts"]
            assert len(cuts) == 1 and cuts[0]["transition"] is True
        finally:
            storage.delete_project(proj.id)

    def test_junction_transition_toggle(self, client):
        rid = client.post("/api/reels", json={"name": "jt"}).json()["reel"]["id"]
        # membership is validated against clip_ids, not project existence — inject ids
        reel = storage.load_reel(rid)
        reel.clip_ids = ["clipA", "clipB"]
        storage.save_reel(reel)
        try:
            base = f"/api/reels/{rid}/junction-transitions"
            r = client.put(base, json={"left_clip_id": "clipA", "enabled": False})
            assert r.status_code == 200
            assert r.json()["reel"]["disabled_junctions"] == ["clipA"]
            # re-enable removes it again
            r = client.put(base, json={"left_clip_id": "clipA", "enabled": True})
            assert r.json()["reel"]["disabled_junctions"] == []
            # a clip not in the reel is rejected
            r = client.put(base, json={"left_clip_id": "nope", "enabled": False})
            assert r.status_code == 404
        finally:
            storage.delete_reel(rid)


class TestLibrary:
    """Global asset library: upload/rename/delete + insert into a reel."""

    def _upload(self, client, name="gag.mp4"):
        r = client.post(
            "/api/library", files=[("files", (name, b"fake-bytes", "video/mp4"))]
        )
        assert r.status_code == 200
        return r.json()[0]

    def test_upload_lists_and_renames(self, client, fake_ffmpeg):
        asset = self._upload(client, "1 minute later.mp4")
        try:
            assert asset["kind"] == "video"
            assert asset["duration"] == 2.0
            assert asset["name"] == "1 minute later"
            listed = client.get("/api/library").json()
            assert any(a["id"] == asset["id"] for a in listed)
            # thumbnail was generated (stubbed) and served
            assert client.get(f"/api/library/{asset['id']}/thumb").status_code == 200
            assert client.get(f"/api/library/{asset['id']}/media").status_code == 200
            r = client.put(
                f"/api/library/{asset['id']}/name", json={"name": "later gag"}
            )
            assert r.json()["name"] == "later gag"
        finally:
            storage.delete_asset(asset["id"])

    def test_audio_kind_detected(self, client, fake_ffmpeg, monkeypatch):
        monkeypatch.setattr(
            main_mod.ffmpeg_utils,
            "probe",
            lambda src: {
                "duration": 0.5, "width": None, "height": None, "fps": None,
                "has_audio": True, "audio_rate": 44100,
            },
        )
        asset = self._upload(client, "scratch.wav")
        try:
            assert asset["kind"] == "audio"
            # no video stream → no thumb
            assert client.get(f"/api/library/{asset['id']}/thumb").status_code == 404
        finally:
            storage.delete_asset(asset["id"])

    def test_insert_into_reel_and_delete_guard(self, client, fake_ffmpeg):
        asset = self._upload(client)
        a = Project(id="lib_a", name="A", source_filename="a.mov", duration=10.0)
        b = Project(id="lib_b", name="B", source_filename="b.mov", duration=8.0)
        storage.save_project(a)
        storage.save_project(b)
        rid = client.post("/api/reels", json={"name": "libreel"}).json()["reel"]["id"]
        reel = storage.load_reel(rid)
        reel.clip_ids = ["lib_a", "lib_b"]
        storage.save_reel(reel)
        clip_id = None
        try:
            r = client.post(
                f"/api/reels/{rid}/assets",
                json={"asset_id": asset["id"], "index": 1},
            )
            assert r.status_code == 200
            detail = r.json()
            ids = [c["id"] for c in detail["clips"]]
            clip_id = ids[1]
            assert ids[0] == "lib_a" and ids[2] == "lib_b"
            assert detail["clips"][1]["asset_id"] == asset["id"]
            assert detail["clips"][1]["status"] == "transcribed"
            # timeline offsets accumulate across the inserted asset
            tl = client.get(f"/api/reels/{rid}/timeline").json()
            assert [c["offset"] for c in tl["clips"]] == [0.0, 10.0, 12.0]
            assert tl["clips"][1]["asset_id"] == asset["id"]
            # eager audio: the clip's WAV exists without any reel-audio request
            assert storage.audio_path(clip_id).exists()
            # deletion refused while referenced, listing the reel by name
            r = client.delete(f"/api/library/{asset['id']}")
            assert r.status_code == 409
            assert "libreel" in r.json()["detail"]
            # removing the clip frees the asset; the library copy is untouched
            client.delete(f"/api/reels/{rid}/videos/{clip_id}?delete_media=true")
            clip_id = None
            assert storage.find_asset_source(asset["id"]) is not None
            assert client.delete(f"/api/library/{asset['id']}").status_code == 200
        finally:
            if clip_id:
                storage.delete_project(clip_id)
            storage.delete_reel(rid)
            storage.delete_project("lib_a")
            storage.delete_project("lib_b")
            storage.delete_asset(asset["id"])


class TestReelTranscript:
    """Reel-wide transcript endpoint: segments + real silences per clip."""

    def test_reel_transcript(self, client):
        a = Project(
            id="tt_a", name="A", source_filename="a.mov", duration=10.0,
            segments=[Segment(id=0, start=1.0, end=2.0, text="hi there", words=[
                Word(text="hi", start=1.0, end=1.4),
                Word(text="there", start=1.5, end=2.0, removed=True),
            ])],
            silences=[SilenceGap(start=0.0, end=1.0)],
        )
        b = Project(
            id="tt_b", name="B", source_filename="b.mov", duration=8.0,
            segments=[Segment(id=0, start=0.5, end=1.5, text="ok", words=[
                Word(text="ok", start=0.5, end=1.5),
            ])],
        )
        storage.save_project(a)
        storage.save_project(b)
        rid = client.post("/api/reels", json={"name": "tr"}).json()["reel"]["id"]
        reel = storage.load_reel(rid)
        reel.clip_ids = ["tt_a", "tt_b"]
        storage.save_reel(reel)
        try:
            data = client.get(f"/api/reels/{rid}/transcript").json()
            clips = data["clips"]
            assert [c["id"] for c in clips] == ["tt_a", "tt_b"]
            # offsets are cumulative original durations
            assert clips[0]["offset"] == 0.0
            assert clips[1]["offset"] == 10.0
            # per-word removed flags round-trip
            assert clips[0]["segments"][0]["words"][1]["removed"] is True
            # real detected silences are exposed (not re-derived from segments)
            assert clips[0]["silences"][0] == {"start": 0.0, "end": 1.0, "kind": "speech"}
            assert "kept" in clips[0]
        finally:
            storage.delete_reel(rid)
            storage.delete_project("tt_a")
            storage.delete_project("tt_b")
