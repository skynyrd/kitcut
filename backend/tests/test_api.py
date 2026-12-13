import os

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

    def test_reels_are_listed_latest_first(self, client):
        """The reel changed last comes first, whatever order they were made in."""
        ids = [client.post("/api/reels", json={"name": n}).json()["reel"]["id"] for n in ("a", "b", "c")]
        for k, rid in enumerate(ids):  # made in this order, a few seconds apart
            os.utime(storage.reel_json_path(rid), (1_700_000_000 + 10 * k,) * 2)
        assert [r["id"] for r in client.get("/api/reels").json()] == ids[::-1]
        os.utime(storage.reel_json_path(ids[0]), (1_700_000_100,) * 2)  # the first one is changed again
        assert [r["id"] for r in client.get("/api/reels").json()] == [ids[0], ids[2], ids[1]]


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


class TestTrimWindow:
    """Phase 21: src_in/src_out clamp kept/stats/timeline; split + merge."""

    def test_window_clamps_kept_and_stats(self, client):
        from app import cuts as cutlib
        from app.models import CutRegion

        p = Project(
            id="tw_a", name="A", source_filename="a.mov", duration=30.0,
            src_in=5.0, src_out=20.0,
            cuts=[CutRegion(id="c1", start=8.0, end=10.0)],
        )
        assert cutlib.project_kept(p) == [(5.0, 8.0), (10.0, 20.0)]
        stats = cutlib.project_stats(p)
        assert stats["original_s"] == 15.0
        assert stats["final_s"] == 13.0
        assert stats["removed_s"] == 2.0

    def test_timeline_uses_effective_durations(self, client):
        a = Project(id="tw_b", name="A", source_filename="a.mov", duration=10.0)
        b = Project(
            id="tw_c", name="B", source_filename="b.mov", duration=40.0,
            src_in=5.0, src_out=20.0,
        )
        storage.save_project(a)
        storage.save_project(b)
        rid = client.post("/api/reels", json={"name": "tw"}).json()["reel"]["id"]
        reel = storage.load_reel(rid)
        reel.clip_ids = ["tw_b", "tw_c"]
        storage.save_reel(reel)
        try:
            tl = client.get(f"/api/reels/{rid}/timeline").json()
            assert [c["offset"] for c in tl["clips"]] == [0.0, 10.0]
            assert [c["duration"] for c in tl["clips"]] == [10.0, 15.0]
            assert [c["src_in"] for c in tl["clips"]] == [0.0, 5.0]
            assert tl["totals"]["original_s"] == 25.0
            tr = client.get(f"/api/reels/{rid}/transcript").json()
            assert tr["clips"][1]["src_in"] == 5.0
            assert tr["clips"][1]["duration"] == 15.0
        finally:
            storage.delete_reel(rid)
            storage.delete_project("tw_b")
            storage.delete_project("tw_c")


class TestSplitMerge:
    """POST /split duplicates the project into windowed halves; /merge re-joins."""

    def _make_clip(self, tmp_path, rid, cid="sp_a"):
        d = storage.project_dir(cid)
        d.mkdir(parents=True, exist_ok=True)
        (d / "source.mp4").write_bytes(b"fake-video")
        (d / "audio.wav").write_bytes(b"fake-audio")
        p = Project(
            id=cid, name="talk", source_filename="source.mp4", reel_id=rid,
            duration=40.0,
            segments=[Segment(id=0, start=0.0, end=20.0, text="hi there friend", words=[
                Word(text="hi", start=1.0, end=2.0),
                Word(text="there", start=9.0, end=11.0),  # midpoint 10 → right half at t=10
                Word(text="friend", start=15.0, end=16.0),
            ])],
        )
        from app.models import CutRegion
        p.cuts = [
            CutRegion(id="left-cut", start=3.0, end=4.0, source="manual"),
            CutRegion(id="span-cut", start=8.0, end=12.0, source="manual"),
            CutRegion(id="right-cut", start=30.0, end=31.0, source="manual"),
        ]
        storage.save_project(p)
        return p

    def test_split_then_merge_roundtrip(self, client, tmp_path):
        rid = client.post("/api/reels", json={"name": "sp"}).json()["reel"]["id"]
        self._make_clip(tmp_path, rid)
        reel = storage.load_reel(rid)
        reel.clip_ids = ["sp_a"]
        storage.save_reel(reel)
        twin_id = None
        try:
            from app import cuts as cutlib
            orig = storage.load_project("sp_a")
            orig_kept = cutlib.project_kept(orig)
            orig_cuts = [(c.id, c.start, c.end) for c in orig.cuts]

            # guard: too close to the edge
            r = client.post("/api/projects/sp_a/split", json={"t": 0.1})
            assert r.status_code == 400

            r = client.post("/api/projects/sp_a/split", json={"t": 10.0})
            assert r.status_code == 200
            ids = [c["id"] for c in r.json()["clips"]]
            assert ids[0] == "sp_a" and len(ids) == 2
            twin_id = ids[1]
            a = storage.load_project("sp_a")
            b = storage.load_project(twin_id)
            assert a.src_out == 10.0 and b.src_in == 10.0 and b.src_out is None
            assert a.name == "talk ①" and b.name == "talk ②"
            # twin shares the same source file via symlink
            assert storage.find_source(twin_id).resolve() == storage.find_source("sp_a").resolve()
            assert storage.audio_path(twin_id).exists()
            # kept splits cleanly: A ⊆ [0,10], B ⊆ [10,40], total preserved
            ka, kb = cutlib.project_kept(a), cutlib.project_kept(b)
            assert all(e <= 10.0 for _, e in ka) and all(s >= 10.0 for s, _ in kb)
            total = sum(e - s for s, e in ka) + sum(e - s for s, e in kb)
            assert abs(total - sum(e - s for s, e in orig_kept)) < 1e-6

            # merge restores the original single clip
            r = client.post(f"/api/reels/{rid}/merge", json={"left_id": "sp_a"})
            assert r.status_code == 200
            assert [c["id"] for c in r.json()["clips"]] == ["sp_a"]
            merged = storage.load_project("sp_a")
            assert merged.src_out is None and merged.src_in == 0.0
            assert merged.name == "talk"
            assert [(c.id, c.start, c.end) for c in merged.cuts] == orig_cuts
            assert cutlib.project_kept(merged) == orig_kept
            assert storage.load_project(twin_id) is None
            twin_id = None
        finally:
            if twin_id:
                storage.delete_project(twin_id)
            storage.delete_reel(rid)
            storage.delete_project("sp_a")

    def test_merge_keeps_divergent_edits_per_side(self, client, tmp_path):
        rid = client.post("/api/reels", json={"name": "sp2"}).json()["reel"]["id"]
        self._make_clip(tmp_path, rid, cid="sp_b")
        reel = storage.load_reel(rid)
        reel.clip_ids = ["sp_b"]
        storage.save_reel(reel)
        try:
            r = client.post("/api/projects/sp_b/split", json={"t": 10.0})
            twin_id = [c["id"] for c in r.json()["clips"]][1]
            # edit the RIGHT half: drop its cuts, remove its word ("there", mid 10)
            b = storage.load_project(twin_id)
            b.cuts = []
            b.segments[0].words[1].removed = True
            storage.save_project(b)

            client.post(f"/api/reels/{rid}/merge", json={"left_id": "sp_b"})
            merged = storage.load_project("sp_b")
            ids = {c.id for c in merged.cuts}
            # left side intact; span cut clamped to the left half; right-side cuts gone
            assert "left-cut" in ids and "right-cut" not in ids
            span = next(c for c in merged.cuts if c.id == "span-cut")
            assert (span.start, span.end) == (8.0, 10.0)
            # the right half's word edit survives (midpoint rule)
            assert merged.segments[0].words[1].removed is True
            assert merged.segments[0].words[0].removed is False
        finally:
            storage.delete_reel(rid)
            storage.delete_project("sp_b")


class TestVadCache:
    """Phase 22.1: repeated thresholds never re-run Silero (memoized per clip)."""

    def test_threshold_flips_hit_cache(self, client, monkeypatch):
        calls = []
        monkeypatch.setattr(
            main_mod.vad,
            "detect_speech",
            lambda audio, th: calls.append(th) or [(0.0, 1.0)],
        )
        p = Project(id="vc_a", name="A", source_filename="a.mov", duration=10.0)
        storage.save_project(p)
        storage.audio_path("vc_a").write_bytes(b"wav")
        base = {
            "mode": "adaptive", "speech_min_silence_ms": 400, "pad_ms": 80,
            "broll_min_ms": 2500, "broll_keep_ms": 1500, "keep_nonspeech": True,
        }
        try:
            for th, expected_calls in ((0.5, 1), (0.5, 1), (0.6, 2), (0.5, 2), (0.6, 2)):
                r = client.put(
                    "/api/projects/vc_a/cut-params", json={**base, "vad_threshold": th}
                )
                assert r.status_code == 200
                assert len(calls) == expected_calls, f"threshold {th}"
            # the cache round-trips through project.json
            saved = storage.load_project("vc_a")
            assert set(saved.speech_regions_cache) == {"0.5000", "0.6000"}
        finally:
            storage.delete_project("vc_a")


class TestProbeCache:
    """Phase 22.2: exports read start_tc/nb_frames from the Project, ffprobe
    only on fingerprint miss."""

    def test_second_export_probes_zero_times(self, client, tmp_path, monkeypatch):
        from app import fcpxml as fcpmod

        src = tmp_path / "src.mov"
        src.write_bytes(b"fake-media")
        counts = {"tc": 0, "frames": 0}
        monkeypatch.setattr(
            fcpmod.ffmpeg_utils,
            "start_timecode",
            lambda p: counts.__setitem__("tc", counts["tc"] + 1) or None,
        )
        monkeypatch.setattr(
            fcpmod.ffmpeg_utils,
            "video_frame_count",
            lambda p: counts.__setitem__("frames", counts["frames"] + 1) or 100_000,
        )
        p = Project(
            id="pc_a", name="A", source_filename="src.mov", duration=10.0,
            width=1920, height=1080, fps=25.0, audio_rate=48000,
        )
        storage.save_project(p)
        from app.models import Reel
        reel = Reel(id="pc_reel", name="pc", clip_ids=["pc_a"])
        try:
            xml1 = fcpmod.build_reel_fcpxml(reel, [(p, src)], transitions=False)
            first = dict(counts)
            assert first["tc"] >= 1 and first["frames"] >= 1
            # persisted onto the stored project
            saved = storage.load_project("pc_a")
            assert saved.nb_frames == 100_000 and saved.probe_fp is not None
            # a fresh load (new export) probes nothing and emits identical XML
            xml2 = fcpmod.build_reel_fcpxml(reel, [(saved, src)], transitions=False)
            assert dict(counts) == first
            assert xml2 == xml1
        finally:
            storage.delete_project("pc_a")


class TestPeaks:
    """Phase 22.3: server-side waveform peaks replace the client WAV decode."""

    @staticmethod
    def _write_wav(path, seconds=2.0, sr=16000, amp=16384):
        import math
        import wave as wavmod

        with wavmod.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            n = int(seconds * sr)
            frames = bytearray()
            for i in range(n):
                v = int(amp * math.sin(2 * math.pi * 440 * i / sr))
                frames += v.to_bytes(2, "little", signed=True)
            w.writeframes(bytes(frames))

    def test_peaks_endpoint_slices_windows(self, client):
        a = Project(id="pk_a", name="A", source_filename="a.mov", duration=2.0)
        b = Project(
            id="pk_b", name="B", source_filename="b.mov", duration=2.0,
            src_in=0.5, src_out=1.5,
        )
        for p in (a, b):
            storage.save_project(p)
            self._write_wav(storage.audio_path(p.id))
        rid = client.post("/api/reels", json={"name": "pk"}).json()["reel"]["id"]
        reel = storage.load_reel(rid)
        reel.clip_ids = ["pk_a", "pk_b"]
        storage.save_reel(reel)
        try:
            r = client.get(f"/api/reels/{rid}/peaks")
            assert r.status_code == 200
            data = r.json()
            assert data["rate"] == 50
            # A contributes 2.0s * 50 = 100 pairs; B's window 0.5..1.5 → 50
            assert len(data["min"]) == len(data["max"]) == 150
            # a full-scale-ish sine reaches near ±64 (amp 16384/32768 * 127)
            assert max(data["max"]) >= 60 and min(data["min"]) <= -60
            # per-clip peaks are cached beside the WAV
            from app import peaks as peaksmod

            assert peaksmod.peaks_path("pk_a").exists()
            # payload is tiny compared to the WAV it replaces
            assert len(r.content) < storage.audio_path("pk_a").stat().st_size
        finally:
            storage.delete_reel(rid)
            storage.delete_project("pk_a")
            storage.delete_project("pk_b")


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
