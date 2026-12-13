"""Overlays on a reel: stored, checked, and kept in step when clips are
removed, split and merged."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import dropfolder, library, storage
from app.main import app
from app.models import LibraryAsset, Project


@pytest.fixture(autouse=True)
def _drop_folder_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv(dropfolder.ENV_FOLDER, str(tmp_path / "memes"))


@pytest.fixture
def client():
    return TestClient(app)


def asset(name="gag", kind="video", duration=4.0, **extra) -> LibraryAsset:
    a = LibraryAsset(id=library.new_asset_id(), name=name, kind=kind, duration=duration,
                     source_filename="source.mp4", **extra)
    storage.save_asset(a)
    return a


def clip(cid: str, reel_id: str, duration=40.0, **extra) -> Project:
    d = storage.project_dir(cid)
    d.mkdir(parents=True, exist_ok=True)
    (d / "source.mp4").write_bytes(b"fake-video")
    (d / "audio.wav").write_bytes(b"fake-audio")
    p = Project(id=cid, name="talk", source_filename="source.mp4", reel_id=reel_id, duration=duration, **extra)
    storage.save_project(p)
    return p


@pytest.fixture
def reel(client):
    rid = client.post("/api/reels", json={"name": "Funny"}).json()["reel"]["id"]
    clip("c1", rid)
    clip("c2", rid, duration=30.0, src_in=5.0, src_out=20.0)
    r = storage.load_reel(rid)
    r.clip_ids = ["c1", "c2"]
    storage.save_reel(r)
    return rid


def add(client, rid, **body):
    return client.post(f"/api/reels/{rid}/overlays", json=body)


class TestCreate:
    def test_defaults_and_the_reel_detail(self, client, reel):
        a = asset()
        r = add(client, reel, asset_id=a.id, clip_id="c1", at=3.0)
        assert r.status_code == 200, r.text
        ov = r.json()["overlay"]
        assert ov["id"].startswith("ov_")
        assert {k: ov[k] for k in ("asset_id", "clip_id", "at", "duration", "asset_in", "mode", "x", "y", "w",
                                   "volume", "duck_db", "loop")} == {
            "asset_id": a.id, "clip_id": "c1", "at": 3.0, "duration": None, "asset_in": None, "mode": "over",
            "x": 0.5, "y": 0.5, "w": 0.4, "volume": 1.0, "duck_db": 0.0, "loop": False}
        detail = client.get(f"/api/reels/{reel}").json()
        assert [o["id"] for o in detail["reel"]["overlays"]] == [ov["id"]]
        # using an asset counts
        assert storage.load_asset(a.id).use_count == 1

    def test_all_fields_and_gifs_loop(self, client, reel):
        g = asset("dance", kind="gif", duration=1.2)
        ov = add(client, reel, asset_id=g.id, clip_id="c2", at=6.5, duration=2.0, asset_in=0.2, mode="full",
                 x=0.2, y=0.8, w=0.25, volume=0.0, duck_db=12.0).json()["overlay"]
        assert ov["loop"] is True and ov["mode"] == "full" and ov["duck_db"] == 12.0
        ov = add(client, reel, asset_id=g.id, clip_id="c2", at=6.5, loop=False).json()["overlay"]
        assert ov["loop"] is False

    @pytest.mark.parametrize("body,status,why", [
        ({"clip_id": "nope"}, 404, "clip not in reel"),
        ({"asset_id": "asset_nope"}, 404, "asset not found"),
        ({"clip_id": "c2", "at": 3.0}, 400, "inside the clip (5.00–20.00 s"),
        ({"clip_id": "c2", "at": 20.0}, 400, "inside the clip"),
        ({"at": 40.0}, 400, "inside the clip"),
        ({"at": -0.5}, 400, "inside the clip"),
        ({"duration": 0}, 400, "duration"),
        ({"asset_in": 4.0}, 400, "inside the asset"),
        ({"asset_in": -1}, 400, "negative"),
        ({"x": 1.5}, 400, "`x` must be between 0 and 1"),
        ({"w": 0}, 400, "`w`"),
        ({"volume": -1}, 400, "volume"),
        ({"duck_db": -3}, 400, "duck_db"),
        ({"mode": "sideways"}, 422, None),
    ])
    def test_checks(self, client, reel, body, status, why):
        a = asset()
        payload = {"asset_id": a.id, "clip_id": "c1", "at": 3.0, **body}
        r = add(client, reel, **payload)
        assert r.status_code == status, r.text
        if why:
            assert why in r.json()["detail"]
        assert storage.load_reel(reel).overlays == []
        assert storage.load_asset(a.id).use_count == 0

    def test_the_edges_of_a_trimmed_clip(self, client, reel):
        a = asset()
        assert add(client, reel, asset_id=a.id, clip_id="c2", at=5.0).status_code == 200
        assert add(client, reel, asset_id=a.id, clip_id="c2", at=19.9).status_code == 200

    def test_unknown_reel(self, client):
        assert add(client, "reel_nope", asset_id="a", clip_id="c", at=0).status_code == 404


class TestChange:
    def test_put_and_delete(self, client, reel):
        a, b = asset(), asset("other", kind="image", duration=None)
        ov = add(client, reel, asset_id=a.id, clip_id="c1", at=3.0, duration=2.5).json()["overlay"]
        url = f"/api/reels/{reel}/overlays/{ov['id']}"
        got = client.put(url, json={"x": 0.1, "volume": 0.5, "mode": "full"}).json()["overlay"]
        assert (got["x"], got["volume"], got["mode"], got["duration"], got["at"]) == (0.1, 0.5, "full", 2.5, 3.0)
        got = client.put(url, json={"duration": None}).json()["overlay"]
        assert got["duration"] is None
        # to another clip, then a time outside it is refused
        got = client.put(url, json={"clip_id": "c2", "at": 10.0}).json()["overlay"]
        assert (got["clip_id"], got["at"]) == ("c2", 10.0)
        r = client.put(url, json={"at": 25.0})
        assert r.status_code == 400
        assert storage.load_reel(reel).overlays[0].at == 10.0  # unchanged
        got = client.put(url, json={"asset_id": b.id}).json()["overlay"]
        assert got["asset_id"] == b.id
        assert client.put(f"/api/reels/{reel}/overlays/ov_nope", json={"x": 0.2}).status_code == 404
        r = client.delete(url)
        assert r.json() == {"ok": True, "overlays": []}
        assert client.delete(url).status_code == 404

    def test_the_listing_fills_in_defaults(self, client, reel):
        a = asset(duration=10.0, trim_in=2.0, trim_out=5.0)
        img = asset("pic", kind="image", duration=None)
        add(client, reel, asset_id=a.id, clip_id="c1", at=1.0)
        add(client, reel, asset_id=a.id, clip_id="c1", at=2.0, asset_in=4.0)
        add(client, reel, asset_id=img.id, clip_id="c1", at=3.0)
        add(client, reel, asset_id=img.id, clip_id="c1", at=4.0, duration=1.5)
        listed = client.get(f"/api/reels/{reel}/overlays").json()["overlays"]
        assert [o["resolved"] for o in listed] == [
            {"asset_in": 2.0, "duration": 3.0},
            {"asset_in": 4.0, "duration": 1.0},
            {"asset_in": 0.0, "duration": 3.0},
            {"asset_in": 0.0, "duration": 1.5},
        ]
        assert [o["asset_kind"] for o in listed] == ["video", "video", "image", "image"]
        assert listed[0]["asset_name"] == "gag"


class TestKeptInStep:
    def test_removing_a_clip_removes_its_overlays(self, client, reel):
        a = asset()
        add(client, reel, asset_id=a.id, clip_id="c1", at=1.0)
        keep = add(client, reel, asset_id=a.id, clip_id="c2", at=6.0).json()["overlay"]["id"]
        detail = client.delete(f"/api/reels/{reel}/videos/c1").json()
        assert [o["id"] for o in detail["reel"]["overlays"]] == [keep]

    def test_split_moves_later_overlays_and_merge_brings_them_back(self, client, reel):
        a = asset()
        ids = {}
        for at in (2.0, 9.99, 10.0, 25.0):
            ids[at] = add(client, reel, asset_id=a.id, clip_id="c1", at=at).json()["overlay"]["id"]
        other = add(client, reel, asset_id=a.id, clip_id="c2", at=6.0).json()["overlay"]["id"]
        detail = client.post("/api/projects/c1/split", json={"t": 10.0}).json()
        twin = detail["reel"]["clip_ids"][1]
        where = {o["id"]: (o["clip_id"], o["at"]) for o in detail["reel"]["overlays"]}
        assert where[ids[2.0]] == ("c1", 2.0) and where[ids[9.99]] == ("c1", 9.99)
        assert where[ids[10.0]] == (twin, 10.0) and where[ids[25.0]] == (twin, 25.0)
        assert where[other] == ("c2", 6.0)
        # each half accepts overlays only inside its own window now
        assert add(client, reel, asset_id=a.id, clip_id="c1", at=12.0).status_code == 400
        new = add(client, reel, asset_id=a.id, clip_id=twin, at=12.0).json()["overlay"]["id"]
        detail = client.post(f"/api/reels/{reel}/merge", json={"left_id": "c1"}).json()
        where = {o["id"]: o["clip_id"] for o in detail["reel"]["overlays"]}
        assert where == {ids[2.0]: "c1", ids[9.99]: "c1", ids[10.0]: "c1", ids[25.0]: "c1", new: "c1",
                         other: "c2"}


class TestNumbers:
    @pytest.mark.parametrize("field", ["at", "duration", "asset_in", "x", "y", "w", "volume", "duck_db"])
    def test_every_number_must_be_a_number(self, client, reel, field):
        from app import overlays

        a = asset()
        body = '{"asset_id": "%s", "clip_id": "c1", "at": 3.0, "%s": NaN}' % (a.id, field)
        if field == "at":
            body = '{"asset_id": "%s", "clip_id": "c1", "at": NaN}' % a.id
        r = client.post(f"/api/reels/{reel}/overlays", content=body, headers={"Content-Type": "application/json"})
        assert r.status_code == 400 and "must be a number" in r.json()["detail"], r.text
        assert storage.load_reel(reel).overlays == []
        with pytest.raises(overlays.OverlayError, match="must be a number"):
            overlays.create(storage.load_reel(reel), {"asset_id": a.id, "clip_id": "c1", "at": 3.0, field: float("nan")})
        ov = add(client, reel, asset_id=a.id, clip_id="c1", at=3.0).json()["overlay"]
        with pytest.raises(overlays.OverlayError, match="must be a number"):
            overlays.update(storage.load_reel(reel), ov["id"], {field: float("inf")})
        assert len(storage.load_reel(reel).overlays) == 1
