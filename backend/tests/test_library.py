"""The media library: kinds from the content, new asset fields (and old
asset files without them), search with Turkish letters, filters, sorting,
tags, edits, default trims, use counts and fingerprints."""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from app import dropfolder, library, storage
from app.main import app
from app.models import LibraryAsset, Project
from tests.library_samples import samples  # noqa: F401 - fixture


@pytest.fixture(autouse=True)
def _drop_folder_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv(dropfolder.ENV_FOLDER, str(tmp_path / "memes"))
    monkeypatch.setattr(dropfolder, "_last_auto", {})


@pytest.fixture
def client():
    return TestClient(app)


def upload(client, path, name=None):
    r = client.post("/api/library", files=[("files", (name or path.name, path.read_bytes(), "application/octet-stream"))])
    assert r.status_code == 200, r.text
    return r.json()[0]


def make_asset(name, *, tags=(), kind="video", created=0.0, **extra) -> LibraryAsset:
    a = LibraryAsset(
        id=library.new_asset_id(), name=name, kind=kind, duration=extra.pop("duration", 4.0),
        source_filename="source.mp4", created_at=created, tags=list(tags), **extra,
    )
    storage.save_asset(a)
    return a


class TestKinds:
    def test_each_kind_from_the_content(self, client, samples):
        got = {name: upload(client, samples[name]) for name in samples}
        expect = {
            "clip.mp4": ("video", True), "long.mp4": ("video", True), "silent.mp4": ("video", False),
            "anim.gif": ("gif", False), "anim.png": ("gif", False), "still.gif": ("image", False),
            "pic.png": ("image", False), "pic.jpg": ("image", False), "tone.mp3": ("audio", True),
            "tone.wav": ("audio", True), "cover.mp3": ("audio", True),
        }
        for name, (kind, sound) in expect.items():
            a = got[name]
            assert (a["kind"], a["has_audio"]) == (kind, sound), name
            assert a["origin"] == {"type": "upload", "path": None, "url": None, "title": None}
            assert a["fingerprint"].startswith("v1:")
        # a GIF knows how long one pass takes; still images have no length
        assert got["anim.gif"]["duration"] == pytest.approx(1.5, abs=0.05)
        assert got["anim.png"]["duration"] == pytest.approx(1.0, abs=0.05)
        assert got["pic.png"]["duration"] is None and got["still.gif"]["duration"] is None
        assert got["cover.mp3"]["width"] is None  # the cover art is not a video
        # a thumbnail for every kind with a picture (the audio cover included)
        for name in ("clip.mp4", "silent.mp4", "anim.gif", "pic.png", "pic.jpg", "still.gif", "cover.mp3"):
            assert client.get(f"/api/library/{got[name]['id']}/thumb").status_code == 200, name
        assert client.get(f"/api/library/{got['tone.mp3']['id']}/thumb").status_code == 404

    def test_the_name_does_not_decide(self, client, samples):
        a = upload(client, samples["anim.gif"], name="reaction.mp4")
        assert a["kind"] == "gif"

    def test_not_media_is_refused_and_leaves_nothing(self, client, tmp_path):
        bad = tmp_path / "notes.mp4"
        bad.write_text("just text")
        r = client.post("/api/library", files=[("files", ("notes.mp4", bad.read_bytes(), "video/mp4"))])
        assert r.status_code == 400 and "could not read media" in r.json()["detail"]
        assert storage.list_library() == []

    def test_animated_webp_is_read_from_its_chunks(self, tmp_path):
        def chunk(tag, body):
            return tag + len(body).to_bytes(4, "little") + body + (b"\0" if len(body) % 2 else b"")

        vp8x = bytes([0x02, 0, 0, 0]) + (159).to_bytes(3, "little") + (89).to_bytes(3, "little")
        frame = bytes(12) + (400).to_bytes(3, "little") + b"\0"
        body = b"WEBP" + chunk(b"VP8X", vp8x) + chunk(b"ANIM", bytes(6)) + chunk(b"ANMF", frame) * 3
        path = tmp_path / "x.webp"
        path.write_bytes(b"RIFF" + len(body).to_bytes(4, "little") + body)
        info = library.describe(path)
        assert info["kind"] == "gif" and info["duration"] == pytest.approx(1.2)
        assert (info["width"], info["height"], info["has_audio"]) == (160, 90, False)


class TestStoredFields:
    def test_old_asset_files_still_load(self, client):
        d = storage.ensure_asset_dir("asset_old1")
        (d / "asset.json").write_text(json.dumps({
            "id": "asset_old1", "name": "old gag", "kind": "video", "duration": 3.0, "width": 640,
            "height": 360, "fps": 25.0, "audio_rate": 48000, "source_filename": "source.mp4", "created_at": 5.0,
        }))
        storage.ensure_asset_dir("asset_old2")
        (storage.asset_dir("asset_old2") / "asset.json").write_text(json.dumps({
            "id": "asset_old2", "name": "silent", "kind": "video", "duration": 1.0, "width": 640,
            "height": 360, "fps": 25.0, "audio_rate": None, "source_filename": "source.mp4", "created_at": 6.0,
        }))
        listed = client.get("/api/library").json()
        assert [a["id"] for a in listed] == ["asset_old1", "asset_old2"]
        old = listed[0]
        assert old["has_audio"] is True and listed[1]["has_audio"] is False
        assert (old["tags"], old["favorite"], old["use_count"], old["last_used"]) == ([], False, 0, None)
        assert (old["trim_in"], old["trim_out"], old["fingerprint"]) == (0.0, None, None)
        assert old["origin"]["type"] == "upload"

    def test_old_reel_files_load_without_overlays(self, client):
        storage.REELS_DIR.mkdir(parents=True, exist_ok=True)
        storage.reel_json_path("reel_old").write_text(json.dumps({"id": "reel_old", "name": "Old", "clip_ids": []}))
        assert client.get("/api/reels/reel_old").json()["reel"]["overlays"] == []

    def test_list_without_parameters_is_oldest_first(self, client):
        ids = [make_asset(n, created=c).id for n, c in (("b", 2.0), ("a", 1.0), ("c", 3.0))]
        assert [a["id"] for a in client.get("/api/library").json()] == [ids[1], ids[0], ids[2]]


class TestSearch:
    def test_turkish_letters(self, client):
        isik = make_asset("ışık geldi").id
        iyi = make_asset("iyi misin").id
        guzel = make_asset("Çok Güzel Hareketler", tags=["Şaka"]).id
        istanbul = make_asset("İSTANBUL", tags=["şehir"]).id

        def find(q):
            return [a["id"] for a in client.get("/api/library", params={"q": q}).json()]

        assert find("ISIK") == [isik]
        assert find("ışık") == [isik]
        assert find("İYİ") == [iyi]
        assert find("iyi") == [iyi]
        assert find("guzel") == [guzel]
        assert find("ÇOK hareket") == [guzel]
        assert find("saka") == [guzel]  # tags count too
        assert find("istanbul") == [istanbul]
        assert find("Sehir") == [istanbul]
        assert find("nothing like it") == []

    def test_best_matches_first_without_a_sort(self, client):
        inside = make_asset("bigprize day", created=1.0).id
        word = make_asset("the prize", created=2.0).id
        start = make_asset("prize fight", created=3.0).id
        got = [a["id"] for a in client.get("/api/library", params={"q": "prize"}).json()]
        assert got == [start, word, inside]

    def test_filters(self, client):
        v = make_asset("v", tags=["Reaction", "tr"], favorite=True).id
        g = make_asset("g", kind="gif", tags=["reaction"]).id
        make_asset("i", kind="image", duration=None, tags=["tr"])

        def ids(**params):
            return {a["id"] for a in client.get("/api/library", params=params).json()}

        assert ids(kind="gif") == {g}
        assert ids(favorite="true") == {v}
        assert len(ids(favorite="false")) == 2
        assert ids(tag="REACTION") == {v, g}
        assert ids(tag="reaction,tr") == {v}
        assert ids(tag="reaction", kind="video") == {v}
        assert client.get("/api/library", params={"kind": "nope"}).status_code == 422
        assert client.get("/api/library", params={"sort": "nope"}).status_code == 422

    def test_sorts(self, client):
        now = time.time()
        old_used = make_asset("Beta", created=1.0, use_count=5, last_used=now - 100).id
        recent = make_asset("alpha 10", created=2.0, use_count=1, last_used=now - 10).id
        never_new = make_asset("alpha 9", created=4.0).id
        never_old = make_asset("Gamma", created=3.0).id

        def order(sort):
            return [a["id"] for a in client.get("/api/library", params={"sort": sort}).json()]

        assert order("recent") == [recent, old_used, never_new, never_old]
        assert order("used") == [old_used, recent, never_new, never_old]
        assert order("name") == [never_new, recent, old_used, never_old]  # 9 before 10
        assert order("added") == [never_new, never_old, recent, old_used]


class TestEdits:
    def test_put_changes_name_tags_favourite(self, client):
        a = make_asset("gag")
        r = client.put(f"/api/library/{a.id}", json={
            "name": "  big   gag ", "tags": ["#Reaction", "reaction", "tr, şaka", " "], "favorite": True,
        })
        assert r.status_code == 200
        got = r.json()
        assert got["name"] == "big gag"
        assert got["tags"] == ["Reaction", "tr", "şaka"]
        assert got["favorite"] is True
        # only what is sent changes
        got = client.put(f"/api/library/{a.id}", json={"favorite": False}).json()
        assert (got["name"], got["tags"], got["favorite"]) == ("big gag", ["Reaction", "tr", "şaka"], False)
        assert client.get(f"/api/library/{a.id}").json()["favorite"] is False
        assert client.put("/api/library/asset_nope", json={"name": "x"}).status_code == 404

    def test_the_old_rename_endpoint_still_works(self, client):
        a = make_asset("gag")
        assert client.put(f"/api/library/{a.id}/name", json={"name": "later"}).json()["name"] == "later"
        assert client.put(f"/api/library/{a.id}/name", json={"name": "  "}).json()["name"] == "later"

    def test_trim(self, client):
        a = make_asset("gag", duration=10.0)
        put = lambda body: client.put(f"/api/library/{a.id}", json=body)  # noqa: E731
        got = put({"trim_in": 2.5, "trim_out": 4.0}).json()
        assert (got["trim_in"], got["trim_out"]) == (2.5, 4.0)
        assert put({"trim_out": 10.0}).json()["trim_out"] is None  # the end of the file
        assert put({"trim_in": None}).json()["trim_in"] == 0.0
        for bad in ({"trim_in": -1}, {"trim_out": 11}, {"trim_in": 3, "trim_out": 3.05}, {"trim_in": 10}):
            r = put(bad)
            assert r.status_code == 400, bad
        img = make_asset("pic", kind="image", duration=None)
        r = client.put(f"/api/library/{img.id}", json={"trim_in": 1})
        assert r.status_code == 400 and "still image" in r.json()["detail"]

    def test_tag_counts(self, client):
        # spellings that differ in case or accents count as one tag, shown in
        # the most common spelling (on a tie: the one added first)
        make_asset("a", tags=["Reaction", "tr"], created=1.0)
        make_asset("b", tags=["reaction"], created=2.0)
        make_asset("c", tags=["ŞAKA"], created=3.0)
        make_asset("d", tags=["şaka", "tr", "reaction"], created=4.0)
        assert client.get("/api/library/tags").json() == [
            {"tag": "reaction", "count": 3}, {"tag": "ŞAKA", "count": 2}, {"tag": "tr", "count": 2},
        ]


class TestUse:
    def test_inserting_counts_a_use_and_starts_at_the_trim(self, client, samples):
        asset = upload(client, samples["long.mp4"])
        client.put(f"/api/library/{asset['id']}", json={"trim_in": 1.5, "trim_out": 4.0})
        rid = client.post("/api/reels", json={"name": "r"}).json()["reel"]["id"]
        before = time.time()
        r = client.post(f"/api/reels/{rid}/assets", json={"asset_id": asset["id"]})
        assert r.status_code == 200
        clip = storage.load_project(r.json()["clips"][0]["id"])
        assert (clip.src_in, clip.src_out) == (1.5, 4.0)
        tl = client.get(f"/api/reels/{rid}/timeline").json()
        assert tl["clips"][0]["duration"] == pytest.approx(2.5)
        got = client.get(f"/api/library/{asset['id']}").json()
        assert got["use_count"] == 1 and got["last_used"] >= before
        client.post(f"/api/reels/{rid}/assets", json={"asset_id": asset["id"]})
        assert client.get(f"/api/library/{asset['id']}").json()["use_count"] == 2
        # the most recently used comes first
        other = upload(client, samples["clip.mp4"])
        assert [a["id"] for a in client.get("/api/library", params={"sort": "recent"}).json()] == [
            asset["id"], other["id"]]

    def test_untrimmed_insert_is_as_before(self, client, samples):
        asset = upload(client, samples["clip.mp4"])
        rid = client.post("/api/reels", json={"name": "r"}).json()["reel"]["id"]
        cid = client.post(f"/api/reels/{rid}/assets", json={"asset_id": asset["id"]}).json()["clips"][0]["id"]
        clip = storage.load_project(cid)
        assert (clip.src_in, clip.src_out) == (0.0, None)


class TestFingerprint:
    def test_same_bytes_same_print(self, tmp_path, samples):
        a = tmp_path / "a.gif"
        a.write_bytes(samples["anim.gif"].read_bytes())
        assert library.fingerprint(a) == library.fingerprint(samples["anim.gif"])
        assert library.fingerprint(a) != library.fingerprint(samples["still.gif"])

    def test_big_files_are_sampled(self, tmp_path):
        size = 8 * 1024 * 1024
        data = bytearray(b"\1" * size)
        p = tmp_path / "big.mp4"
        p.write_bytes(bytes(data))
        base = library.fingerprint(p)
        for at in (0, size // 2, size - 1):  # inside the three samples
            changed = bytearray(data)
            changed[at] = 2
            p.write_bytes(bytes(changed))
            assert library.fingerprint(p) != base, at
        p.write_bytes(bytes(data) + b"\1")  # another size
        assert library.fingerprint(p) != base

    def test_old_assets_get_one_when_needed(self, client, samples):
        a = upload(client, samples["pic.png"])
        stored = storage.load_asset(a["id"])
        stored.fingerprint = None
        storage.save_asset(stored)
        index = library.fingerprint_index()
        assert index == {library.fingerprint(samples["pic.png"]): a["id"]}
        assert storage.load_asset(a["id"]).fingerprint is not None


def test_deleting_is_refused_while_a_clip_or_overlay_uses_it(client, samples):
    asset = upload(client, samples["clip.mp4"])
    rid = client.post("/api/reels", json={"name": "Funny"}).json()["reel"]["id"]
    talk = Project(id="talk1", name="talk", source_filename="source.mp4", reel_id=rid, duration=30.0)
    storage.save_project(talk)
    reel = storage.load_reel(rid)
    reel.clip_ids = ["talk1"]
    storage.save_reel(reel)
    r = client.post(f"/api/reels/{rid}/overlays", json={"asset_id": asset["id"], "clip_id": "talk1", "at": 3.0})
    assert r.status_code == 200
    r = client.delete(f"/api/library/{asset['id']}")
    assert r.status_code == 409 and r.json()["detail"] == "asset is in use by: Funny (over the video)"
    cid = client.post(f"/api/reels/{rid}/assets", json={"asset_id": asset["id"]}).json()["clips"][1]["id"]
    r = client.delete(f"/api/library/{asset['id']}")
    assert r.json()["detail"] == "asset is in use by: Funny (as a clip and over the video)"
    client.delete(f"/api/reels/{rid}/videos/{cid}?delete_media=true")
    client.delete(f"/api/reels/{rid}/videos/talk1")  # its overlay goes with it
    assert client.delete(f"/api/library/{asset['id']}").status_code == 200


class TestNumbers:
    @pytest.mark.parametrize("field", ["trim_in", "trim_out"])
    @pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
    def test_a_trim_that_is_not_a_number_is_refused_and_harms_nothing(self, client, field, bad):
        a = make_asset("gag", duration=10.0, trim_in=1.0, trim_out=5.0)
        r = client.put(f"/api/library/{a.id}", content='{"%s": %s}' % (field, bad),
                       headers={"Content-Type": "application/json"})
        assert r.status_code == 400, r.text
        with pytest.raises(library.UpdateError):
            library.update(a.id, {field: float(bad.replace("Infinity", "inf"))})
        got = client.get(f"/api/library/{a.id}").json()
        assert (got["trim_in"], got["trim_out"]) == (1.0, 5.0)
        assert [x["id"] for x in client.get("/api/library").json()] == [a.id]
