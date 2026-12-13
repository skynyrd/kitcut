"""The drop folder: files dropped into it join the library by themselves,
as copies, once each, and the folder itself is never changed."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import dropfolder, library, storage
from app.main import app
from tests.library_samples import samples  # noqa: F401 - fixture

OLD = time.time() - 3600  # a file time well past the settling delay


@pytest.fixture
def memes(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "Movies" / "kitcut memes"
    monkeypatch.setenv(dropfolder.ENV_FOLDER, str(folder))
    monkeypatch.setattr(dropfolder, "_last_auto", {})
    return folder


@pytest.fixture
def client():
    return TestClient(app)


def drop(folder: Path, rel: str, src: Path, mtime: float | None = OLD) -> Path:
    path = folder / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, path)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def snapshot(folder: Path) -> dict:
    """Every entry under the folder with its size, time and content."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(folder):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            st = p.lstat()
            out[str(p.relative_to(folder))] = (
                st.st_size, st.st_mtime_ns, p.read_bytes() if p.is_file() and not p.is_symlink() else None)
    return out


def scan(client):
    r = client.post("/api/library/folder/scan")
    assert r.status_code == 200, r.text
    return r.json()


class TestFolder:
    def test_default_comes_from_the_environment_and_is_made_on_first_use(self, client, memes):
        assert not memes.exists()
        client.get("/api/library")  # listing never creates it
        assert not memes.exists()
        st = client.get("/api/library/folder").json()
        assert memes.is_dir()
        assert st["path"] == str(memes) and st["is_default"] is True and st["exists"] is True
        assert st["default_path"] == str(memes)

    def test_without_the_variable_it_is_in_movies(self, monkeypatch, tmp_path):
        monkeypatch.delenv(dropfolder.ENV_FOLDER, raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))
        assert dropfolder.default_folder() == tmp_path / "Movies" / "kitcut memes"

    def test_choosing_another_folder_is_stored_with_the_library(self, client, memes, tmp_path):
        other = tmp_path / "elsewhere"
        other.mkdir()
        st = client.put("/api/library/folder", json={"path": f"'{other}'"}).json()
        assert st["path"] == str(other) and st["is_default"] is False
        assert storage.library_settings_path().exists()
        assert client.get("/api/library/folder").json()["path"] == str(other)
        # a new folder inside an existing one is made
        new = tmp_path / "new memes"
        assert client.put("/api/library/folder", json={"path": str(new)}).json()["exists"] is True
        # back to the default
        st = client.put("/api/library/folder", json={"path": None}).json()
        assert st["path"] == str(memes) and st["is_default"] is True

    def test_unusable_folders_are_refused(self, client, memes, tmp_path, samples):
        storage.ensure_asset_dir("asset_x")
        for bad, why in (
            (str(storage.MEDIA_DIR), "kitcut's own data"),
            (str(storage.LIBRARY_DIR / "asset_x"), "kitcut's own data"),
            (str(samples["pic.png"]), "not a folder"),
            (str(tmp_path / "no" / "such" / "place"), "not found"),
            ("relative/path", "full path"),
            ("/", "whole disk"),
        ):
            r = client.put("/api/library/folder", json={"path": bad})
            assert r.status_code == 400 and why in r.json()["detail"], (bad, r.json())

    def test_a_missing_chosen_folder_is_reported_not_created(self, client, memes, tmp_path):
        gone = tmp_path / "drive" / "memes"
        gone.mkdir(parents=True)
        client.put("/api/library/folder", json={"path": str(gone)})
        shutil.rmtree(gone)
        res = scan(client)
        assert res["exists"] is False and "folder not found" in res["scan"]["error"]
        assert not gone.exists()


class TestScan:
    def test_new_files_are_copied_in_with_name_and_tags(self, client, memes, samples):
        drop(memes, "1 minute later.mp4", samples["clip.mp4"])
        drop(memes, "reactions/turkish/ışık.gif", samples["anim.gif"])
        drop(memes, "reactions/ok.png", samples["pic.png"])
        before = snapshot(memes)
        res = scan(client)
        assert sorted(i["path"] for i in res["scan"]["imported"]) == [
            "1 minute later.mp4", "reactions/ok.png", "reactions/turkish/ışık.gif"]
        assert res["scan"]["failed"] == [] and res["scan"]["more"] is False
        by_name = {a.name: a for a in storage.list_library()}
        assert set(by_name) == {"1 minute later", "ışık", "ok"}
        gif = by_name["ışık"]
        assert gif.kind == "gif" and gif.tags == ["reactions", "turkish"]
        assert gif.origin.type == "folder" and gif.origin.path == str(memes / "reactions/turkish/ışık.gif")
        assert by_name["ok"].tags == ["reactions"] and by_name["1 minute later"].tags == []
        # copies: the library keeps them when the originals go
        assert snapshot(memes) == before  # the folder is untouched
        shutil.rmtree(memes / "reactions")
        assert client.get(f"/api/library/{gif.id}/media").status_code == 200
        assert client.get(f"/api/library/{gif.id}/media").content == samples["anim.gif"].read_bytes()
        assert res["revision"] == 3

    def test_same_content_is_imported_once(self, client, memes, samples):
        r = client.post("/api/library", files=[("files", ("up.png", samples["pic.png"].read_bytes(), "image/png"))])
        uploaded = r.json()[0]["id"]
        drop(memes, "a/pic.png", samples["pic.png"])
        drop(memes, "b/same gif.gif", samples["anim.gif"])
        drop(memes, "c/same gif again.gif", samples["anim.gif"])
        res = scan(client)["scan"]
        assert [i["path"] for i in res["imported"]] == ["b/same gif.gif"]
        dups = {d["path"]: d["id"] for d in res["duplicates"]}
        assert dups["a/pic.png"] == uploaded and "c/same gif again.gif" in dups
        assert len(storage.list_library()) == 2
        # moving a known file around does not bring it in again
        (memes / "b/same gif.gif").rename(memes / "moved.gif")
        res = scan(client)["scan"]
        assert res["imported"] == [] and [d["path"] for d in res["duplicates"]] == ["moved.gif"]
        assert len(storage.list_library()) == 2

    def test_files_still_being_written_wait(self, client, memes, samples, monkeypatch):
        monkeypatch.setattr(dropfolder, "SETTLE_SECONDS", 0.3)
        path = drop(memes, "fresh.mp4", samples["clip.mp4"], mtime=None)  # just written
        res = scan(client)
        assert res["scan"]["pending"] == ["fresh.mp4"] and res["scan"]["imported"] == []
        assert res["pending"] == ["fresh.mp4"]
        # it grows: still waiting
        with path.open("ab") as f:
            f.write(b"\0" * 10)
        assert scan(client)["scan"]["pending"] == ["fresh.mp4"]
        shutil.copyfile(samples["clip.mp4"], path)
        time.sleep(0.4)
        res = scan(client)
        assert [i["path"] for i in res["scan"]["imported"]] == ["fresh.mp4"] and res["pending"] == []

    def test_a_file_whose_time_is_off_is_taken_once_it_stays_put(self, client, memes, samples, monkeypatch):
        monkeypatch.setattr(dropfolder, "SETTLE_SECONDS", 0.3)
        future = time.time() + 3600
        drop(memes, "future.png", samples["pic.png"], mtime=future)
        assert scan(client)["scan"]["pending"] == ["future.png"]
        time.sleep(0.4)
        assert [i["path"] for i in scan(client)["scan"]["imported"]] == ["future.png"]

    def test_unreadable_files_are_reported_once(self, client, memes, samples):
        bad = drop(memes, "broken.mp4", samples["clip.mp4"])
        bad.write_bytes(b"this is not a video")
        os.utime(bad, (OLD, OLD))
        drop(memes, "empty.gif", samples["anim.gif"]).write_bytes(b"")
        os.utime(memes / "empty.gif", (OLD, OLD))
        res = scan(client)
        failed = {f["path"]: f["reason"] for f in res["scan"]["failed"]}
        assert set(failed) == {"broken.mp4", "empty.gif"} and failed["empty.gif"] == "empty file"
        assert failed["broken.mp4"].startswith("not a picture, video or sound file kitcut can read (")
        assert {u["path"] for u in res["unreadable"]} == {"broken.mp4", "empty.gif"}
        # not tried (or reported) again while unchanged
        calls = []
        real = library.fingerprint
        library_fp = lambda p: calls.append(p) or real(p)  # noqa: E731
        try:
            library.fingerprint = library_fp
            again = scan(client)
        finally:
            library.fingerprint = real
        assert again["scan"]["failed"] == [] and calls == []
        assert again["last_change"]["failed"]  # the UI still has the last report
        # fixed: imported on the next scan
        shutil.copyfile(samples["clip.mp4"], bad)
        os.utime(bad, (OLD + 10, OLD + 10))
        res = scan(client)
        assert [i["path"] for i in res["scan"]["imported"]] == ["broken.mp4"]
        assert [u["path"] for u in res["unreadable"]] == ["empty.gif"]

    def test_hidden_and_other_files_and_link_loops_are_skipped(self, client, memes, samples):
        drop(memes, ".hidden.mp4", samples["clip.mp4"])
        drop(memes, "._resource.png", samples["pic.png"])
        drop(memes, ".secret/x.gif", samples["anim.gif"])
        drop(memes, "notes.txt", samples["pic.png"])
        drop(memes, "clip.mp4.part", samples["clip.mp4"])
        drop(memes, "sub/real.png", samples["pic.png"])
        os.symlink(memes, memes / "sub" / "loop")  # points back up
        os.symlink(memes / "sub", memes / "again")  # a second way to the same folder
        os.symlink(memes / "nowhere.mp4", memes / "broken.mp4")
        res = scan(client)["scan"]
        assert [i["path"] for i in res["imported"]] in (["sub/real.png"], ["again/real.png"])
        assert res["failed"] == [] and len(storage.list_library()) == 1

    def test_kitcut_data_inside_the_folder_is_skipped(self, client, memes, samples, monkeypatch):
        media = memes / "kitcut-data" / "media"
        monkeypatch.setattr(storage, "MEDIA_DIR", media)
        monkeypatch.setattr(storage, "LIBRARY_DIR", media / "library")
        drop(memes, "one.png", samples["pic.png"])
        assert len(scan(client)["scan"]["imported"]) == 1
        # its own copy now sits under the folder; the next scan leaves it alone
        assert scan(client)["scan"]["imported"] == [] and len(storage.list_library()) == 1

    def test_nothing_new_costs_no_reading(self, client, memes, samples, monkeypatch):
        drop(memes, "a.png", samples["pic.png"])
        scan(client)
        monkeypatch.setattr(library, "fingerprint", lambda p: pytest.fail("read a file"))
        monkeypatch.setattr(library, "add_file", lambda *a, **k: pytest.fail("imported a file"))
        res = scan(client)
        assert res["scan"]["imported"] == [] and res["files"] == 1

    def test_a_scan_with_little_time_leaves_the_rest_for_the_next(self, client, memes, samples, monkeypatch):
        for i in range(3):
            drop(memes, f"{i}.png", samples["pic.png"])
            with (memes / f"{i}.png").open("ab") as f:
                f.write(bytes([i]))  # three different files
            os.utime(memes / f"{i}.png", (OLD, OLD))
        monkeypatch.setattr(dropfolder, "SCAN_BUDGET", 0.0)
        first = dropfolder.scan(budget=0.0)
        assert len(first["imported"]) == 1 and first["more"] is True
        dropfolder.scan(budget=0.0)
        third = dropfolder.scan(budget=0.0)
        assert len(third["imported"]) == 1 and third["more"] is False
        assert len(storage.list_library()) == 3


class TestAutomaticScan:
    def test_listing_the_library_picks_up_new_files(self, client, memes, samples, monkeypatch):
        client.get("/api/library/folder")  # creates the folder
        monkeypatch.setattr(dropfolder, "_last_auto", {})
        drop(memes, "new.gif", samples["anim.gif"])
        assert [a["name"] for a in client.get("/api/library").json()] == ["new"]
        # not again within the interval
        drop(memes, "newer.png", samples["pic.png"])
        assert [a["name"] for a in client.get("/api/library").json()] == ["new"]
        monkeypatch.setattr(dropfolder, "AUTO_SCAN_INTERVAL", 0.0)
        assert [a["name"] for a in client.get("/api/library").json()] == ["new", "newer"]
        st = client.get("/api/library/folder").json()
        assert st["revision"] == 2 and st["last_change"]["imported"][0]["name"] == "newer"

    def test_a_running_scan_is_not_waited_for_by_a_listing(self, client, memes, samples):
        memes.mkdir(parents=True)
        drop(memes, "new.gif", samples["anim.gif"])
        with dropfolder._scan_lock:
            assert client.get("/api/library").json() == []
        assert client.post("/api/library/folder/scan").status_code == 200


class TestExports:
    """Finished videos and soundtracks are media files too: what kitcut
    exports must never come back in as memes."""

    def test_the_export_folder_cannot_be_the_drop_folder(self, client, memes, tmp_path, monkeypatch):
        exports = tmp_path / "Movies" / "kitcut"
        (exports / "My video").mkdir(parents=True)
        monkeypatch.setenv("KITCUT_EXPORT_DIR", str(exports))
        for bad in (exports, exports / "My video"):
            r = client.put("/api/library/folder", json={"path": str(bad)})
            assert r.status_code == 400 and "exports" in r.json()["detail"], r.text
        assert client.get("/api/library/folder").json()["path"] == str(memes)

    def test_a_drop_folder_above_the_exports_skips_them(self, client, memes, tmp_path, monkeypatch, samples):
        movies = tmp_path / "Movies"
        exports = movies / "kitcut"
        monkeypatch.setenv("KITCUT_EXPORT_DIR", str(exports))
        drop(movies, "kitcut/My video/My video sound 1a2b3c4d.wav", samples["tone.wav"])
        drop(movies, "kitcut/My video/My video.mp4", samples["clip.mp4"])
        drop(movies, "memes/ok.png", samples["pic.png"])
        assert client.put("/api/library/folder", json={"path": str(movies)}).status_code == 200
        res = scan(client)
        assert [i["path"] for i in res["scan"]["imported"]] == ["memes/ok.png"]
        assert res["scan"]["failed"] == [] and res["scan"]["duplicates"] == []
        assert [a.name for a in storage.list_library()] == ["ok"]


def test_tests_never_reach_the_real_folders(tmp_path):
    """The shared setup points the default drop folder and the export folder
    into the test's own data, not into ~/Movies."""
    from app import planning

    home = Path.home()
    assert home not in dropfolder.default_folder().parents
    assert home not in planning.export_root().parents
