"""Import from a link, against a small web server on 127.0.0.1: direct media
links, pages that go to yt-dlp (run for real on the local files), sizes,
slow servers, cancelling, and plain error messages."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import dropfolder, linkimport, storage
from app.main import app
from tests.library_samples import samples, site  # noqa: F401 - fixtures

YTDLP_PROGRAM = Path(sys.executable).with_name("yt-dlp")


@pytest.fixture(autouse=True)
def _drop_folder_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv(dropfolder.ENV_FOLDER, str(tmp_path / "memes"))


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def wait_job(client, job_id, timeout=60.0) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        snap = client.get(f"/api/jobs/{job_id}").json()
        if snap["state"] in ("done", "error"):
            return snap
        time.sleep(0.05)
    raise AssertionError("the import did not finish")


def run_import(client, **body) -> dict:
    r = client.post("/api/library/import-link", json=body)
    assert r.status_code == 200, r.text
    return wait_job(client, r.json()["job_id"])


def no_ytdlp(monkeypatch):
    def refuse():
        raise AssertionError("yt-dlp must not be used for a media file")
    monkeypatch.setattr(linkimport, "_tool", refuse)


def leftovers() -> list:
    d = storage.library_incoming_dir()
    return list(d.iterdir()) if d.exists() else []


PAGE = (b"<html><head><title>My funny page</title></head>"
        b"<body><video src=\"/media/clip.mp4\" controls></video></body></html>")


class TestDirectLinks:
    def test_media_files_by_what_the_server_says(self, client, site, samples, monkeypatch):
        no_ytdlp(monkeypatch)
        site.add("/media/clip.mp4", samples["clip.mp4"].read_bytes(), "video/mp4")
        site.add("/a/b/funny", samples["anim.gif"].read_bytes(), "image/gif")  # no ending at all
        site.add("/pic.html", samples["pic.png"].read_bytes(), "image/png")  # a misleading ending
        site.add("/dl", samples["tone.mp3"].read_bytes(), "application/octet-stream",
                 headers={"Content-Disposition": 'attachment; filename="air horn.mp3"'})
        got = {}
        for path in ("/media/clip.mp4", "/a/b/funny", "/pic.html", "/dl"):
            snap = run_import(client, url=site.base + path, tags=["web", "#Web", "tr"])
            assert snap["state"] == "done", snap
            got[path] = snap["detail"]["asset"]
        assert [got[p]["kind"] for p in got] == ["video", "gif", "image", "audio"]
        assert [got[p]["name"] for p in got] == ["clip", "funny", "pic", "air horn"]
        clip = got["/media/clip.mp4"]
        assert clip["origin"] == {"type": "link", "path": None, "url": site.base + "/media/clip.mp4", "title": None}
        assert clip["tags"] == ["web", "tr"]
        stored = storage.find_asset_source(clip["id"])
        assert stored.suffix == ".mp4" and stored.read_bytes() == samples["clip.mp4"].read_bytes()
        assert storage.find_asset_source(got["/pic.html"]["id"]).suffix == ".png"
        assert leftovers() == []

    def test_a_name_and_a_part_given(self, client, site, samples, monkeypatch):
        no_ytdlp(monkeypatch)
        site.add("/long.mp4", samples["long.mp4"].read_bytes(), "video/mp4")
        snap = run_import(client, url=site.base + "/long.mp4", name="the punchline", start=2, end=4.5)
        a = snap["detail"]["asset"]
        # a direct file is kept whole; the part becomes its default trim
        assert a["name"] == "the punchline" and (a["trim_in"], a["trim_out"]) == (2.0, 4.5)
        assert a["duration"] == pytest.approx(6.0, abs=0.1)

    def test_too_big(self, client, site, samples, monkeypatch):
        no_ytdlp(monkeypatch)
        monkeypatch.setattr(linkimport, "MAX_DIRECT_BYTES", 10_000)
        body = samples["long.mp4"].read_bytes()
        assert len(body) > 10_000
        site.add("/big.mp4", body, "video/mp4")
        site.add("/big-untold.mp4", body, "video/mp4", no_length=True)
        snap = run_import(client, url=site.base + "/big.mp4")
        assert snap["state"] == "error" and "files from a link may be at most" in snap["error"]
        snap = run_import(client, url=site.base + "/big-untold.mp4")
        assert snap["state"] == "error" and "bigger than" in snap["error"]
        assert storage.list_library() == [] and leftovers() == []

    def test_a_server_that_does_not_answer(self, client, site, samples, monkeypatch):
        monkeypatch.setattr(linkimport, "READ_TIMEOUT", 0.5)
        site.add("/slow.mp4", samples["clip.mp4"].read_bytes(), "video/mp4", delay=5)
        t0 = time.time()
        snap = run_import(client, url=site.base + "/slow.mp4")
        assert snap["state"] == "error" and "did not answer in time" in snap["error"]
        assert time.time() - t0 < 4

    def test_cancelling_a_slow_download(self, client, site, monkeypatch):
        no_ytdlp(monkeypatch)
        body = b"\0\0\0\x18ftypmp42" + b"\0" * (400 * 1024)
        site.add("/trickle.mp4", body, "video/mp4", trickle=0.05)
        job_id = client.post("/api/library/import-link", json={"url": site.base + "/trickle.mp4"}).json()["job_id"]
        end = time.time() + 10
        while "downloading" not in client.get(f"/api/jobs/{job_id}").json()["message"]:
            assert time.time() < end
            time.sleep(0.05)
        t0 = time.time()
        assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 200
        snap = wait_job(client, job_id, timeout=10)
        assert snap["state"] == "error" and snap["error"] == "import cancelled"
        assert time.time() - t0 < 3
        assert storage.list_library() == [] and leftovers() == []

    def test_cancelling_while_the_server_is_silent(self, client, site, monkeypatch):
        no_ytdlp(monkeypatch)
        # headers, a first piece, then nothing for a long time
        body = b"\0\0\0\x18ftypmp42" + b"\0" * 2048
        site.add("/stall.mp4", body, "video/mp4", trickle=30)
        job_id = client.post("/api/library/import-link", json={"url": site.base + "/stall.mp4"}).json()["job_id"]
        time.sleep(0.5)
        t0 = time.time()
        client.post(f"/api/jobs/{job_id}/cancel")
        snap = wait_job(client, job_id, timeout=10)
        assert snap["error"] == "import cancelled" and time.time() - t0 < 3

    def test_streaming_playlists_are_not_downloaded_directly(self):
        assert linkimport.media_ending("application/vnd.apple.mpegurl", b"#EXTM3U", "http://x/a.m3u8") is None
        assert linkimport.media_ending("audio/mpegurl", b"#EXTM3U", "http://x/a.m3u") is None
        assert linkimport.media_ending("text/html; charset=utf-8", b"<html>", "http://x/a.mp4") is None
        assert linkimport.media_ending("application/octet-stream", b"GIF89a....", "http://x/a") == ".gif"
        assert linkimport.media_ending("", b"<html>", "http://x/a.gif") is None


class TestPages:
    def test_a_page_with_a_video_goes_through_ytdlp(self, client, site, samples):
        site.add("/watch", PAGE, "text/html; charset=utf-8")
        site.add("/media/clip.mp4", samples["clip.mp4"].read_bytes(), "video/mp4")
        snap = run_import(client, url=site.base + "/watch", tags=["web"])
        assert snap["state"] == "done", snap
        a = snap["detail"]["asset"]
        assert a["kind"] == "video" and a["has_audio"] is True
        assert a["origin"]["url"] == site.base + "/watch"
        assert a["origin"]["title"].startswith("My funny page")
        assert a["name"] == a["origin"]["title"]
        assert storage.find_asset_source(a["id"]).suffix == ".mp4"
        assert leftovers() == []

    def test_ytdlp_on_a_direct_mp4_link_for_real(self, site, samples, tmp_path):
        site.add("/media/long.mp4", samples["long.mp4"].read_bytes(), "video/mp4")
        msgs = []
        path, title, window = linkimport._download_page(
            site.base + "/media/long.mp4", tmp_path, None, lambda p, m: msgs.append(m), lambda: False)
        assert path.suffix == ".mp4" and path.read_bytes() == samples["long.mp4"].read_bytes()
        assert title == "long" and window is None
        # only a part: just that part is downloaded
        part_dir = tmp_path / "part"
        part_dir.mkdir()
        path, _, window = linkimport._download_page(
            site.base + "/media/long.mp4", part_dir, (1.0, 3.0), lambda p, m: None, lambda: False)
        assert window == (1.0, 3.0)
        from app import ffmpeg_utils
        assert ffmpeg_utils.probe(path)["duration"] == pytest.approx(2.0, abs=0.3)

    @pytest.mark.skipif(not YTDLP_PROGRAM.exists(), reason="no yt-dlp program next to this Python")
    def test_the_ytdlp_program_when_the_module_is_missing(self, client, site, samples, monkeypatch):
        monkeypatch.setattr(linkimport, "_tool", lambda: ("program", str(YTDLP_PROGRAM)))
        site.add("/watch", PAGE, "text/html")
        site.add("/media/clip.mp4", samples["clip.mp4"].read_bytes(), "video/mp4")
        snap = run_import(client, url=site.base + "/watch", start=0.5, end=1.5)
        assert snap["state"] == "done", snap
        a = snap["detail"]["asset"]
        assert a["origin"]["title"].startswith("My funny page")
        assert a["duration"] == pytest.approx(1.0, abs=0.3)
        site.add("/plain", b"<html><body>hello</body></html>", "text/html")
        snap = run_import(client, url=site.base + "/plain")
        assert snap["error"].startswith("there is no video kitcut can download on this page")

    def test_a_page_without_media(self, client, site):
        site.add("/plain.mp4", b"<html><head><title>x</title></head><body>hello</body></html>", "text/html")
        snap = run_import(client, url=site.base + "/plain.mp4")
        assert snap["state"] == "error"
        assert snap["error"].startswith("there is no video kitcut can download on this page")

    def test_not_found(self, client, site, monkeypatch):
        snap = run_import(client, url=site.base + "/gone.mp4")
        assert snap["error"].startswith("the video was not found")

        def missing():
            raise linkimport.LinkError("not installed")
        monkeypatch.setattr(linkimport, "_tool", missing)
        snap = run_import(client, url=site.base + "/gone.mp4")
        assert snap["error"].startswith("not found (HTTP 404)")

    def test_without_ytdlp_the_message_says_how_to_install_it(self, client, site, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "yt_dlp":
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        monkeypatch.setattr(linkimport.shutil, "which", lambda name: None)
        site.add("/watch", PAGE, "text/html")
        snap = run_import(client, url=site.base + "/watch")
        assert "needs yt-dlp, which is not installed" in snap["error"]
        assert f'"{sys.executable}" -m pip install yt-dlp' in snap["error"]


class TestNetwork:
    def test_no_network(self, client):
        snap = run_import(client, url="http://kitcut-test.invalid/meme.gif")
        assert snap["error"] == "no network: could not find kitcut-test.invalid; check the internet connection and the link"

    def test_refused(self, client):
        import socket

        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        snap = run_import(client, url=f"http://127.0.0.1:{port}/x.mp4")
        assert snap["error"] == "could not connect to 127.0.0.1 (connection refused)"


class TestRequests:
    @pytest.mark.parametrize("url", ["ftp://example.com/a.mp4", "file:///etc/passwd", "javascript:alert(1)",
                                     "example.com/a.gif", "", "http://"])
    def test_only_web_links(self, client, url):
        r = client.post("/api/library/import-link", json={"url": url})
        assert r.status_code == 400 and "only http:// and https://" in r.json()["detail"]

    @pytest.mark.parametrize("start,end,why", [(-1, 2, "negative"), (5, 5, "after the start"),
                                               (0, 601, "longer than 10 min")])
    def test_bad_parts(self, client, start, end, why):
        r = client.post("/api/library/import-link", json={"url": "https://example.com/v", "start": start, "end": end})
        assert r.status_code == 400 and why in r.json()["detail"]


class TestLimitsAndMessages:
    def test_length_limit_and_parts(self):
        with pytest.raises(linkimport.LinkError, match="20 min long; a whole video may be at most 10 min"):
            linkimport._check_limits({"duration": 1200}, None)
        assert linkimport._check_limits({"duration": 1200}, (600.0, 630.0)) == (600.0, 630.0)
        assert linkimport._check_limits({"duration": 1200}, (1190.0, None)) == (1190.0, 1200)
        with pytest.raises(linkimport.LinkError, match="longer than 10 min"):
            linkimport._check_limits({"duration": 1200}, (0.0, None))
        with pytest.raises(linkimport.LinkError, match="after the end"):
            linkimport._check_limits({"duration": 60}, (61.0, 70.0))
        with pytest.raises(linkimport.LinkError, match="live streams"):
            linkimport._check_limits({"is_live": True}, None)
        with pytest.raises(linkimport.LinkError, match="at most 500 MB"):
            linkimport._check_limits({"duration": 60, "filesize": 900 * 1024 * 1024}, None)
        assert linkimport._check_limits({"duration": 60}, None) is None

    def test_one_item_of_a_playlist(self):
        info = {"_type": "playlist", "entries": [{"id": "a", "title": "first"}, {"id": "b"}]}
        assert linkimport._single(info)["id"] == "a"
        with pytest.raises(linkimport.LinkError, match="no videos"):
            linkimport._single({"_type": "playlist", "entries": []})

    @pytest.mark.parametrize("message,expected", [
        ("ERROR: [youtube] abc: Private video. Sign in if you've been granted access to this video",
         "this video is private"),
        ("ERROR: [youtube] abc: Sign in to confirm your age. This video may be inappropriate for some users.",
         "needs you to be signed in"),
        ("ERROR: [instagram] abc: Requested content is not available, rate-limit reached or login required. "
         "Use --cookies", "needs you to be signed in"),
        ("ERROR: [youtube] abc: Video unavailable. This video has been removed by the uploader",
         "the video was not found"),
        ("ERROR: [generic] Unable to download webpage: HTTP Error 404: Not Found", "the video was not found"),
        ("ERROR: [youtube] abc: The uploader has not made this video available in your country",
         "not available in your country"),
        ("ERROR: [generic] Unable to download webpage: <urlopen error [Errno -2] Name or service not known>",
         "no network"),
        ("ERROR: [youtube] abc: Unable to extract uploader id; please report this issue on "
         "https://github.com/yt-dlp/yt-dlp/issues ... Confirm you are on the latest version using yt-dlp -U",
         "out of date"),
        ("ERROR: [youtube] abc: Requested format is not available. Use --list-formats", "out of date"),
        ("ERROR: something odd happened", "the download failed: something odd happened"),
    ])
    def test_plain_messages(self, message, expected):
        tool = ("module", __import__("yt_dlp"))
        assert expected in linkimport.explain(message, "https://www.youtube.com/watch?v=abc", tool)

    def test_the_update_command_is_exact(self):
        tool = ("module", __import__("yt_dlp"))
        msg = linkimport.explain("ERROR: nsig extraction failed: you may experience throttling", "https://x", tool)
        assert f'update it with: "{sys.executable}" -m pip install -U yt-dlp' in msg
        assert linkimport.update_command(("program", "/opt/homebrew/bin/yt-dlp")) == "brew upgrade yt-dlp"
        assert linkimport.update_command(("program", "/home/me/bin/yt-dlp")) == '"/home/me/bin/yt-dlp" -U'


class TestRedirects:
    @pytest.mark.parametrize("target", ["ftp://127.0.0.1:9/x.mp4", "file:///etc/hostname"])
    def test_a_link_that_leads_off_the_web_is_not_followed(self, client, site, target):
        site.add("/go", b"", None, status=302, headers={"Location": target})
        snap = run_import(client, url=site.base + "/go")
        assert snap["state"] == "error" and "not a web address" in snap["error"], snap
        assert storage.list_library() == [] and leftovers() == []

    def test_a_link_that_leads_to_a_media_file_is_followed(self, client, site, samples, monkeypatch):
        no_ytdlp(monkeypatch)
        site.add("/media/clip.mp4", samples["clip.mp4"].read_bytes(), "video/mp4")
        site.add("/go", b"", None, status=302, headers={"Location": site.base + "/media/clip.mp4"})
        a = run_import(client, url=site.base + "/go")["detail"]["asset"]
        assert a["kind"] == "video" and a["name"] == "clip" and a["origin"]["url"] == site.base + "/go"


class TestAlreadyThere:
    def test_the_same_file_twice_is_added_once(self, client, site, samples, monkeypatch):
        no_ytdlp(monkeypatch)
        site.add("/a.gif", samples["anim.gif"].read_bytes(), "image/gif")
        site.add("/other/copy.gif", samples["anim.gif"].read_bytes(), "image/gif")
        first = run_import(client, url=site.base + "/a.gif", name="first", tags=["x"])
        assert first["state"] == "done" and first["detail"]["existing"] is False
        again = run_import(client, url=site.base + "/other/copy.gif", name="second")
        assert again["state"] == "done" and again["detail"]["existing"] is True
        assert again["message"] == "already in the library"
        # the asset that was there is handed back, unchanged
        assert again["detail"]["asset"]["id"] == first["detail"]["asset"]["id"]
        assert [(a.name, a.tags) for a in storage.list_library()] == [("first", ["x"])]
        assert leftovers() == []

    def test_a_file_the_drop_folder_brought_in_is_recognised(self, client, site, samples, monkeypatch):
        no_ytdlp(monkeypatch)
        from app import library
        from app.models import AssetOrigin

        have = library.add_file(samples["pic.png"], name="dropped", origin=AssetOrigin(type="folder"))
        site.add("/pic.png", samples["pic.png"].read_bytes(), "image/png")
        snap = run_import(client, url=site.base + "/pic.png")
        assert snap["detail"]["existing"] is True and snap["detail"]["asset"]["id"] == have.id
        assert len(storage.list_library()) == 1


class TestSizeNotTold:
    def test_a_page_video_of_unknown_size_stops_at_the_limit(self, client, site, samples, monkeypatch):
        body = samples["long.mp4"].read_bytes()
        monkeypatch.setattr(linkimport, "MAX_DOWNLOAD_BYTES", 10_000)
        assert len(body) > 10_000
        site.add("/watch", PAGE.replace(b"clip.mp4", b"long.mp4"), "text/html")
        site.add("/media/long.mp4", body, "video/mp4", no_length=True)
        snap = run_import(client, url=site.base + "/watch")
        assert snap["state"] == "error" and "bigger than" in snap["error"], snap
        assert storage.list_library() == [] and leftovers() == []


class TestLeftovers:
    def test_half_done_downloads_are_cleared_at_startup(self):
        d = storage.library_incoming_dir() / "abc123"
        d.mkdir(parents=True)
        (d / "download.mp4.part").write_bytes(b"half")
        storage.ensure_asset_dir("asset_keep")
        with TestClient(app):  # startup
            pass
        assert not storage.library_incoming_dir().exists()
        assert storage.asset_dir("asset_keep").is_dir()


class TestSmallThings:
    def test_sizes_in_words(self):
        assert linkimport._mb(300) == "0 kB" and linkimport._mb(340 * 1024) == "340 kB"
        assert linkimport._mb(4.7 * 1024 * 1024) == "4.7 MB" and linkimport._mb(48 * 1024 * 1024) == "48 MB"

    @pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
    def test_a_part_must_be_numbers(self, client, bad):
        r = client.post("/api/library/import-link", content='{"url": "https://example.com/v", "start": %s}' % bad,
                        headers={"Content-Type": "application/json"})
        assert r.status_code == 400 and "numbers of seconds" in r.json()["detail"]
        with pytest.raises(linkimport.LinkError, match="numbers of seconds"):
            linkimport.check_part(float(bad.replace("Infinity", "inf")), None)

    def test_a_plain_page_gives_its_own_title(self, client, site, samples):
        site.add("/watch", PAGE, "text/html; charset=utf-8")
        site.add("/media/clip.mp4", samples["clip.mp4"].read_bytes(), "video/mp4")
        a = run_import(client, url=site.base + "/watch")["detail"]["asset"]
        assert a["name"] == "My funny page" and a["origin"]["title"] == "My funny page"
        # only for videos found in plain pages: a site's own title is kept as it is
        assert linkimport._page_title({"title": "Top 10 (1)", "extractor_key": "Youtube"}) == "Top 10 (1)"
        assert linkimport._page_title({"title": "Clip", "extractor_key": "HTML5MediaEmbed"}) == "Clip"
        assert linkimport._page_title({"extractor_key": "HTML5MediaEmbed"}) is None

    @pytest.mark.skipif(not YTDLP_PROGRAM.exists(), reason="no yt-dlp program next to this Python")
    def test_the_program_does_not_read_the_users_own_settings(self, client, site, samples, monkeypatch, tmp_path):
        conf = tmp_path / "config" / "yt-dlp"
        conf.mkdir(parents=True)
        (conf / "config").write_text("--no-such-option-anywhere\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
        monkeypatch.setattr(linkimport, "_tool", lambda: ("program", str(YTDLP_PROGRAM)))
        site.add("/watch", PAGE, "text/html")
        site.add("/media/clip.mp4", samples["clip.mp4"].read_bytes(), "video/mp4")
        snap = run_import(client, url=site.base + "/watch")
        assert snap["state"] == "done", snap
