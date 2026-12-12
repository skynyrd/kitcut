"""One-server mode (app/webui.py): the built frontend is served by the API
server, with long caching for hashed bundles, no-cache for index.html, an
SPA fallback for other paths, /api and /ws untouched, and a plain hint when
the UI has not been built."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import main as main_mod
from app import webui


@pytest.fixture
def dist(tmp_path, monkeypatch):
    d = tmp_path / "dist"
    (d / "assets").mkdir(parents=True)
    (d / "index.html").write_text("<!doctype html><div id=root></div>")
    (d / "assets" / "index-3f2a1b.js").write_text("console.log('app')")
    (d / "favicon.svg").write_text("<svg/>")
    (tmp_path / "secret.txt").write_text("not for the browser")
    monkeypatch.setattr(webui, "DIST_DIR", d)
    return d


@pytest.fixture
def client():
    return TestClient(main_mod.app)


def test_index_and_assets_with_cache_headers(dist, client):
    r = client.get("/")
    assert r.status_code == 200 and "id=root" in r.text
    assert r.headers["cache-control"] == "no-cache"
    r = client.get("/assets/index-3f2a1b.js")
    assert r.status_code == 200 and "console.log" in r.text
    assert r.headers["cache-control"] == "public, max-age=31536000, immutable"
    assert "javascript" in r.headers["content-type"]
    r = client.get("/favicon.svg")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    assert client.head("/").status_code == 200


def test_unknown_paths_fall_back_to_the_app(dist, client):
    for path in ("/reel/abc", "/settings/", "/deep/link/x"):
        r = client.get(path)
        assert r.status_code == 200 and "id=root" in r.text, path
        assert r.headers["cache-control"] == "no-cache"
    # a missing bundle is a 404, not HTML the browser would try to run
    assert client.get("/assets/index-old.js").status_code == 404
    # nothing outside dist is reachable
    r = client.get("/../secret.txt")
    assert "not for the browser" not in r.text
    r = client.get("/%2e%2e/secret.txt")
    assert "not for the browser" not in r.text
    # a path no file system accepts is a miss like any other, not a server error
    assert client.get("/assets/%00.js").status_code == 404
    r = client.get("/%00")
    assert r.status_code == 200 and "id=root" in r.text


def test_api_and_ws_are_untouched(dist, client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    r = client.get("/api/no-such-endpoint")
    assert r.status_code == 404 and r.json() == {"detail": "Not Found"}
    r = client.get("/api")
    assert r.status_code == 404 and "id=root" not in r.text
    # other methods never get the page
    r = client.post("/some/page")
    assert r.status_code in (404, 405) and "id=root" not in r.text
    # the job WebSocket still answers
    with client.websocket_connect("/ws/jobs/unknown") as ws:
        assert ws.receive_json() == {"error": "job not found"}


def test_not_built_gives_a_hint_instead_of_an_error(tmp_path, monkeypatch, client):
    monkeypatch.setattr(webui, "DIST_DIR", tmp_path / "nothing-here")
    r = client.get("/")
    assert r.status_code == 503
    assert r.headers["content-type"].startswith("text/plain")
    assert "make run" in r.text and "npm run build" in r.text
    assert client.get("/api/health").status_code == 200


def test_routes_added_after_install_still_win(dist):
    app = FastAPI()
    webui.install(app, dist=dist)

    @app.get("/late")
    def late() -> dict:
        return {"late": True}

    c = TestClient(app)
    assert c.get("/late").json() == {"late": True}
    assert "id=root" in c.get("/other").text
