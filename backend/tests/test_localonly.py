"""Requests from other sites' pages are refused (app/localonly.py)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import main as main_mod
from app.localonly import hostname


@pytest.fixture
def client():
    return TestClient(main_mod.app)


def test_host_names_are_read_without_port_scheme_or_path():
    assert hostname("127.0.0.1:8000") == "127.0.0.1"
    assert hostname("LocalHost") == "localhost"
    assert hostname("[::1]:8000") == "::1"
    assert hostname("http://localhost:5173") == "localhost"
    assert hostname("https://evil.example/path") == "evil.example"
    assert hostname("") == ""
    assert hostname("null") == "null"


@pytest.mark.parametrize("host", ["127.0.0.1:8000", "localhost:5173", "[::1]:8000", "LOCALHOST"])
def test_this_machines_own_names_are_served(client, host):
    assert client.get("/api/health", headers={"host": host}).status_code == 200


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8000", "127.0.0.1.evil.example", "192.168.1.20:8000", ""])
def test_any_other_host_name_is_refused(client, host):
    for path in ("/api/health", "/", "/api/reels"):
        r = client.get(path, headers={"host": host})
        assert r.status_code == 403 and "kitcut only answers" in r.text, (host, path)
    assert client.post("/api/pick-folder", headers={"host": host}).status_code == 403


def test_another_sites_page_cannot_change_anything(client):
    foreign = {"origin": "https://evil.example"}
    assert client.post("/api/pick-folder", headers=foreign).status_code == 403
    assert client.post("/api/reels", json={"name": "x"}, headers=foreign).status_code == 403
    assert client.delete("/api/reels/nope", headers=foreign).status_code == 403
    assert client.post("/api/pick-folder", headers={"origin": "null"}).status_code == 403
    # reading stays possible: the browser itself keeps the answer from the other site
    assert client.get("/api/health", headers=foreign).status_code == 200


@pytest.mark.parametrize("origin", ["http://127.0.0.1:8000", "http://localhost:5173", "http://testserver"])
def test_kitcuts_own_pages_can(client, origin):
    r = client.post("/api/pick-folder", headers={"origin": origin})
    assert r.status_code != 403


def test_sockets_follow_the_same_rule(client):
    with pytest.raises(WebSocketDisconnect) as refused:
        with client.websocket_connect("/ws/jobs/nope", headers={"origin": "https://evil.example"}):
            pass
    assert refused.value.code == 1008
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/jobs/nope", headers={"host": "evil.example"}):
            pass
    # the app's own page (and a client without an Origin) gets through to the handler
    for headers in ({"origin": "http://127.0.0.1:8000"}, {}):
        with client.websocket_connect("/ws/jobs/nope", headers=headers) as ws:
            assert ws.receive_json() == {"error": "job not found"}


def test_more_host_names_can_be_allowed(client, monkeypatch):
    monkeypatch.setenv("KITCUT_ALLOWED_HOSTS", "studio.local, 192.168.1.20")
    assert client.get("/api/health", headers={"host": "studio.local:8000"}).status_code == 200
    assert client.get("/api/health", headers={"host": "192.168.1.20:8000"}).status_code == 200
    assert client.post("/api/pick-folder", headers={"origin": "http://studio.local:8000"}).status_code != 403
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 403
    monkeypatch.setenv("KITCUT_ALLOWED_HOSTS", "*")
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 200
