"""Tiny real media files for the library tests (made once per test run with
ffmpeg, each a few kilobytes), and a local web server that serves them."""

from __future__ import annotations

import http.server
import subprocess
import threading
import time
from pathlib import Path

import pytest

_PIC = ["-f", "lavfi", "-i", "testsrc=size=160x90:rate=10"]
_TONE = ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100"]

RECIPES: dict[str, list[str]] = {
    "clip.mp4": [*_PIC, *_TONE, "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                 "-shortest", "-movflags", "+faststart"],
    "long.mp4": [*_PIC, *_TONE, "-t", "6", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                 "-shortest", "-movflags", "+faststart"],
    "silent.mp4": [*_PIC, "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p"],
    "anim.gif": [*_PIC, "-t", "1.5"],
    "still.gif": [*_PIC, "-frames:v", "1"],
    "anim.png": [*_PIC, "-t", "1", "-plays", "0", "-f", "apng"],
    "pic.png": [*_PIC, "-frames:v", "1"],
    "pic.jpg": [*_PIC, "-frames:v", "1"],
    "tone.mp3": [*_TONE, "-t", "1"],
    "tone.wav": [*_TONE, "-t", "1"],
}


def _make(folder: Path) -> dict[str, Path]:
    out = {}
    for name, args in RECIPES.items():
        path = folder / name
        subprocess.run(["ffmpeg", "-v", "error", "-y", *args, str(path)], check=True)
        out[name] = path
    cover = folder / "cover.mp3"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(out["tone.mp3"]), "-i", str(out["pic.jpg"]),
         "-map", "0", "-map", "1", "-c", "copy", "-disposition:v", "attached_pic", str(cover)],
        check=True,
    )
    out["cover.mp3"] = cover
    return out


@pytest.fixture(scope="session")
def samples(tmp_path_factory) -> dict[str, Path]:
    return _make(tmp_path_factory.mktemp("library-samples"))


# ---- a local web server -------------------------------------------------------------------


class Site:
    """Routes: path -> (status, headers, body bytes, options). Options:
    `delay` (seconds before answering), `trickle` (seconds between 1 KiB
    pieces of the body), `length` (a Content-Length to claim), `no_length`
    (no Content-Length: the body ends when the connection closes)."""

    def __init__(self) -> None:
        self.routes: dict[str, tuple[int, dict, bytes, dict]] = {}
        self.hits: list[str] = []
        self.stop = threading.Event()

    def add(self, path: str, body: bytes, ctype: str | None, status: int = 200, **opts) -> None:
        headers = {"Content-Type": ctype} if ctype else {}
        headers.update(opts.pop("headers", {}))
        self.routes[path] = (status, headers, body, opts)


def _handler(site: Site):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # quiet
            pass

        def _answer(self, head_only: bool) -> None:
            path = self.path.split("?", 1)[0]
            site.hits.append(path)
            route = site.routes.get(path)
            if route is None:
                body = b"<html><body>not here</body></html>"
                self.send_response(404)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not head_only:
                    self.wfile.write(body)
                return
            status, headers, body, opts = route
            if opts.get("delay"):
                if site.stop.wait(opts["delay"]):
                    return
            rng = self.headers.get("Range")
            start, end = 0, len(body) - 1
            if rng and rng.startswith("bytes=") and status == 200 and not opts.get("trickle"):
                a, _, b = rng[6:].partition("-")
                start = int(a) if a else 0
                end = int(b) if b else len(body) - 1
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
            else:
                self.send_response(status)
            self.send_header("Accept-Ranges", "bytes")
            for k, v in headers.items():
                self.send_header(k, v)
            part = body[start:end + 1]
            if opts.get("no_length"):  # the size is not told: the body ends when the connection does
                self.send_header("Connection", "close")
                self.close_connection = True
            else:
                self.send_header("Content-Length", str(opts.get("length", len(part))))
            self.end_headers()
            if head_only:
                return
            try:
                if opts.get("trickle"):
                    for i in range(0, len(part), 1024):
                        if site.stop.is_set():
                            return
                        self.wfile.write(part[i:i + 1024])
                        self.wfile.flush()
                        time.sleep(opts["trickle"])
                else:
                    self.wfile.write(part)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            self._answer(False)

        def do_HEAD(self):
            self._answer(True)

    return Handler


@pytest.fixture
def site():
    s = Site()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler(s))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    s.base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield s
    finally:
        s.stop.set()
        server.shutdown()
        server.server_close()
