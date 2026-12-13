"""Importing a meme from a link.

A link straight to a media file (decided by what the server answers: its
Content-Type, or the first bytes when it only says "binary data") is
downloaded directly, up to MAX_DIRECT_BYTES. Anything else, a page on a
video site, goes to yt-dlp: its Python module when installed, else the
`yt-dlp` program on PATH.

yt-dlp is asked for one item only (never a whole playlist), in a single MP4
file of at most 1080p with sound (H.264 and AAC preferred, so the file also
plays in Final Cut). A whole video may be at most MAX_SECONDS long and
MAX_DOWNLOAD_BYTES big; with a `start`/`end` part only that part is
downloaded (and it may be up to MAX_SECONDS long, however long the video
is). When the tool hands back more than the part, it is cut afterwards.
For a direct link the part becomes the asset's default trim instead, and
the whole file is kept. A download whose content is already in the library
(see `library.fingerprint`) is not added again: the asset that is there is
handed back.

Errors are told in plain words: not found, private, needs signing in, too
long or too big, no network, and when the downloader is out of date, the
exact command that updates it.
"""

from __future__ import annotations

import http.client
import json
import math
import mimetypes
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from email.message import Message
from pathlib import Path
from queue import Empty, Queue
from typing import Callable
from urllib.parse import unquote, urljoin, urlparse

from . import ffmpeg_utils, library, storage
from .models import AssetOrigin

MAX_DIRECT_BYTES = 300 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 500 * 1024 * 1024
MAX_SECONDS = 10 * 60
READ_TIMEOUT = 20.0  # seconds a server may stay silent
CHUNK = 256 * 1024
PARALLEL = 2  # imports running at the same time; more wait their turn
USER_AGENT = "Mozilla/5.0 (compatible; kitcut)"

YTDLP_FORMAT = "bv*[height<=1080]+ba/b[height<=1080]/b/bv*"
YTDLP_SORT = ["res:1080", "vcodec:h264", "acodec:aac"]

_slots = threading.BoundedSemaphore(PARALLEL)

Progress = Callable[[float, str], None]
IsCancelled = Callable[[], bool]


class LinkError(Exception):
    """The import failed; the message is meant for the user."""


class Cancelled(LinkError):
    def __init__(self) -> None:
        super().__init__("import cancelled")


# ---- the request ---------------------------------------------------------------------------


def check_url(raw: str) -> str:
    url = (raw or "").strip()
    parts = urlparse(url)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise LinkError("only http:// and https:// links can be imported")
    return url


def check_part(start: float | None, end: float | None) -> tuple[float, float | None] | None:
    """The part of the video to take, or None for all of it."""
    if start is None and end is None:
        return None
    if any(v is not None and not math.isfinite(v) for v in (start, end)):
        raise LinkError("the start and the end must be numbers of seconds")
    lo = float(start or 0.0)
    if lo < 0:
        raise LinkError("the start cannot be negative")
    if end is not None:
        if end <= lo:
            raise LinkError("the end must come after the start")
        if end - lo > MAX_SECONDS:
            raise LinkError(f"the part is longer than {_minutes(MAX_SECONDS)}; take a shorter one")
    return lo, (None if end is None else float(end))


def _minutes(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f} s"
    m = seconds / 60
    return f"{m:.0f} min" if m >= 10 or m == int(m) else f"{m:.1f} min"


def _mb(n: float) -> str:
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} kB"
    return f"{n / (1024 * 1024):.0f} MB" if n >= 10 * 1024 * 1024 else f"{n / (1024 * 1024):.1f} MB"


def _host(url: str) -> str:
    return urlparse(url).hostname or url


# ---- direct links ---------------------------------------------------------------------------

_EXT_BY_TYPE = {
    "video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm",
    "video/x-matroska": ".mkv", "video/x-msvideo": ".avi", "video/mpeg": ".mpg",
    "video/3gpp": ".3gp", "video/ogg": ".ogv", "video/x-m4v": ".m4v",
    "audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/mp4": ".m4a", "audio/x-m4a": ".m4a",
    "audio/aac": ".aac", "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav",
    "audio/ogg": ".ogg", "audio/opus": ".opus", "audio/flac": ".flac", "audio/x-flac": ".flac",
    "audio/webm": ".webm", "audio/aiff": ".aiff", "audio/x-aiff": ".aiff",
    "image/gif": ".gif", "image/png": ".png", "image/apng": ".png", "image/jpeg": ".jpg",
    "image/webp": ".webp", "image/bmp": ".bmp", "image/tiff": ".tif",
}
# media types that are really lists of pieces (streaming playlists): yt-dlp's job
_PLAYLIST_TYPES = ("mpegurl", "dash+xml", "vnd.apple", "x-scpls")


def _sniff(head: bytes) -> str | None:
    """A file ending for media recognised by its first bytes."""
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if head[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if head[4:8] == b"ftyp":
        return ".mp4"
    if head[:4] == b"RIFF":
        return {b"WEBP": ".webp", b"WAVE": ".wav", b"AVI ": ".avi"}.get(head[8:12])
    if head[:4] == b"\x1aE\xdf\xa3":
        return ".mkv"
    if head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return ".mp3"
    if head[:4] == b"OggS":
        return ".ogg"
    if head[:4] == b"fLaC":
        return ".flac"
    return None


def media_ending(content_type: str | None, head: bytes, url: str) -> str | None:
    """The file ending to store a direct download under, or None when the
    answer is not a media file (a web page, a streaming playlist, …)."""
    ctype = (content_type or "").split(";")[0].strip().lower()
    if any(t in ctype for t in _PLAYLIST_TYPES) or ctype == "image/svg+xml":
        return None
    if ctype.startswith(("video/", "audio/", "image/")):
        if ctype in _EXT_BY_TYPE:
            return _EXT_BY_TYPE[ctype]
        suffix = Path(urlparse(url).path).suffix.lower()
        if suffix in library.MEDIA_EXTENSIONS:
            return suffix
        return _sniff(head) or mimetypes.guess_extension(ctype) or ".bin"
    if ctype in ("", "application/octet-stream", "binary/octet-stream", "application/binary",
                 "application/x-download", "application/force-download"):
        return _sniff(head)
    return None


def _file_name(resp, url: str) -> str | None:
    """The name the server or the link gives the file (without its ending)."""
    disposition = resp.headers.get("Content-Disposition")
    if disposition:
        msg = Message()
        msg["content-disposition"] = disposition
        name = msg.get_filename()
        if name:
            return Path(name).stem or None
    last = unquote(urlparse(url).path.rstrip("/").rsplit("/", 1)[-1])
    return Path(last).stem or None


def _network_error(exc: BaseException, url: str) -> LinkError:
    reason = getattr(exc, "reason", exc)
    text = str(reason).lower()
    if isinstance(reason, socket.gaierror) or "name or service not known" in text or "nodename" in text \
            or "getaddrinfo" in text or "temporary failure in name resolution" in text:
        return LinkError(f"no network: could not find {_host(url)}; check the internet connection and the link")
    if isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in text:
        return LinkError(f"{_host(url)} did not answer in time; try again later")
    if isinstance(reason, ConnectionRefusedError) or "refused" in text:
        return LinkError(f"could not connect to {_host(url)} (connection refused)")
    if "unreachable" in text or "no route" in text:
        return LinkError("no network: check the internet connection")
    if "certificate" in text or "ssl" in text:
        return LinkError(f"the secure connection to {_host(url)} failed: {reason}")
    return LinkError(f"could not reach {_host(url)}: {reason}")


def _http_error(code: int) -> str:
    if code in (404, 410):
        return f"not found (HTTP {code}): the file may have been removed, or the link is wrong"
    if code in (401, 403):
        return f"the site refused the download (HTTP {code}); it may need signing in"
    if code == 429:
        return "the site is refusing requests for now (too many requests); try again later"
    return f"the site answered with an error (HTTP {code})"


class _CancelWatch:
    """Closes the connection when the import is cancelled, so a download
    waiting on a silent server stops at once instead of at the timeout."""

    def __init__(self, resp, is_cancelled: IsCancelled):
        self.resp = resp
        self.is_cancelled = is_cancelled
        self.stop = threading.Event()
        self.fired = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while not self.stop.wait(0.2):
            if self.is_cancelled():
                self.fired = True
                sock = getattr(getattr(getattr(self.resp, "fp", None), "raw", None), "_sock", None)
                try:
                    if sock is not None:
                        sock.shutdown(socket.SHUT_RDWR)
                    else:
                        self.resp.close()
                except OSError:
                    pass
                return

    def close(self) -> None:
        self.stop.set()


def _download_direct(resp, first: bytes, dest: Path, progress: Progress, is_cancelled: IsCancelled,
                     watch: "_CancelWatch") -> int:
    total = None
    try:
        total = int(resp.headers.get("Content-Length") or 0) or None
    except ValueError:
        pass
    if total and total > MAX_DIRECT_BYTES:
        raise LinkError(f"the file is {_mb(total)}; files from a link may be at most {_mb(MAX_DIRECT_BYTES)}")
    got = len(first)
    last_report = 0.0
    too_big = f"the file is bigger than {_mb(MAX_DIRECT_BYTES)}, the most a link may bring in"
    if got > MAX_DIRECT_BYTES:
        raise LinkError(too_big)
    with dest.open("wb") as out:
        out.write(first)
        while True:
            if is_cancelled():
                raise Cancelled()
            try:
                chunk = resp.read1(CHUNK)
            except http.client.IncompleteRead:
                break  # told below how much is missing
            except (OSError, ValueError, AttributeError, http.client.HTTPException) as exc:
                if is_cancelled() or watch.fired:
                    raise Cancelled() from None
                raise _network_error(exc, resp.url) from None
            if not chunk:
                break
            got += len(chunk)
            if got > MAX_DIRECT_BYTES:
                raise LinkError(too_big)
            out.write(chunk)
            now = time.monotonic()
            if now - last_report > 0.25:
                last_report = now
                if total:
                    progress(0.05 + 0.85 * got / total, f"downloading {_mb(got)} of {_mb(total)}")
                else:
                    progress(0.1, f"downloading {_mb(got)}")
    if is_cancelled() or watch.fired:
        raise Cancelled()
    if total and got < total:
        raise LinkError(f"the download was cut off ({_mb(got)} of {_mb(total)}); try again")
    return got


class _WebOnly(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to another http(s) address (urllib would also
    go on to ftp://), and says so in plain words when it does not."""

    def http_error_302(self, req, fp, code, msg, headers):
        target = headers.get("location") or headers.get("uri") or ""
        if target and urlparse(urljoin(req.full_url, target)).scheme.lower() not in ("http", "https"):
            raise LinkError(f"{_host(req.full_url)} sends this link on to an address that is not a web address; "
                            "it cannot be imported")
        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _open(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    opener = urllib.request.build_opener(_WebOnly)
    return opener.open(req, timeout=READ_TIMEOUT)  # noqa: S310 - http(s) only, checked here and on redirects


# ---- yt-dlp -------------------------------------------------------------------------------------


def _tool() -> tuple[str, object]:
    """("module", yt_dlp) or ("program", path); LinkError when neither."""
    try:
        import yt_dlp  # noqa: PLC0415 - optional

        return "module", yt_dlp
    except ImportError:
        pass
    exe = shutil.which("yt-dlp")
    if exe:
        return "program", exe
    raise LinkError(
        "this link is a web page, not a media file; to download from web pages kitcut needs "
        f'yt-dlp, which is not installed. Install it with: "{sys.executable}" -m pip install yt-dlp'
    )


def update_command(tool: tuple[str, object]) -> str:
    kind, where = tool
    if kind == "module":
        return f'"{sys.executable}" -m pip install -U yt-dlp'
    path = str(where)
    if "/homebrew/" in path or "/Cellar/" in path or (
        path.startswith("/usr/local/bin/") and Path("/usr/local/Cellar/yt-dlp").exists()
    ):
        return "brew upgrade yt-dlp"
    return f'"{path}" -U'


def _tool_version(tool: tuple[str, object]) -> str:
    kind, where = tool
    if kind == "module":
        try:
            return f" {where.version.__version__}"  # type: ignore[attr-defined]
        except AttributeError:
            return ""
    try:
        out = subprocess.run([str(where), "--version"], capture_output=True, text=True, timeout=10)
        return f" {out.stdout.strip()}" if out.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def explain(message: str, url: str, tool: tuple[str, object] | None = None) -> str:
    """yt-dlp's error message in plain words."""
    lines = (message or "").strip().splitlines()
    text = re.sub(r"^(ERROR:\s*)+", "", lines[-1]) if lines else ""
    m = (message or "").lower()
    if "unsupported url" in m:
        return "there is no video kitcut can download on this page; check the link (copy it from the video's own page)"
    if "private video" in m or "this video is private" in m or "is private" in m:
        return "this video is private, so it cannot be downloaded"
    if any(k in m for k in (
        "sign in", "log in", "login", "logged in", "logged-in", "--cookies", "cookies-from-browser",
        "authentication", "age-restricted", "confirm your age", "members-only", "members only",
        "requires a subscription", "premium",
    )):
        return ("this video needs you to be signed in to the site, which kitcut cannot do; download it "
                "in your browser and drop the file into the library instead")
    if "live event will begin" in m or "premieres in" in m or "is not live yet" in m:
        return "this video has not started yet"
    if "your country" in m or "geo restrict" in m or "geo-restrict" in m or "your location" in m:
        return "this video is not available in your country"
    if any(k in m for k in (
        "video unavailable", "not available", "has been removed", "no longer available",
        "does not exist", "http error 404", "http error 410", "404: not found", "not found",
    )) and "format" not in m:
        return "the video was not found: it may have been removed, or the link is wrong"
    if any(k in m for k in (
        "name or service not known", "nodename nor servname", "temporary failure in name resolution",
        "getaddrinfo failed", "network is unreachable", "no route to host", "failed to resolve",
    )):
        return f"no network: could not reach {_host(url)}; check the internet connection"
    if "timed out" in m or "timeout" in m:
        return f"{_host(url)} did not answer in time; try again later"
    if "connection refused" in m:
        return f"could not connect to {_host(url)} (connection refused)"
    if tool is not None and any(k in m for k in (
        "unable to extract", "signature", "nsig", "please report this issue", "latest version",
        "yt-dlp -u", "update", "precondition check failed", "requested format is not available",
        "http error 403", "unable to download json metadata", "no video formats found",
    )):
        return (f"the downloader (yt-dlp{_tool_version(tool)}) seems to be out of date for this site; "
                f"update it with: {update_command(tool)} and try again")
    if "http error 429" in m or "too many requests" in m:
        return "the site is refusing requests for now (too many requests); try again later"
    return f"the download failed: {text or 'unknown error'}"


def _single(info: dict) -> dict:
    """One video: the first item of a playlist or channel."""
    while info.get("_type") in ("playlist", "multi_video"):
        entries = info.get("entries") or []
        entries = list(entries) if not isinstance(entries, list) else entries
        if not entries:
            raise LinkError("this playlist has no videos")
        info = entries[0]
    return info


def _page_title(info: dict) -> str | None:
    """The video's title. A video found in a plain web page is named
    "<page title> (1)" by the downloader: the page's own title is the name."""
    title = info.get("title") or None
    if title and info.get("extractor_key") == "HTML5MediaEmbed" and title.endswith(" (1)"):
        title = title[: -len(" (1)")].rstrip() or title
    return title


def _check_limits(info: dict, part: tuple[float, float | None] | None) -> tuple[float, float | None] | None:
    if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
        raise LinkError("live streams cannot be imported; wait until it has ended")
    duration = info.get("duration")
    if part is None:
        if duration and duration > MAX_SECONDS:
            raise LinkError(
                f"the video is {_minutes(duration)} long; a whole video may be at most {_minutes(MAX_SECONDS)}. "
                "Give a start and an end to take just the part you need"
            )
        size = info.get("filesize") or info.get("filesize_approx")
        if not size and info.get("requested_formats"):
            sizes = [f.get("filesize") or f.get("filesize_approx") for f in info["requested_formats"]]
            size = sum(sizes) if all(sizes) else None
        if size and size > MAX_DOWNLOAD_BYTES:
            raise LinkError(
                f"the video is about {_mb(size)}; a whole video may be at most {_mb(MAX_DOWNLOAD_BYTES)}. "
                "Give a start and an end to take just the part you need"
            )
        return None
    lo, hi = part
    if duration:
        if lo >= duration:
            raise LinkError(f"the start is after the end of the video ({_minutes(duration)})")
        hi = duration if hi is None else min(hi, duration)
        if hi - lo > MAX_SECONDS:
            raise LinkError(f"the part is longer than {_minutes(MAX_SECONDS)}; take a shorter one")
    elif hi is None:
        hi = lo + MAX_SECONDS
    return lo, hi


_TOO_BIG = (f"the video is bigger than {_mb(MAX_DOWNLOAD_BYTES)}, the most a link may bring in "
            "(give a start and an end to take just a part)")


def _downloaded(folder: Path) -> Path:
    files = [
        p for p in folder.iterdir()
        if p.is_file() and p.name.startswith("download.") and not p.name.endswith((".part", ".ytdl", ".json"))
        and ".part-" not in p.name and not p.name.endswith(".temp.mp4")
    ]
    if not files:  # the downloader skips a video it knows to be over the limit
        raise LinkError(_TOO_BIG)
    return max(files, key=lambda p: p.stat().st_size)


def _ytdlp_module(yt_dlp, url: str, folder: Path, part, progress: Progress, is_cancelled: IsCancelled):
    errors: list[str] = []

    class _Log:
        def debug(self, msg: str) -> None:
            pass

        def info(self, msg: str) -> None:
            pass

        def warning(self, msg: str) -> None:
            pass

        def error(self, msg: str) -> None:
            errors.append(msg)

    state = {"last": 0.0, "too_big": False}

    def on_progress(d: dict) -> None:
        if is_cancelled():
            raise Cancelled()
        if d.get("status") != "downloading":
            return
        got = d.get("downloaded_bytes") or 0
        if got > MAX_DOWNLOAD_BYTES:  # a site that did not say how big the video is
            state["too_big"] = True
            raise LinkError(_TOO_BIG)
        now = time.monotonic()
        if now - state["last"] < 0.25:
            return
        state["last"] = now
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        if total:
            progress(0.15 + 0.7 * min(1.0, got / total), f"downloading {_mb(got)} of {_mb(total)}")
        else:
            progress(0.2, f"downloading {_mb(got)}")

    def on_postprocess(d: dict) -> None:
        if is_cancelled():
            raise Cancelled()
        if d.get("status") == "started":
            progress(0.88, "putting the file together")

    opts = {
        "format": YTDLP_FORMAT,
        "format_sort": YTDLP_SORT,
        "merge_output_format": "mp4",
        "postprocessors": [{"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"}],
        "noplaylist": True,
        "playlist_items": "1",
        "outtmpl": str(folder / "download.%(ext)s"),
        "paths": {"home": str(folder), "temp": str(folder)},
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "logger": _Log(),
        "socket_timeout": READ_TIMEOUT,
        "cachedir": False,
        "progress_hooks": [on_progress],
        "postprocessor_hooks": [on_postprocess],
        "overwrites": True,
    }
    tool = ("module", yt_dlp)
    progress(0.05, "looking at the page")
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as exc:
        raise LinkError(explain(str(exc), url, tool)) from None
    if is_cancelled():
        raise Cancelled()
    info = _single(info)
    window = _check_limits(info, part)
    if window is None:
        opts["max_filesize"] = MAX_DOWNLOAD_BYTES
    else:
        opts["download_ranges"] = yt_dlp.utils.download_range_func(None, [window])
        opts["force_keyframes_at_cuts"] = True
    progress(0.1, "downloading")
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.process_ie_result(info, download=True)
    except Cancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - yt-dlp wraps hook errors in its own
        if is_cancelled():
            raise Cancelled() from None
        if state["too_big"]:
            raise LinkError(_TOO_BIG) from None
        raise LinkError(explain(str(exc), url, tool)) from None
    if is_cancelled():
        raise Cancelled()
    return _downloaded(folder), info, window


def _pipe_lines(stream, q: Queue, tag: str) -> None:
    for line in iter(stream.readline, ""):
        q.put((tag, line))
    q.put((tag, None))


def _run_program(cmd: list[str], is_cancelled: IsCancelled, on_line: Callable[[str], None] | None = None,
                 ) -> tuple[int, str, str]:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    q: Queue = Queue()
    threads = [
        threading.Thread(target=_pipe_lines, args=(proc.stdout, q, "out"), daemon=True),
        threading.Thread(target=_pipe_lines, args=(proc.stderr, q, "err"), daemon=True),
    ]
    for t in threads:
        t.start()
    out: list[str] = []
    err: list[str] = []
    open_streams = 2
    try:
        while open_streams:
            if is_cancelled():
                proc.terminate()
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise Cancelled()
            try:
                tag, line = q.get(timeout=0.2)
            except Empty:
                continue
            if line is None:
                open_streams -= 1
                continue
            (out if tag == "out" else err).append(line)
            if on_line is not None and tag == "out":
                on_line(line)
        return proc.wait(), "".join(out), "".join(err)
    finally:
        if proc.poll() is None:
            proc.kill()


def _ytdlp_program(exe: str, url: str, folder: Path, part, progress: Progress, is_cancelled: IsCancelled):
    tool = ("program", exe)
    base = [exe, "--ignore-config", "--no-playlist", "--playlist-items", "1", "--no-warnings", "--no-cache-dir",
            "--socket-timeout", str(int(READ_TIMEOUT))]
    progress(0.05, "looking at the page")
    code, out, err = _run_program([*base, "--dump-single-json", "--", url], is_cancelled)
    if code != 0:
        raise LinkError(explain(err, url, tool))
    try:
        info = _single(json.loads(out))
    except ValueError:
        raise LinkError("the downloader gave an answer kitcut cannot read; update it with: "
                        f"{update_command(tool)}") from None
    window = _check_limits(info, part)
    info_file = folder / "info.json"
    info_file.write_text(json.dumps(info))
    cmd = [
        *base, "--load-info-json", str(info_file),
        "-f", YTDLP_FORMAT, "-S", ",".join(YTDLP_SORT),
        "--merge-output-format", "mp4", "--remux-video", "mp4",
        "-o", str(folder / "download.%(ext)s"), "--newline", "--force-overwrites",
        "--progress-template", "download:kitcut %(progress.downloaded_bytes)s %(progress.total_bytes)s "
                               "%(progress.total_bytes_estimate)s",
    ]
    if window is None:
        cmd += ["--max-filesize", str(MAX_DOWNLOAD_BYTES)]
    else:
        lo, hi = window
        cmd += ["--download-sections", f"*{lo}-{hi}", "--force-keyframes-at-cuts"]

    last = [0.0]

    def on_line(line: str) -> None:
        parts = line.split()
        if len(parts) < 2 or parts[0] != "kitcut":
            return
        now = time.monotonic()
        if now - last[0] < 0.25:
            return
        last[0] = now
        nums = []
        for p in parts[1:4]:
            try:
                nums.append(float(p))
            except ValueError:
                nums.append(None)
        got = nums[0] or 0
        if got > MAX_DOWNLOAD_BYTES:  # a site that did not say how big the video is
            raise LinkError(_TOO_BIG)
        total = (nums[1] if len(nums) > 1 else None) or (nums[2] if len(nums) > 2 else None)
        if total:
            progress(0.15 + 0.7 * min(1.0, got / total), f"downloading {_mb(got)} of {_mb(total)}")
        else:
            progress(0.2, f"downloading {_mb(got)}")

    progress(0.1, "downloading")
    code, out, err = _run_program(cmd, is_cancelled, on_line)
    if code != 0:
        raise LinkError(explain(err, url, tool))
    info_file.unlink(missing_ok=True)
    return _downloaded(folder), info, window


def _cut(path: Path, lo: float, hi: float) -> Path:
    """Keep only [lo, hi] of a downloaded video (when the downloader could
    not take just that part)."""
    out = path.with_name("cut.mp4")
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-ss", f"{lo:.3f}", "-to", f"{hi:.3f}", "-i", str(path),
        "-map", "0:v:0?", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        lines = res.stderr.strip().splitlines()
        raise LinkError(f"could not cut the part out of the video: {lines[-1] if lines else 'ffmpeg failed'}")
    path.unlink(missing_ok=True)
    return out


def _download_page(url: str, folder: Path, part, progress: Progress, is_cancelled: IsCancelled):
    """Download through yt-dlp; returns (file, title, part taken or None)."""
    kind, tool = _tool()
    if kind == "module":
        path, info, window = _ytdlp_module(tool, url, folder, part, progress, is_cancelled)
    else:
        path, info, window = _ytdlp_program(str(tool), url, folder, part, progress, is_cancelled)
    if window is not None:
        lo, hi = window
        try:
            got = ffmpeg_utils.probe(path).get("duration") or 0.0
        except ffmpeg_utils.FFmpegError:
            got = 0.0
        if hi is not None and got > (hi - lo) + 1.0:
            progress(0.9, "cutting out the part")
            path = _cut(path, lo, hi)
    return path, _page_title(info), window


# ---- the job --------------------------------------------------------------------------------


def make_work(job, url: str, name: str | None, tags: list[str], part):
    """A job body (see `jobs.run`): download, add to the library, and put
    the new asset in the job's `detail` (sent with the final event)."""

    def work(progress: Progress, is_cancelled: IsCancelled) -> dict:
        if not _slots.acquire(blocking=False):
            progress(0.0, "waiting for another import to finish")
            while not _slots.acquire(timeout=0.5):
                if is_cancelled():
                    raise Cancelled()
        folder = storage.library_incoming_dir() / uuid.uuid4().hex[:12]
        try:
            folder.mkdir(parents=True, exist_ok=True)
            asset, existing = _import(url, name, tags, part, folder, progress, is_cancelled)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
            _slots.release()
        # `existing`: the same file was in the library already; nothing was added
        result = {"asset": asset.model_dump(mode="json"), "existing": existing}
        job.detail = result
        return result

    return work


def clear_leftovers() -> None:
    """Remove downloads a stopped server left half-done (called at startup,
    when no import can be running)."""
    shutil.rmtree(storage.library_incoming_dir(), ignore_errors=True)


def _first_bytes(resp, n: int = 64) -> bytes:
    """At least `n` bytes of the answer (fewer only at its end), to tell
    what it is; whatever arrived is kept as the start of the file."""
    data = b""
    while len(data) < n:
        chunk = resp.read1(CHUNK)
        if not chunk:
            break
        data += chunk
    return data


def _import(url, name, tags, part, folder: Path, progress: Progress, is_cancelled: IsCancelled):
    """Download and add to the library; returns (asset, whether the same
    file was there already)."""
    progress(0.02, f"connecting to {_host(url)}")
    resp = None
    try:
        resp = _open(url)
    except urllib.error.HTTPError as exc:
        exc.close()
        # a site's page may refuse a plain request and still work through
        # yt-dlp; without it, say what the server answered
        try:
            _tool()
        except LinkError:
            raise LinkError(_http_error(exc.code)) from None
    except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as exc:
        raise _network_error(exc, url) from None
    if is_cancelled():
        if resp is not None:
            resp.close()
        raise Cancelled()

    path = None
    title = None
    trim = None
    default_name = None
    if resp is not None:
        watch = _CancelWatch(resp, is_cancelled)
        try:
            try:
                first = _first_bytes(resp)
            except (OSError, ValueError, http.client.HTTPException) as exc:
                if is_cancelled() or watch.fired:
                    raise Cancelled() from None
                raise _network_error(exc, url) from None
            final_url = resp.url or url
            ending = media_ending(resp.headers.get("Content-Type"), first, final_url)
            if ending is not None:  # a media file: download it here
                path = folder / f"download{ending}"
                _download_direct(resp, first, path, progress, is_cancelled, watch)
                default_name = _file_name(resp, final_url)
                trim = part
        finally:
            watch.close()
            resp.close()
    if path is None:  # a web page (or a refusal yt-dlp may get past)
        path, title, _window = _download_page(url, folder, part, progress, is_cancelled)
        default_name = title
    if is_cancelled():
        raise Cancelled()
    progress(0.95, "adding to the library")
    try:
        fp = library.fingerprint(path)
    except OSError as exc:
        raise LinkError(f"could not read the download: {exc.strerror or exc}") from None
    have = library.fingerprint_index().get(fp)
    if have is not None and (asset := storage.load_asset(have)) is not None:
        progress(1.0, "already in the library")
        return asset, True
    try:
        return library.add_file(
            path,
            name=(name or "").strip() or default_name or _host(url),
            origin=AssetOrigin(type="link", url=url, title=title),
            tags=tags,
            move=True,
            trim=trim,
            fingerprint_value=fp,
        ), False
    except library.MediaError as exc:
        raise LinkError(f"the download is not media kitcut can use: {exc}") from None
