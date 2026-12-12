"""Bringing a whole folder of footage in at once, without copying it.

A shoot is a folder of 15-20 clips straight off a camera or phone. Instead
of uploading gigabytes through the browser (which copies every file into
`uploads/`), the server reads the folder itself: it lists the video files,
puts them in recording order, and adds each one as a clip whose source is a
symlink to the original (`main._create_clip_from_path`, the same as
`/videos/from-paths`). A new reel made this way starts processing at once
(`pipeline.start`).

Recording order: the container's `creation_time` tag when it has one (set by
cameras and phones when recording, kept by copying), else the file's
modification time; equal times fall back to natural filename order
(C0002 before C0010).
"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote, urlparse

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from . import ffmpeg_utils, pipeline, storage, subtitle_store

router = APIRouter()

# common camera / phone / screen-recorder containers (AVCHD cameras write .MTS)
VIDEO_EXTENSIONS = frozenset({".mov", ".mp4", ".m4v", ".mkv", ".mts", ".m2ts", ".avi", ".webm"})
PROBE_WORKERS = 6  # ffprobe only reads headers; a few at once hide the latency

PICK_PROMPT = "Choose the folder with the clips for this video"


def _main():
    """The app module, imported late: it imports this module at start-up."""
    from . import main

    return main


# ---- scanning -----------------------------------------------------------------------


def natural_key(name: str) -> tuple:
    """Sort key that orders embedded numbers by value: clip2 < clip10."""
    return tuple(
        (0, int(part), "") if part.isdigit() else (1, 0, part)
        for part in re.split(r"(\d+)", name.casefold())
        if part
    )


def clean_path(raw: str) -> Path:
    """A folder path as a person pastes it: surrounding quotes and spaces, a
    `~`, a file:// URL (dragged from Finder), or shell-escaped spaces."""
    text = raw.strip().strip("'\"").strip()
    if text.startswith("file://"):
        text = unquote(urlparse(text).path)
    if "\\ " in text and not os.path.exists(text):
        text = text.replace("\\ ", " ")
    return Path(text).expanduser()


def _hidden(name: str) -> bool:
    # also covers macOS "._name" resource-fork files on exFAT/FAT drives
    return name.startswith(".")


def _candidates(root: Path, recursive: bool) -> tuple[list[Path], int]:
    """Video-looking files under `root` (hidden files and folders skipped)
    and how many other files were ignored (sidecars, photos, …)."""
    videos: list[Path] = []
    ignored = 0
    if recursive:
        walker = os.walk(root)
    else:
        walker = [(str(root), [], [e.name for e in os.scandir(root) if e.is_file()])]
    for dirpath, dirnames, filenames in walker:
        dirnames[:] = sorted(d for d in dirnames if not _hidden(d))
        for name in filenames:
            if _hidden(name):
                continue
            path = Path(dirpath) / name
            if path.suffix.lower() in VIDEO_EXTENSIONS and path.is_file():
                videos.append(path)
            else:
                ignored += 1
    return videos, ignored


def _probe_file(root: Path, path: Path) -> dict:
    """One scanned file, or {"skip": reason} when it is not usable video."""
    rel = str(path.relative_to(root))
    try:
        st = path.stat()
    except OSError as exc:
        return {"skip": f"cannot read the file: {exc.strerror or exc}", "path": str(path), "name": rel}
    if st.st_size == 0:
        return {"skip": "empty file", "path": str(path), "name": rel}
    try:
        meta = ffmpeg_utils.probe(path)
    except ffmpeg_utils.FFmpegError as exc:
        text = str(exc).strip()
        reason = text.splitlines()[-1].replace(f"{path}: ", "") if text else "unknown error"
        return {"skip": f"not readable as video: {reason}", "path": str(path), "name": rel}
    if meta.get("width") is None:
        return {"skip": "no video stream", "path": str(path), "name": rel}
    tagged = meta.get("creation_time")
    return {
        "path": str(path),
        "name": rel,
        "size": st.st_size,
        "duration": meta.get("duration"),
        "width": meta.get("width"),
        "height": meta.get("height"),
        "fps": meta.get("fps"),
        "recorded_at": tagged if tagged is not None else st.st_mtime,
        "recorded_at_source": "tag" if tagged is not None else "mtime",
        "in_reel": False,
    }


def _reel_sources(reel_id: str) -> set[Path]:
    """Resolved originals of a reel's clips (a dangling link still resolves
    to where its original was, so an unplugged clip still counts)."""
    reel = storage.load_reel(reel_id)
    out: set[Path] = set()
    if reel is None:
        return out
    for cid in reel.clip_ids:
        src = storage.find_source(cid)
        if src is not None:
            try:
                out.add(src.resolve())
            except OSError:
                pass
    return out


def scan_folder(path: str, recursive: bool = False, reel_id: str | None = None) -> dict:
    """The video files of a folder in recording order, with what the UI shows
    before importing (count, total duration, order) and the files that were
    left out and why."""
    root = clean_path(path)
    if not root.exists():
        raise HTTPException(status_code=404, detail=f"folder not found: {root}")
    if not root.is_dir():
        raise HTTPException(status_code=400, detail=f"not a folder: {root}")
    try:
        root = root.resolve()
        candidates, ignored = _candidates(root, recursive)
    except PermissionError:
        raise HTTPException(status_code=403, detail=f"no permission to read {root}")

    # the same file twice (a symlink beside its target) is listed once, as
    # the real file
    unique: dict[Path, Path] = {}
    for p in sorted(candidates, key=lambda p: (p.is_symlink(), natural_key(p.name))):
        try:
            unique.setdefault(p.resolve(), p)
        except OSError:
            unique.setdefault(p, p)
    candidates = list(unique.values())

    if candidates:
        with ThreadPoolExecutor(max_workers=min(PROBE_WORKERS, len(candidates))) as pool:
            probed = list(pool.map(lambda p: _probe_file(root, p), candidates))
    else:
        probed = []
    files = [f for f in probed if "skip" not in f]
    skipped = [
        {"path": f["path"], "name": f["name"], "reason": f["skip"]}
        for f in probed if "skip" in f
    ]
    files.sort(key=lambda f: (f["recorded_at"], natural_key(f["name"])))
    skipped.sort(key=lambda f: natural_key(f["name"]))

    if reel_id is not None:
        known = _reel_sources(reel_id)
        for f in files:
            f["in_reel"] = Path(f["path"]).resolve() in known

    return {
        "path": str(root),
        "name": root.name or "Untitled reel",
        "recursive": recursive,
        "count": len(files),
        "total_duration": round(sum(f["duration"] or 0.0 for f in files), 3),
        "files": files,
        "skipped": skipped,
        "ignored": ignored,
    }


def _add_files(reel_id: str, paths: list[str]) -> tuple[list[str], list[dict]]:
    """Add files to the reel as symlinked clips, in the given order. A file
    that cannot be added any more (moved or changed since the scan) is
    reported, not fatal. Returns (new clip ids, problems)."""
    main = _main()
    added: list[str] = []
    problems: list[dict] = []
    for path in paths:
        try:
            clip = main._create_clip_from_path(path, reel_id=reel_id)
        except HTTPException as exc:
            problems.append({"path": path, "name": Path(path).name, "reason": str(exc.detail)})
            continue
        added.append(clip.id)
    if added:
        reel = storage.load_reel(reel_id)
        if reel is None:
            raise HTTPException(status_code=404, detail="reel not found")
        reel.clip_ids.extend(added)
        storage.save_reel(reel)
    return added, problems


# ---- endpoints ------------------------------------------------------------------------


def _choose_folder_macos() -> str | None:
    """The native folder chooser, via AppleScript. None when cancelled.
    macOS only; this is the one part of the folder flow that the Linux test
    suite cannot run for real (it fakes `subprocess.run`)."""
    out = subprocess.run(
        ["osascript", "-e", f'POSIX path of (choose folder with prompt "{PICK_PROMPT}")'],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        if "-128" in out.stderr:  # "User canceled. (-128)"
            return None
        raise HTTPException(status_code=500, detail=f"folder chooser failed: {out.stderr.strip()}")
    path = out.stdout.strip()
    return path.rstrip("/") or path or None


@router.post("/api/pick-folder")
async def pick_folder() -> dict:
    """Open the native folder chooser (macOS) and return the chosen path, or
    {path: null} when the user cancels. Elsewhere 501: the UI then asks for
    the path in a text field. The dialog waits for the user, so it runs off
    the event loop."""
    if sys.platform != "darwin":
        raise HTTPException(
            status_code=501,
            detail="The folder chooser is only available on macOS. Paste the folder path instead.",
        )
    return {"path": await asyncio.to_thread(_choose_folder_macos)}


class ScanRequest(BaseModel):
    path: str
    recursive: bool = False
    reel_id: str | None = None  # mark the files this reel already has


@router.post("/api/folders/scan")
async def scan(body: ScanRequest) -> dict:
    return await asyncio.to_thread(scan_folder, body.path, body.recursive, body.reel_id)


class ReelFromFolder(BaseModel):
    path: str
    name: str | None = None  # default: the folder's name
    recursive: bool = False
    process: bool = True  # start the processing pipeline right away
    autoclean: bool = True
    proofread: bool = True
    subtitles: bool = True
    subtitle_languages: list[str] | None = None  # e.g. ["tr", "en"]; None = the spoken language
    model_size: str | None = None
    language: str | None = None  # None = auto-detect


@router.post("/api/reels/from-folder")
async def reel_from_folder(body: ReelFromFolder) -> dict:
    """A new reel with every video of the folder, in recording order, its
    subtitle languages set, and (unless process=false) its processing
    started. Subtitle languages the subtitles do not accept are refused
    (400) before anything is made."""
    main = _main()
    if body.subtitle_languages is not None:
        try:
            subtitle_store.validate_languages(body.subtitle_languages)
        except subtitle_store.SubtitleError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
    found = await asyncio.to_thread(scan_folder, body.path, body.recursive)
    if not found["files"]:
        why = "; ".join(f"{s['name']}: {s['reason']}" for s in found["skipped"][:3])
        raise HTTPException(
            status_code=400,
            detail=f"no readable video files in {found['path']}" + (f" ({why})" if why else ""),
        )
    name = (body.name or "").strip() or found["name"]
    reel_id = main.create_reel(main.CreateReel(name=name))["reel"]["id"]
    added, problems = await asyncio.to_thread(
        _add_files, reel_id, [f["path"] for f in found["files"]]
    )
    for cid in added:
        main._enqueue_proxy(cid)
    if body.subtitle_languages is not None:
        subtitle_store.update_settings(reel_id, languages=body.subtitle_languages)
    process = None
    if body.process and added:
        process = pipeline.start(
            reel_id,
            model_size=body.model_size,
            language=body.language,
            autoclean=body.autoclean,
            proofread=body.proofread,
            subtitles=body.subtitles,
        )
    reel = main._require_reel(reel_id)
    return {
        **main._reel_detail(reel),
        "added": len(added),
        "skipped": found["skipped"] + problems,
        "process": process,
    }


class FolderToReel(BaseModel):
    path: str
    recursive: bool = False
    process: bool = True
    autoclean: bool = True


@router.post("/api/reels/{reel_id}/videos/from-folder")
async def add_folder_to_reel(reel_id: str, body: FolderToReel) -> dict:
    """Append a folder's videos to an existing reel, in recording order,
    leaving out files the reel already has (same original file). A running
    processing pipeline picks the new clips up by itself; otherwise one is
    started (unless process=false)."""
    main = _main()
    main._require_reel(reel_id)
    found = await asyncio.to_thread(scan_folder, body.path, body.recursive, reel_id)
    new = [f for f in found["files"] if not f["in_reel"]]
    added, problems = await asyncio.to_thread(_add_files, reel_id, [f["path"] for f in new])
    for cid in added:
        main._enqueue_proxy(cid)
    process = None
    if body.process and added:
        process = pipeline.start(reel_id, autoclean=body.autoclean)
    reel = main._require_reel(reel_id)
    return {
        **main._reel_detail(reel),
        "added": len(added),
        "already_in_reel": len(found["files"]) - len(new),
        "skipped": found["skipped"] + problems,
        "process": process,
    }
