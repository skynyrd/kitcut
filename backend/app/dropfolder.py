"""The drop folder: a folder on disk whose media files join the library by
themselves.

Every new media file under it (sub-folders included) is copied into the
library like an upload, so the library keeps it when the original is moved
or deleted. The name comes from the file name, the names of the sub-folders
it sits in become its tags. Nothing in the folder is ever changed, moved or
deleted: kitcut only reads it (and creates the default folder the first time
the library asks for it).

A scan only looks at file sizes and times, so it costs next to nothing when
nothing changed. It is run by "scan now", and when the library is listed (at
most every AUTO_SCAN_INTERVAL seconds, spending at most AUTO_SCAN_BUDGET
seconds on imports, the rest waits for the next listing).

* A file that changed in the last SETTLE_SECONDS may still be being written:
  it is left for the next scan, and imported once its size and time stay put.
* A file with the same content as an asset already in the library (see
  `library.fingerprint`) is not imported again.
* A file that cannot be read as media is reported once, with the reason, and
  not tried again until it changes.
* Hidden files and folders, files that are not media (by their ending),
  links that point back up the tree, kitcut's own data folders and the
  folder it writes its exports to are skipped.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from . import library, storage
from .models import AssetOrigin

ENV_FOLDER = "KITCUT_MEMES_DIR"  # the default folder for a fresh install
DEFAULT_NAME = "kitcut memes"

AUTO_SCAN_INTERVAL = 3.0
AUTO_SCAN_BUDGET = 1.0
SCAN_BUDGET = 20.0  # one "scan now"; `more` says when files were left for the next
SETTLE_SECONDS = 2.0
MAX_FILES = 5000  # media files looked at per scan (a folder of a whole disk is a mistake)

_scan_lock = threading.Lock()
_last_auto: dict[tuple[str, str], float] = {}


class FolderError(ValueError):
    """A folder that cannot be used; the message says why."""


# ---- which folder ---------------------------------------------------------------------


def default_folder() -> Path:
    env = os.environ.get(ENV_FOLDER, "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / "Movies" / DEFAULT_NAME


def current_folder() -> tuple[Path, bool]:
    """The drop folder and whether it is the default one."""
    chosen = storage.load_library_json(storage.library_settings_path()).get("drop_folder")
    if chosen:
        return Path(chosen), False
    return default_folder(), True


def _kitcut_data() -> list[Path]:
    out = []
    for p in (storage.MEDIA_DIR, storage.UPLOADS_DIR):
        try:
            out.append(Path(p).resolve())
        except OSError:
            continue
    return out


def _overlaps_kitcut_data(path: Path) -> bool:
    for data in _kitcut_data():
        if path == data or data in path.parents or path in data.parents:
            return True
    return False


def _exports() -> Path | None:
    """The folder kitcut writes its exports to (finished videos and sound
    are media files too, and must never come back in as memes)."""
    from .planning import export_root  # here: planning loads the whole cut engine

    try:
        return export_root().resolve()
    except OSError:
        return None


def set_folder(raw: str | None) -> None:
    """Choose the drop folder (None or empty: back to the default). A folder
    that does not exist yet is created when its parent exists."""
    settings = storage.load_library_json(storage.library_settings_path())
    if raw is None or not raw.strip():
        settings.pop("drop_folder", None)
        storage.save_library_json(storage.library_settings_path(), settings)
        return
    from .ingest import clean_path  # quotes, ~, file:// links, escaped spaces

    path = clean_path(raw)
    if not path.is_absolute():
        raise FolderError("give the folder's full path (for example ~/Movies/memes)")
    try:
        resolved = path.resolve()
    except OSError as exc:
        raise FolderError(f"cannot use this folder: {exc.strerror or exc}") from None
    if resolved == Path(resolved.anchor) or resolved == Path.home().resolve():
        raise FolderError("choose a folder of its own, not the whole disk or your home folder")
    if _overlaps_kitcut_data(resolved):
        raise FolderError("this folder holds kitcut's own data; choose another one")
    exports = _exports()
    if exports is not None and (resolved == exports or exports in resolved.parents):
        raise FolderError("this is where kitcut writes its exports; choose another folder")
    if path.exists() and not path.is_dir():
        raise FolderError("this is a file, not a folder")
    if not path.exists():
        if not path.parent.is_dir():
            raise FolderError(f"folder not found: {path}")
        try:
            path.mkdir()
        except OSError as exc:
            raise FolderError(f"cannot create the folder: {exc.strerror or exc}") from None
    settings["drop_folder"] = str(path)
    storage.save_library_json(storage.library_settings_path(), settings)


def ensure_default() -> None:
    """Create the default folder the first time it is wanted. A folder the
    user chose is never created behind their back (it may be on a drive that
    is not plugged in)."""
    root, is_default = current_folder()
    if is_default and not root.exists():
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass  # reported by status() as missing


# ---- bookkeeping --------------------------------------------------------------------------


def _load_state(root: Path) -> dict:
    state = storage.load_library_json(storage.dropfolder_state_path())
    if state.get("folder") != str(root):
        # another folder: what was seen in the old one does not count here
        # (files already in the library are still recognised by content)
        state = {"folder": str(root), "files": {}, "revision": state.get("revision", 0)}
    state.setdefault("files", {})
    state.setdefault("revision", 0)
    return state


def status() -> dict:
    """The drop folder, whether it exists, and what the scans found."""
    root, is_default = current_folder()
    state = _load_state(root)
    files = state["files"]
    return {
        "path": str(root),
        "default_path": str(default_folder()),
        "is_default": is_default,
        "exists": root.is_dir(),
        "files": sum(1 for f in files.values() if f.get("status") in ("imported", "duplicate")),
        "pending": sorted(rel for rel, f in files.items() if f.get("status") == "pending"),
        "unreadable": [
            {"path": rel, "reason": f.get("reason") or "unknown error"}
            for rel, f in sorted(files.items())
            if f.get("status") == "unreadable"
        ],
        "last_scan": state.get("last_scan"),
        "last_change": state.get("last_change"),
        "revision": state["revision"],
        "scanning": _scan_lock.locked(),
    }


# ---- scanning ----------------------------------------------------------------------------


def _walk(root: Path) -> tuple[dict[str, tuple[Path, int, int]], bool]:
    """Media-looking files under `root`: relative path -> (path, size,
    mtime in ns); and whether MAX_FILES cut the walk short. Links to folders
    are followed once (a loop or a second way to the same folder is
    skipped); broken links are skipped."""
    found: dict[str, tuple[Path, int, int]] = {}
    seen: set[tuple[int, int]] = set()
    data = _kitcut_data()
    exports = _exports()
    if exports is not None:
        data.append(exports)  # a drop folder above it (~/Movies) skips the exports
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            st = d.stat()
            real = d.resolve()
        except (OSError, RuntimeError):
            continue
        key = (st.st_dev, st.st_ino)
        if key in seen or real in data:
            continue
        seen.add(key)
        try:
            entries = sorted(os.scandir(d), key=lambda e: e.name)
        except OSError:
            continue
        for e in entries:
            if e.name.startswith("."):  # hidden, and macOS "._name" files
                continue
            try:
                if e.is_dir():  # follows links
                    stack.append(Path(e.path))
                    continue
                if not e.is_file() or Path(e.name).suffix.lower() not in library.MEDIA_EXTENSIONS:
                    continue
                fst = e.stat()
            except OSError:
                continue  # vanished, or a broken link
            found[os.path.relpath(e.path, root)] = (Path(e.path), fst.st_size, fst.st_mtime_ns)
            if len(found) >= MAX_FILES:
                return found, True
    return found, False


def _import(root: Path, rel: str, path: Path, size: int, mtime: int, index: dict[str, str]) -> dict:
    entry = {"size": size, "mtime": mtime}
    if size == 0:
        return {**entry, "status": "unreadable", "reason": "empty file"}
    try:
        fp = library.fingerprint(path)
    except OSError as exc:
        return {**entry, "status": "unreadable", "reason": f"cannot read the file: {exc.strerror or exc}"}
    if fp in index:
        return {**entry, "status": "duplicate", "asset_id": index[fp]}
    tags = list(Path(rel).parent.parts)
    try:
        asset = library.add_file(
            path,
            name=Path(rel).stem,
            origin=AssetOrigin(type="folder", path=str(path)),
            tags=tags,
            fingerprint_value=fp,
        )
    except library.MediaError as exc:
        return {**entry, "status": "unreadable", "reason": str(exc)}
    try:
        after = path.stat()
        changed = (after.st_size, after.st_mtime_ns) != (size, mtime)
    except OSError:
        changed = False  # gone after the copy: the copy is complete, keep it
    if changed:  # written to while it was copied: try again next time
        storage.delete_asset(asset.id)
        return {**entry, "status": "pending", "seen_at": time.time()}
    index[fp] = asset.id
    return {**entry, "status": "imported", "asset_id": asset.id, "name": asset.name}


def _scan(budget: float, create: bool) -> dict:
    root, is_default = current_folder()
    state = _load_state(root)
    summary: dict = {
        "at": time.time(), "imported": [], "duplicates": [], "failed": [], "pending": [],
        "more": False, "error": None,
    }
    if not root.is_dir():
        if create and is_default and not root.exists():
            ensure_default()
        if not root.is_dir():
            summary["error"] = "this is a file, not a folder" if root.exists() else f"folder not found: {root}"
            state["last_scan"] = summary
            storage.save_library_json(storage.dropfolder_state_path(), state)
            return summary
    found, capped = _walk(root)
    files: dict = state["files"]
    for rel in list(files):
        if rel not in found:
            del files[rel]  # gone from the folder; its asset stays in the library
    deadline = time.monotonic() + budget
    now = time.time()
    index: dict[str, str] | None = None
    tried = 0
    for rel, (path, size, mtime) in sorted(found.items()):
        prev = files.get(rel)
        same = prev is not None and prev.get("size") == size and prev.get("mtime") == mtime
        if same and prev.get("status") != "pending":
            continue  # seen before and unchanged
        # still being written? Settled once it is SETTLE_SECONDS old, or once
        # it stayed the same for that long between two scans (a clock that is
        # off, or a copy that keeps the original's date)
        waited = same and now - prev.get("seen_at", now) >= SETTLE_SECONDS
        if now - mtime / 1e9 < SETTLE_SECONDS and not waited:
            if not same:
                files[rel] = {"size": size, "mtime": mtime, "status": "pending", "seen_at": now}
            summary["pending"].append(rel)
            continue
        if tried and time.monotonic() > deadline:  # at least one per scan
            summary["more"] = True
            break
        if index is None:
            index = library.fingerprint_index()
        tried += 1
        entry = _import(root, rel, path, size, mtime, index)
        files[rel] = entry
        if entry["status"] == "imported":
            summary["imported"].append({"path": rel, "id": entry["asset_id"], "name": entry["name"]})
        elif entry["status"] == "duplicate":
            summary["duplicates"].append({"path": rel, "id": entry["asset_id"]})
        elif entry["status"] == "unreadable":
            summary["failed"].append({"path": rel, "reason": entry["reason"]})
        else:
            summary["pending"].append(rel)
    if capped:
        summary["error"] = f"only the first {MAX_FILES} media files of this folder are looked at"
    state["last_scan"] = summary
    if summary["imported"] or summary["duplicates"] or summary["failed"]:
        state["last_change"] = summary
    state["revision"] += len(summary["imported"])
    storage.save_library_json(storage.dropfolder_state_path(), state)
    return summary


def scan(budget: float = SCAN_BUDGET, create: bool = True, wait: float | None = 60.0) -> dict | None:
    """Import what is new in the drop folder. Returns the scan's summary
    (imported, duplicates, failed, pending, more, error), or None when
    another scan is running and `wait` (seconds, None: do not wait) ran out."""
    if wait is None:
        got = _scan_lock.acquire(blocking=False)
    else:
        got = _scan_lock.acquire(timeout=wait)
    if not got:
        return None
    try:
        return _scan(budget, create)
    finally:
        _scan_lock.release()


def scan_if_due() -> dict | None:
    """The scan run when the library is listed: at most every
    AUTO_SCAN_INTERVAL seconds, never while another scan runs, never
    creating a missing folder, and short (AUTO_SCAN_BUDGET)."""
    root, _ = current_folder()
    key = (str(storage.LIBRARY_DIR), str(root))
    now = time.monotonic()
    last = _last_auto.get(key)
    if last is not None and now - last < AUTO_SCAN_INTERVAL:
        return None
    _last_auto[key] = now
    if not root.is_dir():
        return None
    return scan(budget=AUTO_SCAN_BUDGET, create=False, wait=None)
