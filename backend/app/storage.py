from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path

from .models import LibraryAsset, Project, Reel

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MEDIA_DIR = BASE_DIR / "media"
MODEL_DIR = BASE_DIR / "models"
# Centralized uploads directory (outside codebase, outside media)
UPLOADS_DIR = BASE_DIR / "uploads"
# Reels live under the (gitignored) media tree; clips keep their own dirs.
REELS_DIR = MEDIA_DIR / "reels"
# Global asset library: named reusable snippets, one dir per asset
# (asset.json + source.<ext> + thumb.jpg), independent of any reel.
LIBRARY_DIR = MEDIA_DIR / "library"


def project_dir(project_id: str) -> Path:
    return MEDIA_DIR / project_id


def project_json_path(project_id: str) -> Path:
    return project_dir(project_id) / "project.json"


def source_path(project_id: str, suffix: str) -> Path:
    return project_dir(project_id) / f"source{suffix}"


def audio_path(project_id: str) -> Path:
    return project_dir(project_id) / "audio.wav"


def proxy_path(project_id: str) -> Path:
    return project_dir(project_id) / "proxy.mp4"


def find_source(project_id: str) -> Path | None:
    d = project_dir(project_id)
    if not d.exists():
        return None
    for p in d.glob("source.*"):
        return p
    return None


def ensure_project_dir(project_id: str) -> Path:
    d = project_dir(project_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def ensure_uploads_dir() -> Path:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    return UPLOADS_DIR


def uploads_path(filename: str) -> Path:
    """Get a unique path in the uploads directory."""
    ensure_uploads_dir()
    return UPLOADS_DIR / filename


def delete_project(project_id: str, keep_uploads: bool = False) -> None:
    """Remove kitcut's working files for a clip: its media dir and the upload copy
    (if it was uploaded). `rmtree` only unlinks the `source.*` symlink, so the
    user's external original — whether the upload-dir copy's source or a
    from-paths target on disk — is never followed/deleted. `keep_uploads` skips
    the upload copy (a split twin may still symlink it)."""
    d = project_dir(project_id)
    if d.exists():
        shutil.rmtree(d)
    if not keep_uploads and UPLOADS_DIR.exists():
        for f in UPLOADS_DIR.glob(f"{project_id}.*"):
            f.unlink(missing_ok=True)


def _write_atomic(path: Path, text: str) -> None:
    """Write via a temp file + rename. Background processing saves clips while
    requests read them; a reader catching a half-written file would get None
    from `load_project` and treat the clip as gone. The temp name is unique
    per thread so two concurrent writers never share it."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def save_project(project: Project) -> None:
    ensure_project_dir(project.id)
    _write_atomic(project_json_path(project.id), project.model_dump_json(indent=2))


def load_project(project_id: str) -> Project | None:
    path = project_json_path(project_id)
    if not path.exists():
        return None
    try:
        return Project.model_validate_json(path.read_text())
    except Exception:
        return None  # stale/incompatible schema — treat as missing


def list_projects() -> list[Project]:
    if not MEDIA_DIR.exists():
        return []
    projects: list[Project] = []
    for child in MEDIA_DIR.iterdir():
        if child.is_dir() and child.name not in (REELS_DIR.name, LIBRARY_DIR.name):
            p = load_project(child.name)
            if p is not None:
                projects.append(p)
    return projects


def reel_json_path(reel_id: str) -> Path:
    return REELS_DIR / f"{reel_id}.json"


def reel_audio_path(reel_id: str, key: str = "") -> Path:
    suffix = f".{key}" if key else ""
    return REELS_DIR / f"{reel_id}{suffix}.audio.wav"


def reel_audio_meta_path(reel_id: str, key: str = "") -> Path:
    """Sidecar fingerprint of the inputs the cached reel audio was built from.
    `key` distinguishes per-page subsets from the whole-reel audio (key="")."""
    suffix = f".{key}" if key else ""
    return REELS_DIR / f"{reel_id}{suffix}.audio.json"


def save_reel(reel: Reel) -> None:
    REELS_DIR.mkdir(parents=True, exist_ok=True)
    _write_atomic(reel_json_path(reel.id), reel.model_dump_json(indent=2))


def load_reel(reel_id: str) -> Reel | None:
    path = reel_json_path(reel_id)
    if not path.exists():
        return None
    try:
        return Reel.model_validate_json(path.read_text())
    except Exception:
        return None  # stale/incompatible schema — treat as missing


def list_reels() -> list[Reel]:
    """Every reel, the one changed last first (by its file's time: a reel is
    written again whenever its videos, settings, cuts fixed by hand or overlays
    change)."""
    if not REELS_DIR.exists():
        return []
    found: list[tuple[float, str, Reel]] = []
    for child in REELS_DIR.glob("*.json"):
        # skip sidecars: audio meta (`<reel_id>[.<key>].audio.json`), stored
        # clean-up suggestions (`<reel_id>.autoclean.json`), proofreading, subtitles and shorts
        if child.name.endswith((".audio.json", ".autoclean.json", ".proofread.json", ".subtitles.json",
                                ".shorts.json")):
            continue
        reel = load_reel(child.stem)
        if reel is None:
            continue
        try:
            changed = child.stat().st_mtime
        except OSError:  # deleted since it was read
            continue
        found.append((changed, reel.id, reel))
    found.sort(key=lambda x: (-x[0], x[1]))
    return [reel for _, _, reel in found]


# ---- Library assets ----


def asset_dir(asset_id: str) -> Path:
    return LIBRARY_DIR / asset_id


def ensure_asset_dir(asset_id: str) -> Path:
    d = asset_dir(asset_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def asset_json_path(asset_id: str) -> Path:
    return asset_dir(asset_id) / "asset.json"


def asset_source_path(asset_id: str, suffix: str) -> Path:
    return asset_dir(asset_id) / f"source{suffix}"


def find_asset_source(asset_id: str) -> Path | None:
    d = asset_dir(asset_id)
    if not d.exists():
        return None
    for p in d.glob("source.*"):
        return p
    return None


def asset_thumb_path(asset_id: str) -> Path:
    return asset_dir(asset_id) / "thumb.jpg"


def save_asset(asset: LibraryAsset) -> None:
    ensure_asset_dir(asset.id)
    # atomic: the drop-folder scan and use counts write assets while the
    # library is being listed
    _write_atomic(asset_json_path(asset.id), asset.model_dump_json(indent=2))


def load_asset(asset_id: str) -> LibraryAsset | None:
    path = asset_json_path(asset_id)
    if not path.exists():
        return None
    try:
        return LibraryAsset.model_validate_json(path.read_text())
    except Exception:
        return None  # stale/incompatible schema — treat as missing


def list_library() -> list[LibraryAsset]:
    if not LIBRARY_DIR.exists():
        return []
    assets: list[LibraryAsset] = []
    for child in LIBRARY_DIR.iterdir():
        if child.is_dir():
            a = load_asset(child.name)
            if a is not None:
                assets.append(a)
    assets.sort(key=lambda a: a.created_at)
    return assets


def delete_asset(asset_id: str) -> None:
    """Remove a library asset's dir (the library owns its copy — nothing else
    points here except clip symlinks, which callers must check first)."""
    d = asset_dir(asset_id)
    if d.exists():
        shutil.rmtree(d)


# The library's own settings and drop-folder bookkeeping are files (not
# folders) in LIBRARY_DIR, so `list_library` never takes them for assets.


def library_settings_path() -> Path:
    """The library's settings (the chosen drop folder)."""
    return LIBRARY_DIR / "settings.json"


def dropfolder_state_path() -> Path:
    """What the drop-folder scans have seen: file sizes and times, results."""
    return LIBRARY_DIR / "dropfolder.json"


def library_incoming_dir() -> Path:
    """Where downloads are written before they join the library (a hidden
    folder, so it is never listed as an asset)."""
    return LIBRARY_DIR / ".incoming"


def save_library_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, json.dumps(data, indent=2, ensure_ascii=False))


def load_library_json(path: Path) -> dict:
    """The stored dict, or {} when the file is missing or unreadable."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def delete_reel(reel_id: str) -> None:
    """Delete a reel and all of its clips' working files. Originals outside the
    workspace are untouched (see `delete_project`). The `{reel_id}.` glob (note the
    dot) clears the reel json + cached audio sidecars without matching a different
    reel whose id merely shares this one's prefix."""
    reel = load_reel(reel_id)
    if reel is not None:
        for cid in reel.clip_ids:
            delete_project(cid)
    if REELS_DIR.exists():
        for f in REELS_DIR.glob(f"{reel_id}.*"):
            f.unlink(missing_ok=True)
