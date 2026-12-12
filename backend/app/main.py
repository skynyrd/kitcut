from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Literal

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import autoclean, deadair, llm
from . import cuts as cutlib
from . import downloads, fcpxml, ffmpeg_utils, peaks, storage, vad
from . import ingest, localonly, pipeline, sources, webui
from . import dropfolder, library, library_api, linkimport, overlays
from . import plan_api, planning, proofread_api, subtitles_api
from . import shorts_api
from .jobs import jobs
from .models import (
    AssetKind,
    CutParams,
    CutRegion,
    LibraryAsset,
    Project,
    ProjectStatus,
    Reel,
)
from .transcribe import DEFAULT_MODEL, transcribe

app = FastAPI(title="kitcut", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(localonly.LocalOnly)  # outermost: other sites' requests end here
app.include_router(subtitles_api.router)  # /api/reels/{id}/subtitles...


@app.on_event("startup")
async def _startup() -> None:
    jobs.bind_loop()
    pipeline.recover_interrupted()  # clips a crash left mid-transcription
    linkimport.clear_leftovers()  # downloads a stopped server left half-done
    planning.clear_leftovers()  # half-written and no longer used decoded sound
    planning.clear_export_leftovers()  # what an export or render that was killed left half-written


STOP_WAIT_S = 4.0  # how long a stopping server waits for its jobs to end


@app.on_event("shutdown")
async def _shutdown() -> None:
    # A render or a processing run would otherwise keep the stopped server
    # alive until it is through, or (stopped with a plain `kill`) die with it
    # in the middle of its work: ffmpeg left running, half a file left behind.
    # Asked to stop, a render is gone within a fraction of a second; a job
    # that takes longer than the wait is left to its fate.
    await jobs.wait_ended(jobs.cancel_all(), STOP_WAIT_S)


def _ffmpeg_version() -> str | None:
    exe = shutil.which("ffmpeg")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=5)
        return out.stdout.splitlines()[0] if out.stdout else exe
    except Exception:
        return exe


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "ffmpeg": _ffmpeg_version(),
        "media_dir": str(storage.MEDIA_DIR),
        "model_dir": str(storage.MODEL_DIR),
        "default_model": DEFAULT_MODEL,
    }


@app.get("/api/projects")
def list_projects() -> list[Project]:
    return storage.list_projects()


def _create_clip(file: UploadFile, reel_id: str | None = None) -> Project:
    project_id = uuid.uuid4().hex[:12]
    storage.ensure_project_dir(project_id)

    suffix = Path(file.filename or "").suffix or ".mp4"

    # Store uploaded file in uploads directory, symlink from media directory (saves space)
    upload_filename = f"{project_id}{suffix}"
    upload_path = storage.uploads_path(upload_filename)
    with upload_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    # Create symlink from media/projectid/source.mp4 to uploads/projectid.mp4
    dst = storage.source_path(project_id, suffix)
    dst.symlink_to(upload_path.resolve())

    try:
        meta = ffmpeg_utils.probe(str(dst))
    except ffmpeg_utils.FFmpegError as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"could not read media: {exc}")

    project = Project(
        id=project_id,
        name=file.filename or project_id,
        source_filename=dst.name,
        reel_id=reel_id,
        duration=meta["duration"],
        width=meta["width"],
        height=meta["height"],
        fps=meta["fps"],
        audio_rate=meta.get("audio_rate"),
    )
    storage.save_project(project)
    return project


def _create_clip_from_path(file_path: str, reel_id: str | None = None) -> Project:
    """Create a clip from an existing file path using a symlink (no copying)."""
    src = Path(file_path).resolve()
    if not src.exists():
        raise HTTPException(status_code=400, detail=f"file not found: {file_path}")
    if not src.is_file():
        raise HTTPException(status_code=400, detail=f"not a file: {file_path}")

    project_id = uuid.uuid4().hex[:12]
    storage.ensure_project_dir(project_id)

    suffix = src.suffix or ".mp4"
    dst = storage.source_path(project_id, suffix)

    try:
        meta = ffmpeg_utils.probe(str(src))
    except ffmpeg_utils.FFmpegError as exc:
        raise HTTPException(status_code=400, detail=f"could not read media: {exc}")

    # Create symlink instead of copying
    dst.symlink_to(src)

    project = Project(
        id=project_id,
        name=src.name,
        source_filename=dst.name,
        reel_id=reel_id,
        duration=meta["duration"],
        width=meta["width"],
        height=meta["height"],
        fps=meta["fps"],
        audio_rate=meta.get("audio_rate"),
    )
    storage.save_project(project)
    return project


# ---- Playback proxies: lightweight 720p copies the browser can scrub smoothly ----

# bound concurrent encodes so "build N proxies" ≠ N concurrent ffmpegs; how many
# fit depends on the encoder and the machine (see ffmpeg_utils.proxy_concurrency)
_proxy_sem = asyncio.Semaphore(ffmpeg_utils.proxy_concurrency())
_proxy_inflight: set[str] = set()  # clips currently building, to de-dup enqueues


def _build_proxy_blocking(project_id: str) -> None:
    """Build the proxy under a temp name, then atomically publish it, so the
    `/proxy` endpoint never serves a half-written file."""
    src = storage.find_source(project_id)
    if src is None or not src.exists():  # none, or its drive is unplugged
        return
    final = storage.proxy_path(project_id)
    if final.exists() and not planning.proxy_is_stale(project_id):
        return  # it only had to be looked at (see _enqueue_proxy)
    tmp = final.with_name("proxy.building.mp4")
    ffmpeg_utils.build_proxy(src, tmp)
    tmp.replace(final)
    planning.clip_picture(project_id)  # look at it now, not when the preview first asks


async def _schedule_proxy(project_id: str) -> None:
    """Background proxy build, serialized by `_proxy_sem`. Best-effort: on failure
    the player just keeps using the original via the `/proxy` fallback."""
    try:
        async with _proxy_sem:
            await asyncio.to_thread(_build_proxy_blocking, project_id)
    except Exception as exc:  # noqa: BLE001 - proxy is optional, never fatal
        print(f"proxy build failed for {project_id}: {exc}")
    finally:
        _proxy_inflight.discard(project_id)


def _enqueue_proxy(project_id: str) -> None:
    """Schedule a background proxy build, unless a good one already exists, one
    is already running, or the clip has no video stream to downscale. A proxy
    that has not been looked at since the server started is looked at in the
    same background queue: one from before proxies started at the first video
    frame is built again when its original calls for it
    (`planning.proxy_is_stale`)."""
    if project_id in _proxy_inflight:
        return
    if storage.proxy_path(project_id).exists() and planning.proxy_checked(project_id):
        return
    p = storage.load_project(project_id)
    if p is None or p.width is None:  # missing clip or audio-only → nothing to proxy
        return
    _proxy_inflight.add(project_id)
    asyncio.create_task(_schedule_proxy(project_id))


@app.post("/api/projects")
async def create_project(file: UploadFile) -> Project:
    return _create_clip(file)


def _require_project(project_id: str) -> Project:
    project = storage.load_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    return project


# ---- Reels: ordered collections of clips edited & exported together ----


def _require_reel(reel_id: str) -> Reel:
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise HTTPException(status_code=404, detail="reel not found")
    return reel


def _clip_summary(p: Project) -> dict:
    return {
        "id": p.id,
        "name": p.name,
        "duration": p.duration,
        "width": p.width,
        "height": p.height,
        "fps": p.fps,
        "status": p.status.value,
        "language": p.language,
        "transcribed": cutlib.is_transcribed(p),
        "has_words": bool(p.segments),
        "no_sound": p.no_sound,  # silent by nature: kept whole
        "proxy_ready": storage.proxy_path(p.id).exists(),
        "asset_id": p.asset_id,
        "source_missing": sources.is_missing(p.id),  # original's drive unplugged
    }


def _reel_detail(reel: Reel) -> dict:
    """Reel plus its clips' summaries, in running order (missing clips skipped)."""
    clips = [
        _clip_summary(p)
        for cid in reel.clip_ids
        if (p := storage.load_project(cid)) is not None
    ]
    return {"reel": reel.model_dump(), "clips": clips}


class CreateReel(BaseModel):
    name: str | None = None


class ReelOrder(BaseModel):
    clip_ids: list[str]


class AddVideoPaths(BaseModel):
    paths: list[str]


@app.post("/api/reels")
def create_reel(body: CreateReel | None = None) -> dict:
    reel = Reel(
        id="reel_" + uuid.uuid4().hex[:10],
        name=(body.name if body else None) or "Untitled reel",
    )
    storage.save_reel(reel)
    return _reel_detail(reel)


@app.get("/api/reels")
def list_reels() -> list[Reel]:
    return storage.list_reels()


@app.get("/api/reels/{reel_id}")
def get_reel(reel_id: str) -> dict:
    return _reel_detail(_require_reel(reel_id))


@app.post("/api/reels/{reel_id}/build-proxies")
async def build_reel_proxies(reel_id: str) -> dict:
    """Backfill: enqueue background proxy builds for every clip that lacks one
    (e.g. clips added before proxies existed). De-duped and serialized."""
    reel = _require_reel(reel_id)
    for cid in reel.clip_ids:
        _enqueue_proxy(cid)
    pending = sum(
        1
        for cid in reel.clip_ids
        if (p := storage.load_project(cid)) is not None
        and p.width is not None
        and not storage.proxy_path(cid).exists()
    )
    return {"pending": pending}


@app.get("/api/reels/{reel_id}/timeline")
def get_reel_timeline(reel_id: str) -> dict:
    reel = _require_reel(reel_id)
    clips = [
        p for cid in reel.clip_ids if (p := storage.load_project(cid)) is not None
    ]
    return cutlib.reel_timeline(reel, clips)


@app.get("/api/reels/{reel_id}/transcript")
def get_reel_transcript(reel_id: str) -> dict:
    reel = _require_reel(reel_id)
    clips = [
        p for cid in reel.clip_ids if (p := storage.load_project(cid)) is not None
    ]
    return cutlib.reel_transcript(reel, clips)


def _audio_fingerprint(clips: list[Project]) -> list[list]:
    """Identity of the inputs for the cached reel audio: order + each clip's
    audio.wav size & mtime + its trim window. Any add/remove/reorder/
    re-transcribe/split changes it."""
    fp: list[list] = []
    for p in clips:
        st = storage.audio_path(p.id).stat()
        fp.append([p.id, st.st_size, int(st.st_mtime), p.src_in, p.src_out])
    return fp


@app.get("/api/reels/{reel_id}/audio")
def get_reel_audio(reel_id: str, clips: str | None = None) -> FileResponse:
    """One continuous WAV of the reel's clip audio, concatenated in running order.

    With `?clips=id1,id2,…` only those clips (a timeline page) are concatenated —
    each subset is cached under its own key. Rebuilt only when the input
    fingerprint changes; the unified-timeline waveform loads this single file.
    Trimmed clips (phase 21) contribute only their window's slice."""
    reel = _require_reel(reel_id)
    # filter to the requested subset (if any), preserving reel running order
    requested = set(clips.split(",")) if clips else None
    reel_clips = [
        p
        for cid in reel.clip_ids
        if (p := storage.load_project(cid)) is not None
        and (requested is None or cid in requested)
    ]
    if not reel_clips:
        raise HTTPException(status_code=404, detail="reel has no audio")

    parts = [_ensure_audio(p.id) for p in reel_clips]
    windows = [(p.src_in, p.src_out) for p in reel_clips]
    fp = _audio_fingerprint(reel_clips)
    key = (
        ""
        if requested is None
        else hashlib.sha1(",".join(p.id for p in reel_clips).encode()).hexdigest()[:10]
    )
    out = storage.reel_audio_path(reel_id, key)
    meta = storage.reel_audio_meta_path(reel_id, key)

    cached_fp = None
    if out.exists() and meta.exists():
        try:
            cached_fp = json.loads(meta.read_text())
        except Exception:
            cached_fp = None
    if cached_fp != fp or not out.exists():
        ffmpeg_utils.concat_audio(parts, out, windows=windows)
        meta.write_text(json.dumps(fp))

    return FileResponse(out)


@app.get("/api/reels/{reel_id}/peaks")
def get_reel_peaks(reel_id: str, clips: str | None = None) -> dict:
    """Waveform peaks for the reel (or a `?clips=` page subset), concatenated in
    running order with trim windows applied — int8 min/max pairs at 50/s. The
    timeline draws these directly instead of downloading + decoding the WAV
    (phase 22.3). ~2 KB/s of timeline vs ~32 KB/s for the 16 kHz WAV."""
    reel = _require_reel(reel_id)
    requested = set(clips.split(",")) if clips else None
    reel_clips = [
        p
        for cid in reel.clip_ids
        if (p := storage.load_project(cid)) is not None
        and (requested is None or cid in requested)
    ]
    if not reel_clips:
        raise HTTPException(status_code=404, detail="reel has no audio")
    return peaks.reel_peaks([(p, sources.audio_if_available(p.id)) for p in reel_clips])


@app.post("/api/reels/{reel_id}/videos")
async def add_reel_videos(reel_id: str, files: list[UploadFile] = File(...)) -> dict:
    reel = _require_reel(reel_id)
    for f in files:
        clip = _create_clip(f, reel_id=reel_id)
        reel.clip_ids.append(clip.id)
        _enqueue_proxy(clip.id)
    storage.save_reel(reel)
    return _reel_detail(reel)


@app.post("/api/reels/{reel_id}/videos/from-paths")
async def add_reel_videos_from_paths(reel_id: str, body: AddVideoPaths) -> dict:
    """Add videos from existing file paths (creates symlinks, no copying)."""
    reel = _require_reel(reel_id)
    for path in body.paths:
        clip = _create_clip_from_path(path, reel_id=reel_id)
        reel.clip_ids.append(clip.id)
        _enqueue_proxy(clip.id)
    storage.save_reel(reel)
    return _reel_detail(reel)


@app.put("/api/reels/{reel_id}/order")
def reorder_reel(reel_id: str, body: ReelOrder) -> dict:
    reel = _require_reel(reel_id)
    if set(body.clip_ids) != set(reel.clip_ids):
        raise HTTPException(
            status_code=400, detail="order must be a permutation of the reel's clips"
        )
    reel.clip_ids = body.clip_ids
    storage.save_reel(reel)
    return _reel_detail(reel)


@app.delete("/api/reels/{reel_id}/videos/{clip_id}")
def remove_reel_video(reel_id: str, clip_id: str, delete_media: bool = False) -> dict:
    reel = _require_reel(reel_id)
    if clip_id not in reel.clip_ids:
        raise HTTPException(status_code=404, detail="clip not in reel")
    reel.clip_ids = [c for c in reel.clip_ids if c != clip_id]
    overlays.on_clip_removed(reel, clip_id)  # its overlays go with it
    storage.save_reel(reel)
    if delete_media:
        storage.delete_project(clip_id, keep_uploads=_source_shared(clip_id))
    return _reel_detail(reel)


def _source_shared(clip_id: str) -> bool:
    """True when another clip (a split twin or an asset sibling) resolves to the
    same source file — deleting this clip must then keep the upload copy."""
    src = storage.find_source(clip_id)
    if src is None:
        return False
    try:
        target = src.resolve()
    except OSError:
        return False
    for p in storage.list_projects():
        if p.id == clip_id:
            continue
        other = storage.find_source(p.id)
        if other is not None and other.resolve() == target:
            return True
    return False


class ReelRename(BaseModel):
    name: str


@app.put("/api/reels/{reel_id}/name")
def rename_reel(reel_id: str, body: ReelRename) -> dict:
    reel = _require_reel(reel_id)
    reel.name = body.name.strip() or reel.name
    storage.save_reel(reel)
    return _reel_detail(reel)


@app.delete("/api/reels/{reel_id}")
def delete_reel(reel_id: str) -> dict:
    """Delete a project (reel) and all its clips' workspace files. The user's
    external originals are never touched (only symlinks are unlinked)."""
    _require_reel(reel_id)
    storage.delete_reel(reel_id)
    return {"ok": True}


@app.put("/api/reels/{reel_id}/cut-params")
def update_reel_cut_params(reel_id: str, params: CutParams, apply: str = "all") -> dict:
    """Set the reel default. With apply=all, push it to every clip and recompute.

    Per-clip VAD (the cost) runs CONCURRENTLY in a small thread pool — Silero via
    onnxruntime releases the GIL — and repeated thresholds hit the per-clip memo,
    so slider drags stay responsive on multi-clip reels (phase 22.1).
    """
    reel = _require_reel(reel_id)
    reel.default_cut_params = params
    storage.save_reel(reel)
    if apply == "all":
        clips = [
            p for cid in reel.clip_ids if (p := storage.load_project(cid)) is not None
        ]
        if clips:
            apply = sources.skip_missing(lambda c: _apply_cut_params(c, params))
            with ThreadPoolExecutor(max_workers=min(4, len(clips))) as pool:
                list(pool.map(apply, clips))
    return _reel_detail(reel)


class JunctionTransition(BaseModel):
    left_clip_id: str
    enabled: bool


@app.put("/api/reels/{reel_id}/junction-transitions")
def set_junction_transition(reel_id: str, body: JunctionTransition) -> dict:
    """Toggle the auto clip-to-clip transition that follows `left_clip_id`.

    Clip junctions are on by default; disabling adds the left clip to the reel's
    opt-out set (`disabled_junctions`), kept ordered by the running order.
    """
    reel = _require_reel(reel_id)
    if body.left_clip_id not in reel.clip_ids:
        raise HTTPException(status_code=404, detail="clip not in reel")
    disabled = set(reel.disabled_junctions)
    disabled.discard(body.left_clip_id) if body.enabled else disabled.add(
        body.left_clip_id
    )
    reel.disabled_junctions = [c for c in reel.clip_ids if c in disabled]
    storage.save_reel(reel)
    return _reel_detail(reel)


# ---- Split / merge: source-window halves of one clip (phase 21) ----

SPLIT_EDGE_GUARD = 0.25  # s — reject splits this close to the window edge


class SplitRequest(BaseModel):
    t: float  # SOURCE seconds; must lie strictly inside the clip's window


@app.post("/api/projects/{project_id}/split")
def split_clip(project_id: str, body: SplitRequest) -> dict:
    """Split a clip at source time `t` into two windowed halves. The twin shares
    the source/proxy/audio via symlinks (a split costs no re-encode); all word/
    cut data is duplicated as-is — it stays in source time, each half's window
    clamps what's visible. The twin lands right after the original in the reel."""
    project = _require_project(project_id)
    if not project.reel_id:
        raise HTTPException(status_code=400, detail="clip is not part of a reel")
    reel = _require_reel(project.reel_id)
    if project.id not in reel.clip_ids:
        raise HTTPException(status_code=404, detail="clip not in its reel")
    lo, hi = project.window()
    if body.t < lo + SPLIT_EDGE_GUARD or body.t > hi - SPLIT_EDGE_GUARD:
        raise HTTPException(
            status_code=400,
            detail=f"split point must be ≥{SPLIT_EDGE_GUARD}s inside the clip",
        )

    twin = project.model_copy(deep=True)
    twin.id = uuid.uuid4().hex[:12]
    storage.ensure_project_dir(twin.id)
    # share media via symlinks to the RESOLVED targets (no link chains): same
    # source, same extracted audio, same proxy — windows are applied at read time
    src = storage.find_source(project.id)
    if src is not None:
        storage.source_path(twin.id, src.suffix).symlink_to(src.resolve())
    audio = storage.audio_path(project.id)
    if audio.exists():
        storage.audio_path(twin.id).symlink_to(audio.resolve())
    proxy = storage.proxy_path(project.id)
    if proxy.exists():
        storage.proxy_path(twin.id).symlink_to(proxy.resolve())

    base = re.sub(r" [①②]$", "", project.name)
    project.src_out = body.t
    project.name = f"{base} ①"
    twin.src_in = body.t
    twin.name = f"{base} ②"
    storage.save_project(project)
    storage.save_project(twin)

    reel.clip_ids.insert(reel.clip_ids.index(project.id) + 1, twin.id)
    overlays.on_split(reel, project.id, twin.id, body.t)  # overlays from t on: second half
    storage.save_reel(reel)
    return _reel_detail(reel)


class MergeRequest(BaseModel):
    left_id: str  # merge this clip with the one right after it


@app.post("/api/reels/{reel_id}/merge")
def merge_clips(reel_id: str, body: MergeRequest) -> dict:
    """Re-join two adjacent halves of the same source whose windows touch
    (`A.src_out == B.src_in`) — the undo of a split. Edits made on either half
    since the split survive: each half owns its side of the join."""
    reel = _require_reel(reel_id)
    if body.left_id not in reel.clip_ids:
        raise HTTPException(status_code=404, detail="clip not in reel")
    i = reel.clip_ids.index(body.left_id)
    if i + 1 >= len(reel.clip_ids):
        raise HTTPException(status_code=400, detail="no clip after this one")
    left = _require_project(body.left_id)
    right = _require_project(reel.clip_ids[i + 1])
    ls, rs = storage.find_source(left.id), storage.find_source(right.id)
    if ls is None or rs is None or ls.resolve() != rs.resolve():
        raise HTTPException(
            status_code=400, detail="clips are not halves of the same source"
        )
    l_lo, l_hi = left.window()
    r_lo, _r_hi = right.window()
    if abs(l_hi - r_lo) > 1e-3:
        raise HTTPException(
            status_code=400, detail="clips are not adjacent halves (windows don't touch)"
        )

    t = l_hi
    left.cuts = cutlib.merge_split_cuts(left.cuts, right.cuts, t)
    # hand-edit preservation state, each half owning its side of t (the halves
    # may have diverged settings; this state is per-span, so it stays exact and
    # the next recompute moves the whole clip onto the left half's settings)
    left.restored_spans = cutlib.merge_split_spans(
        left.restored_spans, right.restored_spans, t
    )
    left.cut_cover = cutlib.merge_split_spans(
        cutlib.cut_cover(left), cutlib.cut_cover(right), t
    )
    left.auto_history = cutlib.merge_split_history(left, right, t)
    left.segments = cutlib.merge_split_segments(left.segments, right.segments, t)
    left.src_out = right.src_out
    left.name = re.sub(r" [①②]$", "", left.name)
    storage.save_project(left)

    reel.clip_ids.remove(right.id)
    overlays.on_merge(reel, left.id, right.id)  # the right half's overlays come back
    storage.save_reel(reel)
    storage.delete_project(right.id)  # rmtree only unlinks the twin's symlinks
    return _reel_detail(reel)


# ---- Library: named reusable snippets (upload once, drop into any reel) ----

# kinds, search and edits (library.py), the drop folder (dropfolder.py), link
# imports and the overlays on reels (overlays.py, library_api.py)


def _require_asset(asset_id: str) -> LibraryAsset:
    asset = storage.load_asset(asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="asset not found")
    return asset


def _create_library_asset(file: UploadFile) -> LibraryAsset:
    """Copy an upload into the library (a library must survive the original
    moving — unlike reel uploads, which symlink), probe it, thumb it. The
    kind (video, audio, image, gif) comes from the content, see library.py."""
    asset_id = library.new_asset_id()
    storage.ensure_asset_dir(asset_id)
    suffix = Path(file.filename or "").suffix or ".mp4"
    dst = storage.asset_source_path(asset_id, suffix)
    with dst.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        return library.register(asset_id, dst, name=Path(file.filename or asset_id).stem or asset_id)
    except library.MediaError as exc:  # the asset's folder is already removed
        raise HTTPException(status_code=400, detail=f"could not read media: {exc}")


def _asset_reel_refs(asset_id: str) -> list[str]:
    """Names of the reels whose clips reference this asset (dedup'd, ordered)."""
    names: list[str] = []
    for p in storage.list_projects():
        if p.asset_id != asset_id:
            continue
        reel = storage.load_reel(p.reel_id) if p.reel_id else None
        label = reel.name if reel else (p.reel_id or "unknown reel")
        if label not in names:
            names.append(label)
    return names


@app.get("/api/library")
def list_library(
    q: str | None = None,
    kind: AssetKind | None = None,
    tag: str | None = None,
    favorite: bool | None = None,
    sort: Literal["recent", "used", "name", "added"] | None = None,
) -> list[LibraryAsset]:
    """Every asset, oldest first; or those matching `q` (words in the name or
    tags; case, Turkish i forms and accents ignored), `kind`, `tag` (several:
    comma-separated, all must be there) and `favorite`, in `sort` order (see
    `library.query`). New files in the drop folder are picked up first (at
    most every few seconds)."""
    dropfolder.scan_if_due()
    return library.query(q=q, kind=kind, tag=tag, favorite=favorite, sort=sort)


@app.post("/api/library")
async def upload_library_assets(files: list[UploadFile] = File(...)) -> list[LibraryAsset]:
    return [_create_library_asset(f) for f in files]


class AssetRename(BaseModel):
    name: str


@app.put("/api/library/{asset_id}/name")
def rename_library_asset(asset_id: str, body: AssetRename) -> LibraryAsset:
    asset = library.update(asset_id, {"name": body.name})  # PUT /api/library/{id} changes more
    if asset is None:
        raise HTTPException(status_code=404, detail="asset not found")
    return asset


@app.delete("/api/library/{asset_id}")
def delete_library_asset(asset_id: str) -> dict:
    """Refused while any reel still uses the asset (its clips symlink the
    library copy, or an overlay shows it) — the error lists those reels and
    how they use it, so the user can unpick them."""
    _require_asset(asset_id)
    refs = _asset_reel_refs(asset_id)
    over = overlays.reels_using(asset_id)
    if refs or over:
        uses = [f"{n} (as a clip{' and over the video' if n in over else ''})" for n in refs]
        uses += [f"{n} (over the video)" for n in over if n not in refs]
        raise HTTPException(
            status_code=409, detail=f"asset is in use by: {', '.join(uses)}"
        )
    storage.delete_asset(asset_id)
    return {"ok": True}


@app.get("/api/library/{asset_id}/thumb")
def get_asset_thumb(asset_id: str) -> FileResponse:
    _require_asset(asset_id)
    thumb = storage.asset_thumb_path(asset_id)
    if not thumb.exists():
        raise HTTPException(status_code=404, detail="no thumbnail")
    return FileResponse(thumb)


@app.get("/api/library/{asset_id}/media")
def get_asset_media(asset_id: str) -> FileResponse:
    _require_asset(asset_id)
    src = storage.find_asset_source(asset_id)
    if src is None:
        raise HTTPException(status_code=404, detail="asset media missing")
    return FileResponse(src)


class InsertAsset(BaseModel):
    asset_id: str
    index: int | None = None  # position in clip_ids; None → append


@app.post("/api/reels/{reel_id}/assets")
async def insert_reel_asset(reel_id: str, body: InsertAsset) -> dict:
    """Insert a video asset into the reel as a normal clip (source symlinks the
    library copy). No transcription: status `transcribed` with zero segments, so
    the timeline/export flow treats it as ready immediately. The clip starts
    as the asset's default trim, and the asset counts one more use."""
    reel = _require_reel(reel_id)
    asset = _require_asset(body.asset_id)
    if asset.kind != AssetKind.video:
        raise HTTPException(
            status_code=400, detail="only video assets insert as clips (audio → overlays)"
        )
    src = storage.find_asset_source(asset.id)
    if src is None:
        raise HTTPException(status_code=404, detail="asset media missing")

    clip = _create_clip_from_path(str(src), reel_id=reel_id)
    clip.name = asset.name
    clip.asset_id = asset.id
    clip.status = ProjectStatus.transcribed
    clip.src_in, clip.src_out = asset.trim_in, asset.trim_out
    storage.save_project(clip)

    # Eager audio extraction (it's a tiny file): the reel-audio concat stats every
    # clip's audio.wav up front, so it must exist the moment the clip is in the
    # reel. Sources without an audio stream get an equal-length silent WAV.
    try:
        _ensure_audio(clip.id)
    except (ffmpeg_utils.FFmpegError, HTTPException):
        ffmpeg_utils.silent_audio(storage.audio_path(clip.id), clip.duration or 1.0)

    idx = len(reel.clip_ids) if body.index is None else max(0, min(body.index, len(reel.clip_ids)))
    reel.clip_ids.insert(idx, clip.id)
    storage.save_reel(reel)
    _enqueue_proxy(clip.id)
    library.mark_used(asset.id)
    return _reel_detail(reel)


app.include_router(library_api.router)  # tags, drop folder, link import, asset edits, overlays


@app.get("/api/projects/{project_id}")
def get_project(project_id: str) -> Project:
    project = _require_project(project_id)
    project.proxy_ready = storage.proxy_path(project_id).exists()
    return project


@app.get("/api/projects/{project_id}/video")
def get_video(project_id: str) -> FileResponse:
    _require_project(project_id)
    return FileResponse(sources.require(project_id))


@app.get("/api/projects/{project_id}/proxy")
def get_proxy(project_id: str) -> FileResponse:
    """Serve the lightweight playback proxy if built, else fall back to the
    original source so the player always has something to show."""
    _require_project(project_id)
    proxy = storage.proxy_path(project_id)
    if proxy.exists():
        return FileResponse(proxy)
    return FileResponse(sources.require(project_id))


@app.get("/api/projects/{project_id}/audio")
def get_audio(project_id: str) -> FileResponse:
    _require_project(project_id)
    path = storage.audio_path(project_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="audio not extracted yet")
    return FileResponse(path)


def _ensure_audio(project_id: str) -> Path:
    # extracted once even when several requests (and the pipeline) ask at
    # the same time; a clear 409 when the source's drive is unplugged
    return sources.ensure_audio(project_id)


@app.get("/api/projects/{project_id}/cuts")
def get_cuts(project_id: str) -> dict:
    return cutlib.cuts_payload(_require_project(project_id))


VAD_CACHE_MAX = 8  # thresholds memoized per clip (slider back-and-forth is free)


def _speech_regions_cached(
    project: Project, audio: Path, threshold: float
) -> list[tuple[float, float]]:
    """Silero VAD memoized per threshold on the Project (phase 22.1) — re-runs
    only for thresholds never seen before; oldest entries evicted past the cap."""
    key = f"{threshold:.4f}"
    cache = project.speech_regions_cache
    regions = cache.get(key)
    if regions is None:
        regions = vad.detect_speech(audio, threshold)
        cache[key] = regions
        while len(cache) > VAD_CACHE_MAX:
            cache.pop(next(iter(cache)))
    return regions


def _apply_cut_params(project: Project, params: CutParams, reset: bool = False) -> None:
    """Set cut params on a clip and recompute its auto-cuts, keeping every hand
    edit (resized/moved/added cuts, deleted or shrunk auto cuts) — see
    `cuts.reconcile_cuts`. `reset=True` drops those edits instead.

    VAD speech is the keep-signal; runs only for unseen thresholds (memoized).
    The clip's sound measurements tell quiet long gaps (dead air) from b-roll
    and keep the trimming of the clip's ends off speech the detector missed.
    A clip that is silent by nature (`Project.no_sound`) has neither: it gets
    no automatic cuts.
    """
    audio = _ensure_audio(project.id)
    if project.no_sound is None and not project.segments and not project.asset_id:
        project.no_sound = sources.no_sound(project, audio)  # not processed yet, or words never found

    if project.no_sound is not None:
        project.speech_regions, project.speech_threshold = [], params.vad_threshold
    elif not project.speech_regions or project.speech_threshold != params.vad_threshold:
        project.speech_regions = _speech_regions_cached(
            project, audio, params.vad_threshold
        )
        project.speech_threshold = params.vad_threshold

    wants_meter = (params.cut_dead_air or params.trim_edges) and not project.asset_id and not project.no_sound
    meter = deadair.meter_for(audio) if wants_meter else None
    gaps = cutlib.recompute_auto(project, project.speech_regions, params, meter)
    # reconcile against the OLD silences/cut_params before they're replaced
    cutlib.reconcile_cuts(project, gaps, params, reset=reset)
    storage.save_project(project)


@app.put("/api/projects/{project_id}/cut-params")
def update_cut_params(project_id: str, params: CutParams) -> dict:
    project = _require_project(project_id)
    _apply_cut_params(project, params)
    return cutlib.cuts_payload(project)


@app.post("/api/projects/{project_id}/cuts/reset")
def reset_cuts(project_id: str) -> dict:
    """Back to purely automatic cuts for this clip under its current settings:
    user cuts and restored (un-cut) regions are dropped. Removed words are
    transcript edits, not cuts — they stay."""
    project = _require_project(project_id)
    _apply_cut_params(project, project.cut_params, reset=True)
    return cutlib.cuts_payload(project)


@app.post("/api/reels/{reel_id}/cuts/reset")
def reset_reel_cuts(reel_id: str) -> dict:
    """`reset_cuts` for every clip of the reel, each under its own settings."""
    reel = _require_reel(reel_id)
    clips = [p for cid in reel.clip_ids if (p := storage.load_project(cid)) is not None]
    if clips:
        reset = sources.skip_missing(lambda c: _apply_cut_params(c, c.cut_params, reset=True))
        with ThreadPoolExecutor(max_workers=min(4, len(clips))) as pool:
            list(pool.map(reset, clips))
    return _reel_detail(reel)


@app.put("/api/projects/{project_id}/cuts")
def replace_cuts(project_id: str, regions: list[CutRegion]) -> dict:
    """Store the full cut list as sent (edits and undo both re-send it whole).
    Nothing is classified here: the next settings recompute tells untouched
    automatic cuts from hand edits by comparing against its stored state."""
    project = _require_project(project_id)
    project.cuts = regions
    storage.save_project(project)
    return cutlib.cuts_payload(project)


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name) or "kitcut"


@app.get("/api/projects/{project_id}/export/fcpxml")
def export_fcpxml(project_id: str) -> Response:
    project = _require_project(project_id)
    src = storage.find_source(project_id)
    if src is None:
        raise HTTPException(status_code=404, detail="source not found")
    sources.check_exportable(project, src)
    xml = fcpxml.build_fcpxml(project, src)
    return Response(
        content=xml,
        media_type="application/xml",
        headers=downloads.attachment(f"{_safe_name(project.name)}.fcpxml"),
    )


@app.get("/api/reels/{reel_id}/export/fcpxml")
def export_reel_fcpxml(reel_id: str, transitions: bool = True) -> Response:
    reel = _require_reel(reel_id)
    clips: list[tuple[Project, Path]] = []
    for cid in reel.clip_ids:
        p = storage.load_project(cid)
        if p is None:
            continue
        src = storage.find_source(cid)
        if src is None:
            raise HTTPException(status_code=404, detail=f"source missing for clip {cid}")
        sources.check_exportable(p, src)
        clips.append((p, src))
    if not clips:
        raise HTTPException(status_code=400, detail="reel has no videos to export")
    xml = fcpxml.build_reel_fcpxml(reel, clips, transitions=transitions)
    return Response(
        content=xml,
        media_type="application/xml",
        headers=downloads.attachment(f"{_safe_name(reel.name)}.fcpxml"),
    )


class RemovedWords(BaseModel):
    removed: list[tuple[int, int]]  # (segment_id, word_index) pairs


@app.put("/api/projects/{project_id}/removed-words")
def set_removed_words(project_id: str, body: RemovedWords) -> dict:
    project = _require_project(project_id)
    removed = {(s, i) for s, i in body.removed}
    for seg in project.segments:
        for idx, word in enumerate(seg.words):
            word.removed = (seg.id, idx) in removed
    storage.save_project(project)
    return cutlib.cuts_payload(project)


class HiddenWords(BaseModel):
    hidden: list[tuple[int, int]]  # (segment_id, word_index) pairs


@app.put("/api/projects/{project_id}/hidden-words")
def set_hidden_words(project_id: str, body: HiddenWords) -> dict:
    """Mark words as transcript-only removed: dropped from the transcript and
    subtitles, but the footage is kept (unlike `removed-words`, which cuts the
    video). Leaves cuts/kept untouched, so the reel timeline is unaffected."""
    project = _require_project(project_id)
    hidden = {(s, i) for s, i in body.hidden}
    for seg in project.segments:
        for idx, word in enumerate(seg.words):
            word.hidden = (seg.id, idx) in hidden
    storage.save_project(project)
    return cutlib.cuts_payload(project)


class WordTextEdit(BaseModel):
    segment_id: int
    word_index: int
    text: str


@app.put("/api/projects/{project_id}/word-text")
def edit_word_text(project_id: str, body: WordTextEdit) -> dict:
    project = _require_project(project_id)
    seg = next((s for s in project.segments if s.id == body.segment_id), None)
    if seg is None or not (0 <= body.word_index < len(seg.words)):
        raise HTTPException(status_code=404, detail="word not found")
    seg.words[body.word_index].text = body.text
    seg.text = "".join(w.text for w in seg.words).strip()
    storage.save_project(project)
    return {"ok": True, "segment_id": seg.id, "text": seg.text}


# ---- Auto clean-up: repeated takes, false starts, fillers (see autoclean.py) ----

_autoclean_jobs: dict[str, str] = {}  # reel_id -> latest analysis job id


class AutocleanStart(BaseModel):
    use_llm: bool = True  # False: only the filler/repeat lexicon, no Claude call
    auto_apply: bool = False  # apply "all" (unflagged, ≥ min_confidence) right after
    min_confidence: float = autoclean.DEFAULT_MIN_CONFIDENCE


class AutocleanSelection(BaseModel):
    ids: list[str] | Literal["all"]
    min_confidence: float = autoclean.DEFAULT_MIN_CONFIDENCE  # used with "all"


@app.post("/api/reels/{reel_id}/autoclean")
async def start_autoclean(reel_id: str, body: AutocleanStart | None = None) -> dict:
    """Analyse the reel in a background job and store suggestions. Clips are
    not changed unless `auto_apply` is set (then the job applies every
    unflagged suggestion ≥ min_confidence, like apply "all"). A second
    request while one runs returns the running job."""
    _require_reel(reel_id)
    running = jobs.get(_autoclean_jobs.get(reel_id, ""))
    if running is not None and running.state.value in ("pending", "running"):
        return {"job_id": running.id, "already_running": True}
    opts = body or AutocleanStart()
    job = jobs.create("autoclean")
    _autoclean_jobs[reel_id] = job.id
    work = autoclean.make_work(
        reel_id,
        use_llm=opts.use_llm,
        auto_apply=opts.auto_apply,
        min_confidence=opts.min_confidence,
    )
    asyncio.create_task(jobs.run(job, work))
    return {"job_id": job.id}


@app.get("/api/reels/{reel_id}/autoclean")
def get_autoclean(reel_id: str, refresh: bool = False) -> dict:
    """Stored suggestions (None before the first analysis; `result.counts`
    has per-status counts), Claude's status and the latest analysis job."""
    _require_reel(reel_id)
    job = jobs.get(_autoclean_jobs.get(reel_id, ""))
    return {
        "result": autoclean.load_result(reel_id),
        "llm": llm.status(refresh=refresh),
        "job": job.snapshot() if job is not None else None,
    }


@app.post("/api/reels/{reel_id}/autoclean/apply")
def apply_autoclean(reel_id: str, body: AutocleanSelection) -> dict:
    """Mark the chosen suggestions' words removed (added to each clip's removed
    set; nothing is un-removed) and return the updated reel detail."""
    reel = _require_reel(reel_id)
    try:
        outcome = autoclean.apply_suggestions(reel_id, body.ids, body.min_confidence)
    except KeyError:
        raise HTTPException(status_code=404, detail="no autoclean result for this reel")
    return {**_reel_detail(reel), "autoclean": outcome}


@app.post("/api/reels/{reel_id}/autoclean/revert")
def revert_autoclean(reel_id: str, body: AutocleanSelection) -> dict:
    """Undo applied suggestions ("all": every applied one): restore the words
    each one removed (unless another applied suggestion still removes them)
    and set them back to "suggested". Returns the updated reel detail."""
    reel = _require_reel(reel_id)
    try:
        outcome = autoclean.revert_suggestions(reel_id, body.ids)
    except KeyError:
        raise HTTPException(status_code=404, detail="no autoclean result for this reel")
    return {**_reel_detail(reel), "autoclean": outcome}


@app.post("/api/reels/{reel_id}/autoclean/reject")
def reject_autoclean(reel_id: str, body: AutocleanSelection) -> dict:
    """Mark suggestions rejected ("all": every one still suggested)."""
    _require_reel(reel_id)
    try:
        outcome = autoclean.reject_suggestions(reel_id, body.ids)
    except KeyError:
        raise HTTPException(status_code=404, detail="no autoclean result for this reel")
    return {"result": autoclean.load_result(reel_id), "autoclean": outcome}


app.include_router(proofread_api.router)  # proofreading + glossary


class TranscribeRequest(BaseModel):
    model_size: str = DEFAULT_MODEL
    language: str | None = None  # None = auto-detect (tr/en)


# One speech-recognition run at a time, whoever asks (the per-clip transcribe
# job or a reel's processing pipeline): the model is large, and two runs side
# by side only slow each other down.
_ASR_LOCK = threading.Lock()


def transcribe_clip(
    project_id: str,
    model_size: str,
    language: str | None,
    progress: Callable[[float, str], None],
    is_cancelled: Callable[[], bool],
    initial_prompt: str | None = None,
) -> dict:
    """Transcribe one clip and detect its speech, saving both on the clip.

    Shared by the per-clip transcribe job (`_transcribe_work`) and the reel
    pipeline (`pipeline.py`). On failure the clip is left with status `error`
    and the message, and the exception propagates. `initial_prompt` goes to
    the recogniser (see `transcribe.transcribe`)."""

    def check() -> None:
        if is_cancelled():
            raise RuntimeError("transcription cancelled")

    check()
    project = _require_project(project_id)
    project.status = ProjectStatus.extracting
    project.error = None
    storage.save_project(project)
    try:
        check()
        progress(0.02, "extracting audio")
        # reuses a fresh extraction (the pipeline extracts the next clips while
        # this one is transcribing); audio depends only on the source
        audio = sources.ensure_audio(project_id, fresh=True)
        check()

        project.no_sound = sources.no_sound(project, audio)
        if project.no_sound is not None:
            # silent by nature: nothing for the recogniser (which would only
            # make words up in the silence) and no speech to detect
            if not storage.project_json_path(project_id).exists():
                return {"removed": True}
            project.segments, project.language = [], None
            project.aligned, project.align_error = False, None
            project.speech_regions = []
            project.speech_threshold = project.cut_params.vad_threshold
            project.status = ProjectStatus.transcribed
            project.transcribed_at = time.time()
            storage.save_project(project)
            return {"language": None, "segments": 0, "no_sound": project.no_sound}

        project.status = ProjectStatus.transcribing
        storage.save_project(project)

        if not _ASR_LOCK.acquire(blocking=False):
            progress(0.03, "waiting for another transcription to finish")
            _ASR_LOCK.acquire()
        try:
            check()
            result = transcribe(
                audio,
                model_size=model_size,
                language=language,
                progress=progress,
                initial_prompt=initial_prompt,
            )
        finally:
            _ASR_LOCK.release()
        check()

        if not storage.project_json_path(project_id).exists():
            # the clip was deleted while the recogniser ran: saving now would
            # bring back an orphan copy of it
            return {"removed": True}
        project.segments = result["segments"]
        project.language = result["language"]
        project.aligned = result.get("aligned", False)
        project.align_error = result.get("align_error")
        progress(0.98, "detecting speech (VAD)")
        project.speech_regions = _speech_regions_cached(
            project, audio, project.cut_params.vad_threshold
        )
        project.speech_threshold = project.cut_params.vad_threshold
        project.status = ProjectStatus.transcribed
        project.transcribed_at = time.time()
        storage.save_project(project)
        return {
            "language": result["language"],
            "segments": len(result["segments"]),
        }
    except Exception as exc:
        if storage.project_json_path(project_id).exists():
            project.status = ProjectStatus.error
            project.error = str(exc)
            storage.save_project(project)
        raise


def _transcribe_work(project_id: str, model_size: str, language: str | None):
    def work(progress, is_cancelled):
        return transcribe_clip(project_id, model_size, language, progress, is_cancelled)

    return work


@app.post("/api/projects/{project_id}/transcribe")
async def start_transcribe(project_id: str, req: TranscribeRequest) -> dict:
    _require_project(project_id)
    job = jobs.create("transcribe")
    asyncio.create_task(
        jobs.run(job, _transcribe_work(project_id, req.model_size, req.language))
    )
    return {"job_id": job.id}


_audio_fresh = sources.audio_fresh  # (moved; kept for callers of the old name)


_prepare_inflight: set[str] = set()


@app.post("/api/projects/{project_id}/prepare-audio")
async def prepare_audio(project_id: str) -> dict:
    """Prefetch: extract a clip's 16 kHz WAV in the background so "transcribe
    all" overlaps clip N+1's extraction with clip N's ASR (extraction is
    ffmpeg-cheap; ASR is the bottleneck — never two ASR jobs at once)."""
    _require_project(project_id)
    src = storage.find_source(project_id)
    if src is None:
        raise HTTPException(status_code=404, detail="source not found")
    audio = storage.audio_path(project_id)
    if _audio_fresh(audio, src) or project_id in _prepare_inflight:
        return {"ready": _audio_fresh(audio, src)}

    _prepare_inflight.add(project_id)

    async def run() -> None:
        try:
            await asyncio.to_thread(sources.ensure_audio, project_id, True)
        except Exception as exc:  # noqa: BLE001 - prefetch is best-effort
            print(f"prepare-audio failed for {project_id}: {exc}")
        finally:
            _prepare_inflight.discard(project_id)

    asyncio.create_task(run())
    return {"ready": False}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    """Cancel a job."""
    if not jobs.cancel(job_id):
        raise HTTPException(status_code=404, detail="job not found")
    return {"cancelled": True}


@app.post("/api/projects/{project_id}/reset-transcription")
def reset_transcription(project_id: str) -> Project:
    """Reset transcription artifacts but keep the source video file."""
    project = _require_project(project_id)
    project_path = storage.project_dir(project_id)

    if project_path.exists():
        # Delete extracted audio and other non-source artifacts
        for f in project_path.glob("*"):
            if not (f.name.startswith("source") or f.name.startswith("proxy")):
                if f.is_file():
                    f.unlink()
                elif f.is_dir():
                    shutil.rmtree(f)

    # Reset project to untranscribed state
    project.status = ProjectStatus.created
    project.segments = []
    project.language = None
    project.transcribed_at = None
    storage.save_project(project)
    return project


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job.snapshot()


@app.websocket("/ws/jobs/{job_id}")
async def ws_job(ws: WebSocket, job_id: str) -> None:
    await ws.accept()
    job = jobs.get(job_id)
    if job is None:
        await ws.send_json({"error": "job not found"})
        await ws.close()
        return

    # every socket has its own subscription (two tabs, or a tab that
    # reconnects, all get the events); taken before the first snapshot so
    # nothing falls between the two
    events = job.subscribe()
    try:
        await ws.send_json(job.snapshot())
        if job.state.value in ("done", "error"):
            return
        while True:
            event = await events.get()
            await ws.send_json(event)
            if event.get("state") in ("done", "error"):
                break
    except (WebSocketDisconnect, RuntimeError):
        return  # the client went away
    finally:
        job.unsubscribe(events)
        try:
            await ws.close()
        except RuntimeError:
            pass  # already closed by the client


# ---- folder ingest, reel processing pipeline, and the built web UI ----
app.include_router(ingest.router)
app.include_router(pipeline.router)
app.include_router(plan_api.router)  # the edit plan, its sound, exports
app.include_router(shorts_api.router)  # short vertical clips of the best moments
webui.install(app)  # serves frontend/dist when built (one-server mode)
