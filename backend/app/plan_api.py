"""HTTP endpoints of a reel's edit plan (see `planning`).

    GET  /api/reels/{id}/plan                    the plan for the interface: pieces, cuts, what to check
    PUT  /api/reels/{id}/plan/settings           {feel?, breaths?}                         -> the new plan
    PUT  /api/reels/{id}/plan/seams              {key, pause?, left_frames?, right_frames?, breaths?}
                                                 or {key, reset: true}                     -> the new plan
    GET  /api/reels/{id}/plan/seams/explain?key= why the planner put one cut where it is
    GET  /api/reels/{id}/plan/overlays           the overlays on the finished video's timeline (small: after
                                                 one was placed or changed the cut itself is the same)
    GET  /api/reels/{id}/plan/audio?v=<tag>&q=   the finished sound (16-bit WAV; byte ranges)
    POST /api/reels/{id}/export/final-cut        {sound?, transitions?, subtitles?} -> background job; subtitles:
                                                 "auto" (default), a subtitle language, or null for no titles
    POST /api/reels/{id}/export/video            {quality?, codec?, burn_subtitles?} -> background job that
                                                 renders the finished video file (POST /api/jobs/{job}/cancel
                                                 stops it)
    GET  /api/reels/{id}/export                  the latest Final Cut export and the latest video render,
                                                 each with its result
    POST /api/reveal                             {path}: show an exported file in the file manager
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import planning, sources, storage
from .engine import planner
from .jobs import jobs

router = APIRouter()

_export_jobs: dict[str, str] = {}  # reel_id -> latest Final Cut export job id
_video_jobs: dict[str, str] = {}  # reel_id -> latest video render job id


def _plan(reel_id: str, **kwargs) -> planning.ReelPlan:
    try:
        return planning.build(reel_id, **kwargs)
    except KeyError:
        raise HTTPException(status_code=404, detail="reel not found") from None
    except planning.PlanError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


def _payload(reel_id: str) -> dict:
    rp = _plan(reel_id)
    body = planning.payload(rp)
    full = planning.full_sound_possible(rp.clips)
    quality = "full" if full else "draft"
    body["sound"] = {
        # the address names the edit and the quality, so one address is always
        # the same bytes: byte ranges of it fit together whatever happens meanwhile
        "url": f"/api/reels/{reel_id}/plan/audio?v={rp.tag}&q={quality}",
        # "full": the finished sound itself; "draft": low-quality sound from the
        # analysis files, because an original's drive is not connected
        "quality": quality,
        "sample_rate": planning.SOUND_SR if full else planning.DRAFT_SR,
    }
    if full:
        planning.warm_sound(rp)
    return body


@router.get("/api/reels/{reel_id}/plan")
def get_plan(reel_id: str) -> dict:
    return _payload(reel_id)


@router.get("/api/reels/{reel_id}/plan/overlays")
def get_plan_overlays(reel_id: str) -> dict:
    """Where the reel's overlays lie in the finished video (`planning.overlay_rows`).
    `tag` is the plan they were placed on: when it differs from the plan the
    caller holds, the cut has changed too and the whole plan is loaded again."""
    rp = _plan(reel_id)
    return {"tag": rp.tag, "overlays": planning.overlay_rows(rp)}


class SettingsBody(BaseModel):
    feel: Literal["tight", "balanced", "natural"] | None = None
    breaths: Literal["remove", "keep"] | None = None


@router.put("/api/reels/{reel_id}/plan/settings")
def put_settings(reel_id: str, body: SettingsBody) -> dict:
    try:
        planning.update_settings(reel_id, body.model_dump(exclude_none=True))
    except KeyError:
        raise HTTPException(status_code=404, detail="reel not found") from None
    return _payload(reel_id)


class SeamBody(BaseModel):
    key: str
    reset: bool = False  # forget every adjustment of this cut
    pause: float | None = None  # seconds of pause to leave at this cut
    left_frames: int | None = None  # move the end of the part before the cut (+ later, - earlier)
    right_frames: int | None = None  # move the start of the part after the cut (+ later, - earlier)
    breaths: Literal["keep", "remove"] | None = None


@router.put("/api/reels/{reel_id}/plan/seams")
def put_seam(reel_id: str, body: SeamBody) -> dict:
    """Change how one cut is made. Fields left out keep their stored value;
    send `pause: null` explicitly to go back to the automatic pause."""
    rp = _plan(reel_id)
    if body.key not in {m.key for m in rp.plan.seams} and body.key not in rp.reel.seam_adjust:
        raise HTTPException(status_code=404, detail="no such cut in this video")
    changes = None if body.reset else {k: getattr(body, k) for k in body.model_fields_set - {"key", "reset"}}
    try:
        planning.adjust_seam(reel_id, body.key, changes)
    except planning.PlanError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return _payload(reel_id)


@router.get("/api/reels/{reel_id}/plan/seams/explain")
def explain_seam(reel_id: str, key: str) -> dict:
    """What the planner saw at one cut inside a clip and why it put the cut
    where it is (for looking into a cut that sounds wrong)."""
    rp = _plan(reel_id)
    seam = next((m for m in rp.plan.seams if m.key == key), None)
    if seam is None:
        raise HTTPException(status_code=404, detail="no such cut in this video")
    if seam.kind == "junction":
        raise HTTPException(status_code=400, detail="the join between two clips has no cut to explain")
    clip = next(p for p in rp.clips if p.id == rp.plan.segments[seam.left].clip_id)
    feats, samples = planning.clip_features(storage.audio_path(clip.id))
    grid = rp.grids[clip.id]
    out = planner.explain_seam(clip, feats, rp.plan.params, key, fd=grid.fd, seq_fd=tuple(rp.plan.seq_fd),
                               n_frames=grid.n_frames, audio=samples, adjust=rp.adjust)
    return json.loads(json.dumps(out, default=_plain))


def _plain(x):
    """numpy numbers and other odd values as plain JSON."""
    for kind in (float, int, str):
        try:
            return kind(x)
        except (TypeError, ValueError):
            continue
    return repr(x)


def _whole(first: bytes, rest):
    """`first`, then `rest`; closes `rest` when the answer is abandoned."""
    try:
        yield first
        yield from rest
    finally:
        rest.close()


@router.get("/api/reels/{reel_id}/plan/audio")
def plan_audio(reel_id: str, request: Request, v: str | None = None,
               q: Literal["full", "draft"] | None = None) -> StreamingResponse:
    """The finished sound of the reel as a WAV file. It is rendered while it
    is sent, so any byte range starts at once (`Range: bytes=...`). `v` is the
    plan's tag and `q` the quality the plan announced: when the edit has
    changed since, or the full sound can no longer be made (an original's
    drive was unplugged), the answer is 409 and the caller loads the plan
    again. Without `q` the best quality available is sent."""
    rp = _plan(reel_id)
    if v is not None and v != rp.tag:
        raise HTTPException(status_code=409, detail="the edit has changed: load the plan again")
    if not rp.plan.segments:
        raise HTTPException(status_code=404, detail="nothing to play yet")
    if q == "full" and not planning.full_sound_possible(rp.clips):
        raise HTTPException(status_code=409, detail="an original cannot be read any more: load the plan again")
    sound = planning.open_sound(rp, draft=None if q is None else q == "draft")
    size = planning.sound_size(rp.plan, sound.sr)
    try:
        rng = planning.parse_range(request.headers.get("range"), size)
    except ValueError:
        sound.close()
        raise HTTPException(status_code=416, detail="range not satisfiable",
                            headers={"Content-Range": f"bytes */{size}"}) from None
    start, stop = rng if rng is not None else (0, size)
    stream = planning.sound_stream(rp.plan, sound, start, stop)
    try:
        # the first piece now: a clip whose sound cannot be read is then an
        # error answer, not a stream that breaks off
        first = next(stream, b"")
    except sources.SourceError:
        raise
    except planning.PlanError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(stop - start),
        "Cache-Control": "no-store",
    }
    if rng is not None:
        headers["Content-Range"] = f"bytes {start}-{stop - 1}/{size}"
    return StreamingResponse(_whole(first, stream), status_code=206 if rng is not None else 200,
                             media_type="audio/wav", headers=headers)


# ---- export ---------------------------------------------------------------------------


class FinalCutExport(BaseModel):
    sound: Literal["rendered", "clips"] = "rendered"
    transitions: bool = True
    # the titles: "auto", a subtitle language of the reel, or None for none (`planning.export_final_cut`)
    subtitles: str | None = planning.TITLES_AUTO


def _export_job(reel_id: str):
    return jobs.get(_export_jobs.get(reel_id, ""))


def _job_body(job) -> dict | None:
    if job is None:
        return None
    body = job.snapshot()
    body["result"] = job.result if job.state.value == "done" else None
    # it ended because it was asked to stop (its `error` then only says so)
    body["cancelled"] = bool(job.cancel_requested and job.state.value == "error")
    return body


@router.post("/api/reels/{reel_id}/export/final-cut")
async def export_final_cut(reel_id: str, body: FinalCutExport | None = None) -> dict:
    """Write the reel as a Final Cut project (and, with sound "rendered", its
    finished soundtrack) into the reel's export folder, in a background job.
    A second request while one runs returns the running job (once its title
    language has been checked: one the reel has no subtitles in is refused
    either way)."""
    if storage.load_reel(reel_id) is None:
        raise HTTPException(status_code=404, detail="reel not found")
    opts = body or FinalCutExport()
    try:
        planning.check_title_language(reel_id, opts.subtitles)
    except planning.PlanError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    running = _export_job(reel_id)
    if running is not None and running.state.value in ("pending", "running"):
        return {"job_id": running.id, "already_running": True}
    job = jobs.create("export")
    _export_jobs[reel_id] = job.id

    def work(progress, is_cancelled):
        try:
            return planning.export_final_cut(reel_id, sound=opts.sound, transitions=opts.transitions,
                                             subtitles=opts.subtitles, progress=progress)
        except HTTPException as exc:  # (a missing original: its message is for the user, its status is not)
            raise planning.PlanError(str(exc.detail)) from None

    asyncio.create_task(jobs.run(job, work))
    return {"job_id": job.id}


class VideoExport(BaseModel):
    quality: Literal["draft", "good", "high"] = "high"
    codec: Literal["h264", "hevc"] = "h264"
    burn_subtitles: str | None = None  # a subtitle language of the reel to draw into the picture


def _video_job(reel_id: str):
    return jobs.get(_video_jobs.get(reel_id, ""))


@router.post("/api/reels/{reel_id}/export/video")
async def export_video(reel_id: str, body: VideoExport | None = None) -> dict:
    """Render the reel as a finished video file (picture as planned, the
    finished soundtrack, its overlays) into the reel's export folder, in a
    background job; `POST /api/jobs/{job}/cancel` stops it. A second request
    while one runs returns the running job."""
    if storage.load_reel(reel_id) is None:
        raise HTTPException(status_code=404, detail="reel not found")
    running = _video_job(reel_id)
    if running is not None and running.state.value in ("pending", "running"):
        return {"job_id": running.id, "already_running": True}
    opts = body or VideoExport()
    job = jobs.create("render")
    _video_jobs[reel_id] = job.id

    def work(progress, is_cancelled):
        try:
            return planning.export_video(reel_id, quality=opts.quality, codec=opts.codec,
                                         burn_subtitles=opts.burn_subtitles,
                                         progress=progress, is_cancelled=is_cancelled)
        except HTTPException as exc:  # (a missing original: its message is for the user, its status is not)
            raise planning.PlanError(str(exc.detail)) from None

    asyncio.create_task(jobs.run(job, work))
    return {"job_id": job.id}


@router.get("/api/reels/{reel_id}/export")
def get_export(reel_id: str) -> dict:
    """The latest Final Cut export job of this reel (`job`) and its latest
    video render (`video`), each None before the first and each with its
    result, and where exports go."""
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise HTTPException(status_code=404, detail="reel not found")
    return {"job": _job_body(_export_job(reel_id)), "video": _job_body(_video_job(reel_id)),
            "folder": str(planning.export_folder(reel))}


class Reveal(BaseModel):
    path: str


@router.post("/api/reveal")
def reveal(body: Reveal) -> dict:
    """Show an exported file or folder in the file manager. Only paths inside
    the export folder are accepted."""
    root = planning.export_root().resolve()
    path = Path(body.path).resolve()
    if path != root and root not in path.parents:
        raise HTTPException(status_code=400, detail="not an exported file")
    if not path.exists():
        raise HTTPException(status_code=404, detail="file not found")
    if sys.platform == "darwin":
        cmd = ["open", "-R", str(path)]
    else:
        opener = shutil.which("xdg-open")
        if opener is None:
            return {"opened": False, "path": str(path)}
        cmd = [opener, str(path if path.is_dir() else path.parent)]
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return {"opened": False, "path": str(path)}
    return {"opened": True, "path": str(path)}
