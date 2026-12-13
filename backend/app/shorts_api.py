"""HTTP endpoints of a reel's shorts (see `shorts`).

    GET    /api/reels/{id}/shorts                 settings, the shorts in playing order (with where each one
                                                  lies in the finished video now, its words, whether it is
                                                  hidden and why, its last render), the last proposal, the
                                                  latest proposal and render jobs, Claude's status
    PUT    /api/reels/{id}/shorts/settings        {min_s?, max_s?, count?}   (count null: automatic)
    POST   /api/reels/{id}/shorts/propose         -> background job: Claude proposes moments
    POST   /api/reels/{id}/shorts                 {start, end, title?, hook?, crop_x?, subtitles?, language?}
                                                  a short made by hand (finished-video seconds)
    PUT    /api/reels/{id}/shorts/{short_id}      {title?, hook?, start?, end?, crop_x?, subtitles?, language?}
    DELETE /api/reels/{id}/shorts/{short_id}
    POST   /api/reels/{id}/shorts/{short_id}/render   {quality?, width?, height?} -> background job
    POST   /api/reels/{id}/shorts/render          {ids?, only_stale?, quality?, width?, height?} -> background
                                                  job: the shorts that are not hidden, one after the other
                                                  (all, the ones in `ids`, or only those not up to date)

`POST /api/jobs/{job}/cancel` stops a proposal or a render. One render job
runs at a time per reel; asking for another while one runs returns the
running one (`already_running`), as does a second proposal request.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from . import llm, planning, shorts, sources, storage
from .jobs import jobs

# (startup: what a render that was killed left in the shorts folders goes)
router = APIRouter(on_startup=[shorts.clear_leftovers])

_propose_jobs: dict[str, str] = {}  # reel_id -> latest proposal job id
_render_jobs: dict[str, str] = {}  # reel_id -> latest render job id (one short or all)


def _require_reel(reel_id: str):
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise HTTPException(status_code=404, detail="reel not found")
    return reel


def _job_body(job) -> dict | None:
    if job is None:
        return None
    body = job.snapshot()
    body["result"] = job.result if job.state.value == "done" else None
    # it ended because it was asked to stop (its `error` then only says so)
    body["cancelled"] = bool(job.cancel_requested and job.state.value == "error")
    return body


def _running(table: dict[str, str], reel_id: str):
    job = jobs.get(table.get(reel_id, ""))
    return job if job is not None and job.state.value in ("pending", "running") else None


def _call(fn, *args, **kwargs):
    """Run a `shorts` function, its errors as HTTP answers."""
    try:
        return fn(*args, **kwargs)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0]) if exc.args else "not found") from None
    except shorts.ShortsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except planning.PlanError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


def _payload(reel_id: str, refresh: bool = False) -> dict:
    body = _call(shorts.payload, reel_id)
    body["propose_job"] = _job_body(jobs.get(_propose_jobs.get(reel_id, "")))
    body["render_job"] = _job_body(jobs.get(_render_jobs.get(reel_id, "")))
    body["llm"] = llm.status(refresh=refresh)
    return body


@router.get("/api/reels/{reel_id}/shorts")
def get_shorts(reel_id: str, refresh: bool = False) -> dict:
    _require_reel(reel_id)
    return _payload(reel_id, refresh)


class SettingsBody(BaseModel):
    min_s: float | None = None  # shortest proposal, seconds
    max_s: float | None = None  # longest proposal, seconds
    count: int | None = None  # how many to ask for; null: about one per two minutes of video (3 to 10)


@router.put("/api/reels/{reel_id}/shorts/settings")
def put_settings(reel_id: str, body: SettingsBody) -> dict:
    """Fields left out keep their stored value; `count: null` sent explicitly
    goes back to the automatic count."""
    _require_reel(reel_id)
    changes = {k: getattr(body, k) for k in body.model_fields_set}
    for k in ("min_s", "max_s"):
        if k in changes and changes[k] is None:
            raise HTTPException(status_code=400, detail=f"{k} must be a number")
    _call(shorts.update_settings, reel_id, changes)
    return _payload(reel_id)


@router.post("/api/reels/{reel_id}/shorts/propose")
async def propose(reel_id: str) -> dict:
    """Ask Claude for the moments of the finished video that work as shorts,
    in a background job (shorts the user edited or added stay, the earlier
    proposals are replaced). When Claude cannot be used the answer says so at
    once, and the job ends without proposing anything."""
    _require_reel(reel_id)
    running = _running(_propose_jobs, reel_id)
    if running is not None:
        return {"job_id": running.id, "already_running": True}
    out: dict[str, Any] = {}
    problem = shorts.claude_problem()
    if problem is not None:
        out["warning"] = f"Proposing shorts needs Claude, which cannot be used: {problem}."
    job = jobs.create("shorts_propose")
    _propose_jobs[reel_id] = job.id

    def work(progress, is_cancelled):
        return shorts.propose(reel_id, progress=progress, is_cancelled=is_cancelled)

    asyncio.create_task(jobs.run(job, work))
    out["job_id"] = job.id
    return out


class NewShort(BaseModel):
    start: float  # finished-video seconds
    end: float
    title: str | None = None  # default: its first words
    hook: str | None = None
    crop_x: float | None = None  # 0: the left edge of the picture .. 1: the right edge; default 0.5
    subtitles: bool | None = None  # default on
    language: str | None = None  # subtitle language; default: the spoken one


@router.post("/api/reels/{reel_id}/shorts")
def create_short(reel_id: str, body: NewShort) -> dict:
    """A short made by hand from a range of the finished video. Returns the
    new short and the whole list."""
    _require_reel(reel_id)
    row = _call(shorts.create_short, reel_id, body.model_dump())
    return {"short": row, **_payload(reel_id)}


class ShortEdit(BaseModel):
    title: str | None = None
    hook: str | None = None
    start: float | None = None  # finished-video seconds
    end: float | None = None
    crop_x: float | None = None
    subtitles: bool | None = None
    language: str | None = None  # null sent explicitly: back to the spoken language


@router.put("/api/reels/{reel_id}/shorts/{short_id}")
def update_short(reel_id: str, short_id: str, body: ShortEdit) -> dict:
    """Change a short; fields left out stay. It is then marked as edited and a
    new proposal keeps it."""
    _require_reel(reel_id)
    changes = {k: getattr(body, k) for k in body.model_fields_set}
    for k in ("start", "end", "crop_x", "subtitles"):
        if k in changes and changes[k] is None:
            raise HTTPException(status_code=400, detail=f"{k} cannot be empty")
    row = _call(shorts.update_short, reel_id, short_id, changes)
    return {"short": row, **_payload(reel_id)}


@router.delete("/api/reels/{reel_id}/shorts/{short_id}")
def delete_short(reel_id: str, short_id: str) -> dict:
    """Forget a short (a video rendered from it stays in the export folder)."""
    _require_reel(reel_id)
    _call(shorts.delete_short, reel_id, short_id)
    return _payload(reel_id)


class RenderBody(BaseModel):
    quality: Literal["draft", "good", "high"] = "high"
    width: int = 1080
    height: int = 1920


class RenderAllBody(RenderBody):
    ids: list[str] | None = None  # only these shorts (still in playing order); default: every short
    only_stale: bool = False      # leave out the shorts whose file is there and up to date


def _start_render(reel_id: str, kind: str, run) -> dict:
    running = _running(_render_jobs, reel_id)
    if running is not None:
        return {"job_id": running.id, "already_running": True}
    job = jobs.create(kind)
    _render_jobs[reel_id] = job.id

    def detail(d: dict) -> None:  # sent with the job's next event
        job.detail = d

    def work(progress, is_cancelled):
        try:
            return run(progress, is_cancelled, detail)
        except sources.SourceError as exc:  # (a missing original: its message is for the user, its status is not)
            raise planning.PlanError(str(exc.detail)) from None
        except KeyError as exc:
            raise shorts.ShortsError(str(exc.args[0]) if exc.args else "not found") from None

    asyncio.create_task(jobs.run(job, work))
    return {"job_id": job.id}


def _check_size(opts: RenderBody) -> None:
    lo, hi = shorts.SIZE_LIMITS
    for name in ("width", "height"):
        if not lo <= getattr(opts, name) <= hi:
            raise HTTPException(status_code=400, detail=f"{name} must be from {lo} to {hi} pixels")


@router.post("/api/reels/{reel_id}/shorts/render")
async def render_all(reel_id: str, body: RenderAllBody | None = None) -> dict:
    """Render the shorts that are not hidden, one after the other, in one
    background job: every one, or those in `ids`; with `only_stale`, only
    the ones without an up-to-date file. The job goes on when nobody watches
    it; its `detail` says where it is (the shorts of the run, the one being
    rendered, those done and failed so far), its result lists the files and
    the shorts that failed or were skipped and why."""
    _require_reel(reel_id)
    opts = body or RenderAllBody()
    _check_size(opts)
    if opts.ids is not None:
        known = {s["id"] for s in shorts.load(reel_id)["shorts"]}
        for short_id in opts.ids:
            if short_id not in known:
                raise HTTPException(status_code=404, detail=f"short {short_id} not found")
    return _start_render(reel_id, "shorts_render", lambda progress, is_cancelled, detail: shorts.render_all(
        reel_id, ids=opts.ids, only_stale=opts.only_stale, quality=opts.quality, width=opts.width,
        height=opts.height, progress=progress, is_cancelled=is_cancelled, on_step=detail))


@router.post("/api/reels/{reel_id}/shorts/{short_id}/render")
async def render_short(reel_id: str, short_id: str, body: RenderBody | None = None) -> dict:
    """Render one short into the reel's export folder (`shorts/NN title.mp4`)
    in a background job."""
    _require_reel(reel_id)
    if not any(s["id"] == short_id for s in shorts.load(reel_id)["shorts"]):
        raise HTTPException(status_code=404, detail=f"short {short_id} not found")
    opts = body or RenderBody()
    _check_size(opts)
    return _start_render(reel_id, "short_render", lambda progress, is_cancelled, detail: shorts.render_short(
        reel_id, short_id, quality=opts.quality, width=opts.width, height=opts.height, progress=progress,
        is_cancelled=is_cancelled))
