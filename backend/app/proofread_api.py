"""HTTP endpoints for proofreading (see proofread.py) and the glossary (see
glossary.py). Included from main.py with `app.include_router(router)`."""

from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from . import glossary, llm, proofread, storage
from .jobs import jobs
from .models import Reel

router = APIRouter()

_jobs: dict[str, str] = {}  # reel_id -> latest proofreading job id


def _require_reel(reel_id: str) -> Reel:
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise HTTPException(status_code=404, detail="reel not found")
    return reel


# ---- glossary -----------------------------------------------------------------------------


@router.get("/api/glossary")
def get_glossary() -> dict:
    """{"terms": [{"term", "aliases", "note"}]}; empty when none is stored."""
    return glossary.load().model_dump()


@router.put("/api/glossary")
def put_glossary(body: glossary.Glossary) -> dict:
    """Replace the whole glossary (validated, written atomically). Returns
    what was stored (whitespace collapsed, duplicate aliases dropped)."""
    try:
        return glossary.save(body).model_dump()
    except glossary.GlossaryError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


# ---- proofreading ------------------------------------------------------------------------


class ProofreadStart(BaseModel):
    auto_apply: bool = False  # apply what is safe right after the analysis
    min_confidence: float | None = Field(None, ge=0, le=1)  # extra floor for auto_apply
    normalize_spoken: bool = False  # colloquial forms → written forms ("yapıcam" → "yapacağım")
    only_unread: bool = False  # read only the clips the stored result has not read yet


class ProofreadSelection(BaseModel):
    # "all": every suggested correction ≥ min_confidence; "auto": the rules of auto_apply
    ids: list[str] | Literal["all", "auto"]
    min_confidence: float | None = Field(None, ge=0, le=1)


class ProofreadIds(BaseModel):
    ids: list[str] | Literal["all"]


def _outcome(reel_id: str, key: str, outcome: dict) -> dict:
    return {"result": proofread.load_result(reel_id), key: outcome}


@router.post("/api/reels/{reel_id}/proofread")
async def start_proofread(reel_id: str, body: ProofreadStart | None = None) -> dict:
    """Proofread the reel in a background job and store the result. Clips are
    not changed unless `auto_apply` is set. With `only_unread`, only the clips
    the stored result has not read are read (see `unread_clips` of the GET;
    409 when there are none); what it says about the others stays. A second
    request while one runs returns the running job."""
    _require_reel(reel_id)
    running = jobs.get(_jobs.get(reel_id, ""))
    if running is not None and running.state.value in ("pending", "running"):
        return {"job_id": running.id, "already_running": True}
    opts = body or ProofreadStart()
    clip_ids: list[str] | None = None
    if opts.only_unread:
        result = proofread.load_result(reel_id)
        if result is not None:
            clip_ids = [c["id"] for c in proofread.unread_clips(reel_id, result)]
            if not clip_ids:
                raise HTTPException(status_code=409, detail="every video is proofread already")
    job = jobs.create("proofread")
    _jobs[reel_id] = job.id
    work = proofread.make_work(
        reel_id,
        auto_apply=opts.auto_apply,
        min_confidence=opts.min_confidence,
        normalize_spoken=opts.normalize_spoken,
        clip_ids=clip_ids,
    )
    asyncio.create_task(jobs.run(job, work))
    return {"job_id": job.id}


@router.get("/api/reels/{reel_id}/proofread")
def get_proofread(reel_id: str, refresh: bool = False) -> dict:
    """The stored result (None before the first analysis; `result.counts` has
    per-status counts), the transcribed clips it has not read yet
    (`unread_clips`: [{"id", "name"}]), Claude's status and the latest job."""
    _require_reel(reel_id)
    job = jobs.get(_jobs.get(reel_id, ""))
    result = proofread.load_result(reel_id)
    return {
        "result": result,
        "unread_clips": proofread.unread_clips(reel_id, result),
        "llm": llm.status(refresh=refresh),
        "job": job.snapshot() if job is not None else None,
    }


@router.post("/api/reels/{reel_id}/proofread/apply")
def apply_proofread(reel_id: str, body: ProofreadSelection) -> dict:
    """Write the chosen corrections into the clips. Returns the updated
    result (word refs of other items may have moved after a split or join;
    ids never change) and {applied, skipped: [{id, reason}], unknown}."""
    _require_reel(reel_id)
    try:
        outcome = proofread.apply_corrections(reel_id, body.ids, body.min_confidence)
    except KeyError:
        raise HTTPException(status_code=404, detail="no proofreading result for this reel")
    return _outcome(reel_id, "proofread", outcome)


@router.post("/api/reels/{reel_id}/proofread/revert")
def revert_proofread(reel_id: str, body: ProofreadIds) -> dict:
    """Undo applied corrections ("all": every applied one, latest first)."""
    _require_reel(reel_id)
    try:
        outcome = proofread.revert_corrections(reel_id, body.ids)
    except KeyError:
        raise HTTPException(status_code=404, detail="no proofreading result for this reel")
    return _outcome(reel_id, "proofread", outcome)


@router.post("/api/reels/{reel_id}/proofread/reject")
def reject_proofread(reel_id: str, body: ProofreadIds) -> dict:
    """Reject corrections ("all": every one still suggested) and dismiss
    unclear spots (by id)."""
    _require_reel(reel_id)
    try:
        outcome = proofread.reject_corrections(reel_id, body.ids)
    except KeyError:
        raise HTTPException(status_code=404, detail="no proofreading result for this reel")
    return _outcome(reel_id, "proofread", outcome)
