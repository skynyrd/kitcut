"""HTTP endpoints of the subtitles of a reel (see `subtitle_store`).

    GET  /api/reels/{id}/subtitles                  settings, tracks, counts,
                                                    flags, out-of-date marker, job
    PUT  /api/reels/{id}/subtitles/settings         {languages? | auto_languages?, rules?, reset_rules?}
    POST /api/reels/{id}/subtitles/build            {translate?, retranslate?} -> background job
    PUT  /api/reels/{id}/subtitles/{lang}/cues/{cue_id}   {text} or {reset: true}
    GET  /api/reels/{id}/subtitles/{lang}.srt | .vtt      file download

The cues are timed on the reel's edit plan (`planning`), which is what the
preview plays and every export is made from; when the edit changes they are
marked out of date ("the edit changed") and an export times them again.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel

from . import downloads, llm, planning, storage
from . import subtitle_store as store
from .jobs import jobs
from .subtitle_translate import lang_name

router = APIRouter()

_build_jobs: dict[str, str] = {}  # reel_id -> latest build job id


def _require_reel(reel_id: str):
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise HTTPException(status_code=404, detail="reel not found")
    return reel


def _job(reel_id: str):
    return jobs.get(_build_jobs.get(reel_id, ""))


def _with_job(reel_id: str, body: dict, refresh: bool = False) -> dict:
    job = _job(reel_id)
    body["job"] = job.snapshot() if job is not None else None
    if job is not None and job.result is not None and job.state.value == "done":
        body["job"]["result"] = job.result
    if any(lg != (body.get("built_spoken") or body.get("spoken")) for lg in body["settings"]["languages"]):
        body["llm"] = llm.status(refresh=refresh)
    return body


@router.get("/api/reels/{reel_id}/subtitles")
def get_subtitles(reel_id: str, refresh: bool = False) -> dict:
    """Settings, built tracks with their cues, counts and flags, whether the
    subtitles are out of date, the latest build job, and Claude's status when
    a translation is configured."""
    _require_reel(reel_id)
    return _with_job(reel_id, store.payload(reel_id, planning.subtitle_tag(reel_id)), refresh)


class SettingsBody(BaseModel):
    languages: list[str] | None = None  # e.g. ["tr"], ["tr", "en"], ["en"]
    auto_languages: bool = False  # back to the spoken language only (instead of `languages`)
    rules: dict[str, Any] | None = None  # any CueRules fields to change
    reset_rules: bool = False  # back to the default rules (before `rules`)


@router.put("/api/reels/{reel_id}/subtitles/settings")
def put_settings(reel_id: str, body: SettingsBody) -> dict:
    _require_reel(reel_id)
    try:
        store.update_settings(reel_id, body.languages, body.rules, body.reset_rules, body.auto_languages)
    except store.SubtitleError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return _with_job(reel_id, store.payload(reel_id, planning.subtitle_tag(reel_id)))


class BuildBody(BaseModel):
    translate: bool = True  # False: spoken language and translation memory only
    retranslate: bool = False  # ask Claude again for every cue (hand edits stay)


@router.post("/api/reels/{reel_id}/subtitles/build")
async def build_subtitles(reel_id: str, body: BuildBody | None = None) -> dict:
    """Build the cues and the configured tracks in a background job. A second
    request while one runs returns the running job. When a translation is
    wanted and Claude cannot be used, the answer says so right away (the job
    still builds the spoken language and what the translation memory has)."""
    _require_reel(reel_id)
    running = _job(reel_id)
    if running is not None and running.state.value in ("pending", "running"):
        return {"job_id": running.id, "already_running": True}
    opts = body or BuildBody()
    out: dict[str, Any] = {}
    data = store.load(reel_id)
    spoken = store.spoken_language(store._load_clips(reel_id), data.get("settings"))
    targets = [lg for lg in store.effective_settings(data, spoken)["languages"] if lg != spoken]
    if targets and opts.translate:
        status = llm.status()
        if not status.get("available"):
            names = ", ".join(lang_name(t) for t in targets)
            reason = (status.get("message") or "unknown reason").strip().rstrip(".")
            out["warning"] = (
                f"{names} subtitles need Claude, which is not available: {reason}. Only the "
                f"{lang_name(spoken)} subtitles (and earlier translations) will be built."
            )
    job = jobs.create("subtitles")
    _build_jobs[reel_id] = job.id
    asyncio.create_task(jobs.run(job, make_work(reel_id, translate=opts.translate, retranslate=opts.retranslate)))
    out["job_id"] = job.id
    return out


def make_work(reel_id: str, *, translate: bool = True, retranslate: bool = False):
    """The build job's work (progress, is_cancelled) -> summary, for this
    endpoint and the processing pipeline. The cues are timed on the edit
    plan, which is what the finished video is made from; the plan is made in
    the job, as it can take a moment."""

    def work(progress, is_cancelled):
        try:
            timeline = planning.reel_subtitle_timeline(reel_id)
        except planning.PlanError as exc:
            raise store.SubtitleError(f"the cuts of this video cannot be planned: {exc}") from None
        return store.build_reel_subtitles(reel_id, translate=translate, retranslate=retranslate,
                                          timeline=timeline, progress=progress, is_cancelled=is_cancelled)

    return work


class CueEdit(BaseModel):
    text: str | None = None
    reset: bool = False  # back to the machine translation


@router.put("/api/reels/{reel_id}/subtitles/{lang}/cues/{cue_id}")
def edit_cue(reel_id: str, lang: str, cue_id: str, body: CueEdit) -> dict:
    """Change the text of one translated cue by hand. Refused for the spoken
    language: there the transcript is the source of truth."""
    _require_reel(reel_id)
    try:
        cue = store.edit_cue(reel_id, lang, cue_id, body.text, reset=body.reset)
    except store.SpokenLanguageEdit as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except store.SubtitleError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0]) if exc.args else "not found") from None
    data = store.load(reel_id)
    return {"cue": cue, "counts": store.track_counts(data["tracks"][lang])}


def _download(reel_id: str, lang: str, fmt: str) -> Response:
    reel = _require_reel(reel_id)
    try:
        text = store.subtitle_file(reel_id, lang, fmt)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"{exc.args[0]}; build the subtitles first") from None
    filename = f"{reel.name.strip() or 'subtitles'}.{lang}.{fmt}"
    headers = downloads.attachment(filename, "subtitles")
    stale = store.out_of_date(reel_id, timeline_tag=planning.subtitle_tag(reel_id))
    if stale and stale.get("stale"):
        headers["X-Subtitles-Out-Of-Date"] = "1"
    media = "application/x-subrip" if fmt == "srt" else "text/vtt"
    return Response(content=text.encode("utf-8"), media_type=f"{media}; charset=utf-8", headers=headers)


@router.get("/api/reels/{reel_id}/subtitles/{lang}.srt")
def download_srt(reel_id: str, lang: str) -> Response:
    return _download(reel_id, lang, "srt")


@router.get("/api/reels/{reel_id}/subtitles/{lang}.vtt")
def download_vtt(reel_id: str, lang: str) -> Response:
    return _download(reel_id, lang, "vtt")
