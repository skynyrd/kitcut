"""HTTP endpoints of the media library added to the ones in main.py, and of
the overlays on a reel.

    GET  /api/library/tags                     [{tag, count}], most used first
    GET  /api/library/folder                   the drop folder and what its scans found
    PUT  /api/library/folder                   {path | null (the default)}
    POST /api/library/folder/scan              import what is new now -> status + {scan}
    POST /api/library/import-link              {url, name?, tags?, start?, end?} -> {job_id}
    GET  /api/library/{id}                     one asset
    PUT  /api/library/{id}                     {name?, tags?, favorite?, trim_in?, trim_out?}

    GET    /api/reels/{id}/overlays            {overlays: [... with asset name, kind, resolved]}
    POST   /api/reels/{id}/overlays            {asset_id, clip_id, at, ...} -> {overlay, overlays}
    PUT    /api/reels/{id}/overlays/{ov_id}    any field -> {overlay, overlays}
    DELETE /api/reels/{id}/overlays/{ov_id}    -> {ok, overlays}

(`GET /api/library` with its search parameters, uploads, renaming, deleting
and inserting an asset as a clip are in main.py.)
"""

from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from . import dropfolder, library, linkimport, overlays, storage
from .jobs import jobs
from .models import LibraryAsset, Reel

router = APIRouter()


# ---- library -----------------------------------------------------------------------------------


@router.get("/api/library/tags")
def library_tags() -> list[dict]:
    return library.tag_counts()


@router.get("/api/library/folder")
def get_drop_folder() -> dict:
    """The drop folder (created the first time when it is the default one),
    after a quick scan when one is due."""
    dropfolder.ensure_default()
    dropfolder.scan_if_due()
    return dropfolder.status()


class FolderChoice(BaseModel):
    path: str | None = None  # None or "": back to the default folder


@router.put("/api/library/folder")
def put_drop_folder(body: FolderChoice) -> dict:
    try:
        dropfolder.set_folder(body.path)
    except dropfolder.FolderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    dropfolder.ensure_default()
    return dropfolder.status()


@router.post("/api/library/folder/scan")
def scan_drop_folder() -> dict:
    """Import every new file now. `scan.more` is true when the time for one
    request ran out before all were imported: ask again for the rest."""
    summary = dropfolder.scan()
    if summary is None:
        raise HTTPException(status_code=409, detail="another scan is still running; try again in a moment")
    return {**dropfolder.status(), "scan": summary}


class LinkImport(BaseModel):
    url: str
    name: str | None = None
    tags: list[str] = []
    start: float | None = None  # seconds; with `end`, only this part is taken
    end: float | None = None


@router.post("/api/library/import-link")
async def import_link(body: LinkImport) -> dict:
    """Download a link into the library in a background job (progress and
    cancelling as for every job). The finished job's `detail.asset` is the
    new asset; a failed one's `error` says why in plain words."""
    try:
        url = linkimport.check_url(body.url)
        part = linkimport.check_part(body.start, body.end)
    except linkimport.LinkError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    job = jobs.create("library-import")
    work = linkimport.make_work(job, url, body.name, library.normalize_tags(body.tags), part)
    asyncio.create_task(jobs.run(job, work))
    return {"job_id": job.id}


@router.get("/api/library/{asset_id}")
def get_library_asset(asset_id: str) -> LibraryAsset:
    asset = storage.load_asset(asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="asset not found")
    return asset


class AssetChanges(BaseModel):
    name: str | None = None
    tags: list[str] | None = None
    favorite: bool | None = None
    trim_in: float | None = None  # null: the start of the file
    trim_out: float | None = None  # null: the end of the file


@router.put("/api/library/{asset_id}")
def put_library_asset(asset_id: str, body: AssetChanges) -> LibraryAsset:
    """Change any of name, tags, favourite and the default trim. Only the
    fields sent are changed."""
    changes = {k: getattr(body, k) for k in body.model_fields_set}
    try:
        asset = library.update(asset_id, changes)
    except library.UpdateError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    if asset is None:
        raise HTTPException(status_code=404, detail="asset not found")
    return asset


# ---- overlays ------------------------------------------------------------------------------------


def _require_reel(reel_id: str) -> Reel:
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise HTTPException(status_code=404, detail="reel not found")
    return reel


class OverlayCreate(BaseModel):
    asset_id: str
    clip_id: str
    at: float  # source seconds of the clip
    duration: float | None = None
    asset_in: float | None = None
    mode: Literal["over", "full"] | None = None
    x: float | None = None
    y: float | None = None
    w: float | None = None
    volume: float | None = None
    duck_db: float | None = None
    loop: bool | None = None  # None: loop GIFs, play everything else once


class OverlayChanges(BaseModel):
    asset_id: str | None = None
    clip_id: str | None = None
    at: float | None = None
    duration: float | None = None  # null: the asset's own trimmed length
    asset_in: float | None = None  # null: the asset's trim start
    mode: Literal["over", "full"] | None = None
    x: float | None = None
    y: float | None = None
    w: float | None = None
    volume: float | None = None
    duck_db: float | None = None
    loop: bool | None = None


def _answer(reel: Reel, overlay=None) -> dict:
    out: dict = {"overlays": overlays.listing(reel)}
    if overlay is not None:
        out["overlay"] = overlay.model_dump()
    return out


@router.get("/api/reels/{reel_id}/overlays")
def list_overlays(reel_id: str) -> dict:
    return _answer(_require_reel(reel_id))


@router.post("/api/reels/{reel_id}/overlays")
def create_overlay(reel_id: str, body: OverlayCreate) -> dict:
    reel = _require_reel(reel_id)
    try:
        ov = overlays.create(reel, body.model_dump())
    except overlays.OverlayError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    storage.save_reel(reel)
    return _answer(reel, ov)


@router.put("/api/reels/{reel_id}/overlays/{overlay_id}")
def update_overlay(reel_id: str, overlay_id: str, body: OverlayChanges) -> dict:
    reel = _require_reel(reel_id)
    changes = {k: getattr(body, k) for k in body.model_fields_set}
    try:
        ov = overlays.update(reel, overlay_id, changes)
    except overlays.OverlayError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    storage.save_reel(reel)
    return _answer(reel, ov)


@router.delete("/api/reels/{reel_id}/overlays/{overlay_id}")
def delete_overlay(reel_id: str, overlay_id: str) -> dict:
    reel = _require_reel(reel_id)
    try:
        overlays.delete(reel, overlay_id)
    except overlays.OverlayError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    storage.save_reel(reel)
    return {"ok": True, **_answer(reel)}
