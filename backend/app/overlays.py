"""Overlays: library assets shown over a clip of a reel (a meme over the
talking picture). They are stored on the reel (`Reel.overlays`) and drawn
and rendered elsewhere; this module creates and checks them and keeps them
in step when the reel's clips change:

* a removed clip takes its overlays with it;
* splitting a clip at `t` moves the overlays starting at or after `t` to
  the second half (`at` is in the clip's source seconds, which both halves
  share, so only the clip changes);
* merging the halves back brings them back to the first;
* a library asset cannot be deleted while an overlay uses it.
"""

from __future__ import annotations

import math
import uuid

from . import library, storage
from .models import AssetKind, LibraryAsset, Reel, ReelOverlay

EPS = 1e-6
MAX_VOLUME = 4.0  # 4x the asset's own level
MAX_DUCK_DB = 60.0
MAX_DURATION = 60 * 60.0

FIELDS = ("asset_id", "clip_id", "at", "duration", "asset_in", "mode", "x", "y", "w",
          "volume", "duck_db", "loop")


class OverlayError(ValueError):
    """An overlay that cannot be stored; `status` is the HTTP status to answer with."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _clip_window(clip_id: str) -> tuple[float, float]:
    clip = storage.load_project(clip_id)
    if clip is None:
        raise OverlayError("clip not found", 404)
    return clip.window()


def check(reel: Reel, ov: ReelOverlay) -> LibraryAsset:
    """Raise OverlayError unless `ov` fits the reel; returns its asset."""
    if ov.clip_id not in reel.clip_ids:
        raise OverlayError("clip not in reel", 404)
    asset = storage.load_asset(ov.asset_id)
    if asset is None:
        raise OverlayError("asset not found", 404)
    for name in ("at", "duration", "asset_in", "x", "y", "w", "volume", "duck_db"):
        value = getattr(ov, name)
        if value is not None and not math.isfinite(value):
            raise OverlayError(f"`{name}` must be a number")
    lo, hi = _clip_window(ov.clip_id)
    if not (lo - EPS <= ov.at < hi - EPS):
        raise OverlayError(f"`at` must lie inside the clip ({lo:.2f}–{hi:.2f} s of its source)")
    if ov.duration is not None and not (0.05 <= ov.duration <= MAX_DURATION):
        raise OverlayError("`duration` must be between 0.05 s and an hour (or null: the asset's own length)")
    if ov.asset_in is not None:
        if ov.asset_in < 0:
            raise OverlayError("`asset_in` cannot be negative")
        if asset.kind == AssetKind.image and ov.asset_in > 0:
            raise OverlayError("a still image has no length to start into")
        if asset.duration and ov.asset_in >= asset.duration:
            raise OverlayError(f"`asset_in` must lie inside the asset (0–{asset.duration:.2f} s)")
    for name in ("x", "y"):
        if not (0.0 <= getattr(ov, name) <= 1.0):
            raise OverlayError(f"`{name}` must be between 0 and 1 (a fraction of the frame)")
    if not (0.0 < ov.w <= 1.0):
        raise OverlayError("`w` must be more than 0 and at most 1 (a fraction of the frame width)")
    if not (0.0 <= ov.volume <= MAX_VOLUME):
        raise OverlayError(f"`volume` must be between 0 (silent) and {MAX_VOLUME:g}")
    if not (0.0 <= ov.duck_db <= MAX_DUCK_DB):
        raise OverlayError(f"`duck_db` must be between 0 and {MAX_DUCK_DB:g} (dB the speaker is lowered by)")
    return asset


def create(reel: Reel, fields: dict) -> ReelOverlay:
    """A new overlay on `reel` (saved by the caller). Without `loop`, an
    animated GIF loops and everything else plays once. Counts a use of the
    asset."""
    values = {k: v for k, v in fields.items() if k in FIELDS and v is not None}
    asset = storage.load_asset(values.get("asset_id", ""))
    if "loop" not in values:
        values["loop"] = asset is not None and asset.kind == AssetKind.gif
    ov = ReelOverlay(id="ov_" + uuid.uuid4().hex[:10], **values)
    check(reel, ov)
    reel.overlays.append(ov)
    library.mark_used(ov.asset_id)
    return ov


def update(reel: Reel, overlay_id: str, fields: dict) -> ReelOverlay:
    """Change the given fields of an overlay (`duration` / `asset_in` set to
    None go back to the asset's own values)."""
    for i, ov in enumerate(reel.overlays):
        if ov.id == overlay_id:
            data = ov.model_dump()
            for k, v in fields.items():
                if k in FIELDS and (v is not None or k in ("duration", "asset_in")):
                    data[k] = v
            new = ReelOverlay.model_validate(data)
            check(reel, new)
            reel.overlays[i] = new
            return new
    raise OverlayError("overlay not found", 404)


def delete(reel: Reel, overlay_id: str) -> None:
    kept = [ov for ov in reel.overlays if ov.id != overlay_id]
    if len(kept) == len(reel.overlays):
        raise OverlayError("overlay not found", 404)
    reel.overlays = kept


def resolved(ov: ReelOverlay, asset: LibraryAsset | None) -> dict:
    """The values an overlay plays with once its defaults are filled in:
    where in the asset it starts and for how long it is shown."""
    if asset is None:
        return {"asset_in": ov.asset_in or 0.0, "duration": ov.duration or library.STILL_IMAGE_SECONDS}
    start = ov.asset_in if ov.asset_in is not None else (0.0 if asset.kind == AssetKind.image else asset.trim_in)
    length = ov.duration if ov.duration is not None else library.trimmed_length(asset, start)
    return {"asset_in": start, "duration": length}


def listing(reel: Reel) -> list[dict]:
    """The reel's overlays, each with its asset's name and kind and the
    resolved start and length (see `resolved`)."""
    out = []
    cache: dict[str, LibraryAsset | None] = {}
    for ov in reel.overlays:
        if ov.asset_id not in cache:
            cache[ov.asset_id] = storage.load_asset(ov.asset_id)
        asset = cache[ov.asset_id]
        out.append({
            **ov.model_dump(),
            "asset_name": asset.name if asset else None,
            "asset_kind": asset.kind.value if asset else None,
            "resolved": resolved(ov, asset),
        })
    return out


# ---- keeping them in step with the reel (called from main.py) ----------------------------


def on_clip_removed(reel: Reel, clip_id: str) -> None:
    reel.overlays = [ov for ov in reel.overlays if ov.clip_id != clip_id]


def on_split(reel: Reel, clip_id: str, twin_id: str, t: float) -> None:
    for ov in reel.overlays:
        if ov.clip_id == clip_id and ov.at >= t - EPS:
            ov.clip_id = twin_id


def on_merge(reel: Reel, left_id: str, right_id: str) -> None:
    for ov in reel.overlays:
        if ov.clip_id == right_id:
            ov.clip_id = left_id


def reels_using(asset_id: str) -> dict[str, int]:
    """Reel name -> how many of its overlays show the asset."""
    out: dict[str, int] = {}
    for reel in storage.list_reels():
        n = sum(1 for ov in reel.overlays if ov.asset_id == asset_id)
        if n:
            out[reel.name] = out.get(reel.name, 0) + n
    return out
