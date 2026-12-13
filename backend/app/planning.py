"""The edit plan of a reel, as the rest of the app uses it.

The planner (`engine/planner.py`) decides where every cut lands and the
renderer (`engine/render.py`) turns a plan into sound. This module feeds them
from the reel as it is stored and hands the results on:

* `build(reel_id)`: the plan of the reel's clips in running order, made from
  the clips as they are now (their cuts and removed words), the reel's
  settings (`Reel.plan_settings`) and what the user changed about single cuts
  (`Reel.seam_adjust`). Cheap to repeat: the measurements of every clip's
  sound and the last plan of every reel stay in memory and are reused while
  nothing they depend on has changed.
* `payload(...)`: what the interface needs to play and to review that plan:
  the pieces, the cuts, where each clip's picture is found and at which time
  in that file its first frame lies (`clip_picture`), and the reel's overlays
  on the finished video's timeline (`overlay_rows`).
* `ReelSound`: every clip's sound for the renderer, decoded once from the
  originals and kept (`media/sound/`).
* `sound_stream(...)`: any byte range of the finished sound as a WAV file,
  rendered while it is sent, so a preview starts anywhere without waiting for
  the whole soundtrack.
* `export_final_cut(...)`, `export_video(...)`: the reel as a Final Cut
  project, or as a finished video file (`engine/video_render.py`), in the
  reel's export folder, with its subtitles as .srt files next to it; the
  Final Cut project shows one of their languages as titles.
* `subtitle_timeline(...)`, `timed_subtitles(...)`: the reel's subtitles
  (`subtitle_store`) are timed on the plan, since the plan is what the
  finished video is made from.

Times are seconds; "source" seconds are a clip's own time (0 = its first video
frame), "output" seconds are the finished video's.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import numpy as np

from . import fcpxml, ffmpeg_utils, overlays, sources, storage, subtitle_store, subtitles
from .engine import audio_io, render, video_render
from .engine import cache as feature_cache
from .engine import plan as P
from .engine import planner
from .engine.features import Features
from .models import PlanSettings, Project, ProjectStatus, Reel
from .subtitle_translate import LANG_NAMES, lang_name

if TYPE_CHECKING:
    from .fcpxml_plan import TitleTrack

SOUND_SR = 48000  # Hz: the finished sound
DRAFT_SR = 16000  # Hz: the analysis sound, used when an original cannot be read
SOUND_CHANNELS = 2
STREAM_BITS = 16  # the preview stream: 16-bit PCM (every browser plays it)
STREAM_BLOCK_S = 2.0  # seconds rendered per piece of the stream
WAV_HEADER_BYTES = 44

MAX_ADJUST_PAUSE_S = 5.0
MAX_ADJUST_FRAMES = 600


class PlanError(Exception):
    """The reel cannot be planned, rendered or exported as asked; the message
    is for the user."""


# ---- measurements of each clip's sound, kept in memory -------------------------------

_FEATURES_BUDGET_BYTES = 600 * 2**20  # samples kept; about 2.5 hours of footage
_features: "OrderedDict[str, tuple[tuple[int, int], Features, np.ndarray]]" = OrderedDict()
_features_lock = threading.Lock()


def clip_features(audio: Path) -> tuple[Features, np.ndarray]:
    """The measurements and samples of a clip's analysis WAV. The planner
    remembers what it worked out per measurements object, so handing it the
    same object again makes the next plan of the reel much cheaper. Halves of
    a split clip share one WAV and so one entry."""
    real = audio.resolve()
    st = real.stat()
    stamp = (st.st_size, st.st_mtime_ns)
    key = str(real)
    with _features_lock:
        hit = _features.get(key)
        if hit is not None and hit[0] == stamp:
            _features.move_to_end(key)
            return hit[1], hit[2]
    feats, samples = feature_cache.features_for_path(real)
    with _features_lock:
        _features[key] = (stamp, feats, samples)
        _features.move_to_end(key)
        total = sum(v[2].nbytes for v in _features.values())
        while total > _FEATURES_BUDGET_BYTES and len(_features) > 1:
            _, dropped = _features.popitem(last=False)
            total -= dropped[2].nbytes
    return feats, samples


# ---- the plan ------------------------------------------------------------------------


@dataclass
class ReelPlan:
    reel: Reel
    plan: P.EditPlan
    tag: str  # changes whenever the plan or the sound it is made from does
    clips: list[Project]  # the planned clips, in running order
    grids: dict[str, fcpxml.ClipGrid]  # by clip id
    skipped: list[dict]  # clips of the reel that are not in the plan: {clip_id, name, reason}
    adjust: dict[str, P.SeamAdjust]


_PLANS_KEPT = 6
_plans: "OrderedDict[tuple[str, bool], tuple[str, ReelPlan]]" = OrderedDict()
_build_lock = threading.RLock()  # one plan at a time: the samples of a whole reel are large


def clip_grid(p: Project) -> fcpxml.ClipGrid:
    """The clip's frame grid, as the exports see it (`fcpxml.clip_grid`)."""
    src = storage.find_source(p.id)
    if src is not None:
        return fcpxml.clip_grid(p, src)
    fd = fcpxml._frame_duration(p.fps or 25.0)
    return fcpxml.ClipGrid(fd=fd, t0=0, tcfmt="NDF", n_frames=int((p.duration or 0.0) * fd[1] / fd[0]))


def plan_params(settings: PlanSettings, *, subframe_audio: bool = True) -> P.PlanParams:
    return P.PlanParams(feel=P.Feel(settings.feel), breaths=settings.breaths, subframe_audio=subframe_audio,
                        room_tone=subframe_audio)


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns)


def _state(reel: Reel) -> str:
    """Everything a plan depends on, read cheaply: the reel's clips in order,
    its plan settings and what was changed about single cuts, every clip's
    file and every clip's analysis sound. Not the reel's file as a whole: its
    name and its overlays do not move a cut, so changing them costs no plan."""
    h = hashlib.sha1()
    h.update(json.dumps([reel.clip_ids, reel.plan_settings.model_dump(), reel.seam_adjust],
                        sort_keys=True, default=str).encode())
    for cid in reel.clip_ids:
        h.update(repr((cid, _stamp(storage.project_json_path(cid)), _stamp(storage.audio_path(cid)))).encode())
    return h.hexdigest()


def _tag(plan: P.EditPlan, clips: list[Project]) -> str:
    h = hashlib.sha1()
    for s in plan.segments:
        h.update(repr((s.clip_id, s.v_in, s.n, s.a_in, s.a_out)).encode())
    for m in plan.seams:
        h.update(repr((m.left, m.delta, m.xfade)).encode())
        for q in m.patches:  # room tone changes the sound without moving a cut
            h.update(repr((q.start, q.end, q.tone, q.fade_in, q.fade_out, q.pieces, q.join)).encode())
    h.update(repr((tuple(plan.seq_fd), sorted((k, tuple(v)) for k, v in plan.fds.items()))).encode())
    for p in clips:
        h.update(repr((p.id, _stamp(storage.audio_path(p.id)))).encode())
    return h.hexdigest()[:16]


def build(reel_id: str, *, subframe_audio: bool = True, extract: bool = False) -> ReelPlan:
    """The edit plan of a reel.

    A clip whose sound has not been extracted yet (it has not been processed)
    cannot be planned and is listed in `skipped`; with `extract` its sound is
    extracted now instead (an export must not leave clips out), which fails
    with `sources.SourceError` when its original cannot be read.
    `subframe_audio=False` puts every sound join exactly on a picture frame
    (what a Final Cut export of the clips' own sound can express)."""
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise KeyError(reel_id)
    with _build_lock:
        key = (reel_id, subframe_audio)
        state = _state(reel)
        hit = _plans.get(key)
        if hit is not None and hit[0] == state and not (extract and hit[1].skipped):
            _plans.move_to_end(key)
            return replace(hit[1], reel=reel)  # the reel as it is now: its name, its overlays

        clips: list[Project] = []
        inputs: list[planner.ClipInput] = []
        grids: dict[str, fcpxml.ClipGrid] = {}
        skipped: list[dict] = []
        for cid in reel.clip_ids:
            p = storage.load_project(cid)
            if p is None:
                continue
            audio = storage.audio_path(cid)
            if not audio.exists():
                if not extract:
                    failed = p.status == ProjectStatus.error and p.error
                    skipped.append({"clip_id": cid, "name": p.name,
                                    "reason": f"it could not be processed: {p.error}" if failed else "not processed yet"})
                    continue
                audio = sources.ensure_audio(cid)
            try:
                feats, samples = clip_features(audio)
            except (audio_io.AudioIOError, OSError) as exc:
                if extract:
                    raise PlanError(f"the sound of “{p.name}” cannot be read: {exc}") from exc
                skipped.append({"clip_id": cid, "name": p.name, "reason": f"its sound cannot be read: {exc}"})
                continue
            grid = clip_grid(p)
            clips.append(p)
            grids[cid] = grid
            inputs.append(planner.ClipInput(p, feats, grid.fd, grid.n_frames, samples))

        adjust = {k: P.SeamAdjust.from_dict(v) for k, v in reel.seam_adjust.items()}
        plan = planner.plan_reel(inputs, plan_params(reel.plan_settings, subframe_audio=subframe_audio),
                                 adjust=adjust)
        bad = P.problems(plan.segments, plan.seams, plan.fds, plan.seq_fd, plan.params)
        if bad:
            raise PlanError("the edit plan is not sound: " + "; ".join(bad[:3]))
        out = ReelPlan(reel, plan, _tag(plan, clips), clips, grids, skipped, adjust)
        # Remembered under the state read before the clips were loaded: an edit
        # that landed while planning (clips are still being processed, say)
        # makes the next call plan again. So does reading a clip's frame count
        # or extracting its sound for the first time, which stores something on
        # the clip: one more plan, once, rather than a stale one.
        _plans[key] = (state, out)
        _plans.move_to_end(key)
        while len(_plans) > _PLANS_KEPT:
            _plans.popitem(last=False)
        return out


def forget(reel_id: str | None = None) -> None:
    """Drop remembered plans (of one reel, or all)."""
    with _build_lock:
        for key in [k for k in _plans if reel_id is None or k[0] == reel_id]:
            del _plans[key]


# ---- where a clip's picture is, for the preview ---------------------------------------

_PICTURE_NOTE = "picture.json"  # in the clip's folder: what was found out about its preview file
_picture_lock = threading.Lock()
_pictures: dict[str, tuple[tuple[int, int], dict]] = {}  # real path -> (stamp, what was found out)


def _picture_file(clip_id: str) -> tuple[str, Path] | None:
    """The file the preview shows for a clip (what `/api/projects/{id}/proxy`
    sends): its proxy, or its original while the proxy is not built yet."""
    proxy = storage.proxy_path(clip_id)
    if proxy.exists():
        return "proxy", proxy
    src = storage.find_source(clip_id)
    if src is not None and src.exists():
        return "original", src
    return None


def _measure_zero(path: Path) -> float:
    """Seconds into the file at which its first video frame is shown (0 when
    that cannot be measured)."""
    try:
        start = audio_io.media_start(path).video_s
    except (audio_io.AudioIOError, OSError, ValueError, KeyError, TypeError):
        start = None
    return round(float(start), 6) if start is not None else 0.0


def _original_late(clip_id: str) -> bool | None:
    """Does the picture of the clip's original start after its sound? None
    while the original cannot be read (its drive is unplugged)."""
    src = storage.find_source(clip_id)
    if src is None or not src.exists():
        return None
    try:
        st = audio_io.media_start(src)
    except (audio_io.AudioIOError, OSError, ValueError, KeyError, TypeError):
        return False  # this file does not tell: nothing to build again for
    return st.video_s is not None and st.audio_s is not None and st.video_s - st.audio_s > audio_io.START_TOL_S


def _look(clip_id: str, kind: str, real: Path) -> dict:
    """What there is to know about a clip's preview file (measured now)."""
    if kind == "original":
        return {"zero": _measure_zero(real)}
    if ffmpeg_utils.proxy_is_exact(real):
        return {"zero": 0.0, "stale": False}
    # A proxy from before proxies started at the first video frame. When the
    # original's picture starts after its sound, such a proxy begins with
    # repeated frames and shows every frame late: it has to be built again
    # (`stale`). Left open (None) until the original can be read.
    return {"zero": _measure_zero(real), "stale": _original_late(clip_id)}


def _picture_facts(clip_id: str) -> tuple[str, dict, tuple[int, int]] | None:
    """(proxy or original, what is known about that file, its stamp), looked
    at once per file and remembered in memory and in the clip's folder."""
    found = _picture_file(clip_id)
    if found is None:
        return None
    kind, path = found
    real = Path(os.path.realpath(path))
    stamp = _stamp(real)
    if stamp is None:
        return None
    key = str(real)
    with _picture_lock:
        hit = _pictures.get(key)
    facts = hit[1] if hit is not None and hit[0] == stamp else None
    note = storage.project_dir(clip_id) / _PICTURE_NOTE
    if facts is None:
        try:
            kept = json.loads(note.read_text())
            if kept.get("file") == key and tuple(kept.get("stamp", ())) == stamp \
                    and math.isfinite(float(kept["facts"]["zero"])):
                facts = dict(kept["facts"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    fresh = facts
    if facts is None:
        fresh = _look(clip_id, kind, real)
    elif kind == "proxy" and facts.get("stale") is None:
        late = _original_late(clip_id)  # the drive may be back
        if late is not None:
            fresh = {**facts, "stale": late}
    if fresh is not facts:
        facts = fresh
        try:
            tmp = note.with_name(f".{note.name}.{os.getpid()}.{threading.get_ident()}")
            tmp.write_text(json.dumps({"file": key, "stamp": list(stamp), "facts": facts}))
            os.replace(tmp, note)
        except OSError:
            pass  # remembered in memory only
    with _picture_lock:
        _pictures[key] = (stamp, facts)
    return kind, facts, stamp


def clip_picture(clip_id: str) -> dict | None:
    """Where the preview finds a clip's picture, or None when there is nothing
    to show (no proxy and the original's drive is unplugged).

    `zero`: the time in that file at which the clip's first frame is shown. A
    clip's source seconds count from its first video frame, and so does a
    proxy (`ffmpeg_utils.build_proxy`), but an original's clock starts with
    whichever of its sound and picture comes first: the moment `t` of the clip
    is at `zero + t` of the file. Found out once per file and remembered (in
    memory and in the clip's folder). The one file this is not exact for is a
    proxy that waits to be built again (`proxy_is_stale`): its frames are late
    by about the time its original's picture starts after its sound.
    `v` changes when the file does (the proxy got built): part of `url`, so a
    player never mixes the two."""
    found = _picture_facts(clip_id)
    if found is None:
        return None
    kind, facts, stamp = found
    v = hashlib.sha1(repr((kind, stamp)).encode()).hexdigest()[:10]
    return {"url": f"/api/projects/{clip_id}/proxy?v={v}", "kind": kind, "zero": facts["zero"], "v": v}


def clip_pictures(clip_ids: list[str]) -> dict[str, dict | None]:
    """`clip_picture` of several clips; the ones not looked at yet are looked
    at side by side."""
    if len(clip_ids) < 2:
        return {cid: clip_picture(cid) for cid in clip_ids}
    with ThreadPoolExecutor(max_workers=min(4, len(clip_ids))) as pool:
        return dict(zip(clip_ids, pool.map(clip_picture, clip_ids)))


def proxy_is_stale(clip_id: str) -> bool:
    """The clip has a proxy from before proxies started at the first video
    frame, and its original's picture starts after its sound: the proxy shows
    every frame late and must be built again. (False while that cannot be
    told because the original's drive is unplugged.)"""
    if not storage.proxy_path(clip_id).exists():
        return False
    found = _picture_facts(clip_id)
    return found is not None and found[0] == "proxy" and found[1].get("stale") is True


def proxy_checked(clip_id: str) -> bool:
    """Cheap: has this clip's proxy been looked at since it was written, and
    found good? (Nothing is read or measured here.)"""
    proxy = storage.proxy_path(clip_id)
    real = Path(os.path.realpath(proxy))
    stamp = _stamp(real)
    with _picture_lock:
        hit = _pictures.get(str(real))
    return stamp is not None and hit is not None and hit[0] == stamp and hit[1].get("stale") is False


# ---- overlays on the finished video's timeline ----------------------------------------

HIDDEN_NO_ASSET = "its file is no longer in the library"
HIDDEN_NO_CLIP = "its clip is not part of the video"
HIDDEN_CUT = "everything from its moment to the end of its clip was cut"


def overlay_rows(rp: ReelPlan) -> list[dict]:
    """The reel's overlays as the finished video shows them, in the order they
    start.

    An overlay is attached to a moment of a clip (`at`, source seconds), so it
    moves with the cut. `out_start`/`out_end` are where it starts and ends in
    the finished video (output seconds; it plays on across later cuts, to the
    end of the video at most). When its moment itself was cut out it starts at
    the next kept moment of the clip instead: `moved` says so and `moved_s` by
    how many source seconds. When nothing of the clip follows, when the clip
    is not in the plan or when its asset is gone it cannot be shown:
    `out_start` is None and `hidden` says why.
    `resolved`: where in the asset it starts and for how long it is shown once
    the defaults are filled in; `asset`: what the player needs to show it."""
    plan = rp.plan
    sd = Fraction(*plan.seq_fd)
    spans: dict[str, list[tuple[Fraction, Fraction, Fraction]]] = {}  # clip -> (source start, end, output start)
    pos = Fraction(0)
    for s in plan.segments:
        a = s.v_in * Fraction(*plan.fds[s.clip_id])
        length = s.n * sd
        spans.setdefault(s.clip_id, []).append((a, a + length, pos))
        pos += length
    total = pos
    assets: dict[str, object] = {}
    rows: list[dict] = []
    for ov in rp.reel.overlays:
        if ov.asset_id not in assets:
            assets[ov.asset_id] = storage.load_asset(ov.asset_id)
        asset = assets[ov.asset_id]
        res = overlays.resolved(ov, asset)
        start: Fraction | None = None
        moved_s = 0.0
        hidden = None
        if asset is None:
            hidden = HIDDEN_NO_ASSET
        elif ov.clip_id not in spans:
            hidden = HIDDEN_NO_CLIP
        else:
            at = Fraction(ov.at)
            for a, b, out in spans[ov.clip_id]:
                if at < b:  # the first kept part that ends after its moment
                    start = out + max(at - a, Fraction(0))
                    moved_s = max(0.0, float(a - at))
                    break
            else:
                hidden = HIDDEN_CUT
        end = None if start is None else min(start + Fraction(max(0.0, float(res["duration"]))), total)
        rows.append({
            **ov.model_dump(),
            "resolved": {"asset_in": _f(res["asset_in"]), "duration": _f(res["duration"])},
            "out_start": None if start is None else _f(start),
            "out_end": None if end is None else _f(end),
            "moved": bool(moved_s > 0.0),
            "moved_s": _f(moved_s),
            "hidden": hidden,
            "asset": None if asset is None else {
                "name": asset.name,
                "kind": asset.kind.value,
                "duration": asset.duration,
                "width": asset.width,
                "height": asset.height,
                "has_audio": asset.has_audio,
                "media_url": f"/api/library/{asset.id}/media",
                "thumb_url": f"/api/library/{asset.id}/thumb",
            },
        })
    rows.sort(key=lambda r: (r["out_start"] is None, r["out_start"] or 0.0))
    return rows


# ---- subtitles on the plan ------------------------------------------------------------


def subtitle_timeline(rp: ReelPlan) -> subtitles.Timeline:
    """Where the plan's pieces lie in the finished video, for timing the
    subtitles (`subtitle_store.build_reel_subtitles`). Its tag names the
    picture's layout only: changing how the sound is joined at a cut leaves
    the subtitles as they are."""
    h = hashlib.sha1()
    for s in rp.plan.segments:
        h.update(repr((s.clip_id, s.v_in, s.n)).encode())
    h.update(repr((tuple(rp.plan.seq_fd), sorted((k, tuple(v)) for k, v in rp.plan.fds.items()))).encode())
    return subtitles.Timeline(subtitles.pieces_from_plan(rp.plan), tuple(rp.plan.seq_fd), h.hexdigest()[:16])


def reel_subtitle_timeline(reel_id: str) -> subtitles.Timeline | None:
    """The timeline the reel's subtitles are timed on: its edit plan's. None
    when the plan holds none of the reel's clips (their sound was never
    extracted): the cut list's own layout is used then, as before there was a
    plan. `PlanError` when the reel cannot be planned."""
    try:
        rp = build(reel_id)
    except KeyError:
        return None
    return subtitle_timeline(rp) if rp.plan.segments else None


def subtitle_tag(reel_id: str) -> str | None:
    """The tag of the timeline the reel's subtitles have to be timed on now
    (`subtitle_store.out_of_date`); None when there is none to compare with."""
    try:
        timeline = reel_subtitle_timeline(reel_id)
    except PlanError:
        return None
    return None if timeline is None else timeline.tag


def timed_subtitles(rp: ReelPlan) -> dict | None:
    """The reel's subtitles timed on this plan ({"source", "tracks"}, as
    `subtitle_store.load` gives them). None when no subtitles were ever built
    for the reel.

    When the stored ones were built for another edit, or anything else they
    depend on has changed since, they are built again and stored: the spoken
    language and what was translated before; Claude is not asked for
    anything. That is done on the plan the preview plays. An export that lays
    the picture out a little differently (the clips' own sound in Final Cut:
    every cut on a whole frame) gets the subtitles of that plan, cue for cue
    as stored (lines, translations, hand edits), with their times moved onto
    its own pieces (`subtitle_store.retimed`); it stores nothing more."""
    timeline = subtitle_timeline(rp)
    stale = subtitle_store.out_of_date(rp.reel.id, timeline_tag=timeline.tag)
    if stale is None:
        return None
    if not stale["stale"]:
        return subtitle_store.load(rp.reel.id)
    if not rp.plan.params.subframe_audio:
        subs = timed_subtitles(build(rp.reel.id, extract=not rp.skipped))
        return None if subs is None else subtitle_store.retimed(subs, rp.clips, timeline)
    subtitle_store.build_reel_subtitles(rp.reel.id, translate=False, timeline=timeline)
    return subtitle_store.load(rp.reel.id)


def _on_grid(t: float, sd: Fraction) -> Fraction:
    """`t` seconds, put back exactly on the frame time it was rounded from
    (stored cue times keep four decimals) when it lies that close to one."""
    k = round(Fraction(t) / sd)
    return k * sd if abs(Fraction(t) - k * sd) < Fraction(2, 10000) else Fraction(t)


def _on_frame(t: float, sd: Fraction) -> float:
    """`_on_grid` as a float (`t` itself when it lies on no frame time)."""
    on = _on_grid(t, sd)
    return t if on == Fraction(t) else float(on)


def burn_cues(rp: ReelPlan, subs: dict | None, lang: str) -> tuple[list[video_render.BurnCue], list[str]]:
    """The cues of one subtitle language for drawing into the video, and a
    sentence about cues that cannot be drawn. `PlanError` when there are no
    subtitles in that language."""
    track = ((subs or {}).get("tracks") or {}).get(lang)
    if track is None:
        raise PlanError(f"there are no {lang_name(lang)} subtitles to put into the video: build them first")
    sd = Fraction(*rp.plan.seq_fd)
    cues = [video_render.BurnCue(_on_frame(c["start"], sd), _on_frame(c["end"], sd), tuple(c["lines"]))
            for c in track.get("cues") or [] if c.get("lines") and c["end"] > c["start"]]
    notes = []
    missing = sum(1 for c in track.get("cues") or [] if "untranslated" in (c.get("flags") or []))
    if missing:
        notes.append(f"{missing} of {len(track['cues'])} {lang_name(lang)} subtitles are not translated yet "
                     "and are missing in the video")
    return cues, notes


TITLES_AUTO = "auto"


def _subtitle_languages(data: dict) -> list[str]:
    """The reel's subtitle languages, as they are set now (the built tracks
    are these, or are made again with them when out of date)."""
    return subtitle_store.effective_settings(data, (data.get("source") or {}).get("lang") or "en")["languages"]


def check_title_language(reel_id: str, choice: str | None) -> None:
    """`PlanError` when `choice` (`export_final_cut`'s `subtitles`) names a
    language the reel cannot have titles in: unknown, no subtitles built, or
    not one of its subtitle languages. Cheap, for answering a request at once;
    the export checks again on the subtitles it then uses."""
    if choice is None or choice == TITLES_AUTO:
        return
    code = choice.strip().lower()
    if code not in LANG_NAMES:
        raise PlanError(f"unknown subtitle language {choice!r}")
    data = subtitle_store.load(reel_id)
    if not data.get("built_from") or data.get("source") is None:
        raise PlanError(f"there are no {lang_name(code)} subtitles for titles: build the subtitles first")
    langs = _subtitle_languages(data)
    if code not in langs:
        raise PlanError(f"there are no {lang_name(code)} subtitles for titles: the subtitles are in "
                        + ", ".join(lang_name(lg) for lg in langs))


def final_cut_titles(rp: ReelPlan, subs: dict | None, choice: str | None) -> tuple[TitleTrack | None, dict | None]:
    """What the Final Cut project's titles are made of: (the cues to write
    as titles, or None for the clips' transcript segments as before there
    were subtitles; what to report about them, or None when there are no
    titles at all).

    `choice` is a subtitle language, None for no titles, or "auto": the
    first of the reel's subtitle languages when subtitles were built, else
    the transcript. Cues not translated yet are left out (the export says how
    many). `subs` are the reel's subtitles timed on this plan
    (`timed_subtitles`). `PlanError` for a language without subtitles."""
    from . import fcpxml_plan

    sd = Fraction(*rp.plan.seq_fd)
    tracks = (subs or {}).get("tracks") or {}
    if choice is None:
        return fcpxml_plan.TitleTrack(""), None
    if choice == TITLES_AUTO:
        langs = _subtitle_languages(subtitle_store.load(rp.reel.id))
        lang = next((lg for lg in [*langs, *sorted(tracks)] if lg in tracks), None)
        if lang is None:
            spoken = subtitle_store.spoken_language(rp.clips)
            return None, {"from": "transcript", "lang": spoken, "name": lang_name(spoken)}
    else:
        check_title_language(rp.reel.id, choice)
        lang = choice.strip().lower()
        if lang not in tracks:  # (built meanwhile with other languages)
            raise PlanError(f"there are no {lang_name(lang)} subtitles for titles: build the subtitles first")
    cues = tuple(fcpxml_plan.TitleCue(_on_grid(c["start"], sd), _on_grid(c["end"], sd), tuple(c.get("lines") or ()))
                 for c in tracks[lang].get("cues") or [])
    return fcpxml_plan.TitleTrack(lang, cues), {"from": "subtitles", "lang": lang, "name": lang_name(lang)}


def write_subtitle_files(folder: Path, base: str, subs: dict | None) -> list[dict]:
    """The reel's subtitles as .srt files in `folder`, one per language that
    has any text: [{"lang", "name", "path"}]."""
    written = []
    for lang, track in sorted(((subs or {}).get("tracks") or {}).items()):
        if not any(c.get("text") for c in track.get("cues") or []):
            continue
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{base}.{lang}.srt"
        tmp = path.with_name(f".{path.name}.part")
        try:
            tmp.write_text(subtitles.to_srt(track["cues"]), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        written.append({"lang": lang, "name": lang_name(lang), "path": str(path)})
    return written


# ---- what the interface needs --------------------------------------------------------


def _f(x: Fraction | float) -> float:
    return round(float(x), 6)


def payload(rp: ReelPlan) -> dict:
    """The plan for the interface.

    `pieces`: what plays, in order: output seconds [out_start, out_end) show
    source seconds [src_start, src_end) of `clip_id` (the picture; the sound
    of the reel is one stream, see `sound`). Seconds are rounded to the
    microsecond; `frames` and `src_frame` are exact.
    `seams`: every join, with `at` (output seconds of the sound join),
    `cut_at` (output seconds of the picture cut), what was removed there, how
    confident the planner is that it sounds natural (`score` 0..1; `review`
    marks the ones worth hearing), the user's adjustment, if any, and
    `pause_limit` when the pause asked for there could not be had.
    `clips`: where each clip lies in the output and where its picture is
    found (`picture`, see `clip_picture`).
    `overlays`: see `overlay_rows`."""
    plan = rp.plan
    sd = Fraction(*plan.seq_fd)
    starts: list[Fraction] = []
    pos = Fraction(0)
    pieces: list[dict] = []
    for i, s in enumerate(plan.segments):
        cd = Fraction(*plan.fds[s.clip_id])
        starts.append(pos)
        length = s.n * sd
        pieces.append({
            "index": i,
            "clip_id": s.clip_id,
            "out_start": _f(pos),
            "out_end": _f(pos + length),
            "src_start": _f(s.v_in * cd),
            "src_end": _f(s.v_in * cd + length),
            "frames": s.n,          # its length in frames of the video (`frame`)
            "src_frame": s.v_in,    # its first frame in the clip (frames of the clip, see `clips`)
        })
        pos += length
    total = pos

    times = render.seam_times(plan)
    limits = plan.stats.get("pause_limits", {})
    seams: list[dict] = []
    for j, m in enumerate(plan.seams):
        left, right = plan.segments[m.left], plan.segments[m.left + 1]
        ad = rp.adjust.get(m.key)
        seams.append({
            "index": j,
            "key": m.key,
            "kind": m.kind,
            "left_piece": m.left,
            "left_clip": left.clip_id,
            "right_clip": right.clip_id,
            "at": _f(times[j]),
            "cut_at": _f(starts[m.left + 1]),
            "pause": _f(m.pause),
            "target_pause": _f(m.target_pause),
            "xfade": _f(m.xfade),
            "removed_s": _f(m.removed_s),
            "score": round(float(m.score), 3),
            "review": bool(m.score < plan.params.review_below),
            "flags": list(m.flags),
            "left_text": m.left_text,
            "right_text": m.right_text,
            "removed_text": m.removed_text,
            "adjust": ad.to_dict() if ad is not None and not ad.is_empty() else None,
            # a pause asked for by hand that the cut cannot have: which way it is
            # limited, the pause it got instead, the one asked for and what
            # stops each side (see planner._hand_why)
            "pause_limit": limits.get(m.key),
        })

    pictures = clip_pictures([p.id for p in rp.clips])
    by_clip: dict[str, list[dict]] = {}
    for x in pieces:
        by_clip.setdefault(x["clip_id"], []).append(x)
    clips: list[dict] = []
    for p in rp.clips:
        mine = by_clip.get(p.id, [])
        clips.append({
            "id": p.id,
            "name": p.name,
            "out_start": mine[0]["out_start"] if mine else None,
            "out_end": mine[-1]["out_end"] if mine else None,
            "pieces": len(mine),
            "frame": list(plan.fds[p.id]) if p.id in plan.fds else None,
            "source_missing": sources.is_missing(p.id),
            "no_sound": p.no_sound,
            "picture": pictures[p.id],
        })

    stats = plan.stats
    return {
        "tag": rp.tag,
        "frame": list(plan.seq_fd),
        "duration": _f(total),
        "settings": rp.reel.plan_settings.model_dump(),
        "pieces": pieces,
        "seams": seams,
        "clips": clips,
        "overlays": overlay_rows(rp),
        "skipped": rp.skipped,
        "stats": {
            "input_s": stats.get("input_s", 0.0),
            "output_s": stats.get("output_s", 0.0),
            "removed_s": stats.get("removed_s", 0.0),
            "cuts": len(seams),
            "to_review": sum(1 for s in seams if s["review"]),
            "kinds": stats.get("kinds", {}),
            "flags": stats.get("flags", {}),
            "adjusted": sum(1 for s in seams if s["adjust"]),
            "unused_adjust": stats.get("unused_adjust", []),
        },
    }


# ---- settings and what the user changed about single cuts ---------------------------


def update_settings(reel_id: str, changes: dict) -> Reel:
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise KeyError(reel_id)
    reel.plan_settings = PlanSettings.model_validate({**reel.plan_settings.model_dump(), **changes})
    storage.save_reel(reel)
    return reel


def adjust_seam(reel_id: str, key: str, changes: dict | None) -> Reel:
    """Store (or with `changes=None` forget) the user's adjustment of one cut.
    `changes` are `engine.plan.SeamAdjust` fields; the ones left out keep
    their stored value."""
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise KeyError(reel_id)
    if changes is None:
        reel.seam_adjust.pop(key, None)
    else:
        merged = {**reel.seam_adjust.get(key, {}), **changes}
        ad = P.SeamAdjust.from_dict(merged)
        if ad.pause is not None:
            if not math.isfinite(float(ad.pause)):
                raise PlanError("the pause must be a number of seconds")
            ad.pause = min(max(0.0, float(ad.pause)), MAX_ADJUST_PAUSE_S)
        ad.left_frames = max(-MAX_ADJUST_FRAMES, min(MAX_ADJUST_FRAMES, ad.left_frames))
        ad.right_frames = max(-MAX_ADJUST_FRAMES, min(MAX_ADJUST_FRAMES, ad.right_frames))
        if ad.breaths not in (None, "keep", "remove"):
            raise PlanError(f"breaths must be keep or remove, not {ad.breaths!r}")
        if ad.is_empty():
            reel.seam_adjust.pop(key, None)
        else:
            reel.seam_adjust[key] = ad.to_dict()
    storage.save_reel(reel)
    return reel


# ---- every clip's sound for the renderer ---------------------------------------------


def sound_dir() -> Path:
    return storage.MEDIA_DIR / "sound"


def render_wav_path(source: Path) -> Path:
    """Where the decoded sound of an original is kept. Named after the
    original's path, so clips made from the same file (the halves of a split)
    share it, and it is still found when the original's drive is unplugged."""
    real = os.path.realpath(source)
    return sound_dir() / (hashlib.sha1(real.encode("utf-8", "surrogateescape")).hexdigest()[:20] + ".wav")


def clear_leftovers() -> None:
    """Remove decoded sound that was left half-written, and decoded sound no
    clip uses any more (called at startup, when nothing is being decoded)."""
    folder = sound_dir()
    if not folder.is_dir():
        return
    wanted = set()
    for p in storage.list_projects():
        src = storage.find_source(p.id)
        if src is not None:
            wanted.add(render_wav_path(src).name)
    for f in folder.iterdir():
        half_written = f.name.startswith(".") and f.name.endswith(".part")
        if half_written or (f.suffix == ".wav" and f.name not in wanted):
            try:
                f.unlink()
            except OSError:
                pass


_decode_locks: dict[str, threading.Lock] = {}
_decode_guard = threading.Lock()


def _decode_lock(path: Path) -> threading.Lock:
    with _decode_guard:
        return _decode_locks.setdefault(str(path), threading.Lock())


def clip_render_wav(p: Project) -> Path | None:
    """The clip's sound at full quality (48 kHz, the original's channels) as
    a WAV, decoding it from the original when that has not been done. None
    when the original has no sound at all. `sources.SourceError` when it
    cannot be read and was never decoded."""
    src = storage.find_source(p.id)
    if src is None:
        raise sources.SourceError(status_code=404, detail="source not found")
    if p.audio_rate is None:  # read when the clip was added: no sound stream (silence needs no original)
        return None
    dst = render_wav_path(src)
    with _decode_lock(dst):
        if not src.exists():
            if dst.exists():
                return dst
            raise sources.SourceMissing(src)
        try:
            return render.ensure_render_wav(src, dst, SOUND_SR)
        except audio_io.AudioIOError as exc:
            raise PlanError(f"the sound of “{p.name}” cannot be decoded: {exc}") from exc


def full_sound_possible(clips: list[Project]) -> bool:
    """Every clip's original can be read, or was decoded earlier (a clip
    without a sound stream needs neither)."""
    for p in clips:
        if p.audio_rate is None:
            continue
        src = storage.find_source(p.id)
        if src is None or not (src.exists() or render_wav_path(src).exists()):
            return False
    return True


class ReelSound:
    """Each clip's sound as the renderer wants it (`render.AudioSource`):
    stereo at one rate. One-channel sound plays on both channels; of more than
    two channels the first two are used; a clip without sound is silence.

    `draft=False`: 48 kHz from the originals, decoded on first use.
    `draft=True`: the 16 kHz analysis sound (for listening while an original's
    drive is unplugged). Call `close()` (or use `with`)."""

    channels = SOUND_CHANNELS

    def __init__(self, clips: list[Project], *, draft: bool = False):
        self.draft = draft
        self.sr = DRAFT_SR if draft else SOUND_SR
        self._clips = {p.id: p for p in clips}
        self._readers: dict[str, audio_io.WavReader | None] = {}
        self._lock = threading.Lock()

    def _reader(self, clip_id: str) -> audio_io.WavReader | None:
        with self._lock:
            if clip_id in self._readers:
                return self._readers[clip_id]
        path = storage.audio_path(clip_id) if self.draft else clip_render_wav(self._clips[clip_id])
        reader = None
        if path is not None:
            reader = audio_io.WavReader(path)
            if reader.sr != self.sr:
                reader.close()
                raise PlanError(f"sound of clip {clip_id} is at {reader.sr} Hz, not {self.sr} Hz")
        with self._lock:
            if clip_id in self._readers:  # another thread was faster
                if reader is not None:
                    reader.close()
                return self._readers[clip_id]
            self._readers[clip_id] = reader
        return reader

    def prepare(self, progress=None) -> None:
        """Decode every clip's sound now (an export does this up front, so that
        a missing original is reported before anything is written)."""
        ids = list(self._clips)
        for i, cid in enumerate(ids):
            if progress is not None:
                progress(i / max(1, len(ids)), "decoding the clips' sound")
            self._reader(cid)

    def read(self, clip_id: str, start_s: float, end_s: float) -> np.ndarray:
        start, stop = int(round(start_s * self.sr)), int(round(end_s * self.sr))
        if stop < start:
            raise ValueError(f"end before start: [{start_s}, {end_s})")
        reader = self._reader(clip_id)
        if reader is None:
            return np.zeros((stop - start, self.channels), dtype=np.float32)
        x = reader.read(start, stop)
        if x.shape[1] == 1:
            return np.repeat(x, self.channels, axis=1)
        return np.ascontiguousarray(x[:, : self.channels])

    def close(self) -> None:
        with self._lock:
            readers, self._readers = self._readers, {}
        for r in readers.values():
            if r is not None:
                r.close()

    def __enter__(self) -> "ReelSound":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open_sound(rp: ReelPlan, *, draft: bool | None = None) -> ReelSound:
    """The reel's sound source: full quality when every original can be read
    (or was decoded before), else the analysis sound."""
    if draft is None:
        draft = not full_sound_possible(rp.clips)
    return ReelSound(rp.clips, draft=draft)


# ---- the finished sound as a byte stream ---------------------------------------------


def sound_frames(plan: P.EditPlan, sr: int) -> int:
    """Length of the finished sound in sample frames (as the renderer makes it)."""
    num, den = plan.seq_fd
    total = Fraction(sum(s.n for s in plan.segments) * num, den)
    return int(round(total * sr))


def wav_header(frames: int, sr: int, channels: int, bits: int = STREAM_BITS) -> bytes:
    block = channels * bits // 8
    data = min(frames * block, 0xFFFFFFFF - 36)
    return (b"RIFF" + struct.pack("<I", 36 + data) + b"WAVE"
            + b"fmt " + struct.pack("<IHHIIHH", 16, 1, channels, sr, sr * block, block, bits)
            + b"data" + struct.pack("<I", data))


def sound_size(plan: P.EditPlan, sr: int, channels: int = SOUND_CHANNELS) -> int:
    """Bytes of the finished sound as a 16-bit WAV file."""
    return WAV_HEADER_BYTES + sound_frames(plan, sr) * channels * (STREAM_BITS // 8)


def _pcm16(y: np.ndarray) -> bytes:
    return np.clip(np.rint(y * 32768.0), -32768, 32767).astype("<i2").tobytes()


def sound_stream(plan: P.EditPlan, sound: ReelSound, start: int, stop: int) -> Iterator[bytes]:
    """Bytes [start, stop) of the finished sound as a 16-bit WAV file,
    rendered as they are asked for. Closes `sound` when done or abandoned."""
    try:
        sr, ch = sound.sr, sound.channels
        frames = sound_frames(plan, sr)
        block = ch * (STREAM_BITS // 8)
        if start < WAV_HEADER_BYTES:
            head = wav_header(frames, sr, ch)
            yield head[start: min(stop, WAV_HEADER_BYTES)]
        a = max(start, WAV_HEADER_BYTES) - WAV_HEADER_BYTES  # data bytes [a, b)
        b = max(stop, WAV_HEADER_BYTES) - WAV_HEADER_BYTES
        if b <= a:
            return
        step = max(1, int(round(STREAM_BLOCK_S * sr)))
        k = a // block
        k_end = -(-b // block)  # first frame not needed
        while k < k_end:
            k1 = min(k + step, k_end)
            raw = _pcm16(render.render(plan, sound, t0=k / sr, t1=k1 / sr))
            lo = max(a - k * block, 0)
            hi = min(b - k * block, len(raw))
            yield raw[lo:hi]
            k = k1
    finally:
        sound.close()


def parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    """A `Range: bytes=...` header as [start, stop). None when there is no
    header or it is not one well-formed range (the whole file is sent then, as
    HTTP allows); ValueError when the range lies outside the file."""
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
    if m is None or m.group(1) == m.group(2) == "":
        return None
    first, last = m.groups()
    if first == "":  # the last N bytes
        if int(last) == 0:
            raise ValueError(f"range {header!r} is empty")
        return max(0, size - int(last)), size
    start = int(first)
    if last != "" and int(last) < start:
        return None
    if start >= size:
        raise ValueError(f"range {header!r} outside 0-{size - 1}")
    return start, size if last == "" else min(int(last) + 1, size)


# ---- warming up: decode the clips' sound before the preview needs it ----------------

_warming: dict[str, threading.Thread] = {}  # by reel id
_warming_guard = threading.Lock()


def warm_sound(rp: ReelPlan) -> threading.Thread | None:
    """Decode, in the background and one clip at a time, the full-quality sound
    of every planned clip that has not been decoded yet, so that playing the
    preview does not have to wait for it at each clip. Returns the thread that
    does it (None: one is running for this reel already, or nothing to do)."""
    todo = []
    for p in rp.clips:
        src = storage.find_source(p.id)
        if src is not None and src.exists() and p.audio_rate is not None and not render_wav_path(src).exists():
            todo.append(p)
    if not todo:
        return None
    reel_id = rp.reel.id

    def run() -> None:
        try:
            for p in todo:
                try:
                    clip_render_wav(p)
                except Exception as exc:  # noqa: BLE001 - best effort; the preview reports it when it gets there
                    print(f"decoding the sound of {p.id} failed: {exc}")
        finally:
            with _warming_guard:
                _warming.pop(reel_id, None)

    with _warming_guard:
        if reel_id in _warming:
            return None
        thread = threading.Thread(target=run, name=f"sound-{reel_id}", daemon=True)
        _warming[reel_id] = thread
    thread.start()
    return thread


# ---- export ---------------------------------------------------------------------------


def export_root() -> Path:
    """Where exports are written: `KITCUT_EXPORT_DIR`, else `~/Movies/kitcut`."""
    return Path(os.environ.get("KITCUT_EXPORT_DIR") or Path.home() / "Movies" / "kitcut")


def safe_filename(name: str, fallback: str = "kitcut") -> str:
    """A file or folder name made of `name`: letters of any language stay,
    path separators and characters a file system may refuse do not."""
    cleaned = "".join("_" if (c in '/\\:*?"<>|' or ord(c) < 32) else c for c in name).strip(" .")
    return cleaned[:120] or fallback


def export_folder(reel: Reel) -> Path:
    return export_root() / safe_filename(reel.name, reel.id)


# What exports write before a file is complete (hidden, next to where it goes):
# the Final Cut project and its soundtrack, the renderer's video and its work
# folder, the soundtrack made for a render.
_EXPORT_LEFTOVERS = re.compile(r"^\..+(\.part|\.[0-9a-f]{8}\.part\.(mp4|mov)|\.[0-9a-f]{8}\.work|\.sound\.wav)$")


def clear_export_leftovers() -> None:
    """Remove what an export that was killed left half-written in the export
    folders (called at startup, when nothing is being exported)."""
    root = export_root()
    if not root.is_dir():
        return
    for folder in root.iterdir():
        if not folder.is_dir() or folder.is_symlink():
            continue
        try:
            entries = list(folder.iterdir())
        except OSError:
            continue
        for f in entries:
            if not _EXPORT_LEFTOVERS.match(f.name):
                continue
            try:
                if f.is_dir() and not f.is_symlink():
                    shutil.rmtree(f, ignore_errors=True)
                else:
                    f.unlink()
            except OSError:
                pass


# What the name of a Final Cut project with the clips' own sound, and of the
# subtitle files timed for it, ends with ("Video (clips sound).fcpxml").
CLIPS_SOUND_NAME = " (clips sound)"


def export_final_cut(reel_id: str, *, sound: str = "rendered", transitions: bool = True,
                     subtitles: str | None = TITLES_AUTO, progress=None) -> dict:
    """Write the reel as a Final Cut project into its export folder.

    sound="rendered": the finished soundtrack is rendered next to the project
    and the project plays it, piece by piece under the picture (exactly what
    the preview plays). sound="clips": every piece plays its own clip's sound
    with short fades at the cuts (stays editable in Final Cut; the cuts sit on
    picture frames). That project runs a little differently from the finished
    video, so it and its subtitle files are named apart (`CLIPS_SOUND_NAME`):
    files that share a name share a timeline.

    `subtitles` chooses the titles (`final_cut_titles`): a subtitle language
    of the reel (one title per cue), None (no titles) or "auto". The
    subtitles are timed on the plan of this export (`timed_subtitles`): when
    they were built for another edit, or the transcript changed since, they
    are made again without Claude (translations made earlier are kept, cues
    not translated yet are left out) and a warning says so.

    Returns where the files are, what the titles are (`titles`: from
    "subtitles" or the "transcript", the language and how many; None without
    titles) and what could not be exported exactly as planned."""
    from . import fcpxml_plan  # here: it imports the older exporter, which this module is imported by

    if sound not in fcpxml_plan.AUDIO_MODES:
        raise PlanError(f"unknown sound mode {sound!r}")

    def step(fraction: float, message: str) -> None:
        if progress is not None:
            progress(fraction, message)

    step(0.02, "planning the cuts")
    rp = build(reel_id, subframe_audio=(sound == "rendered"), extract=True)
    if not rp.plan.segments:
        raise PlanError("there is nothing to export: the video has no clips, or everything is cut")
    pairs: list[tuple[Project, Path]] = []
    for p in rp.clips:
        src = storage.find_source(p.id)
        if src is None:
            raise PlanError(f"“{p.name}” has no source file")
        sources.check_exportable(p, src)
        pairs.append((p, src))
    # the titles before the soundtrack: a language without subtitles is
    # reported before anything is rendered
    stale = subtitle_store.out_of_date(rp.reel.id, timeline_tag=subtitle_timeline(rp).tag)
    subs = timed_subtitles(rp)
    title_track, titles = final_cut_titles(rp, subs, subtitles)
    notes = []
    if titles is not None and titles["from"] == "subtitles" and stale is not None:
        # a different edit alone only moves them; the rest changes what they say
        reasons = [r for r in stale["reasons"] if r != "the edit changed"]
        if reasons:
            notes.append({"code": "subtitles_out_of_date", "message": (
                "The subtitles were out of date (" + "; ".join(reasons) + "): the titles were made again from "
                "the transcript as it is now, with the translations made before. Build the subtitles again to "
                "translate what is new.")})

    folder = export_folder(rp.reel)
    base = safe_filename(rp.reel.name, rp.reel.id)
    if sound == "clips":
        # every cut on a whole frame: seconds away from the finished video by
        # the end of a long one. Its subtitle files must not replace the
        # video's (nor the project of the finished sound), so it has its own name
        base += CLIPS_SOUND_NAME
    soundtrack: Path | None = None
    sound_info: dict | None = None
    if sound == "rendered":
        with ReelSound(rp.clips, draft=False) as snd:
            # first, so that an original that cannot be read is reported before
            # anything is written
            snd.prepare(lambda f, m: step(0.05 + 0.45 * f, m))
            step(0.5, "rendering the soundtrack")
            folder.mkdir(parents=True, exist_ok=True)
            # the tag in the name: a Final Cut project made from an earlier
            # export keeps pointing at the sound it was made with
            soundtrack = folder / f"{base} sound {rp.tag[:8]}.wav"
            tmp = soundtrack.with_name(f".{soundtrack.name}.part")
            try:
                sound_info = render.render_to_wav(rp.plan, snd, tmp)
                os.replace(tmp, soundtrack)
            finally:
                tmp.unlink(missing_ok=True)
    step(0.9, "writing the Final Cut project")
    options = fcpxml_plan.ExportOptions(audio=sound, fades=True, split_edits=False, transitions=transitions)
    try:
        result = fcpxml_plan.export_reel_from_plan(rp.reel, pairs, rp.plan, options, soundtrack=soundtrack,
                                                   titles=title_track)
    except ValueError as exc:
        raise PlanError(str(exc)) from exc
    folder.mkdir(parents=True, exist_ok=True)
    xml_path = folder / f"{base}.fcpxml"
    tmp = xml_path.with_name(f".{xml_path.name}.part")
    try:
        tmp.write_text(result.xml, encoding="utf-8")
        os.replace(tmp, xml_path)
    finally:
        tmp.unlink(missing_ok=True)
    subtitle_files = write_subtitle_files(folder, base, subs)
    step(1.0, "done")
    return {
        "folder": str(folder),
        "fcpxml": str(xml_path),
        "subtitles": subtitle_files,
        "titles": None if titles is None else {**titles, "count": result.titles},
        "soundtrack": str(soundtrack) if soundtrack is not None else None,
        "sound": sound,
        "transitions": transitions,
        "duration": _f(Fraction(sum(s.n for s in rp.plan.segments)) * Fraction(*rp.plan.seq_fd)),
        "cuts": len(rp.plan.seams),
        "peak_db": None if sound_info is None or sound_info["peak_db"] == float("-inf")
        else round(sound_info["peak_db"], 1),
        "clipped": 0 if sound_info is None else sound_info["clipped"],
        "warnings": notes + [{"code": w.code, "message": w.message} for w in result.warnings],
        "tag": rp.tag,
    }


VIDEO_QUALITIES = ("draft", "good", "high")
VIDEO_CODECS = ("h264", "hevc")


class ExportStopped(PlanError):
    """The export was stopped on request; nothing was left behind."""


def render_overlays(rp: ReelPlan) -> tuple[list[video_render.Overlay], list[str]]:
    """The reel's overlays as the video renderer takes them (`overlay_rows`:
    where the preview shows them), and a sentence about each one that cannot
    be shown."""
    shown: list[video_render.Overlay] = []
    left_out: list[str] = []
    for row in overlay_rows(rp):
        name = row["asset"]["name"] if row["asset"] is not None else "an overlay"
        if row["hidden"] is not None:
            left_out.append(f"“{name}” is not in the video: {row['hidden']}")
            continue
        path = storage.find_asset_source(row["asset_id"])
        if path is None or not path.exists():
            left_out.append(f"“{name}” is not in the video: {HIDDEN_NO_ASSET}")
            continue
        length = row["out_end"] - row["out_start"]
        if length <= 0:  # it starts with the video's last frame
            left_out.append(f"“{name}” is not in the video: it starts where the video ends")
            continue
        shown.append(video_render.Overlay(
            path=path, start_s=row["out_start"], duration_s=length, media_start_s=row["resolved"]["asset_in"],
            mode=row["mode"], x=row["x"], y=row["y"], w=row["w"], volume=row["volume"], duck_db=row["duck_db"],
            loop=row["loop"]))
    return shown, left_out


def export_video(reel_id: str, *, quality: str = "high", codec: str = "h264", burn_subtitles: str | None = None,
                 progress=None, is_cancelled=None) -> dict:
    """Render the reel as a finished video file into its export folder: the
    planned cuts frame by frame, the finished soundtrack (exactly what the
    preview plays) and the reel's overlays, at the first clip's size and
    rate. Every original has to be reachable.

    The reel's subtitles, when it has any, are written next to the video as
    .srt files, one per language; `burn_subtitles` names the language that is
    also drawn into the picture (None: none).

    `is_cancelled()` is asked all the while; once it says yes the work stops,
    nothing is left behind and `ExportStopped` is raised. An earlier video of
    the same name stays as it is until the new one is complete. Returns where
    the file is and what could not be made exactly as planned."""
    if quality not in VIDEO_QUALITIES:
        raise PlanError(f"unknown video quality {quality!r}")
    if codec not in VIDEO_CODECS:
        raise PlanError(f"unknown video format {codec!r}")

    def tell(fraction: float, message: str) -> None:
        if progress is not None:
            progress(fraction, message)

    def step(fraction: float, message: str) -> None:
        if is_cancelled is not None and is_cancelled():
            raise ExportStopped("the render was stopped")
        tell(fraction, message)

    step(0.01, "planning the cuts")
    rp = build(reel_id, subframe_audio=True, extract=True)
    if not rp.plan.segments:
        raise PlanError("there is nothing to render: the video has no clips, or everything is cut")
    originals: dict[str, Path] = {}
    for p in rp.clips:
        src = storage.find_source(p.id)
        if src is None:
            raise PlanError(f"“{p.name}” has no source file")
        if not src.exists():
            raise sources.SourceError(
                status_code=409, detail=f"{sources.MISSING} to render “{p.name}” ({sources.link_target(src)})")
        originals[p.id] = src
    shown, left_out = render_overlays(rp)
    subs = timed_subtitles(rp)
    cues, untranslated = burn_cues(rp, subs, burn_subtitles) if burn_subtitles is not None else ([], [])

    folder = export_folder(rp.reel)
    base = safe_filename(rp.reel.name, rp.reel.id)
    out = folder / f"{base}.mp4"
    soundtrack: Path | None = None
    try:
        with ReelSound(rp.clips, draft=False) as snd:
            # first, so that a sound that cannot be decoded is reported before
            # anything is written
            snd.prepare(lambda f, m: step(0.02 + 0.08 * f, m))
            step(0.1, "rendering the soundtrack")
            folder.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=".", suffix=".sound.wav", dir=folder)
            os.close(fd)
            soundtrack = Path(name)
            sound_info = render.render_to_wav(rp.plan, snd, soundtrack)
        step(0.15, "starting the video")
        try:
            report = video_render.render_video(
                rp.plan, originals, soundtrack, out,
                options=video_render.VideoOptions(codec=codec, quality=quality),
                subtitles=cues,
                overlays=shown,
                # (the renderer asks `is_cancelled` itself, and stops its programs when it says yes)
                progress=lambda f, m: tell(0.15 + 0.85 * f, m[:1].lower() + m[1:]),
                is_cancelled=is_cancelled)
        except video_render.VideoRenderCancelled:
            raise ExportStopped("the render was stopped") from None
        except video_render.VideoRenderError as exc:
            raise PlanError(str(exc)) from exc
        except ValueError as exc:  # something about the plan or an overlay the renderer cannot take
            raise PlanError(f"the video cannot be rendered: {exc}") from exc
    finally:
        if soundtrack is not None:
            soundtrack.unlink(missing_ok=True)
    return {
        "folder": str(folder),
        "video": str(report.path),
        "subtitles": write_subtitle_files(folder, base, subs),
        "burned_subtitles": burn_subtitles,
        "quality": quality,
        "codec": codec,
        "duration": _f(report.duration_s),
        "frames": report.frames,
        "width": report.width,
        "height": report.height,
        "fps": _f(Fraction(report.fps)),
        "size_bytes": report.path.stat().st_size,
        "encoder": report.encoder,
        "elapsed": round(report.elapsed_s, 1),
        "cuts": len(rp.plan.seams),
        "overlays": len(shown),
        "peak_db": None if sound_info["peak_db"] == float("-inf") else round(sound_info["peak_db"], 1),
        "clipped": sound_info["clipped"],
        "warnings": ([{"code": "overlay_left_out", "message": m} for m in left_out]
                     + [{"code": "subtitles_untranslated", "message": m} for m in untranslated]
                     + [{"code": "render", "message": m} for m in report.warnings]),
        "tag": rp.tag,
    }
