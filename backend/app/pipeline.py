"""Processing a whole reel on the server, so it keeps going when the browser
tab is closed.

Per clip, in the reel's running order:

  audio          extract the 16 kHz WAV (ffmpeg, cheap; AUDIO_JOBS clips at
                 once, running ahead of the recogniser)
  transcribing   speech recognition + speech detection (`main.transcribe_clip`,
                 the same code the per-clip "Transcribe" button runs). The
                 bottleneck: one clip at a time across the whole server.
  cutting        apply the reel's cut settings (`main._apply_cut_params`, which
                 the editor used to trigger from the browser after each
                 transcription; it keeps hand edits)
  done           ready to review; the editor shows it as it lands

`queued` is a clip waiting for one of these, `error` a clip that failed (the
others carry on), `skipped` a clip with nothing to do (already processed, a
library clip, or removed from the reel during the run).

Playback proxies are built alongside, at low priority and a few at a time
(`main._enqueue_proxy`, `ffmpeg_utils.proxy_concurrency`).

After the last clip, the reel-wide steps in REEL_STEPS run in order.

Cancel lets the step that is running finish (a recogniser run cannot be
stopped halfway without losing it, and a clip whose transcription finished
still gets its cut settings, a second or two), then starts nothing new:
finished clips stay as they are.

A run's state lives in memory (`GET /api/reels/{id}/process`) and is pushed
as a "process" job over the existing `/ws/jobs/{job_id}` socket, the full
status riding in the event's `detail`. A restarted server has no run; clips
a crash left mid-transcription are reset by `recover_interrupted`.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from . import autoclean, storage
from . import transcribe as asr
from .jobs import Job, JobState, jobs
from .models import Project, ProjectStatus

log = logging.getLogger("kitcut.pipeline")

router = APIRouter()

CLIP_STAGES = ("queued", "audio", "transcribing", "cutting", "done", "error", "skipped")
ACTIVE_STAGES = ("audio", "transcribing", "cutting")
FINAL_STAGES = ("done", "error", "skipped")

# Audio extraction only decodes the sound track: a few at once keep the
# recogniser fed without competing with it. One recogniser run at a time, for
# the whole server (main.transcribe_clip also holds a lock, which covers the
# per-clip button). Cut settings are cheap and run beside the recogniser.
AUDIO_JOBS = max(1, int(os.environ.get("KITCUT_AUDIO_JOBS", "3")))
_AUDIO_POOL = ThreadPoolExecutor(AUDIO_JOBS, thread_name_prefix="kitcut-audio")
_ASR_POOL = ThreadPoolExecutor(1, thread_name_prefix="kitcut-asr")
_CUT_POOL = ThreadPoolExecutor(2, thread_name_prefix="kitcut-cut")

EMIT_INTERVAL_S = 0.25  # at most this often for progress-only updates
CLIPS_SHARE = 0.9  # of the overall bar when reel-wide steps follow

ProgressFn = Callable[[float, str], None]
CancelledFn = Callable[[], bool]


def _main():
    """The app module, imported late: it imports this module at start-up."""
    from . import main

    return main


# ---- run state ----------------------------------------------------------------------


@dataclass
class Options:
    model_size: str
    language: str | None  # None = auto-detect
    autoclean: bool = True
    use_llm: bool = True  # False: the clean-up runs its word list only
    # passed to the recogniser (names/terms it should spell right); nothing
    # sets it yet, a glossary will
    initial_prompt: str | None = None


@dataclass
class ClipRun:
    id: str
    name: str
    duration: float
    stage: str = "queued"
    progress: float = 0.0  # within the stage, 0..1
    message: str = ""
    error: str | None = None
    note: str | None = None  # why it was skipped, or what is left to do
    needs: str = "all"  # "all": audio→transcribe→cut; "cut": already transcribed

    def fraction(self) -> float:
        """How much of this clip's work is behind it, for the overall bar."""
        if self.stage in FINAL_STAGES:
            return 1.0
        if self.stage == "audio":
            return 0.05 * self.progress
        if self.stage == "transcribing":
            return 0.1 + 0.8 * self.progress
        if self.stage == "cutting":
            return 0.9 + 0.1 * self.progress
        return 0.0


@dataclass
class StepRun:
    name: str
    label: str
    state: str = "pending"  # pending | running | done | skipped | error | cancelled
    progress: float = 0.0
    message: str = ""
    summary: str | None = None  # one line for the UI ("23 removed, 4 to check")
    note: str | None = None  # something the user should know (e.g. Claude not used)
    result: dict | None = None
    error: str | None = None


@dataclass
class RunContext:
    """What a reel-wide step gets to look at."""

    reel_id: str
    options: Options
    processed: list[str]  # clips transcribed or cut in this run
    ready: list[str]  # clips with a transcript, in running order


# ---- reel-wide steps ------------------------------------------------------------------


@dataclass(frozen=True)
class ReelStep:
    """A step that runs once over the whole reel after the last clip.

    `skip_reason(ctx)` returns why the step should not run this time, or None
    to run it. `run(ctx, progress, cancelled)` does the work (a coroutine; wrap
    blocking code in `asyncio.to_thread` or use `jobs.run`), raises on failure,
    and returns {"summary": str, "note": str | None, ...} for the status."""

    name: str
    label: str
    skip_reason: Callable[[RunContext], str | None]
    run: Callable[[RunContext, ProgressFn, CancelledFn], Awaitable[dict]]


def _autoclean_skip(ctx: RunContext) -> str | None:
    if not ctx.options.autoclean:
        return "turned off"
    if not ctx.ready:
        return "no transcribed clips"
    if not ctx.processed and autoclean.load_result(ctx.reel_id) is not None:
        # nothing new since the last clean-up: running it again would only
        # re-apply suggestions the user may have reverted on purpose
        return "no new clips since the last clean-up"
    return None


async def _autoclean_run(ctx: RunContext, progress: ProgressFn, cancelled: CancelledFn) -> dict:
    """The clean-up (`autoclean.py`) with every unflagged suggestion at or
    above the default confidence applied. It is registered as the reel's
    autoclean job, so GET /api/reels/{id}/autoclean shows it running."""
    main = _main()
    # one clean-up per reel at a time: wait for one the user started
    while True:
        other = jobs.get(main._autoclean_jobs.get(ctx.reel_id, ""))
        if other is None or other.state not in (JobState.pending, JobState.running):
            break
        progress(0.0, "waiting for the clean-up already running")
        await asyncio.sleep(0.5)

    work = autoclean.make_work(
        ctx.reel_id,
        use_llm=ctx.options.use_llm,
        auto_apply=True,
        min_confidence=autoclean.DEFAULT_MIN_CONFIDENCE,
    )

    def tracked(job_progress: ProgressFn, job_cancelled: CancelledFn) -> dict:
        def both(value: float, message: str = "") -> None:
            job_progress(value, message)
            progress(value, message)

        return work(both, lambda: job_cancelled() or cancelled())

    job = jobs.create("autoclean")
    main._autoclean_jobs[ctx.reel_id] = job.id
    await jobs.run(job, tracked)
    if job.state == JobState.error:
        if cancelled():
            raise autoclean.Cancelled(job.error or "cancelled")
        raise RuntimeError(job.error or "clean-up failed")

    result = autoclean.load_result(ctx.reel_id) or {}
    counts = result.get("counts") or {}
    note = None
    if result.get("engine") != "claude":
        info = result.get("llm") or {}
        if not ctx.options.use_llm:
            reason = "turned off for this run"
        else:
            reason = info.get("error") or "no answer"
        reason = reason.strip().rstrip(".")
        note = (
            "Claude was not used, so only the built-in list of filler sounds and "
            f"repeated words was checked. Reason: {reason}."
        )
    return {
        "summary": f"{counts.get('applied', 0)} removed, {counts.get('suggested', 0)} to check",
        "note": note,
        "counts": counts,
        "engine": result.get("engine"),
        "warnings": result.get("warnings", []),
    }


# The reel-wide steps, in order. A transcript proofreading step belongs
# BEFORE the clean-up (the clean-up reads the words, so it should see the
# corrected ones): add its ReelStep as the first entry of this list.
REEL_STEPS: list[ReelStep] = [
    ReelStep("autoclean", "Clean-up", _autoclean_skip, _autoclean_run),
]


# ---- one run ----------------------------------------------------------------------------


def _cuts_applied(p: Project) -> bool:
    """Cut settings were applied since the transcription (cuts.reconcile_cuts
    always sets these)."""
    return p.auto_history is not None or bool(p.silences)


def _classify(p: Project) -> tuple[str, str | None, str]:
    """(stage, note, needs) of a clip at the start of a run."""
    if p.asset_id:
        return "skipped", "library clip, nothing to transcribe", "none"
    if p.status in (ProjectStatus.extracting, ProjectStatus.transcribing):
        return "skipped", "being transcribed separately", "none"
    if p.status == ProjectStatus.transcribed:
        if _cuts_applied(p):
            return "skipped", "already processed", "none"
        return "queued", "transcribed; cut settings still to apply", "cut"
    return "queued", None, "all"


def _in_reel(reel_id: str, clip_id: str) -> bool:
    reel = storage.load_reel(reel_id)
    return (
        reel is not None
        and clip_id in reel.clip_ids
        and storage.project_json_path(clip_id).exists()
    )


class _Removed(Exception):
    """The clip left the reel (or was deleted) during the run."""


def _error_text(exc: BaseException) -> str:
    text = str(exc).strip() or type(exc).__name__
    return text.splitlines()[-1] if "\n" in text else text


class ReelRun:
    def __init__(self, reel_id: str, options: Options):
        self.reel_id = reel_id
        self.options = options
        self.job: Job = jobs.create("process")
        self.clips: dict[str, ClipRun] = {}  # running order at the time each joined
        self.steps = [StepRun(s.name, s.label) for s in REEL_STEPS]
        self.state = "running"  # running | done | cancelled | error
        self.error: str | None = None
        self.cancel_requested = False
        self.started_at = time.time()
        self.finished_at: float | None = None
        self.processed: list[str] = []
        self.loop = asyncio.get_running_loop()
        self.task: asyncio.Task | None = None
        self._last_emit = 0.0
        self._flush_scheduled = False

    # ---- state --------------------------------------------------------------------

    def cancelled(self) -> bool:
        # also honours the generic POST /api/jobs/{job_id}/cancel
        return self.cancel_requested or self.job.cancel_requested

    def progress(self) -> float:
        clips = list(self.clips.values())
        weight = sum(max(c.duration, 1.0) for c in clips)
        done = sum(c.fraction() * max(c.duration, 1.0) for c in clips)
        clip_part = done / weight if weight else 1.0
        if self.state != "running":
            return 1.0 if self.state == "done" else round(clip_part, 4)
        if not self.steps:
            return round(clip_part, 4)
        step_part = sum(
            1.0 if s.state not in ("pending", "running") else s.progress for s in self.steps
        ) / len(self.steps)
        return round(CLIPS_SHARE * clip_part + (1 - CLIPS_SHARE) * step_part, 4)

    def message(self) -> str:
        clips = list(self.clips.values())
        ready = sum(1 for c in clips if c.stage == "done" or c.note == "already processed")
        if self.state == "done":
            return f"done: {ready} of {len(clips)} clips ready"
        if self.state == "cancelled":
            return f"cancelled: {ready} of {len(clips)} clips ready"
        if self.state == "error":
            return f"stopped by an error: {self.error}"
        if self.cancel_requested:
            return "cancelling after the current step…"
        running = next((s for s in self.steps if s.state == "running"), None)
        if running is not None:
            return f"{running.label.lower()}: {running.message}".rstrip(": ")
        current = next((c for c in clips if c.stage == "transcribing"), None)
        if current is not None:
            pos = list(self.clips).index(current.id) + 1
            return f"transcribing {pos} of {len(clips)}: {current.name}"
        if any(c.stage in ACTIVE_STAGES for c in clips):
            return "preparing clips"
        return "starting"

    def status(self) -> dict:
        main = _main()
        clips = []
        for c in self.clips.values():
            clips.append({
                "id": c.id,
                "name": c.name,
                "duration": c.duration,
                "stage": c.stage,
                "progress": round(c.progress, 3),
                "message": c.message,
                "error": c.error,
                "note": c.note,
                "proxy": _proxy_state(main, c.id),
            })
        counts = {s: 0 for s in CLIP_STAGES}
        for c in self.clips.values():
            counts[c.stage] += 1
        counts["total"] = len(self.clips)
        return {
            "reel_id": self.reel_id,
            "job_id": self.job.id,
            "state": self.state,
            "cancel_requested": self.cancel_requested,
            "progress": self.progress(),
            "message": self.message(),
            "error": self.error,
            "options": {
                "model_size": self.options.model_size,
                "language": self.options.language,
                "autoclean": self.options.autoclean,
            },
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "counts": counts,
            "clips": clips,
            "reel_steps": [
                {
                    "name": s.name,
                    "label": s.label,
                    "state": s.state,
                    "progress": round(s.progress, 3),
                    "message": s.message,
                    "summary": s.summary,
                    "note": s.note,
                    "error": s.error,
                    "result": s.result,
                }
                for s in self.steps
            ],
        }

    # ---- notifications (event-loop thread only) -----------------------------------------

    def changed(self, force: bool = False) -> None:
        """Push the status to the job's listeners: now for stage changes
        (`force`), at most every EMIT_INTERVAL_S for progress ticks — with a
        trailing push so the last tick is never lost."""
        now = time.monotonic()
        if force or now - self._last_emit >= EMIT_INTERVAL_S:
            self._publish()
        elif not self._flush_scheduled:
            self._flush_scheduled = True
            self.loop.call_later(EMIT_INTERVAL_S - (now - self._last_emit), self._flush)

    def _flush(self) -> None:
        self._flush_scheduled = False
        self._publish()

    def _publish(self) -> None:
        self._last_emit = time.monotonic()
        status = self.status()
        self.job.progress = status["progress"]
        self.job.message = status["message"]
        self.job.detail = status
        jobs.publish(self.job)

    def post(self, fn: Callable[[], None]) -> None:
        """Run `fn` on the event loop (from a worker thread)."""
        self.loop.call_soon_threadsafe(fn)

    def set_stage(self, c: ClipRun, stage: str, **fields) -> None:
        c.stage = stage
        c.progress = fields.pop("progress", 0.0)
        c.message = fields.pop("message", "")
        for k, v in fields.items():
            setattr(c, k, v)
        self.changed(force=True)

    # ---- the clip list ---------------------------------------------------------------

    def sync_clips(self) -> list[str]:
        """Take in clips added to the reel since the last look (in running
        order) and mark clips that left it. Returns the ids taken in; None
        when the reel itself is gone."""
        reel = storage.load_reel(self.reel_id)
        if reel is None:
            for c in self.clips.values():
                if c.stage not in FINAL_STAGES:
                    self.set_stage(c, "skipped", note="the reel was deleted")
            return None  # type: ignore[return-value]
        added: list[str] = []
        for cid in reel.clip_ids:
            if cid in self.clips:
                continue
            p = storage.load_project(cid)
            if p is None:
                continue
            stage, note, needs = _classify(p)
            self.clips[cid] = ClipRun(
                id=cid, name=p.name, duration=float(p.effective_duration() or 0.0),
                stage=stage, note=note, needs=needs,
            )
            added.append(cid)
        present = set(reel.clip_ids)
        for c in self.clips.values():
            if c.id not in present and c.stage not in FINAL_STAGES:
                self.set_stage(c, "skipped", note="removed from the reel")
        if added:
            self.changed(force=True)
        return added


def _proxy_state(main, clip_id: str) -> str:
    if storage.proxy_path(clip_id).exists():
        return "ready"
    if clip_id in main._proxy_inflight:
        return "building"
    return "none"


# ---- stages ---------------------------------------------------------------------------------


def _remember_export_probe(clip_id: str) -> None:
    """Read the source's start timecode and frame count now, while its drive
    is connected: they are cached on the clip, and the FCPXML export can then
    be made even after the drive is unplugged (see sources.check_exportable)."""
    from . import fcpxml

    p = storage.load_project(clip_id)
    src = storage.find_source(clip_id)
    if p is None or src is None or not src.exists() or p.probe_fp is not None:
        return
    try:
        fcpxml._probe_meta(p, src)
    except Exception as exc:  # noqa: BLE001 - only a cache; export probes again
        log.warning("probing %s for export failed: %s", clip_id, exc)


def _measure_sound(clip_id: str) -> None:
    """Measure the clip's sound for the edit plan now. The measurements are
    kept next to the sound and in memory, so the reel's first plan does not
    have to wait for them (about a second per four minutes of footage)."""
    from . import planning

    try:
        planning.clip_features(storage.audio_path(clip_id))
    except Exception as exc:  # noqa: BLE001 - only a head start; the plan measures by itself
        log.warning("measuring the sound of %s failed: %s", clip_id, exc)


async def _audio_stage(run: ReelRun, c: ClipRun) -> None:
    """Extract the clip's audio ahead of the recogniser. Never raises: the
    outcome is in the clip's stage (back to `queued` once the audio is ready,
    `error` or `skipped` otherwise)."""
    from . import sources

    finished = False

    def show_extracting() -> None:
        # posted from the worker, so it can land after this stage has ended
        # (work that finishes at once, e.g. audio already extracted, resolves
        # the await before posted callbacks run)
        if not finished and c.stage == "queued":
            run.set_stage(c, "audio", message="extracting audio")

    def work() -> bool:
        if run.cancelled():  # queued work after a cancel ends here at once
            return False
        if not _in_reel(run.reel_id, c.id):
            raise _Removed()
        run.post(show_extracting)
        sources.ensure_audio(c.id, fresh=True)
        _remember_export_probe(c.id)
        _measure_sound(c.id)
        return True

    try:
        ready = await run.loop.run_in_executor(_AUDIO_POOL, work)
    except _Removed:
        run.set_stage(c, "skipped", note="removed from the reel")
        return
    except Exception as exc:  # noqa: BLE001 - one clip's failure stays with that clip
        run.set_stage(c, "error", error=_error_text(exc))
        return
    finally:
        finished = True
    if ready and c.stage in ("queued", "audio"):
        run.set_stage(c, "queued", message="audio ready")


async def _transcribe_stage(run: ReelRun, c: ClipRun) -> bool:
    """Recognise the clip's speech. True when it now has a transcript."""
    main = _main()
    if not _in_reel(run.reel_id, c.id):
        run.set_stage(c, "skipped", note="removed from the reel")
        return False
    run.set_stage(c, "transcribing", message="starting")

    def progress(value: float, message: str = "") -> None:
        def apply() -> None:
            if c.stage == "transcribing":
                c.progress = max(0.0, min(1.0, value))
                c.message = message
                run.changed()

        run.post(apply)

    o = run.options

    def work() -> dict:
        # never cancelled midway: cancel takes effect after this clip
        return main.transcribe_clip(
            c.id, o.model_size, o.language, progress, lambda: False,
            initial_prompt=o.initial_prompt,
        )

    try:
        result = await run.loop.run_in_executor(_ASR_POOL, work)
    except Exception as exc:  # noqa: BLE001
        if not _in_reel(run.reel_id, c.id):
            run.set_stage(c, "skipped", note="removed from the reel")
        else:
            run.set_stage(c, "error", error=_error_text(exc))
        return False
    if result.get("removed"):
        run.set_stage(c, "skipped", note="removed from the reel")
        return False
    run.processed.append(c.id)
    return True


async def _cut_stage(run: ReelRun, c: ClipRun) -> None:
    """Apply the reel's cut settings to a transcribed clip."""
    main = _main()
    run.set_stage(c, "cutting", message="applying cut settings")

    def work() -> None:
        reel = storage.load_reel(run.reel_id)
        p = storage.load_project(c.id)
        if reel is None or p is None or c.id not in reel.clip_ids:
            raise _Removed()
        main._apply_cut_params(p, reel.default_cut_params)

    try:
        await run.loop.run_in_executor(_CUT_POOL, work)
    except _Removed:
        run.set_stage(c, "skipped", note="removed from the reel")
        return
    except Exception as exc:  # noqa: BLE001
        run.set_stage(c, "error", error=_error_text(exc))
        return
    if c.needs == "cut" and c.id not in run.processed:
        run.processed.append(c.id)
    run.set_stage(c, "done", progress=1.0, note=None)


async def _drive(run: ReelRun) -> None:
    """The run itself: clips in order, then the reel-wide steps."""
    main = _main()
    audio: dict[str, asyncio.Future] = {}  # clip id → its audio stage
    cut_only: set[str] = set()  # transcribed clips that only need cut settings
    cuts: list[asyncio.Future] = []
    run.job.state = JobState.running
    run.changed(force=True)
    try:
        for cid in run.clips:  # taken in by start(); later additions below
            main._enqueue_proxy(cid)  # no-op when built or building
        while True:
            # one pass per clip; the yield keeps the server responsive even if a
            # pass ends up awaiting only futures that are already done
            await asyncio.sleep(0)
            added = run.sync_clips()
            if added is None:  # the reel was deleted
                break
            for cid in added:
                main._enqueue_proxy(cid)  # no-op when built or building
            if run.cancelled():
                break
            for c in run.clips.values():
                if c.stage != "queued":
                    continue
                if c.needs == "cut" and c.id not in cut_only:
                    cut_only.add(c.id)
                    cuts.append(asyncio.ensure_future(_cut_stage(run, c)))
                elif c.needs == "all" and c.id not in audio:
                    # started in running order; the pool runs AUDIO_JOBS at once
                    audio[c.id] = asyncio.ensure_future(_audio_stage(run, c))
            nxt = next(
                (c for c in run.clips.values() if c.needs == "all" and c.stage in ("queued", "audio")),
                None,
            )
            if nxt is None:
                break
            await audio[nxt.id]
            if run.cancelled():
                break
            if nxt.stage in FINAL_STAGES:  # its audio failed, or it left the reel
                continue
            if await _transcribe_stage(run, nxt):
                cuts.append(asyncio.ensure_future(_cut_stage(run, nxt)))

        # let what is in flight land: cut settings of transcribed clips and
        # extractions already running (queued ones return at once after a cancel)
        await asyncio.gather(*audio.values(), *cuts, return_exceptions=True)
        if run.cancelled():
            for c in run.clips.values():
                if c.stage not in FINAL_STAGES:
                    c.stage, c.progress, c.message = "queued", 0.0, ""
                    c.note = c.note or "not started (cancelled)"
            for st in run.steps:
                if st.state == "pending":
                    st.state = "cancelled"
        elif storage.load_reel(run.reel_id) is not None:
            await _reel_steps(run)
        run.state = "cancelled" if run.cancelled() else "done"
    except Exception as exc:  # noqa: BLE001 - the coordinator itself failed
        log.exception("processing reel %s failed", run.reel_id)
        run.state = "error"
        run.error = _error_text(exc)
    finally:
        run.finished_at = time.time()
        run.job.state = JobState.error if run.state == "error" else JobState.done
        run.job.error = run.error
        run.changed(force=True)


async def _reel_steps(run: ReelRun) -> None:
    ready = []
    for cid, c in run.clips.items():
        p = storage.load_project(cid)
        if p is not None and p.status == ProjectStatus.transcribed and not p.asset_id:
            ready.append(cid)
    ctx = RunContext(run.reel_id, run.options, list(run.processed), ready)
    for step, st in zip(REEL_STEPS, run.steps):
        if run.cancelled():
            st.state = "cancelled"
            continue
        reason = step.skip_reason(ctx)
        if reason is not None:
            st.state, st.message = "skipped", reason
            run.changed(force=True)
            continue
        st.state = "running"
        run.changed(force=True)

        def progress(value: float, message: str = "", st: StepRun = st) -> None:
            def apply() -> None:
                if st.state != "running":  # landed after the step ended
                    return
                st.progress = max(0.0, min(1.0, value))
                st.message = message
                run.changed()

            run.post(apply)

        try:
            out = await step.run(ctx, progress, run.cancelled)
        except autoclean.Cancelled:
            st.state = "cancelled"
        except Exception as exc:  # noqa: BLE001 - a failed step does not undo the clips
            log.warning("reel step %s failed for %s: %s", step.name, run.reel_id, exc)
            st.state, st.error = "error", _error_text(exc)
        else:
            st.state, st.progress = "done", 1.0
            st.summary = out.get("summary")
            st.note = out.get("note")
            st.result = out
            st.message = ""
        run.changed(force=True)


# ---- registry & entry points ---------------------------------------------------------------

_runs: dict[str, ReelRun] = {}
_UNSET = object()


def _norm_language(language: str | None) -> str | None:
    if language is None:
        return None
    language = language.strip().lower()
    return None if language in ("", "auto") else language


def start(
    reel_id: str,
    *,
    model_size: str | None = None,
    language=_UNSET,
    autoclean: bool = True,
    use_llm: bool = True,
    initial_prompt: str | None = None,
) -> dict:
    """Start processing a reel, or return the run already going for it.
    Must be called on the server's event loop. `language` left out = the
    reel's last used language (else auto-detect); given (None = auto) it is
    remembered on the reel for next time."""
    current = _runs.get(reel_id)
    if current is not None and current.state == "running":
        return {**current.status(), "already_running": True}
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise HTTPException(status_code=404, detail="reel not found")
    if language is _UNSET:
        lang = reel.language
    else:
        lang = _norm_language(language)
        if reel.language != lang:
            reel.language = lang
            storage.save_reel(reel)
    options = Options(
        model_size=model_size or asr.DEFAULT_MODEL,
        language=lang,
        autoclean=autoclean,
        use_llm=use_llm,
        initial_prompt=initial_prompt,
    )
    run = ReelRun(reel_id, options)
    run.sync_clips()  # so the answer already lists the clips and their stages
    _runs[reel_id] = run
    run.task = asyncio.ensure_future(_drive(run))  # the registry keeps it alive
    return {**run.status(), "already_running": False}


def cancel(reel_id: str) -> dict:
    run = _runs.get(reel_id)
    if run is not None and run.state == "running" and not run.cancel_requested:
        run.cancel_requested = True
        run.changed(force=True)
    return status(reel_id)


def status(reel_id: str) -> dict:
    """The current or last run of this server, or (state "idle") what the
    clips' saved state says."""
    run = _runs.get(reel_id)
    if run is not None:
        return run.status()
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise HTTPException(status_code=404, detail="reel not found")
    main = _main()
    clips = []
    counts = {s: 0 for s in CLIP_STAGES}
    for cid in reel.clip_ids:
        p = storage.load_project(cid)
        if p is None:
            continue
        stage, note, _needs = _classify(p)
        if stage == "skipped" and note == "already processed":
            stage, note = "done", None
        if p.status == ProjectStatus.error:
            stage = "error"
        counts[stage] += 1
        clips.append({
            "id": cid, "name": p.name, "duration": p.effective_duration(),
            "stage": stage, "progress": 1.0 if stage == "done" else 0.0,
            "message": "", "error": p.error if stage == "error" else None,
            "note": note, "proxy": _proxy_state(main, cid),
        })
    counts["total"] = len(clips)
    return {
        "reel_id": reel_id, "job_id": None, "state": "idle", "cancel_requested": False,
        "progress": 0.0, "message": "", "error": None, "options": None,
        "started_at": None, "finished_at": None, "counts": counts, "clips": clips,
        "reel_steps": [],
    }


def recover_interrupted() -> list[str]:
    """At server start: clips a crash (or a restart) left mid-extraction or
    mid-transcription go back to a clean state: `created`, or `transcribed`
    when they still have the transcript of an earlier run. Half-written temp
    files are removed. Returns the ids that were reset."""
    reset: list[str] = []
    for p in storage.list_projects():
        if p.status in (ProjectStatus.extracting, ProjectStatus.transcribing):
            p.status = ProjectStatus.transcribed if p.segments else ProjectStatus.created
            p.error = None
            storage.save_project(p)
            reset.append(p.id)
        d = storage.project_dir(p.id)
        for junk in (*d.glob("*.part.wav"), *d.glob(".*.tmp"), *d.glob(".*.pad"), *d.glob(".*.align"),
                     d / "proxy.building.mp4"):
            try:
                junk.unlink(missing_ok=True)
            except OSError:
                pass
    if reset:
        log.info("reset %d clip(s) interrupted mid-transcription", len(reset))
    return reset


# ---- HTTP -------------------------------------------------------------------------------


class ProcessRequest(BaseModel):
    model_size: str | None = None  # None = the server default (KITCUT_MODEL / by backend)
    language: str | None = None  # left out = reel's last used; null/"auto" = detect
    autoclean: bool = True
    use_llm: bool = True  # False: clean-up with the built-in word list only


@router.post("/api/reels/{reel_id}/process")
async def start_processing(reel_id: str, body: ProcessRequest | None = None) -> dict:
    """Start the reel's processing pipeline, or return the one running."""
    opts = body or ProcessRequest()
    language = opts.language if "language" in opts.model_fields_set else _UNSET
    return start(
        reel_id,
        model_size=opts.model_size,
        language=language,
        autoclean=opts.autoclean,
        use_llm=opts.use_llm,
    )


@router.get("/api/reels/{reel_id}/process")
def get_processing(reel_id: str) -> dict:
    return status(reel_id)


@router.post("/api/reels/{reel_id}/process/cancel")
def cancel_processing(reel_id: str) -> dict:
    """Stop after the current step; finished clips stay as they are."""
    return cancel(reel_id)
