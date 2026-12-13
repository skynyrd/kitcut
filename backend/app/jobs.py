from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

# Events a subscriber may fall behind by before the oldest are dropped. Every
# event is a full snapshot, so a slow (or vanished) listener only ever needs
# the newest one; the cap keeps a job nobody watches from growing memory.
SUBSCRIBER_BACKLOG = 64


class JobState(str, Enum):
    pending = "pending"
    running = "running"
    done = "done"
    error = "error"


@dataclass
class Job:
    id: str
    kind: str
    state: JobState = JobState.pending
    progress: float = 0.0
    message: str = ""
    result: Any = None
    error: str | None = None
    cancel_requested: bool = False
    # optional structured payload sent with every event (e.g. a reel
    # pipeline's per-clip stages), so a WebSocket client needs no polling
    detail: Any = None
    _subscribers: set = field(default_factory=set, repr=False)
    _legacy_queue: asyncio.Queue | None = field(default=None, repr=False)

    def snapshot(self) -> dict:
        snap = {
            "id": self.id,
            "kind": self.kind,
            "state": self.state.value,
            "progress": self.progress,
            "message": self.message,
            "error": self.error,
        }
        if self.detail is not None:
            snap["detail"] = self.detail
        return snap

    # ---- listeners -----------------------------------------------------------
    # Each WebSocket gets its own queue, so two tabs (or a tab that reconnects)
    # all see every event. Queues live on the server's event loop: deliver()
    # must run there (JobManager._emit takes care of that for worker threads).

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=SUBSCRIBER_BACKLOG)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    @property
    def queue(self) -> asyncio.Queue:
        """Single-consumer queue of earlier versions, kept for any caller that
        still reads `job.queue`; it is an ordinary subscription."""
        if self._legacy_queue is None:
            self._legacy_queue = self.subscribe()
        return self._legacy_queue

    def deliver(self, event: dict) -> None:
        for q in list(self._subscribers):
            if q.full():  # a listener that stopped reading: keep the newest
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(event)


ProgressFn = Callable[[float, str], None]


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self) -> None:
        self._loop = asyncio.get_running_loop()

    def create(self, kind: str) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind)
        self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        """Request cancellation of a job. Returns True if job was found."""
        job = self._jobs.get(job_id)
        if job is None:
            return False
        job.cancel_requested = True
        return True

    def cancel_all(self) -> list[Job]:
        """Ask every job that has not ended to stop (the server is going down).
        Returns the jobs that were asked."""
        asked = []
        for job in list(self._jobs.values()):
            if job.state in (JobState.pending, JobState.running) and not job.cancel_requested:
                job.cancel_requested = True
                asked.append(job)
        return asked

    async def wait_ended(self, waited_for: list[Job], timeout: float) -> bool:
        """Wait until every one of these jobs has ended, `timeout` seconds at
        most. True when they all have."""
        deadline = time.monotonic() + timeout
        while any(job.state in (JobState.pending, JobState.running) for job in waited_for):
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.02)
        return True

    def _emit(self, job: Job) -> None:
        event = job.snapshot()
        loop = self._loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(job.deliver, event)
        else:
            job.deliver(event)

    def publish(self, job: Job) -> None:
        """Send the job's current snapshot to its listeners. For code already
        running on the event loop (e.g. the reel pipeline's coordinator)."""
        job.deliver(job.snapshot())

    async def run(self, job: Job, work: Callable[[ProgressFn, Callable[[], bool]], Any]) -> None:
        """Run a blocking `work(progress, is_cancelled)` in a thread, streaming progress."""
        job.state = JobState.running
        self._emit(job)

        def progress(value: float, message: str = "") -> None:
            job.progress = max(0.0, min(1.0, value))
            job.message = message
            self._emit(job)

        def is_cancelled() -> bool:
            return job.cancel_requested

        try:
            job.result = await asyncio.to_thread(work, progress, is_cancelled)
            job.state = JobState.done
            job.progress = 1.0
        except Exception as exc:  # noqa: BLE001 - surface any failure to the client
            job.state = JobState.error
            job.error = str(exc)
        self._emit(job)


jobs = JobManager()
