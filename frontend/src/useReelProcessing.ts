import { useEffect, useRef, useState } from 'react'
import {
  cancelProcessing,
  getAutocleanCounts,
  getProcessing,
  startProcessing,
  watchJob,
  type AutocleanCounts,
  type ProcessOptions,
  type ProcessStatus,
} from './api'
import { justFinished, newlyReady } from './processing'

export interface ReelProcessing {
  status: ProcessStatus | null
  cleanup: AutocleanCounts | null // the reel's clean-up counts, once a run ended
  start: (opts?: ProcessOptions) => Promise<void>
  cancel: () => Promise<void>
}

const RECONNECT_MS = 1500 // after the socket drops while a run is still going
const READY_FLUSH_MS = 400 // batch "clip ready" reloads when several land at once

/** Follows the server-side processing of the open reel (the server owns the
 *  run; this only watches it). Reads the current state when the reel opens,
 *  so a run started in another tab, or before this tab was reloaded, shows up
 *  too; then listens on the run's job WebSocket, reconnecting if it drops.
 *  `onClipsReady(ids, finished)` fires (batched) when clips become ready and
 *  once more when the run ends, so the editor can reload what changed. */
export function useReelProcessing(
  reelId: string | null,
  onClipsReady: (ids: string[], finished: boolean) => void,
  onError: (message: string) => void,
): ReelProcessing {
  const [status, setStatus] = useState<ProcessStatus | null>(null)
  const [cleanup, setCleanup] = useState<AutocleanCounts | null>(null)

  const reelRef = useRef(reelId)
  reelRef.current = reelId
  const readyRef = useRef(onClipsReady)
  readyRef.current = onClipsReady
  const errorRef = useRef(onError)
  errorRef.current = onError

  // one controller per hook instance; everything mutable lives in it
  const ctl = useRef<ReturnType<typeof makeController> | null>(null)
  if (!ctl.current) {
    ctl.current = makeController({
      currentReel: () => reelRef.current,
      setStatus,
      setCleanup,
      ready: (ids, finished) => readyRef.current(ids, finished),
    })
  }

  useEffect(() => {
    const c = ctl.current!
    c.reset()
    if (!reelId) return
    let live = true
    getProcessing(reelId)
      .then((s) => {
        if (live) c.apply(s)
      })
      .catch(() => {
        /* no status yet: nothing to show */
      })
    return () => {
      live = false
      c.reset()
    }
  }, [reelId])

  return {
    status,
    cleanup,
    async start(opts?: ProcessOptions) {
      const id = reelRef.current
      if (!id) return
      try {
        ctl.current!.apply(await startProcessing(id, opts))
      } catch (e) {
        errorRef.current(String(e))
      }
    },
    async cancel() {
      const id = reelRef.current
      if (!id) return
      try {
        ctl.current!.apply(await cancelProcessing(id))
      } catch (e) {
        errorRef.current(String(e))
      }
    },
  }
}

interface ControllerDeps {
  currentReel: () => string | null
  setStatus: (s: ProcessStatus | null) => void
  setCleanup: (c: AutocleanCounts | null) => void
  ready: (ids: string[], finished: boolean) => void
}

function makeController(deps: ControllerDeps) {
  let current: ProcessStatus | null = null
  let close: (() => void) | null = null
  let watching: string | null = null
  let reconnect = 0
  let flushTimer = 0
  const readyIds = new Set<string>()
  let readyFinished = false

  function flush() {
    flushTimer = 0
    const ids = [...readyIds]
    const finished = readyFinished
    readyIds.clear()
    readyFinished = false
    deps.ready(ids, finished)
  }

  function queueReady(ids: string[], finished: boolean) {
    ids.forEach((id) => readyIds.add(id))
    readyFinished ||= finished
    if (!flushTimer) flushTimer = window.setTimeout(flush, READY_FLUSH_MS)
  }

  function loadCleanup(reelId: string) {
    getAutocleanCounts(reelId)
      .then((counts) => {
        if (deps.currentReel() === reelId) deps.setCleanup(counts)
      })
      .catch(() => {})
  }

  function watch(s: ProcessStatus) {
    if (!s.job_id || watching === s.job_id) return
    close?.()
    watching = s.job_id
    const reelId = s.reel_id
    close = watchJob<ProcessStatus>(
      s.job_id,
      (ev) => {
        if (ev.detail) apply(ev.detail)
      },
      () => {
        // the socket closes after the run's last event, or when the connection
        // drops (server restarted, laptop slept): re-read the state if it
        // still looked like it was running
        watching = null
        close = null
        if (current?.state === 'running' && deps.currentReel() === reelId) {
          reconnect = window.setTimeout(() => {
            getProcessing(reelId)
              .then((st) => apply(st))
              .catch(() => {})
          }, RECONNECT_MS)
        }
      },
    )
  }

  function apply(next: ProcessStatus) {
    if (next.reel_id !== deps.currentReel()) return // late news about another reel
    const prev = current
    current = next
    deps.setStatus(next)
    if (prev) {
      const ready = newlyReady(prev, next)
      const finished = justFinished(prev, next)
      if (ready.length || finished) queueReady(ready, finished)
      if (finished) loadCleanup(next.reel_id)
    } else if (next.state === 'done' || next.state === 'cancelled') {
      loadCleanup(next.reel_id) // opened a reel whose run already ended
    }
    if (next.state === 'running') watch(next)
  }

  function reset() {
    close?.()
    close = null
    watching = null
    current = null
    clearTimeout(reconnect)
    clearTimeout(flushTimer)
    flushTimer = 0
    readyIds.clear()
    readyFinished = false
    deps.setStatus(null)
    deps.setCleanup(null)
  }

  return { apply, reset }
}
