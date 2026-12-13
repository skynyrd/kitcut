/** The Shorts screen's background work: Claude proposing moments, and
 *  rendering. Jobs are followed on their WebSocket (`followJob`); when one
 *  ends the list is read again (its result and the shorts' files are in it).
 *
 *  Rendering, one short or several, is one job on the server: it renders the
 *  shorts one after the other and goes on when the screen is left. With
 *  every event the job says where it is (`detail`: the shorts of the run,
 *  the one being rendered, the ones done and failed), so a run found under
 *  way when the screen opens (started before it was left, or in another
 *  tab) is shown like one started here. "Render all" asks only for the
 *  shorts whose file is missing or out of date; stopping stops the run, the
 *  files already made stay. */
import { useCallback, useEffect, useRef, useState } from 'react'
import type { JobEvent } from '../api'
import { followJob } from './jobFollow'
import {
  cancelJob,
  startPropose,
  startRenderRun,
  type Quality,
  type RenderDetail,
  type RenderEvent,
  type ShortsPayload,
  type Started,
} from './shortsApi'

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

function running(j: { state: string } | null | undefined): boolean {
  return !!j && (j.state === 'pending' || j.state === 'running')
}

function capital(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1)
}

function detailOf(e: JobEvent | null): RenderDetail | null {
  const d = (e as RenderEvent | null)?.detail
  return d && Array.isArray(d.ids) ? d : null
}

export interface ProposeState {
  live: JobEvent | null // the job while it runs
  note: string | null // what the server said when it was started (e.g. why Claude cannot be used)
  error: string | null // it could not be started
  starting: boolean
  stopping: boolean
}

export interface RenderFailure {
  id: string
  title: string
  error: string
}

export interface RenderRun {
  ids: string[] // the shorts of the run, in the order they are rendered (empty: a render that does not say)
  index: number // the one being rendered
  live: JobEvent | null // the job, with the progress and the message of the short being rendered
  rendered: string[]
  failed: RenderFailure[]
  running: boolean
  stopping: boolean
  stopped: boolean
  note: string | null
  all: boolean // shown with "Render all" (started there, or a run of several found under way), not only with its short
}

/** The run as an event of its job tells it (a job without `detail`: only its progress). */
function told(r: RenderRun, e: JobEvent): RenderRun {
  const d = detailOf(e)
  if (!d) return { ...r, live: e }
  return {
    ...r,
    ids: d.ids,
    index: d.index,
    rendered: d.rendered,
    failed: d.failed,
    live: { ...e, progress: d.progress, message: d.message },
  }
}

/** The run once its job has ended (`last`: its last event; null: the server lost it). */
function over(r: RenderRun, last: JobEvent | null, titleOf: (id: string) => string): RenderRun {
  const ok = last?.state === 'done'
  let failed = r.failed
  const id = r.ids[r.index]
  if (!ok && !r.stopping && id && !failed.some((f) => f.id === id)) {
    // the job itself ended badly (or was stopped somewhere else): the short it was on has no file
    const error = last?.error || (last ? 'no reason given' : 'the server lost track of the render')
    failed = [...failed, { id, title: titleOf(id), error }]
  }
  return { ...r, failed, running: false, stopping: false, stopped: !ok && r.stopping, live: null }
}

export function useShortsJobs(
  reelId: string,
  payload: ShortsPayload | null,
  reload: (quiet?: boolean) => Promise<ShortsPayload | null>,
) {
  const [propose, setPropose] = useState<ProposeState>({ live: null, note: null, error: null, starting: false, stopping: false })
  const [run, setRun] = useState<RenderRun | null>(null)

  const proposeFollow = useRef<{ id: string; stop: () => void } | null>(null)
  const renderFollow = useRef<{ id: string; stop: () => void } | null>(null)
  const runRef = useRef<RenderRun | null>(null)
  const titles = useRef(new Map<string, string>())
  const ended = useRef(new Set<string>()) // jobs seen to end (a list read before they ended may still say running)
  const alive = useRef(true)
  const life = useRef(0) // counts the videos shown: what was asked for the one before is not for this one
  for (const s of payload?.shorts ?? []) titles.current.set(s.id, s.title)

  const setRunBoth = useCallback((r: RenderRun | null) => {
    runRef.current = r
    setRun(r)
  }, [])

  // ---- proposing ---------------------------------------------------------------------------------

  const followPropose = useCallback(
    (jobId: string) => {
      if (proposeFollow.current?.id === jobId) return
      proposeFollow.current?.stop()
      const stop = followJob(
        jobId,
        (e) => alive.current && setPropose((p) => ({ ...p, live: e })),
        () => {
          proposeFollow.current = null
          ended.current.add(jobId)
          if (!alive.current) return
          void reload(true).finally(() => alive.current && setPropose((p) => ({ ...p, live: null, stopping: false })))
        },
      )
      proposeFollow.current = { id: jobId, stop }
    },
    [reload],
  )

  const startProposing = useCallback(async () => {
    setPropose({ live: null, note: null, error: null, starting: true, stopping: false })
    try {
      const r = await startPropose(reelId)
      if (!alive.current) return
      const note = r.warning ?? (r.already_running ? 'It was already running: here it is.' : null)
      setPropose((p) => ({ ...p, note, starting: false, live: { id: r.job_id, kind: 'shorts_propose', state: 'pending', progress: 0, message: '', error: null } }))
      followPropose(r.job_id)
    } catch (e) {
      if (alive.current) setPropose((p) => ({ ...p, starting: false, error: message(e) }))
    }
  }, [reelId, followPropose])

  const stopProposing = useCallback(async () => {
    const id = propose.live?.id ?? (running(payload?.propose_job) ? payload!.propose_job!.id : null)
    if (!id) return
    setPropose((p) => ({ ...p, stopping: true }))
    try {
      await cancelJob(id)
    } catch (e) {
      if (alive.current) setPropose((p) => ({ ...p, stopping: false, error: message(e) }))
    }
  }, [propose.live, payload])

  // ---- rendering -----------------------------------------------------------------------------------

  const followRender = useCallback(
    (jobId: string) => {
      if (renderFollow.current?.id === jobId) return
      renderFollow.current?.stop()
      const mine = life.current
      let through = -1 // how many shorts the run was done with at the event before
      const stop = followJob(
        jobId,
        (e) => {
          const r = runRef.current
          if (mine !== life.current || !r) return
          const d = detailOf(e)
          if (d) {
            const n = d.rendered.length + d.failed.length
            if (through >= 0 && n > through && running(e)) void reload(true) // a short is done: its file is in the list
            through = n
          }
          setRunBoth(told(r, e))
        },
        (last) => {
          renderFollow.current = null
          ended.current.add(jobId)
          if (mine !== life.current) return
          // the list first: the files are in it when the run is shown as over
          void reload(true)
            .catch(() => null)
            .then((p) => {
              const r = runRef.current
              if (mine !== life.current || !r) return
              // stopped from somewhere else (another tab, or before the screen was left): stopped all the same
              const stopping = r.stopping || (p?.render_job?.id === jobId && p.render_job.cancelled)
              setRunBoth(over(last ? told({ ...r, stopping }, last) : r, last, (id) => titles.current.get(id) ?? 'a short'))
            })
        },
      )
      renderFollow.current = { id: jobId, stop }
    },
    [reload, setRunBoth],
  )

  /** Render these shorts, one after the other, in this quality (`all`: asked with "Render all"). */
  const renderShorts = useCallback(
    (ids: string[], q: Quality, all = false) => {
      if (runRef.current?.running || !ids.length) return
      const mine = life.current
      setRunBoth({ ids, index: 0, live: null, rendered: [], failed: [], running: true, stopping: false, stopped: false, note: null, all })
      void (async () => {
        let started: Started
        try {
          started = await startRenderRun(reelId, ids, q)
        } catch (e) {
          const r = runRef.current
          if (mine !== life.current || !r) return
          // nothing was started: said with the short when it was asked for one, with "Render all" otherwise
          const why = message(e)
          setRunBoth({
            ...r,
            ids: [],
            running: false,
            stopping: false,
            note: capital(why),
            failed: all ? [] : ids.map((id) => ({ id, title: titles.current.get(id) ?? 'a short', error: why })),
          })
          return
        }
        const r = runRef.current
        if (mine !== life.current || !r) return
        const live: JobEvent = { id: started.job_id, kind: 'shorts_render', state: 'pending', progress: 0, message: '', error: null }
        if (started.already_running) {
          // another render of this video is under way: it is shown instead (its events say what it renders)
          setRunBoth({
            ...r,
            ids: [],
            index: 0,
            all: true,
            stopping: false,
            live,
            note: 'Another render of this video was already running: here it is. Start again once it is done.',
          })
          followRender(started.job_id)
          return
        }
        setRunBoth({ ...r, live })
        followRender(started.job_id)
        if (r.stopping) void cancelJob(started.job_id).catch(() => {}) // Stop was pressed before it had started
      })()
    },
    [reelId, followRender, setRunBoth],
  )

  const stopRendering = useCallback(async () => {
    const r = runRef.current
    if (!r?.running || r.stopping) return
    setRunBoth({ ...r, stopping: true })
    const id = r.live?.id ?? renderFollow.current?.id
    if (!id) return // not started yet: it is stopped as soon as it is
    try {
      await cancelJob(id)
    } catch (e) {
      const cur = runRef.current
      if (cur?.running) setRunBoth({ ...cur, stopping: false, note: `It could not be stopped: ${message(e)}` })
    }
  }, [setRunBoth])

  /** Forget a finished run (its summary goes). */
  const clearRun = useCallback(() => {
    if (!runRef.current?.running) setRunBoth(null)
  }, [setRunBoth])

  // ---- jobs that were running before (another tab, the screen opened again) -----------------------

  // a new reel: nothing followed; leaving: stop listening (the jobs go on). Before the
  // effect below, so that a job found running when the screen opens is not forgotten at once.
  useEffect(() => {
    alive.current = true
    life.current += 1
    setPropose({ live: null, note: null, error: null, starting: false, stopping: false })
    setRunBoth(null)
    return () => {
      alive.current = false
      life.current += 1
      proposeFollow.current?.stop()
      proposeFollow.current = null
      renderFollow.current?.stop()
      renderFollow.current = null
    }
  }, [reelId, setRunBoth])

  useEffect(() => {
    if (payload && payload.reel_id !== reelId) return // the list of the video before
    const pj = payload?.propose_job
    if (pj && running(pj) && proposeFollow.current?.id !== pj.id && !ended.current.has(pj.id)) {
      setPropose((p) => ({ ...p, live: pj }))
      followPropose(pj.id)
    }
    const rj = payload?.render_job
    if (rj && running(rj) && !runRef.current?.running && renderFollow.current?.id !== rj.id && !ended.current.has(rj.id)) {
      const found = told(
        { ids: [], index: 0, live: null, rendered: [], failed: [], running: true, stopping: false, stopped: false, note: null, all: true },
        rj,
      )
      setRunBoth({ ...found, all: found.ids.length !== 1 }) // the render of one short shows with that short
      followRender(rj.id)
    }
  }, [payload, reelId, followPropose, followRender, setRunBoth])

  const pj = payload?.propose_job
  const proposeRunning =
    propose.starting || running(propose.live) || (running(pj) && !ended.current.has(pj!.id))

  return {
    propose,
    proposeRunning,
    startProposing,
    stopProposing,
    run,
    renderShorts,
    stopRendering,
    clearRun,
  }
}
