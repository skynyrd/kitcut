/** The Review screen's data: the plan of the reel, kept fresh, and every
 *  change made on the screen (cuts, feel, overlays) sent one at a time with
 *  the latest winning, shown at once while the server answers, and undoable. */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { EditHistory } from '../editHistory'
import { ChangeQueue } from './changeQueue'
import {
  ApiError,
  createOverlay,
  deleteOverlay,
  getPlan,
  getPlanOverlays,
  putPlanSettings,
  putSeam,
  updateOverlay,
  type OverlayFields,
  type Plan,
  type PlanOverlay,
  type PlanSettings,
  type SeamAdjust,
} from './planApi'

export type DataStatus = 'loading' | 'ready' | 'unavailable' | 'failed'

const POLL_MS = 4000 // the overlays' tag: has the edit changed elsewhere?
const FULL_POLL_MS = 20000 // the whole plan: pictures built, drives plugged in, clips processed

export const NO_ADJUST: SeamAdjust = { pause: null, left_frames: 0, right_frames: 0, breaths: null }

type PlanChange =
  | { type: 'seam'; key: string; adjust: SeamAdjust; replay: boolean }
  | { type: 'settings'; settings: PlanSettings }

type OverlayChange =
  | { type: 'create'; handle: OverlayHandle; fields: CreateFields }
  | { type: 'update'; handle: OverlayHandle; fields: OverlayFields }
  | { type: 'delete'; handle: OverlayHandle }

type CreateFields = Pick<PlanOverlay, 'asset_id' | 'clip_id' | 'at'> & OverlayFields

/** Names an overlay across an undo of its deletion (which makes a new one). */
interface OverlayHandle {
  id: string | null
}

/** Why the plan on screen was replaced: the player continues accordingly. */
export interface PlanArrival {
  plan: Plan
  replayKey: string | null // a cut was changed: hear it again
  seq: number
}

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

function sameAdjust(a: SeamAdjust, b: SeamAdjust): boolean {
  return a.pause === b.pause && a.left_frames === b.left_frames && a.right_frames === b.right_frames && a.breaths === b.breaths
}

export function useReviewData(reelId: string) {
  const [arrival, setArrival] = useState<PlanArrival | null>(null)
  const [status, setStatus] = useState<DataStatus>('loading')
  const [problem, setProblem] = useState<string | null>(null) // why there is nothing to show
  const [error, setError] = useState<string | null>(null) // a change that was refused, a request that failed
  const [busy, setBusy] = useState(false)
  const [seamDrafts, setSeamDrafts] = useState<Record<string, SeamAdjust>>({})
  const [settingsDraft, setSettingsDraft] = useState<PlanSettings | null>(null)
  const [overlayDrafts, setOverlayDrafts] = useState<Record<string, Partial<PlanOverlay>>>({})
  const [deleted, setDeleted] = useState<Set<string>>(new Set())
  const [newOverlayId, setNewOverlayId] = useState<string | null>(null)

  const planRef = useRef<Plan | null>(null)
  const seqRef = useRef(0)
  const epoch = useRef(0) // goes up whenever a change is sent: a read begun before it may be stale
  const history = useMemo(() => new EditHistory(100, (e) => setError(message(e))), [])
  const latest = useRef<{ plan: Plan; replay: string | null } | null>(null)
  const failures = useRef(0)
  const busyRef = useRef(false) // a change waits or is on its way: what the server says now is not final
  const overlayBusy = useRef(false)
  const handles = useRef(new Map<string, OverlayHandle>()) // overlay id -> its handle

  const show = useCallback((plan: Plan, replayKey: string | null = null) => {
    planRef.current = plan
    seqRef.current += 1
    setArrival({ plan, replayKey, seq: seqRef.current })
    setStatus('ready')
    setProblem(null)
  }, [])

  // ---- reading -------------------------------------------------------------------------

  const load = useCallback(
    async (quiet = false): Promise<Plan | null> => {
      const mine = epoch.current
      try {
        const plan = await getPlan(reelId)
        if (mine !== epoch.current || busyRef.current) return null // a change was sent meanwhile
        const cur = planRef.current
        // the same edit with the same pictures: nothing to redo
        if (cur && cur.tag === plan.tag && JSON.stringify(cur.clips) === JSON.stringify(plan.clips) &&
            JSON.stringify(cur.overlays) === JSON.stringify(plan.overlays) &&
            JSON.stringify(cur.skipped) === JSON.stringify(plan.skipped) && cur.sound.url === plan.sound.url) {
          return cur
        }
        show(plan)
        return plan
      } catch (e) {
        if (mine !== epoch.current) return null
        if (e instanceof ApiError && e.status === 409) {
          planRef.current = null
          setArrival(null)
          setStatus('unavailable')
          setProblem(e.message)
        } else if (!quiet || !planRef.current) {
          if (planRef.current) setError(message(e))
          else {
            setStatus('failed')
            setProblem(message(e))
          }
        }
        return null
      }
    },
    [reelId, show],
  )

  // a new reel: start over
  useEffect(() => {
    planRef.current = null
    setArrival(null)
    setStatus('loading')
    setProblem(null)
    setError(null)
    setSeamDrafts({})
    setSettingsDraft(null)
    setOverlayDrafts({})
    setDeleted(new Set())
    history.clear()
    void load()
  }, [reelId, load, history])

  // keep fresh: the editor, the processing or a proxy build may change things
  useEffect(() => {
    let stop = false
    let lastFull = Date.now()
    const look = async () => {
      if (stop || document.visibilityState === 'hidden' || busyRef.current) return
      const cur = planRef.current
      if (!cur || Date.now() - lastFull > FULL_POLL_MS) {
        lastFull = Date.now()
        await load(true)
        return
      }
      const mine = epoch.current
      try {
        const { tag, overlays } = await getPlanOverlays(reelId)
        if (stop || mine !== epoch.current || busyRef.current || planRef.current !== cur) return
        if (tag !== cur.tag) {
          lastFull = Date.now()
          await load(true)
        } else if (JSON.stringify(overlays) !== JSON.stringify(cur.overlays)) {
          show({ ...cur, overlays })
        }
      } catch {
        /* the next look will tell */
      }
    }
    const timer = window.setInterval(() => void look(), POLL_MS)
    const onVisible = () => {
      if (document.visibilityState === 'visible') {
        lastFull = 0
        void look()
      }
    }
    document.addEventListener('visibilitychange', onVisible)
    return () => {
      stop = true
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVisible)
    }
  }, [reelId, load, show])

  // ---- cuts and feel: one change at a time, the latest wins ------------------------------

  const planQueue = useMemo(
    () =>
      new ChangeQueue<PlanChange, Plan>({
        send: (_key, body) => {
          epoch.current += 1
          if (body.type === 'settings') return putPlanSettings(reelId, body.settings)
          const { key, adjust } = body
          if (sameAdjust(adjust, NO_ADJUST)) return putSeam(reelId, { key, reset: true })
          return putSeam(reelId, { key, ...adjust })
        },
        onAnswer: (plan, _key, body) => {
          const replay = body.type === 'seam' && body.replay ? body.key : null
          latest.current = { plan, replay: replay ?? latest.current?.replay ?? null }
        },
        onError: (e, key) => {
          failures.current += 1
          setError(message(e))
          if (key === 'settings') setSettingsDraft(null)
          else
            setSeamDrafts((d) => {
              const next = { ...d }
              delete next[key.slice(5)]
              return next
            })
        },
        onBusy: (b) => {
          busyRef.current = b || overlayBusy.current
          setBusy(busyRef.current)
          if (b) return
          const got = latest.current
          latest.current = null
          if (got) show(got.plan, got.replay)
          setSeamDrafts({})
          setSettingsDraft(null)
          if (failures.current) {
            failures.current = 0
            void load(true) // what the server has now, so the controls show it
          }
        },
      }),
    [reelId, show, load],
  )

  /** The state of a cut as the screen shows it: what was asked for last, else the plan's. */
  const seamAdjust = useCallback(
    (key: string): SeamAdjust => {
      const draft = seamDrafts[key]
      if (draft) return draft
      const seam = planRef.current?.seams.find((s) => s.key === key)
      return seam?.adjust ?? NO_ADJUST
    },
    [seamDrafts],
  )

  const sendSeam = useCallback(
    (key: string, adjust: SeamAdjust, replay = true) => {
      setError(null)
      setSeamDrafts((d) => ({ ...d, [key]: adjust }))
      busyRef.current = true
      planQueue.push(`seam:${key}`, { type: 'seam', key, adjust, replay })
    },
    [planQueue],
  )

  const changeSeam = useCallback(
    (key: string, change: Partial<SeamAdjust> | 'reset', label = 'change a cut') => {
      const before = seamAdjust(key)
      const after = change === 'reset' ? NO_ADJUST : { ...before, ...change }
      if (sameAdjust(before, after)) return
      history.record({ label, undo: () => sendSeam(key, before), redo: () => sendSeam(key, after) })
      sendSeam(key, after)
    },
    [history, seamAdjust, sendSeam],
  )

  const settings = settingsDraft ?? arrival?.plan.settings ?? null

  const sendSettings = useCallback(
    (s: PlanSettings) => {
      setError(null)
      setSettingsDraft(s)
      busyRef.current = true
      planQueue.push('settings', { type: 'settings', settings: s })
    },
    [planQueue],
  )

  const changeSettings = useCallback(
    (change: Partial<PlanSettings>) => {
      const before = settingsDraft ?? planRef.current?.settings
      if (!before) return
      const after = { ...before, ...change }
      if (after.feel === before.feel && after.breaths === before.breaths) return
      history.record({ label: 'change the feel', undo: () => sendSettings(before), redo: () => sendSettings(after) })
      sendSettings(after)
    },
    [history, settingsDraft, sendSettings],
  )

  // ---- overlays ------------------------------------------------------------------------

  const refreshOverlays = useCallback(async () => {
    const cur = planRef.current
    const mine = epoch.current
    try {
      const { tag, overlays } = await getPlanOverlays(reelId)
      if (mine !== epoch.current || busyRef.current) return
      if (!cur || tag !== cur.tag) await load(true)
      else show({ ...cur, overlays })
    } catch (e) {
      setError(message(e))
    } finally {
      setOverlayDrafts({})
      setDeleted(new Set())
    }
  }, [reelId, load, show])

  const overlayQueue = useMemo(
    () =>
      new ChangeQueue<OverlayChange, string | null>({
        send: async (_key, body) => {
          epoch.current += 1
          if (body.type === 'create') {
            const { overlay } = await createOverlay(reelId, body.fields)
            body.handle.id = overlay.id
            handles.current.set(overlay.id, body.handle)
            return overlay.id
          }
          const id = body.handle.id
          if (!id) return null
          if (body.type === 'update') await updateOverlay(reelId, id, body.fields)
          else await deleteOverlay(reelId, id)
          return id
        },
        onAnswer: (id, _key, body) => {
          if (body.type === 'create' && id) setNewOverlayId(id)
        },
        onError: (e) => setError(message(e)),
        onBusy: (b) => {
          overlayBusy.current = b
          busyRef.current = b || planQueue.busy
          setBusy(busyRef.current)
          if (!b) void refreshOverlays() // what the server has now, the refused changes undone
        },
      }),
    [reelId, planQueue, refreshOverlays],
  )

  const handleOf = useCallback((id: string): OverlayHandle => {
    let h = handles.current.get(id)
    if (!h) {
      h = { id }
      handles.current.set(id, h)
    }
    return h
  }, [])

  const pushOverlay = useCallback(
    (handle: OverlayHandle, fields: OverlayFields) => {
      setError(null)
      busyRef.current = true
      if (handle.id) {
        const id = handle.id
        setOverlayDrafts((d) => ({ ...d, [id]: { ...d[id], ...fields } }))
      }
      // changes to one overlay waiting together are sent together
      const key = `ov:${handleKey(handle)}`
      const waiting = overlayQueue.pending(key)
      const all = waiting?.type === 'update' ? { ...waiting.fields, ...fields } : fields
      overlayQueue.push(key, { type: 'update', handle, fields: all })
    },
    [overlayQueue],
  )

  const overlayFields = useCallback(
    (id: string): PlanOverlay | null => {
      const base = planRef.current?.overlays.find((o) => o.id === id)
      if (!base) return null
      return { ...base, ...overlayDrafts[id] } as PlanOverlay
    },
    [overlayDrafts],
  )

  /** Change an overlay. Every field it is given is sent (with the others
   *  waiting for the same overlay), so the latest state wins. */
  const changeOverlay = useCallback(
    (id: string, fields: OverlayFields, label = 'change an overlay') => {
      const cur = overlayFields(id)
      if (!cur) return
      const before: OverlayFields = {}
      for (const k of Object.keys(fields) as (keyof OverlayFields)[]) {
        ;(before as Record<string, unknown>)[k] = cur[k]
      }
      const handle = handleOf(id)
      history.record({ label, undo: () => pushOverlay(handle, before), redo: () => pushOverlay(handle, fields) })
      pushOverlay(handle, fields)
    },
    [handleOf, history, overlayFields, pushOverlay],
  )

  const placeOverlay = useCallback(
    (fields: CreateFields) => {
      setError(null)
      const handle: OverlayHandle = { id: null }
      const create = () => {
        busyRef.current = true
        handle.id = null
        overlayQueue.push(`create:${handleKey(handle)}:${Date.now()}`, { type: 'create', handle, fields })
      }
      const remove = () => {
        busyRef.current = true
        if (handle.id) setDeleted((d) => new Set(d).add(handle.id!))
        overlayQueue.push(`del:${handleKey(handle)}`, { type: 'delete', handle })
      }
      history.record({ label: 'place an overlay', undo: remove, redo: create })
      create()
    },
    [history, overlayQueue],
  )

  const removeOverlay = useCallback(
    (id: string) => {
      const cur = overlayFields(id)
      if (!cur) return
      setError(null)
      const handle = handleOf(id)
      const fields: CreateFields = {
        asset_id: cur.asset_id,
        clip_id: cur.clip_id,
        at: cur.at,
        duration: cur.duration,
        asset_in: cur.asset_in,
        mode: cur.mode,
        x: cur.x,
        y: cur.y,
        w: cur.w,
        volume: cur.volume,
        duck_db: cur.duck_db,
        loop: cur.loop,
      }
      const remove = () => {
        busyRef.current = true
        if (handle.id) setDeleted((d) => new Set(d).add(handle.id!))
        overlayQueue.push(`del:${handleKey(handle)}`, { type: 'delete', handle })
      }
      const restore = () => {
        busyRef.current = true
        overlayQueue.push(`create:${handleKey(handle)}:${Date.now()}`, { type: 'create', handle, fields })
      }
      history.record({ label: 'delete an overlay', undo: restore, redo: remove })
      remove()
    },
    [handleOf, history, overlayFields, overlayQueue],
  )

  /** The overlays as the screen shows them: the plan's, with what was changed meanwhile. */
  const overlays = useMemo(() => {
    const list = arrival?.plan.overlays ?? []
    return list
      .filter((o) => !deleted.has(o.id))
      .map((o) => (overlayDrafts[o.id] ? ({ ...o, ...overlayDrafts[o.id] } as PlanOverlay) : o))
  }, [arrival, overlayDrafts, deleted])

  const undo = useCallback(() => void history.undo(), [history])
  const redo = useCallback(() => void history.redo(), [history])

  return {
    arrival,
    plan: arrival?.plan ?? null,
    status,
    problem,
    error,
    setError,
    busy,
    reload: load,
    settings,
    changeSettings,
    seamAdjust,
    changeSeam,
    overlays,
    changeOverlay,
    placeOverlay,
    removeOverlay,
    newOverlayId,
    undo,
    redo,
  }
}

const handleIds = new WeakMap<OverlayHandle, number>()
let handleCount = 0
function handleKey(h: OverlayHandle): number {
  let n = handleIds.get(h)
  if (n == null) {
    n = ++handleCount
    handleIds.set(h, n)
  }
  return n
}

export type ReviewData = ReturnType<typeof useReviewData>
