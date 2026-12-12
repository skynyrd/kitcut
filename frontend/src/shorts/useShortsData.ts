/** The Shorts screen's data: the reel's shorts as the server has them, kept
 *  fresh, and every change made on the screen sent one at a time with the
 *  latest winning (`ChangeQueue`), shown at once while the server answers.
 *  A deleted short can be brought back for a few seconds: it is only
 *  deleted on the server once that time is over (or the screen is left). */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ChangeQueue } from '../review/changeQueue'
import { ApiError } from '../review/planApi'
import { frac } from '../review/timing'
import { rangeOf, timeOfFrame } from './range'
import {
  createShort,
  deleteShort,
  getShorts,
  putShortsSettings,
  updateShort,
  type ShortFields,
  type ShortRow,
  type ShortsPayload,
  type ShortsSettings,
} from './shortsApi'

export type DataStatus = 'loading' | 'ready' | 'unavailable' | 'failed'

/** A refused change or a failed request, in the server's words; `about`:
 *  'settings', a short's id, or null for anything else. */
export interface DataError {
  text: string
  about: string | null
}

/** Has anything changed elsewhere (another tab, another window)? Looked at
 *  when the window comes back into view and, while it is in view, this
 *  seldom: each look also asks whether Claude can be used, which runs its
 *  command line on the server (at most every 30 s). Jobs are followed on
 *  their own (`useShortsJobs`); the clips' processing is watched by the screen. */
export const POLL_MS = 60000
export const DELETE_UNDO_MS = 8000

type CreateFields = Partial<ShortFields> & Pick<ShortFields, 'start' | 'end'>

type Change =
  | { type: 'update'; id: string; fields: Partial<ShortFields> }
  | { type: 'create'; fields: CreateFields; done: (row: ShortRow | null) => void }
  | { type: 'delete'; id: string }
  | { type: 'settings'; changes: Partial<ShortsSettings> }

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

function withoutShort(p: ShortsPayload & { short?: ShortRow }): ShortsPayload {
  const { short: _short, ...rest } = p
  void _short
  return rest
}

/** A short as the screen shows it: the server's, with what was asked for since. */
export function withDraft(s: ShortRow, draft: Partial<ShortFields> | undefined, payload: ShortsPayload): ShortRow {
  if (!draft) return s
  const out: ShortRow = { ...s }
  if (draft.title !== undefined) out.title = draft.title
  if (draft.hook !== undefined) out.hook = draft.hook
  if (draft.crop_x !== undefined) out.crop_x = draft.crop_x
  if (draft.subtitles !== undefined) out.subtitles = draft.subtitles
  if (draft.language !== undefined) {
    out.language = draft.language ?? payload.spoken
    out.language_auto = draft.language == null
  }
  if (draft.start !== undefined || draft.end !== undefined) {
    const seq = frac(payload.frame)
    const r = rangeOf(s.frames, draft, seq)
    if (r) {
      out.frames = [r.f0, r.f1]
      out.out_start = timeOfFrame(r.f0, seq)
      out.out_end = timeOfFrame(r.f1, seq)
      out.duration = timeOfFrame(r.f1 - r.f0, seq)
    }
  }
  return out
}

export function useShortsData(reelId: string) {
  const [payload, setPayload] = useState<ShortsPayload | null>(null)
  const [status, setStatus] = useState<DataStatus>('loading')
  const [problem, setProblem] = useState<string | null>(null) // why there is nothing to show
  const [error, setError] = useState<DataError | null>(null) // a change refused, a request failed
  const [busy, setBusy] = useState(false)
  const [drafts, setDrafts] = useState<Record<string, Partial<ShortFields>>>({})
  const [settingsDraft, setSettingsDraft] = useState<Partial<ShortsSettings>>({})
  const [gone, setGone] = useState<ReadonlySet<string>>(new Set()) // deleted here (perhaps not yet on the server)
  const [undoable, setUndoable] = useState<{ id: string; title: string }[]>([])

  const payloadRef = useRef<ShortsPayload | null>(null)
  const lastJson = useRef('')
  const epoch = useRef(0) // goes up whenever a change is sent: a read begun before it may be stale
  const busyRef = useRef(false)
  const latest = useRef<ShortsPayload | null>(null)
  const failures = useRef(0)
  const createCount = useRef(0)
  const removeTimers = useRef(new Map<string, number>())

  const show = useCallback((p: ShortsPayload) => {
    const text = JSON.stringify(p)
    payloadRef.current = p
    setStatus('ready')
    setProblem(null)
    if (text === lastJson.current) return // nothing new: no render
    lastJson.current = text
    setPayload(p)
  }, [])

  // ---- reading ---------------------------------------------------------------------------

  const load = useCallback(
    async (quiet = false, refresh = false): Promise<ShortsPayload | null> => {
      const mine = epoch.current
      try {
        const p = await getShorts(reelId, refresh)
        if (mine !== epoch.current || busyRef.current) return null // a change was sent meanwhile
        show(p)
        return p
      } catch (e) {
        if (mine !== epoch.current) return null
        if (e instanceof ApiError && e.status === 409) {
          payloadRef.current = null
          lastJson.current = ''
          setPayload(null)
          setStatus('unavailable')
          setProblem(e.message)
        } else if (!quiet || !payloadRef.current) {
          if (payloadRef.current) setError({ text: message(e), about: null })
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

  // ---- changes: one at a time, the latest wins ----------------------------------------------

  const titleOf = (id: string) => payloadRef.current?.shorts.find((s) => s.id === id)?.title || 'the short'

  const queue = useMemo(
    () =>
      new ChangeQueue<Change, ShortsPayload>({
        send: async (_key, body) => {
          epoch.current += 1
          switch (body.type) {
            case 'update':
              return withoutShort(await updateShort(reelId, body.id, body.fields))
            case 'create': {
              const r = await createShort(reelId, body.fields)
              body.done(r.short)
              return withoutShort(r)
            }
            case 'delete':
              return deleteShort(reelId, body.id)
            case 'settings':
              return putShortsSettings(reelId, body.changes)
          }
        },
        onAnswer: (p) => {
          latest.current = p
        },
        onError: (e, _key, body) => {
          failures.current += 1
          if (body.type === 'create') {
            body.done(null)
            setError({ text: `The short could not be made: ${message(e)}`, about: null })
          } else if (body.type === 'update') {
            setError({ text: message(e), about: body.id })
            setDrafts((d) => {
              const next = { ...d }
              delete next[body.id]
              return next
            })
          } else if (body.type === 'delete') {
            setError({ text: `“${titleOf(body.id)}” could not be deleted: ${message(e)}`, about: null })
            setGone((g) => {
              const next = new Set(g)
              next.delete(body.id)
              return next
            })
          } else {
            setError({ text: message(e), about: 'settings' })
            setSettingsDraft({})
          }
        },
        onBusy: (b) => {
          busyRef.current = b
          setBusy(b)
          if (b) return
          const got = latest.current
          latest.current = null
          if (got) {
            show(got)
            // what the server no longer has is gone for good
            const ids = new Set(got.shorts.map((s) => s.id))
            setGone((g) => new Set([...g].filter((id) => ids.has(id))))
          }
          setDrafts({})
          setSettingsDraft({})
          if (failures.current) {
            failures.current = 0
            void load(true) // what the server has now, so the screen shows it
          }
        },
      }),
    [reelId, show, load],
  )

  const change = useCallback(
    (id: string, fields: Partial<ShortFields>) => {
      setError(null)
      setDrafts((d) => ({ ...d, [id]: { ...d[id], ...fields } }))
      busyRef.current = true
      const key = `short:${id}`
      const waiting = queue.pending(key)
      const all = waiting?.type === 'update' ? { ...waiting.fields, ...fields } : fields
      queue.push(key, { type: 'update', id, fields: all })
    },
    [queue],
  )

  /** Make a short; resolves with it as the server made it (null: refused). */
  const create = useCallback(
    (fields: CreateFields) =>
      new Promise<ShortRow | null>((resolve) => {
        setError(null)
        busyRef.current = true
        createCount.current += 1
        queue.push(`create:${createCount.current}`, { type: 'create', fields, done: resolve })
      }),
    [queue],
  )

  const changeSettings = useCallback(
    (changes: Partial<ShortsSettings>) => {
      setError(null)
      setSettingsDraft((d) => ({ ...d, ...changes }))
      busyRef.current = true
      const waiting = queue.pending('settings')
      const all = waiting?.type === 'settings' ? { ...waiting.changes, ...changes } : changes
      queue.push('settings', { type: 'settings', changes: all })
    },
    [queue],
  )

  // ---- deleting, with a few seconds to take it back ----------------------------------------

  const commitRemove = useCallback(
    (id: string) => {
      const timer = removeTimers.current.get(id)
      if (timer != null) window.clearTimeout(timer)
      removeTimers.current.delete(id)
      setUndoable((u) => u.filter((x) => x.id !== id))
      busyRef.current = true
      queue.push(`delete:${id}`, { type: 'delete', id })
    },
    [queue],
  )

  const remove = useCallback(
    (id: string) => {
      setError(null)
      const title = titleOf(id)
      setGone((g) => new Set(g).add(id))
      setUndoable((u) => [...u.filter((x) => x.id !== id), { id, title }])
      const old = removeTimers.current.get(id)
      if (old != null) window.clearTimeout(old)
      removeTimers.current.set(
        id,
        window.setTimeout(() => commitRemove(id), DELETE_UNDO_MS),
      )
    },
    [commitRemove],
  )

  const undoRemove = useCallback((id: string) => {
    const timer = removeTimers.current.get(id)
    if (timer == null) return false // already sent
    window.clearTimeout(timer)
    removeTimers.current.delete(id)
    setUndoable((u) => u.filter((x) => x.id !== id))
    setGone((g) => {
      const next = new Set(g)
      next.delete(id)
      return next
    })
    return true
  }, [])

  // leaving the screen (or the reel): what was deleted is deleted now
  useEffect(() => {
    const timers = removeTimers.current
    return () => {
      for (const id of [...timers.keys()]) commitRemove(id)
    }
  }, [commitRemove])

  // ---- a new reel, and keeping fresh -------------------------------------------------------------

  useEffect(() => {
    payloadRef.current = null
    lastJson.current = ''
    setPayload(null)
    setStatus('loading')
    setProblem(null)
    setError(null)
    setDrafts({})
    setSettingsDraft({})
    setGone(new Set())
    setUndoable([])
    void load()
  }, [reelId, load])

  useEffect(() => {
    const look = () => {
      if (document.visibilityState === 'hidden' || busyRef.current) return
      void load(true)
    }
    const timer = window.setInterval(look, POLL_MS)
    let last = 0
    const onBack = () => {
      if (document.visibilityState !== 'visible' || Date.now() - last < 2000) return // focus and visible come together
      last = Date.now()
      look()
    }
    document.addEventListener('visibilitychange', onBack)
    window.addEventListener('focus', onBack)
    return () => {
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onBack)
      window.removeEventListener('focus', onBack)
    }
  }, [load])

  // ---- what the screen shows ----------------------------------------------------------------------

  const shorts = useMemo(() => {
    if (!payload) return []
    let n = 0 // numbered again without the ones deleted here (as the server will number them)
    return payload.shorts
      .filter((s) => !gone.has(s.id))
      .map((s) => withDraft(s, drafts[s.id], payload))
      .map((s) => (s.number == null || ++n === s.number ? s : { ...s, number: n }))
  }, [payload, drafts, gone])

  const settings = useMemo(
    () => (payload ? { ...payload.settings, ...settingsDraft } : null),
    [payload, settingsDraft],
  )

  return {
    payload,
    shorts,
    settings,
    status,
    problem,
    error,
    setError,
    busy,
    reload: load,
    change,
    create,
    changeSettings,
    remove,
    undoRemove,
    undoable,
  }
}

export type ShortsData = ReturnType<typeof useShortsData>
