/** The Subtitles screen's data: the subtitles, the proofreading, the
 *  transcript (what each word reads now) and the glossary, kept fresh, and
 *  every change sent to the server one at a time; what is shown afterwards is
 *  what the server answered. */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { ReelTranscript } from '../api'
import { ChangeQueue } from '../review/changeQueue'
import {
  applyCorrections,
  buildSubtitles,
  cancelJob,
  editCue,
  getGlossary,
  getProofread,
  getSubtitles,
  getTranscript,
  jobRunning,
  putGlossary,
  putSubtitleLanguages,
  putWordText,
  rejectItems,
  revertCorrections,
  startProofread,
  type Glossary,
  type LanguageChoice,
  type ProofreadResult,
  type ProofreadState,
  type Skipped,
  type SubtitlesState,
} from './api'
import { WordIndex } from './proofQueue'

const JOB_POLL_MS = 600 // while a job runs
const IDLE_POLL_MS = 15000 // otherwise: has anything changed elsewhere (the editor, the processing)?

export function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

export type LoadStatus = 'loading' | 'ready' | 'failed'

/** One word to change: its clip, segment, index and whole new text. */
export interface WordWrite {
  clipId: string
  segId: number
  idx: number
  text: string
}

/** Write words one after the other; stops at the first refusal. */
export async function writeWords(writes: WordWrite[]): Promise<void> {
  for (const w of writes) await putWordText(w.clipId, w.segId, w.idx, w.text)
}

// ---- the subtitles ------------------------------------------------------------------------

export function useSubtitles(reelId: string) {
  const [state, setState] = useState<SubtitlesState | null>(null)
  const [status, setStatus] = useState<LoadStatus>('loading')
  const [problem, setProblem] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [warning, setWarning] = useState<string | null>(null) // what the last build said right away
  const [busy, setBusy] = useState<string | null>(null) // what is being sent
  const rebuildAfter = useRef(false) // the words changed while a build ran: build once more after it
  const alive = useRef(true)
  const seq = useRef(0)

  const reload = useCallback(async (): Promise<SubtitlesState | null> => {
    const mine = ++seq.current
    try {
      const s = await getSubtitles(reelId)
      if (!alive.current || mine !== seq.current) return null
      setState(s)
      setStatus('ready')
      setProblem(null)
      return s
    } catch (e) {
      if (!alive.current || mine !== seq.current) return null
      setStatus((st) => (st === 'ready' ? st : 'failed'))
      setProblem(message(e))
      return null
    }
  }, [reelId])

  useEffect(() => {
    alive.current = true
    setState(null)
    setStatus('loading')
    setProblem(null)
    setError(null)
    setWarning(null)
    void reload()
    return () => {
      alive.current = false
    }
  }, [reelId, reload])

  const running = jobRunning(state?.job)
  const build = useCallback(
    async (translate = true) => {
      setError(null)
      setBusy('build')
      try {
        const r = await buildSubtitles(reelId, translate)
        if (r.already_running) rebuildAfter.current = true
        setWarning(r.warning ?? null)
        await reload()
      } catch (e) {
        setError(message(e))
      } finally {
        setBusy(null)
      }
    },
    [reelId, reload],
  )

  // follow a running build; when it ends, build once more if the words changed meanwhile
  useEffect(() => {
    if (!running) {
      if (rebuildAfter.current && state?.job?.state === 'done') {
        rebuildAfter.current = false
        void build()
      }
      return
    }
    const t = window.setTimeout(() => void reload(), JOB_POLL_MS)
    return () => window.clearTimeout(t)
  }, [running, state, reload, build])

  useEffect(() => {
    const t = window.setInterval(() => {
      if (document.visibilityState !== 'hidden') void reload()
    }, IDLE_POLL_MS)
    return () => window.clearInterval(t)
  }, [reload])

  const stop = useCallback(async () => {
    const id = state?.job?.id
    if (!id) return
    rebuildAfter.current = false
    try {
      await cancelJob(id)
    } catch (e) {
      setError(message(e))
    }
    await reload()
  }, [state, reload])

  const setLanguages = useCallback(
    async (choice: LanguageChoice) => {
      setError(null)
      setBusy('languages')
      try {
        const s = await putSubtitleLanguages(reelId, choice)
        if (alive.current) setState(s)
      } catch (e) {
        setError(message(e))
      } finally {
        setBusy(null)
      }
    },
    [reelId],
  )

  /** Change a translated cue by hand (`text`), or go back to Claude's text.
   *  Null when the server took it (and the list shows its answer), else why not. */
  const editTranslation = useCallback(
    async (lang: string, cueId: string, change: { text: string } | { reset: true }): Promise<string | null> => {
      setBusy(`cue:${lang}:${cueId}`)
      try {
        await editCue(reelId, lang, cueId, change)
        await reload()
        return null
      } catch (e) {
        return message(e)
      } finally {
        setBusy(null)
      }
    },
    [reelId, reload],
  )

  /** The transcript changed under the spoken subtitles: build them again (a
   *  build already running is followed by one more). */
  const wordsChanged = useCallback(async () => {
    if (jobRunning(state?.job)) {
      rebuildAfter.current = true
      return
    }
    await build()
  }, [state, build])

  return { state, status, problem, error, setError, warning, setWarning, busy, running, reload, build, stop, setLanguages, editTranslation, wordsChanged }
}

export type SubtitlesData = ReturnType<typeof useSubtitles>

// ---- the transcript -------------------------------------------------------------------------

export function useTranscript(reelId: string) {
  const [transcript, setTranscript] = useState<ReelTranscript | null>(null)
  const [problem, setProblem] = useState<string | null>(null)
  const seq = useRef(0)

  const reload = useCallback(async () => {
    const mine = ++seq.current
    try {
      const t = await getTranscript(reelId)
      if (mine === seq.current) {
        setTranscript(t)
        setProblem(null)
      }
    } catch (e) {
      if (mine === seq.current) setProblem(message(e))
    }
  }, [reelId])

  useEffect(() => {
    setTranscript(null)
    void reload()
  }, [reelId, reload])

  const index = useMemo(() => new WordIndex(transcript), [transcript])
  return { transcript, index, problem, reload }
}

// ---- proofreading ------------------------------------------------------------------------------

type Decision =
  | { type: 'take'; ids: string[] | 'auto' }
  | { type: 'leave'; ids: string[] }
  | { type: 'write'; id: string; writes: WordWrite[] }
  | { type: 'revert'; ids: string[] }

interface Answer {
  result: ProofreadResult
  skipped: Skipped[]
  words: boolean // the clips' words changed
}

function skippedText(skipped: Skipped[], verb: string): string {
  const reasons = [...new Set(skipped.map((s) => s.reason))]
  const n = skipped.length
  return `${n === 1 ? 'One correction was' : `${n} corrections were`} not ${verb}: ${reasons.join('; ')}.`
}

export function useProofread(reelId: string, onWordsChanged: () => void) {
  const [state, setState] = useState<ProofreadState | null>(null)
  const [status, setStatus] = useState<LoadStatus>('loading')
  const [problem, setProblem] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [hidden, setHidden] = useState<Set<string>>(() => new Set()) // decided, the answer not in yet
  const [starting, setStarting] = useState(false)
  const wordsDirty = useRef(false)
  const busyRef = useRef(false)
  const changed = useRef(onWordsChanged)
  changed.current = onWordsChanged
  const seq = useRef(0)

  const reload = useCallback(async () => {
    const mine = ++seq.current
    try {
      const s = await getProofread(reelId)
      if (mine !== seq.current || busyRef.current) return // a decision is on its way: its answer is newer
      setState(s)
      setStatus('ready')
      setProblem(null)
    } catch (e) {
      if (mine !== seq.current) return
      setStatus((st) => (st === 'ready' ? st : 'failed'))
      setProblem(message(e))
    }
  }, [reelId])

  useEffect(() => {
    setState(null)
    setStatus('loading')
    setHidden(new Set())
    setError(null)
    void reload()
  }, [reelId, reload])

  const running = jobRunning(state?.job)
  const wasRunning = useRef(false)
  useEffect(() => {
    if (running) {
      wasRunning.current = true
      const t = window.setTimeout(() => void reload(), JOB_POLL_MS)
      return () => window.clearTimeout(t)
    }
    if (wasRunning.current) {
      // it ran with the sure corrections made: the words changed
      wasRunning.current = false
      changed.current()
    }
  }, [running, state, reload])

  const unhide = useCallback((ids: string[]) => {
    setHidden((h) => {
      const next = new Set(h)
      for (const id of ids) next.delete(id)
      return next
    })
  }, [])

  const queue = useMemo(
    () =>
      new ChangeQueue<Decision, Answer>({
        send: async (_key, d) => {
          if (d.type === 'take') {
            const r = await applyCorrections(reelId, d.ids)
            return { result: r.result, skipped: r.proofread.skipped, words: r.proofread.applied.length > 0 }
          }
          if (d.type === 'revert') {
            const r = await revertCorrections(reelId, d.ids)
            return { result: r.result, skipped: r.proofread.skipped, words: r.proofread.reverted.length > 0 }
          }
          if (d.type === 'write') {
            await writeWords(d.writes)
            wordsDirty.current = true // written even if leaving the suggestion then fails
            const r = await rejectItems(reelId, [d.id])
            return { result: r.result, skipped: [], words: true }
          }
          const r = await rejectItems(reelId, d.ids)
          return { result: r.result, skipped: [], words: false }
        },
        onAnswer: (a, _key, d) => {
          setState((s) => (s ? { ...s, result: a.result } : s))
          if (a.words) wordsDirty.current = true
          if (a.skipped.length) setError(skippedText(a.skipped, d.type === 'revert' ? 'undone' : 'taken'))
          unhide(d.type === 'write' ? [d.id] : Array.isArray(d.ids) ? d.ids : [])
        },
        onError: (e, _key, d) => {
          setError(message(e))
          unhide(d.type === 'write' ? [d.id] : Array.isArray(d.ids) ? d.ids : [])
        },
        onBusy: (b) => {
          busyRef.current = b
          if (!b && wordsDirty.current) {
            wordsDirty.current = false
            changed.current()
          }
        },
      }),
    [reelId, unhide],
  )

  const hide = useCallback((ids: string[]) => {
    setError(null)
    setHidden((h) => new Set([...h, ...ids]))
  }, [])

  const take = useCallback((id: string) => {
    hide([id])
    queue.push(`d:${id}`, { type: 'take', ids: [id] })
  }, [hide, queue])

  const leave = useCallback((id: string) => {
    hide([id])
    queue.push(`d:${id}`, { type: 'leave', ids: [id] })
  }, [hide, queue])

  /** The person's own text for the words of an item: written into the words,
   *  then the suggestion (or the unclear spot) is put aside. */
  const write = useCallback((id: string, writes: WordWrite[]) => {
    hide([id])
    queue.push(`d:${id}`, { type: 'write', id, writes })
  }, [hide, queue])

  const takeSure = useCallback(() => {
    setError(null)
    queue.push('sure', { type: 'take', ids: 'auto' })
  }, [queue])

  const revert = useCallback((ids: string[]) => {
    setError(null)
    queue.push(`r:${ids.join(',')}`, { type: 'revert', ids })
  }, [queue])

  /** Proofread the whole transcript, or (`onlyUnread`) only the videos not read yet. */
  const run = useCallback(
    async (onlyUnread = false) => {
      setError(null)
      setStarting(true)
      try {
        await startProofread(reelId, true, onlyUnread)
      } catch (e) {
        setError(message(e))
      } finally {
        await reload()
        setStarting(false)
      }
    },
    [reelId, reload],
  )

  const stop = useCallback(async () => {
    const id = state?.job?.id
    if (!id) return
    try {
      await cancelJob(id)
    } catch (e) {
      setError(message(e))
    }
    await reload()
  }, [state, reload])

  return { state, status, problem, error, setError, hidden, running, starting, reload, run, stop, take, leave, write, takeSure, revert }
}

export type ProofreadData = ReturnType<typeof useProofread>

// ---- the glossary ----------------------------------------------------------------------------------

export function useGlossary() {
  const [glossary, setGlossary] = useState<Glossary | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    let stop = false
    getGlossary()
      .then((g) => !stop && setGlossary(g))
      .catch((e: unknown) => !stop && setError(message(e)))
    return () => {
      stop = true
    }
  }, [])

  /** Store the whole glossary; true when the server took it. */
  const save = useCallback(async (next: Glossary): Promise<boolean> => {
    setError(null)
    setSaving(true)
    try {
      setGlossary(await putGlossary(next))
      return true
    } catch (e) {
      setError(message(e))
      return false
    } finally {
      setSaving(false)
    }
  }, [])

  return { glossary, error, setError, saving, save }
}

export type GlossaryData = ReturnType<typeof useGlossary>
