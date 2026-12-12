/** The text of the finished video: what the proofreader changed or is unsure
 *  about, and the subtitles in each language, with the picture of the moment
 *  and the subtitle burned in as the export draws it. */
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import type { ClipSummary, Reel } from '../api'
import { isTypingTarget } from '../editHistory'
import { playheadLeft } from '../place'
import type { ReviewPlayer } from '../review/player'
import { useReviewData } from '../review/useReviewData'
import { buildSubtitles, type Cue, type WordAddress } from './api'
import { editableText, planWordEdits, readsAs, refusal } from './cueEdit'
import { CueTable, type Editing } from './CueTable'
import { ProofreadPanel, type ClipMoment } from './ProofreadPanel'
import type { WordIndex } from './proofQueue'
import { cellEdit, columnsOf, cueAt, cueRows, stepRow, visibleRows, type RowFilter } from './rows'
import { SubtitleBar } from './SubtitleBar'
import { SubtitlePlayer } from './SubtitlePlayer'
import { finishedTime, hearSpan } from './timeMap'
import { message, useGlossary, useProofread, useSubtitles, useTranscript, writeWords } from './useTextData'
import './subtitles.css'

interface Props {
  reel: Reel
  clips: ClipSummary[]
  /** shown in the side column (the processing panel) */
  side?: ReactNode
  onOpenEditor: () => void
}

/** Which part of the screen the keys go to. */
type Area = 'queue' | 'cues'

const NO_CUES: Cue[] = []
const NOTHING: ReadonlySet<string> = new Set()
const PLAY_TAIL_S = 0.25 // a subtitle is played a moment past its end
/** The subtitles are built again this long after the last proofreading
 *  decision that changed words: one build for a run of quick decisions. */
const REBUILD_AFTER_MS = 2000
const OUTDATED =
  'The transcript changed since these subtitles were built, so this text no longer matches its words. Build the subtitles again first.'

/** What the words of a spoken subtitle read now (null: a word is gone). */
function wordTexts(index: WordIndex, words: WordAddress[]): (string | null)[] {
  return words.map(([clip, seg, i]) => index.word(clip, seg, i)?.text ?? null)
}

function allThere(raws: (string | null)[]): raws is string[] {
  return raws.every((r) => r != null)
}

export function SubtitlesScreen({ reel, clips, side, onOpenEditor }: Props) {
  const review = useReviewData(reel.id)
  const plan = review.plan
  const subs = useSubtitles(reel.id)
  const tx = useTranscript(reel.id)
  const glossary = useGlossary()
  const reloadTranscript = tx.reload
  const reloadSubtitles = subs.reload

  // The proofreading changed words (a correction taken or undone, a text
  // typed, a run that made the sure ones): built subtitles are built again
  // from them by themselves, once the deciding pauses.
  const [rebuildSoon, setRebuildSoon] = useState(false)
  const rebuildTimer = useRef<number | null>(null)
  const subsNow = useRef({ built: false, wordsChanged: subs.wordsChanged })
  subsNow.current = { built: !!subs.state?.built, wordsChanged: subs.wordsChanged }
  const proofWordsChanged = useCallback(() => {
    void reloadTranscript()
    void reloadSubtitles()
    if (!subsNow.current.built) return
    if (rebuildTimer.current != null) window.clearTimeout(rebuildTimer.current)
    setRebuildSoon(true)
    rebuildTimer.current = window.setTimeout(() => {
      rebuildTimer.current = null
      setRebuildSoon(false)
      void subsNow.current.wordsChanged()
    }, REBUILD_AFTER_MS)
  }, [reloadTranscript, reloadSubtitles])
  // leaving (the screen, or for another video) with that build still to come: start it now
  useEffect(() => {
    const reelId = reel.id
    return () => {
      if (rebuildTimer.current == null) return
      window.clearTimeout(rebuildTimer.current)
      rebuildTimer.current = null
      setRebuildSoon(false)
      void buildSubtitles(reelId, true).catch(() => undefined)
    }
  }, [reel.id])
  const proof = useProofread(reel.id, proofWordsChanged)

  const [player, setPlayer] = useState<ReviewPlayer | null>(null)
  const playerRef = useRef<ReviewPlayer | null>(null)
  const [playing, setPlaying] = useState(false)
  const [area, setArea] = useState<Area>('cues')
  const proofKeys = useRef<((e: KeyboardEvent) => boolean) | null>(null)

  const [filter, setFilter] = useState<RowFilter>('all')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [currentId, setCurrentId] = useState<string | null>(null)
  const [burnPick, setBurnPick] = useState<string | null>(null)
  const [editing, setEditing] = useState<Editing | null>(null)
  const [draft, setDraft] = useState('')
  const [editProblem, setEditProblem] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [pending, setPending] = useState<ReadonlySet<string>>(NOTHING)

  // another video: nothing selected or being edited
  useEffect(() => {
    setSelectedId(null)
    setEditing(null)
    setEditProblem(null)
    setPending(NOTHING)
    setFilter('all')
  }, [reel.id])

  const onPlayer = useCallback((p: ReviewPlayer | null) => {
    playerRef.current = p
    setPlayer(p)
  }, [])

  // ---- the subtitles as rows ------------------------------------------------------------------

  const state = subs.state
  const built = !!state?.built
  const columns = useMemo(() => (state?.built ? columnsOf(state) : []), [state])
  const rows = useMemo(() => (state?.built ? cueRows(state, columns) : []), [state, columns])
  const shown = useMemo(() => visibleRows(rows, filter), [rows, filter])
  const toLook = useMemo(() => rows.reduce((n, r) => n + (r.look ? 1 : 0), 0), [rows])
  const spoken = state?.built_spoken ?? state?.spoken ?? null
  const tracks = useMemo(
    () => (state ? columns.filter((c) => c.kind !== 'source' && state.tracks[c.lang]).map((c) => state.tracks[c.lang]) : []),
    [state, columns],
  )
  const burnTrack = tracks.find((t) => t.lang === burnPick) ?? tracks[0] ?? null
  const burnCues = burnTrack?.cues ?? NO_CUES
  const spine = tracks[0]?.cues ?? NO_CUES
  const rowsRef = useRef(rows)
  rowsRef.current = rows

  // Coming (back) to a video that was left somewhere, here or in Review: the
  // picture is there again (SubtitlePlayer), and so is the table, with the
  // subtitle of that moment (or the next one) selected. Once per video.
  const placed = useRef<string | null>(null)
  useEffect(() => {
    if (placed.current === reel.id || state?.reel_id !== reel.id) return
    placed.current = reel.id
    const t = playheadLeft(reel.id)
    if (t <= 0 || !rows.length) return
    const row = rows.find((r) => r.end > t) ?? rows[rows.length - 1]
    setSelectedId((cur) => cur ?? row.id)
  }, [reel.id, state, rows])

  // the subtitle at the playhead
  useEffect(() => {
    if (!player) return
    let last: string | null | undefined
    const at = (t: number) => {
      const id = cueAt(spine, t)?.id ?? null
      if (id !== last) {
        last = id
        setCurrentId(id)
      }
    }
    at(player.time())
    return player.subscribe(at)
  }, [player, spine])

  // ---- the picture ----------------------------------------------------------------------------

  const frame = useMemo(() => {
    const first = plan?.pieces[0]?.clip_id
    const c = clips.find((x) => x.id === first) ?? clips.find((x) => x.width && x.height)
    return { w: c?.width ?? 0, h: c?.height ?? 0 }
  }, [plan, clips])

  /** Show a subtitle's moment: its middle frame (paused), or play on from its start. */
  const select = useCallback((id: string) => {
    setSelectedId(id)
    const row = rowsRef.current.find((r) => r.id === id)
    const p = playerRef.current
    if (!row || !p) return
    if (p.isPlaying()) {
      p.seek(row.start)
      p.play()
      return
    }
    const tl = p.planTiming
    const mid = (row.start + row.end) / 2
    p.seek(tl ? tl.frameMid(tl.frameAt(mid)) : mid)
  }, [])

  const step = useCallback(
    (dir: 1 | -1) => {
      const p = playerRef.current
      const next = stepRow(shown, selectedId, dir, p ? p.time() : undefined)
      if (next) select(next.id)
    },
    [shown, selectedId, select],
  )

  const playSelected = useCallback(() => {
    const p = playerRef.current
    if (!p) return
    if (p.isPlaying()) {
      p.pause()
      return
    }
    const row = rowsRef.current.find((r) => r.id === selectedId)
    if (row) p.audition(row.start, row.end + PLAY_TAIL_S)
    else p.toggle()
  }, [selectedId])

  // ---- proofreading moments -------------------------------------------------------------------

  const pieces = plan?.pieces
  const timeOf = useCallback((m: ClipMoment) => (pieces ? finishedTime(pieces, m.clipId, m.start) : null), [pieces])
  const hearProblem = useCallback(
    (m: ClipMoment) => {
      if (!plan || !plan.pieces.length) return 'The edit of the video is not loaded, so it cannot be played.'
      return hearSpan(plan.pieces, m.clipId, m.start, m.end, plan.duration) ? null : 'These words are cut out of the video.'
    },
    [plan],
  )
  const onHear = useCallback(
    (m: ClipMoment) => {
      const p = playerRef.current
      if (!plan || !p) return
      const span = hearSpan(plan.pieces, m.clipId, m.start, m.end, plan.duration)
      if (span) p.audition(span.from, span.to)
    },
    [plan],
  )
  const onShow = useCallback(
    (m: ClipMoment) => {
      const p = playerRef.current
      const t = timeOf(m)
      if (!p || t == null || p.isPlaying()) return
      p.seek(t)
    },
    [timeOf],
  )

  // ---- changing a subtitle --------------------------------------------------------------------

  const stopEditing = useCallback(() => {
    setEditing(null)
    setEditProblem(null)
  }, [])

  const startEdit = useCallback(
    (rowId: string, col: number) => {
      if (saving) return
      const row = rowsRef.current.find((r) => r.id === rowId)
      const column = columns[col]
      if (!row || !column) return
      if (rowId !== selectedId) select(rowId)
      const edit = cellEdit(column, row.cells[col], spoken)
      setEditing({ rowId, col, edit })
      setEditProblem(null)
      if (edit.kind === 'translation') setDraft(edit.cue.text)
      else if (edit.kind === 'words') {
        const raws = wordTexts(tx.index, edit.cue.words ?? [])
        const fresh = tx.transcript != null && allThere(raws) && readsAs(raws, edit.cue.text)
        setDraft(fresh ? editableText(raws as string[]) : edit.cue.text)
        if (pending.has(rowId)) setEditProblem('This subtitle is being built again with your change; a moment.')
        else if (tx.transcript && !fresh) setEditProblem(OUTDATED)
      } else setDraft('')
    },
    [saving, columns, selectedId, select, spoken, tx.index, tx.transcript, pending],
  )

  const save = useCallback(async () => {
    if (!editing || saving) return
    const { edit, rowId, col } = editing
    if (edit.kind === 'translation') {
      const text = draft.replace(/\s+/g, ' ').trim()
      if (!text) {
        setEditProblem('The text cannot be empty.')
        return
      }
      if (text === edit.cue.text) {
        stopEditing()
        return
      }
      setSaving(true)
      const problem = await subs.editTranslation(columns[col].lang, edit.cue.id, { text })
      setSaving(false)
      if (problem) setEditProblem(problem)
      else stopEditing()
      return
    }
    if (edit.kind !== 'words') return
    if (!tx.transcript) {
      setEditProblem('The transcript is still loading; try again in a moment.')
      return
    }
    const words = edit.cue.words ?? []
    const raws = wordTexts(tx.index, words)
    if (!allThere(raws) || !readsAs(raws, edit.cue.text)) {
      setEditProblem(OUTDATED)
      return
    }
    const change = planWordEdits(raws, draft)
    if (change.kind === 'unchanged') {
      stopEditing()
      return
    }
    if (change.kind !== 'edits') {
      setEditProblem(refusal(change))
      return
    }
    setSaving(true)
    try {
      await writeWords(
        change.edits.map((e) => ({ clipId: words[e.index][0], segId: words[e.index][1], idx: words[e.index][2], text: e.text })),
      )
    } catch (e) {
      setSaving(false)
      setEditProblem(message(e))
      void tx.reload()
      return
    }
    setSaving(false)
    stopEditing()
    // the words are in the transcript: the subtitles are built again from them
    setPending((p) => new Set(subs.running || subs.busy ? [...p, rowId] : [rowId]))
    void tx.reload()
    await subs.wordsChanged()
  }, [editing, saving, draft, columns, subs, tx, stopEditing])

  const reset = useCallback(
    async (rowId: string, col: number) => {
      const cue = rowsRef.current.find((r) => r.id === rowId)?.cells[col]
      if (!cue || saving) return
      setSaving(true)
      const problem = await subs.editTranslation(columns[col].lang, cue.id, { reset: true })
      setSaving(false)
      if (problem) setEditProblem(problem)
      else stopEditing()
    },
    [saving, subs, columns, stopEditing],
  )

  const openEditor = useCallback(() => {
    playerRef.current?.pause()
    onOpenEditor()
  }, [onOpenEditor])

  const onSelectRow = useCallback(
    (id: string) => {
      if (editing && editing.rowId !== id && !saving) stopEditing()
      select(id)
    },
    [editing, saving, stopEditing, select],
  )

  // ---- keys -----------------------------------------------------------------------------------

  const keyActions = useRef<(e: KeyboardEvent) => void>(() => {})
  keyActions.current = (e: KeyboardEvent) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return
    const ae = document.activeElement as HTMLElement | null
    if (isTypingTarget(ae)) return
    const onButton = !!ae && ae !== document.body && (ae.tagName === 'BUTTON' || ae.tagName === 'A')
    if (area === 'queue') {
      if (proofKeys.current?.(e)) {
        e.preventDefault()
        if (onButton) ae.blur() // the key decided: the focused button must not act too
      }
      return
    }
    switch (e.key) {
      case 'ArrowDown':
      case 'ArrowUp':
        e.preventDefault()
        if (editing && !saving) stopEditing()
        step(e.key === 'ArrowDown' ? 1 : -1)
        return
      case ' ':
        e.preventDefault()
        if (onButton) ae.blur()
        playSelected()
        return
      case 'Escape':
        if (editing && !saving) stopEditing()
        return
    }
    if (e.repeat || !selectedId || onButton) return
    const k = e.key.toLowerCase()
    if (e.key === 'Enter' || k === 'e' || k === 't') {
      const row = rows.find((r) => r.id === selectedId)
      if (!row) return
      const want = k === 't' ? columns.findIndex((c) => c.kind === 'translation') : columns.findIndex((c, i) => c.kind !== 'source' && row.cells[i])
      if (want < 0) return
      e.preventDefault()
      startEdit(selectedId, want)
    }
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => keyActions.current(e)
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // ---- what to show ---------------------------------------------------------------------------

  const noClips = reel.clip_ids.length === 0 || clips.length === 0
  const unprocessed = clips.filter((c) => !c.transcribed)
  const hasPlan = !!plan && plan.pieces.length > 0

  let main: ReactNode
  if (noClips) {
    main = (
      <section className="panel st-empty-state">
        <h2>No subtitles yet</h2>
        <p>This video has no clips. Add your videos and process them in the editor first; the subtitles are made from their transcript.</p>
        <button className="rv-btn" onClick={openEditor}>
          Open in the editor
        </button>
      </section>
    )
  } else if (subs.status === 'loading' && !state) {
    main = <section className="panel muted st-empty-state">Loading the subtitles…</section>
  } else if (subs.status === 'failed' && !state) {
    main = (
      <section className="panel st-empty-state">
        <p className="bad">The subtitles could not be loaded: {subs.problem}</p>
        <button className="rv-btn" onClick={() => void subs.reload()}>
          Try again
        </button>
      </section>
    )
  } else if (state) {
    main = (
      <section className="panel st-subs" aria-label="Subtitles">
        <SubtitleBar reelId={reel.id} data={subs} rebuildSoon={rebuildSoon} />
        {unprocessed.length > 0 && (
          <p className="rv-warn-box st-line">
            Not processed yet: {unprocessed.map((c) => `“${c.name}”`).join(', ')}. Process {unprocessed.length === 1 ? 'it' : 'them'}{' '}
            in the editor first, or {unprocessed.length === 1 ? 'its' : 'their'} words have no subtitles.{' '}
            <button className="rv-link" onClick={openEditor}>
              Open in the editor
            </button>
          </p>
        )}
        {built ? (
          <CueTable
            rows={shown}
            total={rows.length}
            toLook={toLook}
            columns={columns}
            rules={state.settings.rules}
            filter={filter}
            onFilter={setFilter}
            selectedId={selectedId}
            currentId={currentId}
            following={playing}
            editing={editing}
            draft={draft}
            problem={editProblem}
            saving={saving}
            pending={subs.running || subs.busy === 'build' ? pending : NOTHING}
            active={area === 'cues'}
            onActivate={() => setArea('cues')}
            onSelect={onSelectRow}
            onStartEdit={startEdit}
            onDraft={setDraft}
            onSave={() => void save()}
            onCancel={stopEditing}
            onReset={(id, col) => void reset(id, col)}
            onOpenEditor={openEditor}
          />
        ) : (
          !subs.running && (
            <div className="st-empty-state" data-testid="not-built">
              <p>
                No subtitles yet. They are made from the transcript of the finished video, timed to its cuts: choose the
                languages above and press <strong>Build the subtitles</strong>.
              </p>
              <p className="muted">Proofreading first makes them better: what it corrects is in the subtitles from the start.</p>
            </div>
          )
        )}
      </section>
    )
  }

  return (
    <div className="st-layout">
      <div className="st-main">
        {side}
        {review.error && (
          <p className="bad error-box rv-banner" role="alert">
            {review.error}{' '}
            <button className="rv-link" onClick={() => review.setError(null)}>
              OK
            </button>
          </p>
        )}
        {main}
      </div>
      <div className="st-right">
        {hasPlan ? (
          <SubtitlePlayer
            reelId={reel.id}
            arrival={review.arrival}
            plan={plan}
            reload={review.reload}
            frameW={frame.w}
            frameH={frame.h}
            cues={burnCues}
            tracks={tracks}
            burnLang={burnTrack?.lang ?? null}
            onBurnLang={setBurnPick}
            onPlayer={onPlayer}
            onPlaying={setPlaying}
            onStep={step}
          />
        ) : (
          !noClips && (
            <section className="panel muted st-noplayer">
              {review.status === 'loading'
                ? 'Loading the edit…'
                : review.problem
                  ? `No picture: ${review.problem}`
                  : 'No picture: nothing of the videos is in the edit yet.'}
            </section>
          )
        )}
        {!noClips && (
          <ProofreadPanel
            data={proof}
            index={tx.index}
            transcriptReady={tx.transcript != null}
            glossary={glossary}
            active={area === 'queue'}
            onActivate={() => setArea('queue')}
            keys={proofKeys}
            hearProblem={hearProblem}
            onHear={onHear}
            onShow={onShow}
            timeOf={timeOf}
          />
        )}
        {tx.problem && <p className="bad st-note">The transcript could not be read: {tx.problem}</p>}
      </div>
    </div>
  )
}
