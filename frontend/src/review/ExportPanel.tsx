/** Exporting the finished video. Each kind of export says what it asks for,
 *  how it starts and which files it leaves; the panel runs any of them the
 *  same way (one export of a reel at a time, its progress, its files, its
 *  errors in the server's words). A kind is one entry in KINDS. */
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import {
  getExportState,
  reveal,
  startFinalCutExport,
  type ExportJob,
  type FinalCutOptions,
  type FinalCutResult,
} from './planApi'
import { fmtTime } from './timing'

const POLL_MS = 400

interface ExportFile {
  label: string
  path: string
}

interface ExportKind<O> {
  id: string
  title: string
  defaults: O
  options: (value: O, set: (v: O) => void, disabled: boolean) => ReactNode
  start: (reelId: string, options: O) => Promise<{ job_id: string; already_running?: boolean }>
  /** Is this job's result one of this kind's? */
  owns: (result: unknown) => boolean
  files: (result: never) => ExportFile[]
  summary: (result: never) => string[]
}

const finalCut: ExportKind<FinalCutOptions> = {
  id: 'final-cut',
  title: 'Export to Final Cut',
  defaults: { sound: 'rendered', transitions: true },
  options: (o, set, disabled) => (
    <>
      <div className="rv-feel-row">
        <span className="rv-fix-label">Sound</span>
        <div className="seg-toggle" role="group" aria-label="Sound">
          <button
            className={o.sound === 'rendered' ? 'active' : ''}
            disabled={disabled}
            onClick={() => set({ ...o, sound: 'rendered' })}
            title="One soundtrack with every cut blended, as heard here"
          >
            Finished sound
          </button>
          <button
            className={o.sound === 'clips' ? 'active' : ''}
            disabled={disabled}
            onClick={() => set({ ...o, sound: 'clips' })}
            title="Each clip keeps its own sound, for mixing in Final Cut"
          >
            Clips’ own sound
          </button>
        </div>
      </div>
      <label className="check inline">
        <input
          type="checkbox"
          checked={o.transitions}
          disabled={disabled}
          onChange={(e) => set({ ...o, transitions: e.target.checked })}
        />
        Short dissolves between clips
      </label>
    </>
  ),
  start: startFinalCutExport,
  owns: (r) => !!r && typeof r === 'object' && 'fcpxml' in r,
  files: (r: FinalCutResult) => [
    { label: 'Final Cut project', path: r.fcpxml },
    ...(r.soundtrack ? [{ label: 'Soundtrack', path: r.soundtrack }] : []),
  ],
  summary: (r: FinalCutResult) => {
    const out = [
      `${fmtTime(r.duration)} long, ${r.cuts} ${r.cuts === 1 ? 'cut' : 'cuts'}, ${r.sound === 'rendered' ? 'finished sound' : 'clips’ own sound'}${r.transitions ? ', dissolves between clips' : ''}.`,
    ]
    if (r.clipped > 0) out.push(`The sound is too loud in ${r.clipped} ${r.clipped === 1 ? 'place' : 'places'} (it clips).`)
    for (const w of r.warnings ?? []) out.push(w.message)
    return out
  },
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const KINDS: ExportKind<any>[] = [finalCut]

interface Props {
  reelId: string
  planTag: string | null
  /** why exporting cannot work now (nothing to export, say); null: it can */
  blocked: string | null
}

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

export function ExportPanel({ reelId, planTag, blocked }: Props) {
  const [kindId, setKindId] = useState(KINDS[0].id)
  const kind = KINDS.find((k) => k.id === kindId) ?? KINDS[0]
  const [options, setOptions] = useState<Record<string, unknown>>(() =>
    Object.fromEntries(KINDS.map((k) => [k.id, k.defaults])),
  )
  const [job, setJob] = useState<ExportJob | null>(null)
  const [folder, setFolder] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [note, setNote] = useState<string | null>(null)
  const [starting, setStarting] = useState(false)
  const timer = useRef(0)
  const alive = useRef(true)

  const follow = useCallback(async () => {
    window.clearTimeout(timer.current)
    try {
      const st = await getExportState(reelId)
      if (!alive.current) return
      setJob(st.job)
      setFolder(st.folder)
      if (st.job && (st.job.state === 'pending' || st.job.state === 'running')) {
        timer.current = window.setTimeout(() => void follow(), POLL_MS)
      }
    } catch (e) {
      if (!alive.current) return
      setError(message(e))
      timer.current = window.setTimeout(() => void follow(), POLL_MS * 5)
    }
  }, [reelId])

  useEffect(() => {
    alive.current = true
    setJob(null)
    setError(null)
    setNote(null)
    void follow()
    return () => {
      alive.current = false
      window.clearTimeout(timer.current)
    }
  }, [follow])

  const running = !!job && (job.state === 'pending' || job.state === 'running')

  const start = async () => {
    setError(null)
    setNote(null)
    setStarting(true)
    try {
      const r = await kind.start(reelId, options[kind.id])
      if (r.already_running) setNote('An export of this video was already running: here it is.')
      await follow()
    } catch (e) {
      setError(message(e))
    } finally {
      setStarting(false)
    }
  }

  const show = async (path: string) => {
    setNote(null)
    try {
      const r = await reveal(path)
      if (!r.opened) setNote(`The file manager could not be opened here. The file is at ${r.path}`)
    } catch (e) {
      setError(message(e))
    }
  }

  // the earlier export's result goes while a new one is being started
  const result = job?.state === 'done' && !starting ? job.result : null
  const resultKind = result ? KINDS.find((k) => k.owns(result)) : undefined

  return (
    <section className="panel rv-export" aria-label="Export">
      <div className="panel-head">
        <h2>Export</h2>
        {KINDS.length > 1 && (
          <div className="seg-toggle" role="group" aria-label="Kind of export">
            {KINDS.map((k) => (
              <button key={k.id} className={k.id === kind.id ? 'active' : ''} onClick={() => setKindId(k.id)}>
                {k.title}
              </button>
            ))}
          </div>
        )}
      </div>
      <div className="rv-export-options">
        {kind.options(options[kind.id], (v: unknown) => setOptions((o) => ({ ...o, [kind.id]: v })), running || starting)}
      </div>
      <div className="rv-export-go">
        <button className="rv-btn primary" onClick={() => void start()} disabled={running || starting || !!blocked}>
          {running ? 'Exporting…' : kind.title}
        </button>
        {blocked && <span className="muted">{blocked}</span>}
        {folder && !blocked && (
          <span className="muted rv-export-folder" title={folder}>
            Into {folder}
          </span>
        )}
      </div>

      {running && job && (
        <div className="progress rv-export-progress" role="progressbar" aria-valuenow={Math.round(job.progress * 100)}>
          <div className="bar" style={{ width: `${Math.round(job.progress * 100)}%` }} />
          <span className="progress-label">
            {Math.round(job.progress * 100)}% {job.message}
          </span>
        </div>
      )}
      {job?.state === 'error' && !starting && <p className="bad error-box">The export failed: {job.error || 'no reason given'}</p>}
      {error && <p className="bad error-box">{error}</p>}
      {note && <p className="muted">{note}</p>}

      {result && resultKind && (
        <div className="rv-export-result">
          <p className="good">Done.</p>
          {planTag && (result as FinalCutResult).tag && (result as FinalCutResult).tag !== planTag && (
            <p className="muted">Made from an earlier version of the edit: export again to include the latest changes.</p>
          )}
          <ul className="rv-export-notes">
            {resultKind.summary(result as never).map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
          <ul className="rv-export-files">
            {resultKind.files(result as never).map((f) => (
              <li key={f.path}>
                <span className="rv-fix-label">{f.label}</span>
                <code title={f.path}>{f.path.split(/[\\/]/).pop()}</code>
                <button className="rv-link" onClick={() => void show(f.path)}>
                  Show in Finder
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  )
}
