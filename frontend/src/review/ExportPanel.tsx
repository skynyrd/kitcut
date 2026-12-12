/** Exporting the finished video. Each kind of export says what it asks for,
 *  how it starts, which of the reel's export jobs is its own and which files
 *  it leaves; the panel runs any of them the same way (its progress, its
 *  files, its errors in the server's words). A kind is one entry in KINDS. */
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import {
  getExportState,
  getSubtitleLanguages,
  reveal,
  startFinalCutExport,
  startVideoExport,
  stopJob,
  type ExportJob,
  type ExportState,
  type FinalCutOptions,
  type FinalCutResult,
  type SubtitleFile,
  type SubtitleLanguage,
  type VideoCodec,
  type VideoOptions,
  type VideoQuality,
  type VideoResult,
} from './planApi'
import { fmtTime } from './timing'

const POLL_MS = 400

interface ExportFile {
  label: string
  path: string
}

/** What a kind's options may need from the reel. */
interface Context {
  languages: SubtitleLanguage[]
}

/** The language to draw into the picture: the chosen one while the reel still
 *  has it (the subtitles may have been built again without it). */
function burnLanguage(o: VideoOptions, ctx: Context): string | null {
  return ctx.languages.some((l) => l.lang === o.burn_subtitles) ? o.burn_subtitles : null
}

/** The titles of the Final Cut project as the panel shows and asks for them:
 *  '' for none, a subtitle language the reel has, or 'auto' while no
 *  subtitles are built (the titles are then the transcript). The language is
 *  asked for by name, so what is shown is what is made. */
function titleChoice(o: FinalCutOptions, ctx: Context): string {
  if (o.subtitles === null) return ''
  if (ctx.languages.length === 0) return 'auto'
  return ctx.languages.some((l) => l.lang === o.subtitles) ? (o.subtitles as string) : ctx.languages[0].lang
}

interface ExportKind<O, R> {
  id: string
  title: string
  /** on the button while it runs */
  working: string
  /** "The export" / "The render", for "… failed" */
  noun: string
  /** can be stopped while it runs */
  stoppable: boolean
  defaults: O
  options: (value: O, set: (v: O) => void, disabled: boolean, ctx: Context) => ReactNode
  start: (reelId: string, options: O, ctx: Context) => Promise<{ job_id: string; already_running?: boolean }>
  /** this kind's job among the reel's export jobs */
  job: (state: ExportState) => ExportJob<R> | null
  files: (result: R) => ExportFile[]
  summary: (result: R) => string[]
}

function subtitleFiles(files: SubtitleFile[] | undefined): ExportFile[] {
  return (files ?? []).map((f) => ({ label: `${f.name} subtitles`, path: f.path }))
}

function clippedLine(clipped: number): string[] {
  return clipped > 0 ? [`The sound is too loud in ${clipped} ${clipped === 1 ? 'place' : 'places'} (it clips).`] : []
}

function titlesLine(titles: FinalCutResult['titles']): string[] {
  if (titles === undefined) return [] // (an export made before the result said)
  if (titles === null) return ['No titles.']
  const n = `${titles.count} ${titles.count === 1 ? 'title' : 'titles'}`
  return [
    titles.from === 'subtitles'
      ? `${n} from the ${titles.name} subtitles.`
      : `${n} from the transcript as recognised (no subtitles are built).`,
  ]
}

const finalCut: ExportKind<FinalCutOptions, FinalCutResult> = {
  id: 'final-cut',
  title: 'Export to Final Cut',
  working: 'Exporting…',
  noun: 'The export',
  stoppable: false,
  defaults: { sound: 'rendered', transitions: true, subtitles: 'auto' },
  options: (o, set, disabled, ctx) => (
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
      <label className="rv-export-burn">
        <span className="rv-fix-label">Titles</span>
        <select
          value={titleChoice(o, ctx)}
          disabled={disabled}
          onChange={(e) => set({ ...o, subtitles: e.target.value || null })}
        >
          {ctx.languages.length > 0 ? (
            ctx.languages.map((l) => (
              <option key={l.lang} value={l.lang}>
                {l.name} subtitles
              </option>
            ))
          ) : (
            <option value="auto">The transcript as recognised (no subtitles are built)</option>
          )}
          <option value="">None</option>
        </select>
      </label>
    </>
  ),
  start: (reelId, o, ctx) => startFinalCutExport(reelId, { ...o, subtitles: titleChoice(o, ctx) || null }),
  job: (st) => st.job,
  files: (r) => [
    { label: 'Final Cut project', path: r.fcpxml },
    ...(r.soundtrack ? [{ label: 'Soundtrack', path: r.soundtrack }] : []),
    ...subtitleFiles(r.subtitles),
  ],
  summary: (r) => [
    `${fmtTime(r.duration)} long, ${r.cuts} ${r.cuts === 1 ? 'cut' : 'cuts'}, ${r.sound === 'rendered' ? 'finished sound' : 'clips’ own sound'}${r.transitions ? ', dissolves between clips' : ''}.`,
    ...titlesLine(r.titles),
    ...clippedLine(r.clipped),
    ...(r.warnings ?? []).map((w) => w.message),
  ],
}

const QUALITIES: { id: VideoQuality; label: string; hint: string }[] = [
  { id: 'draft', label: 'Draft', hint: 'Fast, to look at the result; visibly compressed' },
  { id: 'good', label: 'Good', hint: 'Smaller file, fine for most uploads' },
  { id: 'high', label: 'Best', hint: 'For the upload: YouTube compresses it again' },
]

const CODECS: { id: VideoCodec; label: string; hint: string }[] = [
  { id: 'h264', label: 'H.264', hint: 'Plays everywhere' },
  { id: 'hevc', label: 'HEVC', hint: 'About half the size at the same quality; slower to make' },
]

function fileSize(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(bytes >= 1e8 ? 0 : 1)} MB`
  return `${Math.max(1, Math.round(bytes / 1e3))} kB`
}

function took(seconds: number): string {
  if (seconds < 90) return `${Math.round(seconds)} s`
  return `${Math.floor(seconds / 60)} min ${Math.round(seconds % 60)} s`
}

const video: ExportKind<VideoOptions, VideoResult> = {
  id: 'video',
  title: 'Render the video',
  working: 'Rendering…',
  noun: 'The render',
  stoppable: true,
  defaults: { quality: 'high', codec: 'h264', burn_subtitles: null },
  options: (o, set, disabled, ctx) => {
    const burn = burnLanguage(o, ctx)
    return (
      <>
        <div className="rv-feel-row">
          <span className="rv-fix-label">Quality</span>
          <div className="seg-toggle" role="group" aria-label="Quality">
            {QUALITIES.map((q) => (
              <button
                key={q.id}
                className={o.quality === q.id ? 'active' : ''}
                disabled={disabled}
                title={q.hint}
                onClick={() => set({ ...o, quality: q.id })}
              >
                {q.label}
              </button>
            ))}
          </div>
          <span className="rv-fix-label">Format</span>
          <div className="seg-toggle" role="group" aria-label="Format">
            {CODECS.map((c) => (
              <button
                key={c.id}
                className={o.codec === c.id ? 'active' : ''}
                disabled={disabled}
                title={c.hint}
                onClick={() => set({ ...o, codec: c.id })}
              >
                {c.label}
              </button>
            ))}
          </div>
        </div>
        {ctx.languages.length > 0 ? (
          <label className="rv-export-burn">
            <span className="rv-fix-label">Subtitles in the picture</span>
            <select
              value={burn ?? ''}
              disabled={disabled}
              onChange={(e) => set({ ...o, burn_subtitles: e.target.value || null })}
            >
              <option value="">None (only as files next to the video)</option>
              {ctx.languages.map((l) => (
                <option key={l.lang} value={l.lang}>
                  {l.name}
                </option>
              ))}
            </select>
          </label>
        ) : (
          <p className="muted rv-export-hint">No subtitles are built for this video: it is rendered without them.</p>
        )}
      </>
    )
  },
  start: (reelId, o, ctx) => startVideoExport(reelId, { ...o, burn_subtitles: burnLanguage(o, ctx) }),
  job: (st) => st.video ?? null,
  files: (r) => [{ label: 'Video', path: r.video }, ...subtitleFiles(r.subtitles)],
  summary: (r) => {
    const fps = Math.round(r.fps * 100) / 100
    const burned = r.subtitles.find((s) => s.lang === r.burned_subtitles)?.name ?? r.burned_subtitles
    return [
      `${fmtTime(r.duration)} long, ${r.width}×${r.height} at ${fps} fps, ${fileSize(r.size_bytes)}, ${r.cuts} ${r.cuts === 1 ? 'cut' : 'cuts'}${r.overlays > 0 ? `, ${r.overlays} ${r.overlays === 1 ? 'overlay' : 'overlays'}` : ''}.`,
      `${QUALITIES.find((q) => q.id === r.quality)?.label ?? r.quality} quality, ${CODECS.find((c) => c.id === r.codec)?.label ?? r.codec}; it took ${took(r.elapsed)}.`,
      ...(burned ? [`${burned} subtitles are drawn into the picture.`] : []),
      ...clippedLine(r.clipped),
      ...(r.warnings ?? []).map((w) => w.message),
    ]
  },
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const KINDS: ExportKind<any, any>[] = [finalCut, video]

interface Props {
  reelId: string
  planTag: string | null
  /** why exporting cannot work now (nothing to export, say); null: it can */
  blocked: string | null
}

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

function isRunning(job: ExportJob | null | undefined): boolean {
  return !!job && (job.state === 'pending' || job.state === 'running')
}

export function ExportPanel({ reelId, planTag, blocked }: Props) {
  const [kindId, setKindId] = useState(KINDS[0].id)
  const kind = KINDS.find((k) => k.id === kindId) ?? KINDS[0]
  const [options, setOptions] = useState<Record<string, unknown>>(() =>
    Object.fromEntries(KINDS.map((k) => [k.id, k.defaults])),
  )
  const [state, setState] = useState<ExportState | null>(null)
  const [languages, setLanguages] = useState<SubtitleLanguage[]>([])
  const [error, setError] = useState<string | null>(null)
  const [note, setNote] = useState<string | null>(null)
  const [starting, setStarting] = useState(false)
  const [stopping, setStopping] = useState(false)
  const timer = useRef(0)
  const alive = useRef(true)

  const follow = useCallback(async () => {
    window.clearTimeout(timer.current)
    try {
      const st = await getExportState(reelId)
      if (!alive.current) return
      setState(st)
      if (KINDS.some((k) => isRunning(k.job(st)))) timer.current = window.setTimeout(() => void follow(), POLL_MS)
    } catch (e) {
      if (!alive.current) return
      setError(message(e))
      timer.current = window.setTimeout(() => void follow(), POLL_MS * 5)
    }
  }, [reelId])

  useEffect(() => {
    alive.current = true
    setState(null)
    setError(null)
    setNote(null)
    void follow()
    return () => {
      alive.current = false
      window.clearTimeout(timer.current)
    }
  }, [follow])

  // the reel's subtitle languages, read each time a kind's options are opened
  // (they change only where subtitles are built, on another screen)
  useEffect(() => {
    let stop = false
    getSubtitleLanguages(reelId).then(
      (list) => !stop && setLanguages(list),
      () => !stop && setLanguages([]), // none to offer: no subtitles in the picture, the transcript as titles
    )
    return () => {
      stop = true
    }
  }, [reelId, kindId])

  const job = state ? kind.job(state) : null
  const running = isRunning(job)
  const folder = state?.folder ?? null

  const start = async () => {
    setError(null)
    setNote(null)
    setStarting(true)
    try {
      const r = await kind.start(reelId, options[kind.id], { languages })
      if (r.already_running) setNote('It was already running: here it is.')
      await follow()
    } catch (e) {
      setError(message(e))
    } finally {
      setStarting(false)
    }
  }

  const stop = async () => {
    if (!job) return
    setStopping(true)
    try {
      await stopJob(job.id)
      await follow()
    } catch (e) {
      setError(message(e))
    } finally {
      setStopping(false)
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

  // the earlier result goes while a new one is being started
  const result = job?.state === 'done' && !starting ? job.result : null
  const failed = job?.state === 'error' && !starting

  return (
    <section className="panel rv-export" aria-label="Export">
      <div className="panel-head">
        <h2>Export</h2>
        <div className="seg-toggle" role="group" aria-label="Kind of export">
          {KINDS.map((k) => (
            <button
              key={k.id}
              className={k.id === kind.id ? 'active' : ''}
              onClick={() => {
                setKindId(k.id)
                setError(null)
                setNote(null)
              }}
            >
              {k.id === 'final-cut' ? 'Final Cut' : 'Video file'}
              {k.id !== kind.id && state && isRunning(k.job(state)) && <span className="rv-export-busy"> ●</span>}
            </button>
          ))}
        </div>
      </div>
      <div className="rv-export-options">
        {kind.options(
          options[kind.id],
          (v: unknown) => setOptions((o) => ({ ...o, [kind.id]: v })),
          running || starting,
          { languages },
        )}
      </div>
      <div className="rv-export-go">
        <button className="rv-btn primary" onClick={() => void start()} disabled={running || starting || !!blocked}>
          {running ? kind.working : kind.title}
        </button>
        {running && kind.stoppable && (
          <button className="rv-btn" onClick={() => void stop()} disabled={stopping}>
            {stopping ? 'Stopping…' : 'Stop'}
          </button>
        )}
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
      {failed &&
        (job.cancelled ? (
          <p className="muted">Stopped. Nothing was written.</p>
        ) : (
          <p className="bad error-box">
            {kind.noun} failed: {job.error || 'no reason given'}
          </p>
        ))}
      {error && <p className="bad error-box">{error}</p>}
      {note && <p className="muted">{note}</p>}

      {result && (
        <div className="rv-export-result">
          <p className="good">Done.</p>
          {planTag && result.tag && result.tag !== planTag && (
            <p className="muted">Made from an earlier version of the edit: export again to include the latest changes.</p>
          )}
          <ul className="rv-export-notes">
            {kind.summary(result).map((line: string) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
          <ul className="rv-export-files">
            {kind.files(result).map((f: ExportFile) => (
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
