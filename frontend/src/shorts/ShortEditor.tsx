/** Changing the selected short: where it starts and ends (a frame, half a
 *  second, or at the playhead), the part of the picture it shows, its title
 *  and hook line, its subtitles, and its file (render, show it, copy the
 *  title and hook for the post). Every change is sent at once; what the
 *  server refuses is said in its words. */
import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react'
import type { JobEvent } from '../api'
import { fmtTime, type Frac } from '../review/timing'
import { halfSecondFrames, nudged, rangeProblem, timeOfFrame, type Edge, type FrameRange } from './range'
import type { Quality, ShortRow } from './shortsApi'
import {
  fmtBytes,
  fmtLength,
  hiddenText,
  languageName,
  movedNotes,
  originText,
  qualityLabel,
  QUALITIES,
  RENDER_STATE_TEXT,
  renderState,
  scoreText,
} from './states'

export const TITLE_CHARS = 100 // the server keeps at most this many (shorts.TITLE_CHARS)
export const HOOK_CHARS = 300

// ---- start and end ------------------------------------------------------------------------------

interface EdgeProps {
  range: FrameRange
  seq: Frac
  totalFrames: number
  disabled: boolean
  onRange: (r: FrameRange, edge: Edge) => void
  onHere: (edge: Edge) => void
}

function EdgeRow({ edge, range, seq, totalFrames, disabled, onRange }: Omit<EdgeProps, 'onHere'> & { edge: Edge }) {
  const half = halfSecondFrames(seq)
  const btn = (frames: number, label: string, what: string) => {
    const r = nudged(range, edge, frames, totalFrames)
    const same = r.f0 === range.f0 && r.f1 === range.f1
    const problem = same ? 'it is at the edge of the video' : rangeProblem(r, totalFrames, seq)
    return (
      <button
        className="rv-step"
        disabled={disabled || !!problem}
        title={problem ? `Not possible: ${problem}` : what}
        onClick={() => onRange(r, edge)}
      >
        {label}
      </button>
    )
  }
  const name = edge === 'start' ? 'Start' : 'End'
  const t = timeOfFrame(edge === 'start' ? range.f0 : range.f1, seq)
  return (
    <div className="rv-fix-row sh-edge-row" role="group" aria-label={name}>
      <span className="sh-edge-label">{name}</span>
      {btn(-half, '◀◀ ½ s', `${name} half a second earlier`)}
      {btn(-1, '◀ frame', `${name} a frame earlier`)}
      <span className="sh-edge-value" data-testid={`${edge}-value`}>
        {fmtTime(t, 2)}
      </span>
      {btn(1, 'frame ▶', `${name} a frame later`)}
      {btn(half, '½ s ▶▶', `${name} half a second later`)}
    </div>
  )
}

export function EdgeControls({ onHere, ...props }: EdgeProps) {
  return (
    <div className="sh-edges">
      <EdgeRow edge="start" {...props} />
      <EdgeRow edge="end" {...props} />
      <div className="rv-fix-row sh-edge-row">
        <span className="muted sh-here-label">At the playhead:</span>
        <button
          className="rv-step"
          disabled={props.disabled}
          onClick={() => onHere('start')}
          title="The short starts with the frame on screen ([)"
        >
          Start here [
        </button>
        <button
          className="rv-step"
          disabled={props.disabled}
          onClick={() => onHere('end')}
          title="The short ends with the frame on screen (])"
        >
          End here ]
        </button>
      </div>
    </div>
  )
}

// ---- text fields: sent when left (or on Enter) ------------------------------------------------------

function TextField({
  label,
  value,
  maxLength,
  multiline,
  placeholder,
  onCommit,
}: {
  label: string
  value: string
  maxLength: number
  multiline?: boolean
  placeholder?: string
  onCommit: (text: string) => void
}) {
  const [text, setText] = useState(value)
  const focused = useRef(false)
  const dropped = useRef(false) // Escape: leave without sending
  // the server's value shows unless it is being typed over
  useEffect(() => {
    if (!focused.current) setText(value)
  }, [value])
  const commit = () => {
    if (text !== value) onCommit(text)
  }
  const onKey = (e: ReactKeyboardEvent<HTMLInputElement | HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      ;(e.currentTarget as HTMLElement).blur()
    } else if (e.key === 'Escape') {
      dropped.current = true
      setText(value)
      ;(e.currentTarget as HTMLElement).blur()
    }
  }
  const common = {
    value: text,
    maxLength,
    placeholder,
    'aria-label': label,
    onFocus: () => {
      focused.current = true
    },
    onBlur: () => {
      focused.current = false
      if (dropped.current) dropped.current = false
      else commit()
    },
    onChange: (e: { target: { value: string } }) => setText(e.target.value),
    onKeyDown: onKey,
  }
  return (
    <label className="sh-field">
      <span className="rv-fix-label">{label}</span>
      {multiline ? <textarea rows={2} {...common} /> : <input type="text" {...common} />}
    </label>
  )
}

// ---- copying for the post -------------------------------------------------------------------------

async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text)
      return true
    }
  } catch {
    /* try the old way */
  }
  const area = document.createElement('textarea')
  area.value = text
  area.setAttribute('readonly', '')
  area.style.position = 'fixed'
  area.style.opacity = '0'
  document.body.appendChild(area)
  area.select()
  let ok = false
  try {
    ok = document.execCommand('copy')
  } catch {
    ok = false
  }
  area.remove()
  return ok
}

function CopyButton({ text, label }: { text: string; label: string }) {
  const [done, setDone] = useState<'copied' | 'failed' | null>(null)
  useEffect(() => {
    if (!done) return
    const t = window.setTimeout(() => setDone(null), 1600)
    return () => window.clearTimeout(t)
  }, [done])
  return (
    <button
      className="rv-btn subtle"
      disabled={!text.trim()}
      onClick={() => void copyText(text).then((ok) => setDone(ok ? 'copied' : 'failed'))}
    >
      {done === 'copied' ? 'Copied' : done === 'failed' ? 'Could not copy' : label}
    </button>
  )
}

// ---- the rest of the short -------------------------------------------------------------------------

export interface RenderingOfShort {
  running: boolean // a render (of any short) is running: one at a time
  live: JobEvent | null // this short's render, while it runs
  failure: string | null // this short's last render in this run failed
}

interface DetailsProps {
  short: ShortRow
  total: number
  spoken: string
  translations: { lang: string; name: string }[]
  languagesKnown: boolean
  busy: boolean
  error: string | null
  rendering: RenderingOfShort
  quality: Quality
  onQuality: (q: Quality) => void
  onChange: (fields: { title?: string; hook?: string; subtitles?: boolean; language?: string | null }) => void
  onRender: () => void
  onStopRender: () => void
  onReveal: (path: string) => void
  onDelete: () => void
  onDismissError: () => void
}

export function ShortDetails(props: DetailsProps) {
  const { short: s, total, spoken, translations, languagesKnown, busy, error, rendering, quality } = props
  const st = renderState(s)
  const r = s.render
  const score = s.origin === 'claude' ? scoreText(s.score) : null
  const notes = movedNotes(s)
  const langValue = s.language_auto || s.language === spoken ? '' : s.language
  const unknownLang = langValue && !translations.some((t) => t.lang === langValue)

  return (
    <section className="panel sh-details" aria-label="The selected short">
      <div className="panel-head sh-details-head">
        <h2>
          {s.number != null ? (
            <>
              Short {s.number} <span className="muted">of {total}</span>
            </>
          ) : (
            'Hidden short'
          )}
        </h2>
        <span className="sh-mono muted">
          {s.out_start != null && s.out_end != null && `${fmtTime(s.out_start, 2)}–${fmtTime(s.out_end, 2)} · `}
          {fmtLength(s.duration)}
        </span>
        {busy && <span className="rv-saving">Saving…</span>}
        <div className="head-tools">
          <button className="rv-btn danger" onClick={props.onDelete} title="Delete this short (it can be brought back for a few seconds)">
            Delete
          </button>
        </div>
      </div>

      {error && (
        <p className="bad error-box sh-error" role="alert">
          {error}{' '}
          <button className="rv-link" onClick={props.onDismissError}>
            OK
          </button>
        </p>
      )}
      {s.hidden && <p className="rv-warn-box sh-state">{hiddenText(s.hidden)}</p>}
      {notes.map((n) => (
        <p key={n} className="rv-note sh-state">
          {n}
        </p>
      ))}

      <div className="sh-fields">
        <TextField label="Title" value={s.title} maxLength={TITLE_CHARS} onCommit={(title) => props.onChange({ title })} />
        <TextField
          label="Hook line"
          value={s.hook}
          maxLength={HOOK_CHARS}
          multiline
          placeholder="The first line of the post"
          onCommit={(hook) => props.onChange({ hook })}
        />
      </div>

      <div className="sh-subs-row">
        <label className="check inline">
          <input type="checkbox" checked={s.subtitles} onChange={(e) => props.onChange({ subtitles: e.target.checked })} />
          Subtitles
        </label>
        <label className="sh-lang">
          <span className="rv-fix-label">Language</span>
          <select
            value={langValue}
            disabled={!s.subtitles}
            onChange={(e) => props.onChange({ language: e.target.value || null })}
            aria-label="Subtitle language"
          >
            <option value="">{languageName(spoken)} (spoken)</option>
            {translations
              .filter((t) => t.lang !== spoken)
              .map((t) => (
                <option key={t.lang} value={t.lang}>
                  {t.name}
                </option>
              ))}
            {unknownLang && <option value={langValue}>{languageName(langValue)} (not built)</option>}
          </select>
        </label>
        {languagesKnown && translations.filter((t) => t.lang !== spoken).length === 0 && (
          <span className="muted sh-hint">Other languages show up here once subtitles in them are built.</span>
        )}
      </div>

      <div className="sh-said">
        <span className="rv-fix-label">What is said</span>
        <p className="sh-said-text">{s.text || <span className="muted">No words in it.</span>}</p>
      </div>
      <p className="sh-origin muted">
        {originText(s)}
        {score && ` · Claude’s score ${score}`}
      </p>
      {s.origin === 'claude' && s.why && <p className="sh-why">Why Claude chose it: {s.why}</p>}

      <div className="sh-file" aria-label="The file">
        <div className="sh-file-head">
          <span className="rv-fix-label">File</span>
          <span className={`sh-file-state sh-tag-${st}`}>{RENDER_STATE_TEXT[st]}</span>
          {r && r.exists && <span className="muted">· {qualityLabel(r.quality)} quality</span>}
        </div>
        {r && r.exists && (
          <div className="sh-file-line">
            <code title={r.video}>{r.file_name}</code>
            <span>
              {fmtLength(r.duration)} · {fmtBytes(r.size_bytes)}
            </span>
            <button className="rv-link" onClick={() => props.onReveal(r.video)}>
              Show in Finder
            </button>
          </div>
        )}
        {st === 'stale' && <p className="sh-file-note">Made from an earlier edit: render it again to include the latest changes.</p>}
        {r && r.exists && r.left_out.length > 0 && (
          <ul className="sh-file-notes">
            {r.left_out.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        )}
        {r && r.exists && r.warnings.length > 0 && (
          <ul className="sh-file-notes">
            {r.warnings.map((w) => (
              <li key={w.message}>{w.message}</li>
            ))}
          </ul>
        )}
        <div className="sh-file-go">
          <button
            className="rv-btn primary"
            onClick={props.onRender}
            disabled={rendering.running || !!s.hidden}
            title={s.hidden ? 'A hidden short cannot be rendered' : rendering.running && !rendering.live ? 'Another render is running' : undefined}
          >
            {rendering.live ? 'Rendering…' : r ? 'Render again' : 'Render'}
          </button>
          <div className="seg-toggle" role="group" aria-label="Quality">
            {QUALITIES.map((q) => (
              <button
                key={q.id}
                className={q.id === quality ? 'active' : ''}
                onClick={() => props.onQuality(q.id)}
                title={q.title}
                disabled={rendering.running}
              >
                {q.label}
              </button>
            ))}
          </div>
          <CopyButton text={s.title} label="Copy title" />
          <CopyButton text={s.hook} label="Copy hook" />
        </div>
        {rendering.live && (
          <div className="sh-progress-row">
            <div className="progress" role="progressbar" aria-valuenow={Math.round(rendering.live.progress * 100)}>
              <div className="bar" style={{ width: `${Math.round(rendering.live.progress * 100)}%` }} />
              <span className="progress-label">
                {Math.round(rendering.live.progress * 100)}% {rendering.live.message}
              </span>
            </div>
            <button className="rv-btn subtle" onClick={props.onStopRender}>
              Stop
            </button>
          </div>
        )}
        {rendering.failure && <p className="bad error-box">The render failed: {rendering.failure}</p>}
      </div>
    </section>
  )
}
