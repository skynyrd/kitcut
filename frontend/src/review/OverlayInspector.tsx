/** The selected overlay: where it plays, how it looks and sounds. */
import { useState } from 'react'
import type { OverlayFields, PlanOverlay } from './planApi'
import { hasSound } from './overlayMath'
import { fmtSeconds, fmtTime } from './timing'

interface Props {
  overlay: PlanOverlay
  frameS: number
  busy: boolean
  onChange: (fields: OverlayFields, label: string) => void
  /** Move it to start at finished time t. */
  onMoveTo: (t: number) => void
  onStartAtPlayhead: () => void
  onPlayIt: () => void
  onDelete: () => void
  onClose: () => void
}

const KIND_TEXT = { video: 'Video', audio: 'Sound', image: 'Picture', gif: 'GIF' } as const

export function OverlayInspector({ overlay: o, frameS, busy, onChange, onMoveTo, onStartAtPlayhead, onPlayIt, onDelete, onClose }: Props) {
  const a = o.asset
  const length = o.resolved.duration
  const sound = hasSound(o) || (a != null && (a.kind === 'audio' || (a.kind === 'video' && a.has_audio)))
  const visual = a != null && a.kind !== 'audio'
  const start = o.out_start
  const nudge = (dt: number) => start != null && onMoveTo(Math.max(0, start + dt))
  const setLength = (d: number) =>
    onChange({ duration: Math.round(Math.min(3600, Math.max(0.1, d)) * 1000) / 1000 }, 'change the length')

  return (
    <section className="panel rv-ovi" aria-label="Overlay">
      <div className="panel-head">
        <h2>
          {a ? KIND_TEXT[a.kind] : 'Overlay'}: <span className="rv-ovi-name">{a?.name ?? 'missing'}</span>
        </h2>
        <div className="head-tools">
          {busy && <span className="rv-saving">Saving…</span>}
          <button className="rv-btn" onClick={onPlayIt} disabled={start == null} title="Play the video where it is">
            ▶ Play it
          </button>
          <button className="rv-link" onClick={onClose} title="Esc">
            Close
          </button>
        </div>
      </div>

      {o.hidden ? (
        <p className="bad">Not shown: {o.hidden}.</p>
      ) : (
        <p className="rv-ovi-when">
          Plays {fmtTime(start ?? 0, 2)} – {fmtTime(o.out_end ?? 0, 2)} ({fmtSeconds(length)})
          {o.moved && (
            <span className="rv-warn">
              {' '}
              · moved: its moment was cut out, so it starts {fmtSeconds(o.moved_s)} later in the clip
            </span>
          )}
          {o.out_end != null && start != null && o.out_end - start < length - 0.01 && (
            <span className="rv-warn"> · cut short at the end of the video</span>
          )}
        </p>
      )}

      <div className="rv-fix-grid">
        <div className="rv-fix-row">
          <span className="rv-fix-label">When</span>
          <button className="rv-step" onClick={() => nudge(-1)} disabled={start == null}>
            ◀ 1 s
          </button>
          <button className="rv-step" onClick={() => nudge(-frameS)} disabled={start == null}>
            ◀ 1 frame
          </button>
          <button className="rv-step" onClick={() => nudge(frameS)} disabled={start == null}>
            1 frame ▶
          </button>
          <button className="rv-step" onClick={() => nudge(1)} disabled={start == null}>
            1 s ▶
          </button>
          <button className="rv-link" onClick={onStartAtPlayhead}>
            Start at the playhead
          </button>
        </div>
        <div className="rv-fix-row">
          <span className="rv-fix-label">Length</span>
          <button className="rv-step" onClick={() => setLength(length - 0.5)} disabled={length <= 0.1}>
            − 0.5 s
          </button>
          <span className="rv-fix-value">{fmtSeconds(length)}</span>
          <button className="rv-step" onClick={() => setLength(length + 0.5)}>
            + 0.5 s
          </button>
          {o.duration != null && (
            <button className="rv-link" onClick={() => onChange({ duration: null }, 'length as the file')}>
              As the file
            </button>
          )}
          {a && a.kind !== 'image' && (
            <label className="check inline">
              <input type="checkbox" checked={o.loop} onChange={(e) => onChange({ loop: e.target.checked }, 'loop')} />
              Loop
            </label>
          )}
        </div>
        {visual && (
          <div className="rv-fix-row">
            <span className="rv-fix-label">Shown</span>
            <div className="seg-toggle" role="group" aria-label="How it is shown">
              <button className={o.mode === 'over' ? 'active' : ''} onClick={() => onChange({ mode: 'over' }, 'box')}>
                In a box
              </button>
              <button className={o.mode === 'full' ? 'active' : ''} onClick={() => onChange({ mode: 'full' }, 'full picture')}>
                Full picture
              </button>
            </div>
            {o.mode === 'over' && (
              <Slider
                label={(v) => `Size ${v}%`}
                min={5}
                max={100}
                value={Math.round(o.w * 100)}
                onCommit={(v) => onChange({ w: v / 100 }, 'resize the overlay')}
              />
            )}
            {o.mode === 'over' && (
              <button className="rv-link" onClick={() => onChange({ x: 0.5, y: 0.5 }, 'centre the overlay')}>
                Centre
              </button>
            )}
          </div>
        )}
        {sound && (
          <div className="rv-fix-row">
            <span className="rv-fix-label">Sound</span>
            <Slider
              label={(v) => `Volume ${v}%`}
              min={0}
              max={400}
              step={5}
              value={Math.round(o.volume * 100)}
              onCommit={(v) => onChange({ volume: v / 100 }, 'volume')}
            />
            <Slider
              label={(v) => `Speaker lowered by ${v} dB`}
              min={0}
              max={60}
              value={Math.round(o.duck_db)}
              onCommit={(v) => onChange({ duck_db: v }, 'ducking')}
            />
            {o.volume > 1 && <span className="muted">Heard at 100% here; the export uses the full level.</span>}
          </div>
        )}
      </div>
      <div className="rv-fix-foot">
        <button className="rv-btn danger" onClick={onDelete}>
          Delete
        </button>
        {visual && o.mode === 'over' && <span className="muted rv-fix-hint">Drag it on the picture to move it; the corner resizes it.</span>}
      </div>
    </section>
  )
}

/** A slider that sends its value once it is let go (one change, one undo step). */
function Slider(props: {
  label: (v: number) => string
  min: number
  max: number
  step?: number
  value: number
  onCommit: (v: number) => void
}) {
  const { label, min, max, step = 1, value, onCommit } = props
  const [draft, setDraft] = useState<number | null>(null)
  const commit = () => {
    if (draft != null && draft !== value) onCommit(draft)
    setDraft(null)
  }
  const v = draft ?? value
  return (
    <label className="rv-slider">
      {label(v)}
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={v}
        onChange={(e) => setDraft(Number(e.target.value))}
        onPointerUp={commit}
        onKeyUp={commit}
        onBlur={commit}
      />
    </label>
  )
}
