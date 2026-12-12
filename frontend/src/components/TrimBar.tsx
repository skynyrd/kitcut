import { useRef, type KeyboardEvent, type PointerEvent } from 'react'
import { fmtClock } from './libraryFormat'

export const MIN_TRIM = 0.1 // seconds: the shortest part that can be kept

interface Props {
  duration: number
  start: number
  end: number
  /** playhead of the preview, drawn as a line (seconds of the file) */
  current?: number | null
  /** while a handle moves */
  onChange: (start: number, end: number) => void
  /** when a move is finished (pointer released, key pressed) */
  onCommit: (start: number, end: number) => void
  /** a click on the bar outside the handles */
  onSeek?: (t: number) => void
}

/** The default trim of an asset: the whole length as a bar, the kept part
 *  highlighted, an in and an out handle (drag them, or focus one and use
 *  the arrow keys: 0.1 s, with Shift 1 s; Home / End). */
export function TrimBar({ duration, start, end, current, onChange, onCommit, onSeek }: Props) {
  const track = useRef<HTMLDivElement>(null)
  const drag = useRef<{ which: 'in' | 'out'; start: number; end: number } | null>(null)

  const pct = (t: number) => `${(Math.max(0, Math.min(duration, t)) / duration) * 100}%`

  function timeAt(clientX: number): number {
    const r = track.current?.getBoundingClientRect()
    if (!r || r.width <= 0) return 0
    return Math.max(0, Math.min(duration, ((clientX - r.left) / r.width) * duration))
  }

  function place(which: 'in' | 'out', t: number, lo = start, hi = end): [number, number] {
    const v = Math.round(t * 100) / 100
    if (which === 'in') return [Math.max(0, Math.min(v, hi - MIN_TRIM)), hi]
    return [lo, Math.min(duration, Math.max(v, lo + MIN_TRIM))]
  }

  function onHandleDown(which: 'in' | 'out', e: PointerEvent<HTMLButtonElement>) {
    e.preventDefault()
    e.stopPropagation()
    e.currentTarget.setPointerCapture?.(e.pointerId)
    e.currentTarget.focus()
    drag.current = { which, start, end }
  }

  function onHandleMove(e: PointerEvent<HTMLButtonElement>) {
    const d = drag.current
    if (!d) return
    const [lo, hi] = place(d.which, timeAt(e.clientX), d.start, d.end)
    d.start = lo
    d.end = hi
    onChange(lo, hi)
  }

  function onHandleUp() {
    const d = drag.current
    drag.current = null
    if (d) onCommit(d.start, d.end)
  }

  function onKey(which: 'in' | 'out', e: KeyboardEvent<HTMLButtonElement>) {
    const step = e.shiftKey ? 1 : 0.1
    const now = which === 'in' ? start : end
    let t: number | null = null
    if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') t = now - step
    else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') t = now + step
    else if (e.key === 'Home') t = 0
    else if (e.key === 'End') t = duration
    if (t == null) return
    e.preventDefault()
    e.stopPropagation() // the timeline also listens to the arrow keys
    const [lo, hi] = place(which, t)
    onChange(lo, hi)
    onCommit(lo, hi)
  }

  return (
    <div
      className="lib-trim"
      ref={track}
      onPointerDown={(e) => {
        if (onSeek && e.target === e.currentTarget) onSeek(timeAt(e.clientX))
      }}
    >
      <div className="lib-trim-kept" style={{ left: pct(start), width: `calc(${pct(end)} - ${pct(start)})` }} />
      {current != null && <div className="lib-trim-playhead" style={{ left: pct(current) }} />}
      {(['in', 'out'] as const).map((which) => {
        const value = which === 'in' ? start : end
        return (
          <button
            key={which}
            type="button"
            className={`lib-trim-handle ${which}`}
            style={{ left: pct(value) }}
            role="slider"
            aria-label={which === 'in' ? 'Start of the default trim' : 'End of the default trim'}
            aria-valuemin={0}
            aria-valuemax={Math.round(duration * 100) / 100}
            aria-valuenow={value}
            aria-valuetext={`${fmtClock(value)} seconds`}
            onPointerDown={(e) => onHandleDown(which, e)}
            onPointerMove={onHandleMove}
            onPointerUp={onHandleUp}
            onPointerCancel={onHandleUp}
            onKeyDown={(e) => onKey(which, e)}
          />
        )
      })}
    </div>
  )
}
