/** The whole finished video: the playhead, and every short as a bar under
 *  it (shorts that overlap get lanes of their own; the selected one stands
 *  out). Click or drag to move; a click on a short's bar selects it. The
 *  playhead moves by direct DOM writes (no React render per frame). */
import { memo, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import type { ReviewPlayer } from '../review/player'
import { fmtTime } from '../review/timing'
import { lanes } from './lanes'

export interface SeekShort {
  id: string
  number: number | null
  title: string
  out_start: number | null
  out_end: number | null
}

interface Props {
  player: ReviewPlayer | null
  duration: number
  shorts: SeekShort[]
  selectedId: string | null
  onSeek: (t: number) => void
  onSelect: (id: string, t: number) => void
}

const LANE_H = 9
const MAX_LANES = 4

function pct(t: number, duration: number): string {
  return `${duration > 0 ? Math.min(100, Math.max(0, (t / duration) * 100)) : 0}%`
}

const Bars = memo(function Bars({
  shorts,
  selectedId,
  duration,
}: Pick<Props, 'shorts' | 'selectedId' | 'duration'>) {
  const shown = useMemo(
    () => shorts.filter((s): s is SeekShort & { out_start: number; out_end: number } => s.out_start != null && s.out_end != null),
    [shorts],
  )
  const lane = useMemo(() => lanes(shown.map((s) => [s.out_start, s.out_end] as [number, number]), MAX_LANES), [shown])
  const count = Math.max(1, ...lane.map((l) => l + 1))
  return (
    <div className="sh-bars" style={{ height: count * (LANE_H + 2) }}>
      {shown.map((s, i) => (
        <span
          key={s.id}
          data-short={s.id}
          className={`sh-bar${s.id === selectedId ? ' selected' : ''}`}
          style={{ left: pct(s.out_start, duration), width: pct(s.out_end - s.out_start, duration), top: lane[i] * (LANE_H + 2) }}
          title={`${s.number ?? ''} ${s.title} · ${fmtTime(s.out_start)}–${fmtTime(s.out_end)}`.trim()}
        />
      ))}
    </div>
  )
})

export function ShortsSeekBar({ player, duration, shorts, selectedId, onSeek, onSelect }: Props) {
  const track = useRef<HTMLDivElement>(null)
  const head = useRef<HTMLDivElement>(null)
  const fill = useRef<HTMLDivElement>(null)
  const [hover, setHover] = useState<{ x: number; t: number } | null>(null)
  const cb = useRef({ onSeek, onSelect })
  cb.current = { onSeek, onSelect }

  useEffect(() => {
    if (!player) return
    return player.subscribe((t) => {
      const p = pct(t, player.duration)
      if (head.current && head.current.style.left !== p) head.current.style.left = p
      if (fill.current && fill.current.style.width !== p) fill.current.style.width = p
    })
  }, [player])

  const timeAt = (clientX: number): number => {
    const r = track.current?.getBoundingClientRect()
    if (!r || r.width <= 0) return 0
    return Math.min(1, Math.max(0, (clientX - r.left) / r.width)) * duration
  }

  const onDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return
    const el = e.currentTarget
    el.setPointerCapture(e.pointerId)
    const id = (e.target as HTMLElement).closest<HTMLElement>('[data-short]')?.dataset.short
    const t = timeAt(e.clientX)
    if (id) cb.current.onSelect(id, t)
    else cb.current.onSeek(t)
    const move = (ev: PointerEvent) => cb.current.onSeek(timeAt(ev.clientX))
    const up = () => {
      el.removeEventListener('pointermove', move)
      el.removeEventListener('pointerup', up)
      el.removeEventListener('pointercancel', up)
    }
    el.addEventListener('pointermove', move)
    el.addEventListener('pointerup', up)
    el.addEventListener('pointercancel', up)
  }

  return (
    <div className="sh-seek">
      <div
        ref={track}
        className="sh-track"
        role="slider"
        aria-label="Position in the finished video"
        aria-valuemin={0}
        aria-valuemax={Math.round(duration * 10) / 10}
        tabIndex={-1}
        onPointerDown={onDown}
        onPointerMove={(e) => {
          const r = track.current?.getBoundingClientRect()
          if (r) setHover({ x: e.clientX - r.left, t: timeAt(e.clientX) })
        }}
        onPointerLeave={() => setHover(null)}
      >
        <div className="rv-rail sh-rail">
          <div ref={fill} className="rv-fill" />
        </div>
        <Bars shorts={shorts} selectedId={selectedId} duration={duration} />
        <div ref={head} className="rv-head" />
        {hover && (
          <span className="rv-hover" style={{ left: hover.x }}>
            {fmtTime(hover.t)}
          </span>
        )}
      </div>
    </div>
  )
}
