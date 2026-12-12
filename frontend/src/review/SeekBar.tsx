/** The finished video's seek bar: the playhead, a mark at every cut (the
 *  ones to check stand out), the overlays as bars under it. Click or drag to
 *  move; drag an overlay's bar to move it in time. The playhead moves by
 *  direct DOM writes (no React render per frame). */
import { memo, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import type { PlanOverlay, PlanSeam } from './planApi'
import { isShown } from './overlayMath'
import { fmtTime } from './timing'
import type { ReviewPlayer } from './player'

interface Props {
  player: ReviewPlayer | null
  duration: number
  seams: PlanSeam[]
  checked: ReadonlySet<string>
  selectedKey: string | null
  overlays: PlanOverlay[]
  selectedOverlay: string | null
  onSeek: (t: number) => void
  onSelectOverlay: (id: string) => void
  /** An overlay's bar was dragged: it should start at finished time t. */
  onMoveOverlay: (id: string, t: number) => void
}

function pct(t: number, duration: number): string {
  return `${duration > 0 ? Math.min(100, Math.max(0, (t / duration) * 100)) : 0}%`
}

const Marks = memo(function Marks({
  seams,
  checked,
  selectedKey,
  duration,
}: Pick<Props, 'seams' | 'checked' | 'selectedKey' | 'duration'>) {
  return (
    <div className="rv-marks" aria-hidden="true">
      {seams.map((s) => {
        const check = s.review && !checked.has(s.key)
        const cls = `rv-mark${check ? ' check' : ''}${s.key === selectedKey ? ' selected' : ''}`
        return <span key={s.key} className={cls} style={{ left: pct(s.cut_at, duration) }} />
      })}
    </div>
  )
})

export function SeekBar(props: Props) {
  const { player, duration, seams, checked, selectedKey, overlays, selectedOverlay } = props
  const track = useRef<HTMLDivElement>(null)
  const head = useRef<HTMLDivElement>(null)
  const fill = useRef<HTMLDivElement>(null)
  const [hover, setHover] = useState<{ x: number; t: number } | null>(null)
  const [drag, setDrag] = useState<{ id: string; dt: number } | null>(null)
  const cb = useRef(props)
  cb.current = props

  // the playhead, every frame, straight into the DOM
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
    const target = e.target as HTMLElement
    const ovId = target.closest<HTMLElement>('[data-overlay]')?.dataset.overlay
    const el = e.currentTarget
    el.setPointerCapture(e.pointerId)
    if (ovId) {
      // an overlay's bar: select it; dragging moves it in time
      const o = overlays.find((x) => x.id === ovId)
      cb.current.onSelectOverlay(ovId)
      if (!o || !isShown(o)) return
      const x0 = e.clientX
      const t0 = o.out_start!
      let moved = false
      const move = (ev: PointerEvent) => {
        const dt = timeAt(ev.clientX) - timeAt(x0)
        if (Math.abs(ev.clientX - x0) > 3) moved = true
        if (moved) setDrag({ id: ovId, dt })
      }
      const up = (ev: PointerEvent) => {
        el.removeEventListener('pointermove', move)
        el.removeEventListener('pointerup', up)
        el.removeEventListener('pointercancel', up)
        setDrag(null)
        if (moved && ev.type === 'pointerup') {
          const dt = timeAt(ev.clientX) - timeAt(x0)
          cb.current.onMoveOverlay(ovId, Math.max(0, t0 + dt))
        }
      }
      el.addEventListener('pointermove', move)
      el.addEventListener('pointerup', up)
      el.addEventListener('pointercancel', up)
      return
    }
    cb.current.onSeek(timeAt(e.clientX))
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

  const shown = overlays.filter(isShown)

  return (
    <div className="rv-seek">
      <div
        ref={track}
        className="rv-track"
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
        <div className="rv-rail">
          <div ref={fill} className="rv-fill" />
        </div>
        <Marks seams={seams} checked={checked} selectedKey={selectedKey} duration={duration} />
        {shown.length > 0 && (
          <div className="rv-ov-lane">
            {shown.map((o) => {
              const dt = drag?.id === o.id ? drag.dt : 0
              const start = Math.max(0, o.out_start + dt)
              const end = Math.min(duration, o.out_end + dt)
              return (
                <span
                  key={o.id}
                  data-overlay={o.id}
                  className={`rv-ov-bar${o.id === selectedOverlay ? ' selected' : ''}${o.moved ? ' moved' : ''}`}
                  style={{ left: pct(start, duration), width: pct(Math.max(0, end - start), duration) }}
                  title={`${o.asset?.name ?? 'Overlay'} · ${fmtTime(o.out_start)}–${fmtTime(o.out_end)}${o.moved ? ' · moved' : ''}`}
                />
              )
            })}
          </div>
        )}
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
