/** The overlays on the picture, played at their time: pictures and GIFs as
 *  images, videos with their own sound, sounds alone (a small label on the
 *  picture while they play). While one plays with sound the speaker is
 *  lowered by its ducking. The selected one can be moved and resized on the
 *  picture. Elements exist only for overlays near the playhead; their time
 *  and visibility follow the player every frame by direct DOM writes. */
import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { releaseWhenGone } from '../media'
import type { PlanOverlay } from './planApi'
import type { ReviewPlayer } from './player'
import { assetTime, clampCentre, clampWidth, isShown, nearby, onFrame, overlayBox, speakerGain } from './overlayMath'

const WINDOW_STEP_S = 2 // the set of elements is worked out again when the playhead moved this far
const RESYNC_S = 0.25 // a playing overlay this far off the sound is moved
const DRAG_START_PX = 4 // a press that moves less than this is a click: it selects and moves nothing

interface Props {
  player: ReviewPlayer | null
  overlays: PlanOverlay[]
  selectedId: string | null
  frameAspect: number
  onSelect: (id: string) => void
  onChange: (id: string, fields: { x?: number; y?: number; w?: number }, label: string) => void
  onMediaError: (name: string) => void
}

interface Drag {
  id: string
  kind: 'move' | 'size'
  x: number
  y: number
  w: number
}

export function OverlayLayer({ player, overlays, selectedId, frameAspect, onSelect, onChange, onMediaError }: Props) {
  const layer = useRef<HTMLDivElement>(null)
  const [windowT, setWindowT] = useState(0)
  const [drag, setDrag] = useState<Drag | null>(null)
  const shown = useMemo(() => overlays.filter(isShown), [overlays])
  const near = useMemo(() => {
    const list = nearby(shown, windowT, WINDOW_STEP_S + 8, WINDOW_STEP_S + 1)
    const sel = shown.find((o) => o.id === selectedId)
    if (sel && !list.includes(sel)) list.push(sel) // the selected one can be placed while elsewhere
    return list
  }, [shown, windowT, selectedId])
  const nearRef = useRef(near)
  nearRef.current = near
  const allRef = useRef(shown)
  allRef.current = shown
  const selRef = useRef(selectedId)
  selRef.current = selectedId

  // every frame: which overlays show, their media's time, the speaker's level
  useEffect(() => {
    if (!player) return
    let windowAt = -1e9
    return player.subscribe((t, running) => {
      if (Math.abs(t - windowAt) > WINDOW_STEP_S) {
        windowAt = t
        setWindowT(Math.floor(t / WINDOW_STEP_S) * WINDOW_STEP_S)
      }
      player.setSpeakerGain(speakerGain(allRef.current, t))
      const root = layer.current
      if (!root) return
      const playing = player.isPlaying() && running
      const timing = player.planTiming
      for (const o of nearRef.current) {
        const box = root.querySelector<HTMLElement>(`[data-ov="${o.id}"]`)
        if (!box) continue
        // by frames, as the renderer decides it; the sound below runs by the clock
        const active = timing ? onFrame(o, timing.frameAt(t), timing.frameS) : o.out_start! <= t && t < o.out_end!
        const visible = active || o.id === selRef.current
        const want = visible ? '' : 'none'
        if (box.style.display !== want) box.style.display = want
        box.classList.toggle('inactive', !active)
        const media = box.querySelector<HTMLMediaElement>('video, audio')
        if (!media) continue
        if (!active) {
          if (!media.paused) media.pause()
          continue
        }
        const at = assetTime(o, t)
        if (playing) {
          if (media.paused) {
            media.currentTime = at
            void media.play().catch(() => {})
          } else if (Math.abs(media.currentTime - at) > RESYNC_S) {
            media.currentTime = at
          }
        } else {
          if (!media.paused) media.pause()
          if (Math.abs(media.currentTime - at) > 0.04 && !media.seeking) media.currentTime = at
        }
      }
    })
  }, [player])

  // a video or sound whose overlay is no longer near the playhead (or the
  // whole layer, when the screen is left) lets go of its download
  const held = useMemo(() => ({ els: new Set<HTMLMediaElement>() }), [])
  useEffect(() => {
    const now = new Set(Array.from(layer.current?.querySelectorAll<HTMLMediaElement>('video, audio') ?? []))
    for (const el of held.els) if (!now.has(el)) releaseWhenGone(el)
    held.els = now
  })
  useEffect(() => () => held.els.forEach((el) => releaseWhenGone(el)), [held])

  // moving and resizing, in fractions of the frame. A press selects the
  // overlay, and the same press can go on to move it.
  const startDrag = (e: ReactPointerEvent, o: PlanOverlay, kind: Drag['kind']) => {
    e.stopPropagation()
    e.preventDefault()
    if (o.id !== selectedId) onSelect(o.id)
    if (o.mode === 'full' && kind === 'move') return
    const r = layer.current?.getBoundingClientRect()
    if (!r || r.width <= 0 || r.height <= 0) return
    const x0 = e.clientX
    const y0 = e.clientY
    const start = { x: o.x, y: o.y, w: o.w }
    let cur: Drag = { id: o.id, kind, ...start }
    const target = e.currentTarget as HTMLElement
    target.setPointerCapture(e.pointerId)
    let moving = false
    const move = (ev: PointerEvent) => {
      if (!moving && Math.hypot(ev.clientX - x0, ev.clientY - y0) < DRAG_START_PX) return
      moving = true
      const dx = (ev.clientX - x0) / r.width
      const dy = (ev.clientY - y0) / r.height
      cur =
        kind === 'move'
          ? { ...cur, x: clampCentre(start.x + dx), y: clampCentre(start.y + dy) }
          : { ...cur, w: clampWidth(start.w + 2 * dx) }
      setDrag(cur)
    }
    const up = (ev: PointerEvent) => {
      target.removeEventListener('pointermove', move)
      target.removeEventListener('pointerup', up)
      target.removeEventListener('pointercancel', up)
      setDrag(null)
      if (ev.type !== 'pointerup') return
      if (kind === 'move' && (cur.x !== start.x || cur.y !== start.y)) onChange(o.id, { x: cur.x, y: cur.y }, 'move the overlay')
      if (kind === 'size' && cur.w !== start.w) onChange(o.id, { w: cur.w }, 'resize the overlay')
    }
    target.addEventListener('pointermove', move)
    target.addEventListener('pointerup', up)
    target.addEventListener('pointercancel', up)
  }

  return (
    <div ref={layer} className="rv-ov-layer">
      {near.map((o) => {
        const d = drag?.id === o.id ? drag : null
        const box = overlayBox({ ...o, ...(d ? { x: d.x, y: d.y, w: d.w } : {}) }, frameAspect)
        const a = o.asset!
        const selected = o.id === selectedId
        // a sound alone has no box: its label sits in a corner (see review.css)
        const style =
          a.kind === 'audio'
            ? { display: 'none' }
            : {
                left: `${box.left * 100}%`,
                top: `${box.top * 100}%`,
                width: `${box.width * 100}%`,
                height: `${box.height * 100}%`,
                display: 'none',
              }
        const cls = `rv-ov ${o.mode === 'full' ? 'full' : 'over'} ${a.kind}${selected ? ' selected' : ''}`
        return (
          <div
            key={o.id}
            data-ov={o.id}
            className={cls}
            style={style}
            onPointerDown={(e) => startDrag(e, o, 'move')}
            onClick={(e) => e.stopPropagation()}
            title={a.name}
          >
            {(a.kind === 'image' || a.kind === 'gif') && (
              <img src={a.media_url} alt={a.name} draggable={false} onError={() => onMediaError(a.name)} />
            )}
            {a.kind === 'video' && (
              <video
                src={a.media_url}
                preload="auto"
                playsInline
                muted={!(o.volume > 0 && a.has_audio)}
                ref={(el) => {
                  if (el) el.volume = Math.min(1, Math.max(0, o.volume))
                }}
                onError={() => onMediaError(a.name)}
              />
            )}
            {a.kind === 'audio' && (
              <>
                <span className="rv-ov-sound">♪ {a.name}</span>
                <audio
                  src={a.media_url}
                  preload="auto"
                  ref={(el) => {
                    if (el) el.volume = Math.min(1, Math.max(0, o.volume))
                  }}
                  onError={() => onMediaError(a.name)}
                />
              </>
            )}
            {selected && o.mode === 'over' && a.kind !== 'audio' && (
              <span
                className="rv-ov-size"
                title="Drag to resize"
                onPointerDown={(e) => startDrag(e, o, 'size')}
              />
            )}
          </div>
        )
      })}
    </div>
  )
}
