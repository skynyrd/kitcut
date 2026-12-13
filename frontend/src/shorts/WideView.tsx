/** The whole wide picture, small, with the part the short shows marked on
 *  it. The picture is the frame on screen in the short (copied from the
 *  player's picture when it changes). Clicking puts the window there,
 *  dragging moves it; it is sent when let go. */
import { useEffect, useRef, type PointerEvent as ReactPointerEvent } from 'react'
import type { ReviewPlayer } from '../review/player'
import { cropCentredOn, cropWindow } from './crop'

interface Props {
  player: ReviewPlayer | null
  /** the element the player shows its picture in */
  stage: () => HTMLElement | null
  wide: { w: number; h: number }
  cropX: number
  enabled: boolean
  onCropDraft: (x: number | null) => void
  onCropCommit: (x: number) => void
}

const WIDTH = 240

export function WideView({ player, stage, wide, cropX, enabled, onCropDraft, onCropCommit }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const height = Math.round((WIDTH * wide.h) / wide.w)
  const win = cropWindow(wide.w, wide.h, cropX)

  // the frame on screen, copied when it changes (not every animation frame), and
  // again when a picture has been decoded (a frame drawn before that comes out black)
  useEffect(() => {
    if (!player) return
    let last = ''
    const draw = (force: boolean) => {
      const c = canvas.current
      const root = stage()
      if (!c || !root) return
      const v = root.querySelector<HTMLVideoElement>('video[data-front="1"]')
      const pic = root.dataset.picture ?? 'ok'
      const key = pic !== 'ok' || !v ? `none:${pic}` : `${v.currentSrc}|${v.currentTime.toFixed(3)}|${v.readyState >= 2}`
      if (key === last && !force) return
      last = key
      const ctx = c.getContext('2d')
      if (!ctx) return
      if (pic !== 'ok' || !v || v.readyState < 2) {
        ctx.fillStyle = '#151515'
        ctx.fillRect(0, 0, c.width, c.height)
        return
      }
      try {
        ctx.drawImage(v, 0, 0, c.width, c.height)
      } catch {
        /* not drawable yet */
      }
    }
    const stop = player.subscribe(() => draw(false))
    const videos = Array.from(stage()?.querySelectorAll('video') ?? [])
    const again = () => draw(true)
    for (const v of videos) {
      v.addEventListener('seeked', again)
      v.addEventListener('loadeddata', again)
    }
    return () => {
      stop()
      for (const v of videos) {
        v.removeEventListener('seeked', again)
        v.removeEventListener('loadeddata', again)
      }
    }
  }, [player, stage])

  const at = (el: HTMLElement, clientX: number) => {
    const r = el.getBoundingClientRect()
    return r.width > 0 ? (clientX - r.left) / r.width : 0.5
  }

  const onDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || !enabled) return
    const el = e.currentTarget
    el.setPointerCapture(e.pointerId)
    let x = cropCentredOn(at(el, e.clientX), wide.w, wide.h)
    onCropDraft(x)
    const move = (ev: PointerEvent) => {
      x = cropCentredOn(at(el, ev.clientX), wide.w, wide.h)
      onCropDraft(x)
    }
    const up = (ev: PointerEvent) => {
      el.removeEventListener('pointermove', move)
      el.removeEventListener('pointerup', up)
      el.removeEventListener('pointercancel', up)
      onCropDraft(null)
      if (ev.type === 'pointerup') onCropCommit(x)
    }
    el.addEventListener('pointermove', move)
    el.addEventListener('pointerup', up)
    el.addEventListener('pointercancel', up)
  }

  return (
    <div
      className={`sh-wide${enabled ? '' : ' disabled'}`}
      style={{ width: WIDTH, height }}
      onPointerDown={onDown}
      title={enabled ? 'The whole picture: click or drag to choose the part the short shows' : undefined}
      data-testid="wide-view"
    >
      <canvas ref={canvas} width={WIDTH} height={height} />
      <div className="sh-wide-shade" style={{ left: 0, width: `${win.left * 100}%` }} />
      <div className="sh-wide-shade" style={{ left: `${(win.left + win.width) * 100}%`, right: 0 }} />
      <div
        className="sh-wide-window"
        data-testid="wide-window"
        style={{ left: `${win.left * 100}%`, width: `${win.width * 100}%` }}
      />
    </div>
  )
}
