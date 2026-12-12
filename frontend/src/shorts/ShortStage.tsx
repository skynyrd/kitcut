/** The short's picture: the finished video played by the Review player
 *  (`ReviewPlayer`: its pictures and sound exactly as planned), shown in a
 *  9:16 frame that shows the part of the wide picture the crop selects, as
 *  the renderer will cut it (`crop.ts`). The overlays whose centre falls in
 *  that part are shown where the render puts them. Dragging the picture
 *  sideways moves the crop; the new crop is sent when the pointer is let go.
 *  A click without dragging plays or pauses. */
import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { OverlayLayer } from '../review/OverlayLayer'
import type { PlanOverlay } from '../review/planApi'
import { ReviewPlayer, type PictureState } from '../review/player'
import { coverGeometry, cropAfterDrag, objectPositionX, overlayInShort, SHORT_H, SHORT_W } from './crop'

const DRAG_PX = 4 // less movement than this is a click

export interface StageCallbacks {
  onAuditionEnd: () => void
  onSoundError: (message: string) => void
  onPictureError: (clipId: string) => void
  onPlayRefused: (message: string) => void
  onPlaying: (playing: boolean) => void
}

interface Props {
  /** the stage exists (there is a video to play) */
  active: boolean
  wide: { w: number; h: number } // the wide picture's size (its shape is what matters)
  cropX: number // as shown now (a drag in progress, or what was asked for last)
  cropEnabled: boolean
  overlays: PlanOverlay[]
  clipName: (id: string | null) => string
  missingClip: (id: string | null) => boolean
  callbacks: StageCallbacks
  onPlayer: (p: ReviewPlayer | null) => void
  onToggle: () => void
  onCropDraft: (x: number | null) => void // null: the drag ended
  onCropCommit: (x: number) => void
  onOverlayError: (name: string) => void
}

const noop = () => {}

export function ShortStage(props: Props) {
  const { active, wide, cropX, cropEnabled, overlays, clipName, missingClip, onPlayer, onToggle } = props
  const stageRef = useRef<HTMLDivElement>(null)
  const audioRef = useRef<HTMLAudioElement>(null)
  const v0 = useRef<HTMLVideoElement>(null)
  const v1 = useRef<HTMLVideoElement>(null)
  const [player, setPlayer] = useState<ReviewPlayer | null>(null)
  const [picture, setPicture] = useState<{ clipId: string | null; state: PictureState }>({ clipId: null, state: 'ok' })
  const cb = useRef(props)
  cb.current = props

  useEffect(() => {
    if (!active) return
    const stage = stageRef.current
    const audio = audioRef.current
    const a = v0.current
    const b = v1.current
    if (!stage || !audio || !a || !b) return
    const p = new ReviewPlayer(stage, audio, [a, b], {
      onSoundError: (m) => cb.current.callbacks.onSoundError(m),
      onPictureError: (id) => cb.current.callbacks.onPictureError(id),
      onPicture: (clipId, state) => setPicture({ clipId, state }),
      onPlayRefused: (m) => cb.current.callbacks.onPlayRefused(m),
      onAuditionEnd: () => cb.current.callbacks.onAuditionEnd(),
      onPlaying: (on) => cb.current.callbacks.onPlaying(on),
    })
    setPlayer(p)
    onPlayer(p)
    return () => {
      p.dispose()
      setPlayer(null)
      onPlayer(null)
    }
  }, [active, onPlayer])

  const geo = useMemo(() => coverGeometry(wide.w, wide.h, cropX), [wide.w, wide.h, cropX])
  const pos = objectPositionX(wide.w, wide.h, cropX)
  // the wide picture's own frame under the short's frame (for the overlays), in % of the stage
  const wideBox = {
    left: `${(-geo.x / SHORT_W) * 100}%`,
    top: `${(-geo.y / SHORT_H) * 100}%`,
    width: `${(geo.scaleW / SHORT_W) * 100}%`,
    height: `${(geo.scaleH / SHORT_H) * 100}%`,
  }
  const inCrop = useMemo(
    () => overlays.filter((o) => o.mode !== 'over' || overlayInShort(o, wide.w, wide.h, cropX).inside),
    [overlays, wide.w, wide.h, cropX],
  )

  const onDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return
    const el = e.currentTarget
    const x0 = e.clientX
    const start = cropX
    const width = el.getBoundingClientRect().width
    let dragging = false
    el.setPointerCapture(e.pointerId)
    const move = (ev: PointerEvent) => {
      const dx = ev.clientX - x0
      if (!dragging && Math.abs(dx) < DRAG_PX) return
      if (!cb.current.cropEnabled) return
      dragging = true
      cb.current.onCropDraft(cropAfterDrag(start, dx, width, wide.w, wide.h))
    }
    const up = (ev: PointerEvent) => {
      el.removeEventListener('pointermove', move)
      el.removeEventListener('pointerup', up)
      el.removeEventListener('pointercancel', up)
      if (!dragging) {
        if (ev.type === 'pointerup') onToggle()
        return
      }
      const x = cropAfterDrag(start, ev.clientX - x0, width, wide.w, wide.h)
      cb.current.onCropDraft(null)
      if (ev.type === 'pointerup' && x !== start) cb.current.onCropCommit(x)
    }
    el.addEventListener('pointermove', move)
    el.addEventListener('pointerup', up)
    el.addEventListener('pointercancel', up)
  }

  return (
    <div className="sh-stage-wrap">
      <div
        ref={stageRef}
        className={`sh-stage${cropEnabled ? ' croppable' : ''}`}
        data-testid="short-stage"
        style={{ ['--sh-pos' as string]: `${pos}% 50%` }}
        onPointerDown={onDown}
        title={cropEnabled ? 'Drag sideways to choose the part of the picture; click to play or pause' : undefined}
      >
        <video ref={v0} className="sh-video" muted playsInline />
        <video ref={v1} className="sh-video" muted playsInline />
        <div className="sh-wide-box" style={wideBox}>
          <OverlayLayer
            player={player}
            overlays={inCrop}
            selectedId={null}
            frameAspect={wide.w / wide.h}
            onSelect={noop}
            onChange={noop}
            onMediaError={props.onOverlayError}
          />
        </div>
        {picture.state !== 'ok' && (
          <div className="sh-nopic">
            {picture.state === 'failed'
              ? `The picture of “${clipName(picture.clipId)}” could not be loaded`
              : missingClip(picture.clipId)
                ? `No picture: the original of “${clipName(picture.clipId)}” is not connected`
                : `No picture for “${clipName(picture.clipId)}” yet`}
          </div>
        )}
      </div>
      <audio ref={audioRef} preload="auto" />
    </div>
  )
}
