/** The subtitle at the playhead drawn over the picture as the export burns it
 *  in: the same lines, at the bottom, sized to the frame (`burnBox`). Follows
 *  the player's time; React renders only when the cue or the size changes. */
import { useEffect, useRef, useState } from 'react'
import type { ReviewPlayer } from '../review/player'
import type { Cue } from './api'
import { BURN_LOOK, burnBox, EM_PER_LINE } from './burnStyle'
import { cueAt } from './rows'

const ratios = new Map<string, number>()

/** The height of the font's ascender plus descender in ems, for the font the
 *  browser really draws with (what libass makes the font size); the fallback
 *  when it cannot be measured. */
function fontLineRatio(fontFamily: string, weight: number): number {
  const key = `${weight} ${fontFamily}`
  const known = ratios.get(key)
  if (known) return known
  let ratio = EM_PER_LINE
  try {
    const drawable = typeof document !== 'undefined' && !/jsdom/i.test(navigator.userAgent)
    const ctx = drawable ? document.createElement('canvas').getContext('2d') : null
    if (ctx) {
      ctx.font = `${weight} 100px ${fontFamily}`
      const m = ctx.measureText('Hg')
      const h = (m.fontBoundingBoxAscent ?? 0) + (m.fontBoundingBoxDescent ?? 0)
      if (h >= 90 && h <= 160) ratio = h / 100
    }
  } catch {
    /* no canvas (tests): the fallback */
  }
  ratios.set(key, ratio)
  return ratio
}

interface Props {
  player: ReviewPlayer | null
  cues: Cue[]
  /** the size of the finished video's frame (the first clip's) */
  videoW: number
  videoH: number
}

function lineRatio(): number {
  const probe = burnBox(1, 1, 1, 1)
  return fontLineRatio(probe.fontFamily, probe.fontWeight)
}

export function BurnOverlay({ player, cues, videoW, videoH }: Props) {
  const box = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 })
  const [cue, setCue] = useState<Cue | null>(null)

  useEffect(() => {
    const el = box.current
    if (!el) return
    const measure = () => {
      const r = el.getBoundingClientRect()
      setSize((s) => (s.w === r.width && s.h === r.height ? s : { w: r.width, h: r.height }))
    }
    measure()
    if (typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  useEffect(() => {
    if (!player) {
      setCue(null)
      return
    }
    let last: Cue | null | undefined
    const show = (t: number) => {
      const c = cueAt(cues, t)
      if (c !== last) {
        last = c
        setCue(c)
      }
    }
    show(player.time())
    return player.subscribe((t) => show(t))
  }, [player, cues])

  const b = size.h > 0 ? burnBox(videoW, videoH, size.w, size.h, BURN_LOOK, lineRatio()) : null
  return (
    <div ref={box} className="st-burn-layer" aria-hidden={!cue}>
      {b && cue && (
        <div
          className="st-burn"
          data-testid="burn"
          data-cue-id={cue.id}
          style={{
            left: b.side,
            right: b.side,
            bottom: b.bottom,
            fontSize: `${b.fontSize}px`,
            lineHeight: `${b.lineHeight}px`,
            fontFamily: b.fontFamily,
            fontWeight: b.fontWeight,
            color: b.color,
            textShadow: b.textShadow,
          }}
        >
          {cue.lines.map((line, i) => (
            <div key={i} className="st-burn-line">
              {line}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
