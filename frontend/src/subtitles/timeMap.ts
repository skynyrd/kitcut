/** Where a moment of a clip plays in the finished video (the plan's pieces:
 *  source seconds [src_start, src_end) of a clip play at [out_start, out_end)).
 *  DOM-free. */
import type { PlanPiece } from '../review/planApi'

/** The finished time of second `t` of clip `clipId`. A moment that was cut
 *  out goes to the nearest edge of what is kept of that clip; null when
 *  nothing of the clip is in the video. */
export function finishedTime(pieces: PlanPiece[], clipId: string, t: number): number | null {
  let best: { d: number; out: number } | null = null
  for (const p of pieces) {
    if (p.clip_id !== clipId) continue
    if (t >= p.src_start && t < p.src_end) return p.out_start + (t - p.src_start)
    const d = t < p.src_start ? p.src_start - t : t - p.src_end
    const out = t < p.src_start ? p.out_start : p.out_end
    if (!best || d < best.d) best = { d, out }
  }
  return best ? best.out : null
}

/** What to play to hear words at [start, end] of a clip: from `pad` seconds
 *  before to `pad` after, in the finished video; null when they are not in it. */
export function hearSpan(
  pieces: PlanPiece[],
  clipId: string,
  start: number,
  end: number,
  duration: number,
  pad = 1,
): { from: number; to: number; at: number } | null {
  const a = finishedTime(pieces, clipId, start)
  const b = finishedTime(pieces, clipId, Math.max(start, end - 1e-3))
  if (a == null || b == null) return null
  return { from: Math.max(0, a - pad), to: Math.min(duration, Math.max(a, b) + pad), at: a }
}
