/** The start and end of a short on the finished video, in whole frames: a
 *  short covers finished frames f0 .. f1-1, from f0 * frame to f1 * frame
 *  seconds. Moving an edge, putting it at the playhead, a new short at the
 *  playhead, and what the server would refuse. DOM-free. */
import type { Frac } from '../review/timing'

export const MIN_SHORT_S = 1 // the server's least (shorts.MIN_SHOWN_S)
export const MAX_SHORT_S = 180 // the server's most (shorts.MAX_SHORT_S: Instagram's limit for a reel)
export const NEW_SHORT_S = 30 // a short made at the playhead
export const EDGE_HEAR_S = 2 // a changed edge is heard over this long

export type Edge = 'start' | 'end'

export interface FrameRange {
  f0: number
  f1: number
}

export function frameS(seq: Frac): number {
  return seq.n / seq.d
}

/** Seconds of frame boundary f (exact up to floating point). */
export function timeOfFrame(f: number, seq: Frac): number {
  return (f * seq.n) / seq.d
}

/** The frame boundary nearest to t seconds (how the server reads a time it is sent). */
export function frameOfTime(t: number, seq: Frac): number {
  return Math.round((t * seq.d) / seq.n)
}

/** The frame on screen at t (the playhead's frame), within the video. */
export function frameAtTime(t: number, seq: Frac, totalFrames: number): number {
  const f = Math.floor((t * seq.d) / seq.n + 1e-3)
  return Math.min(Math.max(f, 0), Math.max(0, totalFrames - 1))
}

/** Frames in about half a second (rounded to whole frames). */
export function halfSecondFrames(seq: Frac): number {
  return Math.max(1, Math.round(0.5 / frameS(seq)))
}

/** Why the server would refuse this range, in its words; null when it is fine. */
export function rangeProblem(r: FrameRange, totalFrames: number, seq: Frac): string | null {
  if (r.f0 < 0) return 'the start lies before the video starts'
  if (r.f1 > totalFrames) return 'the end lies after the video ends'
  if (r.f1 <= r.f0) return 'the end of a short must come after its start'
  const length = timeOfFrame(r.f1 - r.f0, seq)
  if (length < MIN_SHORT_S - 1e-9) return `a short must be at least ${MIN_SHORT_S} s long`
  if (length > MAX_SHORT_S + 1e-9) return `a short can be at most ${MAX_SHORT_S} s long (Instagram's limit for a reel)`
  return null
}

/** One edge moved by `frames` (negative: earlier), kept inside the video. */
export function nudged(r: FrameRange, edge: Edge, frames: number, totalFrames: number): FrameRange {
  const clamp = (f: number) => Math.min(Math.max(f, 0), totalFrames)
  return edge === 'start' ? { f0: clamp(r.f0 + frames), f1: r.f1 } : { f0: r.f0, f1: clamp(r.f1 + frames) }
}

/** The edge put at the frame on screen at the playhead: the short starts
 *  with that frame, or ends with it (it is the last frame shown). */
export function edgeAtPlayhead(r: FrameRange, edge: Edge, t: number, seq: Frac, totalFrames: number): FrameRange {
  const f = frameAtTime(t, seq, totalFrames)
  return edge === 'start' ? { f0: f, f1: r.f1 } : { f0: r.f0, f1: f + 1 }
}

/** A new short at the playhead: from the frame on screen, NEW_SHORT_S long,
 *  ending with the video at the latest. Too close to the end for a short of
 *  its own: the last NEW_SHORT_S of the video. */
export function newShortRange(t: number, seq: Frac, totalFrames: number): FrameRange {
  const n = Math.round(NEW_SHORT_S / frameS(seq))
  const f0 = frameAtTime(t, seq, totalFrames)
  const f1 = Math.min(totalFrames, f0 + n)
  if (timeOfFrame(f1 - f0, seq) < MIN_SHORT_S) return { f0: Math.max(0, f1 - n), f1 }
  return { f0, f1 }
}

/** What to play to hear a changed edge: the first or the last EDGE_HEAR_S. */
export function edgeToHear(r: FrameRange, edge: Edge, seq: Frac): { from: number; to: number } {
  const t0 = timeOfFrame(r.f0, seq)
  const t1 = timeOfFrame(r.f1, seq)
  return edge === 'start'
    ? { from: t0, to: Math.min(t1, t0 + EDGE_HEAR_S) }
    : { from: Math.max(t0, t1 - EDGE_HEAR_S), to: t1 }
}

/** The range a short has on screen now: what was asked for last (start and
 *  end in seconds), else the server's frames. */
export function rangeOf(
  frames: [number, number] | null,
  draft: { start?: number; end?: number } | undefined,
  seq: Frac,
): FrameRange | null {
  if (!frames) {
    if (draft?.start != null && draft.end != null) return { f0: frameOfTime(draft.start, seq), f1: frameOfTime(draft.end, seq) }
    return null
  }
  return {
    f0: draft?.start != null ? frameOfTime(draft.start, seq) : frames[0],
    f1: draft?.end != null ? frameOfTime(draft.end, seq) : frames[1],
  }
}
