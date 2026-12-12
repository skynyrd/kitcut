/** Time ↔ piece ↔ frame of the finished video, worked out on the exact
 *  fractions the plan gives (`frame`, `clips[].frame`, `frames`,
 *  `src_frame`), never on the rounded seconds.
 *
 *  Finished frame F is shown from F * seq to (F + 1) * seq (seq = the
 *  finished video's frame). Piece p covers finished frames first(p) ..
 *  first(p) + frames(p) - 1; its j-th frame shows, of its clip:
 *  - a clip at the finished video's rate: frame src_frame + j;
 *  - a clip at another rate: the frame on screen at source second
 *    src_frame * clip + j * seq, counting a frame as on screen from a quarter
 *    of a frame before its start (what the renderer and Final Cut show).
 *  To show clip frame k, a player seeks to the middle of it: zero + (k + 0.5) * clip.
 *
 *  Framework-free and DOM-free: the player and the tests use it alike. */
import type { FrameDuration, PlanClip, PlanPiece } from './planApi'

export interface Frac {
  n: number
  d: number
}

function gcd(a: number, b: number): number {
  a = Math.abs(a)
  b = Math.abs(b)
  while (b) [a, b] = [b, a % b]
  return a || 1
}

export function frac([n, d]: FrameDuration): Frac {
  if (!(Number.isInteger(n) && Number.isInteger(d) && n > 0 && d > 0)) {
    throw new Error(`not a frame duration: ${n}/${d}`)
  }
  const g = gcd(n, d)
  return { n: n / g, d: d / g }
}

export function sameFrac(a: Frac, b: Frac): boolean {
  return a.n === b.n && a.d === b.d
}

export function seconds(f: Frac): number {
  return f.n / f.d
}

/** Frames per second written the way an editor reads it (29.97, 25, 30). */
export function fpsText(f: Frac): string {
  const fps = f.d / f.n
  return Number.isInteger(fps) ? String(fps) : fps.toFixed(2)
}

/** A frame number counts from the start of the frame; times read back from
 *  media elements and rounded to the microsecond can sit a hair before it. */
export const FRAME_EPSILON = 1e-3

export interface TimedPiece {
  index: number
  clipId: string
  first: number // first finished frame
  frames: number
  srcFrame: number
  clip: Frac // the clip's own frame
  sameRate: boolean
  outStart: number // seconds, from the exact frame numbers
  outEnd: number
  srcStart: number // source seconds of its first frame (src_frame * clip)
}

export class PlanTiming {
  readonly seq: Frac
  readonly frameS: number
  readonly pieces: TimedPiece[]
  readonly totalFrames: number
  readonly duration: number

  constructor(frame: FrameDuration, pieces: PlanPiece[], clips: Pick<PlanClip, 'id' | 'frame'>[]) {
    this.seq = frac(frame)
    this.frameS = seconds(this.seq)
    const clipFrame = new Map<string, Frac>()
    for (const c of clips) if (c.frame) clipFrame.set(c.id, frac(c.frame))
    let first = 0
    this.pieces = pieces.map((p, index) => {
      const clip = clipFrame.get(p.clip_id) ?? this.seq
      const piece: TimedPiece = {
        index,
        clipId: p.clip_id,
        first,
        frames: p.frames,
        srcFrame: p.src_frame,
        clip,
        sameRate: sameFrac(clip, this.seq),
        outStart: (first * this.seq.n) / this.seq.d,
        outEnd: ((first + p.frames) * this.seq.n) / this.seq.d,
        srcStart: (p.src_frame * clip.n) / clip.d,
      }
      first += p.frames
      return piece
    })
    this.totalFrames = first
    this.duration = (first * this.seq.n) / this.seq.d
  }

  /** The finished frame shown at time t (clamped to the video). */
  frameAt(t: number): number {
    if (this.totalFrames === 0) return 0
    const f = Math.floor((t * this.seq.d) / this.seq.n + FRAME_EPSILON)
    return Math.min(Math.max(f, 0), this.totalFrames - 1)
  }

  frameStart(f: number): number {
    return (f * this.seq.n) / this.seq.d
  }

  /** The middle of finished frame f: where a player puts its clock to show f. */
  frameMid(f: number): number {
    return ((f + 0.5) * this.seq.n) / this.seq.d
  }

  /** Index of the piece that holds finished frame f (-1 for an empty plan). */
  pieceAtFrame(f: number): number {
    const ps = this.pieces
    if (!ps.length) return -1
    let lo = 0
    let hi = ps.length - 1
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1
      if (ps[mid].first <= f) lo = mid
      else hi = mid - 1
    }
    return lo
  }

  pieceAt(t: number): number {
    return this.pieceAtFrame(this.frameAt(t))
  }

  /** The piece to show while playing at time t: the next one already when
   *  its start is `lead` seconds away or less (the cut is made a moment early,
   *  so no frame of the removed part is shown). */
  playingPiece(t: number, lead: number): number {
    const p = this.pieceAt(t)
    if (p >= 0 && p + 1 < this.pieces.length && this.pieces[p + 1].outStart - t <= lead) return p + 1
    return p
  }

  /** The clip frame that finished frame f shows (exact). */
  clipFrameAt(f: number): { piece: TimedPiece; j: number; frame: number } {
    const piece = this.pieces[this.pieceAtFrame(f)]
    const j = f - piece.first
    return { piece, j, frame: clipFrameOf(piece, j, this.seq) }
  }

  /** Seconds of the clip's file to seek to so that finished frame f is on
   *  screen: the middle of the clip frame it shows. */
  seekTarget(f: number, zero: number): number {
    const { piece, frame } = this.clipFrameAt(f)
    return zero + ((frame + 0.5) * piece.clip.n) / piece.clip.d
  }

  /** Where a piece's picture is while it plays at finished time t. */
  playTarget(pieceIndex: number, t: number, zero: number): number {
    const p = this.pieces[pieceIndex]
    return zero + p.srcStart + (t - p.outStart)
  }

  /** Where to park a player that waits to show a piece from its start: a
   *  quarter of a frame into its first frame (that frame, with room to spare). */
  startTarget(pieceIndex: number, zero: number): number {
    const p = this.pieces[pieceIndex]
    return zero + ((p.srcFrame + 0.25) * p.clip.n) / p.clip.d
  }

  /** Where the piece's picture ends in its file (its last frame ends there). */
  endTarget(pieceIndex: number, zero: number): number {
    const p = this.pieces[pieceIndex]
    return zero + p.srcStart + (p.frames * this.seq.n) / this.seq.d
  }
}

/** Clip frame shown by the j-th finished frame of a piece. At the finished
 *  video's rate it is src_frame + j; at another rate it is the frame on screen
 *  a quarter of a clip frame after source second src_frame * clip + j * seq:
 *  src_frame + floor(j * seq / clip + 1/4), in integers. */
export function clipFrameOf(piece: Pick<TimedPiece, 'srcFrame' | 'clip' | 'sameRate'>, j: number, seq: Frac): number {
  if (piece.sameRate) return piece.srcFrame + j
  const c = piece.clip
  // floor((4 j sn cd + sd cn) / (4 sd cn)), in BigInt so no size of j can round it
  const num = 4n * BigInt(j) * BigInt(seq.n) * BigInt(c.d) + BigInt(seq.d) * BigInt(c.n)
  const den = 4n * BigInt(seq.d) * BigInt(c.n)
  const q = num / den - (num % den < 0n ? 1n : 0n)
  return piece.srcFrame + Number(q)
}

/** Time written for an editor: m:ss.t (h:mm:ss.t past an hour). */
export function fmtTime(s: number, digits = 1): string {
  if (!Number.isFinite(s)) return '–'
  const neg = s < 0
  const scale = 10 ** digits
  let v = Math.round(Math.abs(s) * scale) / scale
  const h = Math.floor(v / 3600)
  v -= h * 3600
  const m = Math.floor(v / 60)
  const sec = v - m * 60
  const ss = sec.toFixed(digits).padStart(digits ? digits + 3 : 2, '0')
  const body = h ? `${h}:${String(m).padStart(2, '0')}:${ss}` : `${m}:${ss}`
  return neg ? `-${body}` : body
}

/** A short length: "320 ms" under a second, else "1.25 s". */
export function fmtSeconds(s: number): string {
  if (Math.abs(s) < 1) return `${Math.round(s * 1000)} ms`
  return `${s.toFixed(2)} s`
}
