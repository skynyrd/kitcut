import { describe, expect, it } from 'vitest'
import type { PlanClip, PlanPiece } from '../review/planApi'
import { clipFrameOf, fmtSeconds, fmtTime, frac, PlanTiming } from '../review/timing'

// a 29.97 video made of: a 29.97 clip, a 25 fps clip, a 30 fps clip (written
// the way the server sends them: not reduced) and the 29.97 clip again
const SEQ: [number, number] = [1001, 30000]
const clips: Pick<PlanClip, 'id' | 'frame'>[] = [
  { id: 'a', frame: [1001, 30000] },
  { id: 'b', frame: [100, 2500] },
  { id: 'c', frame: [100, 3000] },
]

function piece(clip_id: string, frames: number, src_frame: number): PlanPiece {
  // seconds as the server rounds them; the timing must not use them
  return { index: 0, clip_id, frames, src_frame, out_start: 0, out_end: 0, src_start: 0, src_end: 0 }
}

const pieces = [piece('a', 100, 0), piece('b', 731, 40), piece('c', 1203, 17), piece('a', 3, 500)]
const tl = new PlanTiming(SEQ, pieces, clips)

/** k such that clip frame k is on screen a quarter of a frame after source second s (exact, by brute force). */
function onScreen(srcFrame: number, j: number, clip: [number, number]): number {
  // s = srcFrame*clip + j*seq; the frame counts from a quarter frame before its start:
  // the largest k with (k - 1/4) * clip <= s
  const [cn, cd] = clip.map(BigInt)
  const [sn, sd] = SEQ.map(BigInt)
  // compare (k - 1/4) * cn/cd <= srcFrame*cn/cd + j*sn/sd, all times 4*cd*sd
  // start a little below the answer (found from the rounded rates) and count up
  let k = srcFrame + Math.max(0, Math.floor((j * SEQ[0] * clip[1]) / (SEQ[1] * clip[0])) - 2)
  const lhs = (kk: number) => (4n * BigInt(kk) - 1n) * cn * sd
  const rhs = 4n * BigInt(srcFrame) * cn * sd + 4n * BigInt(j) * sn * cd
  while (lhs(k + 1) <= rhs) k++
  return k
}

describe('frame durations', () => {
  it('reduces the fractions the server sends', () => {
    expect(frac([100, 3000])).toEqual({ n: 1, d: 30 })
    expect(frac([100, 2500])).toEqual({ n: 1, d: 25 })
    expect(frac([1001, 30000])).toEqual({ n: 1001, d: 30000 })
    expect(() => frac([0, 30])).toThrow()
    expect(() => frac([1.5, 30])).toThrow()
  })

  it('knows which clips are at the finished rate', () => {
    expect(tl.pieces.map((p) => p.sameRate)).toEqual([true, false, false, true])
    expect(tl.totalFrames).toBe(100 + 731 + 1203 + 3)
    expect(tl.duration).toBeCloseTo((2037 * 1001) / 30000, 12)
  })
})

describe('time to frame to piece (29.97)', () => {
  it('puts every piece at its exact first frame', () => {
    expect(tl.pieces.map((p) => p.first)).toEqual([0, 100, 831, 2034])
    expect(tl.pieces[1].outStart).toBe((100 * 1001) / 30000)
    expect(tl.pieces[2].srcStart).toBe(17 / 30)
  })

  it('finds the frame of a time at its start, middle and just before its end', () => {
    for (let f = 0; f < tl.totalFrames; f++) {
      expect(tl.frameAt(tl.frameStart(f))).toBe(f)
      expect(tl.frameAt(tl.frameMid(f))).toBe(f)
      // a time read back from a media element, rounded a hair early
      expect(tl.frameAt(tl.frameStart(f) - 1e-7)).toBe(f)
      if (f + 1 < tl.totalFrames) expect(tl.frameAt(tl.frameStart(f + 1) - tl.frameS * 0.01)).toBe(f)
    }
    expect(tl.frameAt(-3)).toBe(0)
    expect(tl.frameAt(1e9)).toBe(tl.totalFrames - 1)
  })

  it('finds the piece of every frame', () => {
    expect(tl.pieceAtFrame(0)).toBe(0)
    expect(tl.pieceAtFrame(99)).toBe(0)
    expect(tl.pieceAtFrame(100)).toBe(1)
    expect(tl.pieceAtFrame(830)).toBe(1)
    expect(tl.pieceAtFrame(831)).toBe(2)
    expect(tl.pieceAtFrame(2036)).toBe(3)
    expect(tl.pieceAt(tl.pieces[2].outStart)).toBe(2)
    expect(new PlanTiming(SEQ, [], clips).pieceAtFrame(0)).toBe(-1)
  })
})

describe('the clip frame each finished frame shows', () => {
  it('is src_frame + j for a clip at the finished rate', () => {
    for (let j = 0; j < 100; j++) expect(tl.clipFrameAt(j).frame).toBe(j)
    expect(tl.clipFrameAt(2034).frame).toBe(500)
    expect(tl.clipFrameAt(2036).frame).toBe(502)
  })

  it('is the frame on screen at that moment for a 25 fps clip', () => {
    const p = tl.pieces[1]
    for (let j = 0; j < p.frames; j++) expect(tl.clipFrameAt(p.first + j).frame).toBe(onScreen(40, j, [1, 25]))
    expect(tl.clipFrameAt(p.first).frame).toBe(40) // a piece starts on its own first frame
  })

  it('is the frame on screen at that moment for a 30 fps clip (rates a hair apart)', () => {
    const p = tl.pieces[2]
    for (let j = 0; j < p.frames; j++) expect(tl.clipFrameAt(p.first + j).frame).toBe(onScreen(17, j, [1, 30]))
    // 29.97 against 30: one clip frame is skipped about every 1000 frames
    const last = tl.clipFrameAt(p.first + p.frames - 1).frame
    expect(last - 17).toBe(p.frames - 1 + 1) // 1203 frames of 29.97 cover one more frame of 30
  })

  it('stays exact far into a long clip', () => {
    const big = { srcFrame: 0, clip: { n: 1, d: 25 }, sameRate: false }
    for (const j of [0, 1, 5, 6, 107892, 999999, 4_000_000]) {
      expect(clipFrameOf(big, j, { n: 1001, d: 30000 })).toBe(onScreen(0, j, [1, 25]))
    }
  })
})

describe('where a player seeks', () => {
  it('seeks to the middle of the planned clip frame, for every frame', () => {
    const zero = 0.25 // a picture that starts after its sound
    for (let f = 0; f < tl.totalFrames; f++) {
      const { piece, frame } = tl.clipFrameAt(f)
      const cf = piece.clip.n / piece.clip.d
      const target = tl.seekTarget(f, zero)
      expect(target).toBeCloseTo(zero + (frame + 0.5) * cf, 9)
      // inside that frame, half a frame from either edge
      expect(Math.floor((target - zero) / cf + 1e-9)).toBe(frame)
    }
  })

  it('plays a piece from its first frame and ends where its last frame ends', () => {
    const p = tl.pieces[1]
    expect(tl.playTarget(1, p.outStart, 0)).toBeCloseTo(p.srcStart, 12)
    expect(tl.playTarget(1, p.outStart + 0.5, 2)).toBeCloseTo(2 + p.srcStart + 0.5, 12)
    expect(tl.endTarget(1, 0)).toBeCloseTo(p.srcStart + (p.frames * 1001) / 30000, 12)
    const start = tl.startTarget(1, 0)
    expect(Math.floor(start * 25)).toBe(40) // parked inside its first frame
  })
})

describe('what plays next', () => {
  it('switches to the next piece a moment before its cut', () => {
    const lead = 0.02
    const cut = tl.pieces[1].outStart
    expect(tl.playingPiece(cut - 0.1, lead)).toBe(0)
    expect(tl.playingPiece(cut - 0.021, lead)).toBe(0)
    expect(tl.playingPiece(cut - 0.019, lead)).toBe(1)
    expect(tl.playingPiece(cut, lead)).toBe(1)
    expect(tl.playingPiece(tl.duration, lead)).toBe(3) // the last piece has no next one
  })
})

describe('written times', () => {
  it('writes times and lengths for an editor', () => {
    expect(fmtTime(0)).toBe('0:00.0')
    expect(fmtTime(61.25, 2)).toBe('1:01.25')
    expect(fmtTime(59.96)).toBe('1:00.0')
    expect(fmtTime(3661)).toBe('1:01:01.0')
    expect(fmtTime(NaN)).toBe('–')
    expect(fmtSeconds(0.32)).toBe('320 ms')
    expect(fmtSeconds(1.254)).toBe('1.25 s')
  })
})
