import { describe, expect, it } from 'vitest'
import { coverGeometry, cropAfterDrag, cropCentredOn, cropWindow, objectPositionX, overlayInShort } from '../shorts/crop'
import { lanes } from '../shorts/lanes'
import {
  edgeAtPlayhead,
  edgeToHear,
  frameAtTime,
  halfSecondFrames,
  newShortRange,
  nudged,
  rangeOf,
  rangeProblem,
  timeOfFrame,
} from '../shorts/range'
import type { ProposalSummary, ShortRender, ShortRow } from '../shorts/shortsApi'
import {
  fmtBytes,
  fmtLength,
  movedNotes,
  needingRender,
  originText,
  proposalFacts,
  proposalHeadline,
  RENDER_STATE_TEXT,
  renderState,
  scoreText,
} from '../shorts/states'

const PAL = { n: 1, d: 25 }
const NTSC = { n: 1001, d: 30000 }

describe('the part of the picture a short shows (the renderer’s rule)', () => {
  // the numbers the renderer computes for these pictures (video_render._fit, fit "cover", 1080 x 1920)
  it('slides a frame-sized window across a wide picture scaled to the frame’s height', () => {
    const at = (cx: number) => coverGeometry(640, 360, cx)
    expect(at(0)).toEqual({ scaleW: 3414, scaleH: 1920, x: 0, y: 0 })
    expect(at(0.25).x).toBe(584) // 583.5: a half rounds to the even neighbour
    expect(at(0.5).x).toBe(1166)
    expect(at(0.75).x).toBe(1750) // 1750.5
    expect(at(1).x).toBe(2334)
    for (const [w, h] of [
      [1920, 1080],
      [3840, 2160],
      [1280, 720],
    ]) {
      expect(coverGeometry(w, h, 0.3)).toEqual({ scaleW: 3414, scaleH: 1920, x: 700, y: 0 })
    }
    expect(coverGeometry(1440, 1080, 0.3)).toEqual({ scaleW: 2560, scaleH: 1920, x: 444, y: 0 })
    expect(coverGeometry(1440, 1080, 1).x).toBe(1480)
  })

  it('keeps an upright picture of the frame’s size as it is, and clamps the crop', () => {
    expect(coverGeometry(1080, 1920, 0.9)).toEqual({ scaleW: 1080, scaleH: 1920, x: 0, y: 0 })
    expect(coverGeometry(1920, 1080, -2).x).toBe(0)
    expect(coverGeometry(1920, 1080, 7).x).toBe(2334)
    expect(coverGeometry(1920, 1080, Number.NaN).x).toBe(1166) // the middle
  })

  it('says where the window lies on the whole picture and where a covering picture must sit', () => {
    const w = cropWindow(1920, 1080, 0.5)
    expect(w.left).toBeCloseTo(1166 / 3414, 9)
    expect(w.width).toBeCloseTo(1080 / 3414, 9)
    expect(objectPositionX(1920, 1080, 0)).toBe(0)
    expect(objectPositionX(1920, 1080, 1)).toBe(100)
    expect(objectPositionX(1920, 1080, 0.5)).toBeCloseTo((1166 / 2334) * 100, 9)
    expect(objectPositionX(1080, 1920, 0.2)).toBe(50) // nothing to slide
  })

  it('moves the picture with the pointer when dragged, and centres the window where clicked', () => {
    // a stage 360 px wide: the picture can slide (3414 - 1080) / 1080 * 360 = 778 px
    expect(cropAfterDrag(0.5, -77.8, 360, 1920, 1080)).toBe(0.6) // dragged left: more of the right
    expect(cropAfterDrag(0.5, 77.8, 360, 1920, 1080)).toBe(0.4)
    expect(cropAfterDrag(0.1, 500, 360, 1920, 1080)).toBe(0)
    expect(cropAfterDrag(0.3, 50, 360, 1080, 1920)).toBe(0.3) // nothing to slide
    expect(cropCentredOn(0.5, 1920, 1080)).toBe(0.5)
    expect(cropCentredOn(0.02, 1920, 1080)).toBe(0)
    expect(cropCentredOn(0.99, 1920, 1080)).toBe(1)
    const w = 1080 / 3414
    expect(cropCentredOn(0.25, 1920, 1080)).toBe(Math.round(((0.25 - w / 2) / (1 - w)) * 1000) / 1000)
  })

  it('places an overlay of the wide picture in the short, and says when the short leaves it out', () => {
    // the renderer: x' = (x * scaled width - crop x) / 1080; left out when its centre is outside
    const mid = overlayInShort({ x: 0.4, y: 0.5, w: 0.1 }, 640, 360, 0.5)
    expect(mid.x).toBeCloseTo((0.4 * 3414 - 1166) / 1080, 9)
    expect(mid.y).toBeCloseTo(0.5, 9)
    expect(mid.w).toBeCloseTo((0.1 * 3414) / 1080, 9)
    expect(mid.inside).toBe(true)
    expect(overlayInShort({ x: 0.4, y: 0.5, w: 0.1 }, 640, 360, 1).inside).toBe(false)
    expect(overlayInShort({ x: 0.9, y: 0.5, w: 0.1 }, 640, 360, 1).inside).toBe(true)
  })
})

describe('start and end, in whole frames', () => {
  it('reads the frame on screen and half a second', () => {
    expect(frameAtTime(1.0, PAL, 100)).toBe(25)
    expect(frameAtTime(0.9999999, PAL, 100)).toBe(25) // a hair before a frame time counts as on it
    expect(frameAtTime(1.039, PAL, 100)).toBe(25)
    expect(frameAtTime(99, PAL, 100)).toBe(99) // the last frame
    expect(frameAtTime(-1, PAL, 100)).toBe(0)
    expect(halfSecondFrames(PAL)).toBe(13) // 12.5 rounds up
    expect(halfSecondFrames(NTSC)).toBe(15)
    expect(halfSecondFrames({ n: 1, d: 60 })).toBe(30)
  })

  it('moves one edge, kept inside the video', () => {
    const r = { f0: 100, f1: 600 }
    expect(nudged(r, 'start', -1, 1000)).toEqual({ f0: 99, f1: 600 })
    expect(nudged(r, 'start', 13, 1000)).toEqual({ f0: 113, f1: 600 })
    expect(nudged(r, 'end', 13, 1000)).toEqual({ f0: 100, f1: 613 })
    expect(nudged({ f0: 5, f1: 600 }, 'start', -13, 1000)).toEqual({ f0: 0, f1: 600 })
    expect(nudged({ f0: 5, f1: 995 }, 'end', 13, 1000)).toEqual({ f0: 5, f1: 1000 })
  })

  it('says what the server would refuse, in its words', () => {
    expect(rangeProblem({ f0: 0, f1: 25 }, 1000, PAL)).toBeNull()
    expect(rangeProblem({ f0: 0, f1: 24 }, 1000, PAL)).toBe('a short must be at least 1 s long')
    expect(rangeProblem({ f0: 50, f1: 50 }, 1000, PAL)).toBe('the end of a short must come after its start')
    expect(rangeProblem({ f0: 0, f1: 4501 }, 10000, PAL)).toBe("a short can be at most 180 s long (Instagram's limit for a reel)")
    expect(rangeProblem({ f0: 0, f1: 4500 }, 10000, PAL)).toBeNull()
    expect(rangeProblem({ f0: 0, f1: 1001 }, 1000, PAL)).toBe('the end lies after the video ends')
    expect(rangeProblem({ f0: -1, f1: 100 }, 1000, PAL)).toBe('the start lies before the video starts')
  })

  it('puts an edge at the playhead: the frame on screen is the first, or the last, shown', () => {
    const r = { f0: 100, f1: 600 }
    expect(edgeAtPlayhead(r, 'start', 10.0, PAL, 1000)).toEqual({ f0: 250, f1: 600 })
    expect(edgeAtPlayhead(r, 'end', 10.0, PAL, 1000)).toEqual({ f0: 100, f1: 251 })
    expect(edgeAtPlayhead(r, 'end', 39.99, PAL, 1000)).toEqual({ f0: 100, f1: 1000 })
  })

  it('makes a new short of 30 s from the playhead, ending with the video at the latest', () => {
    expect(newShortRange(10, PAL, 10000)).toEqual({ f0: 250, f1: 1000 })
    expect(newShortRange(390, PAL, 10000)).toEqual({ f0: 9750, f1: 10000 }) // 10 s left
    expect(newShortRange(399.98, PAL, 10000)).toEqual({ f0: 9250, f1: 10000 }) // too close: the last 30 s
    expect(newShortRange(0, PAL, 500)).toEqual({ f0: 0, f1: 500 }) // a video shorter than 30 s
  })

  it('plays the first or the last two seconds of a changed edge', () => {
    const r = { f0: 250, f1: 1000 }
    expect(edgeToHear(r, 'start', PAL)).toEqual({ from: 10, to: 12 })
    expect(edgeToHear(r, 'end', PAL)).toEqual({ from: 38, to: 40 })
    expect(edgeToHear({ f0: 250, f1: 275 }, 'end', PAL)).toEqual({ from: 10, to: 11 }) // shorter than 2 s
  })

  it('shows what was asked for last, else what the server has', () => {
    expect(rangeOf([250, 1000], undefined, PAL)).toEqual({ f0: 250, f1: 1000 })
    expect(rangeOf([250, 1000], { start: 9.96 }, PAL)).toEqual({ f0: 249, f1: 1000 })
    expect(rangeOf([250, 1000], { end: timeOfFrame(1013, PAL) }, PAL)).toEqual({ f0: 250, f1: 1013 })
    expect(rangeOf(null, undefined, PAL)).toBeNull()
    expect(rangeOf(null, { start: 1, end: 2 }, PAL)).toEqual({ f0: 25, f1: 50 })
    expect(timeOfFrame(1001, NTSC)).toBeCloseTo(1001 * (1001 / 30000), 12)
  })
})

function render(extra: Partial<ShortRender> = {}): ShortRender {
  return {
    short_id: 'a', number: 1, title: 'T', hook: '', folder: '/f', video: '/f/01 T.mp4', file_name: '01 T.mp4',
    out_start: 0, out_end: 20, duration: 20, frames: 500, width: 1080, height: 1920, fps: 25, size_bytes: 3_500_000,
    quality: 'high', crop_x: 0.5, subtitles: 'tr', cues: 4, overlays: 0, left_out: [], warnings: [], clipped: 0,
    rendered_at: 0, exists: true, up_to_date: true, ...extra,
  }
}

type StateOf = Pick<ShortRow, 'hidden' | 'render'> & { id: string }

describe('the state of a short and its file', () => {
  const shorts: StateOf[] = [
    { id: 'current', hidden: null, render: render() },
    { id: 'stale', hidden: null, render: render({ up_to_date: false }) },
    { id: 'none', hidden: null, render: null },
    { id: 'missing', hidden: null, render: render({ exists: false, up_to_date: false }) },
    { id: 'hidden', hidden: 'its start was cut', render: render({ up_to_date: false }) },
  ]

  it('says whether the file is up to date, from an earlier edit, gone or not made', () => {
    expect(shorts.map((s) => renderState(s))).toEqual(['current', 'stale', 'none', 'missing', 'hidden'])
    expect(RENDER_STATE_TEXT.stale).toBe('Made from an earlier edit')
    expect(RENDER_STATE_TEXT.current).toBe('Rendered, up to date')
    expect(RENDER_STATE_TEXT.none).toBe('Not rendered yet')
  })

  it('renders, with "Render all", the shown shorts without an up-to-date file, in playing order', () => {
    expect(needingRender(shorts).map((s) => s.id)).toEqual(['stale', 'none', 'missing'])
    expect(needingRender([shorts[0]])).toEqual([])
  })

  it('says who made it and what the cuts did to its edges', () => {
    expect(originText({ origin: 'manual', edited: false })).toBe('Made by hand')
    expect(originText({ origin: 'claude', edited: false })).toBe('Proposed by Claude')
    expect(originText({ origin: 'claude', edited: true })).toBe('Proposed by Claude, changed by hand')
    expect(movedNotes({ start_moved: false, end_moved: false })).toEqual([])
    expect(movedNotes({ start_moved: true, end_moved: true })).toHaveLength(2)
    expect(movedNotes({ start_moved: true, end_moved: false })[0]).toMatch(/^Its start had to move/)
  })

  it('writes lengths, sizes and scores plainly', () => {
    expect(fmtLength(27.24)).toBe('27.2 s')
    expect(fmtLength(59.94)).toBe('59.9 s')
    expect(fmtLength(59.96)).toBe('1:00.0')
    expect(fmtLength(65.2)).toBe('1:05.2')
    expect(fmtLength(119.97)).toBe('2:00.0')
    expect(fmtLength(null)).toBe('–')
    expect(fmtBytes(512)).toBe('512 B')
    expect(fmtBytes(3_456_789)).toBe('3.5 MB')
    expect(fmtBytes(21_000_000)).toBe('21 MB')
    expect(scoreText(0.8)).toBe('80 %')
    expect(scoreText(null)).toBeNull()
  })

  it('says what the last search for moments did', () => {
    const p: ProposalSummary = {
      at: Date.UTC(2026, 0, 5, 15, 0) / 1000, settings: { min_s: 15, max_s: 60, count: null }, asked: 6, sentences: 300,
      words: 4000, duration: 3000, parts: 1, proposed: 3, replaced: 2, kept: 1, warnings: [], rejected: [],
      llm: { used: true, error: null },
    }
    expect(proposalHeadline(p)).toBe('3 shorts proposed, 1 short made or changed by hand kept, 2 earlier proposals replaced.')
    expect(proposalHeadline({ ...p, proposed: 0 })).toBe('Nothing new was proposed.')
    expect(proposalFacts(p, p.at * 1000)).toMatch(/^Today .+ · asked for 6, 15–60 s long$/)
    expect(proposalFacts(p, p.at * 1000 + 3 * 86400_000)).not.toMatch(/^Today/)
  })
})

describe('lanes for the shorts on the seek bar', () => {
  it('puts overlapping shorts in separate lanes and the rest in the first', () => {
    expect(lanes([[0, 10], [20, 30], [40, 50]], 4)).toEqual([0, 0, 0])
    expect(lanes([[0, 10], [5, 15], [8, 20], [16, 30]], 4)).toEqual([0, 1, 2, 0])
    // more overlaps than lanes: into the one that frees up first
    expect(lanes([[0, 10], [1, 20], [2, 30]], 2)).toEqual([0, 1, 0])
    // in time order, whatever order they are given in
    expect(lanes([[5, 15], [0, 10]], 4)).toEqual([1, 0])
  })
})
