import { describe, expect, it } from 'vitest'
import {
  clipAtTime,
  findCutAt,
  junctionTimes,
  nearestJunction,
  pageToSrc,
  srcToPage,
} from '../components/timelineGeometry'

describe('trim-window mapping (srcToPage / pageToSrc)', () => {
  it('is the identity for untrimmed clips', () => {
    const clip = { offset: 10, src_in: 0 }
    expect(srcToPage(clip, 3)).toBe(13)
    expect(pageToSrc(clip, 13)).toBe(3)
  })

  it('anchors the window start at the clip offset', () => {
    const clip = { offset: 10, src_in: 5 } // window [5, …] draws at x=10
    expect(srcToPage(clip, 5)).toBe(10)
    expect(srcToPage(clip, 8)).toBe(13)
    expect(pageToSrc(clip, 10)).toBe(5)
    expect(pageToSrc(clip, 13)).toBe(8)
  })

  it('round-trips', () => {
    const clip = { offset: 42.5, src_in: 7.25 }
    expect(pageToSrc(clip, srcToPage(clip, 11.1))).toBeCloseTo(11.1)
  })

  it('treats a missing src_in as 0', () => {
    expect(srcToPage({ offset: 4 }, 2)).toBe(6)
    expect(pageToSrc({ offset: 4 }, 6)).toBe(2)
  })
})

describe('junctions (asset-drop targets)', () => {
  const clips = [
    { offset: 0, duration: 10 },
    { offset: 10, duration: 5 },
    { offset: 15, duration: 5 },
  ]

  it('junctionTimes covers every boundary incl. the reel end', () => {
    expect(junctionTimes(clips)).toEqual([0, 10, 15, 20])
    expect(junctionTimes([])).toEqual([])
  })

  it('nearestJunction returns the insert index of the closest boundary', () => {
    expect(nearestJunction(clips, 0.4)).toBe(0) // near the head → insert before clip 0
    expect(nearestJunction(clips, 9)).toBe(1) // mid-reel boundary
    expect(nearestJunction(clips, 12.4)).toBe(1)
    expect(nearestJunction(clips, 13)).toBe(2)
    expect(nearestJunction(clips, 19)).toBe(3) // tail → append
  })
})

describe('clipAtTime', () => {
  const clips = [
    { id: 'a', offset: 0, duration: 10 },
    { id: 'b', offset: 10, duration: 5 },
    { id: 'c', offset: 15, duration: 5 },
  ]

  it('returns the clip whose span contains t', () => {
    expect(clipAtTime(clips, 3)?.id).toBe('a')
    expect(clipAtTime(clips, 12)?.id).toBe('b')
    expect(clipAtTime(clips, 19.9)?.id).toBe('c')
  })

  it('boundaries belong to the right (later) clip', () => {
    expect(clipAtTime(clips, 10)?.id).toBe('b')
    expect(clipAtTime(clips, 15)?.id).toBe('c')
  })

  it('past the end falls back to the last clip that started', () => {
    expect(clipAtTime(clips, 100)?.id).toBe('c')
  })

  it('before the first clip is null', () => {
    expect(clipAtTime(clips, -1)).toBeNull()
  })
})

describe('findCutAt', () => {
  const cuts = [
    { start: 1, end: 3 },
    { start: 5, end: 9 },
  ]
  const tol = 0.25

  it('hits a cut body as a move target', () => {
    expect(findCutAt(cuts, 2, tol)).toEqual({ index: 0, side: 'body' })
    expect(findCutAt(cuts, 7, tol)).toEqual({ index: 1, side: 'body' })
  })

  it('hits an edge within tol as a resize target', () => {
    expect(findCutAt(cuts, 1.1, tol)).toEqual({ index: 0, side: 'start' })
    expect(findCutAt(cuts, 9.05, tol)).toEqual({ index: 1, side: 'end' })
  })

  it('prefers the nearer edge when both are close (tiny cut)', () => {
    const tiny = [{ start: 4, end: 4.1 }]
    expect(findCutAt(tiny, 4.02, 0.3).side).toBe('start')
    expect(findCutAt(tiny, 4.08, 0.3).side).toBe('end')
  })

  it('returns null when nothing is within tol', () => {
    expect(findCutAt(cuts, 4, tol)).toBeNull()
    expect(findCutAt(cuts, 12, tol)).toBeNull()
  })

  it('minWidth pads a tiny cut so its body stays clickable', () => {
    const tiny = [{ start: 5, end: 5.01 }]
    // without padding, a click 0.1s away misses entirely
    expect(findCutAt(tiny, 5.1, 0.02)).toBeNull()
    // with a 0.4s min body, the same click lands on the body
    expect(findCutAt(tiny, 5.1, 0.02, 0.4)).toEqual({ index: 0, side: 'body' })
  })
})
