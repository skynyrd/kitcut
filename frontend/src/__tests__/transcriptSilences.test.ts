import { describe, expect, it } from 'vitest'
import { silenceRows } from '../components/transcriptSilences'

const seg = (start: number, end: number, words: [number, number][]) => ({
  start,
  end,
  words: words.map(([s, e]) => ({ start: s, end: e })),
})

describe('silenceRows', () => {
  it('emits head, between, and tail silences from word boundaries', () => {
    const clip = {
      id: 'c',
      duration: 12,
      segments: [seg(1, 3, [[1, 1.4], [1.5, 3]]), seg(5, 7, [[5, 7]])],
      kept: [[0, 12]] as [number, number][],
    }
    const rows = silenceRows(clip)
    expect(rows.map((r) => r.position)).toEqual(['head', 'between', 'tail'])
    // head 0→1, between 3→5, tail 7→12
    expect(rows[0]).toMatchObject({ start: 0, end: 1, cut: false })
    expect(rows[1]).toMatchObject({ start: 3, end: 5 })
    expect(rows[2]).toMatchObject({ start: 7, end: 12 })
  })

  it('uses WORD ends, not padded segment .end (the skipped-silence fix)', () => {
    // segment .end overshoots to 4.5 but the last word ends at 3.0 → real 3.0→5.0 gap
    const clip = {
      id: 'c',
      duration: 8,
      segments: [seg(1, 4.5, [[1, 3]]), seg(5, 6, [[5, 6]])],
      kept: [[0, 8]] as [number, number][],
    }
    const between = silenceRows(clip).find((r) => r.position === 'between')!
    expect(between.start).toBeCloseTo(3.0)
    expect(between.end).toBeCloseTo(5.0)
  })

  it('marks a silence cut when it is mostly trimmed from kept', () => {
    const clip = {
      id: 'c',
      duration: 8,
      segments: [seg(1, 2, [[1, 2]]), seg(5, 6, [[5, 6]])],
      // the 2→5 gap is removed from kept → cut
      kept: [[0, 2], [5, 8]] as [number, number][],
    }
    const between = silenceRows(clip).find((r) => r.position === 'between')!
    expect(between).toMatchObject({ start: 2, end: 5, cut: true })
  })

  it('drops micro-gaps below the threshold', () => {
    const clip = {
      id: 'c',
      duration: 6,
      segments: [seg(1, 2, [[1, 2]]), seg(2.05, 3, [[2.05, 3]])],
      kept: [[0, 6]] as [number, number][],
    }
    expect(silenceRows(clip).some((r) => r.position === 'between')).toBe(false)
  })
})
