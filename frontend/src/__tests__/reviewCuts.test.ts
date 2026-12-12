import { describe, expect, it } from 'vitest'
import type { PlanSeam } from '../review/planApi'
import {
  cutWords,
  firstWords,
  flagTexts,
  lastWords,
  nearestCut,
  needsCheck,
  stepCut,
  toCheckCount,
  visibleCuts,
} from '../review/cuts'
import { loadChecked, saveChecked, toggled } from '../review/checked'

function seam(key: string, at: number, extra: Partial<PlanSeam> = {}): PlanSeam {
  return {
    index: 0,
    key,
    kind: 'pause',
    left_piece: 0,
    left_clip: 'a',
    right_clip: 'a',
    at,
    cut_at: at,
    pause: 0.3,
    target_pause: 0.3,
    xfade: 0.02,
    removed_s: 0.5,
    score: 1,
    review: false,
    flags: [],
    left_text: null,
    right_text: null,
    removed_text: null,
    adjust: null,
    ...extra,
  }
}

const seams = [
  seam('a', 1),
  seam('b', 5, { review: true }),
  seam('c', 9),
  seam('d', 14, { review: true }),
  seam('e', 20, { review: true }),
]

describe('the cut list', () => {
  it('keeps playing order, sorting when the order is off', () => {
    expect(visibleCuts(seams, 'all', new Set()).map((s) => s.key)).toEqual(['a', 'b', 'c', 'd', 'e'])
    const shuffled = [seams[3], seams[0], seams[4], seams[1], seams[2]]
    expect(visibleCuts(shuffled, 'all', new Set()).map((s) => s.key)).toEqual(['a', 'b', 'c', 'd', 'e'])
  })

  it('shows only the cuts still to check, and counts them', () => {
    const checked = new Set(['d'])
    expect(visibleCuts(seams, 'check', checked).map((s) => s.key)).toEqual(['b', 'e'])
    expect(toCheckCount(seams, new Set())).toBe(3)
    expect(toCheckCount(seams, checked)).toBe(2)
    expect(needsCheck(seams[0], new Set())).toBe(false)
    expect(needsCheck(seams[1], new Set(['b']))).toBe(false)
  })

  it('finds the cut at the playhead', () => {
    expect(nearestCut([], 3)).toBe(-1)
    expect(nearestCut(seams, 0)).toBe(0)
    expect(nearestCut(seams, 2.9)).toBe(0)
    expect(nearestCut(seams, 3.1)).toBe(1)
    expect(nearestCut(seams, 100)).toBe(4)
  })

  it('steps to the next and previous cut, from the selected one or from the playhead', () => {
    expect(stepCut(seams, 1, 0, 1)).toBe(2)
    expect(stepCut(seams, 1, 0, -1)).toBe(0)
    expect(stepCut(seams, 0, 0, -1)).toBe(-1)
    expect(stepCut(seams, 4, 0, 1)).toBe(-1)
    // nothing selected: from the time (a cut right at the playhead is the current one, not the next)
    expect(stepCut(seams, null, 5, 1)).toBe(2)
    expect(stepCut(seams, null, 5.2, -1)).toBe(1)
    expect(stepCut(seams, null, 0, 1)).toBe(0)
  })

  it('steps to the next cut to check, skipping the checked ones', () => {
    const checked = new Set(['d'])
    const wanted = (s: PlanSeam) => needsCheck(s, checked)
    expect(stepCut(seams, 1, 0, 1, wanted)).toBe(4)
    expect(stepCut(seams, 4, 0, -1, wanted)).toBe(1)
    expect(stepCut(seams, null, 0, 1, wanted)).toBe(1)
    expect(stepCut(seams, 1, 0, -1, wanted)).toBe(-1)
  })

  it('says the flags in plain words', () => {
    expect(flagTexts(['tight', 'mid_speech', 'adjusted', 'level_jump', 'some_new_flag'])).toEqual([
      'Cut inside a word or phrase',
      'Voice gets louder or softer here',
      'some new flag',
    ])
    expect(flagTexts(['room_tone', 'no_room_tone', 'breath_close'])).toEqual([
      'Breath replaced by the room’s own quiet',
      'No quiet stretch nearby to cover the breath',
      'Cut right at the word to leave out a breath',
    ])
  })

  it('shows the words next to the cut', () => {
    const s = seam('x', 1, { left_text: ' one two  three four ', right_text: 'five six seven', removed_text: ' uh ' })
    expect(cutWords(s)).toEqual({ before: 'one two three four', removed: 'uh', after: 'five six seven' })
    expect(cutWords(s, 2)).toEqual({ before: '…three four', removed: 'uh', after: 'five six…' })
    expect(lastWords('', 3)).toBe('')
    expect(firstWords('a b', 3)).toBe('a b')
  })
})

describe('checked cuts', () => {
  it('are remembered per reel', () => {
    localStorage.clear()
    expect(loadChecked('r1').size).toBe(0)
    const s = toggled(new Set(), 'a')
    expect([...s]).toEqual(['a'])
    saveChecked('r1', toggled(s, 'b'))
    expect([...loadChecked('r1')].sort()).toEqual(['a', 'b'])
    expect(loadChecked('r2').size).toBe(0)
    saveChecked('r1', toggled(toggled(s, 'a', false), 'a', false))
    expect(localStorage.getItem('kitcut.checkedCuts.r1')).toBeNull()
    localStorage.setItem('kitcut.checkedCuts.r3', 'not json')
    expect(loadChecked('r3').size).toBe(0)
  })
})
