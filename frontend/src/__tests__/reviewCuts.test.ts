import { describe, expect, it } from 'vitest'
import type { PlanSeam } from '../review/planApi'
import {
  cutWords,
  firstWords,
  flagTexts,
  lastWords,
  nearestCut,
  needsCheck,
  pauseLimitText,
  stepCut,
  steppedPause,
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
    expect(flagTexts(['pause_limited'])).toEqual(['Pause cannot be as asked'])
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

describe('a pause a frame at a time', () => {
  const NONE = { pause: null, left_frames: 0, right_frames: 0, breaths: null }
  const f30 = 1001 / 30000

  it('asks one frame more or less than the pause the cut has', () => {
    const s = seam('x', 1, { pause: 0.32 })
    expect(steppedPause(s, NONE, f30, 1)).toBe(0.353)
    expect(steppedPause(s, NONE, f30, -1)).toBe(0.287)
    expect(steppedPause(s, NONE, 0.04, 1)).toBe(0.36)
    // never below no pause, never above what the server takes
    expect(steppedPause(seam('x', 1, { pause: 0.01 }), NONE, 0.04, -1)).toBe(0)
    expect(steppedPause(seam('x', 1, { pause: 4.99 }), NONE, 0.04, 1)).toBe(5)
  })

  it('counts from what the cut has, not from what was asked, and keeps moved ends on top', () => {
    // asked 0.5 s, but the cut has 0.44 s (it cannot get longer): a frame less is 0.44 s less a frame
    const asked = { pause: 0.5, left_frames: 0, right_frames: 0, breaths: null }
    const limited = seam('x', 1, { pause: 0.44, adjust: asked })
    expect(steppedPause(limited, asked, 0.04, -1)).toBe(0.4)
    expect(steppedPause(limited, asked, 0.04, 1)).toBe(0.48)
    // the end moved 2 frames later on top of the pause: those 2 frames stay, the pause moves a frame
    const moved = { pause: 0.3, left_frames: 2, right_frames: -1, breaths: null }
    const s = seam('x', 1, { pause: 0.42, adjust: moved })
    expect(steppedPause(s, moved, 0.04, 1)).toBe(0.34)
    expect(steppedPause(s, moved, 0.04, -1)).toBe(0.26)
  })

  it('adds up quick presses while the plan is on its way', () => {
    const s = seam('x', 1, { pause: 0.32 })
    const pending = { pause: 0.36, left_frames: 0, right_frames: 0, breaths: null }
    expect(steppedPause(s, pending, 0.04, 1)).toBe(0.4)
  })

  it('says which way the pause is held and what is in the way', () => {
    expect(pauseLimitText({ way: 'longer', pause: 0.44, asked: 0.52, why: { left: 'breath', right: 'all' } })).toBe(
      'No more quiet next to these words: the pause cannot get longer. In the way: before the cut, a breath that is ' +
        'left out; after it, the other words (all the quiet between is kept).',
    )
    expect(pauseLimitText({ way: 'shorter', pause: 0.08, asked: 0.04, why: { left: 'words', right: 'kept' } })).toBe(
      'The cut is already at the words: the pause cannot get shorter. In the way: before the cut, the words ' +
        'themselves; after it, a breath kept next to the words.',
    )
    expect(pauseLimitText({ way: 'longer', pause: 0.2, asked: 0.3, why: { left: 'tight', right: 'manual' } })).toBe(
      'The pause cannot get longer here. In the way: before the cut, speech (the cut is inside it); after it, a cut ' +
        'placed by hand in the editor.',
    )
    expect(pauseLimitText({ way: 'shorter', pause: 0.2, asked: 0.1, why: {} })).toBe('The pause cannot get shorter here.')
  })
})
