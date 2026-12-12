import { describe, expect, it } from 'vitest'
import { cutFilterLeft, forgetPlaces, leaveCutFilter, leavePlayhead, leaveSelection, playheadLeft, selectionLeft } from '../place'

describe('where a video was left', () => {
  it('keeps the playhead of each video; its start is nowhere to come back to', () => {
    expect(playheadLeft('r1')).toBe(0)
    leavePlayhead('r1', 12.5)
    leavePlayhead('r2', 3)
    expect(playheadLeft('r1')).toBe(12.5)
    expect(playheadLeft('r2')).toBe(3)
    leavePlayhead('r1', 0)
    expect(playheadLeft('r1')).toBe(0)
    leavePlayhead('r2', Number.NaN)
    expect(playheadLeft('r2')).toBe(0)
  })

  it('keeps what was selected on each screen of each video', () => {
    expect(selectionLeft('review', 'r1')).toBeNull()
    leaveSelection('review', 'r1', 'cut-7')
    leaveSelection('shorts', 'r1', 'short-2')
    leaveSelection('review', 'r2', 'cut-1')
    expect(selectionLeft('review', 'r1')).toBe('cut-7')
    expect(selectionLeft('shorts', 'r1')).toBe('short-2')
    expect(selectionLeft('review', 'r2')).toBe('cut-1')
    leaveSelection('review', 'r1', null) // let go of
    expect(selectionLeft('review', 'r1')).toBeNull()
    expect(selectionLeft('shorts', 'r1')).toBe('short-2')
  })

  it('keeps which cuts the list of each video showed', () => {
    expect(cutFilterLeft('r1')).toBe('all')
    leaveCutFilter('r1', 'check')
    expect(cutFilterLeft('r1')).toBe('check')
    expect(cutFilterLeft('r2')).toBe('all')
    leaveCutFilter('r1', 'all')
    expect(cutFilterLeft('r1')).toBe('all')
  })

  it('forgets all of it', () => {
    leavePlayhead('r1', 9)
    leaveSelection('shorts', 'r1', 's')
    leaveCutFilter('r1', 'check')
    forgetPlaces()
    expect(playheadLeft('r1')).toBe(0)
    expect(selectionLeft('shorts', 'r1')).toBeNull()
    expect(cutFilterLeft('r1')).toBe('all')
  })
})
