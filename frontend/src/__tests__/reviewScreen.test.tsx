import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { Reel } from '../api'
import { cutFilterLeft, leavePlayhead, leaveSelection, playheadLeft, selectionLeft } from '../place'
import type { Plan, PlanOverlay, PlanSeam } from '../review/planApi'
import { ReviewScreen } from '../review/ReviewScreen'
import { clip, json, plan, stubFetch } from './shortsFixtures'

// not what these tests are about, and they ask the server for things of their own
vi.mock('../components/LibraryPanel', () => ({ LibraryPanel: () => null }))
vi.mock('../review/ExportPanel', () => ({ ExportPanel: () => null }))

function seam(key: string, at: number): PlanSeam {
  return {
    index: 0, key, kind: 'pause', left_piece: 0, left_clip: 'c1', right_clip: 'c1', at, cut_at: at, pause: 0.32,
    target_pause: 0.3, xfade: 0.02, removed_s: 0.5, score: 1, review: false, flags: [], left_text: `before ${key}`,
    right_text: `after ${key}`, removed_text: null, adjust: null,
  }
}

const HIDDEN: PlanOverlay = {
  id: 'o1', asset_id: 'a1', clip_id: 'c1', at: 500, duration: 3, asset_in: null, mode: 'over', x: 0.5, y: 0.5, w: 0.4,
  volume: 1, duck_db: 0, loop: false, resolved: { asset_in: 0, duration: 3 }, out_start: null, out_end: null, moved: false,
  moved_s: 0, hidden: 'its moment is not in the video',
  asset: { name: 'Meme', kind: 'video', duration: 5, width: 640, height: 360, has_audio: true, media_url: '/m', thumb_url: '/t' },
}

const REEL: Reel = { id: 'r1', name: 'Video', clip_ids: ['c1'], default_cut_params: {} as Reel['default_cut_params'], disabled_junctions: [] }
const OTHER: Reel = { ...REEL, id: 'r2', name: 'Another video' }

/** Two videos: r1 with the cuts k1..k3 (at 10, 20 and 30 s), r2 with m1 and m2. */
function serve(overlays: PlanOverlay[] = []) {
  const plans: Record<string, Plan> = {
    r1: { ...plan('t1'), seams: [seam('k1', 10), seam('k2', 20), seam('k3', 30)], overlays },
    r2: { ...plan('t2'), seams: [seam('m1', 4), seam('m2', 8)], sound: { url: '/api/reels/r2/plan/audio?v=t2&q=full', quality: 'full', sample_rate: 48000 } },
  }
  return stubFetch((url) => {
    const m = url.match(/^\/api\/reels\/(r\d)\/plan(\/overlays)?$/)
    if (!m) return undefined
    const p = plans[m[1]]
    return json(m[2] ? { tag: p.tag, overlays: p.overlays } : p)
  })
}

function show(reel = REEL) {
  return <ReviewScreen reel={reel} clips={[clip()]} onInsertAsset={async () => {}} onOpenEditor={() => {}} />
}

/** The row of a cut, once the video it is in is loaded in the player. */
const cutRow = (key: string) => waitFor(() => {
  const row = document.querySelector(`.rv-cut[data-key="${key}"]`)
  if (!row) throw new Error(`cut ${key} is not in the list`)
  if (!document.querySelector('audio')?.getAttribute('src')) throw new Error('the player has no video yet')
  return row
})
const selectedCut = () => document.querySelector('.rv-cut.selected')?.getAttribute('data-key') ?? null
const audio = () => document.querySelector('audio') as HTMLAudioElement
const fixer = () => screen.queryByRole('region', { name: 'Fix this cut' })
const press = (key: string) => fireEvent.keyDown(window, { key })

const play = vi.fn(async () => {})
const realPlay = HTMLMediaElement.prototype.play

beforeEach(() => {
  play.mockClear()
  HTMLMediaElement.prototype.play = play // (jsdom plays nothing)
  localStorage.clear()
})

afterEach(() => {
  HTMLMediaElement.prototype.play = realPlay
  vi.unstubAllGlobals()
})

describe('letting go with Esc', () => {
  it('closes the overlay that is selected first, then lets go of the cut', async () => {
    serve([HIDDEN])
    render(show())
    fireEvent.click(await cutRow('k2'))
    expect(fixer()).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Select' })) // the overlay that is not shown
    expect(screen.getByRole('region', { name: 'Overlay' })).toBeInTheDocument()

    press('Escape')
    expect(screen.queryByRole('region', { name: 'Overlay' })).not.toBeInTheDocument()
    expect(fixer()).toBeInTheDocument()
    expect(selectedCut()).toBe('k2')

    press('Escape')
    expect(fixer()).not.toBeInTheDocument()
    expect(selectedCut()).toBeNull()
    expect(screen.getByText(/Select a cut in the list/)).toBeInTheDocument()
    expect(selectionLeft('review', 'r1')).toBeNull()

    press('Escape') // nothing left to let go of
    expect(await cutRow('k2')).toBeInTheDocument()
  })

  it('leaves a cut alone while something is being typed', async () => {
    serve()
    render(show())
    fireEvent.click(await cutRow('k1'))
    const field = document.createElement('input')
    document.body.appendChild(field)
    field.focus()
    press('Escape')
    expect(selectedCut()).toBe('k1')
    field.remove()
  })
})

describe('coming back', () => {
  it('shows the cut and the moment the screen was left at, without playing', async () => {
    serve()
    const first = render(show())
    fireEvent.click(await cutRow('k2'))
    expect(play).toHaveBeenCalled() // a selected cut is heard
    audio().currentTime = 21.5 // (played on to here)
    first.unmount()
    expect(playheadLeft('r1')).toBe(21.5)
    expect(selectionLeft('review', 'r1')).toBe('k2')

    play.mockClear()
    render(show())
    await cutRow('k2')
    await waitFor(() => expect(audio().currentTime).toBe(21.5))
    expect(selectedCut()).toBe('k2')
    expect(fixer()).toBeInTheDocument()
    expect(play).not.toHaveBeenCalled()
  })

  it('starts at the moment the video was left at on another screen', async () => {
    serve()
    leavePlayhead('r1', 47.25) // (the Subtitles screen)
    render(show())
    await cutRow('k1')
    await waitFor(() => expect(audio().currentTime).toBe(47.25))
    expect(selectedCut()).toBeNull()
  })

  it('shows another video at its own place, and the first one again where it was', async () => {
    serve()
    leavePlayhead('r2', 5)
    const view = render(show())
    fireEvent.click(await cutRow('k3'))
    audio().currentTime = 31

    view.rerender(show(OTHER))
    await cutRow('m1')
    await waitFor(() => expect(audio().currentTime).toBe(5))
    expect(selectedCut()).toBeNull()
    expect(playheadLeft('r1')).toBe(31)
    fireEvent.click(await cutRow('m2'))
    audio().currentTime = 9

    view.rerender(show())
    await cutRow('k3')
    await waitFor(() => expect(audio().currentTime).toBe(31))
    expect(selectedCut()).toBe('k3')
    expect(playheadLeft('r2')).toBe(9)
    expect(selectionLeft('review', 'r2')).toBe('m2')
  })

  it('shows the cuts the list was showing: all of them, or the ones to check', async () => {
    serve()
    const shown = () => screen.getByRole('group', { name: 'Show' }).querySelector('button.active')?.textContent?.trim()
    const view = render(show())
    await cutRow('k1')
    expect(shown()).toBe('All')
    fireEvent.click(screen.getByRole('button', { name: 'To check' }))
    expect(shown()).toBe('To check')

    view.rerender(show(OTHER)) // another video has its own list
    await cutRow('m1')
    expect(shown()).toBe('All')
    view.unmount()

    render(show())
    await waitFor(() => expect(audio().getAttribute('src')).toBeTruthy())
    expect(shown()).toBe('To check')
    fireEvent.click(screen.getByRole('button', { name: 'All' }))
    await cutRow('k1')
    expect(cutFilterLeft('r1')).toBe('all')
  })

  it('forgets a cut that is no longer in the video', async () => {
    serve()
    leaveSelection('review', 'r1', 'gone')
    render(show())
    await cutRow('k1')
    await waitFor(() => expect(selectionLeft('review', 'r1')).toBeNull())
    expect(selectedCut()).toBeNull()
    expect(fixer()).not.toBeInTheDocument()
  })
})
