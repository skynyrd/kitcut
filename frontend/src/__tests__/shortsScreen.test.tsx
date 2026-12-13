import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { Reel } from '../api'
import { leaveSelection, selectionLeft } from '../place'
import { ProposePanel } from '../shorts/ProposePanel'
import { RenderAllPanel } from '../shorts/RenderAllPanel'
import { ShortDetails } from '../shorts/ShortEditor'
import { ShortsScreen } from '../shorts/ShortsScreen'
import type { ShortRow, ShortsPayload } from '../shorts/shortsApi'
import type { RenderRun } from '../shorts/useShortsJobs'
import { clip, fileOf, json, payload, plan, short, stubFetch, type Call } from './shortsFixtures'

// The player: the Review player in the app, a stand-in here that keeps a playhead
const fake = vi.hoisted(() => {
  const state = { t: 0, playing: false }
  const player = {
    load: vi.fn((_plan: unknown, opts: { at?: number }) => {
      if (opts?.at != null) state.t = opts.at
    }),
    play: vi.fn(() => {
      state.playing = true
    }),
    pause: vi.fn(() => {
      state.playing = false
    }),
    seek: vi.fn((t: number) => {
      state.t = t
    }),
    stepFrames: vi.fn((n: number) => {
      state.playing = false
      state.t += n / 25
    }),
    audition: vi.fn((from: number) => {
      state.t = from
      state.playing = true
    }),
    time: () => state.t,
    isPlaying: () => state.playing,
    subscribe: () => () => {},
    planTiming: null,
    setPictures: vi.fn(),
    forgetFailures: vi.fn(),
  }
  return { state, player }
})

vi.mock('../shorts/ShortStage', async () => {
  const { useEffect } = await import('react')
  function FakeStage({ onPlayer, cropX }: { onPlayer: (p: unknown) => void; cropX: number }) {
    useEffect(() => {
      onPlayer(fake.player)
      return () => onPlayer(null)
    }, [onPlayer])
    return <div data-testid="short-stage" data-crop={cropX} />
  }
  return { ShortStage: FakeStage }
})
vi.mock('../shorts/WideView', () => ({ WideView: () => null }))

const sockets = vi.hoisted(() => new Map<string, (e: unknown) => void>())
vi.mock('../api', async (importOriginal) => {
  const orig = await importOriginal<typeof import('../api')>()
  return {
    ...orig,
    watchJob: vi.fn((id: string, onEvent: (e: unknown) => void) => {
      sockets.set(id, onEvent)
      return () => sockets.delete(id)
    }),
  }
})

const REEL: Reel = { id: 'r1', name: 'Video', clip_ids: ['c1'], default_cut_params: {} as Reel['default_cut_params'], disabled_junctions: [] }

beforeEach(() => {
  fake.state.t = 0
  fake.state.playing = false
  for (const f of Object.values(fake.player)) if (typeof f === 'function' && 'mockClear' in f) (f as { mockClear: () => void }).mockClear()
  localStorage.clear()
})

afterEach(() => {
  vi.unstubAllGlobals()
  sockets.clear()
})

/** The server: the shorts as `server.p`, changes answered by `onPut` (default: taken as asked). */
function serve(first: ShortsPayload, opts: { onPut?: (id: string, body: Record<string, unknown>) => Response | undefined } = {}) {
  const server = { p: first }
  const calls: Call[] = stubFetch((url, init) => {
    const method = init?.method ?? 'GET'
    const body = init?.body ? JSON.parse(String(init.body)) : {}
    if (url === '/api/reels/r1/plan') return json(plan())
    if (url === '/api/reels/r1/subtitles') return json({ tracks: {} })
    if (url.startsWith('/api/reels/r1/shorts') && method === 'GET') return json(server.p)
    const one = url.match(/^\/api\/reels\/r1\/shorts\/(\w+)$/)
    if (one && method === 'PUT') {
      const refused = opts.onPut?.(one[1], body)
      if (refused) return refused
      const shorts = server.p.shorts.map((s) => {
        if (s.id !== one[1]) return s
        const f0 = body.start != null ? Math.round(Number(body.start) * 25) : s.frames![0]
        const f1 = body.end != null ? Math.round(Number(body.end) * 25) : s.frames![1]
        return { ...short(s.id, f0, f1, { ...s, ...body, frames: [f0, f1], out_start: f0 / 25, out_end: f1 / 25, duration: (f1 - f0) / 25 }) } as ShortRow
      })
      server.p = payload(shorts)
      return json({ ...server.p, short: server.p.shorts.find((s) => s.id === one[1]) })
    }
    if (one && method === 'DELETE') {
      server.p = payload(server.p.shorts.filter((s) => s.id !== one[1]))
      return json(server.p)
    }
    if (url === '/api/reels/r1/shorts' && method === 'POST') {
      const made = short('n', Math.round(Number(body.start) * 25), Math.round(Number(body.end) * 25), {
        origin: 'manual', score: null, why: '', title: 'New one',
      })
      server.p = payload([...server.p.shorts, made].sort((a, b) => a.frames![0] - b.frames![0]))
      return json({ ...server.p, short: server.p.shorts.find((s) => s.id === 'n') })
    }
    if (url === '/api/reels/r1/shorts/render' && method === 'POST') return json({ job_id: 'job-1' })
  })
  return { server, calls }
}

const puts = (calls: Call[]) => calls.filter((c) => c.method === 'PUT').map((c) => [c.url.split('/').pop(), c.body])

async function open(p: ShortsPayload, opts: Parameters<typeof serve>[1] = {}, clips = [clip()]) {
  const s = serve(p, opts)
  const view = render(<ShortsScreen reel={REEL} clips={clips} onOpenReview={() => {}} />)
  return { ...s, view }
}

const twoShorts = () =>
  payload([
    short('a', 250, 750, { title: 'Kral nasıl sürüldü', hook: 'Bir sabah', score: 0.9 }),
    short('b', 1000, 1500, { title: 'Gecenin avcısı', origin: 'manual', score: null, why: '', render: fileOf('b', { up_to_date: false }) }),
  ])

describe('the Shorts screen', () => {
  it('lists the shorts in playing order and plays the selected one up to its end', async () => {
    await open(twoShorts())
    const list = await screen.findByRole('listbox', { name: 'Shorts' })
    const rows = within(list).getAllByRole('option')
    expect(rows.map((r) => r.querySelector('.sh-item-title')?.textContent)).toEqual(['Kral nasıl sürüldü', 'Gecenin avcısı'])
    expect(rows[0]).toHaveTextContent('20.0 s')
    expect(rows[0]).toHaveTextContent('0:10.0–0:30.0')
    expect(rows[0]).toHaveTextContent('Proposed by Claude')
    expect(rows[0]).toHaveTextContent('score 90 %')
    expect(rows[0]).toHaveTextContent('not rendered')
    expect(rows[0]).toHaveTextContent('Bir sabah')
    expect(rows[1]).toHaveTextContent('Made by hand')
    expect(rows[1]).toHaveTextContent('earlier edit')
    await waitFor(() => expect(rows[0]).toHaveAttribute('aria-selected', 'true'))
    // the video opens at the selected short's start
    await waitFor(() => expect(fake.player.load).toHaveBeenCalled())
    expect(fake.player.load.mock.calls[0][1]).toEqual({ at: 10 })
    // space: plays from the playhead up to the short's end
    fireEvent.keyDown(window, { key: ' ' })
    expect(fake.player.play).toHaveBeenLastCalledWith(30)
    fireEvent.keyDown(window, { key: ' ' })
    expect(fake.player.pause).toHaveBeenCalled()
    // the next short: the playhead goes to its start
    fireEvent.keyDown(window, { key: 'ArrowDown' })
    expect(fake.player.seek).toHaveBeenLastCalledWith(40)
    expect(within(list).getAllByRole('option')[1]).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByRole('region', { name: 'The selected short' })).toHaveTextContent('Short 2 of 2')
    // R: from its start, to its end
    fireEvent.keyDown(window, { key: 'r' })
    expect(fake.player.audition).toHaveBeenLastCalledWith(40, 60)
    // space while it plays: pauses; at its end: plays it again from its start
    fireEvent.keyDown(window, { key: ' ' })
    fake.state.t = 60
    fireEvent.keyDown(window, { key: ' ' })
    expect(fake.player.audition).toHaveBeenLastCalledWith(40, 60)
  })

  it('comes back to the short that was selected, at its start', async () => {
    const first = await open(twoShorts())
    const rows = () => within(screen.getByRole('listbox', { name: 'Shorts' })).getAllByRole('option')
    await waitFor(() => expect(fake.player.load).toHaveBeenCalled())
    fireEvent.click(rows()[1])
    expect(rows()[1]).toHaveAttribute('aria-selected', 'true')
    first.view.unmount()
    expect(selectionLeft('shorts', 'r1')).toBe('b')

    fake.player.load.mockClear()
    await open(twoShorts())
    await waitFor(() => expect(fake.player.load).toHaveBeenCalled())
    expect(rows()[1]).toHaveAttribute('aria-selected', 'true')
    expect(rows()[0]).toHaveAttribute('aria-selected', 'false')
    expect(fake.player.load.mock.calls[0][1]).toEqual({ at: 40 })
    expect(screen.getByRole('region', { name: 'The selected short' })).toHaveTextContent('Short 2 of 2')
  })

  it('opens on the first short when the one it was left with is gone', async () => {
    leaveSelection('shorts', 'r1', 'deleted-meanwhile')
    await open(twoShorts())
    const rows = () => within(screen.getByRole('listbox', { name: 'Shorts' })).getAllByRole('option')
    await waitFor(() => expect(rows()[0]).toHaveAttribute('aria-selected', 'true'))
    await waitFor(() => expect(selectionLeft('shorts', 'r1')).toBe('a'))
  })

  it('moves the start a frame earlier, sends it, and plays the first two seconds', async () => {
    const { calls } = await open(twoShorts())
    await waitFor(() => expect(fake.player.load).toHaveBeenCalled())
    const start = screen.getByRole('group', { name: 'Start' })
    fireEvent.click(within(start).getByRole('button', { name: '◀ frame' }))
    expect(screen.getByTestId('start-value')).toHaveTextContent('0:09.96') // at once
    expect(fake.player.audition).toHaveBeenLastCalledWith(9.96, 11.96)
    await waitFor(() => expect(puts(calls)).toEqual([['a', { start: 9.96 }]]))
    await waitFor(() => expect(screen.queryByText('Saving…')).not.toBeInTheDocument())
    expect(screen.getByTestId('start-value')).toHaveTextContent('0:09.96') // as the server has it
    // half a second later: 13 frames at 25 fps
    fireEvent.click(within(start).getByRole('button', { name: '½ s ▶▶' }))
    await waitFor(() => expect(puts(calls)[1]).toEqual(['a', { start: 10.48 }]))
  })

  it('puts the end at the frame on screen with "]" and plays the last two seconds', async () => {
    const { calls } = await open(twoShorts())
    await waitFor(() => expect(fake.player.load).toHaveBeenCalled())
    fake.state.t = 20.0 // frame 500 on screen: the short ends with it
    fireEvent.keyDown(window, { key: ']', code: 'Backslash' })
    expect(fake.player.audition).toHaveBeenLastCalledWith(18.04, 20.04)
    await waitFor(() => expect(puts(calls)).toEqual([['a', { end: 20.04 }]]))
    // "[" (Option+8 on a Turkish keyboard gives "[" with Option held)
    fake.state.t = 12.0
    fireEvent.keyDown(window, { key: '[', altKey: true })
    await waitFor(() => expect(puts(calls)[1]).toEqual(['a', { start: 12 }]))
  })

  it('says a refused change in the server’s words and shows the short as the server has it', async () => {
    await open(twoShorts(), { onPut: () => json({ detail: 'a short must be at least 1 s long' }, 400) })
    await waitFor(() => expect(fake.player.load).toHaveBeenCalled())
    fake.state.t = 10.5
    fireEvent.click(screen.getByRole('button', { name: 'End here ]' }))
    expect(screen.getByTestId('end-value')).toHaveTextContent('0:10.52')
    const details = screen.getByRole('region', { name: 'The selected short' })
    await waitFor(() => expect(within(details).getByRole('alert')).toHaveTextContent('a short must be at least 1 s long'))
    expect(screen.getByTestId('end-value')).toHaveTextContent('0:30.00')
  })

  it('sends the title when the field is left, and not when Escape is pressed', async () => {
    const { calls } = await open(twoShorts())
    const title = await screen.findByRole('textbox', { name: 'Title' })
    act(() => title.focus())
    fireEvent.change(title, { target: { value: 'Yeni başlık' } })
    expect(puts(calls)).toEqual([]) // not while typing
    // keys typed in a field are the field's
    fireEvent.keyDown(title, { key: ' ' })
    expect(fake.player.play).not.toHaveBeenCalled()
    act(() => title.blur())
    await waitFor(() => expect(puts(calls)).toEqual([['a', { title: 'Yeni başlık' }]]))
    const hook = screen.getByRole('textbox', { name: 'Hook line' })
    act(() => hook.focus())
    fireEvent.change(hook, { target: { value: 'not this' } })
    fireEvent.keyDown(hook, { key: 'Escape' })
    expect(hook).toHaveValue('Bir sabah')
    expect(puts(calls)).toHaveLength(1)
  })

  it('makes a 30-second short at the playhead and selects it', async () => {
    const { calls } = await open(twoShorts())
    await waitFor(() => expect(fake.player.load).toHaveBeenCalled())
    fake.state.t = 100.0
    fireEvent.click(screen.getByRole('button', { name: '+ New short at the playhead' }))
    await waitFor(() => expect(calls.some((c) => c.method === 'POST' && c.url === '/api/reels/r1/shorts')).toBe(true))
    expect(calls.find((c) => c.method === 'POST')!.body).toEqual({ start: 100, end: 130 })
    await waitFor(() => expect(screen.getByRole('region', { name: 'The selected short' })).toHaveTextContent('Short 3 of 3'))
    expect(screen.getByRole('textbox', { name: 'Title' })).toHaveValue('New one')
    expect(fake.player.seek).toHaveBeenLastCalledWith(100)
  })

  it('deletes a short with a few seconds to bring it back', async () => {
    const { calls } = await open(twoShorts())
    const remove = await screen.findByRole('button', { name: 'Delete' })
    const list = screen.getByRole('listbox', { name: 'Shorts' })
    fireEvent.click(remove)
    expect(within(list).getAllByRole('option')).toHaveLength(1)
    const undo = screen.getByRole('status')
    expect(undo).toHaveTextContent('Deleted “Kral nasıl sürüldü”.')
    expect(screen.getByRole('region', { name: 'The selected short' })).toHaveTextContent('Short 1 of 1') // the next one
    fireEvent.click(within(undo).getByRole('button', { name: 'Undo' }))
    expect(within(list).getAllByRole('option')).toHaveLength(2)
    expect(within(list).getAllByRole('option')[0]).toHaveAttribute('aria-selected', 'true')
    expect(calls.some((c) => c.method === 'DELETE')).toBe(false)
    // ⌘Z brings it back too
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }))
    fireEvent.keyDown(window, { key: 'z', metaKey: true })
    expect(within(list).getAllByRole('option')).toHaveLength(2)
  })

  it('renders, with "Render all", only the shorts without an up-to-date file', async () => {
    const p = payload([
      short('a', 250, 750, { render: fileOf('a') }),
      short('b', 1000, 1500, { render: fileOf('b', { up_to_date: false }) }),
      short('c', 2000, 2500),
      short('d', 3000, 3500, { hidden: 'its words were cut', frames: null, out_start: null, out_end: null }),
    ])
    const { calls } = await open(p)
    const button = await screen.findByRole('button', { name: 'Render all (2)' })
    const panel = screen.getByRole('region', { name: 'Render' })
    fireEvent.click(within(panel).getByRole('button', { name: 'Draft' }))
    fireEvent.click(button)
    await waitFor(() => expect(sockets.has('job-1')).toBe(true))
    // one job on the server for the whole run: it goes on when the screen is left
    expect(calls.filter((c) => c.method === 'POST').map((c) => [c.url, c.body])).toEqual([
      ['/api/reels/r1/shorts/render', { ids: ['b', 'c'], quality: 'draft' }],
    ])
    const event = (index: number, progress: number, message: string) => ({
      id: 'job-1', kind: 'shorts_render', state: 'running', progress: (index + progress) / 2, message: `${index + 1}/2: ${message}`, error: null,
      detail: { ids: ['b', 'c'], index, rendered: ['b', 'c'].slice(0, index), failed: [], progress, message },
    })
    act(() => sockets.get('job-1')!(event(0, 0.5, 'rendering')))
    expect(panel).toHaveTextContent('1 of 2 “Short b”: rendering')
    expect(within(panel).getByRole('progressbar')).toHaveAttribute('aria-valuenow', '25')
    const list = screen.getByRole('listbox', { name: 'Shorts' })
    const rows = () => within(list).getAllByRole('option')
    expect(rows()[1]).toHaveTextContent(/rendering/i)
    expect(rows()[2]).not.toHaveTextContent(/rendering/i)
    act(() => sockets.get('job-1')!(event(1, 0.2, 'encoding')))
    expect(panel).toHaveTextContent('2 of 2 “Short c”: encoding')
    expect(within(panel).getByRole('progressbar')).toHaveAttribute('aria-valuenow', '60')
    expect(rows()[2]).toHaveTextContent(/rendering/i)
    expect(panel).toHaveTextContent('Not rendered while hidden: “Short d” (its words were cut).')
  })

  it('shows a render run that is under way when the screen is opened: which short, how far, and Stop', async () => {
    const under = {
      id: 'job-7', kind: 'shorts_render', state: 'running' as const, progress: 0.7, message: '2/2 “Short c”: encoding', error: null,
      detail: { ids: ['b', 'c'], index: 1, rendered: ['b'], failed: [], progress: 0.4, message: 'encoding' },
      result: null, cancelled: false,
    }
    const p = payload(
      [short('a', 250, 750, { render: fileOf('a') }), short('b', 1000, 1500, { render: fileOf('b') }), short('c', 2000, 2500)],
      { render_job: under },
    )
    const { calls } = await open(p)
    const panel = await screen.findByRole('region', { name: 'Render' })
    await waitFor(() => expect(sockets.has('job-7')).toBe(true))
    expect(panel).toHaveTextContent('2 of 2 “Short c”: encoding')
    expect(within(panel).getByRole('progressbar')).toHaveAttribute('aria-valuenow', '70')
    expect(within(panel).getByRole('button', { name: 'Rendering…' })).toBeDisabled()
    fireEvent.click(within(panel).getByRole('button', { name: 'Stop' }))
    await waitFor(() => expect(calls.some((c) => c.url === '/api/jobs/job-7/cancel' && c.method === 'POST')).toBe(true))
    expect(calls.some((c) => c.url.endsWith('/shorts/render'))).toBe(false) // followed, not started again
  })

  it('says what to do when there is nothing to make shorts from, or no words yet', async () => {
    serve(payload([]))
    const { unmount } = render(<ShortsScreen reel={REEL} clips={[clip({ transcribed: false })]} onOpenReview={() => {}} />)
    expect(await screen.findByText('No words yet')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Find the best moments' })).not.toBeInTheDocument()
    unmount()
    // processed, but nothing is said in it (a screen recording, b-roll): nothing to wait for
    serve(payload([]))
    const silent = render(<ShortsScreen reel={REEL} clips={[clip({ has_words: false, no_sound: 'no_track' })]} onOpenReview={() => {}} />)
    expect(await screen.findByText('No words in this video')).toBeInTheDocument()
    expect(screen.getByTestId('nothing')).toHaveTextContent('Nothing is said in its clips')
    expect(screen.queryByRole('button', { name: 'Find the best moments' })).not.toBeInTheDocument()
    silent.unmount()
    stubFetch((url) => {
      if (url === '/api/reels/r1/plan') return json(plan('t1', 0))
      if (url === '/api/reels/r1/subtitles') return json({ tracks: {} })
      if (url.startsWith('/api/reels/r1/shorts')) return json(payload([]))
    })
    render(<ShortsScreen reel={REEL} clips={[]} onOpenReview={() => {}} />)
    expect(await screen.findByText('Nothing to make shorts from yet')).toBeInTheDocument()
    expect(screen.getByText('This video has no clips.')).toBeInTheDocument()
  })

  it('offers to find the moments or make one by hand when there are no shorts', async () => {
    await open(payload([], { llm: { enabled: false, available: false, message: 'Claude is turned off for kitcut (KITCUT_LLM=off).' } }))
    expect(await screen.findByTestId('no-shorts')).toHaveTextContent('Press “Find the best moments”')
    expect(screen.getByTestId('no-shorts')).toHaveTextContent('New short at the playhead')
    expect(screen.getByText(/Claude cannot be used: Claude is turned off for kitcut/)).toBeInTheDocument()
  })
})

// ---- the parts -------------------------------------------------------------------------------------

function details(s: ShortRow, more: Partial<Parameters<typeof ShortDetails>[0]> = {}) {
  const props = {
    short: s, total: 3, spoken: 'tr', translations: [], languagesKnown: true, busy: false, error: null,
    rendering: { running: false, live: null, failure: null }, quality: 'high' as const, onQuality: vi.fn(), onChange: vi.fn(),
    onRender: vi.fn(), onStopRender: vi.fn(), onReveal: vi.fn(), onDelete: vi.fn(), onDismissError: vi.fn(), ...more,
  }
  render(<ShortDetails {...props} />)
  return props
}

describe('the selected short', () => {
  it('shows its file: name, length, size, what was left out, and "Render again" when it is from an earlier edit', () => {
    const s = short('a', 250, 750, {
      render: fileOf('a', {
        up_to_date: false, duration: 20, size_bytes: 3_456_789,
        left_out: ['“kare” is not in the short: it lies outside the part of the picture the short shows (move the crop to show it)'],
      }),
    })
    const p = details(s)
    expect(screen.getByText('Made from an earlier edit')).toBeInTheDocument()
    expect(screen.getByText('01 a.mp4')).toBeInTheDocument()
    expect(screen.getByText('20.0 s · 3.5 MB')).toBeInTheDocument()
    expect(screen.getByText(/“kare” is not in the short/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Show in Finder' }))
    expect(p.onReveal).toHaveBeenCalledWith('/exports/Video/shorts/01 a.mp4')
    fireEvent.click(screen.getByRole('button', { name: 'Render again' }))
    expect(p.onRender).toHaveBeenCalled()
  })

  it('copies the title and the hook for the post', async () => {
    const writeText = vi.fn(async () => {})
    vi.stubGlobal('navigator', { ...navigator, clipboard: { writeText } })
    details(short('a', 250, 750, { title: 'Başlık', hook: 'Kanca' }))
    fireEvent.click(screen.getByRole('button', { name: 'Copy title' }))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Copied' })).toBeInTheDocument())
    expect(writeText).toHaveBeenCalledWith('Başlık')
    fireEvent.click(screen.getByRole('button', { name: 'Copy hook' }))
    await waitFor(() => expect(writeText).toHaveBeenLastCalledWith('Kanca'))
  })

  it('offers the spoken language and the translations that are built', () => {
    const p = details(short('a', 250, 750), { translations: [{ lang: 'en', name: 'English' }] })
    const select = screen.getByRole('combobox', { name: 'Subtitle language' })
    expect(within(select).getAllByRole('option').map((o) => o.textContent)).toEqual(['Turkish (spoken)', 'English'])
    fireEvent.change(select, { target: { value: 'en' } })
    expect(p.onChange).toHaveBeenCalledWith({ language: 'en' })
    fireEvent.click(screen.getByRole('checkbox', { name: 'Subtitles' }))
    expect(p.onChange).toHaveBeenCalledWith({ subtitles: false })
  })

  it('says why a short is hidden and what the cuts did to its edges', () => {
    details(short('a', 250, 750, { hidden: 'all of it was cut', number: null, start_moved: true }))
    expect(screen.getByText('Hidden short')).toBeInTheDocument()
    expect(screen.getByText('Hidden: all of it was cut. It comes back when the edit is changed back.')).toBeInTheDocument()
    expect(screen.getByText(/^Its start had to move/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Render' })).toBeDisabled()
  })
})

describe('finding the best moments', () => {
  const base = {
    settings: { min_s: 15, max_s: 60, count: null },
    autoCount: 4,
    llm: { enabled: true, available: true, message: null },
    propose: { live: null, note: null, error: null, starting: false, stopping: false },
    running: false,
    lastJob: null,
    summary: null,
    settingsError: null,
  }
  const handlers = () => ({ onStart: vi.fn(), onStop: vi.fn(), onSettings: vi.fn(), onCheckClaude: vi.fn(), onDismissError: vi.fn() })

  it('sends a setting when the field is left, and the automatic count as null', () => {
    const h = handlers()
    render(<ProposePanel {...base} {...h} />)
    const shortest = screen.getByRole('spinbutton', { name: 'Shortest (seconds)' })
    fireEvent.focus(shortest)
    fireEvent.change(shortest, { target: { value: '20' } })
    fireEvent.blur(shortest)
    expect(h.onSettings).toHaveBeenCalledWith({ min_s: 20 })
    const count = screen.getByRole('combobox', { name: 'How many' })
    expect(count).toHaveDisplayValue('Automatic (4)')
    fireEvent.change(count, { target: { value: '8' } })
    expect(h.onSettings).toHaveBeenLastCalledWith({ count: 8 })
  })

  it('says a refused setting and why Claude cannot be used, in the server’s words', () => {
    const h = handlers()
    render(
      <ProposePanel
        {...base}
        {...h}
        settingsError="max_s must be at least 5 s more than min_s"
        llm={{ enabled: true, available: false, message: 'Claude Code is not signed in.' }}
      />,
    )
    expect(screen.getByRole('alert')).toHaveTextContent('max_s must be at least 5 s more than min_s')
    expect(screen.getByText(/Claude cannot be used: Claude Code is not signed in\./)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Check again' }))
    expect(h.onCheckClaude).toHaveBeenCalled()
  })

  it('shows the progress with Stop, and then what was proposed, kept, replaced and left out', () => {
    const h = handlers()
    const live = { id: 'p1', kind: 'shorts_propose', state: 'running' as const, progress: 0.4, message: 'asking Claude', error: null }
    const { rerender } = render(<ProposePanel {...base} {...h} running propose={{ ...base.propose, live }} />)
    expect(screen.getByRole('button', { name: 'Finding the best moments…' })).toBeDisabled()
    expect(screen.getByText('asking Claude')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }))
    expect(h.onStop).toHaveBeenCalled()
    const summary = {
      at: Date.now() / 1000, settings: base.settings, asked: 4, sentences: 300, words: 4000, duration: 3000, parts: 1,
      proposed: 3, replaced: 2, kept: 1, warnings: ["1 of Claude's moments were left out: “Uzun” is longer than 60 s"],
      rejected: ['“Uzun” is longer than 60 s'], llm: { used: true, error: null },
    }
    rerender(<ProposePanel {...base} {...h} summary={summary} />)
    const box = screen.getByTestId('proposal-summary')
    expect(box).toHaveTextContent('3 shorts proposed, 1 short made or changed by hand kept, 2 earlier proposals replaced.')
    expect(box).toHaveTextContent("1 of Claude's moments were left out")
    expect(within(box).getByText('Left out (1)')).toBeInTheDocument()
  })

  it('says when a run was stopped', () => {
    const job = { id: 'p1', kind: 'shorts_propose', state: 'error' as const, progress: 0.2, message: '', error: 'stopped', result: null, cancelled: true }
    render(<ProposePanel {...base} {...handlers()} lastJob={job} />)
    expect(screen.getByText('Stopped: nothing was changed.')).toBeInTheDocument()
  })
})

describe('rendering them all', () => {
  const shorts = [short('a', 0, 500), short('b', 600, 1100), short('c', 1200, 1700)]
  const props = (run: RenderRun | null) => ({
    shorts, needing: shorts, run, quality: 'high' as const, folder: '/exports/Video/shorts', onQuality: vi.fn(),
    onRenderAll: vi.fn(), onStop: vi.fn(), onClear: vi.fn(), onSelect: vi.fn(),
  })
  const run = (extra: Partial<RenderRun>): RenderRun => ({
    ids: ['a', 'b', 'c'], index: 0, live: null, rendered: [], failed: [], running: true, stopping: false, stopped: false,
    note: null, all: true, ...extra,
  })

  it('shows which short is being rendered with the server’s message', () => {
    const live = { id: 'j2', kind: 'short_render', state: 'running' as const, progress: 0.5, message: 'encoding', error: null }
    render(<RenderAllPanel {...props(run({ index: 1, live }))} />)
    expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '50') // (1 + 0.5) / 3
    expect(screen.getByText('2 of 3 “Short b”: encoding')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Rendering…' })).toBeDisabled()
  })

  it('says what the run did, with the failures in the server’s words', () => {
    const p = props(run({ running: false, index: 3, rendered: ['a', 'c'], failed: [{ id: 'b', title: 'Short b', error: 'ffmpeg failed' }] }))
    render(<RenderAllPanel {...p} />)
    expect(screen.getByTestId('render-run')).toHaveTextContent('Done. 2 shorts rendered, 1 failed.')
    fireEvent.click(screen.getByRole('button', { name: '“Short b”' }))
    expect(p.onSelect).toHaveBeenCalledWith('b')
    expect(screen.getByText(/ffmpeg failed/)).toBeInTheDocument()
  })

  it('leaves a single short’s render to that short', () => {
    const live = { id: 'j1', kind: 'short_render', state: 'running' as const, progress: 0.5, message: 'encoding', error: null }
    render(<RenderAllPanel {...props(run({ ids: ['a'], live, all: false }))} />)
    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument()
  })
})
