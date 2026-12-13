import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { JobEvent } from '../api'
import { followJob, POLL_MS } from '../shorts/jobFollow'
import type { RenderDetail, RenderEvent, ShortsPayload } from '../shorts/shortsApi'
import { DELETE_UNDO_MS, useShortsData } from '../shorts/useShortsData'
import { useShortsJobs } from '../shorts/useShortsJobs'
import { fileOf, json, payload, settle, short, stubFetch } from './shortsFixtures'

// the job sockets, driven by the tests
const sockets = vi.hoisted(() => new Map<string, { onEvent: (e: unknown) => void; onClose?: () => void }>())
vi.mock('../api', async (importOriginal) => {
  const orig = await importOriginal<typeof import('../api')>()
  return {
    ...orig,
    watchJob: vi.fn((id: string, onEvent: (e: unknown) => void, onClose?: () => void) => {
      sockets.set(id, { onEvent, onClose })
      return () => sockets.delete(id)
    }),
  }
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
  sockets.clear()
})

function job(id: string, state: JobEvent['state'], extra: Partial<JobEvent> = {}): JobEvent {
  return { id, kind: 'short_render', state, progress: state === 'done' ? 1 : 0.5, message: state, error: null, ...extra }
}

describe('changes to the shorts', () => {
  it('sends one change at a time, the latest of those that waited, and shows them at once', async () => {
    let server = payload([short('a', 250, 750), short('b', 1000, 1500)])
    const answers: ((r: Response) => void)[] = []
    const calls = stubFetch((url, init) => {
      if (init?.method === 'PUT') return new Promise<Response>((resolve) => answers.push(resolve))
      if (url.endsWith('/shorts')) return json(server)
    })
    const { result } = renderHook(() => useShortsData('r1'))
    await waitFor(() => expect(result.current.status).toBe('ready'))
    act(() => result.current.change('a', { title: 'First' }))
    act(() => result.current.change('a', { crop_x: 0.2 }))
    act(() => result.current.change('a', { title: 'Third' }))
    // shown as asked straight away
    const a = () => result.current.shorts.find((s) => s.id === 'a')!
    expect(a().title).toBe('Third')
    expect(a().crop_x).toBe(0.2)
    expect(result.current.busy).toBe(true)
    const puts = () => calls.filter((c) => c.method === 'PUT')
    expect(puts().map((c) => c.body)).toEqual([{ title: 'First' }])
    server = payload([short('a', 250, 750, { title: 'First', edited: true }), short('b', 1000, 1500)])
    await act(async () => answers[0](json({ ...server, short: server.shorts[0] })))
    await waitFor(() => expect(puts()).toHaveLength(2))
    // what waited goes as one request: every field, the latest value of each
    expect(puts()[1].body).toEqual({ crop_x: 0.2, title: 'Third' })
    expect(puts()[1].url).toBe('/api/reels/r1/shorts/a')
    server = payload([short('a', 250, 750, { title: 'Third', crop_x: 0.2, edited: true }), short('b', 1000, 1500)])
    await act(async () => answers[1](json({ ...server, short: server.shorts[0] })))
    await waitFor(() => expect(result.current.busy).toBe(false))
    expect(a().title).toBe('Third')
    expect(a().edited).toBe(true) // the server's short now
  })

  it('shows a new start at once in frames and length, and the server’s answer after', async () => {
    let answer: ((r: Response) => void) | null = null
    const server = payload([short('a', 250, 750)])
    stubFetch((url, init) => {
      if (init?.method === 'PUT') return new Promise<Response>((resolve) => (answer = resolve))
      if (url.endsWith('/shorts')) return json(server)
    })
    const { result } = renderHook(() => useShortsData('r1'))
    await waitFor(() => expect(result.current.status).toBe('ready'))
    act(() => result.current.change('a', { start: 249 / 25 }))
    const a = result.current.shorts[0]
    expect(a.frames).toEqual([249, 750])
    expect(a.out_start).toBeCloseTo(9.96, 9)
    expect(a.duration).toBeCloseTo(20.04, 9)
    const after = payload([short('a', 249, 750, { edited: true })])
    await act(async () => answer!(json({ ...after, short: after.shorts[0] })))
    await waitFor(() => expect(result.current.busy).toBe(false))
    expect(result.current.shorts[0].frames).toEqual([249, 750])
  })

  it('says a refused change in the server’s words and shows the short as the server has it', async () => {
    const server = payload([short('a', 250, 750)])
    const calls = stubFetch((url, init) => {
      if (init?.method === 'PUT') return json({ detail: 'the end of a short must come after its start' }, 400)
      if (url.endsWith('/shorts')) return json(server)
    })
    const { result } = renderHook(() => useShortsData('r1'))
    await waitFor(() => expect(result.current.status).toBe('ready'))
    act(() => result.current.change('a', { end: 5 }))
    expect(result.current.shorts[0].frames).toEqual([250, 125])
    await waitFor(() => expect(result.current.busy).toBe(false))
    expect(result.current.error).toEqual({ text: 'the end of a short must come after its start', about: 'a' })
    expect(result.current.shorts[0].frames).toEqual([250, 750])
    // and the list is read again, so what is shown is what the server has
    await waitFor(() => expect(calls.filter((c) => c.method === 'GET').length).toBeGreaterThanOrEqual(2))
  })

  it('says a refused setting in the server’s words, next to the settings', async () => {
    const server = payload([])
    stubFetch((url, init) => {
      if (url.endsWith('/settings') && init?.method === 'PUT') return json({ detail: 'min_s must be between 3 and 120' }, 400)
      if (url.endsWith('/shorts')) return json(server)
    })
    const { result } = renderHook(() => useShortsData('r1'))
    await waitFor(() => expect(result.current.status).toBe('ready'))
    act(() => result.current.changeSettings({ min_s: 200 }))
    expect(result.current.settings?.min_s).toBe(200)
    await waitFor(() => expect(result.current.error?.about).toBe('settings'))
    expect(result.current.error?.text).toBe('min_s must be between 3 and 120')
    expect(result.current.settings?.min_s).toBe(15)
  })

  it('deletes a short only after a few seconds, so it can be brought back', async () => {
    let server = payload([short('a', 250, 750), short('b', 1000, 1500)])
    const calls = stubFetch((url, init) => {
      if (init?.method === 'DELETE') {
        server = payload([short('b', 1000, 1500)])
        return json(server)
      }
      if (url.endsWith('/shorts')) return json(server)
    })
    const { result } = renderHook(() => useShortsData('r1'))
    await waitFor(() => expect(result.current.status).toBe('ready'))
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    act(() => result.current.remove('a'))
    expect(result.current.shorts.map((s) => s.id)).toEqual(['b'])
    expect(result.current.undoable).toEqual([{ id: 'a', title: 'Short a' }])
    let back = false
    act(() => {
      back = result.current.undoRemove('a')
    })
    expect(back).toBe(true)
    expect(result.current.shorts.map((s) => s.id)).toEqual(['a', 'b'])
    act(() => vi.advanceTimersByTime(DELETE_UNDO_MS + 100))
    expect(calls.some((c) => c.method === 'DELETE')).toBe(false)

    act(() => result.current.remove('a'))
    act(() => vi.advanceTimersByTime(DELETE_UNDO_MS - 100))
    expect(calls.some((c) => c.method === 'DELETE')).toBe(false)
    act(() => vi.advanceTimersByTime(200))
    await act(async () => settle())
    vi.useRealTimers()
    await waitFor(() => expect(result.current.busy).toBe(false))
    expect(calls.filter((c) => c.method === 'DELETE').map((c) => c.url)).toEqual(['/api/reels/r1/shorts/a'])
    expect(result.current.shorts.map((s) => s.id)).toEqual(['b'])
    expect(result.current.undoable).toEqual([])
    act(() => {
      back = result.current.undoRemove('a')
    })
    expect(back).toBe(false) // gone for good
  })

  it('deletes what was deleted when the screen is left before the time is over', async () => {
    const server = payload([short('a', 250, 750)])
    const calls = stubFetch((url, init) => {
      if (init?.method === 'DELETE') return json(payload([]))
      if (url.endsWith('/shorts')) return json(server)
    })
    const { result, unmount } = renderHook(() => useShortsData('r1'))
    await waitFor(() => expect(result.current.status).toBe('ready'))
    act(() => result.current.remove('a'))
    unmount()
    await waitFor(() => expect(calls.filter((c) => c.method === 'DELETE')).toHaveLength(1))
  })

  it('says why there is nothing to show when the server cannot make shorts of the video', async () => {
    stubFetch(() => json({ detail: 'no clip of this video is processed yet' }, 409))
    const { result } = renderHook(() => useShortsData('r1'))
    await waitFor(() => expect(result.current.status).toBe('unavailable'))
    expect(result.current.problem).toBe('no clip of this video is processed yet')
    expect(result.current.payload).toBeNull()
  })
})

describe('following a job', () => {
  it('follows the socket, and reads the job when the socket closes before it ends', async () => {
    vi.useFakeTimers()
    let onEvent: (e: unknown) => void = () => {}
    let onClose: () => void = () => {}
    const answers: JobEvent[] = [job('j', 'running', { progress: 0.7 }), job('j', 'done')]
    const get = vi.fn(async () => answers.shift()!)
    const events: number[] = []
    const ends: (JobEvent | null)[] = []
    followJob('j', (e) => events.push(e.progress), (e) => ends.push(e), {
      watch: ((_id: string, ev: (e: unknown) => void, cl?: () => void) => {
        onEvent = ev
        onClose = cl!
        return () => {}
      }) as never,
      get,
    })
    onEvent(job('j', 'running', { progress: 0.3 }))
    onClose() // the connection dropped
    expect(get).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(250)
    expect(get).toHaveBeenCalledTimes(1)
    await vi.advanceTimersByTimeAsync(POLL_MS + 10)
    expect(get).toHaveBeenCalledTimes(2)
    expect(events).toEqual([0.3, 0.7, 1])
    expect(ends.map((e) => e?.state)).toEqual(['done'])
    await vi.advanceTimersByTimeAsync(POLL_MS * 5)
    expect(get).toHaveBeenCalledTimes(2) // nothing more once it has ended
  })

  it('ends with nothing when the server does not know the job', () => {
    const ends: (JobEvent | null)[] = []
    let onEvent: (e: unknown) => void = () => {}
    followJob('gone', () => {}, (e) => ends.push(e), {
      watch: ((_id: string, ev: (e: unknown) => void) => {
        onEvent = ev
        return () => {}
      }) as never,
      get: vi.fn(),
    })
    onEvent({ error: 'job not found' })
    expect(ends).toEqual([null])
  })
})

describe('rendering', () => {
  function setup(server: ShortsPayload, opts: { refuse?: string; already?: boolean; hold?: boolean } = {}) {
    let jobs = 0
    const held: (() => void)[] = []
    const calls = stubFetch((url, init) => {
      if (url === '/api/reels/r1/shorts/render' && init?.method === 'POST') {
        if (opts.refuse) return json({ detail: opts.refuse }, 404)
        jobs += 1
        const answer = json(opts.already ? { job_id: 'j9', already_running: true } : { job_id: `j${jobs}` })
        return opts.hold ? new Promise<Response>((resolve) => held.push(() => resolve(answer))) : answer
      }
      if (url.includes('/api/jobs/') && url.endsWith('/cancel')) return json({ ok: true })
    })
    const reload = vi.fn(async () => server)
    const hook = renderHook(() => useShortsJobs('r1', server, reload))
    return { calls, reload, held, ...hook }
  }

  const starts = (calls: { url: string; method: string; body: unknown }[]) =>
    calls.filter((c) => c.method === 'POST' && c.url.endsWith('/shorts/render')).map((c) => c.body)
  const cancels = (calls: { url: string; method: string }[]) =>
    calls.filter((c) => c.method === 'POST' && c.url.endsWith('/cancel')).map((c) => c.url)

  /** An event of a render job that is at short `index` of `ids`. */
  function at(
    id: string,
    state: JobEvent['state'],
    ids: string[],
    index: number,
    extra: Partial<RenderDetail> & { error?: string | null } = {},
  ): RenderEvent {
    const { error = null, ...detail } = extra
    return {
      ...job(id, state, { kind: 'shorts_render', progress: 0.99, message: 'the whole run', error }),
      detail: { ids, index, rendered: ids.slice(0, index), failed: [], progress: 0, message: 'starting', ...detail },
    }
  }

  it('asks the server for one job that renders them all, and shows where that job is', async () => {
    const server = payload([short('a', 0, 500), short('b', 600, 1100, { render: fileOf('b') }), short('c', 1200, 1700)])
    const { calls, result, reload } = setup(server)
    act(() => result.current.renderShorts(['a', 'c'], 'draft', true))
    expect(result.current.run).toMatchObject({ running: true, all: true, ids: ['a', 'c'], index: 0 })
    await waitFor(() => expect(sockets.has('j1')).toBe(true))
    expect(starts(calls)).toEqual([{ ids: ['a', 'c'], quality: 'draft' }])
    // the progress and the message shown are those of the short being rendered, not of the whole run
    act(() => sockets.get('j1')!.onEvent(at('j1', 'running', ['a', 'c'], 0, { progress: 0.4, message: 'rendering' })))
    expect(result.current.run?.live).toMatchObject({ id: 'j1', progress: 0.4, message: 'rendering' })
    expect(reload).not.toHaveBeenCalled()
    // a short is done: the list is read again (its file is in it) while the next one renders
    act(() => sockets.get('j1')!.onEvent(at('j1', 'running', ['a', 'c'], 1)))
    expect(result.current.run).toMatchObject({ running: true, index: 1, rendered: ['a'] })
    expect(reload).toHaveBeenCalledTimes(1)
    // one that failed does not stop the run: the job ends as done and says which and why
    const failed = [{ id: 'c', title: 'Short c', error: 'ffmpeg failed: no space left on device' }]
    act(() => sockets.get('j1')!.onEvent(at('j1', 'done', ['a', 'c'], 2, { rendered: ['a'], failed })))
    await waitFor(() => expect(result.current.run?.running).toBe(false))
    expect(result.current.run).toMatchObject({ rendered: ['a'], failed, stopped: false, live: null })
    expect(reload).toHaveBeenCalledTimes(2) // (once more, at the end)
    expect(starts(calls)).toHaveLength(1)
  })

  it('shows the shorts in the order the server renders them, without the ones it leaves out', async () => {
    const server = payload([short('a', 0, 500), short('b', 600, 1100), short('c', 1200, 1700)])
    const { result } = setup(server)
    act(() => result.current.renderShorts(['c', 'b', 'a'], 'high', true))
    await waitFor(() => expect(sockets.has('j1')).toBe(true))
    act(() => sockets.get('j1')!.onEvent(at('j1', 'running', ['a', 'c'], 0)))
    expect(result.current.run).toMatchObject({ ids: ['a', 'c'], index: 0 })
  })

  it('says why nothing was started: with the short it was asked for, or with "Render all"', async () => {
    const server = payload([short('a', 0, 500), short('b', 600, 1100)])
    const { result } = setup(server, { refuse: 'short a not found' })
    act(() => result.current.renderShorts(['a'], 'high'))
    await waitFor(() => expect(result.current.run?.running).toBe(false))
    expect(result.current.run).toMatchObject({
      ids: [],
      all: false,
      failed: [{ id: 'a', title: 'Short a', error: 'short a not found' }],
    })
    act(() => result.current.renderShorts(['a', 'b'], 'high', true))
    await waitFor(() => expect(result.current.run?.running).toBe(false))
    expect(result.current.run).toMatchObject({ ids: [], all: true, failed: [], note: 'Short a not found' })
    expect(sockets.size).toBe(0)
  })

  it('stops: the job is cancelled, and the shorts it had rendered stay rendered', async () => {
    const server = payload([short('a', 0, 500), short('b', 600, 1100)])
    const { calls, result } = setup(server)
    act(() => result.current.renderShorts(['a', 'b'], 'good', true))
    await waitFor(() => expect(sockets.has('j1')).toBe(true))
    act(() => sockets.get('j1')!.onEvent(at('j1', 'running', ['a', 'b'], 1)))
    await act(async () => result.current.stopRendering())
    expect(cancels(calls)).toEqual(['/api/jobs/j1/cancel'])
    expect(result.current.run?.stopping).toBe(true)
    await act(async () => result.current.stopRendering()) // (asked once)
    expect(cancels(calls)).toHaveLength(1)
    act(() => sockets.get('j1')!.onEvent(at('j1', 'error', ['a', 'b'], 1, { error: 'the render was stopped' })))
    await waitFor(() => expect(result.current.run?.running).toBe(false))
    expect(result.current.run).toMatchObject({ stopped: true, stopping: false, rendered: ['a'], failed: [] }) // stopping is not a failure
  })

  it('stops a run that was asked to stop before it had started, as soon as it has', async () => {
    const server = payload([short('a', 0, 500), short('b', 600, 1100)])
    const { calls, result, held } = setup(server, { hold: true })
    act(() => result.current.renderShorts(['a', 'b'], 'good', true))
    await waitFor(() => expect(held).toHaveLength(1))
    await act(async () => result.current.stopRendering())
    expect(cancels(calls)).toEqual([]) // no job to cancel yet
    await act(async () => held[0]())
    await waitFor(() => expect(cancels(calls)).toEqual(['/api/jobs/j1/cancel']))
    expect(sockets.has('j1')).toBe(true)
    expect(result.current.run).toMatchObject({ running: true, stopping: true })
  })

  it('counts the short a broken job was on as failed, with the job’s reason', async () => {
    const server = payload([short('a', 0, 500), short('b', 600, 1100), short('c', 1200, 1700)])
    const { result } = setup(server)
    act(() => result.current.renderShorts(['a', 'b', 'c'], 'high', true))
    await waitFor(() => expect(sockets.has('j1')).toBe(true))
    act(() => sockets.get('j1')!.onEvent(at('j1', 'error', ['a', 'b', 'c'], 1, { error: 'the disk is gone' })))
    await waitFor(() => expect(result.current.run?.running).toBe(false))
    expect(result.current.run).toMatchObject({
      stopped: false,
      rendered: ['a'],
      failed: [{ id: 'b', title: 'Short b', error: 'the disk is gone' }],
    })
  })

  it('shows a run that was stopped somewhere else as stopped, not as a failure', async () => {
    const server = payload([short('a', 0, 500), short('b', 600, 1100)])
    const { result, reload } = setup(server)
    act(() => result.current.renderShorts(['a', 'b'], 'high', true))
    await waitFor(() => expect(sockets.has('j1')).toBe(true))
    // (another tab pressed Stop: the list read at the end says the job was asked to stop)
    const last = at('j1', 'error', ['a', 'b'], 1, { error: 'the render was stopped' })
    reload.mockResolvedValue({ ...server, render_job: { ...last, result: null, cancelled: true } })
    act(() => sockets.get('j1')!.onEvent(last))
    await waitFor(() => expect(result.current.run?.running).toBe(false))
    expect(result.current.run).toMatchObject({ stopped: true, rendered: ['a'], failed: [] })
  })

  it('shows a run that was under way when the screen was opened, with the short it is on', async () => {
    const under = { ...at('j9', 'running', ['a', 'b'], 1, { progress: 0.2, message: 'encoding' }), result: null, cancelled: false }
    const server = payload([short('a', 0, 500, { render: fileOf('a') }), short('b', 600, 1100)], { render_job: under })
    const { calls, result, reload } = setup(server)
    await waitFor(() => expect(sockets.has('j9')).toBe(true))
    expect(result.current.run).toMatchObject({ running: true, all: true, ids: ['a', 'b'], index: 1, rendered: ['a'] })
    expect(result.current.run?.live).toMatchObject({ id: 'j9', progress: 0.2, message: 'encoding' })
    expect(starts(calls)).toEqual([]) // nothing is started: it is only followed
    act(() => sockets.get('j9')!.onEvent(at('j9', 'done', ['a', 'b'], 2)))
    await waitFor(() => expect(result.current.run?.running).toBe(false))
    expect(result.current.run).toMatchObject({ rendered: ['a', 'b'], failed: [], stopped: false })
    expect(reload).toHaveBeenCalled()
  })

  it('shows the render of one short found under way with that short, and one that does not say what it renders with "Render all"', async () => {
    const one = { ...at('j9', 'running', ['b'], 0), result: null, cancelled: false }
    const first = setup(payload([short('a', 0, 500), short('b', 600, 1100)], { render_job: one }))
    await waitFor(() => expect(sockets.has('j9')).toBe(true))
    expect(first.result.current.run).toMatchObject({ running: true, all: false, ids: ['b'], index: 0 })
    first.unmount()
    sockets.clear()
    const silent = { ...job('j8', 'running', { progress: 0.2 }), result: null, cancelled: false }
    const second = setup(payload([short('a', 0, 500)], { render_job: silent }))
    await waitFor(() => expect(sockets.has('j8')).toBe(true))
    expect(second.result.current.run).toMatchObject({ running: true, all: true, ids: [] })
    expect(second.result.current.run?.live?.progress).toBe(0.2)
    act(() => sockets.get('j8')!.onEvent(job('j8', 'done')))
    await waitFor(() => expect(second.result.current.run?.running).toBe(false))
    expect(second.reload).toHaveBeenCalled()
  })

  it('shows the render that was already running instead, when another one is asked for', async () => {
    const server = payload([short('a', 0, 500), short('b', 600, 1100), short('c', 1200, 1700)])
    const { result } = setup(server, { already: true })
    act(() => result.current.renderShorts(['a'], 'high'))
    await waitFor(() => expect(sockets.has('j9')).toBe(true))
    expect(result.current.run).toMatchObject({ running: true, all: true, ids: [] })
    expect(result.current.run?.note).toMatch(/already running/)
    act(() => sockets.get('j9')!.onEvent(at('j9', 'running', ['b', 'c'], 0, { progress: 0.5, message: 'rendering' })))
    expect(result.current.run).toMatchObject({ ids: ['b', 'c'], index: 0, all: true })
  })
})

describe('finding the moments', () => {
  it('says at once what the server says when Claude cannot be used, and reads the result when the job ends', async () => {
    const warning = 'Proposing shorts needs Claude, which cannot be used: Claude Code is not signed in.'
    stubFetch((url, init) => {
      if (url.endsWith('/propose') && init?.method === 'POST') return json({ job_id: 'p1', warning })
    })
    const server = payload([])
    const reload = vi.fn(async () => server)
    const { result } = renderHook(() => useShortsJobs('r1', server, reload))
    await act(async () => result.current.startProposing())
    expect(result.current.propose.note).toBe(warning)
    expect(result.current.proposeRunning).toBe(true)
    await waitFor(() => expect(sockets.has('p1')).toBe(true))
    act(() => sockets.get('p1')!.onEvent({ ...job('p1', 'done'), kind: 'shorts_propose' }))
    await waitFor(() => expect(result.current.proposeRunning).toBe(false))
    expect(reload).toHaveBeenCalled()
  })

  it('says why it could not be started', async () => {
    stubFetch(() => json({ detail: 'reel not found' }, 404))
    const reload = vi.fn(async () => null)
    const { result } = renderHook(() => useShortsJobs('r1', payload([]), reload))
    await act(async () => result.current.startProposing())
    expect(result.current.propose.error).toBe('reel not found')
    expect(result.current.proposeRunning).toBe(false)
  })
})
