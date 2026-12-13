import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, renderHook, waitFor } from '@testing-library/react'
import { useReviewData } from '../review/useReviewData'
import type { Plan, PlanSeam } from '../review/planApi'

function seam(key: string, pause: number, adjust: PlanSeam['adjust'] = null): PlanSeam {
  return {
    index: 0, key, kind: 'pause', left_piece: 0, left_clip: 'a', right_clip: 'a', at: 2, cut_at: 2, pause,
    target_pause: 0.3, xfade: 0.02, removed_s: 0.4, score: 0.5, review: true, flags: [], left_text: 'x',
    right_text: 'y', removed_text: null, adjust,
  }
}

function plan(tag: string, pause: number, adjust: PlanSeam['adjust'] = null): Plan {
  return {
    tag,
    frame: [1, 30],
    duration: 4,
    settings: { feel: 'balanced', breaths: 'remove' },
    pieces: [
      { index: 0, clip_id: 'a', out_start: 0, out_end: 2, src_start: 0, src_end: 2, frames: 60, src_frame: 0 },
      { index: 1, clip_id: 'a', out_start: 2, out_end: 4, src_start: 3, src_end: 5, frames: 60, src_frame: 90 },
    ],
    seams: [seam('s1', pause, adjust)],
    clips: [{ id: 'a', name: 'A', out_start: 0, out_end: 4, pieces: 2, frame: [1, 30], source_missing: false, picture: null }],
    overlays: [],
    skipped: [],
    stats: { input_s: 5, output_s: 4, removed_s: 1, cuts: 1, to_review: 1, kinds: {}, flags: {}, adjusted: 0, unused_adjust: [] },
    sound: { url: `/api/reels/r1/plan/audio?v=${tag}&q=full`, quality: 'full', sample_rate: 48000 },
  }
}

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

afterEach(() => vi.unstubAllGlobals())

describe('changes to the plan', () => {
  it('sends fast changes one at a time, only the latest of those that waited, and shows them at once', async () => {
    const puts: unknown[] = []
    let answer: ((r: Response) => void) | null = null
    let server = plan('t0', 0.3)
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => {
        if (init?.method === 'PUT') {
          const body = JSON.parse(String(init.body))
          puts.push(body)
          return new Promise<Response>((resolve) => {
            answer = (r) => resolve(r)
          }).then((r) => r)
        }
        if (url.endsWith('/plan')) return json(server)
        if (url.endsWith('/plan/overlays')) return json({ tag: server.tag, overlays: [] })
        return json({ detail: 'no' }, 404)
      }),
    )
    const { result } = renderHook(() => useReviewData('r1'))
    await waitFor(() => expect(result.current.status).toBe('ready'))
    act(() => result.current.changeSeam('s1', { pause: 0.32 }))
    act(() => result.current.changeSeam('s1', { pause: 0.34 }))
    act(() => result.current.changeSeam('s1', { pause: 0.36 }))
    // shown as asked straight away
    expect(result.current.seamAdjust('s1').pause).toBe(0.36)
    expect(result.current.busy).toBe(true)
    expect(puts).toEqual([{ key: 's1', pause: 0.32, left_frames: 0, right_frames: 0, breaths: null }])
    server = plan('t1', 0.32, { pause: 0.32, left_frames: 0, right_frames: 0, breaths: null })
    await act(async () => answer!(json(server)))
    await waitFor(() => expect(puts.length).toBe(2))
    expect(puts[1]).toEqual({ key: 's1', pause: 0.36, left_frames: 0, right_frames: 0, breaths: null })
    server = plan('t2', 0.36, { pause: 0.36, left_frames: 0, right_frames: 0, breaths: null })
    await act(async () => answer!(json(server)))
    await waitFor(() => expect(result.current.busy).toBe(false))
    expect(result.current.plan?.tag).toBe('t2')
    expect(result.current.arrival?.replayKey).toBe('s1') // the cut is heard again with the new sound
    expect(result.current.seamAdjust('s1').pause).toBe(0.36)
    // undo goes back one step (to what it was before the last change)
    act(() => result.current.undo())
    await waitFor(() => expect(puts.length).toBe(3))
    expect(puts[2]).toEqual({ key: 's1', pause: 0.34, left_frames: 0, right_frames: 0, breaths: null })
    server = plan('t3', 0.34, { pause: 0.34, left_frames: 0, right_frames: 0, breaths: null })
    await act(async () => answer!(json(server)))
    await waitFor(() => expect(result.current.plan?.tag).toBe('t3'))
  })

  it('says why a change was refused and shows the cut as the server has it', async () => {
    const server = plan('t0', 0.3)
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => {
        if (init?.method === 'PUT') return json({ detail: 'the pause must be a number of seconds' }, 400)
        if (url.endsWith('/plan')) return json(server)
        return json({ tag: server.tag, overlays: [] })
      }),
    )
    const { result } = renderHook(() => useReviewData('r1'))
    await waitFor(() => expect(result.current.status).toBe('ready'))
    act(() => result.current.changeSeam('s1', { pause: 0.5 }))
    await waitFor(() => expect(result.current.error).toBe('the pause must be a number of seconds'))
    await waitFor(() => expect(result.current.busy).toBe(false))
    expect(result.current.seamAdjust('s1').pause).toBeNull()
  })

  it('says when there is nothing to review yet', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => json({ detail: 'the edit changed while it was read; try again' }, 409)),
    )
    const { result } = renderHook(() => useReviewData('r1'))
    await waitFor(() => expect(result.current.status).toBe('unavailable'))
    expect(result.current.problem).toBe('the edit changed while it was read; try again')
  })
})
