/** Shorts as the server sends them, for the Shorts screen's tests. */
import { vi } from 'vitest'
import type { ClipSummary } from '../api'
import type { Plan } from '../review/planApi'
import type { ShortRender, ShortRow, ShortsPayload } from '../shorts/shortsApi'

export const FPS = 25

export function fileOf(id: string, extra: Partial<ShortRender> = {}): ShortRender {
  return {
    short_id: id, number: 1, title: 'T', hook: 'H', folder: '/exports/Video/shorts', video: `/exports/Video/shorts/01 ${id}.mp4`,
    file_name: `01 ${id}.mp4`, out_start: 0, out_end: 20, duration: 20, frames: 500, width: 1080, height: 1920, fps: 25,
    size_bytes: 3_500_000, quality: 'high', crop_x: 0.5, subtitles: 'tr', cues: 4, overlays: 0, left_out: [], warnings: [],
    clipped: 0, rendered_at: 0, exists: true, up_to_date: true, ...extra,
  }
}

/** A short over finished frames f0 .. f1-1 (25 fps). */
export function short(id: string, f0: number, f1: number, extra: Partial<ShortRow> = {}): ShortRow {
  return {
    id, number: 1, title: `Short ${id}`, hook: `Hook ${id}`, why: `Why ${id}`, score: 0.8, origin: 'claude', edited: false,
    start: { clip_id: 'c1', t: f0 / FPS }, end: { clip_id: 'c1', t: f1 / FPS }, crop_x: 0.5, subtitles: true, language: 'tr',
    language_auto: true, created_at: 0, updated_at: 0, hidden: null, start_moved: false, end_moved: false, frames: [f0, f1],
    out_start: f0 / FPS, out_end: f1 / FPS, duration: (f1 - f0) / FPS, text: `Words of ${id}`, render: null, ...extra,
  }
}

export function payload(shorts: ShortRow[], extra: Partial<ShortsPayload> = {}): ShortsPayload {
  let n = 0
  return {
    reel_id: 'r1', settings: { min_s: 15, max_s: 60, count: null }, count: { auto: 3, effective: 3 }, duration: 300,
    frame: [1, FPS], tag: 't1', spoken: 'tr',
    shorts: shorts.map((s) => (s.hidden ? { ...s, number: null } : { ...s, number: ++n })),
    hidden: shorts.filter((s) => s.hidden).length, proposal: null, folder: '/exports/Video/shorts', propose_job: null,
    render_job: null, llm: { enabled: true, available: true, message: null }, ...extra,
  }
}

export function plan(tag = 't1', duration = 300): Plan {
  return {
    tag,
    frame: [1, FPS],
    duration,
    settings: { feel: 'balanced', breaths: 'remove' },
    pieces: duration > 0
      ? [{ index: 0, clip_id: 'c1', out_start: 0, out_end: duration, src_start: 0, src_end: duration, frames: duration * FPS, src_frame: 0 }]
      : [],
    seams: [],
    clips: [{ id: 'c1', name: 'A001.mov', out_start: 0, out_end: duration, pieces: 1, frame: [1, FPS], source_missing: false, picture: null }],
    overlays: [],
    skipped: [],
    stats: { input_s: duration, output_s: duration, removed_s: 0, cuts: 0, to_review: 0, kinds: {}, flags: {}, adjusted: 0, unused_adjust: [] },
    sound: { url: `/api/reels/r1/plan/audio?v=${tag}&q=full`, quality: 'full', sample_rate: 48000 },
  } as Plan
}

export function clip(extra: Partial<ClipSummary> = {}): ClipSummary {
  return {
    id: 'c1', name: 'A001.mov', duration: 300, width: 1920, height: 1080, fps: 25, status: 'ready' as ClipSummary['status'],
    language: 'tr', transcribed: true, proxy_ready: true, ...extra,
  }
}

export function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

export type Call = { url: string; method: string; body: unknown }
type Route = (url: string, init: RequestInit | undefined, calls: Call[]) => Response | Promise<Response> | undefined

/** fetch answered by the routes, in order; every call is recorded. */
export function stubFetch(...routes: Route[]): Call[] {
  const calls: Call[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      calls.push({ url, method: init?.method ?? 'GET', body: init?.body ? JSON.parse(String(init.body)) : undefined })
      for (const r of routes) {
        const res = await r(url, init, calls)
        if (res) return res
      }
      return json({ detail: `no route for ${url}` }, 404)
    }),
  )
  return calls
}

/** Lets the promises that are ready settle (fetch answers, then what follows them). */
export async function settle(times = 6): Promise<void> {
  for (let i = 0; i < times; i++) await Promise.resolve()
}
