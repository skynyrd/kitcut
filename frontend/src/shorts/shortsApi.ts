/** The shorts of a reel: vertical clips of its best moments (backend:
 *  shorts.py, shorts_api.py). Every change answers with the whole list as
 *  the server has it then. */
import type { JobEvent } from '../api'
import { ApiError, type FrameDuration } from '../review/planApi'

/** A moment of a source clip (source seconds): a short is attached to the
 *  footage, so it stays on the same words when the cuts change. */
export interface Moment {
  clip_id: string
  t: number
}

export type Quality = 'draft' | 'good' | 'high'

/** What a render of a short made (stored with the short). */
export interface ShortRender {
  short_id: string
  number: number
  title: string
  hook: string
  folder: string
  video: string // the file's path
  file_name: string
  out_start: number
  out_end: number
  duration: number
  frames: number
  width: number
  height: number
  fps: number
  size_bytes: number
  quality: Quality
  crop_x: number
  subtitles: string | null // the subtitle language, null: none
  cues: number
  overlays: number
  left_out: string[] // what is not in it, in the server's words
  warnings: { code: string; message: string }[]
  clipped: number
  rendered_at: number
  /** the file is still where it was written */
  exists: boolean
  /** it shows the short as it is now (same edit, crop, subtitles, title) */
  up_to_date: boolean
}

export interface ShortRow {
  id: string
  number: number | null // in playing order among the shown ones; null: hidden
  title: string
  hook: string
  why: string
  score: number | null // Claude's, 0..1 (null: made by hand)
  origin: 'claude' | 'manual'
  edited: boolean // changed by hand since it was proposed
  start: Moment
  end: Moment
  crop_x: number // 0: the left edge of the wide picture .. 1: the right edge
  subtitles: boolean
  language: string // the subtitle language (the spoken one when language_auto)
  language_auto: boolean
  created_at: number
  updated_at: number
  hidden: string | null // why it cannot be shown on the current edit
  start_moved: boolean // its start was cut: it starts at the next kept moment
  end_moved: boolean
  frames: [number, number] | null // finished frames f0 .. f1-1
  out_start: number | null // finished-video seconds
  out_end: number | null
  duration: number | null
  text: string // the words spoken in it
  render: ShortRender | null
}

export interface ShortsSettings {
  min_s: number
  max_s: number
  count: number | null // null: automatic
}

export interface ProposalSummary {
  at: number
  settings: ShortsSettings
  asked: number
  sentences: number
  words: number
  duration: number
  parts: number
  proposed: number
  replaced: number
  kept: number
  warnings: string[]
  rejected: string[]
  llm: { used: boolean; error: string | null }
}

/** Where a render job is: sent with each of its events and kept with the job. */
export interface RenderDetail {
  ids: string[] // the shorts of the run, in the order they are rendered
  index: number // the one being rendered (their number once all are done)
  rendered: string[] // the ones whose file is made
  failed: { id: string; title: string; error: string }[]
  progress: number // of the short being rendered, 0..1
  message: string
}

/** An event of a render job (a job that renders without saying where it is has no `detail`). */
export interface RenderEvent extends JobEvent {
  detail?: RenderDetail | null
}

export interface ShortsJob extends RenderEvent {
  result: unknown
  /** it ended because it was asked to stop */
  cancelled: boolean
}

export interface LlmStatus {
  enabled: boolean
  available: boolean
  message: string | null
}

export interface ShortsPayload {
  reel_id: string
  settings: ShortsSettings
  count: { auto: number; effective: number }
  duration: number
  frame: FrameDuration
  tag: string
  spoken: string
  shorts: ShortRow[]
  hidden: number
  proposal: ProposalSummary | null
  folder: string
  propose_job: ShortsJob | null
  render_job: ShortsJob | null
  llm: LlmStatus
}

/** The fields of a short that can be changed (`start`, `end`: finished-video
 *  seconds; `language: null`: the spoken language). */
export interface ShortFields {
  title: string
  hook: string
  start: number
  end: number
  crop_x: number
  subtitles: boolean
  language: string | null
}

export type Started = { job_id: string; already_running?: boolean; warning?: string }

async function failure(res: Response, what: string): Promise<ApiError> {
  let detail = `${what} failed (${res.status})`
  try {
    const d = (await res.json()).detail
    if (typeof d === 'string') detail = d
    else if (Array.isArray(d) && d[0]?.msg) detail = String(d[0].msg)
  } catch {
    /* keep the status */
  }
  return new ApiError(detail, res.status)
}

async function call<T>(url: string, what: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(url, init)
  } catch {
    throw new ApiError(`${what} failed: the server cannot be reached`, 0)
  }
  if (!res.ok) throw await failure(res, what)
  return res.json() as Promise<T>
}

function json(method: string, body: unknown): RequestInit {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

const base = (reelId: string) => `/api/reels/${encodeURIComponent(reelId)}/shorts`

export function getShorts(reelId: string, refresh = false): Promise<ShortsPayload> {
  return call(`${base(reelId)}${refresh ? '?refresh=true' : ''}`, 'loading the shorts')
}

export function putShortsSettings(reelId: string, changes: Partial<ShortsSettings>): Promise<ShortsPayload> {
  return call(`${base(reelId)}/settings`, 'changing the settings', json('PUT', changes))
}

export function startPropose(reelId: string): Promise<Started> {
  return call(`${base(reelId)}/propose`, 'finding the best moments', { method: 'POST' })
}

export function createShort(
  reelId: string,
  fields: Partial<ShortFields> & Pick<ShortFields, 'start' | 'end'>,
): Promise<ShortsPayload & { short: ShortRow }> {
  return call(base(reelId), 'making the short', json('POST', fields))
}

export function updateShort(
  reelId: string,
  id: string,
  fields: Partial<ShortFields>,
): Promise<ShortsPayload & { short: ShortRow }> {
  return call(`${base(reelId)}/${encodeURIComponent(id)}`, 'changing the short', json('PUT', fields))
}

export function deleteShort(reelId: string, id: string): Promise<ShortsPayload> {
  return call(`${base(reelId)}/${encodeURIComponent(id)}`, 'deleting the short', { method: 'DELETE' })
}

/** One job on the server renders these shorts, one after the other (in
 *  playing order; a hidden one is left out). It goes on when nobody follows it. */
export function startRenderRun(reelId: string, ids: string[], quality: Quality): Promise<Started> {
  return call(`${base(reelId)}/render`, 'starting the render', json('POST', { ids, quality }))
}

export function cancelJob(jobId: string): Promise<unknown> {
  return call(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, 'stopping', { method: 'POST' })
}

export function getJob(jobId: string): Promise<JobEvent> {
  return call(`/api/jobs/${encodeURIComponent(jobId)}`, 'reading the job')
}

/** The languages the reel's subtitles are built in (the subtitles payload is
 *  the only place that says so; the shorts payload does not). */
export async function getSubtitleLanguages(reelId: string): Promise<{ lang: string; name: string; kind: string }[]> {
  const body = await call<{ tracks?: Record<string, { lang: string; name: string; kind: string }> }>(
    `/api/reels/${encodeURIComponent(reelId)}/subtitles`,
    'reading the subtitles',
  )
  return Object.values(body.tracks ?? {}).map((t) => ({ lang: t.lang, name: t.name, kind: t.kind }))
}
