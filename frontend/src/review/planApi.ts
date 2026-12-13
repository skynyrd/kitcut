/** The edit plan of a reel and what the Review screen does with it (backend:
 *  plan_api.py, planning.py, library_api.py). */
import type { AssetKind, JobEvent, NoSound, ReelOverlay } from '../api'

/** A duration as an exact fraction of a second: [num, den]. */
export type FrameDuration = [number, number]

export interface PlanPiece {
  index: number
  clip_id: string
  out_start: number // finished-video seconds [out_start, out_end)
  out_end: number
  src_start: number // seconds of the clip, from its first video frame
  src_end: number
  frames: number // length in frames of the finished video (exact)
  src_frame: number // its first frame in the clip (exact, frames of the clip)
}

export type SeamKind = 'pause' | 'tight' | 'junction'
export type Breaths = 'keep' | 'remove'

export interface SeamAdjust {
  pause: number | null // seconds; null: automatic
  left_frames: number
  right_frames: number
  breaths: Breaths | null // null: as the whole video
}

export interface PlanSeam {
  index: number
  key: string // stable name of the cut across re-plans
  kind: SeamKind
  left_piece: number
  left_clip: string
  right_clip: string
  at: number // finished seconds where the sound is joined
  cut_at: number // finished seconds where the picture cuts
  pause: number
  target_pause: number
  xfade: number
  removed_s: number
  score: number
  review: boolean
  flags: string[]
  left_text: string | null
  right_text: string | null
  removed_text: string | null
  adjust: SeamAdjust | null
  pause_limit?: PauseLimit | null // the pause asked for cannot be had at this cut
}

/** What stops each side of a cut from giving more pause that way (planner._hand_why). */
export interface PauseLimit {
  way: 'longer' | 'shorter'
  pause: number // what the cut gets instead, seconds (before any frames its ends were moved by)
  asked: number
  why: { left?: string; right?: string }
}

export interface ClipPicture {
  url: string
  kind: 'proxy' | 'original'
  zero: number // the clip's moment t is at zero + t of the file
  v: string
}

export interface PlanClip {
  id: string
  name: string
  out_start: number | null
  out_end: number | null
  pieces: number
  frame: FrameDuration | null
  source_missing: boolean
  no_sound?: NoSound | null
  picture: ClipPicture | null
}

export interface OverlayAsset {
  name: string
  kind: AssetKind
  duration: number | null
  width: number | null
  height: number | null
  has_audio: boolean
  media_url: string
  thumb_url: string
}

export interface PlanOverlay extends ReelOverlay {
  resolved: { asset_in: number; duration: number }
  out_start: number | null // null: it cannot be shown (see hidden)
  out_end: number | null
  moved: boolean // its moment was cut out: it starts at the next kept moment
  moved_s: number
  hidden: string | null
  asset: OverlayAsset | null
}

export type Feel = 'tight' | 'balanced' | 'natural'

export interface PlanSettings {
  feel: Feel
  breaths: Breaths
}

export interface PlanStats {
  input_s: number
  output_s: number
  removed_s: number
  cuts: number
  to_review: number
  kinds: Record<string, number>
  flags: Record<string, number>
  adjusted: number
  unused_adjust: string[]
}

export interface PlanSound {
  url: string
  quality: 'full' | 'draft'
  sample_rate: number
}

export interface SkippedClip {
  clip_id: string
  name: string
  reason: string
}

export interface Plan {
  tag: string
  frame: FrameDuration
  duration: number
  settings: PlanSettings
  pieces: PlanPiece[]
  seams: PlanSeam[]
  clips: PlanClip[]
  overlays: PlanOverlay[]
  skipped: SkippedClip[]
  stats: PlanStats
  sound: PlanSound
}

/** A refused or failed request: `message` is the server's own sentence when it sent one. */
export class ApiError extends Error {
  readonly status: number
  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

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

export function getPlan(reelId: string): Promise<Plan> {
  return call(`/api/reels/${reelId}/plan`, 'loading the edit')
}

export function putPlanSettings(reelId: string, settings: Partial<PlanSettings>): Promise<Plan> {
  return call(`/api/reels/${reelId}/plan/settings`, 'changing the feel', json('PUT', settings))
}

/** The whole wanted state of one cut (every field sent: the server stores
 *  exactly this), or `{key, reset: true}`. */
export type SeamChange = { key: string; reset: true } | ({ key: string } & SeamAdjust)

export function putSeam(reelId: string, change: SeamChange): Promise<Plan> {
  return call(`/api/reels/${reelId}/plan/seams`, 'changing the cut', json('PUT', change))
}

/** What the planner saw at a cut (`planner.explain_seam`); only the parts
 *  the screen shows are typed. */
export interface SeamExplain {
  key: string
  kind: SeamKind
  hints?: {
    wA: { text: string; start: number; end: number } | null
    wB: { text: string; start: number; end: number } | null
    removed: ({ text: string } | string)[]
  }
  eA?: number | null
  sB?: number | null
  tightL?: boolean
  tightR?: boolean
  room_limited?: boolean
  target?: number
  cls?: string
  breath_mode?: string
  breaths?: [number, number, number][]
  score?: number
  score_parts?: Record<string, number>
  /** The voice's level (dB) in the sound kept before and after the cut; null: too little speech there to say. */
  level?: { before: number | null; after: number | null }
  chosen?: { pause?: number; xfade?: number }
  targets?: Record<string, { target_s: number; source: string; n_gaps: number }>
  pause_by_hand?: {
    asked: number
    automatic: number // the pause without it
    pause: number // the pause it got (before any frames the ends were moved by)
    limited: 'longer' | 'shorter' | null
    placed: string
    why?: { left?: string; right?: string }
  }
}

export function explainSeam(reelId: string, key: string): Promise<SeamExplain> {
  return call(`/api/reels/${reelId}/plan/seams/explain?key=${encodeURIComponent(key)}`, 'explaining the cut')
}

export function getPlanOverlays(reelId: string): Promise<{ tag: string; overlays: PlanOverlay[] }> {
  return call(`/api/reels/${reelId}/plan/overlays`, 'loading the overlays')
}

export type OverlayFields = Partial<Omit<ReelOverlay, 'id'>>

export function createOverlay(
  reelId: string,
  fields: Pick<ReelOverlay, 'asset_id' | 'clip_id' | 'at'> & OverlayFields,
): Promise<{ overlay: ReelOverlay }> {
  return call(`/api/reels/${reelId}/overlays`, 'placing the overlay', json('POST', fields))
}

export function updateOverlay(reelId: string, id: string, fields: OverlayFields): Promise<{ overlay: ReelOverlay }> {
  return call(`/api/reels/${reelId}/overlays/${id}`, 'changing the overlay', json('PUT', fields))
}

export function deleteOverlay(reelId: string, id: string): Promise<unknown> {
  return call(`/api/reels/${reelId}/overlays/${id}`, 'deleting the overlay', { method: 'DELETE' })
}

// ---- export -------------------------------------------------------------------------

export interface FinalCutOptions {
  sound: 'rendered' | 'clips'
  transitions: boolean
  /** the titles: a subtitle language of the reel, null for none, or 'auto'
   *  (its first subtitle language; the transcript when none are built) */
  subtitles: string | null
}

/** A subtitle file written next to an export (one per language with text). */
export interface SubtitleFile {
  lang: string
  name: string
  path: string
}

export interface FinalCutResult {
  folder: string
  fcpxml: string
  soundtrack: string | null
  subtitles?: SubtitleFile[]
  /** what the titles were made of and how many there are; null: no titles */
  titles?: { from: 'subtitles' | 'transcript'; lang: string; name: string; count: number } | null
  sound: 'rendered' | 'clips'
  transitions: boolean
  duration: number
  cuts: number
  peak_db: number | null
  clipped: number
  warnings: { code: string; message: string }[]
  tag: string
}

export type VideoQuality = 'draft' | 'good' | 'high'
export type VideoCodec = 'h264' | 'hevc'

export interface VideoOptions {
  quality: VideoQuality
  codec: VideoCodec
  /** the subtitle language drawn into the picture; null: none */
  burn_subtitles: string | null
}

export interface VideoResult {
  folder: string
  video: string
  subtitles: SubtitleFile[]
  burned_subtitles: string | null
  quality: VideoQuality
  codec: VideoCodec
  duration: number
  frames: number
  width: number
  height: number
  fps: number
  size_bytes: number
  encoder: string
  elapsed: number
  cuts: number
  overlays: number
  peak_db: number | null
  clipped: number
  warnings: { code: string; message: string }[]
  tag: string
}

export interface ExportJob<R = FinalCutResult | VideoResult> extends JobEvent {
  result: R | null
  /** it ended because it was asked to stop */
  cancelled?: boolean
}

export interface ExportState {
  /** the latest Final Cut export of the reel */
  job: ExportJob<FinalCutResult> | null
  /** its latest video render */
  video?: ExportJob<VideoResult> | null
  folder: string
}

export function startFinalCutExport(
  reelId: string,
  options: FinalCutOptions,
): Promise<{ job_id: string; already_running?: boolean }> {
  return call(`/api/reels/${reelId}/export/final-cut`, 'starting the export', json('POST', options))
}

export function startVideoExport(
  reelId: string,
  options: VideoOptions,
): Promise<{ job_id: string; already_running?: boolean }> {
  return call(`/api/reels/${reelId}/export/video`, 'starting the render', json('POST', options))
}

export function getExportState(reelId: string): Promise<ExportState> {
  return call(`/api/reels/${reelId}/export`, 'reading the export')
}

/** Ask a running job to stop (it ends shortly after, leaving nothing behind). */
export function stopJob(jobId: string): Promise<unknown> {
  return call(`/api/jobs/${jobId}/cancel`, 'stopping', { method: 'POST' })
}

export interface SubtitleLanguage {
  lang: string
  name: string
}

/** The languages the reel has subtitles in: built, with text in at least one
 *  cue (a language nothing is translated into yet has cues without text). */
export async function getSubtitleLanguages(reelId: string): Promise<SubtitleLanguage[]> {
  const body = await call<{
    tracks?: Record<string, { lang: string; name: string; cues?: { text?: string }[] }>
  }>(`/api/reels/${reelId}/subtitles`, 'reading the subtitles')
  return Object.values(body.tracks ?? {})
    .filter((t) => (t.cues ?? []).some((c) => !!c.text))
    .map((t) => ({ lang: t.lang, name: t.name }))
}

export function reveal(path: string): Promise<{ opened: boolean; path: string }> {
  return call('/api/reveal', 'showing the file', json('POST', { path }))
}
