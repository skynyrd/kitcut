/** The text of the finished video on the server: proofreading
 *  (proofread_api.py), the glossary (glossary.py), the subtitles
 *  (subtitles_api.py) and one word of the transcript (main.py, word-text).
 *  Every refused request throws an `ApiError` with the server's own sentence. */
import type { ReelTranscript } from '../api'
import { ApiError } from '../review/planApi'

export { ApiError }

// ---- shared ------------------------------------------------------------------------

export interface JobSnap {
  id: string
  kind: string
  state: 'pending' | 'running' | 'done' | 'error'
  progress: number
  message: string
  error: string | null
  result?: unknown
}

/** Whether Claude can be used (llm.status); `message` says why not. */
export interface LlmStatus {
  enabled: boolean
  found: boolean
  available: boolean
  message: string | null
}

export function jobRunning(job: JobSnap | null | undefined): boolean {
  return !!job && (job.state === 'pending' || job.state === 'running')
}

/** The job ended because it was asked to stop (jobs.py has no state of its
 *  own for that: the work raises "… cancelled"). */
export function jobStopped(job: JobSnap | null | undefined): boolean {
  return !!job && job.state === 'error' && /cancel/i.test(job.error ?? '')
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

export function cancelJob(jobId: string): Promise<unknown> {
  return call(`/api/jobs/${jobId}/cancel`, 'stopping', { method: 'POST' })
}

// ---- the transcript ------------------------------------------------------------------

export function getTranscript(reelId: string): Promise<ReelTranscript> {
  return call(`/api/reels/${reelId}/transcript`, 'reading the transcript')
}

/** Change one word's text (the whole text, with its leading space). */
export function putWordText(clipId: string, segId: number, wordIndex: number, text: string): Promise<unknown> {
  return call(
    `/api/projects/${clipId}/word-text`,
    'changing the word',
    json('PUT', { segment_id: segId, word_index: wordIndex, text }),
  )
}

// ---- proofreading ----------------------------------------------------------------------

/** A word of a clip: [segment id, index in the segment]. */
export type SegWord = [number, number]

export interface Correction {
  id: string
  clip_id: string
  clip_index: number
  words: SegWord[]
  /** the words' texts as they are expected now (before applying: as analysed;
   *  after: as the correction wrote them), leading spaces included */
  word_texts: string[]
  text: string // the words as heard
  replacement: string
  kind: string
  confidence: number
  note: string
  glossary: boolean
  auto_threshold: number
  before: string
  after: string
  start: number // seconds of the clip
  end: number
  status: 'suggested' | 'applied' | 'rejected'
  applied_seq?: number
  applied_at?: number
}

export interface UnclearSpot {
  id: string
  clip_id: string
  clip_index: number
  words: SegWord[]
  word_texts: string[]
  text: string
  note: string
  before: string
  after: string
  start: number
  end: number
  status: 'open' | 'dismissed'
}

export interface GlossaryCandidate {
  term: string
  heard_as: string
  note: string
}

export interface ProofreadCounts {
  suggested: number
  applied: number
  rejected: number
  auto: number
  total: number
  unclear: number
  glossary_candidates: number
  by_kind: Record<string, number>
}

export interface ProofreadResult {
  created_at: number
  engine: 'claude' | 'none'
  words: number
  language: string | null
  warnings: string[]
  corrections: Correction[]
  unclear: UnclearSpot[]
  glossary_candidates: GlossaryCandidate[]
  counts: ProofreadCounts
}

export interface ProofreadState {
  result: ProofreadResult | null
  /** the transcribed clips the result has not read (added since it ran, or a
   *  part of them failed) */
  unread_clips?: { id: string; name: string }[]
  llm: LlmStatus
  job: JobSnap | null
}

export interface Skipped {
  id: string
  reason: string
  blocked_by?: string
}

export function getProofread(reelId: string): Promise<ProofreadState> {
  return call(`/api/reels/${reelId}/proofread`, 'reading the proofreading')
}

/** `onlyUnread`: read only the videos the stored result has not read yet. */
export function startProofread(
  reelId: string,
  autoApply: boolean,
  onlyUnread = false,
): Promise<{ job_id: string; already_running?: boolean }> {
  return call(
    `/api/reels/${reelId}/proofread`,
    'starting the proofreading',
    json('POST', { auto_apply: autoApply, only_unread: onlyUnread }),
  )
}

export function applyCorrections(
  reelId: string,
  ids: string[] | 'auto',
): Promise<{ result: ProofreadResult; proofread: { applied: string[]; skipped: Skipped[]; unknown: string[] } }> {
  return call(`/api/reels/${reelId}/proofread/apply`, 'taking the correction', json('POST', { ids }))
}

export function revertCorrections(
  reelId: string,
  ids: string[],
): Promise<{ result: ProofreadResult; proofread: { reverted: string[]; skipped: Skipped[]; unknown: string[] } }> {
  return call(`/api/reels/${reelId}/proofread/revert`, 'undoing the correction', json('POST', { ids }))
}

/** Corrections are rejected, unclear spots dismissed. */
export function rejectItems(
  reelId: string,
  ids: string[],
): Promise<{ result: ProofreadResult; proofread: { rejected: string[]; unknown: string[] } }> {
  return call(`/api/reels/${reelId}/proofread/reject`, 'leaving it as it is', json('POST', { ids }))
}

// ---- the glossary -------------------------------------------------------------------------

export interface GlossaryTerm {
  term: string
  aliases: string[]
  note: string
}

export interface Glossary {
  terms: GlossaryTerm[]
}

export function getGlossary(): Promise<Glossary> {
  return call('/api/glossary', 'reading the glossary')
}

/** Replace the whole glossary; answers with what was stored. */
export function putGlossary(g: Glossary): Promise<Glossary> {
  return call('/api/glossary', 'saving the glossary', json('PUT', g))
}

// ---- subtitles ------------------------------------------------------------------------------

export interface CueRules {
  max_lines: number
  max_chars: number
  min_duration: number
  max_duration: number
  max_cps: number
  [k: string]: number
}

export interface SubtitleSettings {
  languages: string[]
  rules: CueRules
  /** only the spoken language, following the transcript */
  languages_auto: boolean
}

/** A word of the reel: [clip id, segment id, index in the segment]. */
export type WordAddress = [string, number, number]

export type CueOrigin = 'claude' | 'memory' | 'edited' | 'same_language' | null

export interface Cue {
  id: string
  start: number // seconds of the finished video
  end: number
  lines: string[]
  text: string
  lang: string
  flags: string[]
  /** spoken-language cues: the words it shows, in order (when the server sends them) */
  words?: WordAddress[]
  /** translated cues */
  source_text?: string
  origin?: CueOrigin
}

export interface TrackCounts {
  cues: number
  flagged: number
  flags: Record<string, number>
  edited: number
  untranslated: number
}

export interface Track {
  lang: string
  name: string
  kind: 'spoken' | 'translation'
  cues: Cue[]
  counts: TrackCounts
}

export interface OutOfDate {
  stale: boolean
  reasons: string[]
}

export interface SubtitlesState {
  reel_id: string
  settings: SubtitleSettings
  spoken: string
  built: boolean
  built_at: number | null
  built_spoken: string | null
  tracks: Record<string, Track>
  counts: { cues: number; flagged: number; untranslated: number; edited: number }
  out_of_date: OutOfDate | null
  warnings: string[]
  frame: [number, number] | null
  job: JobSnap | null
  /** only when a translation is configured */
  llm?: LlmStatus
}

export function getSubtitles(reelId: string): Promise<SubtitlesState> {
  return call(`/api/reels/${reelId}/subtitles`, 'reading the subtitles')
}

export type LanguageChoice = { languages: string[] } | { auto_languages: true }

export function putSubtitleLanguages(reelId: string, choice: LanguageChoice): Promise<SubtitlesState> {
  return call(`/api/reels/${reelId}/subtitles/settings`, 'changing the languages', json('PUT', choice))
}

export function buildSubtitles(
  reelId: string,
  translate = true,
): Promise<{ job_id: string; already_running?: boolean; warning?: string }> {
  return call(`/api/reels/${reelId}/subtitles/build`, 'building the subtitles', json('POST', { translate }))
}

export function editCue(
  reelId: string,
  lang: string,
  cueId: string,
  change: { text: string } | { reset: true },
): Promise<{ cue: Cue; counts: TrackCounts }> {
  return call(
    `/api/reels/${reelId}/subtitles/${lang}/cues/${cueId}`,
    'changing the subtitle',
    json('PUT', change),
  )
}

export function subtitleFileUrl(reelId: string, lang: string, fmt: 'srt' | 'vtt'): string {
  return `/api/reels/${reelId}/subtitles/${lang}.${fmt}`
}
