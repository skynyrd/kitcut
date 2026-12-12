export interface Health {
  status: string
  ffmpeg: string | null
  media_dir: string
  model_dir: string
  default_model: string
}

export interface Word {
  text: string
  start: number
  end: number
  removed: boolean
  hidden?: boolean
}

export interface Segment {
  id: number
  start: number
  end: number
  text: string
  words: Word[]
}

export interface CutParams {
  mode: 'uniform' | 'adaptive'
  vad_threshold: number
  speech_min_silence_ms: number
  pad_ms: number
  broll_min_ms: number
  broll_keep_ms: number
  keep_nonspeech: boolean
  /** Cut a long gap between speech like a pause when it is quiet (adaptive mode). */
  cut_dead_air: boolean
  /** Cut each video's start up to its first speech and its end after its last. */
  trim_edges: boolean
  lead_in_ms: number // left before the first speech
  lead_out_ms: number // left after the last speech
}

/** What a gap without speech is: a `speech` pause, a long gap with sound in it
 *  (`nonspeech`, b-roll), a long quiet gap (`dead_air`), or the part of a video
 *  before its first speech (`head`) or after its last (`tail`). */
export type SilenceKind = 'speech' | 'nonspeech' | 'dead_air' | 'head' | 'tail'

/** What removed time: cuts made by hand, removed words, or an automatic cut of a kind. */
export type RemovedKind = 'manual' | 'words' | SilenceKind

export interface CutRegion {
  id: string
  start: number
  end: number
  source: 'auto' | 'manual'
  kind: SilenceKind
  transition?: boolean // add a Slide+swipe at the join this cut leaves behind
}

export interface CutStats {
  n_cuts: number
  removed_words: number
  removed_s: number
  final_s: number
  original_s: number
  /** Seconds removed by each kind of cut; they add up to `removed_s`. */
  removed_by_kind?: Partial<Record<RemovedKind, number>>
}

export interface CutsPayload {
  cut_params: CutParams
  silences: { start: number; end: number; kind: SilenceKind }[]
  cuts: CutRegion[]
  word_cuts: { start: number; end: number }[]
  kept: [number, number][]
  stats: CutStats
}

export type ProjectStatus =
  | 'created'
  | 'extracting'
  | 'transcribing'
  | 'transcribed'
  | 'error'

/** A clip silent by nature (no sound stream, or a sound stream that is
 *  digital silence throughout): nothing to transcribe, kept whole. */
export type NoSound = 'no_track' | 'silent_track'

export interface Project {
  id: string
  name: string
  source_filename: string
  reel_id: string | null
  asset_id?: string | null
  duration: number | null
  width: number | null
  height: number | null
  fps: number | null
  language: string | null
  proxy_ready: boolean
  status: ProjectStatus
  error: string | null
  no_sound?: NoSound | null
  segments: Segment[]
  silences: unknown[]
  cuts: CutRegion[]
  cut_params: CutParams
}

export interface ClipSummary {
  id: string
  name: string
  duration: number | null
  width: number | null
  height: number | null
  fps: number | null
  status: ProjectStatus
  language: string | null
  transcribed: boolean // nothing left to transcribe: it has words, or is done without any
  has_words?: boolean // something was said in it
  no_sound?: NoSound | null
  proxy_ready: boolean
  asset_id?: string | null // set when the clip is an inserted library asset
  source_missing?: boolean // the original's drive is unplugged (or the file moved)
}

export interface Reel {
  id: string
  name: string
  clip_ids: string[]
  default_cut_params: CutParams
  disabled_junctions: string[] // left-clip ids whose following clip-junction transition is off
}

export interface ReelDetail {
  reel: Reel
  clips: ClipSummary[]
}

export interface TimelineClip extends ClipSummary {
  duration: number // EFFECTIVE duration (the trim window's length)
  offset: number
  // trim-window start (source seconds): source-time t sits at offset + (t - src_in)
  src_in: number
  cuts: CutRegion[]
  word_cuts: { start: number; end: number }[]
  kept: [number, number][]
  stats: CutStats
}

export interface ReelTotals {
  n_clips: number
  original_s: number
  final_s: number
  removed_s: number
  n_cuts: number
  removed_words: number
  removed_by_kind?: Partial<Record<RemovedKind, number>>
}

export interface ReelTimeline {
  reel: Reel
  clips: TimelineClip[]
  totals: ReelTotals
}

export interface JobEvent {
  id: string
  kind: string
  state: 'pending' | 'running' | 'done' | 'error'
  progress: number
  message: string
  error: string | null
}

export async function getHealth(): Promise<Health> {
  const res = await fetch('/api/health')
  if (!res.ok) throw new Error(`health check failed: ${res.status}`)
  return res.json()
}

export async function createProject(file: File): Promise<Project> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch('/api/projects', { method: 'POST', body: form })
  if (!res.ok) throw new Error(`upload failed: ${res.status} ${await res.text()}`)
  return res.json()
}

export async function getProject(id: string): Promise<Project> {
  const res = await fetch(`/api/projects/${id}`)
  if (!res.ok) throw new Error(`get project failed: ${res.status}`)
  return res.json()
}

export async function startTranscribe(
  id: string,
  modelSize: string,
  language: string | null,
): Promise<string> {
  const res = await fetch(`/api/projects/${id}/transcribe`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model_size: modelSize, language }),
  })
  if (!res.ok) throw new Error(`transcribe failed: ${res.status}`)
  const data = await res.json()
  return data.job_id as string
}

export async function getCuts(id: string): Promise<CutsPayload> {
  const res = await fetch(`/api/projects/${id}/cuts`)
  if (!res.ok) throw new Error(`get cuts failed: ${res.status}`)
  return res.json()
}

export async function updateCutParams(
  id: string,
  params: CutParams,
): Promise<CutsPayload> {
  const res = await fetch(`/api/projects/${id}/cut-params`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) throw new Error(`update params failed: ${res.status}`)
  return res.json()
}

/** Back to purely automatic cuts for one clip under its own settings (drops its
 *  hand edits to the cuts; removed words stay). */
export async function resetCuts(id: string): Promise<CutsPayload> {
  const res = await fetch(`/api/projects/${id}/cuts/reset`, { method: 'POST' })
  if (!res.ok) throw new Error(`reset cuts failed: ${res.status}`)
  return res.json()
}

/** `resetCuts` for every clip of a reel, each under its own settings. */
export async function resetReelCuts(id: string): Promise<ReelDetail> {
  const res = await fetch(`/api/reels/${id}/cuts/reset`, { method: 'POST' })
  if (!res.ok) throw new Error(`reset reel cuts failed: ${res.status}`)
  return res.json()
}

export async function replaceCuts(
  id: string,
  regions: CutRegion[],
): Promise<CutsPayload> {
  const res = await fetch(`/api/projects/${id}/cuts`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(regions),
  })
  if (!res.ok) throw new Error(`replace cuts failed: ${res.status}`)
  return res.json()
}

export async function setRemovedWords(
  id: string,
  removed: [number, number][],
): Promise<CutsPayload> {
  const res = await fetch(`/api/projects/${id}/removed-words`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ removed }),
  })
  if (!res.ok) throw new Error(`set removed words failed: ${res.status}`)
  return res.json()
}

export async function setHiddenWords(
  id: string,
  hidden: [number, number][],
): Promise<CutsPayload> {
  const res = await fetch(`/api/projects/${id}/hidden-words`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ hidden }),
  })
  if (!res.ok) throw new Error(`set hidden words failed: ${res.status}`)
  return res.json()
}

export async function editWordText(
  id: string,
  segmentId: number,
  wordIndex: number,
  text: string,
): Promise<void> {
  const res = await fetch(`/api/projects/${id}/word-text`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ segment_id: segmentId, word_index: wordIndex, text }),
  })
  if (!res.ok) throw new Error(`edit word failed: ${res.status}`)
}

export async function createReel(name?: string): Promise<ReelDetail> {
  const res = await fetch('/api/reels', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: name ?? null }),
  })
  if (!res.ok) throw new Error(`create reel failed: ${res.status}`)
  return res.json()
}

export async function listReels(): Promise<Reel[]> {
  const res = await fetch('/api/reels')
  if (!res.ok) throw new Error(`list reels failed: ${res.status}`)
  return res.json()
}

export async function getReel(id: string): Promise<ReelDetail> {
  const res = await fetch(`/api/reels/${id}`)
  if (!res.ok) throw new Error(`get reel failed: ${res.status}`)
  return res.json()
}

export async function renameReel(id: string, name: string): Promise<ReelDetail> {
  const res = await fetch(`/api/reels/${id}/name`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name }),
  })
  if (!res.ok) throw new Error(`rename reel failed: ${res.status}`)
  return res.json()
}

export async function deleteReel(id: string): Promise<void> {
  const res = await fetch(`/api/reels/${id}`, { method: 'DELETE' })
  if (!res.ok) throw new Error(`delete reel failed: ${res.status}`)
}

/** Backfill: ask the backend to build proxies for any clips that lack one. */
export async function buildReelProxies(id: string): Promise<{ pending: number }> {
  const res = await fetch(`/api/reels/${id}/build-proxies`, { method: 'POST' })
  if (!res.ok) throw new Error(`build proxies failed: ${res.status}`)
  return res.json()
}

export async function getReelTimeline(id: string): Promise<ReelTimeline> {
  const res = await fetch(`/api/reels/${id}/timeline`)
  if (!res.ok) throw new Error(`get reel timeline failed: ${res.status}`)
  return res.json()
}

export interface TranscriptClip {
  id: string
  name: string
  offset: number // reel-cumulative start (seconds), same basis as the timeline
  duration: number // effective (trim-window) duration
  src_in: number // trim-window start in source seconds
  fps: number | null
  transcribed: boolean
  no_sound?: NoSound | null
  asset_id?: string | null
  segments: Segment[]
  silences: { start: number; end: number; kind: SilenceKind }[]
  cuts: CutRegion[]
  kept: [number, number][]
}

export interface ReelTranscript {
  reel: Reel
  clips: TranscriptClip[]
}

/** Whole-reel transcript: every clip's segments + real detected silences, for the
 *  reel-wide transcript editor. */
export async function getReelTranscript(id: string): Promise<ReelTranscript> {
  const res = await fetch(`/api/reels/${id}/transcript`)
  if (!res.ok) throw new Error(`get reel transcript failed: ${res.status}`)
  return res.json()
}

export async function addReelVideos(id: string, files: File[]): Promise<ReelDetail> {
  const form = new FormData()
  for (const f of files) form.append('files', f)
  const res = await fetch(`/api/reels/${id}/videos`, { method: 'POST', body: form })
  if (!res.ok) throw new Error(`add videos failed: ${res.status} ${await res.text()}`)
  return res.json()
}

export async function removeReelVideo(
  id: string,
  clipId: string,
  deleteMedia = false,
): Promise<ReelDetail> {
  const res = await fetch(
    `/api/reels/${id}/videos/${clipId}?delete_media=${deleteMedia}`,
    { method: 'DELETE' },
  )
  if (!res.ok) throw new Error(`remove video failed: ${res.status}`)
  return res.json()
}

/** Prefetch a clip's extracted audio so "transcribe all" overlaps clip N+1's
 *  extraction with clip N's ASR. Fire-and-forget on the backend. */
export async function prepareAudio(projectId: string): Promise<void> {
  const res = await fetch(`/api/projects/${projectId}/prepare-audio`, {
    method: 'POST',
  })
  if (!res.ok) throw new Error(`prepare audio failed: ${res.status}`)
}

export async function cancelJob(jobId: string): Promise<void> {
  const res = await fetch(`/api/jobs/${jobId}/cancel`, { method: 'POST' })
  if (!res.ok) throw new Error(`cancel job failed: ${res.status}`)
}

export async function resetTranscription(projectId: string): Promise<Project> {
  const res = await fetch(`/api/projects/${projectId}/reset-transcription`, {
    method: 'POST',
  })
  if (!res.ok) throw new Error(`reset transcription failed: ${res.status}`)
  return res.json()
}

export async function reorderReel(id: string, clipIds: string[]): Promise<ReelDetail> {
  const res = await fetch(`/api/reels/${id}/order`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ clip_ids: clipIds }),
  })
  if (!res.ok) throw new Error(`reorder reel failed: ${res.status}`)
  return res.json()
}

export async function updateReelCutParams(
  id: string,
  params: CutParams,
  apply: 'all' | 'reel' = 'all',
): Promise<ReelDetail> {
  const res = await fetch(`/api/reels/${id}/cut-params?apply=${apply}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) throw new Error(`update reel params failed: ${res.status}`)
  return res.json()
}

/** Toggle the auto clip-to-clip transition that follows `leftClipId`. */
export async function setJunctionTransition(
  id: string,
  leftClipId: string,
  enabled: boolean,
): Promise<ReelDetail> {
  const res = await fetch(`/api/reels/${id}/junction-transitions`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ left_clip_id: leftClipId, enabled }),
  })
  if (!res.ok) throw new Error(`set junction transition failed: ${res.status}`)
  return res.json()
}

// ---- Library: named reusable snippets (upload once, drop into any reel) ----

// image: a still picture; gif: an animated picture without sound that loops
// (`duration` is one pass)
export type AssetKind = 'video' | 'audio' | 'image' | 'gif'

export interface LibraryAsset {
  id: string
  name: string
  kind: AssetKind
  duration: number | null
  width: number | null
  height: number | null
  fps: number | null
  audio_rate: number | null
  source_filename: string
  created_at: number
  has_audio?: boolean
  tags?: string[]
  favorite?: boolean
  use_count?: number
  last_used?: number | null
  origin?: AssetOrigin
  trim_in?: number // default trim, seconds of the file
  trim_out?: number | null // null: to the end
  fingerprint?: string | null
}

export async function listLibrary(): Promise<LibraryAsset[]> {
  const res = await fetch('/api/library')
  if (!res.ok) throw new Error(`list library failed: ${res.status}`)
  return res.json()
}

export async function uploadLibraryAssets(files: File[]): Promise<LibraryAsset[]> {
  const form = new FormData()
  for (const f of files) form.append('files', f)
  const res = await fetch('/api/library', { method: 'POST', body: form })
  if (!res.ok) throw new Error(`upload asset failed: ${res.status} ${await res.text()}`)
  return res.json()
}

export async function renameLibraryAsset(
  id: string,
  name: string,
): Promise<LibraryAsset> {
  const res = await fetch(`/api/library/${id}/name`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name }),
  })
  if (!res.ok) throw new Error(`rename asset failed: ${res.status}`)
  return res.json()
}

/** Deleting is refused (409) while any reel still uses the asset — the thrown
 *  message carries the backend's "in use by …" detail for the UI to surface. */
export async function deleteLibraryAsset(id: string): Promise<void> {
  const res = await fetch(`/api/library/${id}`, { method: 'DELETE' })
  if (!res.ok) {
    let detail = `${res.status}`
    try {
      detail = (await res.json()).detail ?? detail
    } catch {
      /* keep the status */
    }
    throw new Error(detail)
  }
}

/** Insert a video asset into the reel as a clip at `index` (omit → append). */
export async function insertReelAsset(
  reelId: string,
  assetId: string,
  index?: number,
): Promise<ReelDetail> {
  const res = await fetch(`/api/reels/${reelId}/assets`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ asset_id: assetId, index: index ?? null }),
  })
  if (!res.ok) throw new Error(`insert asset failed: ${res.status} ${await res.text()}`)
  return res.json()
}

/** Split a clip at SOURCE time `t` into two windowed halves (phase 21). */
export async function splitClip(id: string, t: number): Promise<ReelDetail> {
  const res = await fetch(`/api/projects/${id}/split`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ t }),
  })
  if (!res.ok) throw new Error(`split failed: ${res.status} ${await res.text()}`)
  return res.json()
}

/** Re-join `leftId` with the clip after it (undo of a split). */
export async function mergeClips(reelId: string, leftId: string): Promise<ReelDetail> {
  const res = await fetch(`/api/reels/${reelId}/merge`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ left_id: leftId }),
  })
  if (!res.ok) throw new Error(`merge failed: ${res.status} ${await res.text()}`)
  return res.json()
}

export function libraryThumbUrl(id: string): string {
  return `/api/library/${id}/thumb`
}

export function libraryMediaUrl(id: string): string {
  return `/api/library/${id}/media`
}

export interface AssetOrigin {
  type: 'upload' | 'folder' | 'link'
  path: string | null // folder: the file it was copied from
  url: string | null // link: the address it was downloaded from
  title: string | null // link: the page's title
}

export type LibrarySort = 'recent' | 'used' | 'name' | 'added'

export interface LibraryQuery {
  q?: string // words in the name or tags (case, Turkish i forms and accents ignored)
  kind?: AssetKind
  tag?: string // several: comma-separated, all must be there
  favorite?: boolean
  sort?: LibrarySort
}

/** Detail of a failed request: the server's own message when it sent one. */
async function failure(res: Response, what: string): Promise<Error> {
  let detail = `${what} failed: ${res.status}`
  try {
    const d = (await res.json()).detail
    if (d != null) detail = typeof d === 'string' ? d : JSON.stringify(d)
  } catch {
    /* keep the status */
  }
  return new Error(detail)
}

/** The library, searched / filtered / sorted on the server. */
export async function queryLibrary(query: LibraryQuery = {}): Promise<LibraryAsset[]> {
  const params = new URLSearchParams()
  if (query.q?.trim()) params.set('q', query.q.trim())
  if (query.kind) params.set('kind', query.kind)
  if (query.tag) params.set('tag', query.tag)
  if (query.favorite != null) params.set('favorite', String(query.favorite))
  if (query.sort) params.set('sort', query.sort)
  const qs = params.toString()
  const res = await fetch(`/api/library${qs ? `?${qs}` : ''}`)
  if (!res.ok) throw await failure(res, 'list library')
  return res.json()
}

export interface AssetChanges {
  name?: string
  tags?: string[]
  favorite?: boolean
  trim_in?: number | null // null: the start of the file
  trim_out?: number | null // null: the end of the file
}

/** Change an asset's name, tags, favourite or default trim (only what is sent). */
export async function updateLibraryAsset(id: string, changes: AssetChanges): Promise<LibraryAsset> {
  const res = await fetch(`/api/library/${id}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(changes),
  })
  if (!res.ok) throw await failure(res, 'change asset')
  return res.json()
}

export interface TagCount {
  tag: string
  count: number
}

export async function getLibraryTags(): Promise<TagCount[]> {
  const res = await fetch('/api/library/tags')
  if (!res.ok) throw await failure(res, 'list tags')
  return res.json()
}

export interface DropScan {
  at: number
  imported: { path: string; id: string; name: string }[]
  duplicates: { path: string; id: string }[] // already in the library
  failed: { path: string; reason: string }[]
  pending: string[] // still being written
  more: boolean // stopped early: scan again for the rest
  error: string | null
}

export interface DropFolder {
  path: string
  default_path: string
  is_default: boolean
  exists: boolean
  files: number // files of the folder that are in the library
  pending: string[]
  unreadable: { path: string; reason: string }[]
  last_scan: DropScan | null
  last_change: DropScan | null // the last scan that found something
  revision: number // goes up whenever a scan imported something
  scanning: boolean
  scan?: DropScan // the answer to "scan now"
}

/** The drop folder (the default one is created the first time it is asked for). */
export async function getDropFolder(): Promise<DropFolder> {
  const res = await fetch('/api/library/folder')
  if (!res.ok) throw await failure(res, 'drop folder')
  return res.json()
}

/** Choose the drop folder; null goes back to the default. */
export async function setDropFolder(path: string | null): Promise<DropFolder> {
  const res = await fetch('/api/library/folder', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path }),
  })
  if (!res.ok) throw await failure(res, 'choose drop folder')
  return res.json()
}

export async function scanDropFolder(): Promise<DropFolder> {
  const res = await fetch('/api/library/folder/scan', { method: 'POST' })
  if (!res.ok) throw await failure(res, 'scan drop folder')
  return res.json()
}

export interface LinkImportRequest {
  url: string
  name?: string
  tags?: string[]
  start?: number | null // seconds; with `end`, only that part is taken
  end?: number | null
}

/** Start downloading a link into the library: a job (watch it with
 *  `watchJob`; its final event's `detail.asset` is the new asset). */
export async function importLink(req: LinkImportRequest): Promise<{ job_id: string }> {
  const res = await fetch('/api/library/import-link', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  })
  if (!res.ok) throw await failure(res, 'import link')
  return res.json()
}

export interface JobSnapshot<D = unknown> extends JobEvent {
  detail?: D
}

export async function getJob<D = unknown>(jobId: string): Promise<JobSnapshot<D>> {
  const res = await fetch(`/api/jobs/${jobId}`)
  if (!res.ok) throw await failure(res, 'job')
  return res.json()
}

// ---- Overlays: library assets shown over a clip of a reel ----

export interface ReelOverlay {
  id: string
  asset_id: string
  clip_id: string // the clip it is attached to
  at: number // source seconds of that clip where it starts
  duration: number | null // null: the asset's own trimmed length (still images: 3 s)
  asset_in: number | null // where in the asset it starts; null: the asset's trim_in
  mode: 'over' | 'full' // in a box over the picture | covering the whole picture
  x: number // centre of the box, fractions of the frame
  y: number
  w: number // box width, fraction of the frame width
  volume: number // the asset's own sound; 0 = silent
  duck_db: number // lower the speaker by this much while it plays
  loop: boolean
}

// the reel detail carries its overlays
export interface Reel {
  overlays?: ReelOverlay[]
}

export interface ListedOverlay extends ReelOverlay {
  asset_name: string | null
  asset_kind: AssetKind | null
  resolved: { asset_in: number; duration: number } // defaults filled in
}

export interface OverlaysAnswer {
  overlays: ListedOverlay[]
  overlay?: ReelOverlay
}

export async function listOverlays(reelId: string): Promise<OverlaysAnswer> {
  const res = await fetch(`/api/reels/${reelId}/overlays`)
  if (!res.ok) throw await failure(res, 'list overlays')
  return res.json()
}

export async function createOverlay(
  reelId: string,
  overlay: Pick<ReelOverlay, 'asset_id' | 'clip_id' | 'at'> & Partial<Omit<ReelOverlay, 'id'>>,
): Promise<OverlaysAnswer> {
  const res = await fetch(`/api/reels/${reelId}/overlays`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(overlay),
  })
  if (!res.ok) throw await failure(res, 'add overlay')
  return res.json()
}

export async function updateOverlay(
  reelId: string,
  overlayId: string,
  changes: Partial<Omit<ReelOverlay, 'id'>>,
): Promise<OverlaysAnswer> {
  const res = await fetch(`/api/reels/${reelId}/overlays/${overlayId}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(changes),
  })
  if (!res.ok) throw await failure(res, 'change overlay')
  return res.json()
}

export async function deleteOverlay(reelId: string, overlayId: string): Promise<OverlaysAnswer> {
  const res = await fetch(`/api/reels/${reelId}/overlays/${overlayId}`, { method: 'DELETE' })
  if (!res.ok) throw await failure(res, 'delete overlay')
  return res.json()
}

/** Concatenated audio of the reel (one continuous WAV). `v` is a cache-busting
 *  token bumped when the reel's audio changes. `clipIds`, when given, scopes the
 *  audio to just those clips (a timeline page). */
export function reelAudioUrl(
  id: string,
  v?: number | string,
  clipIds?: string[],
): string {
  const params = new URLSearchParams()
  if (v != null) params.set('v', String(v))
  if (clipIds && clipIds.length) params.set('clips', clipIds.join(','))
  const qs = params.toString()
  return `/api/reels/${id}/audio${qs ? `?${qs}` : ''}`
}

/** Server-side waveform peaks (int8 min/max pairs @50/s) for the reel or a
 *  `clipIds` page subset — replaces downloading + decoding the WAV. `v` is the
 *  same cache-busting token as `reelAudioUrl`. */
export function reelPeaksUrl(
  id: string,
  v?: number | string,
  clipIds?: string[],
): string {
  const params = new URLSearchParams()
  if (v != null) params.set('v', String(v))
  if (clipIds && clipIds.length) params.set('clips', clipIds.join(','))
  const qs = params.toString()
  return `/api/reels/${id}/peaks${qs ? `?${qs}` : ''}`
}

export interface ReelPeaks {
  rate: number
  min: number[]
  max: number[]
}

export function videoUrl(id: string): string {
  return `/api/projects/${id}/video`
}

/** Lightweight playback proxy (falls back to the original until it's built). */
export function proxyUrl(id: string): string {
  return `/api/projects/${id}/proxy`
}

export function audioUrl(id: string): string {
  return `/api/projects/${id}/audio`
}

export function fcpxmlUrl(id: string): string {
  return `/api/projects/${id}/export/fcpxml`
}

/** Open a WebSocket to stream job progress. Returns a close function.
 *  `onClose` (optional) runs when the socket closes for any reason. */
export function watchJob<D = unknown>(
  jobId: string,
  onEvent: (e: JobEvent & { detail?: D }) => void,
  onClose?: () => void,
): () => void {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws'
  const ws = new WebSocket(`${proto}://${location.host}/ws/jobs/${jobId}`)
  ws.onmessage = (msg) => {
    try {
      onEvent(JSON.parse(msg.data))
    } catch {
      /* ignore malformed frames */
    }
  }
  if (onClose) ws.onclose = () => onClose()
  return () => {
    ws.onclose = null
    ws.close()
  }
}

// ---- Folder ingest + server-side processing (backend: ingest.py, pipeline.py) ----

async function postJson<T>(url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!res.ok) {
    let detail = `${res.status}`
    try {
      const d = (await res.json()).detail
      // FastAPI sends a string for our own errors, a list for validation ones
      if (d != null) detail = typeof d === 'string' ? d : JSON.stringify(d)
    } catch {
      /* keep the status */
    }
    throw new Error(detail)
  }
  return res.json()
}

/** The native folder chooser (macOS). `{path: null}` = cancelled;
 *  'unsupported' = no chooser on this system (ask for a path instead). */
export async function pickFolder(): Promise<{ path: string | null } | 'unsupported'> {
  const res = await fetch('/api/pick-folder', { method: 'POST' })
  if (res.status === 501) return 'unsupported'
  if (!res.ok) throw new Error(`folder chooser failed: ${res.status}`)
  return res.json()
}

export interface ScannedFile {
  path: string
  name: string // relative to the scanned folder
  size: number
  duration: number | null
  width: number | null
  height: number | null
  fps: number | null
  recorded_at: number // epoch seconds
  recorded_at_source: 'tag' | 'mtime' // camera's recording time, or the file date
  in_reel: boolean
}

export interface SkippedFile {
  path: string
  name: string
  reason: string
}

export interface FolderScan {
  path: string
  name: string // suggested video name (the folder's)
  recursive: boolean
  count: number
  total_duration: number
  files: ScannedFile[] // in recording order
  skipped: SkippedFile[] // video files that cannot be used, with the reason
  ignored: number // other files (sidecars, photos…)
}

export function scanFolder(
  path: string,
  opts: { recursive?: boolean; reelId?: string } = {},
): Promise<FolderScan> {
  return postJson('/api/folders/scan', {
    path,
    recursive: opts.recursive ?? false,
    reel_id: opts.reelId ?? null,
  })
}

export type ClipStage =
  | 'queued'
  | 'audio'
  | 'transcribing'
  | 'cutting'
  | 'done'
  | 'error'
  | 'skipped'

export interface ProcessClip {
  id: string
  name: string
  duration: number
  stage: ClipStage
  progress: number // within the stage, 0..1
  message: string
  error: string | null
  note: string | null // why it was skipped / what is left
  no_sound?: NoSound | null
  proxy: 'ready' | 'building' | 'none'
}

export interface ProcessStep {
  name: string
  label: string
  state: 'pending' | 'running' | 'done' | 'skipped' | 'error' | 'cancelled'
  progress: number
  message: string
  summary: string | null
  note: string | null
  error: string | null
}

export interface ProcessStatus {
  reel_id: string
  job_id: string | null
  state: 'idle' | 'running' | 'done' | 'cancelled' | 'error'
  cancel_requested: boolean
  progress: number
  message: string
  error: string | null
  options: {
    model_size: string
    language: string | null
    autoclean: boolean
    proofread: boolean
    subtitles: boolean
    use_llm: boolean
  } | null
  started_at: number | null
  finished_at: number | null
  counts: Record<ClipStage | 'total', number>
  clips: ProcessClip[]
  reel_steps: ProcessStep[]
  already_running?: boolean
}

export interface ProcessOptions {
  model_size?: string
  language?: string | null // null = auto-detect; leave out = the reel's last one
  autoclean?: boolean
  proofread?: boolean // Claude corrects the transcript before the clean-up (default on)
  subtitles?: boolean // build the subtitles at the end (default on)
  subtitle_languages?: string[] | null // e.g. ['tr', 'en']; leave out = the reel's own setting
}

export function startProcessing(reelId: string, opts: ProcessOptions = {}): Promise<ProcessStatus> {
  return postJson(`/api/reels/${reelId}/process`, opts)
}

export async function getProcessing(reelId: string): Promise<ProcessStatus> {
  const res = await fetch(`/api/reels/${reelId}/process`)
  if (!res.ok) throw new Error(`get processing failed: ${res.status}`)
  return res.json()
}

export function cancelProcessing(reelId: string): Promise<ProcessStatus> {
  return postJson(`/api/reels/${reelId}/process/cancel`)
}

export interface ReelFromFolderResult extends ReelDetail {
  added: number
  skipped: SkippedFile[]
  process: ProcessStatus | null
}

export function createReelFromFolder(
  path: string,
  opts: {
    name?: string
    recursive?: boolean
    autoclean?: boolean
    proofread?: boolean
    subtitles?: boolean
    subtitle_languages?: string[] | null // null or left out: the spoken language
    model_size?: string // left out: the server's default for this machine
    language?: string | null // null or left out: detected per clip
  } = {},
): Promise<ReelFromFolderResult> {
  return postJson('/api/reels/from-folder', {
    path,
    name: opts.name || null,
    recursive: opts.recursive ?? false,
    autoclean: opts.autoclean ?? true,
    proofread: opts.proofread ?? true,
    subtitles: opts.subtitles ?? true,
    subtitle_languages: opts.subtitle_languages ?? null,
    model_size: opts.model_size ?? null,
    language: opts.language ?? null,
  })
}

export interface AutocleanCounts {
  suggested: number
  applied: number
  rejected: number
  flagged: number
  total: number
}

/** The reel's stored clean-up result counts (null before the first clean-up). */
export async function getAutocleanCounts(reelId: string): Promise<AutocleanCounts | null> {
  const res = await fetch(`/api/reels/${reelId}/autoclean`)
  if (!res.ok) throw new Error(`get clean-up failed: ${res.status}`)
  const data = await res.json()
  return data?.result?.counts ?? null
}
