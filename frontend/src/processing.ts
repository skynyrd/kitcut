// Pure helpers for the folder import dialog and the processing panel (no
// React, no fetch), so they can be unit-tested on their own.

import type {
  AutocleanCounts,
  ClipStage,
  FolderScan,
  NoSound,
  ProcessClip,
  ProcessStatus,
  ProcessStep,
} from './api'

export const ACTIVE_STAGES: ClipStage[] = ['audio', 'transcribing', 'cutting']
const FINAL_STAGES: ClipStage[] = ['done', 'error', 'skipped']

export function isRunning(s: ProcessStatus | null | undefined): boolean {
  return !!s && s.state === 'running'
}

/** "2:05", "1:02:03"; "—" when unknown. */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return '—'
  const total = Math.round(seconds)
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = total % 60
  const ss = String(s).padStart(2, '0')
  return h ? `${h}:${String(m).padStart(2, '0')}:${ss}` : `${m}:${ss}`
}

export function formatBytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`
  if (bytes >= 1e6) return `${Math.round(bytes / 1e6)} MB`
  return `${Math.max(1, Math.round(bytes / 1e3))} KB`
}

/** "6 clips · 12:04 total" */
export function scanSummary(scan: Pick<FolderScan, 'count' | 'total_duration'>): string {
  const clips = scan.count === 1 ? '1 clip' : `${scan.count} clips`
  return `${clips} · ${formatDuration(scan.total_duration)} total`
}

/** Whether the order shown came (partly) from file dates rather than the
 *  camera's recording time — worth a hint, since copies can reset those. */
export function orderFromFileDates(scan: Pick<FolderScan, 'files'>): boolean {
  return scan.files.some((f) => f.recorded_at_source === 'mtime')
}

/** What a clip silent by nature is, wherever a clip's state is named. */
export const NO_SOUND_LABEL = 'No sound: kept whole'

/** The longer word on it, for a tooltip. */
export function noSoundHint(kind: NoSound | null | undefined): string | undefined {
  if (!kind) return undefined
  const what = kind === 'no_track' ? 'This video has no sound.' : 'The sound of this video is silent from start to end.'
  return `${what} There is nothing to transcribe and no pause to cut, so it stays whole unless you cut it by hand.`
}

/** What the clip is doing, for one line in the panel / sidebar. */
export function stageLabel(c: Pick<ProcessClip, 'stage' | 'progress' | 'note' | 'no_sound'>): string {
  switch (c.stage) {
    case 'queued':
      return 'waiting'
    case 'audio':
      return 'reading audio'
    case 'transcribing':
      return c.progress > 0 ? `transcribing ${Math.round(c.progress * 100)}%` : 'transcribing'
    case 'cutting':
      return 'cutting silences'
    case 'done':
      return c.no_sound ? NO_SOUND_LABEL : 'ready'
    case 'error':
      return 'failed'
    case 'skipped':
      return c.note ?? 'skipped'
  }
}

/** Clips the sidebar should show as part of the run: every clip of a running
 *  run that is not finished yet (so "Stop" stays up between two clips). */
export function busyClipIds(s: ProcessStatus | null | undefined): string[] {
  if (!isRunning(s)) return []
  return s!.clips.filter((c) => !FINAL_STAGES.includes(c.stage)).map((c) => c.id)
}

/** Sidebar status text per clip while a run is on. */
export function stageTextById(s: ProcessStatus | null | undefined): Record<string, string> {
  const out: Record<string, string> = {}
  if (!isRunning(s)) return out
  for (const c of s!.clips) if (!FINAL_STAGES.includes(c.stage)) out[c.id] = stageLabel(c)
  return out
}

/** Clips that became ready between two statuses (the editor reloads them). */
export function newlyReady(prev: ProcessStatus | null, next: ProcessStatus): string[] {
  const before = new Set(
    (prev?.job_id === next.job_id ? prev?.clips ?? [] : [])
      .filter((c) => c.stage === 'done')
      .map((c) => c.id),
  )
  return next.clips.filter((c) => c.stage === 'done' && !before.has(c.id)).map((c) => c.id)
}

/** The run just ended (done, cancelled, failed). */
export function justFinished(prev: ProcessStatus | null, next: ProcessStatus): boolean {
  return !!prev && prev.job_id === next.job_id && prev.state === 'running' && next.state !== 'running'
}

/** "23 removed, 4 to check" from the stored clean-up counts. */
export function cleanupLine(counts: AutocleanCounts | null | undefined): string | null {
  if (!counts) return null
  if (!counts.applied && !counts.suggested) return 'nothing to remove'
  return `${counts.applied} removed, ${counts.suggested} to check`
}

/** What a reel-wide step (proofreading, clean-up, subtitles) did or is
 *  doing. `done` stands in for the run's own summary when given (the
 *  clean-up's stored counts: the user may have reviewed since). */
export function stepLine(st: ProcessStep, done?: string | null): string {
  switch (st.state) {
    case 'pending':
      return 'waiting'
    case 'running':
      return st.message || 'running…'
    case 'done':
      return done ?? st.summary ?? 'done'
    case 'skipped':
      return `skipped (${st.message})`
    case 'cancelled':
      return 'not run (cancelled)'
    case 'error':
      return `failed: ${st.error}`
  }
}

/** Which subtitles a new video gets: the spoken language only (the
 *  default), fixed languages, or none. Remembered across visits. */
export type SubtitleChoice = 'spoken' | 'tr' | 'tr+en' | 'en' | 'none'
const SUBTITLE_CHOICES: SubtitleChoice[] = ['spoken', 'tr', 'tr+en', 'en', 'none']
export const SUBTITLE_CHOICE_KEY = 'kitcut.subtitles'

export function storedSubtitleChoice(): SubtitleChoice {
  try {
    const value = localStorage.getItem(SUBTITLE_CHOICE_KEY) as SubtitleChoice | null
    return value && SUBTITLE_CHOICES.includes(value) ? value : 'spoken'
  } catch {
    return 'spoken'
  }
}

export function rememberSubtitleChoice(choice: SubtitleChoice): void {
  try {
    localStorage.setItem(SUBTITLE_CHOICE_KEY, choice)
  } catch {
    /* private mode: just not remembered */
  }
}

/** The choice as the dialog shows it: "the spoken language only" is that
 *  language once one is chosen. */
export function shownSubtitleChoice(choice: SubtitleChoice, language: string): SubtitleChoice {
  if (choice !== 'spoken') return choice
  return language === 'tr' || language === 'en' ? language : 'spoken'
}

/** The choice as the server takes it. */
export function subtitleRequest(choice: SubtitleChoice): {
  subtitles: boolean
  subtitle_languages: string[] | null
} {
  switch (choice) {
    case 'none':
      return { subtitles: false, subtitle_languages: null }
    case 'spoken':
      return { subtitles: true, subtitle_languages: null }
    case 'tr+en':
      return { subtitles: true, subtitle_languages: ['tr', 'en'] }
    default:
      return { subtitles: true, subtitle_languages: [choice] }
  }
}

/** One line about the run as a whole. */
export function runHeadline(s: ProcessStatus): string {
  const total = s.counts.total ?? s.clips.length
  const ready = s.clips.filter(
    (c) => c.stage === 'done' || (c.stage === 'skipped' && c.note === 'already processed'),
  ).length
  switch (s.state) {
    case 'running':
      return s.cancel_requested ? 'Stopping after the current step…' : `${ready} of ${total} clips ready`
    case 'done':
      return `Done: ${ready} of ${total} clips ready`
    case 'cancelled':
      return `Stopped: ${ready} of ${total} clips ready`
    case 'error':
      return `Stopped by an error: ${s.error ?? 'unknown'}`
    default:
      return ''
  }
}
