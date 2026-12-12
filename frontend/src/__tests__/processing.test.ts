import { describe, expect, it } from 'vitest'
import type { ClipStage, ProcessClip, ProcessStatus } from '../api'
import {
  busyClipIds,
  cleanupLine,
  formatBytes,
  formatDuration,
  justFinished,
  newlyReady,
  NO_SOUND_LABEL,
  noSoundHint,
  orderFromFileDates,
  runHeadline,
  scanSummary,
  stageLabel,
  stageTextById,
} from '../processing'

function clip(id: string, stage: ClipStage, extra: Partial<ProcessClip> = {}): ProcessClip {
  return {
    id,
    name: `${id}.mov`,
    duration: 60,
    stage,
    progress: 0,
    message: '',
    error: null,
    note: null,
    proxy: 'none',
    ...extra,
  }
}

function status(clips: ProcessClip[], extra: Partial<ProcessStatus> = {}): ProcessStatus {
  return {
    reel_id: 'r1',
    job_id: 'j1',
    state: 'running',
    cancel_requested: false,
    progress: 0,
    message: '',
    error: null,
    options: { model_size: 'small', language: null, autoclean: true },
    started_at: 0,
    finished_at: null,
    counts: {
      queued: 0,
      audio: 0,
      transcribing: 0,
      cutting: 0,
      done: 0,
      error: 0,
      skipped: 0,
      total: clips.length,
    },
    clips,
    reel_steps: [],
    ...extra,
  }
}

describe('formatting', () => {
  it('formats durations', () => {
    expect(formatDuration(0)).toBe('0:00')
    expect(formatDuration(125)).toBe('2:05')
    expect(formatDuration(3723)).toBe('1:02:03')
    expect(formatDuration(59.6)).toBe('1:00')
    expect(formatDuration(null)).toBe('—')
    expect(formatDuration(NaN)).toBe('—')
  })

  it('formats sizes', () => {
    expect(formatBytes(512)).toBe('1 KB')
    expect(formatBytes(40_000_000)).toBe('40 MB')
    expect(formatBytes(2_340_000_000)).toBe('2.3 GB')
  })

  it('summarises a scan', () => {
    expect(scanSummary({ count: 6, total_duration: 724 })).toBe('6 clips · 12:04 total')
    expect(scanSummary({ count: 1, total_duration: 5 })).toBe('1 clip · 0:05 total')
  })

  it('notices when the order came from file dates', () => {
    const f = { recorded_at_source: 'tag' as const }
    expect(orderFromFileDates({ files: [f, f] as never })).toBe(false)
    expect(
      orderFromFileDates({ files: [f, { recorded_at_source: 'mtime' }] as never }),
    ).toBe(true)
  })
})

describe('stages', () => {
  it('labels each stage', () => {
    expect(stageLabel(clip('a', 'queued'))).toBe('waiting')
    expect(stageLabel(clip('a', 'audio'))).toBe('reading audio')
    expect(stageLabel(clip('a', 'transcribing'))).toBe('transcribing')
    expect(stageLabel(clip('a', 'transcribing', { progress: 0.42 }))).toBe('transcribing 42%')
    expect(stageLabel(clip('a', 'cutting'))).toBe('cutting silences')
    expect(stageLabel(clip('a', 'done'))).toBe('ready')
    expect(stageLabel(clip('a', 'error'))).toBe('failed')
    expect(stageLabel(clip('a', 'skipped', { note: 'already processed' }))).toBe(
      'already processed',
    )
  })

  it('names a finished clip without sound plainly', () => {
    expect(stageLabel(clip('a', 'done', { no_sound: 'no_track' }))).toBe('No sound: kept whole')
    expect(stageLabel(clip('a', 'done', { no_sound: 'silent_track' }))).toBe(NO_SOUND_LABEL)
    expect(stageLabel(clip('a', 'done', { no_sound: null }))).toBe('ready')
    expect(noSoundHint('no_track')).toMatch(/^This video has no sound\./)
    expect(noSoundHint('silent_track')).toMatch(/^The sound of this video is silent from start to end\./)
    expect(noSoundHint(null)).toBeUndefined()
  })

  it('treats unfinished clips of a running run as busy', () => {
    const s = status([
      clip('a', 'done'),
      clip('b', 'transcribing'),
      clip('c', 'queued'),
      clip('d', 'error'),
      clip('e', 'skipped'),
    ])
    expect(busyClipIds(s)).toEqual(['b', 'c'])
    expect(stageTextById(s)).toEqual({ b: 'transcribing', c: 'waiting' })
    // nothing is busy once the run has ended, whatever the clips say
    expect(busyClipIds({ ...s, state: 'cancelled' })).toEqual([])
    expect(stageTextById({ ...s, state: 'done' })).toEqual({})
    expect(busyClipIds(null)).toEqual([])
  })

  it('finds clips that just became ready', () => {
    const before = status([clip('a', 'done'), clip('b', 'cutting'), clip('c', 'queued')])
    const after = status([clip('a', 'done'), clip('b', 'done'), clip('c', 'audio')])
    expect(newlyReady(before, after)).toEqual(['b'])
    expect(newlyReady(after, after)).toEqual([])
    // a new run: everything done in it is new
    expect(newlyReady(before, { ...after, job_id: 'j2' })).toEqual(['a', 'b'])
    expect(newlyReady(null, after)).toEqual(['a', 'b'])
  })

  it('knows when the run just ended', () => {
    const running = status([clip('a', 'done')])
    expect(justFinished(running, { ...running, state: 'done' })).toBe(true)
    expect(justFinished(running, { ...running, state: 'cancelled' })).toBe(true)
    expect(justFinished(running, running)).toBe(false)
    expect(justFinished(null, { ...running, state: 'done' })).toBe(false)
    // a different run that ended is not "this run just ended"
    expect(justFinished(running, { ...running, job_id: 'j2', state: 'done' })).toBe(false)
  })
})

describe('headlines', () => {
  it('reports the clean-up counts', () => {
    expect(cleanupLine(null)).toBeNull()
    expect(cleanupLine({ suggested: 4, applied: 23, rejected: 0, flagged: 1, total: 27 })).toBe(
      '23 removed, 4 to check',
    )
    expect(cleanupLine({ suggested: 0, applied: 0, rejected: 0, flagged: 0, total: 0 })).toBe(
      'nothing to remove',
    )
  })

  it('counts ready clips, already-processed ones included', () => {
    const clips = [
      clip('a', 'done'),
      clip('b', 'skipped', { note: 'already processed' }),
      clip('c', 'skipped', { note: 'library clip, nothing to transcribe' }),
      clip('d', 'transcribing'),
    ]
    expect(runHeadline(status(clips))).toBe('2 of 4 clips ready')
    expect(runHeadline(status(clips, { cancel_requested: true }))).toBe(
      'Stopping after the current step…',
    )
    expect(runHeadline(status(clips, { state: 'done' }))).toBe('Done: 2 of 4 clips ready')
    expect(runHeadline(status(clips, { state: 'cancelled' }))).toBe('Stopped: 2 of 4 clips ready')
    expect(runHeadline(status(clips, { state: 'error', error: 'boom' }))).toBe(
      'Stopped by an error: boom',
    )
  })
})
