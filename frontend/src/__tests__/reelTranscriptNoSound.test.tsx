import { describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import type { CutParams, ReelTranscript as ReelTranscriptData, TranscriptClip } from '../api'
import { ReelTranscript } from '../components/ReelTranscript'
import { EditHistory } from '../editHistory'

function clip(id: string, extra: Partial<TranscriptClip>): TranscriptClip {
  return {
    id,
    name: `${id}.mp4`,
    offset: 0,
    duration: 6,
    src_in: 0,
    fps: 25,
    transcribed: false,
    segments: [],
    silences: [],
    cuts: [],
    kept: [[0, 6]],
    ...extra,
  }
}

function data(clips: TranscriptClip[]): ReelTranscriptData {
  return {
    reel: { id: 'r1', name: 'r', clip_ids: clips.map((c) => c.id), default_cut_params: {} as CutParams, disabled_junctions: [] },
    clips,
  }
}

describe('ReelTranscript, a clip without sound', () => {
  it('says it is kept whole instead of "not transcribed yet"', () => {
    render(
      <ReelTranscript
        data={data([
          clip('broll', { transcribed: true, no_sound: 'no_track' }),
          clip('fresh', { offset: 6 }),
        ])}
        activeId={null}
        currentTime={0}
        onSeekClip={vi.fn()}
        onApplyEdit={vi.fn()}
        onSetHiddenWords={vi.fn()}
        onEditWord={vi.fn()}
        history={new EditHistory()}
      />,
    )
    const line = screen.getByText('No sound: kept whole')
    expect(line).toHaveClass('muted')
    expect(line.getAttribute('title')).toMatch(/nothing to transcribe/)
    // the clip that is simply not processed yet still says so, once
    expect(screen.getAllByText('not transcribed yet')).toHaveLength(1)
  })
})
