import { describe, it, expect, vi } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'
import { SilenceControls } from '../components/SilenceControls'
import { removedSummary } from '../cutStats'
import type { CutParams, CutStats } from '../api'

const params = (extra: Partial<CutParams> = {}): CutParams => ({
  mode: 'adaptive',
  vad_threshold: 0.5,
  speech_min_silence_ms: 400,
  pad_ms: 80,
  broll_min_ms: 2500,
  broll_keep_ms: 1500,
  keep_nonspeech: true,
  cut_dead_air: true,
  trim_edges: true,
  lead_in_ms: 300,
  lead_out_ms: 400,
  ...extra,
})

const stats = (by?: CutStats['removed_by_kind']): CutStats => ({
  n_cuts: 12,
  removed_words: 3,
  removed_s: 41.2,
  final_s: 100,
  original_s: 141.2,
  removed_by_kind: by,
})

function show(p: CutParams, s: CutStats | null = null) {
  const onChange = vi.fn()
  render(
    <SilenceControls params={p} stats={s} scope="all" onScopeChange={() => {}} onChange={onChange} />,
  )
  return onChange
}

const slider = (label: string) =>
  screen.getByText(label).closest('label')!.querySelector('input')! as HTMLInputElement

describe('what the removed time is made of', () => {
  it('names each kind that removed something, in a fixed order', () => {
    expect(
      removedSummary(
        stats({ manual: 2, words: 1.26, speech: 12.44, nonspeech: 0, dead_air: 20, head: 3.5, tail: 2 }),
      ),
    ).toBe('pauses 12.4s · dead air 20.0s · starts 3.5s · ends 2.0s · words 1.3s · by hand 2.0s')
  })

  it('leaves out what removed nothing, and says nothing without a breakdown', () => {
    expect(removedSummary(stats({ speech: 4, dead_air: 0.04 }))).toBe('pauses 4.0s')
    expect(removedSummary(stats({}))).toBe('')
    expect(removedSummary(stats())).toBe('')
    expect(removedSummary(null)).toBe('')
  })
})

describe('cut settings panel', () => {
  it('turns dead air cutting off and on', () => {
    const onChange = show(params())
    fireEvent.click(screen.getByLabelText('Cut long quiet gaps (dead air)'))
    expect(onChange).toHaveBeenCalledWith(params({ cut_dead_air: false }))
  })

  it('says what the b-roll choice keeps, with and without dead air cutting', () => {
    const onChange = show(params())
    fireEvent.click(screen.getByLabelText('Keep long gaps that have sound in them (b-roll)'))
    expect(onChange).toHaveBeenCalledWith(params({ keep_nonspeech: false }))
  })

  it('keeps every long gap when dead air cutting is off', () => {
    show(params({ cut_dead_air: false }))
    expect(screen.getByLabelText('Keep long gaps (b-roll)')).toBeChecked()
    expect(screen.queryByLabelText('Keep long gaps that have sound in them (b-roll)')).toBeNull()
  })

  it('trims the start and end of each video, with the time left before and after', () => {
    const onChange = show(params())
    expect(slider('Keep before the first word')).not.toBeDisabled()
    fireEvent.change(slider('Keep before the first word'), { target: { value: '500' } })
    expect(onChange).toHaveBeenLastCalledWith(params({ lead_in_ms: 500 }))
    fireEvent.change(slider('Keep after the last word'), { target: { value: '650' } })
    expect(onChange).toHaveBeenLastCalledWith(params({ lead_out_ms: 650 }))
    fireEvent.click(screen.getByLabelText('Cut what comes before the first word and after the last'))
    expect(onChange).toHaveBeenLastCalledWith(params({ trim_edges: false }))
  })

  it('greys out the lead-in and lead-out while trimming is off', () => {
    show(params({ trim_edges: false }))
    expect(slider('Keep before the first word')).toBeDisabled()
    expect(slider('Keep after the last word')).toBeDisabled()
  })

  it('offers the trimming in uniform mode too, but no long-gap choices', () => {
    show(params({ mode: 'uniform' }))
    expect(screen.getByLabelText('Cut what comes before the first word and after the last')).toBeChecked()
    expect(screen.queryByLabelText('Cut long quiet gaps (dead air)')).toBeNull()
  })

  it('shows what the removed time is made of', () => {
    show(params(), stats({ speech: 12.4, dead_air: 20, head: 3.5 }))
    expect(screen.getByText('Removed: pauses 12.4s · dead air 20.0s · starts 3.5s')).toBeInTheDocument()
  })

  it('shows no breakdown when the server sent none', () => {
    show(params(), stats())
    expect(screen.queryByText(/^Removed:/)).toBeNull()
  })
})
