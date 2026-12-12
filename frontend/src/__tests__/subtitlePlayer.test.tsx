import { describe, expect, it } from 'vitest'
import { render, waitFor } from '@testing-library/react'
import { leavePlayhead, playheadLeft } from '../place'
import type { Plan } from '../review/planApi'
import { SubtitlePlayer } from '../subtitles/SubtitlePlayer'
import { plan } from './shortsFixtures'

function show(reelId: string, p: Plan, seq: number) {
  return (
    <SubtitlePlayer
      reelId={reelId}
      arrival={{ plan: p, replayKey: null, seq }}
      plan={p}
      reload={async () => null}
      frameW={1920}
      frameH={1080}
      cues={[]}
      tracks={[]}
      burnLang={null}
      onBurnLang={() => {}}
      onPlayer={() => {}}
      onPlaying={() => {}}
      onStep={() => {}}
    />
  )
}

const audio = () => document.querySelector('audio') as HTMLAudioElement

describe('the picture of the Subtitles screen', () => {
  it('starts where the video was left, and is left where it is', async () => {
    leavePlayhead('r1', 12.4) // (the Review screen)
    const view = render(show('r1', plan('t1'), 1))
    await waitFor(() => expect(audio().currentTime).toBe(12.4))
    audio().currentTime = 30.2 // a subtitle further on was looked at
    view.unmount()
    expect(playheadLeft('r1')).toBe(30.2)
  })

  it('starts a video that was never left at its beginning', async () => {
    leavePlayhead('another', 50)
    render(show('r1', plan('t1'), 1))
    await waitFor(() => expect(audio().getAttribute('src')).toBeTruthy())
    expect(audio().currentTime).toBe(0)
  })

  it('goes on from where it is when the edit changes, not from where the video was left', async () => {
    leavePlayhead('r1', 12.4)
    const view = render(show('r1', plan('t1'), 1))
    await waitFor(() => expect(audio().currentTime).toBe(12.4))
    audio().currentTime = 20
    view.rerender(show('r1', plan('t2'), 2)) // a cut was changed: another sound
    await waitFor(() => expect(audio().getAttribute('src')).toContain('v=t2'))
    expect(audio().currentTime).toBe(20)
  })
})
