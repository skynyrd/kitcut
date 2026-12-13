import { StrictMode, useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { render } from '@testing-library/react'
import { releaseMedia, releaseOnUnmount, useMediaRef } from '../media'
import { ReviewPlayer } from '../review/player'

// jsdom plays nothing: stand in for the two calls that empty an element
let load: ReturnType<typeof vi.spyOn>
beforeEach(() => {
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
  load = vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => {})
})
afterEach(() => {
  vi.restoreAllMocks()
})

const settle = () => new Promise<void>((resolve) => queueMicrotask(resolve))

describe('letting go of a download', () => {
  it('empties the element', () => {
    const v = document.createElement('video')
    v.src = '/api/projects/a/proxy'
    releaseMedia(v)
    expect(v.hasAttribute('src')).toBe(false)
    expect(load).toHaveBeenCalledTimes(1)
    releaseMedia(null) // nothing to do, and no error
  })

  it('happens when the element leaves the page, not while it is only checked', async () => {
    // StrictMode takes every ref away once and gives it back: the video keeps its source
    const { container, unmount } = render(
      <StrictMode>
        <video ref={releaseOnUnmount} src="/clip.mp4" />
      </StrictMode>,
    )
    await settle()
    const v = container.querySelector('video')!
    expect(v.getAttribute('src')).toBe('/clip.mp4')
    expect(load).not.toHaveBeenCalled()
    unmount()
    await settle()
    expect(v.hasAttribute('src')).toBe(false)
    expect(load).toHaveBeenCalledTimes(1)
  })

  it('keeps the element in the ref of the component and empties the one that was replaced', async () => {
    const seen: { current: HTMLVideoElement | null }[] = []
    function Player({ clip }: { clip: string }) {
      const ref = useRef<HTMLVideoElement | null>(null)
      seen[0] = ref
      const set = useMediaRef(ref)
      return <video key={clip} ref={set} src={`/${clip}.mp4`} />
    }
    const { container, rerender, unmount } = render(<Player clip="a" />)
    const first = container.querySelector('video')!
    expect(seen[0].current).toBe(first)

    rerender(<Player clip="a" />) // the same clip again: nothing is let go of
    await settle()
    expect(first.getAttribute('src')).toBe('/a.mp4')

    rerender(<Player clip="b" />)
    await settle()
    const second = container.querySelector('video')!
    expect(second).not.toBe(first)
    expect(seen[0].current).toBe(second)
    expect(first.hasAttribute('src')).toBe(false)
    expect(second.getAttribute('src')).toBe('/b.mp4')

    unmount()
    await settle()
    expect(seen[0].current).toBeNull()
    expect(second.hasAttribute('src')).toBe(false)
  })

  it('is done by the preview player when its screen is left', () => {
    const stage = document.createElement('div')
    const audio = document.createElement('audio')
    const a = document.createElement('video')
    const b = document.createElement('video')
    const player = new ReviewPlayer(stage, audio, [a, b])
    audio.src = '/api/reels/r/plan/audio?q=full'
    a.src = '/api/projects/a/proxy'
    b.src = '/api/projects/b/proxy'
    player.dispose()
    for (const el of [audio, a, b]) expect(el.hasAttribute('src')).toBe(false)
    expect(load).toHaveBeenCalledTimes(3)
  })
})
