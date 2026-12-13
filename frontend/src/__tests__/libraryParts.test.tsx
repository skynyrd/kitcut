import { describe, it, expect, vi } from 'vitest'
import { act, fireEvent, render, screen } from '@testing-library/react'
import {
  fmtClock,
  fmtDuration,
  foldTag,
  originText,
  parseClock,
  splitTags,
  trimmedLength,
} from '../components/libraryFormat'
import { TrimBar } from '../components/TrimBar'
import { TagEditor } from '../components/TagEditor'
import { LibraryInspector } from '../components/LibraryInspector'
import { LibraryCard } from '../components/LibraryCard'
import type { AssetChanges, LibraryAsset } from '../api'

describe('library formatting', () => {
  it('writes lengths short', () => {
    expect(fmtDuration(3.24)).toBe('3.2s')
    expect(fmtDuration(12.4)).toBe('12s')
    expect(fmtDuration(65)).toBe('1:05')
    expect(fmtDuration(119.7)).toBe('2:00')
    expect(fmtDuration(null)).toBe('')
  })

  it('writes and reads clock times', () => {
    expect(fmtClock(4.25)).toBe('4.25')
    expect(fmtClock(65.5)).toBe('1:05.50')
    expect(parseClock('')).toBeNull()
    expect(parseClock('83')).toBe(83)
    expect(parseClock('1:23')).toBe(83)
    expect(parseClock('1,5')).toBe(1.5)
    expect(parseClock('1:02:03')).toBe(3723)
    expect(parseClock('abc')).toBeNaN()
    expect(parseClock('1:2:3:4')).toBeNaN()
  })

  it('reads tags the way people type them', () => {
    expect(splitTags(' cats, #funny ,, ##tr ')).toEqual(['cats', 'funny', 'tr'])
  })

  it('compares tags without case, Turkish i forms or accents', () => {
    expect(foldTag('IŞIK')).toBe(foldTag('ışık'))
    expect(foldTag('İYİ')).toBe('iyi')
    expect(foldTag('Şaka')).toBe('saka')
  })

  it('knows how long a trimmed asset plays and where it came from', () => {
    const a = { kind: 'video', duration: 10, trim_in: 2, trim_out: 5 } as LibraryAsset
    expect(trimmedLength(a)).toBe(3)
    expect(trimmedLength({ ...a, trim_out: null })).toBe(8)
    expect(trimmedLength({ ...a, kind: 'image' })).toBeNull()
    expect(originText({ ...a, origin: { type: 'link', url: 'https://x.test/v', title: 'Cat', path: null } })).toBe(
      'From “Cat”, https://x.test/v',
    )
    expect(originText({ ...a, origin: { type: 'folder', path: '/m/cats/a.mp4', url: null, title: null } })).toBe(
      'From the drop folder: /m/cats/a.mp4',
    )
    expect(originText(a)).toBe('Added by upload')
  })
})

describe('TrimBar', () => {
  function setup(start = 1, end = 3) {
    const onChange = vi.fn()
    const onCommit = vi.fn()
    render(<TrimBar duration={4} start={start} end={end} onChange={onChange} onCommit={onCommit} />)
    return { onChange, onCommit }
  }

  it('moves a handle with the arrow keys and keeps them apart', () => {
    const { onCommit } = setup()
    const inHandle = screen.getByRole('slider', { name: 'Start of the default trim' })
    const outHandle = screen.getByRole('slider', { name: 'End of the default trim' })
    fireEvent.keyDown(inHandle, { key: 'ArrowRight' })
    expect(onCommit).toHaveBeenLastCalledWith(1.1, 3)
    fireEvent.keyDown(outHandle, { key: 'ArrowLeft', shiftKey: true })
    expect(onCommit).toHaveBeenLastCalledWith(1, 2)
    fireEvent.keyDown(outHandle, { key: 'End' })
    expect(onCommit).toHaveBeenLastCalledWith(1, 4)
    fireEvent.keyDown(inHandle, { key: 'Home' })
    expect(onCommit).toHaveBeenLastCalledWith(0, 3)
  })

  it('never lets the start pass the end', () => {
    const { onCommit } = setup(2.95, 3)
    fireEvent.keyDown(screen.getByRole('slider', { name: 'Start of the default trim' }), { key: 'ArrowRight' })
    expect(onCommit).toHaveBeenLastCalledWith(2.9, 3)
  })

  it('keeps the arrow keys away from the timeline', () => {
    setup()
    const outside = vi.fn()
    window.addEventListener('keydown', outside)
    fireEvent.keyDown(screen.getByRole('slider', { name: 'Start of the default trim' }), { key: 'ArrowLeft' })
    window.removeEventListener('keydown', outside)
    expect(outside).not.toHaveBeenCalled()
  })
})

describe('TagEditor', () => {
  it('adds tags once (whatever the case) and removes them', () => {
    const onChange = vi.fn()
    render(<TagEditor tags={['Işık']} known={['cats']} onChange={onChange} />)
    const input = screen.getByRole('combobox', { name: 'Add a tag' })
    fireEvent.change(input, { target: { value: 'IŞIK, cats,' } })
    expect(onChange).toHaveBeenLastCalledWith(['Işık', 'cats'])
    fireEvent.click(screen.getByRole('button', { name: 'Remove tag Işık' }))
    expect(onChange).toHaveBeenLastCalledWith([])
  })
})

describe('LibraryInspector', () => {
  const asset = (over: Partial<LibraryAsset> = {}) =>
    ({
      id: 'a1', name: 'Bruh', kind: 'video', duration: 4, width: 320, height: 180, fps: 25, audio_rate: 48000,
      source_filename: 'source.mp4', created_at: 0, has_audio: true, tags: [], favorite: false, use_count: 0,
      last_used: null, trim_in: 0, trim_out: null, ...over,
    }) as LibraryAsset

  function setup() {
    const answers: ((ok: boolean) => void)[] = []
    const sent: AssetChanges[] = []
    const onChange = (c: AssetChanges) => {
      sent.push(c)
      return new Promise<boolean>((resolve) => answers.push(resolve))
    }
    const props = { knownTags: [], onChange, onInsert: vi.fn(), onDelete: vi.fn(), onClose: vi.fn() }
    const view = render(<LibraryInspector asset={asset()} {...props} />)
    const show = (a: LibraryAsset) => view.rerender(<LibraryInspector asset={a} {...props} />)
    return { answers, sent, show, end: screen.getByRole('slider', { name: 'End of the default trim' }) }
  }

  it('sends quick trim nudges one at a time, the latest position winning', async () => {
    const { answers, sent, show, end } = setup()
    fireEvent.keyDown(end, { key: 'ArrowLeft' }) // 3.9
    fireEvent.keyDown(end, { key: 'ArrowLeft' }) // 3.8
    fireEvent.keyDown(end, { key: 'ArrowLeft' }) // 3.7
    expect(sent).toEqual([{ trim_in: 0, trim_out: 3.9 }]) // one on its way, the rest wait
    expect(end).toHaveAttribute('aria-valuenow', '3.7')
    // the library hands the asset back as stored by the first nudge
    show(asset({ trim_out: 3.9 }))
    expect(end).toHaveAttribute('aria-valuenow', '3.7') // the handle does not jump back
    await act(async () => answers[0](true))
    expect(sent).toEqual([{ trim_in: 0, trim_out: 3.9 }, { trim_in: 0, trim_out: 3.7 }]) // the latest, not 3.8
    fireEvent.keyDown(end, { key: 'ArrowLeft' }) // 3.6, while 3.7 is on its way
    show(asset({ trim_out: 3.7 }))
    expect(end).toHaveAttribute('aria-valuenow', '3.6')
    await act(async () => answers[1](true))
    expect(sent).toHaveLength(3)
    await act(async () => answers[2](true))
    show(asset({ trim_out: 3.6 }))
    expect(sent[2]).toEqual({ trim_in: 0, trim_out: 3.6 })
    expect(end).toHaveAttribute('aria-valuenow', '3.6')
  })

  it('goes back to the stored trim when a change is refused', async () => {
    const { answers, end } = setup()
    fireEvent.keyDown(end, { key: 'ArrowLeft', shiftKey: true })
    expect(end).toHaveAttribute('aria-valuenow', '3')
    await act(async () => answers[0](false))
    expect(end).toHaveAttribute('aria-valuenow', '4')
  })

  it('follows the asset when its trim changes elsewhere', () => {
    const { show, end, sent } = setup()
    show(asset({ trim_in: 1, trim_out: 2.5 }))
    expect(end).toHaveAttribute('aria-valuenow', '2.5')
    expect(screen.getByRole('slider', { name: 'Start of the default trim' })).toHaveAttribute('aria-valuenow', '1')
    expect(sent).toEqual([])
  })
})

describe('LibraryCard', () => {
  const sound = {
    id: 'snd1', name: 'Vine boom', kind: 'audio', duration: 1.2, width: null, height: null, fps: null,
    audio_rate: 44100, source_filename: 'source.mp3', created_at: 0, has_audio: true, tags: [], favorite: false,
    use_count: 0, last_used: null, trim_in: 0, trim_out: null,
  } as LibraryAsset
  const card = () => (
    <ul>
      <LibraryCard
        asset={sound} selected={false} hovered={false} dragType="x"
        onSelect={vi.fn()} onHover={vi.fn()} onFavorite={vi.fn()} onInsert={vi.fn()} onDragEnd={vi.fn()}
      />
    </ul>
  )

  it('shows an icon for an asset without a thumbnail, and does not ask for it again', () => {
    const first = render(card())
    const img = first.container.querySelector('img.lib-thumb-media')
    expect(img).toHaveAttribute('src', '/api/library/snd1/thumb')
    fireEvent.error(img!) // the server has none: a sound without a cover
    expect(first.container.querySelector('img.lib-thumb-media')).toBeNull()
    expect(first.container.querySelector('.lib-thumb-icon')).toHaveTextContent('🔊')
    first.unmount()
    // the grid was filtered and the card comes back: straight to the icon
    const again = render(card())
    expect(again.container.querySelector('img.lib-thumb-media')).toBeNull()
    expect(again.container.querySelector('.lib-thumb-icon')).toHaveTextContent('🔊')
  })
})
