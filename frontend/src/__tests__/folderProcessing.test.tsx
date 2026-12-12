import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import type { ClipStage, FolderScan, ProcessClip, ProcessStatus } from '../api'
import { FolderImportDialog } from '../components/FolderImportDialog'
import { ProcessingPanel } from '../components/ProcessingPanel'
import { useReelProcessing } from '../useReelProcessing'

function clip(id: string, stage: ClipStage, extra: Partial<ProcessClip> = {}): ProcessClip {
  return {
    id,
    name: `${id}.mov`,
    duration: 65,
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
    progress: 0.5,
    message: 'transcribing b.mov',
    error: null,
    options: { model_size: 'small', language: null, autoclean: true, proofread: true, subtitles: true, use_llm: true },
    started_at: 0,
    finished_at: null,
    counts: { queued: 0, audio: 0, transcribing: 0, cutting: 0, done: 0, error: 0, skipped: 0, total: clips.length },
    clips,
    reel_steps: [
      {
        name: 'autoclean',
        label: 'Clean-up',
        state: 'pending',
        progress: 0,
        message: '',
        summary: null,
        note: null,
        error: null,
      },
    ],
    ...extra,
  }
}

function json(body: unknown, init: { status?: number } = {}) {
  return Promise.resolve(
    new Response(JSON.stringify(body), {
      status: init.status ?? 200,
      headers: { 'Content-Type': 'application/json' },
    }),
  )
}

// a WebSocket stand-in the tests can push events through
class FakeSocket {
  static all: FakeSocket[] = []
  url: string
  onmessage: ((m: { data: string }) => void) | null = null
  onclose: (() => void) | null = null
  closed = false
  constructor(url: string) {
    this.url = url
    FakeSocket.all.push(this)
  }
  send(detail: ProcessStatus) {
    this.onmessage?.({ data: JSON.stringify({ state: detail.state, detail }) })
  }
  close() {
    this.closed = true
  }
  drop() {
    this.onclose?.()
  }
}

let fetchMock: ReturnType<typeof vi.fn>

beforeEach(() => {
  localStorage.clear()
  fetchMock = vi.fn()
  vi.stubGlobal('fetch', fetchMock)
  FakeSocket.all = []
  vi.stubGlobal('WebSocket', FakeSocket)
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe('ProcessingPanel', () => {
  const noop = () => {}

  it('shows nothing before a run', () => {
    const { container } = render(
      <ProcessingPanel status={status([], { state: 'idle' })} cleanup={null} onCancel={noop} onRetry={noop} />,
    )
    expect(container).toBeEmptyDOMElement()
  })

  it('shows progress, each clip stage and cancel while running', () => {
    const onCancel = vi.fn()
    render(
      <ProcessingPanel
        status={status([clip('a', 'done'), clip('b', 'transcribing', { progress: 0.3 }), clip('c', 'queued')])}
        cleanup={null}
        onCancel={onCancel}
        onRetry={noop}
      />,
    )
    expect(screen.getByText('1 of 3 clips ready')).toBeInTheDocument()
    expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '50')
    expect(screen.getByText('ready')).toBeInTheDocument()
    expect(screen.getByText('transcribing 30%')).toBeInTheDocument()
    expect(screen.getByText('waiting')).toBeInTheDocument()
    fireEvent.click(screen.getByText('Cancel'))
    expect(onCancel).toHaveBeenCalled()
  })

  it('names a clip without sound as kept whole, without error styling', () => {
    const { container } = render(
      <ProcessingPanel
        status={status([clip('a', 'done', { no_sound: 'no_track' }), clip('b', 'transcribing', { progress: 0.3 })])}
        cleanup={null}
        onCancel={noop}
        onRetry={noop}
      />,
    )
    const stage = screen.getByText('No sound: kept whole')
    expect(stage.closest('li')).toHaveClass('st-done')
    expect(stage.closest('li')?.getAttribute('title')).toMatch(/nothing to transcribe/)
    expect(container.querySelector('.proc-errors')).toBeNull()
    expect(screen.queryByText('failed')).toBeNull()
  })

  it('lists failures with a retry, and the clean-up line, once finished', () => {
    const onRetry = vi.fn()
    const s = status(
      [clip('a', 'done'), clip('b', 'error', { error: 'source missing: reconnect the drive (/Volumes/SSD/b.mov)' })],
      { state: 'done', progress: 1 },
    )
    s.reel_steps[0] = { ...s.reel_steps[0], state: 'done', summary: '3 removed, 1 to check' }
    render(
      <ProcessingPanel
        status={s}
        cleanup={{ suggested: 4, applied: 23, rejected: 0, flagged: 0, total: 27 }}
        onCancel={noop}
        onRetry={onRetry}
      />,
    )
    expect(screen.getByText(/reconnect the drive/)).toBeInTheDocument()
    fireEvent.click(screen.getByText('Retry the failed clip'))
    expect(onRetry).toHaveBeenCalled()
    // the stored counts win over the run's own summary (the user may have reviewed since)
    expect(screen.getByText(/23 removed, 4 to check/)).toBeInTheDocument()
    expect(screen.queryByText('Cancel')).toBeNull()
    expect(screen.queryByText('ready')).toBeNull() // the per-clip list is only shown while running
  })

  it('says plainly when the clean-up ran without Claude', () => {
    const s = status([clip('a', 'done')], { state: 'done' })
    s.reel_steps[0] = {
      ...s.reel_steps[0],
      state: 'done',
      summary: '2 removed, 0 to check',
      note: 'Claude was not used, so only the built-in list of filler sounds and repeated words was checked. Reason: Claude is turned off.',
    }
    render(<ProcessingPanel status={s} cleanup={null} onCancel={noop} onRetry={noop} />)
    expect(screen.getByText(/2 removed, 0 to check/)).toBeInTheDocument()
    expect(screen.getByText(/Claude was not used/)).toBeInTheDocument()
  })

  it('shows every step after the clips: what it did, why it was skipped, what failed', () => {
    const step = (name: string, label: string, extra: Partial<ProcessStatus['reel_steps'][0]>) => ({
      name,
      label,
      state: 'pending' as const,
      progress: 0,
      message: '',
      summary: null,
      note: null,
      error: null,
      ...extra,
    })
    const s = status([clip('a', 'done')], {
      reel_steps: [
        step('proofread', 'Proofreading', {
          state: 'done',
          summary: '12 corrected, 3 to check, 2 unclear to listen to',
          note: 'Clip 2 was not read: Claude did not answer.',
        }),
        step('autoclean', 'Clean-up', { state: 'skipped', message: 'turned off' }),
        step('subtitles', 'Subtitles', { state: 'running', message: 'translating into English' }),
        step('later', 'Later', {}),
      ],
    })
    const { rerender } = render(<ProcessingPanel status={s} cleanup={null} onCancel={noop} onRetry={noop} />)
    expect(screen.getByText('Proofreading:')).toBeInTheDocument()
    expect(screen.getByText(/12 corrected, 3 to check, 2 unclear to listen to/)).toBeInTheDocument()
    expect(screen.getByText(/Clip 2 was not read/)).toBeInTheDocument()
    expect(screen.getByText(/skipped \(turned off\)/)).toBeInTheDocument()
    expect(screen.getByText(/translating into English/)).toBeInTheDocument()
    expect(screen.queryByText('Later:')).toBeNull() // not started yet
    const after = {
      ...s,
      state: 'done' as const,
      reel_steps: [
        step('proofread', 'Proofreading', { state: 'skipped', message: 'it needs Claude: Claude Code is not installed' }),
        step('autoclean', 'Clean-up', { state: 'cancelled' }),
        step('subtitles', 'Subtitles', { state: 'error', error: 'the cuts of this video cannot be planned' }),
      ],
    }
    rerender(<ProcessingPanel status={after} cleanup={null} onCancel={noop} onRetry={noop} />)
    expect(screen.getByText(/skipped \(it needs Claude: Claude Code is not installed\)/)).toBeInTheDocument()
    expect(screen.getByText(/not run \(cancelled\)/)).toBeInTheDocument()
    expect(screen.getByText(/failed: the cuts of this video cannot be planned/)).toBeInTheDocument()
    rerender(
      <ProcessingPanel
        status={{
          ...after,
          reel_steps: [step('subtitles', 'Subtitles', { state: 'done', summary: 'Turkish, English: 312 subtitles' })],
        }}
        cleanup={{ suggested: 4, applied: 23, rejected: 0, flagged: 0, total: 27 }}
        onCancel={noop}
        onRetry={noop}
      />,
    )
    // the clean-up's stored counts belong to the clean-up only
    expect(screen.getByText(/Turkish, English: 312 subtitles/)).toBeInTheDocument()
    expect(screen.queryByText(/23 removed/)).toBeNull()
  })
})

describe('FolderImportDialog', () => {
  const dialogDefaults = {
    model: 'small',
    language: 'auto',
    onLanguage: () => {},
    onClose: () => {},
    onCreated: () => {},
  }

  const scan: FolderScan = {
    path: '/footage/shoot',
    name: 'shoot',
    recursive: false,
    count: 2,
    total_duration: 125,
    files: [
      {
        path: '/footage/shoot/C0002.MP4',
        name: 'C0002.MP4',
        size: 40_000_000,
        duration: 60,
        width: 1280,
        height: 720,
        fps: 25,
        recorded_at: 1_700_000_000,
        recorded_at_source: 'tag',
        in_reel: false,
      },
      {
        path: '/footage/shoot/C0001.MP4',
        name: 'C0001.MP4',
        size: 41_000_000,
        duration: 65,
        width: 1280,
        height: 720,
        fps: 25,
        recorded_at: 1_700_000_100,
        recorded_at_source: 'mtime',
        in_reel: false,
      },
    ],
    skipped: [{ path: '/footage/shoot/broken.mov', name: 'broken.mov', reason: 'not readable as video: moov atom not found' }],
    ignored: 1,
  }

  it('falls back to a path field off macOS, scans, and starts the reel', async () => {
    const onCreated = vi.fn()
    fetchMock.mockImplementation((url: string, init?: RequestInit) => {
      if (url === '/api/pick-folder') return json({ detail: 'only on macOS' }, { status: 501 })
      if (url === '/api/folders/scan') return json(scan)
      if (url === '/api/reels/from-folder') {
        return json({ reel: { id: 'r9' }, clips: [], added: 2, skipped: [], process: null, body: init?.body })
      }
      return json({}, { status: 404 })
    })
    const onLanguage = vi.fn()
    const { rerender } = render(
      <FolderImportDialog
        model="large-v3-turbo"
        language="auto"
        onLanguage={onLanguage}
        onClose={() => {}}
        onCreated={onCreated}
      />,
    )

    const input = await screen.findByLabelText('folder path')
    expect(screen.queryByText('Choose…')).toBeNull() // no native chooser here
    fireEvent.change(input, { target: { value: '  /footage/shoot ' } })
    fireEvent.click(screen.getByText('Scan'))

    expect(await screen.findByText('2 clips · 2:05 total')).toBeInTheDocument()
    expect(screen.getByText('(some by file date)')).toBeInTheDocument()
    const names = screen.getAllByText(/C000\d\.MP4/).map((n) => n.textContent)
    expect(names).toEqual(['C0002.MP4', 'C0001.MP4']) // the server's recording order
    expect(screen.getByText('1 file left out')).toBeInTheDocument()
    expect(screen.getByText(/moov atom not found/)).toBeInTheDocument()

    const scanCall = fetchMock.mock.calls.find((c) => c[0] === '/api/folders/scan')!
    expect(JSON.parse(scanCall[1].body)).toMatchObject({ path: '/footage/shoot' })

    fireEvent.click(screen.getByLabelText(/Clean up retakes/)) // turn clean-up off
    // the language is the editor's (it remembers it): the choice goes up, the value comes back down
    fireEvent.change(screen.getByLabelText(/Spoken language/), { target: { value: 'tr' } })
    expect(onLanguage).toHaveBeenCalledWith('tr')
    rerender(
      <FolderImportDialog
        model="large-v3-turbo"
        language="tr"
        onLanguage={onLanguage}
        onClose={() => {}}
        onCreated={onCreated}
      />,
    )
    fireEvent.click(screen.getByText('Start'))
    await waitFor(() => expect(onCreated).toHaveBeenCalled())
    const startCall = fetchMock.mock.calls.find((c) => c[0] === '/api/reels/from-folder')!
    expect(JSON.parse(startCall[1].body)).toMatchObject({
      path: '/footage/shoot',
      name: 'shoot',
      autoclean: false,
      proofread: true,
      subtitles: true,
      subtitle_languages: null, // the spoken language
      model_size: 'large-v3-turbo',
      language: 'tr',
    })
  })

  it('proofreads and builds the subtitles of the spoken language unless told otherwise, and remembers the choice', async () => {
    fetchMock.mockImplementation((url: string) => {
      if (url === '/api/pick-folder') return json({ path: '/footage/shoot' })
      if (url === '/api/folders/scan') return json(scan)
      if (url === '/api/reels/from-folder') return json({ reel: { id: 'r9' }, clips: [], added: 2, skipped: [], process: null })
      return json({}, { status: 404 })
    })
    const starts = () =>
      fetchMock.mock.calls.filter((c) => c[0] === '/api/reels/from-folder').map((c) => JSON.parse(c[1].body))
    const onCreated = vi.fn()

    // the spoken language is set: the default shows it
    const first = render(<FolderImportDialog {...dialogDefaults} language="tr" onCreated={onCreated} />)
    const subtitles = (await screen.findByLabelText(/Subtitles/)) as HTMLSelectElement
    expect(subtitles.value).toBe('tr')
    expect(screen.getByLabelText(/Proofread the transcript/)).toBeChecked()
    fireEvent.click(screen.getByLabelText(/Proofread the transcript/))
    fireEvent.change(subtitles, { target: { value: 'tr+en' } })
    fireEvent.click(screen.getByText('Start'))
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1))
    expect(starts()[0]).toMatchObject({ proofread: false, subtitles: true, subtitle_languages: ['tr', 'en'] })
    first.unmount()

    // the next video gets the same subtitles; proofreading is on again
    const second = render(<FolderImportDialog {...dialogDefaults} onCreated={onCreated} />)
    expect(((await screen.findByLabelText(/Subtitles/)) as HTMLSelectElement).value).toBe('tr+en')
    expect(screen.getByLabelText(/Proofread the transcript/)).toBeChecked()
    fireEvent.change(screen.getByLabelText(/Subtitles/), { target: { value: 'none' } })
    fireEvent.click(screen.getByText('Start'))
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(2))
    expect(starts()[1]).toMatchObject({ proofread: true, subtitles: false, subtitle_languages: null })
    second.unmount()

    // back to the spoken language, detected per clip
    localStorage.clear()
    render(<FolderImportDialog {...dialogDefaults} onCreated={onCreated} />)
    const shown = (await screen.findByLabelText(/Subtitles/)) as HTMLSelectElement
    expect(shown.value).toBe('spoken')
    fireEvent.click(screen.getByText('Start'))
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(3))
    expect(starts()[2]).toMatchObject({ subtitles: true, subtitle_languages: null })
  })

  it('leaves the language to be detected per clip when none is chosen', async () => {
    fetchMock.mockImplementation((url: string) => {
      if (url === '/api/pick-folder') return json({ path: '/footage/shoot' })
      if (url === '/api/folders/scan') return json(scan)
      if (url === '/api/reels/from-folder') return json({ reel: { id: 'r9' }, clips: [], added: 2, skipped: [], process: null })
      return json({}, { status: 404 })
    })
    const onCreated = vi.fn()
    render(<FolderImportDialog {...dialogDefaults} onCreated={onCreated} />)
    fireEvent.click(await screen.findByText('Start'))
    await waitFor(() => expect(onCreated).toHaveBeenCalled())
    const startCall = fetchMock.mock.calls.find((c) => c[0] === '/api/reels/from-folder')!
    expect(JSON.parse(startCall[1].body)).toMatchObject({ model_size: 'small', language: null })
  })

  it('uses the native chooser when there is one, and shows scan errors', async () => {
    fetchMock.mockImplementation((url: string) => {
      if (url === '/api/pick-folder') return json({ path: '/nope' })
      if (url === '/api/folders/scan') return json({ detail: 'folder not found: /nope' }, { status: 404 })
      return json({}, { status: 404 })
    })
    render(<FolderImportDialog {...dialogDefaults} />)
    expect(await screen.findByText('folder not found: /nope')).toBeInTheDocument()
    expect(screen.getByText('Choose…')).toBeInTheDocument()
    expect(screen.getByText('Start')).toBeDisabled()
  })

  it('closes when the chooser is cancelled before anything was picked', async () => {
    const onClose = vi.fn()
    fetchMock.mockImplementation(() => json({ path: null }))
    render(<FolderImportDialog {...dialogDefaults} onClose={onClose} />)
    await waitFor(() => expect(onClose).toHaveBeenCalled())
  })
})

describe('useReelProcessing', () => {
  it('picks up a run already going on the server and reports clips as they become ready', async () => {
    const running = status([clip('a', 'transcribing'), clip('b', 'queued')])
    fetchMock.mockImplementation((url: string) => {
      if (url === '/api/reels/r1/process') return json(running)
      if (url === '/api/reels/r1/autoclean') return json({ result: { counts: { suggested: 1, applied: 5, rejected: 0, flagged: 0, total: 6 } } })
      return json({}, { status: 404 })
    })
    const onReady = vi.fn()
    const { result } = renderHook(() => useReelProcessing('r1', onReady, () => {}))

    await waitFor(() => expect(result.current.status?.state).toBe('running'))
    expect(FakeSocket.all).toHaveLength(1)
    expect(FakeSocket.all[0].url).toMatch(/\/ws\/jobs\/j1$/)

    act(() => FakeSocket.all[0].send(status([clip('a', 'done'), clip('b', 'transcribing')])))
    await waitFor(() => expect(onReady).toHaveBeenCalledWith(['a'], false))

    act(() => FakeSocket.all[0].send(status([clip('a', 'done'), clip('b', 'done')], { state: 'done' })))
    await waitFor(() => expect(onReady).toHaveBeenCalledWith(['b'], true))
    await waitFor(() => expect(result.current.cleanup?.applied).toBe(5))
  })

  it('re-reads the state when the socket drops mid-run (server restart, sleep)', async () => {
    let calls = 0
    fetchMock.mockImplementation((url: string) => {
      if (url === '/api/reels/r1/process') {
        calls += 1
        return json(calls === 1 ? status([clip('a', 'queued')]) : status([clip('a', 'done')], { state: 'done' }))
      }
      return json({ result: null })
    })
    const onReady = vi.fn()
    const { result } = renderHook(() => useReelProcessing('r1', onReady, () => {}))
    await waitFor(() => expect(FakeSocket.all).toHaveLength(1))

    act(() => FakeSocket.all[0].drop())
    await waitFor(() => expect(result.current.status?.state).toBe('done'), { timeout: 3000 })
    await waitFor(() => expect(onReady).toHaveBeenCalledWith(['a'], true))
  })

  it('starts and cancels through the server, and forgets the old reel on switch', async () => {
    fetchMock.mockImplementation((url: string, init?: RequestInit) => {
      if (url === '/api/reels/r1/process' && init?.method === 'POST') return json(status([clip('a', 'queued')]))
      if (url === '/api/reels/r1/process/cancel') return json(status([clip('a', 'queued')], { cancel_requested: true }))
      if (url.endsWith('/process')) return json(status([], { state: 'idle', job_id: null, reel_id: url.split('/')[3] }))
      return json({ result: null })
    })
    const { result, rerender } = renderHook(({ id }) => useReelProcessing(id, () => {}, () => {}), {
      initialProps: { id: 'r1' as string | null },
    })
    await waitFor(() => expect(result.current.status?.state).toBe('idle'))

    await act(() => result.current.start({ model_size: 'small', language: null }))
    const startCall = fetchMock.mock.calls.find((c) => c[0] === '/api/reels/r1/process' && c[1]?.method === 'POST')!
    expect(JSON.parse(startCall[1].body)).toEqual({ model_size: 'small', language: null })
    expect(result.current.status?.state).toBe('running')

    await act(() => result.current.cancel())
    expect(result.current.status?.cancel_requested).toBe(true)

    rerender({ id: 'r2' })
    expect(FakeSocket.all[0].closed).toBe(true)
    await waitFor(() => expect(result.current.status?.reel_id).toBe('r2'))
  })
})
