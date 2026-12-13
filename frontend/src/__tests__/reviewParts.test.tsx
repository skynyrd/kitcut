import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { CutList } from '../review/CutList'
import { CutFixer } from '../review/CutFixer'
import { ExportPanel } from '../review/ExportPanel'
import type { PlanSeam, SeamAdjust } from '../review/planApi'

function seam(key: string, at: number, extra: Partial<PlanSeam> = {}): PlanSeam {
  return {
    index: 0,
    key,
    kind: 'pause',
    left_piece: 0,
    left_clip: 'A001.mov',
    right_clip: 'A001.mov',
    at,
    cut_at: at,
    pause: 0.32,
    target_pause: 0.3,
    xfade: 0.02,
    removed_s: 0.5,
    score: 1,
    review: false,
    flags: [],
    left_text: 'words before the cut',
    right_text: 'words after it',
    removed_text: null,
    adjust: null,
    ...extra,
  }
}

const NO_ADJUST: SeamAdjust = { pause: null, left_frames: 0, right_frames: 0, breaths: null }

type Route = (url: string, init?: RequestInit) => Response | undefined | Promise<Response | undefined>

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

/** fetch answered by the routes, in order; every call is recorded. */
function stubFetch(...routes: Route[]) {
  const calls: { url: string; method: string; body: unknown }[] = []
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    calls.push({ url, method: init?.method ?? 'GET', body: init?.body ? JSON.parse(String(init.body)) : undefined })
    for (const r of routes) {
      const res = await r(url, init)
      if (res) return res
    }
    return json({ detail: `no route for ${url}` }, 404)
  })
  vi.stubGlobal('fetch', fn)
  return calls
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('the cut list', () => {
  const many = Array.from({ length: 2000 }, (_, i) =>
    seam(`k${i}`, i * 2, { review: i % 7 === 0, removed_text: i % 3 === 0 ? 'uh' : null }),
  )
  const props = {
    cuts: many,
    total: 2000,
    toCheck: 285,
    filter: 'all' as const,
    checked: new Set(['k7']),
    selectedKey: null,
    currentKey: null,
    numberOf: (k: string) => Number(k.slice(1)) + 1,
    clipName: (id: string) => `“${id}”`,
  }

  it('draws only the rows in view of thousands, and says how many are left to check', () => {
    const { container } = render(<CutList {...props} onFilter={vi.fn()} onSelect={vi.fn()} onToggleChecked={vi.fn()} />)
    const rows = container.querySelectorAll('.rv-cut')
    expect(rows.length).toBeGreaterThan(5)
    expect(rows.length).toBeLessThan(40)
    expect(screen.getByText('285 to check')).toBeInTheDocument()
    expect(screen.getByText('2000')).toBeInTheDocument()
    // the first row: its number, the words on both sides of the cut, what was removed
    const first = container.querySelector('[data-key="k0"]') as HTMLElement
    expect(within(first).getByText('1')).toBeInTheDocument()
    expect(within(first).getByText('uh').tagName).toBe('S')
    expect(within(first).getByText('500 ms removed')).toBeInTheDocument()
    expect(within(first).getByText('pause 320 ms')).toBeInTheDocument()
    expect(first.className).toContain('to-check')
    const checkedRow = container.querySelector('[data-key="k7"]') as HTMLElement
    expect(within(checkedRow).getByText('checked')).toBeInTheDocument()
    expect(checkedRow.className).not.toContain('to-check')
  })

  it('draws the rows further down once scrolled there, and offers to follow the playhead again', () => {
    const { container } = render(<CutList {...props} onFilter={vi.fn()} onSelect={vi.fn()} onToggleChecked={vi.fn()} />)
    const box = container.querySelector('.rv-cuts-scroll') as HTMLElement
    box.scrollTop = 84 * 1500
    fireEvent.scroll(box)
    expect(container.querySelector('[data-key="k1500"]')).not.toBeNull()
    expect(container.querySelector('[data-key="k0"]')).toBeNull()
    expect(screen.getByText('Follow the playhead')).toBeInTheDocument()
  })

  it('follows the playhead so that its cut is in the part of the list on screen', () => {
    // the list is 600 px tall, but starts 400 px down a 768 px window: 368 px show
    const height = vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(600)
    const rect = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({ top: 400 } as DOMRect)
    vi.stubGlobal('innerHeight', 768)
    try {
      const { container, rerender } = render(
        <CutList {...props} onFilter={vi.fn()} onSelect={vi.fn()} onToggleChecked={vi.fn()} />,
      )
      const box = container.querySelector('.rv-cuts-scroll') as HTMLElement
      rerender(<CutList {...props} currentKey="k10" onFilter={vi.fn()} onSelect={vi.fn()} onToggleChecked={vi.fn()} />)
      expect(box.scrollTop).toBe(10 * 84 + 84 - 368)
      // earlier again: its row at the top
      rerender(<CutList {...props} currentKey="k2" onFilter={vi.fn()} onSelect={vi.fn()} onToggleChecked={vi.fn()} />)
      expect(box.scrollTop).toBe(2 * 84)
      expect(screen.queryByText('Follow the playhead')).toBeNull()
    } finally {
      height.mockRestore()
      rect.mockRestore()
    }
  })

  it('selects, filters and marks cuts checked', () => {
    const onFilter = vi.fn()
    const onSelect = vi.fn()
    const onToggle = vi.fn()
    const { container } = render(
      <CutList {...props} onFilter={onFilter} onSelect={onSelect} onToggleChecked={onToggle} />,
    )
    fireEvent.click(screen.getByRole('button', { name: 'To check' }))
    expect(onFilter).toHaveBeenCalledWith('check')
    fireEvent.click(container.querySelector('[data-key="k2"]')!)
    expect(onSelect).toHaveBeenCalledWith('k2')
    fireEvent.click(screen.getByLabelText('Cut 1 checked'))
    expect(onToggle).toHaveBeenCalledWith('k0')
    expect(onSelect).toHaveBeenCalledTimes(1) // ticking the box does not select the cut
  })

  it('names the clips at a join between two clips, and says when nothing is left to check', () => {
    const join = seam('j', 4, { kind: 'junction', left_text: null, right_text: null, left_clip: 'A', right_clip: 'B' })
    render(
      <CutList
        {...props}
        cuts={[join]}
        total={1}
        toCheck={0}
        onFilter={vi.fn()}
        onSelect={vi.fn()}
        onToggleChecked={vi.fn()}
      />,
    )
    expect(screen.getByText(/“A”/)).toHaveTextContent('“A” → “B”')
    expect(screen.getByText('nothing to check')).toBeInTheDocument()
  })
})

describe('fixing a cut', () => {
  function fixer(adjust: SeamAdjust, extra: Partial<PlanSeam> = {}) {
    const onChange = vi.fn()
    const onReplay = vi.fn()
    const onToggle = vi.fn()
    render(
      <CutFixer
        reelId="r1"
        seam={seam('d6:100-200', 3, { flags: ['short_pause', 'tight'], ...extra })}
        n={3}
        total={10}
        adjust={adjust}
        frameS={1001 / 30000}
        wholeBreaths="remove"
        clipName={(id) => `“${id}”`}
        checked={false}
        busy={false}
        onChange={onChange}
        onReplay={onReplay}
        onToggleChecked={onToggle}
      />,
    )
    return { onChange, onReplay, onToggle }
  }

  it('changes the pause by one frame from the one the cut has, and moves the ends by one frame', () => {
    const { onChange } = fixer(NO_ADJUST)
    expect(screen.getByTestId('pause-value')).toHaveTextContent('320 ms automatic')
    fireEvent.click(screen.getByRole('button', { name: '− 1 frame' }))
    expect(onChange).toHaveBeenLastCalledWith({ pause: 0.287 }, expect.any(String))
    fireEvent.click(screen.getByRole('button', { name: '+ 1 frame' }))
    expect(onChange).toHaveBeenLastCalledWith({ pause: 0.353 }, expect.any(String))
    const [leftLater, rightLater] = screen.getAllByRole('button', { name: '1 frame ▶' })
    const [leftEarlier, rightEarlier] = screen.getAllByRole('button', { name: '◀ 1 frame' })
    fireEvent.click(leftLater)
    expect(onChange).toHaveBeenLastCalledWith({ left_frames: 1 }, expect.any(String))
    fireEvent.click(leftEarlier)
    expect(onChange).toHaveBeenLastCalledWith({ left_frames: -1 }, expect.any(String))
    fireEvent.click(rightLater)
    expect(onChange).toHaveBeenLastCalledWith({ right_frames: 1 }, expect.any(String))
    fireEvent.click(rightEarlier)
    expect(onChange).toHaveBeenLastCalledWith({ right_frames: -1 }, expect.any(String))
    fireEvent.click(screen.getByRole('button', { name: 'Keep' }))
    expect(onChange).toHaveBeenLastCalledWith({ breaths: 'keep' }, expect.any(String))
    // nothing changed yet: nothing to go back from
    expect(screen.getByRole('button', { name: 'Automatic' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Back to automatic' })).toBeDisabled()
    expect(screen.getByText('Pause shorter than usual')).toBeInTheDocument()
  })

  it('shows a changed cut and goes back to automatic', () => {
    const asked: SeamAdjust = { pause: 0.5, left_frames: 2, right_frames: -1, breaths: 'keep' }
    const { onChange } = fixer(asked, { pause: 0.6, adjust: asked })
    // the pause the cut has (the asked one and the 3 frames its ends moved apart), not the asked one
    expect(screen.getByTestId('pause-value')).toHaveTextContent('600 ms set')
    expect(screen.queryByTestId('pause-limit')).toBeNull()
    expect(screen.getByTestId('left-value')).toHaveTextContent('later by 2 frames (67 ms)')
    expect(screen.getByTestId('right-value')).toHaveTextContent('earlier by 1 frame (33 ms)')
    expect(screen.getByRole('button', { name: 'Keep' })).toHaveClass('active')
    fireEvent.click(screen.getAllByRole('button', { name: '1 frame ▶' })[0])
    expect(onChange).toHaveBeenLastCalledWith({ left_frames: 3 }, expect.any(String))
    fireEvent.click(screen.getByRole('button', { name: 'Automatic' }))
    expect(onChange).toHaveBeenLastCalledWith({ pause: null }, expect.any(String))
    fireEvent.click(screen.getByRole('button', { name: 'Back to automatic' }))
    expect(onChange).toHaveBeenLastCalledWith('reset', expect.any(String))
  })

  it('steps a set pause from the one the cut has, the moved ends staying on top', () => {
    const asked: SeamAdjust = { pause: 0.5, left_frames: 2, right_frames: -1, breaths: null }
    const { onChange } = fixer(asked, { pause: 0.6, adjust: asked })
    fireEvent.click(screen.getByRole('button', { name: '+ 1 frame' }))
    expect(onChange).toHaveBeenLastCalledWith({ pause: 0.533 }, expect.any(String))
    fireEvent.click(screen.getByRole('button', { name: '− 1 frame' }))
    expect(onChange).toHaveBeenLastCalledWith({ pause: 0.467 }, expect.any(String))
  })

  it('says when the cut cannot have the pause asked for, which way and why', () => {
    const asked: SeamAdjust = { pause: 0.52, left_frames: 0, right_frames: 0, breaths: null }
    fixer(asked, {
      pause: 0.44,
      adjust: asked,
      flags: ['adjusted', 'pause_limited'],
      pause_limit: { way: 'longer', pause: 0.44, asked: 0.52, why: { left: 'breath', right: 'words' } },
    })
    expect(screen.getByTestId('pause-value')).toHaveTextContent('440 ms set')
    expect(screen.getByTestId('pause-limit')).toHaveTextContent(
      'No more quiet next to these words: the pause cannot get longer. In the way: before the cut, a breath that is left out',
    )
    expect(screen.getByText('Pause cannot be as asked')).toBeInTheDocument()
  })

  it('plays the cut again and marks it checked', () => {
    const { onReplay, onToggle } = fixer(NO_ADJUST)
    fireEvent.click(screen.getByRole('button', { name: /Hear it again/ }))
    expect(onReplay).toHaveBeenCalled()
    fireEvent.click(screen.getByLabelText(/Checked/))
    expect(onToggle).toHaveBeenCalled()
  })

  it('says why the cut is where it is when asked', async () => {
    const calls = stubFetch((url) =>
      url.includes('/plan/seams/explain')
        ? json({
            key: 'd6:100-200',
            kind: 'pause',
            hints: { wA: { text: ' işini.', start: 30.6, end: 31.0 }, wB: { text: ' konu', start: 31.8, end: 32.2 }, removed: [] },
            cls: 'sentence',
            target: 0.75,
            chosen: { pause: 0.74 },
            score: 0.42,
          })
        : undefined,
    )
    fixer(NO_ADJUST)
    const details = screen.getByText('Why is the cut here?').closest('details')!
    details.open = true
    fireEvent(details, new Event('toggle'))
    expect(await screen.findByText('Pause it aimed for: 750 ms.')).toBeInTheDocument()
    expect(screen.getByText('The planner treats it as a pause between two sentences.')).toBeInTheDocument()
    expect(screen.getByText('How sure it is: 42%.')).toBeInTheDocument()
    expect(calls[0].url).toBe('/api/reels/r1/plan/seams/explain?key=d6%3A100-200')
    // no step in the voice was marked: nothing is said about its level
    expect(screen.queryByText(/The voice is about/)).not.toBeInTheDocument()
  })

  it('says which way and how much the voice steps at a cut marked for it', async () => {
    const answer = (level: object, parts: object) =>
      stubFetch((url) => (url.includes('/plan/seams/explain') ? json({ key: 'd6:100-200', kind: 'pause', score: 0.7, score_parts: parts, level }) : undefined))
    const open = () => {
      const details = screen.getByText('Why is the cut here?').closest('details')!
      details.open = true
      fireEvent(details, new Event('toggle'))
    }
    answer({ before: -27.6, after: -18.2, speech_s: [1.4, 1.1] }, { level_jump: 0.83 })
    fixer(NO_ADJUST)
    open()
    expect(await screen.findByText('The voice is about 9 dB louder after the cut than before it.')).toBeInTheDocument()
    cleanup()
    answer({ before: -20, after: -32.4, speech_s: [1.4, 1.1] }, { level_jump: 0.68 })
    fixer(NO_ADJUST)
    open()
    expect(await screen.findByText('The voice is about 12 dB softer after the cut than before it.')).toBeInTheDocument()
    cleanup()
    // measured, but no step marked (and a side with too little speech): nothing said
    answer({ before: -27.6, after: null, speech_s: [1.4, null] }, {})
    fixer(NO_ADJUST)
    open()
    expect(await screen.findByText('How sure it is: 70%.')).toBeInTheDocument()
    expect(screen.queryByText(/The voice is about/)).not.toBeInTheDocument()
  })
})

describe('the export panel', () => {
  const result = {
    folder: '/exports/Reel',
    fcpxml: '/exports/Reel/Reel.fcpxml',
    soundtrack: '/exports/Reel/Reel sound.wav',
    sound: 'rendered',
    transitions: true,
    duration: 241.5,
    cuts: 30,
    peak_db: -3,
    clipped: 0,
    warnings: [{ code: 'gap', message: 'One clip is shorter than its sound.' }],
    tag: 'tag1',
  }

  it('exports with the chosen options, shows the progress, the files and opens the folder', async () => {
    let polls = 0
    const calls = stubFetch(
      (url, init) => (url === '/api/reels/r1/export/final-cut' && init?.method === 'POST' ? json({ job_id: 'j1' }) : undefined),
      (url) => {
        if (url !== '/api/reels/r1/export') return undefined
        polls++
        if (polls === 1) return json({ job: null, folder: '/exports' })
        if (polls === 2) return json({ job: { id: 'j1', kind: 'export', state: 'running', progress: 0.4, message: 'writing the sound', error: null, result: null }, folder: '/exports' })
        return json({ job: { id: 'j1', kind: 'export', state: 'done', progress: 1, message: '', error: null, result }, folder: '/exports' })
      },
      (url) => (url === '/api/reveal' ? json({ opened: false, path: '/exports/Reel/Reel.fcpxml' }) : undefined),
    )
    render(<ExportPanel reelId="r1" planTag="tag1" blocked={null} />)
    expect(await screen.findByText('Into /exports')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Clips’ own sound' }))
    fireEvent.click(screen.getByLabelText('Short dissolves between clips'))
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Export to Final Cut' }))
    })
    const post = calls.find((c) => c.method === 'POST')!
    expect(post.body).toEqual({ sound: 'clips', transitions: false, subtitles: 'auto' })
    expect(await screen.findByText('40% writing the sound')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Exporting…' })).toBeDisabled()
    expect(await screen.findByText('Done.', {}, { timeout: 3000 })).toBeInTheDocument()
    expect(screen.getByText('Reel.fcpxml')).toBeInTheDocument()
    expect(screen.getByText('Reel sound.wav')).toBeInTheDocument()
    expect(screen.getByText('One clip is shorter than its sound.')).toBeInTheDocument()
    await act(async () => {
      fireEvent.click(screen.getAllByRole('button', { name: 'Show in Finder' })[0])
    })
    expect(calls.find((c) => c.url === '/api/reveal')!.body).toEqual({ path: '/exports/Reel/Reel.fcpxml' })
    expect(await screen.findByText(/The file manager could not be opened here/)).toBeInTheDocument()
  })

  it('says in the server’s words why an export failed or could not start', async () => {
    stubFetch(
      (url, init) =>
        url.endsWith('/export/final-cut') && init?.method === 'POST'
          ? json({ detail: 'there is nothing to export: the video has no clips, or everything is cut' }, 409)
          : undefined,
      (url) =>
        url === '/api/reels/r1/export'
          ? json({ job: { id: 'j0', kind: 'export', state: 'error', progress: 0.2, message: '', error: '“A001.mov” has no source file', result: null }, folder: '/exports' })
          : undefined,
    )
    render(<ExportPanel reelId="r1" planTag="tag1" blocked={null} />)
    expect(await screen.findByText('The export failed: “A001.mov” has no source file')).toBeInTheDocument()
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Export to Final Cut' }))
    })
    await waitFor(() =>
      expect(screen.getByText('there is nothing to export: the video has no clips, or everything is cut')).toBeInTheDocument(),
    )
  })

  const rendered = {
    folder: '/exports/Reel',
    video: '/exports/Reel/Reel.mp4',
    subtitles: [
      { lang: 'tr', name: 'Turkish', path: '/exports/Reel/Reel.tr.srt' },
      { lang: 'en', name: 'English', path: '/exports/Reel/Reel.en.srt' },
    ],
    burned_subtitles: 'en',
    quality: 'good',
    codec: 'hevc',
    duration: 754.2,
    frames: 18855,
    width: 3840,
    height: 2160,
    fps: 25,
    size_bytes: 1_234_000_000,
    encoder: 'libx265',
    elapsed: 312.4,
    cuts: 96,
    overlays: 2,
    peak_db: -1.2,
    clipped: 3,
    warnings: [{ code: 'overlay_left_out', message: '“Bruh” is not in the video: its file is missing' }],
    tag: 'tag1',
  }
  const tracks = {
    tr: { lang: 'tr', name: 'Turkish', cues: [{ id: 'c1', text: 'Merhaba' }] },
    en: { lang: 'en', name: 'English', cues: [{ id: 'c1', text: 'Hello' }] },
    de: { lang: 'de', name: 'German', cues: [] },
    fr: { lang: 'fr', name: 'French', cues: [{ id: 'c1', text: '' }] }, // nothing translated yet
  }

  it('asks for the titles of the Final Cut project in the chosen subtitle language, or for none', async () => {
    let done = false
    const calls = stubFetch(
      (url, init) => {
        if (url !== '/api/reels/r1/export/final-cut' || init?.method !== 'POST') return undefined
        done = true
        return json({ job_id: 'j1' })
      },
      (url) => (url === '/api/reels/r1/subtitles' ? json({ tracks }) : undefined),
      (url) =>
        url === '/api/reels/r1/export'
          ? json({
              job: done
                ? {
                    id: 'j1',
                    kind: 'export',
                    state: 'done',
                    progress: 1,
                    message: '',
                    error: null,
                    result: { ...result, titles: { from: 'subtitles', lang: 'en', name: 'English', count: 212 } },
                  }
                : null,
              folder: '/exports',
            })
          : undefined,
    )
    render(<ExportPanel reelId="r1" planTag="tag1" blocked={null} />)
    const titles = await screen.findByLabelText('Titles')
    // the languages with text; the first one unless another is chosen
    await waitFor(() =>
      expect(within(titles).getAllByRole('option').map((o) => o.textContent)).toEqual([
        'Turkish subtitles',
        'English subtitles',
        'None',
      ]),
    )
    expect((titles as HTMLSelectElement).value).toBe('tr')
    fireEvent.change(titles, { target: { value: 'en' } })
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Export to Final Cut' }))
    })
    expect(calls.find((c) => c.method === 'POST')!.body).toEqual({ sound: 'rendered', transitions: true, subtitles: 'en' })
    expect(await screen.findByText('212 titles from the English subtitles.', {}, { timeout: 3000 })).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('Titles'), { target: { value: '' } })
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Export to Final Cut' }))
    })
    expect(calls.filter((c) => c.method === 'POST')[1].body).toEqual({ sound: 'rendered', transitions: true, subtitles: null })
  })

  it('offers the transcript as titles while no subtitles are built', async () => {
    const calls = stubFetch(
      (url, init) => (url === '/api/reels/r1/export/final-cut' && init?.method === 'POST' ? json({ job_id: 'j1' }) : undefined),
      (url) => (url === '/api/reels/r1/subtitles' ? json({ tracks: {} }) : undefined),
      (url) =>
        url === '/api/reels/r1/export'
          ? json({
              job: {
                id: 'j0',
                kind: 'export',
                state: 'done',
                progress: 1,
                message: '',
                error: null,
                result: { ...result, titles: { from: 'transcript', lang: 'tr', name: 'Turkish', count: 1 } },
              },
              folder: '/exports',
            })
          : undefined,
    )
    render(<ExportPanel reelId="r1" planTag="tag1" blocked={null} />)
    const titles = await screen.findByLabelText('Titles')
    expect(within(titles).getAllByRole('option').map((o) => o.textContent)).toEqual([
      'The transcript as recognised (no subtitles are built)',
      'None',
    ])
    expect(await screen.findByText('1 title from the transcript as recognised (no subtitles are built).')).toBeInTheDocument()
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Export to Final Cut' }))
    })
    expect(calls.find((c) => c.method === 'POST')!.body).toEqual({ sound: 'rendered', transitions: true, subtitles: 'auto' })
  })

  it('renders the video with the chosen quality, format and subtitles, and can be stopped', async () => {
    let polls = 0
    let stopped = false
    const calls = stubFetch(
      (url, init) => (url === '/api/reels/r1/export/video' && init?.method === 'POST' ? json({ job_id: 'v1' }) : undefined),
      (url, init) => {
        if (url !== '/api/jobs/v1/cancel' || init?.method !== 'POST') return undefined
        stopped = true
        return json({ ok: true })
      },
      (url) => (url === '/api/reels/r1/subtitles' ? json({ tracks }) : undefined),
      (url) => {
        if (url !== '/api/reels/r1/export') return undefined
        polls++
        const job = (extra: object) => ({ id: 'v1', kind: 'render', progress: 0.25, message: 'frame 4,700 of 18,855', error: null, result: null, ...extra })
        if (polls === 1) return json({ job: null, video: null, folder: '/exports' })
        if (stopped) return json({ job: null, video: job({ state: 'error', error: 'the render was stopped', cancelled: true }), folder: '/exports' })
        return json({ job: null, video: job({ state: 'running' }), folder: '/exports' })
      },
    )
    render(<ExportPanel reelId="r1" planTag="tag1" blocked={null} />)
    expect(await screen.findByText('Into /exports')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Video file' }))
    // the languages that have subtitles are offered, not the empty track
    const burn = await screen.findByLabelText('Subtitles in the picture')
    await waitFor(() => expect(within(burn).getAllByRole('option').map((o) => o.textContent)).toEqual([
      'None (only as files next to the video)',
      'Turkish',
      'English',
    ]))
    fireEvent.change(burn, { target: { value: 'tr' } })
    fireEvent.click(screen.getByRole('button', { name: 'Good' }))
    fireEvent.click(screen.getByRole('button', { name: 'HEVC' }))
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Render the video' }))
    })
    expect(calls.find((c) => c.url.endsWith('/export/video'))!.body).toEqual({ quality: 'good', codec: 'hevc', burn_subtitles: 'tr' })
    expect(await screen.findByText('25% frame 4,700 of 18,855')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Rendering…' })).toBeDisabled()
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Stop' }))
    })
    expect(calls.some((c) => c.url === '/api/jobs/v1/cancel')).toBe(true)
    expect(await screen.findByText('Stopped. Nothing was written.')).toBeInTheDocument()
    expect(screen.queryByText(/failed/)).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Render the video' })).toBeEnabled()
  })

  it('does not ask for subtitles in a language the video no longer has', async () => {
    let now: Record<string, unknown> = tracks
    const calls = stubFetch(
      (url, init) => (url === '/api/reels/r1/export/video' && init?.method === 'POST' ? json({ job_id: 'v1' }) : undefined),
      (url) => (url === '/api/reels/r1/subtitles' ? json({ tracks: now }) : undefined),
      (url) => (url === '/api/reels/r1/export' ? json({ job: null, video: null, folder: '/exports' }) : undefined),
    )
    render(<ExportPanel reelId="r1" planTag="tag1" blocked={null} />)
    fireEvent.click(await screen.findByRole('button', { name: 'Video file' }))
    const burn = await screen.findByLabelText('Subtitles in the picture')
    await waitFor(() => expect(within(burn).getAllByRole('option')).toHaveLength(3))
    fireEvent.change(burn, { target: { value: 'en' } })
    // the subtitles are built again without English while the other kind is open
    now = { tr: tracks.tr }
    fireEvent.click(screen.getByRole('button', { name: 'Final Cut' }))
    fireEvent.click(screen.getByRole('button', { name: 'Video file' }))
    await waitFor(() => expect(within(screen.getByLabelText('Subtitles in the picture')).getAllByRole('option')).toHaveLength(2))
    expect((screen.getByLabelText('Subtitles in the picture') as HTMLSelectElement).value).toBe('')
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Render the video' }))
    })
    expect(calls.find((c) => c.url.endsWith('/export/video'))!.body).toEqual({ quality: 'high', codec: 'h264', burn_subtitles: null })
  })

  it('shows what a finished render made, next to a Final Cut export of its own', async () => {
    const calls = stubFetch(
      (url) => (url === '/api/reels/r1/subtitles' ? json({ tracks: {} }) : undefined),
      (url) =>
        url === '/api/reels/r1/export'
          ? json({
              job: { id: 'j1', kind: 'export', state: 'done', progress: 1, message: '', error: null, result },
              video: { id: 'v1', kind: 'render', state: 'done', progress: 1, message: '', error: null, result: rendered },
              folder: '/exports',
            })
          : undefined,
      (url) => (url === '/api/reveal' ? json({ opened: true, path: '/exports/Reel/Reel.mp4' }) : undefined),
    )
    render(<ExportPanel reelId="r1" planTag="tag1" blocked={null} />)
    // the Final Cut export's own result first
    expect(await screen.findByText('Reel.fcpxml')).toBeInTheDocument()
    expect(screen.queryByText('Reel.mp4')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Video file' }))
    expect(await screen.findByText('Reel.mp4')).toBeInTheDocument()
    expect(screen.queryByText('Reel.fcpxml')).not.toBeInTheDocument()
    expect(screen.getByText('12:34.2 long, 3840×2160 at 25 fps, 1.23 GB, 96 cuts, 2 overlays.')).toBeInTheDocument()
    expect(screen.getByText('Good quality, HEVC; it took 5 min 12 s.')).toBeInTheDocument()
    expect(screen.getByText('English subtitles are drawn into the picture.')).toBeInTheDocument()
    expect(screen.getByText('The sound is too loud in 3 places (it clips).')).toBeInTheDocument()
    expect(screen.getByText('“Bruh” is not in the video: its file is missing')).toBeInTheDocument()
    expect(screen.getByText('Reel.tr.srt')).toBeInTheDocument()
    expect(screen.getByText('Reel.en.srt')).toBeInTheDocument()
    // no subtitles built: said, and nothing to choose
    expect(await screen.findByText(/No subtitles are built for this video/)).toBeInTheDocument()
    await act(async () => {
      fireEvent.click(screen.getAllByRole('button', { name: 'Show in Finder' })[0])
    })
    expect(calls.find((c) => c.url === '/api/reveal')!.body).toEqual({ path: '/exports/Reel/Reel.mp4' })
  })

  it('says when an export is from an earlier version of the edit', async () => {
    stubFetch((url) =>
      url === '/api/reels/r1/export'
        ? json({ job: { id: 'j1', kind: 'export', state: 'done', progress: 1, message: '', error: null, result }, folder: '/exports' })
        : undefined,
    )
    render(<ExportPanel reelId="r1" planTag="tag2" blocked={null} />)
    expect(await screen.findByText(/Made from an earlier version of the edit/)).toBeInTheDocument()
  })
})
