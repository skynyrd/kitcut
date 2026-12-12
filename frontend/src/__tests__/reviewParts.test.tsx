import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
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

  it('changes the pause by 20 ms from the planned one, and moves the ends by one frame', () => {
    const { onChange } = fixer(NO_ADJUST)
    expect(screen.getByTestId('pause-value')).toHaveTextContent('320 ms automatic')
    fireEvent.click(screen.getByRole('button', { name: '− 20 ms' }))
    expect(onChange).toHaveBeenLastCalledWith({ pause: 0.3 }, expect.any(String))
    fireEvent.click(screen.getByRole('button', { name: '+ 20 ms' }))
    expect(onChange).toHaveBeenLastCalledWith({ pause: 0.34 }, expect.any(String))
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

  it('shows a changed cut as asked and goes back to automatic', () => {
    const { onChange } = fixer({ pause: 0.5, left_frames: 2, right_frames: -1, breaths: 'keep' })
    expect(screen.getByTestId('pause-value')).toHaveTextContent('500 ms set')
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
    expect(post.body).toEqual({ sound: 'clips', transitions: false })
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
