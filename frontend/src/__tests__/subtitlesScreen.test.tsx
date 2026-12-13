import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ClipSummary, Reel } from '../api'
import { leavePlayhead } from '../place'
import type { Correction, Cue, ProofreadResult, SubtitlesState, Track, UnclearSpot } from '../subtitles/api'
import { SubtitlesScreen } from '../subtitles/SubtitlesScreen'

// ---- a server -----------------------------------------------------------------------------------------

type Call = { url: string; method: string; body: unknown }
type Route = (url: string, method: string, body: unknown) => unknown | undefined

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

class Refused {
  constructor(
    readonly status: number,
    readonly detail: string,
  ) {}
}

/** fetch answered by the routes, in order (a Refused answer is an error); every call is recorded. */
function stubFetch(...routes: Route[]) {
  const calls: Call[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      const body = init?.body ? JSON.parse(String(init.body)) : undefined
      calls.push({ url, method, body })
      for (const r of routes) {
        const out = r(url, method, body)
        if (out instanceof Refused) return json({ detail: out.detail }, out.status)
        if (out !== undefined) return json(out)
      }
      return json({ detail: `no route for ${method} ${url}` }, 404)
    }),
  )
  return calls
}

afterEach(() => {
  vi.unstubAllGlobals()
})

const REEL: Reel = { id: 'r1', name: 'Vlog', clip_ids: ['c1'], default_cut_params: {} as never, disabled_junctions: [] }
const CLIPS: ClipSummary[] = [
  { id: 'c1', name: 'A001.mov', duration: 60, width: 1920, height: 1080, fps: 25, status: 'done' as never, language: 'tr', transcribed: true, proxy_ready: true },
]

const WORDS = [' Bugün', ' kitcut', ' ile', ' video', ' kestim', '.', ' Sonra', ' faynıl', ' kat', ' açtım', '.']

function transcriptOf(words: string[]) {
  return {
    reel: REEL,
    clips: [
      {
        id: 'c1', name: 'A001.mov', src_in: 0, duration: 60, offset: 0,
        segments: [{ id: 0, start: 0, end: 10, text: '', words: words.map((text, i) => ({ text, start: i * 0.5, end: i * 0.5 + 0.4, removed: false })) }],
      },
    ],
  }
}

const LLM_ON = { enabled: true, found: true, available: true, message: null }
const LLM_OFF = { enabled: false, found: false, available: false, message: 'Claude is turned off for kitcut (KITCUT_LLM=off).' }

function fix(id: string, at: number, extra: Partial<Correction> = {}): Correction {
  return {
    id, clip_id: 'c1', clip_index: 0, words: [[0, at]], word_texts: [WORDS[at]], text: WORDS[at].trim(),
    replacement: 'Kitcut', kind: 'term', confidence: 0.6, note: 'the name of the app', glossary: false,
    auto_threshold: 0.9, before: 'Bugün', after: 'ile video', start: at * 0.5, end: at * 0.5 + 0.4,
    status: 'suggested', ...extra,
  }
}

function unclear(id: string, at: number): UnclearSpot {
  return {
    id, clip_id: 'c1', clip_index: 0, words: [[0, at]], word_texts: [WORDS[at]], text: WORDS[at].trim(), note: 'hard to hear',
    before: 'Sonra', after: 'kat açtım', start: at * 0.5, end: at * 0.5 + 0.4, status: 'open',
  }
}

function proofResult(corrections: Correction[], spots: UnclearSpot[] = []): ProofreadResult {
  const n = (s: string) => corrections.filter((c) => c.status === s).length
  return {
    created_at: Date.now() / 1000, engine: 'claude', words: WORDS.length, language: 'tr', warnings: [],
    corrections, unclear: spots, glossary_candidates: [{ term: 'Final Cut', heard_as: 'faynıl kat', note: 'app' }],
    counts: {
      suggested: n('suggested'), applied: n('applied'), rejected: n('rejected'), auto: 0, total: corrections.length,
      unclear: spots.filter((s) => s.status === 'open').length, glossary_candidates: 1, by_kind: {},
    },
  }
}

function cue(id: string, start: number, text: string, extra: Partial<Cue> = {}): Cue {
  return { id, start, end: start + 2, lines: [text], text, lang: 'tr', flags: [], ...extra }
}

function subtitles(tracks: Track[], extra: Partial<SubtitlesState> = {}): SubtitlesState {
  return {
    reel_id: 'r1',
    settings: { languages: tracks.map((t) => t.lang), rules: { max_lines: 2, max_chars: 42, min_duration: 1, max_duration: 6, max_cps: 17 }, languages_auto: tracks.length === 1 },
    spoken: 'tr', built: tracks.length > 0, built_at: Date.now() / 1000, built_spoken: tracks.length ? 'tr' : null,
    tracks: Object.fromEntries(tracks.map((t) => [t.lang, t])),
    counts: { cues: tracks[0]?.cues.length ?? 0, flagged: 0, untranslated: 0, edited: 0 },
    out_of_date: tracks.length ? { stale: false, reasons: [] } : null, warnings: [], frame: [1, 25], job: null,
    ...extra,
  }
}

function track(lang: string, kind: Track['kind'], cues: Cue[]): Track {
  return { lang, name: lang === 'tr' ? 'Turkish' : 'English', kind, cues, counts: { cues: cues.length, flagged: 0, flags: {}, edited: 0, untranslated: 0 } }
}

/** The routes every screen needs: no edit to play (so no player), the transcript, the glossary. */
function base(opts: { words?: string[]; glossary?: { terms: unknown[] } } = {}): Route {
  let glossary = opts.glossary ?? { terms: [] }
  return (url, method, body) => {
    if (url.endsWith('/api/reels/r1/plan') || url.endsWith('/plan/overlays')) return new Refused(409, 'nothing of the videos is in the edit yet')
    if (url.endsWith('/api/reels/r1/transcript')) return transcriptOf(opts.words ?? WORDS)
    if (url.endsWith('/api/glossary')) {
      if (method === 'PUT') glossary = body as typeof glossary
      return glossary
    }
    return undefined
  }
}

function key(k: string) {
  fireEvent.keyDown(document.body, { key: k })
}

function renderScreen(onOpenEditor = vi.fn()) {
  render(<SubtitlesScreen reel={REEL} clips={CLIPS} onOpenEditor={onOpenEditor} />)
  return onOpenEditor
}

// ---- proofreading --------------------------------------------------------------------------------------------

describe('the proofreading queue', () => {
  it('decides with one key each and brings up the next item by itself', async () => {
    let result = proofResult([fix('f1', 1), fix('f2', 3, { text: 'video', replacement: 'vidyo', kind: 'spelling' })], [unclear('u1', 7)])
    const calls = stubFetch(
      base(),
      (url, method, body) => {
        if (url.endsWith('/proofread') && method === 'GET') return { result, llm: LLM_ON, job: null }
        if (url.endsWith('/proofread/apply')) {
          const ids = (body as { ids: string[] }).ids
          result = { ...result, corrections: result.corrections.map((c) => (ids.includes(c.id) ? { ...c, status: 'applied' as const, word_texts: [' Kitcut'] } : c)) }
          return { result, proofread: { applied: ids, skipped: [], unknown: [] } }
        }
        if (url.endsWith('/proofread/reject')) {
          const ids = (body as { ids: string[] }).ids
          result = {
            ...result,
            corrections: result.corrections.map((c) => (ids.includes(c.id) ? { ...c, status: 'rejected' as const } : c)),
            unclear: result.unclear.map((u) => (ids.includes(u.id) ? { ...u, status: 'dismissed' as const } : u)),
          }
          return { result, proofread: { rejected: ids, unknown: [] } }
        }
        if (url.includes('/word-text')) return { ok: true }
        if (url.endsWith('/subtitles')) return subtitles([])
        return undefined
      },
    )
    renderScreen()
    const card = await screen.findByTestId('queue-card')
    expect(card).toHaveAttribute('data-id', 'f1')
    expect(within(card).getByText('kitcut')).toHaveClass('st-heard')
    expect(within(card).getByText('Kitcut')).toHaveClass('st-suggest')
    expect(within(card).getByText('the name of the app')).toBeInTheDocument()
    expect(screen.getByTestId('proof-summary')).toHaveTextContent('0 corrected on their own, 2 to check, 1 unclear spot.')

    // the keys go to the queue once it is clicked
    fireEvent.mouseDown(screen.getByRole('region', { name: 'Proofreading' }))
    key('Enter')
    await waitFor(() => expect(screen.getByTestId('queue-card')).toHaveAttribute('data-id', 'f2'))
    await waitFor(() => expect(calls.some((c) => c.url.endsWith('/proofread/apply'))).toBe(true))
    expect(calls.find((c) => c.url.endsWith('/proofread/apply'))!.body).toEqual({ ids: ['f1'] })

    key('x')
    await waitFor(() => expect(screen.getByTestId('queue-card')).toHaveAttribute('data-id', 'u1'))
    await waitFor(() => expect(calls.filter((c) => c.url.endsWith('/proofread/reject'))).toHaveLength(1))
    expect(calls.find((c) => c.url.endsWith('/proofread/reject'))!.body).toEqual({ ids: ['f2'] })

    // an unclear spot: E types the right text, written into that word (its leading space kept)
    key('e')
    const input = await screen.findByLabelText('The right text')
    expect(input).toHaveValue('faynıl')
    fireEvent.change(input, { target: { value: 'Final' } })
    fireEvent.submit(input.closest('form')!)
    await waitFor(() => expect(screen.getByTestId('queue-empty')).toHaveTextContent('Nothing left to check.'))
    await waitFor(() => expect(calls.filter((c) => c.url.endsWith('/proofread/reject'))).toHaveLength(2))
    const write = calls.find((c) => c.url.includes('/word-text'))!
    expect(write.url).toBe('/api/projects/c1/word-text')
    expect(write.body).toEqual({ segment_id: 0, word_index: 7, text: ' Final' })
    expect(calls.filter((c) => c.url.endsWith('/proofread/reject'))[1].body).toEqual({ ids: ['u1'] })
  })

  it('refuses a typed text that adds a word, and a stale item cannot be taken', async () => {
    const result = proofResult([fix('f1', 1, { word_texts: [' kitkat'] })], [unclear('u1', 7)])
    stubFetch(base(), (url, method) => {
      if (url.endsWith('/proofread') && method === 'GET') return { result, llm: LLM_ON, job: null }
      if (url.endsWith('/subtitles')) return subtitles([])
      return undefined
    })
    renderScreen()
    const card = await screen.findByTestId('queue-card')
    // the transcript reads " kitcut" there now, not " kitkat"
    await waitFor(() => expect(within(card).getByText(/Its words changed since the proofreading ran/)).toBeInTheDocument())
    expect(within(card).getByRole('button', { name: /Take it/ })).toBeDisabled()
    expect(screen.getByTestId('proof-stale')).toHaveTextContent('1 of what waits is about words that changed')

    fireEvent.click(within(card).getByRole('button', { name: 'Next' }))
    expect(screen.getByTestId('queue-card')).toHaveAttribute('data-id', 'u1')
    fireEvent.click(screen.getByRole('button', { name: /Type the right text/ }))
    const input = screen.getByLabelText('The right text')
    fireEvent.change(input, { target: { value: 'Final Cut' } })
    fireEvent.submit(input.closest('form')!)
    expect(await screen.findByText(/That adds 1 word\./)).toBeInTheDocument()
  })

  it('shows what was corrected, grouped, and undoes it', async () => {
    let result = proofResult([
      fix('a1', 1, { status: 'applied', confidence: 0.95, word_texts: [' kitcut'] }),
      // its word reads something else now
      fix('a2', 7, { status: 'applied', confidence: 0.95, text: 'kitcut', word_texts: [' Kitcut'] }),
    ])
    const calls = stubFetch(base(), (url, method, body) => {
      if (url.endsWith('/proofread') && method === 'GET') return { result, llm: LLM_ON, job: null }
      if (url.endsWith('/proofread/revert')) {
        const ids = (body as { ids: string[] }).ids
        result = { ...result, corrections: result.corrections.map((c) => (ids.includes(c.id) ? { ...c, status: 'suggested' as const } : c)) }
        return { result, proofread: { reverted: ids, skipped: [], unknown: [] } }
      }
      if (url.endsWith('/subtitles')) return subtitles([])
      return undefined
    })
    renderScreen()
    fireEvent.click(await screen.findByRole('tab', { name: /Corrected/ }))
    const row = screen.getByText('×2').closest('li')!
    expect(row).toHaveTextContent('kitcut → Kitcut')
    expect(screen.getByText(/2 corrections in the transcript, made on their own/)).toBeInTheDocument()
    fireEvent.click(within(row).getByRole('button', { name: 'Show each place' }))
    expect(within(row).getAllByRole('button', { name: 'Undo' })).toHaveLength(1) // the other one's words changed since
    expect(within(row).getByText('changed since')).toBeInTheDocument()
    fireEvent.click(within(row).getByRole('button', { name: 'Undo all 1' }))
    await waitFor(() => expect(calls.some((c) => c.url.endsWith('/proofread/revert'))).toBe(true))
    expect(calls.find((c) => c.url.endsWith('/proofread/revert'))!.body).toEqual({ ids: ['a1'] })
    await waitFor(() => expect(screen.getByText(/1 correction in the transcript/)).toBeInTheDocument())
  })

  it('builds the subtitles again by itself after a correction is taken', async () => {
    let result = proofResult([fix('f1', 1)])
    let stale = false
    const calls = stubFetch(base(), (url, method, body) => {
      if (url.endsWith('/proofread') && method === 'GET') return { result, llm: LLM_ON, job: null }
      if (url.endsWith('/proofread/apply')) {
        const ids = (body as { ids: string[] }).ids
        result = { ...result, corrections: result.corrections.map((c) => (ids.includes(c.id) ? { ...c, status: 'applied' as const, word_texts: [' Kitcut'] } : c)) }
        stale = true
        return { result, proofread: { applied: ids, skipped: [], unknown: [] } }
      }
      if (url.endsWith('/subtitles/build')) {
        stale = false
        return { job_id: 'b1' }
      }
      if (url.endsWith('/subtitles')) {
        return subtitles([track('tr', 'spoken', [cue('k1', 0, stale ? 'Bugün kitcut ile' : 'Bugün Kitcut ile')])], {
          out_of_date: stale ? { stale: true, reasons: ['the transcript or the cuts changed in: A001.mov'] } : { stale: false, reasons: [] },
        })
      }
      return undefined
    })
    renderScreen()
    await screen.findByTestId('queue-card')
    await screen.findByRole('option')
    fireEvent.mouseDown(screen.getByRole('region', { name: 'Proofreading' }))
    key('Enter')
    // no button to press: it says so, then builds
    expect(await screen.findByTestId('subs-soon')).toHaveTextContent('the subtitles are built again in a moment')
    expect(screen.queryByTestId('subs-stale')).toBeNull()
    expect(calls.some((c) => c.url.endsWith('/subtitles/build'))).toBe(false)
    await waitFor(() => expect(calls.some((c) => c.url.endsWith('/subtitles/build'))).toBe(true), { timeout: 4000 })
    expect(calls.find((c) => c.url.endsWith('/subtitles/build'))!.body).toEqual({ translate: true })
    await waitFor(() => expect(screen.queryByTestId('subs-soon')).toBeNull())
    expect(screen.queryByTestId('subs-stale')).toBeNull()
  })

  it('names the videos not proofread yet and reads only those', async () => {
    const result = proofResult([fix('f1', 1)])
    let unread = [
      { id: 'c2', name: 'A002.mov' },
      { id: 'c3', name: 'A003.mov' },
    ]
    const calls = stubFetch(base(), (url, method) => {
      if (url.endsWith('/proofread') && method === 'GET') return { result, unread_clips: unread, llm: LLM_ON, job: null }
      if (url.endsWith('/proofread') && method === 'POST') {
        unread = []
        return { job_id: 'j1' }
      }
      if (url.endsWith('/subtitles')) return subtitles([])
      return undefined
    })
    renderScreen()
    const note = await screen.findByTestId('proof-unread')
    expect(note).toHaveTextContent('Not proofread yet: “A002.mov” and 1 more video.')
    expect(screen.queryByTestId('proof-stale')).toBeNull()
    fireEvent.click(within(note).getByRole('button', { name: 'Read them now' }))
    await waitFor(() => expect(calls.some((c) => c.url.endsWith('/proofread') && c.method === 'POST')).toBe(true))
    expect(calls.find((c) => c.url.endsWith('/proofread') && c.method === 'POST')!.body).toEqual({ auto_apply: true, only_unread: true })
    await waitFor(() => expect(screen.queryByTestId('proof-unread')).toBeNull())
  })

  it('names an unread video without offering to read it while Claude cannot be used', async () => {
    stubFetch(base(), (url, method) => {
      if (url.endsWith('/proofread') && method === 'GET') {
        return { result: proofResult([]), unread_clips: [{ id: 'c2', name: 'A002.mov' }], llm: LLM_OFF, job: null }
      }
      if (url.endsWith('/subtitles')) return subtitles([])
      return undefined
    })
    renderScreen()
    const note = await screen.findByTestId('proof-unread')
    expect(note).toHaveTextContent('Not proofread yet: “A002.mov”.')
    expect(within(note).queryByRole('button')).toBeNull()
  })

  it('says why Claude cannot be used and offers no run', async () => {
    stubFetch(base(), (url, method) => {
      if (url.endsWith('/proofread') && method === 'GET') return { result: null, llm: LLM_OFF, job: null }
      if (url.endsWith('/subtitles')) return subtitles([])
      return undefined
    })
    renderScreen()
    expect(await screen.findByTestId('claude-off')).toHaveTextContent('Claude cannot be used: Claude is turned off for kitcut (KITCUT_LLM=off).')
    expect(screen.getByRole('button', { name: 'Proofread' })).toBeDisabled()
  })

  it('runs it with progress and stops it', async () => {
    let job: { id: string; kind: string; state: string; progress: number; message: string; error: string | null } | null = null
    const calls = stubFetch(base(), (url, method) => {
      if (url.endsWith('/proofread') && method === 'POST') {
        job = { id: 'j1', kind: 'proofread', state: 'running', progress: 0.4, message: 'part 2 of 5', error: null }
        return { job_id: 'j1' }
      }
      if (url.endsWith('/proofread') && method === 'GET') return { result: null, llm: LLM_ON, job }
      if (url.endsWith('/api/jobs/j1/cancel')) {
        job = { ...job!, state: 'error', error: 'proofreading cancelled' }
        return { ok: true }
      }
      if (url.endsWith('/subtitles')) return subtitles([])
      return undefined
    })
    renderScreen()
    fireEvent.click(await screen.findByRole('button', { name: 'Proofread' }))
    const bar = await screen.findByRole('progressbar')
    expect(bar).toHaveTextContent('part 2 of 5')
    expect(bar).toHaveAttribute('aria-valuenow', '40')
    expect(calls.find((c) => c.url.endsWith('/proofread') && c.method === 'POST')!.body).toEqual({ auto_apply: true, only_unread: false })
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }))
    await waitFor(() => expect(calls.some((c) => c.url.endsWith('/api/jobs/j1/cancel'))).toBe(true))
    await waitFor(() => expect(screen.queryByRole('progressbar')).not.toBeInTheDocument())
    expect(screen.getByText('Stopped before the end.')).toBeInTheDocument()
  })
})

describe('the glossary', () => {
  it('adds, changes and deletes a name, and takes one the proofreader found', async () => {
    const calls = stubFetch(base({ glossary: { terms: [{ term: 'Sony', aliases: ['soni'], note: '' }] } }), (url, method) => {
      if (url.endsWith('/proofread') && method === 'GET') return { result: proofResult([]), llm: LLM_ON, job: null }
      if (url.endsWith('/subtitles')) return subtitles([])
      return undefined
    })
    renderScreen()
    fireEvent.click(await screen.findByRole('tab', { name: /Glossary/ }))
    expect(await screen.findByText(/the proofreader and the speech recogniser write them as they are written here/)).toBeInTheDocument()
    const puts = () => calls.filter((c) => c.url.endsWith('/api/glossary') && c.method === 'PUT').map((c) => c.body)

    fireEvent.click(screen.getByRole('button', { name: '+ Add a name' }))
    fireEvent.change(screen.getByLabelText('Written'), { target: { value: ' Kitcut ' } })
    fireEvent.change(screen.getByLabelText('Misheard as'), { target: { value: 'kit kat,  kitkut' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(puts()).toHaveLength(1))
    expect(puts()[0]).toEqual({ terms: [{ term: 'Sony', aliases: ['soni'], note: '' }, { term: 'Kitcut', aliases: ['kit kat', 'kitkut'], note: '' }] })

    const sony = (await screen.findByText('Sony')).closest('li')!
    fireEvent.click(within(sony).getByRole('button', { name: 'Change' }))
    fireEvent.change(screen.getByLabelText('Misheard as'), { target: { value: 'soni, sonny' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(puts()).toHaveLength(2))
    expect((puts()[1] as { terms: unknown[] }).terms[0]).toEqual({ term: 'Sony', aliases: ['soni', 'sonny'], note: '' })

    fireEvent.click(within((await screen.findByText('Kitcut')).closest('li')!).getByRole('button', { name: 'Change' }))
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(puts()).toHaveLength(3))
    expect(puts()[2]).toEqual({ terms: [{ term: 'Sony', aliases: ['soni', 'sonny'], note: '' }] })

    fireEvent.click(within(screen.getByText('Final Cut').closest('li')!).getByRole('button', { name: 'Add' }))
    await waitFor(() => expect(puts()).toHaveLength(4))
    expect((puts()[3] as { terms: unknown[] }).terms[1]).toEqual({ term: 'Final Cut', aliases: ['faynıl kat'], note: 'app' })
  })

  it('shows the server refusing a term', async () => {
    stubFetch(
      (url, method) => (url.endsWith('/api/glossary') && method === 'PUT' ? new Refused(422, 'term 1: the term is empty') : undefined),
      base(),
      (url, method) => {
        if (url.endsWith('/proofread') && method === 'GET') return { result: null, llm: LLM_ON, job: null }
        if (url.endsWith('/subtitles')) return subtitles([])
        return undefined
      },
    )
    renderScreen()
    fireEvent.click(await screen.findByRole('tab', { name: /Glossary/ }))
    fireEvent.click(await screen.findByRole('button', { name: '+ Add a name' }))
    fireEvent.change(screen.getByLabelText('Written'), { target: { value: 'x' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    expect(await screen.findByText('term 1: the term is empty')).toBeInTheDocument()
  })
})

// ---- subtitles ---------------------------------------------------------------------------------------------------

function proofIdle(url: string, method: string) {
  if (url.endsWith('/proofread') && method === 'GET') return { result: null, llm: LLM_ON, job: null }
  return undefined
}

describe('the subtitles', () => {
  it('draws only the rows in view of a long list and filters the ones to look at', async () => {
    const cues = Array.from({ length: 1500 }, (_, i) => cue(`k${i}`, i * 2, `cümle ${i}`, { flags: i % 10 === 0 ? ['fast'] : [] }))
    stubFetch(base(), proofIdle, (url) => (url.endsWith('/subtitles') ? subtitles([track('tr', 'spoken', cues)]) : undefined))
    const t0 = performance.now()
    renderScreen()
    await screen.findByText('cümle 0')
    const took = performance.now() - t0
    const rows = document.querySelectorAll('.st-row')
    expect(rows.length).toBeGreaterThan(5)
    expect(rows.length).toBeLessThan(40)
    expect(took).toBeLessThan(3000)
    expect(screen.getByRole('button', { name: /^All/ })).toHaveTextContent('1500')
    expect(screen.getAllByText('Too fast to read (over 17 characters a second)').length).toBeGreaterThan(0)
    fireEvent.click(screen.getByRole('button', { name: /Only the ones to look at/ }))
    expect(screen.getByRole('button', { name: /Only the ones to look at/ })).toHaveTextContent('150')
    expect(screen.queryByText('cümle 1')).not.toBeInTheDocument()
    expect(screen.getByText('cümle 10')).toBeInTheDocument()
  })

  it('changes a translation in place, shows what the server has and goes back to Claude’s text', async () => {
    let en = [
      cue('k1', 0, 'Today I cut a video', { lang: 'en', origin: 'claude', source_text: 'Bugün video kestim' }),
      cue('k2', 3, 'Then I opened it', { lang: 'en', origin: 'claude', source_text: 'Sonra açtım' }),
    ]
    const tr = [cue('k1', 0, 'Bugün video kestim'), cue('k2', 3, 'Sonra açtım')]
    const calls = stubFetch(base(), proofIdle, (url, method, body) => {
      if (url.endsWith('/subtitles') && method === 'GET') return subtitles([track('tr', 'spoken', tr), track('en', 'translation', en)], { llm: LLM_ON })
      if (url.endsWith('/subtitles/en/cues/k2') && method === 'PUT') {
        const b = body as { text?: string; reset?: boolean }
        en = en.map((c) =>
          c.id !== 'k2' ? c : b.reset ? { ...c, text: 'Then I opened it', lines: ['Then I opened it'], origin: 'claude' } : { ...c, text: b.text!.trim(), lines: [b.text!.trim()], origin: 'edited' },
        )
        return { cue: en[1], counts: {} }
      }
      return undefined
    })
    renderScreen()
    fireEvent.click(await screen.findByText('Sonra açtım'))
    key('t')
    const area = await screen.findByLabelText('English text')
    expect(area).toHaveValue('Then I opened it')
    fireEvent.change(area, { target: { value: 'Then I  opened it up' } })
    fireEvent.keyDown(area, { key: 'Enter' })
    await waitFor(() => expect(screen.getByText('Then I opened it up')).toBeInTheDocument())
    expect(calls.find((c) => c.method === 'PUT' && c.url.endsWith('/cues/k2'))!.body).toEqual({ text: 'Then I opened it up' })
    // what is shown came from the server after the change
    const put = calls.findIndex((c) => c.method === 'PUT')
    expect(calls.slice(put + 1).some((c) => c.method === 'GET' && c.url.endsWith('/subtitles'))).toBe(true)
    expect(screen.getByText('changed by hand')).toBeInTheDocument()

    key('t')
    fireEvent.click(await screen.findByRole('button', { name: 'Back to Claude’s text' }))
    await waitFor(() => expect(screen.queryByText('changed by hand')).not.toBeInTheDocument())
    expect(calls.filter((c) => c.method === 'PUT').at(-1)!.body).toEqual({ reset: true })
    expect(screen.getByText('Then I opened it')).toBeInTheDocument()
  })

  it('shows the server refusing a translation', async () => {
    const tr = [cue('k1', 0, 'Bugün')]
    const en = [cue('k1', 0, 'Today', { lang: 'en', origin: 'claude', source_text: 'Bugün' })]
    stubFetch(base(), proofIdle, (url, method) => {
      if (url.endsWith('/subtitles') && method === 'GET') return subtitles([track('tr', 'spoken', tr), track('en', 'translation', en)])
      if (method === 'PUT' && url.includes('/cues/')) return new Refused(409, 'this cue is spoken in English: change the transcript')
      return undefined
    })
    renderScreen()
    fireEvent.click(await screen.findByText('Today'))
    key('t')
    const area = await screen.findByLabelText('English text')
    fireEvent.change(area, { target: { value: 'Now' } })
    fireEvent.keyDown(area, { key: 'Enter' })
    expect(await screen.findByText(/this cue is spoken in English/)).toBeInTheDocument()
    expect(screen.getByLabelText('English text')).toBeInTheDocument() // still editing
  })

  it('changes spoken words one by one in the transcript and builds the subtitles again', async () => {
    let words = [...WORDS]
    let built = false
    const spoken = () => [
      cue('k1', 0, words.slice(0, 6).map((w) => w.trim()).join(' ').replace(' .', '.'), {
        words: [0, 1, 2, 3, 4, 5].map((i) => ['c1', 0, i] as [string, number, number]),
      }),
    ]
    const calls = stubFetch(
      (url, method, body) => {
        if (url.includes('/word-text') && method === 'PUT') {
          const b = body as { word_index: number; text: string }
          words = words.map((w, i) => (i === b.word_index ? b.text : w))
          return { ok: true }
        }
        if (url.endsWith('/api/reels/r1/transcript')) return transcriptOf(words)
        return undefined
      },
      base(),
      proofIdle,
      (url, method) => {
        if (url.endsWith('/subtitles/build') && method === 'POST') {
          built = true
          return { job_id: 'b1' }
        }
        if (url.endsWith('/subtitles') && method === 'GET') {
          return subtitles([track('tr', 'spoken', spoken())], { job: built ? { id: 'b1', kind: 'subtitles', state: 'done', progress: 1, message: '1 cue', error: null } : null })
        }
        return undefined
      },
    )
    renderScreen()
    fireEvent.click(await screen.findByText('Bugün kitcut ile video kestim.'))
    key('e')
    const area = await screen.findByLabelText('Turkish text')
    await waitFor(() => expect(area).toHaveValue('Bugün kitcut ile video kestim.'))
    fireEvent.change(area, { target: { value: 'Bugün Kitcut ile vidyo kestim.' } })
    fireEvent.keyDown(area, { key: 'Enter' })
    await waitFor(() => expect(calls.some((c) => c.url.endsWith('/subtitles/build'))).toBe(true))
    expect(calls.filter((c) => c.url.includes('/word-text')).map((c) => c.body)).toEqual([
      { segment_id: 0, word_index: 1, text: ' Kitcut' },
      { segment_id: 0, word_index: 3, text: ' vidyo' },
    ])
    expect(await screen.findByText('Bugün Kitcut ile vidyo kestim.')).toBeInTheDocument()

    // adding a word is for the editor
    key('e')
    const again = await screen.findByLabelText('Turkish text')
    await waitFor(() => expect(again).toHaveValue('Bugün Kitcut ile vidyo kestim.'))
    fireEvent.change(again, { target: { value: 'Bugün Kitcut ile bir vidyo kestim.' } })
    fireEvent.keyDown(again, { key: 'Enter' })
    expect(await screen.findByText(/That adds 1 word\./)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Open in the editor' })).toBeInTheDocument()
  })

  it('sends a spoken subtitle without its words to the editor', async () => {
    stubFetch(base(), proofIdle, (url) => (url.endsWith('/subtitles') ? subtitles([track('tr', 'spoken', [cue('k1', 0, 'Bugün video kestim')])]) : undefined))
    const open = renderScreen()
    fireEvent.click(await screen.findByText('Bugün video kestim'))
    key('Enter')
    expect(await screen.findByText(/cannot be changed from this subtitle; change them in the editor/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Open in the editor' }))
    expect(open).toHaveBeenCalledTimes(1)
  })

  it('moves through the subtitles with the arrow keys', async () => {
    const cues = [cue('k1', 0, 'bir'), cue('k2', 3, 'iki'), cue('k3', 6, 'üç')]
    stubFetch(base(), proofIdle, (url) => (url.endsWith('/subtitles') ? subtitles([track('tr', 'spoken', cues)]) : undefined))
    renderScreen()
    fireEvent.click(await screen.findByText('bir'))
    const selected = () => document.querySelector('.st-row.selected')?.getAttribute('data-id')
    expect(selected()).toBe('k1')
    key('ArrowDown')
    expect(selected()).toBe('k2')
    key('ArrowDown')
    key('ArrowDown')
    expect(selected()).toBe('k3')
    key('ArrowUp')
    expect(selected()).toBe('k2')
  })

  it('opens on the subtitle of the moment the video was left at, here or in Review', async () => {
    const cues = [cue('k1', 0, 'bir'), cue('k2', 3, 'iki'), cue('k3', 6, 'üç')] // each two seconds long
    stubFetch(base(), proofIdle, (url) => (url.endsWith('/subtitles') ? subtitles([track('tr', 'spoken', cues)]) : undefined))
    const selected = () => document.querySelector('.st-row.selected')?.getAttribute('data-id') ?? null
    const opened = async (leftAt: number) => {
      leavePlayhead('r1', leftAt)
      const view = render(<SubtitlesScreen reel={REEL} clips={CLIPS} onOpenEditor={() => {}} />)
      await screen.findByText('bir')
      await act(async () => {})
      const id = selected()
      view.unmount()
      return id
    }
    expect(await opened(4.2)).toBe('k2') // in the middle of it
    expect(await opened(5.5)).toBe('k3') // between two: the next one
    expect(await opened(100)).toBe('k3') // after the last one
    expect(await opened(0)).toBeNull() // at the start: nothing is selected, as on the first visit
  })

  it('changes the languages and says the subtitles must be built again', async () => {
    let state = subtitles([track('tr', 'spoken', [cue('k1', 0, 'bir')])])
    const calls = stubFetch(base(), proofIdle, (url, method, body) => {
      if (url.endsWith('/subtitles/settings') && method === 'PUT') {
        const b = body as { languages?: string[]; auto_languages?: boolean }
        state = {
          ...state,
          settings: { ...state.settings, languages: b.languages ?? ['tr'], languages_auto: !!b.auto_languages },
          out_of_date: { stale: true, reasons: ['the subtitle settings changed'] },
          llm: LLM_OFF,
        }
        return state
      }
      if (url.endsWith('/subtitles') && method === 'GET') return state
      return undefined
    })
    renderScreen()
    const group = await screen.findByRole('group', { name: 'Languages of the subtitles' })
    expect(within(group).getByRole('button', { name: 'Turkish' })).toHaveAttribute('aria-pressed', 'true')
    fireEvent.click(within(group).getByRole('button', { name: 'Turkish + English' }))
    await waitFor(() => expect(calls.some((c) => c.url.endsWith('/subtitles/settings'))).toBe(true))
    expect(calls.find((c) => c.url.endsWith('/subtitles/settings'))!.body).toEqual({ languages: ['tr', 'en'] })
    const line = await screen.findByTestId('subs-stale')
    expect(line).toHaveTextContent('Out of date: the subtitle settings changed. English is not built yet.')
    expect(within(line).getByRole('button', { name: 'Build again' })).toBeInTheDocument()
    expect(screen.getByTestId('translate-off')).toHaveTextContent('Translations need Claude, which cannot be used: Claude is turned off for kitcut (KITCUT_LLM=off).')
    // back to the spoken language only
    fireEvent.click(within(group).getByRole('button', { name: 'Turkish' }))
    await waitFor(() => expect(calls.filter((c) => c.url.endsWith('/subtitles/settings'))).toHaveLength(2))
    expect(calls.filter((c) => c.url.endsWith('/subtitles/settings'))[1].body).toEqual({ auto_languages: true })
  })

  it('offers the files of each language', async () => {
    stubFetch(base(), proofIdle, (url) =>
      url.endsWith('/subtitles')
        ? subtitles([track('tr', 'spoken', [cue('k1', 0, 'bir')]), track('en', 'translation', [cue('k1', 0, 'one', { lang: 'en' })])])
        : undefined,
    )
    renderScreen()
    await screen.findByText('bir')
    const links = [...document.querySelectorAll('.st-file a')].map((a) => [a.getAttribute('href'), a.hasAttribute('download')])
    expect(links).toEqual([
      ['/api/reels/r1/subtitles/tr.srt', true],
      ['/api/reels/r1/subtitles/tr.vtt', true],
      ['/api/reels/r1/subtitles/en.srt', true],
      ['/api/reels/r1/subtitles/en.vtt', true],
    ])
  })
})

describe('nothing to show yet', () => {
  it('asks for the videos to be processed first', async () => {
    stubFetch(base(), proofIdle, (url) => (url.endsWith('/subtitles') ? subtitles([]) : undefined))
    const open = vi.fn()
    render(<SubtitlesScreen reel={{ ...REEL, clip_ids: [] }} clips={[]} onOpenEditor={open} />)
    expect(await screen.findByText(/This video has no clips/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Open in the editor' }))
    expect(open).toHaveBeenCalled()
  })

  it('says how to build the subtitles, and builds them', async () => {
    let built = false
    const calls = stubFetch(base(), proofIdle, (url, method) => {
      if (url.endsWith('/subtitles/build') && method === 'POST') {
        built = true
        return { job_id: 'b1' }
      }
      if (url.endsWith('/subtitles')) return built ? subtitles([track('tr', 'spoken', [cue('k1', 0, 'bir')])]) : subtitles([])
      return undefined
    })
    render(<SubtitlesScreen reel={REEL} clips={[{ ...CLIPS[0] }, { ...CLIPS[0], id: 'c2', name: 'A002.mov', transcribed: false }]} onOpenEditor={vi.fn()} />)
    expect(await screen.findByTestId('not-built')).toHaveTextContent('No subtitles yet.')
    expect(screen.getByText(/Not processed yet: “A002.mov”/)).toBeInTheDocument()
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Build the subtitles' }))
    })
    expect(calls.find((c) => c.url.endsWith('/subtitles/build'))!.body).toEqual({ translate: true })
    expect(await screen.findByText('bir')).toBeInTheDocument()
  })
})
