import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { ASSET_DRAG_TYPE, LibraryPanel } from '../components/LibraryPanel'
import type { DropFolder, LibraryAsset } from '../api'

function asset(id: string, over: Partial<LibraryAsset> = {}): LibraryAsset {
  return {
    id,
    name: id,
    kind: 'video',
    duration: 4,
    width: 640,
    height: 360,
    fps: 30,
    audio_rate: 48000,
    created_at: 0,
    has_audio: true,
    tags: [],
    favorite: false,
    use_count: 0,
    last_used: null,
    origin: { type: 'upload', path: null, url: null, title: null },
    trim_in: 0,
    trim_out: null,
    fingerprint: null,
    ...over,
  } as LibraryAsset
}

const FOLDER: DropFolder = {
  path: '/tmp/memes',
  default_path: '/tmp/memes',
  is_default: true,
  exists: true,
  files: 0,
  pending: [],
  unreadable: [],
  last_scan: null,
  last_change: null,
  revision: 0,
  scanning: false,
}

type Handler = (url: URL, init: RequestInit | undefined) => unknown
let routes: Record<string, Handler>
let calls: { method: string; url: URL; body: unknown }[]

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

// a tiny stand-in for the server: "METHOD /path" -> handler
function fakeFetch(input: RequestInfo | URL, init?: RequestInit) {
  const url = new URL(String(input), 'http://kitcut.test')
  const method = init?.method ?? 'GET'
  let body: unknown = undefined
  if (typeof init?.body === 'string') body = JSON.parse(init.body)
  calls.push({ method, url, body })
  const handler = routes[`${method} ${url.pathname}`]
  if (!handler) return Promise.resolve(json({ detail: 'not found' }, 404))
  const out = handler(url, init)
  return Promise.resolve(out instanceof Response ? out : json(out))
}

function callsTo(method: string, path: string) {
  return calls.filter((c) => c.method === method && c.url.pathname === path)
}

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
  send(ev: object) {
    this.onmessage?.({ data: JSON.stringify(ev) })
  }
  close() {
    this.closed = true
  }
}

let library: LibraryAsset[]

beforeEach(() => {
  localStorage.clear()
  library = [
    asset('a1', { name: 'Bruh', tags: ['reaction'] }),
    asset('a2', { name: 'Airhorn', kind: 'audio', width: null, height: null, fps: null }),
    asset('a3', { name: 'Dance', kind: 'gif', has_audio: false, duration: 1.5 }),
  ]
  calls = []
  routes = {
    'GET /api/library': () => library,
    'GET /api/library/tags': () => [{ tag: 'reaction', count: 1 }],
    'GET /api/library/folder': () => FOLDER,
  }
  vi.stubGlobal('fetch', vi.fn(fakeFetch))
  FakeSocket.all = []
  vi.stubGlobal('WebSocket', FakeSocket)
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

async function showPanel(props: Partial<Parameters<typeof LibraryPanel>[0]> = {}) {
  const onInsert = vi.fn()
  render(<LibraryPanel onInsert={onInsert} {...props} />)
  await screen.findByText('Bruh')
  await screen.findByText('/tmp/memes') // the drop folder answered too
  return { onInsert }
}

describe('LibraryPanel', () => {
  it('lists the library as cards, most recently used first', async () => {
    await showPanel()
    expect(screen.getByText('Airhorn')).toBeInTheDocument()
    expect(screen.getByText('Dance')).toBeInTheDocument()
    expect(callsTo('GET', '/api/library')[0].url.searchParams.get('sort')).toBe('recent')
    // lengths on the cards
    expect(screen.getByRole('button', { name: 'Preview Bruh, video, 4.0s' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Preview Dance, gif, 1.5s' })).toBeInTheDocument()
  })

  it('keeps ＋ for videos and calls onInsert with the asset', async () => {
    const { onInsert } = await showPanel()
    const plus = screen.getAllByRole('button', { name: /^Insert .* into the reel/ })
    expect(plus).toHaveLength(1) // only the video
    fireEvent.click(plus[0])
    expect(onInsert).toHaveBeenCalledWith(expect.objectContaining({ id: 'a1' }))
  })

  it('puts the asset id on a drag with the type the timeline listens for', async () => {
    await showPanel()
    const card = screen.getByText('Bruh').closest('li')!
    const data: Record<string, string> = {}
    const dataTransfer = { setData: (t: string, v: string) => (data[t] = v), effectAllowed: '' }
    fireEvent.dragStart(card, { dataTransfer })
    expect(ASSET_DRAG_TYPE).toBe('application/x-kitcut-asset')
    expect(data[ASSET_DRAG_TYPE]).toBe('a1')
    expect(data['text/plain']).toBe('a1')
    expect(dataTransfer.effectAllowed).toBe('copy')
  })

  it('draws "over the video" buttons only when the host offers it', async () => {
    const first = render(<LibraryPanel onInsert={vi.fn()} />)
    await screen.findByText('Bruh')
    expect(screen.queryByRole('button', { name: /over the video/ })).toBeNull()
    first.unmount()

    const onOverlay = vi.fn()
    render(<LibraryPanel onInsert={vi.fn()} onOverlay={onOverlay} />)
    await screen.findByText('Bruh')
    const buttons = screen.getAllByRole('button', { name: /^Put .* over the video$/ })
    expect(buttons).toHaveLength(3)
    fireEvent.click(screen.getByRole('button', { name: 'Put Dance over the video' }))
    expect(onOverlay).toHaveBeenCalledWith(expect.objectContaining({ id: 'a3' }))
  })

  it('searches on the server as you type, and filters by kind, favourites and tag', async () => {
    await showPanel()
    fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'IŞIK' } })
    await waitFor(() => expect(callsTo('GET', '/api/library').some((c) => c.url.searchParams.get('q') === 'IŞIK')).toBe(true))

    fireEvent.click(screen.getByRole('button', { name: 'GIF' }))
    await waitFor(() => expect(callsTo('GET', '/api/library').at(-1)!.url.searchParams.get('kind')).toBe('gif'))
    expect(screen.getByRole('button', { name: 'GIF' })).toHaveAttribute('aria-pressed', 'true')

    fireEvent.click(screen.getByRole('button', { name: 'Favourites' }))
    await waitFor(() => expect(callsTo('GET', '/api/library').at(-1)!.url.searchParams.get('favorite')).toBe('true'))

    fireEvent.click(screen.getByRole('button', { name: /#reaction/ }))
    await waitFor(() => expect(callsTo('GET', '/api/library').at(-1)!.url.searchParams.get('tag')).toBe('reaction'))

    fireEvent.click(screen.getByRole('button', { name: 'Show all' }))
    await waitFor(() => {
      const p = callsTo('GET', '/api/library').at(-1)!.url.searchParams
      expect([p.get('q'), p.get('kind'), p.get('tag'), p.get('favorite')]).toEqual([null, null, null, null])
    })
  })

  it('remembers the chosen order', async () => {
    await showPanel()
    fireEvent.change(screen.getByRole('combobox', { name: 'Sort by' }), { target: { value: 'name' } })
    await waitFor(() => expect(callsTo('GET', '/api/library').at(-1)!.url.searchParams.get('sort')).toBe('name'))
    expect(localStorage.getItem('kitcut.librarySort')).toBe('name')
  })

  it('"/" puts the cursor in the search field', async () => {
    await showPanel()
    fireEvent.keyDown(window, { key: '/' })
    await waitFor(() => expect(screen.getByRole('searchbox')).toHaveFocus())
  })

  it('stars an asset', async () => {
    routes['PUT /api/library/a3'] = () => (library[2] = { ...library[2], favorite: true })
    await showPanel()
    const star = screen.getByRole('button', { name: 'Favourite: Dance' })
    expect(star).toHaveAttribute('aria-pressed', 'false')
    fireEvent.click(star)
    await waitFor(() => expect(screen.getByRole('button', { name: 'Favourite: Dance' })).toHaveAttribute('aria-pressed', 'true'))
    expect(callsTo('PUT', '/api/library/a3')[0].body).toEqual({ favorite: true })
  })

  it('opens the details of a card: rename and tags in place', async () => {
    routes['PUT /api/library/a1'] = (_u, init) => (library[0] = { ...library[0], ...JSON.parse(String(init!.body)) })
    await showPanel()
    fireEvent.click(screen.getByRole('button', { name: /^Preview Bruh/ }))
    const details = screen.getByRole('region', { name: 'Details of Bruh' })
    const name = within(details).getByRole('textbox', { name: 'Name' })
    fireEvent.change(name, { target: { value: 'Bruh moment' } })
    fireEvent.keyDown(name, { key: 'Enter' })
    fireEvent.blur(name)
    await waitFor(() => expect(callsTo('PUT', '/api/library/a1')[0]?.body).toEqual({ name: 'Bruh moment' }))
    await screen.findByRole('region', { name: 'Details of Bruh moment' })

    const tag = screen.getByRole('combobox', { name: 'Add a tag' })
    fireEvent.change(tag, { target: { value: 'classic' } })
    fireEvent.keyDown(tag, { key: 'Enter' })
    await waitFor(() =>
      expect(callsTo('PUT', '/api/library/a1').at(-1)!.body).toEqual({ tags: ['reaction', 'classic'] }),
    )
  })

  it('shows why a delete was refused', async () => {
    routes['DELETE /api/library/a1'] = () => json({ detail: 'asset is in use by: Funny (as a clip)' }, 409)
    vi.stubGlobal('confirm', () => true)
    await showPanel()
    fireEvent.click(screen.getByRole('button', { name: /^Preview Bruh/ }))
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }))
    expect(await screen.findByText('asset is in use by: Funny (as a clip)')).toBeInTheDocument()
    expect(screen.getByText('Bruh')).toBeInTheDocument()
  })

  it('imports from a link with progress, and can cancel', async () => {
    routes['POST /api/library/import-link'] = () => ({ job_id: 'j1' })
    routes['POST /api/jobs/j1/cancel'] = () => ({ ok: true })
    await showPanel()
    fireEvent.click(screen.getByRole('button', { name: 'Add from link…' }))
    expect(screen.getByText('You are responsible for having the right to use what you download.')).toBeInTheDocument()

    fireEvent.change(screen.getByRole('textbox', { name: 'Link' }), { target: { value: 'https://example.test/v' } })
    fireEvent.change(screen.getByRole('textbox', { name: 'Tags' }), { target: { value: 'cats, #funny' } })
    fireEvent.change(screen.getByRole('textbox', { name: 'From' }), { target: { value: '1:05' } })
    fireEvent.change(screen.getByRole('textbox', { name: 'To' }), { target: { value: '70' } })
    fireEvent.click(screen.getByRole('button', { name: 'Import' }))

    await waitFor(() => expect(FakeSocket.all).toHaveLength(1))
    expect(callsTo('POST', '/api/library/import-link')[0].body).toEqual({
      url: 'https://example.test/v',
      tags: ['cats', 'funny'],
      start: 65,
      end: 70,
    })
    expect(FakeSocket.all[0].url).toMatch(/\/ws\/jobs\/j1$/)
    act(() => FakeSocket.all[0].send({ id: 'j1', state: 'running', progress: 0.4, message: 'downloading 40%', error: null }))
    expect(screen.getByRole('progressbar', { name: 'Download progress' })).toHaveAttribute('aria-valuenow', '40')
    expect(screen.getByText('downloading 40%')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(callsTo('POST', '/api/jobs/j1/cancel')).toHaveLength(1))
    act(() => FakeSocket.all[0].send({ id: 'j1', state: 'error', progress: 0.4, message: '', error: 'import cancelled' }))
    expect(await screen.findByText('Cancelled.')).toBeInTheDocument()
  })

  it('selects what a link import brought in', async () => {
    routes['POST /api/library/import-link'] = () => ({ job_id: 'j2' })
    await showPanel()
    fireEvent.click(screen.getByRole('button', { name: 'Add from link…' }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Link' }), { target: { value: 'http://127.0.0.1:9/cat.mp4' } })
    fireEvent.click(screen.getByRole('button', { name: 'Import' }))
    await waitFor(() => expect(FakeSocket.all).toHaveLength(1))
    const cat = asset('a9', { name: 'cat', origin: { type: 'link', path: null, url: 'http://127.0.0.1:9/cat.mp4', title: null } })
    library = [...library, cat]
    act(() => FakeSocket.all[0].send({ id: 'j2', state: 'done', progress: 1, message: 'done', error: null, detail: { asset: cat } }))
    expect(await screen.findByRole('region', { name: 'Details of cat' })).toBeInTheDocument()
    expect(screen.getByText(/From http:\/\/127\.0\.0\.1:9\/cat\.mp4/)).toBeInTheDocument()
  })

  it('says so when a link brings a file the library already has', async () => {
    routes['POST /api/library/import-link'] = () => ({ job_id: 'j3' })
    await showPanel()
    fireEvent.click(screen.getByRole('button', { name: 'Add from link…' }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Link' }), { target: { value: 'http://127.0.0.1:9/bruh.mp4' } })
    fireEvent.click(screen.getByRole('button', { name: 'Import' }))
    await waitFor(() => expect(FakeSocket.all).toHaveLength(1))
    const have = library[0]
    act(() =>
      FakeSocket.all[0].send({
        id: 'j3', state: 'done', progress: 1, message: 'already in the library', error: null,
        detail: { asset: have, existing: true },
      }),
    )
    expect(await screen.findByRole('region', { name: `Details of ${have.name}` })).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent(`Already in the library as “${have.name}”: nothing was added.`)
    // said once: it goes when the user moves on
    fireEvent.click(screen.getByRole('button', { name: 'Add from link…' }))
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it('refuses a link that is not http or https before asking the server', async () => {
    await showPanel()
    fireEvent.click(screen.getByRole('button', { name: 'Add from link…' }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Link' }), { target: { value: 'file:///etc/passwd' } })
    fireEvent.submit(screen.getByRole('form', { name: 'Add from link' }))
    expect(await screen.findByText('Give a link that starts with http:// or https://')).toBeInTheDocument()
    expect(callsTo('POST', '/api/library/import-link')).toHaveLength(0)
  })

  it('shows the drop folder and what "Scan now" brought in', async () => {
    const scanned = asset('a4', { name: 'wow', origin: { type: 'folder', path: '/tmp/memes/cats/wow.mp4', url: null, title: null } })
    routes['POST /api/library/folder/scan'] = () => {
      library = [...library, scanned]
      return {
        ...FOLDER,
        revision: 1,
        files: 1,
        unreadable: [{ path: '/tmp/memes/broken.mp4', reason: 'not a media file ffmpeg can read' }],
        scan: {
          at: 1_700_000_000,
          imported: [{ path: '/tmp/memes/cats/wow.mp4', id: 'a4', name: 'wow' }],
          duplicates: [],
          failed: [{ path: '/tmp/memes/broken.mp4', reason: 'not a media file ffmpeg can read' }],
          pending: [],
          more: false,
          error: null,
        },
      }
    }
    await showPanel()
    const box = screen.getByRole('region', { name: 'Drop folder' })
    await within(box).findByText('/tmp/memes')
    fireEvent.click(within(box).getByRole('button', { name: 'Scan now' }))
    expect(await within(box).findByText(/1 file added · 1 could not be read/)).toBeInTheDocument()
    expect(within(box).getByText('1 file could not be read')).toBeInTheDocument()
    expect(await screen.findByText('wow')).toBeInTheDocument()
  })

  it('moves between cards with the arrow keys without reaching the timeline', async () => {
    await showPanel()
    const outside = vi.fn()
    window.addEventListener('keydown', outside)
    const first = screen.getByRole('button', { name: /^Preview Bruh/ })
    act(() => first.focus())
    fireEvent.keyDown(first, { key: 'ArrowRight' })
    expect(screen.getByRole('button', { name: /^Preview Airhorn/ })).toHaveFocus()
    expect(outside).not.toHaveBeenCalled()
    window.removeEventListener('keydown', outside)
  })
})
