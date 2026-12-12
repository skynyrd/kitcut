/** The proofreading result as the screen uses it (proofread.py): the queue of
 *  what waits for the person, the keys that decide, the corrections already
 *  made grouped for skimming, and what changed in the transcript since the
 *  proofreading ran. DOM-free. */
import type { ReelTranscript, Segment, Word } from '../api'
import type { Correction, ProofreadResult, SegWord, UnclearSpot } from './api'

// ---- the queue --------------------------------------------------------------------------

export type QueueItem = { type: 'fix'; id: string; fix: Correction } | { type: 'unclear'; id: string; spot: UnclearSpot }

function place(it: QueueItem): [number, number, number] {
  const x = it.type === 'fix' ? it.fix : it.spot
  return [x.clip_index, x.start, x.end]
}

/** What waits for the person, in the order of the video: every suggested
 *  correction (the sure ones were made already when the proofreading ran
 *  with them) and every unclear spot not dismissed. `hide`: decided on the
 *  screen, the server's answer not in yet. */
export function queueItems(result: ProofreadResult | null, hide: ReadonlySet<string> = new Set()): QueueItem[] {
  if (!result) return []
  const items: QueueItem[] = []
  for (const fix of result.corrections) {
    if (fix.status === 'suggested' && !hide.has(fix.id)) items.push({ type: 'fix', id: fix.id, fix })
  }
  for (const spot of result.unclear) {
    if (spot.status === 'open' && !hide.has(spot.id)) items.push({ type: 'unclear', id: spot.id, spot })
  }
  return items.sort((a, b) => {
    const [ca, sa, ea] = place(a)
    const [cb, sb, eb] = place(b)
    return ca - cb || sa - sb || ea - eb || (a.type === b.type ? 0 : a.type === 'fix' ? -1 : 1)
  })
}

/** The item that comes up once `id` is decided: the one after it, or the one
 *  before when it was the last; null when nothing is left. */
export function nextAfter(queue: QueueItem[], id: string): string | null {
  const i = queue.findIndex((q) => q.id === id)
  if (i < 0) return queue[0]?.id ?? null
  return queue[i + 1]?.id ?? queue[i - 1]?.id ?? null
}

export type QueueAction = 'take' | 'leave' | 'type' | 'hear' | 'next' | 'prev'

/** One key per decision. Enter takes the suggestion (at an unclear spot,
 *  which has none, it starts typing); Backspace, Delete or X leaves the words
 *  as they are; E types the right text; Space hears the moment; ↓ ↑ (or J K)
 *  go through the queue without deciding. */
export function queueKey(
  e: { key: string; metaKey?: boolean; ctrlKey?: boolean; altKey?: boolean },
  item: QueueItem | null,
): QueueAction | null {
  if (e.metaKey || e.ctrlKey || e.altKey) return null
  switch (e.key) {
    case 'Enter':
      return item?.type === 'unclear' ? 'type' : 'take'
    case 'Backspace':
    case 'Delete':
    case 'x':
    case 'X':
      return 'leave'
    case 'e':
    case 'E':
      return 'type'
    case ' ':
      return 'hear'
    case 'ArrowDown':
    case 'j':
      return 'next'
    case 'ArrowUp':
    case 'k':
      return 'prev'
    default:
      return null
  }
}

// ---- wording ----------------------------------------------------------------------------------

export const KIND_TEXT: Record<string, string> = {
  punctuation: 'Punctuation',
  casing: 'Capital letters',
  spacing: 'Words joined or split',
  spelling: 'Spelling',
  term: 'Name or term',
  spoken_form: 'Spoken form written out',
  misheard: 'Misheard word',
}

export function kindText(kind: string): string {
  return KIND_TEXT[kind] ?? kind.replace(/_/g, ' ')
}

/** How sure the proofreader is, in words. */
export function surenessText(confidence: number): string {
  if (confidence >= 0.9) return 'almost sure'
  if (confidence >= 0.75) return 'fairly sure'
  if (confidence >= 0.5) return 'not sure'
  return 'doubtful'
}

/** When it ran, for a person: "today at 14:05", "yesterday at 9:30", "3 Dec at 18:00". */
export function whenText(epochSeconds: number, now: Date = new Date()): string {
  const d = new Date(epochSeconds * 1000)
  const hm = `${d.getHours()}:${String(d.getMinutes()).padStart(2, '0')}`
  const day = (x: Date) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime()
  const days = Math.round((day(now) - day(d)) / 86400000)
  if (days === 0) return `today at ${hm}`
  if (days === 1) return `yesterday at ${hm}`
  const month = d.toLocaleString('en-GB', { month: 'short' })
  const year = d.getFullYear() !== now.getFullYear() ? ` ${d.getFullYear()}` : ''
  return `${d.getDate()} ${month}${year} at ${hm}`
}

// ---- corrections made -----------------------------------------------------------------------------

export interface FixGroup {
  key: string
  text: string // as heard
  replacement: string
  kind: string
  fixes: Correction[] // in the order of the video
  /** made by the person from the queue (below the proofreader's own bar), not on their own */
  byHand: number
}

/** Made on its own: sure enough for the rules of automatic mode. */
export function madeOnItsOwn(c: Correction): boolean {
  return c.confidence >= c.auto_threshold
}

function squash(s: string): string {
  return s.split(/\s+/).filter(Boolean).join(' ')
}

/** The corrections in the clips, one group per repeated change (the same
 *  words heard, the same text written): the most repeated first, then in the
 *  order of the video. */
export function appliedGroups(result: ProofreadResult | null): FixGroup[] {
  if (!result) return []
  const groups = new Map<string, FixGroup>()
  const applied = result.corrections
    .filter((c) => c.status === 'applied')
    .sort((a, b) => a.clip_index - b.clip_index || a.start - b.start)
  for (const c of applied) {
    const text = squash(c.text)
    const replacement = squash(c.replacement)
    const key = `${text}\u0000${replacement}`
    let g = groups.get(key)
    if (!g) {
      g = { key, text, replacement, kind: c.kind, fixes: [], byHand: 0 }
      groups.set(key, g)
    }
    g.fixes.push(c)
    if (!madeOnItsOwn(c)) g.byHand++
  }
  const order = [...groups.values()]
  const first = new Map(order.map((g, i) => [g.key, i]))
  return order.sort((a, b) => b.fixes.length - a.fixes.length || first.get(a.key)! - first.get(b.key)!)
}

// ---- the transcript now ---------------------------------------------------------------------------

/** The reel's words by clip and segment, to look up what a word reads now. */
export class WordIndex {
  private readonly clips = new Map<string, Map<number, Segment>>()

  constructor(transcript: Pick<ReelTranscript, 'clips'> | null) {
    for (const c of transcript?.clips ?? []) {
      const segs = new Map<number, Segment>()
      for (const s of c.segments) segs.set(s.id, s)
      this.clips.set(c.id, segs)
    }
  }

  word(clipId: string, segId: number, idx: number): Word | null {
    return this.clips.get(clipId)?.get(segId)?.words[idx] ?? null
  }

  /** The texts of these words now (null for a word that is gone). */
  texts(clipId: string, refs: SegWord[]): (string | null)[] {
    return refs.map(([s, i]) => this.word(clipId, s, i)?.text ?? null)
  }

  has(clipId: string): boolean {
    return this.clips.has(clipId)
  }
}

/** Do the words still read what the item recorded (the proofreader's own
 *  check before it changes anything: exact texts, leading spaces included)? */
export function stillReads(index: WordIndex, item: Pick<Correction, 'clip_id' | 'words' | 'word_texts'>): boolean {
  const now = index.texts(item.clip_id, item.words)
  return now.length === item.word_texts.length && now.every((t, i) => t !== null && t === item.word_texts[i])
}

export interface SinceRun {
  /** waiting items whose words changed since: taking them would be refused */
  staleWaiting: number
  /** corrections made whose words changed since: they cannot be undone here */
  staleMade: number
}

/** What changed since the proofreading ran in the words it spoke about.
 *  (Which clips it has not read at all the server says: `unread_clips`.) */
export function sinceRun(result: ProofreadResult | null, index: WordIndex): SinceRun | null {
  if (!result) return null
  let staleWaiting = 0
  let staleMade = 0
  for (const c of result.corrections) {
    if (c.status === 'rejected' || !index.has(c.clip_id)) continue
    const ok = stillReads(index, c)
    if (c.status === 'suggested' && !ok) staleWaiting++
    if (c.status === 'applied' && !ok) staleMade++
  }
  for (const u of result.unclear) {
    if (u.status === 'open' && index.has(u.clip_id) && !stillReads(index, u)) staleWaiting++
  }
  return { staleWaiting, staleMade }
}

/** "Not proofread yet: “A001.mp4” and 2 more videos." */
export function unreadText(clips: { name: string }[]): string | null {
  if (!clips.length) return null
  const more = clips.length - 1
  return `Not proofread yet: “${clips[0].name}”${more > 0 ? ` and ${more} more ${more === 1 ? 'video' : 'videos'}` : ''}.`
}
