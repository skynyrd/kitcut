/** What the screen says about a short and its file, and which shorts need a
 *  render. Plain sentences; the server's own words where it gives them.
 *  DOM-free. */
import type { ProposalSummary, Quality, ShortRow } from './shortsApi'

export type RenderState = 'hidden' | 'none' | 'missing' | 'stale' | 'current'

export function renderState(s: Pick<ShortRow, 'hidden' | 'render'>): RenderState {
  if (s.hidden) return 'hidden'
  if (!s.render) return 'none'
  if (!s.render.exists) return 'missing'
  return s.render.up_to_date ? 'current' : 'stale'
}

export const RENDER_STATE_TEXT: Record<RenderState, string> = {
  hidden: 'Cannot be rendered while it is hidden',
  none: 'Not rendered yet',
  missing: 'The rendered file is gone (moved or deleted)',
  stale: 'Made from an earlier edit',
  current: 'Rendered, up to date',
}

/** A short label for the list. */
export const RENDER_STATE_TAG: Record<RenderState, string> = {
  hidden: 'hidden',
  none: 'not rendered',
  missing: 'file gone',
  stale: 'earlier edit',
  current: 'rendered',
}

/** The shorts "Render all" renders: shown, and without an up-to-date file;
 *  in playing order. */
export function needingRender<T extends Pick<ShortRow, 'hidden' | 'render'>>(shorts: T[]): T[] {
  return shorts.filter((s) => {
    const st = renderState(s)
    return st === 'none' || st === 'missing' || st === 'stale'
  })
}

export function originText(s: Pick<ShortRow, 'origin' | 'edited'>): string {
  if (s.origin === 'manual') return 'Made by hand'
  return s.edited ? 'Proposed by Claude, changed by hand' : 'Proposed by Claude'
}

/** What happened to its edges because of the cuts (empty when nothing did). */
export function movedNotes(s: Pick<ShortRow, 'start_moved' | 'end_moved'>): string[] {
  const out: string[] = []
  if (s.start_moved) out.push('Its start had to move: the moment it started at was cut, so it starts at the next moment kept.')
  if (s.end_moved) out.push('Its end had to move: the moment it ended at was cut, so it ends at the last moment kept.')
  return out
}

export function hiddenText(reason: string): string {
  return `Hidden: ${reason}. It comes back when the edit is changed back.`
}

/** A length: "27.2 s" under a minute, "1:05.2" from a minute on. */
export function fmtLength(s: number | null): string {
  if (s == null || !Number.isFinite(s)) return '–'
  const tenths = Math.round(s * 10) // rounded first: 59.96 is "1:00.0", not "0:60.0"
  if (tenths < 600) return `${(tenths / 10).toFixed(1)} s`
  const m = Math.floor(tenths / 600)
  return `${m}:${((tenths - m * 600) / 10).toFixed(1).padStart(4, '0')}`
}

export function fmtBytes(n: number): string {
  if (!Number.isFinite(n) || n < 0) return '–'
  if (n < 1000) return `${n} B`
  if (n < 1e6) return `${(n / 1e3).toFixed(0)} kB`
  if (n < 1e9) return `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB`
  return `${(n / 1e9).toFixed(2)} GB`
}

export function scoreText(score: number | null): string | null {
  if (score == null || !Number.isFinite(score)) return null
  return `${Math.round(Math.min(1, Math.max(0, score)) * 100)} %`
}

export const QUALITIES: { id: Quality; label: string; title: string }[] = [
  { id: 'draft', label: 'Draft', title: 'Quick, to look at it' },
  { id: 'good', label: 'Good', title: 'Smaller file' },
  { id: 'high', label: 'High', title: 'For posting' },
]

export function qualityLabel(q: Quality): string {
  return QUALITIES.find((x) => x.id === q)?.label.toLowerCase() ?? q
}

function plural(n: number, one: string, many: string): string {
  return `${n} ${n === 1 ? one : many}`
}

/** What the last "Find the best moments" did, in a sentence. */
export function proposalHeadline(p: ProposalSummary): string {
  if (p.proposed > 0) {
    const parts = [`${plural(p.proposed, 'short', 'shorts')} proposed`]
    if (p.kept) parts.push(`${plural(p.kept, 'short', 'shorts')} made or changed by hand kept`)
    if (p.replaced) parts.push(`${plural(p.replaced, 'earlier proposal', 'earlier proposals')} replaced`)
    return `${parts.join(', ')}.`
  }
  return 'Nothing new was proposed.'
}

/** When it ran and with what, in a line. */
export function proposalFacts(p: ProposalSummary, now = Date.now()): string {
  const when = new Date(p.at * 1000)
  const sameDay = new Date(now).toDateString() === when.toDateString()
  const at = sameDay
    ? when.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    : when.toLocaleString([], { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
  const s = p.settings
  return `${sameDay ? 'Today' : ''} ${at} · asked for ${p.asked}, ${s.min_s}–${s.max_s} s long`.trim()
}

/** The name of a language code ("tr" → "Turkish"). */
export function languageName(code: string): string {
  try {
    const name = new Intl.DisplayNames(['en'], { type: 'language' }).of(code)
    if (name && name !== code) return name
  } catch {
    /* an unknown code */
  }
  return code
}
