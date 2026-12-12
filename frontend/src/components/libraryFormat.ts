import type { AssetKind, LibraryAsset } from '../api'

/** Short length for a card: "3.2s", "12s", "1:05". */
export function fmtDuration(d: number | null | undefined): string {
  if (d == null || !Number.isFinite(d)) return ''
  if (d < 10) return `${d.toFixed(1)}s`
  if (d < 60) return `${Math.round(d)}s`
  const m = Math.floor(d / 60)
  const s = Math.round(d - m * 60)
  return s === 60 ? `${m + 1}:00` : `${m}:${String(s).padStart(2, '0')}`
}

/** A time for trims and parts: "4.25", "1:05.50". */
export function fmtClock(t: number): string {
  const sign = t < 0 ? '-' : ''
  t = Math.abs(t)
  const m = Math.floor(t / 60)
  const s = t - m * 60
  if (!m) return `${sign}${s.toFixed(2)}`
  return `${sign}${m}:${s.toFixed(2).padStart(5, '0')}`
}

/** "83", "1:23", "1:02:03", "1.5" -> seconds; "" -> null; anything else -> NaN. */
export function parseClock(text: string): number | null {
  const t = text.trim().replace(',', '.')
  if (!t) return null
  if (!/^\d+(\.\d*)?$|^\d+:\d{1,2}(\.\d*)?$|^\d+:\d{1,2}:\d{1,2}(\.\d*)?$/.test(t)) return NaN
  return t.split(':').reduce((acc, part) => acc * 60 + Number(part), 0)
}

export const KIND_LABEL: Record<AssetKind, string> = {
  video: 'Video',
  gif: 'GIF',
  image: 'Image',
  audio: 'Sound',
}

export const KIND_ICON: Record<AssetKind, string> = {
  video: '🎬',
  gif: '🔁',
  image: '🖼',
  audio: '🔊',
}

/** Seconds an asset plays for with its default trim (null: a still image). */
export function trimmedLength(a: LibraryAsset): number | null {
  if (a.kind === 'image' || a.duration == null) return null
  const lo = a.trim_in ?? 0
  const hi = a.trim_out ?? a.duration
  return Math.max(0, hi - lo)
}

export function isTrimmed(a: LibraryAsset): boolean {
  return (a.trim_in ?? 0) > 0 || a.trim_out != null
}

/** Where an asset came from, in a few words. */
export function originText(a: LibraryAsset): string {
  const o = a.origin
  if (!o || o.type === 'upload') return 'Added by upload'
  if (o.type === 'folder') return `From the drop folder${o.path ? `: ${o.path}` : ''}`
  return `From ${o.title ? `“${o.title}”, ` : ''}${o.url ?? 'a link'}`
}

/** Tags typed as text: split on commas, trimmed, without a leading #. */
export function splitTags(text: string): string[] {
  return text
    .split(',')
    .map((t) => t.trim().replace(/^#+/, '').trim())
    .filter(Boolean)
}

/** Case-insensitive "same tag" the way the server compares them (Turkish i
 *  forms and accents ignored). */
export function foldTag(text: string): string {
  return text
    .replace(/[İIı]/g, 'i')
    .normalize('NFKD')
    .replace(/[̀-ͯ]/g, '')
    .toLowerCase()
}

/** True when the key press happened in a text field (shortcuts stay out). */
export function isTyping(el: Element | null): boolean {
  if (!el) return false
  const tag = el.tagName
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (el as HTMLElement).isContentEditable
}
