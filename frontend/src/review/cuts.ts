/** The cuts of a plan as the review list shows them: wording, filtering,
 *  which one is current, stepping from one to the next. DOM-free. */
import type { PlanSeam, SeamKind } from './planApi'

/** What a planner flag means, said for the person editing the video
 *  (engine/planner.py sets them). Flags not listed here are not shown. */
export const FLAG_TEXT: Record<string, string> = {
  short_pause: 'Pause shorter than usual',
  breath_kept: 'Breath kept',
  breath_cut: 'Cuts through a breath',
  breath_close: 'Cut right at the word to leave out a breath',
  room_tone: 'Breath replaced by the room’s own quiet',
  no_room_tone: 'No quiet stretch nearby to cover the breath',
  mid_speech: 'Cut inside a word or phrase',
  no_valley: 'No quiet moment to cut at',
  no_quiet: 'Not quiet at the cut',
  level_jump: 'Voice gets louder or softer here',
  choppy: 'Very short piece next to it',
  clipped: 'May clip a word',
  leak: 'Removed sound may be heard',
  ambiguous: 'Unclear where the removed words end',
  nonspeech: 'Next to a part without speech',
  manual: 'Cut placed by hand in the editor',
  no_material: 'Too little room to blend the two clips',
}

// shown elsewhere ("adjusted": the marker) or said by another flag ("tight")
const QUIET_FLAGS = new Set(['adjusted', 'tight'])

export function flagTexts(flags: string[]): string[] {
  const out: string[] = []
  for (const f of flags) {
    if (QUIET_FLAGS.has(f)) continue
    out.push(FLAG_TEXT[f] ?? f.replace(/_/g, ' '))
  }
  return out
}

export const KIND_TEXT: Record<SeamKind, string> = {
  pause: 'in a pause',
  tight: 'inside speech',
  junction: 'between two clips',
}

export type CutFilter = 'all' | 'check'

/** Still to be heard: the planner is unsure about it and it is not marked checked. */
export function needsCheck(s: PlanSeam, checked: ReadonlySet<string>): boolean {
  return s.review && !checked.has(s.key)
}

export function toCheckCount(seams: PlanSeam[], checked: ReadonlySet<string>): number {
  let n = 0
  for (const s of seams) if (needsCheck(s, checked)) n++
  return n
}

/** The cuts the list shows, in playing order. */
export function visibleCuts(seams: PlanSeam[], filter: CutFilter, checked: ReadonlySet<string>): PlanSeam[] {
  const ordered = isOrdered(seams) ? seams : [...seams].sort((a, b) => a.at - b.at)
  return filter === 'check' ? ordered.filter((s) => needsCheck(s, checked)) : ordered
}

function isOrdered(seams: PlanSeam[]): boolean {
  for (let i = 1; i < seams.length; i++) if (seams[i].at < seams[i - 1].at) return false
  return true
}

/** Index (into `seams`, in playing order) of the first cut at or after t. */
export function firstAtOrAfter(seams: PlanSeam[], t: number): number {
  let lo = 0
  let hi = seams.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (seams[mid].at < t) lo = mid + 1
    else hi = mid
  }
  return lo
}

/** The cut nearest to time t (the one being heard around the playhead), or -1. */
export function nearestCut(seams: PlanSeam[], t: number): number {
  if (!seams.length) return -1
  const i = firstAtOrAfter(seams, t)
  if (i === 0) return 0
  if (i === seams.length) return seams.length - 1
  return t - seams[i - 1].at <= seams[i].at - t ? i - 1 : i
}

/** The next (dir 1) or previous (dir -1) cut that passes `wanted`, from the
 *  cut `from` when one is current, else from time t. -1 when there is none. */
export function stepCut(
  seams: PlanSeam[],
  from: number | null,
  t: number,
  dir: 1 | -1,
  wanted: (s: PlanSeam) => boolean = () => true,
): number {
  let i: number
  if (from != null && from >= 0 && from < seams.length) i = from + dir
  else if (dir === 1) i = firstAtOrAfter(seams, t + 0.05)
  else i = firstAtOrAfter(seams, t - 0.05) - 1
  for (; i >= 0 && i < seams.length; i += dir) if (wanted(seams[i])) return i
  return -1
}

/** The words of a cut: the text before, what was taken out, the text after;
 *  with `words`, only the last words before and the first words after (the
 *  ones next to the cut), marked with … where text was left out. */
export function cutWords(s: PlanSeam, words = Infinity): { before: string; removed: string; after: string } {
  return {
    before: lastWords((s.left_text ?? '').trim(), words),
    removed: (s.removed_text ?? '').trim(),
    after: firstWords((s.right_text ?? '').trim(), words),
  }
}

function split(text: string): string[] {
  return text.split(/\s+/).filter(Boolean)
}

export function lastWords(text: string, n: number): string {
  const w = split(text)
  return w.length > n ? `…${w.slice(w.length - n).join(' ')}` : w.join(' ')
}

export function firstWords(text: string, n: number): string {
  const w = split(text)
  return w.length > n ? `${w.slice(0, n).join(' ')}…` : w.join(' ')
}
