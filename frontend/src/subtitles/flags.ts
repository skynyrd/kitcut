/** What the server's flags on a subtitle mean, said plainly (the cue builder
 *  in subtitles.py sets fast, short, long and long_line on the spoken
 *  language; subtitle_store.py and subtitle_translate.py set untranslated,
 *  too_long, fast and source_changed on a translation). DOM-free. */
import type { Cue, CueRules } from './api'

const DEFAULT_RULES: Pick<CueRules, 'max_lines' | 'max_chars' | 'min_duration' | 'max_duration' | 'max_cps'> = {
  max_lines: 2,
  max_chars: 42,
  min_duration: 1,
  max_duration: 6,
  max_cps: 17,
}

function num(v: number): string {
  return Number.isInteger(v) ? String(v) : String(Math.round(v * 10) / 10)
}

function lines(n: number): string {
  return n === 1 ? 'one line' : `${n} lines`
}

/** One flag in plain words; the limits come from the subtitles' rules. */
export function flagText(flag: string, rules: Partial<CueRules> = DEFAULT_RULES): string {
  const r = { ...DEFAULT_RULES, ...rules }
  switch (flag) {
    case 'untranslated':
      return 'Not translated'
    case 'fast':
      return `Too fast to read (over ${num(r.max_cps)} characters a second)`
    case 'short':
      return `On screen less than ${num(r.min_duration)} s`
    case 'long':
      return `More than ${num(r.max_duration)} s of speech in one subtitle`
    case 'long_line':
    case 'too_long':
      return `Does not fit in ${lines(r.max_lines)} of ${num(r.max_chars)} characters`
    case 'source_changed':
      return 'Changed by hand, then the spoken words changed: check it'
    default:
      return flag.replace(/_/g, ' ')
  }
}

export function flagTexts(flags: string[] | undefined, rules?: Partial<CueRules>): string[] {
  return [...new Set((flags ?? []).map((f) => flagText(f, rules)))]
}

/** Worth a look: the server flagged it. */
export function needsLook(cue: Cue | null | undefined): boolean {
  return !!cue && cue.flags.length > 0
}
