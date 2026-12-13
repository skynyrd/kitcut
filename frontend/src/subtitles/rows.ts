/** The subtitles as the screen lists them: one row per cue, the languages
 *  side by side (the spoken one first), and the cue on screen at a time.
 *  A translated track has one cue per spoken cue, with the same id
 *  (subtitle_store.build_reel_subtitles). DOM-free. */
import type { Cue, SubtitlesState, Track } from './api'
import { needsLook } from './flags'
import { langName } from './languages'

export interface Column {
  lang: string
  name: string
  /** spoken: the transcript's words; translation: Claude's or the person's
   *  text; source: the spoken text of a translation whose spoken language is
   *  not one of the video's subtitles (shown for reference, not editable) */
  kind: 'spoken' | 'translation' | 'source'
}

export interface CueRow {
  id: string
  n: number // 1-based
  start: number
  end: number
  /** one per column (null: that language has no cue here) */
  cells: (Cue | null)[]
  look: boolean // some language's cue is flagged
}

/** The columns: the spoken language first, then the others in the order of
 *  the settings. Without a spoken track, its text is shown from the first
 *  translation's source. */
export function columnsOf(state: Pick<SubtitlesState, 'tracks' | 'settings' | 'built_spoken'>): Column[] {
  const tracks = Object.values(state.tracks)
  const order = state.settings.languages
  const rank = (t: Track) => (t.kind === 'spoken' ? -1 : order.includes(t.lang) ? order.indexOf(t.lang) : order.length)
  const sorted = [...tracks].sort((a, b) => rank(a) - rank(b) || a.lang.localeCompare(b.lang))
  const cols: Column[] = sorted.map((t) => ({ lang: t.lang, name: t.name || langName(t.lang), kind: t.kind }))
  if (cols.length && !cols.some((c) => c.kind === 'spoken') && state.built_spoken) {
    cols.unshift({ lang: state.built_spoken, name: langName(state.built_spoken), kind: 'source' })
  }
  return cols
}

/** The source column's text of a row: the spoken text a translation was made from. */
export function sourceCue(row: CueRow, columns: Column[]): Cue | null {
  for (let i = 0; i < columns.length; i++) {
    const c = row.cells[i]
    if (columns[i].kind === 'translation' && c) {
      return { ...c, text: c.source_text ?? '', lines: c.source_text ? [c.source_text] : [], flags: [], origin: null }
    }
  }
  return null
}

export function cueRows(state: Pick<SubtitlesState, 'tracks' | 'settings' | 'built_spoken'>, columns = columnsOf(state)): CueRow[] {
  const byLang = columns.map((col) => (col.kind === 'source' ? null : (state.tracks[col.lang]?.cues ?? [])))
  const spine = byLang.find((l) => l && l.length) ?? []
  const maps = byLang.map((list) => (list ? new Map(list.map((c) => [c.id, c])) : null))
  return spine.map((first, i) => {
    const cells = maps.map((m) => (m ? (m.get(first.id) ?? null) : null))
    const row: CueRow = { id: first.id, n: i + 1, start: first.start, end: first.end, cells, look: false }
    const src = columns.findIndex((c) => c.kind === 'source')
    if (src >= 0) row.cells[src] = sourceCue(row, columns)
    row.look = cells.some((c) => needsLook(c))
    return row
  })
}

export type RowFilter = 'all' | 'look'

export function visibleRows(rows: CueRow[], filter: RowFilter): CueRow[] {
  return filter === 'look' ? rows.filter((r) => r.look) : rows
}

/** The cue on screen at time t (cues are in time order and do not overlap), or null. */
export function cueAt(cues: Cue[], t: number): Cue | null {
  let lo = 0
  let hi = cues.length - 1
  let found = -1
  while (lo <= hi) {
    const mid = (lo + hi) >> 1
    if (cues[mid].start <= t + 1e-6) {
      found = mid
      lo = mid + 1
    } else hi = mid - 1
  }
  if (found < 0) return null
  const c = cues[found]
  return t < c.end - 1e-6 && c.lines.length ? c : null
}

/** The row to select after moving by `dir` from row `id` in `list`. When that
 *  row is not in the list (filtered out, or none selected): the first row
 *  after time `t` (dir 1) or the last one before it (dir -1). */
export function stepRow(list: CueRow[], id: string | null, dir: 1 | -1, t = dir === 1 ? -Infinity : Infinity): CueRow | null {
  if (!list.length) return null
  const i = id == null ? -1 : list.findIndex((r) => r.id === id)
  if (i >= 0) return list[Math.min(Math.max(i + dir, 0), list.length - 1)]
  if (dir === 1) return list.find((r) => r.start > t) ?? list[list.length - 1]
  for (let k = list.length - 1; k >= 0; k--) if (list[k].start < t) return list[k]
  return list[0]
}

/** What editing a cell does: the spoken language's words are changed in the
 *  transcript one by one (when the cue names its words), a translation is
 *  changed as text; anything else is done in the editor. */
export type CellEdit =
  | { kind: 'words'; cue: Cue }
  | { kind: 'translation'; cue: Cue }
  | { kind: 'none'; reason: string; editor: boolean }

export function cellEdit(col: Column, cue: Cue | null, spoken: string | null): CellEdit {
  if (!cue) return { kind: 'none', reason: 'There is no subtitle here in this language.', editor: false }
  if (col.kind === 'source' || col.kind === 'spoken') {
    if (col.kind === 'spoken' && cue.words?.length) return { kind: 'words', cue }
    return {
      kind: 'none',
      reason: `The ${col.name} words come from the transcript and cannot be changed from this subtitle; change them in the editor.`,
      editor: true,
    }
  }
  if (cue.origin === 'same_language') {
    return {
      kind: 'none',
      reason: `This part is spoken in ${col.name}: its words come from the transcript${spoken ? ` (change them in the ${langName(spoken)} column or in the editor)` : '; change them in the editor'}.`,
      editor: true,
    }
  }
  return { kind: 'translation', cue }
}

/** The configured languages that have no built track yet. */
export function unbuilt(state: Pick<SubtitlesState, 'tracks' | 'settings'>): string[] {
  return state.settings.languages.filter((l) => !state.tracks[l])
}
