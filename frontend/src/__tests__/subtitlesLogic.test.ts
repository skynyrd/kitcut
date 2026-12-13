import { describe, expect, it } from 'vitest'
import type { ReelTranscript } from '../api'
import type { PlanPiece } from '../review/planApi'
import type { Correction, Cue, ProofreadResult, SubtitlesState, Track, UnclearSpot } from '../subtitles/api'
import { burnBox, BURN_LOOK, EM_PER_LINE } from '../subtitles/burnStyle'
import { editableText, planWordEdits, readsAs, refusal } from '../subtitles/cueEdit'
import { flagText, flagTexts, needsLook } from '../subtitles/flags'
import { changedGlossary, newCandidates, parseAliases, termKey, termOf } from '../subtitles/glossaryText'
import { choiceOf, currentOption, languageOptions } from '../subtitles/languages'
import {
  appliedGroups,
  nextAfter,
  queueItems,
  queueKey,
  sinceRun,
  unreadText,
  stillReads,
  surenessText,
  whenText,
  WordIndex,
} from '../subtitles/proofQueue'
import { cellEdit, columnsOf, cueAt, cueRows, stepRow, unbuilt, visibleRows } from '../subtitles/rows'
import { finishedTime, hearSpan } from '../subtitles/timeMap'

// ---- a typed subtitle back onto the transcript's words ------------------------------------------

describe('a spoken subtitle edited word by word', () => {
  // Whisper's words: a leading space, punctuation stuck to a word or a word of its own
  const raws = [' Bugün', ' kitcut', ' ile', ' video', ' kestim', '.']

  it('shows the words as the subtitle does: punctuation words stuck to the word before', () => {
    expect(editableText(raws)).toBe('Bugün kitcut ile video kestim.')
    expect(readsAs(raws, 'Bugün kitcut ile\nvideo kestim.')).toBe(true)
    expect(readsAs(raws, 'Bugün Kitcut ile video kestim.')).toBe(false)
  })

  it('maps a changed spelling to that word only, keeping its leading space', () => {
    expect(planWordEdits(raws, 'Bugün Kitcut ile video kestim.')).toEqual({ kind: 'edits', edits: [{ index: 1, text: ' Kitcut' }] })
    // two words in one go; line breaks and extra spaces do not count
    expect(planWordEdits(raws, ' Bugün  KitCut ile\nvidyo kestim.')).toEqual({
      kind: 'edits',
      edits: [
        { index: 1, text: ' KitCut' },
        { index: 3, text: ' vidyo' },
      ],
    })
  })

  it('changes the word before a punctuation word, the punctuation stays its own word', () => {
    expect(planWordEdits(raws, 'Bugün kitcut ile video kestik.')).toEqual({ kind: 'edits', edits: [{ index: 4, text: ' kestik' }] })
    // changing the punctuation itself is for the editor
    const p = planWordEdits(raws, 'Bugün kitcut ile video kestim!')
    expect(p).toEqual({ kind: 'joined', piece: 'kestim.' })
    expect(refusal(p)).toMatch(/editor/)
  })

  it('a word whose own text holds punctuation is changed as one', () => {
    expect(planWordEdits([' Merhaba,', ' dünya'], 'Merhaba; dünya')).toEqual({ kind: 'edits', edits: [{ index: 0, text: ' Merhaba;' }] })
  })

  it('nothing changed, words added or removed, or nothing left: no word is written', () => {
    expect(planWordEdits(raws, 'Bugün kitcut ile video kestim.')).toEqual({ kind: 'unchanged' })
    const more = planWordEdits(raws, 'Bugün kitcut ile bir video kestim.')
    expect(more).toEqual({ kind: 'count', before: 5, after: 6 })
    expect(refusal(more)).toBe('That adds 1 word. Words are added or removed in the editor; here each word can only be spelt differently.')
    expect(refusal(planWordEdits(raws, 'Bugün kitcut video.'))).toMatch(/^That removes 2 words\./)
    expect(planWordEdits(raws, '   ')).toEqual({ kind: 'empty' })
    expect(refusal({ kind: 'empty' })).toMatch(/cannot be empty/)
  })

  it('a word that is two words of text inside keeps its parts apart', () => {
    // one transcript word written as two (e.g. after a join by hand)
    expect(planWordEdits([' New York', ' City'], 'New Yorkk City')).toEqual({ kind: 'edits', edits: [{ index: 0, text: ' New Yorkk' }] })
  })
})

// ---- flags in plain words ---------------------------------------------------------------------------

describe('flags in plain words', () => {
  it('says what each flag means with the limits of the rules', () => {
    expect(flagText('fast')).toBe('Too fast to read (over 17 characters a second)')
    expect(flagText('fast', { max_cps: 15.5 })).toBe('Too fast to read (over 15.5 characters a second)')
    expect(flagText('short')).toBe('On screen less than 1 s')
    expect(flagText('long')).toBe('More than 6 s of speech in one subtitle')
    expect(flagText('long_line')).toBe('Does not fit in 2 lines of 42 characters')
    expect(flagText('too_long', { max_lines: 1, max_chars: 37 })).toBe('Does not fit in one line of 37 characters')
    expect(flagText('untranslated')).toBe('Not translated')
    expect(flagText('source_changed')).toBe('Changed by hand, then the spoken words changed: check it')
    expect(flagText('something_new')).toBe('something new')
  })

  it('says a meaning once, and only flagged subtitles are to look at', () => {
    expect(flagTexts(['long_line', 'too_long', 'fast'])).toEqual([
      'Does not fit in 2 lines of 42 characters',
      'Too fast to read (over 17 characters a second)',
    ])
    expect(needsLook(cue('a', 0, 1, 'x', ['fast']))).toBe(true)
    expect(needsLook(cue('a', 0, 1, 'x'))).toBe(false)
    expect(needsLook(null)).toBe(false)
  })
})

// ---- the queue ----------------------------------------------------------------------------------------

function fix(id: string, clipIndex: number, start: number, extra: Partial<Correction> = {}): Correction {
  return {
    id, clip_id: `c${clipIndex}`, clip_index: clipIndex, words: [[0, 0]], word_texts: [' heard'], text: 'heard',
    replacement: 'said', kind: 'spelling', confidence: 0.6, note: '', glossary: false, auto_threshold: 0.85,
    before: '', after: '', start, end: start + 0.4, status: 'suggested', ...extra,
  }
}

function spot(id: string, clipIndex: number, start: number, extra: Partial<UnclearSpot> = {}): UnclearSpot {
  return {
    id, clip_id: `c${clipIndex}`, clip_index: clipIndex, words: [[0, 1]], word_texts: [' mumble'], text: 'mumble',
    note: '', before: '', after: '', start, end: start + 0.3, status: 'open', ...extra,
  }
}

function result(corrections: Correction[], unclear: UnclearSpot[] = [], words = 10): ProofreadResult {
  return {
    created_at: 0, engine: 'claude', words, language: 'tr', warnings: [], corrections, unclear, glossary_candidates: [],
    counts: { suggested: 0, applied: 0, rejected: 0, auto: 0, total: 0, unclear: 0, glossary_candidates: 0, by_kind: {} },
  }
}

describe('the queue to check', () => {
  const r = result(
    [
      fix('late', 1, 2),
      fix('early', 0, 5),
      fix('done', 0, 1, { status: 'applied' }),
      fix('no', 0, 1, { status: 'rejected' }),
      fix('same-time', 0, 5.5),
    ],
    [spot('u1', 0, 5.5, { end: 5.9 }), spot('gone', 0, 0, { status: 'dismissed' })],
  )

  it('holds what waits, in the order of the video (a correction before an unclear spot at the same place)', () => {
    expect(queueItems(r).map((q) => q.id)).toEqual(['early', 'same-time', 'u1', 'late'])
    expect(queueItems(r, new Set(['same-time'])).map((q) => q.id)).toEqual(['early', 'u1', 'late'])
    expect(queueItems(null)).toEqual([])
  })

  it('brings up the next item once one is decided, the one before at the end', () => {
    const q = queueItems(r)
    expect(nextAfter(q, 'early')).toBe('same-time')
    expect(nextAfter(q, 'late')).toBe('u1')
    expect(nextAfter(q.slice(0, 1), 'early')).toBe(null)
  })

  it('has one key per decision', () => {
    const [f] = queueItems(r)
    const u = queueItems(r).find((q) => q.type === 'unclear')!
    expect(queueKey({ key: 'Enter' }, f)).toBe('take')
    expect(queueKey({ key: 'Enter' }, u)).toBe('type') // nothing to take at an unclear spot
    for (const key of ['Backspace', 'Delete', 'x', 'X']) expect(queueKey({ key }, f)).toBe('leave')
    expect(queueKey({ key: 'e' }, f)).toBe('type')
    expect(queueKey({ key: 'E' }, u)).toBe('type')
    expect(queueKey({ key: ' ' }, f)).toBe('hear')
    expect(queueKey({ key: 'ArrowDown' }, f)).toBe('next')
    expect(queueKey({ key: 'k' }, f)).toBe('prev')
    expect(queueKey({ key: 'Enter', metaKey: true }, f)).toBe(null)
    expect(queueKey({ key: 'q' }, f)).toBe(null)
  })

  it('says how sure and when in words', () => {
    expect(surenessText(0.95)).toBe('almost sure')
    expect(surenessText(0.8)).toBe('fairly sure')
    expect(surenessText(0.55)).toBe('not sure')
    expect(surenessText(0.2)).toBe('doubtful')
    const now = new Date(2026, 11, 12, 16, 0)
    expect(whenText(new Date(2026, 11, 12, 14, 5).getTime() / 1000, now)).toBe('today at 14:05')
    expect(whenText(new Date(2026, 11, 11, 9, 30).getTime() / 1000, now)).toBe('yesterday at 9:30')
    expect(whenText(new Date(2026, 11, 3, 18, 0).getTime() / 1000, now)).toBe('3 Dec at 18:00')
    expect(whenText(new Date(2025, 0, 3, 18, 0).getTime() / 1000, now)).toBe('3 Jan 2025 at 18:00')
  })
})

describe('the corrections made', () => {
  it('groups the same change, most repeated first, and tells the ones taken by hand', () => {
    const r = result([
      fix('a1', 0, 9, { status: 'applied', text: 'kit kat', replacement: 'Kitcut', confidence: 0.95 }),
      fix('b1', 0, 1, { status: 'applied', text: 'nasil', replacement: 'nasıl', confidence: 0.9 }),
      fix('a2', 1, 1, { status: 'applied', text: 'kit  kat', replacement: 'Kitcut', confidence: 0.5 }),
      fix('a0', 0, 3, { status: 'applied', text: 'kit kat', replacement: 'Kitcut', confidence: 0.9 }),
      fix('w', 0, 2, { status: 'suggested', text: 'kit kat', replacement: 'Kitcut' }),
    ])
    const groups = appliedGroups(r)
    expect(groups.map((g) => [g.text, g.replacement, g.fixes.map((f) => f.id), g.byHand])).toEqual([
      ['kit kat', 'Kitcut', ['a0', 'a1', 'a2'], 1],
      ['nasil', 'nasıl', ['b1'], 0],
    ])
  })
})

// ---- the transcript now ---------------------------------------------------------------------------------

function transcript(words: { text: string; start: number; removed?: boolean; hidden?: boolean }[], srcIn = 0, duration = 100): ReelTranscript {
  return {
    reel: { id: 'r', name: 'R', clip_ids: ['c0'], default_cut_params: {} as never, disabled_junctions: [] },
    clips: [
      {
        id: 'c0', src_in: srcIn, duration,
        segments: [{ id: 0, start: 0, end: 9, text: '', words: words.map((w) => ({ end: w.start + 0.3, removed: false, ...w })) }],
      } as never,
    ],
  }
}

describe('what changed since the proofreading ran', () => {
  it('finds the words an item is about and whether they still read so', () => {
    const index = new WordIndex(transcript([{ text: ' heard', start: 1 }, { text: ' mumble', start: 2 }]))
    expect(index.texts('c0', [[0, 0], [0, 1], [0, 7]])).toEqual([' heard', ' mumble', null])
    expect(stillReads(index, fix('f', 0, 1))).toBe(true)
    expect(stillReads(index, fix('f', 0, 1, { word_texts: ['heard'] }))).toBe(false) // the leading space counts
  })

  it('tells waiting and made items whose words changed since', () => {
    const t = transcript([{ text: ' said', start: 1 }, { text: ' mumble', start: 2 }, { text: ' more', start: 3 }])
    const r = result([fix('f', 0, 1)], [spot('u', 0, 2)], 2)
    expect(sinceRun(r, new WordIndex(t))).toEqual({ staleWaiting: 1, staleMade: 0 })
    // a made correction still reads what it wrote; one whose word was typed over since does not
    const made = fix('m', 0, 1, { status: 'applied', words: [[0, 0]], word_texts: [' said'] })
    const typedOver = fix('n', 0, 2, { status: 'applied', words: [[0, 1]], word_texts: [' murmur'] })
    expect(sinceRun(result([made, typedOver], [spot('u', 0, 2)], 4), new WordIndex(t))).toEqual({ staleWaiting: 0, staleMade: 1 })
    expect(sinceRun(null, new WordIndex(t))).toBe(null)
  })

  it('names the videos not proofread yet', () => {
    expect(unreadText([])).toBe(null)
    expect(unreadText([{ name: 'A007.mp4' }])).toBe('Not proofread yet: “A007.mp4”.')
    expect(unreadText([{ name: 'A007.mp4' }, { name: 'A008.mp4' }])).toBe('Not proofread yet: “A007.mp4” and 1 more video.')
    expect(unreadText([{ name: 'A007.mp4' }, { name: 'A008.mp4' }, { name: 'A009.mp4' }])).toBe(
      'Not proofread yet: “A007.mp4” and 2 more videos.',
    )
  })
})

// ---- the finished video's time ---------------------------------------------------------------------------

const PIECES: PlanPiece[] = [
  { index: 0, clip_id: 'a', out_start: 0, out_end: 2, src_start: 1, src_end: 3, frames: 50, src_frame: 25 },
  { index: 1, clip_id: 'a', out_start: 2, out_end: 5, src_start: 4, src_end: 7, frames: 75, src_frame: 100 },
  { index: 2, clip_id: 'b', out_start: 5, out_end: 8, src_start: 0, src_end: 3, frames: 75, src_frame: 0 },
]

describe('where a moment of a clip plays', () => {
  it('maps clip seconds to the finished video, a cut-out moment to the nearest kept edge', () => {
    expect(finishedTime(PIECES, 'a', 1.5)).toBe(0.5)
    expect(finishedTime(PIECES, 'a', 5)).toBe(3)
    expect(finishedTime(PIECES, 'b', 1)).toBe(6)
    expect(finishedTime(PIECES, 'a', 3.2)).toBe(2) // cut out, nearer the end of the first piece
    expect(finishedTime(PIECES, 'a', 3.9)).toBe(2) // cut out, nearer the start of the second
    expect(finishedTime(PIECES, 'z', 1)).toBe(null)
  })

  it('plays words from a second before to a second after', () => {
    const a = hearSpan(PIECES, 'a', 4.5, 5, 8)!
    expect([a.from, a.to, a.at].map((x) => Math.round(x * 100) / 100)).toEqual([1.5, 4, 2.5])
    const b = hearSpan(PIECES, 'a', 1.2, 1.5, 8)!
    expect([b.from, b.to, b.at].map((x) => Math.round(x * 100) / 100)).toEqual([0, 1.5, 0.2])
    expect(hearSpan(PIECES, 'b', 2.5, 2.9, 8)!.to).toBe(8)
    expect(hearSpan(PIECES, 'z', 1, 2, 8)).toBe(null)
  })
})

// ---- the burned-in look ---------------------------------------------------------------------------------

describe('the subtitle drawn as the export burns it in', () => {
  it('uses the renderer sizes of the frame, rounded as the .ass file has them, scaled to the screen', () => {
    // 1080p shown at half size
    const b = burnBox(1920, 1080, 960, 540)
    expect(b.lineHeight).toBeCloseTo(59 * 0.5) // Fontsize round(0.055 × 1080) = 59
    expect(b.bottom).toBeCloseTo(86 * 0.5) // MarginV round(0.08 × 1080) = 86
    expect(b.side).toBeCloseTo(115 * 0.5) // MarginL/R round(0.06 × 1920) = 115
    expect(b.fontSize).toBeCloseTo((59 * 0.5) / EM_PER_LINE)
    expect(b.outline).toBeCloseTo(2.38 * 0.5)
    expect(b.fontWeight).toBe(700)
    expect(b.fontFamily.startsWith(`"${BURN_LOOK.font}"`)).toBe(true)
    expect(b.textShadow).toContain('rgba(0, 0, 0, 0.45)')
  })

  it('takes the measured height of the font, and the stage size when the frame is unknown', () => {
    expect(burnBox(640, 360, 640, 360, BURN_LOOK, 1.21).fontSize).toBeCloseTo(20 / 1.21)
    const b = burnBox(0, 0, 400, 300)
    expect(b.lineHeight).toBe(Math.round(0.055 * 300))
  })
})

// ---- languages -------------------------------------------------------------------------------------------

describe('the languages offered', () => {
  const settings = (languages: string[], auto = false) => ({ languages, rules: {} as never, languages_auto: auto })

  it('offers the spoken language, with English, or English only, and what each sends', () => {
    const o = languageOptions('tr', settings(['tr'], true))
    expect(o.map((x) => x.label)).toEqual(['Turkish', 'Turkish + English', 'English'])
    expect(o.map(choiceOf)).toEqual([{ auto_languages: true }, { languages: ['tr', 'en'] }, { languages: ['en'] }])
    expect(currentOption(o, settings(['tr'], true))).toBe('spoken')
    expect(currentOption(o, settings(['tr', 'en']))).toBe('both')
    expect(currentOption(o, settings(['tr']))).toBe('spoken')
    expect(languageOptions('en', null).map((x) => x.label)).toEqual(['English', 'English + Turkish', 'Turkish'])
  })

  it('keeps a set chosen another way as an option', () => {
    const o = languageOptions('tr', settings(['tr', 'de']))
    expect(o.at(-1)).toEqual({ id: 'custom', label: 'Turkish + German', languages: ['tr', 'de'], auto: false })
    expect(currentOption(o, settings(['tr', 'de']))).toBe('custom')
  })
})

// ---- rows ---------------------------------------------------------------------------------------------------

function cue(id: string, start: number, end: number, text: string, flags: string[] = [], extra: Partial<Cue> = {}): Cue {
  return { id, start, end, lines: text ? [text] : [], text, lang: 'tr', flags, ...extra }
}

function track(lang: string, kind: Track['kind'], cues: Cue[]): Track {
  return { lang, name: lang === 'tr' ? 'Turkish' : 'English', kind, cues, counts: {} as never }
}

function subsState(tracks: Track[], languages: string[], builtSpoken = 'tr'): Pick<SubtitlesState, 'tracks' | 'settings' | 'built_spoken'> {
  return {
    tracks: Object.fromEntries(tracks.map((t) => [t.lang, t])),
    settings: { languages, rules: {} as never, languages_auto: false },
    built_spoken: builtSpoken,
  }
}

describe('the subtitles as rows', () => {
  const tr = track('tr', 'spoken', [cue('1', 0, 2, 'bir'), cue('2', 2.5, 4, 'iki', ['fast']), cue('3', 5, 6, 'üç')])
  const en = track('en', 'translation', [
    cue('1', 0, 2, 'one', [], { lang: 'en', source_text: 'bir', origin: 'claude' }),
    cue('2', 2.5, 4, 'two', [], { lang: 'en', source_text: 'iki', origin: 'edited' }),
    cue('3', 5, 6, '', ['untranslated'], { lang: 'en', source_text: 'üç', origin: null }),
  ])

  it('puts the spoken language first, one row per subtitle, flagged ones to look at', () => {
    const s = subsState([en, tr], ['tr', 'en'])
    const cols = columnsOf(s)
    expect(cols.map((c) => [c.lang, c.kind])).toEqual([['tr', 'spoken'], ['en', 'translation']])
    const rows = cueRows(s, cols)
    expect(rows.map((r) => [r.n, r.id, r.cells.map((c) => c?.text), r.look])).toEqual([
      [1, '1', ['bir', 'one'], false],
      [2, '2', ['iki', 'two'], true],
      [3, '3', ['üç', ''], true],
    ])
    expect(visibleRows(rows, 'look').map((r) => r.id)).toEqual(['2', '3'])
    expect(unbuilt({ ...s, settings: { ...s.settings, languages: ['tr', 'en', 'de'] } })).toEqual(['de'])
  })

  it('shows the spoken text for reference when only a translation is made', () => {
    const s = subsState([en], ['en'])
    const cols = columnsOf(s)
    expect(cols.map((c) => [c.lang, c.kind])).toEqual([['tr', 'source'], ['en', 'translation']])
    expect(cueRows(s, cols)[1].cells[0]!.text).toBe('iki')
  })

  it('finds the subtitle on screen at a time, none in a gap', () => {
    expect(cueAt(tr.cues, 0)?.id).toBe('1')
    expect(cueAt(tr.cues, 1.99)?.id).toBe('1')
    expect(cueAt(tr.cues, 2.2)).toBe(null)
    expect(cueAt(tr.cues, 5.5)?.id).toBe('3')
    expect(cueAt(tr.cues, 6)).toBe(null)
    expect(cueAt(en.cues, 5.5)).toBe(null) // no text: nothing on screen
  })

  it('moves up and down, from the playhead when nothing is selected', () => {
    const rows = cueRows(subsState([tr], ['tr']))
    expect(stepRow(rows, '1', 1)?.id).toBe('2')
    expect(stepRow(rows, '3', 1)?.id).toBe('3')
    expect(stepRow(rows, '1', -1)?.id).toBe('1')
    expect(stepRow(rows, null, 1, 2.2)?.id).toBe('2')
    expect(stepRow(rows, null, -1, 2.2)?.id).toBe('1')
    expect(stepRow(visibleRows(rows, 'look'), '1', 1, 1)?.id).toBe('2') // the row left the list
  })

  it('edits the spoken words when the subtitle names them, a translation as text, anything else in the editor', () => {
    const s = subsState([tr, en], ['tr', 'en'])
    const [spoken, translation] = columnsOf(s)
    expect(cellEdit(spoken, cue('1', 0, 1, 'bir', [], { words: [['c', 0, 0]] }), 'tr').kind).toBe('words')
    const none = cellEdit(spoken, cue('1', 0, 1, 'bir'), 'tr')
    expect(none).toMatchObject({ kind: 'none', editor: true })
    expect(cellEdit(translation, en.cues[0], 'tr').kind).toBe('translation')
    expect(cellEdit(translation, { ...en.cues[0], origin: 'same_language' }, 'tr')).toMatchObject({ kind: 'none', editor: true })
    expect(cellEdit(translation, null, 'tr')).toMatchObject({ kind: 'none', editor: false })
  })
})

// ---- the glossary --------------------------------------------------------------------------------------------

describe('the glossary as edited', () => {
  it('reads the wrong spellings typed with commas or one per line', () => {
    expect(parseAliases('final kat pro,  faynıl   kat\nfcp, ')).toEqual(['final kat pro', 'faynıl kat', 'fcp'])
  })

  it('adds, changes and deletes a term', () => {
    const g = { terms: [{ term: 'Kitcut', aliases: [], note: '' }] }
    const added = changedGlossary(g, -1, { term: 'Sony', aliases: ['soni'], note: 'camera' })
    expect(added.terms.map((t) => t.term)).toEqual(['Kitcut', 'Sony'])
    expect(changedGlossary(added, 0, { term: 'KitCut', aliases: ['kit kat'], note: '' }).terms[0].term).toBe('KitCut')
    expect(changedGlossary(added, 0, null).terms.map((t) => t.term)).toEqual(['Sony'])
    expect(g.terms).toHaveLength(1) // unchanged
  })

  it('offers only the proofreader names not known yet (Turkish i letters as one)', () => {
    expect(termKey('İstanbul')).toBe(termKey('istanbul'))
    const g = { terms: [{ term: 'Istanbul', aliases: ['stanbul'], note: '' }] }
    const c = [
      { term: 'İstanbul', heard_as: 'istambul', note: '' },
      { term: 'Mayotte', heard_as: 'Mayot', note: 'island' },
    ]
    expect(newCandidates(g, c).map((x) => x.term)).toEqual(['Mayotte'])
    expect(termOf(c[1])).toEqual({ term: 'Mayotte', aliases: ['Mayot'], note: 'island' })
    expect(termOf({ term: 'Sony', heard_as: 'sony', note: '' }).aliases).toEqual([])
  })
})
