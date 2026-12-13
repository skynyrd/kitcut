/** Text typed over some words of the transcript (a subtitle in the spoken
 *  language, or the words of a proofreading spot) turned into changes of
 *  single words (`PUT …/word-text`). Only possible when the number of words
 *  stays the same: adding or removing words is done in the editor.
 *
 *  The words are shown the way the subtitles show them (subtitles.py,
 *  `output_words` and `_join`): each word's text with its spaces collapsed,
 *  words separated by one space, and a word that is only punctuation stuck to
 *  the word before it. A changed piece of text is mapped back to the word it
 *  came from; a word keeps its leading space (as the editor and the
 *  proofreader do). DOM-free. */

/** Letters and digits in any script: what Python's `\w` (minus "_") is. */
const PUNCT_ONLY = /^[^\p{L}\p{N}]+$/u

export function isPunctOnly(text: string): boolean {
  return PUNCT_ONLY.test(text)
}

/** A word's text as a subtitle shows it: spaces collapsed, none around it. */
export function shownWord(raw: string): string {
  return raw.split(/\s+/).filter(Boolean).join(' ')
}

/** The spaces in front of a word's text (Whisper writes " word"). */
export function leadOf(raw: string): string {
  return raw.slice(0, raw.length - raw.trimStart().length)
}

/** One piece of the shown text between spaces, and the words it is made of:
 *  [word index, part of that word]. */
interface Piece {
  text: string
  from: { word: number; part: number }[]
}

function piecesOf(raws: string[]): Piece[] {
  const out: Piece[] = []
  raws.forEach((raw, word) => {
    const parts = shownWord(raw).split(' ').filter(Boolean)
    parts.forEach((text, part) => {
      // whole punctuation words stick to the word before (subtitles._join)
      if (part === 0 && parts.length === 1 && out.length && isPunctOnly(text)) {
        const last = out[out.length - 1]
        last.text += text
        last.from.push({ word, part })
      } else {
        out.push({ text, from: [{ word, part }] })
      }
    })
  })
  return out
}

/** The words as the person sees them and edits them. */
export function editableText(raws: string[]): string {
  return piecesOf(raws)
    .map((p) => p.text)
    .join(' ')
}

/** Do these words still read `shown` (a subtitle built from them)? Spaces do
 *  not count: a line break may put one before a punctuation word. */
export function readsAs(raws: string[], shown: string): boolean {
  return editableText(raws).replace(/\s+/g, '') === shown.replace(/\s+/g, '')
}

export type WordEditPlan =
  | { kind: 'unchanged' }
  /** `index`: position among the given words; `text`: its whole new text */
  | { kind: 'edits'; edits: { index: number; text: string }[] }
  /** words were added or removed (pieces between spaces: before → after) */
  | { kind: 'count'; before: number; after: number }
  /** a change to punctuation that is a word of its own, or that spans two words */
  | { kind: 'joined'; piece: string }
  | { kind: 'empty' }

/** What to change to make the words read `typed`. */
export function planWordEdits(raws: string[], typed: string): WordEditPlan {
  const next = typed.split(/\s+/).filter(Boolean)
  if (!next.length) return { kind: 'empty' }
  const pieces = piecesOf(raws)
  if (next.length !== pieces.length) return { kind: 'count', before: pieces.length, after: next.length }
  // the new parts of every word
  const parts: (string[] | null)[] = raws.map(() => null)
  for (let i = 0; i < pieces.length; i++) {
    const p = pieces[i]
    let typed = next[i]
    if (p.text === typed) continue
    if (p.from.length !== 1) {
      // a word with punctuation words stuck to it ("Kitcut" ","): the
      // punctuation stays as it is, the word before it can change
      const tail = p.from
        .slice(1)
        .map(({ word }) => shownWord(raws[word]))
        .join('')
      if (!typed.endsWith(tail) || typed.length === tail.length) return { kind: 'joined', piece: p.text }
      typed = typed.slice(0, typed.length - tail.length)
    }
    const { word, part } = p.from[0]
    if (!parts[word]) parts[word] = shownWord(raws[word]).split(' ')
    parts[word]![part] = typed
  }
  const edits: { index: number; text: string }[] = []
  parts.forEach((ps, index) => {
    if (!ps) return
    const text = leadOf(raws[index]) + ps.join(' ')
    if (text !== raws[index]) edits.push({ index, text })
  })
  return edits.length ? { kind: 'edits', edits } : { kind: 'unchanged' }
}

/** Why typed text cannot be written into the words, for the person. */
export function refusal(plan: WordEditPlan): string | null {
  switch (plan.kind) {
    case 'count': {
      const d = plan.after - plan.before
      const n = Math.abs(d)
      return `That ${d > 0 ? 'adds' : 'removes'} ${n} ${n === 1 ? 'word' : 'words'}. Words are added or removed in the editor; here each word can only be spelt differently.`
    }
    case 'joined':
      return `The punctuation in “${plan.piece}” is a word of its own in the transcript; change it in the editor.`
    case 'empty':
      return 'The text cannot be empty. To take words out, remove them in the editor.'
    default:
      return null
  }
}
