/** The glossary's terms as the screen edits them (glossary.py stores and
 *  checks them). DOM-free. */
import type { Glossary, GlossaryCandidate, GlossaryTerm } from './api'

/** The comparison key glossary.key uses: lower case, I/İ/ı/i as one letter,
 *  punctuation as spaces. */
export function termKey(text: string): string {
  return text
    .replace(/[Iİı]/g, 'i')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim()
}

/** "final kat pro, faynıl kat" → ["final kat pro", "faynıl kat"] */
export function parseAliases(text: string): string[] {
  return text
    .split(/[,\n]/)
    .map((a) => a.split(/\s+/).filter(Boolean).join(' '))
    .filter(Boolean)
}

/** The glossary with term number `at` replaced (at = -1: added at the end; term null: deleted). */
export function changedGlossary(g: Glossary, at: number, term: GlossaryTerm | null): Glossary {
  const terms = [...g.terms]
  if (at < 0) {
    if (term) terms.push(term)
  } else if (term) terms[at] = term
  else terms.splice(at, 1)
  return { terms }
}

/** Is this name already in the glossary (as a term or as a way it is heard)? */
export function known(g: Glossary | null, text: string): boolean {
  const k = termKey(text)
  return !!g?.terms.some((t) => termKey(t.term) === k || t.aliases.some((a) => termKey(a) === k))
}

/** The proofreader's names that are not in the glossary yet. */
export function newCandidates(g: Glossary | null, candidates: GlossaryCandidate[]): GlossaryCandidate[] {
  return candidates.filter((c) => !known(g, c.term))
}

/** A candidate as a term: what it is heard as becomes its first wrong spelling. */
export function termOf(c: GlossaryCandidate): GlossaryTerm {
  const heard = c.heard_as.trim()
  return { term: c.term, aliases: heard && termKey(heard) !== termKey(c.term) ? [heard] : [], note: c.note }
}
