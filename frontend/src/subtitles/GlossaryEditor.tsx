/** The owner's names, brands and product names with the ways they get
 *  misheard: add, change, delete (the whole glossary is stored at once; the
 *  server answers with what it kept). */
import { useState } from 'react'
import type { GlossaryCandidate, GlossaryTerm } from './api'
import { changedGlossary, newCandidates, parseAliases, termOf } from './glossaryText'
import type { GlossaryData } from './useTextData'

interface Draft {
  at: number // -1: a new term
  term: string
  aliases: string
  note: string
}

interface Props {
  data: GlossaryData
  candidates: GlossaryCandidate[]
}

function draftOf(t: GlossaryTerm | null, at: number): Draft {
  return { at, term: t?.term ?? '', aliases: t?.aliases.join(', ') ?? '', note: t?.note ?? '' }
}

export function GlossaryEditor({ data, candidates }: Props) {
  const { glossary, saving } = data
  const [draft, setDraft] = useState<Draft | null>(null)

  if (!glossary) {
    return <p className={data.error ? 'bad st-empty' : 'muted st-empty'}>{data.error ?? 'Loading the glossary…'}</p>
  }

  const save = async () => {
    if (!draft) return
    const term: GlossaryTerm = { term: draft.term.trim(), aliases: parseAliases(draft.aliases), note: draft.note.trim() }
    if (await data.save(changedGlossary(glossary, draft.at, term))) setDraft(null)
  }
  const remove = async (at: number) => {
    if (await data.save(changedGlossary(glossary, at, null))) setDraft(null)
  }
  const fresh = newCandidates(glossary, candidates)

  const form = (d: Draft) => (
    <form
      className="st-term-form"
      onSubmit={(e) => {
        e.preventDefault()
        void save()
      }}
      onKeyDown={(e) => {
        if (e.key === 'Escape') {
          e.preventDefault()
          setDraft(null)
        }
      }}
    >
      <label>
        <span>Written</span>
        <input autoFocus value={d.term} placeholder="Final Cut Pro" onChange={(e) => setDraft({ ...d, term: e.target.value })} />
      </label>
      <label>
        <span>Misheard as</span>
        <input value={d.aliases} placeholder="final kat pro, faynıl kat" onChange={(e) => setDraft({ ...d, aliases: e.target.value })} />
      </label>
      <label>
        <span>Note</span>
        <input value={d.note} placeholder="editing app" onChange={(e) => setDraft({ ...d, note: e.target.value })} />
      </label>
      <div className="st-term-buttons">
        <button type="submit" className="rv-btn" disabled={saving || !d.term.trim()}>
          Save
        </button>
        <button type="button" className="rv-btn subtle" onClick={() => setDraft(null)}>
          Cancel
        </button>
        {d.at >= 0 && (
          <button type="button" className="rv-btn danger" disabled={saving} onClick={() => void remove(d.at)}>
            Delete
          </button>
        )}
      </div>
    </form>
  )

  return (
    <div className="st-glossary">
      <p className="st-hint">
        Names, brands and product names you say: the proofreader and the speech recogniser write them as they are written
        here.
      </p>
      {data.error && (
        <p className="bad st-note" role="alert">
          {data.error}
        </p>
      )}
      {draft?.at === -1 ? (
        form(draft)
      ) : (
        <button className="rv-btn subtle" onClick={() => setDraft(draftOf(null, -1))}>
          + Add a name
        </button>
      )}
      {fresh.length > 0 && (
        <div className="st-candidates">
          <p className="muted st-hint">The proofreader found these names in this video:</p>
          <ul>
            {fresh.slice(0, 12).map((c) => (
              <li key={c.term}>
                <strong>{c.term}</strong>
                {c.heard_as && <span className="muted"> heard as “{c.heard_as}”</span>}{' '}
                <button
                  className="rv-link"
                  disabled={saving}
                  onClick={() => void data.save(changedGlossary(glossary, -1, termOf(c)))}
                >
                  Add
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
      {glossary.terms.length === 0 ? (
        <p className="muted st-empty">No names yet.</p>
      ) : (
        <ul className="st-terms">
          {glossary.terms.map((t, i) =>
            draft?.at === i ? (
              <li key={`${t.term}-${i}`}>{form(draft)}</li>
            ) : (
              <li key={`${t.term}-${i}`} className="st-term">
                <div>
                  <strong>{t.term}</strong>
                  {t.note && <span className="muted"> · {t.note}</span>}
                </div>
                <div className="muted st-hint">
                  {t.aliases.length ? `misheard as ${t.aliases.map((a) => `“${a}”`).join(', ')}` : 'no wrong spellings listed'}
                </div>
                <button className="rv-link" onClick={() => setDraft(draftOf(t, i))}>
                  Change
                </button>
              </li>
            ),
          )}
        </ul>
      )}
    </div>
  )
}
