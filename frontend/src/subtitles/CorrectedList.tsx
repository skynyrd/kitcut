/** The corrections made in the transcript, to skim: old → new, the same
 *  change repeated shown once with how often, each one undoable. */
import { memo, useState } from 'react'
import { fmtTime } from '../review/timing'
import type { Correction } from './api'
import { kindText, madeOnItsOwn, type FixGroup } from './proofQueue'

const PAGE = 150 // groups drawn at first; more on request

interface Props {
  groups: FixGroup[]
  /** the words of this correction changed since: it cannot be undone */
  changedSince: (c: Correction) => boolean
  /** where it plays in the finished video, or null */
  timeOf: (c: Correction) => number | null
  busy: boolean
  onRevert: (ids: string[]) => void
  onShow: (c: Correction) => void
}

const Group = memo(function Group({ g, changedSince, timeOf, busy, onRevert, onShow }: { g: FixGroup } & Omit<Props, 'groups'>) {
  const [open, setOpen] = useState(false)
  const n = g.fixes.length
  const undoable = g.fixes.filter((c) => !changedSince(c))
  return (
    <li className="st-fix-group">
      <div className="st-fix-row">
        <button
          className="st-fix-toggle"
          onClick={() => setOpen(!open)}
          aria-expanded={open}
          aria-label={open ? 'Hide each place' : 'Show each place'}
          title={open ? 'Hide each place' : 'Show each place'}
        >
          {open ? '▾' : '▸'}
        </button>
        <span className="st-fix-change" lang="tr">
          <span className="st-old">{g.text}</span> <span className="st-arrow">→</span> <span className="st-new">{g.replacement}</span>
        </span>
        {n > 1 && <span className="st-times">×{n}</span>}
        <span className="st-fix-kind muted">{kindText(g.kind)}</span>
        {n === 1 ? (
          <button className="rv-link" disabled={busy || !undoable.length} onClick={() => onRevert([g.fixes[0].id])} title={undoable.length ? 'Put the words back as heard' : 'The words changed since; it cannot be undone here'}>
            Undo
          </button>
        ) : (
          <button className="rv-link" disabled={busy || !undoable.length} onClick={() => onRevert(undoable.map((c) => c.id))} title="Put the words back as heard, in every place">
            Undo all {undoable.length}
          </button>
        )}
      </div>
      {open && (
        <ul className="st-fix-places">
          {g.fixes.map((c) => {
            const t = timeOf(c)
            const stale = changedSince(c)
            return (
              <li key={c.id}>
                <button className="rv-link st-at" onClick={() => onShow(c)} disabled={t == null} title="Show this moment">
                  {t == null ? 'cut out' : fmtTime(t)}
                </button>
                <span className="st-ctx" lang="tr">
                  {c.before && <span className="muted">…{c.before} </span>}
                  <span className="st-new">{c.replacement}</span>
                  {c.after && <span className="muted"> {c.after}…</span>}
                </span>
                {!madeOnItsOwn(c) && <span className="rv-tag adjusted">by you</span>}
                {stale ? (
                  <span className="muted st-hint">changed since</span>
                ) : (
                  <button className="rv-link" disabled={busy} onClick={() => onRevert([c.id])}>
                    Undo
                  </button>
                )}
              </li>
            )
          })}
        </ul>
      )}
    </li>
  )
})

export function CorrectedList({ groups, ...rest }: Props) {
  const [shown, setShown] = useState(PAGE)
  if (!groups.length) return <p className="muted st-empty">No corrections made yet.</p>
  const total = groups.reduce((n, g) => n + g.fixes.length, 0)
  const byHand = groups.reduce((n, g) => n + g.byHand, 0)
  return (
    <div className="st-fixes">
      <p className="muted st-hint">
        {total} {total === 1 ? 'correction' : 'corrections'} in the transcript
        {byHand ? ` (${total - byHand} on their own, ${byHand} by you)` : ', made on their own'}. Undo puts the words back as
        they were heard.
      </p>
      <ul className="st-fix-list">
        {groups.slice(0, shown).map((g) => (
          <Group key={g.key} g={g} {...rest} />
        ))}
      </ul>
      {groups.length > shown && (
        <button className="rv-link" onClick={() => setShown(shown + PAGE)}>
          Show {Math.min(PAGE, groups.length - shown)} more
        </button>
      )}
    </div>
  )
}
