/** One thing the proofreader is unsure about: the sentence around it, the
 *  words as heard and the suggestion, why, and the three decisions (take it,
 *  leave it, type the right text), one key each. */
import { useEffect, useRef } from 'react'
import { kindText, surenessText, type QueueItem } from './proofQueue'

interface Props {
  item: QueueItem
  position: number
  total: number
  /** why its words cannot be changed as suggested (they changed since), or null */
  stale: string | null
  /** why the moment cannot be heard, or null */
  hearProblem: string | null
  typing: string | null // the text being typed, null when not typing
  typeProblem: string | null
  busy: boolean
  onTake: () => void
  onLeave: () => void
  onStartTyping: () => void
  onTyping: (text: string) => void
  onSubmitTyping: () => void
  onCancelTyping: () => void
  onHear: () => void
  onPrev: () => void
  onNext: () => void
}

export function QueueCard(props: Props) {
  const { item, position, total, stale, hearProblem, typing, typeProblem } = props
  const input = useRef<HTMLInputElement>(null)
  const fix = item.type === 'fix' ? item.fix : null
  const words = item.type === 'fix' ? item.fix : item.spot
  const isTyping = typing != null

  useEffect(() => {
    if (isTyping) {
      input.current?.focus()
      input.current?.select()
    }
  }, [isTyping, item.id])

  return (
    <div className="st-card" data-testid="queue-card" data-id={item.id}>
      <div className="st-card-head">
        <span className="st-card-kind">{fix ? kindText(fix.kind) : 'Unclear: listen to it'}</span>
        {fix && (
          <span className="muted" title={`confidence ${Math.round(fix.confidence * 100)}%`}>
            {surenessText(fix.confidence)}
          </span>
        )}
        <span className="st-card-pos">
          <button className="rv-link" onClick={props.onPrev} disabled={position <= 1} title="Previous (↑)" aria-label="Previous">
            ‹
          </button>
          {position} of {total}
          <button className="rv-link" onClick={props.onNext} disabled={position >= total} title="Next (↓)" aria-label="Next">
            ›
          </button>
        </span>
      </div>

      <p className="st-sentence" lang="tr">
        {words.before && <span className="muted">…{words.before} </span>}
        {fix ? (
          <>
            <del className="st-heard">{fix.text}</del> <span className="st-arrow">→</span>{' '}
            <ins className="st-suggest">{fix.replacement}</ins>
          </>
        ) : (
          <mark className="st-unclear">{words.text}</mark>
        )}
        {words.after && <span className="muted"> {words.after}…</span>}
      </p>
      {words.note && <p className="st-note">{words.note}</p>}
      {stale && <p className="rv-warn st-note">{stale}</p>}

      {typing != null ? (
        <form
          className="st-type"
          onSubmit={(e) => {
            e.preventDefault()
            props.onSubmitTyping()
          }}
        >
          <input
            ref={input}
            value={typing}
            lang="tr"
            aria-label="The right text"
            onChange={(e) => props.onTyping(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                e.preventDefault()
                props.onCancelTyping()
              }
            }}
          />
          <button type="submit" className="rv-btn" disabled={props.busy}>
            Save
          </button>
          <button type="button" className="rv-btn subtle" onClick={props.onCancelTyping}>
            Cancel
          </button>
          {typeProblem && <p className="bad st-note">{typeProblem}</p>}
          <p className="muted st-hint">Enter saves, Esc goes back. Only the spelling of these words can change here.</p>
        </form>
      ) : (
        <div className="st-actions">
          {fix && (
            <button className="rv-btn" onClick={props.onTake} disabled={props.busy || !!stale} title="Enter">
              Take it <kbd>Enter</kbd>
            </button>
          )}
          <button className="rv-btn subtle" onClick={props.onLeave} disabled={props.busy} title="Backspace or X">
            {fix ? 'Leave it as it is' : 'It is right'} <kbd>X</kbd>
          </button>
          <button className="rv-btn subtle" onClick={props.onStartTyping} disabled={props.busy || !!stale} title={fix ? 'E' : 'E or Enter'}>
            Type the right text <kbd>E</kbd>
          </button>
          <button className="rv-btn subtle" onClick={props.onHear} disabled={!!hearProblem} title={hearProblem ?? 'Space'}>
            ▶ Hear it <kbd>Space</kbd>
          </button>
        </div>
      )}
      {hearProblem && typing == null && <p className="muted st-hint">{hearProblem}</p>}
    </div>
  )
}
