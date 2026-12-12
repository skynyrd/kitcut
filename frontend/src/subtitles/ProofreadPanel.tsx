/** Proofreading: the state at a glance (when it ran, what it corrected on its
 *  own, what waits, what changed since), running it, and three tabs: the
 *  queue to check (one key per decision, the next comes up by itself), the
 *  corrections made, and the glossary. */
import { useCallback, useEffect, useMemo, useRef, useState, type MutableRefObject, type ReactNode } from 'react'
import { jobStopped, type Correction } from './api'
import { CorrectedList } from './CorrectedList'
import { editableText, planWordEdits, refusal } from './cueEdit'
import { GlossaryEditor } from './GlossaryEditor'
import {
  appliedGroups,
  nextAfter,
  queueItems,
  queueKey,
  sinceRun,
  unreadText,
  stillReads,
  whenText,
  type QueueItem,
  type WordIndex,
} from './proofQueue'
import { QueueCard } from './QueueCard'
import type { GlossaryData, ProofreadData } from './useTextData'

export type ProofTab = 'check' | 'made' | 'glossary'

/** A moment of a clip: its words' clip and source seconds. */
export interface ClipMoment {
  clipId: string
  start: number
  end: number
}

interface Props {
  data: ProofreadData
  index: WordIndex
  transcriptReady: boolean
  glossary: GlossaryData
  /** the queue has the keyboard */
  active: boolean
  onActivate: () => void
  /** filled with this panel's key handler (true: the key was used) */
  keys: MutableRefObject<((e: KeyboardEvent) => boolean) | null>
  hearProblem: (m: ClipMoment) => string | null
  onHear: (m: ClipMoment) => void
  onShow: (m: ClipMoment) => void
  timeOf: (m: ClipMoment) => number | null
}

const STALE = 'Its words changed since the proofreading ran; leave it, or run the proofreading again.'

function momentOf(it: QueueItem | Correction): ClipMoment {
  const x = 'type' in it ? (it.type === 'fix' ? it.fix : it.spot) : it
  return { clipId: x.clip_id, start: x.start, end: x.end }
}

export function ProofreadPanel(props: Props) {
  const { data, index, transcriptReady, glossary } = props
  const result = data.state?.result ?? null
  const llm = data.state?.llm ?? null
  const job = data.state?.job ?? null
  const [tab, setTab] = useState<ProofTab>('check')
  const [cursor, setCursor] = useState<string | null>(null)
  const [typing, setTyping] = useState<string | null>(null)
  const [typeProblem, setTypeProblem] = useState<string | null>(null)

  const queue = useMemo(() => queueItems(result, data.hidden), [result, data.hidden])
  const pos = Math.max(0, cursor ? queue.findIndex((q) => q.id === cursor) : 0)
  const item: QueueItem | null = queue[pos] ?? null
  const groups = useMemo(() => appliedGroups(result), [result])
  const since = useMemo(() => (transcriptReady ? sinceRun(result, index) : null), [result, index, transcriptReady])
  const made = result?.counts.applied ?? 0
  const madeByHand = groups.reduce((n, g) => n + g.byHand, 0)

  const isStale = useCallback(
    (it: QueueItem) => transcriptReady && !stillReads(index, it.type === 'fix' ? it.fix : it.spot),
    [index, transcriptReady],
  )
  const stale = item && isStale(item) ? STALE : null

  // a new item: stop typing, show its moment (only when another item comes
  // up, not when its data is refreshed)
  const itemId = item?.id ?? null
  const latest = useRef({ item, onShow: props.onShow })
  latest.current = { item, onShow: props.onShow }
  useEffect(() => {
    setTyping(null)
    setTypeProblem(null)
  }, [itemId])
  useEffect(() => {
    const { item: it, onShow } = latest.current
    if (it && props.active && tab === 'check') onShow(momentOf(it))
  }, [itemId, props.active, tab])

  const decided = useCallback((it: QueueItem) => setCursor(nextAfter(queue, it.id)), [queue])

  const take = useCallback(() => {
    if (!item || item.type !== 'fix' || stale) return
    decided(item)
    data.take(item.id)
  }, [item, stale, decided, data])

  const leave = useCallback(() => {
    if (!item) return
    decided(item)
    data.leave(item.id)
  }, [item, decided, data])

  const startTyping = useCallback(() => {
    if (!item || stale) return
    setTypeProblem(null)
    if (item.type === 'fix') setTyping(item.fix.replacement)
    else {
      const raws = index.texts(item.spot.clip_id, item.spot.words)
      setTyping(raws.every((r) => r != null) ? editableText(raws as string[]) : item.spot.text)
    }
  }, [item, stale, index])

  const submitTyping = useCallback(() => {
    if (!item || typing == null) return
    const x = item.type === 'fix' ? item.fix : item.spot
    if (!transcriptReady) {
      setTypeProblem('The transcript is still loading; try again in a moment.')
      return
    }
    if (!stillReads(index, x)) {
      setTypeProblem(STALE)
      return
    }
    const plan = planWordEdits(x.word_texts, typing)
    if (plan.kind === 'unchanged') {
      setTyping(null)
      leave() // the words already read so: nothing to change
      return
    }
    if (plan.kind !== 'edits') {
      setTypeProblem(refusal(plan))
      return
    }
    const writes = plan.edits.map((e) => ({ clipId: x.clip_id, segId: x.words[e.index][0], idx: x.words[e.index][1], text: e.text }))
    setTyping(null)
    decided(item)
    data.write(item.id, writes)
  }, [item, typing, transcriptReady, index, leave, decided, data])

  const hear = useCallback(() => {
    if (item) props.onHear(momentOf(item))
  }, [item, props])

  const step = useCallback(
    (dir: 1 | -1) => {
      const next = queue[Math.min(Math.max(pos + dir, 0), queue.length - 1)]
      if (next) setCursor(next.id)
    },
    [queue, pos],
  )

  // the keys of the queue (the screen calls this while the queue has the keyboard)
  props.keys.current = (e: KeyboardEvent) => {
    if (tab !== 'check' || !item || typing != null || e.repeat) return false
    const action = queueKey(e, item)
    if (!action) return false
    if (action === 'take' && item.type === 'fix' && stale) return false
    switch (action) {
      case 'take':
        take()
        break
      case 'leave':
        leave()
        break
      case 'type':
        startTyping()
        break
      case 'hear':
        hear()
        break
      case 'next':
        step(1)
        break
      case 'prev':
        step(-1)
        break
    }
    return true
  }

  // ---- the state at a glance ----------------------------------------------------------------

  const running = data.running
  const available = !!llm?.available
  const pct = Math.round((job?.progress ?? 0) * 100)
  let status: ReactNode
  if (data.status === 'loading') status = <p className="muted">Loading the proofreading…</p>
  else if (data.status === 'failed') status = <p className="bad">The proofreading could not be read: {data.problem}</p>
  else if (!result) {
    status = (
      <p>
        Not proofread yet. Claude reads the transcript and fixes spelling, punctuation and names; you only look at what it
        is unsure about.
      </p>
    )
  } else {
    const waiting = result.counts.suggested
    const unclear = result.counts.unclear
    status = (
      <p data-testid="proof-summary">
        Proofread {whenText(result.created_at)}: <strong>{made - madeByHand}</strong> corrected on their own
        {madeByHand > 0 && <>, {madeByHand} by you</>}, <strong>{waiting}</strong> to check,{' '}
        <strong>{unclear}</strong> unclear {unclear === 1 ? 'spot' : 'spots'}.
      </p>
    )
  }

  const unread = result ? unreadText(data.state?.unread_clips ?? []) : null

  return (
    <section
      className={`panel st-proof${props.active ? ' st-active' : ''}`}
      aria-label="Proofreading"
      onMouseDown={props.onActivate}
      onFocus={props.onActivate}
    >
      <div className="st-head">
        <h2>Proofreading</h2>
        {running ? (
          <button className="rv-btn subtle" onClick={() => void data.stop()}>
            Stop
          </button>
        ) : (
          <button
            className="rv-btn"
            onClick={() => void data.run()}
            disabled={!available || data.starting || data.status !== 'ready'}
            title={available ? 'Claude reads the whole transcript; the sure corrections are made on their own' : (llm?.message ?? '')}
          >
            {result ? 'Run again' : 'Proofread'}
          </button>
        )}
      </div>
      {status}
      {running && (
        <div className="st-progress" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
          <div className="progress">
            <div className="bar" style={{ width: `${pct}%` }} />
            <span className="progress-label">{job?.message || 'starting'}</span>
          </div>
        </div>
      )}
      {!running && jobStopped(job) && <p className="muted st-note">Stopped before the end.</p>}
      {!running && job?.state === 'error' && job.error && !jobStopped(job) && (
        <p className="bad st-note">The proofreading failed: {job.error}</p>
      )}
      {llm && !available && (
        <p className="rv-warn st-note" data-testid="claude-off">
          Claude cannot be used: {llm.message ?? 'no reason given'}
        </p>
      )}
      {result?.warnings.map((w) => (
        <p key={w} className="rv-warn st-note">
          {w}
        </p>
      ))}
      {since && since.staleWaiting > 0 && (
        <p className="rv-warn st-note" data-testid="proof-stale">
          The transcript changed since it ran: {since.staleWaiting} of what waits{' '}
          {since.staleWaiting === 1 ? 'is' : 'are'} about words that changed. Run it again to read the new text.
        </p>
      )}
      {unread && !running && (
        <p className="rv-warn st-note" data-testid="proof-unread">
          {unread}{' '}
          {available && (
            <button className="rv-link" onClick={() => void data.run(true)} disabled={data.starting || data.status !== 'ready'}>
              Read {(data.state?.unread_clips ?? []).length === 1 ? 'it' : 'them'} now
            </button>
          )}
        </p>
      )}
      {result && result.counts.auto > 0 && (
        <p className="st-note">
          {result.counts.auto} sure {result.counts.auto === 1 ? 'correction was' : 'corrections were'} not made yet.{' '}
          <button className="rv-link" onClick={data.takeSure}>
            Make {result.counts.auto === 1 ? 'it' : 'them'}
          </button>
        </p>
      )}
      {data.error && (
        <p className="bad st-note" role="alert">
          {data.error}{' '}
          <button className="rv-link" onClick={() => data.setError(null)}>
            OK
          </button>
        </p>
      )}

      <div className="seg-toggle st-tabs" role="tablist" aria-label="Proofreading">
        <button role="tab" aria-selected={tab === 'check'} className={tab === 'check' ? 'active' : ''} onClick={() => setTab('check')}>
          To check <span className="st-n">{queue.length}</span>
        </button>
        <button role="tab" aria-selected={tab === 'made'} className={tab === 'made' ? 'active' : ''} onClick={() => setTab('made')}>
          Corrected <span className="st-n">{made}</span>
        </button>
        <button role="tab" aria-selected={tab === 'glossary'} className={tab === 'glossary' ? 'active' : ''} onClick={() => setTab('glossary')}>
          Glossary <span className="st-n">{glossary.glossary?.terms.length ?? ''}</span>
        </button>
      </div>

      <div className="st-tab-body">
        {tab === 'check' &&
          (item ? (
            <QueueCard
              item={item}
              position={pos + 1}
              total={queue.length}
              stale={stale}
              hearProblem={props.hearProblem(momentOf(item))}
              typing={typing}
              typeProblem={typeProblem}
              busy={false}
              onTake={take}
              onLeave={leave}
              onStartTyping={startTyping}
              onTyping={setTyping}
              onSubmitTyping={submitTyping}
              onCancelTyping={() => {
                setTyping(null)
                setTypeProblem(null)
              }}
              onHear={hear}
              onPrev={() => step(-1)}
              onNext={() => step(1)}
            />
          ) : (
            <p className="muted st-empty" data-testid="queue-empty">
              {result ? 'Nothing left to check.' : 'What the proofreader is unsure about will wait here.'}
            </p>
          ))}
        {tab === 'made' && (
          <CorrectedList
            groups={groups}
            changedSince={(c) => transcriptReady && !stillReads(index, c)}
            timeOf={(c) => props.timeOf(momentOf(c))}
            busy={false}
            onRevert={data.revert}
            onShow={(c) => props.onShow(momentOf(c))}
          />
        )}
        {tab === 'glossary' && <GlossaryEditor data={glossary} candidates={result?.glossary_candidates ?? []} />}
      </div>
      {tab === 'check' && item && !props.active && (
        <p className="muted st-hint">Click here to decide with the keys.</p>
      )}
    </section>
  )
}
