/** Fixing the selected cut: the pause left there, where the part before
 *  ends and the part after starts (all a frame at a time), the breath, back
 *  to automatic. Each change is sent at once; the cut is played again when
 *  the new sound is there. */
import { useEffect, useState } from 'react'
import { explainSeam, type Breaths, type PlanSeam, type SeamAdjust, type SeamExplain } from './planApi'
import { cutWords, flagTexts, KIND_TEXT, MAX_PAUSE, pauseLimitText, steppedPause } from './cuts'
import { fmtSeconds, fmtTime } from './timing'

interface Props {
  reelId: string
  seam: PlanSeam
  n: number
  total: number
  adjust: SeamAdjust // as asked for last (may not be in the plan yet)
  frameS: number // one frame of the finished video, seconds
  wholeBreaths: Breaths // the whole video's setting
  clipName: (id: string) => string
  checked: boolean
  busy: boolean
  onChange: (change: Partial<SeamAdjust> | 'reset', label: string) => void
  onReplay: () => void
  onToggleChecked: () => void
}

function framesText(n: number, frameS: number): string {
  if (n === 0) return 'as planned'
  const ms = Math.round(Math.abs(n) * frameS * 1000)
  const f = Math.abs(n) === 1 ? 'frame' : 'frames'
  return `${n > 0 ? 'later' : 'earlier'} by ${Math.abs(n)} ${f} (${ms} ms)`
}

export function CutFixer(props: Props) {
  const { reelId, seam, n, total, adjust, frameS, wholeBreaths, clipName, checked, busy, onChange, onReplay, onToggleChecked } =
    props
  const w = cutWords(seam)
  const flags = flagTexts(seam.flags)
  const changed = adjust.pause != null || adjust.left_frames !== 0 || adjust.right_frames !== 0 || adjust.breaths != null
  const stepPause = (dir: 1 | -1) => onChange({ pause: steppedPause(seam, adjust, frameS, dir) }, 'change the pause')

  return (
    <section className="panel rv-fix" aria-label="Fix this cut">
      <div className="panel-head rv-fix-head">
        <div className="rv-fix-title">
          <h2>
            Cut {n} <span className="muted">of {total}</span>
          </h2>
          <span className="rv-fix-where">
            {fmtTime(seam.cut_at, 2)} · {KIND_TEXT[seam.kind]}
          </span>
          {busy && <span className="rv-saving">Saving…</span>}
        </div>
        <div className="head-tools">
          <button className="rv-btn" onClick={onReplay} title="Hear the cut again (R)">
            ↻ Hear it again
          </button>
          <label className="check inline rv-checked">
            <input type="checkbox" checked={checked} onChange={onToggleChecked} /> Checked (C)
          </label>
        </div>
      </div>

      <p className="rv-fix-words">
        {seam.kind === 'junction' && (
          <span className="rv-fix-clips">
            {clipName(seam.left_clip)} → {clipName(seam.right_clip)}
            {(w.before || w.after) && ': '}
          </span>
        )}
        <span className="before">{w.before || '…'}</span>{' '}
        {w.removed ? <s className="removed">{w.removed}</s> : <span className="rv-cutmark">|</span>}{' '}
        <span className="after">{w.after || '…'}</span>
      </p>
      <p className="rv-fix-facts">
        {seam.removed_s > 0 ? `${fmtSeconds(seam.removed_s)} removed` : 'Nothing removed'} · pause left{' '}
        {fmtSeconds(seam.pause)}
        {seam.xfade > 0 && ` · sound blended over ${fmtSeconds(seam.xfade)}`}
        {flags.length > 0 && (
          <>
            {' · '}
            <span className="rv-flags">{flags.join(' · ')}</span>
          </>
        )}
      </p>

      <div className="rv-fix-grid">
        <div className="rv-fix-row">
          <span className="rv-fix-label">Pause</span>
          <button className="rv-step" onClick={() => stepPause(-1)} disabled={seam.pause <= 0} title="One frame shorter (−)">
            − 1 frame
          </button>
          <span className="rv-fix-value" data-testid="pause-value">
            {fmtSeconds(seam.pause)} {adjust.pause == null ? <span className="muted">automatic</span> : <span className="rv-set">set</span>}
          </span>
          <button className="rv-step" onClick={() => stepPause(1)} disabled={seam.pause >= MAX_PAUSE} title="One frame longer (=)">
            + 1 frame
          </button>
          <button className="rv-link" onClick={() => onChange({ pause: null }, 'automatic pause')} disabled={adjust.pause == null}>
            Automatic
          </button>
        </div>
        {seam.pause_limit && (
          <p className="rv-fix-limit" data-testid="pause-limit">
            {pauseLimitText(seam.pause_limit)}
          </p>
        )}
        <div className="rv-fix-row">
          <span className="rv-fix-label">End of the part before</span>
          <button className="rv-step" onClick={() => onChange({ left_frames: adjust.left_frames - 1 }, 'move the end')}>
            ◀ 1 frame
          </button>
          <span className="rv-fix-value" data-testid="left-value">
            {framesText(adjust.left_frames, frameS)}
          </span>
          <button className="rv-step" onClick={() => onChange({ left_frames: adjust.left_frames + 1 }, 'move the end')}>
            1 frame ▶
          </button>
        </div>
        <div className="rv-fix-row">
          <span className="rv-fix-label">Start of the part after</span>
          <button className="rv-step" onClick={() => onChange({ right_frames: adjust.right_frames - 1 }, 'move the start')}>
            ◀ 1 frame
          </button>
          <span className="rv-fix-value" data-testid="right-value">
            {framesText(adjust.right_frames, frameS)}
          </span>
          <button className="rv-step" onClick={() => onChange({ right_frames: adjust.right_frames + 1 }, 'move the start')}>
            1 frame ▶
          </button>
        </div>
        <div className="rv-fix-row">
          <span className="rv-fix-label">Breath here</span>
          <div className="seg-toggle" role="group" aria-label="Breath at this cut">
            <button className={adjust.breaths == null ? 'active' : ''} onClick={() => onChange({ breaths: null }, 'breath')}>
              As the whole video ({wholeBreaths === 'keep' ? 'keep' : 'remove'})
            </button>
            <button className={adjust.breaths === 'keep' ? 'active' : ''} onClick={() => onChange({ breaths: 'keep' }, 'breath')}>
              Keep
            </button>
            <button className={adjust.breaths === 'remove' ? 'active' : ''} onClick={() => onChange({ breaths: 'remove' }, 'breath')}>
              Remove
            </button>
          </div>
        </div>
      </div>

      <div className="rv-fix-foot">
        <button className="rv-btn subtle" onClick={() => onChange('reset', 'reset the cut')} disabled={!changed}>
          Back to automatic
        </button>
        <span className="muted rv-fix-hint">Undo: ⌘Z / Ctrl+Z</span>
        {seam.kind !== 'junction' && <Explain key={seam.key} reelId={reelId} seamKey={seam.key} />}
      </div>
    </section>
  )
}

/** "Why is the cut here?": what the planner saw (loaded when opened). */
function Explain({ reelId, seamKey }: { reelId: string; seamKey: string }) {
  const [open, setOpen] = useState(false)
  const [state, setState] = useState<{ data?: SeamExplain; error?: string } | null>(null)

  useEffect(() => {
    if (!open || state) return
    let stop = false
    explainSeam(reelId, seamKey).then(
      (data) => !stop && setState({ data }),
      (e: unknown) => !stop && setState({ error: e instanceof Error ? e.message : String(e) }),
    )
    return () => {
      stop = true
    }
  }, [open, state, reelId, seamKey])

  return (
    <details className="rv-explain" onToggle={(e) => setOpen((e.currentTarget as HTMLDetailsElement).open)}>
      <summary>Why is the cut here?</summary>
      {!state && open && <p className="muted">Loading…</p>}
      {state?.error && <p className="bad">{state.error}</p>}
      {state?.data && <ExplainBody data={state.data} />}
    </details>
  )
}

const CLS_TEXT: Record<string, string> = {
  sentence: 'between two sentences',
  clause: 'between two parts of a sentence',
  phrase: 'inside a sentence',
}

function ExplainBody({ data }: { data: SeamExplain }) {
  const lines: string[] = []
  const h = data.hints
  if (h?.wA) lines.push(`Last word kept before: “${h.wA.text.trim()}” (ends ${h.wA.end.toFixed(2)} s into the clip).`)
  if (h?.removed?.length) lines.push(`Removed: “${h.removed.map((r) => (typeof r === 'string' ? r : r.text).trim()).join(' ')}”.`)
  if (h?.wB) lines.push(`First word kept after: “${h.wB.text.trim()}” (starts ${h.wB.start.toFixed(2)} s into the clip).`)
  if (data.cls) lines.push(`The planner treats it as a pause ${CLS_TEXT[data.cls] ?? data.cls}.`)
  if (data.target != null) lines.push(`Pause it aimed for: ${fmtSeconds(data.target)}.`)
  if (data.chosen?.pause != null) lines.push(`Pause it left: ${fmtSeconds(data.chosen.pause)}.`)
  const hand = data.pause_by_hand
  if (hand) {
    lines.push(
      `Pause asked for: ${fmtSeconds(hand.asked)} (without it ${fmtSeconds(hand.automatic)}); it got ${fmtSeconds(hand.pause)}` +
        (hand.limited ? `, as ${hand.limited === 'longer' ? 'long' : 'short'} as it can get here.` : '.'),
    )
    if (hand.limited) lines.push(pauseLimitText({ way: hand.limited, pause: hand.pause, asked: hand.asked, why: hand.why ?? {} }))
  }
  if (data.room_limited) lines.push('There was not enough quiet room for the pause it wanted.')
  if (data.tightL) lines.push('The word before ends right at the cut (little room before).')
  if (data.tightR) lines.push('The word after starts right at the cut (little room after).')
  if (data.breaths?.length) {
    lines.push(`Breaths found near the cut: ${data.breaths.length} (${data.breath_mode === 'keep' ? 'kept' : 'removed'}).`)
  }
  const lv = data.level
  if (data.score_parts?.level_jump != null && lv?.before != null && lv.after != null) {
    // the mark "Voice gets louder or softer here": which way, and by how much
    const step = Math.round(Math.abs(lv.after - lv.before))
    lines.push(`The voice is about ${step} dB ${lv.after > lv.before ? 'louder' : 'softer'} after the cut than before it.`)
  }
  if (data.score != null) lines.push(`How sure it is: ${Math.round(Math.max(0, Math.min(1, data.score)) * 100)}%.`)
  return (
    <ul className="rv-explain-list">
      {lines.map((l) => (
        <li key={l}>{l}</li>
      ))}
      {!lines.length && <li className="muted">No details for this cut.</li>}
    </ul>
  )
}
