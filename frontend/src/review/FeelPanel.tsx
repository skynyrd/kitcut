/** The feel and the breaths of the whole video, with what they give. */
import type { Breaths, Feel, PlanSettings, PlanStats } from './planApi'
import { fmtTime } from './timing'

const FEELS: { id: Feel; label: string; hint: string }[] = [
  { id: 'tight', label: 'Tight', hint: 'Short pauses everywhere' },
  { id: 'balanced', label: 'Balanced', hint: 'Tight inside a sentence, a short natural pause between sentences' },
  { id: 'natural', label: 'Natural', hint: 'A little more air' },
]

interface Props {
  settings: PlanSettings
  stats: PlanStats
  duration: number
  toCheck: number
  busy: boolean
  onChange: (change: Partial<PlanSettings>) => void
}

export function FeelPanel({ settings, stats, duration, toCheck, busy, onChange }: Props) {
  return (
    <section className="panel rv-feel" aria-label="Feel of the whole video">
      <div className="rv-feel-row">
        <span className="rv-fix-label">Feel</span>
        <div className="seg-toggle" role="group" aria-label="Feel">
          {FEELS.map((f) => (
            <button
              key={f.id}
              className={settings.feel === f.id ? 'active' : ''}
              title={f.hint}
              onClick={() => onChange({ feel: f.id })}
            >
              {f.label}
            </button>
          ))}
        </div>
        <span className="rv-fix-label">Breaths</span>
        <div className="seg-toggle" role="group" aria-label="Breaths">
          {(['remove', 'keep'] as Breaths[]).map((b) => (
            <button key={b} className={settings.breaths === b ? 'active' : ''} onClick={() => onChange({ breaths: b })}>
              {b === 'keep' ? 'Keep' : 'Remove'}
            </button>
          ))}
        </div>
        {busy && <span className="rv-saving">Working…</span>}
      </div>
      <p className="rv-feel-numbers" data-testid="feel-numbers">
        <strong>{fmtTime(duration)}</strong> long (from {fmtTime(stats.input_s)}, {fmtTime(stats.removed_s)} removed) ·{' '}
        <strong>{stats.cuts}</strong> {stats.cuts === 1 ? 'cut' : 'cuts'} · <strong>{toCheck}</strong> to check
        {stats.adjusted > 0 && <> · {stats.adjusted} changed by hand</>}
      </p>
    </section>
  )
}
