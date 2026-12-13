/** "Find the best moments": Claude reads the finished video's words and
 *  proposes the moments that work on their own. The settings next to it (how
 *  long, how many), its progress and Stop, and what the last run did, in the
 *  server's words. Shorts made or changed by hand are kept by a new run. */
import { useEffect, useState } from 'react'
import type { ProposeState } from './useShortsJobs'
import type { LlmStatus, ShortsJob, ProposalSummary, ShortsSettings } from './shortsApi'
import { proposalFacts, proposalHeadline } from './states'

// the server's limits (shorts.SETTING_LIMITS, MIN_SPREAD_S); the server says so when a value is refused
const LIMITS_TEXT = 'Shortest 3–120 s, longest 5–180 s and at least 5 s more than the shortest.'
const COUNTS = Array.from({ length: 20 }, (_, i) => i + 1)

interface Props {
  settings: ShortsSettings
  autoCount: number
  llm: LlmStatus
  propose: ProposeState
  running: boolean
  lastJob: ShortsJob | null // the latest run's job (with how it ended)
  summary: ProposalSummary | null // what the last finished run did
  settingsError: string | null
  onStart: () => void
  onStop: () => void
  onSettings: (changes: Partial<ShortsSettings>) => void
  onCheckClaude: () => void
  onDismissError: () => void
}

function SecondsField({ label, value, onCommit }: { label: string; value: number; onCommit: (v: number) => void }) {
  const [text, setText] = useState(String(value))
  const [focused, setFocused] = useState(false)
  useEffect(() => {
    if (!focused) setText(String(value))
  }, [value, focused])
  const commit = () => {
    const v = Number(text.replace(',', '.'))
    if (text.trim() !== '' && v !== value) onCommit(v)
    else setText(String(value))
  }
  return (
    <label className="sh-num">
      <span>{label}</span>
      <input
        type="number"
        step={1}
        value={text}
        aria-label={`${label} (seconds)`}
        onFocus={() => setFocused(true)}
        onBlur={() => {
          setFocused(false)
          commit()
        }}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter') e.currentTarget.blur()
        }}
      />
      <span className="muted">s</span>
    </label>
  )
}

export function ProposePanel(props: Props) {
  const { settings, autoCount, llm, propose, running, lastJob, summary } = props
  const live = propose.live
  const ended = !running && lastJob && (lastJob.state === 'error' || lastJob.state === 'done') ? lastJob : null
  const progress = live && running ? live.progress : 0
  // the settings stay open until there is a first proposal; then they fold into one line
  const [settingsOpen, setSettingsOpen] = useState(!summary)
  return (
    <section className="sh-propose" aria-label="Find the best moments">
      <div className="sh-propose-go">
        <button className="rv-btn primary" onClick={props.onStart} disabled={running}>
          {running ? 'Finding the best moments…' : 'Find the best moments'}
        </button>
        {running && (
          <button className="rv-btn subtle" onClick={props.onStop} disabled={propose.stopping}>
            {propose.stopping ? 'Stopping…' : 'Stop'}
          </button>
        )}
      </div>

      {!llm.available && llm.message && !running && (
        <p className="rv-warn-box sh-claude">
          Claude cannot be used: {llm.message}{' '}
          <button className="rv-link" onClick={props.onCheckClaude}>
            Check again
          </button>
        </p>
      )}

      <details
        className="sh-settings-box"
        open={settingsOpen || !!props.settingsError}
        onToggle={(e) => setSettingsOpen(e.currentTarget.open)}
      >
        <summary>
          What to look for:{' '}
          <span className="muted">
            {settings.min_s}–{settings.max_s} s,{' '}
            {settings.count == null ? `automatic number (${autoCount})` : `${settings.count} ${settings.count === 1 ? 'short' : 'shorts'}`}
          </span>
        </summary>
        <div className="sh-settings" aria-label="What to look for">
          <SecondsField label="Shortest" value={settings.min_s} onCommit={(v) => props.onSettings({ min_s: v })} />
          <SecondsField label="Longest" value={settings.max_s} onCommit={(v) => props.onSettings({ max_s: v })} />
          <label className="sh-num">
            <span>How many</span>
            <select
              value={settings.count == null ? '' : String(settings.count)}
              onChange={(e) => props.onSettings({ count: e.target.value === '' ? null : Number(e.target.value) })}
              aria-label="How many"
            >
              <option value="">Automatic ({autoCount})</option>
              {COUNTS.map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </label>
        </div>
        <p className="muted sh-hint">
          {LIMITS_TEXT} Automatic: about one per two minutes of video, 3 to 10. Shorts you made or changed stay.
        </p>
      </details>
      {props.settingsError && (
        <p className="bad error-box sh-error" role="alert">
          {props.settingsError}{' '}
          <button className="rv-link" onClick={props.onDismissError}>
            OK
          </button>
        </p>
      )}

      {running && (
        <>
          <div className="progress sh-propose-progress" role="progressbar" aria-valuenow={Math.round(progress * 100)}>
            <div className="bar" style={{ width: `${Math.round(progress * 100)}%` }} />
            <span className="progress-label">{Math.round(progress * 100)}%</span>
          </div>
          <p className="muted sh-progress-text">{live?.message || 'starting'}</p>
        </>
      )}
      {/* the answer when it was started; once it has ended, what it did says the rest */}
      {propose.note && running && <p className="rv-warn sh-note">{propose.note}</p>}
      {propose.error && <p className="bad error-box">{propose.error}</p>}
      {ended?.state === 'error' &&
        (ended.cancelled ? (
          <p className="muted sh-note">Stopped: nothing was changed.</p>
        ) : (
          <p className="bad error-box">Finding the moments failed: {ended.error || 'no reason given'}</p>
        ))}

      {summary && !running && (
        <div className="sh-summary" data-testid="proposal-summary">
          <p>
            {(summary.proposed > 0 || summary.warnings.length === 0) && <strong>{proposalHeadline(summary)} </strong>}
            <span className="muted">{proposalFacts(summary)}</span>
          </p>
          {summary.warnings.map((w) => (
            <p key={w} className="rv-warn sh-warning">
              {w}
            </p>
          ))}
          {summary.rejected.length > 0 && (
            <details className="sh-rejected">
              <summary>Left out ({summary.rejected.length})</summary>
              <ul>
                {summary.rejected.map((r) => (
                  <li key={r}>{r}</li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}
    </section>
  )
}
