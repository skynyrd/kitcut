import { memo, useState } from 'react'
import type { AutocleanCounts, ProcessStatus } from '../api'
import { cleanupLine, formatDuration, runHeadline, stageLabel } from '../processing'
import '../processing.css'

interface Props {
  status: ProcessStatus | null
  cleanup: AutocleanCounts | null
  onCancel: () => void
  onRetry: () => void // run again: picks up failed and unprocessed clips
}

/** Compact view of the reel's server-side processing: overall bar, each
 *  clip's stage, failures with a retry, cancel, and what the clean-up did. */
export const ProcessingPanel = memo(function ProcessingPanel({
  status,
  cleanup,
  onCancel,
  onRetry,
}: Props) {
  const [hiddenJob, setHiddenJob] = useState<string | null>(null)
  if (!status || status.state === 'idle' || status.job_id === hiddenJob) return null

  const running = status.state === 'running'
  const pct = Math.round(status.progress * 100)
  const failed = status.clips.filter((c) => c.stage === 'error')
  const cleanStep = status.reel_steps.find((s) => s.name === 'autoclean')
  const line = cleanupLine(cleanup) ?? cleanStep?.summary ?? null

  return (
    <section className="proc-panel" aria-label="processing">
      <div className="proc-head">
        <strong>Processing</strong>
        {running ? (
          <button
            className="proc-cancel"
            onClick={onCancel}
            disabled={status.cancel_requested}
            title="stop after the current step; finished clips stay"
          >
            Cancel
          </button>
        ) : (
          <button
            className="proc-close"
            onClick={() => setHiddenJob(status.job_id)}
            title="hide"
            aria-label="hide"
          >
            ×
          </button>
        )}
      </div>
      <div className="proc-headline">{runHeadline(status)}</div>
      <div
        className="proc-bar"
        role="progressbar"
        aria-valuenow={pct}
        aria-valuemin={0}
        aria-valuemax={100}
      >
        <div className="proc-fill" style={{ width: `${pct}%` }} />
      </div>
      {running && <div className="proc-msg">{status.message}</div>}

      {/* per-clip stages while it runs; afterwards the sidebar says it all */}
      {running && (
        <ol className="proc-clips">
          {status.clips.map((c, i) => (
            <li key={c.id} className={`proc-clip st-${c.stage}`} title={c.error ?? c.note ?? undefined}>
              <span className="proc-i">{i + 1}</span>
              <span className="proc-name">{c.name}</span>
              <span className="proc-dur">{formatDuration(c.duration)}</span>
              <span className="proc-stage">{stageLabel(c)}</span>
            </li>
          ))}
        </ol>
      )}

      {failed.length > 0 && (
        <div className="proc-errors">
          {failed.map((c) => (
            <div key={c.id} className="proc-error">
              <strong>{c.name}:</strong> {c.error}
            </div>
          ))}
          {!running && (
            <button onClick={onRetry} className="proc-retry">
              Retry {failed.length === 1 ? 'the failed clip' : `the ${failed.length} failed clips`}
            </button>
          )}
        </div>
      )}

      {cleanStep && cleanStep.state !== 'pending' && (
        <div className={`proc-step st-${cleanStep.state}`}>
          <span className="proc-step-label">{cleanStep.label}:</span>{' '}
          {cleanStep.state === 'running' && (cleanStep.message || 'running…')}
          {cleanStep.state === 'done' && line}
          {cleanStep.state === 'skipped' && `skipped (${cleanStep.message})`}
          {cleanStep.state === 'cancelled' && 'not run (cancelled)'}
          {cleanStep.state === 'error' && `failed: ${cleanStep.error}`}
          {cleanStep.note && <div className="proc-note">{cleanStep.note}</div>}
        </div>
      )}
    </section>
  )
})
