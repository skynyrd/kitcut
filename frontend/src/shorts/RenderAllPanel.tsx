/** Rendering the shorts that are not up to date, one after the other, in the
 *  chosen quality: the progress with the server's messages, Stop, and what
 *  the run did (rendered, failed and why, what was not rendered because it is
 *  hidden). */
import type { Quality, ShortRow } from './shortsApi'
import type { RenderRun } from './useShortsJobs'
import { QUALITIES } from './states'

interface Props {
  shorts: ShortRow[]
  needing: ShortRow[]
  run: RenderRun | null
  quality: Quality
  folder: string
  onQuality: (q: Quality) => void
  onRenderAll: () => void
  onStop: () => void
  onClear: () => void
  onSelect: (id: string) => void
}

function plural(n: number, one: string, many: string): string {
  return `${n} ${n === 1 ? one : many}`
}

export function RenderAllPanel({ shorts, needing, run, quality, folder, onQuality, onRenderAll, onStop, onClear, onSelect }: Props) {
  const running = !!run?.running
  const shown = run?.all ? run : null // a single short's render shows with that short
  const titleOf = (id: string) => shorts.find((s) => s.id === id)?.title ?? 'a short'
  const hidden = shorts.filter((s) => s.hidden)
  const n = run?.ids.length ?? 0
  const live = run?.live ?? null
  const overall = run && n > 0 ? Math.min(1, (run.index + (live?.progress ?? 0)) / n) : (live?.progress ?? 0)
  const label =
    run && n > 1 && run.index < n
      ? `${run.index + 1} of ${n} “${titleOf(run.ids[run.index])}”: ${live?.message || 'starting'}`
      : live?.message || 'starting'

  return (
    <section className="sh-render-all" aria-label="Render">
      <div className="sh-render-go">
        <button
          className="rv-btn primary"
          onClick={onRenderAll}
          disabled={running || needing.length === 0}
          title={needing.length ? 'Render every short that has no up-to-date file' : 'Every short is rendered and up to date'}
        >
          {running ? 'Rendering…' : `Render all${needing.length ? ` (${needing.length})` : ''}`}
        </button>
        <div className="seg-toggle" role="group" aria-label="Quality">
          {QUALITIES.map((q) => (
            <button
              key={q.id}
              className={q.id === quality ? 'active' : ''}
              onClick={() => onQuality(q.id)}
              title={q.title}
              disabled={running}
            >
              {q.label}
            </button>
          ))}
        </div>
        {running && shown && (
          <button className="rv-btn subtle" onClick={onStop} disabled={run?.stopping}>
            {run?.stopping ? 'Stopping…' : 'Stop'}
          </button>
        )}
      </div>
      <p className="muted sh-hint">
        {needing.length
          ? `${plural(needing.length, 'short is', 'shorts are')} not rendered or made from an earlier edit.`
          : shorts.some((s) => !s.hidden)
            ? 'Every short is rendered and up to date.'
            : 'Nothing to render yet.'}{' '}
        <span title={folder}>Files go into the video’s export folder, “shorts”.</span>
      </p>

      {running && shown && (
        <>
          <div className="progress" role="progressbar" aria-valuenow={Math.round(overall * 100)}>
            <div className="bar" style={{ width: `${Math.round(overall * 100)}%` }} />
            <span className="progress-label">{Math.round(overall * 100)}%</span>
          </div>
          <p className="muted sh-progress-text" title={label}>
            {label}
          </p>
        </>
      )}
      {shown?.note && <p className="rv-warn sh-note">{shown.note}</p>}

      {shown && !running && n > 0 && (
        <div className="sh-run" data-testid="render-run">
          <p>
            {shown.stopped ? 'Stopped. ' : 'Done. '}
            {plural(shown.rendered.length, 'short', 'shorts')} rendered
            {shown.failed.length > 0 && `, ${shown.failed.length} failed`}.{' '}
            <button className="rv-link" onClick={onClear}>
              OK
            </button>
          </p>
          {shown.failed.length > 0 && (
            <ul className="sh-file-notes">
              {shown.failed.map((f) => (
                <li key={f.id}>
                  <button className="rv-link sh-inline" onClick={() => onSelect(f.id)}>
                    “{f.title}”
                  </button>
                  : {f.error}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
      {hidden.length > 0 && (
        <p className="muted sh-hint">
          Not rendered while hidden: {hidden.map((s) => `“${s.title}” (${s.hidden})`).join('; ')}.
        </p>
      )}
    </section>
  )
}
