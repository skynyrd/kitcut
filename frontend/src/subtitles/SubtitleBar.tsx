/** The subtitles of this video at a glance: the languages (and whether they
 *  have to be built again), building with its progress, why they are out of
 *  date in the server's words, what Claude can do, and the files. */
import type { SubtitlesState } from './api'
import { jobStopped, subtitleFileUrl } from './api'
import { choiceOf, currentOption, langName, languageOptions } from './languages'
import { whenText } from './proofQueue'
import { unbuilt } from './rows'
import type { SubtitlesData } from './useTextData'

interface Props {
  reelId: string
  data: SubtitlesData
  /** the words were just changed here and the subtitles are about to be built again by themselves */
  rebuildSoon?: boolean
}

export function SubtitleBar({ reelId, data, rebuildSoon }: Props) {
  const state: SubtitlesState | null = data.state
  if (!state) return null
  const options = languageOptions(state.spoken, state.settings)
  const chosen = currentOption(options, state.settings)
  const running = data.running
  const job = state.job
  const pct = Math.round((job?.progress ?? 0) * 100)
  const missing = state.built ? unbuilt(state) : []
  const stale = state.out_of_date?.stale ? state.out_of_date.reasons : []
  const translating = state.settings.languages.some((l) => l !== state.spoken)
  const llm = state.llm
  const tracks = Object.values(state.tracks)
  // what the last build said right away, while it runs; then what the built subtitles say
  const warnings = running && data.warning && !state.warnings.includes(data.warning) ? [data.warning, ...state.warnings] : state.warnings

  const buildButton = (label: string) => (
    <button className="rv-btn" onClick={() => void data.build()} disabled={running || data.busy === 'build'}>
      {label}
    </button>
  )

  return (
    <div className="st-bar">
      <div className="st-head">
        <h2>Subtitles</h2>
        <div className="seg-toggle" role="group" aria-label="Languages of the subtitles">
          {options.map((o) => (
            <button
              key={o.id}
              className={chosen === o.id ? 'active' : ''}
              aria-pressed={chosen === o.id}
              disabled={data.busy === 'languages' || running}
              onClick={() => chosen !== o.id && void data.setLanguages(choiceOf(o))}
              title={o.auto ? 'The language spoken in the video' : undefined}
            >
              {o.label}
            </button>
          ))}
        </div>
        <span className="st-spacer" />
        {running ? (
          <button className="rv-btn subtle" onClick={() => void data.stop()}>
            Stop
          </button>
        ) : (
          buildButton(state.built ? 'Build again' : 'Build the subtitles')
        )}
      </div>

      {running && (
        <div className="st-progress" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
          <div className="progress">
            <div className="bar" style={{ width: `${pct}%` }} />
            <span className="progress-label">{job?.message || 'starting'}</span>
          </div>
        </div>
      )}
      {!running && jobStopped(job) && <p className="muted st-note">Stopped before the end: the subtitles are as they were.</p>}
      {!running && job?.state === 'error' && job.error && !jobStopped(job) && (
        <p className="bad st-note">The build failed: {job.error}</p>
      )}

      {!running && rebuildSoon && stale.length > 0 && (
        <p className="muted st-note" data-testid="subs-soon">
          The words changed: the subtitles are built again in a moment.
        </p>
      )}
      {!running && !(rebuildSoon && stale.length > 0) && (stale.length > 0 || missing.length > 0) && (
        <p className="rv-warn-box st-line" data-testid="subs-stale">
          {stale.length > 0 && <>Out of date: {stale.join('; ')}. </>}
          {missing.length > 0 && (
            <>
              {missing.map(langName).join(' and ')} {missing.length === 1 ? 'is' : 'are'} not built yet.{' '}
            </>
          )}
          {buildButton(stale.length ? 'Build again' : 'Build')}
        </p>
      )}
      {translating && llm && !llm.available && !warnings.some((w) => /Claude/.test(w)) && (
        <p className="rv-warn st-note" data-testid="translate-off">
          Translations need Claude, which cannot be used: {llm.message ?? 'no reason given'} Earlier translations are kept.
        </p>
      )}
      {warnings.map((w) => (
        <p key={w} className="rv-warn st-note">
          {w}
        </p>
      ))}
      {data.error && (
        <p className="bad st-note" role="alert">
          {data.error}{' '}
          <button className="rv-link" onClick={() => data.setError(null)}>
            OK
          </button>
        </p>
      )}

      {state.built && (
        <div className="st-files">
          <span className="muted">
            Built {state.built_at ? whenText(state.built_at) : ''}: {state.counts.cues} subtitles
            {state.counts.edited ? `, ${state.counts.edited} changed by hand` : ''}.
          </span>
          {tracks.map((t) => (
            <span key={t.lang} className="st-file">
              {t.name}:{' '}
              <a href={subtitleFileUrl(reelId, t.lang, 'srt')} download>
                .srt
              </a>{' '}
              <a href={subtitleFileUrl(reelId, t.lang, 'vtt')} download>
                .vtt
              </a>
            </span>
          ))}
        </div>
      )}
    </div>
  )
}
