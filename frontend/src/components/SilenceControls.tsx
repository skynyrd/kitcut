import { memo } from 'react'
import type { CutParams, CutStats } from '../api'
import { removedSummary } from '../cutStats'

export type ApplyScope = 'all' | 'clip'

interface Props {
  params: CutParams
  stats: CutStats | null
  busy?: boolean
  scope: ApplyScope
  onScopeChange: (scope: ApplyScope) => void
  onChange: (params: CutParams) => void
  /** Drop the hand edits to the cuts of the active clip / of every clip (after
   *  the user confirms); undoable. */
  onReset?: (which: 'clip' | 'all') => void
}

interface SliderProps {
  label: string
  value: number
  min: number
  max: number
  step: number
  unit?: string
  disabled?: boolean
  onChange: (v: number) => void
}

function Slider({ label, value, min, max, step, unit, disabled, onChange }: SliderProps) {
  return (
    <label className="slider">
      <span className="slider-label">
        {label}
        <strong>
          {value}
          {unit}
        </strong>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </label>
  )
}

// memo: props only change on real cut-param/stat updates, not playback ticks
export const SilenceControls = memo(function SilenceControls({
  params,
  stats,
  busy,
  scope,
  onScopeChange,
  onChange,
  onReset,
}: Props) {
  const set = (patch: Partial<CutParams>) => onChange({ ...params, ...patch })
  const adaptive = params.mode === 'adaptive'
  const removed = removedSummary(stats)
  const reset = (which: 'clip' | 'all') => {
    const what = which === 'clip' ? 'this video' : 'every video in the project'
    if (
      window.confirm(
        `Reset the cuts of ${what}? Cuts you added, moved, resized or deleted go back to the automatic ones from the current settings. Removed words stay removed. You can undo this with ⌘Z.`,
      )
    )
      onReset?.(which)
  }

  return (
    <div className="silence-controls">
      <div className="apply-row">
        <span>Apply to</span>
        <div className="seg-toggle">
          <button
            className={scope === 'all' ? 'active' : ''}
            onClick={() => onScopeChange('all')}
          >
            All videos
          </button>
          <button
            className={scope === 'clip' ? 'active' : ''}
            onClick={() => onScopeChange('clip')}
          >
            This video
          </button>
        </div>
        <span className="muted apply-hint">
          {scope === 'all'
            ? 'edits the reel default and recomputes every video'
            : 'edits only the active video'}
        </span>
      </div>

      <div className="mode-row">
        <span>Mode</span>
        <div className="seg-toggle">
          <button className={!adaptive ? 'active' : ''} onClick={() => set({ mode: 'uniform' })}>
            Uniform
          </button>
          <button className={adaptive ? 'active' : ''} onClick={() => set({ mode: 'adaptive' })}>
            Adaptive
          </button>
        </div>
        {stats && (
          <span className="stats">
            −{stats.removed_s}s · {stats.final_s}s final · {stats.n_cuts} cuts
            {busy ? ' · updating…' : ''}
          </span>
        )}
      </div>
      {removed && <div className="removed-by muted">Removed: {removed}</div>}

      <div className="sliders">
        <Slider
          label="Speech threshold"
          value={params.vad_threshold}
          min={0.1}
          max={0.9}
          step={0.05}
          onChange={(v) => set({ vad_threshold: Math.round(v * 20) / 20 })}
        />
        <Slider
          label="Min pause to cut"
          value={params.speech_min_silence_ms}
          min={100}
          max={2000}
          step={50}
          unit="ms"
          onChange={(v) => set({ speech_min_silence_ms: v })}
        />
        <Slider
          label="Padding"
          value={params.pad_ms}
          min={0}
          max={500}
          step={10}
          unit="ms"
          onChange={(v) => set({ pad_ms: v })}
        />
      </div>

      <fieldset className="broll">
        <legend>Start and end of each video</legend>
        <label className="check">
          <input
            type="checkbox"
            checked={params.trim_edges}
            onChange={(e) => set({ trim_edges: e.target.checked })}
          />
          Cut what comes before the first word and after the last
        </label>
        <div className="sliders">
          <Slider
            label="Keep before the first word"
            value={params.lead_in_ms}
            min={0}
            max={1500}
            step={50}
            unit="ms"
            disabled={!params.trim_edges}
            onChange={(v) => set({ lead_in_ms: v })}
          />
          <Slider
            label="Keep after the last word"
            value={params.lead_out_ms}
            min={0}
            max={2000}
            step={50}
            unit="ms"
            disabled={!params.trim_edges}
            onChange={(v) => set({ lead_out_ms: v })}
          />
        </div>
      </fieldset>

      {adaptive && (
        <fieldset className="broll">
          <legend>Long gaps</legend>
          <label className="check">
            <input
              type="checkbox"
              checked={params.cut_dead_air}
              onChange={(e) => set({ cut_dead_air: e.target.checked })}
            />
            Cut long quiet gaps (dead air)
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={params.keep_nonspeech}
              onChange={(e) => set({ keep_nonspeech: e.target.checked })}
            />
            {params.cut_dead_air
              ? 'Keep long gaps that have sound in them (b-roll)'
              : 'Keep long gaps (b-roll)'}
          </label>
          <div className="sliders">
            <Slider
              label="A gap is long from"
              value={params.broll_min_ms}
              min={500}
              max={8000}
              step={100}
              unit="ms"
              onChange={(v) => set({ broll_min_ms: v })}
            />
            <Slider
              label="B-roll keep"
              value={params.broll_keep_ms}
              min={0}
              max={4000}
              step={100}
              unit="ms"
              disabled={params.keep_nonspeech}
              onChange={(v) => set({ broll_keep_ms: v })}
            />
          </div>
        </fieldset>
      )}

      {onReset && (
        <div className="reset-row">
          <button onClick={() => reset('clip')}>Reset this clip's cuts</button>
          <button onClick={() => reset('all')}>Reset all clips</button>
        </div>
      )}
    </div>
  )
})
