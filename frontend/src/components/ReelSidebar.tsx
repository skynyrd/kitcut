import { Fragment, memo, useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import type { ClipSummary } from '../api'
import { NO_SOUND_LABEL, noSoundHint } from '../processing'

interface Props {
  clips: ClipSummary[]
  activeId: string | null
  busyIds: string[]
  progressMsg: string
  pageSize: number
  model: string // ASR model "transcribe all" will use (hint text only)
  onSelect: (id: string) => void
  onReorder: (clipIds: string[]) => void
  onRemove: (id: string) => void
  onAddVideos: (files: File[]) => void
  onTranscribeAll: () => void
  onStopTranscribe: () => void
  stageText?: Record<string, string> // clip id → stage of the reel's processing run
  children?: ReactNode // extra sidebar sections (the library panel)
}

interface MenuState {
  x: number
  y: number
  clipId: string
}

// memo: App re-renders ~4×/s during playback (subtitle/highlight state); the
// sidebar's props only change on real clip/list events (phase 22.4)
export const ReelSidebar = memo(function ReelSidebar({
  clips,
  activeId,
  busyIds,
  progressMsg,
  pageSize,
  model,
  onSelect,
  onReorder,
  onRemove,
  onAddVideos,
  onTranscribeAll,
  onStopTranscribe,
  stageText,
  children,
}: Props) {
  const [dragId, setDragId] = useState<string | null>(null)
  const [menu, setMenu] = useState<MenuState | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  function handleDrop(targetId: string) {
    if (!dragId || dragId === targetId) return setDragId(null)
    const ids = clips.map((c) => c.id)
    const from = ids.indexOf(dragId)
    const to = ids.indexOf(targetId)
    setDragId(null)
    if (from < 0 || to < 0) return
    ids.splice(to, 0, ids.splice(from, 1)[0])
    onReorder(ids)
  }

  const allTranscribed = clips.length > 0 && clips.every((c) => c.transcribed)
  const transcribedCount = clips.filter((c) => c.transcribed).length
  const isTranscribingAny = busyIds.length > 0
  const hasStages = !!stageText && Object.keys(stageText).length > 0

  useEffect(() => {
    if (!menu) return
    const close = () => setMenu(null)
    window.addEventListener('click', close)
    return () => window.removeEventListener('click', close)
  }, [menu])

  function statusText(c: ClipSummary): string {
    if (c.source_missing) return 'source missing: reconnect the drive'
    if (stageText?.[c.id]) return stageText[c.id]
    if (busyIds.includes(c.id)) return 'transcribing…'
    if (c.asset_id) return 'library'
    if (c.no_sound) return NO_SOUND_LABEL
    if (c.transcribed) return c.has_words === false ? 'no words' : (c.language ?? 'transcribed')
    return c.status
  }

  return (
    <aside className="reel-sidebar">
      <div className="reel-sidebar-head">
        <h2>Videos</h2>
        <span className="muted">{clips.length}</span>
      </div>

      <ol className="clip-list" style={{ '--min-rows': Math.min(clips.length, 3) } as CSSProperties}>
        {clips.map((c, i) => (
          <Fragment key={c.id}>
            {i % pageSize === 0 && clips.length > pageSize && (
              <li className="clip-section" aria-hidden="true">
                Part {Math.floor(i / pageSize) + 1}
              </li>
            )}
          <li
            className={
              'clip-item' +
              (c.id === activeId ? ' active' : '') +
              (c.id === dragId ? ' dragging' : '')
            }
            draggable
            onDragStart={() => setDragId(c.id)}
            onDragOver={(e) => e.preventDefault()}
            onDrop={() => handleDrop(c.id)}
            onClick={() => onSelect(c.id)}
            onContextMenu={(e) => {
              e.preventDefault()
              setMenu({ x: e.clientX, y: e.clientY, clipId: c.id })
            }}
          >
            <span className="clip-grip" title="drag to reorder">
              ⠿
            </span>
            {busyIds.includes(c.id) && <span className="loading-dot" style={{ color: '#5dff8f' }}>●</span>}
            <span className="clip-index">{i + 1}</span>
            <span className="clip-main">
              <span className="clip-name" title={c.name}>
                {c.asset_id && (
                  <span className="clip-asset-badge" title="library asset">
                    ★{' '}
                  </span>
                )}
                {c.name}
              </span>
              <span className="clip-sub" title={noSoundHint(c.no_sound)}>
                {c.duration != null ? `${c.duration.toFixed(1)}s` : '—'} · {statusText(c)}
                {c.width != null && !c.proxy_ready && ' · optimizing…'}
              </span>
            </span>
            <button
              className="clip-remove"
              title="remove from reel"
              onClick={(e) => {
                e.stopPropagation()
                onRemove(c.id)
              }}
            >
              ×
            </button>
          </li>
          </Fragment>
        ))}
        {!clips.length && <li className="muted clip-empty">No videos yet.</li>}
      </ol>

      {menu && (
        <div className="rwt-menu" style={{ left: menu.x, top: menu.y }}>
          <button
            onClick={() => {
              onRemove(menu.clipId)
              setMenu(null)
            }}
          >
            Delete clip
          </button>
        </div>
      )}

      <div className="reel-actions">
        <input
          ref={fileRef}
          type="file"
          accept="video/*"
          multiple
          style={{ display: 'none' }}
          onChange={(e) => {
            const files = e.target.files
            if (files?.length) onAddVideos(Array.from(files))
            e.target.value = ''
          }}
        />
        <button onClick={() => fileRef.current?.click()} disabled={!!progressMsg || isTranscribingAny}>
          + Add videos
        </button>
        {!isTranscribingAny && !allTranscribed && (
          <button onClick={onTranscribeAll} disabled={!clips.length || !!progressMsg}>
            Transcribe all
          </button>
        )}
        {!isTranscribingAny && allTranscribed && (
          // the same run: with nothing left to transcribe it only does the steps after the
          // clips, for what they have not covered (a clip transcribed again, for one, or
          // every clip of a video from before these steps existed)
          <button
            onClick={onTranscribeAll}
            disabled={!!progressMsg}
            title="Proofreading, clean-up and subtitles for what they have not covered yet, such as a clip transcribed again. Nothing is transcribed again."
          >
            Process changes
          </button>
        )}
        {isTranscribingAny && (
          <button onClick={onStopTranscribe} style={{ backgroundColor: '#d32f2f' }}>
            Stop transcribing
          </button>
        )}
        {!allTranscribed && clips.length > 0 && !isTranscribingAny && (
          <span className="muted" style={{ fontSize: '0.85em' }}>
            (uses model: {model})
          </span>
        )}
        {isTranscribingAny && (
          <div className="progress-indicator">
            <span className="loading-dot">●</span>
            <span className="muted">
              Transcribing {transcribedCount}/{clips.length}
              {/* a reel run lists its waiting clips as busy too: the panel below has the detail */}
              {busyIds.length > 0 && !hasStages && ` · ${busyIds.length} active`}
            </span>
          </div>
        )}
        {progressMsg && !isTranscribingAny && (
          <div className="progress-indicator">
            <span className="loading-dot">●</span>
            <span className="muted">{progressMsg}</span>
          </div>
        )}
      </div>

      {children}
    </aside>
  )
})
