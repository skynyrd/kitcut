import { useEffect, useRef, useState } from 'react'
import { libraryMediaUrl, type AssetChanges, type LibraryAsset } from '../api'
import { useMediaRef } from '../media'
import { fmtClock, fmtDuration, KIND_LABEL, originText } from './libraryFormat'
import { TagEditor } from './TagEditor'
import { TrimBar } from './TrimBar'

interface Props {
  asset: LibraryAsset
  knownTags: string[]
  /** resolves to whether the change was stored */
  onChange: (changes: AssetChanges) => Promise<boolean>
  onInsert: (asset: LibraryAsset) => void
  onOverlay?: (asset: LibraryAsset) => void
  onDelete: (asset: LibraryAsset) => void
  onClose: () => void
}

/** The selected asset: a preview with sound, its name and tags to edit in
 *  place, the default trim on a small player, and what to do with it.
 *  (The panel mounts one per asset, `key`ed by its id.) */
export function LibraryInspector({ asset: a, knownTags, onChange, onInsert, onOverlay, onDelete, onClose }: Props) {
  const [name, setName] = useState(a.name)
  const duration = a.duration ?? 0
  const trimmable = (a.kind === 'video' || a.kind === 'audio') && duration > 0
  const [trim, setTrim] = useState<[number, number]>([a.trim_in ?? 0, a.trim_out ?? duration])
  const [now, setNow] = useState<number | null>(null)
  const media = useRef<HTMLVideoElement & HTMLAudioElement>(null)
  const setMedia = useMediaRef(media) // a preview that is closed lets go of its download
  const trimRef = useRef(trim)
  trimRef.current = trim
  const stored = useRef(a) // the asset as the library last gave it
  stored.current = a
  // Trim changes go to the server one at a time, the latest position winning:
  // quick nudges must not overtake each other on the way, and the answer to
  // an earlier one must not move the handles back.
  const sending = useRef(false)
  const waiting = useRef<AssetChanges | null>(null)

  // the same asset changed elsewhere
  useEffect(() => setName(a.name), [a.id, a.name])
  useEffect(() => {
    if (sending.current || waiting.current) return // an answer to a change that is still on its way
    setTrim([a.trim_in ?? 0, a.trim_out ?? a.duration ?? 0])
  }, [a.id, a.trim_in, a.trim_out, a.duration])

  function commitName() {
    const n = name.trim()
    if (!n || n === a.name) {
      setName(a.name)
      return
    }
    void onChange({ name: n })
  }

  function sendTrim(changes: AssetChanges) {
    if (sending.current) {
      waiting.current = changes // only the latest position matters
      return
    }
    sending.current = true
    void onChange(changes).then((ok) => {
      sending.current = false
      const next = waiting.current
      waiting.current = null
      if (next) sendTrim(next)
      else if (!ok) {
        // refused: back to what is stored
        const s = stored.current
        setTrim([s.trim_in ?? 0, s.trim_out ?? s.duration ?? 0])
      }
    })
  }

  function commitTrim(lo: number, hi: number) {
    setTrim([lo, hi])
    sendTrim({ trim_in: lo, trim_out: hi >= duration - 0.01 ? null : hi })
  }

  function seek(t: number) {
    const m = media.current
    if (m) m.currentTime = t
  }

  function here(): number {
    return media.current?.currentTime ?? 0
  }

  const [lo, hi] = trim
  const mediaUrl = libraryMediaUrl(a.id)
  const loopTrim = {
    onLoadedMetadata: () => seek(trimRef.current[0]),
    onTimeUpdate: () => {
      const m = media.current
      if (!m) return
      setNow(m.currentTime)
      const [start, end] = trimRef.current
      if (end && m.currentTime >= end - 0.02) {
        m.currentTime = start // the preview loops the kept part
      }
    },
  }

  const facts = [
    KIND_LABEL[a.kind],
    a.width && a.height ? `${a.width}×${a.height}` : null,
    a.duration != null && a.kind !== 'image' ? fmtDuration(a.duration) : null,
    a.kind === 'video' ? (a.has_audio === false ? 'no sound' : 'with sound') : null,
    a.use_count ? `used ${a.use_count}×` : 'not used yet',
  ].filter(Boolean)

  return (
    <section className="lib-inspector" aria-label={`Details of ${a.name}`}>
      <div className="lib-inspector-head">
        <input
          className="lib-name-input"
          aria-label="Name"
          value={name}
          onChange={(e) => setName(e.target.value)}
          onBlur={commitName}
          onKeyDown={(e) => {
            if (e.key === 'Enter') e.currentTarget.blur()
            if (e.key === 'Escape') {
              setName(a.name)
              e.stopPropagation()
            }
          }}
        />
        <button type="button" className="lib-icon-btn" aria-label="Close the details" onClick={onClose}>
          ×
        </button>
      </div>

      <div className="lib-preview">
        {a.kind === 'video' && (
          <video key={a.id} ref={setMedia} src={mediaUrl} controls autoPlay playsInline {...loopTrim} />
        )}
        {a.kind === 'audio' && <audio key={a.id} ref={setMedia} src={mediaUrl} controls autoPlay {...loopTrim} />}
        {(a.kind === 'gif' || a.kind === 'image') && <img src={mediaUrl} alt={a.name} />}
      </div>

      {trimmable && (
        <div className="lib-trim-box">
          <TrimBar
            duration={duration}
            start={lo}
            end={hi}
            current={now}
            onChange={(s, e) => {
              const moved = s !== trimRef.current[0] ? s : e
              setTrim([s, e])
              seek(moved)
            }}
            onCommit={commitTrim}
            onSeek={seek}
          />
          <div className="lib-trim-text">
            <span>
              {fmtClock(lo)} – {fmtClock(hi)} · plays {fmtDuration(hi - lo)}
            </span>
          </div>
          <div className="lib-trim-buttons">
            <button type="button" onClick={() => commitTrim(Math.min(here(), hi - 0.1), hi)}>
              Start here
            </button>
            <button type="button" onClick={() => commitTrim(lo, Math.max(here(), lo + 0.1))}>
              End here
            </button>
            <button type="button" disabled={lo === 0 && hi >= duration - 0.01} onClick={() => commitTrim(0, duration)}>
              Whole file
            </button>
          </div>
        </div>
      )}

      <TagEditor tags={a.tags ?? []} known={knownTags} onChange={(tags) => void onChange({ tags })} />

      <p className="lib-facts">{facts.join(' · ')}</p>
      <p className="lib-origin" title={originText(a)}>
        {originText(a)}
      </p>

      <div className="lib-inspector-actions">
        <button
          type="button"
          aria-pressed={!!a.favorite}
          onClick={() => void onChange({ favorite: !a.favorite })}
        >
          {a.favorite ? '★ Favourite' : '☆ Favourite'}
        </button>
        {a.kind === 'video' && (
          <button type="button" className="lib-primary" onClick={() => onInsert(a)}>
            ＋ Insert
          </button>
        )}
        {onOverlay && (
          <button type="button" className="lib-primary" onClick={() => onOverlay(a)}>
            Put over the video
          </button>
        )}
        <button type="button" className="lib-danger" onClick={() => onDelete(a)}>
          Delete
        </button>
      </div>
    </section>
  )
}
