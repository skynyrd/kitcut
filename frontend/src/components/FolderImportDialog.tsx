import { useEffect, useRef, useState } from 'react'
import {
  createReelFromFolder,
  pickFolder,
  scanFolder,
  type FolderScan,
  type ReelFromFolderResult,
} from '../api'
import {
  formatBytes,
  formatDuration,
  orderFromFileDates,
  rememberSubtitleChoice,
  scanSummary,
  shownSubtitleChoice,
  storedSubtitleChoice,
  subtitleRequest,
  type SubtitleChoice,
} from '../processing'
import '../processing.css'

interface Props {
  model: string // the recognition model chosen in the editor
  language: string // 'auto' | 'tr' | 'en', shared with the editor
  onLanguage: (value: string) => void
  onClose: () => void
  onCreated: (result: ReelFromFolderResult) => void
}

type Phase = 'picking' | 'path' | 'scanning' | 'review' | 'starting'

function recordedAt(epoch: number): string {
  return new Date(epoch * 1000).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })
}

/** "New video from folder…": choose a folder (the native chooser on macOS,
 *  else a pasted path), check the clips it found in recording order, start.
 *  Nothing is copied; the server links the originals and processes them:
 *  transcribes and cuts every clip, then proofreads, cleans up and builds
 *  the subtitles chosen here. */
export function FolderImportDialog({ model, language, onLanguage, onClose, onCreated }: Props) {
  const [phase, setPhase] = useState<Phase>('picking')
  const [canPick, setCanPick] = useState(true)
  const [path, setPath] = useState('')
  const [scan, setScan] = useState<FolderScan | null>(null)
  const [name, setName] = useState('')
  const [autoclean, setAutoclean] = useState(true)
  const [proofread, setProofread] = useState(true)
  const [subtitleChoice, setSubtitleChoice] = useState<SubtitleChoice>(() => storedSubtitleChoice())
  const [error, setError] = useState<string | null>(null)
  const opened = useRef(false)

  async function doScan(p: string) {
    if (!p.trim()) return
    setError(null)
    setPhase('scanning')
    try {
      const s = await scanFolder(p.trim())
      setScan(s)
      setPath(s.path)
      setName(s.name)
      setPhase('review')
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setPhase('path')
    }
  }

  async function choose() {
    setError(null)
    setPhase('picking')
    try {
      const res = await pickFolder()
      if (res === 'unsupported') {
        setCanPick(false)
        setPhase('path')
      } else if (res.path) {
        await doScan(res.path)
      } else {
        // cancelled: back to where we were, or close if nothing was chosen yet
        if (scan) setPhase('review')
        else onClose()
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setPhase('path')
    }
  }

  useEffect(() => {
    if (opened.current) return // StrictMode runs effects twice in dev
    opened.current = true
    void choose()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && phase !== 'starting') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [phase, onClose])

  async function start() {
    if (!scan) return
    setError(null)
    setPhase('starting')
    try {
      onCreated(
        await createReelFromFolder(scan.path, {
          name: name.trim(),
          autoclean,
          proofread,
          ...subtitleRequest(subtitleChoice),
          model_size: model,
          language: language === 'auto' ? null : language,
        }),
      )
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setPhase('review')
    }
  }

  const busy = phase === 'picking' || phase === 'scanning' || phase === 'starting'

  return (
    <div className="fi-backdrop" onMouseDown={(e) => e.target === e.currentTarget && !busy && onClose()}>
      <div className="fi-dialog" role="dialog" aria-label="New video from folder">
        <h2>New video from folder</h2>

        {phase === 'picking' && (
          <p className="muted">Choose the folder with your clips in the window that opened…</p>
        )}

        {phase !== 'picking' && (
          <form
            className="fi-path"
            onSubmit={(e) => {
              e.preventDefault()
              void doScan(path)
            }}
          >
            <input
              aria-label="folder path"
              placeholder="/Volumes/SSD/2026-12-01 shoot"
              value={path}
              onChange={(e) => setPath(e.target.value)}
              disabled={busy}
              autoFocus={!canPick && !scan}
            />
            <button type="submit" disabled={busy || !path.trim()}>
              {phase === 'scanning' ? 'Reading…' : 'Scan'}
            </button>
            {canPick && (
              <button type="button" onClick={() => void choose()} disabled={busy}>
                Choose…
              </button>
            )}
          </form>
        )}
        {phase === 'path' && !canPick && !scan && (
          <p className="muted fi-hint">
            Paste the full path of the folder with your clips, then Scan.
          </p>
        )}

        {error && <p className="bad fi-error">{error}</p>}

        {scan && (phase === 'review' || phase === 'starting') && (
          <>
            <div className="fi-summary">
              <strong>{scanSummary(scan)}</strong>
              <span className="muted"> · in recording order</span>
              {orderFromFileDates(scan) && (
                <span className="muted" title="these files carry no recording time; their file date was used">
                  {' '}
                  (some by file date)
                </span>
              )}
            </div>
            {scan.count > 0 ? (
              <ol className="fi-list">
                {scan.files.map((f, i) => (
                  <li key={f.path}>
                    <span className="fi-i">{i + 1}</span>
                    <span className="fi-name" title={f.path}>
                      {f.name}
                    </span>
                    <span className="fi-when" title={f.recorded_at_source === 'tag' ? 'recorded' : 'file date'}>
                      {recordedAt(f.recorded_at)}
                      {f.recorded_at_source === 'mtime' && '*'}
                    </span>
                    <span className="fi-dur">{formatDuration(f.duration)}</span>
                    <span className="fi-res">
                      {f.width}×{f.height}
                    </span>
                    <span className="fi-size">{formatBytes(f.size)}</span>
                  </li>
                ))}
              </ol>
            ) : (
              <p className="muted">No video files in this folder.</p>
            )}
            {scan.skipped.length > 0 && (
              <details className="fi-skipped">
                <summary>
                  {scan.skipped.length} file{scan.skipped.length === 1 ? '' : 's'} left out
                </summary>
                <ul>
                  {scan.skipped.map((s) => (
                    <li key={s.path}>
                      <strong>{s.name}</strong>: {s.reason}
                    </li>
                  ))}
                </ul>
              </details>
            )}
            <div className="fi-options">
              <label>
                Name{' '}
                <input value={name} onChange={(e) => setName(e.target.value)} disabled={busy} />
              </label>
              <label>
                Spoken language{' '}
                <select value={language} onChange={(e) => onLanguage(e.target.value)} disabled={busy}>
                  <option value="auto">detect per clip</option>
                  <option value="tr">Turkish</option>
                  <option value="en">English</option>
                </select>
              </label>
              <label
                className="check inline"
                title="Claude corrects misheard words; what it is unsure of is left for you to check"
              >
                <input
                  type="checkbox"
                  checked={proofread}
                  onChange={(e) => setProofread(e.target.checked)}
                  disabled={busy}
                />
                Proofread the transcript
              </label>
              <label className="check inline">
                <input
                  type="checkbox"
                  checked={autoclean}
                  onChange={(e) => setAutoclean(e.target.checked)}
                  disabled={busy}
                />
                Clean up retakes and fillers when done
              </label>
              <label>
                Subtitles{' '}
                <select
                  value={shownSubtitleChoice(subtitleChoice, language)}
                  onChange={(e) => {
                    const choice = e.target.value as SubtitleChoice
                    setSubtitleChoice(choice)
                    rememberSubtitleChoice(choice)
                  }}
                  disabled={busy}
                >
                  {language === 'auto' && <option value="spoken">spoken language only</option>}
                  <option value="tr">Turkish</option>
                  <option value="tr+en">Turkish + English</option>
                  <option value="en">English</option>
                  <option value="none">none</option>
                </select>
              </label>
            </div>
          </>
        )}

        <div className="fi-actions">
          <button onClick={onClose} disabled={phase === 'starting'}>
            Cancel
          </button>
          <button
            className="fi-start"
            onClick={() => void start()}
            disabled={phase !== 'review' || !scan || scan.count === 0}
          >
            {phase === 'starting' ? 'Starting…' : 'Start'}
          </button>
        </div>
      </div>
    </div>
  )
}
