import { useEffect, useRef, useState } from 'react'
import {
  deleteLibraryAsset,
  libraryMediaUrl,
  libraryThumbUrl,
  listLibrary,
  renameLibraryAsset,
  uploadLibraryAssets,
  type LibraryAsset,
} from '../api'

const OPEN_KEY = 'kitcut.libraryOpen'

/** MIME type set on drag so the timeline can tell a library card from random
 *  browser drags. The payload is the asset id. */
export const ASSET_DRAG_TYPE = 'application/x-kitcut-asset'

interface Props {
  /** Insert the asset into the open reel (App decides where: after the active
   *  clip, or at the playhead once phase 21 lands). */
  onInsert: (asset: LibraryAsset) => void
}

function fmtDur(d: number | null): string {
  if (d == null) return '—'
  return d < 10 ? `${d.toFixed(1)}s` : `${Math.round(d)}s`
}

/** Global asset library: named reusable snippets ("1 minute later", stingers,
 *  SFX) that live outside any reel. Upload once; insert into any reel with the
 *  ＋ button or by dragging a card onto the timeline. */
export function LibraryPanel({ onInsert }: Props) {
  const [assets, setAssets] = useState<LibraryAsset[]>([])
  const [open, setOpen] = useState(() => (localStorage.getItem(OPEN_KEY) ?? '1') === '1')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [renaming, setRenaming] = useState<string | null>(null)
  const [draft, setDraft] = useState('')
  const [previewId, setPreviewId] = useState<string | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const fileRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    listLibrary().then(setAssets).catch(() => {})
  }, [])

  function toggleOpen() {
    setOpen((o) => {
      localStorage.setItem(OPEN_KEY, o ? '0' : '1')
      return !o
    })
  }

  async function onUpload(files: File[]) {
    if (!files.length) return
    setBusy(true)
    setError(null)
    try {
      const added = await uploadLibraryAssets(files)
      setAssets((prev) => [...prev, ...added])
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy(false)
    }
  }

  function startRename(a: LibraryAsset) {
    setRenaming(a.id)
    setDraft(a.name)
  }

  async function commitRename() {
    const id = renaming
    setRenaming(null)
    if (!id) return
    const name = draft.trim()
    const current = assets.find((a) => a.id === id)
    if (!name || !current || name === current.name) return
    try {
      const updated = await renameLibraryAsset(id, name)
      setAssets((prev) => prev.map((a) => (a.id === id ? updated : a)))
    } catch (e) {
      setError(String(e))
    }
  }

  async function onDelete(a: LibraryAsset) {
    if (!confirm(`Delete "${a.name}" from the library?`)) return
    setError(null)
    try {
      await deleteLibraryAsset(a.id)
      setAssets((prev) => prev.filter((x) => x.id !== a.id))
      if (previewId === a.id) setPreviewId(null)
    } catch (e) {
      // most common refusal: still referenced — surface the "in use by …" list
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  return (
    <div className="library-panel">
      <button className="library-head" onClick={toggleOpen}>
        <span className={`library-chevron${open ? ' open' : ''}`}>▸</span>
        <h2>Library</h2>
        <span className="muted">{assets.length}</span>
      </button>

      {open && (
        <>
          {error && <p className="bad library-error">{error}</p>}
          <ul
            className={`library-list${dragOver ? ' drag-over' : ''}`}
            onDragOver={(e) => {
              // accept OS file drops (uploads); library-card drags pass through
              if (e.dataTransfer.types.includes('Files')) {
                e.preventDefault()
                setDragOver(true)
              }
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              setDragOver(false)
              if (!e.dataTransfer.files.length) return
              e.preventDefault()
              void onUpload(Array.from(e.dataTransfer.files))
            }}
          >
            {assets.map((a) => (
              <li
                key={a.id}
                className="library-item"
                draggable
                onDragStart={(e) => {
                  e.dataTransfer.setData(ASSET_DRAG_TYPE, a.id)
                  e.dataTransfer.setData('text/plain', a.id)
                  e.dataTransfer.effectAllowed = 'copy'
                }}
              >
                <button
                  className="library-thumb"
                  title="preview"
                  onClick={() => setPreviewId((p) => (p === a.id ? null : a.id))}
                >
                  {a.kind === 'video' ? (
                    <img src={libraryThumbUrl(a.id)} alt="" loading="lazy" />
                  ) : (
                    <span className="library-audio-icon">🔊</span>
                  )}
                </button>
                <span className="library-main">
                  {renaming === a.id ? (
                    <input
                      className="library-rename"
                      value={draft}
                      autoFocus
                      onChange={(e) => setDraft(e.target.value)}
                      onBlur={() => void commitRename()}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') void commitRename()
                        if (e.key === 'Escape') setRenaming(null)
                      }}
                    />
                  ) : (
                    <span
                      className="library-name"
                      title={`${a.name} (double-click to rename)`}
                      onDoubleClick={() => startRename(a)}
                    >
                      {a.name}
                    </span>
                  )}
                  <span className="library-sub">
                    {a.kind === 'video' ? '🎬' : '🎵'} {fmtDur(a.duration)}
                  </span>
                </span>
                {a.kind === 'video' && (
                  <button
                    className="library-insert"
                    title="insert into the reel after the current clip"
                    onClick={() => onInsert(a)}
                  >
                    ＋
                  </button>
                )}
                <button className="library-delete" title="delete from library" onClick={() => void onDelete(a)}>
                  ×
                </button>
                {previewId === a.id && (
                  <div className="library-preview">
                    {a.kind === 'video' ? (
                      <video src={libraryMediaUrl(a.id)} controls autoPlay loop muted />
                    ) : (
                      <audio src={libraryMediaUrl(a.id)} controls autoPlay />
                    )}
                  </div>
                )}
              </li>
            ))}
            {!assets.length && (
              <li className="muted library-empty">
                No assets yet — upload snippets you reuse across videos.
              </li>
            )}
          </ul>

          <input
            ref={fileRef}
            type="file"
            accept="video/*,audio/*"
            multiple
            style={{ display: 'none' }}
            onChange={(e) => {
              const files = e.target.files
              if (files?.length) void onUpload(Array.from(files))
              e.target.value = ''
            }}
          />
          <button
            className="library-upload"
            onClick={() => fileRef.current?.click()}
            disabled={busy}
          >
            {busy ? 'uploading…' : '+ Add to library'}
          </button>
        </>
      )}
    </div>
  )
}
