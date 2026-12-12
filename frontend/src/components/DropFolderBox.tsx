import { useState } from 'react'
import { pickFolder, type DropFolder, type DropScan } from '../api'

interface Props {
  folder: DropFolder | null
  scanning: boolean
  /** what the last "Scan now" found (shown until the next one) */
  lastScan: DropScan | null
  onScan: () => void
  onChoose: (path: string | null) => Promise<void>
}

function plural(n: number, one: string, many: string): string {
  return `${n} ${n === 1 ? one : many}`
}

function summary(scan: DropScan): string {
  const parts = []
  if (scan.imported.length) parts.push(`${plural(scan.imported.length, 'file', 'files')} added`)
  if (scan.duplicates.length) parts.push(`${scan.duplicates.length} already in the library`)
  if (scan.failed.length) parts.push(`${scan.failed.length} could not be read`)
  return parts.join(' · ') || 'nothing new'
}

function clock(at: number): string {
  return new Date(at * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

/** The drop folder: where it is, "Scan now", choosing another one, and
 *  what the scans brought in or could not read. */
export function DropFolderBox({ folder, scanning, lastScan, onScan, onChoose }: Props) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState('')
  const [error, setError] = useState<string | null>(null)

  async function choose(path: string | null) {
    setError(null)
    try {
      await onChoose(path)
      setEditing(false)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  async function browse() {
    try {
      const got = await pickFolder()
      if (got === 'unsupported') {
        setError('No folder chooser on this system: type the path instead.')
      } else if (got.path) {
        await choose(got.path)
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const change = folder?.last_change
  const shown = lastScan ?? change
  return (
    <section className="lib-folder" aria-label="Drop folder">
      <div className="lib-folder-head">
        <span className="lib-folder-label">Drop folder</span>
        <button type="button" onClick={onScan} disabled={scanning || !folder}>
          {scanning ? 'Scanning…' : 'Scan now'}
        </button>
        <button
          type="button"
          aria-expanded={editing}
          onClick={() => {
            setDraft(folder?.path ?? '')
            setError(null)
            setEditing((v) => !v)
          }}
        >
          Change…
        </button>
      </div>
      <p className="lib-folder-path" title={folder?.path}>
        {folder ? folder.path : '…'}
      </p>
      <p className="lib-hint">Files you put in it join the library by themselves; sub-folder names become tags.</p>
      {editing && (
        <form
          className="lib-folder-edit"
          onSubmit={(e) => {
            e.preventDefault()
            void choose(draft)
          }}
        >
          <input
            aria-label="Drop folder path"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder="~/Movies/kitcut memes"
          />
          <div className="lib-form-buttons">
            <button type="submit" className="lib-primary">
              Use
            </button>
            <button type="button" onClick={() => void browse()}>
              Choose…
            </button>
            {!folder?.is_default && (
              <button type="button" onClick={() => void choose(null)}>
                Default
              </button>
            )}
          </div>
        </form>
      )}
      {folder && !folder.exists && (
        <p className="lib-error">This folder is not there (is its drive plugged in?).</p>
      )}
      {folder && folder.pending.length > 0 && (
        <p className="lib-hint">{plural(folder.pending.length, 'file is', 'files are')} still being copied in…</p>
      )}
      {shown && (
        <p className="lib-hint" aria-live="polite">
          {lastScan ? 'Scan' : 'Last import'} {clock(shown.at)}: {summary(shown)}
          {shown.more ? ' (more to come)' : ''}
          {shown.error ? ` — ${shown.error}` : ''}
        </p>
      )}
      {folder && folder.unreadable.length > 0 && (
        <details className="lib-unreadable">
          <summary>{plural(folder.unreadable.length, 'file', 'files')} could not be read</summary>
          <ul>
            {folder.unreadable.map((u) => (
              <li key={u.path}>
                <span className="lib-unreadable-path">{u.path}</span>: {u.reason}
              </li>
            ))}
          </ul>
        </details>
      )}
      {error && (
        <p className="lib-error" role="alert">
          {error}
        </p>
      )}
    </section>
  )
}
