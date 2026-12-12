import { useEffect, useId, useRef, useState, type FormEvent } from 'react'
import { cancelJob, getJob, importLink, watchJob, type LibraryAsset } from '../api'
import { parseClock, splitTags } from './libraryFormat'

interface Props {
  /** `existing`: the same file was in the library already; nothing was added */
  onDone: (asset: LibraryAsset, existing: boolean) => void
  onClose: () => void
}

type Detail = { asset?: LibraryAsset; existing?: boolean }

/** "Add from link…": a link (a media file, or a page on a video site), an
 *  optional name, tags and part; the download runs on the server with
 *  progress and a Cancel button. */
export function LinkImport({ onDone, onClose }: Props) {
  const [url, setUrl] = useState('')
  const [name, setName] = useState('')
  const [tags, setTags] = useState('')
  const [start, setStart] = useState('')
  const [end, setEnd] = useState('')
  const [jobId, setJobId] = useState<string | null>(null)
  const [progress, setProgress] = useState(0)
  const [message, setMessage] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [cancelling, setCancelling] = useState(false)
  const stopWatching = useRef<(() => void) | null>(null)
  const onDoneRef = useRef(onDone)
  onDoneRef.current = onDone
  const id = useId()

  useEffect(() => () => stopWatching.current?.(), [])

  function finish(ev: { state: string; error: string | null; detail?: Detail }) {
    stopWatching.current?.()
    stopWatching.current = null
    setJobId(null)
    setCancelling(false)
    if (ev.state === 'done' && ev.detail?.asset) {
      setUrl('')
      setName('')
      setTags('')
      setStart('')
      setEnd('')
      setMessage('')
      onDoneRef.current(ev.detail.asset, !!ev.detail.existing)
    } else {
      setError(ev.error === 'import cancelled' ? 'Cancelled.' : ev.error || 'The import failed.')
    }
  }

  function watch(job: string) {
    let finished = false
    stopWatching.current = watchJob<Detail>(
      job,
      (ev) => {
        setProgress(ev.progress)
        if (ev.message) setMessage(ev.message)
        if (ev.state === 'done' || ev.state === 'error') {
          finished = true
          finish(ev)
        }
      },
      () => {
        // the socket went away before the end: ask once how it went
        if (finished) return
        getJob<Detail>(job)
          .then((snap) => {
            if (snap.state === 'done' || snap.state === 'error') finish(snap)
            else window.setTimeout(() => watch(job), 1000)
          })
          .catch(() => window.setTimeout(() => watch(job), 1000))
      },
    )
  }

  async function submit(e: FormEvent) {
    e.preventDefault()
    setError(null)
    const link = url.trim()
    if (!/^https?:\/\/\S+$/i.test(link)) {
      setError('Give a link that starts with http:// or https://')
      return
    }
    const s = parseClock(start)
    const t = parseClock(end)
    if (Number.isNaN(s) || Number.isNaN(t)) {
      setError('Write start and end as seconds (75) or minutes:seconds (1:15).')
      return
    }
    if (s != null && t != null && t <= s) {
      setError('The end must come after the start.')
      return
    }
    setProgress(0)
    setMessage('starting…')
    try {
      const { job_id } = await importLink({
        url: link,
        name: name.trim() || undefined,
        tags: splitTags(tags),
        start: s,
        end: t,
      })
      setJobId(job_id)
      watch(job_id)
    } catch (err) {
      setMessage('')
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  async function cancel() {
    if (!jobId) return
    setCancelling(true)
    try {
      await cancelJob(jobId)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  const running = jobId != null
  return (
    <form className="lib-link" onSubmit={submit} aria-label="Add from link">
      <label className="lib-field">
        <span>Link</span>
        <input
          type="url"
          inputMode="url"
          placeholder="https://…"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          disabled={running}
          aria-describedby={`${id}-rights`}
          autoFocus
          required
        />
      </label>
      <p id={`${id}-rights`} className="lib-rights">
        You are responsible for having the right to use what you download.
      </p>
      <label className="lib-field">
        <span>Name</span>
        <input value={name} onChange={(e) => setName(e.target.value)} placeholder="from the page" disabled={running} />
      </label>
      <label className="lib-field">
        <span>Tags</span>
        <input value={tags} onChange={(e) => setTags(e.target.value)} placeholder="reaction, tr" disabled={running} />
      </label>
      <div className="lib-field-row">
        <label className="lib-field">
          <span>From</span>
          <input value={start} onChange={(e) => setStart(e.target.value)} placeholder="0:00" disabled={running} />
        </label>
        <label className="lib-field">
          <span>To</span>
          <input value={end} onChange={(e) => setEnd(e.target.value)} placeholder="end" disabled={running} />
        </label>
      </div>
      {running && (
        <div className="lib-job">
          <div
            className="lib-progress"
            role="progressbar"
            aria-label="Download progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(progress * 100)}
          >
            <span style={{ width: `${Math.round(progress * 100)}%` }} />
          </div>
          <p className="lib-job-text" aria-live="polite">
            {cancelling ? 'cancelling…' : message}
          </p>
        </div>
      )}
      {error && (
        <p className="lib-error" role="alert">
          {error}
        </p>
      )}
      <div className="lib-form-buttons">
        {running ? (
          <button type="button" onClick={() => void cancel()} disabled={cancelling}>
            Cancel
          </button>
        ) : (
          <>
            <button type="submit" className="lib-primary">
              Import
            </button>
            <button type="button" onClick={onClose}>
              Close
            </button>
          </>
        )}
      </div>
    </form>
  )
}
