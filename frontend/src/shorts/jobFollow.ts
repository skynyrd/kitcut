/** Following a background job (a proposal, a render) without polling: its
 *  WebSocket sends every change. Only when the socket closes before the job
 *  has ended (the server restarted, the connection dropped) is the job read
 *  every POLL_MS until it ends. Framework-free. */
import { watchJob, type JobEvent } from '../api'
import { getJob } from './shortsApi'

export const POLL_MS = 1000

export interface FollowDeps {
  watch: typeof watchJob
  get: (jobId: string) => Promise<JobEvent>
}

const defaults: FollowDeps = { watch: watchJob, get: getJob }

function ended(e: JobEvent): boolean {
  return e.state === 'done' || e.state === 'error'
}

/** Calls `onEvent` with every state of the job and `onEnd` once when it has
 *  ended (null: the server does not know the job any more). Returns a
 *  function that stops following (the job itself goes on). */
export function followJob(
  jobId: string,
  onEvent: (e: JobEvent) => void,
  onEnd: (last: JobEvent | null) => void,
  deps: FollowDeps = defaults,
): () => void {
  let stopped = false
  let finished = false
  let timer = 0
  let close: () => void = () => {}

  const finish = (last: JobEvent | null) => {
    if (finished || stopped) return
    finished = true
    close()
    window.clearTimeout(timer)
    onEnd(last)
  }

  const poll = async () => {
    if (stopped || finished) return
    try {
      const e = await deps.get(jobId)
      if (stopped || finished) return
      onEvent(e)
      if (ended(e)) finish(e)
      else timer = window.setTimeout(() => void poll(), POLL_MS)
    } catch (err) {
      if (stopped || finished) return
      if ((err as { status?: number }).status === 404) finish(null)
      else timer = window.setTimeout(() => void poll(), POLL_MS * 3)
    }
  }

  close = deps.watch(
    jobId,
    (e) => {
      if (stopped || finished) return
      if (!('state' in e) || !e.state) {
        finish(null) // "job not found"
        return
      }
      onEvent(e)
      if (ended(e)) finish(e)
    },
    () => {
      if (!stopped && !finished) timer = window.setTimeout(() => void poll(), 200)
    },
  )

  return () => {
    stopped = true
    window.clearTimeout(timer)
    close()
  }
}
