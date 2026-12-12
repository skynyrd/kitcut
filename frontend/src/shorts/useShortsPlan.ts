/** The edit plan the Shorts screen plays (the finished video, as the Review
 *  screen plays it). It is read when the screen opens and again only when
 *  the shorts list says the edit has changed (its `tag`), or when a picture
 *  could not be loaded (a preview copy may have a new address): the shorts
 *  list is the one thing kept fresh, so nothing is polled twice. */
import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, getPlan, type Plan } from '../review/planApi'
import type { DataStatus } from './useShortsData'

export interface PlanArrival {
  plan: Plan
  seq: number
}

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

export function useShortsPlan(reelId: string, tag: string | null) {
  const [arrival, setArrival] = useState<PlanArrival | null>(null)
  const [status, setStatus] = useState<DataStatus>('loading')
  const [problem, setProblem] = useState<string | null>(null)
  const seq = useRef(0)
  const loading = useRef<Promise<Plan | null> | null>(null)
  const planRef = useRef<Plan | null>(null)
  const reelRef = useRef(reelId)
  reelRef.current = reelId

  const load = useCallback((): Promise<Plan | null> => {
    if (loading.current) return loading.current
    const reel = reelId
    const p = (async () => {
      try {
        const plan = await getPlan(reel)
        if (reel !== reelRef.current) return null
        const cur = planRef.current
        // the same edit with the same pictures: nothing to redo
        if (cur && cur.tag === plan.tag && JSON.stringify(cur.clips) === JSON.stringify(plan.clips) &&
            JSON.stringify(cur.overlays) === JSON.stringify(plan.overlays) && cur.sound.url === plan.sound.url) {
          return cur
        }
        planRef.current = plan
        seq.current += 1
        setArrival({ plan, seq: seq.current })
        setStatus('ready')
        setProblem(null)
        return plan
      } catch (e) {
        if (reel !== reelRef.current) return null
        if (e instanceof ApiError && e.status === 409) {
          planRef.current = null
          setArrival(null)
          setStatus('unavailable')
        } else if (!planRef.current) {
          setStatus('failed')
        }
        setProblem(message(e))
        return null
      } finally {
        loading.current = null
      }
    })()
    loading.current = p
    return p
  }, [reelId])

  useEffect(() => {
    planRef.current = null
    setArrival(null)
    setStatus('loading')
    setProblem(null)
    void load()
  }, [load])

  // the edit changed elsewhere (the shorts list tells): read it again
  useEffect(() => {
    const cur = planRef.current
    if (tag && cur && cur.tag !== tag) void load()
    if (tag && !cur && status === 'unavailable') void load() // clips were processed meanwhile
  }, [tag, load, status])

  return { arrival, plan: arrival?.plan ?? null, status, problem, reload: load }
}
