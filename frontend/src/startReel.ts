/** Which reel the app opens when it starts. */
import type { Reel, ReelDetail } from './api'

export interface ReelSource {
  getReel: (id: string) => Promise<ReelDetail>
  /** every reel, the one changed last first */
  listReels: () => Promise<Reel[]>
  createReel: () => Promise<ReelDetail>
}

/** The reel this browser had open last; when it has none (a new browser,
 *  cleared site data) or that reel is gone, the reel changed last that has
 *  videos, else the one changed last; a new empty reel only when there is none
 *  at all, so that work already done is never hidden behind an empty project. */
export async function startReel(stored: string | null, source: ReelSource): Promise<ReelDetail> {
  if (stored) {
    try {
      return await source.getReel(stored)
    } catch {
      /* gone: fall through to the others */
    }
  }
  let reels: Reel[] = []
  try {
    reels = await source.listReels()
  } catch {
    /* none to be had: a new one */
  }
  const order = [...reels.filter((r) => r.clip_ids.length > 0), ...reels.filter((r) => r.clip_ids.length === 0)]
  for (const reel of order) {
    try {
      return await source.getReel(reel.id)
    } catch {
      /* unreadable: the next one */
    }
  }
  return source.createReel()
}
