import { describe, expect, it, vi } from 'vitest'
import type { Reel, ReelDetail } from '../api'
import { startReel, type ReelSource } from '../startReel'

function reel(id: string, clips = 0): Reel {
  return {
    id,
    name: id,
    clip_ids: Array.from({ length: clips }, (_, i) => `${id}-clip${i}`),
    default_cut_params: {} as Reel['default_cut_params'],
    disabled_junctions: [],
  }
}

/** A source with these reels (latest first); `broken` ones cannot be read. */
function source(reels: Reel[], broken: string[] = []): ReelSource & { made: number } {
  const s = {
    made: 0,
    getReel: vi.fn(async (id: string): Promise<ReelDetail> => {
      const r = reels.find((x) => x.id === id)
      if (!r || broken.includes(id)) throw new Error('get reel failed: 404')
      return { reel: r, clips: [] }
    }),
    listReels: vi.fn(async () => reels),
    createReel: vi.fn(async (): Promise<ReelDetail> => {
      s.made += 1
      return { reel: reel('new'), clips: [] }
    }),
  }
  return s
}

describe('the reel the app starts with', () => {
  it('is the one this browser had open, without looking at the others', async () => {
    const s = source([reel('latest', 3), reel('mine', 1)])
    expect((await startReel('mine', s)).reel.id).toBe('mine')
    expect(s.listReels).not.toHaveBeenCalled()
    expect(s.made).toBe(0)
  })

  it('is the latest reel with videos when this browser has none stored', async () => {
    const s = source([reel('empty-latest'), reel('work', 20), reel('older', 2)])
    expect((await startReel(null, s)).reel.id).toBe('work')
    expect(s.made).toBe(0)
  })

  it('is the latest reel with videos when the stored one is gone', async () => {
    const s = source([reel('work', 20), reel('older', 2)])
    expect((await startReel('deleted', s)).reel.id).toBe('work')
    expect(s.made).toBe(0)
  })

  it('is an existing empty reel rather than one more empty reel', async () => {
    const s = source([reel('empty-latest'), reel('empty-older')])
    expect((await startReel(null, s)).reel.id).toBe('empty-latest')
    expect(s.made).toBe(0)
  })

  it('skips a reel that cannot be read', async () => {
    const s = source([reel('broken', 5), reel('fine', 1)], ['broken'])
    expect((await startReel(null, s)).reel.id).toBe('fine')
  })

  it('is a new reel only when there is none', async () => {
    const s = source([])
    expect((await startReel(null, s)).reel.id).toBe('new')
    expect(s.made).toBe(1)
  })

  it('is a new reel when the list cannot be had', async () => {
    const s = source([])
    s.listReels = vi.fn(async () => {
      throw new Error('list reels failed: 500')
    })
    expect((await startReel('gone', s)).reel.id).toBe('new')
    expect(s.made).toBe(1)
  })
})
