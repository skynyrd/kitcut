import { describe, expect, it, vi } from 'vitest'
import type { CutParams, CutRegion, CutsPayload, ReelDetail } from '../api'
import {
  readSettings,
  resetStep,
  runSettingsCalls,
  sameParams,
  settingsAfter,
  settingsCalls,
  settingsStep,
  type CutsApi,
  type SettingsState,
} from '../cutSettings'
import { EditHistory } from '../editHistory'

const P = (pad_ms: number, extra: Partial<CutParams> = {}): CutParams => ({
  mode: 'adaptive',
  vad_threshold: 0.5,
  speech_min_silence_ms: 300,
  pad_ms,
  broll_min_ms: 2000,
  broll_keep_ms: 1000,
  keep_nonspeech: false,
  cut_dead_air: true,
  trim_edges: true,
  lead_in_ms: 300,
  lead_out_ms: 400,
  ...extra,
})

const cut = (id: string, start: number, end: number): CutRegion => ({
  id,
  start,
  end,
  source: 'auto',
  kind: 'speech',
})

/** An in-memory server: a reel default, each clip's settings and cut list. */
function fakeServer(clips: Record<string, { params: CutParams; cuts?: CutRegion[] }>, def: CutParams) {
  const state = {
    def,
    clips: new Map(
      Object.entries(clips).map(([id, c]) => [id, { params: c.params, cuts: c.cuts ?? [] }]),
    ),
  }
  const calls: string[] = []
  const detail = (): ReelDetail =>
    ({
      reel: { id: 'r', name: 'r', clip_ids: [...state.clips.keys()], default_cut_params: state.def, disabled_junctions: [] },
      clips: [...state.clips.keys()].map((id) => ({ id })),
    }) as unknown as ReelDetail
  const payload = (id: string): CutsPayload =>
    ({ cut_params: state.clips.get(id)!.params, cuts: state.clips.get(id)!.cuts }) as unknown as CutsPayload
  const api: CutsApi = {
    getReel: async () => detail(),
    getCuts: async (id) => payload(id),
    updateReelCutParams: async (_r, params, apply) => {
      calls.push(`reel ${apply} pad=${params.pad_ms}`)
      state.def = params
      if (apply === 'all') for (const c of state.clips.values()) c.params = params
      return detail()
    },
    updateCutParams: async (id, params) => {
      calls.push(`clip ${id} pad=${params.pad_ms}`)
      state.clips.get(id)!.params = params
      return payload(id)
    },
    replaceCuts: async (id, cuts) => {
      calls.push(`replace ${id} n=${cuts.length}`)
      state.clips.get(id)!.cuts = cuts
      return payload(id)
    },
  }
  const pads = () => ({
    def: state.def.pad_ms,
    ...Object.fromEntries([...state.clips].map(([id, c]) => [id, c.params.pad_ms])),
  })
  return { state, api, calls, pads }
}

describe('sameParams / settingsAfter', () => {
  it('compares every field', () => {
    expect(sameParams(P(100), P(100))).toBe(true)
    expect(sameParams(P(100), P(110))).toBe(false)
    expect(sameParams(P(100), P(100, { mode: 'uniform' }))).toBe(false)
  })

  it("'all' sets the default and the clips, 'clip' leaves the default", () => {
    const before: SettingsState = {
      reelDefault: P(100),
      clips: [
        { clipId: 'a', params: P(200) },
        { clipId: 'b', params: P(100) },
      ],
    }
    const all = settingsAfter(before, P(50), 'all')
    expect(all.reelDefault.pad_ms).toBe(50)
    expect(all.clips.map((c) => c.params.pad_ms)).toEqual([50, 50])
    const one = settingsAfter({ ...before, clips: [before.clips[0]] }, P(50), 'clip')
    expect(one.reelDefault.pad_ms).toBe(100)
    expect(one.clips).toEqual([{ clipId: 'a', params: P(50) }])
  })
})

describe('settingsCalls', () => {
  const uniform = (pad: number, ids: string[]): SettingsState => ({
    reelDefault: P(pad),
    clips: ids.map((clipId) => ({ clipId, params: P(pad) })),
  })

  it('one reel-wide call when every clip of the reel ends on the default', () => {
    expect(settingsCalls(uniform(100, ['a', 'b']), uniform(50, ['a', 'b']), ['a', 'b'])).toEqual([
      { kind: 'reel', params: P(50) },
    ])
  })

  it('per clip when the clips had their own settings (undo of a reel-wide apply)', () => {
    const before: SettingsState = {
      reelDefault: P(100),
      clips: [
        { clipId: 'a', params: P(200) },
        { clipId: 'b', params: P(100) },
      ],
    }
    expect(settingsCalls(uniform(50, ['a', 'b']), before, ['a', 'b'])).toEqual([
      { kind: 'default', params: P(100) },
      { kind: 'clip', clipId: 'a', params: P(200) },
      { kind: 'clip', clipId: 'b', params: P(100) },
    ])
  })

  it("a 'clip' step only touches its clip", () => {
    const from: SettingsState = { reelDefault: P(100), clips: [{ clipId: 'a', params: P(100) }] }
    const to: SettingsState = { reelDefault: P(100), clips: [{ clipId: 'a', params: P(300) }] }
    expect(settingsCalls(from, to, ['a', 'b'])).toEqual([{ kind: 'clip', clipId: 'a', params: P(300) }])
    expect(settingsCalls(to, from, ['a', 'b'])).toEqual([{ kind: 'clip', clipId: 'a', params: P(100) }])
  })

  it('a clip added since is left alone, a clip removed since is skipped', () => {
    // 'c' joined the reel after the step: a reel-wide call would overwrite it
    expect(settingsCalls(uniform(50, ['a', 'b']), uniform(100, ['a', 'b']), ['a', 'b', 'c'])).toEqual([
      { kind: 'default', params: P(100) },
      { kind: 'clip', clipId: 'a', params: P(100) },
      { kind: 'clip', clipId: 'b', params: P(100) },
    ])
    // 'b' left the reel: what is left is still all of it
    expect(settingsCalls(uniform(50, ['a', 'b']), uniform(100, ['a', 'b']), ['a'])).toEqual([
      { kind: 'reel', params: P(100) },
    ])
  })

  it('nothing to send when nothing changes', () => {
    const s: SettingsState = { reelDefault: P(100), clips: [{ clipId: 'a', params: P(200) }] }
    expect(settingsCalls(s, s, ['a', 'b'])).toEqual([])
  })
})

describe('readSettings / runSettingsCalls', () => {
  it('reads the default and the clip settings', async () => {
    const { api } = fakeServer({ a: { params: P(200) }, b: { params: P(100) } }, P(100))
    expect(await readSettings(api, 'r')).toEqual({
      reelDefault: P(100),
      clips: [
        { clipId: 'a', params: P(200) },
        { clipId: 'b', params: P(100) },
      ],
    })
    expect((await readSettings(api, 'r', ['b'])).clips).toEqual([{ clipId: 'b', params: P(100) }])
  })

  it('sends the default before the clips and returns the reel detail', async () => {
    const { api, calls } = fakeServer({ a: { params: P(200) } }, P(100))
    const detail = await runSettingsCalls(api, 'r', [
      { kind: 'clip', clipId: 'a', params: P(300) },
      { kind: 'default', params: P(50) },
    ])
    expect(calls).toEqual(['reel reel pad=50', 'clip a pad=300'])
    expect(detail?.reel.default_cut_params.pad_ms).toBe(50)
    expect(await runSettingsCalls(api, 'r', [{ kind: 'clip', clipId: 'a', params: P(1) }])).toBeNull()
  })
})

describe('settingsStep', () => {
  function setup(scope: 'all' | 'clip', next: CutParams) {
    const srv = fakeServer({ a: { params: P(200) }, b: { params: P(100) } }, P(100))
    const refresh = vi.fn(async () => {})
    const step = settingsStep({
      api: srv.api,
      reelId: 'r',
      scope,
      clipId: 'a',
      next,
      reelClipIds: () => [...srv.state.clips.keys()],
      write: async (p) => {
        if (scope === 'all') await srv.api.updateReelCutParams('r', p, 'all')
        else await srv.api.updateCutParams('a', p)
      },
      refresh,
    })
    return { ...srv, step, refresh }
  }

  it("a reel-wide apply undoes back to each clip's own settings", async () => {
    const { step, pads, calls, refresh } = setup('all', P(50))
    await step.perform()
    expect(pads()).toEqual({ def: 50, a: 50, b: 50 })
    await step.entry.undo()
    expect(pads()).toEqual({ def: 100, a: 200, b: 100 })
    expect(refresh).toHaveBeenCalledTimes(1)
    calls.length = 0
    await step.entry.redo()
    expect(pads()).toEqual({ def: 50, a: 50, b: 50 })
    expect(calls).toEqual(['reel all pad=50']) // one call restores it exactly
  })

  it("a one-clip change leaves the default and the other clips", async () => {
    const { step, pads, calls } = setup('clip', P(300))
    await step.perform()
    expect(pads()).toEqual({ def: 100, a: 300, b: 100 })
    calls.length = 0
    await step.entry.undo()
    expect(pads()).toEqual({ def: 100, a: 200, b: 100 })
    expect(calls).toEqual(['clip a pad=200'])
    await step.entry.redo()
    expect(pads()).toEqual({ def: 100, a: 300, b: 100 })
  })

  it('a gesture that settles more than once stays one step, ending on the last value', async () => {
    const { step, pads } = setup('all', P(50))
    await step.perform()
    await step.extend(P(20))()
    expect(pads()).toEqual({ def: 20, a: 20, b: 20 })
    await step.entry.undo()
    expect(pads()).toEqual({ def: 100, a: 200, b: 100 })
    await step.entry.redo()
    expect(pads()).toEqual({ def: 20, a: 20, b: 20 })
  })

  it('queued behind earlier writes, it reads the state they leave', async () => {
    const { step, pads, api } = setup('clip', P(300))
    const h = new EditHistory()
    let release!: () => void
    const gate = new Promise<void>((r) => (release = r))
    // an earlier edit whose write is still in flight
    h.record({ label: 'earlier', undo: () => {}, redo: () => {} }, gate.then(() => api.updateCutParams('a', P(250))))
    void h.recordQueued(step.entry, step.perform)
    void h.undo()
    release()
    await h.idle()
    expect(pads().a).toBe(250) // back to what the earlier write left, not to 200
  })

  it('when the read fails the change is still written; undo then does nothing', async () => {
    const { step, pads, api } = setup('clip', P(300))
    api.getReel = async () => {
      throw new Error('offline')
    }
    await step.perform()
    expect(pads().a).toBe(300)
    await step.entry.undo()
    expect(pads().a).toBe(300)
  })
})

describe('resetStep', () => {
  it('undo re-sends the lists the reset threw away; redo resets again', async () => {
    const srv = fakeServer(
      {
        a: { params: P(100), cuts: [cut('1', 1, 2), cut('2', 5, 6)] },
        b: { params: P(100), cuts: [cut('3', 1, 3)] },
      },
      P(100),
    )
    const auto = { a: [cut('1', 1, 2), cut('2', 5, 6), cut('9', 8, 9)], b: [cut('3', 1, 2)] }
    const reset = vi.fn(async () => {
      for (const [id, cuts] of Object.entries(auto)) srv.state.clips.get(id)!.cuts = cuts
    })
    const refresh = vi.fn(async () => {})
    const step = resetStep({ api: srv.api, reelId: 'r', clipId: null, reset, refresh })
    await step.perform()
    expect(srv.state.clips.get('a')!.cuts).toHaveLength(3)
    await step.entry.undo()
    expect(srv.state.clips.get('a')!.cuts.map((c) => c.id)).toEqual(['1', '2'])
    expect(srv.state.clips.get('b')!.cuts).toEqual([cut('3', 1, 3)])
    expect(refresh).toHaveBeenCalledTimes(1)
    await step.entry.redo()
    expect(reset).toHaveBeenCalledTimes(2)
    expect(srv.state.clips.get('a')!.cuts).toHaveLength(3)
  })

  it('a one-clip reset saves only that clip', async () => {
    const srv = fakeServer(
      { a: { params: P(100), cuts: [cut('1', 1, 2)] }, b: { params: P(100), cuts: [cut('3', 1, 3)] } },
      P(100),
    )
    const step = resetStep({
      api: srv.api,
      reelId: 'r',
      clipId: 'a',
      reset: async () => {
        srv.state.clips.get('a')!.cuts = []
      },
      refresh: async () => {},
    })
    await step.perform()
    srv.calls.length = 0
    await step.entry.undo()
    expect(srv.calls).toEqual(['replace a n=1'])
  })
})
