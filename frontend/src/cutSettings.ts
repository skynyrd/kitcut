/** Undo/redo steps for the cut settings (sliders) and the cut resets.
 *
 *  A reel-wide settings apply overwrites every clip's own settings, so a step
 *  remembers the reel default AND each touched clip's settings from before. It
 *  reads them from the server right before the change is written. Undo/redo then
 *  put the server back through the same endpoints: one reel-wide call when that
 *  gives exactly the wanted state, otherwise the default and each clip on its own.
 *  The server's reconcile keeps hand edits across these recomputes.
 *
 *  A reset throws hand edits away. Its undo re-sends each clip's previous cut
 *  list; the server works out again what the user had un-cut on the next
 *  recompute.
 *
 *  No React here: the server calls and the UI refresh are passed in. */

import {
  getCuts,
  getReel,
  replaceCuts,
  updateCutParams,
  updateReelCutParams,
  type CutParams,
  type CutRegion,
  type CutsPayload,
  type ReelDetail,
} from './api'
import type { EditEntry } from './editHistory'

export type SettingsScope = 'all' | 'clip'

export interface ClipParams {
  clipId: string
  params: CutParams
}

/** A reel's cut settings at one moment: its default and some clips' own settings. */
export interface SettingsState {
  reelDefault: CutParams
  clips: ClipParams[]
}

export type SettingsCall =
  | { kind: 'reel'; params: CutParams } // reel-wide: the default and every clip
  | { kind: 'default'; params: CutParams } // the reel default only
  | { kind: 'clip'; clipId: string; params: CutParams } // one clip

export function sameParams(a: CutParams, b: CutParams): boolean {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]) as Set<keyof CutParams>
  for (const k of keys) if (a[k] !== b[k]) return false
  return true
}

/** The state a settings change leads to: 'all' sets the default and every clip
 *  in `before`; 'clip' sets the clip(s) in `before` and leaves the default. */
export function settingsAfter(
  before: SettingsState,
  next: CutParams,
  scope: SettingsScope,
): SettingsState {
  return {
    reelDefault: scope === 'all' ? { ...next } : { ...before.reelDefault },
    clips: before.clips.map((c) => ({ clipId: c.clipId, params: { ...next } })),
  }
}

/** Server calls that move a reel from `from` to `to` (two states of the same
 *  clips). Clips no longer in the reel are left out. One reel-wide call when that
 *  gives exactly `to`: `to` names every clip the reel has now, all on its default.
 *  Otherwise the default (when it changes) and every clip whose settings change,
 *  each on its own. */
export function settingsCalls(
  from: SettingsState,
  to: SettingsState,
  reelClipIds: string[],
): SettingsCall[] {
  const inReel = new Set(reelClipIds)
  const clips = to.clips.filter((c) => inReel.has(c.clipId))
  const named = new Set(clips.map((c) => c.clipId))
  if (named.size === inReel.size && clips.every((c) => sameParams(c.params, to.reelDefault)))
    return [{ kind: 'reel', params: to.reelDefault }]
  const calls: SettingsCall[] = []
  if (!sameParams(from.reelDefault, to.reelDefault))
    calls.push({ kind: 'default', params: to.reelDefault })
  for (const c of clips) {
    const was = from.clips.find((x) => x.clipId === c.clipId)
    if (!was || !sameParams(was.params, c.params))
      calls.push({ kind: 'clip', clipId: c.clipId, params: c.params })
  }
  return calls
}

export interface CutsApi {
  getReel: (id: string) => Promise<ReelDetail>
  getCuts: (id: string) => Promise<CutsPayload>
  updateReelCutParams: (id: string, params: CutParams, apply: 'all' | 'reel') => Promise<ReelDetail>
  updateCutParams: (id: string, params: CutParams) => Promise<CutsPayload>
  replaceCuts: (id: string, cuts: CutRegion[]) => Promise<CutsPayload>
}

export const serverApi: CutsApi = {
  getReel,
  getCuts,
  updateReelCutParams,
  updateCutParams,
  replaceCuts,
}

/** Read the reel default and the settings of `clipIds` (every clip of the reel
 *  when omitted) from the server. */
export async function readSettings(
  api: CutsApi,
  reelId: string,
  clipIds?: string[],
): Promise<SettingsState> {
  const detail = await api.getReel(reelId)
  const ids = clipIds ?? detail.clips.map((c) => c.id)
  const payloads = await Promise.all(ids.map((id) => api.getCuts(id)))
  return {
    reelDefault: detail.reel.default_cut_params,
    clips: ids.map((clipId, i) => ({ clipId, params: payloads[i].cut_params })),
  }
}

/** Run the calls: the reel-wide / default call first, then the clips together.
 *  Returns the reel detail when a reel call was made. */
export async function runSettingsCalls(
  api: CutsApi,
  reelId: string,
  calls: SettingsCall[],
): Promise<ReelDetail | null> {
  let detail: ReelDetail | null = null
  for (const c of calls) {
    if (c.kind === 'reel') detail = await api.updateReelCutParams(reelId, c.params, 'all')
    else if (c.kind === 'default') detail = await api.updateReelCutParams(reelId, c.params, 'reel')
  }
  await Promise.all(
    calls.flatMap((c) => (c.kind === 'clip' ? [api.updateCutParams(c.clipId, c.params)] : [])),
  )
  return detail
}

export interface SettingsStep {
  entry: EditEntry
  /** Run in the history queue: read the settings about to be overwritten, then
   *  write the change. If the read fails the change is still written, and this
   *  step's undo/redo then do nothing. */
  perform: () => Promise<void>
  /** The same gesture settled on another value: the step now ends there. Returns
   *  the write for that value, to be queued after `perform`. */
  extend: (next: CutParams) => () => Promise<void>
}

/** One settled settings change as a history step. `write` sends a value the
 *  usual way (and refreshes the UI); undo/redo restore the stored states through
 *  `settingsCalls` and then call `refresh` with the reel detail, if one came
 *  back. */
export function settingsStep(opts: {
  api: CutsApi
  reelId: string
  scope: SettingsScope
  clipId: string | null // the active clip ('clip' scope)
  next: CutParams
  reelClipIds: () => string[] // the reel's clips when the step is undone/redone
  write: (next: CutParams) => Promise<void>
  refresh: (detail: ReelDetail | null) => Promise<void>
}): SettingsStep {
  const { api, reelId, scope, clipId } = opts
  let target = opts.next
  let before: SettingsState | null = null
  let after: SettingsState | null = null
  const move = async (from: SettingsState | null, to: SettingsState | null) => {
    if (!from || !to) return
    const detail = await runSettingsCalls(api, reelId, settingsCalls(from, to, opts.reelClipIds()))
    await opts.refresh(detail)
  }
  return {
    entry: {
      label: `cut settings (${scope})`,
      undo: () => move(after, before),
      redo: () => move(before, after),
    },
    perform: async () => {
      try {
        if (scope === 'all') before = await readSettings(api, reelId)
        else if (clipId) before = await readSettings(api, reelId, [clipId])
        if (before) after = settingsAfter(before, target, scope)
      } catch {
        before = after = null
      }
      await opts.write(target)
    },
    extend: (next) => {
      target = next
      if (before) after = settingsAfter(before, next, scope)
      return () => opts.write(next)
    },
  }
}

/** A cut reset (one clip, or every clip of the reel) as a history step.
 *  `perform` saves the cut lists it is about to throw away, then runs `reset`.
 *  Undo re-sends those lists and calls `refresh`; redo resets again. */
export function resetStep(opts: {
  api: CutsApi
  reelId: string
  clipId: string | null // null = every clip of the reel
  reset: () => Promise<void>
  refresh: () => Promise<void>
}): { entry: EditEntry; perform: () => Promise<void> } {
  const { api, reelId, clipId } = opts
  let saved: { clipId: string; cuts: CutRegion[] }[] = []
  return {
    entry: {
      label: clipId ? `reset cuts ${clipId}` : 'reset all cuts',
      undo: async () => {
        if (!saved.length) return
        await Promise.all(saved.map((s) => api.replaceCuts(s.clipId, s.cuts)))
        await opts.refresh()
      },
      redo: () => opts.reset(),
    },
    perform: async () => {
      try {
        const ids = clipId ? [clipId] : (await api.getReel(reelId)).clips.map((c) => c.id)
        const payloads = await Promise.all(ids.map((id) => api.getCuts(id)))
        saved = ids.map((id, i) => ({ clipId: id, cuts: payloads[i].cuts }))
      } catch {
        saved = []
      }
      await opts.reset()
    },
  }
}
