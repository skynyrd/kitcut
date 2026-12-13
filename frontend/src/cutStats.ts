import type { CutStats, RemovedKind } from './api'

const REMOVED_LABELS: [RemovedKind, string][] = [
  ['speech', 'pauses'],
  ['dead_air', 'dead air'],
  ['head', 'starts'],
  ['tail', 'ends'],
  ['nonspeech', 'b-roll'],
  ['words', 'words'],
  ['manual', 'by hand'],
]

/** "pauses 12.4s · dead air 80.2s · …": what the removed time is made of, the
 *  kinds that removed nothing left out. Empty when there is no breakdown. */
export function removedSummary(stats: Pick<CutStats, 'removed_by_kind'> | null | undefined): string {
  const by = stats?.removed_by_kind
  if (!by) return ''
  return REMOVED_LABELS.flatMap(([kind, label]) => {
    const s = by[kind] ?? 0
    return s >= 0.05 ? [`${label} ${s.toFixed(1)}s`] : []
  }).join(' · ')
}
