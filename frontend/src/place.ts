/** Where each screen of a video was left, so that coming back to a screen
 *  is coming back to the same place: the playhead of the finished video (one
 *  for Review and Subtitles, which play the same video: Subtitles selects
 *  the subtitle of that moment) and what was selected in Review and Shorts.
 *
 *  Kept only while the page is open: after a reload every video starts at
 *  its beginning with nothing selected. */

export type PlaceScreen = 'review' | 'shorts'

const playheads = new Map<string, number>()
const selections = new Map<string, string>()

const slot = (screen: PlaceScreen, reelId: string) => `${screen}\n${reelId}`

/** The second of the finished video the playhead was left at (0: never left, or at its start). */
export function playheadLeft(reelId: string): number {
  return playheads.get(reelId) ?? 0
}

export function leavePlayhead(reelId: string, t: number): void {
  if (Number.isFinite(t) && t > 0) playheads.set(reelId, t)
  else playheads.delete(reelId)
}

/** What was selected on `screen` when it was left (a cut's key, a short's id). */
export function selectionLeft(screen: PlaceScreen, reelId: string): string | null {
  return selections.get(slot(screen, reelId)) ?? null
}

export function leaveSelection(screen: PlaceScreen, reelId: string, id: string | null): void {
  if (id) selections.set(slot(screen, reelId), id)
  else selections.delete(slot(screen, reelId))
}

export function forgetPlaces(): void {
  playheads.clear()
  selections.clear()
}
