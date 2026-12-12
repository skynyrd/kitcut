/** Overlays (memes) on the finished video: where one is attached when it is
 *  put at a moment of the video, which ones play at a time, where their box
 *  is on the picture and how much they lower the speaker. DOM-free. */
import type { PlanOverlay } from './planApi'
import type { PlanTiming } from './timing'

/** An overlay belongs to a moment of a clip, so it moves with the cut: the
 *  moment shown at finished time t is `at` source seconds of the piece's
 *  clip. t is moved inside the video (its last frame at the latest). */
export function placeAt(timing: PlanTiming, t: number): { clip_id: string; at: number } | null {
  if (!timing.pieces.length) return null
  const f = timing.frameAt(Math.min(Math.max(t, 0), timing.duration))
  const p = timing.pieces[timing.pieceAtFrame(f)]
  // at most the start of the piece's last frame: a moment that is still shown
  const local = Math.min(Math.max(t - p.outStart, 0), (p.frames - 1) * timing.frameS)
  return { clip_id: p.clipId, at: round6(p.srcStart + local) }
}

function round6(x: number): number {
  return Math.round(x * 1e6) / 1e6
}

export function isShown(o: PlanOverlay): o is PlanOverlay & { out_start: number; out_end: number } {
  return o.out_start != null && o.out_end != null && o.asset != null
}

/** The overlays that play at finished time t. */
export function activeAt(overlays: PlanOverlay[], t: number): PlanOverlay[] {
  return overlays.filter((o) => isShown(o) && o.out_start! <= t && t < o.out_end!)
}

/** The overlays worth keeping elements for around t (playing now or soon). */
export function nearby(overlays: PlanOverlay[], t: number, ahead = 8, behind = 1): PlanOverlay[] {
  return overlays.filter((o) => isShown(o) && o.out_start! - ahead <= t && t < o.out_end! + behind)
}

/** Seconds into the asset an overlay shows at finished time t. */
export function assetTime(o: PlanOverlay, t: number): number {
  const start = o.resolved.asset_in
  const into = Math.max(0, t - (o.out_start ?? 0))
  const len = o.asset?.duration ?? null
  if (o.loop && len != null && len - start > 0.05) return start + (into % (len - start))
  return start + into
}

export interface Box {
  left: number // fractions of the frame
  top: number
  width: number
  height: number
}

/** The overlay's box on the picture, in fractions of the frame. `frameAspect`
 *  is the finished video's width / height. "full": the whole frame (the asset
 *  is fitted inside it on black). */
export function overlayBox(o: Pick<PlanOverlay, 'mode' | 'x' | 'y' | 'w' | 'asset'>, frameAspect: number): Box {
  if (o.mode === 'full') return { left: 0, top: 0, width: 1, height: 1 }
  const aw = o.asset?.width
  const ah = o.asset?.height
  const assetAspect = aw && ah ? aw / ah : 16 / 9
  const width = o.w
  const height = (o.w * frameAspect) / assetAspect
  return { left: o.x - width / 2, top: o.y - height / 2, width, height }
}

/** Has the overlay sound that plays? */
export function hasSound(o: PlanOverlay): boolean {
  if (!o.asset || o.volume <= 0) return false
  return o.asset.kind === 'audio' || (o.asset.kind === 'video' && o.asset.has_audio)
}

/** How loud the speaker plays at t (1 = as recorded): lowered by the largest
 *  `duck_db` of the overlays with sound playing then. */
export function speakerGain(overlays: PlanOverlay[], t: number): number {
  let duck = 0
  for (const o of overlays) {
    if (isShown(o) && o.out_start! <= t && t < o.out_end! && hasSound(o)) duck = Math.max(duck, o.duck_db)
  }
  return duck > 0 ? 10 ** (-duck / 20) : 1
}

/** The overlay moved to start at finished time t (its new clip and moment). */
export function moveTo(timing: PlanTiming, t: number): { clip_id: string; at: number } | null {
  return placeAt(timing, t)
}

/** Clamp a centre so the box stays on the frame (at least its middle). */
export function clampCentre(v: number): number {
  return Math.min(1, Math.max(0, round6(v)))
}

export function clampWidth(w: number): number {
  return Math.min(1, Math.max(0.05, round6(w)))
}
