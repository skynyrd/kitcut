/** Which part of the wide picture a vertical short shows.
 *
 *  The renderer's rule (`video_render._fit` with fit "cover"): the picture
 *  is scaled to fill the short's frame (for a wide picture: its height), its
 *  scaled size rounded up to even pixels, and the frame-sized window slides
 *  across it: `crop_x` 0 is the left edge, 0.5 the middle, 1 the right edge,
 *  the window's left edge on an even pixel. The same numbers here, so the
 *  preview shows what the file will show. DOM-free. */

export const SHORT_W = 1080
export const SHORT_H = 1920

export interface CoverGeometry {
  scaleW: number // the picture scaled to cover the frame, pixels
  scaleH: number
  x: number // the window's left edge in the scaled picture, pixels
  y: number
}

/** Python's round(): halves to the even neighbour. */
function roundHalfEven(v: number): number {
  const f = Math.floor(v)
  const d = v - f
  if (Math.abs(d - 0.5) < 1e-9) return f % 2 === 0 ? f : f + 1
  return Math.round(v)
}

/** The renderer's `_even`: rounded, then down to an even number (at least 2). */
function even(v: number): number {
  return Math.max(2, Math.floor(roundHalfEven(v) / 2) * 2)
}

function clamp01(v: number): number {
  return Math.min(Math.max(Number.isFinite(v) ? v : 0.5, 0), 1)
}

/** `_fit(dw, dh, W, H, "cover", cropX, 0.5)`: where a dw x dh picture lies
 *  under a W x H frame. Integers as the renderer has them. */
export function coverGeometry(dw: number, dh: number, cropX: number, W = SHORT_W, H = SHORT_H): CoverGeometry {
  if (dw === W && dh === H) return { scaleW: W, scaleH: H, x: 0, y: 0 }
  // max(W/dw, H/dh), compared without rounding: W*dh against H*dw
  const byWidth = W * dh >= H * dw
  const sw = Math.max(W, even(Math.ceil(byWidth ? W : (dw * H) / dh - 1e-9)))
  const sh = Math.max(H, even(Math.ceil(byWidth ? (dh * W) / dw - 1e-9 : H)))
  const x = Math.floor(roundHalfEven((sw - W) * clamp01(cropX)) / 2) * 2
  const y = Math.floor(roundHalfEven((sh - H) * 0.5) / 2) * 2
  return { scaleW: sw, scaleH: sh, x: Math.min(x, sw - W), y: Math.min(y, sh - H) }
}

/** The window in fractions of the wide picture: its left edge and its width
 *  (for drawing it on a small copy of the whole picture). */
export function cropWindow(dw: number, dh: number, cropX: number): { left: number; width: number } {
  const g = coverGeometry(dw, dh, cropX)
  return { left: g.x / g.scaleW, width: SHORT_W / g.scaleW }
}

/** CSS `object-position` (x, in percent) that puts a covering picture where
 *  the renderer puts it: the window's left edge at the same pixel. */
export function objectPositionX(dw: number, dh: number, cropX: number): number {
  const g = coverGeometry(dw, dh, cropX)
  const room = g.scaleW - SHORT_W
  return room > 0 ? (g.x / room) * 100 : 50
}

/** How far crop_x moves when the picture is dragged by dx pixels on a stage
 *  `stageW` pixels wide (the picture follows the pointer: dragging it to the
 *  right shows more of its left). */
export function cropAfterDrag(start: number, dx: number, stageW: number, dw: number, dh: number): number {
  const g = coverGeometry(dw, dh, start)
  const room = ((g.scaleW - SHORT_W) / SHORT_W) * stageW // pixels the picture can slide on the stage
  if (room <= 0) return clamp01(start)
  return round3(clamp01(start - dx / room))
}

/** crop_x that centres the window on a point of the wide picture (x: 0..1). */
export function cropCentredOn(x: number, dw: number, dh: number): number {
  const w = SHORT_W / coverGeometry(dw, dh, 0.5).scaleW
  if (w >= 1) return 0.5
  return round3(clamp01((x - w / 2) / (1 - w)))
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000
}

/** Where an overlay placed on the wide picture lands in the short (the
 *  renderer's rule for an overlay "over" the picture): its centre and width
 *  in fractions of the short's frame; `inside` is false when its centre falls
 *  outside the part the short shows (the render then leaves it out). */
export function overlayInShort(
  o: { x: number; y: number; w: number },
  dw: number,
  dh: number,
  cropX: number,
): { x: number; y: number; w: number; inside: boolean } {
  const g = coverGeometry(dw, dh, cropX)
  const x = (o.x * g.scaleW - g.x) / SHORT_W
  const y = (o.y * g.scaleH - g.y) / SHORT_H
  const w = (o.w * g.scaleW) / SHORT_W
  return { x, y, w, inside: x >= 0 && x <= 1 && y >= 0 && y <= 1 }
}
