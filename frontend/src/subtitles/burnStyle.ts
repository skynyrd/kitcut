/** How burned-in subtitles look in the rendered video, for drawing them over
 *  the picture the same way. The values are the renderer's default style
 *  (`SubtitleStyle` in backend/app/engine/video_render.py, which
 *  `planning.export_video` uses) and the geometry is that of the .ass file it
 *  writes for libass (`_ass_document`): sizes in pixels of the video, rounded
 *  as it rounds them, then scaled to the picture on screen. DOM-free. */

export interface SubtitleLook {
  font: string
  size: number // font size (line height), fraction of the frame height
  bold: boolean
  colour: string
  bottomMargin: number // bottom edge to the bottom of the text, fraction of the frame height
  sideMargin: number // left and right, fraction of the frame width
  outline: number // fraction of the frame height
  outlineColour: string
  shadow: number // offset, fraction of the frame height
  shadowColour: string
  shadowAlpha: number
}

export const BURN_LOOK: SubtitleLook = {
  font: 'Helvetica Neue',
  size: 0.055,
  bold: true,
  colour: '#FFFFFF',
  bottomMargin: 0.08,
  sideMargin: 0.06,
  outline: 0.0022,
  outlineColour: '#000000',
  shadow: 0.002,
  shadowColour: '#000000',
  shadowAlpha: 0.45,
}

/** libass sizes a font so that its ascender plus descender (the OS/2 "win"
 *  metrics) is the font size; a browser's font size is the em. The screen
 *  measures that height for the font it really uses (`fontLineRatio` in
 *  BurnOverlay); this is the fallback, about right for Helvetica Neue. */
export const EM_PER_LINE = 1.165

export interface BurnBox {
  lineHeight: number // px on screen
  fontSize: number
  bottom: number
  side: number
  outline: number
  shadow: number
  fontFamily: string
  fontWeight: number
  color: string
  textShadow: string
}

function rgba(hex: string, alpha: number): string {
  const h = hex.replace('#', '')
  const n = parseInt(h, 16)
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`
}

function round2(v: number): number {
  return Math.round(v * 100) / 100
}

/** The subtitle's box and text style over a picture shown `stageW` × `stageH`
 *  px on screen, of a video `videoW` × `videoH` px. */
export function burnBox(
  videoW: number,
  videoH: number,
  stageW: number,
  stageH: number,
  look: SubtitleLook = BURN_LOOK,
  emPerLine: number = EM_PER_LINE,
): BurnBox {
  const W = videoW > 0 ? videoW : stageW
  const H = videoH > 0 ? videoH : stageH
  const k = H > 0 ? stageH / H : 0
  const kx = W > 0 ? stageW / W : 0
  // as _ass_document: Fontsize, MarginV, MarginL/R are whole pixels of the video
  const size = Math.max(1, Math.round(look.size * H))
  const marginV = Math.round(look.bottomMargin * H)
  const marginLR = Math.round(look.sideMargin * W)
  const outline = round2(look.outline * H) * k
  const shadow = round2(look.shadow * H) * k
  const o = outline
  const d = o * Math.SQRT1_2
  const ring = [
    [o, 0], [-o, 0], [0, o], [0, -o], [d, d], [d, -d], [-d, d], [-d, -d],
  ].map(([x, y]) => `${x.toFixed(2)}px ${y.toFixed(2)}px 0 ${look.outlineColour}`)
  const drop = shadow > 0 ? [`${(shadow + o).toFixed(2)}px ${(shadow + o).toFixed(2)}px 0 ${rgba(look.shadowColour, look.shadowAlpha)}`] : []
  return {
    lineHeight: size * k,
    fontSize: (size * k) / emPerLine,
    bottom: marginV * k,
    side: marginLR * kx,
    outline,
    shadow,
    fontFamily: `"${look.font}", Helvetica, Arial, sans-serif`,
    fontWeight: look.bold ? 700 : 400,
    color: look.colour,
    textShadow: o > 0 ? [...ring, ...drop].join(', ') : drop.join(', '),
  }
}
