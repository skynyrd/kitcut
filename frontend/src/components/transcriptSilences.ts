// Silence rows for the reel-wide transcript: the non-speech spans at a clip's
// head/tail and *between* subtitle rows — never inside a row. Measured from the
// audible WORD boundaries (not segment .start/.end, which Whisper pads, hiding
// real pauses — that was the "skipped silence" bug), and tagged cut/kept from the
// clip's current `kept` intervals. Pure → unit-tested.

export interface SilenceRow {
  clipId: string
  start: number // clip-local seconds
  end: number
  cut: boolean // currently trimmed from the video?
  position: 'head' | 'between' | 'tail'
}

interface Word {
  start: number
  end: number
}
interface Seg {
  start: number
  end: number
  words: Word[]
}
interface ClipLike {
  id: string
  duration: number // effective (trim-window) length
  src_in?: number // trim-window start in source seconds (times below are source)
  segments: Seg[]
  kept: [number, number][]
}

export const MIN_SILENCE = 0.12 // s — ignore micro-gaps below this

const rowStart = (s: Seg) => (s.words.length ? s.words[0].start : s.start)
const rowEnd = (s: Seg) => (s.words.length ? s.words[s.words.length - 1].end : s.end)

export function silenceRows(clip: ClipLike): SilenceRow[] {
  const segs = clip.segments.filter((s) => s.words.length || s.end > s.start)
  const lo = clip.src_in ?? 0
  const hi = lo + clip.duration
  const keptOverlap = (s: number, e: number) => {
    let ov = 0
    for (const [ks, ke] of clip.kept) ov += Math.max(0, Math.min(e, ke) - Math.max(s, ks))
    return ov
  }
  const rows: SilenceRow[] = []
  const add = (s: number, e: number, position: SilenceRow['position']) => {
    const a = Math.max(lo, s)
    const b = Math.min(hi, e)
    if (b - a < MIN_SILENCE) return
    rows.push({ clipId: clip.id, start: a, end: b, cut: keptOverlap(a, b) < (b - a) * 0.5, position })
  }
  if (!segs.length) {
    add(lo, hi, 'head')
    return rows
  }
  add(lo, rowStart(segs[0]), 'head')
  for (let i = 0; i < segs.length - 1; i++) add(rowEnd(segs[i]), rowStart(segs[i + 1]), 'between')
  add(rowEnd(segs[segs.length - 1]), hi, 'tail')
  return rows
}
