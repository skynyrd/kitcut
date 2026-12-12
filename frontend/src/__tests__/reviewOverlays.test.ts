import { describe, expect, it } from 'vitest'
import type { PlanOverlay, PlanPiece } from '../review/planApi'
import {
  activeAt,
  assetTime,
  clampCentre,
  clampWidth,
  firstFrameAt,
  hasSound,
  nearby,
  onFrame,
  overlayBox,
  placeAt,
  speakerGain,
} from '../review/overlayMath'
import { PlanTiming } from '../review/timing'

function piece(clip_id: string, frames: number, src_frame: number): PlanPiece {
  return { index: 0, clip_id, frames, src_frame, out_start: 0, out_end: 0, src_start: 0, src_end: 0 }
}

// 30 fps video: clip a frames 0-89 (3 s), clip b (25 fps) from frame 50 for 60 frames, clip a again from frame 300
const tl = new PlanTiming(
  [1, 30],
  [piece('a', 90, 0), piece('b', 60, 50), piece('a', 30, 300)],
  [
    { id: 'a', frame: [1, 30] },
    { id: 'b', frame: [1, 25] },
  ],
)

function overlay(extra: Partial<PlanOverlay> = {}): PlanOverlay {
  return {
    id: 'o1',
    asset_id: 'x',
    clip_id: 'a',
    at: 1,
    duration: null,
    asset_in: null,
    mode: 'over',
    x: 0.5,
    y: 0.5,
    w: 0.4,
    volume: 1,
    duck_db: 0,
    loop: false,
    resolved: { asset_in: 0, duration: 2 },
    out_start: 1,
    out_end: 3,
    moved: false,
    moved_s: 0,
    hidden: null,
    asset: {
      name: 'cat.mp4',
      kind: 'video',
      duration: 2,
      width: 1080,
      height: 1080,
      has_audio: true,
      media_url: '/m',
      thumb_url: '/t',
    },
    ...extra,
  }
}

describe('placing an overlay at the playhead', () => {
  it('attaches it to the moment of the clip shown there', () => {
    expect(placeAt(tl, 0)).toEqual({ clip_id: 'a', at: 0 })
    expect(placeAt(tl, 1.5)).toEqual({ clip_id: 'a', at: 1.5 })
    // 3.5 s is 0.5 s into the second piece: clip b from source second 50/25 = 2
    expect(placeAt(tl, 3.5)).toEqual({ clip_id: 'b', at: 2.5 })
    // the third piece starts at 5 s, at source second 10 of clip a; 5.25 s is inside its 8th frame
    expect(placeAt(tl, 5.25)).toEqual({ clip_id: 'a', at: 10.233333 })
  })

  it('is the start of the frame on screen, wherever in the frame the clock stands', () => {
    // frame 45 is on screen from 1.5 s to 1.5333 s; a paused player's clock is in its middle
    expect(placeAt(tl, tl.frameMid(45))).toEqual({ clip_id: 'a', at: 1.5 })
    expect(placeAt(tl, 1.53)).toEqual({ clip_id: 'a', at: 1.5 })
    // anywhere in the first frame of the second piece: the first moment of clip b that is kept
    expect(placeAt(tl, 3.02)).toEqual({ clip_id: 'b', at: 2 })
  })

  it('puts the overlay on the picture from exactly that frame, for every frame of the video', () => {
    // where the server starts an overlay attached to (clip, at): the first kept part of the clip
    // that ends after the moment, at the moment's place in it
    const startOf = (place: { clip_id: string; at: number }) => {
      for (const p of tl.pieces) {
        if (p.clipId === place.clip_id && place.at < p.srcStart + p.frames * tl.frameS)
          return p.outStart + Math.max(place.at - p.srcStart, 0)
      }
      return NaN
    }
    for (let f = 0; f < tl.totalFrames; f++) {
      const place = placeAt(tl, tl.frameMid(f))!
      expect(firstFrameAt(startOf(place), tl.frameS), `frame ${f}`).toBe(f)
    }
  })

  it('keeps it inside the video', () => {
    expect(placeAt(tl, -1)).toEqual({ clip_id: 'a', at: 0 })
    // past the end: the start of the last frame of the last piece
    expect(placeAt(tl, 99)).toEqual({ clip_id: 'a', at: 10.966667 })
    expect(placeAt(new PlanTiming([1, 30], [], []), 1)).toBeNull()
  })
})

describe('the frames an overlay is on', () => {
  const fs = 1 / 25

  it('is on from the first frame at or after its start, and off from the first at or after its end', () => {
    const o = overlay({ out_start: 40, out_end: 42 })
    expect(firstFrameAt(40, fs)).toBe(1000)
    expect([999, 1000, 1049, 1050].map((f) => onFrame(o, f, fs))).toEqual([false, true, true, false])
  })

  it('waits for the next frame when it starts inside one, as the renderer does', () => {
    for (const start of [40.01, 40.02, 40.039]) expect(firstFrameAt(start, fs)).toBe(1001)
    const o = overlay({ out_start: 40.01, out_end: 42.01 })
    expect([1000, 1001, 1050, 1051].map((f) => onFrame(o, f, fs))).toEqual([false, true, true, false])
  })

  it('takes a time a hair off a frame as on it', () => {
    expect(firstFrameAt(40.0000004, fs)).toBe(1000)
    expect(firstFrameAt(39.9999996, fs)).toBe(1000)
    expect(firstFrameAt((300 * 1001) / 30000, 1001 / 30000)).toBe(300) // 29.97 fps
  })

  it('is never on when the overlay cannot be shown', () => {
    expect(onFrame(overlay({ out_start: null, out_end: null }), 10, fs)).toBe(false)
  })
})

describe('overlays while playing', () => {
  const a = overlay()
  const b = overlay({ id: 'o2', out_start: 2.5, out_end: 6, duck_db: 12, asset: { ...a.asset!, kind: 'image', has_audio: false } })
  const c = overlay({ id: 'o3', out_start: 4, out_end: 5, duck_db: 6 })
  const hidden = overlay({ id: 'o4', out_start: null, out_end: null, hidden: 'its clip is not in the video' })

  it('knows which play at a time', () => {
    expect(activeAt([a, b, c, hidden], 0.5).map((o) => o.id)).toEqual([])
    expect(activeAt([a, b, c, hidden], 2.7).map((o) => o.id)).toEqual(['o1', 'o2'])
    expect(activeAt([a, b, c, hidden], 3).map((o) => o.id)).toEqual(['o2']) // its end is not in it
    expect(nearby([a, b, c, hidden], 10, 8, 1).map((o) => o.id)).toEqual([])
    expect(nearby([a, b, c, hidden], 0, 8, 1).map((o) => o.id)).toEqual(['o1', 'o2', 'o3'])
  })

  it('lowers the speaker by the most ducking of the ones with sound', () => {
    expect(speakerGain([a, b, c], 2)).toBe(1) // a has sound but no ducking; b ducks but has no sound
    expect(speakerGain([a, b, c], 4.5)).toBeCloseTo(10 ** (-6 / 20), 12)
    expect(speakerGain([overlay({ duck_db: 12 }), c], 1.5)).toBeCloseTo(10 ** (-12 / 20), 12)
    expect(hasSound(overlay({ volume: 0 }))).toBe(false)
    expect(hasSound(b)).toBe(false)
  })

  it('plays the asset from its start, looping when asked', () => {
    const o = overlay({ resolved: { asset_in: 0.5, duration: 6 }, out_start: 10, out_end: 16 })
    expect(assetTime(o, 10)).toBe(0.5)
    expect(assetTime(o, 11)).toBe(1.5)
    expect(assetTime(o, 13)).toBe(3.5) // not looping: runs on (the element holds its last frame)
    expect(assetTime({ ...o, loop: true }, 12)).toBeCloseTo(0.5 + (2 % 1.5), 12)
  })
})

describe('the overlay box on the picture', () => {
  it('is w wide, as tall as the asset needs, centred at x, y', () => {
    const box = overlayBox(overlay(), 16 / 9)
    expect(box.width).toBeCloseTo(0.4, 12)
    expect(box.height).toBeCloseTo((0.4 * 16) / 9, 12) // a square asset on a 16:9 frame
    expect(box.left).toBeCloseTo(0.3, 12)
    expect(box.top).toBeCloseTo(0.5 - (0.2 * 16) / 9, 12)
    expect(overlayBox(overlay({ mode: 'full' }), 16 / 9)).toEqual({ left: 0, top: 0, width: 1, height: 1 })
  })

  it('stays on the frame when moved or resized', () => {
    expect(clampCentre(-0.2)).toBe(0)
    expect(clampCentre(1.3)).toBe(1)
    expect(clampCentre(0.1234567)).toBe(0.123457)
    expect(clampWidth(0)).toBe(0.05)
    expect(clampWidth(2)).toBe(1)
  })
})
