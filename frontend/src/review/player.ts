/** The Review player: the finished video exactly as the plan cuts it.
 *
 *  The sound is the clock. One <audio> plays the plan's whole sound; its
 *  currentTime is the finished video's time. The picture follows it through
 *  the plan's pieces with two stacked, muted <video> elements ("slots"): the
 *  front one shows the piece being played, the other waits with the next
 *  piece's clip loaded and parked on that piece's first frame, so that at the
 *  cut it only has to be brought to the front and played. After each cut the
 *  slot that went behind is prepared for the piece after that.
 *
 *  - Playing: the front picture is kept at zero + src_start + (t - out_start).
 *    Each presented frame (requestVideoFrameCallback, else every animation
 *    frame) is compared with the sound at the moment it is displayed; a
 *    picture more than about a frame off is moved there (a seek), smaller
 *    differences are taken up by nudging playbackRate. A frame before its
 *    piece ends, the front stops and steps onto the piece's last frame, which
 *    stays until the sound reaches the cut; so no frame of the removed part
 *    is shown, even when a frame is dropped. When the next picture is not
 *    ready yet, the last frame is held until it is. Nothing here ever pauses
 *    or seeks the sound.
 *  - Paused, seeking or waiting for sound: the frame on screen is exactly the
 *    planned frame of the time (`PlanTiming.seekTarget`: the middle of the
 *    clip frame); the stage element says which finished frame it shows once
 *    it is there (data-frame, data-settled).
 *
 *  No React here: the screen subscribes for the time (every animation frame,
 *  for direct DOM writes) and gets callbacks for the few changes it shows. */
import { releaseMedia } from '../media'
import type { ClipPicture, Plan } from './planApi'
import { PlanTiming } from './timing'

export type PictureState = 'ok' | 'none' | 'failed'

export interface PlayerCallbacks {
  /** The sound element failed (e.g. the edit changed meanwhile: 409). */
  onSoundError?: (message: string) => void
  /** The picture of a clip could not be loaded. */
  onPictureError?: (clipId: string) => void
  /** What the stage shows now changed: a picture, or none (and why). */
  onPicture?: (clipId: string | null, state: PictureState) => void
  /** Playing / paused (or waiting) changed. */
  onPlaying?: (playing: boolean) => void
  /** An audition reached its end and stopped. */
  onAuditionEnd?: () => void
  /** play() was refused by the browser. */
  onPlayRefused?: (message: string) => void
}

export type TickListener = (t: number, playing: boolean) => void

interface Slot {
  el: HTMLVideoElement
  url: string | null
  piece: number // piece it is prepared for or shows (-1: none)
  target: number | null // last seek asked for (file seconds)
  queued: number | null // seek to make once the current one (or the load) is done
  loading: boolean
  seeking: boolean
  ready: boolean // the frame at `target` is on screen
  failed: boolean
  seekAsked: number // performance.now() of the current seek
  token: number
}

// switch to the next piece this long before its cut is due (about one
// display refresh): the cut never lands late enough to show a removed frame
const SWITCH_LEAD_S = 0.02
const SETTLE_TIMEOUT_MS = 120
const PICTURE_RETRY_MS = 8000 // a picture that failed is tried again after this long
const RATE_LIMIT = 0.08 // playbackRate stays within 1 ± this while nudging

export interface PlayerStats {
  swaps: number // cuts made with the next picture ready
  holds: number // cuts where the next picture was not ready: the last frame was held
  driftSeeks: number // corrections by seeking
  maxDriftFrames: number // largest measured difference (in frames of the clip) before a correction
}

export class ReviewPlayer {
  readonly audio: HTMLAudioElement
  private readonly stage: HTMLElement
  private readonly slots: [Slot, Slot]
  private readonly cb: PlayerCallbacks
  private timing: PlanTiming | null = null
  private pictures = new Map<string, ClipPicture | null>()
  private failedUrls = new Map<string, number>() // picture address -> when it failed (performance.now())
  private front = 0
  private frontPiece = -1
  private holding = false // the front holds its piece's last frame: the next picture is late
  private atEnd = false // the front stopped on its piece's last frame: the cut comes with the sound
  private backInUse = false // paused: the back slot fetches the frame to show (not the next piece)
  private auditionEnd: number | null = null
  private listeners = new Set<TickListener>()
  private raf = 0
  private vfc = 0
  private vfcSlot: Slot | null = null
  private playing = false
  private pictureKey = ''
  private cooldownUntil = 0
  private seekLead = 0.08 // seconds a seek during playback takes, measured as it goes
  private speakerGain = 1
  private soundUrl = ''
  private disposed = false
  readonly stats: PlayerStats = { swaps: 0, holds: 0, driftSeeks: 0, maxDriftFrames: 0 }
  private readonly off: (() => void)[] = []

  constructor(
    stage: HTMLElement,
    audio: HTMLAudioElement,
    videos: [HTMLVideoElement, HTMLVideoElement],
    cb: PlayerCallbacks = {},
  ) {
    this.stage = stage
    this.audio = audio
    this.cb = cb
    this.slots = [this.makeSlot(videos[0]), this.makeSlot(videos[1])]
    this.paintFront()
    const on = (el: EventTarget, type: string, fn: (e: Event) => void) => {
      el.addEventListener(type, fn)
      this.off.push(() => el.removeEventListener(type, fn))
    }
    on(audio, 'error', () => {
      if (!audio.getAttribute('src')) return
      const err = audio.error
      this.cb.onSoundError?.(err?.message || `the sound could not be played (error ${err?.code ?? '?'})`)
    })
    for (const slot of this.slots) {
      on(slot.el, 'loadedmetadata', () => this.onLoaded(slot))
      on(slot.el, 'seeked', () => this.onSeeked(slot))
      on(slot.el, 'error', () => this.onVideoError(slot))
    }
    this.raf = requestAnimationFrame(this.tick)
  }

  dispose(): void {
    this.disposed = true
    cancelAnimationFrame(this.raf)
    this.stopVfc()
    for (const f of this.off) f()
    // stopping is not enough: the sound and the pictures would keep their
    // downloads (and the browser's few connections) long after the screen is left
    releaseMedia(this.audio)
    for (const s of this.slots) releaseMedia(s.el)
    this.listeners.clear()
  }

  // ---- what to play ------------------------------------------------------------------

  /** Show a plan. `at`: the finished time to continue at (default: where the
   *  sound is, clamped); `play`: start playing; `audition`: play from
   *  `audition.from` and stop at `audition.to`. */
  load(plan: Plan, opts: { at?: number; play?: boolean; audition?: { from: number; to: number } } = {}): void {
    const timing = new PlanTiming(plan.frame, plan.pieces, plan.clips)
    this.timing = timing
    this.setPictures(plan)
    this.frontPiece = -1
    this.holding = false
    this.atEnd = false
    for (const s of this.slots) s.piece = -1
    const a = this.audio
    const now = a.ended ? timing.duration : a.currentTime
    let at = opts.audition ? opts.audition.from : (opts.at ?? now)
    at = clampTime(at, timing.duration)
    const url = plan.sound.url
    if (url !== this.soundUrl) {
      this.soundUrl = url
      a.src = url
      a.preload = 'auto'
    }
    if (Math.abs(a.currentTime - at) > 1e-6 || a.readyState === 0) a.currentTime = at
    this.auditionEnd = opts.audition ? Math.min(opts.audition.to, timing.duration) : null
    if (opts.play || opts.audition) this.play(opts.audition ? this.auditionEnd : null)
  }

  /** Load the sound again (after it failed), at the same time. */
  reloadSound(play: boolean): void {
    const a = this.audio
    if (!this.soundUrl || !this.timing) return
    const at = clampTime(a.currentTime, this.timing.duration)
    a.src = this.soundUrl
    a.currentTime = at
    if (play) this.play()
  }

  /** New places for the clips' pictures (a proxy was built, a drive came back). */
  setPictures(plan: Pick<Plan, 'clips'>): void {
    const next = new Map<string, ClipPicture | null>()
    for (const c of plan.clips) next.set(c.id, c.picture)
    this.pictures = next
  }

  get duration(): number {
    return this.timing?.duration ?? 0
  }

  get planTiming(): PlanTiming | null {
    return this.timing
  }

  /** The finished video's time (the sound's). */
  time(): number {
    const a = this.audio
    if (!this.timing) return 0
    return a.ended ? this.timing.duration : clampTime(a.currentTime, this.timing.duration)
  }

  isPlaying(): boolean {
    return !this.audio.paused && !this.audio.ended
  }

  subscribe(fn: TickListener): () => void {
    this.listeners.add(fn)
    return () => this.listeners.delete(fn)
  }

  // ---- transport ---------------------------------------------------------------------

  play(auditionEnd: number | null = null): void {
    const a = this.audio
    this.auditionEnd = auditionEnd
    if (a.ended || (this.timing && a.currentTime >= this.timing.duration - 1e-3)) a.currentTime = 0
    const p = a.play()
    p?.catch((e: unknown) => {
      if (e instanceof DOMException && e.name === 'AbortError') return // a newer load or pause
      this.cb.onPlayRefused?.(e instanceof Error ? e.message : String(e))
    })
  }

  pause(): void {
    this.auditionEnd = null
    this.audio.pause()
  }

  toggle(): void {
    if (this.audio.paused || this.audio.ended) this.play()
    else this.pause()
  }

  /** Move to finished time t; the picture follows. */
  seek(t: number): void {
    if (!this.timing) return
    this.auditionEnd = null
    this.audio.currentTime = clampTime(t, this.timing.duration)
  }

  /** Pause and move by n finished frames (to the middle of the frame). */
  stepFrames(n: number): void {
    const tl = this.timing
    if (!tl || !tl.totalFrames) return
    this.pause()
    const f = Math.min(Math.max(tl.frameAt(this.time()) + n, 0), tl.totalFrames - 1)
    this.audio.currentTime = tl.frameMid(f)
  }

  /** Play from `from` and stop at `to` (hearing a cut). */
  audition(from: number, to: number): void {
    if (!this.timing) return
    this.audio.currentTime = clampTime(from, this.timing.duration)
    this.play(Math.min(to, this.timing.duration))
  }

  /** The speaker's level (overlays with sound lower it). */
  setSpeakerGain(g: number): void {
    this.speakerGain = Math.min(1, Math.max(0, g))
  }

  // ---- the loop ------------------------------------------------------------------------

  private tick = () => {
    if (this.disposed) return
    this.raf = requestAnimationFrame(this.tick)
    const tl = this.timing
    const a = this.audio
    if (!tl) return
    const t = this.time()
    if (this.auditionEnd != null && !a.paused && t >= this.auditionEnd - 1e-3) {
      this.auditionEnd = null
      a.pause()
      this.cb.onAuditionEnd?.()
    }
    const running = !a.paused && !a.ended && !a.seeking && a.readyState >= 3
    if (running) this.backInUse = false
    if (running !== this.playing) {
      this.playing = running
      this.cb.onPlaying?.(running)
    }
    // the speaker's level follows the overlays (a short ramp)
    if (Math.abs(a.volume - this.speakerGain) > 1e-3) a.volume += (this.speakerGain - a.volume) * 0.35
    if (tl.pieces.length) {
      if (running) this.playTick(t)
      else this.holdTick(t)
      this.prepareStandby(running)
    }
    for (const fn of this.listeners) fn(t, running)
  }

  private picture(piece: number): ClipPicture | null {
    const tl = this.timing
    if (!tl) return null
    const pic = this.pictures.get(tl.pieces[piece].clipId) ?? null
    return pic && !this.failed(pic.url) ? pic : null
  }

  private reportPicture(piece: number): void {
    const tl = this.timing!
    const clipId = tl.pieces[piece].clipId
    const pic = this.pictures.get(clipId) ?? null
    const state: PictureState = pic == null ? 'none' : this.failed(pic.url) ? 'failed' : 'ok'
    const key = `${clipId}:${state}`
    if (key === this.pictureKey) return
    this.pictureKey = key
    this.stage.dataset.picture = state
    this.cb.onPicture?.(clipId, state)
  }

  private playTick(t: number): void {
    const tl = this.timing!
    const p = tl.playingPiece(t, SWITCH_LEAD_S)
    this.markUnsettled()
    if (p !== this.frontPiece) {
      this.switchTo(p, t)
      return
    }
    const pic = this.picture(p)
    if (!pic) return
    const s = this.slots[this.front]
    if (s.url !== pic.url) {
      this.switchTo(p, t)
      return
    }
    // the front plays on its own; watch that it does not run into the removed part
    const end = tl.endTarget(p, pic.zero)
    if (!s.el.paused && s.el.currentTime >= end - SWITCH_LEAD_S) {
      if (p + 1 < tl.pieces.length) this.switchTo(p + 1, t)
      else {
        // the last piece: its last frame stays until the sound ends
        s.el.pause()
        this.seekSlot(s, tl.seekTarget(tl.totalFrames - 1, pic.zero))
      }
      return
    }
    if (s.el.paused && !s.seeking && !s.loading && !this.holding && !this.atEnd) {
      s.el.playbackRate = 1
      void s.el.play().catch(() => {})
    }
    if (!this.vfcSupported()) this.correct(s, p, pic, s.el.currentTime, t)
    this.watchFrames(s)
  }

  /** Bring piece p to the front (playing): the prepared slot when it is ready,
   *  else hold the last frame of what is shown until it is. */
  private switchTo(p: number, t: number): void {
    const tl = this.timing!
    const pic = this.picture(p)
    this.reportPicture(p)
    if (!pic) {
      for (const s of this.slots) if (!s.el.paused) s.el.pause()
      this.frontPiece = p
      this.holding = false
      this.atEnd = false
      return
    }
    const back = this.slots[1 - this.front]
    const cur = this.slots[this.front]
    const cf = clipFrameS(tl, p)
    const want = tl.playTarget(p, t, pic.zero)
    // the front already shows this file at about this moment (a new plan of
    // the same edit, say): carry on with it
    const ct = cur.el.currentTime
    const inside = ct >= pic.zero + tl.pieces[p].srcStart - 1e-4 && ct < tl.endTarget(p, pic.zero)
    if (!this.holding && !this.atEnd && cur.url === pic.url && !cur.loading && !cur.seeking && inside && Math.abs(ct - want) < 2 * cf) {
      this.frontPiece = p
      cur.piece = p
      return
    }
    if (back.piece === p && back.url === pic.url && back.ready && back.target != null) {
      // parked ahead of the sound (a late picture is started a little ahead): wait for it
      if (back.target - want > Math.max(cf, SWITCH_LEAD_S + cf / 4 + 0.005)) return
      this.bringToFront(1 - this.front)
      this.frontPiece = p
      if (this.holding) this.stats.holds++
      else this.stats.swaps++
      this.holding = false
      this.atEnd = false
      const s = this.slots[this.front]
      s.el.playbackRate = 1
      // behind the sound (the picture came late): start where the sound is now
      if (want - back.target > 1.5 * cf) this.seekSlot(s, want + this.seekLead)
      void s.el.play().catch(() => {})
      cur.el.pause()
      cur.piece = -1
      this.cooldownUntil = performance.now() + 150
      return
    }
    // not ready: hold the frame on screen (never let it run into the removed part)
    if (!this.holding) {
      this.holding = true
      this.atEnd = false
      if (!cur.el.paused) cur.el.pause()
      const prev = this.frontPiece
      const prevPic = prev >= 0 ? this.picture(prev) : null
      if (prev >= 0 && prevPic && cur.url === prevPic.url && cur.el.currentTime >= tl.endTarget(prev, prevPic.zero) - 1e-3) {
        this.seekSlot(cur, tl.seekTarget(tl.pieces[prev].first + tl.pieces[prev].frames - 1, prevPic.zero))
      }
    }
    if (back.piece !== p || back.url !== pic.url) {
      // into the piece already (a seek while playing): park a little ahead of the sound
      const into = t - tl.pieces[p].outStart
      const target = into > 0.05 ? Math.min(want + Math.max(0.2, 2 * this.seekLead), tl.endTarget(p, pic.zero) - cf / 2) : tl.startTarget(p, pic.zero)
      this.prepare(back, p, target)
    }
  }

  /** Paused, seeking or waiting: show exactly the planned frame of t. */
  private holdTick(t: number): void {
    const tl = this.timing!
    this.holding = false
    this.atEnd = false
    for (const s of this.slots) {
      if (!s.el.paused) s.el.pause()
      if (s.el.playbackRate !== 1) s.el.playbackRate = 1
    }
    const f = tl.frameAt(t)
    const p = tl.pieceAtFrame(f)
    const pic = this.picture(p)
    this.reportPicture(p)
    if (!pic) {
      this.frontPiece = p
      this.settle(f)
      return
    }
    const target = tl.seekTarget(f, pic.zero)
    const cur = this.slots[this.front]
    this.backInUse = false
    if (cur.url === pic.url && !cur.failed) {
      this.frontPiece = p
      cur.piece = p
      if (!(cur.target != null && Math.abs(cur.target - target) < 1e-6)) this.seekSlot(cur, target)
      if (cur.ready && cur.target != null && Math.abs(cur.target - target) < 1e-6) this.settle(f)
      else this.markUnsettled()
      return
    }
    // another file: get it ready behind, then bring it to the front
    this.backInUse = true
    const back = this.slots[1 - this.front]
    if (back.url !== pic.url || back.target == null || Math.abs(back.target - target) > 1e-6 || back.piece !== p) {
      this.prepare(back, p, target)
    }
    this.markUnsettled()
    if (back.ready && back.url === pic.url && back.target != null && Math.abs(back.target - target) < 1e-6) {
      this.bringToFront(1 - this.front)
      this.frontPiece = p
      this.backInUse = false
      this.settle(f)
    }
  }

  /** Behind the front: the piece after the one shown, parked on its first frame. */
  private prepareStandby(running: boolean): void {
    const tl = this.timing!
    const p = this.frontPiece
    if (p < 0 || p + 1 >= tl.pieces.length) return
    const cur = this.slots[this.front]
    // paused: only once the frame on screen is there (the back slot may be fetching it)
    if (!running && (this.backInUse || !(cur.ready && cur.piece === p))) return
    if (running && this.holding) return // switchTo prepares the late piece itself
    const want = p + 1
    const pic = this.picture(want)
    if (!pic) return
    const back = this.slots[1 - this.front]
    if (back.piece === want && back.url === pic.url) return
    this.prepare(back, want, tl.startTarget(want, pic.zero))
  }

  // ---- keeping the playing picture with the sound -------------------------------------

  private vfcSupported(): boolean {
    return typeof HTMLVideoElement !== 'undefined' && 'requestVideoFrameCallback' in HTMLVideoElement.prototype
  }

  /** Measure every frame the front slot presents (requestVideoFrameCallback). */
  private watchFrames(s: Slot): void {
    if (!this.vfcSupported() || this.vfcSlot === s) return
    this.stopVfc()
    this.vfcSlot = s
    const onFrame = (now: number, meta: VideoFrameCallbackMetadata) => {
      if (this.vfcSlot !== s || this.disposed) return
      this.vfc = s.el.requestVideoFrameCallback(onFrame)
      const tl = this.timing
      if (!tl || !this.playing || this.slots[this.front] !== s || this.frontPiece < 0) return
      const pic = this.picture(this.frontPiece)
      if (!pic || s.url !== pic.url) return
      const cf = clipFrameS(tl, this.frontPiece)
      // near the piece's end the front stops and steps onto the last frame
      // itself: playing on, a dropped frame would show the removed part. The
      // last frame stays until the sound gets to the cut.
      const piece = tl.pieces[this.frontPiece]
      const lastF = piece.first + piece.frames - 1
      const last = tl.clipFrameAt(lastF).frame
      const shown = Math.round((meta.mediaTime - pic.zero) / cf)
      if (!s.seeking && shown >= last - 1) {
        s.el.pause()
        this.atEnd = true
        if (shown !== last) this.seekSlot(s, tl.seekTarget(lastF, pic.zero))
        return
      }
      // the sound's time when this frame is on the display
      const shownAt = this.audio.currentTime + Math.max(0, (meta.expectedDisplayTime - now) / 1000)
      this.correct(s, this.frontPiece, pic, meta.mediaTime + cf / 2, shownAt)
    }
    this.vfc = s.el.requestVideoFrameCallback(onFrame)
  }

  private stopVfc(): void {
    if (this.vfcSlot) this.vfcSlot.el.cancelVideoFrameCallback(this.vfc)
    this.vfcSlot = null
  }

  /** `shown`: file seconds of the picture now (the middle of the presented
   *  frame); `t`: the sound's finished time at that moment. */
  private correct(s: Slot, p: number, pic: ClipPicture, shown: number, t: number): void {
    const tl = this.timing!
    if (s.seeking || s.loading || this.holding || this.atEnd || performance.now() < this.cooldownUntil) return
    const want = tl.playTarget(p, t, pic.zero)
    const drift = shown - want // > 0: the picture is ahead of the sound
    const cf = clipFrameS(tl, p)
    const frames = Math.abs(drift) / cf
    if (frames > 1.2) {
      this.stats.driftSeeks++
      this.stats.maxDriftFrames = Math.max(this.stats.maxDriftFrames, frames)
      const to = Math.min(want + this.seekLead, tl.endTarget(p, pic.zero) - cf / 2)
      s.el.playbackRate = 1
      this.seekSlot(s, to)
      this.cooldownUntil = performance.now() + 250
      return
    }
    let rate = 1
    if (Math.abs(drift) > cf * 0.2) rate = 1 - Math.max(-RATE_LIMIT, Math.min(RATE_LIMIT, drift / 0.5))
    if (Math.abs(s.el.playbackRate - rate) > 0.004) s.el.playbackRate = rate
  }

  // ---- slots ---------------------------------------------------------------------------

  private makeSlot(el: HTMLVideoElement): Slot {
    el.muted = true
    el.playsInline = true
    el.preload = 'auto'
    return {
      el,
      url: null,
      piece: -1,
      target: null,
      queued: null,
      loading: false,
      seeking: false,
      ready: false,
      failed: false,
      seekAsked: 0,
      token: 0,
    }
  }

  private prepare(s: Slot, piece: number, target: number): void {
    const pic = this.picture(piece)
    if (!pic) return
    s.piece = piece
    if (s.url !== pic.url) {
      s.url = pic.url
      s.failed = false
      s.loading = true
      s.seeking = false
      s.ready = false
      s.target = null
      s.queued = target
      s.token++
      s.el.src = pic.url
      return
    }
    this.seekSlot(s, target)
  }

  private seekSlot(s: Slot, target: number): void {
    if (s.loading || s.seeking) {
      s.queued = target
      s.ready = false
      return
    }
    s.target = target
    s.queued = null
    s.seeking = true
    s.ready = false
    s.token++
    s.seekAsked = performance.now()
    s.el.currentTime = target
  }

  private onLoaded(s: Slot): void {
    s.loading = false
    const q = s.queued
    s.queued = null
    if (q != null) this.seekSlot(s, q)
  }

  private onSeeked(s: Slot): void {
    if (!s.seeking) return
    s.seeking = false
    if (this.playing && s === this.slots[this.front]) {
      const took = (performance.now() - s.seekAsked) / 1000
      if (took > 0 && took < 1) this.seekLead = this.seekLead * 0.7 + took * 0.3
    }
    if (s.queued != null && (s.target == null || Math.abs(s.queued - s.target) > 1e-6)) {
      const q = s.queued
      s.queued = null
      this.seekSlot(s, q)
      return
    }
    s.queued = null
    // ready once the frame is presented (a seek's frame comes with the next video frame callback)
    const token = s.token
    const done = () => {
      if (s.token === token && !s.seeking && !s.loading) s.ready = true
    }
    if (this.vfcSupported()) {
      s.el.requestVideoFrameCallback(done)
      window.setTimeout(done, SETTLE_TIMEOUT_MS)
    } else {
      requestAnimationFrame(() => requestAnimationFrame(done))
    }
  }

  private onVideoError(s: Slot): void {
    if (!s.url) return
    s.failed = true
    s.loading = false
    s.seeking = false
    s.ready = false
    this.failedUrls.set(s.url, performance.now())
    const clip = [...this.pictures.entries()].find(([, pic]) => pic?.url === s.url)?.[0]
    s.url = null
    s.piece = -1
    s.el.removeAttribute('src')
    if (clip) this.cb.onPictureError?.(clip)
  }

  /** Did this picture fail a moment ago? (It is tried again after a while:
   *  the server may have been busy, a drive may be back.) */
  private failed(url: string): boolean {
    const at = this.failedUrls.get(url)
    if (at == null) return false
    if (performance.now() - at < PICTURE_RETRY_MS) return true
    this.failedUrls.delete(url)
    this.pictureKey = ''
    return false
  }

  /** A picture that failed may be tried again (e.g. after the plan gave a new address). */
  forgetFailures(): void {
    this.failedUrls.clear()
    this.pictureKey = ''
  }

  private bringToFront(i: number): void {
    this.front = i
    this.paintFront()
  }

  private paintFront(): void {
    this.slots.forEach((s, i) => {
      s.el.dataset.front = i === this.front ? '1' : '0'
    })
  }

  private settle(f: number): void {
    const d = this.stage.dataset
    if (d.frame !== String(f)) d.frame = String(f)
    if (d.settled !== 'true') d.settled = 'true'
  }

  private markUnsettled(): void {
    if (this.stage.dataset.settled !== 'false') this.stage.dataset.settled = 'false'
  }
}

function clampTime(t: number, duration: number): number {
  if (!Number.isFinite(t)) return 0
  return Math.min(Math.max(t, 0), Math.max(0, duration))
}

function clipFrameS(tl: PlanTiming, p: number): number {
  const c = tl.pieces[p].clip
  return c.n / c.d
}
