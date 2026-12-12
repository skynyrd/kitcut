/** The Shorts screen: the best moments of the finished video as vertical
 *  clips. Claude proposes them (or they are made by hand at the playhead);
 *  each one plays in a 9:16 frame exactly as the finished video plays in its
 *  range, its start and end and the part of the picture it shows can be
 *  fixed, and it is rendered into the export folder. The shorts come from
 *  the server (`useShortsData`, `useShortsJobs`), the finished video from
 *  the edit plan (`useShortsPlan`) played by the Review player; this
 *  component wires them to the controls and the keys. */
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import type { ClipSummary, Reel } from '../api'
import { historyAction, isTypingTarget } from '../editHistory'
import { useFitWindow } from '../fitWindow'
import { leaveSelection, selectionLeft } from '../place'
import { reveal } from '../review/planApi'
import type { ReviewPlayer } from '../review/player'
import { fmtTime, fpsText, frac } from '../review/timing'
import '../review/review.css'
import { EdgeControls, ShortDetails } from './ShortEditor'
import { ShortList } from './ShortList'
import { ShortsSeekBar } from './ShortsSeekBar'
import { ShortStage } from './ShortStage'
import { ProposePanel } from './ProposePanel'
import { RenderAllPanel } from './RenderAllPanel'
import { WideView } from './WideView'
import { edgeAtPlayhead, edgeToHear, newShortRange, rangeOf, timeOfFrame, type Edge, type FrameRange } from './range'
import { getSubtitleLanguages, type Quality, type ShortRow } from './shortsApi'
import { fmtLength, needingRender } from './states'
import { useShortsData } from './useShortsData'
import { useShortsJobs } from './useShortsJobs'
import { useShortsPlan } from './useShortsPlan'
import './shorts.css'

interface Props {
  reel: Reel
  clips: ClipSummary[]
  /** shown above everything else (the processing panel, while something is processed) */
  side?: ReactNode
  onOpenReview: () => void
}

const KEYS: [string, string][] = [
  ['Space', 'play / pause the short'],
  ['R', 'play the short from its start'],
  ['↑ ↓', 'previous / next short'],
  ['← →', 'one frame'],
  ['⇧← ⇧→', 'one second'],
  ['[ ]', 'start / end at the playhead'],
  ['⌘Z', 'bring back a short just deleted'],
]

const QUALITY_KEY = 'kitcut.shorts.quality'

function storedQuality(): Quality {
  try {
    const q = localStorage.getItem(QUALITY_KEY)
    if (q === 'draft' || q === 'good' || q === 'high') return q
  } catch {
    /* not remembered */
  }
  return 'high'
}

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

export function ShortsScreen({ reel, clips, side, onOpenReview }: Props) {
  const data = useShortsData(reel.id)
  const { payload, shorts, change, create, remove: removeShort, reload } = data
  const planData = useShortsPlan(reel.id, payload?.tag ?? null)
  const { plan, arrival } = planData
  const planHook = useRef(planData)
  planHook.current = planData
  const jobs = useShortsJobs(reel.id, payload, data.reload)
  const fitColumn = useFitWindow() // the column of shorts ends inside the window, "Render all" with it

  const [player, setPlayer] = useState<ReviewPlayer | null>(null)
  const playerRef = useRef<ReviewPlayer | null>(null)
  const [playing, setPlaying] = useState(false)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [cropDrag, setCropDrag] = useState<number | null>(null)
  const [quality, setQualityState] = useState<Quality>(storedQuality)
  const [languages, setLanguages] = useState<{ lang: string; name: string }[] | null>(null)
  const [notes, setNotes] = useState<string[]>([])
  const [soundProblem, setSoundProblem] = useState<string | null>(null)
  const [making, setMaking] = useState(false)
  const timeEl = useRef<HTMLSpanElement>(null)
  const frameEl = useRef<HTMLSpanElement>(null)
  const intoEl = useRef<HTMLSpanElement>(null)
  const stageBox = useRef<HTMLDivElement>(null)

  const note = useCallback((text: string) => {
    setNotes((n) => (n.includes(text) ? n : [...n.slice(-3), text]))
  }, [])

  const setQuality = useCallback((q: Quality) => {
    setQualityState(q)
    try {
      localStorage.setItem(QUALITY_KEY, q)
    } catch {
      /* not remembered */
    }
  }, [])

  const onPlayer = useCallback((p: ReviewPlayer | null) => {
    playerRef.current = p
    setPlayer(p)
    if (!p) setPlaying(false)
  }, [])

  // ---- the selected short ---------------------------------------------------------------------------

  const seq = useMemo(() => (payload ? frac(payload.frame) : null), [payload])
  const totalFrames = plan && seq ? Math.round((plan.duration * seq.d) / seq.n) : 0
  const selected: ShortRow | null = shorts.find((s) => s.id === selectedId) ?? null
  const selIndex = useRef(0)
  const selectedRef = useRef<ShortRow | null>(selected)
  selectedRef.current = selected
  const range: FrameRange | null = selected && seq ? rangeOf(selected.frames, undefined, seq) : null
  const span = selected?.out_start != null && selected.out_end != null ? { from: selected.out_start, to: selected.out_end } : null
  const spanRef = useRef(span)
  spanRef.current = span

  // something is always selected while there are shorts: the one the screen was left with, else the
  // first; a deleted one gives way to its neighbour
  useEffect(() => {
    if (!shorts.length) {
      if (selectedId) setSelectedId(null)
      return
    }
    const i = selectedId ? shorts.findIndex((s) => s.id === selectedId) : -1
    if (i >= 0) {
      selIndex.current = i
      return
    }
    const left = selectedId ? null : selectionLeft('shorts', reel.id)
    const next = shorts.find((s) => s.id === left) ?? shorts[Math.min(selIndex.current, shorts.length - 1)]
    setSelectedId(next.id)
    const p = playerRef.current
    if (p && next.out_start != null && !p.isPlaying()) p.seek(next.out_start)
  }, [shorts, selectedId, reel.id])

  // the short to come back to
  useEffect(() => {
    if (selectedId && payload?.reel_id === reel.id && shorts.some((s) => s.id === selectedId)) {
      leaveSelection('shorts', reel.id, selectedId)
    }
  }, [selectedId, shorts, payload, reel.id])

  /** Select a short: the playhead goes to its start; when the video was
   *  playing, the short plays from its start. */
  const select = useCallback((id: string, at?: number) => {
    const s = shorts.find((x) => x.id === id)
    setSelectedId(id)
    const p = playerRef.current
    if (!s || !p || s.out_start == null || s.out_end == null) return
    if (at != null) {
      const was = p.isPlaying()
      p.seek(at)
      if (was) p.play(s.out_end)
    } else if (p.isPlaying()) p.audition(s.out_start, s.out_end)
    else p.seek(s.out_start)
  }, [shorts])

  const stepSelection = useCallback(
    (dir: 1 | -1) => {
      if (!shorts.length) return
      const i = selectedId ? shorts.findIndex((s) => s.id === selectedId) : -1
      const j = Math.min(Math.max(i + dir, 0), shorts.length - 1)
      if (j !== i) select(shorts[j].id)
    },
    [shorts, selectedId, select],
  )

  // ---- playing ------------------------------------------------------------------------------------------

  const frameSec = seq ? seq.n / seq.d : 1 / 30

  /** Play from the playhead: inside the selected short, up to its end (from
   *  its start when the playhead is at its end); outside it, the video plays on. */
  const toggle = useCallback(() => {
    const p = playerRef.current
    if (!p) return
    if (p.isPlaying()) {
      p.pause()
      return
    }
    const sp = spanRef.current
    if (!sp) {
      p.play()
      return
    }
    const t = p.time()
    const inside = t >= sp.from - 1e-6 && t < sp.to - 1e-6
    if (inside && t < sp.to - frameSec + 1e-6) p.play(sp.to)
    else if (inside || Math.abs(t - sp.to) < 1e-3) p.audition(sp.from, sp.to)
    else p.play()
  }, [frameSec])

  const playShort = useCallback(() => {
    const sp = spanRef.current
    if (sp) playerRef.current?.audition(sp.from, sp.to)
  }, [])

  /** Move the playhead; playing inside the selected short still stops at its end. */
  const seekTo = useCallback((t: number) => {
    const p = playerRef.current
    if (!p) return
    const was = p.isPlaying()
    p.seek(t)
    const sp = spanRef.current
    if (was && sp && t >= sp.from - 1e-6 && t < sp.to - 1e-6) p.play(sp.to)
  }, [])

  const stageCallbacks = useMemo(
    () => ({
      onAuditionEnd: () => {
        // stopped at the short's end: its last frame stays on screen (not the one after it)
        const p = playerRef.current
        const sp = spanRef.current
        if (p && sp && Math.abs(p.time() - sp.to) < 2 * frameSec) p.seek(sp.to - frameSec / 2)
      },
      onSoundError: (m: string) => {
        setSoundProblem(`The sound could not be played: ${m}`)
        void planHook.current.reload() // the edit may have changed meanwhile: a new address
      },
      onPictureError: (clipId: string) => {
        const name = planHook.current.plan?.clips.find((c) => c.id === clipId)?.name ?? 'a clip'
        note(`The picture of “${name}” could not be loaded; the sound plays on.`)
        void planHook.current.reload() // a preview copy may have been made meanwhile: a new address
      },
      onPlayRefused: (m: string) => setSoundProblem(`The browser did not start playing: ${m}`),
      onPlaying: (on: boolean) => setPlaying(on),
    }),
    [frameSec, note],
  )

  // a new plan: play it on from where it was (the same edit: only the pictures' places changed)
  const loaded = useRef<{ seq: number; url: string; tag: string } | null>(null)
  useEffect(() => {
    loaded.current = null
    selIndex.current = 0
    setNotes([])
    setSoundProblem(null)
  }, [reel.id])
  useEffect(() => {
    const p = player
    if (!p || !arrival || !arrival.plan.pieces.length) return
    const prev = loaded.current
    if (prev?.seq === arrival.seq) return
    const next = arrival.plan
    loaded.current = { seq: arrival.seq, url: next.sound.url, tag: next.tag }
    p.forgetFailures()
    if (prev && prev.url === next.sound.url && prev.tag === next.tag) {
      p.setPictures(next)
      return
    }
    if (!prev) {
      p.load(next, { at: selectedRef.current?.out_start ?? 0 })
      return
    }
    const was = p.isPlaying()
    p.load(next, {})
    if (was) {
      const sp = spanRef.current
      const t = p.time()
      p.play(sp && t >= sp.from && t < sp.to ? sp.to : null)
    }
  }, [player, arrival])

  // the time, the frame and where in the short (direct DOM writes)
  useEffect(() => {
    if (!player) return
    return player.subscribe((t) => {
      const tl = player.planTiming
      if (!tl) return
      if (timeEl.current) timeEl.current.textContent = fmtTime(t, 2)
      if (frameEl.current) frameEl.current.textContent = `frame ${tl.frameAt(t) + 1} of ${tl.totalFrames}`
      const sp = spanRef.current
      if (intoEl.current) {
        const text = sp && t >= sp.from - 1e-6 && t <= sp.to + 1e-6 ? `${fmtLength(Math.max(0, t - sp.from))} into the short` : 'outside the short'
        if (intoEl.current.textContent !== text) intoEl.current.textContent = text
      }
    })
  }, [player])

  // ---- changes ----------------------------------------------------------------------------------------

  /** A new start or end: sent, and the changed edge heard at once. */
  const setRange = useCallback(
    (r: FrameRange, edge: Edge) => {
      const s = selectedRef.current
      if (!s || !seq) return
      change(s.id, edge === 'start' ? { start: timeOfFrame(r.f0, seq) } : { end: timeOfFrame(r.f1, seq) })
      const hear = edgeToHear(r, edge, seq)
      if (hear.to > hear.from) playerRef.current?.audition(hear.from, hear.to)
    },
    [change, seq],
  )

  const edgeHere = useCallback(
    (edge: Edge) => {
      const p = playerRef.current
      const s = selectedRef.current
      if (!p || !s || !seq || !s.frames) return
      const r = rangeOf(s.frames, undefined, seq)!
      setRange(edgeAtPlayhead(r, edge, p.time(), seq, totalFrames), edge)
    },
    [seq, totalFrames, setRange],
  )

  const commitCrop = useCallback(
    (x: number) => {
      const s = selectedRef.current
      if (s && x !== s.crop_x) change(s.id, { crop_x: x })
    },
    [change],
  )

  const newShort = useCallback(async () => {
    const p = playerRef.current
    if (!p || !seq || !totalFrames) return
    const r = newShortRange(p.time(), seq, totalFrames)
    setMaking(true)
    const row = await create({ start: timeOfFrame(r.f0, seq), end: timeOfFrame(r.f1, seq) })
    setMaking(false)
    if (row) {
      setSelectedId(row.id)
      if (row.out_start != null) playerRef.current?.seek(row.out_start)
    }
  }, [create, seq, totalFrames])

  const remove = useCallback(() => {
    const s = selectedRef.current
    if (!s) return
    playerRef.current?.pause()
    removeShort(s.id)
  }, [removeShort])

  const showFile = useCallback(
    async (path: string) => {
      try {
        const r = await reveal(path)
        if (!r.opened) note(`The file manager could not be opened here. The file is at ${r.path}`)
      } catch (e) {
        note(message(e))
      }
    },
    [note],
  )

  // a clip processed (or its processing started) while the screen is open: the shorts follow
  const clipsKey = clips.map((c) => `${c.id}:${c.status}:${c.transcribed}:${c.proxy_ready}`).join(',')
  const seenClips = useRef(clipsKey)
  useEffect(() => {
    if (seenClips.current === clipsKey) return
    seenClips.current = clipsKey
    void reload(true)
  }, [clipsKey, reload])

  // the languages the subtitles are built in (once per reel)
  useEffect(() => {
    let stop = false
    setLanguages(null)
    getSubtitleLanguages(reel.id).then(
      (list) => !stop && setLanguages(list.filter((l) => l.kind === 'translation')),
      () => !stop && setLanguages(null),
    )
    return () => {
      stop = true
    }
  }, [reel.id])

  // ---- keys -------------------------------------------------------------------------------------------

  const keyActions = useRef<(e: KeyboardEvent) => void>(() => {})
  keyActions.current = (e: KeyboardEvent) => {
    const ae = document.activeElement as HTMLElement | null
    if (isTypingTarget(ae)) return
    if (historyAction(e) === 'undo') {
      const last = data.undoable[data.undoable.length - 1]
      if (last) {
        e.preventDefault()
        if (data.undoRemove(last.id)) setSelectedId(last.id)
      }
      return
    }
    if (e.metaKey || e.ctrlKey) return
    // "[" and "]" need Option on some keyboards (Turkish Q on a Mac): allowed with it
    if (e.key === '[' || e.key === ']' || (!e.altKey && (e.code === 'BracketLeft' || e.code === 'BracketRight'))) {
      if (e.repeat) return
      e.preventDefault()
      edgeHere(e.key === '[' || e.code === 'BracketLeft' ? 'start' : 'end')
      return
    }
    if (e.altKey) return
    const onSlider = ae?.tagName === 'INPUT' && (ae as HTMLInputElement).type === 'range'
    const onSelect = ae?.tagName === 'SELECT'
    const p = playerRef.current
    switch (e.key) {
      case ' ':
        if (!p) return
        e.preventDefault()
        if (ae && ae !== document.body && (ae.tagName === 'BUTTON' || ae.tagName === 'INPUT')) ae.blur()
        toggle()
        return
      case 'ArrowLeft':
      case 'ArrowRight': {
        if (onSlider || onSelect || !p) return
        e.preventDefault()
        const dir = e.key === 'ArrowRight' ? 1 : -1
        if (e.shiftKey) seekTo(p.time() + dir)
        else p.stepFrames(dir)
        return
      }
      case 'ArrowUp':
      case 'ArrowDown':
        if (onSlider || onSelect) return
        e.preventDefault()
        stepSelection(e.key === 'ArrowDown' ? 1 : -1)
        return
    }
    if (e.repeat) return
    if (e.key === 'r' || e.key === 'R') {
      e.preventDefault()
      playShort()
    }
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => keyActions.current(e)
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // ---- what to show -----------------------------------------------------------------------------------

  const wide = useMemo(() => {
    const first = plan?.pieces[0]?.clip_id
    const c = clips.find((x) => x.id === first && x.width && x.height) ?? clips.find((x) => x.width && x.height)
    return c?.width && c?.height ? { w: c.width, h: c.height } : { w: 1920, h: 1080 }
  }, [plan, clips])

  const hasStage = !!payload && !!plan && plan.pieces.length > 0
  const hasWords = clips.some((c) => c.has_words ?? c.transcribed)
  const ready = hasStage && hasWords // there is something to make shorts from
  const cropX = cropDrag ?? selected?.crop_x ?? 0.5
  const cropEnabled = !!selected && !selected.hidden
  const needing = useMemo(() => needingRender(shorts), [shorts])
  const run = jobs.run
  const renderingId = run?.running && run.ids.length ? (run.ids[run.index] ?? null) : null
  const shownCount = shorts.filter((s) => !s.hidden).length
  const clipName = useCallback((id: string | null) => plan?.clips.find((c) => c.id === id)?.name ?? 'this clip', [plan])
  const missingClip = useCallback((id: string | null) => !!plan?.clips.find((c) => c.id === id)?.source_missing, [plan])
  const overlays = plan?.overlays ?? []
  const stageEl = useCallback(() => stageBox.current?.querySelector<HTMLElement>('.sh-stage') ?? null, [])
  const errorAbout = data.error?.about ?? null
  const generalError = data.error && (errorAbout == null || (errorAbout !== 'settings' && errorAbout !== selected?.id)) ? data.error.text : null

  let body: ReactNode = null
  if (data.status === 'loading' && !payload) {
    body = <section className="panel muted rv-state">Loading the shorts…</section>
  } else if (data.status === 'failed' && !payload) {
    body = (
      <section className="panel rv-state">
        <p className="bad">The shorts could not be loaded: {data.problem}</p>
        <button className="rv-btn" onClick={() => void data.reload()}>
          Try again
        </button>
      </section>
    )
  } else if (payload && !plan && planData.status === 'failed') {
    body = (
      <section className="panel rv-state">
        <p className="bad">The video could not be loaded: {planData.problem}</p>
        <button className="rv-btn" onClick={() => void planData.reload()}>
          Try again
        </button>
      </section>
    )
  } else if (payload && !plan && planData.status === 'loading') {
    body = <section className="panel muted rv-state">Loading the video…</section>
  } else if (data.status === 'unavailable' || planData.status === 'unavailable' || (plan && !plan.pieces.length)) {
    const waiting = plan?.skipped.filter((s) => s.reason === 'not processed yet').length ?? 0
    body = (
      <section className="panel rv-state" data-testid="nothing">
        <h2>Nothing to make shorts from yet</h2>
        <p>
          {(data.status === 'unavailable' ? data.problem : null) ??
            (planData.status === 'unavailable' ? planData.problem : null) ??
            (waiting
              ? `${waiting} ${waiting === 1 ? 'clip is' : 'clips are'} not processed yet.`
              : clips.length
                ? 'Everything in this video is cut.'
                : 'This video has no clips.')}
        </p>
        <p className="muted">
          Add the videos and process them (transcribe) in Edit, at the top. Shorts are made from the words of the finished
          video.
        </p>
      </section>
    )
  } else if (payload && !hasWords) {
    body = (
      <section className="panel rv-state" data-testid="nothing">
        <h2>{clips.every((c) => c.transcribed) ? 'No words in this video' : 'No words yet'}</h2>
        <p>
          {clips.every((c) => c.transcribed)
            ? 'Nothing is said in its clips, and shorts are found in what is said.'
            : 'Process the videos first (Edit, at the top): shorts are found in what is said.'}
        </p>
      </section>
    )
  }

  const fps = seq ? fpsText(seq) : ''
  const translations = languages ?? []

  return (
    <div className="rv-layout sh-layout">
      <div className="rv-main">
        {side}
        {generalError && (
          <p className="bad error-box rv-banner" role="alert">
            {generalError}{' '}
            <button className="rv-link" onClick={() => data.setError(null)}>
              OK
            </button>
          </p>
        )}
        {soundProblem && (
          <p className="bad error-box rv-banner" role="alert">
            {soundProblem}{' '}
            <button className="rv-link" onClick={() => setSoundProblem(null)}>
              OK
            </button>
          </p>
        )}
        {data.undoable.map((u) => (
          <p key={u.id} className="rv-banner rv-note sh-undo" role="status">
            Deleted “{u.title}”.{' '}
            <button
              className="rv-link"
              onClick={() => {
                if (data.undoRemove(u.id)) setSelectedId(u.id)
              }}
            >
              Undo
            </button>
          </p>
        ))}
        {notes.map((n) => (
          <p key={n} className="rv-banner rv-note">
            {n}{' '}
            <button className="rv-link" onClick={() => setNotes((all) => all.filter((x) => x !== n))}>
              OK
            </button>
          </p>
        ))}
        {plan && plan.skipped.length > 0 && plan.pieces.length > 0 && (
          <div className="rv-banner rv-note">
            Left out of the video:{' '}
            {plan.skipped.map((s, i) => (
              <span key={s.clip_id}>
                {i > 0 && '; '}“{s.name}” ({s.reason})
              </span>
            ))}
            .
          </div>
        )}

        {body}

        {hasStage && plan && seq && (
          <section className="panel sh-player" aria-label="The short">
            <div className="sh-player-grid" ref={stageBox}>
              <ShortStage
                active={hasStage}
                wide={wide}
                cropX={cropX}
                cropEnabled={cropEnabled}
                overlays={overlays}
                clipName={clipName}
                missingClip={missingClip}
                callbacks={stageCallbacks}
                onPlayer={onPlayer}
                onToggle={toggle}
                onCropDraft={setCropDrag}
                onCropCommit={commitCrop}
                onOverlayError={(name) => note(`The overlay “${name}” could not be loaded.`)}
              />
              <div className="sh-beside">
                {selected ? (
                  <h2 className="sh-beside-title" title={selected.title}>
                    {selected.number != null ? `${selected.number}. ` : ''}
                    {selected.title || '(no title)'}
                  </h2>
                ) : (
                  <h2 className="sh-beside-title muted">No short selected</h2>
                )}
                {selected?.hidden && <p className="rv-warn sh-hint">Hidden: {selected.hidden}.</p>}
                <div className="sh-crop">
                  <span className="rv-fix-label">Part of the picture</span>
                  <WideView
                    player={player}
                    stage={stageEl}
                    wide={wide}
                    cropX={cropX}
                    enabled={cropEnabled}
                    onCropDraft={setCropDrag}
                    onCropCommit={commitCrop}
                  />
                  <div className="sh-crop-row">
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.01}
                      value={cropX}
                      disabled={!cropEnabled}
                      aria-label="Part of the picture: left edge to right edge"
                      onChange={(e) => setCropDrag(Number(e.target.value))}
                      onPointerUp={(e) => {
                        setCropDrag(null)
                        commitCrop(Number(e.currentTarget.value))
                      }}
                      onKeyUp={(e) => {
                        if (e.key.startsWith('Arrow') || e.key === 'Home' || e.key === 'End' || e.key.startsWith('Page')) {
                          setCropDrag(null)
                          commitCrop(Number(e.currentTarget.value))
                        }
                      }}
                    />
                    <button className="rv-step" disabled={!cropEnabled} onClick={() => commitCrop(0)}>
                      Left
                    </button>
                    <button className="rv-step" disabled={!cropEnabled} onClick={() => commitCrop(0.5)}>
                      Middle
                    </button>
                    <button className="rv-step" disabled={!cropEnabled} onClick={() => commitCrop(1)}>
                      Right
                    </button>
                  </div>
                </div>
                {range && selected && (
                  <EdgeControls
                    range={range}
                    seq={seq}
                    totalFrames={totalFrames}
                    disabled={!!selected.hidden}
                    onRange={setRange}
                    onHere={edgeHere}
                  />
                )}
                <div className="sh-play-row">
                  <button className="rv-btn rv-play" onClick={toggle} disabled={!player} title="Space">
                    {playing ? '❚❚ Pause' : '▶ Play'}
                  </button>
                  <button className="rv-step" onClick={playShort} disabled={!span} title="Play the short from its start (R)">
                    ↻ From its start
                  </button>
                  <span className="muted sh-into" ref={intoEl} />
                </div>
                <p className="muted sh-hint">
                  The picture shows the part of the video the short keeps; drag it sideways to choose. Subtitles are drawn
                  in when it is rendered.
                </p>
              </div>
            </div>
            <ShortsSeekBar
              player={player}
              duration={plan.duration}
              shorts={shorts}
              selectedId={selectedId}
              onSeek={seekTo}
              onSelect={(id, t) => select(id, t)}
            />
            <div className="rv-transport">
              <div className="rv-transport-buttons">
                <button className="rv-step" onClick={() => playerRef.current?.stepFrames(-1)} title="One frame back (←)">
                  ◀ Frame
                </button>
                <button className="rv-step" onClick={() => playerRef.current?.stepFrames(1)} title="One frame on (→)">
                  Frame ▶
                </button>
                <button className="rv-btn subtle" onClick={() => void newShort()} disabled={making || !player} title="A 30-second short from the frame on screen">
                  {making ? 'Making it…' : '+ New short at the playhead'}
                </button>
              </div>
              <div className="rv-transport-info">
                <span className="rv-time">
                  <span ref={timeEl} data-testid="time">
                    0:00.00
                  </span>{' '}
                  / {fmtTime(plan.duration, 2)}
                </span>
                <span className="rv-frame muted" ref={frameEl} />
                <span className="muted rv-frame">{fps} fps</span>
              </div>
            </div>
          </section>
        )}

        {hasStage && selected && payload && (
          <ShortDetails
            key={selected.id}
            short={selected}
            total={shownCount}
            spoken={payload.spoken}
            translations={translations}
            languagesKnown={languages != null}
            busy={data.busy}
            error={data.error && data.error.about === selected.id ? data.error.text : null}
            rendering={{
              running: !!run?.running,
              live: renderingId === selected.id ? (run?.live ?? null) : null,
              failure: run?.failed.find((f) => f.id === selected.id)?.error ?? null,
            }}
            quality={quality}
            onQuality={setQuality}
            onChange={(fields) => data.change(selected.id, fields)}
            onRender={() => jobs.renderShorts([selected.id], quality)}
            onStopRender={() => void jobs.stopRendering()}
            onReveal={(path) => void showFile(path)}
            onDelete={remove}
            onDismissError={() => data.setError(null)}
          />
        )}

        <details className="panel rv-keys">
          <summary>Keys</summary>
          <dl>
            {KEYS.map(([k, what]) => (
              <div key={k}>
                <dt>
                  <kbd>{k}</kbd>
                </dt>
                <dd>{what}</dd>
              </div>
            ))}
          </dl>
        </details>
      </div>

      <aside className="panel sh-column" aria-label="Shorts" ref={fitColumn}>
        <div className="sh-column-head">
          <h2>
            Shorts <span className="rv-count">{shorts.length || ''}</span>
          </h2>
          <button className="rv-link" onClick={onOpenReview} title="The shorts follow the edit: fix the cuts in Review">
            Cuts in Review
          </button>
        </div>
        {payload && data.settings && ready && (
          <ProposePanel
            settings={data.settings}
            autoCount={payload.count.auto}
            llm={payload.llm}
            propose={jobs.propose}
            running={jobs.proposeRunning}
            lastJob={payload.propose_job}
            summary={payload.proposal}
            settingsError={data.error?.about === 'settings' ? data.error.text : null}
            onStart={() => void jobs.startProposing()}
            onStop={() => void jobs.stopProposing()}
            onSettings={data.changeSettings}
            onCheckClaude={() => void data.reload(true, true)}
            onDismissError={() => data.setError(null)}
          />
        )}
        <div className="sh-list-scroll">
          {payload && shorts.length === 0 && (
            <p className="sh-empty" data-testid="no-shorts">
              {ready
                ? 'No shorts yet. Press “Find the best moments” to have Claude propose them, or play the video and press “New short at the playhead” to make one by hand.'
                : 'No shorts yet. They can be found once the videos are processed.'}
            </p>
          )}
          <ShortList shorts={shorts} selectedId={selectedId} renderingId={renderingId} onSelect={select} />
        </div>
        {payload && shorts.length > 0 && (
          <RenderAllPanel
            shorts={shorts}
            needing={needing}
            run={run}
            quality={quality}
            folder={payload.folder}
            onQuality={setQuality}
            onRenderAll={() => jobs.renderShorts(needing.map((s) => s.id), quality, true)}
            onStop={() => void jobs.stopRendering()}
            onClear={jobs.clearRun}
            onSelect={(id) => select(id)}
          />
        )}
      </aside>
    </div>
  )
}
