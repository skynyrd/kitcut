/** The Review screen: the finished video exactly as it will be exported,
 *  its cuts to listen through and fix, the feel of the whole, overlays and
 *  the export. The plan comes from the server (`useReviewData`); the player
 *  (`ReviewPlayer`) plays it; this component only wires them to the controls. */
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import type { ClipSummary, LibraryAsset, Reel } from '../api'
import { LibraryPanel } from '../components/LibraryPanel'
import { historyAction, isTypingTarget } from '../editHistory'
import { cutFilterLeft, leaveCutFilter, leavePlayhead, leaveSelection, playheadLeft, selectionLeft } from '../place'
import { loadChecked, saveChecked, toggled } from './checked'
import { CutFixer } from './CutFixer'
import { CutList } from './CutList'
import { nearestCut, needsCheck, stepCut, steppedPause, toCheckCount, visibleCuts, type CutFilter } from './cuts'
import { ExportPanel } from './ExportPanel'
import { FeelPanel } from './FeelPanel'
import { OverlayInspector } from './OverlayInspector'
import { OverlayLayer } from './OverlayLayer'
import { moveTo, placeAt } from './overlayMath'
import type { Plan, PlanSeam } from './planApi'
import { ReviewPlayer, type PictureState } from './player'
import { SeekBar } from './SeekBar'
import { fmtTime, fpsText, frac } from './timing'
import { useReviewData } from './useReviewData'
import './review.css'

const AUDITION_S = 1.5 // a cut is heard from this long before it to this long after
const NONE: ReadonlySet<string> = new Set()

interface Props {
  reel: Reel
  clips: ClipSummary[]
  /** shown above the library in the side column (the processing panel) */
  side?: ReactNode
  /** put a library asset into the reel as a clip, at source second srcT of clip clipId */
  onInsertAsset: (asset: LibraryAsset, clipId: string | null, srcT: number) => Promise<void>
  onOpenEditor: () => void
}

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

const KEYS: [string, string][] = [
  ['Space', 'play / pause'],
  ['← →', 'one frame'],
  ['⇧← ⇧→', 'one second'],
  ['↑ ↓', 'previous / next cut'],
  ['⇧↑ ⇧↓', 'previous / next cut to check'],
  ['R', 'hear the cut again'],
  ['C', 'mark the cut checked'],
  ['− =', 'pause one frame shorter / longer'],
  ['Home End', 'start / end'],
  ['Esc', 'let go of the selected overlay, then of the cut'],
  ['⌘Z ⇧⌘Z', 'undo / redo'],
]

export function ReviewScreen({ reel, clips, side, onInsertAsset, onOpenEditor }: Props) {
  const data = useReviewData(reel.id)
  const { plan, arrival, status, reload, placeOverlay, changeOverlay, changeSeam, seamAdjust } = data

  const stageRef = useRef<HTMLDivElement>(null)
  const audioRef = useRef<HTMLAudioElement>(null)
  const v0 = useRef<HTMLVideoElement>(null)
  const v1 = useRef<HTMLVideoElement>(null)
  const timeEl = useRef<HTMLSpanElement>(null)
  const frameEl = useRef<HTMLSpanElement>(null)
  const [player, setPlayer] = useState<ReviewPlayer | null>(null)
  const playerRef = useRef<ReviewPlayer | null>(null)
  const [playing, setPlaying] = useState(false)
  const [picture, setPicture] = useState<{ clipId: string | null; state: PictureState }>({ clipId: null, state: 'ok' })
  const [soundProblem, setSoundProblem] = useState<string | null>(null)
  const [notes, setNotes] = useState<string[]>([])
  const [selectedKey, setSelectedKey] = useState<string | null>(() => selectionLeft('review', reel.id))
  const [currentKey, setCurrentKey] = useState<string | null>(null)
  const [playheadClip, setPlayheadClip] = useState('')
  const [filter, setFilter] = useState<CutFilter>(() => cutFilterLeft(reel.id))
  const [checked, setChecked] = useState<Set<string>>(() => loadChecked(reel.id))
  const [selectedOverlay, setSelectedOverlay] = useState<string | null>(null)
  const [inserting, setInserting] = useState(false)

  const planRef = useRef<Plan | null>(plan)
  planRef.current = plan
  const seams = useMemo(() => visibleCuts(plan?.seams ?? [], 'all', NONE), [plan])
  const seamsRef = useRef<PlanSeam[]>(seams)
  seamsRef.current = seams

  const note = useCallback((text: string) => {
    setNotes((n) => (n.includes(text) ? n : [...n.slice(-3), text]))
  }, [])

  // ---- the player ----------------------------------------------------------------------

  const hasStage = !!plan && plan.pieces.length > 0
  const soundRetry = useRef(0)
  const loaded = useRef<{ seq: number; url: string; tag: string; reel: string } | null>(null)
  const reelNow = useRef(reel.id)
  reelNow.current = reel.id
  // the playhead of the video that is loaded, for the next time this screen (or Subtitles) shows it
  const keepPlayhead = useCallback(() => {
    const p = playerRef.current
    if (p && loaded.current) leavePlayhead(loaded.current.reel, p.time())
  }, [])
  // the selected cut, here and for the next time this screen shows the video
  const chooseKey = useCallback((key: string | null) => {
    setSelectedKey(key)
    leaveSelection('review', reelNow.current, key)
  }, [])
  // which cuts the list shows, here and for the next time this screen shows the video
  const chooseFilter = useCallback((f: CutFilter) => {
    setFilter(f)
    leaveCutFilter(reelNow.current, f)
  }, [])
  // a new reel: its own checked cuts, the cut, the list and the place it was left at (first time: its start)
  useEffect(() => {
    setChecked(loadChecked(reel.id))
    setSelectedKey(selectionLeft('review', reel.id))
    setFilter(cutFilterLeft(reel.id))
    setSelectedOverlay(null)
    setNotes([])
    setSoundProblem(null)
    playerRef.current?.pause()
    loaded.current = null
    return keepPlayhead // the screen is left, or shows another video
  }, [reel.id, keepPlayhead])

  const busyNow = useRef(data.busy)
  busyNow.current = data.busy

  const handlers = useRef<{ soundError: (m: string) => void; pictureError: (clipId: string) => void }>({
    soundError: () => {},
    pictureError: () => {},
  })

  useEffect(() => {
    if (!hasStage) return
    const stage = stageRef.current
    const audio = audioRef.current
    const a = v0.current
    const b = v1.current
    if (!stage || !audio || !a || !b) return
    const p = new ReviewPlayer(stage, audio, [a, b], {
      onSoundError: (m) => handlers.current.soundError(m),
      onPictureError: (id) => handlers.current.pictureError(id),
      onPicture: (clipId, state) => setPicture({ clipId, state }),
      onPlayRefused: (m) => setSoundProblem(`The browser did not start playing: ${m}`),
    })
    const onPlay = () => setPlaying(!audio.paused && !audio.ended)
    const onOk = () => {
      soundRetry.current = 0
      setSoundProblem(null)
    }
    audio.addEventListener('play', onPlay)
    audio.addEventListener('pause', onPlay)
    audio.addEventListener('ended', onPlay)
    audio.addEventListener('canplay', onOk)
    playerRef.current = p
    loaded.current = null
    setPlayer(p)
    return () => {
      audio.removeEventListener('play', onPlay)
      audio.removeEventListener('pause', onPlay)
      audio.removeEventListener('ended', onPlay)
      audio.removeEventListener('canplay', onOk)
      keepPlayhead() // (nothing is left to play: when there is again, from here)
      p.dispose()
      playerRef.current = null
      setPlayer(null)
      setPlaying(false)
    }
  }, [hasStage, keepPlayhead])

  // a new plan: play it on from where it was, or hear the changed cut again
  useEffect(() => {
    const p = player
    if (!p || !arrival || !arrival.plan.pieces.length) return
    const prev = loaded.current
    if (prev?.seq === arrival.seq) return
    const next = arrival.plan
    loaded.current = { seq: arrival.seq, url: next.sound.url, tag: next.tag, reel: reelNow.current }
    if (prev && prev.url === next.sound.url && prev.tag === next.tag) {
      // the same edit: only where the pictures are (or the overlays) changed
      p.setPictures(next)
      p.forgetFailures()
      return
    }
    p.forgetFailures()
    if (arrival.replayKey) {
      const s = next.seams.find((x) => x.key === arrival.replayKey)
      if (s) {
        p.load(next, { audition: { from: s.at - AUDITION_S, to: s.at + AUDITION_S } })
        return
      }
    }
    p.load(next, prev ? { play: !p.audio.paused } : { at: playheadLeft(reelNow.current) })
  }, [player, arrival])

  handlers.current.soundError = (m: string) => {
    const p = playerRef.current
    if (!p) return
    if (soundRetry.current >= 1) {
      setSoundProblem(`The sound could not be played: ${m}`)
      return
    }
    // once: the edit may have changed meanwhile (the address names it); ask again
    soundRetry.current += 1
    const before = loaded.current?.url
    void reload(true).then((fresh) => {
      if (fresh && fresh.sound.url === before) p.reloadSound(false)
      // nothing newer: say so, unless a change is on its way (its plan brings a new sound)
      else if (!fresh && !busyNow.current && loaded.current?.url === before) {
        setSoundProblem(`The sound could not be played: ${m}`)
      }
    })
  }
  handlers.current.pictureError = (clipId: string) => {
    const name = planRef.current?.clips.find((c) => c.id === clipId)?.name ?? 'a clip'
    note(`The picture of “${name}” could not be loaded; the sound plays on.`)
    void reload(true) // a preview copy may have been made meanwhile: a new address
  }

  const retrySound = () => {
    soundRetry.current = 0
    setSoundProblem(null)
    playerRef.current?.reloadSound(false)
  }

  // the time, the frame, the clip and the cut at the playhead (direct DOM writes; React only on change)
  useEffect(() => {
    if (!player) return
    let lastClip: string | null = null
    let lastCut: string | null = null
    return player.subscribe((t) => {
      const tl = player.planTiming
      if (!tl) return
      const f = tl.frameAt(t)
      if (timeEl.current) timeEl.current.textContent = fmtTime(t, 2)
      if (frameEl.current) frameEl.current.textContent = `frame ${f + 1} of ${tl.totalFrames}`
      const piece = tl.pieces[tl.pieceAtFrame(f)]
      const clip = piece?.clipId ?? null
      if (clip !== lastClip) {
        lastClip = clip
        setPlayheadClip(planRef.current?.clips.find((c) => c.id === clip)?.name ?? '')
      }
      const list = seamsRef.current
      const i = nearestCut(list, t)
      const key = i >= 0 ? list[i].key : null
      if (key !== lastCut) {
        lastCut = key
        setCurrentKey(key)
      }
    })
  }, [player])

  // ---- cuts ------------------------------------------------------------------------------

  const keyIndex = useMemo(() => new Map(seams.map((s, i) => [s.key, i])), [seams])
  const shownCuts = useMemo(() => visibleCuts(seams, filter, checked), [seams, filter, checked])
  const toCheck = useMemo(() => toCheckCount(seams, checked), [seams, checked])
  const selected = selectedKey != null ? (seams[keyIndex.get(selectedKey) ?? -1] ?? null) : null

  // a cut that is gone from the plan is no longer selected
  useEffect(() => {
    if (selectedKey && plan && !keyIndex.has(selectedKey)) chooseKey(null)
  }, [plan, keyIndex, selectedKey, chooseKey])

  const hear = useCallback((s: PlanSeam) => {
    playerRef.current?.audition(s.at - AUDITION_S, s.at + AUDITION_S)
  }, [])

  const selectCut = useCallback(
    (key: string) => {
      chooseKey(key)
      const s = seamsRef.current.find((x) => x.key === key)
      if (s) hear(s)
    },
    [hear, chooseKey],
  )

  const toggleChecked = useCallback(
    (key: string) => {
      setChecked((c) => {
        const next = toggled(c, key)
        saveChecked(reel.id, next)
        return next
      })
    },
    [reel.id],
  )

  const numberOf = useCallback((key: string) => (keyIndex.get(key) ?? -1) + 1, [keyIndex])
  const clipName = useCallback(
    (id: string) => `“${planRef.current?.clips.find((c) => c.id === id)?.name ?? 'a clip'}”`,
    [],
  )

  const step = useCallback(
    (dir: 1 | -1, onlyToCheck: boolean) => {
      const list = seamsRef.current
      const p = playerRef.current
      if (!list.length || !p) return
      const from = selectedKey != null ? (keyIndex.get(selectedKey) ?? null) : null
      const i = stepCut(list, from, p.time(), dir, onlyToCheck ? (s) => needsCheck(s, checked) : undefined)
      if (i >= 0) selectCut(list[i].key)
    },
    [selectedKey, keyIndex, checked, selectCut],
  )

  const replay = useCallback(() => {
    const s = selected ?? (currentKey ? seamsRef.current.find((x) => x.key === currentKey) : null)
    if (s) {
      if (!selected) chooseKey(s.key)
      hear(s)
    }
  }, [selected, currentKey, hear, chooseKey])

  // one frame shorter / longer than the pause the cut has (as the fixer's buttons)
  const nudgePause = useCallback(
    (dir: 1 | -1) => {
      if (!selected) return
      const frameS = player?.planTiming?.frameS ?? 1 / 30
      changeSeam(selected.key, { pause: steppedPause(selected, seamAdjust(selected.key), frameS, dir) }, 'change the pause')
    },
    [selected, seamAdjust, changeSeam, player],
  )

  // ---- overlays ----------------------------------------------------------------------------

  const timing = player?.planTiming ?? null
  const overlay = selectedOverlay ? (data.overlays.find((o) => o.id === selectedOverlay) ?? null) : null

  useEffect(() => {
    if (data.newOverlayId) setSelectedOverlay(data.newOverlayId)
  }, [data.newOverlayId])

  const onOverlay = useCallback(
    (asset: LibraryAsset) => {
      const p = playerRef.current
      const tl = p?.planTiming
      if (!p || !tl || !tl.pieces.length) {
        note('There is no video to put it on yet.')
        return
      }
      const place = placeAt(tl, p.time())
      if (!place) return
      placeOverlay({ asset_id: asset.id, ...place })
    },
    [placeOverlay, note],
  )

  const onInsert = useCallback(
    (asset: LibraryAsset) => {
      const p = playerRef.current
      const tl = p?.planTiming
      const place = p && tl ? placeAt(tl, p.time()) : null
      setInserting(true)
      onInsertAsset(asset, place?.clip_id ?? null, place?.at ?? 0)
        .then(() => reload(true))
        .catch((e: unknown) => note(message(e)))
        .finally(() => setInserting(false))
    },
    [onInsertAsset, reload, note],
  )

  const moveOverlayTo = useCallback(
    (id: string, t: number) => {
      const tl = playerRef.current?.planTiming
      if (!tl) return
      const place = moveTo(tl, t)
      if (place) changeOverlay(id, place, 'move the overlay in time')
    },
    [changeOverlay],
  )

  const library = useMemo(() => <LibraryPanel onInsert={onInsert} onOverlay={onOverlay} />, [onInsert, onOverlay])

  // ---- keys ------------------------------------------------------------------------------------

  const keyActions = useRef<(e: KeyboardEvent) => void>(() => {})
  keyActions.current = (e: KeyboardEvent) => {
    const action = historyAction(e)
    if (action) {
      if (isTypingTarget(document.activeElement)) return
      e.preventDefault()
      if (action === 'undo') data.undo()
      else data.redo()
      return
    }
    if (e.metaKey || e.ctrlKey || e.altKey) return
    const ae = document.activeElement as HTMLElement | null
    if (isTypingTarget(ae)) return
    const onSlider = ae?.tagName === 'INPUT' && (ae as HTMLInputElement).type === 'range'
    const p = playerRef.current
    if (!p) return
    switch (e.key) {
      case ' ':
        e.preventDefault()
        if (ae && ae !== document.body && ae.tagName === 'BUTTON') ae.blur()
        p.toggle()
        return
      case 'ArrowLeft':
      case 'ArrowRight': {
        if (onSlider) return
        e.preventDefault()
        const dir = e.key === 'ArrowRight' ? 1 : -1
        if (e.shiftKey) p.seek(p.time() + dir)
        else p.stepFrames(dir)
        return
      }
      case 'ArrowUp':
      case 'ArrowDown':
        if (onSlider) return
        e.preventDefault()
        step(e.key === 'ArrowDown' ? 1 : -1, e.shiftKey)
        return
      case 'Home':
        e.preventDefault()
        p.seek(0)
        return
      case 'End':
        e.preventDefault()
        p.seek(p.duration)
        return
      case 'Escape':
        // first the overlay, then the cut: its fixer closes, the list keeps its place
        if (overlay) setSelectedOverlay(null)
        else if (selectedKey) chooseKey(null)
        return
    }
    if (e.repeat) return
    switch (e.key.toLowerCase()) {
      case 'r':
        e.preventDefault()
        replay()
        return
      case 'c':
        if (selected) {
          e.preventDefault()
          toggleChecked(selected.key)
        }
        return
      case '-':
      case '_':
        e.preventDefault()
        nudgePause(-1)
        return
      case '=':
      case '+':
        e.preventDefault()
        nudgePause(1)
        return
    }
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => keyActions.current(e)
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // ---- what to show ----------------------------------------------------------------------------

  const frameAspect = useMemo(() => {
    const first = plan?.pieces[0]?.clip_id
    const c = clips.find((x) => x.id === first) ?? clips.find((x) => x.width && x.height)
    return c?.width && c?.height ? c.width / c.height : 16 / 9
  }, [plan, clips])

  const clipNameOf = (id: string | null) => plan?.clips.find((c) => c.id === id)?.name ?? 'this clip'
  const missing = plan?.clips.filter((c) => c.source_missing) ?? []
  const hiddenOverlays = data.overlays.filter((o) => o.hidden)
  const noPicture = plan?.clips.filter((c) => !c.picture && !c.source_missing && c.pieces > 0) ?? []

  let body: ReactNode
  if (status === 'loading' && !plan) {
    body = <section className="panel muted rv-state">Loading the edit…</section>
  } else if (status === 'failed' && !plan) {
    body = (
      <section className="panel rv-state">
        <p className="bad">The edit could not be loaded: {data.problem}</p>
        <button className="rv-btn" onClick={() => void data.reload()}>
          Try again
        </button>
      </section>
    )
  } else if (!plan || !plan.pieces.length) {
    const waiting = plan?.skipped.filter((s) => s.reason === 'not processed yet').length ?? 0
    body = (
      <section className="panel rv-state">
        <h2>Nothing to review yet</h2>
        <p>
          {data.problem ??
            (waiting
              ? `${waiting} ${waiting === 1 ? 'clip is' : 'clips are'} not processed yet.`
              : clips.length
                ? 'Everything in this video is cut.'
                : 'This video has no clips.')}
        </p>
        <p className="muted">
          Add videos and process them (transcribe) in Edit; the finished video shows up here as soon as a clip is ready.
        </p>
        <button className="rv-btn" onClick={onOpenEditor}>
          Go to Edit
        </button>
      </section>
    )
  }

  const fps = plan ? fpsText(frac(plan.frame)) : ''
  const settings = data.settings

  return (
    <div className="rv-layout">
      <aside className="reel-sidebar rv-side">
        {side}
        {library}
        {inserting && <p className="muted">Putting it into the video…</p>}
      </aside>

      <div className="rv-main">
        {data.error && (
          <p className="bad error-box rv-banner" role="alert">
            {data.error}{' '}
            <button className="rv-link" onClick={() => data.setError(null)}>
              OK
            </button>
          </p>
        )}
        {soundProblem && (
          <p className="bad error-box rv-banner" role="alert">
            {soundProblem}{' '}
            <button className="rv-link" onClick={retrySound}>
              Try again
            </button>
          </p>
        )}
        {notes.map((n) => (
          <p key={n} className="rv-banner rv-note">
            {n}{' '}
            <button className="rv-link" onClick={() => setNotes((all) => all.filter((x) => x !== n))}>
              OK
            </button>
          </p>
        ))}
        {plan && plan.skipped.length > 0 && (
          <div className="rv-banner rv-note" data-testid="skipped">
            Left out of the video:{' '}
            {plan.skipped.map((s, i) => (
              <span key={s.clip_id}>
                {i > 0 && '; '}“{s.name}” ({s.reason})
              </span>
            ))}
            .
          </div>
        )}
        {plan && plan.sound.quality === 'draft' && (
          <p className="rv-banner rv-warn-box">
            Draft sound: an original is not connected, so this is a lower-quality stand-in. Connect the drive to hear
            (and export) the real sound.
          </p>
        )}
        {missing.length > 0 && (
          <p className="rv-banner rv-warn-box">
            Originals not connected: {missing.map((c) => `“${c.name}”`).join(', ')}.{' '}
            {missing.some((c) => !c.picture) ? 'Clips without a preview copy show no picture.' : 'Their preview copies are shown.'}
          </p>
        )}
        {hiddenOverlays.length > 0 && (
          <p className="rv-banner rv-note">
            {hiddenOverlays.length === 1 ? 'An overlay is' : `${hiddenOverlays.length} overlays are`} not shown:{' '}
            {hiddenOverlays.map((o, i) => (
              <span key={o.id}>
                {i > 0 && '; '}“{o.asset?.name ?? 'missing'}” ({o.hidden}){' '}
                <button className="rv-link" onClick={() => setSelectedOverlay(o.id)}>
                  Select
                </button>
              </span>
            ))}
          </p>
        )}
        {noPicture.length > 0 && (
          <p className="rv-banner rv-note">No picture yet for {noPicture.map((c) => `“${c.name}”`).join(', ')}.</p>
        )}

        {body}

        {hasStage && plan && (
          <>
            <section className="panel rv-player">
              <div className="rv-stage-wrap">
                <div
                  ref={stageRef}
                  className="rv-stage"
                  data-testid="stage"
                  style={{ aspectRatio: String(frameAspect), width: `min(100%, calc(var(--rv-stage-h) * ${frameAspect}))` }}
                  onClick={() => playerRef.current?.toggle()}
                >
                  <video ref={v0} className="rv-video" muted playsInline />
                  <video ref={v1} className="rv-video" muted playsInline />
                  {picture.state !== 'ok' && (
                    <div className="rv-nopic">
                      {picture.state === 'failed'
                        ? `The picture of “${clipNameOf(picture.clipId)}” could not be loaded`
                        : plan.clips.find((c) => c.id === picture.clipId)?.source_missing
                          ? `No picture: the original of “${clipNameOf(picture.clipId)}” is not connected`
                          : `No picture for “${clipNameOf(picture.clipId)}” yet`}
                    </div>
                  )}
                  <OverlayLayer
                    player={player}
                    overlays={data.overlays}
                    selectedId={selectedOverlay}
                    frameAspect={frameAspect}
                    onSelect={setSelectedOverlay}
                    onChange={(id, fields, label) => data.changeOverlay(id, fields, label)}
                    onMediaError={(name) => note(`The overlay “${name}” could not be loaded.`)}
                  />
                </div>
                <audio ref={audioRef} preload="auto" />
              </div>
              <SeekBar
                player={player}
                duration={plan.duration}
                seams={seams}
                checked={checked}
                selectedKey={selectedKey}
                overlays={data.overlays}
                selectedOverlay={selectedOverlay}
                onSeek={(t) => playerRef.current?.seek(t)}
                onSelectOverlay={setSelectedOverlay}
                onMoveOverlay={moveOverlayTo}
              />
              <div className="rv-transport">
                <div className="rv-transport-buttons">
                  <button className="rv-btn rv-play" onClick={() => playerRef.current?.toggle()} title="Space">
                    {playing ? '❚❚ Pause' : '▶ Play'}
                  </button>
                  <button className="rv-step" onClick={() => step(-1, false)} title="Previous cut (↑)">
                    ⏮ Cut
                  </button>
                  <button className="rv-step" onClick={() => step(1, false)} title="Next cut (↓)">
                    Cut ⏭
                  </button>
                  <button className="rv-step" onClick={() => step(-1, true)} title="Previous cut to check (⇧↑)" disabled={!toCheck}>
                    ⏮ Check
                  </button>
                  <button className="rv-step" onClick={() => step(1, true)} title="Next cut to check (⇧↓)" disabled={!toCheck}>
                    Check ⏭
                  </button>
                  <button className="rv-step" onClick={replay} title="Hear the cut again (R)" disabled={!seams.length}>
                    ↻ Replay
                  </button>
                  <button className="rv-step" onClick={() => playerRef.current?.stepFrames(-1)} title="One frame back (←)">
                    ◀ Frame
                  </button>
                  <button className="rv-step" onClick={() => playerRef.current?.stepFrames(1)} title="One frame on (→)">
                    Frame ▶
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
                  <span className="rv-clip" title="Clip at the playhead">
                    {playheadClip} <span className="muted">· {fps} fps</span>
                  </span>
                </div>
              </div>
            </section>

            {overlay && (
              <OverlayInspector
                overlay={overlay}
                frameS={timing?.frameS ?? 1 / 30}
                busy={data.busy}
                onChange={(fields, label) => data.changeOverlay(overlay.id, fields, label)}
                onMoveTo={(t) => moveOverlayTo(overlay.id, t)}
                onStartAtPlayhead={() => moveOverlayTo(overlay.id, playerRef.current?.time() ?? 0)}
                onPlayIt={() => {
                  if (overlay.out_start == null) return
                  const p = playerRef.current
                  p?.audition(overlay.out_start, Math.min(overlay.out_end ?? p.duration, overlay.out_start + 30))
                }}
                onDelete={() => {
                  data.removeOverlay(overlay.id)
                  setSelectedOverlay(null)
                }}
                onClose={() => setSelectedOverlay(null)}
              />
            )}

            {selected && settings ? (
              <CutFixer
                reelId={reel.id}
                seam={selected}
                n={numberOf(selected.key)}
                total={seams.length}
                adjust={data.seamAdjust(selected.key)}
                frameS={timing?.frameS ?? 1 / 30}
                wholeBreaths={settings.breaths}
                clipName={clipName}
                checked={checked.has(selected.key)}
                busy={data.busy}
                onChange={(change, label) => data.changeSeam(selected.key, change, label)}
                onReplay={() => hear(selected)}
                onToggleChecked={() => toggleChecked(selected.key)}
              />
            ) : (
              <section className="panel muted rv-fix-empty">
                Select a cut in the list (or press ↓) to hear it and fix it.
              </section>
            )}
          </>
        )}

        {plan && settings && plan.pieces.length > 0 && (
          <FeelPanel
            settings={settings}
            stats={plan.stats}
            duration={plan.duration}
            toCheck={toCheck}
            busy={data.busy}
            onChange={data.changeSettings}
          />
        )}

        {plan && (
          <ExportPanel
            reelId={reel.id}
            planTag={plan.tag}
            blocked={plan.pieces.length ? null : 'There is nothing to export yet.'}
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

      {hasStage && plan && (
        <CutList
          cuts={shownCuts}
          total={seams.length}
          toCheck={toCheck}
          filter={filter}
          onFilter={chooseFilter}
          checked={checked}
          selectedKey={selectedKey}
          currentKey={currentKey}
          numberOf={numberOf}
          clipName={clipName}
          onSelect={selectCut}
          onToggleChecked={toggleChecked}
        />
      )}
    </div>
  )
}
