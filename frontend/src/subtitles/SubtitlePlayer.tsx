/** The picture of the finished video with the subtitle burned in as the
 *  export draws it, and a small transport. The edit comes from the server
 *  (`useReviewData`) and plays with the Review screen's `ReviewPlayer`; the
 *  screen gets the player to show a subtitle's moment or hear a word. */
import { useEffect, useRef, useState } from 'react'
import { leavePlayhead, playheadLeft } from '../place'
import { ReviewPlayer, type PictureState } from '../review/player'
import type { Plan } from '../review/planApi'
import { fmtTime } from '../review/timing'
import type { PlanArrival } from '../review/useReviewData'
import type { Cue, Track } from './api'
import { BurnOverlay } from './BurnOverlay'

interface Props {
  /** the video: it starts where it was left, here or in Review, and is left where it is now */
  reelId: string
  arrival: PlanArrival | null
  plan: Plan
  reload: (quiet?: boolean) => Promise<Plan | null>
  frameW: number
  frameH: number
  /** the subtitles drawn on the picture (one language: the export burns one) */
  cues: Cue[]
  tracks: Pick<Track, 'lang' | 'name'>[]
  burnLang: string | null
  onBurnLang: (lang: string) => void
  onPlayer: (p: ReviewPlayer | null) => void
  onPlaying: (playing: boolean) => void
  onStep: (dir: 1 | -1) => void
}

export function SubtitlePlayer(props: Props) {
  const { plan, arrival, frameW, frameH } = props
  const stageRef = useRef<HTMLDivElement>(null)
  const audioRef = useRef<HTMLAudioElement>(null)
  const v0 = useRef<HTMLVideoElement>(null)
  const v1 = useRef<HTMLVideoElement>(null)
  const timeEl = useRef<HTMLSpanElement>(null)
  const [player, setPlayer] = useState<ReviewPlayer | null>(null)
  const [playing, setPlaying] = useState(false)
  const [picture, setPicture] = useState<{ clipId: string | null; state: PictureState }>({ clipId: null, state: 'ok' })
  const [soundProblem, setSoundProblem] = useState<string | null>(null)
  const loaded = useRef<{ seq: number; url: string; tag: string; reel: string } | null>(null)
  const soundRetry = useRef(0)
  const outer = useRef(props)
  outer.current = props

  useEffect(() => {
    const stage = stageRef.current
    const audio = audioRef.current
    const a = v0.current
    const b = v1.current
    if (!stage || !audio || !a || !b) return
    const p = new ReviewPlayer(stage, audio, [a, b], {
      onSoundError: (m) => {
        if (soundRetry.current >= 1) {
          setSoundProblem(`The sound could not be played: ${m}`)
          return
        }
        // once: the edit may have changed meanwhile (the address names it); ask again
        soundRetry.current += 1
        const before = loaded.current?.url
        void outer.current.reload(true).then((fresh) => {
          if (fresh && fresh.sound.url === before) p.reloadSound(false)
          else if (!fresh && loaded.current?.url === before) setSoundProblem(`The sound could not be played: ${m}`)
        })
      },
      onPictureError: () => void outer.current.reload(true),
      onPicture: (clipId, state) => setPicture({ clipId, state }),
      onPlayRefused: (m) => setSoundProblem(`The browser did not start playing: ${m}`),
    })
    const onPlay = () => {
      const now = !audio.paused && !audio.ended
      setPlaying(now)
      outer.current.onPlaying(now)
    }
    const onOk = () => {
      soundRetry.current = 0
      setSoundProblem(null)
    }
    audio.addEventListener('play', onPlay)
    audio.addEventListener('pause', onPlay)
    audio.addEventListener('ended', onPlay)
    audio.addEventListener('canplay', onOk)
    loaded.current = null
    setPlayer(p)
    outer.current.onPlayer(p)
    return () => {
      audio.removeEventListener('play', onPlay)
      audio.removeEventListener('pause', onPlay)
      audio.removeEventListener('ended', onPlay)
      audio.removeEventListener('canplay', onOk)
      if (loaded.current) leavePlayhead(loaded.current.reel, p.time()) // for Review, and for coming back
      p.dispose()
      setPlayer(null)
      outer.current.onPlayer(null)
      outer.current.onPlaying(false)
    }
  }, [])

  // a new edit: continue where it was; the same edit: only the pictures moved
  useEffect(() => {
    const p = player
    if (!p || !arrival || !arrival.plan.pieces.length) return
    const prev = loaded.current
    if (prev?.seq === arrival.seq) return
    const next = arrival.plan
    loaded.current = { seq: arrival.seq, url: next.sound.url, tag: next.tag, reel: outer.current.reelId }
    p.forgetFailures()
    if (prev && prev.url === next.sound.url && prev.tag === next.tag) {
      p.setPictures(next)
      return
    }
    p.load(next, prev ? { play: !p.audio.paused } : { at: playheadLeft(outer.current.reelId) })
  }, [player, arrival])

  useEffect(() => {
    if (!player) return
    return player.subscribe((t) => {
      if (timeEl.current) timeEl.current.textContent = fmtTime(t, 2)
    })
  }, [player])

  const aspect = frameW > 0 && frameH > 0 ? frameW / frameH : 16 / 9
  const clipName = (id: string | null) => plan.clips.find((c) => c.id === id)?.name ?? 'this clip'

  return (
    <section className="panel rv-player st-player" aria-label="Picture">
      <div className="rv-stage-wrap">
        <div
          ref={stageRef}
          className="rv-stage"
          data-testid="stage"
          style={{ aspectRatio: String(aspect), width: `min(100%, calc(var(--st-stage-h) * ${aspect}))` }}
          onClick={() => player?.toggle()}
        >
          <video ref={v0} className="rv-video" muted playsInline />
          <video ref={v1} className="rv-video" muted playsInline />
          {picture.state !== 'ok' && (
            <div className="rv-nopic">
              {picture.state === 'failed'
                ? `The picture of “${clipName(picture.clipId)}” could not be loaded`
                : plan.clips.find((c) => c.id === picture.clipId)?.source_missing
                  ? `No picture: the original of “${clipName(picture.clipId)}” is not connected`
                  : `No picture for “${clipName(picture.clipId)}” yet`}
            </div>
          )}
          <BurnOverlay player={player} cues={props.cues} videoW={frameW} videoH={frameH} />
        </div>
        <audio ref={audioRef} preload="auto" />
      </div>
      {soundProblem && (
        <p className="bad st-note" role="alert">
          {soundProblem}{' '}
          <button
            className="rv-link"
            onClick={() => {
              soundRetry.current = 0
              setSoundProblem(null)
              player?.reloadSound(false)
            }}
          >
            Try again
          </button>
        </p>
      )}
      <div className="rv-transport st-transport">
        <div className="rv-transport-buttons">
          <button className="rv-btn rv-play" onClick={() => player?.toggle()} title="Space plays the selected subtitle">
            {playing ? '❚❚ Pause' : '▶ Play'}
          </button>
          <button className="rv-step" onClick={() => props.onStep(-1)} title="Previous subtitle (↑)">
            ⏮ Subtitle
          </button>
          <button className="rv-step" onClick={() => props.onStep(1)} title="Next subtitle (↓)">
            Subtitle ⏭
          </button>
        </div>
        <div className="rv-transport-info">
          <span className="rv-time">
            <span ref={timeEl} data-testid="time">
              0:00.00
            </span>{' '}
            / {fmtTime(plan.duration, 2)}
          </span>
          {props.tracks.length > 1 && (
            <span className="seg-toggle st-burn-lang" role="group" aria-label="Subtitles on the picture">
              {props.tracks.map((t) => (
                <button
                  key={t.lang}
                  className={props.burnLang === t.lang ? 'active' : ''}
                  aria-pressed={props.burnLang === t.lang}
                  onClick={() => props.onBurnLang(t.lang)}
                >
                  {t.name}
                </button>
              ))}
            </span>
          )}
        </div>
      </div>
    </section>
  )
}
