import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type SyntheticEvent,
} from 'react'
import {
  addReelVideos,
  buildReelProxies,
  cancelJob,
  createReel,
  deleteReel,
  editWordText,
  fcpxmlUrl,
  getCuts,
  getHealth,
  getProject,
  getReel,
  getReelTimeline,
  getReelTranscript,
  insertReelAsset,
  listReels,
  mergeClips,
  removeReelVideo,
  renameReel,
  reorderReel,
  replaceCuts,
  resetCuts,
  resetReelCuts,
  resetTranscription,
  setHiddenWords,
  setJunctionTransition,
  setRemovedWords,
  splitClip,
  startTranscribe,
  updateCutParams,
  updateReelCutParams,
  proxyUrl,
  watchJob,
  type ClipSummary,
  type CutParams,
  type CutRegion,
  type CutStats,
  type Health,
  type LibraryAsset,
  type Project,
  type Reel,
  type ReelDetail,
  type ReelFromFolderResult,
  type ReelTimeline as ReelTimelineData,
  type ReelTranscript as ReelTranscriptData,
} from './api'
import { FolderImportDialog } from './components/FolderImportDialog'
import { LibraryPanel } from './components/LibraryPanel'
import { ProcessingPanel } from './components/ProcessingPanel'
import { ReelSidebar } from './components/ReelSidebar'
import { ReelSwitcher } from './components/ReelSwitcher'
import { ReelTimeline } from './components/ReelTimeline'
import { ReelTranscript } from './components/ReelTranscript'
import { SilenceControls } from './components/SilenceControls'
import { EditHistory, historyAction, isTypingTarget } from './editHistory'
import { useMediaRef } from './media'
import { resetStep, serverApi, settingsStep, type SettingsStep } from './cutSettings'
import { busyClipIds, isRunning, NO_SOUND_LABEL, noSoundHint, stageTextById } from './processing'
import { startReel } from './startReel'
import { useReelProcessing, type ReelProcessing } from './useReelProcessing'
import { ReviewScreen } from './review/ReviewScreen'
import { SubtitlesScreen } from './subtitles/SubtitlesScreen'
import { SUBTITLES_READY } from './subtitles/ready'
import { ShortsScreen } from './shorts/ShortsScreen'
import { SHORTS_READY } from './shorts/ready'
import { ThemeToggle } from './components/ThemeToggle'
import './App.css'

const MODELS = ['tiny', 'base', 'small', 'medium', 'large-v3', 'large-v3-turbo']
const REEL_KEY = 'kitcut.reelId'
const LANGUAGE_KEY = 'kitcut.language'
const LANGUAGES = ['auto', 'tr', 'en']
const VIEW_KEY = 'kitcut.view'
type View = 'edit' | 'subtitles' | 'review' | 'shorts'
// in the order of the work: cut by text, check the text, watch the finished video, cut the shorts
const VIEWS: { id: View; label: string }[] = [
  { id: 'edit', label: 'Edit' },
  ...(SUBTITLES_READY ? [{ id: 'subtitles' as const, label: 'Subtitles' }] : []),
  { id: 'review', label: 'Review' },
  ...(SHORTS_READY ? [{ id: 'shorts' as const, label: 'Shorts' }] : []),
]

function storedView(): View {
  try {
    const stored = localStorage.getItem(VIEW_KEY)
    return VIEWS.find((v) => v.id === stored)?.id ?? 'edit'
  } catch {
    return 'edit'
  }
}

function storedLanguage(): string {
  try {
    const value = localStorage.getItem(LANGUAGE_KEY)
    return value && LANGUAGES.includes(value) ? value : 'auto'
  } catch {
    return 'auto'
  }
}
const PAGE_SIZE = 5 // clips per timeline page

function App() {
  const [health, setHealth] = useState<Health | null>(null)
  // the classic editor, or the Review screen of the finished video (remembered per browser)
  const [view, setView] = useState<View>(storedView)
  const viewRef = useRef(view)
  viewRef.current = view

  // reel state
  const [reel, setReel] = useState<Reel | null>(null)
  const [reels, setReels] = useState<Reel[]>([]) // all projects, for the switcher
  const [clips, setClips] = useState<ClipSummary[]>([])
  const [activeId, setActiveId] = useState<string | null>(null)
  const [busyIds, setBusyIds] = useState<string[]>([])
  const [timeline, setTimeline] = useState<ReelTimelineData | null>(null)
  const [globalTime, setGlobalTime] = useState(0)
  const [audioRev, setAudioRev] = useState(0) // bumped when the reel audio changes
  const [currentPage, setCurrentPage] = useState(0)

  // active-clip editing state
  const [project, setProject] = useState<Project | null>(null)
  const [model, setModel] = useState('large-v3-turbo')
  // the recognition language is remembered across visits: one person's videos
  // are mostly in one language, and guessing it per clip can go wrong on a
  // clip that starts with silence or music
  const [language, setLanguageState] = useState(() => storedLanguage())
  const setLanguage = useCallback((value: string) => {
    setLanguageState(value)
    try {
      localStorage.setItem(LANGUAGE_KEY, value)
    } catch {
      /* private mode: just not remembered */
    }
  }, [])
  const [progress, setProgress] = useState(0)
  const [progressMsg, setProgressMsg] = useState('')
  const [error, setError] = useState<string | null>(null)

  const [cutParams, setCutParams] = useState<CutParams | null>(null)
  const [kept, setKept] = useState<[number, number][]>([])
  const [stats, setStats] = useState<CutStats | null>(null)
  const [cutBusy, setCutBusy] = useState(false)
  const [scope, setScope] = useState<'all' | 'clip'>('all')
  const [preview, setPreview] = useState(true)
  const [subs, setSubs] = useState(true)
  const [currentTime, setCurrentTime] = useState(0)
  // phase 19: reel-wide transcript (the only transcript editor)
  const [reelTranscript, setReelTranscript] = useState<ReelTranscriptData | null>(null)
  // ONE undo/redo history for the whole editor: the transcript and the timeline
  // both record into it; the ⌘Z handler below is the only one
  const [history] = useState(() => new EditHistory(100, (e) => setError(String(e))))

  const paramTimer = useRef<number | null>(null)
  // the settings change waiting out its debounce, and the history step of the
  // latest one with the pointer/key gesture it came from (a drag that pauses
  // extends that step instead of adding one per pause)
  const pendingParams = useRef<{
    next: CutParams
    scope: 'all' | 'clip'
    reelId: string
    clipId: string | null
  } | null>(null)
  const settingsGesture = useRef(0)
  const openSettings = useRef<{
    step: SettingsStep
    gesture: number
    scope: 'all' | 'clip'
    clipId: string | null
  } | null>(null)
  // per-clip debounce timers: a single cross-clip cut commits several clips in one
  // tick, so one shared timer would let each call cancel the previous clip's save.
  // `done` settles once the clip's latest requested list is saved.
  const cutTimers = useRef<Map<string, { timer: number; done: Promise<void>; resolve: () => void }>>(
    new Map(),
  )
  // bumped on any clip-membership change (add/remove/reorder) so the background
  // proxy poll can discard a getReel result that raced with the mutation
  const clipMutation = useRef(0)
  const scrubTimer = useRef<number | null>(null)
  const editLoadTimer = useRef<number | null>(null)
  const pendingScrubTimeRef = useRef<number | null>(null)
  const videoRef = useRef<HTMLVideoElement | null>(null)
  // a player that leaves the page (another clip, another screen) lets go of its download
  const setVideo = useMediaRef(videoRef)
  const removesRef = useRef<[number, number][]>([])
  const previewRef = useRef(preview)
  previewRef.current = preview
  const transcribeAllAbortRef = useRef(false)
  const currentJobIdRef = useRef<string | null>(null)

  // refs to read latest values inside async job/video callbacks — and inside
  // the useCallback'd handlers below (stable identities keep the React.memo on
  // the big children holding; phase 22.4)
  const reelRef = useRef(reel)
  reelRef.current = reel
  const activeIdRef = useRef(activeId)
  activeIdRef.current = activeId
  const modelRef = useRef(model)
  modelRef.current = model
  const languageRef = useRef(language)
  languageRef.current = language
  const timelineRef = useRef(timeline)
  timelineRef.current = timeline
  const clipsRef = useRef(clips)
  clipsRef.current = clips
  const busyIdsRef = useRef(busyIds)
  busyIdsRef.current = busyIds
  const scopeRef = useRef(scope)
  scopeRef.current = scope
  const projectRef = useRef(project)
  projectRef.current = project
  const pendingSeekRef = useRef<number | null>(null)
  const pendingPlayRef = useRef(false)

  // ---- Pagination: a "page" is a 5-clip window over the reel. The timeline +
  // waveform render only the current page (performance); export still combines
  // every clip. Offsets are rebased so the page's first clip sits at t=0. ----
  const tlClips = timeline?.clips ?? []
  const pageCount = Math.max(1, Math.ceil(tlClips.length / PAGE_SIZE))
  const page = Math.min(currentPage, pageCount - 1)
  // Memoized so the timeline's region effect (which depends on `clips`) only
  // rebuilds when the page actually changes — NOT on every playback/scrub render.
  const pageClips = useMemo(() => {
    const all = timeline?.clips ?? []
    const base = all[page * PAGE_SIZE]?.offset ?? 0
    return all
      .slice(page * PAGE_SIZE, page * PAGE_SIZE + PAGE_SIZE)
      .map((c) => ({ ...c, offset: c.offset - base }))
  }, [timeline, page])
  const pageClipIds = useMemo(() => pageClips.map((c) => c.id), [pageClips])
  const pageClipsRef = useRef(pageClips)
  pageClipsRef.current = pageClips
  const tlClipsRef = useRef(tlClips)
  tlClipsRef.current = tlClips
  const pageRef = useRef(page)
  pageRef.current = page

  // remove spans (complement of kept) drive preview-skip within the active clip.
  // Empty while the loaded editing state isn't for the active clip yet (during
  // timeline navigation) so we never skip using another clip's cuts.
  removesRef.current = (() => {
    if (!project || project.id !== activeId) return []
    const dur = project.duration ?? 0
    const out: [number, number][] = []
    let cursor = 0
    for (const [s, e] of kept) {
      if (s > cursor) out.push([cursor, s])
      cursor = Math.max(cursor, e)
    }
    if (dur && cursor < dur) out.push([cursor, dur])
    return out
  })()

  // video (source) time + this bias = page time; accounts for the active clip's
  // trim window (its offset marks src_in, not source 0). 0 when the active clip
  // isn't on the current page.
  function activeBias(): number {
    const c = pageClipsRef.current.find((x) => x.id === activeIdRef.current)
    return c ? c.offset - (c.src_in ?? 0) : 0
  }

  async function refreshTimeline() {
    const r = reelRef.current
    if (!r) return
    try {
      setTimeline(await getReelTimeline(r.id))
    } catch {
      /* timeline overlay is best-effort */
    }
  }

  // refetch the reel-wide transcript after edits that don't change the timeline
  // (text edits, remove-text-only); cut edits refetch via the timeline effect
  async function refreshTranscript() {
    const r = reelRef.current
    if (!r) return
    try {
      setReelTranscript(await getReelTranscript(r.id))
    } catch {
      /* best-effort */
    }
  }

  // Open a reel: swap in its clips/timeline/player and persist it as the active
  // project. Shared by bootstrap, the switcher, and post-create/-delete flows.
  async function openReel(detail: ReelDetail) {
    flushParams() // a slider change still in its debounce belongs to the previous project
    history.clear() // entries point at the previous project's clips
    setReel(detail.reel)
    setClips(detail.clips)
    reelRef.current = detail.reel
    localStorage.setItem(REEL_KEY, detail.reel.id)
    clipMutation.current += 1 // drop any in-flight proxy poll from the previous reel
    void buildReelProxies(detail.reel.id).catch(() => {}) // backfill any missing proxies
    await refreshTimeline()
    if (detail.clips.length) {
      // restore the page the user left by selecting that page's first clip
      const savedPage = Number(localStorage.getItem(`kitcut.page.${detail.reel.id}`)) || 0
      const startIdx = Math.min(savedPage * PAGE_SIZE, detail.clips.length - 1)
      goToClip(detail.clips[startIdx].id, 0)
    } else {
      setCurrentPage(0)
      setActiveId(null)
      activeIdRef.current = null
      setProject(null)
    }
  }

  async function refreshReels() {
    try {
      setReels(await listReels())
    } catch {
      /* best-effort: the switcher just shows the last-known list */
    }
  }

  async function switchReel(id: string) {
    if (id === reelRef.current?.id) return
    try {
      await openReel(await getReel(id))
    } catch (e) {
      setError(String(e))
    }
  }

  async function newProject(name: string) {
    try {
      await openReel(await createReel(name.trim() || undefined))
      await refreshReels()
    } catch (e) {
      setError(String(e))
    }
  }

  async function renameProject(id: string, name: string) {
    try {
      const detail = await renameReel(id, name)
      if (id === reelRef.current?.id) {
        setReel(detail.reel)
        reelRef.current = detail.reel
      }
      await refreshReels()
    } catch (e) {
      setError(String(e))
    }
  }

  async function removeProject(id: string) {
    try {
      await deleteReel(id)
      const rest = await listReels()
      setReels(rest)
      if (id === reelRef.current?.id) {
        // deleted the open project → land on another, or a fresh empty one
        await openReel(rest.length ? await getReel(rest[0].id) : await createReel())
        if (!rest.length) await refreshReels()
      }
    } catch (e) {
      setError(String(e))
    }
  }

  // bootstrap: health + the reel to start with
  useEffect(() => {
    getHealth()
      .then((h) => {
        setHealth(h)
        if (MODELS.includes(h.default_model)) setModel(h.default_model) // server's pick for this machine
      })
      .catch(() => setHealth(null))
    ;(async () => {
      try {
        await openReel(await startReel(localStorage.getItem(REEL_KEY), { getReel, listReels, createReel }))
        await refreshReels()
      } catch (e) {
        setError(String(e))
      }
    })()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Spacebar toggles play/pause anywhere (except while typing in a field)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== 'Space' && e.key !== ' ') return
      if (viewRef.current !== 'edit') return // the Review screen has its own keys
      const ae = document.activeElement as HTMLElement | null
      if (
        ae &&
        (ae.tagName === 'INPUT' ||
          ae.tagName === 'TEXTAREA' ||
          ae.tagName === 'SELECT' ||
          ae.isContentEditable)
      )
        return
      const v = videoRef.current
      if (!v) return
      e.preventDefault()
      if (v.paused) void v.play()
      else v.pause()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // ⌘Z / ⇧⌘Z (and ⌘Y): undo/redo the most recent edit, whichever panel made it
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const action = historyAction(e)
      if (!action || isTypingTarget(document.activeElement)) return
      if (viewRef.current !== 'edit') return // the Review screen has its own history
      e.preventDefault()
      flushParams() // a settings change still in its debounce becomes the latest step
      void (action === 'undo' ? history.undo() : history.redo())
    }
    // every press starts a new settings gesture (see flushParams)
    const nextGesture = () => (settingsGesture.current += 1)
    window.addEventListener('keydown', onKey)
    window.addEventListener('keydown', nextGesture, true)
    window.addEventListener('pointerdown', nextGesture, true)
    return () => {
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('keydown', nextGesture, true)
      window.removeEventListener('pointerdown', nextGesture, true)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [history])

  // The active clip's playback proxy may still be building. Drive the player off
  // the proxy URL (which falls back to the original) and track readiness so we can
  // upgrade original→proxy the moment it lands.
  const activeClip = clips.find((c) => c.id === activeId)
  const proxyReady = !!(activeClip?.proxy_ready ?? project?.proxy_ready)
  const activeProxyReadyRef = useRef(proxyReady)
  activeProxyReadyRef.current = proxyReady

  // Poll while any video clip is still optimizing; stop once all proxies exist.
  // (audio-only clips have no video to proxy, so they never count as pending)
  const anyProxyPending = clips.some((c) => c.width != null && !c.proxy_ready)
  useEffect(() => {
    if (!anyProxyPending) return
    let stop = false
    let lastPending = Infinity
    let noProgress = 0
    let timer = 0
    const tick = async () => {
      if (stop) return
      try {
        const r = reelRef.current
        if (r) {
          const gen = clipMutation.current
          const detail = await getReel(r.id)
          // a delete/reorder/add landed while this fetch was in flight → its
          // clip list is now stale; drop it so we don't resurrect a removed clip
          if (stop || gen !== clipMutation.current) return
          const active = detail.clips.find((c) => c.id === activeIdRef.current)
          // preserve playhead + play state across the original→proxy upgrade remount
          if (
            active?.proxy_ready &&
            activeProxyReadyRef.current === false &&
            videoRef.current
          ) {
            pendingSeekRef.current = videoRef.current.currentTime
            pendingPlayRef.current = !videoRef.current.paused
          }
          const pending = detail.clips.filter((c) => c.width != null && !c.proxy_ready).length
          noProgress = pending < lastPending ? 0 : noProgress + 1
          lastPending = pending
          setClips(detail.clips)
          if (pending === 0) return // all built; effect tears down via anyProxyPending
        }
      } catch {
        /* best-effort: a failed proxy just keeps the original */
      }
      // keep polling unless builds stall (no completions for ~20 ticks / ~50s)
      if (!stop && noProgress < 20) timer = window.setTimeout(tick, 2500)
    }
    timer = window.setTimeout(tick, 2500)
    return () => {
      stop = true
      clearTimeout(timer)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [anyProxyPending])

  // follow the active clip: bring its page into view whenever activeId changes
  // (click, sidebar jump, playback crossing a boundary). A *manual* page switch
  // leaves activeId untouched, so it never auto-selects a clip.
  useEffect(() => {
    if (!activeId) return
    const idx = tlClipsRef.current.findIndex((c) => c.id === activeId)
    if (idx >= 0) setCurrentPage(Math.floor(idx / PAGE_SIZE))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeId])

  // clamp the page if clips were removed, and persist it per reel
  useEffect(() => {
    setCurrentPage((p) => Math.min(p, pageCount - 1))
  }, [pageCount])
  useEffect(() => {
    if (reel) localStorage.setItem(`kitcut.page.${reel.id}`, String(currentPage))
  }, [currentPage, reel])

  // keep the playhead correct when offsets change (reorder), clip switches, or
  // the page changes (offsets rebase to the new page)
  useEffect(() => {
    setGlobalTime(activeBias() + (videoRef.current?.currentTime ?? 0))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [timeline, activeId, currentPage])

  // Load a clip's heavy editing state (transcript + cuts). Guarded so results for
  // a clip you've already scrubbed past are dropped. Project and kept land in the
  // same render: a render with the new project but the previous clip's kept would
  // make the preview skip the wrong spans of the clip that's playing.
  async function loadEditingState(id: string) {
    try {
      const [p, payload] = await Promise.all([getProject(id), getCuts(id)])
      if (id !== activeIdRef.current) return
      setProject(p)
      setCutParams(payload.cut_params)
      setKept(payload.kept)
      setStats(payload.stats)
    } catch (e) {
      setError(String(e))
    }
  }

  function scheduleEditingLoad(id: string) {
    if (editLoadTimer.current) clearTimeout(editLoadTimer.current)
    editLoadTimer.current = window.setTimeout(() => void loadEditingState(id), 250)
  }

  // Switch the player to a clip. The video swaps + seeks immediately (it's driven
  // by activeId); the transcript/cuts load now, or — for rapid timeline
  // navigation — after a short settle (`defer`).
  function goToClip(id: string, localSeek = 0, defer = false) {
    if (id === activeIdRef.current) {
      const v = videoRef.current
      if (v) v.currentTime = localSeek
      return
    }
    setActiveId(id)
    activeIdRef.current = id
    pendingSeekRef.current = localSeek
    setCurrentTime(localSeek)
    if (defer) scheduleEditingLoad(id)
    else void loadEditingState(id)
  }

  // scrub the unified timeline -> seek the right clip at the right local time (debounced)
  const onScrub = useCallback(function onScrub(g: number) {
    if (!pageClipsRef.current.length) return
    // Immediate UI update for visual feedback (g is page-local time)
    setGlobalTime(g)

    // Debounce the actual seeking/clip switching
    if (scrubTimer.current) clearTimeout(scrubTimer.current)
    pendingScrubTimeRef.current = g

    scrubTimer.current = window.setTimeout(() => {
      const time = pendingScrubTimeRef.current
      if (time === null) return

      const pc = pageClipsRef.current
      let target = pc[0]
      for (const c of pc) {
        if (time >= c.offset && time < c.offset + c.duration) {
          target = c
          break
        }
        if (time >= c.offset) target = c
      }
      if (!target) return
      // page time → clip-local SOURCE time (a trimmed clip starts at src_in)
      const local = Math.max(0, time - target.offset) + (target.src_in ?? 0)
      if (target.id === activeIdRef.current) {
        const v = videoRef.current
        if (v) v.currentTime = local
      } else {
        // defer: swap the video now, load transcript/cuts once scrubbing settles
        goToClip(target.id, local, true)
      }
    }, 50) // 50ms debounce
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Move preview playback to the next clip, landing on its first kept frame so a
  // leading cut is skipped before anything renders. Returns false when there's no
  // next clip (end of reel). Used by both the natural 'ended' event and the
  // end-of-clip cut case in onTimeUpdate.
  function advanceToNextClip(): boolean {
    const tl = timelineRef.current
    if (!tl) return false
    const idx = tl.clips.findIndex((c) => c.id === activeIdRef.current)
    const next = idx >= 0 ? tl.clips[idx + 1] : undefined
    if (!next) return false
    pendingPlayRef.current = true
    goToClip(next.id, next.kept.length ? next.kept[0][0] : (next.src_in ?? 0))
    return true
  }

  function onVideoEnded() {
    advanceToNextClip()
  }

  function onVideoLoaded() {
    const v = videoRef.current
    if (!v) return
    if (pendingSeekRef.current != null) {
      v.currentTime = pendingSeekRef.current
      pendingSeekRef.current = null
    }
    if (pendingPlayRef.current) {
      pendingPlayRef.current = false
      void v.play()
    }
    setGlobalTime(activeBias() + v.currentTime)
  }

  const onAddVideos = useCallback(async function onAddVideos(files: File[]) {
    if (!reelRef.current) return
    clipMutation.current += 1
    setError(null)
    setProgressMsg('uploading…')
    try {
      const detail = await addReelVideos(reelRef.current.id, files)
      setReel(detail.reel)
      setClips(detail.clips)
      await refreshTimeline()
      setAudioRev((n) => n + 1)
      if (!activeIdRef.current && detail.clips.length) goToClip(detail.clips[0].id, 0)
    } catch (e) {
      setError(String(e))
    } finally {
      setProgressMsg('')
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])


  // Insert a library asset into the reel at `index` (reel-wide clip_ids position).
  async function insertAsset(assetId: string, index?: number) {
    if (!reelRef.current) return
    clipMutation.current += 1
    setError(null)
    try {
      const detail = await insertReelAsset(reelRef.current.id, assetId, index)
      setReel(detail.reel)
      setClips(detail.clips)
      await refreshTimeline()
      setAudioRev((n) => n + 1)
      if (!activeIdRef.current && detail.clips.length) goToClip(detail.clips[0].id, 0)
    } catch (e) {
      setError(String(e))
    }
  }

  // timeline drop: page-local junction index → reel-wide clip_ids position
  const onInsertAssetAt = useCallback(function onInsertAssetAt(
    assetId: string,
    pageIndex: number,
  ) {
    void insertAsset(assetId, pageRef.current * PAGE_SIZE + pageIndex)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Split a clip at SOURCE time t; the new half lands right after it.
  const onSplitClip = useCallback(async function onSplitClip(clipId: string, t: number) {
    if (!reelRef.current) return
    clipMutation.current += 1
    try {
      const detail = await splitClip(clipId, t)
      setReel(detail.reel)
      setClips(detail.clips)
      await refreshTimeline()
      // the active clip's kept/name changed if it was the one split
      if (activeIdRef.current === clipId) await loadEditingState(clipId)
    } catch (e) {
      setError(String(e))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Merge a split's halves back (undo of a split).
  const onMergeClips = useCallback(async function onMergeClips(leftId: string) {
    if (!reelRef.current) return
    clipMutation.current += 1
    try {
      const detail = await mergeClips(reelRef.current.id, leftId)
      setReel(detail.reel)
      setClips(detail.clips)
      await refreshTimeline()
      if (activeIdRef.current && !detail.clips.some((c) => c.id === activeIdRef.current)) {
        goToClip(leftId, 0) // the absorbed right half was active
      } else if (activeIdRef.current === leftId) {
        await loadEditingState(leftId)
      }
    } catch (e) {
      setError(String(e))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Library card "＋" / insert at the playhead (phase 21.4): mid-clip → split
  // there first, then drop the asset into the fresh junction; near a junction
  // (or no playable position) → plain junction insert.
  const onInsertAssetAtPlayhead = useCallback(function onInsertAssetAtPlayhead(asset: LibraryAsset) {
    const v = videoRef.current
    const activeReelIdx = clipsRef.current.findIndex((c) => c.id === activeIdRef.current)
    if (!v || activeReelIdx < 0) {
      // nothing playing: append after the active clip, else at the reel end
      void insertAsset(asset.id, activeReelIdx >= 0 ? activeReelIdx + 1 : undefined)
      return
    }
    void insertAssetAt(asset, clipsRef.current[activeReelIdx].id, v.currentTime)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Put an asset in at source second srcT of a clip: near its start or end →
  // before or after it, else split the clip there first (the Review screen
  // inserts at its playhead this way too). No clip: at the reel end.
  const insertAssetAt = useCallback(async function insertAssetAt(
    asset: LibraryAsset,
    clipId: string | null,
    srcT: number,
  ) {
    const idx = clipId ? clipsRef.current.findIndex((c) => c.id === clipId) : -1
    const clip = clipId ? timelineRef.current?.clips.find((c) => c.id === clipId) : undefined
    if (idx < 0 || !clip) {
      await insertAsset(asset.id)
      return
    }
    const EDGE = 0.3 // s — treat the playhead as "on the junction" this close in
    const lo = clip.src_in ?? 0
    const hi = lo + (clip.duration || 0)
    if (srcT <= lo + EDGE) {
      await insertAsset(asset.id, idx) // before the clip
    } else if (srcT >= hi - EDGE) {
      await insertAsset(asset.id, idx + 1) // after it
    } else {
      try {
        const detail = await splitClip(clip.id, srcT)
        clipMutation.current += 1
        setReel(detail.reel)
        setClips(detail.clips)
        const at = detail.reel.clip_ids.indexOf(clip.id) + 1
        await insertAsset(asset.id, at) // refreshes reel + timeline itself
        if (activeIdRef.current === clip.id) await loadEditingState(clip.id)
      } catch (e) {
        setError(String(e))
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const onRemoveClip = useCallback(async function onRemoveClip(id: string) {
    if (!reelRef.current) return
    clipMutation.current += 1
    const oldIdx = clipsRef.current.findIndex((c) => c.id === id)
    try {
      const detail = await removeReelVideo(reelRef.current.id, id)
      setReel(detail.reel)
      setClips(detail.clips)
      await refreshTimeline()
      // No audioRev bump: the page audio URL keys off its clipIds, so the
      // waveform only rebuilds when the *visible* page's clips actually change —
      // deleting a clip on another page leaves the timeline (and cursor) put.
      if (activeIdRef.current === id) {
        // focus the clip that took this one's place (or the new last), not the
        // reel's first clip, so deleting mid-reel doesn't fling you to the start
        const next = detail.clips[Math.min(oldIdx, detail.clips.length - 1)]?.id ?? null
        if (next) goToClip(next, 0)
        else {
          setActiveId(null)
          activeIdRef.current = null
          setProject(null)
        }
      }
    } catch (e) {
      setError(String(e))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const onReorder = useCallback(async function onReorder(ids: string[]) {
    if (!reelRef.current) return
    clipMutation.current += 1
    setClips(
      (prev) => ids.map((id) => prev.find((c) => c.id === id)).filter(Boolean) as ClipSummary[],
    )
    try {
      const detail = await reorderReel(reelRef.current.id, ids)
      setReel(detail.reel)
      setClips(detail.clips)
      await refreshTimeline()
      setAudioRev((n) => n + 1)
    } catch (e) {
      setError(String(e))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  function transcribeClip(id: string): Promise<void> {
    // the job's last message ("detecting speech…") is not left standing once it has ended:
    // the clip list takes any message as "busy" and keeps its buttons off
    const endProgress = () => setProgressMsg((m) => (m === 'uploading…' ? m : ''))
    return new Promise((resolve) => {
      startTranscribe(
        id,
        modelRef.current,
        languageRef.current === 'auto' ? null : languageRef.current,
      )
        .then((jobId) => {
          currentJobIdRef.current = jobId
          setError(null)
          setBusyIds((s) => (s.includes(id) ? s : [...s, id]))
          const close = watchJob(jobId, async (ev) => {
            if (id === activeIdRef.current) {
              setProgress(ev.progress)
              setProgressMsg(ev.message || ev.state)
            }
            if (ev.state === 'done') {
              const reelNow = reelRef.current
              try {
                if (reelNow) await updateCutParams(id, reelNow.default_cut_params)
              } catch {
                /* cuts compute is best-effort */
              }
              try {
                if (reelNow) {
                  const detail = await getReel(reelNow.id)
                  setReel(detail.reel)
                  setClips(detail.clips)
                }
                await refreshTimeline()
              } catch {
                /* ignore refresh failure */
              }
              if (id === activeIdRef.current) await loadEditingState(id)
              setBusyIds((s) => s.filter((x) => x !== id))
              endProgress()
              close()
              resolve()
            } else if (ev.state === 'error') {
              // If the job was cancelled, clean up the artifacts
              if (transcribeAllAbortRef.current) {
                try {
                  await resetTranscription(id)
                } catch {
                  /* best-effort cleanup */
                }
              } else {
                setError(ev.error || 'transcription failed')
              }
              setBusyIds((s) => s.filter((x) => x !== id))
              endProgress()
              close()
              resolve()
            }
          })
        })
        .catch((e) => {
          setError(String(e))
          resolve()
        })
    })
  }

  async function onTranscribeActive() {
    if (activeId) await transcribeClip(activeId)
  }

  const onTranscribeAll = useCallback(async function onTranscribeAll() {
    // the server runs the whole reel (audio → transcript → cuts → clean-up),
    // skipping finished and library clips, and keeps going if this tab closes;
    // useReelProcessing below follows it
    await processingRef.current?.start({
      model_size: modelRef.current,
      language: languageRef.current === 'auto' ? null : languageRef.current,
    })
  }, [])

  const onStopTranscribe = useCallback(async function onStopTranscribe() {
    transcribeAllAbortRef.current = true
    if (isRunning(processingRef.current?.status)) await processingRef.current?.cancel()
    if (currentJobIdRef.current) {
      try {
        await cancelJob(currentJobIdRef.current)
        currentJobIdRef.current = null
      } catch (e) {
        setError(String(e))
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // refresh the active clip's editing state from its stored cuts
  async function reloadActiveCuts(id: string) {
    const payload = await getCuts(id)
    setCutParams(payload.cut_params)
    setKept(payload.kept)
    setStats(payload.stats)
  }

  // after an undo/redo of settings or cuts: the reel (when it came back), the
  // active clip's editing state and the timeline
  async function refreshCutState(detail: ReelDetail | null = null) {
    if (detail) {
      setReel(detail.reel)
      setClips(detail.clips)
    }
    const id = activeIdRef.current
    if (id) await reloadActiveCuts(id)
    await refreshTimeline()
  }

  // send one settings value ('all': the reel default + every clip; 'clip': one clip)
  async function writeParams(reelId: string, scope: 'all' | 'clip', id: string | null, next: CutParams) {
    if (scope === 'all') {
      const detail = await updateReelCutParams(reelId, next, 'all')
      setReel(detail.reel)
      setClips(detail.clips)
      if (id) await reloadActiveCuts(id)
    } else if (id) {
      const payload = await updateCutParams(id, next)
      setCutParams(payload.cut_params)
      setKept(payload.kept)
      setStats(payload.stats)
    }
    await refreshTimeline()
  }

  // Write the settings change waiting out its debounce, as one history step: a
  // new one, or the latest one again while the same drag goes on. The write runs
  // in the history queue, behind pending cut saves and undo/redo steps.
  function flushParams() {
    if (paramTimer.current) clearTimeout(paramTimer.current)
    paramTimer.current = null
    const pending = pendingParams.current
    pendingParams.current = null
    if (!pending) return
    const { next, scope, reelId, clipId } = pending
    const open = openSettings.current
    let done: Promise<void>
    if (
      open &&
      open.gesture === settingsGesture.current &&
      open.scope === scope &&
      open.clipId === clipId &&
      history.isLatest(open.step.entry)
    ) {
      done = history.run(open.step.extend(next))
    } else {
      const step = settingsStep({
        api: serverApi,
        reelId,
        scope,
        clipId,
        next,
        reelClipIds: () => clipsRef.current.map((c) => c.id),
        write: (p) => writeParams(reelId, scope, clipId, p),
        refresh: refreshCutState,
      })
      openSettings.current = { step, gesture: settingsGesture.current, scope, clipId }
      done = history.recordQueued(step.entry, step.perform)
    }
    void done.then(() => {
      if (!pendingParams.current) setCutBusy(false)
    })
  }

  const applyParams = useCallback(function applyParams(next: CutParams) {
    const scope = scopeRef.current
    // optimistic: 'all' edits the reel default, 'clip' edits the active clip
    if (scope === 'all') setReel((r) => (r ? { ...r, default_cut_params: next } : r))
    else setCutParams(next)

    const r = reelRef.current
    if (!r) return
    pendingParams.current = { next, scope, reelId: r.id, clipId: activeIdRef.current }
    if (paramTimer.current) clearTimeout(paramTimer.current)
    setCutBusy(true)
    paramTimer.current = window.setTimeout(flushParams, 250)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // "Reset this clip's cuts" / "Reset all clips": back to purely automatic cuts
  // (hand edits dropped). One history step; its undo re-sends the old lists.
  const onResetCuts = useCallback(function onResetCuts(which: 'clip' | 'all') {
    const r = reelRef.current
    const id = activeIdRef.current
    if (!r || (which === 'clip' && !id)) return
    flushParams()
    const reelId = r.id
    const step = resetStep({
      api: serverApi,
      reelId,
      clipId: which === 'clip' ? id : null,
      reset: async () => {
        if (which === 'all') await refreshCutState(await resetReelCuts(reelId))
        else if (id) {
          await resetCuts(id)
          await refreshCutState()
        }
      },
      refresh: refreshCutState,
    })
    setCutBusy(true)
    void history.recordQueued(step.entry, step.perform).then(() => setCutBusy(false))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // persist a cut edit to its owning clip (active or not); refresh the timeline.
  // Debounced per clip; `immediate` (undo/redo) saves now and drops a pending save
  // for that clip, so the most recently requested list is the one that sticks.
  // Resolves once saved (a superseded save resolves with the one replacing it),
  // so the history can queue later steps behind it.
  const onClipCutsChange = useCallback(function onClipCutsChange(
    clipId: string,
    next: CutRegion[],
    immediate = false,
  ): Promise<void> {
    // keep the active project's cuts in sync so transcript-gap edits read a current
    // list (the debounced save below is the source of truth for kept/timeline)
    setProject((prev) => (prev && prev.id === clipId ? { ...prev, cuts: next } : prev))
    const timers = cutTimers.current
    const existing = timers.get(clipId)
    if (existing) clearTimeout(existing.timer)
    timers.delete(clipId)
    const save = async () => {
      try {
        const payload = await replaceCuts(clipId, next)
        if (clipId === activeIdRef.current) {
          setKept(payload.kept)
          setStats(payload.stats)
        }
        await refreshTimeline()
      } catch (e) {
        setError(String(e))
      }
    }
    if (immediate) {
      const saved = save()
      if (existing) void saved.then(existing.resolve)
      return saved
    }
    let resolve = existing?.resolve
    const done = existing?.done ?? new Promise<void>((r) => (resolve = r))
    const timer = window.setTimeout(() => {
      timers.delete(clipId)
      void save().then(resolve)
    }, 200)
    timers.set(clipId, { timer, done, resolve: resolve! })
    return done
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Toggle the auto clip-to-clip transition that follows `leftClipId`, then refresh
  // so the "T" markers reflect the new state.
  const onToggleJunction = useCallback(async function onToggleJunction(
    leftClipId: string,
    enabled: boolean,
  ) {
    const r = reelRef.current
    if (!r) return
    try {
      await setJunctionTransition(r.id, leftClipId, enabled)
      await refreshTimeline()
    } catch (e) {
      setError(String(e))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  function seek(t: number) {
    const v = videoRef.current
    if (v) v.currentTime = t
  }

  // reel-wide transcript: seek within any clip (switch active clip if needed)
  const onSeekClip = useCallback(function onSeekClip(clipId: string, t: number) {
    if (clipId === activeIdRef.current) seek(t)
    else goToClip(clipId, t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // reel-wide transcript: apply a clip's full removed-word list AND its full cut
  // list in one step (a selection can span words + silences). The backend bridges
  // a run of removed words into one contiguous trim; manual cuts trim the silences.
  const onApplyClipEdit = useCallback(async function onApplyClipEdit(
    clipId: string,
    removed: [number, number][],
    cuts: CutRegion[],
  ) {
    try {
      await setRemovedWords(clipId, removed)
      const payload = await replaceCuts(clipId, cuts)
      if (clipId === activeIdRef.current) {
        setKept(payload.kept)
        setStats(payload.stats)
        const rem = new Set(removed.map(([s, i]) => `${s}:${i}`))
        setProject((prev) =>
          !prev || prev.id !== clipId
            ? prev
            : {
                ...prev,
                cuts,
                segments: prev.segments.map((seg) => ({
                  ...seg,
                  words: seg.words.map((w, i) => ({ ...w, removed: rem.has(`${seg.id}:${i}`) })),
                })),
              },
        )
      }
      await refreshTimeline()
    } catch (e) {
      setError(String(e))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // reel-wide transcript: set a clip's full hidden-word list ("remove text only" —
  // keeps the footage, drops the words from the transcript + subtitles).
  const onSetClipHiddenWords = useCallback(async function onSetClipHiddenWords(
    clipId: string,
    hidden: [number, number][],
  ) {
    try {
      await setHiddenWords(clipId, hidden)
      if (clipId === activeIdRef.current) {
        const hid = new Set(hidden.map(([s, i]) => `${s}:${i}`))
        setProject((prev) =>
          !prev || prev.id !== clipId
            ? prev
            : {
                ...prev,
                segments: prev.segments.map((seg) => ({
                  ...seg,
                  words: seg.words.map((w, i) => ({ ...w, hidden: hid.has(`${seg.id}:${i}`) })),
                })),
              },
        )
      }
      await refreshTranscript()
    } catch (e) {
      setError(String(e))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // reel-wide transcript: edit one word's text on any clip
  const onEditClipWord = useCallback(async function onEditClipWord(
    clipId: string,
    segId: number,
    idx: number,
    text: string,
  ) {
    try {
      await editWordText(clipId, segId, idx, text)
      if (clipId === activeIdRef.current) {
        setProject((prev) =>
          !prev || prev.id !== clipId
            ? prev
            : {
                ...prev,
                segments: prev.segments.map((seg) =>
                  seg.id !== segId
                    ? seg
                    : { ...seg, words: seg.words.map((w, i) => (i === idx ? { ...w, text } : w)) },
                ),
              },
        )
      }
      await refreshTranscript()
    } catch (e) {
      setError(String(e))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // (re)load the whole-reel transcript when it's shown and after any edit (the
  // timeline ref changes on every cut/word change, so this keeps silences fresh)
  useEffect(() => {
    if (!reel) return
    let cancelled = false
    getReelTranscript(reel.id)
      .then((t) => {
        if (!cancelled) setReelTranscript(t)
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reel?.id, timeline])

  /** Preview: if source time `t` of `v` is inside a removed span — or within
   *  `lead` seconds before one — seek past it (or hop to the next clip when it
   *  runs to the clip's end). Returns true when it moved the playhead. Reads
   *  refs only, so it is safe to call from a per-frame callback. */
  function skipRemoved(v: HTMLVideoElement, lead: number): boolean {
    if (!previewRef.current) return false
    // an element of a clip we already left (the swap hasn't rendered yet)
    if (v.dataset.clip !== activeIdRef.current) return false
    const t = v.currentTime
    // full SOURCE duration (removesRef is complemented against it, so an
    // end-of-clip remove for a trimmed clip runs to the source end, not the
    // window end); `project` is the active clip whenever removesRef is nonempty
    const p = projectRef.current
    const dur = (p && p.id === activeIdRef.current ? p.duration : null) ?? v.duration ?? Infinity
    for (const [s, end] of removesRef.current) {
      if (t >= s - lead && t < end - 0.02) {
        // a cut that runs to the clip's end: hop straight to the next clip instead of
        // seeking to (and flashing) this clip's own last frame — that stray frame at
        // the junction is exactly the "single frame between two clips" artifact
        if (end >= dur - 0.05 && advanceToNextClip()) return true
        v.currentTime = end + 0.001
        return true
      }
    }
    return false
  }

  function onTimeUpdate(e: SyntheticEvent<HTMLVideoElement>) {
    const v = e.currentTarget
    if (v.dataset.clip !== activeIdRef.current) return // stale element mid-swap
    const t = v.currentTime
    setCurrentTime(t)
    // While PLAYING the timeline playhead is driven by its own rAF loop off the
    // video element — per-tick globalTime updates would only churn the memoized
    // timeline's props (phase 22.4). Paused seeks still keep the prop fresh.
    if (v.paused) setGlobalTime(activeBias() + t)
    // While playing, the per-frame loop below does the skipping (~4 timeupdates/s
    // are far too coarse); this catches seeks into a removed span, e.g. paused.
    skipRemoved(v, 0)
  }

  // The player element, re-created per clip (and on the original→proxy upgrade).
  // (and on coming back from the Review screen, which unmounts the editor)
  const playerKey = project ? `${activeId ?? project.id}:${proxyReady}:${view}` : null

  // Preview skip, per frame: while the video plays, check on every presented
  // frame (requestVideoFrameCallback; requestAnimationFrame where that's missing)
  // and seek as soon as the playhead is within half a step of a removed span, so
  // the removed material isn't shown or heard. No React state is touched here.
  useEffect(() => {
    const el = videoRef.current
    if (!el) return
    const v: HTMLVideoElement = el
    const vfc = typeof v.requestVideoFrameCallback === 'function'
    let handle = 0
    let scheduled = false
    let lastT = -1
    let step = 1 / 30 // media seconds between two checks, measured while playing
    const cancel = () => {
      if (!scheduled) return
      scheduled = false
      if (vfc) v.cancelVideoFrameCallback(handle)
      else cancelAnimationFrame(handle)
    }
    const schedule = () => {
      scheduled = true
      handle = vfc ? v.requestVideoFrameCallback(tick) : requestAnimationFrame(tick)
    }
    function tick() {
      scheduled = false
      if (v.paused || v.ended) return // 'play' restarts the loop
      const t = v.currentTime
      const d = t - lastT
      if (lastT >= 0 && d > 0 && d < 0.25) step = d
      lastT = t
      if (skipRemoved(v, step / 2)) {
        lastT = -1 // that was a seek, not playback
        if (v.dataset.clip !== activeIdRef.current) return // hopped to the next clip
      }
      schedule()
    }
    const onPlay = () => {
      cancel()
      lastT = -1
      schedule()
    }
    v.addEventListener('play', onPlay)
    if (!v.paused) onPlay()
    return () => {
      cancel()
      v.removeEventListener('play', onPlay)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playerKey])

  // ---- server-side processing of the whole reel ("New video from folder…",
  // "Transcribe all"). The server owns the run; this follows it and reloads
  // clips as they become ready, so they are usable while the rest process. ----
  const [folderOpen, setFolderOpen] = useState(false)
  const processing = useReelProcessing(reel?.id ?? null, onProcessedClips, setError)
  const processingRef = useRef<ReelProcessing | null>(null)
  processingRef.current = processing

  async function onProcessedClips(ids: string[], finished: boolean) {
    const r = reelRef.current
    if (!r) return
    try {
      const detail = await getReel(r.id)
      if (detail.reel.id !== reelRef.current?.id) return
      setReel(detail.reel)
      setClips(detail.clips)
      await refreshTimeline() // also reloads the reel transcript
      const active = activeIdRef.current
      if (!active && detail.clips.length) goToClip(detail.clips[0].id, 0)
      else if (active && (finished || ids.includes(active))) await loadEditingState(active)
    } catch {
      /* best-effort: the next update reloads again */
    }
  }

  async function onFolderCreated(result: ReelFromFolderResult) {
    setFolderOpen(false)
    try {
      await openReel(await getReel(result.reel.id))
      await refreshReels()
    } catch (e) {
      setError(String(e))
    }
  }

  const openFolderDialog = useCallback(() => setFolderOpen(true), [])
  const closeFolderDialog = useCallback(() => setFolderOpen(false), [])

  const onProcessingCancel = useCallback(() => void processingRef.current?.cancel(), [])
  const onProcessingRetry = useCallback(() => {
    const p = processingRef.current
    const opts = p?.status?.options
    void p?.start(
      opts
        ? {
            model_size: opts.model_size,
            autoclean: opts.autoclean,
            proofread: opts.proofread,
            subtitles: opts.subtitles,
          }
        : {},
    )
  }, [])

  // the run's unfinished clips count as busy (Stop button, no re-transcribe)
  const runBusyIds = useMemo(() => busyClipIds(processing.status), [processing.status])
  const sidebarBusyIds = useMemo(
    () => (runBusyIds.length ? [...new Set([...busyIds, ...runBusyIds])] : busyIds),
    [busyIds, runBusyIds],
  )
  const stageText = useMemo(() => stageTextById(processing.status), [processing.status])

  function onModel(e: ChangeEvent<HTMLSelectElement>) {
    setModel(e.target.value)
  }

  const transcribed = project?.status === 'transcribed'
  const activeBusy = activeId ? sidebarBusyIds.includes(activeId) : false
  const totals = timeline?.totals

  // stable element so ReelSidebar's `children` prop doesn't defeat its memo
  const libraryPanel = useMemo(
    () => <LibraryPanel onInsert={onInsertAssetAtPlayhead} />,
    [onInsertAssetAtPlayhead],
  )

  const switchView = useCallback((next: View) => {
    if (next === viewRef.current) return
    const v = videoRef.current
    if (v) {
      // the editor's player comes back where it was
      v.pause()
      pendingSeekRef.current = v.currentTime
    }
    setView(next)
    try {
      localStorage.setItem(VIEW_KEY, next)
    } catch {
      /* not remembered */
    }
  }, [])
  const openEditor = useCallback(() => switchView('edit'), [switchView])
  const openReview = useCallback(() => switchView('review'), [switchView])

  const reviewSide = useMemo(
    () => (
      <ProcessingPanel
        status={processing.status}
        cleanup={processing.cleanup}
        onCancel={onProcessingCancel}
        onRetry={onProcessingRetry}
      />
    ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [processing.status, processing.cleanup],
  )

  // processing panel + library panel, one stable element for the same reason
  const sidebarExtras = useMemo(
    () => (
      <>
        <ProcessingPanel
          status={processing.status}
          cleanup={processing.cleanup}
          onCancel={onProcessingCancel}
          onRetry={onProcessingRetry}
        />
        {libraryPanel}
      </>
    ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [processing.status, processing.cleanup, libraryPanel],
  )

  const activeSub =
    subs && project && project.id === activeId
      ? (() => {
          const seg = project.segments.find(
            (s) => currentTime >= s.start && currentTime < s.end,
          )
          if (!seg) return undefined
          const text = seg.words.length
            ? seg.words
                .filter((w) => !w.removed && !w.hidden)
                .map((w) => w.text)
                .join('')
                .trim()
            : seg.text
          return text || undefined
        })()
      : undefined

  return (
    <main className="app">
      <header>
        <h1>kitcut</h1>
        <ReelSwitcher
          reels={reels}
          activeId={reel?.id ?? null}
          onSwitch={switchReel}
          onCreate={newProject}
          onRename={renameProject}
          onDelete={removeProject}
          onNewFromFolder={openFolderDialog}
        />
        <div className="seg-toggle view-switch" role="group" aria-label="View">
          {VIEWS.map((v) => (
            <button key={v.id} className={view === v.id ? 'active' : ''} onClick={() => switchView(v.id)}>
              {v.label}
            </button>
          ))}
        </div>
        <span className="tagline">from raw clips to a finished video</span>
        <span className={`badge ${health?.ffmpeg ? 'good' : 'bad'}`}>
          {health?.ffmpeg ? 'backend ok' : 'backend down'}
        </span>
        <ThemeToggle />
      </header>

      {error && <p className="bad error-box">{error}</p>}

      {view === 'review' && reel && (
        <ReviewScreen
          reel={reel}
          clips={clips}
          side={reviewSide}
          onInsertAsset={insertAssetAt}
          onOpenEditor={openEditor}
        />
      )}

      {view === 'subtitles' && reel && (
        <SubtitlesScreen reel={reel} clips={clips} side={reviewSide} onOpenEditor={openEditor} />
      )}
      {view === 'shorts' && reel && (
        <ShortsScreen reel={reel} clips={clips} side={reviewSide} onOpenReview={openReview} />
      )}

      {(view === 'edit' || !reel) && (
        <div className="reel-layout">
          <ReelSidebar
            clips={clips}
            activeId={activeId}
            busyIds={sidebarBusyIds}
            stageText={stageText}
            progressMsg={progressMsg}
            pageSize={PAGE_SIZE}
            model={model}
            onSelect={(id) => goToClip(id, 0)}
            onReorder={onReorder}
            onRemove={onRemoveClip}
            onAddVideos={onAddVideos}
            onTranscribeAll={onTranscribeAll}
            onStopTranscribe={onStopTranscribe}
          >
            {sidebarExtras}
          </ReelSidebar>

          <div className="editor">
            {!project && (
              <section className="panel muted">
                Add videos with “+ Add videos”, then select one to start editing.
                {!clips.length && (
                  <div className="start-folder">
                    <button onClick={openFolderDialog}>New video from folder…</button>
                  </div>
                )}
              </section>
            )}

            {project && (
              <>
                <section className="panel controls">
                  {/* library-asset clips have nothing to transcribe — hide those controls */}
                  {!project.asset_id && (
                    <>
                      <label>
                        Model{' '}
                        <select value={model} onChange={onModel} disabled={activeBusy}>
                          {MODELS.map((m) => (
                            <option key={m} value={m}>
                              {m}
                              {m === 'medium' || m === 'large-v3' ? ' (better TR)' : ''}
                              {m === 'large-v3-turbo' ? ' (fast, near-equal TR)' : ''}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label>
                        Language{' '}
                        <select
                          value={language}
                          onChange={(e) => setLanguage(e.target.value)}
                          disabled={activeBusy}
                        >
                          <option value="auto">auto</option>
                          <option value="tr">Turkish</option>
                          <option value="en">English</option>
                        </select>
                      </label>
                      <button onClick={onTranscribeActive} disabled={activeBusy}>
                        {activeBusy ? 'working…' : transcribed ? 'Re-transcribe' : 'Transcribe'}
                      </button>
                      {activeBusy && busyIds.includes(activeId ?? '') && (
                        <div className="progress">
                          <div className="bar" style={{ width: `${Math.round(progress * 100)}%` }} />
                          <span className="progress-label">{progressMsg} · {model}</span>
                        </div>
                      )}
                    </>
                  )}
                  <div className="meta">
                    {project.asset_id && <span title="library asset">★ </span>}
                    <strong>{project.name}</strong> · {project.duration?.toFixed(1)}s ·{' '}
                    {project.width}×{project.height} ·{' '}
                    {project.no_sound ? <span title={noSoundHint(project.no_sound)}>{NO_SOUND_LABEL}</span> : project.status}
                    {project.language && ` · ${project.language}`}
                  </div>
                </section>

                <div className="workspace">
                  <section className="panel pane video-pane">
                    <div className="video-wrap">
                      <video
                        ref={setVideo}
                        className="video"
                        controls
                        src={proxyUrl(activeId ?? project.id)}
                        key={playerKey}
                        data-clip={activeId ?? project.id}
                        onTimeUpdate={onTimeUpdate}
                        onLoadedMetadata={onVideoLoaded}
                        onEnded={onVideoEnded}
                      />
                      {activeSub && <div className="subtitle-overlay">{activeSub}</div>}
                    </div>
                    <label className="check inline cc-toggle">
                      <input
                        type="checkbox"
                        checked={subs}
                        onChange={(e) => setSubs(e.target.checked)}
                      />
                      Subtitles on video
                    </label>
                  </section>

                  <section className="panel pane transcript-pane">
                    <h2>Transcript</h2>
                    <ReelTranscript
                      data={reelTranscript}
                      activeId={activeId}
                      currentTime={currentTime}
                      onSeekClip={onSeekClip}
                      onApplyEdit={onApplyClipEdit}
                      onSetHiddenWords={onSetClipHiddenWords}
                      onEditWord={onEditClipWord}
                      history={history}
                    />
                  </section>
                </div>

                {timeline && timeline.clips.length > 0 && (
                  <section className="panel reel-timeline-panel">
                    <div className="panel-head">
                      <h2>Reel timeline</h2>
                      <div className="head-tools">
                        <label className="check inline">
                          <input
                            type="checkbox"
                            checked={preview}
                            onChange={(e) => setPreview(e.target.checked)}
                          />
                          Preview (skip cuts on playback)
                        </label>
                        {totals && (
                          <span className="stats">
                            {totals.n_clips} clips · {totals.original_s}s →{' '}
                            {totals.final_s}s final (−{totals.removed_s}s)
                          </span>
                        )}
                        {transcribed && (
                          <a className="export-btn" href={fcpxmlUrl(project.id)}>
                            Export clip
                          </a>
                        )}
                        <button
                          type="button"
                          className="export-btn"
                          onClick={openReview}
                          title="Watch the finished video, check its cuts, then export it to Final Cut or as a video file"
                        >
                          Review and export →
                        </button>
                      </div>
                    </div>
                    {pageCount > 1 && (
                      <div className="pager">
                        <button
                          className="pager-arrow"
                          onClick={() => setCurrentPage(Math.max(0, page - 1))}
                          disabled={page === 0}
                        >
                          ‹
                        </button>
                        <span className="pager-label">
                          Part {page + 1} / {pageCount}
                        </span>
                        <div className="page-dots">
                          {Array.from({ length: pageCount }, (_, i) => (
                            <button
                              key={i}
                              className={`page-dot${i === page ? ' active' : ''}`}
                              onClick={() => setCurrentPage(i)}
                              title={`Part ${i + 1}`}
                            />
                          ))}
                        </div>
                        <button
                          className="pager-arrow"
                          onClick={() => setCurrentPage(Math.min(pageCount - 1, page + 1))}
                          disabled={page === pageCount - 1}
                        >
                          ›
                        </button>
                      </div>
                    )}
                    <ReelTimeline
                      reelId={timeline.reel.id}
                      clips={pageClips}
                      clipIds={pageClipIds}
                      activeId={activeId}
                      globalTime={globalTime}
                      audioRev={audioRev}
                      disabledJunctions={timeline.reel.disabled_junctions ?? []}
                      onScrub={onScrub}
                      onClipCutsChange={onClipCutsChange}
                      onRemoveClip={onRemoveClip}
                      onToggleJunction={onToggleJunction}
                      onInsertAsset={onInsertAssetAt}
                      onSplitClip={onSplitClip}
                      onMergeClips={onMergeClips}
                      videoRef={videoRef}
                      history={history}
                    />
                    {transcribed && cutParams && (
                      <SilenceControls
                        params={scope === 'all' && reel ? reel.default_cut_params : cutParams}
                        stats={stats}
                        busy={cutBusy}
                        scope={scope}
                        onScopeChange={setScope}
                        onChange={applyParams}
                        onReset={onResetCuts}
                      />
                    )}
                  </section>
                )}
              </>
            )}
          </div>
        </div>
      )}
      {folderOpen && (
        <FolderImportDialog
          model={model}
          language={language}
          onLanguage={setLanguage}
          onClose={closeFolderDialog}
          onCreated={onFolderCreated}
        />
      )}
    </main>
  )
}

export default App
