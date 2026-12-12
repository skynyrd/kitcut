import { Fragment, memo, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import type { CutRegion, ReelTranscript as ReelTranscriptData, TranscriptClip } from '../api'
import type { EditHistory } from '../editHistory'
import { NO_SOUND_LABEL, noSoundHint } from '../processing'
import { silenceRows, type SilenceRow } from './transcriptSilences'

function fmt(seconds: number): string {
  const m = Math.floor(seconds / 60)
  const s = Math.floor(seconds % 60)
  return `${m}:${s.toString().padStart(2, '0')}`
}

const newGapId = () => `gap-${Math.random().toString(36).slice(2, 10)}`
const pkey = (segId: number, idx: number) => `${segId}:${idx}`
const lead = (text: string) => text.match(/^\s*/)?.[0] ?? ''

type Selection = { clipId: string; lo: number; hi: number } // lo/hi = token positions
type Snapshot = { clipId: string; removed: [number, number][]; cuts: CutRegion[] }
type Editing = { clipId: string; segId: number; idx: number; lead: string }
type Menu = { x: number; y: number; clipId: string; segId: number; idx: number; start: number }

// a selectable unit: a word or a silence, in time order
type TokenBase =
  | { kind: 'word'; segId: number; idx: number; start: number; end: number }
  | { kind: 'silence'; start: number; end: number; cut: boolean }
type Token = TokenBase & { pos: number }

interface Props {
  data: ReelTranscriptData | null
  activeId: string | null
  currentTime: number
  onSeekClip: (clipId: string, localTime: number) => void
  onApplyEdit: (clipId: string, removed: [number, number][], cuts: CutRegion[]) => void | Promise<void>
  onSetHiddenWords: (clipId: string, hidden: [number, number][]) => void
  onEditWord: (clipId: string, segId: number, idx: number, text: string) => void
  /** the editor-wide undo history (shared with the timeline; ⌘Z lives in App) */
  history: EditHistory
}

function removedPairsOf(clip: TranscriptClip): [number, number][] {
  const out: [number, number][] = []
  for (const seg of clip.segments)
    seg.words.forEach((w, i) => {
      if (w.removed) out.push([seg.id, i])
    })
  return out
}

function hiddenPairsOf(clip: TranscriptClip): [number, number][] {
  const out: [number, number][] = []
  for (const seg of clip.segments)
    seg.words.forEach((w, i) => {
      if (w.hidden) out.push([seg.id, i])
    })
  return out
}

/** A word belongs to a (possibly trimmed) clip when its midpoint sits inside
 *  the trim window — the same rule the split/merge backend uses. Word times and
 *  (segId, idx) pairs always refer to the FULL source-time word list, so edits
 *  round-trip regardless of the window. */
function wordInWindow(clip: TranscriptClip, w: { start: number; end: number }): boolean {
  const lo = clip.src_in ?? 0
  const hi = lo + clip.duration
  const mid = (w.start + w.end) / 2
  return mid >= lo && mid < hi
}

/** Ordered selectable tokens for a clip: words + silence rows, by start time. */
function buildTokens(clip: TranscriptClip): Token[] {
  const raw: TokenBase[] = []
  for (const seg of clip.segments)
    seg.words.forEach((w, i) => {
      if (wordInWindow(clip, w))
        raw.push({ kind: 'word', segId: seg.id, idx: i, start: w.start, end: w.end })
    })
  for (const r of silenceRows(clip))
    raw.push({ kind: 'silence', start: r.start, end: r.end, cut: r.cut })
  raw.sort((a, b) => a.start - b.start)
  return raw.map((t, pos) => ({ ...t, pos }))
}

/** Reel-wide, document-style transcript: clips stacked with separators, one row
 *  per subtitle, prominent silence dividers between rows / at head-tail / clip
 *  boundaries. Drag across words AND silences to select → Cut (⌫) the whole span;
 *  ⌘Z/⇧⌘Z undo (one history with the timeline). Double-click a word to edit;
 *  right-click for more. */
export const ReelTranscript = memo(function ReelTranscript({
  data,
  activeId,
  currentTime,
  onSeekClip,
  onApplyEdit,
  onSetHiddenWords,
  onEditWord,
  history,
}: Props) {
  const activeWordRef = useRef<HTMLSpanElement | null>(null)
  const [sel, setSel] = useState<Selection | null>(null)
  const [editing, setEditing] = useState<Editing | null>(null)
  const [draft, setDraft] = useState('')
  const [menu, setMenu] = useState<Menu | null>(null)
  const selectingRef = useRef(false)
  const anchorRef = useRef(0)

  // word under the playhead (active clip only) → autoscroll
  let activeKey: string | null = null
  if (data) {
    const clip = data.clips.find((c) => c.id === activeId)
    if (clip)
      for (const seg of clip.segments)
        for (let i = 0; i < seg.words.length; i++) {
          const w = seg.words[i]
          if (currentTime >= w.start && currentTime < w.end) activeKey = `${clip.id}-${seg.id}-${i}`
        }
  }
  useEffect(() => {
    activeWordRef.current?.scrollIntoView({ block: 'nearest' })
  }, [activeKey])

  useEffect(() => {
    const up = () => {
      selectingRef.current = false
    }
    window.addEventListener('mouseup', up)
    return () => window.removeEventListener('mouseup', up)
  }, [])

  const clipById = (id: string) => data?.clips.find((c) => c.id === id) ?? null

  // token building re-derives silence rows + a sort per clip — memoized on the
  // transcript payload so per-tick re-renders (currentTime) don't rebuild it
  const tokensByClip = useMemo(() => {
    const m = new Map<string, Token[]>()
    for (const c of data?.clips ?? []) m.set(c.id, buildTokens(c))
    return m
  }, [data])
  const tokensFor = (clip: TranscriptClip) => tokensByClip.get(clip.id) ?? buildTokens(clip)
  const snapshotOf = (clip: TranscriptClip): Snapshot => ({
    clipId: clip.id,
    removed: removedPairsOf(clip),
    cuts: clip.cuts.map((c) => ({ ...c })),
  })

  /** Apply a clip's full removed-word + cut lists and record the step in the
   *  shared history (both directions captured now, so undo/redo always target
   *  this clip, whichever clip is active later). */
  function applyEdit(clipId: string, removed: [number, number][], cuts: CutRegion[]) {
    const clip = clipById(clipId)
    const before = clip ? snapshotOf(clip) : null
    const after: Snapshot = {
      clipId,
      removed: removed.map(([s, i]) => [s, i] as [number, number]),
      cuts: cuts.map((c) => ({ ...c })),
    }
    const applied = onApplyEdit(clipId, removed, cuts)
    if (!before) return
    history.record(
      {
        label: `transcript edit ${clipId}`,
        undo: () => onApplyEdit(before.clipId, before.removed, before.cuts),
        redo: () => onApplyEdit(after.clipId, after.removed, after.cuts),
      },
      applied,
    )
  }

  // start/extend selection over tokens (works for words and silences)
  function startSel(clip: TranscriptClip, pos: number, seekTo: number) {
    selectingRef.current = true
    anchorRef.current = pos
    setSel({ clipId: clip.id, lo: pos, hi: pos })
    onSeekClip(clip.id, seekTo)
  }
  function extendSel(clipId: string, pos: number) {
    if (!selectingRef.current || !sel || sel.clipId !== clipId) return
    const a = anchorRef.current
    setSel({ clipId, lo: Math.min(a, pos), hi: Math.max(a, pos) })
  }

  /** Cut (or restore) the selected token range: words → removed, silences → manual
   *  cuts; applied together so a word+silence span trims cleanly. */
  function cutSelection() {
    if (!sel) return
    const clip = clipById(sel.clipId)
    if (!clip) return
    const toks = tokensFor(clip).filter((t) => t.pos >= sel.lo && t.pos <= sel.hi)
    if (!toks.length) return
    const removedSet = new Set(removedPairsOf(clip).map(([s, i]) => pkey(s, i)))
    const words = toks.filter((t): t is Extract<Token, { kind: 'word' }> => t.kind === 'word')
    const sils = toks.filter((t): t is Extract<Token, { kind: 'silence' }> => t.kind === 'silence')
    const allWordsRemoved = words.every((t) => removedSet.has(pkey(t.segId, t.idx)))
    const allSilCut = sils.every((t) => t.cut)
    const restore = allWordsRemoved && allSilCut
    for (const t of words) {
      if (restore) removedSet.delete(pkey(t.segId, t.idx))
      else removedSet.add(pkey(t.segId, t.idx))
    }
    let cuts = clip.cuts
    for (const t of sils) {
      cuts = restore
        ? cuts.filter((c) => !(c.source === 'manual' && c.start < t.end && c.end > t.start))
        : [...cuts, { id: newGapId(), start: t.start, end: t.end, source: 'manual', kind: 'nonspeech' }]
    }
    const removed = [...removedSet].map((k) => k.split(':').map(Number) as [number, number])
    applyEdit(clip.id, removed, cuts)
  }

  function toggleSilence(clip: TranscriptClip, row: SilenceRow) {
    const cuts: CutRegion[] = row.cut
      ? clip.cuts.filter((c) => !(c.source === 'manual' && c.start < row.end && c.end > row.start))
      : [
          ...clip.cuts,
          { id: newGapId(), start: row.start, end: row.end, source: 'manual', kind: 'nonspeech' },
        ]
    applyEdit(clip.id, removedPairsOf(clip), cuts)
  }

  function hideSelection() {
    if (!sel) return
    const clip = clipById(sel.clipId)
    if (!clip) return
    const toks = tokensFor(clip).filter(
      (t): t is Extract<Token, { kind: 'word' }> =>
        t.kind === 'word' && t.pos >= sel.lo && t.pos <= sel.hi,
    )
    const existing = new Set(hiddenPairsOf(clip).map(([s, i]) => pkey(s, i)))
    const allHidden = toks.every((t) => existing.has(pkey(t.segId, t.idx)))
    for (const t of toks) {
      if (allHidden) existing.delete(pkey(t.segId, t.idx))
      else existing.add(pkey(t.segId, t.idx))
    }
    onSetHiddenWords(clip.id, [...existing].map((k) => k.split(':').map(Number) as [number, number]))
  }

  function startEdit(clipId: string, segId: number, idx: number, text: string) {
    const l = lead(text)
    setEditing({ clipId, segId, idx, lead: l })
    setDraft(text.slice(l.length))
    setSel(null)
  }
  function commitEdit() {
    if (!editing) return
    onEditWord(editing.clipId, editing.segId, editing.idx, editing.lead + draft)
    setEditing(null)
  }

  // keyboard: ⌫ cut · Esc clear (⌘Z/⇧⌘Z: App's single history handler)
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      const ae = document.activeElement as HTMLElement | null
      if (ae && (ae.tagName === 'INPUT' || ae.tagName === 'TEXTAREA' || ae.isContentEditable)) return
      if (ev.key === 'Escape') {
        setSel(null)
        setMenu(null)
        return
      }
      if (ev.key === 'Backspace' || ev.key === 'Delete') {
        if (!sel) return
        ev.preventDefault()
        cutSelection()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sel, data])

  useEffect(() => {
    if (!menu) return
    const close = () => setMenu(null)
    window.addEventListener('click', close)
    return () => window.removeEventListener('click', close)
  }, [menu])

  // ── render ──
  function silenceEl(clip: TranscriptClip, row: SilenceRow, pos: number) {
    const len = row.end - row.start
    const selected = !!sel && sel.clipId === clip.id && pos >= sel.lo && pos <= sel.hi
    return (
      <div
        key={`sil-${row.start}`}
        className={'rt-sil' + (row.cut ? ' cut' : '') + (selected ? ' selected' : '')}
        onMouseDown={(e) => {
          if (e.button !== 0) return
          startSel(clip, pos, row.start)
        }}
        onMouseEnter={() => extendSel(clip.id, pos)}
      >
        <button
          className="ts seek"
          title="seek here"
          onMouseDown={(e) => e.stopPropagation()}
          onClick={() => onSeekClip(clip.id, row.start)}
        >
          {fmt(row.start)}
        </button>
        <span className="rt-sil-bar" />
        <span className="rt-sil-pill">
          {row.cut ? '✂️' : '🤫'} {len.toFixed(1)}s {row.cut ? 'cut' : 'silence'}
        </span>
        <span className="rt-sil-bar" />
        <button
          className="rt-sil-action"
          title={row.cut ? 'restore this silence' : 'cut this silence'}
          onMouseDown={(e) => e.stopPropagation()}
          onClick={() => toggleSilence(clip, row)}
        >
          {row.cut ? 'restore' : 'cut'}
        </button>
      </div>
    )
  }

  function segEl(clip: TranscriptClip, seg: TranscriptClip['segments'][number], posMap: Map<string, number>) {
    return (
      <p key={`seg-${seg.id}`} className="rt-row">
        <button className="ts seek" title="seek here" onClick={() => onSeekClip(clip.id, seg.start)}>
          {fmt(seg.start)}
        </button>
        <span className="rt-text">
          {seg.words.map((w, i) => {
            if (!wordInWindow(clip, w)) return null // the other half owns this word
            const key = `${clip.id}-${seg.id}-${i}`
            const isActive = key === activeKey
            const pos = posMap.get(pkey(seg.id, i)) ?? -1
            const selected = !!sel && sel.clipId === clip.id && pos >= sel.lo && pos <= sel.hi
            if (editing && editing.clipId === clip.id && editing.segId === seg.id && editing.idx === i) {
              return (
                <input
                  key={i}
                  className="word-edit"
                  autoFocus
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  onBlur={commitEdit}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') commitEdit()
                    if (e.key === 'Escape') setEditing(null)
                  }}
                />
              )
            }
            return (
              <span
                key={i}
                ref={isActive ? activeWordRef : undefined}
                className={
                  'rt-word' +
                  (w.removed ? ' removed' : '') +
                  (w.hidden ? ' hidden' : '') +
                  (isActive ? ' active' : '') +
                  (selected ? ' selected' : '')
                }
                title={`${w.start.toFixed(2)}s`}
                onMouseDown={(e) => {
                  if (e.button !== 0) return
                  startSel(clip, pos, w.start)
                }}
                onMouseEnter={() => extendSel(clip.id, pos)}
                onDoubleClick={() => startEdit(clip.id, seg.id, i, w.text)}
                onContextMenu={(e) => {
                  e.preventDefault()
                  if (!selected) setSel({ clipId: clip.id, lo: pos, hi: pos })
                  setMenu({ x: e.clientX, y: e.clientY, clipId: clip.id, segId: seg.id, idx: i, start: w.start })
                }}
              >
                {w.text}
              </span>
            )
          })}
        </span>
      </p>
    )
  }

  if (!data || !data.clips.length) {
    return <p className="muted">No transcript yet.</p>
  }

  const selCount = sel ? sel.hi - sel.lo + 1 : 0
  const selRestore = (() => {
    if (!sel) return false
    const clip = clipById(sel.clipId)
    if (!clip) return false
    const toks = tokensFor(clip).filter((t) => t.pos >= sel.lo && t.pos <= sel.hi)
    return toks.every((t) =>
      t.kind === 'silence'
        ? t.cut
        : !!clip.segments.find((s) => s.id === t.segId)?.words[t.idx]?.removed,
    )
  })()

  return (
    <div className="rt">
      {/* The selection bar covers the hint's slot instead of being inserted above
          the text: it appears on mousedown, and pushing the words down under the
          pointer turned a plain click into a range selection. */}
      <div className={'rt-selslot' + (sel ? ' active' : '')}>
        <p className="hint">
          Drag across words or silences to select · ⌫ cuts the selection · click to seek · ⌘Z undo
        </p>
        {sel && (
          <div className="rt-selbar">
            <span>
              {selCount} item{selCount === 1 ? '' : 's'} selected
            </span>
            <button onClick={cutSelection}>{selRestore ? 'Restore' : 'Cut'}</button>
            <button onClick={() => setSel(null)}>Clear</button>
          </div>
        )}
      </div>
      {data.clips.map((clip, ci) => {
        const tokens = tokensFor(clip)
        const wordPos = new Map<string, number>()
        const silPos = new Map<number, number>()
        for (const t of tokens) {
          if (t.kind === 'word') wordPos.set(pkey(t.segId, t.idx), t.pos)
          else silPos.set(t.start, t.pos)
        }
        const sils = silenceRows(clip)
        // a split half renders only the segments that own words in its window
        const segsInWindow = clip.segments.filter((seg) =>
          seg.words.length
            ? seg.words.some((w) => wordInWindow(clip, w))
            : seg.start < (clip.src_in ?? 0) + clip.duration && seg.end > (clip.src_in ?? 0),
        )
        const items: { start: number; node: ReactNode }[] = [
          ...segsInWindow.map((seg) => ({ start: seg.start, node: segEl(clip, seg, wordPos) })),
          ...sils.map((row) => ({
            start: row.start,
            node: silenceEl(clip, row, silPos.get(row.start) ?? -1),
          })),
        ].sort((a, b) => a.start - b.start)
        return (
          <div key={clip.id} className={'rt-clip' + (clip.id === activeId ? ' active' : '')}>
            <div className="rt-clip-head">
              {ci > 0 && <span className="rt-boundary" title="clip boundary" />}
              <span className="rt-clip-name" title={clip.name}>
                {clip.name}
              </span>
              <button
                className="ts seek"
                title="seek to clip start"
                onClick={() => onSeekClip(clip.id, clip.src_in ?? 0)}
              >
                {fmt(clip.offset)}
              </button>
            </div>
            {clip.no_sound ? (
              <p className="muted rt-row" title={noSoundHint(clip.no_sound)}>
                {NO_SOUND_LABEL}
              </p>
            ) : clip.transcribed ? (
              <>
                {clip.segments.length === 0 && (
                  <p className="muted rt-row">{clip.asset_id ? 'from the library' : 'no words in this clip'}</p>
                )}
                {items.map((it, i) => (
                  <Fragment key={i}>{it.node}</Fragment>
                ))}
              </>
            ) : (
              <p className="muted rt-row">not transcribed yet</p>
            )}
          </div>
        )
      })}
      {menu && (
        <div className="rwt-menu" style={{ left: menu.x, top: menu.y }}>
          <button
            onClick={() => {
              cutSelection()
              setMenu(null)
            }}
          >
            {selRestore ? 'Restore' : 'Cut'} selection
          </button>
          <button
            onClick={() => {
              hideSelection()
              setMenu(null)
            }}
          >
            Remove text only
          </button>
          <button
            onClick={() => {
              const seg = clipById(menu.clipId)?.segments.find((s) => s.id === menu.segId)
              const w = seg?.words[menu.idx]
              if (w) startEdit(menu.clipId, menu.segId, menu.idx, w.text)
              setMenu(null)
            }}
          >
            Edit text
          </button>
          <button
            onClick={() => {
              onSeekClip(menu.clipId, menu.start)
              setMenu(null)
            }}
          >
            Seek here
          </button>
        </div>
      )}
    </div>
  )
})
