/** The cuts in playing order: the words before, what was taken out, the
 *  words after, how much was removed, the pause left, what the planner was
 *  unsure about. Only the rows in view are drawn (a reel has thousands).
 *  The list follows the playhead unless the person scrolled it themselves. */
import { memo, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { useFitWindow } from '../fitWindow'
import type { PlanSeam } from './planApi'
import { cutWords, flagTexts, KIND_TEXT, type CutFilter } from './cuts'
import { fmtSeconds, fmtTime } from './timing'

const ROW_HEIGHT = 84
const OVERSCAN = 6
const USER_SCROLL_HOLD_MS = 5000 // a scroll by hand keeps the list put this long

interface Props {
  cuts: PlanSeam[] // already filtered, in playing order
  total: number // all cuts
  toCheck: number
  filter: CutFilter
  onFilter: (f: CutFilter) => void
  checked: ReadonlySet<string>
  selectedKey: string | null
  /** the cut at the playhead: the list keeps it in view */
  currentKey: string | null
  numberOf: (key: string) => number // 1-based number of the cut among all
  clipName: (id: string) => string
  onSelect: (key: string) => void
  onToggleChecked: (key: string) => void
}

const Row = memo(function Row({
  seam,
  n,
  top,
  checked,
  selected,
  current,
  onSelect,
  onToggleChecked,
  clipName,
}: {
  seam: PlanSeam
  n: number
  top: number
  checked: boolean
  selected: boolean
  current: boolean
  onSelect: (key: string) => void
  onToggleChecked: (key: string) => void
  clipName: (id: string) => string
}) {
  const w = cutWords(seam, 7)
  const junction = seam.kind === 'junction' && !w.before && !w.after
  const flags = flagTexts(seam.flags)
  const cls = ['rv-cut']
  if (selected) cls.push('selected')
  if (current) cls.push('current')
  if (seam.review && !checked) cls.push('to-check')
  if (checked) cls.push('checked')
  return (
    <li
      className={cls.join(' ')}
      style={{ top, height: ROW_HEIGHT }}
      data-key={seam.key}
      aria-selected={selected}
      role="option"
      onClick={() => onSelect(seam.key)}
    >
      <div className="rv-cut-top">
        <span className="rv-cut-n">{n}</span>
        <span className="rv-cut-time">{fmtTime(seam.cut_at)}</span>
        {seam.review && !checked && <span className="rv-tag check">check</span>}
        {checked && <span className="rv-tag done">checked</span>}
        {seam.adjust && <span className="rv-tag adjusted">changed</span>}
        <span className="rv-cut-kind">{KIND_TEXT[seam.kind]}</span>
        <label className="rv-cut-mark" onClick={(e) => e.stopPropagation()} title="Mark as checked (C)">
          <input
            type="checkbox"
            checked={checked}
            onChange={() => onToggleChecked(seam.key)}
            aria-label={`Cut ${n} checked`}
          />
        </label>
      </div>
      {junction ? (
        <div className="rv-cut-words">
          {clipName(seam.left_clip)} <span className="rv-cutmark">→</span> {clipName(seam.right_clip)}
        </div>
      ) : (
        <div className="rv-cut-words" title={[w.before, w.removed && `[${w.removed}]`, w.after].filter(Boolean).join(' ')}>
          <span className="before">{w.before || '…'}</span>
          {w.removed ? <s className="removed">{w.removed}</s> : <span className="rv-cutmark">|</span>}
          <span className="after">{w.after || '…'}</span>
        </div>
      )}
      <div className="rv-cut-meta">
        <span>{seam.removed_s > 0 ? `${fmtSeconds(seam.removed_s)} removed` : 'nothing removed'}</span>
        <span>pause {fmtSeconds(seam.pause)}</span>
        {flags.length > 0 && (
          <span className="rv-flags" title={flags.join(' · ')}>
            {flags.join(' · ')}
          </span>
        )}
      </div>
    </li>
  )
})

export function CutList(props: Props) {
  const {
    cuts,
    total,
    toCheck,
    filter,
    onFilter,
    checked,
    selectedKey,
    currentKey,
    numberOf,
    clipName,
    onSelect,
    onToggleChecked,
  } = props
  const box = useRef<HTMLDivElement>(null)
  const fitColumn = useFitWindow() // the column ends at the window's edge, wherever the page is scrolled to
  const [scroll, setScroll] = useState(0)
  const [height, setHeight] = useState(600)
  const [following, setFollowing] = useState(true)
  const ours = useRef(false) // the next scroll event is ours
  const lastUserScroll = useRef(0)

  useLayoutEffect(() => {
    const el = box.current
    if (!el) return
    setHeight(el.clientHeight || 600)
    if (typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(() => setHeight(el.clientHeight || 600))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const onScroll = useCallback(() => {
    const el = box.current
    if (!el) return
    setScroll(el.scrollTop)
    if (ours.current) {
      ours.current = false
      return
    }
    lastUserScroll.current = performance.now()
    setFollowing(false)
  }, [])

  const scrollToIndex = useCallback((i: number, how: 'nearest' | 'center') => {
    const el = box.current
    if (!el || i < 0) return
    const top = i * ROW_HEIGHT
    // the part of the list in the window (before the page is scrolled, the
    // list's foot can be below the window's edge)
    const below = typeof window !== 'undefined' ? window.innerHeight - el.getBoundingClientRect().top : Infinity
    const h = Math.max(ROW_HEIGHT, Math.min(el.clientHeight, below))
    let to = el.scrollTop
    if (how === 'center') to = top - h / 2 + ROW_HEIGHT / 2
    else if (top < el.scrollTop) to = top
    else if (top + ROW_HEIGHT > el.scrollTop + h) to = top + ROW_HEIGHT - h
    to = Math.max(0, Math.min(to, cuts.length * ROW_HEIGHT - el.clientHeight))
    if (Math.abs(to - el.scrollTop) < 1) return
    ours.current = true
    el.scrollTop = to
  }, [cuts.length])

  // follow the playhead (unless scrolled by hand a moment ago)
  useEffect(() => {
    if (!currentKey) return
    if (!following && performance.now() - lastUserScroll.current < USER_SCROLL_HOLD_MS) return
    const i = cuts.findIndex((s) => s.key === currentKey)
    if (i < 0) return
    if (!following) setFollowing(true)
    scrollToIndex(i, 'nearest')
  }, [currentKey, cuts, following, scrollToIndex])

  // a selected cut is always brought into view
  useEffect(() => {
    if (!selectedKey) return
    const i = cuts.findIndex((s) => s.key === selectedKey)
    if (i >= 0) scrollToIndex(i, 'nearest')
  }, [selectedKey, cuts, scrollToIndex])

  const first = Math.max(0, Math.floor(scroll / ROW_HEIGHT) - OVERSCAN)
  const last = Math.min(cuts.length, Math.ceil((scroll + height) / ROW_HEIGHT) + OVERSCAN)
  const rows = []
  for (let i = first; i < last; i++) {
    const s = cuts[i]
    rows.push(
      <Row
        key={s.key}
        seam={s}
        n={numberOf(s.key)}
        top={i * ROW_HEIGHT}
        checked={checked.has(s.key)}
        selected={s.key === selectedKey}
        current={s.key === currentKey}
        onSelect={onSelect}
        onToggleChecked={onToggleChecked}
        clipName={clipName}
      />,
    )
  }

  return (
    <section className="panel rv-cuts" aria-label="Cuts" ref={fitColumn}>
      <div className="rv-cuts-head">
        <h2>
          Cuts <span className="rv-count">{total}</span>
        </h2>
        <span className={`rv-to-check${toCheck ? '' : ' none'}`}>{toCheck ? `${toCheck} to check` : 'nothing to check'}</span>
      </div>
      <div className="rv-cuts-tools">
        <div className="seg-toggle" role="group" aria-label="Show">
          <button className={filter === 'all' ? 'active' : ''} onClick={() => onFilter('all')}>
            All
          </button>
          <button className={filter === 'check' ? 'active' : ''} onClick={() => onFilter('check')}>
            To check
          </button>
        </div>
        {!following && (
          <button
            className="rv-link"
            onClick={() => {
              lastUserScroll.current = 0
              setFollowing(true)
              const i = cuts.findIndex((s) => s.key === (currentKey ?? selectedKey))
              if (i >= 0) scrollToIndex(i, 'center')
            }}
          >
            Follow the playhead
          </button>
        )}
      </div>
      <div ref={box} className="rv-cuts-scroll" onScroll={onScroll} role="listbox" aria-label="Cuts in playing order">
        {cuts.length === 0 ? (
          <p className="muted rv-empty">{filter === 'check' ? 'Nothing left to check.' : 'No cuts: the video plays as one piece.'}</p>
        ) : (
          <ul className="rv-cuts-list" style={{ height: cuts.length * ROW_HEIGHT }}>
            {rows}
          </ul>
        )}
      </div>
    </section>
  )
}
