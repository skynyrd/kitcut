/** The shorts in playing order (hidden ones last, as the server orders
 *  them): number, title, length, where in the video, the hook, the words
 *  spoken, why Claude chose it and how good it thinks it is, who made it,
 *  and its state (hidden and why, an edge moved by a cut, its file). */
import { memo, useEffect, useRef } from 'react'
import { fmtTime } from '../review/timing'
import type { ShortRow } from './shortsApi'
import { fmtLength, originText, RENDER_STATE_TAG, renderState, scoreText } from './states'

interface Props {
  shorts: ShortRow[]
  selectedId: string | null
  renderingId: string | null
  onSelect: (id: string) => void
}

const Row = memo(function Row({
  s,
  selected,
  rendering,
  onSelect,
}: {
  s: ShortRow
  selected: boolean
  rendering: boolean
  onSelect: (id: string) => void
}) {
  const st = renderState(s)
  const score = s.origin === 'claude' ? scoreText(s.score) : null
  const cls = ['sh-item']
  if (selected) cls.push('selected')
  if (s.hidden) cls.push('is-hidden')
  return (
    <li
      className={cls.join(' ')}
      data-id={s.id}
      role="option"
      aria-selected={selected}
      onClick={() => onSelect(s.id)}
    >
      <div className="sh-item-top">
        <span className="sh-n">{s.number ?? '–'}</span>
        <span className="sh-item-title" title={s.title}>
          {s.title || <span className="muted">(no title)</span>}
        </span>
        <span className="sh-item-len">{fmtLength(s.duration)}</span>
      </div>
      <div className="sh-item-meta">
        {s.out_start != null && s.out_end != null ? (
          <span className="sh-mono">
            {fmtTime(s.out_start)}–{fmtTime(s.out_end)}
          </span>
        ) : (
          <span>not in the video now</span>
        )}
        <span>{originText(s)}</span>
        {score && <span title="How well Claude thinks it works on its own">score {score}</span>}
      </div>
      <div className="sh-tags">
        {rendering ? (
          <span className="rv-tag sh-tag-rendering">rendering…</span>
        ) : (
          <span className={`rv-tag sh-tag-${st}`}>{RENDER_STATE_TAG[st]}</span>
        )}
        {s.start_moved && <span className="rv-tag check">start moved by a cut</span>}
        {s.end_moved && <span className="rv-tag check">end moved by a cut</span>}
      </div>
      {s.hidden && <p className="sh-item-hidden">Hidden: {s.hidden}.</p>}
      {s.hook && <p className="sh-item-hook">{s.hook}</p>}
      {s.text && <p className="sh-item-text">{s.text}</p>}
      {s.origin === 'claude' && s.why && <p className="sh-item-why">Why: {s.why}</p>}
    </li>
  )
})

export function ShortList({ shorts, selectedId, renderingId, onSelect }: Props) {
  const box = useRef<HTMLUListElement>(null)

  // the selected short stays in view (selected with the keys, or a click on the seek bar)
  useEffect(() => {
    if (!selectedId) return
    const items = box.current ? Array.from(box.current.children) : []
    const el = items.find((c) => (c as HTMLElement).dataset.id === selectedId) as HTMLElement | undefined
    el?.scrollIntoView?.({ block: 'nearest' })
  }, [selectedId])

  return (
    <ul className="sh-list" ref={box} role="listbox" aria-label="Shorts">
      {shorts.map((s) => (
        <Row key={s.id} s={s} selected={s.id === selectedId} rendering={s.id === renderingId} onSelect={onSelect} />
      ))}
    </ul>
  )
}
