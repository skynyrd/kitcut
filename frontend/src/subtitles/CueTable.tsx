/** The subtitles in time order, one row per subtitle with the languages side
 *  by side, the server's flags in plain words, and the text edited in place.
 *  Only the rows in view are drawn (an hour of video has over a thousand). */
import { memo, useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { fmtTime } from '../review/timing'
import type { Cue, CueRules } from './api'
import { flagTexts } from './flags'
import type { CellEdit, Column, CueRow, RowFilter } from './rows'

export const ROW_HEIGHT = 72
export const EDIT_EXTRA = 110 // the row being edited is this much taller (until its editor is measured)
const ROW_PAD = 14 // the row's padding and border around the editor
const OVERSCAN = 6
const USER_SCROLL_HOLD_MS = 4000 // a scroll by hand keeps the list put this long

export interface Editing {
  rowId: string
  col: number
  edit: CellEdit
}

interface Props {
  rows: CueRow[] // already filtered
  total: number
  toLook: number
  columns: Column[]
  rules: Partial<CueRules>
  filter: RowFilter
  onFilter: (f: RowFilter) => void
  selectedId: string | null
  currentId: string | null // the subtitle at the playhead
  following: boolean // keep the playhead's row in view (while playing)
  editing: Editing | null
  draft: string
  problem: string | null
  saving: boolean
  pending: ReadonlySet<string> // rows whose words were changed: the subtitles are being built again
  active: boolean
  onActivate: () => void
  onSelect: (id: string) => void
  onStartEdit: (rowId: string, col: number) => void
  onDraft: (text: string) => void
  onSave: () => void
  onCancel: () => void
  onReset: (rowId: string, col: number) => void
  onOpenEditor: () => void
}

function CellText({ cue, rules, col }: { cue: Cue | null; rules: Partial<CueRules>; col: Column }) {
  if (!cue) return <div className="st-cell-text muted">–</div>
  const flags = flagTexts(cue.flags, rules)
  return (
    <>
      <div className={`st-cell-text${col.kind === 'source' ? ' muted' : ''}`} lang={cue.lang || col.lang}>
        {cue.lines.length ? cue.lines.map((l, i) => <div key={i}>{l}</div>) : <span className="muted">(none)</span>}
      </div>
      {(flags.length > 0 || cue.origin === 'edited' || cue.origin === 'same_language') && (
        <div className="st-cell-meta">
          {cue.origin === 'edited' && <span className="rv-tag adjusted">changed by hand</span>}
          {cue.origin === 'same_language' && <span className="muted">spoken in {col.name}</span>}
          {flags.length > 0 && <span className="st-flags">{flags.join(' · ')}</span>}
        </div>
      )}
    </>
  )
}

function CellEditor(props: {
  col: Column
  editing: Editing
  draft: string
  problem: string | null
  saving: boolean
  onDraft: (t: string) => void
  onSave: () => void
  onCancel: () => void
  onReset: () => void
  onOpenEditor: () => void
  onHeight: (h: number) => void
}) {
  const { editing, col, onHeight } = props
  const area = useRef<HTMLTextAreaElement>(null)
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    area.current?.focus()
    area.current?.select()
  }, [editing.rowId, editing.col])
  // the row grows with what the editor shows (a problem, the buttons wrapping)
  useEffect(() => {
    const el = box.current
    if (!el || typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(() => onHeight(el.offsetHeight))
    ro.observe(el)
    return () => ro.disconnect()
  }, [onHeight, editing.edit.kind])
  if (editing.edit.kind === 'none') {
    return (
      <div ref={box} className="st-editor" onClick={(e) => e.stopPropagation()}>
        <p className="st-hint">{editing.edit.reason}</p>
        <div className="st-editor-buttons">
          {editing.edit.editor && (
            <button className="rv-btn" onClick={props.onOpenEditor}>
              Open in the editor
            </button>
          )}
          <button className="rv-btn subtle" onClick={props.onCancel}>
            Close
          </button>
        </div>
      </div>
    )
  }
  const words = editing.edit.kind === 'words'
  const edited = editing.edit.cue.origin === 'edited'
  return (
    <div ref={box} className="st-editor" onClick={(e) => e.stopPropagation()}>
      <textarea
        ref={area}
        value={props.draft}
        rows={2}
        lang={col.lang}
        aria-label={`${col.name} text`}
        onChange={(e) => props.onDraft(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault()
            props.onSave()
          } else if (e.key === 'Escape') {
            e.preventDefault()
            props.onCancel()
          }
        }}
      />
      <div className="st-editor-buttons">
        <button className="rv-btn" onClick={props.onSave} disabled={props.saving}>
          {props.saving ? 'Saving…' : 'Save'}
        </button>
        <button className="rv-btn subtle" onClick={props.onCancel}>
          Cancel
        </button>
        {edited && (
          <button className="rv-btn subtle" onClick={props.onReset} disabled={props.saving}>
            Back to Claude’s text
          </button>
        )}
        <span className="muted st-hint">
          {words ? 'Fixes the spelling of the words in the transcript.' : 'Line breaks are made for you.'} Enter saves, Esc
          goes back.
        </span>
      </div>
      {props.problem && (
        <p className="bad st-note" role="alert">
          {props.problem}{' '}
          {words && /editor/.test(props.problem) && (
            <button className="rv-link" onClick={props.onOpenEditor}>
              Open in the editor
            </button>
          )}
        </p>
      )}
    </div>
  )
}

const Row = memo(function Row({
  row,
  top,
  height,
  columns,
  rules,
  selected,
  current,
  pending,
  editCol,
  editor,
  onSelect,
  onStartEdit,
}: {
  row: CueRow
  top: number
  height: number
  columns: Column[]
  rules: Partial<CueRules>
  selected: boolean
  current: boolean
  pending: boolean
  editCol: number
  editor: ReactNode
  onSelect: (id: string) => void
  onStartEdit: (rowId: string, col: number) => void
}) {
  const cls = ['st-row']
  if (selected) cls.push('selected')
  if (current) cls.push('current')
  if (row.look) cls.push('look')
  return (
    <li
      className={cls.join(' ')}
      style={{ top, height, gridTemplateColumns: `var(--st-time-w) repeat(${columns.length}, minmax(0, 1fr))` }}
      data-id={row.id}
      role="option"
      aria-selected={selected}
      onClick={() => onSelect(row.id)}
    >
      <div className="st-time">
        <span className="st-row-n">{row.n}</span>
        <span>{fmtTime(row.start)}</span>
        {pending && <span className="st-saving">updating…</span>}
      </div>
      {columns.map((col, i) => (
        <div
          key={col.lang + col.kind}
          className={`st-cell${editCol === i ? ' editing' : ''}`}
          onDoubleClick={(e) => {
            e.stopPropagation()
            onStartEdit(row.id, i)
          }}
        >
          {editCol === i ? (
            editor
          ) : (
            <>
              <CellText cue={row.cells[i]} rules={rules} col={col} />
              {col.kind !== 'source' && row.cells[i] && (
                <button
                  className="st-pen"
                  title={`Change the ${col.name} text`}
                  aria-label={`Change the ${col.name} text of subtitle ${row.n}`}
                  onClick={(e) => {
                    e.stopPropagation()
                    onStartEdit(row.id, i)
                  }}
                >
                  ✎
                </button>
              )}
            </>
          )}
        </div>
      ))}
    </li>
  )
})

export function CueTable(props: Props) {
  const { rows, columns, editing, selectedId, currentId } = props
  const box = useRef<HTMLDivElement>(null)
  const [scroll, setScroll] = useState(0)
  const [height, setHeight] = useState(600)
  const ours = useRef(false)
  const lastUserScroll = useRef(0)
  const [editorH, setEditorH] = useState(0)

  useLayoutEffect(() => {
    const el = box.current
    if (!el) return
    setHeight(el.clientHeight || 600)
    if (typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(() => setHeight(el.clientHeight || 600))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const editIndex = editing ? rows.findIndex((r) => r.id === editing.rowId) : -1
  const extra = editorH > 0 ? Math.max(0, editorH + ROW_PAD - ROW_HEIGHT) : EDIT_EXTRA
  const topOf = useCallback(
    (i: number) => i * ROW_HEIGHT + (editIndex >= 0 && i > editIndex ? extra : 0),
    [editIndex, extra],
  )
  const total = rows.length * ROW_HEIGHT + (editIndex >= 0 ? extra : 0)

  const onScroll = useCallback(() => {
    const el = box.current
    if (!el) return
    setScroll(el.scrollTop)
    if (ours.current) {
      ours.current = false
      return
    }
    lastUserScroll.current = performance.now()
  }, [])

  const scrollToIndex = useCallback(
    (i: number) => {
      const el = box.current
      if (!el || i < 0) return
      const top = topOf(i)
      const h = i === editIndex ? ROW_HEIGHT + extra : ROW_HEIGHT
      const head = 30 // the sticky column titles
      let to = el.scrollTop
      if (top < el.scrollTop) to = top
      else if (top + h > el.scrollTop + el.clientHeight - head) to = top + h - el.clientHeight + head
      to = Math.max(0, to)
      if (Math.abs(to - el.scrollTop) < 1) return
      ours.current = true
      el.scrollTop = to
      setScroll(to)
    },
    [topOf, editIndex, extra],
  )

  // the selected subtitle is always brought into view
  useEffect(() => {
    if (selectedId) scrollToIndex(rows.findIndex((r) => r.id === selectedId))
  }, [selectedId, rows, scrollToIndex])

  // while playing, the playhead's subtitle stays in view (unless scrolled by hand a moment ago)
  useEffect(() => {
    if (!props.following || !currentId) return
    if (performance.now() - lastUserScroll.current < USER_SCROLL_HOLD_MS) return
    scrollToIndex(rows.findIndex((r) => r.id === currentId))
  }, [currentId, props.following, rows, scrollToIndex])

  const first = Math.max(0, Math.floor(scroll / ROW_HEIGHT) - OVERSCAN)
  const last = Math.min(rows.length, Math.ceil((scroll + height) / ROW_HEIGHT) + OVERSCAN)
  const items = []
  for (let i = first; i < last; i++) {
    const r = rows[i]
    const isEdit = i === editIndex && editing
    items.push(
      <Row
        key={r.id}
        row={r}
        top={topOf(i)}
        height={isEdit ? ROW_HEIGHT + extra : ROW_HEIGHT}
        columns={columns}
        rules={props.rules}
        selected={r.id === selectedId}
        current={r.id === currentId}
        pending={props.pending.has(r.id)}
        editCol={isEdit ? isEdit.col : -1}
        editor={
          isEdit ? (
            <CellEditor
              col={columns[isEdit.col]}
              editing={isEdit}
              draft={props.draft}
              problem={props.problem}
              saving={props.saving}
              onDraft={props.onDraft}
              onSave={props.onSave}
              onCancel={props.onCancel}
              onReset={() => props.onReset(isEdit.rowId, isEdit.col)}
              onOpenEditor={props.onOpenEditor}
              onHeight={setEditorH}
            />
          ) : null
        }
        onSelect={props.onSelect}
        onStartEdit={props.onStartEdit}
      />,
    )
  }

  return (
    <div className={`st-table${props.active ? ' st-active' : ''}`} onMouseDown={props.onActivate}>
      <div className="st-table-tools">
        <div className="seg-toggle" role="group" aria-label="Show">
          <button className={props.filter === 'all' ? 'active' : ''} onClick={() => props.onFilter('all')}>
            All <span className="st-n">{props.total}</span>
          </button>
          <button className={props.filter === 'look' ? 'active' : ''} onClick={() => props.onFilter('look')}>
            Only the ones to look at <span className="st-n">{props.toLook}</span>
          </button>
        </div>
        <span className="muted st-hint">↑ ↓ move · Space plays · E changes the text{columns.length > 1 ? ' · T the translation' : ''}</span>
      </div>
      <div
        className="st-cols"
        style={{ gridTemplateColumns: `var(--st-time-w) repeat(${columns.length}, minmax(0, 1fr))` }}
        aria-hidden
      >
        <span>Time</span>
        {columns.map((c) => (
          <span key={c.lang + c.kind}>
            {c.name}
            {c.kind === 'source' ? ' (spoken, not a subtitle)' : c.kind === 'translation' ? ' (translation)' : ''}
          </span>
        ))}
      </div>
      <div ref={box} className="st-scroll" onScroll={onScroll} role="listbox" aria-label="Subtitles in time order">
        {rows.length === 0 ? (
          <p className="muted st-empty">{props.filter === 'look' ? 'Nothing to look at: no subtitle is flagged.' : 'No subtitles.'}</p>
        ) : (
          <ul className="st-rows" style={{ height: total }}>
            {items}
          </ul>
        )}
      </div>
    </div>
  )
}
