import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import {
  deleteLibraryAsset,
  getDropFolder,
  getLibraryTags,
  queryLibrary,
  scanDropFolder,
  setDropFolder,
  updateLibraryAsset,
  uploadLibraryAssets,
  type AssetChanges,
  type AssetKind,
  type DropFolder,
  type DropScan,
  type LibraryAsset,
  type LibrarySort,
  type TagCount,
} from '../api'
import { DropFolderBox } from './DropFolderBox'
import { LibraryCard } from './LibraryCard'
import { LibraryInspector } from './LibraryInspector'
import { isTyping, KIND_LABEL } from './libraryFormat'
import { LinkImport } from './LinkImport'
import './LibraryPanel.css'

const OPEN_KEY = 'kitcut.libraryOpen'
const SORT_KEY = 'kitcut.librarySort'
const TAGS_SHOWN = 8 // tag chips before "more"
const HOVER_DELAY = 250 // ms the pointer rests on a card before it moves
const FOLDER_POLL = 5000 // ms between looks at the drop folder while open

/** MIME type set on drag so the timeline can tell a library card from random
 *  browser drags. The payload is the asset id. */
export const ASSET_DRAG_TYPE = 'application/x-kitcut-asset'

interface Props {
  /** Insert the asset into the open reel (App decides where: after the active
   *  clip, or at the playhead once phase 21 lands). */
  onInsert: (asset: LibraryAsset) => void
  /** Start putting the asset over the video (drawn as a button on every
   *  card only when given). */
  onOverlay?: (asset: LibraryAsset) => void
}

const KINDS: AssetKind[] = ['video', 'gif', 'image', 'audio']
const SORTS: { value: LibrarySort; label: string }[] = [
  { value: 'recent', label: 'Recently used' },
  { value: 'used', label: 'Most used' },
  { value: 'name', label: 'Name' },
  { value: 'added', label: 'Newest' },
]

function readSort(): LibrarySort {
  const v = localStorage.getItem(SORT_KEY)
  return SORTS.some((s) => s.value === v) ? (v as LibrarySort) : 'recent'
}

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

/** Global asset library: memes, reactions, stingers and sounds that live
 *  outside any reel. Search (press / ), filter by kind, favourites and tags,
 *  preview, trim once, then insert with ＋ or by dragging a card onto the
 *  timeline. Files come in by upload, from the drop folder, or from a link. */
export function LibraryPanel({ onInsert, onOverlay }: Props) {
  const [open, setOpen] = useState(() => (localStorage.getItem(OPEN_KEY) ?? '1') === '1')
  const [assets, setAssets] = useState<LibraryAsset[]>([])
  const [loaded, setLoaded] = useState(false)
  const [query, setQuery] = useState('')
  const [kind, setKind] = useState<AssetKind | null>(null)
  const [favOnly, setFavOnly] = useState(false)
  const [tag, setTag] = useState<string | null>(null)
  const [sort, setSort] = useState<LibrarySort>(readSort)
  const [tags, setTags] = useState<TagCount[]>([])
  const [allTags, setAllTags] = useState(false)
  const [selected, setSelected] = useState<LibraryAsset | null>(null)
  const [hoverId, setHoverId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [note, setNote] = useState<string | null>(null) // good news, said once
  const [uploading, setUploading] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [showLink, setShowLink] = useState(false)
  const [folder, setFolder] = useState<DropFolder | null>(null)
  const [scanning, setScanning] = useState(false)
  const [lastScan, setLastScan] = useState<DropScan | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)
  const searchRef = useRef<HTMLInputElement>(null)
  const gridRef = useRef<HTMLUListElement>(null)
  const seq = useRef(0)
  const revision = useRef<number | null>(null)
  const hoverTimer = useRef<number | undefined>(undefined)

  const filtered = !!(query.trim() || kind || favOnly || tag)

  // ---- loading ---------------------------------------------------------------------------

  const load = useCallback(async () => {
    const mine = ++seq.current
    try {
      const [list, tagList] = await Promise.all([
        queryLibrary({ q: query, kind: kind ?? undefined, tag: tag ?? undefined, favorite: favOnly || undefined, sort }),
        getLibraryTags(),
      ])
      if (mine !== seq.current) return // a newer search answered first
      setAssets(list)
      setTags(tagList)
      setLoaded(true)
      setSelected((cur) => (cur ? (list.find((a) => a.id === cur.id) ?? cur) : cur))
    } catch (e) {
      if (mine === seq.current) setError(message(e))
    }
  }, [query, kind, tag, favOnly, sort])

  const loadRef = useRef(load)
  loadRef.current = load
  const refresh = useCallback(() => void loadRef.current(), [])

  useEffect(() => {
    if (!open) return
    // typing waits a moment; a click on a chip answers at once
    const t = window.setTimeout(() => void load(), query ? 120 : 0)
    return () => window.clearTimeout(t)
  }, [open, load, query])

  // the drop folder: looked at while the panel is open (the server picks up
  // new files then); the list reloads when something came in
  useEffect(() => {
    if (!open) return
    let stopped = false
    async function look() {
      if (document.visibilityState === 'hidden') return
      try {
        const f = await getDropFolder()
        if (stopped) return
        setFolder(f)
        // the first look may have brought files in after the first list
        // was made, so it reloads too unless the folder never gave anything
        if (f.revision !== revision.current && (revision.current != null || f.revision > 0)) refresh()
        revision.current = f.revision
      } catch {
        /* the next look will tell */
      }
    }
    void look()
    const t = window.setInterval(() => void look(), FOLDER_POLL)
    window.addEventListener('focus', look)
    return () => {
      stopped = true
      window.clearInterval(t)
      window.removeEventListener('focus', look)
    }
  }, [open, refresh])

  // "/" finds: opens the panel and puts the cursor in the search field
  useEffect(() => {
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key !== '/' || e.metaKey || e.ctrlKey || e.altKey || isTyping(document.activeElement)) return
      e.preventDefault()
      if (searchRef.current) {
        searchRef.current.focus()
        return
      }
      // closed: open it, then focus once the field is there
      setOpen(true)
      localStorage.setItem(OPEN_KEY, '1')
      window.setTimeout(() => searchRef.current?.focus(), 0)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // ---- changes ------------------------------------------------------------------------------

  const patch = useCallback((updated: LibraryAsset) => {
    setAssets((prev) => prev.map((a) => (a.id === updated.id ? updated : a)))
    setSelected((cur) => (cur && cur.id === updated.id ? updated : cur))
  }, [])

  const change = useCallback(
    async (id: string, changes: AssetChanges): Promise<boolean> => {
      setError(null)
      try {
        patch(await updateLibraryAsset(id, changes))
        if (changes.tags || changes.favorite != null) refresh() // tag counts, favourites filter
        return true
      } catch (e) {
        setError(message(e))
        refresh()
        return false
      }
    },
    [patch, refresh],
  )

  const onFavorite = useCallback((a: LibraryAsset) => void change(a.id, { favorite: !a.favorite }), [change])

  const assetsRef = useRef(assets)
  assetsRef.current = assets
  const onSelect = useCallback((id: string) => {
    setNote(null)
    setSelected((cur) => (cur?.id === id ? null : (assetsRef.current.find((a) => a.id === id) ?? null)))
  }, [])

  const onHover = useCallback((id: string | null) => {
    window.clearTimeout(hoverTimer.current)
    if (id == null) setHoverId(null)
    else hoverTimer.current = window.setTimeout(() => setHoverId(id), HOVER_DELAY)
  }, [])
  useEffect(() => () => window.clearTimeout(hoverTimer.current), [])

  // using an asset moves it up in "recently used": ask again once the reel has it
  const afterUse = useCallback(() => window.setTimeout(refresh, 1200), [refresh])
  const insert = useCallback(
    (a: LibraryAsset) => {
      onInsert(a)
      afterUse()
    },
    [onInsert, afterUse],
  )
  const overlay = useMemo(
    () =>
      onOverlay
        ? (a: LibraryAsset) => {
            onOverlay(a)
            afterUse()
          }
        : undefined,
    [onOverlay, afterUse],
  )

  async function onDelete(a: LibraryAsset) {
    if (!confirm(`Delete "${a.name}" from the library?`)) return
    setError(null)
    try {
      await deleteLibraryAsset(a.id)
      setAssets((prev) => prev.filter((x) => x.id !== a.id))
      setSelected((cur) => (cur?.id === a.id ? null : cur))
      refresh()
    } catch (e) {
      // most common refusal: still used — the message says by which reels
      setError(message(e))
    }
  }

  async function onUpload(files: File[]) {
    if (!files.length) return
    setUploading(true)
    setError(null)
    try {
      const added = await uploadLibraryAssets(files)
      await load()
      if (added.length === 1) setSelected(added[0])
    } catch (e) {
      setError(message(e))
    } finally {
      setUploading(false)
    }
  }

  async function onScan() {
    setScanning(true)
    setError(null)
    try {
      let f = await scanDropFolder()
      let total = f.scan ?? null
      // a long first import comes in parts
      while (total?.more) {
        setLastScan(total)
        f = await scanDropFolder()
        const part: DropScan | null = f.scan ?? null
        if (!part) break
        total = {
          ...part,
          imported: [...total.imported, ...part.imported],
          duplicates: [...total.duplicates, ...part.duplicates],
          failed: [...total.failed, ...part.failed],
        }
      }
      setFolder(f)
      revision.current = f.revision
      setLastScan(total)
      refresh()
    } catch (e) {
      setError(message(e))
    } finally {
      setScanning(false)
    }
  }

  async function onChooseFolder(path: string | null) {
    const f = await setDropFolder(path)
    setFolder(f)
    setLastScan(null)
    if (f.exists) void onScan()
  }

  function toggleOpen() {
    setOpen((o) => {
      localStorage.setItem(OPEN_KEY, o ? '0' : '1')
      return !o
    })
  }

  function clearFilters() {
    setQuery('')
    setKind(null)
    setFavOnly(false)
    setTag(null)
  }

  // ← → ↑ ↓ move between cards (two per row), and stay out of the timeline
  function onGridKey(e: KeyboardEvent<HTMLUListElement>) {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) return
    const buttons = Array.from(gridRef.current?.querySelectorAll<HTMLButtonElement>('.lib-card-main') ?? [])
    const i = buttons.indexOf(document.activeElement as HTMLButtonElement)
    if (i < 0) return
    e.preventDefault()
    e.stopPropagation()
    const first = buttons[0]?.getBoundingClientRect().top
    const perRow = Math.max(1, buttons.filter((b) => b.getBoundingClientRect().top === first).length)
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -perRow, ArrowDown: perRow }[e.key] ?? 0
    buttons[Math.max(0, Math.min(buttons.length - 1, i + step))]?.focus()
  }

  const knownTags = useMemo(() => tags.map((t) => t.tag), [tags])
  const visibleTags = allTags ? [...tags] : tags.slice(0, TAGS_SHOWN)
  // the chosen tag stays visible (and can be switched off) whatever its rank
  if (tag && !visibleTags.some((t) => t.tag === tag)) visibleTags.push(tags.find((t) => t.tag === tag) ?? { tag, count: 0 })

  return (
    <div className={`library-panel lib-panel${open ? ' lib-open' : ''}`}>
      <button className="library-head" onClick={toggleOpen} aria-expanded={open}>
        <span className={`library-chevron${open ? ' open' : ''}`}>▸</span>
        <h2>Library</h2>
        <span className="muted">{loaded ? (filtered ? `${assets.length} found` : assets.length) : ''}</span>
      </button>

      {open && (
        <>
          <div className="lib-search">
            <input
              ref={searchRef}
              type="search"
              aria-label="Search the library (press / to come here)"
              placeholder="Search memes…  ( / )"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Escape') {
                  e.stopPropagation()
                  if (query) setQuery('')
                  else e.currentTarget.blur()
                } else if (e.key === 'ArrowDown') {
                  e.preventDefault()
                  gridRef.current?.querySelector<HTMLButtonElement>('.lib-card-main')?.focus()
                } else if (e.key === 'Enter' && assets[0]) {
                  e.preventDefault()
                  setSelected(assets[0])
                }
              }}
            />
          </div>

          <div className="lib-chips" role="group" aria-label="Show only">
            {KINDS.map((k) => (
              <button
                key={k}
                type="button"
                className="lib-chip"
                aria-pressed={kind === k}
                onClick={() => setKind((cur) => (cur === k ? null : k))}
              >
                {KIND_LABEL[k]}
              </button>
            ))}
            <button
              type="button"
              className="lib-chip"
              aria-pressed={favOnly}
              aria-label="Favourites"
              onClick={() => setFavOnly((v) => !v)}
            >
              ★
            </button>
          </div>

          {tags.length > 0 && (
            <div className="lib-chips lib-tag-chips" role="group" aria-label="Tags">
              {visibleTags.map((t) => (
                <button
                  key={t.tag}
                  type="button"
                  className="lib-chip lib-chip-tag"
                  aria-pressed={tag === t.tag}
                  onClick={() => setTag((cur) => (cur === t.tag ? null : t.tag))}
                >
                  #{t.tag}
                  {t.count > 0 && <span className="lib-chip-count">{t.count}</span>}
                </button>
              ))}
              {tags.length > TAGS_SHOWN && (
                <button type="button" className="lib-chip lib-chip-more" onClick={() => setAllTags((v) => !v)}>
                  {allTags ? 'fewer' : `+${tags.length - TAGS_SHOWN} more`}
                </button>
              )}
            </div>
          )}

          <div className="lib-sortbar">
            <label>
              <span className="lib-visually-hidden">Sort by</span>
              <select
                value={sort}
                aria-label="Sort by"
                onChange={(e) => {
                  const v = e.target.value as LibrarySort
                  localStorage.setItem(SORT_KEY, v)
                  setSort(v)
                }}
              >
                {SORTS.map((s) => (
                  <option key={s.value} value={s.value}>
                    {s.label}
                  </option>
                ))}
              </select>
            </label>
            {filtered && (
              <button type="button" className="lib-link-btn" onClick={clearFilters}>
                Show all
              </button>
            )}
          </div>

          {error && (
            <p className="bad lib-error" role="alert">
              {error}
            </p>
          )}
          {note && (
            <p className="lib-hint" role="status">
              {note}
            </p>
          )}

          <ul
            ref={gridRef}
            className={`lib-grid${dragOver ? ' drag-over' : ''}`}
            aria-label="Library assets"
            onKeyDown={onGridKey}
            onDragOver={(e) => {
              // accept OS file drops (uploads); library-card drags pass through
              if (e.dataTransfer.types.includes('Files')) {
                e.preventDefault()
                setDragOver(true)
              }
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              setDragOver(false)
              if (!e.dataTransfer.files.length) return
              e.preventDefault()
              void onUpload(Array.from(e.dataTransfer.files))
            }}
          >
            {assets.map((a) => (
              <LibraryCard
                key={a.id}
                asset={a}
                selected={selected?.id === a.id}
                hovered={hoverId === a.id}
                dragType={ASSET_DRAG_TYPE}
                onSelect={onSelect}
                onHover={onHover}
                onFavorite={onFavorite}
                onInsert={insert}
                onOverlay={overlay}
                onDragEnd={afterUse}
              />
            ))}
            {loaded && !assets.length && (
              <li className="muted lib-empty">
                {filtered
                  ? 'Nothing matches.'
                  : 'No memes yet: add files, drop them into the drop folder, or add one from a link.'}
              </li>
            )}
          </ul>
          <p className="lib-visually-hidden" aria-live="polite">
            {loaded && filtered ? `${assets.length} found` : ''}
          </p>

          {selected && (
            <LibraryInspector
              key={selected.id}
              asset={selected}
              knownTags={knownTags}
              onChange={(changes) => change(selected.id, changes)}
              onInsert={insert}
              onOverlay={overlay}
              onDelete={(a) => void onDelete(a)}
              onClose={() => setSelected(null)}
            />
          )}

          <input
            ref={fileRef}
            type="file"
            accept="video/*,audio/*,image/*"
            multiple
            hidden
            onChange={(e) => {
              const files = e.target.files
              if (files?.length) void onUpload(Array.from(files))
              e.target.value = ''
            }}
          />
          <div className="lib-add">
            <button
              type="button"
              className="library-upload"
              onClick={() => fileRef.current?.click()}
              disabled={uploading}
            >
              {uploading ? 'uploading…' : '+ Add files'}
            </button>
            <button
              type="button"
              className="library-upload"
              aria-expanded={showLink}
              onClick={() => {
                setNote(null)
                setShowLink((v) => !v)
              }}
            >
              Add from link…
            </button>
          </div>
          {showLink && (
            <LinkImport
              onClose={() => setShowLink(false)}
              onDone={(a, existing) => {
                setShowLink(false)
                setSelected(a)
                setNote(existing ? `Already in the library as “${a.name}”: nothing was added.` : null)
                refresh()
              }}
            />
          )}

          <DropFolderBox
            folder={folder}
            scanning={scanning}
            lastScan={lastScan}
            onScan={() => void onScan()}
            onChoose={onChooseFolder}
          />
        </>
      )}
    </div>
  )
}
