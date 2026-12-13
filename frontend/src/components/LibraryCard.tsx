import { memo, useState } from 'react'
import { libraryMediaUrl, libraryThumbUrl, type LibraryAsset } from '../api'
import { releaseOnUnmount } from '../media'
import { fmtDuration, KIND_ICON, KIND_LABEL, trimmedLength } from './libraryFormat'

/** MIME type prefix carrying an asset's kind while it is dragged
 *  (`application/x-kitcut-asset-kind-gif`, …): drop targets can only see
 *  the types during a drag, not the data. */
export const ASSET_KIND_DRAG_PREFIX = 'application/x-kitcut-asset-kind-'

/** Assets found to have no thumbnail (a sound without a cover picture):
 *  their cards show the icon straight away instead of asking again every
 *  time the grid is filtered. */
const noThumb = new Set<string>()

interface Props {
  asset: LibraryAsset
  selected: boolean
  /** the one card that shows a moving preview while the pointer rests on it */
  hovered: boolean
  dragType: string
  onSelect: (id: string) => void
  onHover: (id: string | null) => void
  onFavorite: (asset: LibraryAsset) => void
  onInsert: (asset: LibraryAsset) => void
  onOverlay?: (asset: LibraryAsset) => void
  onDragEnd: () => void
}

/** One asset in the library grid: thumbnail with its length, name, star,
 *  and the ways to use it (＋ insert as a clip for videos, put over the
 *  video when the host offers it). Dragging it onto the timeline inserts it. */
export const LibraryCard = memo(function LibraryCard({
  asset: a,
  selected,
  hovered,
  dragType,
  onSelect,
  onHover,
  onFavorite,
  onInsert,
  onOverlay,
  onDragEnd,
}: Props) {
  const [thumbFailed, setThumbFailed] = useState(() => noThumb.has(a.id))
  const length = trimmedLength(a)
  const label = `${a.name}, ${KIND_LABEL[a.kind].toLowerCase()}${length != null ? `, ${fmtDuration(length)}` : ''}`
  const start = a.trim_in ?? 0
  const end = a.trim_out ?? a.duration ?? 0

  let picture
  if (hovered && a.kind === 'video') {
    picture = (
      <video
        ref={releaseOnUnmount}
        className="lib-thumb-media"
        src={`${libraryMediaUrl(a.id)}#t=${start},${end}`}
        autoPlay
        muted
        loop
        playsInline
        onTimeUpdate={(e) => {
          const v = e.currentTarget
          if (end && v.currentTime >= end) v.currentTime = start
        }}
      />
    )
  } else if (hovered && a.kind === 'gif') {
    picture = <img className="lib-thumb-media" src={libraryMediaUrl(a.id)} alt="" />
  } else if (!thumbFailed) {
    // sound files have one only when they carry a cover picture
    picture = (
      <img
        className="lib-thumb-media"
        src={libraryThumbUrl(a.id)}
        alt=""
        loading="lazy"
        decoding="async"
        onError={() => {
          noThumb.add(a.id)
          setThumbFailed(true)
        }}
      />
    )
  } else {
    picture = <span className="lib-thumb-icon" aria-hidden="true">{KIND_ICON[a.kind]}</span>
  }

  return (
    <li
      className={`lib-card${selected ? ' selected' : ''}`}
      draggable
      onDragStart={(e) => {
        e.dataTransfer.setData(dragType, a.id)
        e.dataTransfer.setData(ASSET_KIND_DRAG_PREFIX + a.kind, a.id)
        e.dataTransfer.setData('text/plain', a.id)
        e.dataTransfer.effectAllowed = 'copy'
      }}
      onDragEnd={(e) => {
        if (e.dataTransfer.dropEffect !== 'none') onDragEnd()
      }}
      onMouseEnter={() => onHover(a.id)}
      onMouseLeave={() => onHover(null)}
    >
      <button
        type="button"
        className="lib-card-main"
        aria-label={`Preview ${label}`}
        aria-pressed={selected}
        title={a.tags?.length ? `${a.name} — #${a.tags.join(' #')}` : a.name}
        onClick={() => onSelect(a.id)}
        onFocus={() => onHover(null)}
      >
        <span className="lib-thumb">
          {picture}
          {length != null && <span className="lib-badge lib-dur">{fmtDuration(length)}</span>}
          {a.kind !== 'video' && <span className="lib-badge lib-kind">{KIND_LABEL[a.kind]}</span>}
        </span>
        <span className="lib-card-name">{a.name}</span>
      </button>
      <button
        type="button"
        className={`lib-star${a.favorite ? ' on' : ''}`}
        aria-label={`Favourite: ${a.name}`}
        aria-pressed={!!a.favorite}
        title={a.favorite ? 'Remove from favourites' : 'Add to favourites'}
        onClick={() => onFavorite(a)}
      >
        {a.favorite ? '★' : '☆'}
      </button>
      <span className="lib-card-actions">
        {a.kind === 'video' && (
          <button
            type="button"
            className="lib-insert"
            aria-label={`Insert ${a.name} into the reel at the playhead`}
            title="Insert into the reel at the playhead"
            onClick={() => onInsert(a)}
          >
            ＋
          </button>
        )}
        {onOverlay && (
          <button
            type="button"
            className="lib-over"
            aria-label={`Put ${a.name} over the video`}
            title="Put over the video"
            onClick={() => onOverlay(a)}
          >
            ⧉
          </button>
        )}
      </span>
    </li>
  )
})
