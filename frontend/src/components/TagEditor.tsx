import { useId, useState } from 'react'
import { foldTag, splitTags } from './libraryFormat'

interface Props {
  tags: string[]
  /** every tag in the library, offered while typing */
  known: string[]
  onChange: (tags: string[]) => void
}

/** Tags as removable chips plus a field to add more (Enter or a comma adds;
 *  Backspace in the empty field removes the last one). */
export function TagEditor({ tags, known, onChange }: Props) {
  const [draft, setDraft] = useState('')
  const listId = useId()

  function add(text: string) {
    const have = new Set(tags.map(foldTag))
    const fresh = splitTags(text).filter((t) => {
      const k = foldTag(t)
      if (have.has(k)) return false
      have.add(k)
      return true
    })
    setDraft('')
    if (fresh.length) onChange([...tags, ...fresh])
  }

  return (
    <div className="lib-tag-editor">
      {tags.map((t) => (
        <span key={t} className="lib-tag">
          #{t}
          <button
            type="button"
            className="lib-tag-remove"
            aria-label={`Remove tag ${t}`}
            onClick={() => onChange(tags.filter((x) => x !== t))}
          >
            ×
          </button>
        </span>
      ))}
      <input
        className="lib-tag-input"
        aria-label="Add a tag"
        placeholder={tags.length ? 'add tag' : 'add tags, e.g. reaction'}
        value={draft}
        list={listId}
        onChange={(e) => {
          const v = e.target.value
          if (v.includes(',')) add(v)
          else setDraft(v)
        }}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            e.preventDefault()
            add(draft)
          } else if (e.key === 'Backspace' && !draft && tags.length) {
            onChange(tags.slice(0, -1))
          }
        }}
        onBlur={() => draft.trim() && add(draft)}
      />
      <datalist id={listId}>
        {known
          .filter((k) => !tags.some((t) => foldTag(t) === foldTag(k)))
          .map((k) => (
            <option key={k} value={k} />
          ))}
      </datalist>
    </div>
  )
}
