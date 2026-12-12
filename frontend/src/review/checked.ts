/** Cuts the editor marked "checked", remembered per reel in this browser. */

const PREFIX = 'kitcut.checkedCuts.'

export function loadChecked(reelId: string): Set<string> {
  try {
    const raw = localStorage.getItem(PREFIX + reelId)
    const list = raw ? JSON.parse(raw) : []
    return new Set(Array.isArray(list) ? list.filter((k): k is string => typeof k === 'string') : [])
  } catch {
    return new Set()
  }
}

export function saveChecked(reelId: string, keys: ReadonlySet<string>): void {
  try {
    if (keys.size) localStorage.setItem(PREFIX + reelId, JSON.stringify([...keys]))
    else localStorage.removeItem(PREFIX + reelId)
  } catch {
    /* private mode or full: just not remembered */
  }
}

/** The set with `key` switched on or off (a new set: React sees the change). */
export function toggled(keys: ReadonlySet<string>, key: string, on?: boolean): Set<string> {
  const next = new Set(keys)
  const want = on ?? !next.has(key)
  if (want) next.add(key)
  else next.delete(key)
  return next
}
