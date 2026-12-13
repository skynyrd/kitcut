/** One edit history for the whole editor (transcript + timeline).
 *
 *  Each panel records an entry right after it applies an edit; the entry carries
 *  both directions as closures over the target it was made on (clip id, states),
 *  so undoing works whatever clip is active or timeline page is shown. Steps run
 *  one at a time, in the order they were asked for: a step that writes to the
 *  server finishes before the next one starts, so a fast ⌘Z ⌘Z never lets two
 *  writes to the same clip land out of order. Framework-free on purpose. */

export interface EditEntry {
  /** short description, for debugging */
  label: string
  /** restore the state from before the edit (may return a promise) */
  undo: () => unknown
  /** apply the edit again (may return a promise) */
  redo: () => unknown
}

export type HistoryAction = 'undo' | 'redo'

const isThenable = (x: unknown): x is PromiseLike<unknown> =>
  !!x && typeof (x as PromiseLike<unknown>).then === 'function'

export class EditHistory {
  readonly limit: number
  private done: EditEntry[] = []
  private undone: EditEntry[] = []
  private tail: Promise<void> = Promise.resolve()
  private readonly onError?: (err: unknown) => void

  constructor(limit = 100, onError?: (err: unknown) => void) {
    this.limit = limit
    this.onError = onError
  }

  get canUndo(): boolean {
    return this.done.length > 0
  }

  get canRedo(): boolean {
    return this.undone.length > 0
  }

  /** Record an edit that has just been applied; drops the redo branch. Pass the
   *  edit's own in-flight write as `applied` so an undo waits for it (its errors
   *  are the caller's to report). */
  record(entry: EditEntry, applied?: unknown): void {
    this.done.push(entry)
    if (this.done.length > this.limit) this.done.splice(0, this.done.length - this.limit)
    this.undone = []
    if (isThenable(applied)) {
      const write = applied
      this.enqueue(() => Promise.resolve(write).catch(() => {}))
    }
  }

  /** Record an edit whose write has not started yet: the entry goes on the stack
   *  now, `perform` runs in the queue once the steps before it are done (for a
   *  write that must see the server state those steps leave). */
  recordQueued(entry: EditEntry, perform: () => unknown): Promise<void> {
    this.record(entry)
    return this.enqueue(perform)
  }

  /** Run `step` in the queue without recording anything (e.g. a further write
   *  that belongs to the latest entry). */
  run(step: () => unknown): Promise<void> {
    return this.enqueue(step)
  }

  /** True when `entry` is the most recent edit (the next one ⌘Z would undo). */
  isLatest(entry: EditEntry): boolean {
    return this.done[this.done.length - 1] === entry
  }

  /** Undo the most recent edit. The stacks move immediately (so repeated presses
   *  each take the next entry); the step itself runs after any queued ones.
   *  Resolves false when there was nothing to undo. */
  undo(): Promise<boolean> {
    const entry = this.done.pop()
    if (!entry) return Promise.resolve(false)
    this.undone.push(entry)
    return this.enqueue(() => entry.undo()).then(() => true)
  }

  /** Redo the most recently undone edit; resolves false when there is none. */
  redo(): Promise<boolean> {
    const entry = this.undone.pop()
    if (!entry) return Promise.resolve(false)
    this.done.push(entry)
    return this.enqueue(() => entry.redo()).then(() => true)
  }

  /** Forget every entry (e.g. another project was opened). Steps already
   *  queued still run. */
  clear(): void {
    this.done = []
    this.undone = []
  }

  /** Resolves once every queued step has finished. */
  idle(): Promise<void> {
    return this.tail
  }

  private enqueue(step: () => unknown): Promise<void> {
    const run = this.tail
      .then(step)
      .then(
        () => undefined,
        (err) => {
          this.onError?.(err)
        },
      )
    this.tail = run
    return run
  }
}

/** ⌘Z / Ctrl+Z → undo; ⇧⌘Z / Ctrl+Shift+Z / ⌘Y / Ctrl+Y → redo; else null. */
export function historyAction(ev: {
  key: string
  metaKey: boolean
  ctrlKey: boolean
  shiftKey: boolean
}): HistoryAction | null {
  if (!(ev.metaKey || ev.ctrlKey)) return null
  const k = ev.key.toLowerCase()
  if (k === 'z') return ev.shiftKey ? 'redo' : 'undo'
  if (k === 'y') return 'redo'
  return null
}

// inputs that take no typed text: ⌘Z there is ours (e.g. right after moving a slider)
const NON_TEXT_INPUTS = new Set([
  'range',
  'checkbox',
  'radio',
  'button',
  'submit',
  'reset',
  'color',
  'file',
  'image',
])

/** True while focus is in a text field, where ⌘Z belongs to the field itself. */
export function isTypingTarget(el: Element | null): boolean {
  if (!el) return false
  const h = el as HTMLElement
  if (h.tagName === 'INPUT') return !NON_TEXT_INPUTS.has((h as HTMLInputElement).type)
  return h.tagName === 'TEXTAREA' || !!h.isContentEditable
}
