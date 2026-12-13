import { describe, expect, it, vi } from 'vitest'
import { EditHistory, historyAction, isTypingTarget, type EditEntry } from '../editHistory'

/** A tiny model: a value per "clip" and an entry that sets it from → to. */
function setter(state: Map<string, number>, log: string[], clip: string, from: number, to: number): EditEntry {
  state.set(clip, to)
  return {
    label: `${clip}:${from}->${to}`,
    undo: () => {
      log.push(`undo ${clip}`)
      state.set(clip, from)
    },
    redo: () => {
      log.push(`redo ${clip}`)
      state.set(clip, to)
    },
  }
}

const deferred = () => {
  let resolve!: () => void
  const promise = new Promise<void>((r) => (resolve = r))
  return { promise, resolve }
}

describe('EditHistory', () => {
  it('undoes exactly the most recent edit, whichever panel recorded it', async () => {
    const h = new EditHistory()
    const state = new Map<string, number>()
    const log: string[] = []
    h.record(setter(state, log, 'transcript', 0, 1))
    h.record(setter(state, log, 'timeline', 0, 1))

    expect(await h.undo()).toBe(true)
    expect(state.get('timeline')).toBe(0)
    expect(state.get('transcript')).toBe(1) // untouched by the first undo
    expect(await h.undo()).toBe(true)
    expect(state.get('transcript')).toBe(0)
    expect(log).toEqual(['undo timeline', 'undo transcript'])
    expect(await h.undo()).toBe(false) // nothing left
  })

  it('redoes in reverse order of undo', async () => {
    const h = new EditHistory()
    const state = new Map<string, number>()
    const log: string[] = []
    h.record(setter(state, log, 'a', 0, 1))
    h.record(setter(state, log, 'b', 0, 1))
    await h.undo()
    await h.undo()
    expect(await h.redo()).toBe(true)
    expect(state.get('a')).toBe(1)
    expect(state.get('b')).toBe(0)
    expect(await h.redo()).toBe(true)
    expect(state.get('b')).toBe(1)
    expect(await h.redo()).toBe(false)
    expect(log).toEqual(['undo b', 'undo a', 'redo a', 'redo b'])
  })

  it('a new edit drops the redo branch', async () => {
    const h = new EditHistory()
    const state = new Map<string, number>()
    const log: string[] = []
    h.record(setter(state, log, 'a', 0, 1))
    await h.undo()
    expect(h.canRedo).toBe(true)
    h.record(setter(state, log, 'b', 0, 1))
    expect(h.canRedo).toBe(false)
    expect(await h.redo()).toBe(false)
  })

  it('reports canUndo / canRedo', async () => {
    const h = new EditHistory()
    expect(h.canUndo).toBe(false)
    expect(h.canRedo).toBe(false)
    h.record({ label: 'x', undo: () => {}, redo: () => {} })
    expect(h.canUndo).toBe(true)
    await h.undo()
    expect(h.canUndo).toBe(false)
    expect(h.canRedo).toBe(true)
  })

  it('keeps at most `limit` entries, dropping the oldest', async () => {
    const h = new EditHistory(3)
    const undone: number[] = []
    for (let i = 0; i < 5; i++) h.record({ label: String(i), undo: () => undone.push(i), redo: () => {} })
    while (await h.undo()) {
      /* drain */
    }
    expect(undone).toEqual([4, 3, 2])
  })

  it('runs async steps one at a time, in the order requested', async () => {
    const h = new EditHistory()
    const log: string[] = []
    const gates = [deferred(), deferred()]
    h.record({
      label: 'first',
      undo: async () => {
        log.push('undo first: start')
        await gates[0].promise
        log.push('undo first: end')
      },
      redo: () => {},
    })
    h.record({
      label: 'second',
      undo: async () => {
        log.push('undo second: start')
        await gates[1].promise
        log.push('undo second: end')
      },
      redo: () => {},
    })
    // two quick presses: the second must not start before the first finishes
    const p1 = h.undo()
    const p2 = h.undo()
    await Promise.resolve()
    await Promise.resolve()
    expect(log).toEqual(['undo second: start'])
    gates[1].resolve()
    await p1
    expect(log).toEqual(['undo second: start', 'undo second: end', 'undo first: start'])
    gates[0].resolve()
    await p2
    expect(log).toEqual([
      'undo second: start',
      'undo second: end',
      'undo first: start',
      'undo first: end',
    ])
  })

  it('an undo waits for the edit’s own in-flight write', async () => {
    const h = new EditHistory()
    const log: string[] = []
    const write = deferred()
    const applied = write.promise.then(() => {
      log.push('edit written')
    })
    h.record({ label: 'e', undo: () => log.push('undo'), redo: () => {} }, applied)
    const p = h.undo()
    await Promise.resolve()
    expect(log).toEqual([])
    write.resolve()
    await p
    expect(log).toEqual(['edit written', 'undo'])
  })

  it('a failed in-flight write does not block or report through the history', async () => {
    const onError = vi.fn()
    const h = new EditHistory(100, onError)
    const undo = vi.fn()
    h.record({ label: 'e', undo, redo: () => {} }, Promise.reject(new Error('net')))
    await h.undo()
    expect(undo).toHaveBeenCalledTimes(1)
    expect(onError).not.toHaveBeenCalled()
  })

  it('a failing step is reported and the queue keeps going', async () => {
    const onError = vi.fn()
    const h = new EditHistory(100, onError)
    const after = vi.fn()
    h.record({ label: 'ok', undo: after, redo: () => {} })
    h.record({
      label: 'bad',
      undo: () => {
        throw new Error('boom')
      },
      redo: () => {},
    })
    await h.undo()
    await h.undo()
    expect(onError).toHaveBeenCalledTimes(1)
    expect(after).toHaveBeenCalledTimes(1)
  })

  it('entries keep their own target: undo applies to that clip, not the current one', async () => {
    const h = new EditHistory()
    const writes: string[] = []
    let active = 'clip-a'
    const editOn = (clip: string) =>
      h.record({
        label: clip,
        undo: () => writes.push(`restore ${clip}`),
        redo: () => writes.push(`reapply ${clip}`),
      })
    editOn(active)
    active = 'clip-b' // the user moves to another clip / page
    editOn(active)
    active = 'clip-c'
    await h.undo()
    await h.undo()
    await h.redo()
    expect(writes).toEqual(['restore clip-b', 'restore clip-a', 'reapply clip-a'])
  })

  it('clear() forgets both stacks', async () => {
    const h = new EditHistory()
    const undo = vi.fn()
    h.record({ label: 'a', undo, redo: () => {} })
    h.record({ label: 'b', undo, redo: () => {} })
    await h.undo()
    h.clear()
    expect(h.canUndo).toBe(false)
    expect(h.canRedo).toBe(false)
    expect(await h.undo()).toBe(false)
    expect(undo).toHaveBeenCalledTimes(1)
  })

  it('idle() resolves after every queued step', async () => {
    const h = new EditHistory()
    const gate = deferred()
    let done = false
    h.record({
      label: 'slow',
      undo: async () => {
        await gate.promise
        done = true
      },
      redo: () => {},
    })
    void h.undo()
    const idle = h.idle()
    gate.resolve()
    await idle
    expect(done).toBe(true)
  })

  it('recordQueued: the entry is undoable at once, its write runs after queued steps', async () => {
    const h = new EditHistory()
    const log: string[] = []
    const gate = deferred()
    h.record({ label: 'a', undo: () => {}, redo: () => {} }, gate.promise.then(() => log.push('write a')))
    const entry: EditEntry = {
      label: 'b',
      undo: () => log.push('undo b'),
      redo: () => log.push('redo b'),
    }
    const performed = h.recordQueued(entry, () => log.push('write b'))
    expect(h.isLatest(entry)).toBe(true)
    void h.undo() // asked for before either write has landed
    expect(log).toEqual([])
    gate.resolve()
    await performed
    await h.idle()
    expect(log).toEqual(['write a', 'write b', 'undo b'])
    expect(h.isLatest(entry)).toBe(false)
    expect(h.canRedo).toBe(true)
  })

  it('recordQueued drops the redo branch; a failed write is reported', async () => {
    const onError = vi.fn()
    const h = new EditHistory(100, onError)
    h.record({ label: 'a', undo: () => {}, redo: () => {} })
    await h.undo()
    await h.recordQueued({ label: 'b', undo: () => {}, redo: () => {} }, () =>
      Promise.reject(new Error('boom')),
    )
    expect(h.canRedo).toBe(false)
    expect(onError).toHaveBeenCalledTimes(1)
  })

  it('run() queues a step without recording it', async () => {
    const h = new EditHistory()
    const log: string[] = []
    const gate = deferred()
    h.recordQueued({ label: 'a', undo: () => {}, redo: () => {} }, () => gate.promise.then(() => log.push('a')))
    const ran = h.run(() => log.push('more'))
    gate.resolve()
    await ran
    expect(log).toEqual(['a', 'more'])
    expect(h.canUndo).toBe(true)
    await h.undo()
    expect(h.canUndo).toBe(false) // only the one entry
  })
})

describe('historyAction', () => {
  const ev = (key: string, mods: { meta?: boolean; ctrl?: boolean; shift?: boolean } = {}) => ({
    key,
    metaKey: !!mods.meta,
    ctrlKey: !!mods.ctrl,
    shiftKey: !!mods.shift,
  })

  it('maps ⌘Z / Ctrl+Z to undo', () => {
    expect(historyAction(ev('z', { meta: true }))).toBe('undo')
    expect(historyAction(ev('z', { ctrl: true }))).toBe('undo')
  })

  it('maps ⇧⌘Z / Ctrl+Shift+Z and ⌘Y / Ctrl+Y to redo', () => {
    expect(historyAction(ev('Z', { meta: true, shift: true }))).toBe('redo')
    expect(historyAction(ev('Z', { ctrl: true, shift: true }))).toBe('redo')
    expect(historyAction(ev('y', { meta: true }))).toBe('redo')
    expect(historyAction(ev('y', { ctrl: true }))).toBe('redo')
  })

  it('ignores keys without ⌘/Ctrl and unrelated shortcuts', () => {
    expect(historyAction(ev('z'))).toBeNull()
    expect(historyAction(ev('Z', { shift: true }))).toBeNull()
    expect(historyAction(ev('s', { meta: true }))).toBeNull()
    expect(historyAction(ev('Backspace', { meta: true }))).toBeNull()
  })
})

describe('isTypingTarget', () => {
  it('is true for text fields and false otherwise', () => {
    expect(isTypingTarget(document.createElement('input'))).toBe(true)
    expect(isTypingTarget(document.createElement('textarea'))).toBe(true)
    expect(isTypingTarget(document.createElement('div'))).toBe(false)
    expect(isTypingTarget(document.body)).toBe(false)
    expect(isTypingTarget(null)).toBe(false)
  })

  it('leaves ⌘Z to the history on inputs that take no text (a slider just moved)', () => {
    const input = (type: string) => {
      const el = document.createElement('input')
      el.type = type
      return el
    }
    expect(isTypingTarget(input('range'))).toBe(false)
    expect(isTypingTarget(input('checkbox'))).toBe(false)
    expect(isTypingTarget(input('text'))).toBe(true)
    expect(isTypingTarget(input('number'))).toBe(true)
    expect(isTypingTarget(input('search'))).toBe(true)
  })
})
