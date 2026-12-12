/** Changes sent to the server one at a time, the latest wins.
 *
 *  Every change is the whole wanted state of one thing (a cut, the feel, an
 *  overlay), named by a key. While a request is on its way, newer changes
 *  wait; a newer change of the same key replaces the waiting one (only the
 *  latest state matters), changes of different keys keep their order. So
 *  clicks faster than answers are never lost and never land out of order.
 *  Framework-free. */

export interface QueueHooks<B, R> {
  /** Send one change; resolves with the server's answer. */
  send: (key: string, body: B) => Promise<R>
  /** An answer came. `last`: nothing else waits (the state is settled). */
  onAnswer?: (answer: R, key: string, body: B, last: boolean) => void
  /** A change was refused or failed. */
  onError?: (error: unknown, key: string, body: B, last: boolean) => void
  /** Busy (something waits or is on its way) or idle again. */
  onBusy?: (busy: boolean) => void
}

export class ChangeQueue<B, R> {
  private readonly hooks: QueueHooks<B, R>
  private waiting = new Map<string, B>()
  private flying: { key: string; body: B } | null = null
  private idleWaiters: (() => void)[] = []

  constructor(hooks: QueueHooks<B, R>) {
    this.hooks = hooks
  }

  get busy(): boolean {
    return this.flying !== null || this.waiting.size > 0
  }

  /** The state of `key` this queue will leave on the server: the waiting
   *  change, else the one on its way, else undefined. */
  pending(key: string): B | undefined {
    if (this.waiting.has(key)) return this.waiting.get(key)
    if (this.flying?.key === key) return this.flying.body
    return undefined
  }

  push(key: string, body: B): void {
    const wasBusy = this.busy
    this.waiting.set(key, body) // a waiting change of the same key keeps its place, with the new body
    if (!wasBusy) this.hooks.onBusy?.(true)
    if (!this.flying) void this.next()
  }

  /** Resolves when nothing waits and nothing is on its way. */
  idle(): Promise<void> {
    if (!this.busy) return Promise.resolve()
    return new Promise((resolve) => this.idleWaiters.push(resolve))
  }

  private async next(): Promise<void> {
    const first = this.waiting.entries().next()
    if (first.done) {
      this.flying = null
      this.hooks.onBusy?.(false)
      const waiters = this.idleWaiters
      this.idleWaiters = []
      for (const w of waiters) w()
      return
    }
    const [key, body] = first.value
    this.waiting.delete(key)
    this.flying = { key, body }
    try {
      const answer = await this.hooks.send(key, body)
      this.hooks.onAnswer?.(answer, key, body, this.waiting.size === 0)
    } catch (e) {
      this.hooks.onError?.(e, key, body, this.waiting.size === 0)
    }
    await this.next()
  }
}
