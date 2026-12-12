import { describe, expect, it } from 'vitest'
import { ChangeQueue } from '../review/changeQueue'

/** A server whose answers come when the test says so. */
function slowServer() {
  const sent: { key: string; body: number }[] = []
  const waiting: { resolve: (v: string) => void; reject: (e: Error) => void }[] = []
  const send = (key: string, body: number) =>
    new Promise<string>((resolve, reject) => {
      sent.push({ key, body })
      waiting.push({ resolve, reject })
    })
  const answer = async (v = 'ok') => {
    waiting.shift()!.resolve(v)
    await new Promise((r) => setTimeout(r, 0))
  }
  const refuse = async (why: string) => {
    waiting.shift()!.reject(new Error(why))
    await new Promise((r) => setTimeout(r, 0))
  }
  return { sent, send, answer, refuse, open: () => waiting.length }
}

describe('changes sent one at a time, the latest winning', () => {
  it('sends one change at a time', async () => {
    const s = slowServer()
    const q = new ChangeQueue<number, string>({ send: s.send })
    q.push('cut:a', 1)
    q.push('cut:b', 2)
    expect(s.sent).toEqual([{ key: 'cut:a', body: 1 }])
    expect(s.open()).toBe(1)
    await s.answer()
    expect(s.sent.map((x) => x.key)).toEqual(['cut:a', 'cut:b'])
    await s.answer()
    expect(q.busy).toBe(false)
  })

  it('sends only the latest of changes to the same thing made while waiting', async () => {
    const s = slowServer()
    const answers: [string, number, boolean][] = []
    const q = new ChangeQueue<number, string>({
      send: s.send,
      onAnswer: (a, _key, body, last) => answers.push([a, body, last]),
    })
    q.push('cut:a', 1) // on its way
    q.push('cut:a', 2) // waits
    q.push('cut:b', 10)
    q.push('cut:a', 3) // replaces 2, keeps its place before cut:b
    expect(q.pending('cut:a')).toBe(3)
    expect(q.pending('cut:b')).toBe(10)
    await s.answer('p1')
    await s.answer('p2')
    await s.answer('p3')
    expect(s.sent).toEqual([
      { key: 'cut:a', body: 1 },
      { key: 'cut:a', body: 3 },
      { key: 'cut:b', body: 10 },
    ])
    expect(answers).toEqual([
      ['p1', 1, false],
      ['p2', 3, false],
      ['p3', 10, true],
    ])
    expect(q.pending('cut:a')).toBeUndefined()
  })

  it('reports a refused change and goes on with the next', async () => {
    const s = slowServer()
    const errors: string[] = []
    const q = new ChangeQueue<number, string>({
      send: s.send,
      onError: (e, key) => errors.push(`${key}: ${(e as Error).message}`),
    })
    q.push('settings', 1)
    q.push('cut:a', 2)
    await s.refuse('no such cut in this video')
    expect(errors).toEqual(['settings: no such cut in this video'])
    expect(s.sent.map((x) => x.body)).toEqual([1, 2])
    await s.answer()
    expect(q.busy).toBe(false)
  })

  it('says when it is busy and when everything has landed', async () => {
    const s = slowServer()
    const busy: boolean[] = []
    const q = new ChangeQueue<number, string>({ send: s.send, onBusy: (b) => busy.push(b) })
    let idle = false
    await q.idle()
    q.push('a', 1)
    q.push('b', 2)
    void q.idle().then(() => (idle = true))
    expect(busy).toEqual([true])
    await s.answer()
    expect(idle).toBe(false)
    await s.answer()
    expect(busy).toEqual([true, false])
    expect(idle).toBe(true)
    q.push('a', 3)
    expect(busy).toEqual([true, false, true])
    await s.answer()
    expect(busy).toEqual([true, false, true, false])
  })
})
