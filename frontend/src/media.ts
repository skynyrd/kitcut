import { useCallback } from 'react'

/** Let go of what a <video> or <audio> element is downloading.
 *
 *  A browser opens only six connections to the server at a time. A media
 *  element holds one while it loads, and goes on holding it while it waits
 *  with a full buffer; an element taken out of the page keeps it until the
 *  browser collects the element, many seconds later. A handful of those and
 *  every other request of the app waits in line behind them.
 *
 *  Emptying the element gives its connection back at once. */
export function releaseMedia(el: HTMLMediaElement | null | undefined): void {
  if (!el) return
  try {
    el.pause()
    el.removeAttribute('src')
    el.load()
  } catch {
    /* nothing to let go of */
  }
}

/** The same, once the element has really left the page: asked while React
 *  takes it out, checked right after. (In development React takes every ref
 *  away once and gives it straight back, to test the cleanup: that element
 *  is still in the page and keeps its source.) */
export function releaseWhenGone(el: HTMLMediaElement): void {
  queueMicrotask(() => {
    if (!el.isConnected) releaseMedia(el)
  })
}

/** A ref for a media element that only has to be emptied when it leaves the page. */
export function releaseOnUnmount(el: HTMLMediaElement | null): (() => void) | undefined {
  if (!el) return undefined
  return () => releaseWhenGone(el)
}

/** The same for an element the component also keeps in a ref of its own. */
export function useMediaRef<T extends HTMLMediaElement>(ref: { current: T | null }) {
  return useCallback(
    (el: T | null): (() => void) | undefined => {
      ref.current = el
      if (!el) return undefined
      return () => {
        if (ref.current === el) ref.current = null
        releaseWhenGone(el)
      }
    },
    [ref],
  )
}
