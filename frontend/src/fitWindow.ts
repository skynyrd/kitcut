/** A sticky column that always ends inside the window.
 *
 *  A column as high as the window (`height: calc(100vh - 24px)`) only fits
 *  once the page is scrolled past its header: at the top of the page its
 *  foot, and whatever is shown there, is below the window's edge. The ref
 *  from `useFitWindow` keeps the CSS variable `--fit-h` (px) on its element
 *  at the height from where the element's top is now to the bottom of the
 *  window, less `gap`; the style sheet uses it with the full height as the
 *  fallback: `height: var(--fit-h, calc(100vh - 24px))`. */
import { useCallback } from 'react'

export function fitHeight(top: number, windowHeight: number, gap: number): number {
  // (a sticky element that its container pushes up has a top above the window's: it is not higher for that)
  return Math.max(0, Math.round(windowHeight - Math.max(gap, top) - gap))
}

export function useFitWindow(gap = 12): (el: HTMLElement | null) => (() => void) | undefined {
  return useCallback(
    (el: HTMLElement | null) => {
      if (!el) return undefined
      let frame = 0
      const fit = () => {
        frame = 0
        el.style.setProperty('--fit-h', `${fitHeight(el.getBoundingClientRect().top, window.innerHeight, gap)}px`)
      }
      const ask = () => {
        if (!frame) frame = requestAnimationFrame(fit)
      }
      fit()
      window.addEventListener('scroll', ask, { passive: true })
      window.addEventListener('resize', ask)
      // what is above the column can change its height (a banner, the processing panel)
      const watch = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(ask)
      watch?.observe(document.body)
      return () => {
        if (frame) cancelAnimationFrame(frame)
        window.removeEventListener('scroll', ask)
        window.removeEventListener('resize', ask)
        watch?.disconnect()
      }
    },
    [gap],
  )
}
