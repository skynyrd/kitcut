import { afterEach, describe, expect, it, vi } from 'vitest'
import { render } from '@testing-library/react'
import { fitHeight, useFitWindow } from '../fitWindow'

afterEach(() => {
  vi.restoreAllMocks()
})

describe('a column that ends inside the window', () => {
  it('runs from where its top is to the bottom of the window, less the gap', () => {
    expect(fitHeight(118, 900, 12)).toBe(770) // the page at its top: under the header
    expect(fitHeight(12, 900, 12)).toBe(876) // scrolled: stuck at the top of the window
    expect(fitHeight(-300, 900, 12)).toBe(876) // pushed up by the end of the page: not higher than the window
    expect(fitHeight(2000, 900, 12)).toBe(0)
  })

  it('follows the page as it scrolls and the window as it changes, and stops when it is gone', () => {
    let top = 118
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(() => ({ top }) as DOMRect)
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation((fn) => {
      fn(0)
      return 0
    })
    vi.stubGlobal('innerHeight', 900)
    function Column() {
      return <aside data-testid="col" ref={useFitWindow()} />
    }
    const { getByTestId, unmount } = render(<Column />)
    const col = getByTestId('col')
    expect(col.style.getPropertyValue('--fit-h')).toBe('770px')
    top = 12
    window.dispatchEvent(new Event('scroll'))
    expect(col.style.getPropertyValue('--fit-h')).toBe('876px')
    vi.stubGlobal('innerHeight', 700)
    window.dispatchEvent(new Event('resize'))
    expect(col.style.getPropertyValue('--fit-h')).toBe('676px')
    unmount()
    top = 300
    window.dispatchEvent(new Event('scroll'))
    expect(col.style.getPropertyValue('--fit-h')).toBe('676px')
    vi.unstubAllGlobals()
  })
})
