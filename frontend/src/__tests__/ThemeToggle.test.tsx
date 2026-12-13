import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { ThemeToggle } from '../components/ThemeToggle'
import { THEME_KEY, nextTheme, readTheme } from '../theme'

// what the button fixed (nothing while the system is followed), and the scheme in use
const fixed = () => document.documentElement.dataset.theme
const scheme = () => document.documentElement.dataset.scheme

/** A system that is in the light or the dark scheme and can change its mind. */
function system(light: boolean) {
  const listeners = new Set<() => void>()
  const query = {
    matches: light,
    addEventListener: (_: string, fn: () => void) => listeners.add(fn),
    removeEventListener: (_: string, fn: () => void) => listeners.delete(fn),
  }
  vi.stubGlobal('matchMedia', () => query)
  return {
    turn(toLight: boolean) {
      query.matches = toLight
      for (const fn of [...listeners]) fn()
    },
    listeners,
  }
}

describe('ThemeToggle', () => {
  beforeEach(() => {
    localStorage.removeItem(THEME_KEY)
    delete document.documentElement.dataset.theme
    delete document.documentElement.dataset.scheme
  })
  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
  })

  it('follows the system until it is clicked, then goes dark, light and back', () => {
    system(true)
    render(<ThemeToggle />)
    expect(fixed()).toBeUndefined()
    expect(scheme()).toBe('light')

    fireEvent.click(screen.getByRole('button', { name: 'Colours: follows the system' }))
    expect([fixed(), scheme()]).toEqual(['dark', 'dark'])
    expect(localStorage.getItem(THEME_KEY)).toBe('dark')

    fireEvent.click(screen.getByRole('button', { name: 'Colours: dark' }))
    expect([fixed(), scheme()]).toEqual(['light', 'light'])
    expect(localStorage.getItem(THEME_KEY)).toBe('light')

    fireEvent.click(screen.getByRole('button', { name: 'Colours: light' }))
    expect(fixed()).toBeUndefined()
    expect(scheme()).toBe('light')
    expect(localStorage.getItem(THEME_KEY)).toBeNull()
    expect(screen.getByRole('button', { name: 'Colours: follows the system' })).toBeTruthy()
  })

  it('changes with the system while it follows it, and not once a scheme is fixed', () => {
    const os = system(false)
    render(<ThemeToggle />)
    expect(scheme()).toBe('dark')

    os.turn(true)
    expect(scheme()).toBe('light')
    os.turn(false)
    expect(scheme()).toBe('dark')

    fireEvent.click(screen.getByRole('button', { name: 'Colours: follows the system' }))
    expect(os.listeners.size).toBe(0)
    os.turn(true)
    expect(scheme()).toBe('dark')
  })

  it('is dark where the system cannot be asked', () => {
    vi.stubGlobal('matchMedia', undefined)
    render(<ThemeToggle />)
    expect(scheme()).toBe('dark')
  })

  it('starts from the scheme that was fixed before', () => {
    system(false)
    localStorage.setItem(THEME_KEY, 'light')
    render(<ThemeToggle />)
    expect([fixed(), scheme()]).toEqual(['light', 'light'])
    expect(screen.getByRole('button', { name: 'Colours: light' })).toBeTruthy()
  })

  it('takes anything else in storage as the system’s scheme', () => {
    localStorage.setItem(THEME_KEY, 'purple')
    expect(readTheme()).toBe('auto')
    expect(nextTheme('light')).toBe('auto')
  })
})
