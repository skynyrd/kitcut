// The colour scheme: the system's, or the one fixed with the button in the header.
//
// Two attributes on <html> carry it. data-scheme is the scheme in use, 'dark' or
// 'light': index.css gives its colours by it. data-theme is there only when the
// button fixed one. index.html sets both before the first paint (from the same
// localStorage key), so the page never flashes the other scheme.

export type Theme = 'auto' | 'dark' | 'light'
export type Scheme = 'dark' | 'light'

export const THEME_KEY = 'kitcut.theme'

const ORDER: Theme[] = ['auto', 'dark', 'light']
const LIGHT = '(prefers-color-scheme: light)'

export function readTheme(): Theme {
  try {
    const t = localStorage.getItem(THEME_KEY)
    return t === 'dark' || t === 'light' ? t : 'auto'
  } catch {
    return 'auto'
  }
}

export function saveTheme(theme: Theme): void {
  try {
    if (theme === 'auto') localStorage.removeItem(THEME_KEY)
    else localStorage.setItem(THEME_KEY, theme)
  } catch {
    // no storage: the choice holds until the page is closed
  }
}

/** The system's scheme; dark where it cannot be asked. */
export function systemScheme(): Scheme {
  return typeof window.matchMedia === 'function' && window.matchMedia(LIGHT).matches ? 'light' : 'dark'
}

export function applyTheme(theme: Theme): void {
  const root = document.documentElement
  if (theme === 'auto') delete root.dataset.theme
  else root.dataset.theme = theme
  root.dataset.scheme = theme === 'auto' ? systemScheme() : theme
}

/** Calls back when the system changes its scheme; returns how to stop. */
export function watchSystemScheme(onChange: () => void): () => void {
  if (typeof window.matchMedia !== 'function') return () => {}
  const query = window.matchMedia(LIGHT)
  query.addEventListener('change', onChange)
  return () => query.removeEventListener('change', onChange)
}

export function nextTheme(theme: Theme): Theme {
  return ORDER[(ORDER.indexOf(theme) + 1) % ORDER.length]
}
