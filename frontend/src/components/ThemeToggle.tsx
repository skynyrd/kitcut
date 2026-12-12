import { useEffect, useState, type ReactNode } from 'react'
import { applyTheme, nextTheme, readTheme, saveTheme, watchSystemScheme, type Theme } from '../theme'

const NAME: Record<Theme, string> = {
  auto: 'follows the system',
  dark: 'dark',
  light: 'light',
}

// a half disc for the system's scheme, a moon, a sun
const ICON: Record<Theme, ReactNode> = {
  auto: (
    <>
      <circle cx="8" cy="8" r="5.6" fill="none" stroke="currentColor" strokeWidth="1.5" />
      <path d="M8 2.4a5.6 5.6 0 0 1 0 11.2z" fill="currentColor" />
    </>
  ),
  dark: <path d="M13.4 9.7A5.7 5.7 0 0 1 6.3 2.6a5.7 5.7 0 1 0 7.1 7.1z" fill="currentColor" />,
  light: (
    <>
      <circle cx="8" cy="8" r="3" fill="currentColor" />
      <path
        d="M8 1.2v1.9M8 12.9v1.9M1.2 8h1.9M12.9 8h1.9M3.2 3.2l1.35 1.35M11.45 11.45l1.35 1.35M3.2 12.8l1.35-1.35M11.45 4.55l1.35-1.35"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
      />
    </>
  ),
}

/** The header's button for the colour scheme: system → dark → light. */
export function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>(readTheme)

  useEffect(() => {
    applyTheme(theme)
    // following the system: follow it when it changes, too
    if (theme === 'auto') return watchSystemScheme(() => applyTheme('auto'))
  }, [theme])

  return (
    <button
      className="theme-toggle"
      title={`Colours: ${NAME[theme]}. Click to change.`}
      aria-label={`Colours: ${NAME[theme]}`}
      onClick={() => {
        const next = nextTheme(theme)
        saveTheme(next)
        setTheme(next)
      }}
    >
      <svg viewBox="0 0 16 16" aria-hidden="true">
        {ICON[theme]}
      </svg>
    </button>
  )
}
