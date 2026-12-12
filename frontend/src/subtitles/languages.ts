/** The languages of a video's subtitles: the choices offered, and what each
 *  sends (subtitle_store.update_settings: a list of languages, or "only the
 *  spoken one", which follows the transcript). DOM-free. */
import type { LanguageChoice, SubtitleSettings } from './api'

/** The names the server knows (subtitle_translate.LANG_NAMES). */
export const LANG_NAMES: Record<string, string> = {
  tr: 'Turkish',
  en: 'English',
  de: 'German',
  fr: 'French',
  es: 'Spanish',
  it: 'Italian',
  pt: 'Portuguese',
  nl: 'Dutch',
  ru: 'Russian',
  ar: 'Arabic',
  az: 'Azerbaijani',
  ja: 'Japanese',
  ko: 'Korean',
  zh: 'Chinese',
}

export function langName(code: string | null | undefined): string {
  if (!code) return 'unknown'
  return LANG_NAMES[code] ?? code
}

export interface LanguageOption {
  id: string
  label: string
  languages: string[]
  /** only the spoken language, whatever it is */
  auto: boolean
}

function sameList(a: string[], b: string[]): boolean {
  return a.length === b.length && a.every((x, i) => x === b[i])
}

/** For a video spoken in `spoken`: that language, it with a second one, or
 *  only the second one (English for every language but English, which gets
 *  Turkish). A set chosen another way is offered too, as it is. */
export function languageOptions(spoken: string, settings: SubtitleSettings | null): LanguageOption[] {
  const other = spoken === 'en' ? 'tr' : 'en'
  const options: LanguageOption[] = [
    { id: 'spoken', label: langName(spoken), languages: [spoken], auto: true },
    { id: 'both', label: `${langName(spoken)} + ${langName(other)}`, languages: [spoken, other], auto: false },
    { id: 'other', label: langName(other), languages: [other], auto: false },
  ]
  const cur = settings?.languages ?? []
  if (cur.length && !settings?.languages_auto && !options.some((o) => sameList(o.languages, cur))) {
    options.push({ id: 'custom', label: cur.map(langName).join(' + '), languages: cur, auto: false })
  }
  return options
}

/** The option the settings are on now. */
export function currentOption(options: LanguageOption[], settings: SubtitleSettings | null): string | null {
  if (!settings) return null
  if (settings.languages_auto) return 'spoken'
  return options.find((o) => !o.auto && sameList(o.languages, settings.languages))?.id
    ?? options.find((o) => sameList(o.languages, settings.languages))?.id
    ?? null
}

export function choiceOf(option: LanguageOption): LanguageChoice {
  return option.auto ? { auto_languages: true } : { languages: option.languages }
}
