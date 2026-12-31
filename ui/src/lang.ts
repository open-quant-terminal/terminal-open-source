import { EN, RULES } from './en'
import { READS } from './en-team'

export type Lang = 'fr' | 'en'
const saved = localStorage.getItem('lang')
export const lang: Lang = saved === 'fr' || saved === 'en' ? saved : navigator.language.startsWith('fr') ? 'fr' : 'en'
export const locale = lang === 'fr' ? 'fr-FR' : 'en-GB'
export const setLang = (l: Lang) => { localStorage.setItem('lang', l); location.reload() }
document.documentElement.lang = lang

/** Texts still to translate: `untranslated` in the browser console. */
export const missing = new Set<string>()
Object.assign(window, { untranslated: missing })
/** The interface is written in French. In English, each text goes through this table; a text that is not in it is shown as it is. */
export const tr = (s: string): string => plain(english(s))

/** No colon in the interface: "Label : 12" reads "Label 12", and a colon between two sentences becomes a full stop or a comma. Hours (16:30), symbols (binance:BTC) and code have no space after theirs, so they stay. */
export function plain(s: string): string {
  if (!/:(\s|$)/.test(s) || s === ':') return s
  if (/^\s*:\s*$/.test(s)) return ' '
  let out = s.replace(/\s*:(\s*)$/, '$1'), at: RegExpMatchArray | null
  while ((at = out.match(/\s*:\s+(?=\S)/)) && at.index != null) {
    const head = out.slice(0, at.index), tail = out.slice(at.index + at[0].length), before = head.split(/[.,!?;\n]/).at(-1)!.trim().split(/\s+/).length, after = tail.split(/[.!?\n]/)[0].trim().split(/\s+/).length
    out = !head || before < 3 && /^[\d+\-–<{(«"“]/.test(tail) ? `${head} ${tail}` : before > 2 && after > 2 && /^[A-Za-zÀ-ÿ]['’a-zà-ÿ]/.test(tail) ? `${head}. ${tail[0].toUpperCase()}${tail.slice(1)}` : `${head}, ${tail}`
  }
  return out
}

/** The text in the chosen language, as written: for templates whose blanks are not filled yet. */
export function english(s: string): string {
  if (lang === 'fr') return s
  const core = s.trim()
  if (!core) return s
  let out = EN[core]
  if (out === undefined) { const r = RULES.find(([a]) => a.test(core)); if (r) out = core.replace(r[0], r[1]) }
  if (out === undefined) { const k = Object.keys(READS).find(k => core.startsWith(k + ' ')); if (k) out = `${READS[k]} ${english(core.slice(k.length + 1))}` }
  if (out === undefined) { if (/[a-zà-ÿ]{3}/i.test(core)) missing.add(core); return s }
  return s.replace(core, () => out!)
}
