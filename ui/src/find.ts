type Named = { name: string; label: string; what?: string; words?: string; group?: string }
const flat = (s: string) => s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[’']/g, ' ')
/** Every word typed must be found, whatever the order, the accents and the capitals. Name first, then the other names, then the description. */
export function find<T extends Named>(list: T[], q: string): T[] {
  const typed = flat(q).trim(); if (!typed) return list
  const parts = typed.split(/\s+/), glued = typed.replace(/[^a-z0-9]/g, '')
  const score = (i: T) => {
    const name = flat(i.name), label = flat(i.label), words = flat(i.words ?? ''), all = `${name} ${label} ${words} ${flat(i.what ?? '')}`, has = (text: string) => parts.every(p => text.split(/[^a-z0-9+%/]+/).some(w => w.startsWith(p)))
    if (name === glued) return 0
    if (words.split(',').some(w => w.trim() === typed) || label === typed) return 1
    if (name.startsWith(glued)) return 2
    if (has(`${name} ${label}`)) return 3
    if (has(words)) return 4
    if (glued.length > 2 && name.includes(glued)) return 5
    if (has(all)) return 6
    return parts.every(p => p.length > 3 && all.includes(p)) ? 7 : 9
  }
  return list.map(i => [score(i), i] as const).filter(x => x[0] < 9).sort((a, b) => a[0] - b[0] || a[1].name.length - b[1].name.length).map(x => x[1])
}

const KNOWN = 'VWAP ORBNY OPENRANGE RSI MACD SMA EMA BBANDS ATR SUPERTREND ICHIMOKU STOCH ADX VWAPBANDS ANCHOREDVWAP DONCHIAN KELTNER FVGZONE ORDERBLOCK BOSCHOCH SWEEP VPROFILE PIVOT PREVDAY SESSION FIBO OBV MFI CCI SAR WMA HMA VWMA STOCHRSI WILLR SQZMOM CVD RVOL HA'.split(' ')
/** The indicators everybody knows come first. */
export const known = <T extends Named>(list: T[]) => { const at = new Map(KNOWN.map((n, i) => [n, i])); return [...list].sort((a, b) => (at.get(a.name) ?? 99) - (at.get(b.name) ?? 99)) }
