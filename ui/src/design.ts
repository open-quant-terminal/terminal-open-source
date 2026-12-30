let cache: Record<string, string> = {}
/** A colour of the interface, for canvases. Short colours are written in full, since charts add their transparency at the end. */
export const ink = (name: string) => cache[name] ||= getComputedStyle(document.documentElement).getPropertyValue(name).trim().replace(/^#(.)(.)(.)$/, '#$1$1$2$2$3$3')

/** Black or white background, and the colours of the candles. Kept on this computer. */
export type Look = { theme: 'dark' | 'light'; candles: 'soft' | 'classic'; zone: 'Europe/Paris' | 'UTC' }
const read = (): Look => ({ theme: localStorage.getItem('theme') === 'light' ? 'light' : 'dark', candles: localStorage.getItem('candles') === 'classic' ? 'classic' : 'soft', zone: localStorage.getItem('zone') === 'UTC' ? 'UTC' : 'Europe/Paris' })
let look = read()
const heard = new Set<() => void>(), put = () => { Object.assign(document.documentElement.dataset, look); cache = {} }
put()
export const lookNow = () => look
export const onLook = (f: () => void) => { heard.add(f); return () => { heard.delete(f) } }
export function setLook(l: Partial<Look>) { look = { ...look, ...l }; localStorage.setItem('theme', look.theme); localStorage.setItem('candles', look.candles); localStorage.setItem('zone', look.zone); put(); heard.forEach(f => f()) }
