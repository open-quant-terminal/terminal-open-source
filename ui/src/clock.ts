import { lookNow } from './design'

/** Prices are stored in UTC. The screens show Paris time, or UTC on demand: one choice for the whole terminal. */
export const place = () => lookNow().zone === 'UTC' ? 'UTC' : 'Paris'
let daily = false
/** Bars of a day or more carry a date, not an hour: turning them into local time would move them. */
export const setDaily = (v: boolean) => { daily = v }
const made = new Map<string, Intl.DateTimeFormat>()
const format = (zone: string) => { let f = made.get(zone); if (!f) made.set(zone, f = new Intl.DateTimeFormat('en-GB', { timeZone: zone, year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23' })); return f }
export function parts(ms: number, zone: string = lookNow().zone) {
  const o: Record<string, string> = {}; for (const p of format(zone).formatToParts(ms)) o[p.type] = p.value
  return { date: `${o.year}-${o.month}-${o.day}`, time: `${o.hour}:${o.minute}`, second: o.second }
}
/** Date and hour of an instant written by the server, in the chosen place. */
export function day(s: string) {
  if (s.length <= 10) return s
  const ms = Date.parse(/(Z|[+-]\d\d:?\d\d)$/.test(s) ? s : s.replace(' ', 'T') + 'Z')
  if (Number.isNaN(ms)) return s.slice(0, 16).replace('T', ' ')
  if (daily && ms % 86400000 === 0) return s.slice(0, 10)
  const p = parts(ms); return `${p.date} ${p.time}`
}
export const dayOf = (seconds: number) => day(new Date(seconds * 1000).toISOString())
/** The same clock on the axis of a price chart. */
export const axis = (step: number) => {
  const zone = step >= 86400 ? 'UTC' : lookNow().zone
  return {
    localization: { timeFormatter: (t: number) => { const p = parts(t * 1000, zone); return step >= 86400 ? p.date : `${p.date} ${p.time}` } },
    tick: (t: number, kind: number) => { const p = parts(t * 1000, zone), [y, m, d] = p.date.split('-'); return kind === 0 ? y : kind === 1 ? `${m}/${y}` : kind === 2 ? `${+d}/${m}` : p.time },
  }
}
