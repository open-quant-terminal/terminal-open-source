import { useEffect, useState } from 'react'
import { api } from './api'
import { parts } from './clock'
import { ink } from './design'

export type Level = [price: number, amount: number]
export type Shot = { at: number; mid: number; bid: number; ask: number; low: number; high: number; bids: Level[]; asks: Level[] }
/** Milliseconds, price, quantity, 1 when the buyer crossed the spread and -1 when it was the seller. */
export type Trade = [ms: number, price: number, amount: number, side: 1 | -1]
export type Near = Record<string, { buy: number; sell: number; imbalance: number | null } | null>
export type Facts = { day_pct?: number | null; volume_usd?: number | null; high?: number | null; low?: number | null; oi_usd?: number | null; funding_pct?: number | null; year_pct?: number | null; oracle?: number | null }
type Answer = { step: number | null; unit: string; now: number; every: number; holes: number; error: string | null; books: Shot[]; trades: Trade[]; trade: number; near: Near; facts: Facts; how: 'polling' | 'websocket'; delay_ms: number | null; silent: number | null }
export type Desk = Omit<Answer, 'books' | 'trades' | 'step'> & { step: number; shots: Shot[]; trades: Trade[] }

/** What the screen can go back to: twenty minutes of book, and the trades that go with it. */
export const KEEP = 1200
const PAST = 1800, MOST = 40000

/** Asks the terminal what is new, once a second while the screen is open. The recording itself is done by the terminal, which stops alone when nobody asks any more. */
export function useDesk(venue: string, pair: string) {
  const [desk, set] = useState<Desk>(), [why, setWhy] = useState('')
  useEffect(() => {
    let on = true, id = 0, since = Date.now() / 1000 - KEEP, trade = 0, shots: Shot[] = [], trades: Trade[] = []
    const ask = () => api<Answer>(`/openfeeds/flow?venue=${venue}&pair=${encodeURIComponent(pair)}&since=${since}&trade=${trade}`).then(a => {
      if (!on) return
      if (a.trade < trade) { trades = []; shots = [] } // the terminal was started again
      since = a.now; trade = a.trade
      const have = shots.at(-1)?.at ?? 0
      shots = [...shots, ...a.books.filter(b => b.at > have)].filter(b => b.at > a.now - KEEP)
      if (a.trades.length) { const sorted = a.trades.every((t, i) => t[0] >= ((i ? a.trades[i - 1] : trades.at(-1))?.[0] ?? 0)); trades = [...trades, ...a.trades]; if (!sorted) trades.sort((x, y) => x[0] - y[0]) }
      if (trades.length > MOST || trades.length && trades[0][0] < (a.now - PAST - 120) * 1000) trades = trades.filter(t => t[0] > (a.now - PAST) * 1000).slice(-MOST)
      set({ ...a, step: a.step ?? 0, shots, trades }); setWhy(a.error ?? '')
    }).catch(e => on && setWhy(e.message)).finally(() => { if (on) id = window.setTimeout(ask, shots.length ? 1000 : 400) })
    ask()
    return () => { on = false; clearTimeout(id) }
  }, [venue, pair])
  return { desk, why }
}

export type Order = { at: number; price: number; amount: number; usd: number; side: 1 | -1 }
/** One order often meets several others: its pieces carry the same millisecond and side, and are added up. */
export function orders(trades: Trade[]): Order[] {
  const out: Order[] = []
  for (const [at, price, amount, side] of trades) {
    const l = out.at(-1)
    if (l && l.at === at && l.side === side) { l.amount += amount; l.usd += amount * price; l.price = l.usd / l.amount } else out.push({ at, price, amount, usd: amount * price, side })
  }
  return out
}
/** Size from which an order counts as big: the largest hundredth of those seen, and never less than ten times the usual one. */
export function bigFrom(list: Order[]) {
  if (list.length < 25) return Infinity
  const s = list.map(o => o.usd).sort((a, b) => a - b)
  return Math.max(s[Math.floor(s.length * .99)], s[Math.floor(s.length / 2)] * 10, 1000)
}

export type Wall = { side: 1 | -1; price: number; amount: number; usd: number; far: number; age: number; whole: boolean; heavy: boolean }
/** The prices where the most waits. `heavy` from three times the usual quantity of its side. The age is the time since when at least 60% of it has been there without a break, as far as the recording goes. */
export function walls(shots: Shot[], step: number): Wall[] {
  const last = shots.at(-1); if (!last) return []
  const all: [Level, 1 | -1, boolean][] = []
  for (const [key, side] of [['bids', 1], ['asks', -1]] as const) {
    const near = last[key].filter(l => Math.abs(l[0] - last.mid) < step * 60), usual = near.map(l => l[1]).sort((a, b) => a - b)[Math.floor(near.length / 2)] ?? 0, least = usual * 3
    for (const l of near) all.push([l, side, usual > 0 && l[1] >= least])
  }
  return all.sort((a, b) => b[0][0] * b[0][1] - a[0][0] * a[0][1]).slice(0, 12).map(([[price, amount], side, heavy]) => {
      const key = side > 0 ? 'bids' : 'asks'
      let i = shots.length - 1, holes = 0, from = last.at
      for (; i >= 0 && holes < 3; i--) { const l = shots[i][key].find(x => Math.abs(x[0] - price) < step / 9); if (l && l[1] >= amount * .6) { from = shots[i].at; holes = 0 } else holes++ }
      return { side, price, amount, usd: amount * price, far: (price / last.mid - 1) * 100, age: last.at - from, whole: from === shots[0].at, heavy }
  })
}

export const sum = (trades: Trade[], from: number) => { let buy = 0, sell = 0; for (let i = trades.length - 1; i >= 0 && trades[i][0] >= from; i--) if (trades[i][3] > 0) buy += trades[i][1] * trades[i][2]; else sell += trades[i][1] * trades[i][2]; return { buy, sell } }

const cut = (v: number, d: number) => v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }).replaceAll(',', ' ')
/** A quantity in at most five signs. */
export const qty = (v: number) => { const a = Math.abs(v); return a > 0 && a < .0001 ? '<0.0001' : a >= 1e6 ? cut(v / 1e6, a >= 1e7 ? 0 : 1) + 'M' : a >= 1e4 ? cut(v / 1e3, a >= 1e5 ? 0 : 1) + 'K' : cut(v, a >= 100 ? 0 : a >= 10 ? 1 : a >= 1 || !a ? 2 : a >= .001 ? 3 : 4) }
export const signed = (v: number) => (v > 0 ? '+' : v < 0 ? '−' : '') + qty(Math.abs(v))
export const digits = (step: number) => step >= 1 ? 0 : Math.min(8, Math.ceil(-Math.log10(step) - 1e-9))
export const price = (v: number, d: number) => cut(v, d)
export const clock = (seconds: number, precise = true) => { const p = parts(seconds * 1000); return precise ? `${p.time}:${p.second}` : p.time }
export const lasted = (s: number) => s < 60 ? `${Math.round(s)} s` : s < 3600 ? `${Math.floor(s / 60)} min` : `${Math.floor(s / 3600)} h`

/** 1, 2 or 5 followed by zeros, just above. */
export const nice = (v: number) => { const t = 10 ** Math.floor(Math.log10(v) + 1e-9); return [1, 2, 5, 10].map(k => k * t).find(x => x >= v * .999)! }
export const TIMES = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800]
export const font = (px = 11, weight = 400) => `${weight} ${px}px ${ink('--num')}`

const rgb = (hex: string) => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16))
/** Shades from the empty panel to the full colour, then towards the strongest text for the walls. */
export function shades(name: string, n = 32) {
  const a = rgb(ink('--panel')), b = rgb(ink(name)), c = rgb(ink('--strong')), mix = (x: number[], y: number[], k: number) => `rgb(${x.map((v, i) => Math.round(v + (y[i] - v) * k)).join()})`
  return Array.from({ length: n }, (_, i) => { const k = i / (n - 1); return k < .8 ? mix(a, b, .07 + .85 * (k / .8)) : mix(mix(a, b, .92).match(/\d+/g)!.map(Number), c, (k - .8) / .2 * .6) })
}
