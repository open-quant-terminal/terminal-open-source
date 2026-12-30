import { useMemo } from 'react'
import { ink } from './design'
import { clock, digits, font, nice, price, qty, signed, type Desk } from './flowdata'
import { useCanvas } from './fx'
import { tr } from './lang'

const RIGHT = 68, HEAD = 19, FOOT = 18, WIDE = 92
type Col = { at: number; buy: number; sell: number; cells: Map<number, [buy: number, sell: number]> }

/** Sold at the bid on the left, bought at the ask on the right, price by price. The columns get longer as time is recorded, so that the grid is full from the start. */
export function Prints({ desk, every }: { desk: Desk; every: number }) {
  const { trades, step } = desk
  const cv = useCanvas((g, w, h) => {
    const W = w - RIGHT, last = trades.at(-1); if (!last || !step) return
    const fit = Math.max(2, Math.floor(W / WIDE)), span = (desk.now * 1000 - trades[0][0]) / 1000, per = every || [60, 30, 15, 10].find(p => span / p >= fit - 1) || 5
    const end = Math.floor(desk.now / per), n = Math.min(fit, Math.max(2, end - Math.floor(trades[0][0] / 1000 / per) + 1)), first = end - n + 1, cw = W / n, H = h - HEAD - FOOT * 2
    const seen = trades.filter(t => t[0] >= first * per * 1000); if (!seen.length) return
    let lo = Infinity, hi = -Infinity; for (const t of seen) { if (t[1] < lo) lo = t[1]; if (t[1] > hi) hi = t[1] }
    const ps = [...new Set(seen.map(t => t[1]))].sort((a, b) => a - b), tick = ps.length > 1 ? Math.max(step / 1000, Math.min(...ps.slice(1).map((p, i) => p - ps[i]))) : step, most = Math.max(3, Math.floor(H / 17))
    let ps2 = nice(Math.max(tick, (hi - lo) / most)); while (Math.floor(hi / ps2 + 1e-7) - Math.floor(lo / ps2 + 1e-7) + 1 > most) ps2 = nice(ps2 * 1.5)
    const key = (p: number) => Math.floor(p / ps2 + 1e-7), dec = digits(ps2); let a = key(lo), z = key(hi); while (z - a + 1 < Math.min(most, 6)) { if ((z - a) % 2) a--; else z++ }
    const rows = z - a + 1, rh = H / rows, Y = (k: number) => HEAD + (z - k) * rh, cols: Col[] = Array.from({ length: n }, (_, i) => ({ at: (first + i) * per, buy: 0, sell: 0, cells: new Map() }))
    for (const [ms, p, q, s] of seen) { const c = cols[Math.floor(ms / 1000 / per) - first]; if (!c) continue; let l = c.cells.get(key(p)); if (!l) c.cells.set(key(p), l = [0, 0]); if (s > 0) { l[0] += q; c.buy += q } else { l[1] += q; c.sell += q } }
    const parts = cols.flatMap(c => [...c.cells.values()].flat()).filter(v => v > 0).sort((x, y) => x - y), top = parts[Math.floor(parts.length * .96)] || 1, up = ink('--up'), down = ink('--down'), size = Math.min(11.5, Math.max(9.5, cw / 8.4))
    g.textBaseline = 'middle'; g.fillStyle = ink('--band'); g.fillRect(0, 0, w, HEAD); g.fillRect(0, h - FOOT * 2, w, FOOT * 2)
    cols.forEach((c, i) => {
      const x = Math.round(i * cw), x2 = Math.round((i + 1) * cw), mid = (x + x2) / 2; let poc = 0, best = 0
      for (const [k, [b, s]] of c.cells) {
        const y = Math.round(Y(k)), hh = Math.round(Y(k - 1)) - y, side = (v: number, col: string, l: number, r: number) => { if (!v) return; g.globalAlpha = .07 + .36 * Math.min(1, v / top); g.fillStyle = col; g.fillRect(l, y, r - l, hh - 1); g.globalAlpha = 1 }
        side(s, down, x + 1, mid); side(b, up, mid, x2 - 1); if (b + s > best) { best = b + s; poc = k }
        const buys = b > top * .12 && b >= 3 * (c.cells.get(k - 1)?.[1] ?? 0), sells = s > top * .12 && s >= 3 * (c.cells.get(k + 1)?.[0] ?? 0), yy = y + hh / 2
        for (const [v, strong, col, xx, al] of [[s, sells, down, mid - 6, 'right'], [b, buys, up, mid + 6, 'left']] as const) { if (!v) continue; g.font = font(size, strong ? 600 : 400); g.fillStyle = strong ? ink('--strong') : ink('--mid'); g.textAlign = al; g.fillText(qty(v), xx, yy); if (strong) { g.fillStyle = col; g.fillRect(al === 'right' ? x + 1 : x2 - 4, y, 3, hh - 1) } }
      }
      if (best) { g.strokeStyle = ink('--accent'); g.lineWidth = 1.4; g.strokeRect(x + 1.5, Math.round(Y(poc)) + .5, x2 - x - 3, Math.round(Y(poc - 1)) - Math.round(Y(poc)) - 2) }
      const now = i === n - 1; g.font = font(11, now ? 600 : 400); g.textAlign = 'center'; g.fillStyle = ink(now ? '--strong' : '--mid'); g.fillText(clock(c.at, per < 60), mid, HEAD / 2 + .5)
      const d = c.buy - c.sell; if (c.buy + c.sell) { g.font = font(11, 600); g.fillStyle = ink(d >= 0 ? '--up' : '--down'); g.fillText(signed(d), mid, h - FOOT * 1.5); g.font = font(11); g.fillStyle = ink('--text'); g.fillText(qty(c.buy + c.sell), mid, h - FOOT * .5) }
      g.fillStyle = ink('--line'); if (i) g.fillRect(x, 0, 1, h)
    })
    g.fillStyle = ink('--line'); g.fillRect(W, 0, 1, h); g.fillRect(0, h - FOOT * 2, w, 1); g.fillRect(0, h - FOOT, w, 1)
    g.textAlign = 'right'; const here = key(last[1]), skip = Math.ceil(15 / rh)
    for (let k = a; k <= z; k++) { const y = Y(k) + rh / 2; if (k === here) { const t = Math.min(18, rh); g.fillStyle = ink('--accent'); g.fillRect(W + 1, y - t / 2, RIGHT - 1, t); g.fillStyle = ink('--on'); g.font = font(11, 600) } else { if ((k - here) % skip) continue; g.fillStyle = ink('--mid'); g.font = font(11) } g.fillText(price(k * ps2, dec), w - 6, y + .5) }
    g.font = font(10.5); g.fillStyle = ink('--soft'); g.fillText(tr('Delta'), w - 6, h - FOOT * 1.5); g.fillText(tr('Volume'), w - 6, h - FOOT * .5)
  }, [trades, step, every, Math.floor(desk.now)])
  return <div className="arena"><canvas ref={cv} role="img" aria-label={useMemo(() => tr('Ventes et achats à chaque prix'), [])} /></div>
}
