import { useMemo, useRef, useState } from 'react'
import { ink } from './design'
import { clock, digits, font, nice, orders, bigFrom, price, qty, shades, signed, TIMES, type Desk } from './flowdata'
import { useCanvas } from './fx'
import { tr } from './lang'

const RIGHT = 68, FOOT = 18, BAND = 18
type Frame = { W: number; H: number; t0: number; t1: number; lo: number; hi: number; dy: number; dh: number }
type Spot = { x: number; y: number; w: number; text: string[] }

/** The book through time, and under it the cumulated delta on the same clock. The width always holds all the time recorded, up to the window asked. */
export function Heat({ desk, span }: { desk: Desk; span: number }) {
  const { shots, trades, step, unit } = desk, frame = useRef<Frame>(undefined), [spot, setSpot] = useState<Spot>()
  const seen = useMemo(() => { const end = shots.at(-1)?.at ?? 0; return shots.filter(s => s.at >= end - span) }, [shots, span])
  const cv = useCanvas((g, w, h) => {
    const last = seen.at(-1); if (!last || !step) return
    const W = w - RIGHT, dh = Math.round(Math.max(54, Math.min(120, h * .2))), H = h - dh - BAND - FOOT, every = desk.every
    const t0 = seen[0].at, t1 = last.at + every, X = (t: number) => (t - t0) / (t1 - t0) * W
    const deep = Math.max(4, Math.min((last.high - last.low) / 2 / step, H / 22)) * step, grid = step * 2
    let min = Infinity, max = -Infinity; for (const s of seen) { if (s.mid < min) min = s.mid; if (s.mid > max) max = s.mid }
    const lo = Math.floor((min - deep) / grid) * grid, hi = Math.ceil((max + deep) / grid) * grid, Y = (p: number) => H - (p - lo) / (hi - lo) * H, dec = digits(step)
    frame.current = { W, H, t0, t1, lo, hi, dy: H + BAND, dh }
    const up = shades('--up'), down = shades('--down'), every2 = Math.max(1, Math.ceil(seen.length / (W / 2)))
    g.fillStyle = ink('--panel'); g.fillRect(0, 0, w, h)
    const some: number[] = []; for (let i = seen.length - 1; i >= 0; i -= Math.max(1, Math.ceil(seen.length / 60))) for (const l of [...seen[i].bids, ...seen[i].asks]) if (l[0] > lo && l[0] < hi) some.push(l[1])
    some.sort((a, b) => a - b); const top = some[Math.floor(some.length * .985)] || 1
    g.save(); g.beginPath(); g.rect(0, 0, W, H); g.clip()
    for (let i = 0; i < seen.length; i += every2) {
      const s = seen[i], x = Math.floor(X(s.at)), x2 = Math.ceil(i + every2 < seen.length ? Math.min(X(seen[i + every2].at), X(s.at) + W * .04 + (every * 4) / (t1 - t0) * W) : W)
      for (const [side, map, below] of [[s.bids, up, 0], [s.asks, down, 1]] as const) for (const [p, a] of side) {
        const base = p - below * step; if (base < lo - step || base > hi) continue
        const y = Math.round(Y(base + step)), y2 = Math.round(Y(base)); g.fillStyle = map[Math.min(31, Math.floor(Math.min(1, a / top) ** 1.15 * 31.9))]; g.fillRect(x, y, x2 - x, Math.max(1, y2 - y))
      }
    }
    // price, readable on every colour
    const path = () => { g.beginPath(); seen.forEach((s, i) => { const x = X(s.at), y = Y(s.mid); if (i) { g.lineTo(x, Y(seen[i - 1].mid)); g.lineTo(x, y) } else g.moveTo(x, y) }); g.lineTo(W, Y(last.mid)) }
    g.lineJoin = 'round'; path(); g.strokeStyle = ink('--panel'); g.lineWidth = 4; g.stroke(); path(); g.strokeStyle = ink('--strong'); g.lineWidth = 1.6; g.stroke()
    // the biggest orders of the window
    const all = orders(trades.filter(t => t[0] >= t0 * 1000)), from = bigFrom(all), big = all.filter(o => o.usd >= from).sort((a, b) => b.usd - a.usd).slice(0, 24), most = big[0]?.usd ?? 1
    for (const o of big) { g.beginPath(); g.arc(X(o.at / 1000), Y(o.price), 3 + 8 * Math.sqrt(o.usd / most), 0, 7); g.fillStyle = ink(o.side > 0 ? '--up' : '--down'); g.fill(); g.lineWidth = 1.6; g.strokeStyle = ink('--panel'); g.stroke(); g.lineWidth = 1; g.strokeStyle = ink('--strong'); g.stroke() }
    g.restore()

    // price scale
    g.fillStyle = ink('--panel'); g.fillRect(W, 0, RIGHT, h); g.fillStyle = ink('--line'); g.fillRect(W, 0, 1, h)
    g.font = font(); g.textBaseline = 'middle'; g.textAlign = 'right'; const every3 = nice((hi - lo) / Math.max(2, Math.floor(H / 30))), here = Y(last.mid)
    for (let p = Math.ceil(lo / every3) * every3; p <= hi; p += every3) { const y = Y(p); if (y < 8 || y > H - 8) continue; g.fillStyle = ink('--line'); g.fillRect(W, Math.round(y), 4, 1); if (Math.abs(y - here) > 17) { g.fillStyle = ink('--mid'); g.fillText(price(p, Math.max(dec, digits(every3))), w - 6, y) } }
    g.fillStyle = ink('--accent'); g.fillRect(W + 1, here - 9, RIGHT - 1, 18); g.fillStyle = ink('--on'); g.font = font(11.5, 600); g.fillText(price(last.mid, last.mid >= 1000 ? Math.max(1, dec) : dec + 1), w - 6, here + .5)

    // cumulated delta
    const dy = H + BAND, pts: [number, number][] = []; let cum = 0, a = 0, z = 0, cell = -1
    for (const t of trades) { if (t[0] < t0 * 1000) continue; cum += t[2] * t[3]; if (cum < a) a = cum; if (cum > z) z = cum; const x = Math.min(W, Math.floor(X(t[0] / 1000))); if (x === cell) pts[pts.length - 1][1] = cum; else pts.push([x, cum]); cell = x }
    g.fillStyle = ink('--band'); g.fillRect(0, H, w, BAND); g.textAlign = 'left'; g.font = font(11, 600); g.fillStyle = ink('--strong'); g.fillText(tr('Delta cumulé'), 10, H + BAND / 2 + .5)
    const label = g.measureText(tr('Delta cumulé')).width; g.font = font(); g.fillStyle = ink('--soft'); if (W > 430) g.fillText(`${tr('achats moins ventes, en')} ${unit}`, 20 + label, H + BAND / 2 + .5)
    g.textAlign = 'right'; g.font = font(11.5, 600); g.fillStyle = ink(cum >= 0 ? '--up' : '--down'); g.fillText(signed(cum), w - 6, H + BAND / 2 + .5)
    const pad = 8, rng = z - a || 1, D = (v: number) => dy + pad + (z - v) / rng * (dh - pad * 2), zero = D(0)
    if (pts.length) {
      const line = () => { g.beginPath(); g.moveTo(0, zero); let y = zero; for (const [x, v] of pts) { g.lineTo(x, y); y = D(v); g.lineTo(x, y) } g.lineTo(W, y) }
      for (const [col, y, hh] of [['--up', dy, zero - dy], ['--down', zero, dy + dh - zero]] as const) { g.save(); g.beginPath(); g.rect(0, y, W, hh); g.clip(); line(); g.lineTo(W, zero); g.closePath(); g.globalAlpha = .26; g.fillStyle = ink(col); g.fill(); g.globalAlpha = 1; line(); g.strokeStyle = ink(col); g.lineWidth = 1.6; g.stroke(); g.restore() }
    }
    g.fillStyle = ink('--edge'); g.fillRect(0, Math.round(zero), W, 1)
    g.font = font(10.5); g.fillStyle = ink('--mid'); g.fillText('0', w - 6, zero); if (z > 0 && zero - D(z) > 13) g.fillText(signed(z), w - 6, D(z)); if (a < 0 && D(a) - zero > 13) g.fillText(signed(a), w - 6, D(a))

    // time
    g.fillStyle = ink('--line'); g.fillRect(0, h - FOOT, w, 1); g.font = font(10.5); g.textAlign = 'center'
    const tick = TIMES.find(t => t / (t1 - t0) * W >= 86) ?? 1800, y = h - FOOT / 2 + 1
    for (let t = Math.ceil(t0 / tick) * tick; t < t1; t += tick) { const x = X(t); if (x < 30 || x > W - 30) continue; g.fillStyle = ink('--line'); g.fillRect(Math.round(x), h - FOOT, 1, 4); g.fillStyle = ink('--mid'); g.fillText(clock(t, tick < 60), x, y) }
  }, [seen, trades, step, desk.every])
  const move = (e: React.MouseEvent) => {
    const f = frame.current, b = e.currentTarget.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top; if (!f || x > f.W || y > f.H) return setSpot(undefined)
    const t = f.t0 + x / f.W * (f.t1 - f.t0), p = f.lo + (1 - y / f.H) * (f.hi - f.lo), s = seen.findLast(q => q.at <= t) ?? seen[0], bid = p < s.mid, l = (bid ? s.bids : s.asks).find(q => bid ? p >= q[0] && p < q[0] + step : p <= q[0] && p > q[0] - step)
    setSpot({ x, y, w: f.W, text: [clock(t), price(l ? l[0] : p, digits(step)), l ? `${qty(l[1])} ${unit}` : tr('aucun ordre lu'), ...(l ? [tr(bid ? 'à l’achat' : 'à la vente')] : [])] })
  }
  return <div className="arena flow-heat" onMouseMove={move} onMouseLeave={() => setSpot(undefined)}><canvas ref={cv} role="img" aria-label="Carte de chaleur du carnet et delta cumulé" />
    {spot && <><i style={{ left: spot.x }} /><u style={{ top: spot.y, width: spot.w }} /><div className="flow-tip" style={{ left: Math.max(4, Math.min(spot.x + 12, spot.w - 190)), top: spot.y > 60 ? spot.y - 42 : spot.y + 14 }}>{spot.text.map((t, i) => <span key={i}>{t}</span>)}</div></>}</div>
}
