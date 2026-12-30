import { useMemo, useRef, useState } from 'react'
import { cash, num, pct } from './api'
import type { Full } from './Backtest'
import { dayOf } from './clock'
import { ink } from './design'
import { useCanvas } from './fx'
import { locale, tr } from './lang'
import { nice } from './Plots'

const LEFT = 66, RIGHT = 74, FOOT = 24, TOP = 14, GAP = 30, SEALED = 46, D = 86400
const at0 = (y: number, m: number) => Date.UTC(y, m, 1) / 1000
/** Round dates: years, months, days or hours, as many as fit. */
export function dates(a: number, b: number, width: number): [number, string][] {
  const room = Math.max(1, Math.floor(width / 78)), out: [number, string][] = [], span = b - a
  const months = [1, 2, 3, 6, 12, 24, 60, 120].find(m => span / (m * 30.4 * D) <= room) ?? 240
  if (span > 75 * D || months > 1) {
    const s = new Date(a * 1000); let m = Math.ceil((s.getUTCFullYear() * 12 + s.getUTCMonth() + (at0(s.getUTCFullYear(), s.getUTCMonth()) < a ? 1 : 0)) / months) * months
    for (; Date.UTC(Math.floor(m / 12), m % 12, 1) / 1000 <= b; m += months) { const t = Date.UTC(Math.floor(m / 12), m % 12, 1); out.push([t / 1000, m % 12 ? new Date(t).toLocaleDateString(locale, { month: 'short', timeZone: 'UTC' }) : String(Math.floor(m / 12))]) }
    return out
  }
  const step = [3600, 4 * 3600, 12 * 3600, D, 2 * D, 5 * D, 10 * D, 15 * D].find(s => span / s <= room) ?? 30 * D
  for (let t = Math.ceil(a / step) * step; t <= b; t += step) out.push([t, step < D && t % D ? dayOf(t).slice(11) : new Date(t * 1000).toLocaleDateString(locale, { day: 'numeric', month: 'short', timeZone: 'UTC' })])
  return out
}

/** Capital above, drawdown under it, on one time axis: values on the left, where each line ends on the right. Drag to zoom, double click to come back. */
export function Stack({ r, pick }: { r: Full; pick?: number }) {
  const { time: t, equity: e, hold: b, drawdown: d, split: cut } = r, box = useRef<HTMLDivElement>(null)
  const [both, setBoth] = useState(localStorage.getItem('curve-hold') !== '0'), [scale, setScale] = useState<boolean>(), [on, setOn] = useState<{ x: number; y: number }>(), [view, setView] = useState<[number, number]>(), [from, setFrom] = useState<number>()
  const shut = !!cut && !cut.revealed && !view, a = view?.[0] ?? t[0], z = view?.[1] ?? t.at(-1)!, span = z - a || 1
  const range = useMemo(() => { let i = t.findIndex(s => s >= a), j = t.findLastIndex(s => s <= z); i = Math.max(0, i - 1); j = Math.min(t.length - 1, j + 1); let lo = Infinity, hi = -Infinity, low = i; for (let k = i; k <= j; k++) { lo = Math.min(lo, e[k], both ? b[k] : e[k]); hi = Math.max(hi, e[k], both ? b[k] : e[k]); if (d[k] < d[low]) low = k } return { i, j, lo, hi, low } }, [r, a, z, both])
  const can = range.lo > range.hi * 1e-4, log = can && (scale ?? range.hi / range.lo > 12)
  const wide = (w: number) => w - LEFT - RIGHT - (shut ? SEALED : 0), width = () => wide(box.current?.clientWidth ?? 1)
  const when = (x: number) => a + (x - LEFT) / width() * span
  const near = (s: number) => { let lo = 0, hi = t.length - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (t[m] < s) lo = m + 1; else hi = m } return lo && s - t[lo - 1] < t[lo] - s ? lo - 1 : lo }
  const inside = on && on.x >= LEFT && on.x <= LEFT + width() ? on : undefined, i = inside ? near(when(inside.x)) : range.j

  const ref = useCanvas((c, w, h) => {
    const W = wide(w), E = LEFT + W, H = h - FOOT, X = (s: number) => LEFT + (s - a) / span * W, { lo, hi, low } = range, soft = ink('--soft'), hue = ink('--strong'), grey = ink('--bench'), red = ink('--down')
    const h1 = Math.round((H - TOP - GAP) * .68), y2 = TOP + h1 + GAP, h2 = H - y2 - 4
    const U = (v: number) => log ? Math.log(v) : v, pad = (U(hi) - U(lo)) * .06 || Math.abs(U(hi)) * .01 || 1, u0 = U(lo) - pad, u1 = U(hi) + pad, floor = Math.min(-.001, d[low] * 1.12)
    const Y = (v: number) => TOP + (u1 - U(v)) / (u1 - u0) * h1, DY = (v: number) => y2 + v / floor * h2
    const font = (k = 400) => { c.font = `${k} 11px ${ink('--num')}` }, dotted = (y: number) => { c.strokeStyle = ink('--line'); c.setLineDash([1, 4]); c.beginPath(); c.moveTo(LEFT, y); c.lineTo(E, y); c.stroke(); c.setLineDash([]) }
    font(); c.lineWidth = 1; c.textBaseline = 'middle'; c.lineJoin = 'round'; c.textAlign = 'right'
    const ticks = log ? (() => { const v: number[] = []; for (let p = Math.floor(Math.log10(lo)); p <= Math.log10(hi) + 1; p++) for (const m of hi / lo > 60 ? [1, 3] : [1, 2, 5]) v.push(m * 10 ** p); return v })() : nice(lo, hi, Math.max(2, h1 / 48))
    for (const v of ticks) { const y = Math.round(Y(v)) + .5; if (y < TOP - 2 || y > TOP + h1 + 2) continue; dotted(y); c.fillStyle = soft; c.fillText(cash(v, r.cur), LEFT - 10, y) }
    for (const v of nice(floor, 0, Math.max(2, h2 / 34))) { const y = Math.round(DY(v)) + .5; if (y > H) continue; if (v) dotted(y); c.fillStyle = soft; c.fillText(pct(v, Math.abs(floor) < .03 ? 1 : 0), LEFT - 10, y) }
    c.textAlign = 'left'; c.fillStyle = ink('--mid'); font(600); c.fillText(tr('Drawdown'), LEFT, y2 - 13)
    c.save(); c.beginPath(); c.rect(LEFT, 0, W, H + 1); c.clip()
    const trace = (v: number[], F: (x: number) => number) => { c.beginPath(); for (let k = range.i; k <= range.j; k++) c.lineTo(X(t[k]), F(v[k])) }
    if (cut?.revealed) { const x = Math.max(LEFT, X(cut.at)); c.fillStyle = ink('--warn') + '14'; c.fillRect(x, TOP, E - x, h1); c.fillRect(x, y2, E - x, h2) }
    const one = pick == null ? undefined : r.trades[pick]
    if (one) { const x = X(Date.parse(one.entry_time) / 1000), q = X(Date.parse(one.exit_time) / 1000); c.fillStyle = ink('--series') + '40'; c.fillRect(x - 1, TOP, Math.max(3, q - x), H - TOP) }
    // Drawdown: a full shape hanging from zero, its deepest point marked
    trace(d, DY); c.lineTo(X(t[range.j]), DY(0)); c.lineTo(X(t[range.i]), DY(0)); c.closePath(); c.fillStyle = red + 'd9'; c.fill()
    c.strokeStyle = ink('--edge'); c.beginPath(); c.moveTo(LEFT, y2 + .5); c.lineTo(E, y2 + .5); c.stroke()
    // Capital, with the market bought and kept behind it
    if (both) { trace(b, Y); c.strokeStyle = grey; c.lineWidth = 1.2; c.stroke() }
    trace(e, Y); c.strokeStyle = hue; c.lineWidth = 1.9; c.stroke(); c.lineWidth = 1
    if (cut?.revealed) { const x = Math.round(X(cut.at)) + .5; c.strokeStyle = ink('--warn'); c.setLineDash([5, 4]); c.beginPath(); c.moveTo(x, TOP); c.lineTo(x, H); c.stroke(); c.setLineDash([]); c.fillStyle = ink('--warn'); font(600); if (E - x > 70) c.fillText(tr('Jamais vu'), x + 7, TOP + 8) }
    if (from != null && on) { c.fillStyle = ink('--accent') + '26'; c.fillRect(Math.min(from, on.x), TOP, Math.abs(on.x - from), H - TOP) }
    if (inside) {
      const x = Math.round(X(t[i])) + .5; c.strokeStyle = soft; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(x, TOP); c.lineTo(x, H); c.stroke(); c.setLineDash([])
      for (const [y, col] of [[Y(e[i]), hue], [DY(d[i]), red], ...(both ? [[Y(b[i]), grey]] : [])] as [number, string][]) { c.fillStyle = ink('--panel'); c.beginPath(); c.arc(x, y, 5.5, 0, 7); c.fill(); c.fillStyle = col; c.beginPath(); c.arc(x, y, 3.5, 0, 7); c.fill() }
    }
    c.restore()
    // The part nobody has seen: narrow, since there is nothing to read in it
    if (shut) {
      c.save(); c.beginPath(); c.rect(E, TOP, SEALED, H - TOP); c.clip(); c.fillStyle = ink('--ribbon'); c.fillRect(E, TOP, SEALED, H - TOP); c.strokeStyle = ink('--raised'); for (let k = E - H; k < E + SEALED; k += 8) { c.beginPath(); c.moveTo(k, H); c.lineTo(k + H, 0); c.stroke() } c.restore()
      c.strokeStyle = ink('--warn'); c.beginPath(); c.moveTo(E + .5, TOP); c.lineTo(E + .5, H); c.stroke()
      c.save(); c.translate(E + SEALED / 2 + 1, TOP + (H - TOP) / 2); c.rotate(-Math.PI / 2); c.textAlign = 'center'; font(500); c.fillStyle = ink('--mid'); c.fillText(`${tr('Jamais vu')}, ${num(cut!.bars, 0)} ${tr('bougies')}`, 0, .5); c.restore()
    }
    font(); c.fillStyle = soft; c.textAlign = 'center'
    for (const [s, say] of dates(a, z, W)) { const x = X(s), k = c.measureText(say).width / 2; c.fillStyle = ink('--edge'); if (x > LEFT + 1 && x < E) c.fillRect(Math.round(x), H, 1, 4); c.fillStyle = soft; if (x > LEFT + k && x < E - k) c.fillText(say, x, H + FOOT / 2 + 3) }
    // Where each line ends
    const tag = (y: number, say: string, back: string, text: string, rim?: string) => { font(600); c.fillStyle = back; c.fillRect(w - RIGHT + 5, y - 10, RIGHT - 9, 20); if (rim) { c.strokeStyle = rim; c.strokeRect(w - RIGHT + 5.5, y - 9.5, RIGHT - 10, 19) } c.fillStyle = text; c.textAlign = 'center'; c.fillText(say, w - RIGHT / 2 + .5, y + .5) }
    const held = (y: number) => Math.min(TOP + h1 - 8, Math.max(TOP + 10, y)), ye = held(Y(e[range.j])), yb = held(Y(b[range.j]))
    if (both) tag(Math.abs(yb - ye) < 23 ? ye + (yb >= ye ? 23 : -23) : yb, cash(b[range.j], r.cur), ink('--raised'), ink('--text'), ink('--edge'))
    tag(ye, cash(e[range.j], r.cur), ink('--accent'), ink('--on'))
    tag(Math.min(H - 11, Math.max(y2 + 11, DY(d[low]))), pct(d[low]), ink('--panel'), red, red)
  }, [r, pick, both, log, a, z, on, from])

  const xy = (v: { clientX: number; clientY: number }) => { const q = box.current!.getBoundingClientRect(); return { x: v.clientX - q.left, y: v.clientY - q.top } }
  const year = (k: number) => () => setView([Math.max(t[0], t.at(-1)! - k * 365.25 * D), t.at(-1)!]), long = (t.at(-1)! - t[0]) / 365.25 / D, right = !!inside && inside.x > LEFT + width() / 2
  return <div className="cv"><div className="cv-bar">
      <span className="cv-key"><i />{tr('Stratégie')}</span><button className="cv-key hold" aria-pressed={both} title="Le marché acheté le premier jour et gardé" onClick={() => { localStorage.setItem('curve-hold', both ? '0' : '1'); setBoth(!both) }}><i />Acheter et garder</button><span className="cv-key fall"><i />Drawdown</span>
      <span className="grow" />
      {can && <button aria-pressed={log} title="Une même hauteur vaut un même pourcentage" onClick={() => setScale(!log)}>Log</button>}
      <div className="cv-span" role="group" aria-label="Période affichée"><button aria-pressed={!view} onClick={() => setView(undefined)}>Tout</button>{[5, 3, 1].filter(k => long > k * 1.15).map(k => <button key={k} aria-pressed={!!view && Math.abs(view[1] - t.at(-1)!) < D && Math.abs((view[1] - view[0]) / 365.25 / D - k) < .02} onClick={year(k)}>{k > 1 ? `${k} ans` : '1 an'}</button>)}</div></div>
    <div ref={box} className="cv-plot" role="img" aria-label="Courbe du capital et drawdown"
      onPointerDown={v => { if (v.button) return; const p = xy(v); if (p.x >= LEFT && p.x < LEFT + width()) { v.currentTarget.setPointerCapture(v.pointerId); setFrom(p.x) } }}
      onPointerMove={v => setOn(xy(v))} onPointerLeave={() => { if (from == null) setOn(undefined) }}
      onPointerUp={v => { const p = xy(v); if (from != null && Math.abs(p.x - from) > 10) { const s = [Math.min(from, p.x), Math.max(from, p.x)].map(x => when(Math.min(LEFT + width(), Math.max(LEFT, x)))); if (near(s[1]) - near(s[0]) > 3) setView([s[0], s[1]]) } setFrom(undefined) }}
      onDoubleClick={() => setView(undefined)}><canvas ref={ref} />
      {inside && from == null && <div className="cv-tip" style={{ left: inside.x + (right ? -14 : 14), top: TOP + 6, transform: right ? 'translateX(-100%)' : undefined }}><b>{dayOf(t[i])}</b><dl><dt>Stratégie</dt><dd>{cash(e[i], r.cur)}</dd>{both && <><dt>Acheter et garder</dt><dd>{cash(b[i], r.cur)}</dd></>}<dt>Drawdown</dt><dd className="down">{pct(d[i])}</dd></dl></div>}</div></div>
}
