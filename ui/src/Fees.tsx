import { useRef, useState } from 'react'
import { cash, num, pct } from './api'
import type { Full } from './Backtest'
import { dayOf } from './clock'
import { dates } from './Curve'
import { ink } from './design'
import { useCanvas } from './fx'
import { type Costs, Empty, tone } from './Kit'
import { tr } from './lang'
import { nice } from './Plots'


const L = 66, R = 74, FOOT = 24, TOP = 14
/** The same rules on the same bars: before any cost, and after all of them. */
export function Costed({ r }: { r: Full }) {
  const box = useRef<HTMLDivElement>(null), [on, setOn] = useState<{ x: number; y: number }>()
  const { time: t, equity: e, raw, bill, costs } = r, g = raw?.equity ?? e, W = () => (box.current?.clientWidth ?? 1) - L - R, a = t[0], span = t.at(-1)! - a || 1
  const at = (x: number) => { const s = a + (x - L) / W() * span; let lo = 0, hi = t.length - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (t[m] < s) lo = m + 1; else hi = m } return lo }
  const inside = on && on.x >= L && on.x <= L + W() ? on : undefined, i = inside ? at(inside.x) : t.length - 1
  const ref = useCanvas((c, w, h) => {
    const w1 = w - L - R, E = L + w1, H = h - FOOT, X = (s: number) => L + (s - a) / span * w1
    let lo = Infinity, hi = -Infinity; for (let k = 0; k < t.length; k++) { lo = Math.min(lo, e[k], g[k]); hi = Math.max(hi, e[k], g[k]) }
    const log = lo > 0 && hi / lo > 12, U = (v: number) => log ? Math.log(v) : v, pad = (U(hi) - U(lo)) * .06 || 1, u0 = U(lo) - pad, u1 = U(hi) + pad, Y = (v: number) => TOP + (u1 - U(v)) / (u1 - u0) * (H - TOP)
    c.font = `400 11px ${ink('--num')}`; c.textBaseline = 'middle'; c.lineJoin = 'round'; c.textAlign = 'right'
    const ticks = log ? Array.from({ length: 14 }, (_, k) => [1, 2, 5].map(m => m * 10 ** (Math.floor(Math.log10(lo)) + k))).flat() : nice(lo, hi, Math.max(2, H / 48))
    for (const v of ticks) { const y = Math.round(Y(v)) + .5; if (y < TOP - 2 || y > H - 4) continue; c.strokeStyle = ink('--line'); c.setLineDash([1, 4]); c.beginPath(); c.moveTo(L, y); c.lineTo(E, y); c.stroke(); c.setLineDash([]); c.fillStyle = ink('--soft'); c.fillText(cash(v, r.cur), L - 10, y) }
    c.textAlign = 'center'
    for (const [s, say] of dates(a, a + span, w1)) { const x = X(s), k = c.measureText(say).width / 2; c.fillStyle = ink('--soft'); if (x > L + k && x < E - k) c.fillText(say, x, H + FOOT / 2 + 3) }
    // The gap between the two lines is what the costs took
    c.beginPath(); t.forEach((s, k) => c.lineTo(X(s), Y(g[k]))); for (let k = t.length - 1; k >= 0; k--) c.lineTo(X(t[k]), Y(e[k])); c.closePath(); c.fillStyle = ink('--down') + '30'; c.fill()
    const trace = (v: number[], col: string, wide: number) => { c.beginPath(); t.forEach((s, k) => c.lineTo(X(s), Y(v[k]))); c.strokeStyle = col; c.lineWidth = wide; c.stroke(); c.lineWidth = 1 }
    trace(g, ink('--bench'), 1.5); trace(e, ink('--strong'), 1.9)
    if (inside) {
      const x = Math.round(X(t[i])) + .5; c.strokeStyle = ink('--soft'); c.setLineDash([3, 3]); c.beginPath(); c.moveTo(x, TOP); c.lineTo(x, H); c.stroke(); c.setLineDash([])
      for (const [v, col] of [[g[i], '--bench'], [e[i], '--strong']] as [number, string][]) { c.fillStyle = ink('--panel'); c.beginPath(); c.arc(x, Y(v), 5.5, 0, 7); c.fill(); c.fillStyle = ink(col); c.beginPath(); c.arc(x, Y(v), 3.5, 0, 7); c.fill() }
    }
    const held = (y: number) => Math.min(H - 10, Math.max(TOP + 10, y)), ye = held(Y(e.at(-1)!)), yg = held(Y(g.at(-1)!)), near = Math.abs(ye - yg) < 23
    const tag = (y: number, v: number, back: string, text: string) => { c.font = `600 11px ${ink('--num')}`; c.fillStyle = ink(back); c.fillRect(w - R + 5, y - 10, R - 9, 20); c.fillStyle = ink(text); c.fillText(cash(v, r.cur), w - R / 2 + .5, y + .5) }
    tag(near ? (ye > TOP + 34 ? ye - 23 : ye + 23) : yg, g.at(-1)!, '--raised', '--text'); tag(ye, e.at(-1)!, '--accent', '--on')
  }, [r, on])
  if (!raw || !bill || !costs) return <Empty>Relance le backtest pour voir la courbe sans frais.</Empty>
  const m = r.metrics, q = raw.metrics, n = r.trades_total, right = !!inside && inside.x > L + W() / 2
  const rows: [string, string, string, (number | null)?][] = [['Résultat', cash(q.net_profit, r.cur), cash(m.net_profit, r.cur), m.net_profit], ['Rendement', pct(q.total_return), pct(m.total_return), m.total_return], ['Sharpe', num(q.sharpe), num(m.sharpe)], ['Facteur de profit', num(q.profit_factor), num(m.profit_factor)], ['Drawdown max', pct(q.max_drawdown), pct(m.max_drawdown)], ['Gagnants', pct(q.win_rate), pct(m.win_rate)]]
  const parts: [string, string, number][] = [['Spread', `${num(costs.spread_bps)} ${tr('pb')}`, bill.spread], ['Glissement', `${num(costs.slippage_bps)} ${tr('pb')}`, bill.slippage], ['Commission', `${num(costs.commission_bps)} ${tr('pb')}`, bill.commission], ['Nuits (swap)', nights(costs), bill.financing]]
  const gain = q.net_profit ?? 0, net = m.net_profit ?? 0
  const verdict = !n ? '' : r.fees === 0 ? 'Aucun frais compté, trop beau' : gain <= 0 ? 'Perdante même sans frais' : net <= 0 ? 'Les frais mangent tout le gain' : `${tr('Les frais prennent')} ${pct((gain - net) / gain, 0)} ${tr('du gain brut.')}`
  return <div className="cv"><div className="cv-bar"><span className="cv-key hold"><i />Brut, sans frais</span><span className="cv-key"><i />Net, après frais</span><span className="grow" /></div>
    <div className="costed"><div ref={box} className="cv-plot" role="img" aria-label={tr('Capital brut et capital net')} onPointerMove={v => { const b = box.current!.getBoundingClientRect(); setOn({ x: v.clientX - b.left, y: v.clientY - b.top }) }} onPointerLeave={() => setOn(undefined)}><canvas ref={ref} />
      {inside && <div className="cv-tip" style={{ left: inside.x + (right ? -14 : 14), top: TOP + 6, transform: right ? 'translateX(-100%)' : undefined }}><b>{dayOf(t[i])}</b><dl><dt>Brut</dt><dd>{cash(g[i], r.cur)}</dd><dt>Net</dt><dd>{cash(e[i], r.cur)}</dd><dt>Écart</dt><dd className="down">{cash(e[i] - g[i], r.cur)}</dd></dl></div>}</div>
      <aside>{verdict && <p className={net > 0 && r.fees ? '' : 'down'}>{verdict}</p>}
        <table><thead><tr><th /><th className="n">Brut</th><th className="n">Net</th></tr></thead><tbody>{rows.map(([k, x, y, v], j) => <tr key={k} className={j > 3 ? 'extra' : ''}><td>{k}</td><td className="n">{x}</td><td className={'n ' + tone(v)}>{y}</td></tr>)}</tbody></table>
        <table><thead><tr><th>Frais payés</th><th className="n">Tarif</th><th className="n">Total</th></tr></thead><tbody>{parts.map(([k, x, v]) => <tr key={k}><td>{k}</td><td className="n">{x}</td><td className="n">{cash(v, r.cur)}</td></tr>)}<tr className="sum"><td>Total</td><td className="n">{n ? `${cash(r.fees / n, r.cur, 2)} ${tr('par trade')}` : ''}</td><td className="n">{cash(r.fees, r.cur)}</td></tr></tbody></table>
        <small title={tr('Sans frais, le capital grossit plus vite et les positions aussi.')}>L'écart entre les deux courbes dépasse souvent ce total, car l'argent payé ne travaille plus.</small></aside></div></div>
}

/** What a night costs, in a year, when buyers and sellers do not pay the same. */
function nights({ financing: f, carry = '' }: Costs) {
  const [kind, more] = carry.split(':'), plus = f + Number(more), year = tr('par an')
  if (kind === 'borrow') return f ? `${f} / ${plus}% ${year}` : `${tr('vente')} ${plus}% ${year}`
  if (kind === 'hold') return `${plus} / ${f}% ${year}`
  return `${num(f)}%${more ? ` ${tr('+ taux')}` : ''} ${year}`
}
