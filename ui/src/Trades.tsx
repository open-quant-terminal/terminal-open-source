import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { ArrowRight, Download, Search } from 'lucide-react'
import { cash, day, num, pct } from './api'
import type { Ctx } from './App'
import { Hist, REASON, exportTrades, question, shown, type Full, type T } from './Backtest'
import { place } from './clock'
import { ink } from './design'
import { Choose, Desk, Empty, Tabs, Tile, tone, useAsk } from './Kit'
import { wanted } from './Introspection'
import { locale, tr } from './lang'
import { Bars, Heat, Plot, nice } from './Plots'

type Road = { count: number; best: number[]; worst: number[]; now: number[] }
type Clock = { count: number[][]; r: number[][]; pnl: number[][] }
type Review = { trades: number; stop: boolean; all: Road; win: Road | null; loss: Road | null; exits: { stops: (number | null)[]; goals: (number | null)[]; r: number[][]; won: number[][] }; clock: { utc: Clock; paris: Clock } }
type Page = 'moves' | 'results' | 'hours' | 'list'

const middle = (v: number[], p = .5) => { if (!v.length) return null; const s = [...v].sort((a, b) => a - b); return s[Math.floor(p * (s.length - 1))] }
const mean = (v: number[]) => v.length ? v.reduce((a, b) => a + b, 0) / v.length : null
const DAYS = ['Lundi', 'Mardi', 'Mercredi', 'Jeudi', 'Vendredi', 'Samedi', 'Dimanche']

/** Everything the trades of the backtest on screen can teach. */
export function Trades(c: Ctx) {
  const [page, setPage] = useState<Page>('moves'), [picked, setOne] = useState<T>(), cur = c.money.currency ?? '$'
  const asked = question(c), key = asked?.key ?? '', body = asked?.body ?? null, ready = shown.key === key ? shown.r : undefined
  const first = useAsk<Full>('/report', ready ? null : body, key), { r: more, bad } = useAsk<Review>('/trades', body, key), raw = ready ?? first.r, r = useMemo(() => raw && { ...raw, cur }, [raw, cur])
  const open = (t: T) => { wanted.time = t.entry_time; c.go('intro') }
  if (!c.spec) return <div className="sx-inst rows"><Desk c={c} /><Choose c={c} /></div>
  const one = r && (picked && r.trades.includes(picked) ? picked : r.trades.at(-1))
  const head = r && r.trades.length > 0 && <Heads r={r} />
  return <div className="sx-inst rows"><Desk c={c} short />
    {first.bad || bad ? <Empty>{first.bad || bad}</Empty> : !r ? <Empty>Calcul des trades…</Empty> : !r.trades.length ? <Empty>Cette stratégie n'a fait aucun trade sur ces données.</Empty> : <>{head}
      <div className="tabs-line big"><Tabs on={page} set={setPage} list={[['moves', 'MAE et MFE'], ['results', 'Résultats'], ['hours', 'Horaires et durée'], ['list', 'Tous les trades']]} /><span className="muted">{`${r.start.slice(0, 10)} ${tr('à')} ${r.end.slice(0, 10)}${r.split && !r.split.revealed ? `, ${tr('période jamais vue exclue')}` : ''}`}</span><button className="link" onClick={() => exportTrades(r)}><Download size={13} />CSV</button></div>
      {page === 'moves' ? <Moves r={r} m={more} open={open} /> : page === 'results' ? <Results r={r} /> : page === 'hours' ? <Hours r={r} m={more} /> : <Log r={r} one={one} pick={setOne} open={open} />}</>}
  </div>
}

const unit = (r: Full) => r.stop ? ' R' : '%'
const Heads = ({ r }: { r: Full }) => {
  const t = r.trades, u = unit(r), won = t.filter(x => x.pnl > 0), lost = t.filter(x => x.pnl <= 0), kept = mean(won.map(x => x.r)), top = mean(won.map(x => x.best)), back = lost.filter(x => x.best >= 1).length
  const list: [string, string, string, (number | null)?][] = [['Trades', num(r.trades_total, 0), `${won.length} ${tr('gagnants')}, ${lost.length} ${tr('perdants')}`], ['Résultat moyen', num(r.all.average_r) + u, `${cash(r.all.average, r.cur, 2)} ${tr('par trade')}`, r.all.average_r],
    ['MFE médian', num(middle(t.map(x => x.best))) + u, tr('meilleur moment du trade')], ['MAE médian', num(middle(t.map(x => x.worst))) + u, tr('pire moment du trade')],
    ['Gain gardé', kept != null && top ? pct(kept / top, 0) : '–', `${num(kept)} ${tr('sur')} ${num(top)}${u}`], ['Gains rendus', lost.length ? pct(back / lost.length, 0) : '–', `${tr('perdants passés par')} +1${u}`], ['Pire série', num(r.all.losses_in_a_row, 0), tr('pertes à la suite')]]
  return <dl className="bt-heads">{list.map(([k, v, w, q]) => <div key={k} className={tone(q)}><dt>{k}</dt><dd>{v}</dd><small>{w}</small></div>)}</dl>
}

/** One finding: what was measured, what it is compared with, and what to make of it. */
type Found = { name: string; what: string; value: number; mark: number; at: string; todo: string; ok: boolean; why: string }
const Findings = ({ list, u }: { list: Found[]; u: string }) => <div className="cz-lessons">{list.map(x => <section key={x.name}><div><small>{x.what}</small><strong>{num(x.value)}{u}</strong></div><div><small>{x.at}</small><strong>{num(x.mark)}{u}</strong></div>
  <div className={x.todo ? x.ok ? 'up' : 'warn' : ''}><small>{x.name}</small><strong>{x.todo || '–'}</strong></div><p>{x.why}</p></section>)}</div>

function Moves({ r, m, open }: { r: Full; m?: Review; open: (t: T) => void }) {
  const u = unit(r), t = r.trades, won = t.filter(x => x.pnl > 0), lost = t.filter(x => x.pnl <= 0), deep = middle(won.map(x => x.worst), .9), hope = middle(lost.map(x => x.best)), x = m?.exits, own = x?.r.at(-1)?.at(-1)
  let best: [number, number] | undefined; x?.r.forEach((row, i) => row.forEach((v, j) => { if (!best || v > x.r[best[0]][best[1]]) best = [i, j] }))
  const lvl = (v: number | null, sign: string) => v == null ? tr('Le tien') : `${sign}${num(v, v % 1 ? (v * 10) % 1 ? 2 : 1 : 0)}${u}`, same = best && x && best[0] === x.stops.length - 1 && best[1] === x.goals.length - 1
  const win = mean(won.map(x => x.r)), top = best && x ? x.r[best[0]][best[1]] : null, more = top != null && own != null ? top - own : null
  const said: Found[] = [], far = Math.max(...t.map(x => x.worst), .01)
  if (deep != null) said.push({ name: 'Place du stop', what: 'Creux des gagnants', value: deep, mark: r.stop ? 1 : far, at: r.stop ? 'Ton stop' : 'Pire trade', todo: !r.stop ? '' : deep < .75 ? 'Marge à tester' : 'Bien placé', ok: deep >= .75, why: '9 gagnants sur 10 ne sont jamais allés plus bas que ce creux.' })
  if (hope != null) said.push({ name: 'Gains rendus', what: 'Rendu par les perdants', value: hope, mark: win ?? 0, at: 'Gain moyen', todo: hope > (win ?? 0) / 2 ? 'À surveiller' : 'Peu', ok: hope <= (win ?? 0) / 2, why: "Un perdant sur deux avait d'abord gagné au moins autant." })
  if (best && x && own != null && top != null) said.push({ name: "D'autres sorties", what: 'Tes sorties', value: own, mark: top, at: 'Meilleure case', todo: more! > .05 ? 'À tester' : 'Rien à gagner', ok: more! <= .05, why: same || more! < .005 ? 'Aucune autre case du tableau ne fait mieux.' : `${tr('Stop')} ${lvl(x.stops[best[0]], '−').toLowerCase().replace(' r', ' R')}, ${tr('objectif')} ${lvl(x.goals[best[1]], '+').toLowerCase().replace(' r', ' R')}. ${tr('Choisi après coup, à confirmer sur la période jamais vue.')}` })
  return <div className="sx-page p-tr-moves">
    <Tile name="Chaque trade, de son pire à son meilleur moment" area="sc" note="clique pour revoir un trade"><Cloud r={r} open={open} /></Tile>
    <Tile name="Comment un trade avance" area="ro" note={<span className="legend-row"><span><i style={{ background: 'var(--up)' }} />Gagnants</span><span><i style={{ background: 'var(--down)' }} />Perdants</span></span>}>{m ? <Roads m={m} u={u} /> : <Empty>Calcul…</Empty>}</Tile>
    <Tile name="Répartition du MAE et du MFE" area="mi" note={<span className="legend-row"><span><i style={{ background: 'var(--lineD)' }} />MAE</span><span><i style={{ background: 'var(--lineB)' }} />MFE</span></span>}><Mirror r={r} /></Tile>
    <Tile name="Et avec d'autres sorties ?" area="ex" note="résultat moyen par trade, mêmes entrées">{x ? <Heat corner="Stop / objectif" rows={x.stops.map(v => lvl(v, '−'))} cols={x.goals.map(v => lvl(v, '+'))} v={x.r} say={v => num(v)} on={(i, j) => i === x.stops.length - 1 && j === x.goals.length - 1} /> : <Empty>Calcul…</Empty>}<p className="note">Case encadrée : tes sorties. Si le stop et l'objectif sont touchés dans la même bougie, le stop est compté.</p></Tile>
    <Tile name="À retenir" area="sa"><Findings list={said} u={u} /></Tile></div>
}

/** Pain on one axis, hope on the other. Above the diagonal, the trade offered more than it asked. */
function Cloud({ r, open }: { r: Full; open: (t: T) => void }) {
  const pts = r.trades, u = unit(r), L = 44, B = 36
  if (pts.length < 2) return <Empty>Pas assez de trades.</Empty>
  const top = (k: 'best' | 'worst') => Math.max(.5, middle(pts.map(t => t[k]), .985)! * 1.12), mx = top('worst'), my = top('best')
  const XY = (t: T, w: number, h: number) => [L + Math.min(1, t.worst / mx) * (w - L - 12), 10 + (1 - Math.min(1, t.best / my)) * (h - B - 10)]
  const near = (w: number, h: number, at: { x: number; y: number }) => { let b = 220, f: T | undefined; for (const t of pts) { const [x, y] = XY(t, w, h), d = (x - at.x) ** 2 + (y - at.y) ** 2; if (d < b) { b = d; f = t } } return f }
  return <Plot label="Pire et meilleur moment de chaque trade" className="pickable" deps={[r]} onPick={(w, h, at) => { const t = near(w, h, at); if (t) open(t) }}
    read={(w, h, at) => { const t = near(w, h, at); return t ? [`Trade ${t.k + 1}, ${tr(t.side > 0 ? 'Achat' : 'Vente')}`, `MAE ${num(t.worst)}${u}   MFE ${num(t.best)}${u}`, `${tr('Résultat')} ${num(t.r)}${u}`] : null }}
    draw={(c, w, h, at) => { const H = h - B, W = w - 12, X = (v: number) => L + v / mx * (W - L), Y = (v: number) => 10 + (1 - v / my) * (H - 10); c.lineWidth = 1; c.textBaseline = 'middle'
      c.save(); c.beginPath(); c.rect(L, 10, W - L, H - 10); c.clip(); c.fillStyle = ink('--up') + '12'; c.beginPath(); c.moveTo(X(0), Y(0)); c.lineTo(X(Math.max(mx, my)), Y(Math.max(mx, my))); c.lineTo(X(0), Y(Math.max(mx, my))); c.fill(); c.strokeStyle = ink('--edge'); c.setLineDash([4, 4]); c.beginPath(); c.moveTo(X(0), Y(0)); c.lineTo(X(Math.max(mx, my)), Y(Math.max(mx, my))); c.stroke(); c.setLineDash([]); c.restore()
      c.textAlign = 'right'; for (const v of nice(0, my, H / 46)) { c.strokeStyle = ink('--grid'); c.beginPath(); c.moveTo(L, Y(v)); c.lineTo(W, Y(v)); c.stroke(); c.fillStyle = ink('--soft'); c.fillText(String(+v.toFixed(2)), L - 7, Y(v)) }
      c.textAlign = 'center'; for (const v of nice(0, mx, W / 90)) { c.fillStyle = ink('--soft'); c.fillText(String(+v.toFixed(2)), Math.min(W - 6, X(v)), H + 11) }
      const f = at && near(w, h, at), s = pts.length > 1500 ? 1.8 : pts.length > 400 ? 2.6 : 3.6
      for (const t of pts) { const [x, y] = XY(t, w, h); c.globalAlpha = t === f ? 1 : .62; c.fillStyle = ink(t.pnl > 0 ? '--up' : '--down'); c.beginPath(); if (t.pnl > 0) c.arc(x, y, t === f ? 7 : s, 0, 7); else { const q = t === f ? 6 : s * .88; c.rect(x - q, y - q, 2 * q, 2 * q) } c.fill() }
      c.globalAlpha = 1; c.fillStyle = ink('--mid'); c.fillText(`${tr('MAE, pire moment')} (${u.trim()})`, (L + W) / 2, h - 8); c.save(); c.translate(9, (H + 10) / 2); c.rotate(-Math.PI / 2); c.fillText(`${tr('MFE, meilleur moment')} (${u.trim()})`, 0, 0); c.restore() }} />
}

/** From entry to exit, on average: the band goes from the worst to the best move so far, the line is where the trade stands. */
function Roads({ m, u }: { m: Review; u: string }) {
  const list = [[m.win, '--up', 'Gagnants'], [m.loss, '--down', 'Perdants']].filter(x => x[0]) as [Road, string, string][], n = m.all.best.length, hi = Math.max(...list.flatMap(([x]) => x.best)) * 1.08, lo = -Math.max(...list.flatMap(([x]) => x.worst)) * 1.08, L = 40
  return <Plot label="Avancée moyenne d'un trade" deps={[m]} read={(w, _, at) => { const i = Math.round((at.x - L) / (w - L - 10) * (n - 1)); return i < 0 || i >= n ? null : [`${Math.round(i / (n - 1) * 100)}% ${tr('de la vie du trade')}`, ...list.map(([x, , k]) => `${tr(k)}  ${num(x.now[i])}${u}   (−${num(x.worst[i])} / +${num(x.best[i])})`)] }}
    draw={(c, w, h, at) => { const H = h - 24, W = w - 10, X = (i: number) => L + i / (n - 1) * (W - L), Y = (v: number) => 8 + (hi - v) / (hi - lo) * (H - 8); c.lineWidth = 1; c.textBaseline = 'middle'; c.textAlign = 'right'
      for (const v of nice(lo, hi, H / 44)) { c.strokeStyle = ink(v ? '--grid' : '--edge'); c.beginPath(); c.moveTo(L, Y(v)); c.lineTo(W, Y(v)); c.stroke(); c.fillStyle = ink('--soft'); c.fillText(String(+v.toFixed(2)), L - 7, Y(v)) }
      for (const [x, col] of list) { c.beginPath(); x.best.forEach((v, i) => c.lineTo(X(i), Y(v))); for (let i = n - 1; i >= 0; i--) c.lineTo(X(i), Y(-x.worst[i])); c.fillStyle = ink(col) + '24'; c.fill() }
      for (const [x, col] of list) { c.beginPath(); x.now.forEach((v, i) => c.lineTo(X(i), Y(v))); c.strokeStyle = ink(col); c.lineWidth = 2.2; c.stroke() }
      c.lineWidth = 1; if (at && at.x > L && at.x < W) { c.strokeStyle = ink('--soft'); c.setLineDash([3, 3]); c.beginPath(); c.moveTo(at.x, 8); c.lineTo(at.x, H); c.stroke(); c.setLineDash([]) }
      c.fillStyle = ink('--soft'); c.textAlign = 'left'; c.fillText(tr('Entrée'), L, h - 9); c.textAlign = 'center'; c.fillText(tr('Moitié du trade'), (L + W) / 2, h - 9); c.textAlign = 'right'; c.fillText(tr('Sortie'), W, h - 9) }} />
}

function Mirror({ r }: { r: Full }) {
  const u = unit(r), t = r.trades, top = Math.max(1, middle(t.map(x => Math.max(x.best, x.worst)), .97)!), step = [.1, .25, .5, 1, 2, 5].find(s => top / s <= 14) ?? top / 14, n = Math.ceil(top / step)
  const count = (k: 'best' | 'worst') => { const b = Array(n).fill(0); for (const x of t) b[Math.min(n - 1, Math.floor(x[k] / step))]++; return b as number[] }, up = count('best'), down = count('worst'), most = Math.max(...up, ...down)
  return <Plot label="Répartition du MAE et du MFE" deps={[r]} read={(w, _, at) => { const i = Math.floor(at.x / w * 2 * n) - n, k = i < 0 ? -i - 1 : i, v = (i < 0 ? down : up)[k]; return v == null ? null : [`${i < 0 ? 'MAE' : 'MFE'} ${num(k * step)} ${tr('à')} ${k === n - 1 ? '…' : num((k + 1) * step)}${u}`, `${v} trades, ${pct(v / t.length)}`] }}
    draw={(c, w, h, at) => { const W = w / 2 / n, H = h - 20, mid = w / 2; c.textBaseline = 'middle'
      for (const [v, col, s] of [[down, '--lineD', -1], [up, '--lineB', 1]] as [number[], string, number][]) v.forEach((k, i) => { const x = s > 0 ? mid + i * W : mid - (i + 1) * W, y = k / most * (H - 18); c.globalAlpha = at && (at.x < x || at.x > x + W) ? .6 : 1; c.fillStyle = ink(col); c.fillRect(x + 1, H - y, Math.max(1, W - 2), y); c.globalAlpha = 1; if (k && W > 26) { c.fillStyle = ink('--mid'); c.textAlign = 'center'; c.fillText(pct(k / t.length, 0), x + W / 2, H - y - 8) } })
      c.strokeStyle = ink('--edge'); c.beginPath(); c.moveTo(0, H + .5); c.lineTo(w, H + .5); c.moveTo(mid + .5, 0); c.lineTo(mid + .5, H); c.stroke(); c.fillStyle = ink('--soft'); c.textAlign = 'center'
      const each = Math.max(1, Math.ceil(46 / W)); for (let i = 0; i <= n; i += each) for (const s of i ? [-1, 1] : [1]) { const x = mid + s * i * W; if (x > 14 && x < w - 14) c.fillText(`${s < 0 ? '−' : ''}${+(i * step).toFixed(2)}`, x, h - 7) } }} />
}

function Results({ r }: { r: Full }) {
  const u = unit(r), t = r.trades, sides: [string, T[]][] = [['Achats', t.filter(x => x.side > 0)], ['Ventes', t.filter(x => x.side < 0)]]
  const runs = useMemo(() => { const out = { win: [] as number[], loss: [] as number[] }; let k = 0, was: boolean | undefined; for (const x of t) { const w = x.pnl > 0; if (w === was) k++; else { if (was != null) out[was ? 'win' : 'loss'].push(k); k = 1; was = w } } if (was != null) out[was ? 'win' : 'loss'].push(k); return out }, [r])
  const long = Math.min(12, Math.max(...runs.win, ...runs.loss, 1)), at = (v: number[], i: number) => v.filter(x => i === 12 ? x >= 12 : x === i).length
  const sum = (l: T[]) => l.reduce((a, x) => a + x.pnl, 0), won = (l: T[]) => pct(l.filter(x => x.pnl > 0).length / l.length, 0)
  const why = (['stop', 'trail', 'target', 'signal', 'time', 'end'] as const).map((k): [string, T[]] => [REASON[k][0].toUpperCase() + REASON[k].slice(1), t.filter(x => x.reason === k)]).filter(x => x[1].length)
  return <div className="sx-page p-tr-results">
    <Tile name="Un trait par trade, puis leur somme" area="cu" note={`${tr('en')} ${u.trim()}`}><Pulse r={r} /></Tile>
    <Tile name="Distribution" area="di"><Hist r={r} /></Tile>
    <Tile name="D'où vient l'argent" area="or" note="chaque sortie, puis ce qui reste"><Falls r={r} steps={why.map(([k, l]) => ({ name: k, sum: sum(l), n: l.length, won: won(l), avg: mean(l.map(x => x.r)) }))} />
      <dl className="purse">{(sides.every(x => x[1].length) ? [...sides, ['Total', t] as [string, T[]]] : sides.filter(x => x[1].length)).map(([k, l]) => <div key={k}><dt>{k}</dt><dd className={tone(sum(l))}>{cash(sum(l), r.cur)}</dd><small title={`${num(l.length, 0)} trades`}>{`${won(l)} ${tr('gagnants')}, ${num(mean(l.map(x => x.r)))}${u}`}</small></div>)}</dl></Tile>
    <Tile name="Séries" area="se" note="gains et pertes à la suite"><Bars label="Longueur des séries" v={Array.from({ length: long * 2 }, (_, i) => i < long ? -at(runs.loss, long - i) : at(runs.win, i - long + 1))} names={Array.from({ length: long * 2 }, (_, i) => String(i < long ? long - i : i - long + 1))} say={v => `${num(Math.abs(v), 0)}`} /></Tile>
    <Tile name={`Résultat moyen sur ${r.window} trades`} area="ro"><Rolling r={r} /></Tile></div>
}

/** Money by kind of exit: each step starts where the last one ended, what is left stands at the end. */
type Step = { name: string; sum: number; n: number; won: string; avg: number | null }
function Falls({ r, steps }: { r: Full; steps: Step[] }) {
  const u = unit(r), list = useMemo(() => { let a = 0; return [...[...steps].sort((x, y) => y.sum - x.sum).map(s => ({ ...s, from: a, to: a += s.sum, end: false })), { name: 'Reste', sum: a, n: r.trades.length, won: '', avg: mean(r.trades.map(t => t.r)), from: 0, to: a, end: true }] }, [steps, r])
  const hi = Math.max(0, ...list.map(s => Math.max(s.from, s.to))), lo = Math.min(0, ...list.map(s => Math.min(s.from, s.to))), k = list.length
  return <Plot label="Argent gagné ou perdu par type de sortie" deps={[r]} read={(w, _, at) => { const s = list[Math.floor(at.x / w * k)]; return s ? [tr(s.name), cash(s.sum, r.cur), `${num(s.n, 0)} trades${s.won ? `, ${s.won} ${tr('gagnants')}` : ''}`, `${tr('Moyenne')} ${num(s.avg)}${u}`] : null }}
    draw={(c, w, h, at) => { const H = h - 38, W = w / k, b = Math.min(86, W * .56), Y = (v: number) => 24 + (hi - v) / (hi - lo || 1) * (H - 44), mid = (i: number) => (i + .5) * W; c.lineWidth = 1; c.textBaseline = 'middle'; c.textAlign = 'center'
      c.strokeStyle = ink('--edge'); c.beginPath(); c.moveTo(10, Math.round(Y(0)) + .5); c.lineTo(w - 10, Math.round(Y(0)) + .5); c.stroke()
      list.forEach((s, i) => { const y = Math.min(Y(s.from), Y(s.to)), tall = Math.max(2, Math.abs(Y(s.from) - Y(s.to))), on = at && Math.floor(at.x / w * k) === i; c.globalAlpha = !at || on ? 1 : .6; c.fillStyle = ink(s.sum >= 0 ? '--up' : '--down'); c.fillRect(mid(i) - b / 2, y, b, tall)
        if (i < k - 1) { c.strokeStyle = ink('--soft'); c.setLineDash([3, 3]); c.beginPath(); c.moveTo(mid(i) + b / 2, Math.round(Y(s.to)) + .5); c.lineTo(mid(i + 1) - b / 2, Math.round(Y(s.to)) + .5); c.stroke(); c.setLineDash([]) }
        c.globalAlpha = 1; const font = c.font; c.font = font.replace(/^[\d.]+px/, '600 13px'); c.fillText(`${s.sum > 0 ? '+' : ''}${cash(s.sum, r.cur)}`, mid(i), s.sum >= 0 ? y - 11 : y + tall + 12); c.fillStyle = ink('--strong'); c.fillText(tr(s.name), mid(i), h - 26); c.font = font; c.fillStyle = ink('--mid'); c.fillText(s.end ? tr('résultat net') : `${num(s.n, 0)} trades`, mid(i), h - 10) }) }} />
}

function Pulse({ r }: { r: Full }) {
  const t = r.trades, u = unit(r), sum = useMemo(() => { let a = 0; return t.map(x => a += x.r) }, [r]), n = t.length, lo = Math.min(0, ...sum), hi = Math.max(0, ...sum), most = Math.max(1e-9, ...t.map(x => Math.abs(x.r))), R = 52
  return <Plot label="Résultat de chaque trade et leur somme" deps={[r]} read={(w, _, at) => { const i = Math.floor(at.x / (w - R) * n); return t[i] ? [`Trade ${t[i].k + 1}, ${day(t[i].entry_time)}`, `${tr('Résultat')} ${num(t[i].r)}${u}`, `${tr('Somme')} ${num(sum[i])}${u}`] : null }}
    draw={(c, w, h, at) => { const W = w - R, h1 = h * .66, Y = (v: number) => 8 + (hi - v) / (hi - lo || 1) * (h1 - 16), h0 = h1 + (h - h1) / 2, k = (h - h1) / 2 - 6, s = W / n; c.lineWidth = 1; c.textBaseline = 'middle'
      for (const v of nice(lo, hi, h1 / 42)) { c.strokeStyle = ink(v ? '--grid' : '--edge'); c.beginPath(); c.moveTo(0, Y(v)); c.lineTo(W, Y(v)); c.stroke(); c.fillStyle = ink('--soft'); c.fillText(num(v, Math.abs(hi - lo) < 5 ? 1 : 0), W + 8, Y(v)) }
      c.beginPath(); sum.forEach((v, i) => c.lineTo((i + .5) * s, Y(v))); c.strokeStyle = ink('--strong'); c.lineWidth = 1.9; c.stroke(); c.lineWidth = 1
      t.forEach((x, i) => { const y = x.r / most * k; c.fillStyle = ink(x.r >= 0 ? '--up' : '--down'); c.fillRect(i * s, Math.min(h0, h0 - y), Math.max(1, s * .72), Math.max(1, Math.abs(y))) })
      c.strokeStyle = ink('--line'); c.beginPath(); c.moveTo(0, Math.round(h1) + .5); c.lineTo(w, Math.round(h1) + .5); c.stroke(); if (at && at.x < W) { c.strokeStyle = ink('--soft'); c.setLineDash([3, 3]); c.beginPath(); c.moveTo(at.x, 0); c.lineTo(at.x, h); c.stroke(); c.setLineDash([]) } }} />
}

function Rolling({ r }: { r: Full }) {
  const v = r.rolling, ok = v.filter((x): x is number => x != null), R = 44
  if (ok.length < 2) return <Empty>Pas assez de trades.</Empty>
  const lo = Math.min(0, ...ok), hi = Math.max(0, ...ok), pad = (hi - lo) * .08 || .1, X = (i: number, w: number) => i / (v.length - 1) * (w - R), Y = (x: number, h: number) => (hi + pad - x) / (hi - lo + 2 * pad) * h
  return <Plot label="Résultat moyen glissant" deps={[r]} read={(w, _, at) => { const i = Math.round(at.x / (w - R) * (v.length - 1)); return v[i] == null ? null : [`Trade ${i + 1}`, `${num(v[i])}${unit(r)}`] }}
    draw={(c, w, h) => { c.textBaseline = 'middle'; for (const t of nice(lo, hi, 4)) { c.strokeStyle = ink(Math.abs(t) < 1e-9 ? '--edge' : '--grid'); c.beginPath(); c.moveTo(0, Y(t, h)); c.lineTo(w - R, Y(t, h)); c.stroke(); c.fillStyle = ink('--soft'); c.fillText(String(+t.toFixed(2)), w - R + 7, Y(t, h)) }
      const zero = Y(0, h); for (const [a, b, col] of [[0, zero, '--up'], [zero, h - zero, '--down']] as const) { c.save(); c.beginPath(); c.rect(0, a, w - R, b); c.clip(); c.beginPath(); let last = 0, from = -1; v.forEach((x, i) => { if (x != null) { if (from < 0) { from = X(i, w); c.moveTo(from, zero) } c.lineTo(last = X(i, w), Y(x, h)) } }); c.lineTo(last, zero); c.fillStyle = ink(col) + '3d'; c.fill(); c.strokeStyle = ink(col); c.lineWidth = 1.6; c.stroke(); c.lineWidth = 1; c.restore() } }} />
}

function Hours({ r, m }: { r: Full; m?: Review }) {
  const k = place() === 'UTC' ? 'utc' : 'paris', g = m?.clock[k], u = unit(r), busy = g ? DAYS.map((d, i) => [d, i] as const).filter(([, i]) => g.count[i].some(x => x)) : []
  const avg = (r: number, n: number) => n ? r / n : null, col = (h: number) => g ? g.r.reduce((a, x) => a + x[h], 0) : 0, num0 = (h: number) => g ? g.count.reduce((a, x) => a + x[h], 0) : 0
  const lives = useMemo(() => { const v = r.trades.map(t => t.bars), cuts = [...new Set([.2, .4, .6, .8].map(p => middle(v, p)!))], edges = [...cuts, Infinity]; let a = 0; return edges.map(e => { const l = r.trades.filter(t => t.bars > a && t.bars <= e || a === 0 && t.bars === 0), name = e === Infinity ? `> ${a}` : a + 1 >= e ? `${e}` : `${a + 1}–${e}`; a = e; return { name, l } }).filter(x => x.l.length) }, [r])
  const cell = (n: number) => <small>{n}</small>, life = (l: T[], f: (t: T) => number) => mean(l.map(f)) ?? 0
  return <div className="sx-page p-tr-hours">
    <Tile name={`Jour et heure d'entrée, ${place()}`} area="he" note={`${tr('résultat moyen')} (${u.trim()}), ${tr('nombre de trades dessous')}`}>{g ? <table className="week"><thead><tr><th />{Array.from({ length: 24 }, (_, h) => <th key={h}>{h}</th>)}<th>Jour</th></tr></thead><tbody>{busy.map(([d, i]) => { const n = g.count[i].reduce((a, b) => a + b, 0), s = avg(g.r[i].reduce((a, b) => a + b, 0), n); return <tr key={d}><th>{d}</th>{g.count[i].map((q, h) => { const v = avg(g.r[i][h], q); return <td key={h} className={q < 5 ? 'few' : ''} title={q ? `${tr(d)} ${h} h, ${q} trades, ${num(v)}${u}` : undefined} style={shade(v, q)}>{q ? <><b>{num(v, 1)}</b>{cell(q)}</> : null}</td> })}<td className="sum" style={shade(s, n)}><b>{num(s)}</b>{cell(n)}</td></tr> })}
      <tr className="sum"><th>Heure</th>{Array.from({ length: 24 }, (_, h) => { const v = avg(col(h), num0(h)); return <td key={h} style={shade(v, num0(h))}>{num0(h) ? <><b>{num(v, 1)}</b>{cell(num0(h))}</> : null}</td> })}<td style={shade(r.all.average_r, r.trades.length)}><b>{num(r.all.average_r)}</b>{cell(r.trades.length)}</td></tr></tbody></table> : <Empty>Calcul…</Empty>}<p className="note">Case pâle : moins de 5 trades, le hasard suffit à l'expliquer. Trier ses heures après coup embellit toujours un backtest.</p></Tile>
    <Tile name="Argent gagné par heure d'entrée" area="hh"><Bars label="Résultat par heure d'entrée" v={r.hours_paris && k === 'paris' ? r.hours_paris : r.hours} names={Array.from({ length: 24 }, (_, i) => `${i} h`)} every={3} say={v => cash(v, r.cur)} /></Tile>
    <Tile name="Selon la durée du trade" area="du" note={<span className="legend-row"><span><i style={{ background: 'var(--down)' }} />MAE</span><span><i style={{ background: 'var(--up)' }} />MFE</span><span><i style={{ background: 'var(--strong)' }} />Résultat</span></span>}><Lasts u={u} deps={r} list={lives.map(x => ({ name: x.name, n: x.l.length, won: x.l.filter(t => t.pnl > 0).length / x.l.length, bad: life(x.l, t => t.worst), good: life(x.l, t => t.best), r: life(x.l, t => t.r) }))} /></Tile></div>
}
/** One column per length of trade: how far it went against, how far it went for, and where it ended. */
type Life = { name: string; n: number; won: number; bad: number; good: number; r: number }
function Lasts({ list, u, deps }: { list: Life[]; u: string; deps: Full }) {
  const hi = Math.max(.01, ...list.map(x => Math.max(x.good, x.r))), lo = -Math.max(.01, ...list.map(x => Math.max(x.bad, -x.r))), k = list.length, L = 72, T = 27, F = 24
  return <Plot label="MAE, MFE et résultat selon la durée" deps={[deps]} read={(w, _, at) => { const x = list[Math.floor((at.x - L) / (w - L) * k)]; return x ? [`${x.name} ${tr('bougies')}`, `${num(x.n, 0)} trades, ${pct(x.won, 0)} ${tr('gagnants')}`, `MAE −${num(x.bad)}${u}   MFE +${num(x.good)}${u}`, `${tr('Résultat')} ${num(x.r)}${u}`] : null }}
    draw={(c, w, h, at) => { const E = h - 3 * F, W = (w - L) / k, b = Math.min(54, W * .5), Y = (v: number) => T + 18 + (hi - v) / (hi - lo) * (E - T - 36), mid = (i: number) => L + (i + .5) * W, over = at ? Math.floor((at.x - L) / W) : -1; c.lineWidth = 1; c.textBaseline = 'middle'
      const font = c.font, bold = font.replace(/^[\d.]+px/, '600 13px')
      c.fillStyle = ink('--ribbon'); c.fillRect(0, 0, w, T); c.fillRect(0, E, L, h - E); if (over >= 0 && over < k) c.fillRect(L + over * W, 0, W, h)
      c.textAlign = 'right'; for (const v of nice(lo, hi, Math.max(2, E / 46))) { c.strokeStyle = ink(v ? '--grid' : '--edge'); c.beginPath(); c.moveTo(L, Math.round(Y(v)) + .5); c.lineTo(w, Math.round(Y(v)) + .5); c.stroke(); c.fillStyle = ink('--soft'); c.fillText(String(+v.toFixed(2)), L - 9, Y(v)) }
      list.forEach((x, i) => { const m = mid(i); for (const [v, name, side] of [[x.good, '--up', -1], [-x.bad, '--down', 1]] as const) { c.fillStyle = ink(name); c.globalAlpha = .3; c.fillRect(m - b / 2, Math.min(Y(0), Y(v)), b, Math.abs(Y(v) - Y(0))); c.globalAlpha = 1; c.fillRect(m - b / 2, Y(v) - 1.5, b, 3); c.textAlign = 'center'; c.fillText(`${v > 0 ? '+' : ''}${num(v)}`, m, Y(v) + side * 10) } })
      c.strokeStyle = ink('--strong'); c.lineWidth = 2; c.beginPath(); list.forEach((x, i) => c.lineTo(mid(i), Y(x.r))); c.stroke(); c.lineWidth = 2.5; for (const [i, x] of list.entries()) { c.fillStyle = ink('--strong'); c.strokeStyle = ink('--panel'); c.beginPath(); c.arc(mid(i), Y(x.r), 5.5, 0, 7); c.fill(); c.stroke() } c.lineWidth = 1
      c.strokeStyle = ink('--line'); c.beginPath(); for (const y of [T, E, E + F, E + 2 * F]) { c.moveTo(0, Math.round(y) + .5); c.lineTo(w, Math.round(y) + .5) } for (let i = 0; i < k; i++) { const x = Math.round(L + i * W) + .5; c.moveTo(x, 0); c.lineTo(x, h) } c.stroke()
      c.textAlign = 'left'; c.fillStyle = ink('--mid'); ['Bougies', 'Résultat', 'Trades', 'Gagnants'].forEach((t, i) => c.fillText(tr(t), 11, i ? E + (i - .5) * F + 1 : T / 2 + 1))
      c.textAlign = 'center'; list.forEach((x, i) => { const m = mid(i); c.font = bold; c.fillStyle = ink('--strong'); c.fillText(x.name, m, T / 2 + 1); c.fillStyle = ink(x.r > .005 ? '--up' : x.r < -.005 ? '--down' : '--strong'); c.fillText(`${x.r > .005 ? '+' : ''}${num(x.r)}${u}`, m, E + F / 2 + 1); c.font = font; c.fillStyle = ink('--strong'); c.fillText(num(x.n, 0), m, E + 1.5 * F + 1); c.fillText(pct(x.won, 0), m, E + 2.5 * F + 1) }) }} />
}
const shade = (v: number | null, n: number) => v == null ? undefined : { background: `color-mix(in srgb, var(${v >= 0 ? '--up' : '--down'}) ${Math.round(Math.min(1, Math.abs(v)) * 46 * (n < 5 ? .35 : 1) + 4)}%, var(--panel))` }

function One({ t, r, open }: { t: T; r: Full; open: () => void }) {
  const u = unit(r), top = Math.max(t.best, t.worst, Math.abs(t.r), .1), at = (v: number) => 50 + v / top * 47, rank = r.trades.filter(x => x.pnl > t.pnl).length + 1, d = t.entry > 1000 ? 2 : 4, row = (k: string, v: ReactNode) => <div><dt>{k}</dt><dd>{v}</dd></div>
  return <div className="case"><header className={t.pnl > 0 ? 'won' : 'lost'}><small>{t.side > 0 ? 'Achat' : 'Vente'}</small><b className={tone(t.pnl)}>{`${t.pnl > 0 ? '+' : ''}${cash(t.pnl, r.cur, 2)}`}</b><span>{`${tr('Sortie :')} ${tr(REASON[t.reason])}`}</span></header>
    <div className="reach lit"><dl><div><dt>MAE</dt><dd className="down">{`−${num(t.worst)}${u}`}</dd></div><div><dt>Résultat</dt><dd>{`${num(t.r)}${u}`}</dd></div><div><dt>MFE</dt><dd className="up">{`+${num(t.best)}${u}`}</dd></div></dl><div className="rail"><i className="bad" style={{ left: `${at(-t.worst)}%`, right: '50%' }} /><i className="good" style={{ left: '50%', right: `${100 - at(t.best)}%` }} /><b style={{ left: `${at(t.r)}%` }} /><u /></div></div>
    <dl className="lines">{row('Entrée', day(t.entry_time))}{row("Prix d'entrée", num(t.entry, d))}{row('Sortie', day(t.exit_time))}{row('Prix de sortie', num(t.exit, d))}{row('Durée', `${t.bars} ${tr(t.bars > 1 ? 'bougies' : 'bougie')}`)}{row('Taille', num(t.size, 4))}{row('Frais', cash(t.fees, r.cur, 2))}{row('Rang', `${rank} / ${r.trades.length}`)}</dl>
    <button className="primary" onClick={open}>Revoir ce trade bougie par bougie<ArrowRight size={14} /></button></div>
}

const said = (d: string, o: Intl.DateTimeFormatOptions) => new Date(d + 'T00:00:00Z').toLocaleDateString(locale, { timeZone: 'UTC', ...o })
const long = (d: string) => said(d, { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' })
const lasted = (t: T) => { const m = Math.round((Date.parse(t.exit_time) - Date.parse(t.entry_time)) / 60000), h = Math.floor(m / 60), d = Math.floor(h / 24); return !m ? tr('même bougie') : d ? `${d} ${tr('j')}${h % 24 ? ` ${h % 24}h` : ''}` : h ? `${h}h${m % 60 ? ` ${m % 60}` : ''}` : `${m} min` }
const plain = (v: string) => v.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase()
type Sift = { side: string; end: string; why: string; from: string; to: string; text: string }
const NONE: Sift = { side: '', end: '', why: '', from: '', to: '', text: '' }
const DAY = 29, ROW = 31

/** The journal: what to keep on the left, the trades day by day, and the one that was picked. */
function Log({ r, one, pick, open }: { r: Full; one?: T; pick: (t: T) => void; open: (t: T) => void }) {
  const [f, setF] = useState(NONE), [by, setBy] = useState<'date' | 'best' | 'worst' | 'long'>('date'), [y, setY] = useState(0), [tall, setTall] = useState(700), box = useRef<HTMLDivElement>(null), u = unit(r), set = (x: Partial<Sift>) => setF({ ...f, ...x })
  const whys = [...new Set(r.trades.map(t => t.reason))], top = useMemo(() => Math.max(.5, middle(r.trades.map(t => Math.max(t.best, t.worst)), .97) ?? 1), [r])
  const rows = useMemo(() => { const q = plain(f.text.trim()), l = r.trades.filter(t => { const d = day(t.entry_time), date = d.slice(0, 10); return (!f.side || (f.side === 'long') === t.side > 0) && (!f.end || (f.end === 'win') === t.pnl > 0) && (!f.why || t.reason === f.why) && (!f.from || date >= f.from) && (!f.to || date <= f.to) && (!q || plain(`#${t.k + 1} ${d} ${long(date)} ${tr(t.side > 0 ? 'Achat' : 'Vente')} ${tr(REASON[t.reason])}`).includes(q)) }); return l.sort((a, b) => by === 'best' ? b.pnl - a.pnl : by === 'worst' ? a.pnl - b.pnl : by === 'long' ? b.bars - a.bars : b.k - a.k) }, [r, f, by])
  const month = useMemo(() => new Set(rows.map(t => day(t.entry_time).slice(0, 10))).size * 1.6 > rows.length, [rows]), cut = month ? 7 : 10  // few trades a day: one heading a month is enough
  const { items, total } = useMemo(() => { const out: { y: number; t?: T; date?: string; sum?: number; n?: number }[] = []; let at = 0, head: (typeof out)[number] | undefined; for (const t of rows) { const d = day(t.entry_time).slice(0, cut); if (by === 'date') { if (head?.date !== d) { out.push(head = { y: at, date: d, sum: 0, n: 0 }); at += DAY } head!.sum! += t.pnl; head!.n!++ } out.push({ y: at, t }); at += ROW } return { items: out, total: at } }, [rows, by, cut])
  useEffect(() => { const el = box.current; if (!el) return; const o = new ResizeObserver(() => setTall(el.clientHeight)); o.observe(el); return () => o.disconnect() }, [])
  useEffect(() => { box.current?.scrollTo(0, 0); setY(0) }, [f, by, r])
  const seen = items.filter(i => i.y > y - 400 && i.y < y + tall + 400), won = rows.filter(t => t.pnl > 0), net = rows.reduce((a, t) => a + t.pnl, 0), avg = mean(rows.map(t => t.r)), dirty = JSON.stringify(f) !== JSON.stringify(NONE)
  const move = (e: React.KeyboardEvent) => { const d = e.key === 'ArrowDown' ? 1 : e.key === 'ArrowUp' ? -1 : 0; if (!d || !one) return; e.preventDefault(); const t = rows[Math.max(0, Math.min(rows.length - 1, rows.indexOf(one) + d))], i = items.find(x => x.t === t), el = box.current; if (!t || !i || !el) return; pick(t); if (i.y < el.scrollTop + DAY) el.scrollTop = i.y - DAY; else if (i.y + ROW > el.scrollTop + el.clientHeight) el.scrollTop = i.y + ROW - el.clientHeight }
  // How many trades each choice would leave, with the other choices as they are.
  const many = (y: Partial<Sift>, x = { ...f, ...y }) => r.trades.filter(t => (!x.side || (x.side === 'long') === t.side > 0) && (!x.end || (x.end === 'win') === t.pnl > 0) && (!x.why || t.reason === x.why)).length
  return <div className="sx-page p-tr-list">
    <Tile name="Filtres" area="fi" note={dirty ? <button className="link" onClick={() => setF(NONE)}>Réinitialiser</button> : undefined}><div className="sift">
      <label className="find"><Search size={13} /><input value={f.text} onChange={e => set({ text: e.target.value })} placeholder={tr('Date, numéro, cause…')} /></label>
      {([['side', 'Sens', [['', 'Tous'], ['long', 'Achats'], ['short', 'Ventes']]], ['end', 'Résultat', [['', 'Tous'], ['win', 'Gagnés'], ['loss', 'Perdus']]]] as const).map(([k, name, list]) => <div className="field" key={k}><span>{name}</span><div className="pick3">{list.map(([v, l]) => <button key={v} aria-pressed={f[k] === v} onClick={() => set({ [k]: v })}><b>{num(many({ [k]: v }), 0)}</b><small>{l}</small></button>)}</div></div>)}
      {whys.length > 1 && <div className="field"><span>Cause de sortie</span><div className="pick3 two">{['', ...whys].map(k => <button key={k} aria-pressed={f.why === k} onClick={() => set({ why: k })}><b>{num(many({ why: k }), 0)}</b><small>{k ? REASON[k as T['reason']][0].toUpperCase() + REASON[k as T['reason']].slice(1) : 'Toutes'}</small></button>)}</div></div>}
      <label className="field"><span>Du</span><input type="date" value={f.from} onChange={e => set({ from: e.target.value })} /></label><label className="field"><span>Au</span><input type="date" value={f.to} onChange={e => set({ to: e.target.value })} /></label></div></Tile>
    <Tile name="Journal des trades" area="li" note={<select className="sorter" aria-label={tr('Trier')} value={by} onChange={e => setBy(e.target.value as typeof by)}><option value="date">Par date</option><option value="best">Plus gros gains</option><option value="worst">Plus grosses pertes</option><option value="long">Plus longs</option></select>}><div className={`tradelog ${by !== 'date' ? 'dated' : month ? 'daily' : ''}`}>
      <dl>{([['Trades', num(rows.length, 0), ''], ['Gagnants', rows.length ? pct(won.length / rows.length, 0) : '–', ''], ['Résultat moyen', avg == null ? '–' : num(avg) + u, tone(avg)], ['Résultat net', cash(net, r.cur), tone(net)]] as const).map(([k, v, c]) => <div key={k}><dt>{k}</dt><dd className={c}>{v}</dd></div>)}</dl>
      <p className="log-head"><span>Entrée</span><span>N°</span><span>Sens</span><span>Cause</span><span>Durée</span><span title={tr('Du pire au meilleur moment. Le trait est la sortie.')}>Parcours</span><span>{u.trim()}</span><span>Résultat</span></p>
      <div className="log-body" ref={box} tabIndex={0} role="listbox" aria-label={tr('Journal des trades')} onKeyDown={move} onScroll={e => setY(e.currentTarget.scrollTop)}>{!rows.length && <Empty>Aucun trade ne correspond à ces filtres.</Empty>}<div style={{ height: total }}>{seen.map(i => i.t ? (t => <button key={t.k} tabIndex={-1} role="option" aria-selected={t === one} className="log-row" style={{ top: i.y, height: ROW }} onClick={() => pick(t)}><span>{by !== 'date' ? day(t.entry_time) : month ? `${day(t.entry_time).slice(8, 10)}/${day(t.entry_time).slice(5, 7)} ${day(t.entry_time).slice(11, 16)}` : day(t.entry_time).slice(11, 16)}</span><span className="no">{t.k + 1}</span><span className={t.side > 0 ? 'buy' : 'sell'}><i>{t.side > 0 ? '▲' : '▼'}</i>{t.side > 0 ? 'Achat' : 'Vente'}</span><span>{REASON[t.reason]}</span><span className="muted">{lasted(t)}</span>
        <span className="duo-bar"><u className="bad" style={{ left: `${50 - Math.min(1, t.worst / top) * 50}%`, width: `${Math.min(1, t.worst / top) * 50}%` }} /><u className="good" style={{ left: '50%', width: `${Math.min(1, t.best / top) * 50}%` }} /><b style={{ left: `${50 + Math.max(-1, Math.min(1, t.r / top)) * 50}%` }} /></span><span className={tone(t.pnl)}>{`${t.r > 0 ? '+' : ''}${num(t.r)}`}</span><strong className={tone(t.pnl)}>{`${t.pnl > 0 ? '+' : ''}${cash(t.pnl, r.cur, 2)}`}</strong></button>)(i.t) : <p key={i.date} className="log-day" style={{ top: i.y, height: DAY }}><b>{month ? said(i.date!.slice(0, 7) + '-01', { month: 'long', year: 'numeric' }) : long(i.date!)}</b><span>{`${i.n} ${i.n! > 1 ? 'trades' : 'trade'}`}</span><strong className={tone(i.sum!)}>{`${i.sum! > 0 ? '+' : ''}${cash(i.sum!, r.cur, 2)}`}</strong></p>)}</div></div></div></Tile>
    <Tile name={one ? `Trade ${one.k + 1}` : 'Un trade'} area="un">{one ? <One t={one} r={r} open={() => open(one)} /> : <Empty>Clique sur une ligne pour lire le trade.</Empty>}</Tile></div>
}
