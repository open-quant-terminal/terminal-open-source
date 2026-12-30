import { useEffect, useMemo, useState } from 'react'
import { api, num, pct, type Bars } from './api'
import type { Ctx } from './App'
import { dayOf, parts } from './clock'
import { ink, lookNow } from './design'
import { useFeeds } from './Feeds'
import { Desk, Empty, Rules, Strip, Tile, asset, title } from './Kit'
import { locale, tr } from './lang'
import { Countdown, useClock, type Calendar } from './Macro'
import { Lines, Plot, date } from './Plots'
import { Reading, Shelf } from './Designs'
import { Go } from './Variants'

const FAMILY: Record<string, string> = { crypto: 'Crypto', indices: 'Indices', forex: 'Forex', metals: 'Métaux', energy: 'Énergie', stocks: 'Actions', futures: 'Futures', rates: 'Taux', other: '' }
const ASK = [['RSI', 'RSI 14'], ['ADX', 'ADX 14'], ['NATR', 'ATR, % du prix'], ['ZSCORE', 'Écart à la moyenne']] as const
type Scale = { name: string; value: string; at: number; /** Marks between zones, from 0 to 1. */ cuts: number[]; say: string; tone?: string }
const share = (v: number, a: number, b: number) => Math.max(0, Math.min(1, (v - a) / (b - a)))
/** Where each measure stands on its own scale: a mark on a track says it faster than a sentence. */
function scales(b: Bars, v: Record<string, number | null>, last: number, day: number): Scale[] {
  const n = b.close.length, mean = (k: number) => { const s = b.close.slice(-k); return s.reduce((x, y) => x + y, 0) / s.length }, year = b.close.slice(-Math.min(n, Math.round(365 * day))), lo = Math.min(...year), hi = Math.max(...year), out: Scale[] = []
  const rsi = v.RSI, adx = v.ADX, z = v.ZSCORE, natr = v.NATR
  if (rsi != null) out.push({ name: 'RSI 14', value: num(rsi, 0), at: rsi / 100, cuts: [.3, .7], say: rsi > 70 ? 'hausse forte' : rsi < 30 ? 'baisse forte' : 'zone neutre', tone: rsi > 70 || rsi < 30 ? 'warn' : '' })
  if (adx != null) out.push({ name: 'ADX 14', value: num(adx, 0), at: share(adx, 0, 60), cuts: [20 / 60, 25 / 60], say: adx > 25 ? 'tendance installée' : adx < 20 ? 'sans tendance' : 'entre les deux' })
  if (z != null) out.push({ name: 'Écart à la moyenne', value: num(z), at: share(z, -4, 4), cuts: [.25, .75], say: Math.abs(z) > 2 ? 'loin de sa moyenne' : 'proche de sa moyenne', tone: Math.abs(z) > 2 ? 'warn' : '' })
  if (n > 200) { const d = last / mean(200) - 1; out.push({ name: 'Moyenne de 200 bougies', value: `${d >= 0 ? '+' : ''}${pct(d, 1)}`, at: share(d, -.15, .15), cuts: [.5], say: d > 0 ? 'prix au-dessus' : 'prix en dessous' }) }
  out.push({ name: 'Place dans l\'année', value: pct(share(last, lo, hi), 0), at: share(last, lo, hi), cuts: [.5], say: share(last, lo, hi) > .8 ? 'près du plus haut' : share(last, lo, hi) < .2 ? 'près du plus bas' : 'au milieu' })
  if (natr != null) { const r = b.close.slice(-1000).map((c, i, s) => i ? Math.abs(c / s[i - 1] - 1) : 0).slice(1).sort((x, y) => x - y), now = b.close.slice(-15).map((c, i, s) => i ? Math.abs(c / s[i - 1] - 1) : 0).slice(1), m = now.reduce((x, y) => x + y, 0) / now.length, avg = r.reduce((x, y) => x + y, 0) / r.length || 1, k = m / avg; out.push({ name: 'ATR, % du prix', value: num(natr), at: share(k, 0, 2), cuts: [.5], say: k > 1.3 ? 'plus agité que d\'habitude' : k < .7 ? 'plus calme que d\'habitude' : 'agitation habituelle', tone: k > 1.3 ? 'warn' : '' }) }
  if (b.volume.some(x => x > 0) && n > 200) { const v1 = b.volume.slice(-21, -1).reduce((x, y) => x + y, 0) / 20, v2 = b.volume.slice(-500).reduce((x, y) => x + y, 0) / Math.min(500, n), k = v1 / (v2 || 1); out.push({ name: 'Volume récent', value: `${num(k, 1)}×`, at: share(k, 0, 2), cuts: [.5], say: k > 1.3 ? 'plus fort que d\'habitude' : k < .7 ? 'plus faible que d\'habitude' : 'volume habituel' }) }
  return out
}

export function Cockpit(c: Ctx) {
  const [v, setV] = useState<Record<string, number | null>>({}), b = c.bars
  const [seen, setSeen] = useState<{ name: string; close: number[]; change: number }[]>([]), [cal, setCal] = useState<Calendar>(), now = useClock()
  useEffect(() => { api<typeof seen>('/watch').then(setSeen).catch(() => {}) }, [c.datasets])
  useEffect(() => { api<Calendar>('/macro/calendar').then(setCal).catch(() => {}) }, [])
  const shelf = useFeeds(c.datasets), feed = (d: string) => shelf?.feeds.find(f => f.name === d)
  const next = (cal?.events ?? []).filter(e => e.high && Date.parse(e.time) > now).slice(0, 8)
  useEffect(() => {
    if (!b) return
    let on = true
    Promise.all(ASK.map(([k]) => api<{ outputs: Record<string, (number | null)[]> }>('/indicators/compute', { dataset: b.name, name: k, limit: 1 }).then(r => [k, Object.values(r.outputs)[0].at(-1) ?? null] as const))).then(x => on && setV(Object.fromEntries(x))).catch(c.fail)
    return () => { on = false }
  }, [b])
  const line = useMemo(() => { if (!b) return; const n = Math.max(0, b.time.length - 500), daily = b.quality.step_seconds >= 86400; return { rows: [{ name: 'Prix', values: b.close.slice(n), color: ink('--series'), width: 1.6 }], at: b.time.slice(n).map(t => daily ? date(t) : dayOf(t).slice(5)) } }, [b])
  const curve = useMemo(() => c.test && { rows: [{ name: 'Capital', values: c.test.equity, color: ink('--series'), width: 1.6 }], at: c.test.time.map(date) }, [c.test])
  if (!b || !line) return <Empty>{c.dataset ? 'Chargement…' : 'Aucune donnée ouverte.'}{!c.dataset && <button className="primary" onClick={() => c.go('data')}>Connecter une source</button>}</Empty>
  const last = c.tick?.close ?? b.close.at(-1)!, d = last >= 10 ? 2 : 5, step = b.quality.step_seconds || 86400, move = (days: number) => { const k = b.close.length - 1 - Math.max(1, Math.round(days * 86400 / step * (step >= 86400 && days > 1 ? 5 / 7 : 1))); return k < 0 ? null : last / b.close[k] - 1 }
  const year = b.close.slice(-Math.min(b.close.length, Math.round(365 * 86400 / step))), hi = Math.max(...year), m = c.test?.metrics
  return <div className="sx-inst"><Desk c={c} />
    <div className="sx-page p-home"><Strip list={[['Dernier prix', num(last, d)], ['Un jour', pct(move(1), 2), move(1)], ['Une semaine', pct(move(7), 1), move(7)], ['Un mois', pct(move(30), 1), move(30)], ['Sous le plus haut', pct(last / hi - 1, 1)], ...ASK.slice(0, 3).map(([k, l]) => [l, num(v[k], k === 'NATR' ? 2 : 0)] as [string, string])]} />
      <Tile name="Prix" area="pr" note={`${title(b.name)}, ${line.at.length} ${tr('dernières bougies')}`}><Lines label="Prix" rows={line.rows} at={line.at} say={x => num(x, last >= 1000 ? 0 : d)} area /></Tile>
      <Tile name="Marchés enregistrés" area="da" note={String(c.datasets.length)}><Shelf on={b.name} open={c.openDataset} rows={seen.map(x => { const f = feed(x.name), from = f?.venue || f?.source || asset(x.name).from; return { id: x.name, label: tr(asset(x.name).label), tf: asset(x.name).tf, source: from.charAt(0).toUpperCase() + from.slice(1), kind: f?.kind ? tr(FAMILY[f.kind] ?? f.kind) : '', close: x.close, change: x.change } })} /></Tile>
      <Tile name="Volume à chaque prix" area="vo" note={`${Math.min(1440, b.time.length)} ${tr('dernières bougies')}`}><Profile b={b} d={d} last={last} /></Tile>
      <Tile name="Lecture du marché" area="re" note={title(b.name)}><Reading b={b} list={scales(b, v, last, 86400 / step)} /></Tile>
      <Tile name={c.spec ? c.spec.name : 'Stratégie'} area="st" note={c.spec && <Go run={() => c.go('backtest')} />}>{!c.spec ? <Empty>Aucune stratégie ouverte.<button className="primary" onClick={() => c.go('strategies')}>Créer une stratégie</button></Empty> : m && curve ? <><Strip list={[['Rendement', pct(m.total_return), m.total_return], ['Drawdown', pct(m.max_drawdown)], ['Trades', String(m.trades)]]} /><Lines label="Capital" rows={curve.rows} at={curve.at} base={c.money.cash} say={x => num(x, 0)} area /></> : <Rules spec={c.spec} />}</Tile>
      <Tile name="Annonces à venir" area="ag" note={<button className="link" onClick={() => c.go('macro')}>Macro</button>}>{next[0] && !next[0].all_day && <div className="next"><span>{next[0].title}</span><b><Countdown to={next[0].time} /></b></div>}{next.map((e, i) => <div className="date-row" key={i}><time>{stampOf(e)}</time><b>{e.all_day ? '' : parts(Date.parse(e.time)).time}</b><span title={e.title}>{e.title}</span></div>)}{!next.length && <Empty>{cal ? 'Rien de prévu.' : 'Chargement…'}</Empty>}</Tile></div></div>
}

const stampOf = (e: { time: string; all_day?: boolean }) => new Date(e.time).toLocaleDateString(locale, { weekday: 'short', day: 'numeric', month: 'short', timeZone: e.all_day ? 'America/New_York' : lookNow().zone })

/** Volume traded in each price range, over the latest bars. Without volume in the data, time spent is counted. */
function Profile({ b, d, last }: { b: Bars; d: number; last: number }) {
  const p = useMemo(() => {
    const from = Math.max(0, b.time.length - 1440), low = b.low.slice(from), high = b.high.slice(from), vol = b.volume.slice(from), real = vol.some(x => x > 0), lo = Math.min(...low), hi = Math.max(...high), n = 24, step = (hi - lo) / n || 1, v = Array<number>(n).fill(0)
    low.forEach((l, i) => { const a = Math.min(n - 1, Math.floor((l - lo) / step)), z = Math.min(n - 1, Math.floor((high[i] - lo) / step)); for (let k = a; k <= z; k++) v[k] += (real ? vol[i] : 1) / (z - a + 1) })
    const all = v.reduce((x, y) => x + y, 0) || 1
    return { v: v.map(x => x / all), lo, step, n, real }
  }, [b])
  const top = Math.max(...p.v), at = Math.min(p.n - 1, Math.max(0, Math.floor((last - p.lo) / p.step))), row = (y: number, h: number) => p.n - 1 - Math.floor(y / h * p.n)
  return <Plot label="Volume à chaque prix" deps={[p, at]} read={(_, h, q) => { const k = row(q.y, h); return p.v[k] == null ? null : [`${num(p.lo + k * p.step, d)} ${tr('à')} ${num(p.lo + (k + 1) * p.step, d)}`, `${pct(p.v[k])} ${tr(p.real ? 'du volume' : 'du temps')}`] }}
    draw={(c, w, h, q) => { const H = h / p.n, L = 62; c.textBaseline = 'middle'
      p.v.forEach((x, k) => { const y = h - (k + 1) * H; c.globalAlpha = q && row(q.y, h) !== k ? .6 : 1; c.fillStyle = ink(k === at ? '--strong' : '--series'); c.fillRect(L, y + 1, Math.max(1, x / top * (w - L)), Math.max(1, H - 2)); c.globalAlpha = 1; if (k % 4 === 2 || k === at) { if (k !== at && Math.abs(k - at) < 2) return; c.fillStyle = ink(k === at ? '--strong' : '--soft'); c.textAlign = 'right'; c.fillText(num(p.lo + (k + .5) * p.step, d), L - 6, y + H / 2) } }) }} />
}
