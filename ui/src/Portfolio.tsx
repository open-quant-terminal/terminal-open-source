import { Trash2, Trophy } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { api, num, pct, type Spec } from './api'
import type { Ctx } from './App'
import { looked } from './Backtest'
import { ink } from './design'
import { Choice, Empty, Field, Group, Place, Strip, Tabs, Tile, title, useAsk, useStrategies } from './Kit'
import { tr } from './lang'
import { useFeeds } from './Feeds'
import { Heat, Plot, date, nice, path } from './Plots'
import { Drop } from './Variants'
import { FEWEST } from './Team'

export type Item = { dataset: string; spec: Spec }
type Stats = { return: number; sharpe: number; max_drawdown: number; volatility: number }
type Result = { days: number; split: number; time: number[]; curve: number[]; curves: number[][]; correlation: number[][]; items: { name: string; weight: number; risk: number; train: Stats; test: Stats | null }[]; train: Stats; test: Stats | null }
const METHODS: Record<string, string> = { equal: 'Parts égales', inverse_vol: 'Inverse de la volatilité', risk_parity: 'Risque égal pour chacune', min_variance: 'Variance minimale' }

export function Portfolio(c: Ctx) {
  const [method, setMethod] = useState('risk_parity'), [r, setR] = useState<Result>(), [n, setN] = useState(6), [why, setWhy] = useState(''), [openKey, setOpen] = useState(''), { lib, mine } = useStrategies(c.fail)
  const kept = useRef(''), unseen = Math.max(.1, c.unseen || .3), about = JSON.stringify([c.basket, method, c.money, unseen]), reveal = openKey === about, key = about + reveal
  useEffect(() => {
    if (kept.current === key) return
    setR(undefined); setWhy('')
    if (c.basket.length < 2) return
    let on = true
    api<Result>('/portfolio', { items: c.basket, method, money: c.money, unseen, reveal }).then(x => { if (on) { kept.current = key; setR(x) } }).catch(e => on && setWhy((e as Error).message))
    return () => { on = false }
  }, [key])
  const sample = () => { const seen = new Set<string>(); c.setBasket([...lib].sort(() => Math.random() - 0.5).filter(s => !seen.has(s.family) && seen.add(s.family)).slice(0, n).map(spec => ({ dataset: c.dataset, spec }))) }
  const [tooFew, setTooFew] = useState(false)
  const names = r?.items.map((_, i) => String(i + 1)) ?? []
  const [view, setView] = useState<'mix' | 'markets'>('mix')
  const tabs = <Tabs list={[['mix', 'Portefeuille de stratégies'], ['markets', 'Corrélation des marchés']] as const} on={view} set={setView} />
  if (view === 'markets') return <div className="sx-inst">{tabs}<Markets c={c} /></div>
  return <div className="sx-inst">{tabs}<div className="sx-ribbon"><Group name="Ajouter"><div className="lab">Marché<Place s={{ dataset: c.dataset, datasets: c.datasets, setDataset: c.openDataset }} /></div><label>Stratégie<Choice s={{ spec: c.spec, setSpec: c.setSpec, mine, lib }} /></label><button disabled={!c.spec} onClick={() => c.setBasket([...c.basket, { dataset: c.dataset, spec: c.spec! }])}>Ajouter</button></Group>
      <Group name="Tirage au hasard"><Field label="Nombre" value={n} min={2} max={30} set={v => setN(Math.round(v))} /><button disabled={!lib.length || !c.dataset} onClick={sample}>Tirer au hasard</button></Group>
      <Group name="Répartition"><label>Méthode<select value={method} onChange={e => setMethod(e.target.value)}>{Object.entries(METHODS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label></Group>
      <Group name="Ton portefeuille"><div className={"lab cz-send" + (tooFew && c.basket.length < FEWEST ? " short" : "")}><span role="status">{c.basket.length < FEWEST ? `${c.basket.length} ${tr('sur 5 stratégies au minimum')}` : `${c.basket.length} ${tr('stratégies prêtes')}`}</span><div><button disabled={!c.basket.length} onClick={() => c.setBasket([])}><Trash2 size={14} />Vider</button>
        <button className="primary" title={c.basket.length < FEWEST ? 'Il faut au moins 5 stratégies.' : "Écarte les stratégies qui se copient, partage le risque, puis ouvre le simulateur. La stratégie affichée en haut ne change pas."} onClick={() => { if (c.basket.length < FEWEST) return setTooFew(true); c.setTeam({ on: true, method }); c.go('prop') }}><Trophy size={14} />Tester en prop firm</button></div></div></Group></div>
    {c.basket.length < 2 ? <Empty>Il faut au moins deux stratégies. Ajoute celles que tu testes ou tire-en au hasard.</Empty> : why ? <section className="sx-tile lone"><header><h2>Portefeuille non calculé</h2></header><div className="pad"><p className="down">{why}</p><table><thead><tr><th>Stratégie</th><th>Marché</th><th /></tr></thead><tbody>{c.basket.map((x, i) => <tr key={i}><td>{x.spec.name}</td><td className="muted">{title(x.dataset)}</td><td className="n"><Drop name={x.spec.name} run={() => c.setBasket(c.basket.filter((_, k) => k !== i))} /></td></tr>)}</tbody></table></div></section> : !r ? <Empty>Calcul du portefeuille…</Empty> : <div className="sx-page p-folio">
      <Strip list={([['Rendement', 'return', pct], ['Sharpe', 'sharpe', num], ['Drawdown max', 'max_drawdown', pct], ['Volatilité', 'volatility', pct]] as const).flatMap(([l, k, f]) => [[`${tr(l)}, ${tr('appris')}`, f(r.train[k])], [`${tr(l)}, ${tr('jamais vu')}`, r.test ? f(r.test[k]) : tr('fermé'), r.test && (k === 'return' || k === 'sharpe') ? r.test[k] : null]] as [string, string, (number | null)?][])} />
      <Tile name="Ensemble contre chacune" area="li" note={r.test ? `${r.days} ${tr('jours. Zone teintée : jamais vue par la répartition.')}` : <button className="link" onClick={() => { setOpen(about); for (const d of new Set(c.basket.map(x => x.dataset))) looked({ dataset: d, unseen }) }}>Ouvrir la période jamais vue</button>}><Race r={r} /></Tile>
      <Tile name="Répartition" area="ta" note={`${r.items.length} ${tr('stratégies')}`}><table className="cz-list"><thead><tr><th>N°</th><th>Stratégie</th><th title="Part du capital">Poids</th><th title="Part du risque">Risque</th><th title="Sharpe sur le passé appris">Sharpe</th><th title="Sharpe sur la période jamais vue">Jamais vu</th><th aria-label="Retirer" /></tr></thead><tbody>{r.items.map((x, i) => <tr key={i}><td>{i + 1}</td><td><b title={x.name}>{x.name}</b><small>{c.basket[i] && title(c.basket[i].dataset)}</small></td><td><b>{pct(x.weight)}</b></td><td>{pct(x.risk)}</td><td>{num(x.train.sharpe)}</td><td className={!x.test ? 'muted' : x.test.sharpe >= 0 ? 'up' : 'down'}>{x.test ? num(x.test.sharpe) : 'fermé'}</td><td><Drop name={x.name} run={() => c.setBasket(c.basket.filter((_, k) => k !== i))} /></td></tr>)}</tbody></table></Tile>
      <Tile name="Corrélation" area="co" note="1 : elles bougent ensemble"><Heat mix corner="N°" rows={names} cols={names} v={r.correlation} say={v => num(v, r.items.length > 12 ? 1 : 2)} /></Tile></div>}
  </div>
}

const TINTS = ['--lineC', '--lineB', '--lineD', '--lineE', '--lineA', '--series']
/** The portfolio against each strategy, every line named where it ends. Equal steps for equal percentages, so the first years stay readable. */
function Race({ r }: { r: Result }) {
  const n = r.time.length
  const rows = useMemo(() => { const rank = r.curves.map((v, i) => ({ i, end: v.at(-1) ?? 0 })).sort((a, b) => b.end - a.end).slice(0, TINTS.length).map(x => x.i).sort((a, b) => a - b)
    return [...r.curves.map((v, i) => ({ name: `${i + 1}  ${r.items[i].name.split(' · ')[0]}`, short: String(i + 1), v, tint: rank.includes(i) ? TINTS[rank.indexOf(i)] : '--bench', main: false })), { name: tr('Portefeuille'), short: tr('Portefeuille'), v: r.curve, tint: '--strong', main: true }] }, [r])
  const [low, high] = useMemo(() => { let a = 1, b = 1; for (const x of rows) for (const v of x.v) { if (v < a) a = v; if (v > b) b = v } return [a, b] }, [rows])
  const log = low > 0, U = (v: number) => log ? Math.log(v) : v, pad = (U(high) - U(low)) * .05 || .01, top = U(high) + pad, floor = U(low) - pad
  const say = (v: number) => `×${num(v, high / Math.max(low, 1e-9) > 4 ? (v >= 1 ? 0 : v >= .1 ? 1 : 2) : 2)}`, end = (v: number) => `×${num(v, v >= 10 ? 1 : 2)}`
  const right = (w: number) => w < 620 ? 128 : 236, X = (i: number, w: number) => i / (n - 1) * (w - right(w)), Y = (v: number, h: number) => 6 + (top - U(v)) / (top - floor) * (h - 32)
  const near = (w: number, h: number, p: { x: number; y: number }) => { const i = Math.max(0, Math.min(n - 1, Math.round(p.x / (w - right(w)) * (n - 1)))); let best = rows.length - 1; rows.forEach((x, k) => { if (Math.abs(Y(x.v[i], h) - p.y) < Math.abs(Y(rows[best].v[i], h) - p.y)) best = k }); return { i, best } }
  return <Plot label="Portefeuille et stratégies" deps={[r]} read={(w, h, p) => { if (p.x > w - right(w)) return null; const { i, best } = near(w, h, p), all = rows[best].main ? [rows[best]] : [rows.at(-1)!, rows[best]]; return [date(r.time[i]), ...all.map(x => `${x.name}  ${end(x.v[i])}`)] }}
    draw={(g, w, h, p) => { const W = w - right(w), B = h - 26, hit = p && p.x < W ? near(w, h, p) : null
      g.textBaseline = 'middle'; g.lineJoin = 'round'
      if (r.test) { g.fillStyle = ink('--warn') + '12'; g.fillRect(X(r.split, w), 0, W - X(r.split, w), B); g.strokeStyle = ink('--warn'); g.setLineDash([4, 3]); g.beginPath(); g.moveTo(X(r.split, w), 0); g.lineTo(X(r.split, w), B); g.stroke(); g.setLineDash([]) }
      const wide = high / Math.max(low, 1e-9) > 4, marks = wide ? [.01, .02, .05, .1, .2, .5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000] : [...nice(Math.min(low, 1), Math.max(high, 1), 5), 1]
      const ticks = [...new Set(marks)].filter(v => (!log || v > 0) && U(v) > floor && U(v) < top)
      for (const v of ticks) { const y = Y(v, h); g.strokeStyle = ink(v === 1 ? '--bench' : '--grid'); g.lineWidth = 1; g.setLineDash(v === 1 ? [4, 3] : []); g.beginPath(); g.moveTo(0, y); g.lineTo(W, y); g.stroke() } g.setLineDash([])
      const span = (r.time[n - 1] - r.time[0]) / 31557600, put = (i: number, t: string, a: CanvasTextAlign) => { g.textAlign = a; g.fillStyle = ink('--soft'); g.fillText(t, X(i, w), h - 9) }
      if (span > 3) { let last = -99; for (let i = 1; i < n; i++) { const y = date(r.time[i]).slice(0, 4); if (y !== date(r.time[i - 1]).slice(0, 4) && X(i, w) - last > 46 && X(i, w) > 16 && X(i, w) < W - 14) { put(i, y, 'center'); last = X(i, w) } } }
      else { const k = Math.max(1, Math.floor(W / 125)); for (let q = 0; q <= k; q++) put(Math.round(q / k * (n - 1)), date(r.time[Math.round(q / k * (n - 1))]), q ? q === k ? 'right' : 'center' : 'left') }
      rows.forEach((x, k) => { g.globalAlpha = hit && hit.best !== k && !x.main ? .35 : x.tint === '--bench' ? .5 : 1; g.strokeStyle = ink(x.tint); g.lineWidth = x.main ? 2.6 : hit?.best === k ? 2.2 : 1.4; path(g, x.v, i => X(i, w), v => Y(v, h)); g.stroke() }); g.globalAlpha = 1
      g.textAlign = 'left'; g.lineWidth = 4; g.strokeStyle = ink('--panel'); for (const v of ticks) { const y = Y(v, h) - 8; if (y < 6) continue; g.strokeText(say(v), 4, y); g.fillStyle = ink('--soft'); g.fillText(say(v), 4, y) }
      // Names at the end of the lines, pushed apart so that none covers another. When they cannot all fit, the grey ones go first.
      const gap = 16, room = Math.max(1, Math.floor((B - 4) / gap)), shown = rows.map((x, k) => ({ x, k, y: Y(x.v[n - 1], h) })).sort((a, b) => Number(b.x.main) - Number(a.x.main) || Number(a.x.tint === '--bench') - Number(b.x.tint === '--bench')).slice(0, room).sort((a, b) => a.y - b.y)
      shown.forEach((s, q) => { s.y = Math.max(s.y, q ? shown[q - 1].y + gap : 9) }); for (let q = shown.length - 1; q >= 0; q--) shown[q].y = Math.min(shown[q].y, q === shown.length - 1 ? B - 5 : shown[q + 1].y - gap)
      for (const { x, k, y } of shown) { const v = end(x.v[n - 1]); g.font = `600 12px ${ink('--num')}`; g.globalAlpha = hit && hit.best !== k && !x.main ? .45 : 1; g.fillStyle = ink(x.tint === '--bench' ? '--soft' : x.tint); g.textAlign = 'right'; g.fillText(v, w - 10, y); const space = right(w) - 26 - g.measureText(v).width; g.textAlign = 'left'
        let t = w < 620 ? x.short : x.name; if (g.measureText(t).width > space) { while (t.length > 1 && g.measureText(t + '…').width > space) t = t.slice(0, -1); t = t.trimEnd() + '…' } g.fillText(t, W + 10, y) } g.globalAlpha = 1
      if (hit) { const x = X(hit.i, w); g.strokeStyle = ink('--soft'); g.lineWidth = 1; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(x, 0); g.lineTo(x, B); g.stroke(); g.setLineDash([]); for (const k of new Set([hit.best, rows.length - 1])) { g.fillStyle = ink(rows[k].tint); g.beginPath(); g.arc(x, Y(rows[k].v[hit.i], h), 3.5, 0, 7); g.fill() } } }} />
}

type Pair = { a: string; b: string; all: number; recent: number | null; stress: number | null; low: number | null; high: number | null; line: (number | null)[] | null }
type Links = { groups: { key: string; label: string; used: string; feeds: string[]; days: number }[]; short: string[]; checks: { label: string; a: string; b: string; days: number; correlation: number | null; gap: number | null; same_price: boolean }[]
  labels: string[]; matrix?: number[][]; recent?: (number | null)[][]; stress?: (number | null)[][] | null; pairs?: Pair[]; bets?: number; bets_recent?: number; days?: number; start?: string; end?: string; time?: number[]; window?: number }
const WHEN = [['matrix', 'Tout l\'historique'], ['recent', '60 derniers jours'], ['stress', 'Grosses chutes']] as const, KEY = { matrix: 'all', recent: 'recent', stress: 'stress' } as const
const BANDS: [string, string, (v: number) => boolean][] = [['Même pari', 'au-dessus de 0.8, deux fois le même risque', v => v >= .8], ['Liés', 'de 0.4 à 0.8', v => v >= .4 && v < .8], ['Indépendants', 'de -0.2 à 0.4, ils diversifient vraiment', v => v > -.2 && v < .4], ['À l\'inverse', 'sous -0.2, l\'un protège de l\'autre', v => v <= -.2]]

/** Where the link stands now against its usual range. Always the same scale, so that two pairs compare at a glance. */
function Drift({ line, time, all, low, high }: { line: (number | null)[]; time: number[]; all: number; low: number | null; high: number | null }) {
  const now = line.findLast(v => v != null) ?? null, first = line.findIndex(v => v != null), n = line.length - first
  return <div className="drift"><dl><div><dt>Aujourd'hui</dt><dd>{num(now)}</dd></div><div><dt>Tout l'historique</dt><dd>{num(all)}</dd></div><div><dt>Du plus bas au plus haut</dt><dd>{`${num(low)} – ${num(high)}`}</dd></div></dl>
    <Plot label="Corrélation dans le temps" deps={[line]} read={(w, _h, p) => { const i = first + Math.max(0, Math.min(n - 1, Math.round((p.x - 10) / (w - 122) * (n - 1)))); return line[i] == null ? null : [date(time[i]), num(line[i])] }} draw={(g, w, h, p) => { const L = 10, R = w - 112, T = 8, B = h - 20, Y = (v: number) => T + (1 - v) / 2 * (B - T), X = (i: number) => L + (i - first) / (n - 1 || 1) * (R - L)
      g.textBaseline = 'middle'; for (const [a, b, c, name] of [[1, .4, '--series', 'Liés'], [.4, -.2, '--mid', 'Indépendants'], [-.2, -1, '--lineA', "À l'inverse"]] as const) { g.globalAlpha = c === '--mid' ? .04 : .1; g.fillStyle = ink(c); g.fillRect(L, Y(a), R - L, Y(b) - Y(a) - 1); g.globalAlpha = 1; g.fillStyle = ink('--mid'); g.textAlign = 'left'; g.fillText(tr(name), R + 12, Y((a + b) / 2)) }
      g.strokeStyle = ink('--strong'); g.lineWidth = 1.8; g.beginPath(); let on = false; for (let i = first; i < line.length; i++) { const v = line[i]; if (v == null) { on = false; continue } if (on) g.lineTo(X(i), Y(v)); else g.moveTo(X(i), Y(v)); on = true } g.stroke(); g.lineWidth = 1
      if (now != null) { g.fillStyle = ink('--strong'); g.beginPath(); g.arc(R, Y(now), 4, 0, 7); g.fill() }
      g.fillStyle = ink('--soft'); for (const [q, a] of [[0, 'left'], [.5, 'center'], [1, 'right']] as const) { g.textAlign = a; g.fillText(date(time[first + Math.round(q * (n - 1))]).slice(0, 7), L + q * (R - L), h - 7) }
      if (p && p.x > L && p.x < R) { g.strokeStyle = ink('--edge'); g.beginPath(); g.moveTo(p.x, T); g.lineTo(p.x, B); g.stroke() } }} /></div>
}
/** Do the markets on hand move together? One line per asset: two feeds of Bitcoin are not two markets. */
function Markets({ c }: { c: Ctx }) {
  const s = useFeeds(c.datasets), names = useMemo(() => [...s?.feeds ?? []].filter(f => f.connector !== 'demo').map(f => f.name), [s])
  const [off, setOff] = useState<string[]>([]), [majors, setMajors] = useState(false), [when, setWhen] = useState<typeof WHEN[number][0]>('matrix'), [on, setOn] = useState<[string, string]>()
  const { r: d, bad } = useAsk<Links>('/correlation', names.length > 1 || majors ? { names, majors, without: off } : null, majors ? 'all' : ''), kept = useRef<Links['groups']>([]); if (d) kept.current = d.groups
  const known = kept.current
  const pairs = d?.pairs ?? [], k = KEY[when], m = d?.[when], pair = pairs.find(p => on && (p.a === on[0] && p.b === on[1] || p.a === on[1] && p.b === on[0])) ?? pairs[0]
  const list = useMemo(() => [...pairs].sort((x, y) => Math.abs(y[k] ?? 0) - Math.abs(x[k] ?? 0)), [pairs, k]), tied = list.find(p => (p[k] ?? 0) > 0), free = [...pairs].sort((x, y) => x.all - y.all)[0], two = (p?: Pair) => p ? `${tr(p.a)}, ${tr(p.b)}` : '–'
  const bands = BANDS.map(([name, why, ok]) => [name, why, list.filter(p => ok((when === 'stress' ? p.all : p[k]) ?? 0))] as const).filter(b => b[2].length), shops = [...new Set(d?.checks.map(x => x.label))]
  return <><div className="sx-ribbon bar"><span className="muted">Marchés</span><div className="chips">{known.map(g => <button key={g.key} aria-pressed={!off.includes(g.key)} title={g.feeds.map(title).join('\n')} onClick={() => setOff(o => o.includes(g.key) ? o.filter(x => x !== g.key) : [...o, g.key])}>{g.label}{g.feeds.length > 1 && <small>{`${g.feeds.length} ${tr('flux')}`}</small>}</button>)}</div>
      <label className="check" title="Nasdaq, S&P 500, Russell, DAX, or, argent, pétrole, devises, Bitcoin et Ethereum, en bougies d'un jour"><input type="checkbox" checked={majors} onChange={e => { setOff([]); setMajors(e.target.checked) }} />Ajouter les grands marchés</label></div>
    {!d || !m || !pair ? <div className="sx-page p-one"><Empty>{bad || (d ? 'Il faut au moins deux marchés différents avec 60 jours de prix. Charge-en un autre, ou ajoute les grands marchés.' : names.length < 2 && !majors ? 'Il faut au moins deux marchés. Charge-en un autre, ou ajoute les grands marchés.' : majors ? 'Chargement des grands marchés, puis calcul…' : 'Calcul des corrélations…')}</Empty></div> : <div className="sx-page p-links">
      <Strip list={[['Marchés comparés', String(d.labels.length)], ['Paris vraiment différents', `${num(when === 'recent' ? d.bets_recent : d.bets, 1)} / ${d.labels.length}`], ['Les plus liés', two(tied)], ['Se protègent le mieux', two(free)], ['Jours en commun', num(d.days, 0)], ['Période', `${d.start!.slice(0, 7)} ${tr('à')} ${d.end!.slice(0, 7)}`]]} />
      <Tile name="Corrélation des variations quotidiennes" area="a" note={<span className="chips">{WHEN.map(([id, l]) => <button key={id} aria-pressed={when === id} disabled={!d[id]} title={id === 'stress' ? 'Il faut au moins 100 jours en commun' : undefined} onClick={() => setWhen(id)}>{l}</button>)}</span>}>
        <Heat mix full={1} rows={d.labels} cols={d.labels} v={m} say={v => when === 'stress' ? pct(v, 0) : num(v)} on={(i, j) => i !== j && [pair.a, pair.b].includes(d.labels[i]) && [pair.a, pair.b].includes(d.labels[j])} pick={(i, j) => i !== j && setOn([d.labels[i], d.labels[j]])} />
        <p className="note">{when === 'stress' ? 'Sur les 10% de jours les pires d\'un marché, la part qui sont aussi parmi les pires de l\'autre. Le hasard donne 10%.' : '1 : ils bougent ensemble. 0 : aucun lien. -1 : ils bougent à l\'inverse. Les marchés proches sont rangés côte à côte.'}</p></Tile>
      <Tile name={two(pair)} area="l" note="corrélation glissante sur 60 jours">{pair.line && d.time ? <Drift line={pair.line} time={d.time} all={pair.all} low={pair.low} high={pair.high} /> : <Empty>Il faut plus de 80 jours en commun.</Empty>}</Tile>
      <Tile name="Paires" area="b" note="clique pour voir son évolution"><table className="pairs-table"><thead><tr><th>Marché</th><th>Avec</th><th className="n">Corrélation</th><th className="link-bar" /><th className="n">60 jours</th><th className="n" title="Corrélation des 60 derniers jours moins celle de tout l'historique">Changement</th><th className="n" title="Part des pires jours en commun. Le hasard donne 10%.">Chutes</th></tr></thead>{bands.map(([name, why, l]) => <tbody key={name}><tr className="part"><th colSpan={7}>{name}<span>{`${l.length} ${tr(l.length > 1 ? 'paires' : 'paire')}, ${tr(why)}`}</span></th></tr>{l.map(p => { const turn = p.recent == null ? null : p.recent - p.all; return <tr key={p.a + p.b} className={'click' + (p === pair ? ' on' : '')} onClick={() => setOn([p.a, p.b])}><td>{p.a}</td><td>{p.b}</td><td className="n"><b>{num(p.all)}</b></td><td className="link-bar"><i><u style={{ width: `${Math.abs(p.all) * 100}%` }} /></i></td><td className="n">{num(p.recent)}</td><td className={'n' + (turn == null || Math.abs(turn) < .1 ? ' muted' : '')}>{turn == null ? '–' : `${turn > 0 ? '+' : ''}${num(turn)}`}</td><td className="n">{pct(p.stress, 0)}</td></tr> })}</tbody>)}</table></Tile>
      {d.checks.length > 0 && <Tile name="Même marché, plusieurs flux" area="c" note="chaque flux comparé au premier"><table className="feeds-table"><thead><tr><th>Source</th><th>Symbole</th><th className="n">Corrélation</th><th className="n">Écart de prix</th><th className="n days">Jours</th><th>Résultat</th></tr></thead>{shops.map(m => { const l = d.checks.filter(x => x.label === m), row = (n: string) => { const f = s?.feeds.find(x => x.name === n); return <><td>{f?.source ?? title(n)}</td><td>{f ? `${f.symbol.replace(/^[a-z]+:/, '')} ${f.tf}` : ''}</td></> }
        return <tbody key={m}><tr className="part"><th colSpan={6}>{m}<span>{`${l.length + 1} ${tr('flux')}`}</span></th></tr><tr className="first">{row(l[0].a)}<td className="n">–</td><td className="n">–</td><td className="n days">–</td><td>référence</td></tr>{l.map(x => { const q = x.correlation, [word, cls] = q == null ? ['Trop court', ''] : q >= .98 && Math.abs(x.gap ?? 0) < .005 ? ['Mêmes prix', 'up'] : q >= .9 ? ['Très proches', 'up'] : q >= .7 ? ['Décalés', 'warn'] : ['Différents', 'down']; return <tr key={x.a + x.b}>{row(x.b)}<td className="n">{num(q, 3)}</td><td className="n">{pct(x.gap, 2)}</td><td className="n days">{num(x.days, 0)}</td><td><i className={cls} />{word}</td></tr> })}</tbody> })}</table><p className="note">Un ETF et un future ne ferment pas à la même heure, leur lien est donc un peu plus bas.</p></Tile>}</div>}</>
}
