import { Lock } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { api, num, type Display, type Indicator, type Output, type Spec } from './api'
import type { Ctx } from './App'
import { Empty, LockNote, Tile } from './Kit'
import { find, known } from './find'
import { lang, tr } from './lang'
import type { Figure } from './figures'
import { colorOf, stateColor } from './paint'
import { how, INKS, Stage, useReplay, type OHLC, type Serie } from './Stage'
import { spells } from './zones'
import { setting as word } from './words'

type Item = { name: string; label: string; group: string; what: string; words?: string; overlay: boolean; lines?: (number | null)[][]; draw?: Output['draw'][]; from?: number; candles?: number[][]; at?: number }
type Sheet = { figures?: Figure[]; alone?: boolean;  name: string; label: string; group: string; what: string; read: string; formula?: string | null; params: Record<string, number>; bounds?: [number, number | null] | null; warmup: number
  checks: { label: string; state: 'ok' | 'bad' | 'none'; detail: string }[]; bars?: OHLC; series?: Serie[]; display?: Record<string, Display>; found?: { count: number; bars: number }; source?: 'data' | 'example' | 'none'; examples?: (OHLC & { at: number; sign: number })[] }

export const GROUPS: Record<string, string> = { 'Cycle Indicators': 'Cycles', 'Momentum Indicators': 'Élan', 'Overlap Studies': 'Moyennes et bandes', Channels: 'Canaux', Trend: 'Tendance', 'Pattern Recognition': 'Figures en bougies', 'Price Transform': 'Prix résumés', 'Statistic Functions': 'Statistiques', 'Volatility Indicators': 'Volatilité', 'Volume Indicators': 'Volume', Time: 'Temps', Levels: 'Niveaux', 'Bar Structure': 'Structure des bougies', 'Price Action': 'Price action et figures', Divergences: 'Divergences', 'ICT and SMC': 'ICT et SMC', 'Wyckoff and Volume': 'Wyckoff et volume', 'Market Context': 'Contexte de marché', 'Order Flow': 'Order flow', 'Rank and Extremes': 'Rang et extrêmes', 'Turns and Records': 'Retournements et records', 'Divergence Readings': 'Divergences sur indicateur', 'Confirmed Signals': 'Signaux confirmés', 'Level Reactions': 'Réactions sur niveau' }

export function Sheets({ add, ...c }: Ctx & { add: (i: Indicator, p: Record<string, number>) => void }) {
  const [g, setG] = useState<{ price: number[]; items: Item[] }>(), [q, setQ] = useState(''), [group, setGroup] = useState('')
  useEffect(() => { api<{ price: number[]; items: Item[] }>('/sheets').then(setG).catch(c.fail) }, [])
  const items = useMemo(() => find(known(g?.items ?? []).filter(i => !group || i.group === group), q), [g, q, group])
  const shut = new Set(c.catalog.filter(i => i.locked).map(i => i.name)), closed = items.filter(i => shut.has(i.name)).length > 0
  const count = (x: string) => g?.items.filter(i => i.group === x).length ?? 0
  return <div className="sx-inst rows"><div className="sx-ribbon bar"><label>Chercher<input type="search" placeholder="VWAP, ORB, tendance, volume…" aria-label="Chercher un indicateur" value={q} onChange={e => setQ(e.target.value)} /></label>
      <label>Famille<select style={{ minWidth: 215 }} value={group} onChange={e => setGroup(e.target.value)}><option value="">{`Toutes les familles (${g?.items.length ?? 0})`}</option>{Object.entries(GROUPS).map(([k, l]) => <option key={k} value={k}>{`${tr(l)} (${count(k)})`}</option>)}</select></label><p>Un clic ouvre la fiche : le calcul, la lecture et les contrôles sur tes données.</p></div>
    <div className="sx-page p-one"><Tile name="Indicateurs" area="a" note={String(items.length)}>{!g ? <Empty>Chargement…</Empty> : !items.length ? <Empty>Aucun indicateur ne correspond.</Empty> : <>{closed && (group === 'Order Flow' || !!q) && <LockNote go={c.go} />}<div className="wall">{items.map(i => <button key={i.name} className={'card' + (shut.has(i.name) ? ' shut' : '')} onClick={() => c.openSheet(i.name)}>
      <Thumb item={i} price={g.price} /><b>{shut.has(i.name) && <Lock size={12} />}{i.label}<em>{i.name.replace(/^CDL/, '')}</em></b><span>{lang === 'fr' ? i.what : i.group}</span></button>)}</div></>}</Tile></div>
    {c.sheet && <Detail key={c.sheet} name={c.sheet} add={add} {...c} />}
  </div>
}

function Thumb({ item, price: all_ }: { item: Item; price: number[] }) {
  const W = 200, H = 84
  if (item.candles) {
    const v = item.candles.flat(), lo = Math.min(...v), hi = Math.max(...v), y = (p: number) => 8 + (hi - p) / (hi - lo || 1) * (H - 16), s = W / (item.candles.length + 1)
    return <svg viewBox={`0 0 ${W} ${H}`} aria-hidden="true">{item.candles.map(([o, h, l, c], i) => { const x = s * (i + 1), col = `var(${c >= o ? '--up' : '--down'})`; return <g key={i} opacity={i > (item.at ?? 0) - 5 ? 1 : 0.35} stroke={col} fill={col}><line x1={x} x2={x} y1={y(h)} y2={y(l)} /><rect x={x - 6} width="12" y={y(Math.max(o, c))} height={Math.max(1, Math.abs(y(o) - y(c)))} /></g> })}</svg>
  }
  if (!item.lines) return <svg viewBox={`0 0 ${W} ${H}`} aria-hidden="true"><text x={W / 2} y={H / 2 + 4} textAnchor="middle" className="rare">trop rare pour un exemple</text></svg>
  // Events, hours and regimes are marked on the price. The curves keep their own scale.
  const n = item.lines[0]?.length ?? 64, price = all_.slice(item.from ?? 0, (item.from ?? 0) + n), kind = (i: number) => item.draw?.[i] ?? 'line', curves = item.lines.filter((_, i) => ['line', 'dots'].includes(kind(i)) && !(kind(i) === 'dots' && !item.overlay)), marked = !curves.length
  const all = [...(item.overlay || marked ? price : []), ...curves.flat().filter((v): v is number => v != null)], lo = Math.min(...all), hi = Math.max(...all)
  const path = (vals: (number | null)[], a = lo, b = hi) => { let d = '', pen = false; vals.forEach((v, i) => { if (v == null) { pen = false; return } const x = i / (vals.length - 1) * W, y = 8 + (b - v) / (b - a || 1) * (H - 16); d += pen ? `L${x.toFixed(1)} ${y.toFixed(1)}` : vals[i + 1] == null ? `M${x} ${y}h.1` : `M${x.toFixed(1)} ${y.toFixed(1)}`; pen = true }); return d }
  const X = (i: number) => i / (n - 1) * W, Y = (i: number) => 8 + (hi - price[i]) / (hi - lo || 1) * (H - 16), half = W / (n - 1) / 2, span = (v: number) => INKS[Math.max(0, Math.abs(v) - 1) % INKS.length]
  return <svg viewBox={`0 0 ${W} ${H}`} aria-hidden="true">{item.lines.map((l, i) => kind(i) === 'window' ? spells(l).map(([p, q, v]) => <rect key={`${i} ${p}`} x={X(p) - half} width={X(q) - X(p) + 2 * half} y="0" height={H} opacity=".28" style={{ fill: `var(${span(v)})` }} />) : kind(i) === 'state' ? spells(l).map(([p, q, v]) => <rect key={`${i} ${p}`} x={X(p) - half} width={X(q) - X(p) + 2 * half} y={H - 6} height="5" style={{ fill: `var(${v < 0 ? '--down' : l.some(z => z! < 0) ? '--up' : span(v)})` }} />) : null)}
    <path d={item.overlay || marked ? path(price) : path(price, Math.min(...price), Math.max(...price))} className="ghost-price" style={marked ? { stroke: 'var(--mid)' } : undefined} />{curves.map((l, i) => <path key={i} d={path(l)} className="trace" style={{ stroke: `var(${INKS[i % INKS.length]})` }} />)}
    {marked && item.lines.map((l, i) => ['arrow', 'dots'].includes(kind(i)) ? l.map((v, k) => v ? <path key={`${i} ${k}`} d={v > 0 ? `M${X(k)} ${Math.min(H - 9, Y(k) + 5)}l-4 7h8z` : `M${X(k)} ${Math.max(9, Y(k) - 5)}l-4 -7h8z`} style={{ fill: `var(${v > 0 ? '--up' : '--down'})` }} /> : null) : null)}</svg>
}

function Detail({ name, add, ...c }: Ctx & { name: string; add: (i: Indicator, p: Record<string, number>) => void }) {
  const [s, setS] = useState<Sheet>(), [params, setParams] = useState<Record<string, number>>(), box = useRef<HTMLDialogElement>(null)
  const ind = c.catalog.find(i => i.name === name)
  useEffect(() => { box.current?.showModal() }, [])
  useEffect(() => {
    if (!c.dataset) return
    let on = true
    const t = setTimeout(() => api<Sheet>('/sheets/' + name, { dataset: c.dataset, name, params: params ?? {} }).then(x => on && setS(x)).catch(e => { if (on) { c.fail(e); if (!s) c.openSheet('') } }), params ? 250 : 0)
    return () => { on = false; clearTimeout(t) }
  }, [name, params, c.dataset])
  const r = useReplay(s, 0, s?.bars ? s.bars.time.length - 1 : 0, 48)
  return <dialog ref={box} className="sheet" aria-label={`Fiche ${name}`} onClose={() => c.openSheet('')} onClick={e => { if (e.target === box.current) box.current?.close() }}>
    {!s ? <div className="empty">Contrôle de l'indicateur…</div> : <div className="sheet-grid">
      <header><div><h1>{s.name.replace(/^CDL/, '')}</h1><span className="muted">{s.label}</span></div><button className="ghost" aria-label="Fermer la fiche" onClick={() => box.current?.close()}>×</button></header>
      <div className="sheet-visual">{s.bars ? <>{s.found && <p>{s.found.count ? s.found.count > 1 ? `Présent sur ${num(s.found.count, 0)} de tes ${num(s.found.bars, 0)} bougies. Voici les dernières fois.` : `Présent une seule fois sur tes ${num(s.found.bars, 0)} bougies. La voici.` : `Jamais présent sur tes ${num(s.found.bars, 0)} bougies.`}</p>}<Stage bars={s.bars} series={s.series} display={s.display} at={r.at} figures={s.figures ? { list: s.figures, alone: !!s.alone } : undefined} /><div className="player"><button onClick={r.toggle}>{r.playing ? 'Pause' : 'Rejouer'}</button><input type="range" aria-label="Progression" min={0} max={s.bars.time.length - 1} step={0.1} value={r.at} onChange={e => r.seek(+e.target.value)} /></div></>
        : s.examples?.length ? <><p>{s.source === 'data' ? `Trouvée ${s.found!.count} fois sur tes ${num(s.found!.bars, 0)} bougies. Voici les dernières.` : 'Absente de tes données. Ces exemples viennent de prix inventés.'}</p><div className="examples">{s.examples.map((e, i) => <Stage key={i} bars={e} at={e.time.length - 1} mark={{ at: e.at, sign: e.sign }} />)}</div></>
          : <div className="empty">Figure trop rare : absente de tes données et de nos exemples. Son dessin n'est donc pas contrôlé.</div>}</div>
      <aside>
        {lang === 'en' && <p className="muted">The two explanations below are only written in French for now.</p>}
        <h2>Ce que c'est</h2><p lang="fr">{s.what}</p><h2>Comment le lire</h2><p lang="fr">{s.read}</p>
        <h2>Contrôles sur tes données</h2><ul className="proof">{s.checks.map(k => <li key={k.label} className={k.state}><i>{k.state === 'ok' ? '✓' : k.state === 'bad' ? '!' : '?'}</i><div><b>{k.label}</b><span>{k.detail}</span></div></li>)}</ul>
        {s.series && s.display && <Keys series={s.series} display={s.display} />}
        {Object.keys(s.params).length > 0 && <><h2>Réglages</h2><div className="row">{Object.entries(params ?? s.params).map(([k, v]) => <label key={k}>{word(k) === k ? k : `${word(k)} (${k})`}<input type="number" step="any" value={v} onChange={e => { const n = e.target.valueAsNumber; if (!Number.isNaN(n)) setParams({ ...(params ?? s.params), [k]: n }) }} /></label>)}</div></>}
        {s.warmup > 0 && <p className="muted">Première valeur après {s.warmup} bougies.</p>}
        {s.formula && <details className="recipe"><summary>Formule exacte</summary><p>{s.formula}</p></details>}
        {ind?.locked ? <LockNote go={v => { box.current?.close(); c.go(v) }} /> : ind && <div className="sheet-do"><button className="primary" onClick={() => { add(ind, params ?? ind.params); box.current?.close(); c.go('chart') }}>Ajouter au graphique</button>
          {ind.role === 'direction' ? <button onClick={() => api<Spec>('/recipe', { items: [{ name, params: params ?? ind.params }], direction: 'both', stop: 2, target: 3 }).then(x => { box.current?.close(); c.setSpec(x); c.go('backtest') }).catch(c.fail)}>En faire une stratégie</button> : <p className="muted">{ind.role === 'strength' ? 'Il mesure une force, sans dire acheter ou vendre : combine-le avec un autre dans Créer.' : 'Il ne donne pas de sens d\'achat ou de vente à lui seul.'}</p>}</div>}
      </aside></div>}
  </dialog>
}

/** What each colour of the picture stands for. */
function Keys({ series, display }: { series: Serie[]; display: Record<string, Display> }) {
  const dot = (key: string, color: string, text: string) => <span key={key}><i style={{ background: color }} />{text}</span>
  return <p className="keys">{series.flatMap(s => { const o = how(display, s), d = display[s.name]
    if (o.draw === 'hidden') return []
    if (o.states) return Object.keys(o.states).filter(v => o.draw !== 'window' || v !== '0').sort((a, b) => +a - +b).map(v => dot(s.output + v, `var(${stateColor(o.states!, +v)})`, o.name ? Object.keys(o.states!).length < 3 ? o.name : `${tr(o.name)} ${tr(o.states![v])}` : o.states![v]))
    return [dot(s.output, o.draw === 'arrow' || (o.draw === 'hist' && s.values.some(v => v! < 0)) ? 'linear-gradient(90deg, var(--up) 50%, var(--down) 50%)' : `var(${colorOf(d, s.output, 0)})`, o.to ? o.label.split(',')[0] : o.label)] })}</p>
}
