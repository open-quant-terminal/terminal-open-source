import { ChartCandlestick, ListTree, Scale, Download, EyeOff, History, LockOpen, Maximize2, Microscope, Minimize2, PencilRuler, Play, Radio, SlidersHorizontal, StepForward, Trophy } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { flat, type Reading, api, cash, num, pct, type Money, type Spec } from './api'
import type { Ctx } from './App'
import { ink } from './design'
import { liveOnly, loadFeeds, useFeeds } from './Feeds'
import { clock, useTick } from './Run'
import { Choice, DEFAULT, Empty, Field, Group, Keep, Old, Place, Ribbon, Tabs, Tile, asset, core, tone, type Costs, useJob, useStrategies, title } from './Kit'
import { lang, tr } from './lang'
import { Monitor, type Clip, type Line } from './Monitor'
import { nice, Plot } from './Plots'
import { Keeper } from './Saved'
import { useMenus, type Entry } from './Shell'
import { Stack } from './Curve'
import { Against } from './Versus'
import { Costed } from './Fees'


type N = number | null
type Side = Record<'trades' | 'net' | 'gross_win' | 'gross_loss', number> & Record<'win_rate' | 'profit_factor' | 'average' | 'average_win' | 'average_loss' | 'payoff' | 'best' | 'worst' | 'average_r' | 'wins_in_a_row' | 'losses_in_a_row' | 'bars_win' | 'bars_loss', N>
export type T = { k: number; side: number; entry_time: string; exit_time: string; entry: number; exit: number; size: number; pnl: number; r: number; best: number; worst: number; bars: number; fees: number; reason: string }
type Part = { return: number; sharpe: number; drawdown: number; trades: number; win_rate: N; profit_factor: N; start: string; end: string }
type Split = { share: number; revealed: boolean; at: number; until: number; bars: number; learned: Part; unseen: Part | null }
export type Full = {
  cur?: string; split?: Split | null
  metrics: Record<string, N>; start: string; end: string; first: string; last: string; bars: number; stop: boolean; time: number[]; equity: number[]; hold: number[]; drawdown: number[]
  hold_return: number; hold_drawdown: number; longest_under_days: number; fees: number; all: Side; long: Side; short: Side; reasons: { reason: string; count: number; net: number }[]
  months: { year: number; month: number; value: number }[]; hours: number[]; hours_paris?: number[]; window: number; rolling: N[]; trades: T[]; trades_total: number
  raw?: { equity: number[]; metrics: Record<string, N> }; bill?: Record<'spread' | 'slippage' | 'commission' | 'financing', number>; costs?: Costs
}
export const REASON: Record<string, string> = { signal: 'signal', stop: 'stop', target: 'objectif', end: 'fin des données', time: 'heure ou durée', trail: 'stop suiveur' }
const stamp = (t: number) => new Date(t * 1000).toISOString().slice(0, 10)
const seek = (t: number[], s: number) => { let lo = 0, hi = t.length - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (t[m] < s) lo = m + 1; else hi = m } return lo }
const NO: Clip[] = []
let last = { start: '', end: '', dataset: '' }
/** Next time the screen opens, it tests everything: what an optimiser found was judged on the whole history. */
export const wholePeriod = () => { last = { start: '', end: '', dataset: '' } }

type Ask = { dataset: string; spec: Spec; money: Money; start: string; end: string; unseen: number }
/** The result on screen, for the screen that studies its trades: same question, same answer. */
export const shown: { key: string; r?: Full } = { key: '' }
export const period = (dataset: string) => last.dataset === dataset ? { start: last.start, end: last.end } : { start: '', end: '' }
export const isOpen = (key: string) => opened.has(key)
/** The question of the Backtest screen, word for word, so that every other screen stops at the same bar and opens the kept period only when it was opened there. */
export function question(c: Pick<Ctx, 'spec' | 'dataset' | 'money' | 'unseen'>) {
  if (!c.spec || !c.dataset) return null
  const { start, end } = period(c.dataset), ask = { dataset: c.dataset, spec: c.spec, money: { ...c.money, currency: undefined }, start, end, unseen: c.unseen }, key = JSON.stringify(ask), reveal = isOpen(key)
  return { key, body: { ...ask, start: start || null, end: end || null, reveal } }
}
/** Counts one more look at the kept period, wherever it was opened. */
export const looked = (q: { dataset: string; unseen: number; start?: string; end?: string }) => { const all = looks(), k = [q.dataset, q.start ?? '', q.end ?? '', q.unseen].join('|'); localStorage.setItem(LOOKS, JSON.stringify({ ...all, [k]: (all[k] ?? 0) + 1 })) }
/** How many times the kept period was opened, whatever the strategy: each look makes it a little less unseen. */
const LOOKS = 'unseen-looks', place = (q: Ask) => [q.dataset, q.start, q.end, q.unseen].join('|'), looks = (): Record<string, number> => { try { return JSON.parse(localStorage.getItem(LOOKS) ?? '{}') } catch { return {} } }
const opened = new Set<string>()
/** Toolbar and settings on top, every result on one page. The result stays until the next run. */
export function Backtest(c: Ctx) {
  const { spec, money, dataset } = c, { lib, mine } = useStrategies(c.fail)
  const [[start, end], setSpan] = useState<[string, string]>(last.dataset === dataset ? [last.start, last.end] : ['', '']), [raw, setR] = useState<Full>(), [busy, setBusy] = useState(false), [pick, setPick] = useState<number>(), [lines, setLines] = useState<Line[]>([])
  const bars = c.bars?.name === dataset ? c.bars : undefined, n = bars?.time.length ?? 0, cur = money.currency ?? '$', r = useMemo(() => raw && { ...raw, cur }, [raw, cur])
  const feed = useFeeds(c.datasets)?.feeds.find(f => f.name === dataset), shut = liveOnly(feed), state = spec && dataset && !shut ? JSON.stringify({ dataset, spec, money: { ...money, currency: undefined }, start, end, unseen: c.unseen }) : ''
  const [top, setTop] = useState<'capital' | 'costs' | 'price' | 'versus'>('capital'), [big, setBig] = useState(false), [auto, setAuto] = useState(localStorage.getItem('auto-run') === '1'), [want, setWant] = useState({ key: '', n: 0 }), [ran, setRan] = useState(''), made = ran ? JSON.parse(ran) as Ask : undefined
  const bare = (k: string) => { if (!k) return ''; const { spec: x, ...q } = JSON.parse(k) as Ask; return JSON.stringify([q, core(x)]) }, moved = useMemo(() => bare(state) !== bare(ran), [state, ran])  // a new name is not a new setting
  const run = (key = state) => { if (key) setWant(w => ({ key, n: w.n + 1 })) }
  const span = (a: string, b: string) => { last = { start: a, end: b, dataset }; setSpan([a, b]) }
  const was = useRef(dataset); useEffect(() => { if (was.current && was.current !== dataset) span('', ''); was.current = dataset }, [dataset])

  // Undo: every result keeps the settings that made it.
  const past = useRef<{ list: string[]; at: number }>({ list: [], at: -1 })
  const asked = useRef(0)
  useEffect(() => {
    if (!want.key || asked.current === want.n) return
    let on = true
    const q = JSON.parse(want.key) as Ask
    setBusy(true)
    api<Full>('/report', { ...q, start: q.start || null, end: q.end || null, reveal: opened.has(want.key) }).then(x => {
      if (!on) return
      asked.current = want.n; setR(x); setRan(want.key); shown.key = want.key; shown.r = x; setPick(undefined)
      const h = past.current; if (h.list[h.at] !== want.key) { h.list = [...h.list.slice(0, h.at + 1), want.key].slice(-60); h.at = h.list.length - 1 }
    }).catch(e => { if (on) { asked.current = want.n; c.fail(e) } }).finally(() => on && setBusy(false))
    return () => { on = false; setBusy(false) }
  }, [want])
  // Runs alone when the screen opens on something new: first visit, or a strategy or market chosen elsewhere.
  const seen = useRef(''), latest = useRef(state); latest.current = state
  const later = useRef(false)
  useEffect(() => { if (!last.start && !last.end && (start || end)) { later.current = true; setSpan(['', '']) } else if (latest.current && latest.current !== seen.current) run(latest.current); return () => { seen.current = latest.current } }, [])
  useEffect(() => { if (later.current && state) { later.current = false; run() } else if (state && !ran && !want.key) run() }, [state])
  const launched = useRef(c.launch); useEffect(() => { if (launched.current !== c.launch) { launched.current = c.launch; run() } }, [c.launch])
  useEffect(() => { if (!auto || !state || !moved) return; const id = setTimeout(() => run(), 250); return () => clearTimeout(id) }, [state, auto])
  const back = (d: number) => { const h = past.current, t = h.list[h.at + d]; if (!t) return; h.at += d; run(t); const x = JSON.parse(t) as Ask; if (x.dataset !== dataset) { was.current = x.dataset; c.openDataset(x.dataset) } c.setSpec(x.spec); c.setMoney({ ...x.money, currency: money.currency }); c.setUnseen(x.unseen); last = { start: x.start, end: x.end, dataset: x.dataset }; setSpan([x.start, x.end]) }

  const fresh = r && bars && made?.dataset === dataset && Date.parse(r.last) / 1000 <= bars.time[n - 1] + 1 ? r : undefined
  const clips = useMemo(() => fresh && bars ? fresh.trades.map(t => Date.parse(t.entry_time) / 1000 < bars.time[0] ? { a: -1e9, b: -1e9 } : ({ a: seek(bars.time, Date.parse(t.entry_time) / 1000), b: seek(bars.time, Date.parse(t.exit_time) / 1000) })) : NO, [fresh, bars])
  // Indicators read by the strategy, on the price.
  const drawn = made?.dataset === dataset ? made.spec : spec
  const reads = JSON.stringify([...new Map(flat([...(drawn?.long ?? []), ...(drawn?.short ?? [])]).flatMap(q => [q.a, q.b]).filter((x): x is Reading => typeof x === 'object' && 'ind' in x && !x.tf).map(x => [x.ind + JSON.stringify(x.p ?? {}), { ind: x.ind, p: x.p ?? {} }])).values()].slice(0, 3))
  useEffect(() => {
    let on = true
    if (!bars) { setLines([]); return }
    Promise.all((JSON.parse(reads) as { ind: string; p: Record<string, number> }[]).map(async x => { const i = c.catalog.find(q => q.name === x.ind); if (!i) return []; const p = { ...i.params, ...x.p }, o = await api<{ outputs: Record<string, N[]>; figures: Line['figures']; alone: boolean }>('/indicators/compute', { dataset: bars.name, name: x.ind, params: p })
      return [{ name: `${x.ind} ${Object.values(p).join(', ')}`.trim(), ind: i, values: o.outputs, figures: o.figures, alone: o.alone }] })).then(l => on && setLines(l.flat())).catch(() => on && setLines([]))
    return () => { on = false }
  }, [reads, bars, c.catalog.length])

  // The kept period opens for these settings only: another setting closes it again.
  const reveal = () => { if (!ran || opened.has(ran)) return; opened.add(ran); looked(JSON.parse(ran)); run(ran) }
  const seenTimes = ran ? looks()[place(JSON.parse(ran))] ?? 0 : 0
  const more = useJob<{ name: string; before: number; bars: number; start: string; complete?: boolean; note?: string | null }>('extend', c.fail), got = useRef(more.result), [gain, setGain] = useState<typeof more.result>()
  useEffect(() => { if (!more.result || more.busy || got.current === more.result) return; got.current = more.result; setGain(more.result); loadFeeds(); if (more.result.name === dataset) { c.refresh(); run() } }, [more.result, more.busy])
  const longest = () => { setGain(undefined); more.start(`/datasets/${encodeURIComponent(dataset)}/extend`, {}) }
  const deep = (more.run as { live?: { start?: string } } | undefined)?.live?.start
  const near = (d: number) => { const k = pick == null ? d > 0 ? 0 : clips.length - 1 : pick + d; if (k >= 0 && k < clips.length) setPick(k) }
  const keys = useRef({ near, back, run }); keys.current = { near, back, run }
  useEffect(() => {
    const press = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); (document.activeElement as HTMLElement | null)?.blur(); setTimeout(() => keys.current.run(), 30); return }
      if ((e.target as HTMLElement).closest?.('input, textarea, select, [role=menu], dialog')) return
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); keys.current.back(e.shiftKey ? 1 : -1) }
      else if (!e.metaKey && !e.ctrlKey && !e.altKey && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) { e.preventDefault(); keys.current.near(e.key === 'ArrowDown' ? 1 : -1) }
    }
    addEventListener('keydown', press); return () => removeEventListener('keydown', press)
  }, [])
  const flip = () => { localStorage.setItem('auto-run', auto ? '0' : '1'); setAuto(!auto) }
  const E = (label: string, keys: string, run: () => void, more = {}): Entry => ({ label, keys, run, ...more })
  useMenus({ menus: [
    ['Fichier', [E('Exporter les trades (CSV)', '', () => r && exportTrades(r), { off: !r })]],
    ['Édition', [E('Annuler le réglage', '⌘Z', () => back(-1), { off: past.current.at < 1 }), E('Rétablir le réglage', '⇧⌘Z', () => back(1), { off: past.current.at >= past.current.list.length - 1 }), null, E('Compte et frais de départ', '', () => c.setMoney(DEFAULT)), E('Tester toute la période', '', () => span('', ''))]],
    ['Backtest', [E('Lancer le backtest', '⌘↵', () => run(), { off: !state || busy }), E('Relancer à chaque réglage', '', () => flip(), { on: auto })]],
    ['Affichage', [E('Trade suivant', '↓', () => near(1)), E('Trade précédent', '↑', () => near(-1))]],
  ] }, [r, pick, state, clips, busy, auto])

  const m = r?.metrics
  const heads: [string, string, string, N?][] = r && m ? [['Rendement', pct(m.total_return), `${tr("benchmark")} ${pct(r.hold_return)}`, m.total_return], ['Résultat net', cash(m.net_profit, cur), `${tr('après')} ${cash(r.fees, cur)} ${tr('de frais')}`, m.net_profit], ['Drawdown max', pct(m.max_drawdown), `${tr("benchmark")} ${pct(r.hold_drawdown)}`], ['Sharpe', num(m.sharpe), `Sortino ${num(m.sortino)}`], ['Facteur de profit', num(m.profit_factor), `${tr('gain / perte')} ${num(r.all.payoff)}`], ['Gagnants', pct(m.win_rate), `${num((r.all.win_rate ?? 0) * r.all.trades, 0)} ${tr('sur')} ${num(r.all.trades, 0)}`], ['Trades', num(r.trades_total, 0), `${tr('en position')} ${pct(m.exposure, 0)} ${tr('du temps')}`]] : []
  return <div className="sx-inst">{busy && <i className="sx-busy" />}
    <div className="tools-bar">
      <button className="primary launch" disabled={!state || busy} onClick={() => run()} title="⌘↵"><Play size={15} fill="currentColor" /><span>{busy ? 'Calcul…' : ran && moved ? 'Relancer' : 'Lancer le backtest'}</span></button>
      <label className="check" title="Relance le test à chaque réglage changé"><input type="checkbox" checked={auto} onChange={flip} />Auto</label>
      <div className="subject"><small>Stratégie</small><Choice s={{ spec, setSpec: c.setSpec, mine, lib }} /></div><button className="tool" onClick={() => spec ? c.edit(spec) : c.go('strategies')}><PencilRuler size={15} />{spec ? 'Modifier' : 'Créer'}</button><Keeper spec={spec} save={() => c.save()} />
      <div className="subject"><small>Marché et flux</small><Place s={{ dataset, datasets: c.datasets, setDataset: c.openDataset }} /></div>
      <nav aria-label="Suite"><button className={'tool' + (top === 'versus' ? ' on' : '')} aria-pressed={top === 'versus'} disabled={!r} title="La stratégie face au marché acheté et gardé, à un indice ou à un autre actif" onClick={() => setTop(top === 'versus' ? 'capital' : 'versus')}><Scale size={15} /><span>Benchmark</span></button>{([['analysis', 'Contrôler', Microscope], ['optimizer', 'Optimiser', SlidersHorizontal], ['trades', 'Trades', ListTree], ['intro', 'Trade par trade', StepForward], ['chart', 'Graphique', ChartCandlestick], ['prop', 'Prop firm', Trophy], ['paper', 'Passer en live', Radio]] as const).map(([id, l, I]) => <button key={id} className="tool" disabled={!spec} onClick={() => c.go(id)} title={l}><I size={15} /><span>{l}</span></button>)}
        <button className="tool" disabled={!r} onClick={() => r && exportTrades(r)} title="Exporter les trades (CSV)"><Download size={15} /><span>Exporter</span></button></nav></div>
    <Ribbon bare reset={start || end ? () => span('', '') : undefined} s={{ spec, setSpec: c.setSpec, dataset, datasets: c.datasets, setDataset: c.openDataset, money, setMoney: c.setMoney, mine, lib }}>
      <Group name="Période"><label>Du<input type="date" value={start || r?.first.slice(0, 10) || ''} onChange={e => span(e.target.value, end)} /></label><label>Au<input type="date" value={end || (r?.split ? stamp(r.split.until) : r?.last.slice(0, 10)) || ''} onChange={e => span(start, e.target.value)} /></label>
        <button className="tall" disabled={!feed?.more || more.busy} title={feed && !feed.more ? 'Cette série vient d\'un fichier ou d\'une source limitée : importe un fichier plus long' : 'Charge tout ce que la source peut donner'} onClick={longest}><History size={14} />Historique max</button>
        <Field label="Jamais vu (%)" value={c.unseen} by={100} step={5} max={.6} w={70} set={c.setUnseen} /></Group></Ribbon>
    {(r || gain || seenTimes > 0) && <div className="setline">{r && <span className="test-span"><b>{`${r.start.slice(0, 10)} ${lang === 'fr' ? 'au' : 'to'} ${r.end.slice(0, 10)}`}</b>{`${num(r.bars, 0)} ${tr('bougies testées')}`}</span>}
      <span className="grow" />{gain?.name === dataset && gain.bars > gain.before && <span className="gain">{`+${num(gain.bars - gain.before, 0)} ${tr('bougies, historique depuis le')} ${gain.start.slice(0, 10)}`}</span>}{gain?.name === dataset && gain.bars <= gain.before && !gain.note && <span>La source ne donne rien de plus</span>}
      <Old when={!!r && !!made && moved && !busy}>{made && ((spec && made.spec.name !== spec.name) || made.dataset !== dataset) ? 'Autre stratégie ou marché choisi : lance le backtest' : 'Réglages changés : relance pour mettre à jour'}</Old>
      {r?.split && !shut && !r.split.unseen && <span className="kept" title={tr("Tous les chiffres s'arrêtent avant. Règle ta stratégie, puis regarde une seule fois.")}><EyeOff size={14} />{`${pct(r.split.share, 0)} ${tr('jamais vu, gardé de côté')}`}{seenTimes > 0 && <em>{seenTimes > 1 ? `${tr('déjà ouvert')} ${seenTimes} ${tr('fois')}` : tr('déjà ouvert une fois')}</em>}<button disabled={busy} onClick={reveal}>Dévoiler</button></span>}</div>}
    {more.busy && <Loading share={more.share} deep={deep} from={feed?.start} what={title(dataset)} stop={more.stop} />}
    {gain?.name === dataset && gain.note && !more.busy && <div className="fit"><History size={14} /><span>{gain.note}</span>{gain.complete === false && <button onClick={longest}>Continuer</button>}</div>}
    {r && made && !moved && !busy && !r.metrics.trades && <div className="seal"><b>Aucun trade sur cette période.</b><span className="grow">Les conditions ne sont jamais vraies en même temps. Retire une condition, ou rends-la valable plusieurs bougies dans Modifier.</span>{spec && <button onClick={() => c.edit(spec)}>Modifier</button>}</div>}
    {r?.split?.unseen && !shut && <Seal s={r.split} times={seenTimes} />}
    {shut ? <div className="start"><h1>Ce flux est réservé au direct</h1><p>{feed?.forced ? 'Sa source ne publie que ses dernières bougies : trop peu pour un backtest. Prends le même marché sur un autre flux.' : 'Choisis un autre flux, ou rends celui-ci au backtest dans la liste des marchés.'}</p><h2>Tes autres marchés</h2><div className="row wrap">{c.datasets.filter(d => d !== c.dataset).slice(0, 14).map(d => <button key={d} onClick={() => c.reload(d).catch(c.fail)}>{title(d)}</button>)}<button className="primary" onClick={() => c.go('data')}>Ajouter un marché</button></div></div> : !r ? <div className="start"><h1>{busy ? 'Calcul du backtest…' : 'Trois étapes pour un backtest'}</h1>{!busy && <ol>
        <li className={dataset ? 'ok' : ''}><b>Des prix</b><span>{dataset ? asset(dataset).label : 'Connecte une source ou importe un fichier CSV.'}</span><button onClick={() => c.go('data')}>Connecter des données</button></li>
        <li className={spec ? 'ok' : ''}><b>Une stratégie</b><span>{spec?.name ?? 'Décris-la en une phrase, ou prends-en une dans la bibliothèque.'}</span><button onClick={() => c.go('strategies')}>{spec ? 'Modifier' : 'Créer une stratégie'}</button></li>
        <li><b>Le test</b><span>Frais, stops et taille de position compris.</span><button className="primary" disabled={!state} onClick={() => run()}>Lancer le backtest</button></li></ol>}</div>
    : <div className={'sx-page p-inst' + (big ? ' big' : '')}><dl className="bt-heads">{heads.map(([k, v, w, t]) => <div key={k} className={tone(t)}><dt>{k}</dt><dd>{v}</dd><small>{w}</small></div>)}</dl>
      <section className="st-panel sx-tile" style={{ gridArea: 'eq' }}><div className="tabs-line"><Tabs on={top} set={setTop} list={[['capital', 'Capital et drawdown'], ['costs', 'Brut et net'], ['price', 'Prix et trades'], ['versus', 'Face au benchmark']]} />
          {top === 'price' && <span className="muted">{`${asset(dataset).label} ${asset(dataset).tf}${bars && r.first < new Date(bars.time[0] * 1000).toISOString().slice(0, 19) ? `, ${tr('prix affichés depuis le')} ${stamp(bars.time[0])}` : ''}`}</span>}
          <button className="grow-me" aria-pressed={big} title={big ? 'Revenir à la page entière' : 'Agrandir le graphique'} aria-label="Agrandir le graphique" onClick={() => setBig(!big)}>{big ? <Minimize2 size={13} /> : <Maximize2 size={13} />}</button></div>
        <div className="st-in"><Keep on={top} show={{ versus: () => made ? <Against ask={made} reveal={!!r.split?.revealed} datasets={c.datasets} /> : null, capital: () => <Stack key={ran} r={r} pick={pick} />, costs: () => <Costed r={r} />,
          price: () => <div className="st-monitor">{bars ? <Monitor key={dataset} bars={bars} r={fresh} clips={clips} pick={pick} lines={lines} onPick={setPick} step={near} /> : <Empty>Chargement des prix…</Empty>}</div> }} /></div></section>
      <Tile name="Statistiques" area="st"><Stats r={r} /></Tile>
      <Tile name="Résultat mensuel (%)" area="mo"><Months r={r} /></Tile>
      <Tile name="Distribution des trades" area="di" note={<button className="link" onClick={() => c.go('trades')}>Analyser les trades</button>}><Hist r={r} /></Tile></div>}
  </div>
}

/** History is read from today backwards: the bar fills from right to left. */
function Loading({ share, deep, from, what, stop }: { share: number; deep?: string; from?: string; what: string; stop: () => void }) {
  const now = useTick(true), begun = useRef(Date.now()), spent = Math.max(0, (now - begun.current) / 1000), left = share > .05 && spent > 4 ? spent * (1 - share) / share : null
  return <div className="loading"><History size={15} /><div><b>{`${tr('Historique max')}, ${what}`}</b><small>{deep || from ? `${tr('lu jusqu\'au')} ${(deep ?? from)!.slice(0, 10)}` : 'connexion à la source…'}</small></div><i><u className={share ? '' : 'wait'} style={share ? { width: `${share * 100}%` } : undefined} /></i><strong>{pct(share, 0)}</strong><span>{left == null ? clock(spent) : `${tr('encore')} ${clock(left)}`}</span><button onClick={stop}>Arrêter</button></div>
}
/** The end of the period, once it is opened: what it says next to the learned part. */
function Seal({ s, times }: { s: Split; times: number }) {
  const when = `${stamp(s.at)} ${lang === 'fr' ? 'au' : 'to'} ${stamp(s.until)}`, a = s.learned, b = s.unseen!
  const verdict: [string, string] = b.trades < 10 ? ['Trop peu de trades pour juger', 'warn'] : a.return <= 0 ? b.return > 0 ? ['Perdait avant, gagne après : rien de fiable', 'warn'] : ['Perdante des deux côtés', 'down'] : b.return <= 0 ? ['Ne tient pas sur des prix jamais vus', 'down'] : b.sharpe < a.sharpe / 2 ? ['Gagne encore, mais bien moins', 'warn'] : ['Tient sur des prix jamais vus', 'up']
  const rows: [string, string, string, N][] = [['Rendement', pct(a.return), pct(b.return), b.return], ['Sharpe', num(a.sharpe), num(b.sharpe), b.sharpe], ['Facteur de profit', num(a.profit_factor), num(b.profit_factor), b.profit_factor == null ? null : b.profit_factor - 1], ['Drawdown max', pct(a.drawdown), pct(b.drawdown), null], ['Gagnants', pct(a.win_rate, 0), pct(b.win_rate, 0), null], ['Trades', String(a.trades), String(b.trades), null]]
  return <div className="seal shown"><LockOpen size={16} /><div className="seal-head"><b className={verdict[1]}>{verdict[0]}</b><small>{`${tr('Jamais vu')} : ${when}${times > 1 ? `. ${tr('Période ouverte')} ${times} ${tr('fois : elle juge de moins en moins bien')}` : ''}`}</small></div>
    <dl>{rows.map(([k, x, y, t]) => <div key={k}><dt>{k}</dt><dd><span>{x}</span><i>→</i><b className={tone(t)}>{y}</b></dd></div>)}</dl></div>
}

/** Three families of figures: what it earns, how its trades behave, what it cost to hold on. */
export function Stats({ r }: { r: Full }) {
  const S = [r.all, r.long, r.short], f = (k: keyof Side, d = 2) => S.map(s => num(s[k] as N, d)), e = (k: keyof Side) => S.map(s => cash(s[k] as N, r.cur, 2)), p = (k: keyof Side) => S.map(s => pct(s[k] as N))
  const groups: [string, [string, string[], N[]?][]][] = [['Résultat', [['Résultat net', S.map(s => cash(s.net, r.cur)), S.map(s => s.net)], ['Facteur de profit', f('profit_factor')], ['Moyen par trade', e('average'), S.map(s => s.average)], [r.stop ? 'Moyen par trade (R)' : 'Moyen par trade (%)', f('average_r'), S.map(s => s.average_r)]]],
    ['Trades', [['Nombre', S.map(s => num(s.trades, 0))], ['Gagnants', p('win_rate')], ['Gain moyen', e('average_win')], ['Perte moyenne', e('average_loss')], ['Meilleur', e('best')], ['Pire', e('worst')], ['Gains à la suite', f('wins_in_a_row', 0)], ['Pertes à la suite', f('losses_in_a_row', 0)], ['Durée des gains', f('bars_win', 1)], ['Durée des pertes', f('bars_loss', 1)]]]]
  const m = r.metrics, more: [string, string][] = [['Par an', pct(m.cagr)], ['Calmar', num(m.calmar)], ['Sortino', num(m.sortino)], ['En position', pct(m.exposure, 0)], ['Sous un sommet', `${num(r.longest_under_days, 0)} ${tr('jours')}`], ['Frais payés', cash(r.fees, r.cur)]]
  return <div className="bt-stats"><table><thead><tr><th /><th className="n">Tous</th><th className="n">Achats</th><th className="n">Ventes</th></tr></thead>{groups.map(([g, rows]) => <tbody key={g}><tr className="grp"><th colSpan={4}>{g}</th></tr>{rows.map(([k, v, s]) => <tr key={k}><td title={k.startsWith('Durée') ? tr('en bougies') : undefined}>{k}</td>{v.map((x, i) => <td key={i} className={'n ' + tone(s?.[i])}>{x}</td>)}</tr>)}</tbody>)}</table>
    <h3>Tenir la stratégie</h3><dl>{more.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl></div>
}

const MONTHS = ['janv.', 'févr.', 'mars', 'avril', 'mai', 'juin', 'juil.', 'août', 'sept.', 'oct.', 'nov.', 'déc.']
export function Months({ r }: { r: Full }) {
  const years = [...new Set(r.months.map(m => m.year))], top = Math.max(0.001, ...r.months.map(m => Math.abs(m.value)))
  return <table className="bt-months"><thead><tr><th />{MONTHS.map(m => <th key={m} className="n">{m}</th>)}<th className="n">Année</th></tr></thead><tbody>{years.map(y => { const list = r.months.filter(m => m.year === y), sum = list.reduce((a, m) => a * (1 + m.value), 1) - 1
    return <tr key={y}><td className="mono">{y}</td>{MONTHS.map((_, i) => { const v = list.find(m => m.month === i + 1)?.value; return <td key={i} className="n" style={!v ? undefined : { background: `color-mix(in srgb, var(${v >= 0 ? '--up' : '--down'}) ${Math.round(8 + Math.abs(v) / top * 42)}%, transparent)` }}>{!v ? '' : num(v * 100, 1).replace(/^-(0\.0)$/, '$1')}</td> })}<td className={'n ' + tone(sum)}><b>{pct(sum)}</b></td></tr> })}</tbody></table>
}

export function exportTrades(r: Full) {
    const head = 'number,side,entry_time,exit_time,entry,exit,size,pnl,r,mfe_r,mae_r,bars,fees,reason'
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([[head, ...r.trades.map(t => [t.k + 1, t.side > 0 ? 'long' : 'short', t.entry_time, t.exit_time, t.entry, t.exit, t.size, t.pnl, t.r, t.best, t.worst, t.bars, t.fees, t.reason].join(','))].join('\n')], { type: 'text/csv' }))
    a.download = 'backtest.csv'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}
/** How the results spread: the bars, the levels that sum them up, and below the box that holds half of the trades. */
export function Hist({ r }: { r: Full }) {
  const v = r.trades.map(t => t.r)
  if (v.length < 2) return <Empty>Pas assez de trades.</Empty>
  const s = [...v].sort((a, b) => a - b), q = (p: number) => { const x = p * (s.length - 1), i = Math.floor(x); return s[i] + (x - i) * ((s[i + 1] ?? s[i]) - s[i]) }, lo = Math.min(-1, Math.floor(q(0.01) * 2) / 2), hi = Math.max(1, Math.ceil(q(0.99) * 2) / 2), step = [0.1, 0.25, 0.5, 1, 2, 5, 10].find(k => (hi - lo) / k <= 32) ?? (hi - lo) / 32, n = Math.ceil((hi - lo) / step - 1e-9)
  const bins = Array(n).fill(0); for (const x of v) bins[Math.min(n - 1, Math.max(0, Math.floor((x - lo) / step + 1e-9)))]++
  const m = Math.max(...bins), unit = r.stop ? ' R' : '%', mean = (l: number[]) => l.length ? l.reduce((a, x) => a + x, 0) / l.length : null, avg = mean(v)!, won = r.trades.filter(t => t.pnl > 0).map(t => t.r), lost = r.trades.filter(t => t.pnl <= 0).map(t => t.r), sign = (x: number | null) => x == null ? '–' : `${x > 0 ? '+' : ''}${num(x)}${unit}`
  return <div className="spread"><dl className="thirds">{([['Perdants', pct(lost.length / v.length, 0), sign(mean(lost))], ['Gagnants', pct(won.length / v.length, 0), sign(mean(won))], ['Moyenne', sign(avg), '']] as const).map(([k, x, y]) => <div key={k} title={y ? tr('Part des trades, puis résultat moyen') : undefined}><dt>{k}</dt><dd>{x}</dd>{y && <small>{y}</small>}</div>)}</dl>
    <Plot label="Distribution du résultat des trades" deps={[r]} read={(w, _h, at) => { const i = Math.floor((at.x - 36) / (w - 44) * n); return bins[i] == null ? null : [`${num(lo + i * step)} ${tr('à')} ${num(lo + (i + 1) * step)}${unit}`, `${bins[i]} trades, ${pct(bins[i] / v.length)}`] }}
      draw={(c, w, h, at) => { const L = 36, W = (w - L - 8) / n, H = h - 22, X = (t: number) => L + (Math.max(lo, Math.min(hi, t)) - lo) / step * W, top = m / v.length * 1.05, Y = (p: number) => H - p / top * (H - 26)
        c.textBaseline = 'middle'; c.textAlign = 'right'; for (const t of nice(0, top, Math.max(2, H / 44))) { c.strokeStyle = ink('--grid'); c.beginPath(); c.moveTo(L, Y(t)); c.lineTo(w - 8, Y(t)); c.stroke(); c.fillStyle = ink('--soft'); if (t) c.fillText(pct(t, 0), L - 7, Y(t)) }
        const gap = W > 9 ? 2 : W > 4 ? 1 : 0; bins.forEach((k, i) => { if (!k) return; const mid = lo + (i + 0.5) * step, y = Y(k / v.length); c.globalAlpha = at && Math.floor((at.x - L) / W) === i ? 1 : .82; c.fillStyle = ink(mid >= 0 ? '--up' : '--down'); c.fillRect(L + i * W + gap / 2, y, Math.max(1, W - gap), H - y) }); c.globalAlpha = 1
        c.strokeStyle = ink('--edge'); c.beginPath(); c.moveTo(L, H + .5); c.lineTo(w - 8, H + .5); c.stroke()
        const a = Math.round(X(avg)) + .5, right = a > w * .62; c.strokeStyle = c.fillStyle = ink('--strong'); c.beginPath(); c.moveTo(a, 6); c.lineTo(a, H); c.stroke(); c.textAlign = right ? 'right' : 'left'; c.fillText(`${tr('Moyenne')} ${sign(avg)}`, a + (right ? -6 : 6), 11)
        c.fillStyle = ink('--soft'); c.textAlign = 'center'; for (const t of nice(lo, hi, Math.max(3, w / 80))) { const x = X(t); if (x > L + 8 && x < w - 14) c.fillText(`${+t.toFixed(2)}${unit}`, x, h - 9) } }} /></div>
}
