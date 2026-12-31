import { Lock } from 'lucide-react'
import { useMemo, useState } from 'react'
import { cash, day, num, pct, type Indicator, type Spec, type Test } from './api'
import { newKey, type Ctx } from './App'
import { COLORS, PriceChart, type Layer } from './Chart'
import { ink } from './design'
import { LockNote, Desk, Empty, Rules, Strip, Tile, asset, behind, tone } from './Kit'
import { find } from './find'
import { tr } from './lang'
import { Bars, Lines, date } from './Plots'
import { GROUPS } from './Sheets'
import { useMenus } from './Shell'
import { setting as word } from './words'

export type { Layer } from './Chart'
type Set = (f: (l: Layer[]) => Layer[]) => void

export function ChartView({ layers, setLayers, ...c }: Ctx & { layers: Layer[]; setLayers: Set }) {
  const [side, setSide] = useState(true), [low, setLow] = useState(true), tested = !!c.spec && low
  useMenus({ menus: [['Affichage', [{ label: 'Panneau des indicateurs', on: side, run: () => setSide(!side) }, { label: 'Résultat de la stratégie', on: low, off: !c.spec, run: () => setLow(!low) }]]] }, [side, low, c.spec])
  return <div className="sx-inst"><Desk c={c} any />
    <div className={'sx-page p-chart' + (side ? '' : ' wide') + (tested ? ' tested' : '')}>
      {side && <Indicators volume={!!c.bars?.volume.some(v => v > 0)} catalog={c.catalog} layers={layers} setLayers={setLayers} open={n => { c.openSheet(n); c.go('sheets') }} />}
      <section className="sx-tile" style={{ gridArea: 'ch' }}>{c.bars ? <><AssetHead c={c} /><div className="st-in"><PriceChart bars={c.bars} layers={layers} test={c.test} tick={c.tick} /></div></> : <Empty>Aucune donnée ouverte. Ouvre un marché dans Connexions.</Empty>}</section>
      {tested && <Report c={c} spec={c.spec!} test={c.test} />}</div></div>
}

/** The market on screen, in full: name, symbol, timeframe, source, last price. */
export function AssetHead({ c, children }: { c: Ctx; children?: React.ReactNode }) {
  const b = c.bars!, a = asset(b.name), last = c.tick?.close ?? b.close.at(-1)!, prior = c.tick ? b.close.at(-1)! : b.close.at(-2)!, d = last > 10 ? 2 : 5, move = prior ? last / prior - 1 : 0
  return <div className="asset"><h2>{a.label}</h2><span>{[a.label !== a.name && a.name, a.tf, a.from].filter(Boolean).join('  ')}</span><b>{num(last, d)}</b><em className={move >= 0 ? 'up' : 'down'}>{move >= 0 ? '+' : ''}{pct(move, 2)}</em>
    {c.feed ? <small title={c.feed.error}><i className={'lamp ' + (c.feed.error ? 'bad' : c.feed.late ? 'late' : 'live')} />{c.feed.error ? 'flux interrompu' : c.feed.late ? behind(c.feed.late) : `${tr('en direct')}, ${c.feed.ms} ms`}</small> : <small>{`${tr('prix enregistrés jusqu\'au')} ${b.quality.end.slice(0, 10)}`}</small>}{children}</div>
}

function Indicators({ volume, catalog, layers, setLayers, open }: { volume: boolean; open: (name: string) => void; catalog: Indicator[]; layers: Layer[]; setLayers: Set }) {
  const [q, setQ] = useState('')
  const groups = useMemo(() => Object.entries(Object.groupBy(catalog, i => i.group)) as [string, Indicator[]][], [catalog]), hits = useMemo(() => q.trim() ? find(catalog, q) : [], [catalog, q])
  const row = (i: Indicator) => <button key={i.name} disabled={i.locked} title={i.what} onClick={() => setLayers(a => [...a, { key: newKey(), ind: i, params: { ...i.params } }])}><b>{i.locked && <Lock size={11} />}{i.name}</b>{i.label}</button>
  return <Tile name="Indicateurs" area="sd" note={`${layers.length} ${layers.length > 1 ? 'affichés' : 'affiché'}`}>
    {layers.map((l, n) => <div className="layer" key={l.key}>
      <div><i style={{ background: `var(${COLORS[n % COLORS.length]})` }} /><b>{l.ind.name}</b><button className="link" onClick={() => open(l.ind.name)}>fiche</button><button className="ghost" aria-label={`Retirer ${l.ind.name}`} onClick={() => setLayers(a => a.filter(x => x.key !== l.key))}>×</button></div>
      {Object.entries(l.params).map(([p, v]) => <label key={p}>{word(p)}<input type="number" step="any" value={v} onChange={e => {
        const value = e.target.valueAsNumber
        if (!Number.isNaN(value)) setLayers(a => a.map(x => x.key === l.key ? { ...x, params: { ...x.params, [p]: value } } : x))
      }} /></label>)}
      {l.error ? <p className="down">{l.error}</p> : l.values && Object.values(l.values).every(v => v.every(x => !x)) && <p className="warn">{volume ? 'Rien à dessiner ici : signal trop rare, ou historique trop court.' : 'Rien à dessiner : ce flux ne donne pas de volume. Prends un future, une action ou une crypto.'}</p>}</div>)}
    <input className="search" type="search" placeholder={`Chercher parmi ${catalog.length}`} aria-label="Chercher un indicateur" value={q} onChange={e => setQ(e.target.value)} />
    <div className="catalog">{q.trim() ? hits.length ? <div className="hits">{hits.slice(0, 80).map(row)}{hits.length > 80 && <p className="muted">{`${hits.length - 80} ${tr('autres : précise ta recherche')}`}</p>}</div> : <p className="muted">Aucun indicateur ne correspond.</p> : groups.map(([g, list]) => <details key={g}><summary>{GROUPS[g] ?? g}<span>{list[0].locked ? <Lock size={13} /> : list.length}</span></summary>
      {list[0].locked ? <LockNote /> : list.map(row)}</details>)}</div></Tile>
}

const REASON: Record<string, string> = { signal: 'signal', stop: 'stop', target: 'objectif', end: 'fin des données' }
function Report({ c, spec, test }: { c: Ctx; spec: Spec; test?: Test }) {
  const [tab, setTab] = useState<'equity' | 'trades' | 'rules'>('equity'), m = test?.metrics
  const curve = useMemo(() => test && { rows: [{ name: 'Capital', values: test.equity, color: ink('--series'), width: 1.8 }], at: test.time.map(date) }, [test])
  return <section className="sx-tile" style={{ gridArea: 'lo' }}>
    <div className="sx-tabs" role="tablist">{([['equity', "Vue d'ensemble"], ['trades', 'Trades'], ['rules', 'Règles']] as const).map(([k, l]) => <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}>{l}</button>)}
      <button className="act right" onClick={() => c.go('backtest')}>Backtest complet</button><button className="act" onClick={() => c.go('intro')}>Trade par trade</button><button className="act" onClick={() => { c.setBasket([...c.basket, { dataset: c.dataset, spec }]); c.go('folio') }}>Ajouter au portefeuille</button></div>
    {!test || !m || !curve ? <Empty>Calcul du backtest…</Empty> : <>
      <Strip list={[['Rendement', pct(m.total_return), m.total_return], ['Par an', pct(m.cagr), m.cagr], ['Sharpe', num(m.sharpe)], ['Drawdown max', pct(m.max_drawdown)], ['Facteur de profit', num(m.profit_factor)], ['Gagnants', pct(m.win_rate)], ['Trades', String(m.trades)], ['Exposition', pct(m.exposure, 0)]]} />
      <div className="st-in">{tab === 'equity' ? <div className="glance"><section><h3 className="bandlet">Capital</h3><Lines label="Capital" rows={curve.rows} at={curve.at} base={c.money.cash} say={v => cash(v, c.money.currency)} area /></section>
          <section><h3 className="bandlet">{test.trades.length > 60 ? 'Les 60 derniers trades' : 'Résultat de chaque trade'}</h3>{test.trades.length ? <Bars label="Résultat des trades" v={test.trades.slice(-60).map(t => t.pnl)} names={test.trades.slice(-60).map(t => t.exit_time.slice(0, 10))} every={99} say={v => cash(v, c.money.currency)} /> : <Empty>Aucun trade.</Empty>}</section>
          <section><h3 className="bandlet">Derniers trades</h3><table className="last"><tbody>{test.trades.slice(-12).reverse().map((t, i) => <tr key={i}><td className={t.side > 0 ? 'up' : 'down'}>{t.side > 0 ? 'Achat' : 'Vente'}</td><td>{day(t.exit_time).slice(5)}</td><td className="muted">{REASON[t.reason]}</td><td className={'n ' + tone(t.pnl)}><b>{cash(t.pnl, c.money.currency, 2)}</b></td></tr>)}</tbody></table></section></div> : tab === 'rules' ? <Rules spec={spec} />
        : <table><thead><tr><th>Entrée</th><th>Sortie</th><th>Sens</th><th className="n">Prix entrée</th><th className="n">Prix sortie</th><th className="n">Résultat</th><th>Cause</th></tr></thead>
          <tbody>{test.trades.slice(-300).reverse().map((t, i) => <tr key={i}><td>{day(t.entry_time)}</td><td>{day(t.exit_time)}</td><td>{t.side > 0 ? 'Achat' : 'Vente'}</td><td className="n">{num(t.entry, 4)}</td><td className="n">{num(t.exit, 4)}</td><td className={'n ' + tone(t.pnl)}>{cash(t.pnl, c.money.currency, 2)}</td><td>{REASON[t.reason]}</td></tr>)}</tbody></table>}</div></>}</section>
}
