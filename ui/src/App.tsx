import type { TeamOf } from './Team'
import { Update } from './Update'
import { Activity, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { Guard } from './Guard'
import { OUTPUTS, api, day, flat, num, pct, type Bars, type Indicator, type Money, type Spec, type Test } from './api'
import { Alerts } from './Alerts'
import { Analysis } from './Analysis'
import { Backtest, question } from './Backtest'
import { ChartView, type Layer } from './ChartView'
import type { Tick } from './Chart'
import { Cockpit } from './Cockpit'
import { Connect } from './Connect'
import { Create } from './Create'
import { lookNow, onLook, setLook } from './design'
import { bySource, opener, useFeeds } from './Feeds'
import { Gather } from './Library'
import { Introspection } from './Introspection'
import { LABELS, asset, behind, loadKept, restored, title } from './Kit'
import { Assistant, Paper } from './Live'
import { locale, tr } from './lang'
import { Macro, useClock } from './Macro'
import { parts, place, setDaily } from './clock'
import { Optimizer } from './Optimizer'
import { Palette, type Action } from './Palette'
import { Portfolio, type Item } from './Portfolio'
import { Prop } from './Prop'
import { Keeper, SaveDialog, Saved } from './Saved'
import { Seek } from './Seek'
import { Export } from './Export'
import { Corridor } from './Corridor'
import { Journal } from './Journal'
import { Flow } from './Flow'
import { Season } from './Season'
import { Sheets } from './Sheets'
import { Rail, Shell } from './Shell'
import { Tape } from './Tape'
import { Trades } from './Trades'
import { Tribunal } from './Tribunal'
import { DesignBar, useBar } from './Variants'

export type Ctx = {
  dataset: string; datasets: string[]; openDataset: (n: string) => void; reload: (open?: string) => Promise<void>
  spec?: Spec; setSpec: (s?: Spec) => void; money: Money; setMoney: (m: Money) => void
  engines: Record<string, string>; timeframes: string[]; go: (v: View) => void; fail: (e: unknown) => void; bars?: Bars
  catalog: Indicator[]; sheet: string; openSheet: (name: string) => void; basket: Item[]; setBasket: (b: Item[]) => void; team?: TeamOf; setTeam: (t: TeamOf) => void; test?: Test; tick?: Tick; feed?: { ms?: number; late?: number; error?: string }; launch: number; unseen: number; setUnseen: (v: number) => void; refresh: () => void
  /** Keep a strategy, or the one on screen. */ save: (s?: Spec) => void; /** Open its rules in the builder. */ edit: (s: Spec) => void; draft?: { spec: Spec; n: number }
}
/** Every screen, by family, in the order of the toolbar. */
const GROUPS = {
  'Recherche': { backtest: 'Backtest', trades: 'Trades', strategies: 'Créer', goal: 'Recherche par objectif', mine: 'Mes stratégies', analysis: 'Analyse', tribunal: 'Tribunal', export: 'Export du code', optimizer: 'Optimiseur', intro: 'Trade par trade', folio: 'Portefeuille' },
  'Comptes': { prop: 'Prop firm', paper: 'Live', journal: 'Journal', lane: 'Suivi du live' },
  'Marchés': { chart: 'Graphique', cockpit: 'Vue du marché', flow: 'Marché en direct', season: 'Saisonnalité', sheets: 'Indicateurs', macro: 'Macro' },
  'Outils': { alerts: 'Alertes', data: 'Connexions', ai: 'Assistant IA' },
} as const
const VIEWS = Object.assign({}, ...Object.values(GROUPS)) as Record<View, string>
type Keys<T> = T extends unknown ? keyof T : never
export type View = Keys<typeof GROUPS[keyof typeof GROUPS]>
const stored = <T,>(k: string, or: T): T => { try { return JSON.parse(localStorage.getItem(k) ?? 'null') ?? or } catch { return or } }

/** What was open last time. */
const LAST = stored<{ dataset?: string; spec?: Spec; money?: Money; unseen?: number }>('work', {})
let nextKey = 1
export const newKey = () => nextKey++

export function App() {
  const [view, go] = useState<View>(() => { const v = new URLSearchParams(location.search).get('view') as View; return v in VIEWS ? v : 'backtest' }), opened = useRef<View[]>([]), seen = opened.current.includes(view) ? opened.current : (opened.current = [...opened.current, view])
  const [status, setStatus] = useState<{ version: string; indicators: number; engines: Record<string, string>; timeframes: string[]; mcp: string; labels: Record<string, string> }>()
  const [datasets, setDatasets] = useState<string[]>([])
  const [dataset, openDataset] = useState(LAST.dataset ?? '')
  const [bars, setBars] = useState<Bars>()
  const [catalog, setCatalog] = useState<Indicator[]>([])
  const [layers, setLayers] = useState<Layer[]>([])
  const [spec, setSpec] = useState<Spec | undefined>(LAST.spec)
  const [test, setTest] = useState<Test>()
  const [money, setMoney] = useState<Money>(restored(LAST.money)), [unseen, setUnseen] = useState(LAST.unseen ?? .3), [turn, setTurn] = useState(0), refresh = useCallback(() => setTurn(n => n + 1), [])
  const [error, setError] = useState('')
  const [sheet, openSheet] = useState(''), [find, setFind] = useState(false), [launch, setLaunch] = useState(0)
  const [tick, setTick] = useState<Tick>(), [feed, setFeed] = useState<{ ms?: number; late?: number; error?: string }>()
  const [saving, setSaving] = useState<Spec>(), [draft, setDraft] = useState<{ spec: Spec; n: number }>(), [stale, setStale] = useState(false)
  const [team, setTeam] = useState<TeamOf>()
  const [basket, keep] = useState<Item[]>(() => stored('basket', []))
  const setBasket = useCallback((b: Item[]) => { keep(b); localStorage.setItem('basket', JSON.stringify(b)) }, [])
  const fail = useCallback((e: unknown) => setError(e instanceof Error ? e.message : String(e)), [])

  useEffect(() => setError(''), [view])
  const reload = useCallback(async (open?: string) => {
    const names = await api<string[]>('/datasets')
    setDatasets(names)
    openDataset(d => open ?? (names.includes(d) ? d : names[0] ?? ''))
  }, [])

  opener.open = reload
  opener.connect = id => { opener.source = id; go('data') }
  // A futures feed that was just connected opens the order flow indicators.
  const shelf = useFeeds(datasets), futures = shelf?.futures
  useEffect(() => { if (futures != null && catalog.length && futures === catalog.some(i => i.locked)) api<Indicator[]>('/indicators').then(setCatalog).catch(() => {}) }, [futures, catalog])
  useEffect(() => {
    Promise.all([api<any>('/status').then(x => { Object.assign(LABELS, x.labels); setStatus(x) }), api<Indicator[]>('/indicators').then(list => {
      for (const i of list) OUTPUTS[i.name] = i.outputs
      setCatalog(list)
      const pick = (n: string, params: Record<string, number>) => ({ key: newKey(), ind: list.find(i => i.name === n)!, params })
      setLayers([pick('EMA', { timeperiod: 50 }), pick('RSI', { timeperiod: 14 })])
    }), reload()]).catch(fail)
  }, [])

  useEffect(() => {
    if (!dataset) { setBars(undefined); return }
    let live = true
    setTest(undefined)
    api<Bars>('/datasets/' + dataset).then(b => { if (live) { setDaily(b.quality.step_seconds >= 86400); setBars(b) } }).catch(e => setTimeout(() => { if (live) fail(e) }, 1500)) // a series that was removed since last time is replaced meanwhile
    return () => { live = false }
  }, [dataset, turn])

  // The chart shows what the strategy reads.
  useEffect(() => {
    if (!spec || !catalog.length) return
    const seen = new Map<string, Layer>()
    for (const c of flat([...spec.long, ...spec.short])) for (const x of [c.a, c.b]) if (typeof x === 'object' && 'ind' in x && !x.tf) {
      const ind = catalog.find(i => i.name === x.ind)
      if (ind && ind.group !== 'Time') seen.set(x.ind + JSON.stringify(x.p ?? {}), { key: newKey(), ind, params: { ...ind.params, ...x.p } })
    }
    if (seen.size) setLayers([...seen.values()].slice(0, 5))
  }, [spec, catalog])

  // Live prices: asks only while the page is visible, slows down after an error, never piles up requests.
  useEffect(() => {
    setTick(undefined); setFeed(undefined)
    if (!dataset) return
    let on = true, timer = 0, wait = 0
    const beat = async () => {
      let next = 5
      if (!document.hidden) try {
        const r = await api<{ live: boolean; every: number; added: number; ms: number; late?: number | null; bar: Tick | null }>(`/datasets/${dataset}/live`)
        if (!on || !r.live) return
        if (r.added) { const b = await api<Bars>('/datasets/' + dataset); if (!on) return; setBars(b) }
        setTick(r.bar ?? undefined); setFeed({ ms: r.ms, late: r.late ?? undefined }); wait = 0; next = r.every
      } catch (e) { if (!on) return; wait = Math.min(120, (wait || 5) * 2); next = wait; setFeed({ error: (e as Error).message }) }
      if (on) timer = window.setTimeout(beat, next * 1000)
    }
    beat()
    return () => { on = false; clearTimeout(timer) }
  }, [dataset])

  useEffect(() => { localStorage.setItem('work', JSON.stringify({ dataset, spec, money, unseen })) }, [dataset, spec, money, unseen])

  // Values missing for the current data are asked again; an answer for another dataset is ignored.
  const wanted = layers.map(l => `${l.key}:${JSON.stringify(l.params)}`).join('|')
  useEffect(() => {
    if (!bars) return
    let live = true
    for (const l of layers) api<{ outputs: Layer['values']; figures: Layer['figures']; alone: boolean }>('/indicators/compute', { dataset: bars.name, name: l.ind.name, params: l.params })
      .then(r => live && setLayers(all => all.map(x => x.key === l.key ? { ...x, values: r.outputs, figures: r.figures, alone: r.alone, error: undefined } : x)))
      .catch(e => live && setLayers(all => all.map(x => x.key === l.key ? { ...x, values: undefined, error: e.message } : x)))
    return () => { live = false }
  }, [bars, wanted])

  useEffect(() => {
    if (!spec || !dataset) { setTest(undefined); return }
    if (bars?.name !== dataset) return
    let live = true
    api<Test>('/backtest', question({ dataset, spec, money, unseen })!.body).then(t => live && setTest(t)).catch(e => { if (live) { setTest(undefined); fail(e) } })
    return () => { live = false }
  }, [spec, dataset, money, bars, unseen])

  useEffect(() => {
    if (dataset) api('/view', { dataset, indicators: layers.map(l => ({ name: l.ind.name, params: l.params })), strategy: spec ?? null, money, unseen }).catch(() => {})
  }, [dataset, wanted, spec, money, unseen])

  // The terminal was updated or restarted while this page was open: its screens may be the old ones.
  const build = useRef('')
  useEffect(() => {
    const look = () => { if (!document.hidden) api<{ build: string }>('/status').then(s => { if (build.current && s.build !== build.current) setStale(true); build.current ||= s.build }).catch(() => {}) }
    look(); const t = setInterval(look, 30000); document.addEventListener('visibilitychange', look)
    return () => { clearInterval(t); document.removeEventListener('visibilitychange', look) }
  }, [])
  const save = useCallback((s?: Spec) => { loadKept().then(() => setSaving(s ?? now.current)).catch(fail) }, []), now = useRef(spec); now.current = spec
  const edit = useCallback((s: Spec) => { setDraft(d => ({ spec: s, n: (d?.n ?? 0) + 1 })); go('strategies') }, [])
  useEffect(() => {
    const press = (e: KeyboardEvent) => { if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); setFind(f => !f) } if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's') { e.preventDefault(); if (now.current && !document.querySelector('dialog[open]')) save() } }
    addEventListener('keydown', press)
    return () => removeEventListener('keydown', press)
  }, [])
  const actions: Action[] = useMemo(() => [
    ...(Object.keys(VIEWS) as View[]).map(id => ({ group: 'Écrans', label: tr(VIEWS[id]), run: () => go(id) })),
    ...bySource(datasets, shelf?.feeds).flatMap(([k, l]) => l.map(d => [k, d])).map(([k, d]) => ({ group: k, label: `${asset(d).label} ${asset(d).tf}`, hint: `${asset(d).name} ${asset(d).from}`, run: () => openDataset(d) })),
    ...catalog.map(i => ({ group: 'Indicateurs', label: i.name, hint: `${i.label}${i.words ? ` (${i.words.split(',').slice(0, 3).join(',')})` : ''}`, run: () => { openSheet(i.name); go('sheets') } })),
  ], [datasets, catalog, shelf])

  const ctx: Ctx = { dataset, datasets, openDataset, reload, spec, setSpec, money, setMoney, engines: status?.engines ?? {}, timeframes: status?.timeframes ?? [], go, fail, bars, catalog, sheet, openSheet, basket, setBasket, team, setTeam, test, tick, feed, launch, unseen, setUnseen, refresh, save, edit, draft }
  const q = bars?.quality
  const price = tick?.close ?? bars?.close.at(-1) ?? 0, prior = tick ? bars?.close.at(-1) : bars?.close.at(-2), change = prior ? price / prior - 1 : 0

  const designs = useBar(view), look = useSyncExternalStore(onLook, lookNow), [wide, setWide] = useState(localStorage.getItem('rail') === 'wide'), pin = () => { localStorage.setItem('rail', wide ? 'icons' : 'wide'); setWide(!wide) }

  return <div className={'app' + (wide ? ' wide' : '') + (designs ? ' dv-on' : '')}>
    {saving && <SaveDialog spec={saving} close={() => setSaving(undefined)} c={ctx} />}
    {find && <Palette actions={actions} pick={s => { setSpec(s); setLaunch(n => n + 1); go('backtest') }} close={() => setFind(false)} />}
    <Shell find={() => setFind(true)} view={view} go={v => go(v as View)} groups={GROUPS}
      file={[{ label: 'Ajouter un marché', run: () => go('data') }, { label: 'Créer une stratégie', run: () => go('strategies') }, { label: 'Enregistrer la stratégie', keys: '⌘S', off: !spec, run: () => save() }, { label: 'Mes stratégies', run: () => go('mine') }, { label: 'Exporter vers TradingView (Pine Script)', off: !spec, run: () => go('export') }, { label: 'Fermer la stratégie', off: !spec, run: () => setSpec(undefined) }, { label: 'Assistant IA', run: () => go('ai') }, null, { label: 'Fond noir', on: look.theme === 'dark', run: () => setLook({ theme: 'dark' }) }, { label: 'Fond blanc', on: look.theme === 'light', run: () => setLook({ theme: 'light' }) }, { label: 'Heure de Paris', on: look.zone !== 'UTC', run: () => setLook({ zone: 'Europe/Paris' }) }, { label: 'Heure UTC', on: look.zone === 'UTC', run: () => setLook({ zone: 'UTC' }) }, { label: 'Bougies vertes et rouges', on: look.candles === 'classic', run: () => setLook({ candles: look.candles === 'classic' ? 'soft' : 'classic' }) }]}>
      <button className="now" title="Ouvrir le graphique" onClick={() => go(bars ? 'chart' : 'data')}><small>Marché</small>{bars ? <><b>{asset(bars.name).label}</b><i>{asset(bars.name).tf}</i><span>{num(price, price > 10 ? 2 : 5)}</span> <span className={change >= 0 ? 'up' : 'down'}>{change >= 0 ? '+' : ''}{pct(change, 2)}</span></> : <b>aucun</b>}
        {feed && <span title={feed.error}><i className={'lamp ' + (feed.error ? 'bad' : feed.late ? 'late' : 'live')} /><span className="extra">{feed.error ? 'flux interrompu' : feed.late ? behind(feed.late) : 'en direct'}</span></span>}</button>
      <button className="now grow" title={spec ? 'Ouvrir le backtest' : 'Créer une stratégie'} onClick={() => go(spec ? 'backtest' : 'strategies')}><small>Stratégie</small><b>{spec?.name ?? 'aucune'}</b></button>{spec && <Keeper spec={spec} save={() => save()} cls="now keep" />}</Shell>
    <Tape /><Rail view={view} go={v => go(v as View)} groups={GROUPS} wide={wide} pin={pin} />
    <main>{stale && <div className="fresh" role="status"><b>Le terminal a été mis à jour.</b><span>Cette page montre encore les anciens écrans.</span><button className="primary" onClick={() => location.reload()}>Recharger</button></div>}{error && <div className="error" role="alert"><span>{error}</span><button className="ghost" aria-label="Fermer" onClick={() => setError('')}>×</button></div>}
      {/* A screen that was opened stays in memory: its settings and results are there when it is opened again. */}
      {seen.map(v => <Activity key={v + look.theme + look.candles + look.zone} mode={v === view ? 'visible' : 'hidden'}><div className="view"><Guard>
        {v === 'trades' ? <Trades {...ctx} /> : v === 'cockpit' ? <Cockpit {...ctx} /> : v === 'chart' ? <ChartView {...ctx} layers={layers} setLayers={setLayers} /> : v === 'strategies' ? <Create {...ctx} /> : v === 'mine' ? <Saved {...ctx} /> : v === 'backtest' ? <Backtest {...ctx} /> : v === 'analysis' ? <Analysis {...ctx} />
          : v === 'optimizer' ? <Optimizer {...ctx} /> : v === 'tribunal' ? <Tribunal {...ctx} /> : v === 'goal' ? <Seek {...ctx} /> : v === 'alerts' ? <Alerts {...ctx} /> : v === 'export' ? <Export {...ctx} /> : v === 'lane' ? <Corridor {...ctx} /> : v === 'journal' ? <Journal {...ctx} /> : v === 'flow' ? <Flow {...ctx} /> : v === 'season' ? <Season {...ctx} /> : v === 'prop' ? <Prop {...ctx} /> : v === 'paper' ? <Paper {...ctx} layers={layers} /> : v === 'data' ? <Connect {...ctx} /> : v === 'intro' ? <Introspection {...ctx} /> : v === 'folio' ? <Portfolio {...ctx} />
          : v === 'sheets' ? <Sheets {...ctx} add={(ind, params) => setLayers(a => [...a, { key: newKey(), ind, params }])} /> : v === 'macro' ? <Macro {...ctx} /> : <Assistant mcp={status?.mcp ?? 'python'} market={bars ? title(bars.name) : ''} plan={spec?.name ?? ''} />}</Guard></div></Activity>)}</main>
    <DesignBar view={view} />
    <footer className="status">
      <span>{q ? `${q.bars.toLocaleString(locale)} bougies` : 'aucune donnée'}</span>{q && <span>{day(q.start)} – {day(q.end)}</span>}
      {q && <span className={q.gaps ? 'warn' : ''}>{q.gaps === 1 ? "1 trou" : `${q.gaps} trous`}</span>}
      <Gather c={ctx} /><span className="grow" /><Sessions /><span>{status ? `${status.indicators} indicateurs` : 'connexion…'}</span><Update version={status?.version} />
    </footer>
  </div>
}

const PLACES = [['Tokyo', 'Asia/Tokyo', 9, 15.5], ['Londres', 'Europe/London', 8, 16.5], ['New York', 'America/New_York', 9.5, 16]] as const
/** Usual opening hours of the main stock exchanges. Holidays are not known here. */
function Sessions() {
  const now = new Date(useClock()), { zone } = useSyncExternalStore(onLook, lookNow), p = parts(now.getTime())
  return <span className="sessions">{PLACES.map(([name, zone, a, b]) => { const t = now.toLocaleTimeString('en-GB', { timeZone: zone, hour: '2-digit', minute: '2-digit' }), d = now.toLocaleDateString('en-US', { timeZone: zone, weekday: 'short' }), [h, m] = t.split(':').map(Number), open = !d.startsWith('S') && h + m / 60 >= a && h + m / 60 < b
    return <span key={name} title={open ? 'Heures de bourse (hors jours fériés)' : 'Bourse fermée'}><i className={'lamp ' + (open ? 'live' : '')} />{name} {t}</span> })}<button className="clock" title={`Toutes les heures du terminal sont données à l'heure ${zone === 'UTC' ? 'UTC' : 'de Paris'}. Clique pour changer.`} onClick={() => setLook({ zone: zone === 'UTC' ? 'Europe/Paris' : 'UTC' })}><small>{place()}</small>{`${p.time}:${p.second}`}</button></span>
}
