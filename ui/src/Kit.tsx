import { Lock, RotateCcw } from 'lucide-react'
import { Activity, useEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactNode } from 'react'
import { FeedPicker } from './Feeds'
import { protection, api, follow, rule, type Money, type Run, type Spec } from './api'
import type { Ctx } from './App'
import { lang, tr } from './lang'
import { family, knob } from './words'

export const DEFAULT: Money = { cash: 10000, risk: 0.01, allocation: 1, max_leverage: 5, allow_short: true, spread_bps: 2, slippage_bps: 1, commission_bps: 1, financing: 0, auto: true, rates: true, currency: '$' }
export type Costs = { spread_bps: number; slippage_bps: number; commission_bps: number; financing: number; carry?: string; say?: string }
const usuals = new Map<string, Costs>()
/** What a trade usually costs on this market, as the server estimates it. */
export function useMarketCosts(dataset: string, on = true) {
  const [, seen] = useState(0)
  useEffect(() => { if (on && dataset && !usuals.has(dataset)) api<Costs>(`/datasets/${encodeURIComponent(dataset)}/costs`).then(x => { usuals.set(dataset, x); seen(n => n + 1) }).catch(() => {}) }, [dataset, on])
  return usuals.get(dataset)
}
type Fee = 'spread_bps' | 'slippage_bps' | 'commission_bps' | 'financing'
const FEES: Fee[] = ['spread_bps', 'slippage_bps', 'commission_bps', 'financing']
/** Someone who had typed their own costs before keeps them. */
export const restored = (m?: Partial<Money>): Money => ({ ...DEFAULT, ...m, auto: m?.auto ?? FEES.every(k => (m?.[k] ?? DEFAULT[k]) === DEFAULT[k]), currency: m?.currency || DEFAULT.currency })
/** The parts every screen is made of: a ribbon of settings on top, tiles under it. */
export const tone = (v?: number | null) => v == null ? '' : v >= 0 ? 'up' : 'down'
export const market = (d: string) => { const p = d.split('_'); return p.length > 2 ? { name: p.slice(1, -1).join('_'), tf: p.at(-1)!, from: p[0] } : { name: d, tf: '', from: '' } }
/** Plain names of the usual symbols, filled when the terminal opens. */
export const LABELS: Record<string, string> = {}
/** Plain name of each stored series, as the server reads it. */
export const TITLES: Record<string, string> = {}
export const asset = (d: string) => { const m = market(d); if (m.from === 'crypto') { const [venue, base, quote] = m.name.split('-'); return { name: `${base}/${quote}`, label: `${base}/${quote}`, tf: m.tf, from: venue } } if (m.from === 'lse') m.name = m.name.replace(/^[^-]+-/, ''); return { ...m, label: LABELS[m.name] ? tr(LABELS[m.name]) : TITLES[d] ? tr(TITLES[d]) : m.name } }
export const full = (d: string) => { const m = asset(d); return `${m.label === m.name ? m.name : `${m.label} (${m.name})`} ${m.tf}, ${m.from}` }
export const title = (d: string) => { const m = asset(d); return `${m.label} ${m.tf}` }

export const Tile = ({ name, area, note, cls = '', design, children }: { name: string; area?: string; note?: ReactNode; cls?: string; /** Number of the item under comparison, see Variants. */ design?: string; children: ReactNode }) => <section className={'st-panel sx-tile ' + cls} data-design={design} style={area ? { gridArea: area } : undefined}><header><h2>{name}</h2>{note && <span>{note}</span>}</header><div className="st-in">{children}</div></section>
/** Settings carry the names of the strategy file; these two are read by people. */
export const setting = (l: string) => l === 'sl_atr' ? 'Stop (ATR)' : l === 'tp_atr' ? tr('Objectif (ATR)') : knob(l)
/** Order flow is read from real futures volume: closed until such a feed is connected. */
export const LockNote = ({ go }: { go?: (v: 'data') => void }) => <div className="locknote"><Lock size={15} /><span>L'order flow a besoin du volume réel des futures. Il s'ouvre dès qu'un flux futures est connecté.</span>{go && <button onClick={() => go('data')}>Connecter un flux futures</button>}</div>
export type Figure = [string, string, (number | null)?]
export const Strip = ({ list }: { list: Figure[] }) => <dl className="sx-strip">{list.map(([a, b, t]) => <div key={a}><dt>{a}</dt><dd className={tone(t)}>{b}</dd></div>)}</dl>
export const Group = ({ name, hint, more, children }: { name: string; hint?: string; more?: ReactNode; children: ReactNode }) => <fieldset title={hint}><legend>{name}{more}</legend>{children}</fieldset>
export const Tabs = <K extends string>({ list, on, set }: { list: readonly (readonly [K, string])[]; on: K; set: (k: K) => void }) => <div className="sx-tabs" role="tablist">{list.map(([k, l]) => <button key={k} role="tab" aria-selected={on === k} onClick={() => set(k)}>{l}</button>)}</div>

/** A number applied once it is written: Enter, arrows, or leaving the box. */
export function Field({ label, hint, value, set, step = 1, by = 1, w = 62, min = 0, max = Infinity }: { label: string; hint?: string; value: number; set: (v: number) => void; step?: number; by?: number; w?: number; min?: number; max?: number }) {
  const [type, setType] = useState<string>(), put = (v: number) => set(Math.min(max, Math.max(min, +v.toFixed(8))))
  const done = () => { const v = parseFloat((type ?? '').replace(',', '.')); if (!Number.isNaN(v) && v >= 0) put(v / by); setType(undefined) }
  return <label title={hint}>{label}<input inputMode="decimal" style={{ width: w }} value={type ?? String(+(value * by).toFixed(4))} onFocus={e => e.target.select()} onChange={e => setType(e.target.value)} onBlur={() => type != null && done()} onKeyDown={e => { if (e.key === 'Enter') done(); if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { e.preventDefault(); setType(undefined); put(value + (e.key === 'ArrowUp' ? step : -step) / by) } }} /></label>
}

/** Tabs that were opened stay in memory, with their settings and results. */
export function Keep<K extends string>({ on, show }: { on: K; show: Record<K, () => ReactNode> }) {
  const seen = useRef<K[]>([]); if (!seen.current.includes(on)) seen.current = [...seen.current, on]
  return <>{seen.current.map(k => <Activity key={k} mode={k === on ? 'visible' : 'hidden'}>{show[k]()}</Activity>)}</>
}

/** Strategies kept by the user: one list for all screens. */
export type Kept = { spec: Spec; note: string; saved: string | null; measure: { dataset: string; on: string; error?: string; start?: string; end?: string; curve?: number[]; total_return?: number; sharpe?: number; max_drawdown?: number; profit_factor?: number; win_rate?: number; trades?: number } | null }
let kept: Kept[] | undefined
const readers = new Set<() => void>()
export const keptNow = () => kept
export const loadKept = () => api<Kept[]>('/saved').then(x => { kept = x; readers.forEach(f => f()) })
export const useKept = () => useSyncExternalStore(f => { readers.add(f); return () => { readers.delete(f) } }, () => kept)
const tidy = (x: unknown): unknown => Array.isArray(x) ? x.map(tidy) : x && typeof x === 'object' ? Object.fromEntries(Object.entries(x).filter(([, v]) => v != null && !(Array.isArray(v) && !v.length)).sort(([a], [b]) => a < b ? -1 : 1).map(([k, v]) => [k, tidy(v)])) : x
/** The rules alone: two strategies with the same rules are the same, whatever their name. */
export const core = ({ id: _, name: __, family: ___, ...s }: Spec) => JSON.stringify(tidy(s))
export const twin = <T extends { spec: Spec }>(s: Spec | undefined, list: T[] | undefined) => { if (!s) return; const k = core(s); return list?.find(x => core(x.spec) === k) }

let shelf: Spec[] | undefined
/** Strategies on hand: the ones saved here, then the library. */
export function useStrategies(fail: (e: unknown) => void) {
  const [lib, setLib] = useState<Spec[]>(shelf ?? []), list = useKept(), mine = useMemo(() => (list ?? []).map(k => k.spec), [list])
  useEffect(() => { if (!shelf) api<Spec[]>('/library').then(x => { shelf = x; setLib(x) }).catch(fail); if (!kept) loadKept().catch(fail) }, [])
  return { lib, mine }
}

export type Setup = { spec?: Spec; setSpec: (s?: Spec) => void; dataset: string; datasets: string[]; setDataset: (d: string) => void; money: Money; setMoney: (m: Money) => void; mine: Spec[]; lib: Spec[] }
export const Place = ({ s, any }: { s: Pick<Setup, 'dataset' | 'datasets' | 'setDataset'>; any?: boolean }) => <FeedPicker value={s.dataset} set={s.setDataset} datasets={s.datasets} any={any} />
export function Choice({ s }: { s: Pick<Setup, 'spec' | 'setSpec' | 'mine' | 'lib'> }) {
  const all = useMemo(() => [...s.mine, ...s.lib], [s.mine, s.lib]), families = useMemo(() => [...new Set(s.lib.map(x => x.family))], [s.lib]), known = !s.spec || all.some(x => x.id === s.spec!.id)
  return <select className="wide" aria-label="Stratégie" value={s.spec ? s.spec.id ?? '-' : ''} onChange={e => { const x = all.find(x => x.id === e.target.value); if (x) s.setSpec(x) }}>{!s.spec && <option value="">Choisir une stratégie</option>}{!known && <option value={s.spec!.id ?? '-'}>{s.spec!.name}</option>}
    {s.mine.length > 0 && <optgroup label="Mes stratégies">{s.mine.map(x => <option key={x.id} value={x.id}>{x.name}</option>)}</optgroup>}{families.map(g => <optgroup key={g} label={family(g)}>{s.lib.filter(x => x.family === g).map(x => <option key={x.id} value={x.id}>{x.name}</option>)}</optgroup>)}</select>
}

const unitOf = (kind: string) => kind === 'percent' ? '%' : kind === 'r' ? 'R' : kind === 'atr' ? 'ATR' : 'points'
/** Market, strategy, exits, account and costs in one row, applied as soon as they change. */
export function Ribbon({ s, children, reset, short, bare, any }: { any?: boolean; bare?: boolean; s: Setup; children?: ReactNode; reset?: () => void; short?: boolean }) {
  const { money, spec } = s, f = (q: keyof Money) => (v: number) => s.setMoney({ ...money, [q]: v })
  const usual = useMarketCosts(s.dataset, !short), auto = !!money.auto && !!usual, fees = auto ? usual! : money, own = (q: Fee) => (v: number) => s.setMoney({ ...money, spread_bps: fees.spread_bps, slippage_bps: fees.slippage_bps, commission_bps: fees.commission_bps, financing: fees.financing ?? 0, auto: false, rates: q === 'financing' ? v > 0 : auto || money.rates !== false, [q]: v })
  const moved = (Object.keys(DEFAULT) as (keyof Money)[]).filter(k => k !== 'currency' && k !== 'rates' && !(money.auto && FEES.includes(k as Fee)) && DEFAULT[k] !== money[k]).length + (reset ? 1 : 0)
  return <div className="sx-ribbon">
    {!bare && <Group name="Test"><div className="lab">Marché<Place s={s} any={any} /></div><label>Stratégie<Choice s={s} /></label></Group>}
    {!short && children}
    {spec && <Group name="Sorties">{([['stop', 'sl_atr', 'Stop'], ['target', 'tp_atr', 'Objectif'], ['trail', '', 'Suiveur']] as const).map(([k, old, label]) => { const e = spec.exits?.[k]
      return e ? 'v' in e && <Field key={k} label={`${tr(label)} (${unitOf(e.kind)})`} value={e.v} step={.25} max={e.kind === 'points' ? 1e9 : 100} set={v => v > 0 && s.setSpec({ ...spec, exits: { ...spec.exits, [k]: { ...e, v } } })} />
        : old && <Field key={k} label={`${label} (ATR)`} value={spec[old]} step={.25} max={100} set={v => s.setSpec({ ...spec, [old]: v })} /> })}</Group>}
    <Group name="Compte"><Field label="Capital" value={money.cash} step={1000} min={1} set={f('cash')} w={76} /><label title="Devise du compte. Le terminal ne convertit pas : les gains sont comptés dans cette devise.">Devise<select className="tiny" value={money.currency ?? '$'} onChange={e => s.setMoney({ ...money, currency: e.target.value })}>{['$', '€', '£', ' CHF', ' USDT'].map(x => <option key={x} value={x}>{x.trim()}</option>)}</select></label><Field label="Risque (%)" value={money.risk} by={100} step={.1} min={.0001} max={1} set={f('risk')} />{!short && <Field label="Levier max" value={money.max_leverage} min={1} set={f('max_leverage')} />}</Group>
    {!short && <Group hint={auto ? `${tr(usual!.say ?? '')} ${tr('Estimation : tape les frais de ton broker pour les remplacer.')}` : undefined} name={auto ? 'Frais du marché (pb)' : 'Mes frais (pb)'} more={!auto && usual && <button className="back" title={usual.say ? `${tr(usual.say)} ${tr('Estimation : tape les frais de ton broker pour les remplacer.')}` : undefined} onClick={() => s.setMoney({ ...money, auto: true, rates: true })}>Auto</button>}><Field label="Spread" value={+fees.spread_bps.toFixed(2)} step={.1} w={48} set={own('spread_bps')} /><Field label="Glissement" value={+fees.slippage_bps.toFixed(2)} step={.1} w={48} set={own('slippage_bps')} /><Field label="Commission" value={+fees.commission_bps.toFixed(2)} step={.1} w={48} set={own('commission_bps')} /><Field label="Nuits (%/an)" hint="Marge du broker pour chaque nuit. Le taux du marché s'ajoute tout seul, différent à l'achat et à la vente. Mets 0 pour un compte sans swap." value={fees.financing ?? 0} step={.5} max={100} w={48} set={own('financing')} /></Group>}
    {short && children}
    {!short && <Group name={moved ? `${moved} ${moved > 1 ? 'modifiés' : 'modifié'}` : 'Réglages'}><button className="reset" aria-label="Réinitialiser" disabled={!moved} title="Remet la période, le capital, le risque, le levier et les frais à leurs valeurs d'origine. La stratégie ne change pas." onClick={() => { s.setMoney({ ...DEFAULT, currency: money.currency }); reset?.() }}><RotateCcw size={13} />Réinitialiser</button></Group>}</div>
}
/** The same ribbon on the settings shared by all screens. */
export function Desk({ c, children, short, any }: { any?: boolean; c: Ctx; children?: ReactNode; short?: boolean }) {
  const s = useStrategies(c.fail)
  return <Ribbon short={short} any={any} s={{ ...s, spec: c.spec, setSpec: c.setSpec, dataset: c.dataset, datasets: c.datasets, setDataset: c.openDataset, money: c.money, setMoney: c.setMoney }}>{children}</Ribbon>
}
/** No strategy yet: yours first, then one of each family of the library, with their rules in plain sight. */
export function Choose({ c }: { c: Ctx }) {
  const { mine, lib } = useStrategies(c.fail), one = useMemo(() => { const seen = new Set<string>(); return lib.filter(s => { const f = s.family ?? s.name; return seen.has(f) ? false : seen.add(f) }) }, [lib]), list = [...mine.slice(0, 4), ...one].slice(0, 9)
  return <div className="choose"><header><h2>Choisis une stratégie pour commencer</h2><span className="grow" /><button onClick={() => c.go('strategies')}>Créer la mienne</button><button onClick={() => c.go('goal')}>Chercher pour moi</button></header>
    <div>{list.map((s, i) => <button key={i} onClick={() => c.setSpec(s)}><b>{s.name}</b>{([['Achat', s.long], ['Vente', s.short]] as const).map(([k, r]) => r?.length ? <span key={k}><i>{k}</i>{r.slice(0, 2).map(rule).join(lang === 'fr' ? ' et ' : ' and ')}</span> : null)}<small>{protection(s).join(', ')}</small></button>)}</div></div>
}

export const Empty = ({ children }: { children: ReactNode }) => <div className="empty">{children}</div>
export const Bar = ({ value }: { value: number }) => <div className="progress" role="progressbar" aria-valuenow={Math.round(value * 100)}><i className={value ? '' : 'unknown'} style={value ? { width: `${value * 100}%` } : undefined} /></div>

export function Rules({ spec }: { spec: Spec }) {
  const rows = [['Acheter si', spec.long, 'up'], ['Vendre si', spec.short, 'down'], ["Sortir de l'achat si", spec.exit_long, 'out'], ['Sortir de la vente si', spec.exit_short, 'out']] as const
  return <div className="rules">{rows.map(([k, c, t]) => c?.length ? <section key={k} className={t}><b>{k}</b><div>{c.map((x, i) => <code key={i}>{i > 0 && <i>{lang === 'fr' ? 'et' : 'and'}</i>}{rule(x)}</code>)}</div></section> : null)}
    <section><b>Protection</b><div>{protection(spec).map(x => <code key={x}>{x}</code>)}</div></section></div>
}

/** A long computation. It belongs to the terminal, not to the screen: it goes on when the screen is left, and its result stays until the next run. */
type Work = { result?: unknown; run?: Run; busy: boolean; turn: number; asked?: any }
const works = new Map<string, Work>(), ears = new Set<() => void>(), REST: Work = { busy: false, turn: 0 }
const put = (k: string, w: Partial<Work>) => { works.set(k, { ...works.get(k) ?? REST, ...w }); ears.forEach(f => f()) }
const listen = (f: () => void) => { ears.add(f); return () => { ears.delete(f) } }
async function work(key: string, fail: (e: unknown) => void, open: () => Promise<string>, asked: any) {
  const turn = (works.get(key)?.turn ?? 0) + 1, mine = () => works.get(key)?.turn === turn
  put(key, { turn, busy: true, run: undefined, asked })
  try {
    const id = await open()
    sessionStorage.setItem('job-' + key, JSON.stringify([id, asked]))
    const result = await follow<unknown>(id, r => { if (!mine()) return; const old = works.get(key)?.run?.paths ?? [], from = old.at(-1)?.n ?? -1; put(key, { run: { ...r, paths: [...old, ...r.paths.filter(p => p.n > from)].slice(-500) } }) })
    if (mine()) put(key, { result, busy: false })
  } catch (e) { if (mine()) { put(key, { busy: false, result: undefined }); fail(e) } }
}
export function useJob<T>(key: string, fail: (e: unknown) => void) {
  const w = useSyncExternalStore(listen, () => works.get(key) ?? REST), r = w.run
  // The page was reloaded: the server still has the last run.
  useEffect(() => { const last = sessionStorage.getItem('job-' + key); if (last && !works.has(key)) { const [id, asked] = JSON.parse(last); work(key, () => { sessionStorage.removeItem('job-' + key); works.delete(key); ears.forEach(f => f()) }, async () => id, asked) } }, [])
  return { result: w.result as T | undefined, run: r, same: (body: unknown) => JSON.stringify(works.get(key)?.asked) === JSON.stringify(body), asked: w.asked, busy: w.busy, share: r && r.total > 1 ? r.done / r.total : 0,
    stop: () => { const last = sessionStorage.getItem('job-' + key); if (last) api(`/jobs/${JSON.parse(last)[0]}/cancel`, {}).catch(fail) },
    start: (path: string, body: unknown, asked: any = body) => work(key, fail, async () => (await api<{ id: string }>(path, body)).id, asked) }
}

/** Follows a job the server started by itself. */
export const adopt = (key: string, id: string) => { if (!works.get(key)?.busy) work(key, () => {}, async () => id, {}) }

/** Asks when the question changes. The answer stays on screen while the next one is computed; a late answer is ignored. */
export function useAsk<T>(path: string, body: object | null, who = '') {
  const [r, setR] = useState<T>(), [busy, setBusy] = useState(false), [bad, setBad] = useState(''), key = JSON.stringify([path, body]), kept = useRef(''), done = useRef('')
  useEffect(() => {
    if (!body || done.current === key) return
    let on = true; if (kept.current !== who) setR(undefined)
    kept.current = who; setBusy(true)
    const id = setTimeout(() => api<T>(path, body).then(x => { if (on) { done.current = key; setR(x); setBad('') } }).catch(e => { if (on) { done.current = key; setR(undefined); setBad(e.message) } }).finally(() => on && setBusy(false)), 150)
    return () => { on = false; setBusy(false); clearTimeout(id) }
  }, [key])
  return { r, busy, bad }
}
/** Says that the result on screen was made with other settings. */
export const Old = ({ when, children = 'Réglages changés : relance pour mettre à jour' }: { when: boolean; children?: ReactNode }) => when ? <span className="old">{children}</span> : null

/** How far a source is behind the clock. */
export const behind = (m: number) => `${tr('dernier prix il y a')} ${m < 120 ? `${m} min` : m < 2880 ? `${Math.round(m / 60)} h` : `${Math.round(m / 1440)} ${tr('j')}`}`
