import { Fit, Planned, Prices, useFit, usePlan, type Used } from './Fit'
import { Path } from './Core'
import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import { api, num, pct, type Spec } from './api'
import type { Ctx } from './App'
import { MarketPick, type Markets } from './Create'
import { question } from './Backtest'
import { ink } from './design'
import { useCanvas } from './fx'
import { Choice, Choose, Empty, Field, Group, Keep, Old, Place, Strip, Tabs, Tile, loadKept, title, tone, useJob, useStrategies } from './Kit'
import { lang, tr } from './lang'
import { Plot } from './Plots'
import { Console } from './Run'
import { Sizes } from './Designs'
import { Go } from './Variants'
import { Tune } from './Plan'
import { Members, Source, subject, type Info } from './Team'

/** Same fields as the server. Everything is a share of the account size. */
export type RulesOf = { targets: number[]; max_loss: number; drawdown: string; drawdown_funded: string; lock: number | null; lock_funded: number | null; daily_loss: number; daily_ends_account: boolean; min_days: number; max_days: number; consistency: number; consistency_funded: number
  payout_days: number; payout_traded_days: number; payout_winning_days: number; payout_day_profit: number; payout_profit: number; payout_minimum: number; payout_cap: number; payout_part: number; payout_buffer: number; share: number; price: number; monthly: boolean; activation: number; refunded: boolean }
type Payout = Record<'days' | 'traded_days' | 'winning_days' | 'day_profit' | 'profit' | 'minimum' | 'cap' | 'part' | 'buffer', number | null>
type Account = { id: string; firm: string; program: string; size: number | null; kind: string; targets: (number | null)[]; funded: boolean; max_loss: number | null; drawdown: string | null; daily_loss: number | null; daily_ends_account: boolean; min_days: number | null; max_days: number | null; consistency: number | null; contracts: number | null
  price: number | null; reset: number | null; currency: string; monthly: boolean; activation: number | null; refunded: boolean; share: number | null; payout: Payout; algos: string; status: string; check: string[]; sources: string[]; read?: string; rules: RulesOf | null }
type Book = { checked_on: string; limit: number; accounts: Account[] }

const KINDS: Record<string, string> = { cfd: 'CFD et forex', futures: 'Futures', crypto: 'Crypto' }
const DRAW: Record<string, string> = { static: 'Fixe', trailing_eod: 'Suiveuse, fin de journée', trailing_intraday: 'Suiveuse, temps réel' }
const ROBOT: Record<string, [string, string]> = { AUTORISE: ['Autorisés', 'up'], CONDITIONS: ['Sous conditions', 'warn'], INTERDIT: ['Interdits', 'down'], MANUEL: ['Manuel seulement', 'down'], NON_CONFIRME: ['Non confirmé', 'muted'] }
const STATE: Record<string, [string, string]> = { checked: ['Règles vérifiées', 'up'], partial: ['Presque tout vérifié', 'warn'], incomplete: ['Règles incomplètes', 'down'] }
const MISSING: Record<string, string> = { payout: 'retraits', daily_loss: 'perte du jour', drawdown: 'type de perte max', consistency: 'régularité', lock: 'arrêt de la perte suiveuse', price: 'prix', share: 'partage', max_loss: 'perte max', target: 'objectif', contrats: 'contrats' }
const STYLES: Record<string, string> = { any: 'Tous les styles', trend: 'Tendance', reversal: 'Retour à la moyenne', breakout: 'Cassure' }
const BASE: RulesOf = { targets: [.08], max_loss: .1, drawdown: 'static', drawdown_funded: '', lock: null, lock_funded: null, daily_loss: .05, daily_ends_account: true, min_days: 0, max_days: 0, consistency: 0, consistency_funded: 0, payout_days: 14, payout_traded_days: 0, payout_winning_days: 0, payout_day_profit: 0, payout_profit: 0, payout_minimum: 0, payout_cap: 0, payout_part: 1, payout_buffer: 0, share: .8, price: 0, monthly: false, activation: 0, refunded: false }
const money = (v: number | null | undefined, c = 'USD', d = 0) => v == null ? '–' : `${num(v, d)}${c === 'EUR' ? '€' : '$'}`
const phases = (a: { targets: (number | null)[] }) => a.targets.length ? a.targets.map(t => t == null ? '?' : pct(t, Number.isInteger(+(t * 100).toFixed(6)) ? 0 : 1)).join(' + ') : tr('aucun, financé')

const TABS = [['make', 'Générer des stratégies'], ['one', 'Simuler ma stratégie'], ['tune', 'Optimiser le compte'], ['all', 'Comparer les prop firms']] as const
export function Prop(c: Ctx) {
  const [tab, setTab] = useState<typeof TABS[number][0]>(c.team?.on ? 'one' : 'make'), [book, setBook] = useState<Book>(), [id, setId] = useState(localStorage.getItem('prop-account') ?? 'ftmo_2step_100k'), [own, setOwn] = useState<{ id: string; rules: RulesOf }>(), [part, setPart] = useState<PartOf>('all'), [turn, setTurn] = useState(0)
  useEffect(() => { if (!book) api<Book>('/prop').then(setBook).catch(c.fail) }, [])
  // A portfolio sent from its own screen opens the simulator.
  const sent = useRef(c.team); useEffect(() => { if (sent.current !== c.team) { sent.current = c.team; if (c.team?.on && tab !== 'tune') setTab('one') } }, [c.team])
  const a = book?.accounts.find(x => x.id === id) ?? book?.accounts.find(x => x.rules), rules = a && (own?.id === a.id ? own.rules : a.rules ?? undefined)
  const pick = (x?: Account) => { if (x) { setId(x.id); localStorage.setItem('prop-account', x.id) } }
  if (!book || !a) return <Empty>Lecture des règles…</Empty>
  /** From a generated row to the simulator: same market, account, rules and risk, so the same figures. */
  const show = async (x: Row, dataset: string, was: Asked) => { try { await c.reload(dataset); setId(was.id); localStorage.setItem('prop-account', was.id); setOwn(JSON.stringify(book.accounts.find(k => k.id === was.id)?.rules) === JSON.stringify(was.rules) ? undefined : { id: was.id, rules: was.rules }); c.setMoney({ ...was.money, currency: c.money.currency, risk: x.risk, allocation: x.allocation }); c.setSpec(x.spec); c.setTeam({ on: false, method: c.team?.method ?? 'risk_parity' }); setPart('unseen'); setTurn(n => n + 1); setTab('one') } catch (e) { c.fail(e) } }
  const p = { c, a, rules }, left = <Card a={a} book={book} rules={rules} own={own?.id === a.id} edit={r => setOwn(r && { id: a.id, rules: r })} />, chooser = <Chooser book={book} a={a} pick={pick} />, tabs = <Tabs list={TABS} on={tab} set={setTab} />
  return <div className="sx-inst rows"><Keep on={tab} show={{ make: () => <Make {...p} show={show} chooser={chooser} tabs={tabs} left={left} />, one: () => <One {...p} turn={turn} part={part} setPart={setPart} chooser={chooser} tabs={tabs} left={left} />, tune: () => <Tune c={c} a={a} rules={rules} book={book.accounts} chooser={chooser} tabs={tabs} left={left} pick={i => pick(book.accounts.find(x => x.id === i))} />, all: () => <All c={c} book={book} a={a} pick={pick} tabs={tabs} left={left} /> }} /></div>
}
type PartOf = 'all' | 'past' | 'unseen'
type Asked = { id: string; rules: RulesOf; account: string; size: number; currency: string; market: string; money: Ctx['money'] }
type Part = { c: Ctx; a: Account; rules?: RulesOf; chooser: React.ReactNode; tabs: React.ReactNode; left: React.ReactNode }

/** Firm, then programme, then size. The closest size is kept when the programme changes. */
function Chooser({ book, a, pick }: { book: Book; a: Account; pick: (a?: Account) => void }) {
  const all = book.accounts, firms = [...new Set(all.filter(x => x.kind === a.kind).map(x => x.firm))], of = all.filter(x => x.kind === a.kind && x.firm === a.firm), programs = [...new Set(of.map(x => x.program))], near = (l: Account[]) => [...l].sort((x, y) => Math.abs((x.size ?? 0) - (a.size ?? 0)) - Math.abs((y.size ?? 0) - (a.size ?? 0)) || +!x.rules - +!y.rules)[0]
  return <Group name="Compte"><label>Type<select className="mid" value={a.kind} onChange={e => pick(near(all.filter(x => x.kind === e.target.value && x.rules)))}>{Object.entries(KINDS).map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
    <label>Prop firm<select value={a.firm} onChange={e => pick(near(all.filter(x => x.kind === a.kind && x.firm === e.target.value)))}>{firms.map(f => <option key={f}>{f}</option>)}</select></label>
    <label>Programme<select value={a.program} onChange={e => pick(near(of.filter(x => x.program === e.target.value)))}>{programs.map(f => <option key={f}>{f}</option>)}</select></label>
    <label>Taille<select className="mid" value={a.id} onChange={e => pick(all.find(x => x.id === e.target.value))}>{of.filter(x => x.program === a.program).map(x => <option key={x.id} value={x.id}>{num(x.size, 0)}</option>)}</select></label></Group>
}

/** Every rule of the account, what was not published, and where it was read. */
function Card({ a, book, rules, own, edit }: { a: Account; book: Book; rules?: RulesOf; own: boolean; edit: (r?: RulesOf) => void }) {
  const [open, setOpen] = useState(false), p = a.payout, ask = tr('non publié'), known = (k: string, s: string) => a.check.includes(k) ? <span className="warn">{s === '–' ? ask : `${s} ?`}</span> : s
  useEffect(() => setOpen(false), [a.id])
  const start = () => { const n = <T,>(v: T | null | undefined, or: T) => v ?? or; if (!rules) edit({ ...BASE, targets: a.targets.length || a.funded ? a.targets.map(t => n(t, .08)) : BASE.targets, max_loss: a.max_loss || .1, drawdown: a.drawdown && a.drawdown in DRAW ? a.drawdown : 'static', daily_loss: n(a.daily_loss, 0), min_days: n(a.min_days, 0), max_days: n(a.max_days, 0), consistency: n(a.consistency, 0), share: n(a.share, .8), price: a.price && a.size ? a.price / a.size : 0 }); setOpen(true) }
  const site = (u: string) => { try { return new URL(u).hostname.replace(/^www\./, '') } catch { return u } }
  type Line = [string, React.ReactNode]
  const [state] = STATE[a.status], [robot] = ROBOT[a.algos]
  const wait = [p.days ? `${p.days} ${tr(p.days > 1 ? 'jours' : 'jour')}` : '', p.winning_days ? `${p.winning_days} ${tr('jours gagnants')}${p.day_profit ? ` ${tr('de')} ${money(p.day_profit)}` : ''}` : '', p.traded_days ? `${p.traded_days} ${tr('jours tradés')}` : ''].filter(Boolean).join(', ')
  const show = (v: number) => pct(v, 1).replace('.0%', '%'), at = (v: number) => a.size ? <small>{money(a.size * (1 + v), a.currency)}</small> : null
  const parts: [string, Line[]][] = [
    ['Objectif et pertes', [...a.targets.map((t, i): Line => [a.targets.length > 1 ? `${tr('Objectif phase')} ${i + 1}` : 'Objectif', <>{t != null && at(t)}{known('target', t == null ? '–' : `+${show(t)}`)}</>]), ['Perte du jour', <>{a.daily_loss ? at(-a.daily_loss) : null}{known('daily_loss', a.daily_loss ? `-${show(a.daily_loss)}` : tr('sans limite'))}</>], ['Perte max', <>{a.max_loss ? at(-a.max_loss) : null}{known('max_loss', a.max_loss ? `-${show(a.max_loss)}` : '–')}</>]]],
    ['Règles à respecter', [['Robots', robot], ['La perte max est', known('drawdown', a.drawdown ? tr(DRAW[a.drawdown]).toLowerCase() : '–')], ...(a.daily_loss && !a.daily_ends_account ? [['La perte du jour', tr('met le compte en pause')] as Line] : []), ...(a.min_days ? [['Jours de trading minimum', String(a.min_days)] as Line] : []), ...(a.max_days ? [['Durée maximum', `${a.max_days} ${tr('jours')}`] as Line] : []),
      ...(a.consistency || a.check.includes('consistency') ? [['Part du gain faite en un jour', known('consistency', a.consistency ? `${pct(a.consistency, 0)} ${tr('au plus')}` : '–')] as Line] : []), ...(a.contracts ? [['Contrats au plus', num(a.contracts, 0)] as Line] : [])]],
    ['Retraits', [['Ta part des gains', known('share', pct(a.share, 0))], ['Premier retrait', known('payout', wait ? `${tr('après')} ${wait}` : tr('sans délai'))], ...(p.minimum ? [['Montant minimum', money(p.minimum)] as Line] : []), ...(p.cap ? [['Montant maximum', money(p.cap)] as Line] : []), ...(p.buffer ? [['Marge à garder', money(p.buffer)] as Line] : [])]],
    ['Coût', [['Prix', known('price', `${money(a.price, a.currency)}${a.monthly && a.price ? ` ${tr('par mois')}` : ''}`)], ...(a.activation ? [['Activation', money(a.activation, a.currency)] as Line] : []), ['Remboursé au premier retrait', a.refunded ? 'oui' : 'non']]]]
  const free = [!a.max_days && 'durée', !a.consistency && !a.check.includes('consistency') && 'part du gain en un jour', !p.cap && !a.check.includes('payout') && 'montant des retraits'].filter(Boolean) as string[]
  return <Tile name="Le compte" area="ac" note={own ? 'Règles modifiées par toi' : state}>
    <div className="firm-name"><b>{a.firm}</b><strong>{money(a.size, a.currency)}</strong><span>{a.program}</span></div>
    {open && rules ? <Edit rules={rules} set={edit} /> : <div className="firm">
      {parts.map(([h, l]) => <section key={h}><h3 className="bandlet">{h}</h3><dl className="lines">{l.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl></section>)}
      {free.length > 0 && <p className="muted">{`${tr('Sans limite')} (${free.map(x => tr(x)).join(', ')})`}</p>}</div>}
    <div className="finish pad-x">{open ? <><button className="primary" onClick={() => setOpen(false)}>Terminé</button><button onClick={() => { edit(undefined); setOpen(false) }}>Règles de la firme</button></> : <button onClick={start}>{rules ? 'Modifier les règles' : 'Compléter les règles'}</button>}</div>
    {!rules && <p className="note warn">Cette firme ne publie pas tout ce qu'il faut pour simuler. Complète les règles avec celles de ton contrat.</p>}
    <p className="note">{`${tr('Lu le')} ${new Date(a.read ?? book.checked_on).toLocaleDateString(lang === 'fr' ? 'fr-FR' : 'en-GB')} ${tr('sur le site de la firme.')} `}{a.check.length > 0 && `${tr('Non confirmé')} : ${a.check.map(x => tr(MISSING[x] ?? x)).join(', ')}. `}{tr('Les règles changent souvent : relis ton contrat.')}</p>
    {a.sources.length > 0 && <p className="note sources">{`${tr(a.sources.length > 1 ? 'Pages lues' : 'Page lue')} : `}{a.sources.slice(0, 4).map((u, i) => <a key={u} href={u} target="_blank" rel="noreferrer" title={u}>{site(u)}{a.sources.slice(0, 4).filter(x => site(x) === site(u)).length > 1 ? ` (${i + 1})` : ''}</a>)}</p>}</Tile>
}
function Edit({ rules: r, set }: { rules: RulesOf; set: (r: RulesOf) => void }) {
  const f = (k: keyof RulesOf) => (v: number) => set({ ...r, [k]: v }), p = (k: keyof RulesOf, l: string, max = 1, min = 0) => <Field label={l} value={r[k] as number} by={100} step={.5} min={min} max={max} set={f(k)} />, d = (k: keyof RulesOf, l: string, max = 365) => <Field label={l} value={r[k] as number} max={max} set={v => f(k)(Math.round(v))} />
  return <div className="firm-edit"><label>Phases<select value={r.targets.length} onChange={e => set({ ...r, targets: Array.from({ length: +e.target.value }, (_, i) => r.targets[i] ?? .05) })}>{['Aucune, compte financé', '1 phase', '2 phases', '3 phases', '4 phases'].map((l, i) => <option key={i} value={i}>{l}</option>)}</select></label>
    {r.targets.map((t, i) => <Field key={i} label={`Objectif ${i + 1} (%)`} value={t} by={100} step={.5} min={.001} max={1} set={v => set({ ...r, targets: r.targets.map((x, k) => k === i ? v : x) })} />)}
    {p('max_loss', 'Perte max (%)', 1, .001)}<label>Type de perte max<select value={r.drawdown} onChange={e => set({ ...r, drawdown: e.target.value })}>{Object.entries(DRAW).map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
    {p('daily_loss', 'Perte du jour (%), 0 = aucune')}<label className="check"><input type="checkbox" checked={r.daily_ends_account} onChange={e => set({ ...r, daily_ends_account: e.target.checked })} />Elle ferme le compte</label>
    {p('consistency', 'Un seul jour, au plus (% du gain)')}{d('min_days', 'Jours minimum')}{d('max_days', 'Jours maximum, 0 = illimité', 1000)}{p('price', 'Prix (% du compte)')}{p('share', 'Ta part des gains (%)')}{d('payout_days', 'Jours avant le premier retrait')}{d('payout_winning_days', 'Jours gagnants avant le retrait')}</div>
}

type Row = { id: string; name: string; spec: Spec; scale: number; risk: number; allocation: number; past: number; unseen: number; paid: number; expected: number; trades: number; total_return: number }
type Found = { data?: Used; tested: number; eligible: number; days: number; unseen_days: number; luck: number | null; all_unseen: number | null; top_past: number | null; top_unseen: number | null; rows: Row[]; spread: number[]; dataset: string; rules: RulesOf }
const STAGES = [['prices', 'Prix'], ['test', 'Tests sur le passé'], ['check', 'Jours jamais vus']] as const

function Make({ c, a, rules, chooser, tabs, left, show }: Part & { show: (x: Row, dataset: string, was: Asked) => void }) {
  const [m, setM] = useState<Markets>(), [market, setMarket] = useState('nasdaq'), [tf, setTf] = useState('1h'), [style, setStyle] = useState('any'), [count, setCount] = useState(500), [saved, setSaved] = useState(false), [film, setFilm] = useState(false)
  const job = useJob<Found>('prop', c.fail), r = job.result, was = job.asked as Asked | undefined
  useEffect(() => { if (!m) api<Markets>('/markets').then(setM).catch(c.fail) }, [])
  const asked = { market: market || null, dataset: market ? null : c.dataset, tf, style, count, rules, account: a.id, money: c.money }
  const fit = useFit(market || !c.dataset ? [] : [c.dataset], a.id, true), plan = usePlan(market, tf, a.id, job.busy)
  const go = () => { setSaved(false); setFilm(false); job.start('/jobs/prop', { ...asked, seed: Math.floor(Math.random() * 1e6) }, { ...asked, market: market ? m?.markets.find(x => x.id === market)?.label ?? market : title(c.dataset), id: a.id, account: `${a.firm} ${a.program} ${num(a.size, 0)}`, size: a.size, currency: a.currency }) }
  const open = async (x: Row) => { try { await c.reload(r!.dataset); c.setMoney({ ...(was?.money ?? c.money), currency: c.money.currency, risk: x.risk, allocation: x.allocation }); c.setSpec(x.spec); c.go('backtest') } catch (e) { c.fail(e) } }
  const test = (x: Row) => <Go run={e => { e.stopPropagation(); open(x) }} />
  const top = r ? Math.max(...r.spread, 1) : 1, N = r?.spread.length ?? 1, rates = job.run?.rates ?? [], luck = job.run?.log.find(l => l.kind === 'rules')?.luck as number | null | undefined, best = Math.max(-1, ...rates)
  const old = !!was && JSON.stringify(was.rules) !== JSON.stringify(rules)
  return <><div className="sx-ribbon">{chooser}<Group name="Données"><label>Marché<MarketPick markets={m} value={market} set={setMarket} own={c.dataset ? title(c.dataset) : undefined} /></label>{market && <label>Unité<select className="thin" value={tf} onChange={e => setTf(e.target.value)}>{['15m', '30m', '1h', '4h', '1d'].map(t => <option key={t}>{t}</option>)}</select></label>}</Group>
      <Group name="Recherche"><label>Style<select className="mid" value={style} onChange={e => setStyle(e.target.value)}>{Object.entries(STYLES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label><label>Nombre<select className="thin" value={count} onChange={e => setCount(+e.target.value)}>{[500, 1000, 2000, 5000].map(n => <option key={n}>{n}</option>)}</select></label></Group>
      <Group name="Lancer"><button className="primary big-go" disabled={job.busy || !rules || fit?.level === 'refuse' || (!!market && plan?.level === 'refuse') || !(market || c.dataset)} onClick={go}>{job.busy ? 'Calcul…' : 'Générer'}</button></Group></div>{tabs}
    <div className="sx-page p-prop">{left}<div className="work">{!job.busy && (market ? <Planned p={plan} daily={() => setTf('1d')} /> : <Fit c={c} fit={fit} take={() => {}} />)}
      {(was || job.busy) && <div className="work-bar"><b>{was?.account}</b>{!job.busy && r?.data ? <Prices d={r.data} /> : <span>{was?.market}</span>}<Old when={old && !job.busy}>Autre compte choisi : relance pour ses règles</Old>{!job.busy && r && <div className="chips"><button aria-pressed={!film} onClick={() => setFilm(false)}>Résultats</button><button aria-pressed={film} onClick={() => setFilm(true)}>Déroulé et journal</button></div>}</div>}
      {job.busy || (film && job.run) || (job.run && !r) ? <Console run={job.run} busy={job.busy} stages={STAGES} goal={was?.rules && { targets: was.rules.targets.length ? was.rules.targets : [.02], loss: was.rules.max_loss }} extra={[['Assez de trades', num(rates.filter(x => x >= 0).length, 0)], ['Mieux que pile ou face', luck == null ? '–' : num(rates.filter(x => x > luck).length, 0)], ['Meilleur taux, passé', best < 0 ? '–' : pct(best, 0)]]} />
      : !r ? <div className="how-gen"><h1>{`${count} stratégies, un compte ${a.firm}`}</h1><Path list={[
        { name: 'Assembler', pic: 'build', what: "Le moteur tire au hasard une entrée, de zéro à deux filtres, un stop et un objectif. Deux stratégies ne sont jamais les mêmes.", detail: ['Tendance, retournement ou cassure', 'Filtre de tendance, de force ou d\'heure', 'Stop de 1 à 4 ATR', 'Objectif de 1 à 3 fois le stop'] },
        { name: 'Jouer', pic: 'play', what: 'Chaque stratégie passe dans le moteur de backtest avec les frais.', detail: ['Spread, glissement, commission et nuits', 'Moins de 30 trades, écartée'] },
        { name: 'Appliquer les règles', pic: 'rules', what: 'Ses journées sont rejouées des centaines de fois sous les règles du compte, à plusieurs tailles de position.', detail: ['Sur les premiers 70% des jours'] },
        { name: 'Classer', pic: 'rank', what: 'Les meilleures sur ces jours sont gardées. À ce stade, une partie doit son rang à la chance.', detail: ['Rang donné par le passé seul', 'Taille de position choisie ici'] },
        { name: 'Juger', pic: 'seal', what: "Les derniers 30% des jours n'ont servi à aucun choix. C'est leur taux de réussite qui compte.", detail: ['Regardés une seule fois', 'Comparés au pile ou face'], tone: 'main' }]} /></div>
      : !r.rows.length ? <Empty>Aucune stratégie n'a fait assez de trades. Prends une unité plus petite.</Empty> : <div className="sx-page p-made">
        <Strip list={[[r.rules.targets.length ? 'Retenues, jamais vu' : 'Retraits, jamais vu', pct(r.top_unseen, 0)], ['Toutes les stratégies', pct(r.all_unseen, 0)], ['À pile ou face, sans frais', pct(r.luck, 0)], ['Retenues, sur le passé', pct(r.top_past, 0)], ['Testées', num(r.tested, 0)], ['Jours jamais vus', String(r.unseen_days)]]} />
        <Tile name="Stratégies retenues" area="ta" note={<button className="link" disabled={saved} onClick={() => api('/mine', { specs: r.rows.map(x => x.spec) }).then(loadKept).then(() => setSaved(true)).catch(c.fail)}>{saved ? 'Enregistrées dans Mes stratégies' : `Enregistrer les ${r.rows.length}`}</button>}><table><thead><tr><th>Stratégie</th><th className="n">Jamais vu</th><th className="n">Passé</th><th className="n" title="Chance d'atteindre le premier retrait, sur les jours jamais vus">Retrait</th><th className="n" title="Premier retrait moins le prix du compte, en moyenne sur les jours jamais vus">Gain moyen</th><th className="n" title="Risque par trade">Risque</th><th className="n">Trades</th><th className="go" /></tr></thead><tbody>{r.rows.map(x => <tr key={x.id} className="click" title="Ouvre la simulation détaillée de cette ligne" onClick={() => was && show(x, r.dataset, was)}><td className="named"><button className="link">{x.name.split(' · ').at(-1)}</button><small>{x.name.split(' · ').slice(0, -1).join(' · ')}</small></td><td className="n"><b>{pct(x.unseen, 0)}</b></td><td className="n muted">{pct(x.past, 0)}</td><td className="n">{pct(x.paid, 0)}</td><td className={'n ' + tone(x.expected)}>{was?.size ? money(x.expected * was.size, was.currency) : pct(x.expected, 2)}</td><td className="n">{num(x.risk * 100, 2)}%</td><td className="n">{x.trades}</td><td className="n">{test(x)}</td></tr>)}</tbody></table></Tile>
        <Tile name="Répartition des taux de réussite" area="hi" note="jours jamais vus"><Plot label="Répartition des taux de réussite" deps={[r]} read={(w, _, p) => { const i = Math.min(N - 1, Math.max(0, Math.floor(p.x / w * N))); return [`${Math.round(i / N * 100)}% ${tr('à')} ${Math.round((i + 1) / N * 100)}%`, `${r.spread[i]} ${tr('stratégies')}`] }}
          draw={(g, w, h, p) => { const H = h - 18, W = w / N; r.spread.forEach((v, i) => { g.globalAlpha = p && Math.floor(p.x / W) !== i ? .55 : 1; g.fillStyle = ink('--series'); const y = v / top * (H - 8); g.fillRect(i * W + 1, H - y, Math.max(1, W - 2), y) }); g.globalAlpha = 1; if (r.luck != null) { g.strokeStyle = ink('--strong'); g.setLineDash([4, 3]); g.beginPath(); g.moveTo(r.luck * w, 0); g.lineTo(r.luck * w, H); g.stroke(); g.setLineDash([]); g.fillStyle = ink('--mid'); g.textAlign = r.luck > .6 ? 'right' : 'left'; g.fillText(tr('pile ou face'), r.luck * w + (r.luck > .6 ? -6 : 6), 10) } g.strokeStyle = ink('--edge'); g.beginPath(); g.moveTo(0, H + .5); g.lineTo(w, H + .5); g.stroke(); g.fillStyle = ink('--soft'); for (const [t, x] of [['left', 0], ['center', .5], ['right', 1]] as const) { g.textAlign = t; g.fillText(`${x * 100}%`, x * w, h - 4) } }} />
          <p className="note">Triées sur le passé, jugées sur la suite. La taille des positions est choisie avant les jours jamais vus. Un challenge payé reste un pari.</p></Tile></div>}</div></div></>
}

type Life = { state: number; equity: number[] }
type Chal = { team?: Info; part: PartOf; by_part: Partial<Record<PartOf, { pass: number; days: number } | null>>; pass: number; error: number; daily_loss: number; total_loss: number; timeout: number; median_days: number | null; days_of_history: number; paths: number; phases: number[]; luck: number | null; paid: number; first_payout: number | null; cost: number; expected: number; limit: number; sample: Life[]; by_scale: { scale: number; pass: number; daily_loss: number; total_loss: number; paid: number; expected: number }[] }

/** The market and the strategy of the terminal, changed from here too. */
function Subject({ c }: { c: Ctx }) {
  const shelf = useStrategies(c.fail)
  return <Group name="Ma stratégie"><div className="lab">Marché<Place s={{ dataset: c.dataset, datasets: c.datasets, setDataset: c.openDataset }} /></div><label>Stratégie<Choice s={{ ...shelf, spec: c.spec, setSpec: c.setSpec }} /></label><Field label="Risque (%)" value={c.money.risk} by={100} step={.1} min={.0001} max={1} set={v => c.setMoney({ ...c.money, risk: v })} /></Group>
}

type Fate = [string, number, string]
/** One square per account out of a hundred; the largest remainders make the count exact. */
function Waffle({ parts }: { parts: Fate[] }) {
  const n = parts.map(p => Math.floor(p[1] * 100 + 1e-9)), order = parts.map((p, i) => [p[1] * 100 - n[i], i]).sort((a, b) => b[0] - a[0]); for (let k = 0, left = 100 - n.reduce((a, b) => a + b, 0); k < left && order.length; k++) n[order[k % order.length][1]]++
  return <div className="waffle" role="img" aria-label={parts.map(([k], i) => `${n[i]} ${tr(k)}`).join(', ')}>{parts.flatMap(([k, , col], i) => Array.from({ length: n[i] }, (_, j) => <i key={k + j} title={tr(k)} style={{ background: `var(${col})`, animationDelay: `${(n.slice(0, i).reduce((a, b) => a + b, 0) + j) * 6}ms` }} />))}</div>
}
const PARTS: [PartOf, string][] = [['past', 'Appris'], ['unseen', 'Jamais vu'], ['all', 'Les deux']]
function One({ c, a, rules, chooser, tabs, left, part, setPart, turn }: Part & { turn: number; part: PartOf; setPart: (p: PartOf) => void }) {
  const [out, setOut] = useState<{ r: Chal; rules: RulesOf; size: number; currency: string; key: string; team: boolean }>(), [busy, setBusy] = useState(false), it = subject(c), team = !!it?.team, unseen = it?.unseen ?? c.unseen, [openFor, setOpenFor] = useState(''), same = it?.key ?? '', reveal = !!it?.body.reveal || openFor === same, played: PartOf = !unseen ? 'all' : reveal ? part : 'past', key = JSON.stringify([same, rules, played])
  const fit = useFit(it?.datasets ?? [], a.id), ask = useRef(0), [bad, setBad] = useState('')
  // Only the last question may fill the screen: a slow portfolio never lands on the strategy, nor the other way round.
  const go = () => { if (!it || !rules) return; const n = ++ask.current; setBusy(true); setBad(''); api<Chal>(team ? '/challenge/team' : '/challenge', { ...(team ? it.body : question(c)!.body), reveal: reveal || !unseen, rules, part: played }).then(r => n === ask.current && setOut({ r, rules, size: a.size ?? 0, currency: a.currency, key, team })).catch(e => { if (n !== ask.current) return; if (team) { setOut(undefined); setBad((e as Error).message) } else c.fail(e) }).finally(() => n === ask.current && setBusy(false)) }
  const first = useRef(''), stamp = played + reveal + turn + (team ? same : ''); useEffect(() => { if (first.current !== stamp && it && rules) { first.current = stamp; go() } }, [same, rules, stamp])
  const sizes = out?.r.by_scale.map(x => x.scale === 1 ? { ...x, pass: out.r.pass, daily_loss: out.r.daily_loss, total_loss: out.r.total_loss, paid: out.r.paid, expected: out.r.expected } : x) ?? []
  const r = out?.team === team ? out.r : undefined, cash = (v: number | null | undefined) => v == null ? '–' : out?.size ? money(v * out.size, out.currency) : pct(v, 2)
  const parts0: Fate[] = r ? [['Réussite', r.pass, '--up'], ['Perte du jour', r.daily_loss, '--down'], ['Perte totale', r.total_loss, '--warn'], ['Temps écoulé', r.timeout, '--bench']] : [], parts = parts0.filter(p => p[1] > 0)
  return <><div className="sx-ribbon">{chooser}<Source c={c} />{!team && <Subject c={c} />}<Group name="Lancer"><button className="primary big-go" disabled={busy || !it || !rules} onClick={go}>{busy ? 'Simulation…' : 'Simuler'}</button></Group></div>{tabs}
    <div className="sx-page p-prop">{left}<div className="work"><Fit c={c} fit={fit} take={() => {}} />{!it && !r ? <Choose c={c} /> : !r || !out ? <Empty>{busy ? 'Simulation du challenge…' : bad ? <><span className="down">{bad}</span><button onClick={() => c.go('folio')}>Modifier le portefeuille</button></> : 'Lance la simulation. Il faut une stratégie avec au moins 30 jours de prix.'}</Empty> : <>
      <div className="work-bar"><b>{it?.name}</b><span>{it?.where}</span><Old when={out.key !== key && !busy} /><div className="chips parts"><span>Jours rejoués</span>{(unseen ? PARTS : PARTS.slice(2)).map(([k, l]) => { const shut = !reveal && k !== 'past' && unseen > 0; return <button key={k} aria-pressed={played === k} disabled={!shut && !r.by_part[k]} title={shut ? tr('Ouvre la période jamais vue. À faire une seule fois, quand la stratégie est définitive.') : undefined} onClick={() => { setPart(k); if (shut) { setOpenFor(same); it?.look() } }}>{unseen ? l : "Tout l'historique"} <b>{shut ? 'fermé' : pct(r.by_part[k]?.pass, 0)}</b></button> })}</div></div>
      <div className={'sx-page p-sim' + (r.team ? ' team' : '')}>
      <Strip list={[[out.rules.targets.length ? 'Challenge réussi' : 'Premier retrait obtenu', `${pct(r.pass)} ±${pct(r.error)}`], ['À pile ou face, sans frais', pct(r.luck, 0)], ['Jours pour y arriver, médiane', r.median_days == null ? '–' : num(r.median_days, 0)], ['Arrive au premier retrait', pct(r.paid)], ['Premier retrait moyen', cash(r.first_payout)], ['Coût moyen', cash(r.cost)], ['Gain moyen par compte', cash(r.expected), r.expected]]} />
      <Tile name="Comptes simulés" area="fa" note={`${r.sample.length} ${tr('premiers comptes, jour par jour')}`}><Accounts paths={r.sample} rules={out.rules} /></Tile>{r.team && <Members t={r.team} pass={r.by_part.past?.pass ?? r.pass} />}
      <Sizes rows={sizes} cash={cash} />
      <Tile name="Sur 100 comptes comme celui-ci" area="no" cls="pad"><div className="fate"><Waffle parts={parts} /><div><ul className="keys">{parts.map(([k, v, col]) => <li key={k}><i style={{ background: `var(${col})` }} /><span>{k}</span> <b>{pct(v)}</b></li>)}</ul>
        <div className="funnel">{[[tr('Départ'), 1] as const, ...r.phases.map((v, i) => [r.phases.length > 1 ? `${tr('Phase')} ${i + 1} ${tr('réussie')}` : tr('Challenge réussi'), v] as const), [tr('Premier retrait'), r.paid] as const].map(([l, v]) => <div key={l}><span>{l}</span><div><i style={{ width: `${Math.max(.5, v * 100)}%` }} /></div><b>{num(v * 100, v < .1 && v > 0 ? 1 : 0)}</b></div>)}</div></div></div>
        <p className="muted small">{`${num(r.paths, 0)} ${tr('comptes, joués avec les jours de la stratégie tirés au sort par blocs de cinq. Les jours se comptent en heure UTC. Compté : le pire point de chaque bougie, le prix du compte et le premier retrait. Pas compté : les retraits suivants, les règles sur les annonces et les week-ends.')}`}</p></Tile></div></>}</div></div></>
}

type Every = { id: string; scale: number; pass: number; paid: number; luck: number | null; cost: number | null; expected: number | null }
type Col = [string, (a: Account, e?: Every) => string | number | null | undefined, (a: Account, e?: Every) => React.ReactNode, boolean?]
const COLS: Col[] = [['Prop firm', a => a.firm, a => <b>{a.firm}</b>], ['Programme', a => a.program, a => a.program], ['Tailles', a => a.size, a => num(a.size, 0)], ['Objectif', a => a.targets.reduce<number>((s, t) => s + (t ?? 0), 0), a => phases(a), true], ['Perte max', a => a.max_loss, a => pct(a.max_loss, 1), true], ['Type', a => a.drawdown, a => a.drawdown ? tr(DRAW[a.drawdown]) : '?'],
  ['Perte du jour', a => a.daily_loss, a => a.daily_loss ? pct(a.daily_loss, 1) : '–', true], ['Un jour au plus', a => a.consistency, a => a.consistency ? pct(a.consistency, 0) : '–', true], ['Prix', a => a.price, a => a.price == null ? '?' : `${money(a.price, a.currency)}${a.monthly ? `/${tr("mois") === 'mois' ? 'mois' : 'month'}` : ''}`, true], ['Ta part', a => a.share, a => pct(a.share, 0), true], ['Robots', a => a.algos, a => <span className={ROBOT[a.algos][1]}>{tr(ROBOT[a.algos][0])}</span>]]
const DONE: Col[] = [['Réussite', (_, e) => e?.pass, (_, e) => <b>{pct(e?.pass, 0)}</b>, true], ['Pile ou face', (_, e) => e?.luck, (_, e) => pct(e?.luck, 0), true], ['Premier retrait', (_, e) => e?.paid, (_, e) => pct(e?.paid, 0), true], ['Taille', (_, e) => e?.scale, (_, e) => e ? `×${e.scale}` : '–', true], ['Coût moyen', (_, e) => e?.cost, (a, e) => money(e?.cost, a.currency), true], ['Gain moyen par compte', (_, e) => e?.expected, (a, e) => <span className={tone(e?.expected)}>{money(e?.expected, a.currency)}</span>, true]]

function All({ c, book, a: on, pick, tabs, left }: { c: Ctx; book: Book; a: Account; pick: (a?: Account) => void; tabs: React.ReactNode; left: React.ReactNode }) {
  const [kind, setKind] = useState(''), [firm, setFirm] = useState(''), [size, setSize] = useState(''), [algo, setAlgo] = useState(false), [sort, setBy] = useState(-1), [down, setDown] = useState(true)
  const job = useJob<{ rows: Every[]; data?: Used; suits?: Record<string, { level: string; say: string }> }>('firms', c.fail), body = question(c)?.body ?? {}, done = useMemo(() => new Map(job.result?.rows.map(x => [x.id, x])), [job.result]), cols = done.size ? [...COLS.slice(0, 3), ...DONE, ...COLS.slice(3)] : COLS
  const by = sort < 0 && done.size ? 3 : sort // tested accounts: the best rate comes first
  const firms = useMemo(() => [...new Set(book.accounts.filter(x => !kind || x.kind === kind).map(x => x.firm))], [book, kind]), sizes = useMemo(() => [...new Set(book.accounts.map(x => x.size ?? 0))].filter(Boolean).sort((a, b) => a - b), [book])
  const rows = useMemo(() => { const l = book.accounts.filter(a => (!kind || a.kind === kind) && (!firm || a.firm === firm) && (!size || a.size === +size) && (!algo || a.algos === 'AUTORISE' || a.algos === 'CONDITIONS')), k = by < 0 ? undefined : cols[by]?.[1]; return k ? l.sort((x, y) => { const p = k(x, done.get(x.id)), q = k(y, done.get(y.id)); return p == null ? 1 : q == null ? -1 : (p < q ? -1 : p > q ? 1 : 0) * (down ? -1 : 1) }) : l }, [book, kind, firm, size, algo, by, down, done])
  // One line per programme: the same rules in several sizes are one offer, not five.
  const offers = useMemo(() => { const m = new Map<string, Account[]>(); for (const x of rows) { const k = JSON.stringify([x.firm, x.program, x.targets, x.max_loss, x.drawdown, x.daily_loss, x.consistency, x.share, x.algos]); m.set(k, [...m.get(k) ?? [], x]) } return [...m.values()] }, [rows])
  const plain = by < 0, start = () => { setBy(3); setDown(true); job.start('/jobs/firms', body) }
  return <><div className="sx-ribbon"><Group name="Filtres"><label>Type<select className="mid" value={kind} onChange={e => { setKind(e.target.value); setFirm('') }}><option value="">Tous</option>{Object.entries(KINDS).map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label><label>Prop firm<select value={firm} onChange={e => setFirm(e.target.value)}><option value="">Toutes</option>{firms.map(f => <option key={f}>{f}</option>)}</select></label><label>Taille<select className="mid" value={size} onChange={e => setSize(e.target.value)}><option value="">Toutes</option>{sizes.map(s => <option key={s} value={s}>{num(s, 0)}</option>)}</select></label><label className="check"><input type="checkbox" checked={algo} onChange={e => setAlgo(e.target.checked)} />Robots acceptés</label></Group>
      <Subject c={c} /><Group name="Lancer"><button className="primary big-go" disabled={job.busy || !c.spec} onClick={start}>{job.busy ? `${tr('Test…')} ${pct(job.share, 0)}` : 'Tester ma stratégie partout'}</button></Group></div>{tabs}
    <div className="sx-page p-prop">{left}<div className="work">{done.size > 0 && !job.busy && !job.same(body) && <div className="work-bar"><span>{`${job.asked?.spec?.name}, ${title(job.asked?.dataset ?? '')}`}</span><Old when /></div>}
      {job.busy && <div className="progress"><i style={{ width: `${job.share * 100}%` }} /></div>}
      {!job.busy && job.result?.data && <div className="used-list"><Prices d={job.result.data} /></div>}
      {!job.busy && Object.entries(job.result?.suits ?? {}).filter(([k, v]) => v.level !== 'ok' && (!kind || k === kind)).map(([k, v]) => <div key={k} className={'fit ' + v.level}><b>{KINDS[k as keyof typeof KINDS] ?? k}</b><span>{v.say}</span></div>)}
      <section className="sx-tile grow"><div className="st-in"><table className={'firms' + (plain ? ' by-firm' : '')}><thead><tr>{cols.map(([l, , , n], i) => <th key={l} className={n ? 'n' : ''} aria-sort={by === i ? down ? 'descending' : 'ascending' : undefined}><button onClick={() => { if (by === i) setDown(!down); else { setBy(i); setDown(!!n) } }}>{l}{by === i ? down ? ' ↓' : ' ↑' : ''}</button></th>)}</tr></thead>
        <tbody>{offers.map((l, i) => { const a = l.find(x => x.id === on.id) ?? l[0], first = plain && offers[i - 1]?.[0].firm !== a.firm, same = offers.filter(o => o[0].firm === a.firm), low = Math.min(...same.flat().map(x => x.price ?? Infinity))
          return <Fragment key={l[0].id}>{first && <tr className="firm-head"><th colSpan={cols.length}><b>{a.firm}</b><span>{`${same.length} ${tr(same.length > 1 ? 'programmes' : 'programme')}`}</span><span>{KINDS[a.kind]}</span>{low < Infinity && <span>{`${tr('dès')} ${money(low, a.currency)}`}</span>}</th></tr>}
            <tr className={'click' + (a.id === on.id ? ' on' : '')} onClick={() => pick(a)}>{cols.map(([name, , show, n], k) => <td key={name} className={n && k !== 2 ? 'n' : ''}>{k === 0 && plain ? null : k === 2 ? <span className="sizes-of">{[...l].sort((x, y) => (x.size ?? 0) - (y.size ?? 0)).map(x => <button key={x.id} aria-pressed={x.id === a.id} title={`${money(x.size, x.currency)}, ${money(x.price, x.currency)}`} onClick={e => { e.stopPropagation(); pick(x) }}>{x.size ? x.size >= 1e6 ? `${x.size / 1e6}M` : `${x.size / 1e3}k` : '?'}</button>)}</span> : show(a, done.get(a.id))}</td>)}</tr></Fragment> })}</tbody></table></div></section>
      <p className="note">{done.size ? 'Pour chaque compte, la taille de position qui réussit le plus souvent. Gain moyen par compte : premier retrait moins le coût du compte. Les comptes aux règles incomplètes restent vides.' : `${tr('Un point d\'interrogation : la firme ne le publie pas. Règles relevées le')} ${new Date(book.checked_on).toLocaleDateString(lang === 'fr' ? 'fr-FR' : 'en-GB')}.`}</p></div></div></>
}

/** The first simulated accounts, day by day, until they pass or fail. */
function Accounts({ paths, rules }: { paths: Life[]; rules: RulesOf }) {
  const goal = rules.targets.length ? Math.max(...rules.targets) : .05
  const levels = useMemo(() => [...[...new Set(rules.targets)].map((t, i) => [1 + t, '--up', rules.targets.length > 1 && new Set(rules.targets).size > 1 ? `${tr('objectif')} ${i + 1}` : tr('objectif')] as const), [1, '--soft', tr('départ')] as const, [1 - rules.max_loss, '--down', tr(rules.drawdown !== 'static' ? 'perte (départ)' : 'perte max')] as const], [rules])
  const ref = useCanvas((c, w, h) => {
    const hi = 1 + goal * 1.35, lo = 1 - rules.max_loss * 1.25, W = w - 96, H = h - 18, ends = paths.map(p => p.equity.length - 1).sort((a, b) => a - b), last = Math.max(2, ends[Math.floor(.95 * (ends.length - 1))] ?? 2), x = (i: number) => Math.min(W, i / last * W), y = (v: number) => (hi - v) / (hi - lo) * H
    c.font = `11.5px ${ink('--num')}`; c.textBaseline = 'middle'; c.save(); c.beginPath(); c.rect(0, 0, W + 3, H); c.clip()
    for (const p of paths) { const end = p.equity.length - 1; c.strokeStyle = c.fillStyle = ink(p.state === 4 ? '--up' : p.state === 3 ? '--bench' : '--down'); c.globalAlpha = .32; c.beginPath(); p.equity.forEach((v, i) => c.lineTo(i / last * W, y(v))); c.stroke(); c.globalAlpha = 1; c.beginPath(); c.arc(x(end), y(p.equity[end]), 2.4, 0, 7); c.fill() }
    c.restore()
    for (const [v, col, text] of levels) { c.strokeStyle = c.fillStyle = ink(col); c.setLineDash([5, 4]); c.beginPath(); c.moveTo(0, y(v)); c.lineTo(W, y(v)); c.stroke(); c.setLineDash([]); c.fillText(text, W + 8, y(v)) }
    c.fillStyle = ink('--soft'); c.fillText(tr('jour 0'), 0, h - 7); c.textAlign = 'right'; c.fillText(`${tr('jour')} ${last}`, W, h - 7); c.textAlign = 'left'
  }, [paths, rules])
  return <div className="bt-plot" role="img" aria-label={tr('Comptes simulés')}><canvas ref={ref} /></div>
}
