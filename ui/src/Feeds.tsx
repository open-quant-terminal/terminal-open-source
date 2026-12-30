import { ChevronDown, Lock, Plug, Radio, Search } from 'lucide-react'
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { createPortal } from 'react-dom'
import { api, num, type Connector } from './api'
import { NAMES } from './Connect'
import { asset, full, LABELS, title, TITLES } from './Kit'
import { tr } from './lang'

/** A stored series: where it comes from, how long it is, and what it can serve for. */
export type Feed = { name: string; title?: string | null; connector: string; source: string; venue: string; symbol: string; label: string | null; kind: string; tf: string; bars: number; start: string; end: string; use: 'test' | 'both' | 'live'; forced: boolean; live: boolean; more: boolean }
type Shelf = { feeds: Feed[]; futures: boolean }
let shelf: Shelf | undefined, asked = ''
const ears = new Set<() => void>(), listen = (f: () => void) => { ears.add(f); return () => { ears.delete(f) } }
export const loadFeeds = () => api<Shelf>('/feeds').then(x => { shelf = x; for (const f of x.feeds) if (f.title) TITLES[f.name] = f.title; ears.forEach(f => f()) })
/** Set by the terminal: opens a market that was just downloaded. */
export const opener: { open: (name?: string) => Promise<void>; connect: (id: string) => void; source: string } = { open: async () => {}, connect: () => {}, source: '' }
export function useFeeds(datasets: string[]) {
  const key = datasets.join()
  useEffect(() => { if (asked !== key) { asked = key; loadFeeds().catch(() => { asked = '' }) } }, [key])
  return useSyncExternalStore(listen, () => shelf)
}
export const liveOnly = (f?: Feed) => f?.use === 'live'

const KINDS: Record<string, string> = { crypto: 'Crypto', indices: 'Indices', forex: 'Forex', metals: 'Métaux', energy: 'Énergie', stocks: 'Actions', futures: 'Futures', rates: 'Taux', other: 'Autre' }
const TFS = ['1m', '5m', '15m', '30m', '1h', '4h', '1d']
const SORTS = { name: 'Nom', long: 'Plus long historique', fresh: 'Prix les plus récents' } as const
const days = (f: Feed) => (Date.parse(f.end) - Date.parse(f.start)) / 864e5
export const span = (d: number) => d >= 730 ? `${(d / 365.25).toFixed(1)} ${tr('ans')}` : d >= 60 ? `${Math.round(d / 30.44)} ${tr('mois')}` : `${Math.max(1, Math.round(d))} ${tr('jours')}`
const plain = (f: Feed) => f.label ? tr(f.label) : f.connector === 'crypto' || f.connector === 'lse' ? f.symbol.split(':')[1] ?? f.symbol : asset(f.name).label
const from = (f: Feed) => f.venue || (NAMES[f.connector] ?? f.source)

/** Series side by side with their source: free ones first, then the accounts of the user, then files. */
const ORDER = ['binancearchive', 'crypto', 'hyperliquid', 'dukascopy', 'yahoo']
export function bySource(datasets: string[], feeds?: Feed[]): [string, string[]][] {
  const out = new Map<string, { rank: number; names: string[] }>()
  for (const d of datasets) {
    const f = feeds?.find(x => x.name === d), id = f?.connector ?? asset(d).from, raw = f ? from(f) : id, k = raw.charAt(0).toUpperCase() + raw.slice(1), at = ORDER.indexOf(id)
    const g = out.get(k) ?? { rank: id === 'demo' ? 99 : at < 0 ? 50 : at, names: [] }; g.names.push(d); out.set(k, g)
  }
  const by = (a: string, b: string) => asset(a).label.localeCompare(asset(b).label) || TFS.indexOf(asset(a).tf) - TFS.indexOf(asset(b).tf)
  return [...out].sort((a, b) => a[1].rank - b[1].rank || a[0].localeCompare(b[0])).map(([k, g]) => [k, g.names.sort(by)])
}
/** The choices of a plain list of markets, one group for each source. */
export function Markets({ datasets }: { datasets: string[] }) {
  const s = useFeeds(datasets)
  return <>{bySource(datasets, s?.feeds).map(([k, l]) => <optgroup key={k} label={tr(k)}>{l.map(d => <option key={d} value={d}>{title(d)}</option>)}</optgroup>)}</>
}

/** Button with the market in use; opens the list of every feed on hand, to search, filter and sort. */
export function FeedPicker({ value, set, datasets, any }: { value: string; set: (d: string) => void; datasets: string[]; any?: boolean }) {
  const s = useFeeds(datasets), [open, setOpen] = useState(false), button = useRef<HTMLButtonElement>(null), on = s?.feeds.find(f => f.name === value)
  return <><button ref={button} className="feed-open" aria-haspopup="dialog" aria-expanded={open} aria-label="Marché" title={value ? full(value) : undefined} onClick={() => setOpen(!open)}>
      {on ? <><b>{plain(on)}</b><i>{on.tf}</i><span>{from(on)}</span></> : <b>{value ? full(value) : 'Choisir un marché'}</b>}<ChevronDown size={13} /></button>
    {open && <Panel at={button.current!} feeds={s?.feeds} value={value} any={any} pick={d => { set(d); setOpen(false) }} close={() => { setOpen(false); button.current?.focus() }} />}</>
}

type Row = { id: string; label: string; name: string; kind: string; from: string }
type Shelves = { id: string; label: string; size: number | null; open: boolean }[]
const PAGE = 100, OUTSIDE = new Set(['metatrader', 'ib'])   // ready without a key, but only once their own program runs
const nameOf = (id: string, cons: Connector[]) => NAMES[id] ?? cons.find(c => c.id === id)?.label ?? (id === 'csv' ? 'Fichiers importés' : id)

function Chips({ list, on, set, say = x => x }: { list: string[]; on: string; set: (v: string) => void; say?: (v: string) => string }) {
  return list.length > 1 ? <div className="chips">{list.map(k => <button key={k} aria-pressed={on === k} onClick={() => set(on === k ? '' : k)}>{say(k)}</button>)}</div> : null
}

/** Sources on the left; on the right, what is stored from the chosen one, then what it can still give. */
function Panel({ at, feeds, value, any, pick, close }: { at: HTMLElement; feeds?: Feed[]; value: string; any?: boolean; pick: (d: string) => void; close: () => void }) {
  const [cons, setCons] = useState<Connector[]>([]), [source, setSource] = useState(''), [q, setQ] = useState(''), [kind, setKind] = useState(''), [tf, setTf] = useState(''), [sort, setSort] = useState<keyof typeof SORTS>('name'), [bad, setBad] = useState(''), [row, setRow] = useState(0)
  const box = useRef<HTMLDivElement>(null), r = at.getBoundingClientRect(), wide = Math.min(1020, innerWidth - 16), left = Math.max(8, Math.min(r.left, innerWidth - wide - 8)), all = feeds ?? []
  useEffect(() => {
    api<Connector[]>('/connectors').then(setCons).catch(e => setBad(e.message))
    const out = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node) && !at.contains(e.target as Node)) close() }
    addEventListener('pointerdown', out); return () => removeEventListener('pointerdown', out)
  }, [])
  const held = (id: string) => all.filter(f => f.connector === id).length
  const mine = [...cons.filter(c => held(c.id) || c.ready && !OUTSIDE.has(c.id) && c.id !== 'demo').map(c => c.id), ...new Set(all.map(f => f.connector).filter(id => !cons.some(c => c.id === id)))]
  const others = cons.filter(c => !mine.includes(c.id) && c.id !== 'demo'), con = cons.find(c => c.id === source)
  const part = source ? all.filter(f => f.connector === source) : all, has = <T,>(f: (x: Feed) => T) => [...new Set(part.map(f))], longest = Math.max(1, ...all.map(days))
  const list = useMemo(() => {
    const words = q.toLowerCase().split(/\s+/).filter(Boolean)
    const l = part.filter(f => (!kind || f.kind === kind) && (!tf || f.tf === tf) && words.every(w => `${plain(f)} ${f.symbol} ${f.tf} ${from(f)} ${tr(KINDS[f.kind] ?? '')}`.toLowerCase().includes(w)))
    const by = { name: (a: Feed, b: Feed) => plain(a).localeCompare(plain(b)) || TFS.indexOf(a.tf) - TFS.indexOf(b.tf), long: (a: Feed, b: Feed) => days(b) - days(a), fresh: (a: Feed, b: Feed) => b.end.localeCompare(a.end) }[sort]
    const rank = new Map(bySource(l.map(f => f.name), l).flatMap(([, names], i) => names.map(n => [n, i])))
    return l.sort((a, b) => (source ? 0 : rank.get(a.name)! - rank.get(b.name)!) || (any ? 0 : +liveOnly(a) - +liveOnly(b)) || by(a, b))
  }, [feeds, q, kind, tf, source, sort])
  const free = list.filter(f => any || !liveOnly(f))
  const choose = (id: string) => { setSource(id); setKind(''); setTf(''); setQ(''); setBad(''); setRow(0); box.current?.querySelector('input')?.focus() }
  const use = (f: Feed) => api(`/datasets/${encodeURIComponent(f.name)}/use`, { use: f.use === 'live' ? 'both' : 'live' }).then(loadFeeds).catch(e => setBad(e.message))
  const press = (e: React.KeyboardEvent) => {
    if (e.key === 'Escape') { e.stopPropagation(); close(); return }
    const field = (e.target as HTMLElement).tagName === 'INPUT'
    if (!field) return
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); const k = Math.max(0, Math.min(free.length - 1, row + (e.key === 'ArrowDown' ? 1 : -1))); setRow(k); box.current?.querySelectorAll('.feed-row.free')[k]?.scrollIntoView({ block: 'nearest' }) }
    if (e.key === 'Enter' && free[row]) pick(free[row].name)
  }
  const more = !!con && con.id !== 'demo'
  return createPortal(<div ref={box} className="feeds" role="dialog" aria-label={tr('Choisir un marché')} style={{ left, width: wide, top: Math.min(r.bottom + 5, Math.max(8, innerHeight - 440)), height: Math.min(680, Math.max(420, innerHeight - r.bottom - 20)) }} onKeyDown={press}>
    <nav className="feed-sources" aria-label="Sources"><h3>Tes sources</h3>
      <button aria-pressed={!source} onClick={() => choose('')}><b>Toutes</b><small>{num(all.length, 0)}</small></button>
      {mine.map(id => <button key={id} aria-pressed={source === id} onClick={() => choose(id)}><i className="lamp live" /><b>{nameOf(id, cons)}</b><small>{held(id) || ''}</small></button>)}
      {others.length > 0 && <><h3>À connecter</h3>{others.map(c => <button key={c.id} className="off" title={tr('Connecter')} onClick={() => { close(); opener.connect(c.id) }}><i className="lamp" /><b>{nameOf(c.id, cons)}</b><Plug size={12} /></button>)}</>}</nav>
    <div className="feed-main"><div className="feed-tools"><label className="feed-search"><Search size={14} /><input autoFocus type="search" aria-label="Chercher un marché" placeholder={source ? `${tr('Chercher dans')} ${tr(nameOf(source, cons))}` : 'Marché, plateforme, unité…'} value={q} onChange={e => { setQ(e.target.value); setRow(0) }} /></label>
        <label>Trier par<select value={sort} onChange={e => setSort(e.target.value as typeof sort)}>{Object.entries(SORTS).map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label></div>
      {(has(f => f.kind).length > 1 || has(f => f.tf).length > 1) && <div className="feed-filters"><Chips list={has(f => f.kind)} on={kind} set={v => { setKind(v); setRow(0) }} say={k => KINDS[k] ?? k} /><Chips list={TFS.filter(t => part.some(f => f.tf === t))} on={tf} set={v => { setTf(v); setRow(0) }} /></div>}
      {bad && <p className="note down">{bad}</p>}
      <div className="feed-list">{!feeds ? <div className="empty">Lecture des flux…</div> : <>{more && <h3>Déjà chargés</h3>}
        {!list.length && (more ? <p className="feed-none">{part.length ? 'Aucun marché chargé ne correspond.' : 'Rien de chargé depuis cette source.'}</p> : <div className="empty">Aucun marché chargé ne correspond. Choisis une source à gauche pour le chercher chez elle.</div>)}
        {list.map((f, i) => { const off = !any && liveOnly(f), first = !!source && off && !(list[i - 1] && liveOnly(list[i - 1])), head = !source && (!list[i - 1] || from(list[i - 1]) !== from(f))
          return <div key={f.name}>{head && <h3 className="feed-head">{from(f).charAt(0).toUpperCase() + from(f).slice(1)}<small>{num(list.filter(x => from(x) === from(f)).length, 0)}</small></h3>}{first && <h3>Réservés au direct</h3>}<div className={'feed-row' + (off ? '' : ' free') + (f.name === value ? ' on' : '') + (!off && free[row] === f ? ' at' : '')}>
            <button className="feed-pick" disabled={off} onClick={() => pick(f.name)}><span><b>{plain(f)}</b>{plain(f) !== f.symbol && f.connector !== 'crypto' && f.connector !== 'lse' && <small>{f.symbol}</small>}</span><i>{f.tf}</i><span className="feed-from">{from(f)}</span>
              <span className="feed-long"><i><u style={{ width: `${Math.max(3, Math.sqrt(days(f) / longest) * 100)}%` }} /></i><span>{span(days(f))}</span><small>{`${num(f.bars, 0)} ${tr('bougies')}`}</small></span></button>
            {f.live ? f.forced ? <em title="Cette source ne publie que ses dernières bougies : trop peu pour un backtest."><Lock size={12} />peu d'historique</em> : <button className="feed-use" aria-pressed={f.use === 'live'} title={f.use === 'live' ? 'Rendre au backtest' : 'Réserver au direct'} onClick={() => use(f)}><Radio size={13} />{f.use === 'live' ? 'direct seulement' : 'backtest et direct'}</button> : <em>backtest</em>}</div></div> })}</>}
        {more && <Offer key={con.id} con={con} q={q} feeds={part} any={any} pick={pick} />}</div></div></div>, document.body)
}

/** What the source can still give: its whole catalogue when it publishes one, else its usual markets or any symbol typed. */
function Offer({ con, q, feeds, any, pick }: { con: Connector; q: string; feeds: Feed[]; any?: boolean; pick: (d: string) => void }) {
  const [rows, setRows] = useState<Row[]>(), [total, setTotal] = useState<number | null>(null), [shelves, setShelves] = useState<Shelves>([]), [market, setMarket] = useState(''), [venues, setVenues] = useState<string[]>([]), [venue, setVenue] = useState('binance')
  const [tf, setTf] = useState('1h'), [bars, setBars] = useState(5000), [busy, setBusy] = useState(''), [bad, setBad] = useState(''), [turn, setTurn] = useState(0), asked = useRef(''), alive = useRef(true), word = q.trim(), crypto = con.id === 'crypto'
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  useEffect(() => {
    if (con.catalogue) api<{ markets: Shelves }>(`/catalogue/${con.id}?markets=true`).then(r => setShelves(r.markets)).catch(e => setBad(e.message))
    if (crypto) api<{ checked: string[] }>('/venues').then(r => setVenues(r.checked)).catch(e => setBad(e.message))
  }, [turn])
  const ask = (offset: number) => api<{ total: number | null; symbols: { id: string; label: string; name: string; market: string; from: string }[] }>(`/catalogue/${con.id}?market=${encodeURIComponent(market)}&q=${encodeURIComponent(word)}&offset=${offset}&limit=${PAGE}`)
    .then(r => ({ total: r.total, rows: r.symbols.map(s => ({ id: s.id, label: s.label, name: s.name, kind: s.market, from: s.from })) }))
  const pairs = () => api<{ pairs: string[] }>(`/venues/${venue}?q=${encodeURIComponent(word)}`).then(r => ({ total: null, rows: r.pairs.map(p => ({ id: `${venue}:${p}`, label: p, name: '', kind: '', from: '' })) }))
  useEffect(() => {
    if (!con.catalogue && !crypto) {
      const known = con.popular.map(p => ({ id: p, label: LABELS[p] ? tr(LABELS[p]) : p, name: LABELS[p] ? p : '', kind: '', from: '' })).filter(p => `${p.label} ${p.id}`.toLowerCase().includes(word.toLowerCase()))
      setRows(word && !con.popular.some(p => p.toLowerCase() === word.toLowerCase()) ? [...known, { id: word, label: word, name: tr('symbole tapé'), kind: '', from: '' }] : known)
      return
    }
    const key = asked.current = `${market}|${venue}|${word}`
    setRows(undefined); setBad('')
    const t = setTimeout(() => (crypto ? pairs() : ask(0)).then(r => { if (asked.current === key) { setRows(r.rows); setTotal(r.total) } }).catch(e => { if (asked.current === key) { setRows([]); setBad(e.message) } }), 300)
    return () => clearTimeout(t)
  }, [word, market, venue, turn])
  const next = () => { const key = asked.current; setBusy('more'); ask(rows!.length).then(r => { if (asked.current === key) setRows([...rows!, ...r.rows]) }).catch(e => setBad(e.message)).finally(() => setBusy('')) }
  const load = async (id: string) => {
    setBusy(id); setBad('')
    try {
      const r = await api<{ name: string }>('/datasets/fetch', { connector: con.id, symbol: id, tf, bars })
      await loadFeeds()
      if (alive.current) { await opener.open(r.name); pick(r.name) } else await opener.open()   // closed meanwhile: keep the market on screen
    } catch (e) { setBad((e as Error).message) } finally { setBusy('') }
  }
  const open = shelves.filter(s => s.open), shut = shelves.length - open.length, label = (k: string) => shelves.find(s => s.id === k)?.label ?? k
  return <section className="feed-offer"><h3><b>À charger</b>{total != null && <span>{`${num(total, 0)} ${tr(total > 1 ? 'marchés' : 'marché')}`}</span>}
      {crypto && <label>Plateforme<select value={venue} onChange={e => setVenue(e.target.value)}>{(venues.length ? venues : [venue]).map(v => <option key={v}>{v}</option>)}</select></label>}
      {open.length > 1 && <label>Famille<select value={market} onChange={e => setMarket(e.target.value)}><option value="">Toutes</option>{open.map(s => <option key={s.id} value={s.id}>{s.label}{s.size == null ? '' : ` (${num(s.size, 0)})`}</option>)}</select></label>}
      <label>Unité<select value={tf} onChange={e => setTf(e.target.value)}>{TFS.map(t => <option key={t}>{t}</option>)}</select></label>
      <label>Bougies<select value={bars} onChange={e => setBars(+e.target.value)}>{[5000, 20000, 50000].map(n => <option key={n} value={n}>{num(n, 0)}</option>)}</select></label></h3>
    {bad && <p className="note down">{bad} {!rows?.length && <button onClick={() => setTurn(turn + 1)}>Réessayer</button>}</p>}
    {!rows ? <p className="feed-none">Lecture des marchés…</p> : !rows.length ? !bad && <p className="feed-none">Aucun marché ne correspond. Essaie le code (XAU, EUR_USD) ou le nom anglais.</p> : rows.map(s => { const have = feeds.find(f => f.symbol === s.id && f.tf === tf && (any || !liveOnly(f)))
      return <div key={s.id} className="feed-add"><b>{s.label}</b><span>{s.name}</span><span>{s.kind && label(s.kind)}</span><small>{s.from && `${tr('prix dès')} ${s.from.slice(0, 4)}`}</small>
        {have ? <button onClick={() => pick(have.name)}>Choisir</button> : <button className="get" disabled={!!busy} onClick={() => load(s.id)}>{busy === s.id ? 'Chargement…' : 'Charger'}</button>}</div> })}
    {rows && total != null && rows.length > 0 && rows.length < total && <div className="lots-more"><span className="muted">{`${num(rows.length, 0)} ${tr('affichés sur')} ${num(total, 0)}`}</span><button disabled={!!busy} onClick={next}>{busy === 'more' ? 'Chargement…' : `Afficher ${PAGE} de plus`}</button></div>}
    {shut > 0 && <p className="feed-none">{`${shut} ${tr(shut > 1 ? 'familles hors de ton abonnement' : 'famille hors de ton abonnement')}`}</p>}</section>
}
