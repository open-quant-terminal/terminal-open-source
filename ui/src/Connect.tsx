import { loadFeeds, opener } from './Feeds'
import { Database, FileUp, LibraryBig, Lock } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api, day, num, type Connector, type Quality } from './api'
import type { Ctx } from './App'
import { Empty, Tile, title } from './Kit'
import { locale, tr } from './lang'
import { Library, Mine } from './Library'

export const NAMES: Record<string, string> = { binancearchive: 'Archive Binance', dukascopy: 'Dukascopy', yahoo: 'Yahoo Finance', demo: 'Démo', crypto: 'Plateformes crypto', oanda: 'OANDA (démo)', metatrader: 'MetaTrader 4 et 5' }
const NOTES: Record<string, string> = { demo: 'Prix inventés, pour essayer hors ligne', crypto: 'Coinbase, Hyperliquid, Binance, Kraken… sans compte', yahoo: 'Indices, actions, forex. Différé, usage personnel', hyperliquid: 'Perpétuels crypto, indices, or, pétrole', dukascopy: 'Forex et métaux depuis 2003, indices, actions', binancearchive: 'Crypto en minutes depuis 2017', metatrader: 'Tous les brokers et prop firms sur MetaTrader', ctrader: 'Tous les brokers cTrader', tradelocker: 'Prop firms et brokers TradeLocker', capital: 'CFD, compte gratuit', ig: 'CFD, 10 000 bougies par semaine', oanda: 'Forex, indices, métaux, compte de démonstration',
  topstep: 'Comptes Topstep, API ProjectX', tradovate: 'Demande leur accès API payant', rithmic: 'Apex, Bulenox, Earn2Trade, Tradeify…', ib: 'TWS ou IB Gateway ouvert sur cet ordinateur', databento: 'Futures CME, facturé au volume lu', lse: 'Avec ta propre clé', alpaca: 'Actions américaines, compte gratuit', twelvedata: 'Actions, forex, crypto, clé gratuite', massive: 'Actions, forex, crypto, indices', tiingo: 'Actions, forex, crypto, clé gratuite', eodhd: 'Actions du monde, forex, indices', alphavantage: 'Actions américaines, clé gratuite' }
const KEYS: Record<string, string> = { LSE_API_KEY: 'Clé London Strategic Edge', ALPACA_KEY_ID: 'Identifiant de clé (compte paper)', ALPACA_SECRET_KEY: 'Clé secrète (compte paper)', OANDA_TOKEN: 'Jeton (compte practice)', OANDA_ACCOUNT: 'Numéro de compte', FRED_API_KEY: 'Clé FRED',
  CTRADER_CLIENT_ID: "Identifiant de l'application", CTRADER_CLIENT_SECRET: "Secret de l'application", CTRADER_ACCESS_TOKEN: "Jeton d'accès", CTRADER_ACCOUNT_ID: 'Numéro de compte', TRADELOCKER_EMAIL: 'E-mail', TRADELOCKER_PASSWORD: 'Mot de passe', TRADELOCKER_SERVER: 'Serveur', CAPITAL_API_KEY: 'Clé API', CAPITAL_LOGIN: 'E-mail du compte', CAPITAL_PASSWORD: 'Mot de passe de la clé',
  IG_API_KEY: 'Clé API', IG_LOGIN: 'Identifiant', IG_PASSWORD: 'Mot de passe', TOPSTEPX_USER: "Nom d'utilisateur", TOPSTEPX_API_KEY: 'Clé API', TRADOVATE_USER: "Nom d'utilisateur", TRADOVATE_PASSWORD: 'Mot de passe', TRADOVATE_CID: "Numéro d'application (cid)", TRADOVATE_SECRET: "Secret de l'application", RITHMIC_USER: 'Identifiant Rithmic', RITHMIC_PASSWORD: 'Mot de passe', RITHMIC_SYSTEM: 'Ta prop firm (système Rithmic)',
  DATABENTO_API_KEY: 'Clé API', TWELVEDATA_API_KEY: 'Clé API', MASSIVE_API_KEY: 'Clé API', TIINGO_API_KEY: 'Clé API', EODHD_API_KEY: 'Clé API', ALPHAVANTAGE_API_KEY: 'Clé API' }
const PLAIN = new Set(['TRADELOCKER_EMAIL', 'TRADELOCKER_SERVER', 'CAPITAL_LOGIN', 'IG_LOGIN', 'TOPSTEPX_USER', 'TRADOVATE_USER', 'TRADOVATE_CID', 'RITHMIC_USER', 'OANDA_ACCOUNT', 'CTRADER_ACCOUNT_ID', 'ALPACA_KEY_ID', 'CTRADER_CLIENT_ID'])
const GROUPS = [['free', 'Sans compte'], ['cfd', 'Broker CFD et prop firm'], ['futures', 'Futures et prop firm'], ['data', 'Fournisseurs de données']] as const

function KeyField({ name, set, done, fail, choices }: { name: string; set: boolean; done: () => void; fail: (e: unknown) => void; choices?: string[] }) {
  const [v, setV] = useState('')
  const input = { value: v, placeholder: set ? tr('enregistré') : '', onChange: (e: { target: { value: string } }) => setV(e.target.value) }
  return <form className="key" onSubmit={e => { e.preventDefault(); api('/keys', { name, value: v }).then(() => { setV(''); done() }).catch(fail) }}>
    <label>{KEYS[name] ?? name}{choices?.length ? <select {...input}><option value="">{set ? 'enregistré' : 'Choisir'}</option>{choices.map(x => <option key={x}>{x}</option>)}</select> : <input type={PLAIN.has(name) ? 'text' : 'password'} autoComplete="off" {...input} />}</label><button disabled={!v && !set}>{!v && set ? 'Effacer' : 'Enregistrer'}</button></form>
}

function Exchange({ symbol, set, fail }: { symbol: string; set: (s: string) => void; fail: (e: unknown) => void }) {
  const cut = symbol.indexOf(':'), venue = symbol.slice(0, cut), pair = symbol.slice(cut + 1)
  const [all, setAll] = useState<{ checked: string[]; others: string[] }>(), [q, setQ] = useState(''), [pairs, setPairs] = useState<string[]>(), [busy, setBusy] = useState(false)
  useEffect(() => { api<typeof all>('/venues').then(setAll).catch(fail) }, [])
  useEffect(() => {
    let on = true
    setBusy(true)
    const t = setTimeout(() => api<{ pairs: string[] }>(`/venues/${venue}?q=${encodeURIComponent(q)}`).then(r => on && setPairs(r.pairs)).catch(e => { if (on) { setPairs([]); fail(e) } }).finally(() => on && setBusy(false)), 250)
    return () => { on = false; clearTimeout(t) }
  }, [venue, q])
  return <><div className="row"><label>Plateforme<select value={venue} onChange={e => { setPairs(undefined); set(`${e.target.value}:${pair}`) }}>{all ? <><optgroup label="Vérifiées">{all.checked.map(v => <option key={v}>{v}</option>)}</optgroup><optgroup label="Autres, sans garantie">{all.others.map(v => <option key={v}>{v}</option>)}</optgroup></> : <option>{venue}</option>}</select></label>
    <label>Chercher une paire<input type="search" value={q} placeholder="BTC" onChange={e => setQ(e.target.value)} /></label></div>
    <div className="chips pairs">{busy && !pairs ? <span className="muted">Lecture des paires…</span> : pairs?.slice(0, 24).map(p => <button key={p} aria-pressed={p === pair} onClick={() => set(`${venue}:${p}`)}>{p}</button>)}{pairs?.length === 0 && <span className="muted">Aucune paire.</span>}</div></>
}

type Shelf = { id: string; label: string; size: number | null; open: boolean }
type Row = { id: string; label: string; name: string; market: string; from: string; until: string }
type Found = { total: number | null; symbols: Row[] }
const PAGE = 100
/** Everything a source holds, once the key is there: its families, then each market, ready to open. */
function Catalogue({ id, tfs, busy, open }: { id: string; tfs: string[]; busy: boolean; open: (symbol: string, tf: string, bars: number) => void }) {
  const [shelves, setShelves] = useState<Shelf[]>(), [market, setMarket] = useState(''), [q, setQ] = useState(''), [rows, setRows] = useState<Row[]>(), [total, setTotal] = useState<number | null>(null), [more, setMore] = useState(false), [bad, setBad] = useState(''), [again, setAgain] = useState(0)
  const [tf, setTf] = useState('1h'), [bars, setBars] = useState(5000), [last, setLast] = useState(''), asked = useRef('')
  useEffect(() => { let on = true; setBad(''); setShelves(undefined); api<{ markets: Shelf[] }>(`/catalogue/${id}?markets=true`).then(r => on && setShelves(r.markets)).catch(e => on && setBad(e.message)); return () => { on = false } }, [id, again])
  const ask = (from: number) => api<Found>(`/catalogue/${id}?market=${encodeURIComponent(market)}&q=${encodeURIComponent(q)}&offset=${from}&limit=${PAGE}`)
  useEffect(() => {
    if (!shelves) return
    const key = asked.current = `${market}|${q}`
    setRows(undefined)
    const t = setTimeout(() => ask(0).then(r => { if (asked.current === key) { setBad(''); setRows(r.symbols); setTotal(r.total) } }).catch(e => asked.current === key && setBad(e.message)), 350)
    return () => clearTimeout(t)
  }, [id, shelves, market, q])
  const next = () => { const key = asked.current; setMore(true); ask(rows!.length).then(r => { if (asked.current === key) setRows([...rows!, ...r.symbols]) }).catch(e => setBad(e.message)).finally(() => setMore(false)) }
  if (bad) return <div className="answer"><b>Liste des marchés indisponible</b><span>{bad}</span><button onClick={() => setAgain(again + 1)}>Réessayer</button></div>
  if (!shelves) return <Empty>Lecture des marchés ouverts par ta clé…</Empty>
  const mine = shelves.filter(m => m.open), shut = shelves.filter(m => !m.open), count = mine.reduce((n, m) => n + (m.size ?? 0), 0), name = (k: string) => shelves.find(m => m.id === k)?.label ?? k
  return <div className="lots"><div className="lots-head"><p><b>{num(count, 0)}</b> marchés ouverts par ta clé, dans <b>{mine.length}</b> familles</p>
      <input type="search" aria-label="Chercher un marché" placeholder="Or, EUR, Nasdaq, AAPL…" value={q} onChange={e => setQ(e.target.value)} />
      <label>Unité<select value={tf} onChange={e => setTf(e.target.value)}>{tfs.map(t => <option key={t}>{t}</option>)}</select></label><label>Bougies<input type="number" min={100} max={200000} step={1000} value={bars} onChange={e => { const v = e.target.valueAsNumber; if (!Number.isNaN(v)) setBars(v) }} /></label></div>
    <nav className="shelves" aria-label="Familles"><button aria-pressed={!market} onClick={() => setMarket('')}><b>Toutes</b><small>{num(count, 0)}</small></button>{mine.map(m => <button key={m.id} aria-pressed={market === m.id} onClick={() => setMarket(m.id)}><b>{m.label}</b><small>{m.size == null ? '' : num(m.size, 0)}</small></button>)}
      {shut.map(m => <button key={m.id} disabled title="Hors de ton abonnement"><b><Lock size={11} /> {m.label}</b><small>{m.size == null ? '' : num(m.size, 0)}</small></button>)}</nav>
    <div className="lots-list">{!rows ? <Empty>Lecture des marchés…</Empty> : !rows.length ? <Empty>Aucun marché ne correspond. Essaie le code (XAU, EUR_USD) ou le nom anglais.</Empty> : <table><thead><tr><th>Marché</th><th>Nom</th><th>Famille</th><th className="n">Prix depuis</th><th /></tr></thead>
      <tbody>{rows.map(s => <tr key={s.id} className={last === s.id ? 'on' : ''}><td><b>{s.label}</b></td><td>{s.name}{s.until && <small className="warn"> {`${tr('coté jusqu\'au')} ${s.until}`}</small>}</td><td className="muted">{name(s.market)}</td><td className="n">{s.from || '–'}</td><td className="n"><button disabled={busy} onClick={() => { setLast(s.id); open(s.id, tf, bars) }}>{busy && last === s.id ? 'Chargement…' : 'Ouvrir'}</button></td></tr>)}</tbody></table>}
      {rows && total != null && rows.length < total && rows.length > 0 && <div className="lots-more"><span className="muted">{`${num(rows.length, 0)} ${tr('affichés sur')} ${num(total, 0)}`}</span><button disabled={more} onClick={next}>{more ? 'Chargement…' : `Afficher ${PAGE} de plus`}</button></div>}</div></div>
}

function MetaTrader({ pick, fail }: { pick: (s: string) => void; fail: (e: unknown) => void }) {
  const [m, setM] = useState<{ received: string[]; found: boolean; programs: Record<string, string> }>()
  const load = () => api<typeof m>('/metatrader').then(setM).catch(fail)
  useEffect(() => { load(); const t = setInterval(load, 5000); return () => clearInterval(t) }, [])
  return <><ol className="steps"><li>Dans MetaTrader : Fichier, Ouvrir le dossier de données, puis MQL5 (ou MQL4), Experts. Copie dedans le programme de ta version :{m && Object.entries(m.programs).map(([n, p]) => <div className="cmd" key={n}><b>{n}</b><code>{p}</code><button onClick={() => navigator.clipboard.writeText(p)}>Copier</button></div>)}</li>
    <li>Ouvre-le dans MetaEditor et clique sur Compiler.</li><li>Glisse « TerminalBridge » sur chaque graphique à envoyer. Il lit les prix et ne passe aucun ordre.</li></ol>
    <div className="chips">{m?.received.length ? m.received.map(f => <button key={f} onClick={() => pick(f.replace(/_[^_]+$/, ''))}>{f}</button>) : <span className="muted">{m?.found === false ? 'MetaTrader introuvable sur cet ordinateur.' : 'En attente du premier graphique…'}</span>}</div></>
}

type Open = { id: string; label: string; gives: string; licence: string; delay: string; page: string; ok: boolean | null; ms: number | null; error: string | null }
/** Feeds that need no key: already plugged in, checked on demand. */
function Free({ go, fail }: { go: () => void; fail: (e: unknown) => void }) {
  const [list, setList] = useState<Open[]>([]), [busy, setBusy] = useState(false), load = (check: boolean) => { setBusy(check); api<{ sources: Open[] }>(`/openfeeds?check=${check}`).then(r => setList(r.sources)).catch(fail).finally(() => setBusy(false)) }
  useEffect(() => load(false), [])
  return <><h2 className="sub">Autres flux gratuits, déjà branchés</h2><div className="row"><button className="primary" onClick={go}>Ouvrir le marché en direct</button><button disabled={busy} onClick={() => load(true)}>{busy ? 'Vérification…' : 'Vérifier les flux'}</button></div>
    <table className="open-list"><thead><tr><th>Source</th><th>Ce qu'elle donne</th><th>Retard</th><th>Conditions</th><th className="n">Réponse</th></tr></thead><tbody>{list.map(o => <tr key={o.id}><td><a href={o.page} target="_blank" rel="noreferrer noopener">{o.label}</a></td><td>{o.gives}</td><td>{o.delay}</td><td className="muted">{o.licence}</td><td className={'n ' + (o.ok ? 'up' : o.ok === false ? 'down' : '')} title={o.error ?? undefined}>{o.ok == null ? '–' : o.ok ? `${num(o.ms, 0)} ms` : 'Muet'}</td></tr>)}</tbody></table></>
}

type Check = { bars: number; price: number; last: string; ms: number }

export function Connect(c: Ctx) {
  const [cons, setCons] = useState<Connector[]>([]), [id, setId] = useState(''), [symbol, setSymbol] = useState(''), [tf, setTf] = useState('1h'), [bars, setBars] = useState(5000)
  const [busy, setBusy] = useState(''), [check, setCheck] = useState<Check>(), [bad, setBad] = useState(''), [systems, setSystems] = useState<string[]>(), [q, setQ] = useState<{ name: string; quality: Quality }>(), [fred, setFred] = useState(false), [swap, setSwap] = useState(false)
  const load = () => { loadFeeds().catch(() => {}); api<Connector[]>('/connectors').then(setCons).catch(c.fail); api<any>('/status').then(s => setFred(s.fred)).catch(c.fail) }
  useEffect(load, [])
  const con = cons.find(x => x.id === id)
  useEffect(() => { const k = opener.source && cons.find(x => x.id === opener.source); if (k) { opener.source = ''; open(k) } })
  const clear = () => { setCheck(undefined); setBad('') }
  useEffect(() => { if (id === 'rithmic' && !systems) api<{ systems: string[] }>('/rithmic').then(r => setSystems(r.systems)).catch(() => {}) }, [id])
  const open = (k: Connector) => { setSwap(false); setId(k.id); setSymbol(k.example); clear() }
  const probe = async () => { setBusy('test'); clear(); try { setCheck(await api<Check>(`/connectors/${id}/test`, { symbol, tf })) } catch (e) { setBad((e as Error).message) } finally { setBusy('') } }
  const get = async (p: () => Promise<{ name: string; quality: Quality }>, show = true) => { setBusy('load'); clear(); try { const r = await p(); setQ(r); await c.reload(r.name); if (show) c.go('chart') } catch (e) { if (con) setBad((e as Error).message); else c.fail(e) } finally { setBusy('') } }
  const ready = cons.filter(k => k.ready), line = (k: Connector) => <button key={k.id} className={k.id === id ? 'on' : ''} onClick={() => open(k)}><i className={'lamp ' + (k.ready ? 'live' : '')} /><b>{NAMES[k.id] ?? k.label}</b><span>{NOTES[k.id] ?? k.note}</span>{k.live && k.ready && <em>direct</em>}</button>
  const shown = q?.quality ?? c.bars?.quality
  return <div className="sx-inst"><div className="sx-page p-list">
    <Tile name="Sources de données" area="a" note={`${ready.length + 1} ${tr('prêtes')}`}><div className="depot">
      <section><h3>Tes données</h3>{([['', LibraryBig, 'Bibliothèque gratuite', 'Futures, indices, forex, métaux, crypto', ''], ['@mine', Database, 'Tes séries', 'Période, nature, décalage horaire', String(c.datasets.length)], ['@file', FileUp, 'Importer un fichier', 'CSV de MetaTrader, TradingView…', '']] as const).map(([k, I, l, d, n]) => <button key={k} className={'main' + (id === k ? ' on' : '')} onClick={() => { setId(k); clear() }}><i><I size={17} strokeWidth={1.6} /></i><b>{l}</b><span>{d}</span>{n && <em>{n}</em>}</button>)}</section>
      <section><h3>Prêtes à servir<small>{ready.length}</small></h3>{ready.map(line)}</section>
      {GROUPS.map(([g, name]) => { const l = cons.filter(k => k.group === g && !k.ready); return l.length ? <section key={g}><h3>{`${tr(name)}`}<small>à connecter</small></h3>{l.map(line)}</section> : null })}</div></Tile>
    {con && con.catalogue && con.ready ? <Tile key={con.id} name={NAMES[con.id] ?? con.label} area="b" note={<>{con.keys.map(k => <button key={k.name} className="ghost" onClick={() => setSwap(!swap)}>{swap ? 'Garder cette clé' : 'Changer la clé'}</button>)}</>}>
      {swap && <div className="keys-grid inset">{con.keys.map(k => <KeyField key={k.name} name={k.name} set={k.set} done={() => { setSwap(false); clear(); load() }} fail={c.fail} />)}</div>}
      {bad && <div className="answer"><b>Ce marché ne s'ouvre pas</b><span>{bad}</span></div>}
      <Catalogue key={con.id} id={con.id} tfs={c.timeframes} busy={!!busy} open={(symbol, tf, bars) => get(() => api('/datasets/fetch', { connector: id, symbol, tf, bars }))} /></Tile>
    : con ? <Tile name={NAMES[con.id] ?? con.label} area="b" cls="pad" note={con.page && <a href={con.page} target="_blank" rel="noreferrer">Obtenir un accès</a>}>
      {con.keys.length > 0 && <><h2 className="sub">Identifiants</h2><div className="keys-grid">{con.keys.map(k => <KeyField key={con.id + k.name} name={k.name} set={k.set} choices={k.name === 'RITHMIC_SYSTEM' ? systems : undefined} done={() => { clear(); load() }} fail={c.fail} />)}</div>
        <p className="muted">Ils restent sur cet ordinateur, dans un fichier que toi seul peux lire.</p></>}
      {id === 'metatrader' && <><h2 className="sub">Installer le pont</h2><MetaTrader pick={setSymbol} fail={c.fail} /></>}
      <h2 className="sub">Marché</h2>
      {id === 'crypto' ? <Exchange symbol={symbol} set={s => { setSymbol(s); clear() }} fail={c.fail} /> : con.popular.length > 0 && <div className="chips">{con.popular.map(p => <button key={p} aria-pressed={p === symbol} onClick={() => { setSymbol(p); clear() }}>{p}</button>)}</div>}
      <div className="row"><label>Symbole<input value={symbol} onChange={e => { setSymbol(e.target.value); clear() }} /></label><label>Unité<select value={tf} onChange={e => setTf(e.target.value)}>{c.timeframes.map(t => <option key={t}>{t}</option>)}</select></label>
        <label>Bougies<input type="number" min={100} max={200000} step={1000} value={bars} onChange={e => { const v = e.target.valueAsNumber; if (!Number.isNaN(v)) setBars(v) }} /></label>
        <button disabled={!!busy || !con.ready} onClick={probe}>{busy === 'test' ? 'Test en cours…' : 'Tester la connexion'}</button>
        <button className="primary" disabled={!!busy || !con.ready} onClick={() => get(() => api('/datasets/fetch', { connector: id, symbol, tf, bars }))}>{busy === 'load' ? 'Chargement…' : con.live ? 'Ouvrir en direct' : 'Ouvrir le graphique'}</button></div>
      {!con.ready && <p className="muted">{con.catalogue ? "Ajoute ta clé : la liste de tous les marchés qu'elle ouvre s'affichera ici." : "Ajoute d'abord tes identifiants."}</p>}
      {check && <div className="answer good"><b>Connexion réussie</b><span>{`${check.bars} bougies reçues en ${check.ms} ms`}</span><span>{num(check.price, check.price > 10 ? 2 : 5)}</span><span className="muted">{`dernière bougie finie ${day(check.last)}`}</span></div>}
      {bad && <div className="answer"><b>Échec de la connexion</b><span>{bad}</span></div>}</Tile>
    : id === '' ? <Library {...c} /> : id === '@mine' ? <Mine {...c} /> : <Tile name="Importer un fichier" area="b" cls="pad"><h2 className="sub">Choisir le fichier</h2><label>CSV de MetaTrader, TradingView ou autre<input type="file" accept=".csv,.txt" disabled={!!busy} onChange={e => { const x = e.target.files?.[0]; if (x) { const d = new FormData(); d.append('file', x); get(() => api('/datasets/upload', d), false) } e.target.value = '' }} /></label>
      {shown ? <><h2 className="sub">{`${tr('Contrôle de')} ${title(q?.name ?? c.dataset)}`}</h2>
        <dl className="facts"><div><dt>Bougies</dt><dd>{shown.bars.toLocaleString(locale)}</dd></div><div><dt>Début</dt><dd>{shown.start.slice(0, 10)}</dd></div><div><dt>Fin</dt><dd>{shown.end.slice(0, 10)}</dd></div><div><dt>Trous, week-ends compris</dt><dd>{shown.gaps}</dd></div><div><dt>Trou le plus long</dt><dd>{num(shown.longest_gap_hours, 1)} h</dd></div>
          <div><dt>Pics suspects</dt><dd className={shown.suspicious_spikes ? 'warn' : ''}>{shown.suspicious_spikes}</dd></div><div title="Prix impossibles publiés par la source, ramenés au niveau des bougies voisines"><dt>Prix réparés</dt><dd>{shown.repaired ?? 0}</dd></div><div><dt>Bougies plates</dt><dd>{shown.flat_bars}</dd></div><div><dt>Sans volume</dt><dd>{shown.zero_volume_bars}</dd></div></dl></> : <Empty>Aucune donnée ouverte.</Empty>}
      <h2 className="sub">Calendrier économique complet (clé FRED gratuite)</h2><p className="muted">Ajoute les dates d'inflation, d'emploi et de ventes au détail à l'écran Macro.</p><KeyField name="FRED_API_KEY" set={fred} done={load} fail={c.fail} />
      <Free go={() => c.go('flow')} fail={c.fail} /></Tile>}
  </div></div>
}
