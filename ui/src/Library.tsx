import { ArrowUpRight, Check, Download, Search } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { api, num } from './api'
import type { Ctx } from './App'
import { loadFeeds, Markets, useFeeds } from './Feeds'
import { adopt, Empty, Tile, useJob } from './Kit'
import { tr } from './lang'

type Held = { name: string; tf: string; bars: number; start: string; end: string }
type Market = { id: string; family: string; label: string; source: string; connector: string; symbol: string; instrument: string; instrument_label: string; since: string; depth: { tf: string; from: string }[]; tf: string; delay: string; live: boolean; terms: string; page: string; best: string; starter: boolean; stored: Held[]; note: string }
type Shelf = { families: { id: string; label: string; count: number }[]; markets: Market[]; starter: string[]; stored: number; say: string }
type Line = { id: string; label: string; tf: string; share?: number; ok?: boolean; error?: string; bars?: number; name?: string; busy?: boolean }
type Pack = { ready: number; total: number; markets: Line[]; say: string }

const span = (from: string) => { const y = (Date.now() - Date.parse(from)) / 31557600000; return y >= 1.5 ? `${Math.floor(y + .1)} ${tr('ans')}` : `${Math.max(1, Math.round(y * 365))} ${tr('jours')}` }
type Waiting = { job: string | null; state: string | null }
const TOP = 40   // years that fill the bar

/** The download of the free markets, seen from every screen. The first real market replaces the invented one. */
export function Gather({ c }: { c: Ctx }) {
  const job = useJob<Pack>('gather', () => {}), v = (job.run as any)?.live as Pack | undefined, n = v?.markets.filter(m => m.ok != null).length ?? 0, step = Math.floor(n / 5), first = v?.markets.find(m => m.ok && m.name?.startsWith('binancearchive_BTC'))?.name
  // A busy source is left alone for a while, then the server goes on by itself: the screen has to find that new part.
  useEffect(() => { if (job.busy) return; const look = () => api<Waiting>('/library/gather').then(r => { if (r.job) adopt('gather', r.job) }).catch(() => {}); look(); const id = setInterval(look, 60000); return () => clearInterval(id) }, [job.busy])
  useEffect(() => { if (step || job.result) { c.reload().then(loadFeeds).catch(() => {}) } }, [step, job.result])
  useEffect(() => { if (first && c.dataset.startsWith('demo_')) c.reload(first).then(loadFeeds).catch(() => {}) }, [first])
  return job.busy && v ? <button className="gather" title={tr('Ouvrir la bibliothèque')} onClick={() => c.go('data')}><i><u style={{ width: `${(v.total ? n / v.total : 0) * 100}%` }} /></i>{`${tr('Marchés gratuits')} ${n} / ${v.total}`}</button> : null
}

/** Free markets, by family: what each one really is, how far it goes back, what is already here. */
export function Library(c: Ctx) {
  const [lib, setLib] = useState<Shelf>(), [family, setFamily] = useState('futures'), [q, setQ] = useState(''), [tfs, setTfs] = useState<Record<string, string>>({}), [bad, setBad] = useState(''), [rest, setRest] = useState(false)
  const load = () => api<Shelf>('/library/markets').then(setLib).catch(e => setBad(e.message))
  const job = useJob<Pack>('library', e => setBad((e as Error).message)), all = useJob<Pack>('gather', e => setBad((e as Error).message)), view = ((all.busy ? all.run : job.run) as any)?.live as Pack | undefined, done = job.result ?? all.result, came = all.busy ? view?.ready ?? 0 : 0
  useEffect(() => { load() }, [])
  useEffect(() => { if (all.busy) setRest(false); else api<Waiting>('/library/gather').then(r => setRest(!r.job && r.state === 'on')).catch(() => {}) }, [all.busy])
  useEffect(() => { if (came) load() }, [came])
  useEffect(() => { if (done) { load(); loadFeeds().catch(() => {}); c.reload().catch(c.fail) } }, [done])
  const rows = useMemo(() => { const w = q.toLowerCase().split(/\s+/).filter(Boolean); return lib?.markets.filter(m => w.length ? w.every(x => `${m.label} ${tr(m.label)} ${m.symbol} ${m.source} ${m.instrument_label}`.toLowerCase().includes(x)) : m.family === family) ?? [] }, [lib, family, q])
  if (!lib) return <Tile name="Bibliothèque gratuite" area="b" cls="pad">{bad ? <div className="answer"><b>Bibliothèque indisponible</b><span>{bad}</span><button onClick={load}>Réessayer</button></div> : <Empty>Lecture de la bibliothèque…</Empty>}</Tile>
  const total = lib.markets.length, held = lib.markets.filter(m => m.stored.some(x => x.tf === m.tf)).length, sources = [...new Set(lib.markets.map(m => m.source))], of = (m: Market) => tfs[m.id] ?? m.tf, run = (ids: string[]) => { setBad(''); job.start('/jobs/library', { ids }) }
  const now = (m: Market) => job.busy || all.busy ? view?.markets.find(x => x.id === m.id) : undefined, failed = (m: Market) => done?.markets.find(x => x.id === m.id && x.ok === false && !(rest && x.busy))
  return <Tile name="Bibliothèque gratuite" area="b" note={`${lib.markets.length} ${tr('marchés sans compte ni clé')}`}><div className="lib">
    <section className="lib-pack"><div><b>Toutes les données gratuites</b><p>{all.busy ? 'Tu peux déjà lancer des backtests pendant le téléchargement.' : held === total ? 'Tous les marchés gratuits sont sur ton ordinateur.' : rest ? 'Une source demande une pause. La suite se télécharge toute seule, tu n\'as rien à faire.' : 'Un clic charge tous les marchés de la liste, les plus utiles d\'abord. Le reste arrive en fond, compte quelques heures.'}</p></div>
      <ul>{sources.map(k => { const l = lib.markets.filter(m => m.source === k), n = l.filter(m => m.stored.some(x => x.tf === m.tf) || now(m)?.ok).length; return <li key={k} className={n === l.length ? 'here' : ''}><b>{k}</b><small>{`${n} / ${l.length}`}</small><i><u style={{ width: `${n / l.length * 100}%` }} /></i></li> })}</ul>
      {all.busy ? <button onClick={all.stop}>Arrêter</button> : rest && held < total ? <button onClick={() => api('/library/gather/stop', {}).then(() => setRest(false)).catch(e => setBad(e.message))}>Arrêter</button> : held < total ? <button className="primary" disabled={job.busy} onClick={() => all.start('/jobs/gather', {})}><Download size={14} />Tout télécharger</button> : <span className="lib-ok"><Check size={14} />Prêt</span>}</section>
    {(bad || done && done.ready < done.total && !job.busy) && <p className={bad || !rest ? 'note down' : 'note'}>{bad || done!.say}</p>}
    <div className="lib-bar"><nav aria-label="Familles">{lib.families.map(f => <button key={f.id} aria-pressed={!q && family === f.id} onClick={() => { setQ(''); setFamily(f.id) }}>{f.label}<small>{f.count}</small></button>)}</nav>
      <label className="feed-search"><Search size={14} /><input type="search" aria-label="Chercher un marché" placeholder="Or, Nasdaq, EUR, Apple…" value={q} onChange={e => setQ(e.target.value)} /></label></div>
    <div className="lib-list"><table><thead><tr><th>Marché</th><th>Nature</th><th>Source</th><th>Historique disponible</th><th>Fraîcheur</th><th>Déjà chargé</th><th className="n">Unité</th><th /></tr></thead>
      <tbody>{rows.map(m => { const tf = of(m), at = m.depth.find(d => d.tf === tf), far = m.depth.reduce((x, d) => d.from < x.from ? d : x, m.depth[0]), have = m.stored.find(s => s.tf === tf), w = now(m), f = failed(m)
        return <tr key={m.id}><td><b>{m.label}</b><small>{m.symbol}</small></td><td><span className={'kind k-' + m.instrument} title={m.note || undefined}>{m.instrument_label}</span></td><td title={m.terms}>{m.page ? <a href={m.page} target="_blank" rel="noreferrer noopener">{m.source}</a> : m.source}</td>
          <td><span className="lib-long" title={at?.from}><i><u style={{ width: `${Math.max(2, Math.sqrt((Date.now() - Date.parse(at?.from ?? '')) / 31557600000 / TOP) * 100)}%` }} /></i>{at && span(at.from)}{far && far.from < (at?.from ?? '') && <small>{`${span(far.from)} ${tr('en')} ${far.tf}`}</small>}</span></td><td className="muted">{m.live ? (m.delay.startsWith('Une quinzaine') ? '15 min de retard au plus' : m.delay) : 'Jusqu\'à la veille'}</td>
          <td><span className="chips">{m.stored.map(s => <button key={s.name} title={`${num(s.bars, 0)} ${tr('bougies')}, ${s.start.slice(0, 10)} – ${s.end.slice(0, 10)}`} onClick={() => c.reload(s.name).then(() => c.go('chart')).catch(c.fail)}>{s.tf}</button>)}{!m.stored.length && <span className="muted">–</span>}</span>{f && <small className="down" title={f.error}>{f.error}</small>}</td>
          <td className="n"><select aria-label="Unité" value={tf} onChange={e => setTfs({ ...tfs, [m.id]: e.target.value })}>{m.depth.map(d => <option key={d.tf}>{d.tf}</option>)}</select></td>
          <td className="n">{w && w.ok == null ? <span className="lib-run"><u style={{ width: `${(w.share ?? 0) * 100}%` }} />{Math.round((w.share ?? 0) * 100)}%</span> : have ? <button className="primary" onClick={() => c.reload(have.name).then(() => c.go('backtest')).catch(c.fail)}>Tester</button> : <button disabled={job.busy || all.busy} onClick={() => run([`${m.id}@${tf}`])}>Charger</button>}</td></tr> })}</tbody></table>
      {!rows.length && <Empty>Aucun marché gratuit ne correspond. Essaie un nom plus court, ou une source à gauche.</Empty>}</div>
    <p className="lib-foot">{lib.say}</p></div></Tile>
}

type Info = { name: string; label: string; source: string; instrument: string; instrument_label: string; symbol: string; tf: string; bars: number; start: string; end: string; warnings: string[]; clock: { ok: boolean; say: string } }
type Pair = { aligned: boolean | null; sure: boolean; corr: number | null; shift_minutes: number; n: number; lags: Record<string, number | null>; seasons: Record<string, { n: number; corr: number | null; at_zero: number | null }>; say: string }
const NATURE: [string, string][] = [['future', 'Future'], ['cfd', 'CFD'], ['spot', 'Comptant'], ['perp', 'Perpétuel'], ['index', 'Indice'], ['share', 'Action ou ETF']]
const ZONES: [string, string][] = [['', 'UTC, rien à changer'], ['broker', 'MetaTrader (New York + 7 h)'], ['Europe/Paris', 'Paris'], ['America/New_York', 'New York'], ['Europe/London', 'Londres']]

/** Stored series: what each one is, the clock of its bars, and a measured comparison between two of them. */
export function Mine(c: Ctx) {
  const held = useFeeds(c.datasets)?.feeds, names = useMemo(() => c.datasets.filter(d => !d.startsWith('paper-')), [c.datasets])
  const [list, setList] = useState<Info[]>(), [a, setA] = useState(''), [b, setB] = useState(''), [r, setR] = useState<Pair>(), [bad, setBad] = useState(''), [busy, setBusy] = useState(false)
  const load = () => Promise.all(Array.from({ length: Math.ceil(names.length / 25) }, (_, i) => api<{ data: Info[] }>(`/library/check?datasets=${names.slice(i * 25, i * 25 + 25).map(encodeURIComponent).join(',')}`))).then(x => setList(x.flatMap(y => y.data))).catch(e => setBad(e.message))
  useEffect(() => { load() }, [names.join(), held?.length])
  const twin = (n: string) => { const x = list?.find(i => i.name === n), like = list?.filter(i => i.name !== n && i.label === x?.label && i.symbol !== x?.symbol) ?? []; return (like.find(i => i.tf === x?.tf) ?? like.find(i => i.tf === '1h') ?? like[0])?.name ?? '' }
  const compare = (x: string, y: string) => { setA(x); setB(y); setR(undefined); setBad(''); if (!x || !y || x === y) return; setBusy(true); api<Pair>(`/library/align?a=${encodeURIComponent(x)}&b=${encodeURIComponent(y)}`).then(setR).catch(e => setBad(e.message)).finally(() => setBusy(false)) }
  const about = (name: string, body: object) => api('/library/about', { name, ...body }).then(load).catch(e => setBad(e.message))
  const late = list?.filter(i => !i.clock.ok).length ?? 0, peak = Math.max(.01, ...Object.values(r?.lags ?? {}).map(v => Math.abs(v ?? 0)))
  return <div className="lib-mine"><Tile name="Tes séries" area="b" note={list && `${list.length} ${tr('séries')}, ${late ? `${late} ${tr('à recharger')}` : tr('toutes à la même heure')}`}>{!list ? <Empty>Lecture des séries…</Empty> : <div className="lib-list"><table><thead><tr><th>Marché</th><th>Nature</th><th>Source</th><th>Unité</th><th className="n">Bougies</th><th>Période</th><th>Horaires</th><th /></tr></thead>
      <tbody>{[...new Set(list.map(i => i.source))].sort().flatMap(k => [<tr key={k} className="source-row"><th colSpan={8}>{k}<small>{list.filter(i => i.source === k).length}</small></th></tr>, ...list.filter(i => i.source === k).map(i => <tr key={i.name} className={i.name === a || i.name === b ? 'on' : ''}><td><b>{i.label}</b><small>{i.symbol !== i.label && i.symbol}</small></td>
        <td>{i.instrument === 'unknown' ? <select aria-label="Nature" value="" onChange={e => about(i.name, { instrument: e.target.value })}><option value="">À préciser</option>{NATURE.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select> : <span className={'kind k-' + i.instrument} title={i.warnings.join(' ') || undefined}>{i.instrument_label}</span>}</td>
        <td>{i.source}</td><td>{i.tf}</td><td className="n">{num(i.bars, 0)}</td><td className="muted">{`${i.start.slice(0, 10)} – ${i.end.slice(0, 10)}`}</td>
        <td><span className={i.clock.ok ? 'up' : 'warn'} title={i.clock.say}>{i.clock.ok ? <><Check size={12} /> UTC</> : 'À recharger'}</span>{i.source === 'Fichier importé' && <select aria-label="Horloge du fichier" value="" onChange={e => about(i.name, { zone: e.target.value })}>{ZONES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select>}</td>
        <td className="n"><button onClick={() => compare(i.name, twin(i.name) || b)}>Comparer</button></td></tr>)])}</tbody></table></div>}</Tile>
    <Tile name="Deux séries à la même heure ?" area="c" cls="pad"><div className="row"><label>Première série<select value={a} onChange={e => compare(e.target.value, b)}><option value="">Choisir</option><Markets datasets={names} /></select></label><label>Deuxième série<select value={b} onChange={e => compare(a, e.target.value)}><option value="">Choisir</option><Markets datasets={names} /></select></label></div>
      {bad && <p className="note down">{bad}</p>}
      {busy ? <Empty>Mesure du décalage…</Empty> : r ? <div className="align"><p className={'align-say ' + (r.aligned ? 'up' : r.sure ? 'down' : '')}>{r.say}</p>
        <div className="align-bars" aria-hidden>{Object.entries(r.lags).sort(([x], [y]) => +x - +y).map(([k, v]) => <div key={k} className={k === '0' ? 'mid' : ''}><i style={{ height: `${Math.abs(v ?? 0) / peak * 100}%` }} /><small>{+k > 0 ? `+${k}` : k}</small></div>)}</div>
        <p className="muted">Ressemblance des mouvements quand on décale une série de quelques bougies. Le pic doit être sur 0.</p>
        <dl className="facts"><div><dt>Ressemblance</dt><dd>{r.corr == null ? '–' : `${num(r.corr * 100, 1)}%`}</dd></div><div><dt>Décalage</dt><dd>{`${r.shift_minutes} min`}</dd></div><div><dt>Bougies comparées</dt><dd>{num(r.n, 0)}</dd></div>{Object.entries(r.seasons).map(([k, s]) => <div key={k}><dt>{tr(k)}</dt><dd>{s.at_zero == null ? '–' : `${num(s.at_zero * 100, 1)}%`}</dd></div>)}</dl></div>
        : <Empty>Choisis deux séries du même marché. Le terminal mesure le décalage, été et hiver.</Empty>}
      <p className="muted align-rule"><ArrowUpRight size={12} /> Toutes les bougies sont datées à leur ouverture, en UTC, quelle que soit la source. L'écran les montre à l'heure de Paris.</p></Tile></div>
}
