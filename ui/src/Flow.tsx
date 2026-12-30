import { useEffect, useState } from 'react'
import { ExternalLink } from 'lucide-react'
import { api, brief, day, num } from './api'
import type { Ctx } from './App'
import { Dial } from './Core'
import { ink } from './design'
import { FlowDesk, Pick, usePlace } from './FlowDesk'
import { Empty, Group, Tabs, Tile, tone } from './Kit'
import { tr } from './lang'
import { Bars, Lines } from './Plots'

type Perp = { oi_usd: number; year_pct: number; venues: { venue: string; mark: number; basis_bp: number; funding_pct: number; hours: number; year_pct: number; next: string; oi_usd: number; long_pct: number }[]; liquidations: { at: string; side: string; price: number; usd: number }[]; liquidations_from: string; missing: string[]; stale: boolean }
type Past = { venue: string; time: number[]; oi_usd: (number | null)[]; long_pct: (number | null)[]; taker_ratio: (number | null)[]; funding: { time: number[]; pct: number[] } }
type Side = { mark: number | null; iv: number | null; oi: number; volume: number }
type Opt = { source: string; expiry: string; expiries: { expiry: string; forward: number; calls: number; puts: number; put_call: number | null; iv: number; max_pain: number }[]; chain: { strike: number; call: Side | null; put: Side | null }[] }
type Chain = { stablecoins: { time: string[]; usd: number[] }; locked: { time: string[]; usd: number[] }; fear_greed: { time: string[]; values: number[]; credit: string }; chain: { time: string[]; series: Record<string, { label: string; values: (number | null)[] }> } }
type News = { items: { label: string; zone: string; title: string; link: string; at: string }[]; sources: { id: string; label: string }[]; missing: string[] }
type In = { company: string; forms: number; unread: number; first: string; trades: { known: string; person: string; role: string; planned: boolean; label: string; date: string; code: string; shares: number; price: number | null; value: number | null; gained: boolean; link: string }[]; buys: { trades: number; people: number; usd: number }; sells: { trades: number; people: number; usd: number } }
const PARTS = [['book', 'Carnet'], ['perps', 'Contrats perpétuels'], ['options', 'Options'], ['chain', 'Blockchain'], ['news', 'Banques centrales'], ['people', 'Dirigeants']] as const
const usd = (v: number | null | undefined) => v == null ? '–' : brief(v) + '$', ok = (link: string) => /^https?:\/\//.test(link)

/** Asks again every few seconds while the screen is open, and keeps the last answer when one fails. */
function useFeed<T>(path: string, every: number) {
  const [r, set] = useState<{ path: string; data?: T; why?: string }>({ path })
  useEffect(() => { let on = true, id = 0; const ask = () => api<T>(path).then(data => on && set({ path, data })).catch(e => on && set(o => ({ path, data: o.path === path ? o.data : undefined, why: e.message }))).finally(() => { if (on) id = window.setTimeout(ask, every * 1000) }); ask(); return () => { on = false; clearTimeout(id) } }, [path, every])
  return r.path === path ? r : { path }
}
const Wait = ({ why }: { why?: string }) => <Empty>{why ?? 'Chargement…'}</Empty>

export function Flow(_: Ctx) {
  const [part, setPart] = useState<typeof PARTS[number][0]>(() => (localStorage.getItem('flow') as any) || 'book'), [coin, setCoin] = useState('BTC'), [typed, setTyped] = useState('AAPL'), [ticker, setTicker] = useState('AAPL')
  const go = (p: typeof part) => { localStorage.setItem('flow', p); setPart(p) }, place = usePlace()
  return <div className="sx-inst rows"><div className="sx-ribbon"><Group name="Flux gratuits, sans clé"><Tabs list={PARTS} on={part} set={go} /></Group>
      {part === 'book' && <Pick {...place} />}
      {['perps', 'options', 'chain'].includes(part) && <Group name="Actif"><label>Monnaie<select value={coin} onChange={e => setCoin(e.target.value)}>{(part === 'perps' ? ['BTC', 'ETH', 'SOL', 'XRP', 'DOGE', 'BNB'] : ['BTC', 'ETH']).map(x => <option key={x}>{x}</option>)}</select></label></Group>}
      {part === 'people' && <Group name="Société"><form className="mini" onSubmit={e => { e.preventDefault(); if (typed.trim()) setTicker(typed.trim().toUpperCase()) }}><label>Symbole américain<input value={typed} onChange={e => setTyped(e.target.value)} /></label><button className="primary tall">Chercher</button></form></Group>}</div>
    {part === 'book' ? <FlowDesk key={place.venue + place.pair} venue={place.venue} pair={place.pair} /> : part === 'perps' ? <Perps coin={coin} /> : part === 'options' ? <Options key={coin} coin={coin === 'ETH' ? 'ETH' : 'BTC'} /> : part === 'chain' ? <OnChain coin={coin === 'ETH' ? 'ETH' : 'BTC'} /> : part === 'news' ? <Official /> : <People ticker={ticker} />}</div>
}

function Perps({ coin }: { coin: string }) {
  const p = useFeed<Perp>(`/openfeeds/derivatives?coin=${coin}`, 15), h = useFeed<Past>(`/openfeeds/derivatives/history?coin=${coin}&days=20`, 300), d = p.data, x = h.data, at = x?.time.map(t => new Date(t * 1000).toISOString().slice(0, 13).replace('T', ' ') + ' h') ?? []
  if (!d) return <Wait why={p.why} />
  return <div className="sx-page p-perps">
    <Tile name="Par plateforme" area="pl" note={`${tr('positions ouvertes')} ${usd(d.oi_usd)}`}><table><thead><tr><th>Plateforme</th><th className="n">Prix</th><th className="n">Écart au comptant</th><th className="n">Financement</th><th className="n">Par an</th><th className="n">Positions ouvertes</th><th className="n">Comptes acheteurs</th></tr></thead><tbody>{d.venues.map(v => <tr key={v.venue}><td><b>{v.venue}</b></td><td className="n">{num(v.mark, 2)}</td><td className={'n ' + tone(v.basis_bp)}>{`${num(v.basis_bp, 1)} pb`}</td><td className={'n ' + tone(v.funding_pct)}>{`${num(v.funding_pct, 4)}% / ${v.hours} h`}</td><td className={'n ' + tone(v.year_pct)}>{`${num(v.year_pct, 1)}%`}</td><td className="n">{usd(v.oi_usd)}</td><td className="n">{v.long_pct == null ? '–' : `${num(v.long_pct, 0)}%`}</td></tr>)}</tbody></table><p className="note">Financement positif : les acheteurs paient les vendeurs.{d.missing.length > 0 && ` ${tr('Sans réponse :')} ${d.missing.join(', ')}.`}</p></Tile>
    <Tile name="Positions ouvertes" area="oi" note="20 jours, en dollars">{x ? <div className="fill"><Lines label="Positions ouvertes" rows={[{ name: 'Positions', values: x.oi_usd, color: ink('--series') }]} at={at} say={v => brief(v)} area /></div> : <Wait why={h.why} />}</Tile>
    <Tile name="Comptes acheteurs" area="lo" note="part des comptes, en %">{x ? <div className="fill"><Lines label="Comptes acheteurs" rows={[{ name: 'Acheteurs', values: x.long_pct, color: ink('--lineA') }]} base={50} at={at} say={v => num(v, 0) + '%'} /></div> : <Wait why={h.why} />}</Tile>
    <Tile name="Financement" area="fi" note="en %, à chaque versement">{x ? <div className="fill"><Bars label="Financement" v={x.funding.pct} names={x.funding.time.map(t => new Date(t * 1000).toISOString().slice(5, 10))} every={9} say={v => num(v, 3)} /></div> : <Wait why={h.why} />}</Tile>
    <Tile name="Liquidations" area="li" note={d.liquidations_from}><table><thead><tr><th>Heure</th><th>Position</th><th className="n">Prix</th><th className="n">Montant</th></tr></thead><tbody>{d.liquidations.slice(0, 60).map((l, i) => <tr key={i}><td>{l.at.slice(11, 19)}</td><td className={l.side === 'long' ? 'down' : 'up'}>{l.side === 'long' ? 'Acheteur' : 'Vendeur'}</td><td className="n">{num(l.price, 2)}</td><td className="n">{usd(l.usd)}</td></tr>)}</tbody></table></Tile></div>
}

function Options({ coin }: { coin: string }) {
  const [expiry, setExpiry] = useState(''), o = useFeed<Opt>(`/openfeeds/options?coin=${coin}${expiry ? '&expiry=' + expiry : ''}`, 60), d = o.data
  if (!d) return <Wait why={o.why} />
  const e = d.expiries.find(x => x.expiry === d.expiry), f = e?.forward ?? 0, near = d.chain.filter(k => k.strike > f * .55 && k.strike < f * 1.7), iv = near.map(k => (k.strike >= f ? k.call?.iv : k.put?.iv) ?? null), most = Math.max(1, ...near.flatMap(k => [k.call?.oi ?? 0, k.put?.oi ?? 0]))
  return <div className="sx-page p-opts">
    <Tile name="Échéances" area="ec" note={d.source}><table><thead><tr><th>Échéance</th><th className="n">Prix à terme</th><th className="n">Volatilité</th><th className="n">Put / call</th><th className="n" title={tr("Prix où le plus d'options expirent sans valeur. Ce n'est pas une prévision.")}>Douleur max</th></tr></thead><tbody>{d.expiries.map(x => <tr key={x.expiry} className={'pick' + (x.expiry === d.expiry ? ' on' : '')} onClick={() => setExpiry(x.expiry)}><td><button className="link" onClick={() => setExpiry(x.expiry)}>{x.expiry}</button></td><td className="n">{num(x.forward, 0)}</td><td className="n">{`${num(x.iv, 1)}%`}</td><td className="n">{num(x.put_call)}</td><td className="n">{num(x.max_pain, 0)}</td></tr>)}</tbody></table></Tile>
    <Tile name="Structure par échéance" area="st" note="volatilité à la monnaie"><div className="fill"><Lines label="Structure par échéance" rows={[{ name: 'Volatilité', values: d.expiries.map(x => x.iv), color: ink('--series') }]} at={d.expiries.map(x => x.expiry)} say={v => num(v, 0) + '%'} /></div></Tile>
    <Tile name="Sourire de volatilité" area="so" note={d.expiry}><div className="fill"><Lines label="Sourire de volatilité" rows={[{ name: 'Volatilité', values: iv, color: ink('--lineA') }]} at={near.map(k => num(k.strike, 0))} say={v => num(v, 0) + '%'} /></div></Tile>
    <Tile name="Chaîne d'options" area="ch" note={`${d.expiry}, ${tr('prix à terme')} ${num(f, 0)}`}><table className="chain"><thead><tr><th className="n">Contrats call</th><th className="n">Volatilité</th><th className="n">Call</th><th className="n">Prix d'exercice</th><th className="n">Put</th><th className="n">Volatilité</th><th className="n">Contrats put</th></tr></thead><tbody>{near.map((k, i) => <tr key={k.strike} className={k.strike >= f && near[i - 1]?.strike < f ? 'money' : ''}><td className="n" style={{ background: `linear-gradient(to left, color-mix(in srgb, var(--up) 26%, transparent) ${(k.call?.oi ?? 0) / most * 100}%, transparent 0)` }}>{num(k.call?.oi, 0)}</td><td className="n">{num(k.call?.iv, 1)}</td><td className="n">{num(k.call?.mark, 0)}</td><td className="n"><b>{num(k.strike, 0)}</b></td><td className="n">{num(k.put?.mark, 0)}</td><td className="n">{num(k.put?.iv, 1)}</td><td className="n" style={{ background: `linear-gradient(to right, color-mix(in srgb, var(--down) 26%, transparent) ${(k.put?.oi ?? 0) / most * 100}%, transparent 0)` }}>{num(k.put?.oi, 0)}</td></tr>)}</tbody></table></Tile></div>
}

function OnChain({ coin }: { coin: string }) {
  const o = useFeed<Chain>(`/openfeeds/onchain?coin=${coin}`, 1800), d = o.data; if (!d) return <Wait why={o.why} />
  const fear = d.fear_greed.values.at(-1), charts: [string, string[], (number | null)[], (v: number) => string][] = [...Object.entries(d.chain.series).filter(([k]) => k !== 'PriceUSD').map(([k, s]): [string, string[], (number | null)[], (v: number) => string] => [s.label, d.chain.time, s.values, v => k === 'CapMVRVCur' ? num(v) : k === 'FeeTotNtv' ? num(v, 1) : k === 'HashRate' ? num(v / 1e6, 0) + ' EH/s' : brief(v)]), ['Stablecoins en circulation', d.stablecoins.time, d.stablecoins.usd, v => brief(v) + '$'], ['Argent déposé dans la finance décentralisée', d.locked.time, d.locked.usd, v => brief(v) + '$']]
  return <div className="sx-page p-chain"><Tile name="Peur et avidité" note={d.fear_greed.credit}><div className="dials"><Dial value={(fear ?? 0) / 100} tone={fear == null ? '' : fear < 25 ? 'down' : fear > 75 ? 'up' : 'warn'} big={num(fear, 0)} small="sur 100" /></div><div className="fill"><Lines label="Peur et avidité" rows={[{ name: 'Indice', values: d.fear_greed.values, color: ink('--lineA') }]} base={50} at={d.fear_greed.time} say={v => num(v, 0)} /></div></Tile>
    {charts.map(([name, at, values, say]) => <Tile key={name} name={name} note={`${say(values.filter((v): v is number => v != null).at(-1) ?? 0)} · ${at === d.chain.time ? 'Coin Metrics' : 'DefiLlama'}`}><div className="fill"><Lines label={name} rows={[{ name, values, color: ink('--series') }]} at={at} say={say} area /></div></Tile>)}</div>
}

function Official() {
  const n = useFeed<News>('/openfeeds/news?limit=120', 300), [only, setOnly] = useState(''), d = n.data; if (!d) return <Wait why={n.why} />
  return <div className="sx-page p-news"><Tile name="Sources officielles" area="so"><div className="picks sources"><button aria-pressed={!only} onClick={() => setOnly('')}>Toutes</button>{d.sources.map(s => <button key={s.id} aria-pressed={only === s.label} onClick={() => setOnly(s.label)}>{s.label}</button>)}</div>{d.missing.length > 0 && <p className="note">{`${tr('Sans réponse :')} ${d.missing.join(', ')}.`}</p>}</Tile>
    <Tile name="Publications" area="pu" note="dans la langue d'origine"><table><tbody>{d.items.filter(x => !only || x.label === only).map((x, i) => <tr key={i}><td>{day(x.at)}</td><td>{x.zone}</td><td>{x.label}</td><td>{ok(x.link) ? <a href={x.link} target="_blank" rel="noreferrer noopener">{x.title}<ExternalLink size={12} /></a> : x.title}</td></tr>)}</tbody></table></Tile></div>
}

function People({ ticker }: { ticker: string }) {
  const f = useFeed<In>(`/openfeeds/insiders?ticker=${encodeURIComponent(ticker)}`, 1800), d = f.data; if (!d) return <Wait why={f.why} />
  const who = [...Map.groupBy(d.trades.filter(t => t.code === 'P' || t.code === 'S'), t => t.person)].map(([name, l]) => ({ name, role: l[0].role, n: l.length, net: l.reduce((x, t) => x + (t.code === 'P' ? 1 : -1) * (t.value ?? 0), 0) })).sort((x, y) => Math.abs(y.net) - Math.abs(x.net)), most = Math.max(1, ...who.map(x => Math.abs(x.net))), all = (d.buys.usd ?? 0) + (d.sells.usd ?? 0)
  return <div className="sx-page p-people"><Tile name={d.company} area="re" note="déclarations officielles à la SEC">
      <div className="duel"><div><small>Achats en bourse</small><b className={d.buys.trades ? 'up' : ''}>{d.buys.trades ? usd(d.buys.usd) : tr('aucun')}</b><span>{d.buys.trades ? `${d.buys.trades} ${tr(d.buys.trades > 1 ? 'opérations' : 'opération')}` : '–'}</span></div><div><small>Ventes en bourse</small><b className={d.sells.trades ? 'down' : ''}>{d.sells.trades ? usd(d.sells.usd) : tr('aucun')}</b><span>{d.sells.trades ? `${d.sells.trades} ${tr(d.sells.trades > 1 ? 'opérations' : 'opération')}` : '–'}</span></div>{all > 0 && <i><u style={{ width: `${(d.buys.usd ?? 0) / all * 100}%` }} /></i>}</div>
      <dl className="pairs"><div><dt>Déclarations lues</dt><dd>{d.forms}</dd></div><div><dt>Depuis le</dt><dd>{d.first}</dd></div></dl></Tile>
    <Tile name="Qui a le plus bougé" area="wh" note="achats moins ventes">{who.length ? <div className="movers">{who.map(x => <div key={x.name}><b>{x.name}</b><em className={x.net >= 0 ? 'up' : 'down'}>{usd(x.net)}</em><small>{x.role}</small><i><u className={x.net >= 0 ? 'up' : 'down'} style={{ width: `${Math.abs(x.net) / most * 100}%` }} /></i></div>)}</div> : <Empty>Aucun achat ni vente en bourse sur la période.</Empty>}<p className="note">Un dirigeant vend souvent pour payer ses impôts ou selon un plan fixé d'avance. Un achat en bourse avec son argent dit plus.</p></Tile>
    <Tile name="Opérations des dirigeants" area="op"><table><thead><tr><th>Date</th><th>Connu le</th><th>Personne</th><th>Rôle</th><th>Opération</th><th className="n">Actions</th><th className="n">Prix</th><th className="n">Montant</th></tr></thead><tbody>{d.trades.map((t, i) => <tr key={i}><td>{t.date}</td><td>{day(t.known)}</td><td>{ok(t.link) ? <a href={t.link} target="_blank" rel="noreferrer noopener">{t.person}</a> : t.person}</td><td>{t.role}</td><td className={t.code === 'P' ? 'up' : t.code === 'S' ? 'down' : ''}><span>{t.label}</span>{t.planned && <small> {tr('prévu')}</small>}</td><td className="n">{num(t.shares, 0)}</td><td className="n">{num(t.price)}</td><td className="n">{usd(t.value)}</td></tr>)}</tbody></table></Tile></div>
}
