import { useEffect, useMemo, useState } from 'react'
import { api, brief, num } from './api'
import { bigFrom, clock, digits, KEEP, lasted, orders, price, qty, sum, useDesk, walls, type Desk } from './flowdata'
import { Heat } from './FlowHeat'
import { Ladder } from './FlowLadder'
import { Prints } from './FlowPrint'
import { Empty, Group, Tabs, Tile, tone, type Figure } from './Kit'
import { tr } from './lang'
import './flow.css'

const VENUES = [['hyperliquid', 'Hyperliquid'], ['binance', 'Binance'], ['coinbase', 'Coinbase'], ['kraken', 'Kraken'], ['okx', 'OKX'], ['bybit', 'Bybit']]
const COINS = ['BTC', 'ETH', 'SOL', 'XRP', 'DOGE', 'BNB', 'ADA', 'LINK', 'AVAX', 'LTC']
const KINDS = [['crypto', 'Crypto'], ['indices', 'Indices'], ['metals', 'Métaux'], ['energy', 'Énergie'], ['forex', 'Devises'], ['stocks', 'Actions']]
const NAMES: Record<string, string> = { SP500: 'S&P 500', XYZ100: 'Nasdaq 100', GOLD: 'Or', SILVER: 'Argent', COPPER: 'Cuivre', PLATINUM: 'Platine', PALLADIUM: 'Palladium', CL: 'Pétrole WTI', BRENTOIL: 'Pétrole Brent', NATGAS: 'Gaz naturel', EUR: 'Euro', JPY: 'Yen', GBP: 'Livre sterling', JP225: 'Nikkei 225', KR200: 'Kospi 200' }
type Perp = { coin: string; kind: string; place: string; volume_usd: number | null }
const usd = (v: number | null | undefined) => v == null ? '–' : v > 0 && v < .5 ? '<1$' : (v >= 1e3 && v < 1e6 ? num(v / 1e3, v < 1e4 ? 1 : 0) + 'K' : brief(v)) + '$'
const saved = (k: string, d: string) => localStorage.getItem('flow-' + k) || d
const called = (coin: string) => { const s = coin.split(':').at(-1)!; return NAMES[s] ? `${tr(NAMES[s])} (${s})` : s }

/** Which exchange and which market. Each exchange keeps its last market. */
export function usePlace() {
  const [venue, setVenue] = useState(() => saved('venue', 'binance')), [coin, setCoin] = useState(() => saved('coin', 'BTC')), [perp, setPerp] = useState(() => saved('perp', 'BTC')), hyper = venue === 'hyperliquid'
  const keep = (k: string, v: string, set: (v: string) => void) => { localStorage.setItem('flow-' + k, v); set(v) }
  return { venue, hyper, coin, perp, pair: hyper ? perp : `${coin}/${venue === 'coinbase' || venue === 'kraken' ? 'USD' : 'USDT'}`, setVenue: (v: string) => keep('venue', v, setVenue), setMarket: (v: string) => hyper ? keep('perp', v, setPerp) : keep('coin', v, setCoin) }
}

export function Pick(p: ReturnType<typeof usePlace>) {
  const [list, setList] = useState<Perp[]>([])
  useEffect(() => { let on = true; if (p.hyper) api<{ perps: Perp[] }>('/hyperliquid?limit=1000').then(r => on && setList(r.perps)).catch(() => {}); return () => { on = false } }, [p.hyper])
  const kinds = KINDS.map(([k, label]) => [label, list.filter(x => x.kind === k && (x.volume_usd ?? 0) > 1e4).slice(0, 60)] as const).filter(([, l]) => l.length), known = list.some(x => x.coin === p.perp && kinds.some(([, l]) => l.includes(x)))
  return <Group name="Marché"><label>Plateforme<select className="flow-venue" value={p.venue} onChange={e => p.setVenue(e.target.value)}>{VENUES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
    <label>Actif<select value={p.hyper ? p.perp : p.coin} onChange={e => p.setMarket(e.target.value)}>{!p.hyper ? COINS.map(x => <option key={x}>{x}</option>) : <>{!known && <option value={p.perp}>{called(p.perp)}</option>}{kinds.map(([label, l]) => <optgroup key={label} label={tr(label)}>{l.map(x => <option key={x.coin} value={x.coin}>{called(x.coin) + (x.coin.includes(':') && !x.coin.startsWith('xyz:') ? `, ${x.place}` : '')}</option>)}</optgroup>)}</>}</select></label></Group>
}

const SPANS = [['120', '2 min'], ['300', '5 min'], ['1200', '20 min']] as const, EACH = [['0', 'Auto'], ['10', '10 s'], ['60', '1 min'], ['300', '5 min']] as const

export function FlowDesk({ venue, pair }: { venue: string; pair: string }) {
  const { desk, why } = useDesk(venue, pair), [span, setSpan] = useState<typeof SPANS[number][0]>('1200'), [each, setEach] = useState<typeof EACH[number][0]>('0'), last = desk?.shots.at(-1)
  const big = useMemo(() => desk ? walls(desk.shots, desk.step) : [], [desk?.shots])
  if (!desk || !last) return <Empty>{why || 'Connexion au carnet…'}</Empty>
  const f = desk.facts, dec = digits(desk.step), flow = sum(desk.trades, (desk.now - 60) * 1000), late = (desk.silent ?? 0) > desk.every * 3 + 4, state = why ? 'cut' : late ? 'late' : 'on'
  const figures: Figure[] = [
    ...(f.day_pct != null ? [['Sur 24 h', `${f.day_pct > 0 ? '+' : ''}${num(f.day_pct, 2)}%`, f.day_pct] as Figure] : []), ...(f.volume_usd != null ? [['Volume 24 h', usd(f.volume_usd)] as Figure] : []),
    ...(f.high ? [['Plus haut 24 h', price(f.high, dec)] as Figure] : []), ...(f.low ? [['Plus bas 24 h', price(f.low, dec)] as Figure] : []),
    ...(f.funding_pct != null ? [['Financement par heure', `${num(f.funding_pct, 4)}%`] as Figure, ['Soit par an', `${num(f.year_pct, 1)}%`] as Figure] : []), ...(f.oi_usd != null ? [['Positions ouvertes', usd(f.oi_usd)] as Figure] : []), ...(f.oracle ? [["Prix de l'indice", price(f.oracle, dec)] as Figure] : []),
    ['Volume 1 min', usd(flow.buy + flow.sell)], ['Delta 1 min', `${flow.buy > flow.sell ? '+' : flow.buy < flow.sell ? '−' : ''}${usd(Math.abs(flow.buy - flow.sell))}`, flow.buy - flow.sell]]
  return <div className="sx-page p-flow">
    <dl className="sx-strip flow-strip"><div className="flow-now"><dt>{called(venue === 'hyperliquid' ? pair : pair.split('/')[0]) + (venue === 'hyperliquid' ? '' : ' / ' + pair.split('/')[1])}</dt><dd>{price(last.mid, last.mid >= 1000 ? Math.max(1, dec) : dec + 1)}</dd></div>
      {figures.map(([a, b, t]) => <div key={a}><dt>{a}</dt><dd className={tone(t)}>{b}</dd></div>)}
      <div className={'flow-state flow-' + state} title={why || undefined}><dt><i />{state === 'on' ? 'En direct' : state === 'late' ? 'En retard' : 'Coupé, nouvel essai'}</dt><dd>{state === 'on' ? <>{`${desk.delay_ms ?? '–'} ms`}<small>{desk.how === 'websocket' ? 'flux continu' : `${tr('lu toutes les')} ${desk.every} s`}</small></> : `${lasted(desk.silent ?? 0)}`}</dd></div></dl>
    <Tile name="Carnet dans le temps" area="he" note={<span className="flow-note"><span className="legend-row"><span><i style={{ background: 'var(--up)' }} />achats en attente</span><span><i style={{ background: 'var(--down)' }} />ventes en attente</span><span><i className="flow-dot" />gros ordre exécuté</span></span><Tabs list={SPANS} on={span} set={setSpan} /></span>}><Heat desk={desk} span={Math.min(KEEP, +span)} /></Tile>
    <Tile name="Carnet d'ordres" area="la" note={`${tr('en')} ${desk.unit}`}><Ladder desk={desk} big={big} /></Tile>
    <Tile name="Ventes et achats à chaque prix" area="fo" note={<span className="flow-note"><span className="legend-row"><span><i className="flow-box" />prix le plus échangé</span></span><Tabs list={EACH} on={each} set={setEach} /></span>}>{desk.trades.length ? <Prints desk={desk} every={+each} /> : <Empty>Les transactions s'enregistrent à partir de maintenant.</Empty>}</Tile>
    <div className="flow-side"><Force desk={desk} /><Big desk={desk} big={big} /><Trades desk={desk} dec={Math.max(dec, digits(Math.max(1e-8, last.ask - last.bid || desk.step)))} /></div></div>
}

/** Buyers against sellers: orders waiting by distance, then what was really traded. */
function Force({ desk }: { desk: Desk }) {
  const rows: [string, { buy: number; sell: number } | null][] = [...Object.entries(desk.near).sort((a, b) => +a[0] - +b[0]).map(([k, v]): [string, typeof v] => [`± ${k}%`, v]), ...[[60, '1 min'], [300, '5 min']].map(([s, l]): [string, { buy: number; sell: number } | null] => [`${l}`, desk.trades.length && desk.trades[0][0] <= (desk.now - +s) * 1000 + 5000 ? sum(desk.trades, (desk.now - +s) * 1000) : null])]
  return <Tile name="Acheteurs contre vendeurs" cls="flow-force" note="en dollars"><div className="flow-bars">{rows.map(([k, v], i) => { const all = v ? v.buy + v.sell : 0, share = all ? v!.buy / all : .5; return <div key={k} className={i === rows.length - 2 ? 'flow-first' : ''}>
    <span>{k}</span>{v && all ? <><em>{usd(v.buy)}</em><i title={`${Math.round(share * 100)}% ${tr('acheteurs')}`}><u style={{ width: `${share * 100}%` }} /></i><em>{usd(v.sell)}</em><b className={share >= .5 ? 'up' : 'down'}>{`${Math.round(Math.max(share, 1 - share) * 100)}%`}</b></> : <small>{i < rows.length - 2 ? rows.slice(i + 1, -2).some(x => x[1]) ? 'prix trop groupés ici' : 'plus loin que le carnet reçu' : 'pas encore assez de temps'}</small>}</div> })}</div></Tile>
}

function Big({ desk, big }: { desk: Desk; big: ReturnType<typeof walls> }) {
  const dec = digits(desk.step), list = big.slice(0, 5).sort((a, b) => b.price - a.price)
  return <Tile name="Plus gros ordres en attente" cls="flow-walls" note={<span className="legend-row"><span><i style={{ background: 'var(--warn)' }} />3 fois l'habituel</span></span>}>{<table><thead><tr><th>Prix</th><th className="n">Montant</th><th className="n">Distance</th><th className="n" title="Présent sans interruption depuis">Depuis</th></tr></thead><tbody>{list.map(x => <tr key={x.side + ' ' + x.price}><td className={x.side > 0 ? 'up' : 'down'}>{price(x.price, dec)}</td><td className={'n' + (x.heavy ? ' warn' : '')}>{usd(x.usd)}</td><td className="n">{`${x.far > 0 ? '+' : '−'}${num(Math.abs(x.far), 2)}%`}</td><td className="n">{(x.whole ? '> ' : '') + lasted(x.age)}</td></tr>)}</tbody></table>}</Tile>
}

function Trades({ desk, dec }: { desk: Desk; dec: number }) {
  const [only, setOnly] = useState<'all' | 'big'>('all'), all = useMemo(() => orders(desk.trades), [desk.trades]), from = useMemo(() => bigFrom(all), [all]), list = (only === 'big' ? all.filter(o => o.usd >= from) : all).slice(-60).reverse()
  return <Tile name="Transactions" cls="flow-tape" note={<span className="flow-note"><Tabs list={[['all', 'Toutes'], ['big', 'Grosses']] as const} on={only} set={setOnly} /></span>}><table><thead><tr><th>Heure</th><th className="n">Prix</th><th className="n">{desk.unit}</th><th className="n">Montant</th></tr></thead><tbody>{list.map((o, i) => <tr key={o.at + '-' + o.side + '-' + i} className={(o.side > 0 ? 'flow-buy' : 'flow-sell') + (o.usd >= from ? ' flow-big' : '')}><td>{clock(o.at / 1000)}</td><td className="n">{price(o.price, dec)}</td><td className="n">{qty(o.amount)}</td><td className="n">{usd(o.usd)}</td></tr>)}</tbody></table>{!list.length && <p className="note">{only === 'big' ? `${tr('Aucune grosse transaction pour le moment.')}` : 'Aucune transaction reçue pour le moment.'}</p>}</Tile>
}
