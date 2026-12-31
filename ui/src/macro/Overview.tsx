import { useState } from 'react'
import { num } from '../api'
import { lookNow } from '../design'
import type { Ctx } from '../App'
import { Net, type Input } from '../Net'
import { Empty, Strip, Tile, type Figure } from '../Kit'
import { locale, tr } from '../lang'
import { ASSET, GROUPS, KEYS, MOVES } from './names'
import { Box, Countdown, Quadrant, REGIMES, Spark, bp, dated, short, signed, useClock, usePart, when, type Event, type Calendar, type Key, type Part } from './kit'

const SOURCES = ['curve', 'euro', 'prices', 'spending', 'jobs', 'claims', 'output', 'activity', 'industry', 'shops', 'reserve', 'money', 'funding', 'parked', 'cash', 'conditions', 'stress', 'bonds', 'lending', 'volatility', 'assets'] as const
const PARTS: [string, string][] = [['output', 'Croissance'], ['unemployment', 'Emploi'], ['core_pce', 'Inflation'], ['retail', 'Consommation'], ['y10', 'Taux longs'], ['net', 'Liquidité'], ['conditions', 'Crédit'], ['vix', 'Volatilité']]
export const figure = (k: Key, v = k.value) => `${num(v, k.digits)}${k.unit === '%' ? '%' : k.unit ? ' ' + tr(k.unit) : ''}`

const MARKETS: [string, string[]][] = [['Actions', ['spx', 'rut']], ['Taux', ['us2', 'us10', 'us30']], ['Devises', ['dollar', 'EURUSD', 'USDJPY', 'GBPUSD']], ['Matières premières', ['gold', 'wti', 'gas']], ['Crypto', ['btc', 'eth']]]

/** One group at a time, so that every line of it is on screen: the value, what moved, and where it stands among ten years. */
function Board({ all }: { all: Key[] }) {
  const [on, set] = useState('rates'), rows = all.filter(k => k.group === on), far = (g: string) => all.filter(k => k.group === g && k.rank != null && (k.rank >= 90 || k.rank <= 10)).length
  return <div className="mh-board"><nav className="sx-tabs">{GROUPS.map(([g, name]) => <button key={g} aria-pressed={g === on} onClick={() => set(g)}>{name}{far(g) > 0 && <i title={tr('Valeurs rares sur 10 ans')}>{far(g)}</i>}</button>)}</nav>
    <div><table><thead><tr><th>Indicateur</th><th className="n">Dernier</th><th className="n" title="Depuis la valeur précédente">Écart</th><th className="n">1 mois</th><th className="n">1 an</th><th title="Part des valeurs plus basses sur 10 ans. En couleur : au-dessus de 90 ou en dessous de 10.">Place sur 10 ans</th><th>2 ans</th></tr></thead>
      <tbody>{rows.map(k => { const rare = k.rank != null && (k.rank >= 90 || k.rank <= 10); return <tr key={k.id} title={`${tr(k.source)}${k.published ? `, ${tr('publié le')} ${dated(k.published)}` : ''}`}><td><b>{KEYS[k.id] ?? k.id}</b><small>{k.every === 'day' || k.every === 'week' ? short(k.date) : dated(k.date, k.every)}{k.late && <span className="warn">{`, ${tr('source en retard')}`}</span>}</small></td><td className="n mh-last">{figure(k)}</td>
        {[k.change, k.month, k.year].map((v, i) => <td key={i} className="n">{i === 1 && !['day', 'week'].includes(k.every) ? '' : signed(v, k.digits)}</td>)}
        <td>{k.rank == null ? '–' : <span className={'mh-rank' + (rare ? ' rare' : '')}><i>{Array.from({ length: 20 }, (_, q) => <u key={q} className={q < Math.max(1, Math.round(k.rank! / 5)) ? 'on' : ''} />)}</i><em>{num(k.rank, 0)}</em></span>}</td><td><Spark values={k.line} /></td></tr> })}</tbody></table></div></div>
}

/** Days ahead: the date first, then what comes out. */
function Ahead({ next }: { next: Event[] }) {
  const now = Date.now(), opt = (o: Intl.DateTimeFormatOptions, e: Event) => new Date(e.time).toLocaleString(locale, { ...o, timeZone: e.all_day ? 'America/New_York' : lookNow().zone })
  return <ol className="mh-ahead">{next.map((e, i) => { const d = Math.max(0, Math.round((Date.parse(e.time) - now) / 864e5)); return <li key={i} title={e.title}><time><b>{opt({ day: 'numeric' }, e)}</b><span>{opt({ month: 'short' }, e)}</span></time><div><b>{e.title}</b><span>{`${opt({ weekday: 'long' }, e)}${e.all_day ? '' : `, ${opt({ hour: '2-digit', minute: '2-digit' }, e)}`}`}</span></div><em>{d ? `${tr('dans')} ${d} ${tr('j')}` : "aujourd'hui"}</em></li> })}</ol>
}

/** How the two ends of the curve moved. The small line joins the 2-year move to the 10-year one: it climbs when the curve steepens. */
function Shift({ moves }: { moves: Record<string, { name: string; short: number; long: number }> }) {
  const rows = ([['day', 'Un jour'], ['week', 'Une semaine'], ['month', 'Un mois'], ['quarter', 'Trois mois'], ['year', 'Un an']] as const).filter(([k]) => moves[k])
  return <table className="curve-moves"><thead><tr><th>Sur</th><th className="n">2 ans</th><th className="n">10 ans</th><th>Pente</th></tr></thead><tbody>{rows.map(([k, l]) => { const m = moves[k], top = Math.max(Math.abs(m.short), Math.abs(m.long), 1e-9), Y = (v: number) => 12 - v / top * 8; return <tr key={k} title={tr(MOVES[m.name][1])}><td><b>{l}</b><small>{MOVES[m.name][0]}</small></td><td className="n">{bp(m.short)}</td><td className="n">{bp(m.long)}</td><td><svg viewBox="0 0 44 24" aria-hidden="true"><path d="M2 12H42" stroke="var(--edge)" strokeDasharray="2 3" /><path d={`M4 ${Y(m.short)}L40 ${Y(m.long)}`} stroke="var(--strong)" strokeWidth="1.6" /><circle cx="4" cy={Y(m.short)} r="2.3" fill="var(--strong)" /><circle cx="40" cy={Y(m.long)} r="2.3" fill="var(--strong)" /></svg></td></tr> })}</tbody></table>
}

/** Same three periods for every market, shaded by how large the move is for that period. */
function Heat({ rows }: { rows: any[] }) {
  const cell = (v: number | null, top: number, i: number) => <td key={i} className="n" style={v == null ? undefined : { background: `color-mix(in srgb, var(--${v >= 0 ? 'up' : 'down'}) ${Math.round(6 + Math.min(1, Math.abs(v) / top) * 44)}%, transparent)` }}>{v == null ? '–' : signed(v * 100, 1, '%')}</td>
  return <table className="mh-heat"><thead><tr><th /><th className="n">1 jour</th><th className="n">1 mois</th><th className="n">Année</th></tr></thead>{MARKETS.map(([g, ids]) => { const l = ids.map(id => rows.find(r => r.id === id)).filter(Boolean); return l.length > 0 && <tbody key={g}><tr><th colSpan={4}>{g}</th></tr>{l.map(r => <tr key={r.id}><td>{ASSET[r.label] ?? r.label}</td>{[r.day, r.month, r.ytd].map((v, i) => cell(v, [.03, .1, .3][i], i))}</tr>)}</tbody> })}</table>
}

export function Overview(_: Ctx) {
  const got = Object.fromEntries(SOURCES.map(s => [s, usePart(s)])) as Record<(typeof SOURCES)[number], Part | undefined>, cycle = usePart('cycle'), cal = usePart<Calendar>('calendar'), now = useClock()
  const seen = new Set<string>(), all = SOURCES.flatMap(s => got[s]?.keys ?? []).filter(k => !seen.has(k.id) && seen.add(k.id)), of = (id: string) => all.find(k => k.id === id), wait = SOURCES.filter(s => !got[s]).length, dead = SOURCES.filter(s => got[s] && !got[s]!.ok)
  const c = got.curve, f = got.funding, spx = got.assets?.rows?.find((r: any) => r.id === 'spx'), said = (id: string) => { const k = of(id); return k ? figure(k) : '–' }, slope = of('2s10s')
  const list: Figure[] = [['Fed, fourchette', f?.ok ? `${num(f.low)}–${num(f.high)}%` : '–'], ['Taux 2 ans', said('y2')], ['Taux 10 ans', said('y10')], ['Pente 2-10 ans', slope ? `${bp(slope.value)} ${tr('pb')}` : '–'], ['Taux réel 10 ans', said('real10')], ['PCE sous-jacent', said('core_pce')], ['Chômage', said('unemployment')], ['PIB, rythme annuel', said('gdp')], ['VIX', said('vix')], ['S&P 500, un mois', spx?.month != null ? signed(spx.month * 100, 1, '%') : '–', spx?.month]]
  const next = (cal?.events ?? []).filter(e => e.high && Date.parse(e.time) + (e.all_day ? 864e5 : 0) > now), first = next.find(e => !e.all_day), path = cycle?.path, last = path?.at(-1)
  // What each part of the economy says: its value, how it moved in a year, where it stands among ten years.
  const parts: Input[] = PARTS.map(([id, name]) => { const k = of(id); if (!k) return { name, off: true, note: 'Chargement…' }
    const far = k.rank != null && (k.rank >= 90 || k.rank <= 10), y = k.year
    return { name, value: figure(k), note: KEYS[id], side: k.rank != null ? `${tr('rang')} ${num(k.rank, 0)}` : '', share: k.rank != null ? Math.max(.02, k.rank / 100) : 0, tone: far ? 'warn' : y ? y > 0 ? 'rise' : 'fall' : '', title: `${tr(KEYS[id])} : ${figure(k)}. ${tr('Sur un an')} ${signed(k.year, k.digits)}. ${tr('Rang sur 10 ans')} ${k.rank != null ? num(k.rank, 0) : '–'}` } })
  return <div className="sx-page p-mx-home"><Strip list={list} />
    <Tile name="Synthèse" area="sy" cls="mx" note="chaque mesure entre dans le réseau. Orange quand sa valeur est rare sur 10 ans"><Net small="Régime" big={last ? tr(REGIMES[last.name]) : '…'} note={last ? `${tr('Activité')} ${signed(last.growth)}, ${tr('inflation')} ${signed(last.inflation, 1)} pt` : undefined} nodes={parts} /></Tile>
    <Box name="Régime économique" area="re" of={cycle} from="Fed de Chicago et BLS" extra={last && tr(REGIMES[last.name])} why="À droite, l'activité dépasse sa tendance. En haut, l'inflation accélère. Le point foncé est le dernier mois connu, la trace montre un an.">{() => <Quadrant path={path} />}</Box>
    <Tile name="Tableau de bord" area="ta" cls="mx" note={wait ? 'Chargement…' : dead.length ? `${dead.length} ${tr(dead.length > 1 ? 'sources absentes' : 'source absente')}` : 'sources officielles'}>
      {all.length ? <Board all={all} /> : <Empty>Chargement…</Empty>}</Tile>
    <Box name="Mouvement de la courbe" area="mo" of={c} from="Trésor" extra="en points de base">{() => <Shift moves={c!.moves} />}</Box>
    <Tile name="Prochaines annonces" area="ag" cls="mx" note="heure locale">{first && <div className="next"><span>{first.title}</span><b><Countdown to={first.time} /></b><small>{when(first)}</small></div>}<Ahead next={next.filter(e => e !== first).slice(0, 14)} />{!next.length && <Empty>{cal ? 'Rien de prévu.' : 'Chargement…'}</Empty>}</Tile>
    <Box name="Marchés" area="ma" of={got.assets} from="fin de journée">{() => <Heat rows={got.assets!.rows} />}</Box>
  </div>
}
