import { useState, type CSSProperties } from 'react'
import { place } from './clock'
import { num, pct } from './api'
import type { Ctx } from './App'
import { looked } from './Backtest'
import { ink } from './design'
import { Empty, Group, Place, Strip, Tabs, Tile, useAsk } from './Kit'
import { lang, tr } from './lang'
import { Bars, Heat, Plot, grid, path } from './Plots'

type Cell = { key: number; n: number; mean: number; median: number; hit: number; low: number; high: number; excess: number; side: number; net: number; p: number | null; p_all: number | null; n_past: number; n_unseen: number; unseen_net: number | null; unseen_mean: number | null; stable?: boolean; verdict: 'rest' | 'few' | 'luck' | 'unstable' | 'costs' | 'past' | 'kept' }
type Year = { day: number[]; years: number[]; count: number; mean: number[]; low: number[] | null; high: number[] | null; now: { year: number; line: number[] } | null; enough: boolean; up: number }
type Study = { revealed?: boolean; start: string; end: string; cut: string; days: number; cells: number; expected_by_luck: number; looks_good_alone: number; level: number; cost: number; tables: Record<string, { label: string; mean: number; n: number; cells: Cell[] }>; kept: { table: string; key: number; side: number }[]; years: Year | null }

const DAYS = ['lun.', 'mar.', 'mer.', 'jeu.', 'ven.', 'sam.', 'dim.'], SAY = lang === 'fr' ? 'fr-FR' : 'en-GB', month = (m: number) => new Date(Date.UTC(2024, m - 1, 5)).toLocaleDateString(SAY, { month: 'short', timeZone: 'UTC' })
const SESSION = ['Asie', 'Londres', 'New York', 'Soir'], VERDICT: Record<Cell['verdict'], [string, string, string]> = {
  rest: ['Point de comparaison', '', 'Tous les jours qui ne sont pas dans la case étudiée.'], few: ['Trop peu de cas', '', 'Pas assez de jours pour en dire quelque chose.'], luck: ['Hasard possible', '', "Avec autant de cases regardées, le hasard donne facilement un écart pareil."], unstable: ['Pas stable', 'warn', "L'écart change de sens d'une partie de l'histoire à l'autre."],
  costs: ['Mangé par les frais', 'warn', "L'écart est réel mais plus petit que les frais d'un aller-retour."], past: ['Tient sur le passé', '', "Résiste au hasard et aux frais. Reste à le vérifier sur la période jamais vue."], kept: ['Résiste', 'up', "Résiste au hasard, aux frais, et se retrouve sur la période jamais vue."] }
const label = (t: string, k: number) => t === 'hour' ? `${k} h` : t === 'weekday' ? tr(DAYS[k]) : t === 'month' ? month(k) : t === 'session' ? tr(SESSION[k]) : t === 'turn' ? tr(k ? 'Passage de mois' : 'Autres jours') : t === 'holiday' ? tr(k ? 'Veille de férié' : 'Autres jours') : t === 'matrix' ? `${tr(DAYS[Math.floor(k / 24)])} ${k % 24} h` : String(k)
const ORDER = ['hour', 'weekday', 'session', 'month', 'day', 'trading_day', 'turn', 'holiday']

export function Season(c: Ctx) {
  const [clock, setClock] = useState(place), [tab, setTab] = useState('weekday'), unseen = Math.max(.1, c.unseen || .3), [openFor, setOpenFor] = useState(''), reveal = openFor === c.dataset + unseen
  const { r, bad, busy } = useAsk<Study>('/seasonality', c.dataset ? { dataset: c.dataset, clock, money: { ...c.money, currency: undefined }, unseen, reveal } : null, c.dataset)
  const shut = r?.revealed === false, list = ORDER.filter(k => r?.tables[k]), on = r?.tables[tab] ? tab : list[0], t = r?.tables[on], m = r?.tables.matrix, small = (v: number) => pct(v, Math.abs(v) < .0095 ? 3 : 2)
  return <div className="sx-inst rows">{busy && <i className="sx-busy" />}<div className="sx-ribbon"><Group name="Marché"><div className="lab">Marché<Place s={{ dataset: c.dataset, datasets: c.datasets, setDataset: c.openDataset }} /></div><label>Heure de<select value={clock} onChange={e => setClock(e.target.value)}><option value="Paris">Paris</option><option value="New York">New York</option><option value="UTC">UTC</option></select></label></Group><p className="note grow">Cherche si une heure, un jour ou un mois revient assez souvent pour ne pas être un hasard. Aucune habitude ne garantit la suite.</p></div>
    {!r ? <Empty>{bad || (c.dataset ? 'Calcul…' : 'Choisis un marché.')}</Empty> : <div className="sx-page p-season">
      <Strip list={[['Cases regardées', num(r.cells, 0)], ['Bonnes prises seules', num(r.looks_good_alone, 0)], ['Attendues par hasard', num(r.expected_by_luck, 0)], [shut ? 'Tiennent sur le passé' : 'Résistent à tout', String(r.kept.length), r.kept.length ? 1 : null], ['Frais aller-retour', pct(r.cost, 2)], ['Jours étudiés', num(r.days, 0)], ['Jamais vu depuis', r.cut.slice(0, 10)]]} />
      <Tile name="Résultat moyen" area="ba" note={t && `${tr('moyenne générale')} ${small(t.mean)}`}><Tabs list={list.map(k => [k, r.tables[k].label] as const)} on={on} set={setTab} />{t && <div className="fill"><Bars label="Résultat moyen" v={t.cells.map(x => x.mean)} names={t.cells.map(x => label(on, x.key))} say={small} /></div>}</Tile>
      <Tile name={tr(EACH[on] ?? 'Case par case')} area="ta" note={t && <>{shut && <button className="link" title={tr('Ouvre la période jamais vue. À faire une seule fois, quand la stratégie est définitive.')} onClick={() => { setOpenFor(c.dataset + unseen); looked({ dataset: c.dataset, unseen }) }}>Ouvrir la période jamais vue</button>}<span>{`${t.cells.filter(x => x.verdict === 'kept' || x.verdict === 'past').length} / ${t.cells.length} ${tr('retenus')}`}</span></>}>{t && <Habits key={on} table={on} cells={t.cells} level={r.level} shut={shut} say={small} />}</Tile>
      <Tile name="Heure et jour" area="ma" cls="tall-rows" note={m ? 'résultat moyen, en centièmes de %' : undefined}>{m ? <Heat rows={DAYS.map(d => tr(d)).filter((_, i) => m.cells.some(x => Math.floor(x.key / 24) === i))} cols={Array.from({ length: 24 }, (_, i) => String(i))} say={v => num(v * 1e4, 0)} v={DAYS.map((_, i) => i).filter(i => m.cells.some(x => Math.floor(x.key / 24) === i)).map(i => Array.from({ length: 24 }, (_, h) => m.cells.find(x => x.key === i * 24 + h)?.mean ?? null))} on={(i, j) => r.kept.some(k => k.table === 'matrix' && k.key === [...new Set(m.cells.map(x => Math.floor(x.key / 24)))][i] * 24 + j)} /> : <Empty>Il faut des bougies de 4 heures ou moins.</Empty>}</Tile>
      <Tile name="Une année moyenne" area="ye" note={r.years ? `${r.years.count} ${tr(r.years.count > 1 ? 'années entières' : 'année entière')}${r.years.enough ? '' : ', ' + tr('trop peu pour conclure')}` : undefined}>{r.years ? <div className="fill"><Yearly y={r.years} /></div> : <Empty>Il faut au moins une année entière.</Empty>}</Tile>
    </div>}</div>
}

/** Every case as a box, tinted by its average. Under them, the one picked: what it earns and what it has to pass. */
function Habits({ table, cells, level, shut, say }: { table: string; cells: Cell[]; level: number; shut: boolean; say: (v: number) => string }) {
  const [at, setAt] = useState<number>(), name = (k: number) => { const n = label(table, k); return n[0].toUpperCase() + n.slice(1) }
  const order: Cell['verdict'][] = ['kept', 'past', 'costs', 'unstable', 'luck', 'few', 'rest'], x = cells.find(c => c.key === at) ?? [...cells].sort((a, b) => order.indexOf(a.verdict) - order.indexOf(b.verdict) || (a.p_all ?? 1) - (b.p_all ?? 1))[0]
  if (!x) return <Empty>Pas assez de données.</Empty>
  const [word, cls, why] = VERDICT[x.verdict], few = x.verdict === 'few' || x.verdict === 'rest', yes = (ok: boolean | null, v = ''): [string, string] => ok == null ? ['–', ''] : [`${tr(ok ? 'oui' : 'non')}${v ? `, ${v}` : ''}`, ok ? 'up' : 'down']
  const tests: [string, string, [string, string]][] = [['Hors hasard', "Chance qu'un écart pareil vienne du hasard, vu le nombre de cases. Il faut moins de 5%.", yes(few || x.p_all == null ? null : x.p_all <= level, x.p_all == null ? '' : `${tr('hasard')} ${pct(x.p_all, x.p_all < .1 ? 1 : 0)}`)], ['Paie les frais', 'Résultat moyen sur le passé, dans le sens choisi, frais déduits', yes(few ? null : x.net > 0, say(x.net))], ['Stable', 'Même sens dans les deux moitiés du passé', yes(few ? null : x.stable ?? null)], ['Tient ensuite', 'Le même pari, frais déduits, sur la période gardée de côté', shut && x.verdict !== 'rest' ? [tr('fermé'), ''] : yes(x.verdict === 'rest' || x.unseen_net == null ? null : x.unseen_net > 0, x.unseen_net == null ? '' : say(x.unseen_net))]]
  const top = Math.max(...cells.map(c => Math.abs(c.mean)), 1e-9), tight = cells.length > 12, across: Record<string, number> = { hour: 8, day: 8, trading_day: 8, month: 6 }
  const facts: [string, string, string, string?][] = [['Jours comptés', num(x.n, 0), ''], ['Finit en hausse', pct(x.hit, 0), ''], ['Moyenne probable', `${say(x.low)} ${tr('à')} ${say(x.high)}`, '', 'La vraie moyenne est dans cette fourchette 95 fois sur 100'], ...tests.map(([k, t, [v, c]]): [string, string, string, string] => [k, v, c, t])]
  return <><div className={'cz-cal' + (tight ? ' tight' : '')} role="listbox" aria-label="Case par case" style={{ '--n': across[table] ?? cells.length } as CSSProperties}>{cells.map(c => { const held = c.verdict === 'kept' || c.verdict === 'past'; return <button key={c.key} role="option" aria-selected={c === x} className={held ? 'held' : ''} title={tr(VERDICT[c.verdict][0])} style={{ '--c': `var(${c.mean >= 0 ? '--up' : '--down'})`, '--k': `${Math.round(Math.abs(c.mean) / top * 34) + 3}%` } as CSSProperties} onClick={() => setAt(c.key)}><b>{name(c.key)}</b><span>{say(c.mean)}</span>{!tight && <small>{VERDICT[c.verdict][0]}</small>}</button> })}</div>
    <div className="cz-told"><b>{name(x.key)}</b><b className={cls}>{word}</b><span>{why}</span></div>
    <dl className="cz-boxes cz-tests">{facts.map(([k, v, cls, t]) => <div key={k} title={t && tr(t)}><dt>{k}</dt><dd className={cls}>{v}</dd></div>)}</dl></>
}
const EACH: Record<string, string> = { weekday: 'Jour par jour', hour: 'Heure par heure', month: 'Mois par mois', session: 'Séance par séance' }
/** Average year, the range between years, and the current one. */
function Yearly({ y }: { y: Year }) {
  const n = y.day.length, all = [...y.mean, ...(y.low ?? []), ...(y.high ?? []), ...(y.now?.line ?? []), 0], a = Math.min(...all), b = Math.max(...all), pad = (b - a) * .06 || .01, lo = a - pad, hi = b + pad, W = (w: number) => w - 58, when = (i: number) => month(Math.min(12, Math.floor(y.day[i] / 30.44) + 1))
  return <><span className="legend-row pad"><span><i style={{ background: 'var(--series)' }} />Moyenne</span>{y.low && <span><i style={{ background: 'color-mix(in srgb, var(--series) 25%, var(--panel))' }} />8 années sur 10</span>}{y.now && <span><i style={{ background: 'var(--lineA)' }} />{y.now.year}</span>}</span>
    <Plot label="Une année moyenne" deps={[y]} read={(w, _, p) => { if (p.x > W(w)) return null; const i = Math.round(p.x / W(w) * (n - 1)); return [when(i), `${tr('Moyenne')}  ${pct(y.mean[i])}`, ...(y.low ? [`${pct(y.low[i])} ${tr('à')} ${pct(y.high![i])}`] : []), ...(y.now?.line[i] != null ? [`${y.now.year}  ${pct(y.now.line[i])}`] : [])] }}
      draw={(g, w, h) => { const H = h - 20, X = (i: number) => i / (n - 1) * W(w), Y = (v: number) => (hi - v) / (hi - lo) * H; grid(g, w, H, lo, hi, Y, v => pct(v, 0))
        if (y.low) { path(g, y.low, X, Y); for (let i = n - 1; i >= 0; i--) g.lineTo(X(i), Y(y.high![i])); g.fillStyle = ink('--series') + '26'; g.fill() }
        g.strokeStyle = ink('--bench'); g.setLineDash([4, 3]); g.beginPath(); g.moveTo(0, Y(0)); g.lineTo(W(w), Y(0)); g.stroke(); g.setLineDash([])
        path(g, y.mean, X, Y); g.strokeStyle = ink('--series'); g.lineWidth = 2; g.stroke(); if (y.now) { path(g, y.now.line, X, Y); g.strokeStyle = ink('--lineA'); g.stroke() }
        g.fillStyle = ink('--soft'); g.textAlign = 'left'; for (let k = 0; k < 12; k += w < 420 ? 2 : 1) g.fillText(month(k + 1), k / 12 * W(w), h - 8) }} /></>
}
