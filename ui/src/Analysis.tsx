import { useEffect, useMemo, useState, type ReactNode, type CSSProperties } from 'react'
import { place } from './clock'
import { cash, num, pct, type Money, type Spec } from './api'
import type { Ctx } from './App'
import { question } from './Backtest'
import { ink } from './design'
import { Choose, Desk, Empty, Field, Group, Keep, Strip, Tabs, Tile, tone, setting, useAsk, useJob } from './Kit'
import { tr } from './lang'
import { Bars, Bell, date, Fan, grid, Heat, Lines, Plot, type Bins } from './Plots'

type N = number | null
type Rep = { months: { year: number; month: number; value: number }[]; drawdown: number[]; drawdown_time: number[]; hours: number[]; hours_paris: number[]; weekdays: number[]; pnl: number[] }
type Dist = Bins & { p5: number; p50: number; p95: number }
type Monte = { method: string; paths: number; trades: number; limit: number; at: number[]; bands: number[][]; samples: number[][]; real: number[]; final: Dist; drawdown: Dist; loss: number; beyond: number; sizes: { scale: number; median: number; low: number; loss: number; drawdown: number; beyond: number; half: number }[] }
type Reg = { rows: { regime: string; time: number; market: number; trades: number; net: number; win_rate: N; profit_factor: N; average: N; low: N; high: N; enough: boolean; curve: number[] }[]; unknown: number; now: string | null; since: number; time: number[]; price: number[]; kind: number[] }
type Slice = { start: string; end: string; return: number; sharpe: number; drawdown: number; trades: number; win_rate: N; profit_factor: N }
type Solid = { tries: number; checks: { name: string; value: N; state: 'ok' | 'bad' | 'none'; need: string }[]; passed: number; regimes: Reg; periods: { learned: Slice; unseen: Slice; parts: Slice[] }
  costs: { times: number[]; grid: number[][]; break_even: N; double: number; free: boolean }; sensitivity: { rows: { label: string; base: number; points: { value: number; return: number; sharpe: number; drawdown: number; trades: number }[] }[]; tested: number; winners: N }
  exits: { stops: number[]; goals: number[]; grid: number[][]; drawdown: number[][]; stop: number; goal: number; winners: number }; luck: { paths: number; real: number; p: N; median?: number; p95?: number; count?: number[]; low?: number; high?: number } }

const DAYS = ['lun.', 'mar.', 'mer.', 'jeu.', 'ven.', 'sam.', 'dim.'], HOURS = Array.from({ length: 24 }, (_, i) => `${i} h`)
const NAME: Record<string, string> = { up: 'Tendance haussière', down: 'Tendance baissière', calm: 'Calme', choppy: 'Hésitant', wild: 'Très agité' }
const HOW: Record<string, string> = { up: 'ADX à 25 ou plus, le prix monte en ligne droite', down: 'ADX à 25 ou plus, le prix baisse en ligne droite', calm: 'Pas de tendance, volatilité basse', choppy: 'Pas de tendance, volatilité moyenne', wild: 'Volatilité parmi les 10% les plus fortes' }
const KINDS = Object.keys(NAME), MIN = 30 // same as the server
const CHECKS: Record<string, [string, (v: number) => string, string]> = {
  trades: ['Assez de trades', v => String(v), '100 trades ou plus'], unseen: ['Gagne aussi sur la fin de la période', v => num(v), 'facteur de profit au-dessus de 1'], parts: ['Gagne sur plusieurs périodes', v => `${v} / 6`, '4 périodes sur 6'],
  luck: ['Fait mieux que des entrées au hasard', v => pct(v), "moins de 5% de chances d'un hasard"], tries: ["Résiste au nombre d'essais", v => pct(v, 0), '95% ou plus'], costs: ['Supporte des frais doublés', v => pct(v), 'rendement positif'],
  settings: ['Supporte un réglage un peu différent', v => pct(v, 0), '70% des voisins gagnants'], few: ["Ne dépend pas d'une poignée de trades", v => num(v, 0), 'positif sans les 5% meilleurs'], monte_carlo: ["Reste gagnante dans un autre tirage", v => pct(v), 'moins de 5% de tirages perdants'] }
const TABS = [['check', 'Contrôles'], ['monte', 'Monte-Carlo'], ['regimes', 'Régimes de marché'], ['robust', 'Robustesse'], ['size', 'Taille de position'], ['time', 'Heures et jours']] as const

type Test = { dataset: string; spec: Spec; money: Money; unseen: number; reveal: boolean }
type P = { c: Ctx; q: Test }

export function Analysis(c: Ctx) {
  const [tab, setTab] = useState<typeof TABS[number][0]>('check')
  const q = question(c)?.body ?? null
  const [tries, setTries] = useState(1), [bad, setBad] = useState(''), need = tab === 'check' || tab === 'robust', key = JSON.stringify([q, tries])
  const job = useJob<Solid>('robust', e => setBad((e as Error).message)), solid = job.result, share = job.share
  // The long tests run once per strategy, when a screen that needs them is open.
  useEffect(() => {
    if (!q || !need || job.same({ ...q, tries })) return
    const id = setTimeout(() => { setBad(''); job.start('/jobs/robust', { ...q, tries }) }, 250)
    return () => clearTimeout(id)
  }, [key, need, job.busy])
  const wait = bad ? <Empty>{bad}</Empty> : <div className="empty"><span>Contrôles en cours…</span><div className="progress"><i style={{ width: `${(share ?? 0) * 100}%` }} /></div></div>
  return <div className="sx-inst rows"><Desk c={c}>{tab === 'check' && <Group name="Recherche"><Field label="Stratégies essayées" value={tries} min={1} max={1e6} step={10} w={110} set={v => setTries(Math.round(v))} /></Group>}</Desk>
    <div className="tabs-line big"><Tabs list={TABS} on={tab} set={setTab} />{q && q.unseen > 0 && <span className="muted">{q.reveal ? 'Période jamais vue ouverte dans le backtest' : `${pct(q.unseen, 0)} ${tr('de prix jamais vus, exclus de tous ces calculs')}`}</span>}</div>
    {!q ? <Choose c={c} /> : <Keep on={tab} show={{ check: () => solid && !job.busy ? <Check s={solid} go={setTab} cur={c.money.currency ?? '$'} /> : wait, robust: () => solid && !job.busy ? <Robust s={solid} /> : wait, monte: () => <MonteCarlo c={c} q={q} />, regimes: () => <Regimes c={c} q={q} />, size: () => <Sizing c={c} q={q} />, time: () => <Times c={c} q={q} /> }} />}</div>
}

const TO: Record<string, typeof TABS[number][0]> = { luck: 'robust', costs: 'robust', settings: 'robust', monte_carlo: 'monte' }
function Check({ s, go, cur }: { cur: string; s: Solid; go: (t: typeof TABS[number][0]) => void }) {
  const p = s.periods, brief = new Date(p.parts.at(-1)!.end).getTime() - new Date(p.parts[0].start).getTime() < 3e10, at = (t: string) => brief ? t.slice(5, 10) : t.slice(0, 7), d = (x: Slice) => `${at(x.start)} ${tr('à')} ${at(x.end)}`
  return <div className="sx-page p-check">
    <Tile name="Contrôles" area="ch" note={`${s.passed} / ${s.checks.length}`}><ul className="checks">{s.checks.map(k => { const [name, say, need] = CHECKS[k.name]
      return <li key={k.name} className={k.state}><i aria-label={k.state === 'ok' ? 'Réussi' : k.state === 'bad' ? 'Raté' : 'Non mesurable'}>{k.state === 'ok' ? '✓' : k.state === 'bad' ? '×' : '?'}</i><div><b>{name}</b><span>{need}</span></div><em>{k.value == null ? '–' : say(k.value)}{k.name === 'few' && k.value != null ? cur : ''}</em>{TO[k.name] && <button className="link" onClick={() => go(TO[k.name])}>Voir</button>}</li> })}</ul>
      <p className="note">Indique combien de stratégies tu as essayées avant celle-ci : plus il y en a, plus la meilleure doit sa place à la chance. Tout réussir ne promet rien pour la suite.</p></Tile>
    <Tile name="Le début et la fin" area="se" note="70% / 30%"><table><thead><tr><th /><th className="n">Premiers 70%</th><th className="n">Derniers 30%</th></tr></thead><tbody>{([['Période', d], ['Rendement', (x: Slice) => pct(x.return), 'return'], ['Sharpe', (x: Slice) => num(x.sharpe), 'sharpe'], ['Drawdown max', (x: Slice) => pct(x.drawdown)], ['Facteur de profit', (x: Slice) => num(x.profit_factor)], ['Gagnants', (x: Slice) => pct(x.win_rate)], ['Trades', (x: Slice) => String(x.trades)]] as [string, (x: Slice) => string, ('return' | 'sharpe')?][]).map(([l, f, k]) => <tr key={l}><td>{l}</td><td className={'n ' + (k ? tone(p.learned[k]) : '')}>{f(p.learned)}</td><td className={'n ' + (k ? tone(p.unseen[k]) : '')}>{f(p.unseen)}</td></tr>)}</tbody></table></Tile>
    <Tile name="Rendement par période" area="pa" note="six parts égales"><Bars label="Rendement par période" v={p.parts.map(x => x.return)} names={p.parts.map(x => at(x.start))} say={v => pct(v)} /></Tile>
    <Tile name="Régimes de marché" area="re" note={s.regimes.now ? `${tr('En ce moment :')} ${tr(NAME[s.regimes.now]).toLowerCase()}` : undefined}><RegimeTable r={s.regimes} cur={cur} /></Tile>
    <Tile name="Face à des entrées au hasard" area="lu" note={s.luck.paths ? `${s.luck.paths} ${tr('tirages')}` : undefined}><Luck s={s} /></Tile>
  </div>
}
const Luck = ({ s }: { s: Solid }) => { const l = s.luck; return l.count ? <><Bell label="Rendement avec des entrées au hasard" b={{ count: l.count, low: l.low!, high: l.high!, real: l.real }} marks={[[l.median!, 'Médiane']]} say={v => pct(v, 0)} /><p className="note">{tr('Mêmes positions placées à des dates tirées au sort, mêmes stops et mêmes frais.')} {tr('Un tirage fait aussi bien dans')} <b>{pct(l.p)}</b> {tr('des cas.')}</p></> : <Empty>Pas assez de trades.</Empty> }

const METHODS = [['bootstrap', 'Tirage avec remise'], ['blocks', 'Par séries de trades'], ['shuffle', 'Ordre mélangé']] as const
const ABOUT: Record<string, string> = { bootstrap: 'Chaque histoire tire ses trades au hasard parmi les tiens, avec répétition.', blocks: 'Les trades sont tirés par petits groupes : les séries de gains et de pertes sont gardées.', shuffle: "Les mêmes trades dans un autre ordre : l'arrivée ne change pas, le chemin et le drawdown si." }
function MonteCarlo({ c, q }: P) {
  const [method, setMethod] = useState('bootstrap'), [paths, setPaths] = useState(2000), [skip, setSkip] = useState(0), [limit, setLimit] = useState(.2)
  const { r, bad } = useAsk<Monte>('/montecarlo', { ...q, method, paths, skip, limit }, JSON.stringify(q)), marks = useMemo<[[number, string][], [number, string][]]>(() => r ? [[[r.final.p50, 'Médiane'], [r.final.p5, '5% les pires']], [[r.drawdown.p50, 'Médiane'], [r.drawdown.p5, '5% les pires']]] : [[], []], [r])
  return <div className="sx-page p-monte"><div className="sx-ribbon bar" style={{ gridArea: 'op' }}><label>Méthode<select value={method} onChange={e => setMethod(e.target.value)}>{METHODS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label><label>Simulations<select value={paths} onChange={e => setPaths(+e.target.value)}>{[500, 1000, 2000, 5000, 10000].map(n => <option key={n}>{n}</option>)}</select></label>
      <Field label="Trades manqués (%)" value={skip} by={100} step={5} max={.9} w={110} set={setSkip} /><Field label="Drawdown à éviter (%)" value={limit} by={100} step={5} min={.01} max={.99} w={120} set={setLimit} /><p>{ABOUT[method]}</p></div>
    {!r ? <div style={{ gridArea: 'k / k / si / dd' }}><Empty>{bad || 'Simulation…'}</Empty></div> : <>
      <Strip list={[['Rendement médian', pct(r.final.p50), r.final.p50], ['5% les pires, rendement', pct(r.final.p5), r.final.p5], ['Risque de finir en perte', pct(r.loss)], ['Drawdown médian', pct(r.drawdown.p50)], ['5% les pires, drawdown', pct(r.drawdown.p5)], [`${tr('Risque de dépasser')} ${pct(r.limit, 0)}`, pct(r.beyond)], ['Trades par histoire', String(r.trades)]]} />
      <Tile name="Histoires possibles" area="fa" note={<Keys list={[['var(--strong)', 'Backtest réel'], ['var(--series)', 'Médiane'], ['color-mix(in srgb, var(--series) 32%, var(--panel))', '1 sur 2'], ['color-mix(in srgb, var(--series) 14%, var(--panel))', '9 sur 10']]} />}><Fan bands={r.bands} samples={r.samples} real={r.real} at={r.at} /></Tile>
      <Tile name="Rendement final" area="fi" note={`${r.paths} ${tr('simulations')}`}><Bell label="Rendement final des simulations" b={r.final} marks={marks[0]} say={v => pct(v, 0)} split={v => v < 0} /></Tile>
      <Tile name="Drawdown maximal" area="dd"><Bell label="Drawdown maximal des simulations" b={r.drawdown} marks={marks[1]} say={v => pct(v, 0)} split={v => v <= -r.limit} /></Tile>
      <Tile name="Et avec une autre taille de position ?" area="si" note="les plafonds de levier ne sont pas comptés"><table><thead><tr><th>Taille</th><th className="n">Rendement médian</th><th className="n">5% les pires, rendement</th><th className="n">Risque de perte</th><th className="n">5% les pires, drawdown</th><th className="n">{`${tr('Risque de dépasser')} ${pct(r.limit, 0)}`}</th><th className="n">Risque de perdre la moitié</th></tr></thead><tbody>{r.sizes.map(x => <tr key={x.scale} className={x.scale === 1 ? 'on' : ''}><td>{`×${x.scale}`}{q.spec.sl_atr > 0 && <span className="muted"> {`${num(q.money.risk * x.scale * 100)}%`} {tr('par trade')}</span>}</td><td className={'n ' + tone(x.median)}>{pct(x.median)}</td><td className={'n ' + tone(x.low)}>{pct(x.low)}</td><td className="n">{pct(x.loss)}</td><td className="n">{pct(x.drawdown)}</td><td className="n">{pct(x.beyond)}</td><td className="n">{pct(x.half)}</td></tr>)}</tbody></table></Tile></>}
  </div>
}
export const Keys = ({ list }: { list: [string, string][] }) => <span className="legend-row">{list.map(([c, l]) => <span key={l}><i style={{ background: c }} />{l}</span>)}</span>

const HUE: Record<string, string> = { up: 'var(--lineB)', down: 'var(--series)', calm: 'var(--lineC)', choppy: 'var(--bench)', wild: 'var(--lineA)' }
const read = (x: Reg['rows'][number]) => !x.trades ? 'Aucun trade' : !x.enough ? 'Trop peu de trades' : x.low! > 0 ? 'Gagne nettement' : x.high! < 0 ? 'Perd nettement' : 'Rien de net'

function RegimeTable({ r, cur }: { r: Reg; cur: string }) {
  return <table><thead><tr><th>Régime</th><th className="n">Temps</th><th className="n">Trades</th><th className="n">Résultat</th><th className="n">Gagnants</th><th className="n">Facteur de profit</th></tr></thead>
    <tbody>{r.rows.map(x => <tr key={x.regime} className={x.regime === r.now ? 'on' : ''}><td title={HOW[x.regime]}><i className="hue" style={{ background: HUE[x.regime] }} />{NAME[x.regime]}</td><td className="n">{pct(x.time, 0)}</td><td className="n">{x.trades}</td><td className={'n ' + (x.trades ? tone(x.net) : '')}>{x.trades ? cash(x.net, cur) : '–'}</td><td className="n">{pct(x.win_rate, 0)}</td><td className="n">{num(x.profit_factor)}</td></tr>)}</tbody></table>
}
/** The account in one regime. All the small curves share their scale, so their heights compare. */
const Tiny = ({ v, lo, hi }: { v: number[]; lo: number; hi: number }) => { const Y = (x: number) => (4 + (hi - x) / (hi - lo || 1) * 54).toFixed(1); return <svg className="regime-line" viewBox="0 0 200 62" preserveAspectRatio="none" aria-hidden="true"><path d={`M0 ${Y(1)}H200`} stroke="var(--edge)" strokeDasharray="3 4" vectorEffect="non-scaling-stroke" />{v.length > 1 && <path d={v.map((x, i) => `${i ? 'L' : 'M'}${(i / (v.length - 1) * 200).toFixed(1)} ${Y(x)}`).join('')} fill="none" stroke="var(--strong)" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />}</svg> }
function Regimes({ c, q }: P) {
  const { r, bad } = useAsk<Reg>('/regimes', q, JSON.stringify(q)), cur = c.money.currency ?? '$'
  const [picked, setPicked] = useState('')
  if (!r) return <Empty>{bad || 'Lecture des régimes…'}</Empty>
  const sure = r.rows.filter(x => x.enough), by = [...sure].sort((a, b) => (b.average ?? 0) - (a.average ?? 0)), best = by[0], worst = by.at(-1), now = r.rows.find(x => x.regime === r.now), low = (k: string) => tr(NAME[k]).toLowerCase()
  const story = !best ? '' : [best.average! > 0 ? `${tr('Meilleur régime :')} ${low(best.regime)} (${pct(best.average, 2)} ${tr('par trade')}).` : tr('Aucun régime ne gagne en moyenne.'), worst && worst !== best && worst.average! < 0 ? `${tr('Le plus coûteux :')} ${low(worst.regime)} (${pct(worst.average, 2)} ${tr('par trade')}).` : ''].join(' ')
  const points = r.rows.flatMap(x => x.curve), lo = Math.min(1, ...points), hi = Math.max(1, ...points), ends = sure.flatMap(x => [x.low ?? 0, x.high ?? 0]), span = [Math.min(0, ...ends), Math.max(0, ...ends)]
  const spot = (v: number) => `${(12 + (span[1] - v) / (span[1] - span[0] || 1) * 76).toFixed(1)}%`, mark = (k: string) => !picked ? '' : picked === k ? 'on' : 'dim', hue = (k: string) => ({ '--c': HUE[k] }) as CSSProperties
  return <div className="sx-page p-reg">
    <div className="regime-now" style={{ gridArea: 'k' }}><span className="hue-now" style={{ background: r.now ? HUE[r.now] : undefined }} /><div><b>{r.now ? `${tr('En ce moment :')} ${low(r.now)}` : tr('Régime actuel inconnu')}</b><small>{`${tr('depuis')} ${r.since} ${tr(r.since > 1 ? 'bougies' : 'bougie')}${now?.trades ? `. ${tr('Dans ce régime, la stratégie a fait')} ${cash(now.net, cur)} ${tr('en')} ${now.trades} trades` : ''}`}</small></div>
      {story ? <p>{story}</p> : <p className="few"><b>Trop peu de trades pour comparer.</b> <span>{`${tr('Il en faut')} ${MIN} ${tr('par régime, le plus fourni en a')} ${Math.max(...r.rows.map(x => x.trades))}. ${tr("Charge un historique plus long ou une unité plus petite.")}`}</span> <button onClick={() => c.go('data')}>Charger plus de prix</button></p>}</div>
    <Tile name="Ta stratégie dans chaque régime" area="li" note="clique sur un régime pour l'isoler sur les prix"><div className="wide-table"><table className="cz-reg"><thead><tr><th>Régime</th>{r.rows.map(x => <th key={x.regime} className={mark(x.regime)} style={hue(x.regime)} title={tr(HOW[x.regime])}><button aria-pressed={picked === x.regime} onClick={() => setPicked(x.regime === picked ? '' : x.regime)}><b>{NAME[x.regime]}{x.regime === r.now && <em>en ce moment</em>}</b><small className={read(x) === 'Gagne nettement' ? 'up' : read(x) === 'Perd nettement' ? 'down' : ''}>{read(x)}</small></button></th>)}</tr></thead>
      <tbody><tr><td title="La vraie moyenne est dans la zone colorée 95 fois sur 100. Le tireté est zéro.">Gain par trade, avec sa marge</td>{r.rows.map(x => <td key={x.regime} className={mark(x.regime)} style={hue(x.regime)}><div className="cz-span"><s style={{ top: spot(0) }} />{x.enough && x.low != null && x.high != null && <i style={{ top: spot(x.high), bottom: `calc(100% - ${spot(x.low)})` }} title={`${pct(x.low, 2)} ${tr('à')} ${pct(x.high, 2)}`} />}{x.average != null && <>{x.enough && <u style={{ top: spot(x.average) }} />}<b className={x.enough ? tone(x.average) : ''} style={{ top: spot(x.enough ? x.average : 0) }}>{`${x.average > 0 ? '+' : ''}${pct(x.average, 2)}`}</b></>}</div></td>)}</tr>
        <tr><td>Compte</td>{r.rows.map(x => <td key={x.regime} className={mark(x.regime)}><Tiny v={x.curve} lo={lo} hi={hi} /></td>)}</tr>
        {([['Résultat', x => x.trades ? cash(x.net, cur) : '–', x => x.trades ? tone(x.net) : ''], ['Trades', x => num(x.trades, 0)], ['Gagnants', x => pct(x.win_rate, 0)], ['Facteur de profit', x => num(x.profit_factor)]] as [string, (x: Reg['rows'][number]) => string, ((x: Reg['rows'][number]) => string)?][]).map(([k, f, cls]) => <tr key={k}><td>{k}</td>{r.rows.map(x => <td key={x.regime} className={`${mark(x.regime)} ${cls?.(x) ?? ''}`}>{k === 'Résultat' ? <b>{f(x)}</b> : f(x)}</td>)}</tr>)}
        <tr><td>Temps passé</td>{r.rows.map(x => <td key={x.regime} className={mark(x.regime)} style={hue(x.regime)}><span className="cz-share"><i style={{ '--w': `${x.time * 100}%` } as CSSProperties} />{pct(x.time, 0)}</span></td>)}</tr></tbody></table></div></Tile>
    <Tile name="Prix, coloré selon le régime" area="pr" note={<span className="legend-row">{KINDS.map(k => <span key={k}><i style={{ background: HUE[k] }} />{NAME[k]}</span>)}</span>}><Lanes r={r} on={picked} /></Tile>
    {r.unknown > 0 && <p className="note" style={{ gridArea: 'nb' }}>{`${r.unknown} ${tr('trades avant le premier régime connu')}.`}</p>}</div>
}
/** The price over a background that carries the regime of each bar. */
function Lanes({ r, on }: { r: Reg; on: string }) {
  const n = r.time.length, lo = Math.min(...r.price), hi = Math.max(...r.price), R = 58
  // A long history changes regime thousands of times: the background shows the one that dominates each stretch, the strip below shows them all.
  const wide = useMemo(() => { const changes = r.kind.filter((k, i) => i && k !== r.kind[i - 1]).length, len = changes > 80 ? Math.ceil(n / 60) : 1, out: number[] = []; for (let i = 0; i < n; i += len) { const part = r.kind.slice(i, i + len), top = [-1, 0, 1, 2, 3, 4].map(k => part.filter(x => x === k).length); out.push(...part.map(() => top.indexOf(Math.max(...top)) - 1)) } return out }, [r])
  return <Plot label="Prix et régimes" deps={[r, on]} read={(w, _, p) => { const i = Math.round(p.x / (w - R) * (n - 1)); return r.time[i] == null ? null : [date(r.time[i]), num(r.price[i], hi > 10 ? 2 : 5), r.kind[i] < 0 ? tr('historique trop court') : tr(NAME[KINDS[r.kind[i]]])] }}
    draw={(c, w, h, p) => { const H = h - 20, W = w - R, X = (i: number) => i / (n - 1) * W, pad = (hi - lo) * .05 || 1, Y = (v: number) => (hi + pad - v) / (hi - lo + 2 * pad) * H, step = W / (n - 1)
      const paint = (kind: number[], y: number, tall: number, a: number) => { c.globalAlpha = a; for (let i = 0; i < n;) { let j = i; while (j < n && kind[j] === kind[i]) j++; if (kind[i] >= 0 && (!on || KINDS[kind[i]] === on)) { const x = Math.max(0, X(i) - step / 2); c.fillStyle = ink(HUE[KINDS[kind[i]]].slice(4, -1)); c.fillRect(x, y, Math.min(W, X(j - 1) + step / 2) - x, tall) } i = j } c.globalAlpha = 1 }
      paint(wide, 0, H, .3); paint(r.kind, H - 6, 6, 1)
      grid(c, w, H, lo - pad, hi + pad, Y, v => num(v, hi > 1000 ? 0 : hi > 10 ? 1 : 4))
      c.beginPath(); r.price.forEach((v, i) => c.lineTo(X(i), Y(v))); c.strokeStyle = ink('--strong'); c.lineWidth = 1.7; c.stroke()
      c.fillStyle = ink('--soft'); for (let i = 0; i <= 5; i++) { c.textAlign = i ? i === 5 ? 'right' : 'center' : 'left'; c.fillText(date(r.time[Math.round(i / 5 * (n - 1))]), i / 5 * W, h - 7) }
      if (p && p.x < W) { c.strokeStyle = ink('--strong'); c.lineWidth = 1; c.beginPath(); c.moveTo(p.x, 0); c.lineTo(p.x, H); c.stroke() } }} />
}
/** One plain question, its answer, and the picture that supports it. */
const Ask = ({ q, ok, why, area, children }: { q: string; ok: boolean | null; why: ReactNode; area: string; children: ReactNode }) => <Tile name={q} area={area} note={<span className={'badge ' + (ok == null ? 'none' : ok ? 'up' : 'down')}>{ok == null ? 'Non mesurable' : ok ? 'Oui' : 'Non'}</span>}><p className="why">{why}</p>{children}</Tile>
function Robust({ s }: { s: Solid }) {
  const e = s.exits, x = s.costs, near = (list: number[], v: number) => list.indexOf(v), at = [near(e.stops, e.stop), near(e.goals, e.goal)], sr = s.sensitivity.rows, w = s.sensitivity.winners, l = s.luck
  const [k, setK] = useState(0), row = sr[Math.min(k, sr.length - 1)], same = x.times.map((_, i) => x.grid[i][i]), here = same[x.times.indexOf(1)]
  const answers = [x.free ? null : x.double > 0, w == null ? null : w >= .7, e.winners >= .5, l.p == null ? null : l.p < .05], good = answers.filter(Boolean).length, asked = answers.filter(a => a != null).length
  return <div className="sx-page p-rob"><div className="regime-now" style={{ gridArea: 'k' }}><b className={'score ' + (good === asked ? 'up' : good * 2 >= asked ? 'warn' : 'down')}>{`${good} / ${asked}`}</b><div><b>{good === asked ? 'La stratégie encaisse tous les changements testés' : good * 2 >= asked ? 'La stratégie encaisse une partie des changements' : "La stratégie ne tient qu'à peu de chose"}</b><small>Quatre questions simples : on change une chose à la fois et on regarde si elle gagne encore.</small></div></div>
    <Ask q="Gagne-t-elle si les frais doublent ?" area="co" ok={answers[0]} why={x.free ? 'Aucun frais réglé : il n\'y a rien à doubler.' : <>{pct(here)} {tr('avec tes frais,')} <b className={tone(x.double)}>{pct(x.double)}</b> {tr("s'ils doublent.")} {x.break_even ? `${tr("L'avantage disparaît à")} ×${num(x.break_even, 1)}.` : ''}</>}><Bars label="Rendement selon les frais" v={same} names={x.times.map(t => t ? `${tr('Frais')} ×${t}` : tr('Sans frais'))} say={v => pct(v)} /></Ask>
    <Ask q="Gagne-t-elle avec un réglage un peu différent ?" area="se" ok={answers[1]} why={w == null ? 'Aucun réglage chiffré à faire varier.' : <><b>{pct(w, 0)}</b> {tr('des réglages voisins gagnent. Il en faut 70% pour être tranquille.')}</>}>{sr.length > 0 && <>{sr.length > 1 && <div className="chips">{sr.map((p, i) => <button key={i} aria-pressed={p === row} onClick={() => setK(i)}>{setting(p.label)}</button>)}</div>}<Bars label="Rendement selon le réglage" v={row.points.map(p => p.return)} names={row.points.map(p => String(+p.value.toFixed(3)) + (p.value === row.base ? ` (${tr('le tien')})` : ''))} say={v => pct(v)} /></>}</Ask>
    <Ask q="Gagne-t-elle avec un autre stop ou objectif ?" area="ex" ok={answers[2]} why={<><b>{pct(e.winners, 0)}</b> {tr('des combinaisons gagnent. La case encadrée est ton réglage : du vert autour vaut mieux qu\'un sommet isolé.')}</>}><Heat corner="Stop \ objectif" rows={e.stops.map(v => v ? `${v} ATR` : tr('aucun'))} cols={e.goals.map(v => v ? `${v} ATR` : tr('aucun'))} v={e.grid} on={(i, j) => i === at[0] && j === at[1]} /></Ask>
    <Ask q="Fait-elle mieux que le hasard ?" area="lu" ok={answers[3]} why={l.count ? <>{tr('Mêmes positions placées à des dates tirées au sort :')} <b>{pct(l.p)}</b> {tr('des tirages font aussi bien. Il en faut moins de 5%.')}</> : 'Pas assez de trades.'}>{l.count && <Bell label="Rendement avec des entrées au hasard" b={{ count: l.count, low: l.low!, high: l.high!, real: l.real }} marks={[[l.median!, 'Médiane au hasard']]} say={v => pct(v, 0)} />}</Ask></div>
}

/** The rule behind Kelly, drawn: growth 2x - x², where x is the size as a share of Kelly. */
function KellyMap() {
  const X = (x: number) => 8 + x / 2.15 * 284, Y = (x: number) => 104 - (2 * x - x * x) * 84, curve = Array.from({ length: 44 }, (_, i) => i * .05).map((x, i) => `${i ? 'L' : 'M'}${X(x).toFixed(1)} ${Y(x).toFixed(1)}`).join('')
  return <svg className="kelly-map" viewBox="0 0 300 124" aria-label={tr('Croissance selon la taille')}>
    <rect className="safe" x={X(0)} y="8" width={X(.5) - X(0)} height="96" /><rect className="half" x={X(.5)} y="8" width={X(1) - X(.5)} height="96" /><rect className="over" x={X(1)} y="8" width={X(2.15) - X(1)} height="96" />
    <path className="zero" d={`M8 104H292`} /><path className="curve" d={curve} /><circle className="half" cx={X(.5)} cy={Y(.5)} r="4.5" /><circle className="full" cx={X(1)} cy={Y(1)} r="4.5" />
    <text x={X(.5)} y="118">½</text><text x={X(1)} y="118">Kelly</text><text x={X(2)} y="118">×2</text></svg>
}
type Mark = { scale: number; growth: N; after: N; drawdown: number; low: number }
type Size = { rows: { scale: number; growth: N; drawdown: number; low: number }[]; marks: { now: Mark; half: Mark; kelly: Mark }; trades: number; per_story: number }
const MARKS = [['now', 'Ta taille', '--strong'], ['half', 'Demi-Kelly', '--series'], ['kelly', 'Kelly', '--warn']] as const
/** How big should positions be: what growth is worth, and the falls that come with it. */
function Sizing({ c, q }: P) {
  const { r, bad } = useAsk<Size>('/sizing', q, JSON.stringify(q)), risk = q.spec.sl_atr > 0 ? q.money.risk : 0
  if (!r) return <Empty>{bad || 'Calcul des tailles…'}</Empty>
  const m = r.marks, none = m.kelly.scale < .01, said = (k: Mark) => `×${num(k.scale)}`
  const [head, why, cls] = none ? ['Aucune taille ne la rend gagnante', 'En moyenne, un trade perd : grossir les positions accélère seulement la perte.', 'down'] : m.now.scale > m.kelly.scale ? ['Tes positions sont trop grosses', 'Au-dessus de Kelly, tu prends plus de risque pour gagner moins.', 'down'] : m.now.scale > m.half.scale * 1.15 ? ['Tes positions sont grosses', 'Tu es entre demi-Kelly et Kelly : la croissance est là, les chutes aussi.', 'warn'] : ['Ta taille est prudente', 'Tu es sous demi-Kelly : tu laisses un peu de croissance contre des chutes plus petites.', 'up']
  const top = r.rows.at(-1)!.scale, R = 62
  return <div className="sx-page p-size"><div className={'verdict ' + cls} style={{ gridArea: 'v' }}><div><b>{head}</b><span>{why}</span></div></div>
    <div className="sizes" style={{ gridArea: 'k' }}>{MARKS.filter(([k]) => k === 'now' || !none).map(([k, l, col]) => <section key={k} style={{ borderTopColor: `var(${col})` }}><h2>{l}</h2><strong>{said(m[k])}</strong>{risk > 0 && <small>{`${num(risk * m[k].scale * 100)}% ${tr('risqués par trade')}`}</small>}<dl><div><dt>Croissance en 100 trades</dt><dd className={tone(m[k].after)}>{pct(m[k].after)}</dd></div><div><dt>Drawdown médian</dt><dd>{pct(m[k].drawdown)}</dd></div><div><dt>5% les pires, drawdown</dt><dd>{pct(m[k].low)}</dd></div></dl></section>)}</div>
    <Tile name="Croissance et chute selon la taille" area="a" note={<Keys list={[['var(--up)', 'Croissance en 100 trades'], ['var(--down)', 'Drawdown médian'], ['color-mix(in srgb, var(--down) 30%, var(--panel))', '5% les pires']]} />}>
      <Plot label="Croissance et drawdown selon la taille" deps={[r]} read={(w, _, p) => { if (p.x > w - R) return null; const x = r.rows[Math.min(r.rows.length - 1, Math.max(0, Math.round(p.x / (w - R) * (r.rows.length - 1))))]; return [`${tr('Taille')} ×${num(x.scale)}`, `${tr('Croissance en 100 trades')} ${x.growth == null ? '–' : pct(Math.expm1(x.growth * 100))}`, `${tr('Drawdown médian')} ${pct(x.drawdown)}`, `${tr('5% les pires')} ${pct(x.low)}`] }}
        draw={(g, w, h) => { const W = w - R, mid = Math.round((h - 22) * .56), end = h - 22, X = (s: number) => s / top * W, gain = r.rows.map(x => x.growth == null ? null : Math.expm1(x.growth * 100)), best = Math.max(...gain.map(v => v ?? 0)), worst = Math.min(0, ...gain.map(v => v ?? 0)), hi = best > .001 ? best * 1.12 : Math.max(.001, -worst * .08), lo = best > .001 ? Math.max(-hi, worst) : worst, Y = (v: number) => 20 + (hi - v) / (hi - lo || 1) * (mid - 34), D = (v: number) => mid + 8 - v * (end - mid - 14)
          grid(g, w, mid - 14, lo, hi, Y, v => pct(v, hi < .08 ? 1 : 0)); g.save(); g.beginPath(); g.rect(0, 18, W, mid - 26); g.clip(); g.beginPath(); r.rows.forEach((x, i) => { if (gain[i] != null) g.lineTo(X(x.scale), Y(gain[i]!)) }); g.strokeStyle = ink('--up'); g.lineWidth = 2.4; g.stroke(); g.restore()
          g.lineWidth = 1; for (const v of [0, -.5, -1]) { g.strokeStyle = ink('--grid'); g.beginPath(); g.moveTo(0, D(v)); g.lineTo(W, D(v)); g.stroke(); g.fillStyle = ink('--soft'); g.textAlign = 'left'; g.fillText(pct(v, 0), W + 7, D(v)) }
          g.beginPath(); r.rows.forEach(x => g.lineTo(X(x.scale), D(x.drawdown))); [...r.rows].reverse().forEach(x => g.lineTo(X(x.scale), D(x.low))); g.fillStyle = ink('--down') + '30'; g.fill(); g.beginPath(); r.rows.forEach(x => g.lineTo(X(x.scale), D(x.drawdown))); g.strokeStyle = ink('--down'); g.lineWidth = 2.2; g.stroke()
          let right = -99; [...MARKS].filter(([k]) => k === 'now' || !none).sort((a, b) => m[a[0]].scale - m[b[0]].scale).forEach(([k, l, col]) => { const x = X(m[k].scale), t = tr(l), wide = g.measureText(t).width; g.strokeStyle = ink(col); g.lineWidth = 1.5; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(x, 18); g.lineTo(x, end); g.stroke(); g.setLineDash([]); const from = Math.max(right + 10, Math.min(W - wide, Math.max(0, x - wide / 2))); g.fillStyle = ink(col); g.textAlign = 'left'; g.fillText(t, from, 8); right = from + wide })
          g.fillStyle = ink('--soft'); for (let i = 0; i <= 5; i++) { g.textAlign = i ? i === 5 ? 'right' : 'center' : 'left'; g.fillText(`×${num(top * i / 5, top > 10 ? 0 : 1)}`, W * i / 5, h - 7) } }} /></Tile>
    <Tile name="Comment lire Kelly" area="b"><KellyMap /><ol className="kzones">{([['safe', 'En pratique', 'Le passé flatte toujours un peu : reste sous demi-Kelly, et bien plus bas pour une prop firm.'], ['half', 'Demi-Kelly', "Environ trois quarts de la croissance, avec des chutes bien plus petites. C'est la limite haute raisonnable."], ['full', 'Kelly', "La taille qui fait grandir le compte le plus vite, si l'avenir ressemble exactement au passé. Elle passe par des chutes énormes."], ['over', 'Au-delà', 'Plus de risque pour moins de croissance. À deux fois Kelly, le compte ne grandit plus.']] as const).map(([k, n, t]) => <li key={k} className={k}><b>{n}</b><span>{t}</span></li>)}</ol><p className="note">{`${tr('Calculé sur')} ${r.trades} trades, ${tr('tirés au sort 1 000 fois. Les plafonds de levier ne sont pas comptés.')}`}</p></Tile></div>
}

function Times({ c, q }: P) {
  const { r, bad } = useAsk<Rep>('/analysis', q, JSON.stringify(q)), cur = c.money.currency ?? '$', under = useMemo(() => r && { rows: [{ name: 'Drawdown', values: r.drawdown, color: ink('--down'), width: 1.4 }], at: r.drawdown_time.map(date) }, [r])
  if (!r || !under) return <Empty>{bad || 'Analyse en cours…'}</Empty>
  return <div className="sx-page p-time"><Tile name="Drawdown" area="dr" note="écart avec le dernier plus haut du capital"><Lines label="Drawdown" rows={under.rows} at={under.at} zero area say={v => pct(v)} /></Tile>
    <Tile name="Résultat par heure d'entrée" area="ho" note={place()}>{c.bars && c.bars.quality.step_seconds >= 86400 ? <Empty>Une bougie par jour : l'heure d'entrée ne dit rien ici.</Empty> : <Bars label="Résultat par heure d'entrée" v={place() === 'UTC' ? r.hours : r.hours_paris} names={HOURS} every={2} say={v => cash(v, cur)} />}</Tile><Tile name="Résultat par jour d'entrée" area="da"><Bars label="Résultat par jour d'entrée" v={r.weekdays} names={DAYS} say={v => cash(v, cur)} /></Tile>
    <Tile name="Résultat des trades dans l'ordre" area="tr" note={`${r.pnl.length} trades`}><Bars label="Résultat des trades" v={r.pnl} names={r.pnl.map((_, i) => `Trade ${i + 1}`)} every={Math.ceil(r.pnl.length / 10)} say={v => cash(v, cur, 2)} /><p className="note">Une heure qui gagne dans le passé peut être un hasard : ne filtre pas dessus sans données neuves.</p></Tile></div>
}
