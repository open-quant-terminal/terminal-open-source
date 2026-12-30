import { Prices, useFit, type Used } from './Fit'
import { useMemo, useState } from 'react'
import { brief, day, num, pct, type Spec } from './api'
import type { Ctx } from './App'
import { looked, wholePeriod, type Full } from './Backtest'
import { Band, Facts } from './Rows'
import { ink } from './design'
import { Choose, Desk, Empty, Field, Old, Strip, Tile, setting, title, tone, useAsk, useJob } from './Kit'
import { tr } from './lang'
import { Dots, Lines, Plot, date, nice, path } from './Plots'
import { Journal } from './Run'
import { Search, Surface, type Knob, type Relief } from './Search'
import { Knobs } from './Designs'
import { Explore } from './Explore'

type Side = { return: number; sharpe: number; drawdown: number; trades: number; win_rate: number | null; profit_factor: number | null }
type Both = { train: Side; test: Side }
type Opt = { engine: string; evaluations: number; distinct: number; params: { label: string; value: number }[]; settings: (Omit<Knob, 'value'> & { before: number; after: number; weight: number })[]; spec: Spec; enough_trades: boolean; train_sharpe: number; test_sharpe: number; before_train_sharpe: number; before_test_sharpe: number; deflated_sharpe: number; luck_sharpe: number | null; overfit: number | null
  history: (number | null)[]; trials: (number | null)[][]; before: Both; after: Both; time: number[]; split: number; curve_before: number[]; curve_after: number[]; cash: number; relief: Relief | null }
type Cmp = { rows: { engine: string; distinct: number; train_sharpe: number; test_sharpe: number; deflated_sharpe: number; spec: Spec; enough_trades: boolean }[] }
type Walk = { folds: { start: string; end: string; trades: number; sharpe: number; return: number }[]; positive_folds: number; return: number; sharpe: number; equity: number[] }
const ABOUT: Record<string, string> = { bayes_gp: 'Il dessine une carte du score à partir des essais passés, puis va là où elle promet le plus.', bayes_tpe: 'Il compare les bons et les mauvais essais, puis tire là où les bons sont les plus nombreux.', bayes_tpe_joint: 'Comme TPE, en regardant les réglages ensemble au lieu de les traiter un par un.', cmaes: 'Un nuage de points se déplace et se resserre vers les meilleurs scores.', genetic: 'Les meilleurs réglages sont croisés et un peu modifiés, génération après génération.',
  diff_evolution: 'Il ajoute la différence entre deux réglages à un troisième, et garde ce qui progresse.', swarm: 'Un essaim avance vers le meilleur point vu par chacun et par le groupe.', annealing: 'Il accepte des reculs au début, de moins en moins ensuite, pour sortir des sommets isolés.', direct: "Il coupe l'espace en boîtes et découpe encore celles qui promettent.", nelder_mead: 'Un triangle qui rampe vers le sommet, relancé de plusieurs endroits.', sobol: "Il couvre l'espace de façon régulière, sans rien apprendre.", grid: "Il essaie une grille fixe. Complet, mais lent dès qu'il y a trois réglages.", random: "Il tire au hasard. C'est la référence que les autres doivent battre." }
const say = (v: number, whole: boolean) => num(v, whole ? 0 : 2)

export function Optimizer(c: Ctx) {
  const [engine, setEngine] = useState('bayes_tpe'), [budget, setBudget] = useState(200), [min, setMin] = useState(30), [folds, setFolds] = useState(5), [last, setLast] = useState(''), [film, setFilm] = useState(false)
  const one = useJob<Opt>('optimize', c.fail), all = useJob<Cmp>('compare', c.fail), walk = useJob<Walk>('walk', c.fail), jobs = { one, all, walk } as Record<string, typeof one | typeof all | typeof walk>, busy = Object.values(jobs).some(j => j.busy), shown = jobs[last], unseen = Math.max(.1, c.unseen || .3)
  // Arriving here starts nothing and replays nothing: an earlier run waits behind a button.
  const earlier = last ? undefined : Object.keys(jobs).find(k => jobs[k].busy) ?? Object.keys(jobs).find(k => jobs[k].result)
  const old = !!shown?.asked && !busy && !film && JSON.stringify([shown.asked.dataset, shown.asked.spec, shown.asked.money]) !== JSON.stringify([c.dataset, c.spec, c.money])
  const prices = useFit(c.dataset ? [c.dataset] : []), used = (shown?.result as { data?: Used } | undefined)?.data ?? prices?.data[0]
  const o = one.result?.settings ? one.result : undefined, w = walk.result
  const body = { dataset: c.dataset, spec: c.spec, engine, budget, min_trades: min, money: c.money, unseen }
  const run = (k: string, job: { start: (p: string, b: unknown) => void }, path: string, extra = {}) => { setLast(k); setFilm(k === 'one'); if (k === 'one') looked(body); job.start(path, { ...body, ...extra }) }
  const use = (s: Spec) => { const { id: _, ...x } = s; c.setSpec({ ...x, name: s.name.replace(/ · optimisée$/, '') + ' · optimisée' }); wholePeriod(); c.go('backtest') }
  const asked = one.asked as typeof body | undefined, knobs = useAsk<Knob[]>('/tunables', film && asked ? { dataset: asked.dataset, spec: asked.spec } : c.spec && c.dataset ? { dataset: c.dataset, spec: c.spec } : null)
  const chain = useMemo(() => w && { rows: [{ name: 'Capital', values: w.equity, color: ink('--series'), width: 2 }], at: w.equity.map((_, i) => { const t = c.bars?.time.at(i - w.equity.length); return t && c.bars!.time.length >= w.equity.length ? date(t) : String(i + 1) }) }, [w, c.bars])
  return <div className="sx-inst rows"><Desk c={c} />
    {!c.spec ? <Choose c={c} /> : <><div className="sx-ribbon bar"><label>Moteur<select value={engine} onChange={e => setEngine(e.target.value)}>{Object.entries(c.engines).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
        <Field label="Essais" value={budget} step={50} min={10} max={5000} set={v => setBudget(Math.round(v))} /><Field label="Trades minimum" value={min} min={1} max={10000} set={v => setMin(Math.round(v))} /><Field label="Jamais vu (%)" value={unseen} by={100} step={5} min={.1} max={.6} w={44} set={c.setUnseen} /><Field label="Périodes" value={folds} min={2} max={20} w={44} set={v => setFolds(Math.round(v))} />
        <button className="primary" disabled={busy || !c.dataset} onClick={() => run('one', one, '/jobs/optimize')}>Optimiser</button><button className="plain" disabled={busy || !c.dataset} onClick={() => run('all', all, '/jobs/compare')}>{`Comparer les ${Object.keys(c.engines).length} moteurs`}</button><button className="plain" disabled={busy || !c.dataset} onClick={() => run('walk', walk, '/jobs/walkforward', { folds, budget: Math.min(budget, 200) })}>Walk-forward</button>
        {o && last === 'one' && !film && one.run && <button className="plain" onClick={() => setFilm(true)}>Revoir</button>}{earlier && <button className="plain" title={title(jobs[earlier].asked?.dataset ?? '')} onClick={() => { setLast(earlier); setFilm(earlier === 'one' && jobs[earlier].busy) }}>{jobs[earlier].busy ? 'Voir la recherche en cours' : 'Dernier résultat'}</button>}<Old when={old} /></div>
      {used && <div className="used-list"><Prices d={used} /></div>}
      {film && last === 'one' && (one.busy || one.run) ? <div className="sx-page p-run"><Search key={one.busy ? 'live' + asked?.spec?.name + asked?.budget : 'again'} run={one.run} busy={one.busy} knobs={knobs.r ?? []} budget={asked?.budget ?? budget} done={() => setFilm(false)} /></div>
        : busy && last ? <div className="sx-page p-wait"><Tile name={last === 'walk' ? 'Walk-forward en cours' : 'Comparaison en cours'} area="a" cls="pad"><Slots run={shown?.run?.log ?? []} total={last === 'walk' ? folds : Object.keys(c.engines).length} /></Tile><Journal log={shown?.run?.log ?? []} busy /></div>
        : last === 'one' && o ? <Result o={o} use={() => use(o.spec)} min={min} c={c} />
        : last === 'all' && all.result ? <div className="sx-page p-one"><Tile name="Même stratégie, même budget" area="a" note="clique pour utiliser un résultat"><table><thead><tr><th>Moteur</th><th className="n">Sharpe appris</th><th className="n">Sharpe de contrôle</th><th className="n">Fiabilité</th><th className="n">Essais différents</th></tr></thead>
          <tbody>{[...all.result.rows].sort((a, b) => b.train_sharpe - a.train_sharpe).map(r => <tr key={r.engine} className="click" onClick={() => use(r.spec)}><td><button className="link">{c.engines[r.engine]}</button></td><td className={'n ' + tone(r.train_sharpe)}>{num(r.train_sharpe)}</td><td className={'n ' + tone(r.test_sharpe)}>{num(r.test_sharpe)}</td><td className="n">{pct(r.deflated_sharpe, 0)}</td><td className="n">{r.distinct}</td></tr>)}</tbody></table>
          <p className="note">Le contrôle porte sur la fin des prix appris. La période jamais vue reste fermée ici.</p></Tile></div>
        : last === 'walk' && w && chain ? <div className="sx-page p-walk"><Strip list={[['Périodes gagnantes', `${w.positive_folds} / ${w.folds.length}`], ['Rendement enchaîné', pct(w.return), w.return], ['Sharpe', num(w.sharpe), w.sharpe]]} />
          <Tile name="Optimisée sur le passé, jouée sur la période suivante" area="a"><Lines label="Capital enchaîné" rows={chain.rows} at={chain.at} base={1} say={v => pct(v - 1, 1)} area /></Tile>
          <Tile name="Période par période" area="b"><table><thead><tr><th>Du</th><th>Au</th><th className="n">Trades</th><th className="n">Sharpe</th><th className="n">Rendement</th></tr></thead><tbody>{w.folds.map(f => <tr key={f.start}><td>{day(f.start)}</td><td>{day(f.end)}</td><td className="n">{f.trades}</td><td className={'n ' + tone(f.sharpe)}>{num(f.sharpe)}</td><td className={'n ' + tone(f.return)}>{pct(f.return)}</td></tr>)}</tbody></table></Tile></div>
        : <Before c={c} knobs={knobs.r} bad={knobs.bad} unseen={unseen} engine={engine} budget={budget} go={() => run('one', one, '/jobs/optimize')} />}</>}
  </div>
}

/** One box per engine or period, filled when its answer arrives. */
const Slots = ({ run, total }: { run: { kind: string; train?: number; test?: number; return?: number; name?: string; n?: number }[]; total: number }) => { const got = run.filter(l => l.kind === 'engine' || l.kind === 'fold')
  return <div className="slots">{Array.from({ length: total }, (_, i) => { const l = got[i], v = l && (l.kind === 'fold' ? l.return! : l.test!); return <div key={i} className={l ? 'ok' : i === got.length ? 'now' : ''}><small>{l?.name ?? `${tr(total > 9 ? 'Moteur' : 'Période')} ${i + 1}`}</small><b className={l ? tone(v) : ''}>{l ? l.kind === 'fold' ? pct(v) : num(v) : i === got.length ? '…' : ''}</b></div> })}</div> }

/** The starting capital, how far it falls from its top, and the closed part that waits for the end. */
function Start({ r, unseen, say }: { r: Full; unseen: number; say: (v: number) => string }) {
  const v = r.equity, n = v.length, fall = useMemo(() => { let top = -Infinity; return v.map(x => (top = Math.max(top, x), x / top - 1)) }, [r]), lo = Math.min(...v), hi = Math.max(...v), pad = (hi - lo) * .07 || 1, deep = Math.min(-.001, ...fall), R = 62, L = 12, open = 1 - unseen
  return <Plot label="Capital de départ" deps={[r, unseen]} read={(w, _, p) => { const i = Math.round((p.x - L) / ((w - R - L) * open) * (n - 1)); return i < 0 ? null : i >= n ? [tr('Jamais vu'), tr('ouvert une fois, à la fin')] : [date(r.time[i]), `${tr('Capital')}  ${say(v[i])}`, `Drawdown  ${pct(fall[i])}`] }}
    draw={(g, w, h, p) => { const W = w - R, E = L + (W - L) * open, B = h - 22, A = B * .74, T = A + 26, X = (i: number) => L + i / (n - 1 || 1) * (E - L), Y = (x: number) => 10 + (hi + pad - x) / (hi - lo + 2 * pad) * (A - 10), D = (x: number) => T + x / deep * (B - T - 4); g.textBaseline = 'middle'
      g.save(); g.beginPath(); g.rect(E, 0, W - E, B); g.clip(); g.strokeStyle = ink('--line'); g.lineWidth = 1; for (let x = E - B; x < W; x += 9) { g.beginPath(); g.moveTo(x, B); g.lineTo(x + B, 0); g.stroke() } g.restore()
      for (const t of nice(lo - pad, hi + pad, A / 52)) { g.strokeStyle = ink('--grid'); g.beginPath(); g.moveTo(L, Y(t)); g.lineTo(E, Y(t)); g.stroke(); g.fillStyle = ink('--soft'); g.textAlign = 'left'; g.fillText(say(t), W + 8, Y(t)) }
      path(g, v, X, Y); g.lineTo(X(n - 1), A); g.lineTo(L, A); g.fillStyle = ink('--strong') + '12'; g.fill(); path(g, v, X, Y); g.strokeStyle = ink('--strong'); g.lineWidth = 1.8; g.stroke(); g.lineWidth = 1
      g.strokeStyle = ink('--line'); g.beginPath(); g.moveTo(L, A + 6.5); g.lineTo(E, A + 6.5); g.stroke(); path(g, fall, X, D); g.lineTo(X(n - 1), T); g.lineTo(L, T); g.fillStyle = ink('--mid') + '40'; g.fill(); path(g, fall, X, D); g.strokeStyle = ink('--mid'); g.stroke()
      g.fillStyle = ink('--mid'); g.textAlign = 'left'; g.fillText('Drawdown', L + 2, A + 17); g.fillStyle = ink('--soft'); g.fillText('0%', W + 8, T); g.fillText(pct(deep, 0), W + 8, D(deep) - 2)
      g.strokeStyle = ink('--strong'); g.beginPath(); g.moveTo(E + .5, 0); g.lineTo(E + .5, B); g.stroke()
      const label = `${pct(unseen, 0)} ${tr('jamais vu')}`, wide = g.measureText(label).width + 16, mx = (E + W) / 2; if (W - E > wide) { g.fillStyle = ink('--panel'); g.fillRect(mx - wide / 2, B / 2 - 12, wide, 24); g.fillStyle = ink('--strong'); g.textAlign = 'center'; g.fillText(label, mx, B / 2) }
      g.fillStyle = ink('--soft'); g.textAlign = 'left'; g.fillText(date(r.time[0]), L, h - 9); g.textAlign = 'right'; g.fillText(date(r.time[n - 1]), E - 6, h - 9); if (r.split && W - E > 90) g.fillText(date(r.split.until), W, h - 9)
      if (p && p.x > L && p.x < E) { g.strokeStyle = ink('--soft'); g.setLineDash([3, 3]); g.beginPath(); g.moveTo(p.x, 0); g.lineTo(p.x, B); g.stroke(); g.setLineDash([]) } }} />
}

/** Before the search: where the strategy starts from, and what is going to move. */
function Before({ c, knobs, bad, unseen, engine, budget, go }: { c: Ctx; knobs?: Knob[]; bad: string; unseen: number; engine: string; budget: number; go: () => void }) {
  const { r } = useAsk<Full>('/report', c.spec && c.dataset ? { dataset: c.dataset, spec: c.spec, money: { ...c.money, currency: undefined }, unseen } : null, c.dataset), m = r?.metrics
  const many = (k: Knob) => k.high - k.low + 1, all = knobs?.length && knobs.every(k => k.integer) ? knobs.reduce((a, k) => a * many(k), 1) : null
  return <div className="sx-page p-pre">
    <div className="base-line" style={{ gridArea: 'k' }}><div><small>Point de départ</small><b title={c.spec!.name}>{c.spec!.name}</b></div>{([['Sharpe', num(m?.sharpe), tone(m?.sharpe)], ['Rendement', pct(m?.total_return), tone(m?.total_return)], ['Drawdown max', pct(m?.max_drawdown), ''], ['Facteur de profit', num(m?.profit_factor), ''], ['Trades', r ? num(r.trades_total, 0) : '–', '']] as const).map(([k, v, cls]) => <div key={k}><small>{k}</small><b className={cls}>{v}</b></div>)}</div>
    <Tile name="Capital de départ" area="a" note="avec tes réglages actuels">{r && r.equity.length > 1 ? <div className="start-plot"><Start r={r} unseen={unseen} say={v => brief(v, c.money.currency ?? '$')} /></div> : <Empty>{r ? 'Pas assez de données.' : 'Calcul du point de départ…'}</Empty>}</Tile>
    <Tile name="Réglages à chercher" area="b" note="valeur actuelle, puis plage">{bad ? <Empty>{bad}</Empty> : knobs && !knobs.length ? <Empty>Cette stratégie n'a aucun réglage chiffré.</Empty> : <div className="knobs">{knobs?.map(k => <div key={k.label}><small title={setting(k.label)}>{setting(k.label)}</small><b>{say(k.value, k.integer)}</b><span>{`${tr('de')} ${say(k.low, k.integer)} ${tr('à')} ${say(k.high, k.integer)}`}</span></div>)}</div>}</Tile>
    <Tile name={c.engines[engine] ?? 'Moteur'} area="c" note="exemple de son parcours"><p className="engine-says">{ABOUT[engine]}</p><div className="fill"><Explore engine={engine} /></div></Tile>
    <Tile name="Avant de lancer" area="d"><Band start={r?.first} end={r?.last} unseen={unseen} />
      <Facts list={[['Réglages', knobs ? num(knobs.length, 0) : '–'], ['Combinaisons', all == null ? knobs?.length ? 'en continu' : '–' : all < 1e9 ? num(all, 0) : `${num(all / 1e9, 0)} ${tr('milliards')}`], ['Essais', num(budget, 0), 'Chaque essai rejoue toute la période, avec tes frais.'], ['Lectures du jamais vu', '1', 'Le meilleur réglage y est joué une fois, à côté du départ.']]} />
      <div className="launch"><button className="primary" disabled={!knobs?.length} onClick={go}>Optimiser</button><span>Le meilleur réglage est joué une seule fois sur les prix gardés.</span></div></Tile></div>
}

const Move = ({ name, a, b, f, better, main }: { name: string; a: number | null; b: number | null; f: (v: number | null) => string; better?: boolean | null; main?: boolean }) => <div className={'move' + (main ? ' main' : '')}><dt>{name}</dt><dd><span>{f(a)}</span><i>→</i><b className={better == null ? '' : better ? 'up' : 'down'}>{f(b)}</b></dd></div>

function Result({ o, use, min, c }: { o: Opt; use: () => void; min: number; c: Ctx }) {
  const [axis, setAxis] = useState(() => Math.max(0, o.settings.reduce((b, s, i, l) => s.weight > l[b].weight ? i : b, 0))), a = o.before, b = o.after, cur = c.money.currency ?? '$'
  const curves = useMemo(() => ({ rows: [{ name: 'Avant', values: o.curve_before, color: ink('--bench'), width: 1.7 }, { name: 'Après', values: o.curve_after, color: ink('--up'), width: 2.3 }], at: o.time.map(date) }), [o])
  const cloud = useMemo(() => {
    const t = o.trials.map((v, n) => [...v, n]).filter(v => v.at(-2) != null) as number[][]
    if (!t.length) return
    const p = t[0].length - 2, i = Math.min(axis, p - 1), s = t.map(x => x[p]), hi = Math.max(...s), names = o.settings.map(x => setting(x.label))
    return { name: names[i], skipped: o.trials.length - t.length, dots: t.map((x, n) => ({ x: x[i], y: s[n], shade: n / t.length, big: n === s.indexOf(hi), text: [`${tr('Essai')} ${x[p + 1] + 1}`, `${tr('Sharpe appris')} ${num(s[n])}`, ...names.map((l, k) => `${l} = ${num(x[k], Number.isInteger(x[k]) ? 0 : 2)}`)] })) }
  }, [o, axis])
  /** Median score of the trials in each slice of a setting's range, from 0 (worst) to 1 (best). */
  const zones = useMemo(() => {
    const t = o.trials.filter(v => v.at(-1) != null) as number[][]
    return o.settings.map((s, i) => {
      const bins: number[][] = Array.from({ length: 14 }, () => [])
      t.forEach(v => bins[Math.min(13, Math.max(0, Math.floor((v[i] - s.low) / (s.high - s.low || 1) * 14)))].push(v.at(-1)!))
      const mid = bins.map(b => b.length ? b.sort((x, y) => x - y)[b.length >> 1] : null), known = mid.filter((v): v is number => v != null), lo = Math.min(...known), hi = Math.max(...known)
      return mid.map(v => v == null ? null : hi > lo ? (v - lo) / (hi - lo) : .5)
    })
  }, [o])
  const wins = b.test.return > 0, gains = o.test_sharpe > o.before_test_sharpe, thin = !o.enough_trades || b.test.trades < 10
  const beat = o.luck_sharpe == null ? null : o.train_sharpe > o.luck_sharpe
  const proof: [string, string, boolean | null, string][] = [
    ['Mieux que la chance', o.luck_sharpe == null ? '–' : `${num(o.train_sharpe)} / ${num(o.luck_sharpe)}`, beat, `Des réglages sans valeur donneraient déjà ce second chiffre au meilleur de ${o.distinct} essais.`],
    ['Un plateau, pas un pic', o.relief?.plateau == null ? '–' : pct(o.relief.plateau, 0), o.relief?.plateau == null ? null : o.relief.plateau >= .6, 'Part des réglages voisins qui gardent au moins 70% du score.'],
    ['Risque de surapprentissage', o.overfit == null ? '–' : pct(o.overfit, 0), o.overfit == null ? null : o.overfit < .3, "Fréquence où le meilleur d'une moitié du passé finit dans la mauvaise moitié du classement sur l'autre."],
    ["Fiabilité, essais comptés", pct(o.deflated_sharpe, 0), o.deflated_sharpe >= .95, 'Sharpe corrigé du nombre d\'essais. 95% ou plus est solide.']]
  const failed = proof.filter(p => p[2] === false).length
  const [head, cls, why] = !o.enough_trades ? ['Rien d\'exploitable', 'down', `Aucun réglage n'atteint ${min} trades sur la période d'apprentissage.`] : thin ? ['Trop peu de trades pour juger', 'warn', `${b.test.trades} trades seulement sur les données jamais vues.`]
    : gains && wins && failed >= 2 ? ['Gagne sur le jamais vu, mais reste fragile', 'warn', `${failed} contrôles sur ${proof.length} échouent : cette avance peut venir de la chance.`] : gains && wins ? ["L'amélioration tient sur des données jamais vues", 'up', 'Le nouveau réglage gagne aussi là où il n\'a jamais été cherché.'] : gains ? ['Moins mauvais, mais toujours perdant', 'warn', 'Le nouveau réglage perd moins sur les données jamais vues, sans gagner.'] : wins ? ['Le réglage de départ faisait mieux', 'warn', 'Le nouveau gagne sur les données jamais vues, mais moins que celui de départ.'] : ["L'amélioration ne tient pas", 'down', 'Elle existe sur le passé appris et disparaît sur les données jamais vues.']
  return <div className="sx-page p-best">
    <div className={'verdict ' + cls} style={{ gridArea: 'v' }}><div><b>{head}</b><span>{why}</span></div><button className={o.enough_trades ? 'primary' : 'plain'} onClick={use}>Utiliser ces réglages</button></div>
    <dl className="moves" style={{ gridArea: 'k' }}><Move main name="Sharpe, jamais vu" a={o.before_test_sharpe} b={o.test_sharpe} f={v => num(v)} better={gains} /><Move main name="Rendement, jamais vu" a={a.test.return} b={b.test.return} f={v => pct(v)} better={b.test.return > a.test.return} /><Move name="Drawdown, jamais vu" a={a.test.drawdown} b={b.test.drawdown} f={v => pct(v)} better={b.test.drawdown > a.test.drawdown} /><Move name="Facteur, jamais vu" a={a.test.profit_factor} b={b.test.profit_factor} f={v => num(v)} better={a.test.profit_factor == null || b.test.profit_factor == null ? null : b.test.profit_factor > a.test.profit_factor} /><Move name="Sharpe, appris" a={o.before_train_sharpe} b={o.train_sharpe} f={v => num(v)} better={o.train_sharpe > o.before_train_sharpe} /><Move name="Rendement, appris" a={a.train.return} b={b.train.return} f={v => pct(v)} better={b.train.return > a.train.return} /><Move name="Trades, en tout" a={a.train.trades + a.test.trades} b={b.train.trades + b.test.trades} f={v => String(v)} /></dl>
    <Tile name="Capital avant et après" area="cu" note={<span className="legend-row"><span><i style={{ background: 'var(--bench)' }} />Avant</span><span><i style={{ background: 'var(--up)' }} />Après</span><span><i style={{ background: 'var(--warn)' }} />Jamais vu</span></span>}><Lines label="Capital avant et après" rows={curves.rows} at={curves.at} base={o.cash} split={o.split} say={v => brief(v, cur)} wide /></Tile>
    <Tile name="Relief du score" area="re" note={<span className="muted">Fais-le tourner à la souris</span>}>{o.relief ? <Surface r={o.relief} /> : <Empty>Il faut au moins deux réglages pour un relief.</Empty>}</Tile>
    <Tile name="Réglages, de départ à trouvé" area="se" note="clique pour voir ses essais"><Knobs list={o.settings} zones={zones} on={axis} pick={setAxis} f={say} /></Tile>
    <Tile name="Tous les essais" area="cl" note={cloud?.skipped ? `${cloud.skipped} ${tr('écartés faute de trades')}` : `${o.distinct} ${tr('essais différents')}`}>{cloud ? <Dots label="Essais de l'optimiseur" dots={cloud.dots} axes={[cloud.name, 'Sharpe appris']} level={o.luck_sharpe == null ? undefined : [o.luck_sharpe, 'Seuil de la chance']} /> : <Empty>Aucun essai exploitable.</Empty>}</Tile>
    <Tile name="Peut-on y croire ?" area="pr"><ul className="proofs">{proof.map(([n, v, ok, t]) => <li key={n} className={ok == null ? 'none' : ok ? 'ok' : 'bad'}><i>{ok == null ? '?' : ok ? '✓' : '×'}</i><div><b>{n}</b><span>{t}</span></div><em>{v}</em></li>)}</ul></Tile></div>
}
