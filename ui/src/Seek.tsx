import { useEffect, useMemo, useRef, useState } from 'react'
import { Square, Telescope } from 'lucide-react'
import { api, num, pct, type LogLine, type Spec } from './api'
import { Fit, Prices, useFit, type Used } from './Fit'
import type { Ctx } from './App'
import { Path } from './Core'
import { Band, Facts } from './Rows'
import { ink } from './design'
import { loop, still } from './fx'
import { bySource, useFeeds } from './Feeds'
import { Empty, Field, Group, Tile, title, tone, useJob } from './Kit'
import { tr } from './lang'
import { Lines, Plot } from './Plots'
import { clock, useTick } from './Run'
import { phrase, type Say } from './Tribunal'
import { Found as Told } from './Designs'

type Goal = 'challenge' | 'funded' | 'capital'
type Step = { id: string; name: string; in: number; out: number; state: 'waiting' | 'running' | 'done' | 'skipped' }
type Point = { id: string; x: number; y: number; family: string; status: 'kept' | 'out' | 'refined'; name: string; sharpe: number; trades: number; dataset: string }
type Part = { return: number; sharpe: number; drawdown: number; trades: number }
type Aim = { score: number; error?: number; median_days?: number | null }
type Sheet = { id: string; name: string; family: string; dataset: string; spec: Spec; risk: number; learned: Part; sealed: Part; goal: { learned: Aim; sealed: Aim; luck: number | null }; p_corrected: number; judged: number; status: 'solid' | 'unproven' | 'rejected'; reason: Say; curve: number[]; split: number }
type Found = { data?: Used; all_data?: Used[]; goal: Goal; outcome: 'found' | 'nothing'; title: Say; text: Say; tips: Say[]; sheets: Sheet[]; funnel: Step[]; seconds: number; risk: { attempts: number; best_sharpe: number | null; luck_sharpe: number | null; beats_luck: boolean; loses_after: number | null; text: Say }; markets: { dataset: string; seal: string }[] }
type Live = { funnel?: Step[]; attempts?: number; luck_sharpe?: number | null; best?: { name: string; score: number; sharpe: number; drawdown: number; dataset: string } | null; elapsed?: number; budget?: number }
type About = { goals: Record<Goal, string>; stages: Record<string, string>; families: string[]; sealed_share: number }
type Account = { id: string; firm: string; program: string; size: number | null; currency: string; targets: (number | null)[]; rules: object | null }

const AIM: Record<Goal, string> = { challenge: 'Atteindre les objectifs de la firme sans toucher ses limites de perte.', funded: "Arriver au premier retrait d'un compte déjà financé, sans le perdre.", capital: 'Faire monter ton propre argent, avec la plus petite chute possible.' }
const SCORE: Record<Goal, string> = { challenge: 'Challenges réussis', funded: 'Premiers retraits', capital: 'Gain par an / plus forte chute' }
const STATE: Record<Sheet['status'], [string, string]> = { solid: ['Solide', 'up'], unproven: ['Pas prouvée', 'warn'], rejected: ['Rejetée', 'down'] }

export function Seek(c: Ctx) {
  const shelf = useFeeds(c.datasets)
  const [about, setAbout] = useState<About>(), [accounts, setAccounts] = useState<Account[]>([]), [goal, setGoal] = useState<Goal>('challenge'), [picked, setPicked] = useState<string[]>([]), [firm, setFirm] = useState('FTMO'), [id, setId] = useState(''), [minutes, setMinutes] = useState(2), [loss, setLoss] = useState(.01)
  useEffect(() => { api<About>('/seeker').then(setAbout).catch(c.fail); api<{ accounts: Account[] }>('/prop').then(b => setAccounts(b.accounts.filter(a => a.rules))).catch(c.fail) }, [])
  const job = useJob<Found>('seeker', c.fail), live = (job.run as { live?: Live } | undefined)?.live, r = job.busy ? undefined : job.result, shot = (job.asked as { goal?: Goal } | undefined)?.goal ?? goal
  const usable = accounts.filter(a => goal !== 'challenge' || a.targets.some(t => t)), firms = [...new Set(usable.map(a => a.firm))], of = usable.filter(a => a.firm === (firms.includes(firm) ? firm : firms[0])), account = of.find(a => a.id === id) ?? of[0]
  const markets = (picked.length ? picked : [c.dataset]).filter(d => c.datasets.includes(d)), flip = (d: string) => setPicked(markets.includes(d) ? markets.filter(x => x !== d) : [...markets, d].slice(-6))
  const fit = useFit(markets, goal === 'capital' ? null : account?.id, goal !== 'capital')
  const start = () => job.start('/jobs/seeker', { goal, datasets: markets, account: goal === 'capital' ? null : account?.id, minutes, max_loss: loss, seed: Math.floor(Math.random() * 1e6), money: { ...c.money, currency: undefined } })
  const funnel = r?.funnel ?? live?.funnel ?? (about ? Object.entries(about.stages).map(([id, name]): Step => ({ id, name, in: 0, out: 0, state: 'waiting' })) : [])
  const shown = job.busy || r ? funnel : funnel.map(s => s.state === 'running' ? { ...s, state: s.out ? 'done' as const : 'waiting' as const } : s)
  if (!about) return <Empty>Chargement…</Empty>
  return <div className="sx-inst rows"><div className="sx-ribbon">
      <Group name="Ce que tu veux">{(Object.keys(about.goals) as Goal[]).map(g => <button key={g} className="goal" aria-pressed={g === goal} disabled={job.busy} title={tr(AIM[g])} onClick={() => setGoal(g)}>{about.goals[g]}</button>)}</Group>
      {goal !== 'capital' && <Group name="Compte"><label>Firme<select value={account?.firm ?? ''} onChange={e => setFirm(e.target.value)}>{firms.map(f => <option key={f}>{f}</option>)}</select></label><label>Programme<select className="wide" value={account?.id ?? ''} onChange={e => setId(e.target.value)}>{of.map(a => <option key={a.id} value={a.id}>{`${a.program} ${a.size ? num(a.size, 0) + ' ' + a.currency : ''}`}</option>)}</select></label></Group>}
      <Group name="Limites"><Field label="Risque (%)" value={loss} by={100} step={.25} min={.0005} max={.1} w={64} set={setLoss} /><label>Durée<select value={minutes} onChange={e => setMinutes(+e.target.value)}>{[.5, 1, 2, 5, 10, 30].map(m => <option key={m} value={m}>{m < 1 ? '30 s' : `${m} min`}</option>)}</select></label>
        {job.busy ? <button className="stop tall" onClick={job.stop}><Square size={13} />Arrêter</button> : <button className="primary tall" disabled={!markets.length || fit?.level === 'refuse' || goal !== 'capital' && !account} onClick={start}><Telescope size={15} />Chercher</button>}</Group></div>
    <div>{!job.busy && !r && <Fit c={c} fit={fit} take={(n, bad) => setPicked([...markets.filter(d => !bad.includes(d) && d !== n), n].slice(-6))} />}<Funnel steps={shown} /></div>
    <div className="sx-page p-seek">
      <Tile name="Marchés fouillés" area="ma" note={`${markets.length} / 6`}><div className="picks">{bySource(c.datasets, shelf?.feeds).map(([k, l]) => <fieldset key={k} className="by-source"><legend>{k}</legend>{l.map(d => <label key={d} className="check"><input type="checkbox" checked={markets.includes(d)} disabled={job.busy} onChange={() => flip(d)} /><span>{title(d)}</span></label>)}</fieldset>)}</div></Tile>
      <Tile name="Chaque point est une stratégie essayée" area="cl" note={<span className="legend-row"><span><i style={{ background: 'var(--edge)' }} />écartée</span><span><i style={{ background: 'var(--series)' }} />gardée</span><span><i style={{ background: 'var(--lineA)' }} />affinée</span></span>}><Cloud points={(job.run?.points ?? []) as unknown as Point[]} busy={job.busy} y={SCORE[shot]} share={shot !== 'capital'} /></Tile>
      {r ? <Result r={r} c={c} /> : <><Meter points={(job.run?.points ?? []) as unknown as Point[]} live={live} busy={job.busy} goal={shot} minutes={minutes} markets={markets} sealed={about.sealed_share} data={fit?.data} plan={[['Objectif', about.goals[goal]], ...(goal !== 'capital' && account ? [['Compte', `${account.firm} ${account.size ? num(account.size, 0) + ' ' + account.currency : ''}`] as [string, string]] : []), ['Risque par trade', pct(loss, 2)]]} /><Log log={job.run?.log ?? []} busy={job.busy} sealed={about.sealed_share} /></>}
    </div></div>
}

const Funnel = ({ steps }: { steps: Step[] }) => <ol className="stagebar">{steps.map((s, i) => <li key={s.id} className={s.state}><i>{s.state === 'done' ? '✓' : s.state === 'skipped' ? '–' : i + 1}</i><div><b>{s.name}</b><span>{s.state === 'waiting' ? 'en attente' : s.state === 'skipped' ? 'sans objet' : i ? `${num(s.in, 0)} → ${num(s.out, 0)}` : num(s.out, 0)}</span></div></li>)}</ol>

function Meter({ points, live, busy, goal, minutes, markets, sealed, plan, data }: { plan: [string, string][]; data?: Used[]; points: Point[]; live?: Live; busy: boolean; goal: Goal; minutes: number; markets: string[]; sealed: number }) {
  const best = live?.best, spent = live?.elapsed ?? 0, luck = live?.luck_sharpe, now = useTick(busy), from = useRef(0); if (!busy) from.current = 0; else from.current ||= now
  const time = busy ? Math.max(spent, (now - from.current) / 1000) : 0, beats = !!best && luck != null && best.sharpe > luck, kept = points.filter(p => p.status !== 'out').length
  const past = useRef<Race[]>([]), tried = live?.attempts ?? 0, end = past.current.at(-1); if (end && tried < end.n) past.current = []; if (best && tried && tried !== past.current.at(-1)?.n) past.current = [...past.current, { n: tried, best: best.sharpe, luck: luck ?? null }]
  if (!busy && !live) return <Tile name="Avant de lancer" area="me"><div className="before-go"><Facts list={[...plan, ['Temps de calcul', minutes < 1 ? '30 s' : `${minutes} min`]]} />
    {markets.length ? <div className="bands">{markets.map(d => { const u = data?.find(x => x.name === d); return <Band key={d} name={title(d)} start={u?.start} end={u?.end} unseen={sealed} /> })}</div> : <Empty>Coche au moins un marché à gauche.</Empty>}
    <ol className="path-to"><li><b>Chercher</b><span>sur la partie pleine</span></li><li><b>Garder</b><span>les finalistes</span></li><li><b>Juger</b><span>une fois, sur le jamais vu</span></li></ol></div></Tile>
  const share = live?.budget ? Math.min(1, time / live.budget) : 0, gap = best && luck != null ? best.sharpe - luck : null
  return <Tile name="Où on en est" area="me" note={best && luck != null ? <b className={beats ? 'up' : 'warn'}>{beats ? 'au-dessus de la chance' : 'sous la chance'}</b> : undefined}><div className="mt">
    <div className="mt-time"><b>{clock(time)}</b><i><u style={{ width: `${share * 100}%` }} /></i><span>{live?.budget ? clock(live.budget) : '–'}</span></div>
    <dl className="mt-top"><div><dt>Essais</dt><dd>{num(tried, 0)}</dd></div><div><dt>Par minute</dt><dd>{time > 3 ? num(tried / time * 60, 0) : '–'}</dd></div><div><dt>Gardées</dt><dd>{num(kept, 0)}</dd></div></dl>
    <div className="mt-race"><header><span><i style={{ background: `var(--${beats ? 'up' : 'series'})` }} />Meilleur Sharpe <b>{num(best?.sharpe)}</b></span><span title={tr("Meilleur Sharpe que des stratégies sans valeur auraient montré après autant d'essais")}><i style={{ background: 'var(--accent)' }} />Seuil de la chance <b>{num(luck)}</b></span></header><Race list={past.current} beats={beats} /></div>
    <section className="mt-best"><header><small>Meilleure pour l'instant</small><b title={best?.name}>{best?.name ?? '–'}</b></header><dl><div><dt>{SCORE[goal]}</dt><dd>{best ? goal === 'capital' ? num(best.score) : pct(best.score, 0) : '–'}</dd></div><div><dt>Drawdown max</dt><dd>{pct(best?.drawdown)}</dd></div><div><dt>Écart à la chance</dt><dd className={gap == null ? '' : gap > 0 ? 'up' : 'warn'}>{gap == null ? '–' : `${gap > 0 ? '+' : ''}${num(gap)}`}</dd></div></dl></section></div></Tile>
}

type Race = { n: number; best: number; luck: number | null }
/** The best Sharpe found and the one that luck alone would show, as trials pile up: the bar rises with every try. */
const Race = ({ list, beats }: { list: Race[]; beats: boolean }) => <Plot label="Meilleur Sharpe et seuil de la chance" deps={[list, beats]} read={(w, _h, p) => { if (!list.length) return []; const x = Math.max(0, Math.min(1, (p.x - 34) / (w - 42))) * list.at(-1)!.n, r = list.reduce((a, b) => Math.abs(b.n - x) < Math.abs(a.n - x) ? b : a); return [`${num(r.n, 0)} ${tr('essais')}`, `Sharpe ${num(r.best)}`, `${tr('Chance')} ${num(r.luck)}`] }}
  draw={(g, w, h) => { const L = 34, R = w - 8, B = h - 18, T = 8, all = list.flatMap(r => [r.best, r.luck ?? r.best]), hi = Math.max(.5, ...all) * 1.12, lo = Math.min(0, ...all), X = (n: number) => L + n / (list.at(-1)?.n || 1) * (R - L), Y = (v: number) => T + (hi - v) / (hi - lo) * (B - T)
    g.textBaseline = 'middle'; for (let i = 0; i <= 3; i++) { const v = lo + (hi - lo) * i / 3; g.strokeStyle = ink('--grid'); g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(R, Y(v)); g.stroke(); g.fillStyle = ink('--soft'); g.textAlign = 'right'; g.fillText(num(v, 1), L - 6, Y(v)) }
    if (!list.length) return
    g.textAlign = 'right'; g.fillText(`${num(list.at(-1)!.n, 0)} ${tr('essais')}`, R, h - 6)
    const line = (get: (r: Race) => number | null, color: string, dash: number[], close?: boolean) => { const l = list.filter(r => get(r) != null); if (!l.length) return; g.beginPath(); l.forEach((r, i) => i ? g.lineTo(X(r.n), Y(get(r)!)) : g.moveTo(X(r.n), Y(get(r)!))); g.strokeStyle = color; g.lineWidth = 2; g.setLineDash(dash); g.stroke(); g.setLineDash([]); const e = l.at(-1)!; g.fillStyle = color; g.beginPath(); g.arc(X(e.n), Y(get(e)!), 3, 0, 7); g.fill(); if (close) { g.beginPath(); l.forEach((r, i) => i ? g.lineTo(X(r.n), Y(get(r)!)) : g.moveTo(X(r.n), Y(get(r)!))); g.lineTo(X(e.n), Y(lo)); g.lineTo(X(l[0].n), Y(lo)); g.globalAlpha = .12; g.fill(); g.globalAlpha = 1 } g.lineWidth = 1 }
    line(r => r.best, ink(beats ? '--up' : '--series'), [], true); line(r => r.luck, ink('--accent'), [5, 4]) }} />

function Log({ log, busy, sealed }: { log: LogLine[]; busy: boolean; sealed: number }) {
  const box = useRef<HTMLDivElement>(null); useEffect(() => { box.current?.scrollTo(0, box.current.scrollHeight) }, [log.length])
  return <Tile name={log.length ? 'Journal' : 'Comment ça cherche'} area="lo">{log.length ? <div className="seek-log" ref={box}>{log.map((l, i) => <p key={i}><time>{new Date(l.at).toTimeString().slice(0, 8)}</time><span>{l.kind === 'failed' ? l.why : phrase(l as unknown as Say)}</span></p>)}{busy && <p><i className="caret" /></p>}</div>
    : <Path list={[
      { name: 'Couper', pic: 'cut', what: 'Les prix sont coupés en deux. La fin est mise sous scellés.', detail: [`${pct(sealed, 0)} ${tr("de l'historique reste invisible jusqu'à la fin.")}`] },
      { name: 'Fabriquer', pic: 'build', what: 'La machine fabrique des stratégies et les juge sur le début seulement.' },
      { name: 'Affiner', pic: 'refine', what: 'Les meilleures sont affinées. Celles qui font le même pari sont écartées.' },
      { name: 'Ouvrir les scellés', pic: 'seal', what: 'Les scellés sont ouverts une seule fois, pour quelques finalistes.' },
      { name: 'Passer au tribunal', pic: 'gate', what: 'Celles qui passent vont au tribunal. Souvent, aucune ne survit, et le terminal le dit.', tone: 'main' }]} />}</Tile>
}

function Result({ r, c }: { r: Found; c: Ctx }) {
  const [at, setAt] = useState(0), s = r.sheets[Math.min(at, r.sheets.length - 1)], k = r.risk, score = (a: Aim) => r.goal === 'capital' ? num(a.score) : pct(a.score, 0)
  const open = async () => { try { if (s.dataset !== c.dataset) await c.reload(s.dataset); c.setMoney({ ...c.money, risk: s.risk }); c.setSpec(s.spec); c.go('backtest') } catch (e) { c.fail(e) } }
  const more = <>{r.data && <div className="used-list">{(r.all_data ?? [r.data]).map(d => <Prices key={d.name} d={d} />)}</div>}
      <dl className="pairs"><div><dt>Stratégies essayées</dt><dd>{num(k.attempts, 0)}</dd></div><div><dt>Meilleur Sharpe appris</dt><dd>{num(k.best_sharpe)}</dd></div><div><dt>Sharpe dû à la chance</dt><dd className={k.beats_luck ? '' : 'warn'}>{num(k.luck_sharpe)}</dd></div><div title={phrase(k.text)}><dt>La meilleure du passé perd ensuite</dt><dd className={k.loses_after == null ? '' : k.loses_after >= .3 ? 'down' : k.loses_after >= .15 ? 'warn' : ''}>{pct(k.loses_after, 0)}</dd></div></dl>
      {r.tips.length > 0 && <ul className="tips">{r.tips.map(t => <li key={t.template}>{phrase(t)}</li>)}</ul>}</>
  return <><Told tried={k.attempts} sheets={r.sheets} good={r.outcome === 'found'} head={phrase(r.title)} text={phrase(r.text)} on={r.sheets.indexOf(s)} pick={setAt} more={more} />
    <Tile name="Finalistes, jugées sur la période jamais vue" area="lo">{!s ? <Empty>Aucune stratégie n'est arrivée en finale.</Empty> : <>
      <div className="finals" data-final>{r.sheets.map((x, i) => <button key={x.id} aria-pressed={x === s} onClick={() => setAt(i)}><b>{x.name}</b><span className={STATE[x.status][1]}>{STATE[x.status][0]}</span></button>)}</div>
      <div className="final"><div className="fill"><Lines label="Capital" area base={1} split={s.split} rows={[{ name: 'Stratégie', values: s.curve, color: ink('--series') }]} at={s.curve.map((_, i) => i < s.split ? 'appris' : 'jamais vu')} say={v => pct(v - 1, 0)} /></div>
        <div className="final-in"><Judged s={s} goal={r.goal} score={score} />
          <div className="row-end"><button onClick={() => c.save(s.spec)}>Enregistrer</button><button className="primary" onClick={open}>Ouvrir dans Backtest</button></div></div></div></>}</Tile></>
}

/** The answer first, then the same figures on the prices it learned from and on prices it never saw. */
function Judged({ s, goal, score }: { s: Sheet; goal: Goal; score: (a: Aim) => string }) {
  const a = s.learned, b = s.sealed, luck = s.goal.luck, share = goal !== 'capital', won = share && luck != null ? s.goal.sealed.score > luck : s.goal.sealed.score > 0, sure = s.p_corrected <= .05, cls = won ? 'up' : 'down'
  const rows: [string, string, string, string][] = [['Rendement', pct(a.return), pct(b.return), tone(b.return)], ['Sharpe', num(a.sharpe), num(b.sharpe), tone(b.sharpe)], ['Drawdown max', pct(a.drawdown), pct(b.drawdown), ''], ['Trades', num(a.trades, 0), num(b.trades, 0), '']], w = (v: number) => `${Math.max(0, Math.min(1, v)) * 100}%`
  const tests: [string, string, string, boolean][] = [...(share && luck != null ? [['Fait mieux que le hasard', score(s.goal.sealed), `${tr('hasard')} ${pct(luck, 0)}`, won] as [string, string, string, boolean]] : []), ['Gagne sur le jamais vu', pct(b.return), 'au-dessus de 0%', b.return > 0], ["Résiste au nombre d'essais", pct(s.p_corrected, s.p_corrected < .1 ? 1 : 0), '5% au plus', sure]]
  return <div className="vd"><header className={STATE[s.status][1]}><b>{STATE[s.status][0]}</b><span>{phrase(s.reason)}</span></header>
    <ul className="vd-tests">{tests.map(([n, v, need, ok]) => <li key={n} className={ok ? 'up' : 'down'}><i>{ok ? '✓' : '×'}</i><b>{n}</b><span>{need}</span><strong>{v}</strong></li>)}</ul>
    <table><thead><tr><th /><th className="n">Appris</th><th className="n">Jamais vu</th></tr></thead><tbody>{share && <tr className="main"><td>{SCORE[goal]}<span className="vd-bar"><i style={{ width: w(s.goal.sealed.score) }} className={cls} /><u style={{ left: w(s.goal.learned.score) }} />{luck != null && <s style={{ left: w(luck) }} />}</span></td><td className="n">{score(s.goal.learned)}</td><td className={'n ' + cls}>{score(s.goal.sealed)}</td></tr>}{rows.map(([k, x, y, c]) => <tr key={k}><td>{k}</td><td className="n">{x}</td><td className={'n ' + c}>{y}</td></tr>)}</tbody></table></div>
}

/** Every strategy tried: its worst fall across, its score up. New ones land with a ring; the best keeps a cross. */
function Cloud({ points, busy, y, share }: { points: Point[]; busy: boolean; y: string; share: boolean }) {
  const el = useRef<HTMLCanvasElement>(null), box = useRef({ points, busy, share, y }), mouse = useRef<{ x: number; y: number } | null>(null), [tip, setTip] = useState<{ x: number; y: number; p: Point }>(); box.current = { points, busy, share, y }
  const none = useMemo(() => !points.length, [points])
  useEffect(() => { let seen = 0, last = 0, X1 = .3, Y0 = 0, Y1 = .5, told = '', drew = -1
    return loop(ms => { const cv = el.current; if (!cv) return; const { points, busy, share, y } = box.current, w = cv.clientWidth, h = cv.clientHeight, d = devicePixelRatio || 1, dt = Math.min(.1, (ms - last) / 1000); last = ms; if (!w || !h) return
      if (points.length < seen) seen = 0
      seen = still() ? points.length : Math.min(points.length, seen + Math.max(40, (points.length - seen) * 3) * dt)
      const n = Math.floor(seen), l = points.slice(0, n), q = (v: number[], p: number) => v.length ? v.sort((a, b) => a - b)[Math.floor(p * (v.length - 1))] : 0, k = still() ? 1 : .15
      const quiet = !busy && n === points.length && !mouse.current && drew === n && ms % 1000 > 40; if (quiet) return; drew = n
      if (n > 3) { X1 += (Math.max(.02, q(l.map(p => p.x), .97) * 1.08) - X1) * k; const v = l.map(p => p.y); Y0 += ((share ? 0 : q(v, .03)) - Y0) * k; Y1 += (Math.max(share ? .1 : .2, q(v, .998)) * 1.08 - Y1) * k }
      if (cv.width !== Math.round(w * d) || cv.height !== Math.round(h * d)) { cv.width = Math.round(w * d); cv.height = Math.round(h * d) }
      const g = cv.getContext('2d')!; g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h); g.font = `11.5px ${ink('--num')}`; g.textBaseline = 'middle'; g.lineWidth = 1
      const L = 48, B = h - 34, X = (v: number) => L + Math.min(1, v / X1) * (w - L - 14), Y = (v: number) => 10 + (1 - Math.max(0, Math.min(1, (v - Y0) / (Y1 - Y0 || 1)))) * (B - 10)
      for (let i = 0; i <= 4; i++) { const yy = 10 + i / 4 * (B - 10), xx = L + i / 4 * (w - L - 14); g.strokeStyle = ink('--grid'); g.beginPath(); g.moveTo(L, yy); g.lineTo(w - 14, yy); g.moveTo(xx, 10); g.lineTo(xx, B); g.stroke(); g.fillStyle = ink('--soft'); g.textAlign = 'right'; const v = Y1 - i / 4 * (Y1 - Y0); g.fillText(share ? pct(v, 0) : num(v, 1), L - 7, yy); g.textAlign = i === 4 ? 'right' : 'center'; g.fillText(pct(X1 * i / 4, 0), xx, B + 11) }
      g.fillStyle = ink('--mid'); g.textAlign = 'right'; g.fillText(`${tr('Plus forte chute')} →`, w - 14, h - 8); g.textAlign = 'left'; g.fillText(`↑ ${tr(y)}`, L, h - 8)
      let top: Point | undefined, near: Point | undefined, best = 150; const m = mouse.current
      l.forEach((p, i) => { const x = X(p.x), yy = Y(p.y), age = n - i, on = p.status !== 'out'; g.globalAlpha = on ? .85 : .35; g.fillStyle = ink(p.status === 'refined' ? '--lineA' : on ? '--series' : '--edge'); const s = on ? 3 : 2; g.fillRect(x - s / 2, yy - s / 2, s, s); if (busy && age < 10 && on) { g.globalAlpha = 1 - age / 10; g.strokeStyle = g.fillStyle; g.beginPath(); g.arc(x, yy, 3 + age, 0, 7); g.stroke() } if (on && (!top || p.y > top.y)) top = p; if (m) { const e = (x - m.x) ** 2 + (yy - m.y) ** 2; if (e < best) { best = e; near = p } } }); g.globalAlpha = 1
      if (top) { const x = X(top.x), yy = Y(top.y); g.strokeStyle = ink('--strong'); g.setLineDash([2, 4]); g.beginPath(); g.moveTo(L, yy); g.lineTo(w - 14, yy); g.moveTo(x, 10); g.lineTo(x, B); g.stroke(); g.setLineDash([]); g.strokeRect(x - 5, yy - 5, 10, 10) }
      const key = near ? near.id + near.y : ''; if (key !== told) { told = key; setTip(near && m ? { x: m.x, y: m.y, p: near } : undefined) }
    }) }, [])
  return <div className="arena seek-cloud" onPointerMove={e => { const b = e.currentTarget.getBoundingClientRect(); mouse.current = { x: e.clientX - b.left, y: e.clientY - b.top } }} onPointerLeave={() => { mouse.current = null; setTip(undefined) }}><canvas ref={el} role="img" aria-label={tr('Chaque point est une stratégie essayée')} />
    {none && <div className="empty">{busy ? 'Premiers essais…' : 'Choisis un objectif puis lance la recherche.'}</div>}{tip && <div className="bt-tip" style={{ left: Math.min(tip.x + 14, (el.current?.clientWidth ?? 400) - 240), top: Math.max(4, tip.y - 74) }}><div>{tip.p.name}</div><div>{`Sharpe ${num(tip.p.sharpe)}, ${tip.p.trades} trades`}</div><div>{title(tip.p.dataset)}</div></div>}</div>
}
