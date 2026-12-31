import { useEffect, useMemo, useState } from 'react'
import { Gavel } from 'lucide-react'
import { api, num, pct, type Spec } from './api'
import type { Ctx } from './App'
import type { Tone } from './Core'
import { looked } from './Backtest'
import { Net } from './Net'
import { ink } from './design'
import { Bar, Choose, Desk, Empty, Field, Group, Old, Tile, useJob } from './Kit'
import { english, lang, plain, tr } from './lang'
import { Bars, Bell, Lines, type Bins } from './Plots'

export type Say = { text: string; template: string; values: Record<string, number | string | null> }
/** A sentence of the server, with its figures written like everywhere else. */
export const phrase = (s: Say) => plain(english(s.template).replace(/\{(\w+)(?::([%i2]))?\}/g, (_, k, f) => { const v = s.values[k]; return v == null ? tr('aucun') : typeof v === 'string' ? tr(v) : f === '%' ? pct(v) : num(v, f === '2' ? 2 : 0) }))
type State = 'pass' | 'doubt' | 'fail' | 'none'
type Draw = { kind: string; samples?: number[]; real?: number; mark?: number; marks?: number[]; value?: number; unit?: string; x?: number[]; y?: number[]; mark_x?: number; mark_y?: number; names?: string[]; curves?: number[][]; line?: number[]; labels?: string[]; values?: number[]; trades?: number[]; curve?: number[]; split?: number | null }
type Trial = { id: string; name: string; question: string; key: boolean; value: number | null; threshold: number; unit: string; state: State; reason: Say; draw: Draw }
export type Judged = { verdict: { id: 'fail' | 'good' | 'doubt'; name: string; weighs: { id: string; name: string; state: State; reason: Say }[]; count: Record<State, number>; rules: string[]; caution: string }; trials: Trial[]; opened: boolean; tries: number; sample: { bars: number; sealed_bars: number; trades: number; average_trade: number | null; start: string; end: string; last: string } }
type Live = { trial?: string; name?: string; question?: string; progress?: number; samples?: number[] | null; real?: number | null; threshold?: number | null; x?: number[] | null; y?: number[] | null; trials?: Trial[] }
type Room = { trials: { id: string; name: string; question: string; key: boolean }[]; rules: string[]; caution: string }

const TONE: Record<State, Tone> = { pass: 'up', doubt: 'warn', fail: 'down', none: '' }, WORD: Record<State, string> = { pass: 'Réussie', doubt: 'Doute', fail: 'Échec', none: 'Non jugée' }
const SEAL: Record<Judged['verdict']['id'], Tone> = { fail: 'down', good: 'up', doubt: 'warn' }
const REGIME: Record<string, string> = { up: 'Tendance haussière', down: 'Tendance baissière', calm: 'Calme', choppy: 'Hésitant', wild: 'Très agité' }
const shown = (t: Trial) => t.value == null ? '–' : t.unit === 'share' ? pct(t.value) : num(t.value, t.unit === 'count' ? 0 : 2)

/** Counts per slice, without the few extremes that would flatten the rest. */
export function bins(v: number[], real: number, n = 48): Bins {
  const s = [...v].sort((a, b) => a - b), q = (p: number) => s[Math.floor(p * (s.length - 1))], a = Math.min(q(.005), real), b = Math.max(q(.995), real), pad = (b - a) * .04 || .01, low = a - pad, high = b + pad, count = Array(n).fill(0)
  for (const x of v) count[Math.min(n - 1, Math.max(0, Math.floor((x - low) / (high - low) * n)))]++
  return { count, low, high, real }
}

function Drawing({ d }: { d: Draw }) {
  const say = (v: number) => d.unit === 'ratio' ? num(v) : pct(v, 0), at = (n: number) => Array.from({ length: n }, (_, i) => `${Math.round(i / (n - 1) * 100)}%`)
  const dots = useMemo(() => d.samples && d.samples.length > 4 && d.real != null ? bins(d.samples, d.real) : null, [d])
  if (d.kind === 'dots') return dots ? <Bell label="Résultats des versions au hasard" b={dots} marks={d.mark != null ? [[d.mark, 'Seuil']] : []} say={say} split={v => v < 0} /> : <Empty>Pas assez de données.</Empty>
  if (d.kind === 'fan') return <Lines label="Capital sur des prix bruités" base={1} faint={.3} rows={[...d.curves!.map((c, i): { name: string; values: number[]; color: string; width: number; faint: boolean } => ({ name: String(i), values: c, color: ink('--lineC'), width: 1, faint: true })), { name: 'Stratégie', values: d.line!, color: ink('--strong'), width: 2 }]} at={at(d.line!.length)} say={v => pct(v - 1, 0)} />
  if (d.kind === 'curves') { const n = Math.min(...d.curves!.map(c => c.length)); return <><span className="legend-row pad">{d.names!.map((x, i) => <span key={x}><i style={{ background: i ? 'var(--lineA)' : 'var(--series)' }} />{x}</span>)}</span><Lines label="Capital" wide base={1} rows={d.curves!.map((c, i) => ({ name: d.names![i], values: c.slice(0, n), color: ink(i ? '--lineA' : '--series') }))} at={at(n)} say={v => pct(v - 1, 0)} /></> }
  if (d.kind === 'curve') return d.curve?.length ? <Lines label="Capital" area base={1} split={d.split ?? undefined} rows={[{ name: 'Stratégie', values: d.curve, color: ink('--series') }]} at={at(d.curve.length)} say={v => pct(v - 1, 0)} /> : <Empty>Pas assez de données.</Empty>
  if (d.kind === 'line') return <Lines label="Résultat selon l'épreuve" base={d.mark_y} split={d.x!.findIndex(x => x >= d.mark_x!)} rows={[{ name: 'Résultat', values: d.y!, color: ink('--series') }]} at={d.x!.map(x => String(x))} say={say} />
  if (d.kind === 'bars') return <Bars label="Résultat par partie" v={d.values!} names={d.labels!.map(l => REGIME[l] ?? l.slice(0, 7))} say={v => pct(v)} />
  if (d.kind === 'gauge') { const top = Math.max(d.marks!.at(-1)! * 1.6, d.value! * 1.05); return <div className="dose"><b>{num(d.value!, 0)}</b><div><i style={{ width: `${Math.min(1, d.value! / top) * 100}%` }} />{d.marks!.map(m => <em key={m} style={{ left: `${m / top * 100}%` }}>{m}</em>)}</div></div> }
  return <Empty>Pas assez de données.</Empty>
}

/** Every trial once, in boxes of one size, the key ones first. The two opinions give the verdict of the server: the lowest wins. */
function Sheet({ trials, by, got }: { trials: Room['trials']; by: Map<string, Trial>; got?: Judged['verdict']['id'] }) {
  const key = trials.filter(t => t.key), rest = trials.filter(t => !t.key), n = (l: typeof trials, s: State) => l.filter(t => by.get(t.id)?.state === s).length, done = got != null, OPINION = { fail: ['Échec', 'down'], doubt: ['Doute', 'warn'], good: ['Good', 'up'] } as const
  const failed = n(rest, 'fail'), of = lang === 'fr' ? 'sur' : 'of'
  // Three failures fail the strategy. One, or more than two doubts, leaves a doubt. A doubt on a key trial is already told by the first line.
  const rows: [string, typeof trials, keyof typeof OPINION][] = [
    ['Épreuves clés', key, n(key, 'fail') ? 'fail' : n(key, 'pass') === key.length ? 'good' : 'doubt'],
    ['Autres épreuves', rest, failed >= 3 ? 'fail' : failed || n(rest, 'doubt') > 2 ? 'doubt' : 'good']]
  const left = key.length - n(key, 'pass')
  const why = !done ? 'Lance les tests pour avoir la réponse.' : got === 'good' ? 'Elle passe les épreuves clés, même sur la période jamais vue.' : got === 'fail' ? (n(key, 'fail') ? 'Une seule épreuve clé ratée suffit pour un échec.' : 'Trois épreuves ratées suffisent pour un échec.') : left ? tr(left > 1 ? 'Il reste {n} épreuves clés à réussir.' : 'Il reste une épreuve clé à réussir.').replace('{n}', String(left)) : "Les épreuves clés passent, mais d'autres restent fragiles."
  return <div className="cz-count">{rows.map(([name, list, s]) => <div key={name} style={{ flexGrow: Math.ceil(list.length / 4) }}><div><b>{name}</b><small>{done ? `${n(list, 'pass')} ${of} ${list.length} ${tr('réussies')}` : `${list.length} ${tr('à passer')}`}</small></div>
      <span>{list.map(t => { const x = by.get(t.id)?.state; return <i key={t.id} className={x ? TONE[x] : ''} title={x && `${tr(t.name)}, ${tr(WORD[x]).toLowerCase()}`}>{t.name}</i> })}</span><u className={done ? OPINION[s][1] : ''}>{done ? OPINION[s][0] : '–'}</u></div>)}
    <footer><b>Verdict</b><small>{why}</small><u className={done ? OPINION[got][1] : ''}>{done ? OPINION[got][0] : '–'}</u></footer></div>
}

export function Tribunal(c: Ctx) {
  const [room, setRoom] = useState<Room>(), [tries, setTries] = useState(1), [mode, setMode] = useState<'quick' | 'full'>('quick'), [pick, setPick] = useState<string>()
  useEffect(() => { api<Room>('/tribunal').then(setRoom).catch(c.fail) }, [])
  const job = useJob<Judged>('tribunal', c.fail), live = (job.run as { live?: Live } | undefined)?.live, r = job.busy ? undefined : job.result
  const ask = (spec: Spec | undefined, reveal: boolean) => ({ dataset: c.dataset, spec, money: { ...c.money, currency: undefined }, unseen: c.unseen, tries, mode, reveal })
  const { reveal: _, ...now } = ask(c.spec, false), { reveal: __, ...then } = job.asked ?? {}, old = !!r && JSON.stringify(now) !== JSON.stringify(then)
  const start = (reveal = false) => { setPick(undefined); if (reveal) looked({ dataset: c.dataset, unseen: c.unseen }); job.start('/jobs/tribunal', ask(c.spec, reveal)) }
  const done = r?.trials ?? (job.busy ? live?.trials : undefined) ?? [], by = new Map(done.map(t => [t.id, t]))
  const on = pick ?? (job.busy ? live?.trial : r ? r.verdict.weighs[0]?.id ?? 'luck' : undefined), seen = on ? by.get(on) : undefined, about = room?.trials.find(t => t.id === on)
  if (!room) return <Empty>Chargement…</Empty>
  const nodes = room.trials.map(t => { const x = by.get(t.id), run = job.busy && live?.trial === t.id && !x; return { name: t.name, note: x ? WORD[x.state] : run ? 'En cours' : t.key ? 'Épreuve clé' : 'Épreuve', value: x ? shown(x) : run ? pct(live?.progress ?? 0, 0) : '', side: x && t.key ? 'clé' : '', run, share: run ? live?.progress ?? 0 : x ? 1 : 0, tone: x ? TONE[x.state] : '' as Tone, off: !x && !run, title: tr(t.question), pick: () => setPick(t.id) } })
  const growing = job.busy && seen === undefined && live?.trial === on ? live : undefined
  return <div className="sx-inst rows tight"><Desk c={c}><Group name="Jugement"><Field label="Essais faits" value={tries} min={1} max={1e6} step={10} w={70} set={v => setTries(Math.round(v))} /><label>Épreuves<select className="mid" value={mode} onChange={e => setMode(e.target.value as 'quick')}><option value="quick">Rapides</option><option value="full">Complètes</option></select></label>
      <button className="primary tall" disabled={!c.spec || !c.dataset || job.busy} onClick={() => start()}><Gavel size={15} />{job.busy ? 'Tests en cours' : 'Lancer les tests'}</button></Group></Desk>
    {!c.spec ? <Choose c={c} /> : <div className="sx-page p-court">
      <Tile name="Le verdict" area="ve" note={job.busy ? <Bar value={job.share} /> : r ? <span className="tally"><Old when={old} />{([['pass', 'réussie'], ['doubt', 'doute'], ['fail', 'échec']] as const).map(([k, l]) => <span key={k} className={TONE[k]}><b>{r.verdict.count[k]}</b> {tr(r.verdict.count[k] > 1 ? l + 's' : l)}</span>)}</span> : '12 épreuves'}>
        <Net busy={job.busy} small={job.busy ? 'Épreuve' : r ? 'Verdict' : '12 épreuves'} big={job.busy ? `${done.length + 1 > 12 ? 12 : done.length + 1} / 12` : r ? r.verdict.name : 'En attente'} note={job.busy ? tr(live?.name ?? '') : r ? `${num(r.sample.trades, 0)} trades` : tr('Lance les tests')} tone={r ? SEAL[r.verdict.id] : ''} nodes={nodes} /></Tile>
      <Tile name={about?.name ?? 'Une épreuve'} area="ep" note={seen ? <b className={TONE[seen.state]}>{WORD[seen.state]}</b> : about ? 'pas encore jugée' : undefined}>{!about ? <Empty>Clique sur une épreuve pour la lire.</Empty> : <>
        <div className="plead"><b>{tr(about.question).replace(/ %/g, '%')}</b>{seen && <p>{phrase(seen.reason)}</p>}</div>
        {seen ? <div className="fill"><Drawing key={seen.id} d={seen.draw} /></div> : growing?.samples && growing.samples.length > 4 && growing.real != null ? <div className="fill"><Drawing d={{ kind: 'dots', samples: growing.samples, real: growing.real, mark: growing.threshold ?? undefined }} /></div> : <Empty>{growing ? 'Calcul…' : "Cette épreuve n'a pas encore eu lieu."}</Empty>}</>}</Tile>
      <Tile name="Ce qui a pesé" area="pe">{r ? <><ul className="weighs">{r.verdict.weighs.map(w => <li key={w.id}><button onClick={() => setPick(w.id)}><i className={TONE[w.state]} /><b>{w.name}</b><span>{phrase(w.reason)}</span></button></li>)}</ul>
        {!r.opened && c.unseen > 0 && <div className="sealed"><div><b>La période jamais vue est fermée</b><span>{`${num(r.sample.sealed_bars, 0)} ${tr("bougies gardées de côté. Ouvre-les une seule fois, quand la stratégie est définitive.")}`}</span></div><button disabled={old} onClick={() => start(true)}>Ouvrir et juger</button></div>}</> : <Empty>Le verdict et ses raisons s'écrivent ici.</Empty>}</Tile>
      <Tile name="Ce qui décide du verdict" area="re" note="règles fixées avant le test"><Sheet trials={room.trials} by={by} got={r?.verdict.id} /></Tile>
    </div>}</div>
}
