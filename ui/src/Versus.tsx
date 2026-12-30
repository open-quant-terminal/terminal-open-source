import { useEffect, useMemo, useState } from 'react'
import { api, type Money, type Spec } from './api'
import { Markets } from './Feeds'
import { Empty, asset, useAsk } from './Kit'
import { tr } from './lang'
import { Bench } from './Designs'

type N = number | null
type Side = { return: number; cagr: N; volatility: number; sharpe: number; drawdown: number }
type Versus = { name: string; days: number; years: number; start: string; end: string; own: Side; other: Side; beta: number; alpha: number; alpha_t: N; correlation: N; tracking: number; information: N; excess: number; same_risk: { size: number; return: number }
  up_capture: N; down_capture: N; months: number; months_ahead: number; by_year: { year: number; own: number; other: number }[]; time: number[]; curve_own: number[]; curve_other: number[] }
export type Asked = { dataset: string; spec: Spec; money: Money; start: string; end: string; unseen: number }

/** The same money, the same days, in a benchmark. */
export function Against({ ask, reveal, datasets }: { ask: Asked; reveal: boolean; datasets: string[] }) {
  const [against, set] = useState(localStorage.getItem('benchmark') ?? ''), [indices, setIndices] = useState<{ id: string; name: string }[]>([]), known = !against || against.startsWith('index:') || datasets.includes(against) ? against : ''
  useEffect(() => { api<typeof indices>('/benchmark/indices').then(setIndices).catch(() => {}) }, [])
  const body = useMemo(() => ({ ...ask, start: ask.start || null, end: ask.end || null, reveal, against: known }), [ask, reveal, known]), { r, bad } = useAsk<Versus>('/benchmark', body, known)
  const name = !known ? tr('Acheter et garder') : indices.find(i => i.id === known)?.name ?? `${asset(known).label} ${asset(known).tf}`
  return <div className="versus"><div className="versus-bar"><label className="inline">Benchmark<select value={known} onChange={e => { set(e.target.value); localStorage.setItem('benchmark', e.target.value) }}><option value="">{tr('Le même marché, acheté et gardé')}</option><optgroup label={tr('Indices, sans dividendes')}>{indices.map(i => <option key={i.id} value={i.id}>{i.name}</option>)}</optgroup><Markets datasets={datasets} /></select></label>
    <span className="legend-row"><span><i style={{ background: 'var(--series)' }} />Stratégie</span><span><i style={{ background: 'var(--lineA)' }} />{name}</span></span></div>
    {bad ? <Empty>{bad}</Empty> : !r ? <Empty>Calcul…</Empty> : <Bench r={r} name={name} />}</div>
}
