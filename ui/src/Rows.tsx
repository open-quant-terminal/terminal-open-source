import type { ReactNode } from 'react'
import { pct } from './api'
import { tr } from './lang'

const share = (v: number, lo: number, hi: number) => Math.max(0, Math.min(100, (v - lo) / (hi - lo || 1) * 100))
/** A probable range on a scale that every row shares, with the measure on it and zero as a thin line. */
export const Range = ({ low, high, at, lo, hi, title }: { low: number | null; high: number | null; at: number | null; lo: number; hi: number; title?: string }) => <span className="range" title={title}>
  {lo < 0 && hi > 0 && <s style={{ left: `${share(0, lo, hi)}%` }} />}{low != null && high != null && <i style={{ left: `${share(low, lo, hi)}%`, right: `${100 - share(high, lo, hi)}%` }} />}{at != null && <b style={{ left: `${share(at, lo, hi)}%` }} />}</span>
/** A gain to the right of the middle, a loss to the left. */
export const Swing = ({ v, top }: { v: number; top: number }) => <span className="swingbar"><i className={v < 0 ? 'bad' : 'good'} style={{ width: `${Math.min(1, Math.abs(v) / (top || 1)) * 50}%` }} /></span>
/** The prices as one band: the part that serves to search, then the part that stays closed. */
export function Band({ name, start, end, unseen }: { name?: ReactNode; start?: string; end?: string; unseen: number }) {
  const a = start ? Date.parse(start) : NaN, z = end ? Date.parse(end) : NaN, say = (t: number) => Number.isFinite(t) ? new Date(t).toISOString().slice(0, 7) : '–'
  return <div className="band">{name && <b>{name}</b>}<div style={{ gridTemplateColumns: `${1 - unseen}fr ${unseen}fr` }}><i>{`${pct(1 - unseen, 0)} ${tr('pour chercher')}`}</i><u><span>{`${pct(unseen, 0)} ${tr('jamais vu')}`}</span></u></div>
    <p><span>{say(a)}</span><span style={{ left: `${(1 - unseen) * 100}%` }}>{say(a + (z - a) * (1 - unseen))}</span><span>{say(z)}</span></p></div>
}
/** A few settings, one box each. */
export const Facts = ({ list }: { list: [string, ReactNode, string?][] }) => <dl className="factgrid">{list.map(([k, v, why]) => <div key={k} title={why && tr(why)}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
