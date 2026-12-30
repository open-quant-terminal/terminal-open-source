import { ShieldCheck, TriangleAlert } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api, num } from './api'
import type { Ctx } from './App'
import { loadFeeds } from './Feeds'
import { tr } from './lang'

type Near = { name: string; connector: string; symbol: string; tf: string; stored: boolean; label: string }
export type Used = { name: string; label: string; source: string; symbol: string; tf: string; instrument: string; instrument_label: string; start: string; end: string; bars: number; warnings: string[] }
type Judged = { account_kind: string | null; level: 'ok' | 'warn' | 'refuse'; say: string; proposals: Near[]; data: Used[] }
const kept = new Map<string, Judged>()

/** Are these prices the ones the account trades? Asked again when the markets or the account change. */
export function useFit(datasets: string[], account?: string | null, search = false) {
  const key = datasets.length ? `/library/check?datasets=${datasets.map(encodeURIComponent).join(',')}${account ? `&account=${encodeURIComponent(account)}` : ''}${search ? '&search=true' : ''}` : ''
  const [r, setR] = useState<Judged | undefined>(kept.get(key))
  useEffect(() => { let on = true; setR(kept.get(key)); if (key && !kept.has(key)) api<Judged>(key).then(x => { kept.set(key, x); if (on) setR(x) }).catch(() => {}); return () => { on = false } }, [key])
  return r
}
export type Plan = { level: 'ok' | 'refuse'; say: string; daily: boolean; stored?: boolean; source?: string; instrument_label?: string; years?: number; slow?: boolean }
/** The prices a prop search would take for a market of the list, before it starts. */
export function usePlan(market: string, tf: string, account: string, again: unknown) {
  const [r, setR] = useState<Plan>()
  useEffect(() => { let on = true; setR(undefined); if (market) api<Plan>(`/markets/plan?market=${market}&tf=${tf}&account=${encodeURIComponent(account)}`).then(x => { if (on) setR(x) }).catch(() => {}); return () => { on = false } }, [market, tf, account, again])
  return r
}
export function Planned({ p, daily }: { p?: Plan; daily: () => void }) {
  if (!p) return null
  if (p.level === 'refuse') return <div className="fit refuse"><TriangleAlert size={14} /><span>{p.say}</span>{p.daily && <button className="primary" onClick={daily}>Passer en 1 jour</button>}</div>
  return <p className="fit good"><ShieldCheck size={14} /><span>{`${tr(p.source!)}, ${tr(p.instrument_label!)}, ${num(p.years!, 0)} ${tr(p.stored ? "ans d'historique déjà chargés" : 'ans à télécharger au premier lancement')}${p.slow ? `, ${tr('jusqu’à une demi-heure la première fois')}` : ''}`}</span></p>
}
export const Nature = ({ d }: { d?: Pick<Used, 'instrument' | 'instrument_label' | 'warnings'> }) => d ? <span className={'kind k-' + d.instrument} title={d.warnings.map(tr).join(' ') || undefined}>{d.instrument_label}</span> : null

/** Says it when the prices do not suit the account, and puts the right market one click away. */
export function Fit({ c, fit, take }: { c: Ctx; fit?: Judged; take: (name: string, instead: string[]) => void }) {
  const [busy, setBusy] = useState('')
  if (!fit || fit.level === 'ok') return fit?.account_kind === 'futures' ? <p className="fit good"><ShieldCheck size={14} /><span>Prix de futures, comme sur ce compte.</span></p> : null
  const wrong = fit.data.filter(d => d.instrument !== 'future').map(d => d.name)
  const get = async (n: Near) => { setBusy(n.name); try { let name = n.name; if (!n.stored) { name = (await api<{ name: string }>('/datasets/fetch', { connector: n.connector, symbol: n.symbol, tf: n.tf, bars: 20000 })).name; await loadFeeds() } await c.reload(name); take(name, wrong) } catch (e) { c.fail(e) } finally { setBusy('') } }
  return <div className={'fit ' + fit.level}><TriangleAlert size={14} /><span>{fit.say}</span>{fit.proposals.slice(0, 3).map(n => <button key={n.name} className="primary" disabled={!!busy} onClick={() => get(n)}>{busy === n.name ? 'Chargement…' : `${tr(n.stored ? 'Prendre' : 'Charger')} ${n.label}`}</button>)}</div>
}
/** Which prices a finished search really used. */
export const Prices = ({ d }: { d?: Used }) => d ? <span className="used"><Nature d={d} />{`${tr(d.label)} ${d.symbol} ${d.tf}, ${tr(d.source)}, ${d.start.slice(0, 10)} – ${d.end.slice(0, 10)}`}</span> : null
