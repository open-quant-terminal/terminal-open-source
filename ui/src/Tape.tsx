import { num, pct } from './api'
import { ASSET } from './macro/names'
import { dated, usePart } from './macro/kit'

const SHOWN = ['spx', 'rut', 'vix', 'us2', 'us10', 'us30', 'dollar', 'EURUSD', 'GBPUSD', 'USDJPY', 'gold', 'wti', 'gas', 'btc', 'eth']
/** Markets at a glance, end of day. Stops under the pointer. */
export function Tape() {
  const p = usePart('assets'), rows = (p?.rows ?? []).filter((r: any) => SHOWN.includes(r.id) && r.day != null)
  if (!rows.length) return <div className="tape"><small>{p ? 'marchés indisponibles' : 'chargement des marchés'}</small></div>
  const line = (k: number) => <div key={k} aria-hidden={k > 0}>{rows.map((r: any) => <span key={r.id}><b>{ASSET[r.label] ?? r.label}</b>{r.what === 'price' && r.value != null && !/^us\d/.test(r.id) && <i>{num(r.value, r.value < 10 ? 4 : 2)}</i>}<em className={r.day >= 0 ? 'up' : 'down'}>{`${r.day >= 0 ? '▲ +' : '▼ '}${pct(r.day, 2)}`}</em></span>)}</div>
  return <div className="tape" role="marquee" aria-label="Marchés, fin de journée">{[0, 1, 2].map(line)}<small>{dated((p as any).date)}</small></div>
}
