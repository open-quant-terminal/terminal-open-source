import { reason } from './errors'
import { lang, tr } from './lang'

export type Operand = number | string | { ind: string; p?: Record<string, number>; out?: number; lag?: number }
export type Cond = { a: Operand; op: string; b: Operand; within?: number }
export type Spec = { id?: string; name: string; family: string; long: Cond[]; short: Cond[]; exit_long?: Cond[]; exit_short?: Cond[]; sl_atr: number; tp_atr: number; atr: number }
export type Quality = { bars: number; start: string; end: string; step_seconds: number; gaps: number; longest_gap_hours: number; flat_bars: number; repaired?: number; suspicious_spikes: number; zero_volume_bars: number }
export type Bars = { name: string; quality: Quality; time: number[]; open: number[]; high: number[]; low: number[]; close: number[]; volume: number[] }
/** How the chart draws one output: see openterminal/display.py. */
export type Output = { label: string; draw: 'line' | 'hist' | 'step' | 'zone' | 'dots' | 'arrow' | 'state' | 'window' | 'hidden'; pane: 'price' | 'own'; to?: string; fill?: string; paints?: string; at?: 'above' | 'below'; tone?: 'up' | 'down'; fit?: boolean; axis?: number; states?: Record<string, string>; /** Written on a stretch of time. */ name?: string }
export type Display = { outputs: Record<string, Output>; bounds: [number | null, number | null] | null; guides: number[]; decimals: number | null; format?: 'price' | 'volume' | 'auto'; robust?: boolean; candles?: string[]; empty: string; warmup?: number | string; needs?: string[]; /** Longest bar, in seconds, that still falls inside its hours. */ max_step?: number; too_long?: string }
export type Indicator = { display?: Display;  name: string; label: string; what: string; words?: string; group: string; params: Record<string, number>; outputs: string[]; overlay: boolean; off_price: string[]; role?: string | null; locked?: boolean }
export type Trade = { entry_time: string; exit_time: string; side: number; entry: number; exit: number; size: number; pnl: number; reason: string }
export type Test = { metrics: Record<string, number | null>; trades: Trade[]; trades_total: number; tunables: string[]; time: number[]; equity: number[] }
export type Connector = { id: string; label: string; note: string; keys: { name: string; set: boolean }[]; example: string; ready: boolean; group: string; live: boolean; popular: string[]; page: string; catalogue: boolean }
export type Money = { cash: number; risk: number; allocation: number; max_leverage: number; allow_short: boolean; spread_bps: number; slippage_bps: number; commission_bps: number; /** Percent per year for the nights. */ financing?: number; /** Costs of the market tested, instead of the ones above. */ auto?: boolean; /** One's own costs, with the market rate of each night kept. */ rates?: boolean; currency?: string }

export async function api<T>(path: string, body?: unknown): Promise<T> {
  const form = body instanceof FormData
  const r = await fetch('/api' + path, body === undefined ? undefined : {
    method: 'POST', body: form ? body : JSON.stringify(body), headers: form ? undefined : { 'content-type': 'application/json' },
  })
  const text = await r.text()
  let json: any
  try { json = JSON.parse(text) } catch { throw new Error(`Réponse illisible du serveur (${r.status})`) }
  if (!r.ok) throw new Error(typeof json.detail === 'string' ? reason(json.detail) : (json.detail ?? []).map((d: any) => `${d.loc?.at(-1)} : ${d.msg}`).join(' ; '))
  return json
}

export type LogLine = { at: string; kind: string } & Record<string, any>
export type Path = { n: number; state: number; days: number; line: number[] }
/** What a running computation says about itself. */
export type Run = { state: string; stage: string; done: number; total: number; log: LogLine[]; paths: Path[]; rates: number[]; points?: (number | null)[][] }

export async function follow<T>(id: string, tick: (r: Run) => void): Promise<T> {
  for (;;) {
    const j = await api<Run & { result: T; error: string }>('/jobs/' + id)
    tick(j)
    if (j.state === 'done') return j.result
    if (j.state === 'failed') throw new Error(j.error)
    if (j.state === 'cancelled') throw new Error('')
    await new Promise(r => setTimeout(r, 250))
  }
}
export const runJob = async <T,>(path: string, body: unknown, tick: (share: number) => void) => follow<T>((await api<{ id: string }>(path, body)).id, j => tick(j.total > 1 ? j.done / j.total : 0))

export const pct = (v: number | null | undefined, d = 1) => v == null ? '–' : `${(v * 100).toFixed(d).replace(/^-(0\.?0*)$/, '$1')}%`
export const num = (v: number | null | undefined, d = 2) => v == null ? '–' : v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }).replaceAll(',', ' ').replace(/^-(0\.?0*)$/, '$1')
/** Millions said in short, for the edge of a chart. */
export const brief = (v: number, cur = '') => Math.abs(v) >= 1e9 ? `${(v / 1e9).toFixed(Math.abs(v) >= 1e11 ? 0 : Math.abs(v) >= 1e10 ? 1 : 2)}${lang === 'fr' ? 'Md' : 'B'}${cur}` : Math.abs(v) >= 1e6 ? `${(v / 1e6).toFixed(Math.abs(v) >= 1e7 ? 0 : 1)}M${cur}` : num(v, 0) + cur
/** An amount in the currency of the account. */
export const cash = (v: number | null | undefined, cur = '', d = 0) => v == null ? '–' : num(v, d) + cur
export { day } from './clock'

/** Output names by indicator, filled with the catalogue: a rule then names the line it reads. */
export const OUTPUTS: Record<string, string[]> = {}
const line = (ind: string, out: number) => { const o = OUTPUTS[ind]; if ((o?.length ?? 1) < 2) return ''; const s = o[out].toLowerCase().replace(ind.toLowerCase(), ''); return s ? ' ' + s : '' }
const PRICE: Record<string, string> = { close: 'clôture', open: 'ouverture', high: 'plus haut', low: 'plus bas', volume: 'volume' }
const show = (x: Operand): string => typeof x === 'object'
  ? `${x.ind}${x.p ? `(${Object.values(x.p).join(', ')})` : ''}${line(x.ind, x.out ?? 0)}${x.lag ? lang === 'fr' ? ` il y a ${x.lag} bougie${x.lag > 1 ? 's' : ''}` : ` ${x.lag} bar${x.lag > 1 ? 's' : ''} ago` : ''}` : typeof x === 'string' && PRICE[x] ? tr(PRICE[x]) : String(x)
const OPS: Record<string, string> = { cross_up: 'croise au-dessus de', cross_down: 'croise en dessous de' }
export const rule = (c: Cond) => `${show(c.a)} ${OPS[c.op] ? tr(OPS[c.op]) : c.op} ${show(c.b)}${(c.within ?? 1) > 1 ? ` (${tr('dans les')} ${c.within} ${tr('dernières bougies')})` : ''}`
