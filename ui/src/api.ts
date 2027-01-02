import { reason } from './errors'
import { lang, tr } from './lang'

export type Reading = { ind: string; p?: Record<string, number>; out?: number; lag?: number; tf?: string }
export type Past = { price: string; lag?: number; tf?: string }
export type Formula = { calc: string; x?: Operand[]; n?: number; when?: Cond[]; lag?: number }
export type Operand = number | string | Reading | Past | Formula
/** A comparison, or a group of them. */
export type Plain = { a: Operand; op: string; b: Operand; within?: number }
export type Cond = Plain | { any: Cond[]; within?: number } | { all: Cond[]; within?: number } | { not: Cond; within?: number }
export type Size = { kind: string; v: number }
export type Level = { kind: 'level'; long?: Operand; short?: Operand; follow?: boolean }
export type Exits = { stop?: Size | Level; target?: Size | Level; trail?: Size & { start?: number }; breakeven?: Size; partials?: (Size & { share: number })[]; bars?: number }
export type Hours = { from: string; to: string; zone?: string; days?: number[]; flat?: boolean }
export type Spec = { id?: string; name: string; family: string; long: Cond[]; short: Cond[]; exit_long?: Cond[]; exit_short?: Cond[]; sl_atr: number; tp_atr: number; atr: number; exits?: Exits; hours?: Hours; limits?: { day?: number; wait?: number } }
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
    if (j.state === 'failed') throw new Error(reason(j.error))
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
const PRICE: Record<string, string> = { close: 'clôture', open: 'ouverture', high: 'plus haut', low: 'plus bas', volume: 'volume', hl2: 'milieu haut-bas', hlc3: 'moyenne haut-bas-clôture', ohlc4: 'moyenne des 4 prix' }
const FR = lang === 'fr', ago = (n?: number, tf?: string) => !n ? '' : FR ? ` il y a ${n} bougie${n > 1 ? 's' : ''}${tf ? ` ${tf}` : ''}` : ` ${n} ${tf ? `${tf} ` : ''}bar${n > 1 ? 's' : ''} ago`
const on = (tf?: string) => tf ? FR ? ` en ${tf}` : ` on ${tf}` : ''
const SIGN: Record<string, string> = { add: ' + ', sub: ' − ', mul: ' × ', div: ' ÷ ' }
const CALC: Record<string, [string, string]> = { min: ['le plus petit de', 'the lowest of'], max: ['le plus grand de', 'the highest of'], abs: ['valeur absolue de', 'absolute value of'], neg: ['moins', 'minus'], sqrt: ['racine de', 'square root of'], log: ['logarithme de', 'logarithm of'], sign: ['signe de', 'sign of'], floor: ['partie entière de', 'whole part of'],
  sma: ['moyenne', 'average'], ema: ['moyenne exponentielle', 'exponential average'], rma: ['moyenne de Wilder', 'Wilder average'], wma: ['moyenne pondérée', 'weighted average'], sum: ['somme', 'sum'], highest: ['plus haut', 'highest'], lowest: ['plus bas', 'lowest'], stdev: ['écart-type', 'standard deviation'], change: ['variation', 'change'], rank: ['rang', 'rank'] }
/** A value said in words, whatever its depth. */
export const show = (x: Operand): string => {
  if (typeof x !== 'object') return typeof x === 'string' && PRICE[x] ? tr(PRICE[x]) : String(x)
  if ('price' in x) return show(x.price) + on(x.tf) + ago(x.lag, x.tf)
  if ('ind' in x) return `${x.ind}${x.p ? `(${Object.values(x.p).join(', ')})` : ''}${line(x.ind, x.out ?? 0)}${on(x.tf)}${ago(x.lag, x.tf)}`
  const v = (x.x ?? []).map(show), name = CALC[x.calc]?.[FR ? 0 : 1] ?? x.calc, when = (x.when ?? []).map(rule).join(FR ? ' et ' : ' and ')
  const said = x.calc === 'highest' && x.x?.[0] === 'high' || x.calc === 'lowest' && x.x?.[0] === 'low' ? FR ? `${name} des ${x.n} bougies` : `${name} ${v[0]} of ${x.n} bars` : SIGN[x.calc] ? `(${v.join(SIGN[x.calc])})` : x.calc === 'if' ? FR ? `(${v[0]} si ${when}, sinon ${v[1]})` : `(${v[0]} if ${when}, else ${v[1]})`
    : x.calc === 'value' ? FR ? `${v[0]} au dernier moment où ${when}` : `${v[0]} the last time ${when}` : x.calc === 'since' ? FR ? `bougies depuis que ${when}` : `bars since ${when}`
    : x.calc === 'count' ? FR ? `nombre de fois sur ${x.n} bougies où ${when}` : `times over ${x.n} bars that ${when}` : x.n ? FR ? `${name} (${v[0]}) sur ${x.n} bougies` : `${name} ${v[0]} over ${x.n} bars` : `${name} ${v.join(', ')}`
  return said + ago(x.lag)
}
const OPS: Record<string, string> = { cross_up: 'croise au-dessus de', cross_down: 'croise en dessous de', '>=': '≥', '<=': '≤', '==': '=', '!=': '≠' }
export const plain = (c: Cond): c is Plain => 'op' in c
export const rule = (c: Cond): string => ('any' in c ? `(${c.any.map(rule).join(FR ? ' ou ' : ' or ')})` : 'all' in c ? `(${c.all.map(rule).join(FR ? ' et ' : ' and ')})` : 'not' in c ? `${FR ? 'pas' : 'not'} (${rule(c.not)})`
  : `${show(c.a)} ${OPS[c.op] ? tr(OPS[c.op]) : c.op} ${show(c.b)}`) + ((c.within ?? 1) > 1 ? ` (${tr('dans les')} ${c.within} ${tr('dernières bougies')})` : '')
/** Every comparison of a list, those of the groups included. */
export const flat = (l: Cond[] = []): Plain[] => l.flatMap(c => 'any' in c ? flat(c.any) : 'all' in c ? flat(c.all) : 'not' in c ? flat([c.not]) : [c])
/** Is the size of a position taken from the risk? */
export const hasStop = (s?: Spec | null) => !!s && (s.sl_atr > 0 || !!s.exits?.stop || !!s.exits?.trail && !s.exits.trail.start)

const far = (x: Size | Level): string => 'v' in x ? `${+x.v.toFixed(4)}${x.kind === 'percent' ? '%' : x.kind === 'r' ? ' R' : x.kind === 'atr' ? ' ATR' : ` ${tr('points')}`}`
  : [x.long !== undefined && `${FR ? 'achat' : 'buy'} ${show(x.long)}`, x.short !== undefined && `${FR ? 'vente' : 'sell'} ${show(x.short)}`].filter(Boolean).join(', ')
const DAYS = FR ? ['lun', 'mar', 'mer', 'jeu', 'ven', 'sam', 'dim'] : ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
/** How a strategy leaves, and when it may trade, in words. */
export function protection(s: Spec): string[] {
  const e = s.exits ?? {}, h = s.hours, out: string[] = []
  const stop = e.stop ?? (s.sl_atr ? { kind: 'atr', v: s.sl_atr } : undefined), goal = e.target ?? (s.tp_atr ? { kind: 'atr', v: s.tp_atr } : undefined)
  out.push(stop ? `${tr('stop à')} ${far(stop)}${'follow' in stop && stop.follow ? `, ${tr('déplacé à chaque bougie')}` : ''}` : e.trail && !e.trail.start ? '' : tr('aucun stop'))
  if (e.trail) out.push(`${tr('stop suiveur à')} ${far(e.trail)}${e.trail.start ? `${FR ? ', dès' : ', from'} ${far({ kind: e.trail.kind, v: e.trail.start })} ${FR ? 'de gain' : 'of profit'}` : ''}`)
  if (e.breakeven) out.push(`${tr("stop ramené à l'entrée après")} ${far(e.breakeven)}`)
  for (const p of e.partials ?? []) out.push(FR ? `${Math.round(p.share * 100)}% fermés à ${far(p)}` : `${Math.round(p.share * 100)}% closed at ${far(p)}`)
  out.push(goal ? `${tr('objectif à')} ${far(goal)}` : tr('aucun objectif'))
  if (e.bars) out.push(FR ? `sortie après ${e.bars} bougies` : `out after ${e.bars} bars`)
  if (h) out.push(`${FR ? `de ${h.from} à ${h.to}` : `${h.from} to ${h.to}`} (${(h.zone ?? 'UTC').split('/').pop()!.replace('_', ' ')})${h.days?.length ? `, ${h.days.map(d => DAYS[d]).join(' ')}` : ''}${h.flat ? FR ? ', tout est fermé à la fin' : ', all closed at the end' : ''}`)
  if (s.limits?.day) out.push(FR ? `${s.limits.day} trade${s.limits.day > 1 ? 's' : ''} par jour au plus` : `${s.limits.day} trade${s.limits.day > 1 ? 's' : ''} a day at most`)
  if (s.limits?.wait) out.push(FR ? `${s.limits.wait} bougies d'attente après un trade` : `${s.limits.wait} bars to wait after a trade`)
  return out.filter(Boolean)
}
