import { lookNow } from '../design'
import { useEffect, useState, type ReactNode } from 'react'
import { api, num } from '../api'
import { ink } from '../design'
import { useCanvas } from '../fx'
import { Empty, Tile } from '../Kit'
import { lang, locale, tr } from '../lang'
import { Plot, nice, type Row } from '../Plots'

export type Event = { time: string; title: string; source: string; high: boolean; all_day?: boolean }
export type Calendar = { events: Event[]; sources: Record<string, { at: number | null; error?: string | null }>; fred: boolean; say?: string | null }
export type Line = { t: string[]; v: number[] }
export type Key = { id: string; unit: string; digits: number; group: string; source: string; published: string | null; every: string; value: number; date: string; late?: boolean; change: number | null; month: number | null; year: number | null; rank: number | null; score: number | null; since: string; line: number[] }
export type Part = { at: number | null; error: string | null; ok: boolean; date?: string; published?: string | null; keys?: Key[] } & Record<string, any>

export const when = (e: Event) => new Date(e.time).toLocaleString(locale, e.all_day ? { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'America/New_York' } : { weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', timeZone: lookNow().zone })
export function useClock() { const [t, set] = useState(Date.now()); useEffect(() => { const i = setInterval(() => set(Date.now()), 1000); return () => clearInterval(i) }, []); return t }
export function Countdown({ to }: { to: string }) {
  const s = Math.max(0, Math.floor((Date.parse(to) - useClock()) / 1000)), d = Math.floor(s / 86400), two = (v: number) => String(v).padStart(2, '0')
  return <span>{d ? `${d} ${lang === 'fr' ? 'j' : 'd'} ` : ''}{two(Math.floor(s / 3600) % 24)}:{two(Math.floor(s / 60) % 60)}:{two(s % 60)}</span>
}

/** One request a source, shared by every tile that reads it. */
const book = new Map<string, { at: number; got: Promise<unknown> }>()
export function usePart<T = Part>(name: string): T | undefined {
  const [x, set] = useState<T>()
  useEffect(() => {
    let on = true
    const load = () => {
      const old = book.get(name)
      if (!old || Date.now() - old.at > 6e5) book.set(name, { at: Date.now(), got: api(`/macro/${name}`).catch((e: Error) => { book.delete(name); return { ok: false, at: null, error: e.message } }) })
      book.get(name)!.got.then(v => on && set(v as T))
    }
    load()
    const i = setInterval(load, 6e5)
    return () => { on = false; clearInterval(i) }
  }, [name])
  return x
}

export const signed = (v: number | null | undefined, d = 2, unit = '') => v == null ? '–' : `${+v.toFixed(d) > 0 ? '+' : ''}${num(v, d)}${unit}`
export const bp = (v: number | null | undefined) => v == null ? '–' : signed(v * 100, 0)
export const at = (l: { tenors: number[]; today: number[] } | undefined, x: number) => l?.today[l.tenors.indexOf(x)]
export const tenor = (y: number) => y < .99 ? `${+(y * 12).toFixed(1)} ${tr('m')}` : `${y} ${tr(y > 1 ? 'ans' : 'an')}`
const MONTH = (d: string, long = false) => new Date(d + 'T00:00:00Z').toLocaleDateString(locale, { month: long ? 'long' : 'short', year: 'numeric', timeZone: 'UTC' })
/** A date said the way its series is dated: a day, a week, a month or a quarter. */
export const dated = (d: string, every = 'day') => every === 'month' ? MONTH(d) : every === 'quarter' ? `${lang === 'fr' ? 'T' : 'Q'}${Math.ceil(+d.slice(5, 7) / 3)} ${d.slice(0, 4)}` : new Date(d + 'T00:00:00Z').toLocaleDateString(locale, { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' })
export const short = (d: string) => new Date(d + 'T00:00:00Z').toLocaleDateString(locale, { day: 'numeric', month: 'short', timeZone: 'UTC' })
export const monthly = (t: string[]) => t.map(d => d.slice(0, 7))

/** Tile with its source, its date and one sentence that says what it means. It speaks for itself when the source is missing. */
export function Box({ name, area, of, from, every, why, extra, children }: { name: string; area: string; of: (Part | undefined)[] | Part | undefined; from: string; every?: string; why?: string; extra?: ReactNode; children: () => ReactNode }) {
  const all = Array.isArray(of) ? of : [of], main = all[0], ready = !!main?.ok
  const said = ready && main.date ? dated(main.date, every) : '', out = ready && main.published && main.published !== main.date ? `, ${tr('publié le')} ${short(main.published)}` : ''
  const bad = all.find(p => p?.error)
  return <Tile name={name} area={area} cls="mx" note={extra ?? (said ? `${tr(from)}, ${said}${out}` : tr(from))}>
    <div className="mx-in">{ready ? children() : <Empty>{main ? `${tr('Donnée absente : la source ne répond pas.')} (${main.error ?? tr(from)})` : 'Chargement…'}</Empty>}</div>
    {ready && bad && <p className="note warn">{`${tr('Source injoignable. Dernière copie affichée si elle existe.')} (${bad.error})`}</p>}
    {why && <p className="mx-why">{why}</p>}</Tile>
}
export const Keys = ({ list }: { list: [string, string][] }) => <p className="note"><span className="legend-row">{list.map(([c, l]) => <span key={l}><i style={{ background: c }} />{l}</span>)}</span></p>
export const legend = (rows: Row[]) => <Keys list={rows.map(r => [r.color, r.name])} />
export const Rank = ({ v }: { v: number | null }) => v == null ? <>–</> : <><span className="rank"><i style={{ left: `${v * .94}%` }} /></span><span className={v >= 90 || v <= 10 ? 'mx-far' : ''}>{num(v, 0)}</span></>

/** Small line without axes. */
export function Spark({ values, zero }: { values: number[]; zero?: boolean }) {
  const ref = useCanvas((c, w, h) => {
    const lo = Math.min(...values, zero ? 0 : Infinity), hi = Math.max(...values, zero ? 0 : -Infinity), Y = (v: number) => 3 + (hi - v) / (hi - lo || 1) * (h - 6), X = (i: number) => i / (values.length - 1 || 1) * (w - 5) + 1
    if (zero) { c.strokeStyle = ink('--edge'); c.beginPath(); c.moveTo(0, Y(0)); c.lineTo(w, Y(0)); c.stroke() }
    c.strokeStyle = c.fillStyle = ink('--series'); c.lineWidth = 1.4; c.beginPath(); values.forEach((v, i) => c.lineTo(X(i), Y(v))); c.stroke()
    c.beginPath(); c.arc(X(values.length - 1), Y(values.at(-1)!), 2, 0, 7); c.fill()
  }, [values])
  return <canvas ref={ref} className="spark" />
}

/** Cells shaded blue above zero, red below. The figure is always written. */
export function Shades({ rows, cols, v, say, top, corner = '', names }: { rows: string[]; cols: string[]; v: (number | null | undefined)[][]; say: (v: number) => string; top?: number; corner?: string; names?: string }) {
  const m = top ?? Math.max(1e-9, ...v.flat().map(x => Math.abs(x ?? 0)))
  return <div className="mx-scroll"><table className={'mx-shades ' + (names ?? '')}><thead><tr><th>{corner}</th>{cols.map((c, j) => <th key={j} className="n">{c}</th>)}</tr></thead><tbody>{v.map((r, i) => <tr key={i}><th>{rows[i]}</th>{r.map((x, j) =>
    <td key={j} className="n" title={x == null ? undefined : `${tr(rows[i])}, ${tr(cols[j])} : ${say(x)}`} style={x == null ? undefined : { background: `color-mix(in srgb, var(${x >= 0 ? '--series' : '--down'}) ${Math.round(Math.min(1, Math.abs(x) / m) * 52)}%, var(--panel))` }}>{x == null ? '–' : say(x)}</td>)}</tr>)}</tbody></table></div>
}

/** Stacked parts above and below zero, with their total as a mark. */
export function Stack({ names, parts, total, say, label, whole }: { names: string[]; parts: { name: string; color: string; v: (number | null)[] }[]; total: (number | null)[]; say: (v: number) => string; label: string; whole: string }) {
  const sum = (i: number, s: number) => parts.reduce((a, p) => a + (Math.sign(p.v[i] ?? 0) === s ? p.v[i]! : 0), 0), hi = Math.max(.1, ...names.map((_, i) => sum(i, 1))) * 1.06, lo = Math.min(-.1, ...names.map((_, i) => sum(i, -1))) * 1.06, L = 46
  return <Plot label={label} deps={[parts]} read={(w, _, p) => { const i = Math.floor(p.x / (w - L) * names.length); return names[i] == null ? null : [names[i], `${tr(whole)}  ${total[i] == null ? '–' : say(total[i]!)}`, ...parts.map(q => `${tr(q.name)}  ${q.v[i] == null ? '–' : say(q.v[i]!)}`)] }}
    draw={(c, w, h, p) => { const H = h - 18, W = (w - L) / names.length, Y = (v: number) => (hi - v) / (hi - lo) * H; c.textBaseline = 'middle'
      for (const v of nice(lo, hi, H / 44)) { c.strokeStyle = ink(v === 0 ? '--edge' : '--grid'); c.beginPath(); c.moveTo(0, Y(v)); c.lineTo(w - L, Y(v)); c.stroke(); c.fillStyle = ink('--soft'); c.textAlign = 'left'; if (Y(v) > 6 && Y(v) < H - 2) c.fillText(say(v), w - L + 6, Y(v)) }
      names.forEach((n, i) => { let up = 0, low = 0; c.globalAlpha = p && Math.floor(p.x / W) !== i ? .55 : 1
        for (const q of parts) { const v = q.v[i] ?? 0, from = v >= 0 ? up : low; c.fillStyle = q.color; const a = Y(from), b = Y(from + v); c.fillRect(i * W + W * .18, Math.min(a, b) + .5, W * .64, Math.max(0, Math.abs(a - b) - 1)); if (v >= 0) up += v; else low += v }
        c.globalAlpha = 1; const t = total[i]; if (t != null) { c.fillStyle = ink('--strong'); c.strokeStyle = ink('--panel'); c.lineWidth = 2; c.beginPath(); c.arc((i + .5) * W, Y(t), 4, 0, 7); c.fill(); c.stroke(); c.lineWidth = 1 }
        if (W > 46 || i % 2 === 0) { c.fillStyle = ink('--soft'); c.textAlign = 'center'; c.fillText(n, (i + .5) * W, h - 6) } }) }} />
}

const mix = (a: number[], b: number[], k: number) => `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * k)).join(',')})`
const RAMP = [[238, 243, 249], [150, 186, 224], [29, 92, 168], [16, 36, 72]]
export const shade = (k: number) => { const p = Math.min(2.999, Math.max(0, k) * 3), i = Math.floor(p); return mix(RAMP[i], RAMP[i + 1], p - i) }
/** Whole history of the curve: one row a maturity, one column a week, darker when the rate is higher. */
export function Surface({ t, tenors, v }: { t: string[]; tenors: number[]; v: (number | null)[][] }) {
  const flat = v.flat().filter((x): x is number => x != null), lo = Math.min(...flat), hi = Math.max(...flat), L = 58, n = t.length, m = tenors.length
  const spot = (w: number, h: number, p: { x: number; y: number }) => [Math.floor((p.x - L) / (w - L) * n), m - 1 - Math.floor(p.y / (h - 18) * m)]
  return <><Plot label="Histoire de toute la courbe" deps={[t]} read={(w, h, p) => { const [i, j] = spot(w, h, p); return v[j]?.[i] == null ? null : [t[i], `${tenor(tenors[j])}  ${num(v[j][i])}%`] }}
    draw={(c, w, h, p) => { const H = h - 18, W = (w - L) / n, B = H / m; c.textBaseline = 'middle'
      v.forEach((r, j) => { const y = (m - 1 - j) * B; r.forEach((x, i) => { if (x != null) { c.fillStyle = shade((x - lo) / (hi - lo)); c.fillRect(L + i * W, y, W + .6, B - 1) } }); c.fillStyle = ink('--soft'); c.textAlign = 'right'; c.fillText(tenor(tenors[j]), L - 6, y + B / 2) })
      let last = ''; t.forEach((d, i) => { const y = d.slice(0, 4); if (y !== last && i && +y % (w > 700 ? 2 : 4) === 0) { c.fillStyle = ink('--soft'); c.textAlign = 'center'; c.fillText(y, L + i * W, h - 6) } last = y })
      if (p && p.x > L) { const [i] = spot(w, h, p); c.strokeStyle = ink('--panel'); c.beginPath(); c.moveTo(L + (i + .5) * W, 0); c.lineTo(L + (i + .5) * W, H); c.stroke() } }} />
    <p className="note mx-ramp"><span>{num(lo)}%</span><i style={{ background: `linear-gradient(90deg, ${[0, .33, .66, 1].map(shade).join(',')})` }} /><span>{num(hi)}%</span></p></>
}

export type Step = { date: string; growth: number; inflation: number; name: string }
export const REGIMES: Record<string, string> = { overheating: 'Surchauffe', expansion: 'Expansion calme', stagflation: 'Stagflation', slowdown: 'Ralentissement' }
/** Growth against inflation: the last year walks through the four corners. */
export function Quadrant({ path }: { path: Step[] }) {
  const X1 = Math.max(.3, ...path.map(p => Math.abs(p.growth))) * 1.25, Y1 = Math.max(1, ...path.map(p => Math.abs(p.inflation))) * 1.25, B = 20
  const P = (s: Step, w: number, h: number) => [(s.growth + X1) / (2 * X1) * w, (Y1 - s.inflation) / (2 * Y1) * (h - B)]
  const near = (w: number, h: number, a: { x: number; y: number }) => { let b = 900, f = -1; path.forEach((s, i) => { const [x, y] = P(s, w, h), k = (x - a.x) ** 2 + (y - a.y) ** 2; if (k < b) { b = k; f = i } }); return f }
  return <Plot label="Régime de croissance et d'inflation" deps={[path]} read={(w, h, p) => { const s = path[near(w, h, p)]; return s ? [dated(s.date, 'month'), tr(REGIMES[s.name]), `${tr('Activité')}  ${signed(s.growth)}`, `${tr("Accélération de l'inflation")}  ${signed(s.inflation, 1)} pt`] : null }}
    draw={(c, w, h, p) => { const H = h - B, now = path.at(-1)!, names: (() => void)[] = []; c.textBaseline = 'middle'
      const say = (text: string, x: number, y: number) => { c.strokeStyle = ink('--panel'); c.lineWidth = 5; c.strokeText(text, x, y); c.fillText(text, x, y) }  // a rim of background keeps words readable over the trace
      const corner = (x: number, y: number, name: string, right: boolean, low: boolean) => { const on = now.name === name; c.fillStyle = on ? ink('--picked') : ink('--zebra'); c.fillRect(x + 1, y + 1, w / 2 - 2, H / 2 - 2); names.push(() => { c.fillStyle = ink(on ? '--strong' : '--soft'); c.textAlign = right ? 'right' : 'left'; c.font = `${on ? 600 : 400} 12.5px ${ink('--num')}`; say(tr(REGIMES[name]), right ? x + w / 2 - 9 : x + 9, low ? y + H / 2 - 13 : y + 13) }) }
      corner(0, 0, 'stagflation', false, false); corner(w / 2, 0, 'overheating', true, false); corner(0, H / 2, 'slowdown', false, true); corner(w / 2, H / 2, 'expansion', true, true); c.font = `11.5px ${ink('--num')}`
      c.lineJoin = 'round'; c.lineWidth = 1.6; path.forEach((s, i) => { if (!i) return; const a = P(path[i - 1], w, h), b = P(s, w, h); c.globalAlpha = .2 + .8 * i / path.length; c.strokeStyle = ink('--series'); c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.stroke() })
      const f = p ? near(w, h, p) : -1
      path.forEach((s, i) => { const [x, y] = P(s, w, h), last = i === path.length - 1; c.globalAlpha = last || i === f ? 1 : .3 + .6 * i / path.length; c.fillStyle = ink(last ? '--strong' : '--series'); c.beginPath(); c.arc(x, y, last ? 6 : i === f ? 5 : 3, 0, 7); c.fill(); if (last) { c.strokeStyle = ink('--panel'); c.lineWidth = 2; c.stroke() } }); c.globalAlpha = 1
      names.forEach(f => f()); c.font = `11.5px ${ink('--num')}`
      const [x, y] = P(now, w, h); c.fillStyle = ink('--strong'); c.textAlign = x > w - 90 ? 'right' : 'left'; say(dated(now.date, 'month'), x + (x > w - 90 ? -11 : 11), y + 1)
      c.fillStyle = ink('--soft'); c.textAlign = 'left'; c.fillText(tr("← sous sa tendance"), 2, h - 7); c.textAlign = 'right'; c.fillText(tr('activité au-dessus →'), w - 2, h - 7) }} />
}
