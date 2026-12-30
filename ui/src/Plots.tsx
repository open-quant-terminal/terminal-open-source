import { useRef, useState } from 'react'
import { num, pct } from './api'
import { ink } from './design'
import { useCanvas } from './fx'
import { tr } from './lang'

/** Canvas chart with a reading under the pointer. */
export type Pointer = { x: number; y: number } | null
export function Plot({ draw, read, deps, className = '', label, onPick }: { draw: (c: CanvasRenderingContext2D, w: number, h: number, at: Pointer) => void; read: (w: number, h: number, at: { x: number; y: number }) => string[] | null; deps: unknown[]; className?: string; label: string; onPick?: (w: number, h: number, at: { x: number; y: number }) => void }) {
  const [at, setAt] = useState<Pointer>(null), box = useRef<HTMLDivElement>(null)
  const ref = useCanvas((c, w, h) => { c.font = `11.5px ${ink('--num')}`; draw(c, w, h, at) }, [...deps, at])
  const w = box.current?.clientWidth ?? 0, h = box.current?.clientHeight ?? 0, lines = at && read(w, h, at)
  const spot = (e: { clientX: number; clientY: number }) => { const b = box.current!.getBoundingClientRect(); return { x: e.clientX - b.left, y: e.clientY - b.top } }
  return <div ref={box} className={'bt-plot ' + className} role="img" aria-label={label} onPointerMove={e => setAt(spot(e))} onPointerLeave={() => setAt(null)} onClick={onPick && (e => onPick(w, h, spot(e)))}>
    <canvas ref={ref} />{lines && <div className="bt-tip" style={{ left: Math.max(4, at.x > w / 2 ? at.x - 14 : at.x + 14), top: Math.max(4, Math.min(at.y - 20, h - 22 * lines.length - 8)), transform: at.x > w / 2 ? 'translateX(-100%)' : undefined }}>{lines.map((l, i) => <div key={i}>{l}</div>)}</div>}</div>
}
export const nice = (lo: number, hi: number, n: number) => { const raw = (hi - lo) / n || 1, p = 10 ** Math.floor(Math.log10(raw)), s = [1, 2, 2.5, 5, 10].map(k => k * p).find(k => k >= raw * .999)!; const out = []; for (let v = Math.ceil(lo / s - 1e-9) * s; v <= hi + s * 1e-6; v += s) out.push(Math.abs(v) < s * 1e-6 ? 0 : v); return out }
const R = 58
type G = CanvasRenderingContext2D
export const date = (t: number) => new Date(t * 1000).toISOString().slice(0, 10)

/** Horizontal lines with their value on the right. */
export function grid(c: G, w: number, h: number, lo: number, hi: number, Y: (v: number) => number, say: (v: number) => string, right = R) {
  c.lineWidth = 1; c.textAlign = 'left'; c.textBaseline = 'middle'
  for (const v of nice(lo, hi, Math.max(2, h / 48))) { const y = Y(v); if (y < 5 || y > h - 4) continue; c.strokeStyle = ink('--grid'); c.beginPath(); c.moveTo(0, y); c.lineTo(w - right, y); c.stroke(); c.fillStyle = ink('--soft'); c.fillText(say(v), w - right + 7, y) }
}
export const path = (c: G, v: (number | null)[], X: (i: number) => number, Y: (v: number) => number) => { c.beginPath(); let pen = false; v.forEach((x, i) => { if (x == null) { pen = false; return } if (pen) c.lineTo(X(i), Y(x)); else c.moveTo(X(i), Y(x)); pen = true }) }
const cross = (c: G, x: number, h: number) => { c.strokeStyle = ink('--soft'); c.lineWidth = 1; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(x, 0); c.lineTo(x, h); c.stroke(); c.setLineDash([]) }

export type Row = { name: string; values: (number | null)[]; color: string; width?: number; faint?: boolean }
/** One or several lines on a shared axis. `at` names each position. */
export function Lines({ rows, at: when, say, base, split, zero, area, label, wide, faint = 0.45, max = 9 }: { rows: Row[]; at: string[]; say: (v: number) => string; base?: number; split?: number; wide?: boolean; zero?: boolean; area?: boolean; label: string; faint?: number; max?: number }) {
  const flat = rows.flatMap(r => r.values).filter((v): v is number => v != null), n = when.length
  if (n < 2 || !flat.length) return <div className="empty">Pas assez de données.</div>
  let lo = Math.min(...[base, zero ? 0 : undefined].filter((v): v is number => v != null)), hi = lo === Infinity ? -Infinity : lo
  for (const v of flat) { if (v < lo) lo = v; if (v > hi) hi = v }
  const log = !!wide && lo > 0 && hi / lo > 8, U = (v: number) => log ? Math.log(v) : v // equal steps for equal percentages, once a line multiplies
  if (log) { lo /= 1.12; hi *= 1.12 } else { const pad = (hi - lo) * .05 || Math.abs(hi) * .01 || 1; lo -= pad; hi += pad }
  const X = (i: number, w: number) => i / (n - 1) * (w - R), I = (x: number, w: number) => Math.min(n - 1, Math.max(0, Math.round(x / (w - R) * (n - 1))))
  return <Plot label={label} deps={[rows, when]} read={(w, _, p) => { if (p.x > w - R) return null; const i = I(p.x, w); return [tr(when[i]), ...rows.filter(r => r.values[i] != null).slice(0, max).map(r => `${rows.length > 1 ? tr(r.name) + '  ' : ''}${say(r.values[i]!)}`)] }}
    draw={(c, w, h, p) => { const H = h - 20, Y = (v: number) => 2 + (U(hi) - U(v)) / (U(hi) - U(lo)) * (H - 4), W = w - R
      if (log) { const all: number[] = []; for (let e = Math.floor(Math.log10(lo)); e <= Math.log10(hi); e++) for (const m of hi / lo > 60 ? [1, 3] : [1, 2, 5]) { const v = m * 10 ** e; if (v > lo && v < hi) all.push(v) } c.lineWidth = 1; c.textAlign = 'left'; for (const v of all) { c.strokeStyle = ink('--grid'); c.beginPath(); c.moveTo(0, Y(v)); c.lineTo(W, Y(v)); c.stroke(); c.fillStyle = ink('--soft'); c.fillText(say(v), W + 7, Y(v)) } } else grid(c, w, H, lo, hi, Y, say)
      const long = Math.max(...[0, .5, 1].map(q => c.measureText(tr(when[Math.round(q * (n - 1))] ?? '')).width)), k = Math.max(1, Math.floor(W / Math.max(110, long * 1.5 + 14))); c.fillStyle = ink('--soft')
      if (split != null && new Set(when).size === 2) { c.textAlign = 'center'; c.fillText(tr(when[0]), X(split, w) / 2, h - 8); c.fillText(tr(when[n - 1]), (X(split, w) + W) / 2, h - 8) } // two zones, each named once
      else for (let i = 0; i <= k; i++) { c.textAlign = i ? i === k ? 'right' : 'center' : 'left'; c.fillText(tr(when[Math.round(i / k * (n - 1))]), i / k * W, h - 8) }
      if (split != null) { c.fillStyle = ink('--warn') + '12'; c.fillRect(X(split, w), 0, W - X(split, w), H); c.strokeStyle = ink('--warn'); c.setLineDash([4, 3]); c.beginPath(); c.moveTo(X(split, w), 0); c.lineTo(X(split, w), H); c.stroke(); c.setLineDash([]) }
      if (base != null) { c.strokeStyle = ink('--bench'); c.setLineDash([4, 3]); c.beginPath(); c.moveTo(0, Y(base)); c.lineTo(W, Y(base)); c.stroke(); c.setLineDash([]) }
      c.lineJoin = 'round'
      for (const r of rows) { c.globalAlpha = r.faint ? faint : 1; if (area && !r.faint) { path(c, r.values, i => X(i, w), Y); const y0 = Y(Math.min(hi, Math.max(lo, base ?? (zero ? 0 : lo)))); c.lineTo(W, y0); c.lineTo(0, y0); c.fillStyle = r.color + '1f'; c.fill() } path(c, r.values, i => X(i, w), Y); c.strokeStyle = r.color; c.lineWidth = r.width ?? 2; c.stroke() }
      c.globalAlpha = 1
      if (p && p.x < W) { const i = I(p.x, w); cross(c, X(i, w), H); for (const r of rows) if (!r.faint && r.values[i] != null) { c.fillStyle = r.color; c.beginPath(); c.arc(X(i, w), Y(r.values[i]!), 3.5, 0, 7); c.fill() } }
    }} />
}

/** Fan of possible histories: middle half, nine out of ten, some of the paths, and the real one. */
export function Fan({ bands, samples, real, at }: { bands: number[][]; samples: number[][]; real: number[]; at: number[] }) {
  const n = at.length; let lo = Math.min(...bands[0], ...real), hi = Math.max(...bands[4], ...real); const pad = (hi - lo) * .04; lo -= pad; hi += pad
  const X = (i: number, w: number) => at[i] / at[n - 1] * (w - R), say = (v: number) => pct(v - 1, 0)
  const I = (x: number, w: number) => { let b = 0; for (let i = 1; i < n; i++) if (Math.abs(X(i, w) - x) < Math.abs(X(b, w) - x)) b = i; return b }
  return <Plot label="Éventail des simulations" deps={[bands]} read={(w, _, p) => { if (p.x > w - R) return null; const i = I(p.x, w); return [`${at[i]} trades`, `${tr('5% les meilleures')}  ${say(bands[4][i])}`, `${tr('Médiane')}  ${say(bands[2][i])}`, `${tr('5% les pires')}  ${say(bands[0][i])}`, `${tr('Backtest réel')}  ${say(real[i])}`] }}
    draw={(c, w, h, p) => { const H = h - 20, W = w - R, Y = (v: number) => (hi - v) / (hi - lo) * H, x = (i: number) => X(i, w), s = ink('--series')
      grid(c, w, H, lo - 1, hi - 1, v => Y(v + 1), v => pct(v, 0))
      const band = (a: number[], b: number[], col: string) => { path(c, a, x, Y); for (let i = n - 1; i >= 0; i--) c.lineTo(x(i), Y(b[i])); c.fillStyle = col; c.fill() }
      band(bands[0], bands[4], s + '1c'); band(bands[1], bands[3], s + '2e')
      c.save(); c.beginPath(); c.rect(0, 0, W, H); c.clip(); c.globalAlpha = .28; c.lineWidth = .8; c.strokeStyle = s; for (const v of samples) { path(c, v, x, Y); c.stroke() } c.globalAlpha = 1; c.restore()
      c.strokeStyle = ink('--bench'); c.setLineDash([4, 3]); c.beginPath(); c.moveTo(0, Y(1)); c.lineTo(W, Y(1)); c.stroke(); c.setLineDash([])
      path(c, bands[2], x, Y); c.strokeStyle = s; c.lineWidth = 2; c.stroke(); path(c, real, x, Y); c.strokeStyle = ink('--strong'); c.stroke()
      c.fillStyle = ink('--soft'); c.textAlign = 'left'; c.fillText(tr('début'), 0, h - 8); c.textAlign = 'right'; c.fillText(`${at[n - 1]} trades`, W, h - 8)
      if (p && p.x < W) cross(c, x(I(p.x, w)), H)
    }} />
}

export type Bins = { more?: boolean; count: number[]; low: number; high: number; real: number }
/** Counts of simulated results, with the real one marked. */
export function Bell({ b, say = pct, marks = [], label, split }: { b: Bins; say?: (v: number) => string; marks?: [number, string][]; label: string; split?: (v: number) => boolean }) {
  const n = b.count.length, top = Math.max(...b.count), all = b.count.reduce((x, y) => x + y, 0), step = (b.high - b.low) / n, at = (v: number, w: number) => (v - b.low) / (b.high - b.low) * w
  const flags = [[b.real, 'Réel', []], ...marks.map(([v, t], i) => [v, t, i ? [2, 3] : [6, 4]])] as [number, string, number[]][]
  return <><div className="bell-keys">{flags.map(([v, t, d]) => <span key={t}><svg width="22" height="8" aria-hidden><line x1="0" y1="4" x2="22" y2="4" stroke="currentColor" strokeWidth="2" strokeDasharray={d.join(' ')} /></svg>{tr(t)} <b>{say(v)}</b></span>)}</div><Plot label={label} deps={[b, marks]} read={(w, _, p) => { const i = Math.min(n - 1, Math.max(0, Math.floor(p.x / w * n))); return [b.more && i === n - 1 ? `${say(b.low + i * step)} ${tr('et plus')}` : `${say(b.low + i * step)} ${tr('à')} ${say(b.low + (i + 1) * step)}`, `${pct(b.count[i] / all)} ${tr('des tirages')}`] }}
    draw={(c, w, h, p) => { const H = h - 18, W = w / n, T = 6
      b.count.forEach((k, i) => { const y = k / top * (H - T); c.globalAlpha = p && Math.floor(p.x / W) !== i ? .55 : 1; c.fillStyle = split?.(b.low + (i + .5) * step) ? ink('--down') : ink('--series'); c.beginPath(); c.roundRect(i * W + .75, H - y, Math.max(1, W - 1.5), y, [2, 2, 0, 0]); c.fill() }); c.globalAlpha = 1
      c.strokeStyle = ink('--edge'); c.beginPath(); c.moveTo(0, H + .5); c.lineTo(w, H + .5); c.stroke()
      for (const [v, , d] of [...flags].reverse()) { const x = Math.min(w - 2, Math.max(2, at(v, w))); c.beginPath(); c.moveTo(x, 0); c.lineTo(x, H); c.strokeStyle = ink('--panel'); c.lineWidth = 5; c.stroke(); c.strokeStyle = ink('--strong'); c.lineWidth = 2; c.setLineDash(d); c.stroke(); c.setLineDash([]) }
      c.fillStyle = ink('--soft'); c.textAlign = 'center'; for (const v of nice(b.low, b.high, Math.max(2, w / 80))) { const x = at(v, w); if (x > 18 && x < w - (b.more ? 62 : 18)) c.fillText(say(v), x, h - 5) }
      if (b.more) { c.textAlign = 'right'; c.fillText(tr('et plus'), w, h - 5) }
    }} /></>
}

/** Bars around zero, one per name. */
export function Bars({ v, names, say = v => num(v, 0), label, every = 1 }: { v: (number | null)[]; names: string[]; say?: (v: number) => string; label: string; every?: number }) {
  const up = Math.max(0, ...v.map(x => x ?? 0)), low = Math.max(0, ...v.map(x => -(x ?? 0))), wide = v.length * 52
  return <Plot label={label} deps={[v]} read={(w, _, p) => { const i = Math.floor(p.x / w * v.length); return names[i] == null ? null : [tr(names[i]), v[i] == null ? '–' : say(v[i]!)] }}
    draw={(c, w, h, p) => { const W = w / v.length, H = h - 17, top = up ? w > wide ? 24 : 10 : 4, foot = low ? w > wide ? 18 : 6 : 0, unit = (H - top - foot) / (up + low || 1), mid = up ? top + up * unit : low ? top : H; c.textAlign = 'center'
      v.forEach((x, i) => { if (x != null) { const k = x * unit; c.globalAlpha = p && Math.floor(p.x / W) !== i ? .55 : 1; c.fillStyle = ink(x >= 0 ? '--up' : '--down'); c.fillRect(i * W + Math.max(1, W * .19), Math.min(mid, mid - k), Math.max(1, W * .62), Math.max(1, Math.abs(k))); c.globalAlpha = 1; if (W > 52) { c.fillStyle = ink('--text'); c.fillText(say(x), (i + .5) * W, k >= 0 ? mid - k - 8 : mid - k + 10) } } if (i % every === 0) { c.fillStyle = ink('--soft'); const half = c.measureText(tr(names[i])).width / 2; c.fillText(tr(names[i]), Math.min(w - half, Math.max(half, (i + .5) * W)), h - 3) } })
      c.strokeStyle = ink('--edge'); c.lineWidth = 1; c.beginPath(); c.moveTo(0, mid); c.lineTo(w, mid); c.stroke() }} />
}

export type Dot = { x: number; y: number; shade?: number; text: string[]; big?: boolean }
/** One point per trial or strategy. */
export function Dots({ dots, axes, onPick, label, say = v => String(+v.toFixed(2)), diagonal, level }: { level?: [number, string]; dots: Dot[]; axes: [string, string]; onPick?: (i: number) => void; label: string; say?: (v: number) => string; diagonal?: boolean }) {
  if (dots.length < 2) return <div className="empty">Pas assez de données.</div>
  const range = (k: 'x' | 'y') => { const v = dots.map(d => d[k]).sort((a, b) => a - b), q = (p: number) => v[Math.floor(p * (v.length - 1))], lo = q(.004), hi = q(.996), pad = (hi - lo) * .06 || 1; return [lo - pad, hi + pad] as const }
  const [x0, x1] = range('x'), [y0, y2] = range('y'), y1 = level ? Math.max(y2, level[0] + (y2 - y0) * .08) : y2, L = 44, P = (d: Dot, w: number, h: number) => [L + Math.min(1, Math.max(0, (d.x - x0) / (x1 - x0))) * (w - L - 10), 24 + (1 - Math.min(1, Math.max(0, (d.y - y0) / (y1 - y0)))) * (h - 64)]
  const near = (w: number, h: number, at: { x: number; y: number }) => { let b = 180, f = -1; dots.forEach((d, i) => { const [x, y] = P(d, w, h), k = (x - at.x) ** 2 + (y - at.y) ** 2; if (k < b) { b = k; f = i } }); return f }
  return <Plot label={label} className={onPick ? 'pickable' : ''} deps={[dots]} read={(w, h, at) => dots[near(w, h, at)]?.text ?? null} onPick={onPick && ((w, h, at) => { const i = near(w, h, at); if (i >= 0) onPick(i) })}
    draw={(c, w, h, at) => { const W = w - 10, H = h - 40, X = (v: number) => L + (v - x0) / (x1 - x0) * (W - L), Y = (v: number) => 24 + (y1 - v) / (y1 - y0) * (H - 24); c.lineWidth = 1; c.textBaseline = 'middle'
      for (const v of nice(y0, y1, H / 48)) { c.strokeStyle = ink(v === 0 ? '--edge' : '--grid'); c.beginPath(); c.moveTo(L, Y(v)); c.lineTo(W, Y(v)); c.stroke(); c.fillStyle = ink('--soft'); c.textAlign = 'right'; c.fillText(say(v), L - 6, Y(v)) }
      for (const v of nice(x0, x1, W / 80)) { c.strokeStyle = ink(v === 0 ? '--edge' : '--grid'); c.beginPath(); c.moveTo(X(v), 24); c.lineTo(X(v), H); c.stroke(); c.fillStyle = ink('--soft'); c.textAlign = 'center'; c.fillText(say(v), X(v), H + 11) }
      if (diagonal) { c.save(); c.beginPath(); c.rect(L, 24, W - L, H - 24); c.clip(); c.strokeStyle = ink('--bench'); c.setLineDash([4, 3]); c.beginPath(); c.moveTo(X(x0), Y(x0)); c.lineTo(X(x1), Y(x1)); c.stroke(); c.setLineDash([]); c.restore() }
      if (level && level[0] > y0) { const y = Y(level[0]); c.strokeStyle = c.fillStyle = ink('--warn'); c.setLineDash([5, 4]); c.beginPath(); c.moveTo(L, y); c.lineTo(W, y); c.stroke(); c.setLineDash([]); c.textAlign = 'right'; c.fillText(tr(level[1]), W, y - 8) }
      const f = at ? near(w, h, at) : -1, r = dots.length > 800 ? 2.2 : 3.4
      const put = (d: Dot, i: number) => { const [x, y] = P(d, w, h); c.globalAlpha = i === f || d.big ? 1 : .2 + .6 * (d.shade ?? .6); c.fillStyle = d.big ? ink('--strong') : ink('--series'); c.beginPath(); c.arc(x, y, i === f || d.big ? 5.5 : r, 0, 7); c.fill(); if (i === f || d.big) { c.strokeStyle = ink('--panel'); c.lineWidth = 2; c.stroke() } }
      dots.forEach(put); dots.forEach((d, i) => { if (d.big || i === f) put(d, i) }); c.globalAlpha = 1
      c.fillStyle = ink('--mid'); c.textAlign = 'center'; c.fillText(tr(axes[0]), (L + W) / 2, h - 8); c.textAlign = 'left'; c.fillText(tr(axes[1]), 8, 10)
    }} />
}

/** Table whose cells are shaded by gain or loss; the sign is always written. */
export function Heat({ rows, cols, v, say = v => pct(v, 0), corner = '', on, mix, pick, full }: { pick?: (i: number, j: number) => void; full?: number; rows: string[]; cols: string[]; v: (number | null)[][]; say?: (v: number) => string; corner?: string; on?: (i: number, j: number) => boolean; mix?: boolean }) {
  const m = full ?? Math.max(1e-9, ...v.flat().map(x => Math.abs(x ?? 0)))
  return <table className={'heat' + (mix ? ' square' : '')}><thead><tr><th>{corner}</th>{cols.map((c, j) => <th key={j} className="n">{c}</th>)}</tr></thead><tbody>{v.map((r, i) => <tr key={i}><th>{rows[i]}</th>{r.map((x, j) => <td key={j} className={'n' + (on?.(i, j) ? ' here' : '') + (pick ? ' click' : '')} onClick={pick && (() => pick(i, j))} title={x == null ? undefined : `${tr(rows[i])}, ${tr(cols[j])} : ${say(x)}`} style={x == null ? undefined : { background: `color-mix(in srgb, var(${mix ? x >= 0 ? '--series' : '--down' : x >= 0 ? '--up' : '--down'}) ${Math.round(4 + Math.abs(x) / m * 44)}%, var(--panel))` }}>{x == null ? '' : say(x)}</td>)}</tr>)}</tbody></table>
}

/** Where the backtest expects the account to be after each trade, the limit it should never cross, and the live account. */
export function Lane({ b, live, times }: { b: { p5: number[]; p25: number[]; p50: number[]; p75: number[]; p95: number[]; limit_low: number[]; limit_high: number[] }; live: number[]; times: string[] }) {
  const n = b.p50.length, all = [...b.limit_low, ...b.limit_high, ...live, 0]; let lo = Math.min(...all), hi = Math.max(...all); const pad = (hi - lo) * .05 || .01; lo -= pad; hi += pad
  const X = (i: number, w: number) => (i + 1) / n * (w - R), full = (v: number[]) => [0, ...v], at = (x: number, w: number) => Math.max(0, Math.min(n - 1, Math.round(x / (w - R) * n) - 1))
  return <Plot label="Couloir du backtest et compte réel" deps={[b, live]} read={(w, _, p) => { if (p.x > w - R) return null; const i = at(p.x, w); return [`${tr('Trade')} ${i + 1}${times[i] ? `, ${times[i].slice(0, 10)}` : ''}`, ...(live[i] == null ? [] : [`${tr('Compte')}  ${pct(live[i])}`]), `${tr('Attendu')}  ${pct(b.p50[i])}`, `${tr('9 comptes sur 10')}  ${pct(b.p5[i])} ${tr('à')} ${pct(b.p95[i])}`, `${tr('Limite')}  ${pct(b.limit_low[i])} ${tr('à')} ${pct(b.limit_high[i])}`] }}
    draw={(c, w, h, p) => { const H = h - 20, W = w - R, Y = (v: number) => (hi - v) / (hi - lo) * H, x = (i: number) => X(i, w), s = ink('--series')
      grid(c, w, H, lo, hi, Y, v => pct(v, 0))
      const x0 = (i: number) => X(i - 1, w), band = (a: number[], z: number[], col: string) => { path(c, full(a), x0, Y); for (let i = n; i >= 0; i--) c.lineTo(x0(i), Y(full(z)[i])); c.fillStyle = col; c.fill() }
      band(b.p5, b.p95, s + '20'); band(b.p25, b.p75, s + '34')
      c.strokeStyle = ink('--bench'); c.lineWidth = 1; c.setLineDash([4, 3]); c.beginPath(); c.moveTo(0, Y(0)); c.lineTo(W, Y(0)); c.stroke()
      c.strokeStyle = ink('--down'); c.lineWidth = 1.3; for (const v of [b.limit_low, b.limit_high]) { path(c, full(v), x0, Y); c.stroke() } c.setLineDash([])
      path(c, full(b.p50), x0, Y); c.strokeStyle = s; c.lineWidth = 1.5; c.stroke()
      if (live.length) { path(c, full(live), x0, Y); c.strokeStyle = ink('--strong'); c.lineWidth = 2.2; c.stroke(); const k = live.length - 1; c.fillStyle = ink('--strong'); c.beginPath(); c.arc(x(k), Y(live[k]), 4, 0, 7); c.fill() }
      c.fillStyle = ink('--soft'); c.textAlign = 'left'; c.fillText(tr('début'), 5, h - 8); c.textAlign = 'right'; c.fillText(`${n} trades`, W, h - 8); if (p && p.x < W) cross(c, x(at(p.x, w)), H)
    }} />
}
