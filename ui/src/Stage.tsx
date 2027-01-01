import { useEffect, useState } from 'react'
import { ink } from './design'
import { loop, still, useCanvas } from './fx'
import { tr } from './lang'
import type { Display, Output } from './api'
import { colorOf, spellName, stateColor } from './paint'
import { runs, shade } from './zones'
import { sketch, type Figure } from './figures'

export type OHLC = { time: number[]; open: number[]; high: number[]; low: number[]; close: number[] }
export type Serie = { name: string; output: string; values: (number | null)[] }
/** How the server says an output is drawn, on the price or under it. */
export const how = (d: Record<string, Display>, s: Serie): Output => d[s.name]?.outputs[s.output] ?? { label: s.output, draw: 'line', pane: 'price' }
export type Deal = { entry_bar: number; exit_bar: number; decision_bar: number; entry: number; exit: number; stop: number | null; goal: number | null; side: number; pnl: number }
export type Strip = { label: string; ok: boolean[] }
export const INKS = ['--series', '--lineA', '--lineB', '--lineC', '--lineD', '--lineE']

/** Bars revealed one after the other, with the indicator drawn on them. `at` may fall between two bars: the bar is then forming. */
const NONE: Record<string, Display> = {}
export function Stage({ bars, series = [], display = NONE, at, deal, strips = [], mark, figures }: { figures?: { list: Figure[]; alone: boolean };  bars: OHLC; series?: Serie[]; display?: Record<string, Display>; at: number; deal?: Deal; strips?: Strip[]; mark?: { at: number; sign: number } }) {
  const ref = useCanvas((c, w, h) => {
    const UP = ink('--up'), DOWN = ink('--down'), RISE = ink('--rise'), FALL = ink('--fall'), MAIN = ink('--series'), GOLD = ink('--warn'), SOFT = ink('--soft')
    const n = bars.time.length, right = 62, top = 14, stripH = 15
    const lines = series.filter(s => how(display, s).draw !== 'hidden'), above = lines.filter(s => how(display, s).pane === 'price'), onPrice = above.filter(s => ['line', 'step', 'zone', 'dots'].includes(how(display, s).draw) && !how(display, s).at)
    const names = [...new Set(lines.map(s => s.name))], panes = [...new Set(lines.filter(s => how(display, s).pane === 'own').map(s => s.name))]
    const hue = (s: Serie) => ink(display[s.name] ? colorOf(display[s.name], s.output, names.indexOf(s.name) + lines.filter(q => q.name === s.name && q.output === s.output).indexOf(s)) : INKS[0])
    const side = (s: Serie) => series.find(q => q.name === s.name && how(display, q).paints === s.output)?.values
    const foot = strips.length * stripH + 20, room = h - top - foot
    const paneH = panes.length ? Math.min(110, (room * 0.5) / panes.length) : 0, priceH = room - panes.length * (paneH + 10)
    const step = (w - right - 8) / (n + 1), x = (i: number) => 8 + (i + 0.5) * step
    const last = Math.min(n - 1, Math.floor(at)), part = last >= n - 1 ? 1 : at - last
    const levels = [...bars.high, ...bars.low, ...onPrice.filter(s => how(display, s).fit !== false).flatMap(s => s.values.filter((v): v is number => !!v)), ...(deal ? [deal.stop, deal.goal].filter((v): v is number => v != null) : [])]
    let lo = Math.min(...levels), hi = Math.max(...levels)
    const range = Math.max(...bars.high) - Math.min(...bars.low)
    // A far target must not flatten the candles.
    lo = Math.max(lo, Math.min(...bars.low) - range * 0.6); hi = Math.min(hi, Math.max(...bars.high) + range * 0.6)
    const pad = (hi - lo) * 0.05 || 1; lo -= pad; hi += pad
    const y = (v: number) => top + (hi - v) / (hi - lo) * priceH
    const fmt = (v: number) => v.toFixed(Math.abs(v) >= 1000 ? 1 : Math.abs(v) >= 10 ? 2 : 4)
    c.font = `11.5px ${ink('--num')}`
    c.textBaseline = 'middle'

    for (let i = 0; i <= 5; i++) {
      const v = lo + (hi - lo) * i / 5
      c.strokeStyle = ink('--grid'); c.beginPath(); c.moveTo(0, y(v)); c.lineTo(w - right, y(v)); c.stroke()
      c.fillStyle = SOFT; c.fillText(fmt(v), w - right + 8, y(v))
    }
    c.save()
    c.beginPath(); c.rect(0, 0, w - right, top + priceH); c.clip()
    let bands = 0, ribbons = 0
    for (const s of above) { const o = how(display, s); if (o.draw === 'window' || o.draw === 'state') shade(c, { row: s.values, color: v => ink(stateColor(o.states ?? {}, v)), name: o.draw === 'window' ? v => spellName(o, v) : undefined, lane: o.draw === 'window' ? bands++ : ribbons++ }, x, step / 2, 0, last, w - right, 0, top + priceH) }
    if (deal && at >= deal.entry_bar) {
      const a = x(deal.entry_bar) - step / 2, b = x(Math.min(at, deal.exit_bar)) + step / 2
      const zone = (v: number | null, col: string) => {
        if (v == null) return
        const g = c.createLinearGradient(0, y(deal.entry), 0, y(v)); g.addColorStop(0, col + '08'); g.addColorStop(1, col + '40')
        c.fillStyle = g; c.fillRect(a, Math.min(y(v), y(deal.entry)), b - a, Math.abs(y(v) - y(deal.entry)))
        c.strokeStyle = col; c.beginPath(); c.moveTo(a, y(v)); c.lineTo(b, y(v)); c.stroke()
      }
      zone(deal.stop, DOWN); zone(deal.goal, UP)
      c.strokeStyle = ink('--mid'); c.setLineDash([4, 4]); c.beginPath(); c.moveTo(a, y(deal.entry)); c.lineTo(b, y(deal.entry)); c.stroke(); c.setLineDash([])
    }
    if (mark && at >= mark.at) { const col = mark.sign > 0 ? UP : DOWN; const g = c.createLinearGradient(0, top, 0, top + priceH); g.addColorStop(0, col + '00'); g.addColorStop(0.5, col + '3a'); g.addColorStop(1, col + '00'); c.fillStyle = g; c.fillRect(x(mark.at) - step / 2, top, step, priceH) }
    const body = Math.max(1, Math.min(step * 0.66, 26))
    for (let i = 0; i <= last; i++) {
      const live = i === last ? part : 1
      const o = bars.open[i], cl = o + (bars.close[i] - o) * live, up = cl >= o, mid = Math.max(o, cl), low = Math.min(o, cl)
      const hh = mid + (bars.high[i] - Math.max(o, bars.close[i])) * live, ll = low - (Math.min(o, bars.close[i]) - bars.low[i]) * live
      c.strokeStyle = c.fillStyle = up ? RISE : FALL
      c.globalAlpha = deal && (i < deal.entry_bar || i > deal.exit_bar) ? 0.5 : 1
      c.beginPath(); c.moveTo(x(i), y(hh)); c.lineTo(x(i), y(ll)); c.stroke()
      c.fillRect(x(i) - body / 2, y(mid), body, Math.max(1, y(low) - y(mid)))
    }
    c.globalAlpha = 1
    const curve = (vals: (number | null)[], yy: (v: number) => number, col: string, zeroIsEmpty: boolean, width = 1.8, flat = false) => {
      const get = (i: number) => { const v = vals[i]; return v == null || (zeroIsEmpty && v === 0) ? null : v }
      c.strokeStyle = c.fillStyle = col; c.lineWidth = width; c.lineJoin = 'round'
      c.beginPath()
      let pen = false, head: [number, number] | null = null
      for (let i = 0; i <= last; i++) {
        const v = get(i)
        if (v == null) { pen = false; continue }
        let px = x(i), py = yy(v)
        if (flat && pen && v !== get(i - 1)) { pen = true; c.moveTo(px - step / 2, py); c.lineTo(px, py); head = [px, py]; continue }
        if (i === last && pen && part < 1) { const p = get(i - 1)!; px = x(i - 1) + step * part; py = yy(p + (v - p) * part) }
        if (pen) c.lineTo(px, py); else { c.moveTo(px, py); if (get(i + 1) == null) { c.moveTo(px + 3, py); c.arc(px, py, 3, 0, 7) } }
        pen = true; head = [px, py]
      }
      c.stroke(); c.lineWidth = 1
      if (head && at < n - 1) { c.beginPath(); c.arc(...head, 3, 0, 7); c.fill() }
    }
    if (figures) sketch(c, figures.list, { x, y, half: step / 2, from: 0, to: last, w: w - right, color: MAIN, last })
    onPrice.forEach(s => {
      if (figures && ['step', 'zone'].includes(how(display, s).draw)) return
      const o = how(display, s), col = hue(s), sign = side(s)
      if (o.draw === 'dots') { c.fillStyle = col; for (let i = 0; i <= last; i++) { const v = s.values[i]; if (v) { c.beginPath(); c.arc(x(i), y(v), 1.8, 0, 7); c.fill() } } return }
      if (o.draw === 'line') { curve(s.values, y, col, true); return }
      const under = o.to ? series.find(q => q.name === s.name && q.output === o.to)?.values : undefined
      for (const [i, j, hi, lo, tint] of runs({ top: s.values, bottom: under, color: col, tint: sign ? i => sign[i]! > 0 ? UP : sign[i]! < 0 ? DOWN : undefined : undefined }, 0, last)) {
        const l = x(i) - step / 2, r = x(j) + step / 2
        c.fillStyle = c.strokeStyle = tint; c.lineWidth = 1.5
        if (under) { c.globalAlpha = .17; c.fillRect(l, y(hi), r - l, Math.max(1, y(lo) - y(hi))); c.globalAlpha = .6; c.beginPath(); c.moveTo(l, y(lo)); c.lineTo(r, y(lo)); c.stroke() }
        c.beginPath(); c.moveTo(l, y(hi)); c.lineTo(r, y(hi)); c.stroke(); c.globalAlpha = 1; c.lineWidth = 1
      }
    })
    // An event is a mark at its bar. Two on the same bar go one under the other.
    const stacked = new Map<string, number>()
    for (const s of above) { const o = how(display, s); if ((o.draw !== 'arrow' && !o.at) || (figures?.alone && o.draw === 'arrow')) continue
      for (let i = 0; i <= last; i++) { const v = s.values[i]; if (!v) continue
        const buy = o.at ? o.at === 'below' : v > 0, key = i + (buy ? 'b' : 's'), k = stacked.get(key) ?? 0, d = buy ? 1 : -1, u = Math.max(4, Math.min(7, step * .55)); stacked.set(key, k + 1)
        const py = Math.max(8, Math.min(top + priceH - 8, y(buy ? bars.low[i] : bars.high[i]) + d * (7 + k * (u * 2 + 2)))), px = x(i)
        c.fillStyle = o.at ? hue(s) : buy ? UP : DOWN; c.beginPath(); if (o.at) c.arc(px, py + d * 2, 3, 0, 7); else { c.moveTo(px, py); c.lineTo(px - u, py + d * u * 1.5); c.lineTo(px + u, py + d * u * 1.5) } c.fill() } }
    if (deal) {
      const tag = (i: number, v: number, col: string, text: string, dir: number, end: boolean) => {
        const px = x(i), py = y(v), ty = py + dir * 26, wide = c.measureText(text).width + 14, left = Math.min(Math.max(2, end ? px - 6 : px - wide + 6), w - right - wide - 2)
        const pulse = Math.max(0, 1 - (at - i) / 5)
        c.strokeStyle = col; c.globalAlpha = pulse; c.beginPath(); c.arc(px, py, 6 + (1 - pulse) * 30, 0, 7); c.stroke(); c.globalAlpha = 1
        c.fillStyle = col; c.beginPath(); c.arc(px, py, 4, 0, 7); c.fill()
        c.beginPath(); c.moveTo(px, py); c.lineTo(px, ty); c.stroke()
        c.fillRect(left, ty - 9, wide, 18); c.fillStyle = ink('--on'); c.fillText(text, left + 7, ty)
      }
      if (at >= deal.entry_bar) tag(deal.entry_bar, deal.entry, MAIN, tr(deal.side > 0 ? 'Achat' : 'Vente') + ' ' + fmt(deal.entry), deal.side, false)
      if (at >= deal.exit_bar) tag(deal.exit_bar, deal.exit, deal.pnl >= 0 ? UP : DOWN, tr('Sortie') + ' ' + fmt(deal.exit), deal.exit > deal.entry ? -1 : 1, true)
    }
    c.restore()
    if (at < n - 1 || deal) { const now = bars.close[last], col = now >= bars.open[last] ? RISE : FALL; c.fillStyle = col; c.fillRect(w - right + 2, y(now) - 9, right - 2, 18); c.fillStyle = ink('--on'); c.fillText(fmt(now), w - right + 8, y(now)) }

    panes.forEach((name, p) => {
      const d = display[name], mine = lines.filter(s => s.name === name && how(display, s).pane === 'own'), y0 = top + priceH + 10 + p * (paneH + 10)
      const list = mine.filter(s => how(display, s).draw !== 'state'), states = mine.filter(s => how(display, s).draw === 'state'), inner = paneH - 8 - states.length * 9
      const range = (q: Serie[]): [number, number] => {
        const v = q.flatMap(s => s.values.filter((k): k is number => k != null)).sort((m, n) => m - n), cut = d?.robust && v.length > 20 ? .02 : 0, [lo, hi] = d?.bounds ?? [null, null]
        if (!v.length) return [0, 1]
        return lo != null && hi != null ? [lo, hi] : [lo ?? v[Math.floor(v.length * cut)], v[Math.min(v.length - 1, Math.floor(v.length * (1 - cut)))]]
      }
      const [a, b] = range(list.filter(s => how(display, s).axis !== 2)), second = range(list.filter(s => how(display, s).axis === 2))
      const to = (lo: number, hi: number) => (v: number) => y0 + 4 + (hi - v) / ((hi - lo) || 1) * inner, yy = to(a, b)
      c.fillStyle = ink('--ribbon'); c.fillRect(0, y0, w - right, paneH)
      for (const g of [...(a < 0 && b > 0 ? [0] : []), ...(d?.guides ?? [])]) { c.strokeStyle = ink('--edge'); c.setLineDash([2, 4]); c.beginPath(); c.moveTo(0, yy(g)); c.lineTo(w - right, yy(g)); c.stroke(); c.setLineDash([]) }
      c.save(); c.beginPath(); c.rect(0, y0, w - right, paneH); c.clip()
      list.forEach(s => {
        const o = how(display, s), on = o.axis === 2 ? to(...second) : yy, col = hue(s), sign = side(s), signed = s.values.some(v => v! < 0)
        if (o.draw === 'dots') { c.fillStyle = col; for (let k = 0; k <= last; k++) { const v = s.values[k]; if (v != null) { c.beginPath(); c.arc(x(k), on(v), 1.8, 0, 7); c.fill() } } return }
        if (o.draw !== 'hist') return curve(s.values, on, col, false, 1.8, o.draw === 'step')
        for (let k = 0; k <= last; k++) { const v = s.values[k], t = sign ? sign[k] : signed ? v : 0; if (v != null) { c.fillStyle = (t ? t > 0 ? UP : DOWN : col) + '90'; const z = on(Math.min(b, Math.max(a, 0))); c.fillRect(x(k) - body / 2, Math.min(z, on(v)), body, Math.max(1, Math.abs(z - on(v)))) } }
      })
      states.forEach((s, k) => shade(c, { row: s.values, color: v => ink(stateColor(how(display, s).states ?? {}, v)), lane: k }, x, step / 2, 0, last, w - right, y0, y0 + paneH))
      c.restore()
      if (list.length) { const small = (v: number) => Math.abs(v) >= 1e5 ? v.toExponential(1) : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2); c.fillStyle = SOFT; c.fillText(small(b), w - right + 8, y0 + 8); c.fillText(small(a), w - right + 8, y0 + inner) }
      c.fillStyle = ink('--mid'); c.fillText(name, 8, y0 + 10)
    })

    strips.forEach((s, k) => {
      const y0 = h - foot + 4 + k * stripH
      for (let i = 0; i <= last; i++) { c.fillStyle = s.ok[i] ? MAIN : ink('--raised'); c.globalAlpha = s.ok[i] ? 0.8 : 1; c.fillRect(x(i) - step / 2 + 0.5, y0, Math.max(1, step - 1), stripH - 5) }
      c.globalAlpha = 1; c.fillStyle = SOFT; c.fillText(`R${k + 1}`, w - right + 8, y0 + 5)
    })
    if (deal && at >= deal.decision_bar) { c.strokeStyle = GOLD; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(x(deal.decision_bar), top); c.lineTo(x(deal.decision_bar), h - 20); c.stroke(); c.setLineDash([]) }
    c.fillStyle = SOFT
    const every = Math.ceil(n / Math.max(2, w / 150))
    for (let i = 0; i < n - every / 2; i += every) c.fillText(new Date(bars.time[i] * 1000).toISOString().slice(5, 16).replace('T', ' '), x(i), h - 7)
  }, [bars, series, display, at, deal, strips, mark])
  return <canvas ref={ref} className="stage" />
}

/** Position in the replay, with play, pause and manual control. */
export function useReplay(key: unknown, from: number, to: number, speed: number) {
  const [at, setAt] = useState(to), [playing, setPlaying] = useState(false)
  useEffect(() => { if (still()) { setAt(to); setPlaying(false) } else { setAt(from); setPlaying(true) } }, [key])
  useEffect(() => {
    if (!playing) return
    let prev = 0
    return loop(ms => {
      const move = (ms - prev) / 1000 * speed
      prev = ms
      setAt(a => { if (a + move >= to) { setPlaying(false); return to } return a + move })
    })
  }, [playing, speed, to])
  return { at, playing, seek: (v: number) => { setPlaying(false); setAt(v) }, toggle: () => { if (at >= to) setAt(from); setPlaying(!playing) } }
}
