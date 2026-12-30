import type { AutoscaleInfo, IChartApi, ISeriesApi, ISeriesPrimitive, Logical, SeriesAttachedParameter, Time } from 'lightweight-charts'

type Row = (number | null)[]
/** Price zones and levels hold for a while, then stop: a line that joins them would draw prices that never existed.
 *  `tint` gives the colour of one bar. `fit` lets the price scale make room for it. `cloud` joins the bars: the space between two curves. */
export type Band = { top: Row; bottom?: Row; color: string; tint?: (i: number) => string | undefined; fit?: boolean; cloud?: [string, string] }
const ok = (v: number | null | undefined): v is number => v != null && v !== 0

/** Stretches of bars where nothing changes: [first, last, top, bottom, colour]. */
export function runs({ top, bottom, color, tint }: Band, from = 0, to = top.length - 1): [number, number, number, number, string][] {
  const out: [number, number, number, number, string][] = []
  for (let i = from; i <= to; i++) {
    const a = top[i], b = bottom ? bottom[i] : a, last = out.at(-1)
    if (!ok(a) || !ok(b)) continue
    const c = tint?.(i) ?? color
    if (last && last[1] === i - 1 && last[2] === a && last[3] === b && last[4] === c) last[1] = i
    else out.push([i, i, a, b, c])
  }
  return out
}

/** Stretches of time where one state holds: [first, last, state]. Zero is outside. */
export function spells(row: Row, from = 0, to = row.length - 1, zero = false): [number, number, number][] {
  const out: [number, number, number][] = []
  for (let i = from; i <= to; i++) {
    const v = row[i], last = out.at(-1)
    if (v == null || (!zero && v === 0)) continue
    if (last && last[1] === i - 1 && last[2] === v) last[1] = i; else out.push([i, i, v])
  }
  return out
}

/** A stretch of time shades the whole height of the price (`name` gives what to write on it). A ribbon runs at its foot. */
export type Spell = { row: Row; color: (v: number) => string; name?: (v: number) => string; lane: number }
export function shade(c: CanvasRenderingContext2D, s: Spell, x: (i: number) => number, half: number, from: number, to: number, w: number, top: number, bottom: number) {
  c.save(); c.textBaseline = 'top'; c.textAlign = 'left'
  let free = -1e9
  for (const [i, j, v] of spells(s.row, from, to, !s.name)) {
    const l = x(i) - half, wide = x(j) + half - l
    c.fillStyle = s.color(v)
    if (!s.name) { c.globalAlpha = .85; c.fillRect(l, bottom - 8 - s.lane * 9, Math.max(1, wide - (half > 3 ? .5 : 0)), 7); continue }
    c.globalAlpha = .13; c.fillRect(l, top, Math.max(1, wide), bottom - top)
    c.globalAlpha = .9; c.fillRect(l, top, Math.max(1, wide), 2)
    const text = s.name(v), at = Math.max(l, 0) + 4, long = c.measureText(text).width
    if (wide < 16 || at < free || at + long > w) continue
    c.globalAlpha = 1; c.fillText(text, at, top + 6 + s.lane * 15); free = at + long + 8
  }
  c.restore()
}

export class Spells implements ISeriesPrimitive<Time> {
  private chart?: IChartApi
  private list: Spell[]
  private font: string
  constructor(list: Spell[], font: string) { this.list = list; this.font = font }
  attached(p: SeriesAttachedParameter<Time>) { this.chart = p.chart as IChartApi; p.requestUpdate() }
  detached() { this.chart = undefined }
  updateAllViews() {}
  paneViews() {
    return [{ zOrder: () => 'bottom' as const, renderer: () => ({ draw: (target: any) => target.useMediaCoordinateSpace(({ context: c, mediaSize: m }: { context: CanvasRenderingContext2D; mediaSize: { width: number; height: number } }) => {
      const scale = this.chart?.timeScale(), seen = scale?.getVisibleLogicalRange()
      if (!scale || !seen) return
      const x = (i: number) => scale.logicalToCoordinate(i as Logical) ?? 0, half = (x(1) - x(0)) / 2
      c.font = this.font
      for (const s of this.list) shade(c, s, x, half, Math.max(0, Math.floor(seen.from) - 1), Math.min(s.row.length - 1, Math.ceil(seen.to) + 1), m.width, 0, m.height)
    }) }) }]
  }
}

export class Zones implements ISeriesPrimitive<Time> {
  private chart?: IChartApi
  private series?: ISeriesApi<any>
  private list: Band[]
  constructor(list: Band[]) { this.list = list }
  attached(p: SeriesAttachedParameter<Time>) { this.chart = p.chart as IChartApi; this.series = p.series; p.requestUpdate() }
  detached() { this.chart = undefined; this.series = undefined }
  updateAllViews() {}
  autoscaleInfo(from: Logical, to: Logical): AutoscaleInfo | null {
    let lo = Infinity, hi = -Infinity
    for (const b of this.list) if (b.fit) for (const row of [b.top, b.bottom]) if (row) for (let i = Math.max(0, Math.floor(from)); i <= Math.min(row.length - 1, Math.ceil(to)); i++) { const v = row[i]; if (ok(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v) } }
    return hi < lo ? null : { priceRange: { minValue: lo, maxValue: hi } }
  }
  paneViews() {
    return [{ zOrder: () => 'bottom' as const, renderer: () => ({ draw: (target: any) => target.useMediaCoordinateSpace(({ context: c }: { context: CanvasRenderingContext2D }) => this.draw(c)) }) }]
  }
  private draw(c: CanvasRenderingContext2D) {
    const { chart, series } = this, seen = chart?.timeScale().getVisibleLogicalRange()
    if (!chart || !series || !seen) return
    const scale = chart.timeScale(), x = (i: number) => scale.logicalToCoordinate(i as Logical) ?? 0, half = (x(1) - x(0)) / 2, y = (v: number) => series.priceToCoordinate(v)
    c.save(); c.lineWidth = 1.5
    for (const b of this.list) {
      const from = Math.max(0, Math.floor(seen.from) - 1), to = Math.min(b.top.length - 1, Math.ceil(seen.to) + 1)
      if (b.cloud && b.bottom) {
        c.globalAlpha = .14
        for (let i = from; i < to; i++) {
          const v = [b.top[i], b.top[i + 1], b.bottom[i + 1], b.bottom[i]]
          if (!v.every(ok)) continue
          const [p, q, r, s] = v.map(k => y(k as number) ?? 0)
          c.fillStyle = b.cloud[(v[0] as number) >= (v[3] as number) ? 0 : 1]; c.beginPath(); c.moveTo(x(i), p); c.lineTo(x(i + 1), q); c.lineTo(x(i + 1), r); c.lineTo(x(i), s); c.fill()
        }
        continue
      }
      let last: [number, number, string] | undefined // a trailing stop moves by steps: its own side is joined
      for (const [i, j, hi, lo, color] of runs(b, from, to)) {
        const a = y(hi), z = y(lo), l = x(i) - half, w = x(j) + half - l
        if (a == null || z == null) continue
        c.fillStyle = c.strokeStyle = color
        if (b.bottom) { c.globalAlpha = .16; c.fillRect(l, Math.min(a, z), w, Math.max(1, Math.abs(z - a))) }
        c.globalAlpha = b.bottom ? .55 : .95; c.beginPath(); if (b.tint && !b.bottom && last && last[0] === i - 1 && last[2] === color) c.moveTo(l, last[1]); else c.moveTo(l, a); c.lineTo(l, a); c.lineTo(l + w, a); last = [j, a, color]; if (b.bottom) { c.moveTo(l, z); c.lineTo(l + w, z) } c.stroke()
      }
    }
    c.restore()
  }
}
