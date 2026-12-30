/** Zones, broken swings and patterns drawn the way a trader draws them: from the candle of origin to the bar that ends them (openterminal/shapes.py). */
import type { IChartApi, ISeriesApi, ISeriesPrimitive, Logical, SeriesAttachedParameter, Time } from 'lightweight-charts'
import { ink } from './design'
import { tr } from './lang'

export type Box = { kind: 'box'; a: number; b: number | null; top: number; bottom: number; side: number; text: string; known: number }
export type Path = { kind: 'path'; points: [number, number][]; side: number; text: string; known: number; dash: boolean; fill: boolean; names: string[] }
export type Figure = Box | Path
type Frame = { x: (i: number) => number; y: (v: number) => number; half: number; from: number; to: number; w: number; color: string; last?: number }

const hue = (side: number, color: string) => side > 0 ? ink('--up') : side < 0 ? ink('--down') : color

/** Before `known`, the rule had not seen it yet: that part is lighter. Only the 3 latest zones of each side that still hold reach the edge of the chart: an older one is cut short, else they would bury the candles. */
export function sketch(c: CanvasRenderingContext2D, list: Figure[], f: Frame) {
  const taken: [number, number, number, number][] = [], seen = f.last ?? Infinity
  const say = (text: string, x: number, y: number, color: string, room = 1e9) => {
    if (!text) return
    const t = tr(text), w = c.measureText(t).width, h = 12
    if (w + 6 > room || x < 0 || x + w > f.w || taken.some(([a, b, p, q]) => x < a + p && x + w > a && y - h / 2 < b + q && y + h / 2 > b)) return
    taken.push([x, y - h / 2, w, h]); c.globalAlpha = 1; c.fillStyle = color; c.fillText(t, x, y)
  }
  c.save(); c.textBaseline = 'middle'; c.textAlign = 'left'; c.lineWidth = 1
  const open = { up: 0, down: 0 }, old = new Set<Figure>()
  for (let k = list.length - 1; k >= 0; k--) { const z = list[k]; if (z.kind === 'box' && z.b == null && z.known <= seen && ++open[z.side < 0 ? 'down' : 'up'] > 3) old.add(z) }
  for (const z of list) {
    if (z.known > seen) continue
    const col = hue(z.side, f.color)
    if (z.kind === 'box') {
      const late = old.has(z), end = late ? Math.min(seen, z.known + 24) : z.b == null || z.b > seen ? Math.min(seen, f.to + 1) : z.b
      if (end < f.from || z.a > f.to) continue
      const l = f.x(z.a) - f.half, r = z.b == null && !late && f.last == null ? f.w : f.x(end) + f.half, m = Math.max(l, Math.min(r, f.x(z.known) + f.half)), top = f.y(z.top), h = Math.max(1, f.y(z.bottom) - top), k = late ? .6 : 1
      c.fillStyle = c.strokeStyle = col
      c.globalAlpha = .11 * k; c.fillRect(l, top, m - l, h); c.globalAlpha = .2 * k; c.fillRect(m, top, r - m, h)
      c.globalAlpha = .75 * k; c.setLineDash([]); c.strokeRect(Math.round(l) + .5, Math.round(top) + .5, r - l, Math.round(h))
      if (h > 14 && !late) { c.globalAlpha = .4; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(l, top + h / 2); c.lineTo(r, top + h / 2); c.stroke(); c.setLineDash([]) }
      say(z.text, Math.max(l, 0) + 5, h > 26 ? top + 9 : z.side < 0 ? top - 8 : top + h + 8, col, r - Math.max(l, 0))
      continue
    }
    const p = z.points, a = p[0][0], b = p[p.length - 1][0]
    if (b < f.from || a > f.to) continue
    const xy = p.map(([i, v]) => [f.x(i), f.y(v)])
    c.strokeStyle = c.fillStyle = col
    if (z.fill && xy.length > 2) { c.globalAlpha = .1; for (let i = 0; i + 2 < xy.length; i += 2) { c.beginPath(); c.moveTo(xy[i][0], xy[i][1]); c.lineTo(xy[i + 1][0], xy[i + 1][1]); c.lineTo(xy[i + 2][0], xy[i + 2][1]); c.fill() } }
    c.globalAlpha = .9; c.lineWidth = z.fill || p.length > 2 ? 1.6 : 1.2; c.setLineDash(z.dash ? [4, 4] : []); c.beginPath(); xy.forEach(([X, Y], i) => i ? c.lineTo(X, Y) : c.moveTo(X, Y)); c.stroke(); c.setLineDash([]); c.lineWidth = 1
    z.names.forEach((n, i) => { const [X, Y] = xy[i] ?? [], up = i ? xy[i][1] < xy[i - 1][1] : xy[1] && xy[0][1] < xy[1][1]; if (X != null) say(n, X - 4, Y + (up ? -10 : 10), col) })
    if (z.text) { const [x0, y0] = xy[0], [x1, y1] = xy[1] ?? xy[0], w = c.measureText(tr(z.text)).width; say(z.text, (x0 + x1) / 2 - w / 2, (y0 + y1) / 2 + (z.side < 0 ? 8 : -8), col, p.length > 2 ? 1e9 : Math.max(30, x1 - x0 + 40)) }
  }
  c.restore()
}

export class Figures implements ISeriesPrimitive<Time> {
  private chart?: IChartApi
  private series?: ISeriesApi<any>
  private list: Figure[]
  private color: string
  constructor(list: Figure[], color: string) { this.list = list; this.color = color }
  attached(p: SeriesAttachedParameter<Time>) { this.chart = p.chart as IChartApi; this.series = p.series; p.requestUpdate() }
  detached() { this.chart = undefined; this.series = undefined }
  updateAllViews() {}
  paneViews() {
    return [{ zOrder: () => 'bottom' as const, renderer: () => ({ draw: (target: any) => target.useMediaCoordinateSpace(({ context: c, mediaSize: m }: { context: CanvasRenderingContext2D; mediaSize: { width: number } }) => {
      const s = this.chart?.timeScale(), seen = s?.getVisibleLogicalRange()
      if (!s || !seen || !this.series) return
      // Straight from the scale: a bar far on the left has a place too, even before the first one.
      const x0 = s.logicalToCoordinate(0 as Logical) ?? 0, gap = (s.logicalToCoordinate(1 as Logical) ?? 0) - x0, y = (v: number) => this.series!.priceToCoordinate(v) ?? -99
      c.font = `10.5px ${ink('--num')}`
      sketch(c, this.list, { x: i => x0 + i * gap, y, half: gap / 2, from: Math.floor(seen.from) - 1, to: Math.ceil(seen.to) + 1, w: m.width, color: this.color })
    }) }) }]
  }
}
