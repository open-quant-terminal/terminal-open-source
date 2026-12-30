/** Draws an indicator as openterminal/display.py describes it: the shape comes from what the numbers mean, never from a guess. */
import { CandlestickSeries, HistogramSeries, LineSeries, type AutoscaleInfo, type IChartApi, type ISeriesApi, type SeriesMarker, type Time } from 'lightweight-charts'
import type { Display, Indicator, Output } from './api'
import { ink } from './design'
import { tr } from './lang'
import { Figures, type Figure } from './figures'
import { Spells, Zones, type Band, type Spell } from './zones'

type Row = (number | null)[]
export const COLORS = ['--series', '--lineA', '--lineB', '--lineC', '--lineD', '--lineE']

export const shape = (i: Indicator): Display => i.display ?? { outputs: Object.fromEntries(i.outputs.map(k => [k, { label: k, draw: i.off_price.includes(k) ? 'hidden' : 'line', pane: i.overlay ? 'price' : 'own' }])), bounds: null, guides: [], decimals: null, format: i.overlay ? 'price' : 'auto', empty: '' }

/** Name of the colour of an output. */
export function colorOf(d: Display, k: string, n: number) {
  const o = d.outputs[k]
  if (o.tone) return o.tone === 'up' ? '--up' : '--down'
  const same = Object.keys(d.outputs).filter(x => d.outputs[x].draw !== 'hidden' && d.outputs[x].pane === o.pane && !d.outputs[x].tone), j = Math.max(0, same.indexOf(k))
  return COLORS[(n + (same.length > 5 ? 0 : j)) % COLORS.length]
}

/** Colour of a state: down, nothing, up when it has a side, else one colour per name. */
export function stateColor(states: Record<string, string>, v: number) {
  const keys = Object.keys(states).map(Number).sort((a, b) => a - b)
  if (keys.some(k => k < 0) && keys.length <= 5) return v > 0 ? '--up' : v < 0 ? '--down' : '--edge'
  if (v === 0 && keys[0] === 0 && keys.length < 7) return '--edge'
  return COLORS[(keys.indexOf(v) - (keys[0] === 0 && keys.length > 1 && keys.length < 7 ? 1 : 0) + COLORS.length) % COLORS.length]
}

/** What is written on a stretch of time: its own name, the hour it covers, or the name of the state. */
export const spellName = (o: Output, v: number) => { const one = Object.keys(o.states ?? {}).length <= 2, state = tr(o.states?.[v] ?? ''); return o.name ? one ? tr(o.name) : `${tr(o.name)} ${state}` : state }

const short = (v: number) => { const a = Math.abs(v); return a >= 1e9 ? `${(v / 1e9).toFixed(2)}B` : a >= 1e6 ? `${(v / 1e6).toFixed(2)}M` : a >= 1e4 ? `${(v / 1e3).toFixed(1)}K` : a >= 100 || a === 0 ? v.toFixed(0) : v.toPrecision(3).includes('e') ? v.toExponential(1) : v.toPrecision(3) }
export const write = (d: Display, digits: number) => d.format === 'volume' || d.format === 'auto' ? short : (v: number) => v.toFixed(d.decimals ?? digits)

export function paint(c: IChartApi, host: ISeriesApi<'Candlestick'>, time: number[], ind: Indicator, values: Record<string, Row>, n: number, pane: number, digits: number, lanes = { ribbon: 0, window: 0 }, drawn?: Figure[] | null, alone = false) {
  const d = shape(ind), series: ISeriesApi<any>[] = [], zones: { on: ISeriesApi<any>; z: Zones }[] = [], flags: SeriesMarker<Time>[] = [], bands: Band[] = [], spells: Spell[] = []
  const say = write(d, digits), step = 10 ** -(d.decimals ?? digits), at = (i: number) => time[i] as Time
  const painter = Object.fromEntries(Object.entries(d.outputs).filter(([, o]) => o.paints).map(([k, o]) => [o.paints!, values[k]]))
  const up = ink('--up'), down = ink('--down'), own = Object.entries(d.outputs).filter(([, o]) => o.pane === 'own' && o.draw !== 'hidden')
  const seen = () => { const r = c.timeScale().getVisibleLogicalRange(); return r ? [Math.max(0, Math.floor(r.from)), Math.ceil(r.to) + 1] : [0, time.length] }
  const [low, high] = d.bounds ?? [null, null]
  const scale = (vals: Row) => (get: () => AutoscaleInfo | null): AutoscaleInfo | null => {
    if (low != null && high != null) return { priceRange: { minValue: low, maxValue: high }, margins: { above: 4, below: 4 } }
    let r = get()
    if (d.robust) { const s = vals.slice(...seen() as [number, number]).filter((v): v is number => v != null).sort((a, b) => a - b); if (s.length > 20) r = { priceRange: { minValue: s[Math.floor(s.length * .02)], maxValue: s[Math.floor(s.length * .98)] } } }
    if (r?.priceRange && low != null) r = { ...r, priceRange: { minValue: Math.max(low, Math.min(low, r.priceRange.minValue)), maxValue: r.priceRange.maxValue } }
    return r
  }
  let first = true

  if (d.candles) {
    const [o, h, l, k] = d.candles.map(x => values[x]), color = ink(COLORS[n % COLORS.length])
    const s = c.addSeries(CandlestickSeries, { upColor: 'transparent', downColor: color + '66', borderUpColor: color, borderDownColor: color, wickUpColor: color + '99', wickDownColor: color + '99', lastValueVisible: false, priceLineVisible: false }, 0)
    s.setData(time.map((t, i) => o[i] == null || k[i] == null ? { time: t as Time } : { time: t as Time, open: o[i]!, high: h[i]!, low: l[i]!, close: k[i]! }))
    series.push(s)
  }

  for (const [k, o] of Object.entries(d.outputs)) {
    const vals = values[k]
    if (!vals || o.draw === 'hidden' || d.candles?.includes(k)) continue
    const color = ink(colorOf(d, k, n)), side = painter[k], tint = side ? (i: number) => side[i]! > 0 ? up : side[i]! < 0 ? down : undefined : undefined
    const price = o.pane === 'price', where = price ? 0 : pane

    if (drawn && price && (o.draw === 'zone' || o.draw === 'step')) continue // drawn from its candle of origin instead
    if (drawn && alone && o.draw === 'arrow') continue
    if (o.draw === 'arrow') { flags.push(...vals.flatMap((v, i) => v ? [{ time: at(i), position: v > 0 ? 'belowBar' as const : 'aboveBar' as const, shape: v > 0 ? 'arrowUp' as const : 'arrowDown' as const, color: v > 0 ? up : down, size: .8 }] : [])); continue }
    if (o.draw === 'dots' && o.at) { flags.push(...vals.flatMap((v, i) => v ? [{ time: at(i), position: o.at === 'above' ? 'aboveBar' as const : 'belowBar' as const, shape: 'circle' as const, color, size: .5 }] : [])); continue }
    if (price && (o.draw === 'zone' || o.draw === 'step')) { bands.push({ top: vals, bottom: o.to ? values[o.to] : undefined, color, tint, fit: o.fit !== false }); continue }

    if (o.draw === 'window' || (price && o.draw === 'state')) { spells.push({ row: vals, color: v => ink(stateColor(o.states ?? {}, v)), name: o.draw === 'window' ? v => spellName(o, v) : undefined, lane: lanes[o.draw === 'window' ? 'window' : 'ribbon']++ }); continue }

    if (o.draw === 'state') {
      const strips = own.filter(([, x]) => x.draw === 'state'), pure = own.every(([q, x]) => x.draw === 'state' || !values[q]?.some(v => v != null)), share = (pure ? .8 : .12), top = (pure ? .1 : 1 - share * strips.length) + (pure ? share / strips.length : share) * strips.findIndex(([q]) => q === k), tall = pure ? share / strips.length : share
      const s = c.addSeries(HistogramSeries, { priceScaleId: 'state' + k, lastValueVisible: false, priceLineVisible: false, autoscaleInfoProvider: () => ({ priceRange: { minValue: 0, maxValue: 1 } }) }, where)
      s.priceScale().applyOptions({ scaleMargins: { top, bottom: Math.max(0, 1 - top - tall * .85) } })
      s.setData(vals.map((v, i) => v == null ? { time: at(i) } : { time: at(i), value: 1, color: ink(stateColor(o.states ?? {}, v)) }))
      series.push(s); continue
    }

    const hist = o.draw === 'hist', signed = hist && vals.some(v => v! < 0) && vals.some(v => v! > 0)
    const s = c.addSeries(hist ? HistogramSeries : LineSeries, {
      color: hist ? color + 'aa' : color, lineWidth: first ? 2 : 1, lineType: o.draw === 'step' ? 1 : 0, priceLineVisible: false, lastValueVisible: !price && o.axis !== 2, title: '',
      ...(o.draw === 'dots' ? { lineVisible: false, pointMarkersVisible: true, pointMarkersRadius: 1.6, crosshairMarkerVisible: false } : {}),
      ...(o.axis === 2 ? { priceScaleId: 'second' } : {}),
      priceFormat: d.format === 'volume' || d.format === 'auto' ? { type: 'custom', formatter: say, minMove: 1e-9 } : { type: 'price', precision: d.decimals ?? digits, minMove: step },
      autoscaleInfoProvider: price ? o.fit === false ? () => null : undefined : o.axis === 2 ? undefined : scale(vals),
    } as any, where)
    s.setData(vals.map((v, i) => v == null || (price && v === 0) ? { time: at(i) } : { time: at(i), value: v, ...(tint?.(i) ? { color: tint(i)! + (hist ? 'aa' : '') } : signed ? { color: (v >= 0 ? up : down) + 'aa' } : {}) }))
    if (!price && first) for (const g of d.guides) s.createPriceLine({ price: g, color: ink('--edge'), lineWidth: 1, lineStyle: 2, axisLabelVisible: false, title: '' })
    if (o.axis !== 2) first = false
    series.push(s)
    if (o.fill && values[o.fill]) { const band: Band = { top: vals, bottom: values[o.fill], color, cloud: [up, down] }; if (price) bands.push(band); else { const z = new Zones([band]); s.attachPrimitive(z); zones.push({ on: s, z }) } }
  }
  if (bands.length) { const z = new Zones(bands); host.attachPrimitive(z); zones.push({ on: host, z }) }
  const figures = drawn?.length ? new Figures(drawn, ink(COLORS[n % COLORS.length])) : null
  if (figures) host.attachPrimitive(figures)
  const times = spells.length ? new Spells(spells, `11px ${ink('--num')}`) : null
  if (times) host.attachPrimitive(times)
  return { flags, used: own.length > 0, thin: own.length > 0 && own.every(([, o]) => o.draw === 'state'), clear: () => { if (figures) host.detachPrimitive(figures); if (times) host.detachPrimitive(times); zones.forEach(({ on, z }) => on.detachPrimitive(z)); series.forEach(s => c.removeSeries(s)) } }
}
