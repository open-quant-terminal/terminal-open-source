import { CandlestickSeries, createChart, createSeriesMarkers, HistogramSeries, type IChartApi, type ISeriesApi, type SeriesMarker, type Time } from 'lightweight-charts'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import type { Bars, Indicator, Test } from './api'
import { Drawings } from './Drawings'
import { axis } from './clock'
import { ink } from './design'
import type { Figure } from './figures'
import { ease, loop, still, whenSized } from './fx'
import { tr } from './lang'
import { COLORS, colorOf, paint, shape, write as make } from './paint'

export type Layer = { key: number; ind: Indicator; params: Record<string, number>; values?: Record<string, (number | null)[]>; figures?: Figure[] | null; alone?: boolean; error?: string }

export { COLORS }
const base = (step: number) => ({
  localization: axis(step).localization,
  autoSize: true,
  layout: { background: { color: 'transparent' }, textColor: ink('--soft'), fontFamily: ink('--num'), fontSize: 11, panes: { separatorColor: ink('--line') } },
  grid: { vertLines: { color: ink('--grid') }, horzLines: { color: ink('--grid') } },
  crosshair: { mode: 0 as const }, rightPriceScale: { borderColor: ink('--line') }, timeScale: { borderColor: ink('--line'), timeVisible: step < 86400, tickMarkFormatter: axis(step).tick as any },
})

export type Level = { price: number; color: string; title: string }
export type Tick = { time: number; open: number; high: number; low: number; close: number; volume: number }

export function PriceChart({ bars, layers, test, tick, focus, levels, children }: { children?: ReactNode; focus?: [number, number]; levels?: Level[]; bars: Bars; layers: Layer[]; test?: Pick<Test, 'trades'>; tick?: Tick }) {
  const box = useRef<HTMLDivElement>(null), legend = useRef<HTMLDivElement>(null), dot = useRef<HTMLDivElement>(null), names = useRef(new Map<number, HTMLElement>())
  const chart = useRef<IChartApi>(null), candles = useRef<ISeriesApi<'Candlestick'>>(null), volumes = useRef<ISeriesApi<'Histogram'>>(null), kept = useRef<{ name: string; end: number; from: number; to: number }>(null), price = useRef(0)

  const [log, setLog] = useState(false), [made, setMade] = useState(0), tail = bars.close.at(-1) ?? 1, digits = tail >= 1000 ? 2 : tail >= 10 ? 3 : 5

  useEffect(() => {
    const c = createChart(box.current!, base(bars.quality.step_seconds))
    const last = bars.close.at(-1) ?? 1
    const precision = last >= 1000 ? 2 : last >= 10 ? 3 : 5
    const s = c.addSeries(CandlestickSeries, { upColor: ink('--rise'), downColor: ink('--fall'), wickUpColor: ink('--rise'), wickDownColor: ink('--fall'), borderVisible: false,
      priceFormat: { type: 'price', precision, minMove: 10 ** -precision } })
    s.setData(bars.time.map((t, i) => ({ time: t as Time, open: bars.open[i], high: bars.high[i], low: bars.low[i], close: bars.close[i] })))
    const v = c.addSeries(HistogramSeries, { priceScaleId: 'vol', priceFormat: { type: 'volume' }, lastValueVisible: false, priceLineVisible: false })
    v.priceScale().applyOptions({ scaleMargins: { top: 0.86, bottom: 0 } })
    v.setData(bars.time.map((t, i) => ({ time: t as Time, value: bars.volume[i], color: bars.close[i] >= bars.open[i] ? ink('--rise') + '88' : ink('--fall') + '66' })))
    const index = new Map(bars.time.map((t, i) => [t, i]))
    const write = (i: number) => {
      const move = bars.close[i] / bars.open[i] - 1
      if (legend.current) legend.current.textContent = `O ${bars.open[i].toFixed(precision)}  H ${bars.high[i].toFixed(precision)}  L ${bars.low[i].toFixed(precision)}  C ${bars.close[i].toFixed(precision)}  ${move >= 0 ? '+' : ''}${(move * 100).toFixed(2)}%`
    }
    write(bars.time.length - 1)
    c.subscribeCrosshairMove(p => write(index.get(p.time as number) ?? bars.time.length - 1))
    chart.current = c
    candles.current = s
    volumes.current = v
    price.current = last
    setMade(k => k + 1) // the drawings need a chart that exists
    // Opens on the whole period, then dives onto the latest bars.
    const n = bars.time.length, wide = Math.min(n, 1400), near = 180
    const frame = (g: number) => c.timeScale().setVisibleLogicalRange({ from: n - (wide + (near - wide) * g), to: n + 6 })
    // New bars of the same series: the view stays where the user left it.
    const old = kept.current?.name === bars.name ? kept.current : null, shift = old ? bars.time[n - 1] > old.end ? bars.time.length - 1 - (index.get(old.end) ?? bars.time.length - 1) : 0 : 0
    let placed = false, dive = () => {}
    const wait = whenSized(box.current!, () => {
      placed = true
      if (old) c.timeScale().setVisibleLogicalRange({ from: old.from + shift, to: old.to + shift }); else { frame(still() ? 1 : 0); if (!still()) dive = loop(ms => { frame(ease(ms / 1100)); return ms < 1100 }) }
    })
    const stop = () => { if (placed) dive() }
    box.current!.addEventListener('pointerdown', stop, { once: true })
    box.current!.addEventListener('wheel', stop, { once: true, passive: true })
    // Beacon on the last price.
    const beat = loop(() => {
      const el = dot.current, x = c.timeScale().logicalToCoordinate((s.data().length - 1) as any), y = s.priceToCoordinate(price.current)
      if (el) { el.hidden = x == null || y == null || x > c.timeScale().width() || y > c.panes()[0].getHeight(); el.style.transform = `translate(${x}px, ${y}px)` }
    })
    return () => { wait(); const r = placed ? c.timeScale().getVisibleLogicalRange() : null; if (r) kept.current = { name: bars.name, end: bars.time[n - 1], from: r.from, to: r.to }; stop(); beat(); chart.current = null; c.remove() }
  }, [bars])

  useEffect(() => {
    if (!tick || !candles.current || tick.time < bars.time.at(-1)!) return
    candles.current.update({ ...tick, time: tick.time as Time })
    volumes.current?.update({ time: tick.time as Time, value: tick.volume, color: tick.close >= tick.open ? ink('--rise') + '88' : ink('--fall') + '66' })
    price.current = tick.close
  }, [bars, tick])

  useEffect(() => { chart.current?.priceScale('right', 0).applyOptions({ mode: log ? 1 : 0 }) }, [bars, log])

  useEffect(() => {
    const c = chart.current
    if (!c) return
    const host = candles.current, drawn: { clear: () => void }[] = [], flags: SeriesMarker<Time>[] = [], thin: boolean[] = [false], lanes = { ribbon: 0, window: 0 }
    if (!host) return
    layers.forEach((l, n) => {
      if (!l.values || Object.values(l.values)[0]?.length !== bars.time.length) return
      const p = paint(c, host, bars.time, l.ind, l.values, n, thin.length, digits, lanes, l.figures, l.alone)
      drawn.push(p); flags.push(...p.flags); if (p.used) thin.push(p.thin)
    })
    const pinned = flags.length ? createSeriesMarkers(host, flags.sort((x, y) => (x.time as number) - (y.time as number))) : null
    c.panes().forEach((p, i) => p.setStretchFactor(i ? thin[i] ? .35 : 1 : 4))
    // Values under the cursor, the last ones otherwise.
    const index = new Map(bars.time.map((t, i) => [t, i]))
    const read = (i: number) => layers.forEach(l => {
      const box = names.current.get(l.key), d = shape(l.ind)
      if (!box) return
      if (l.values && d.empty && Object.values(l.values).every(v => v.every(x => x == null))) { box.replaceChildren(Object.assign(document.createElement('em'), { textContent: tr(d.empty) })); return }
      const say = make(d, digits), n = layers.indexOf(l)
      box.replaceChildren(...Object.entries(d.outputs).filter(([k, o]) => o.draw !== 'hidden' && l.values?.[k]?.[i] != null && !(['arrow', 'dots'].includes(o.draw) && !l.values[k][i])).slice(0, 4).map(([k, o]) => {
        const v = l.values![k][i]!, el = document.createElement('b')
        el.textContent = o.states ? tr(o.states[v] ?? say(v)) : o.draw === 'arrow' ? v > 0 ? '▲' : '▼' : o.draw === 'dots' && o.at ? '●' : say(v)
        el.title = tr(o.label); el.style.color = `var(${o.states ? '--strong' : o.draw === 'arrow' ? v > 0 ? '--up' : '--down' : colorOf(d, k, n)})`
        return el
      }))
      if (d.max_step && bars.quality.step_seconds > d.max_step) box.append(Object.assign(document.createElement('em'), { textContent: tr(d.too_long!) }))
    })
    const follow = (p: { time?: Time }) => read(index.get(p.time as number) ?? bars.time.length - 1)
    read(bars.time.length - 1); c.subscribeCrosshairMove(follow)
    return () => { if (chart.current === c) { c.unsubscribeCrosshairMove(follow); pinned?.detach(); drawn.forEach(p => p.clear()) } }
  }, [bars, layers])

  useEffect(() => {
    if (!candles.current || !test) return
    const first = bars.time[0]
    const sec = (s: string) => Math.floor(Date.parse(s) / 1000)
    const marks = test.trades.flatMap(t => [
      { time: sec(t.entry_time) as Time, position: t.side > 0 ? 'belowBar' as const : 'aboveBar' as const, shape: t.side > 0 ? 'arrowUp' as const : 'arrowDown' as const, color: t.side > 0 ? ink('--series') : ink('--lineB') },
      { time: sec(t.exit_time) as Time, position: t.side > 0 ? 'aboveBar' as const : 'belowBar' as const, shape: 'circle' as const, color: t.pnl >= 0 ? ink('--up') : ink('--down'), size: 0.6 },
    ]).filter(m => (m.time as number) >= first).sort((a, b) => (a.time as number) - (b.time as number))
    const layer = createSeriesMarkers(candles.current, marks)
    return () => { if (chart.current) layer.detach() }
  }, [bars, test])

  const drawn = JSON.stringify(levels ?? [])
  useEffect(() => {
    const s = candles.current
    if (!s) return
    const list = (JSON.parse(drawn) as Level[]).map(l => s.createPriceLine({ price: l.price, color: ink(l.color), lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: l.title }))
    return () => { if (candles.current === s && chart.current) list.forEach(l => s.removePriceLine(l)) }
  }, [bars, drawn])

  useEffect(() => {
    if (!focus || !chart.current) return
    const at = (s: number) => { const i = bars.time.findIndex(t => t >= s); return i < 0 ? bars.time.length - 1 : i }, a = at(focus[0]), b = at(focus[1]), room = Math.max(30, b - a)
    box.current!.dispatchEvent(new Event('pointerdown'))
    chart.current.timeScale().setVisibleLogicalRange({ from: a - room, to: b + room })
  }, [focus?.[0], bars])

  return <div className="chart"><div className="mo-head"><div ref={legend} />{layers.map((l, n) => <span key={l.key} className="lg"><i style={{ background: `var(${COLORS[n % COLORS.length]})` }} />{l.ind.name}{Object.keys(l.params).length > 0 && <small>{Object.values(l.params).slice(0, 3).join(' ')}</small>}<span className="lg-now" ref={el => { if (el) names.current.set(l.key, el); else names.current.delete(l.key) }} /></span>)}<span className="grow" />{children}
      <button aria-pressed={log} title="Échelle logarithmique" onClick={() => setLog(!log)}>Log</button></div>
    <div className="chart-in"><div ref={box} className="fill" /><div className="beacon" ref={dot} hidden />{made > 0 && <Drawings key={bars.name + made} chart={chart} series={candles} bars={bars} digits={digits} />}</div></div>
}
