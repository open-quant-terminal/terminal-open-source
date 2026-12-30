import { CandlestickSeries, createChart, createSeriesMarkers, HistogramSeries, type IChartApi, type ISeriesApi, type SeriesMarker, type Time } from 'lightweight-charts'
import { useEffect, useRef } from 'react'
import { ChevronLeft, ChevronRight } from 'lucide-react'
import { cash, num, type Bars, type Indicator } from './api'
import { axis } from './clock'
import type { Figure } from './figures'
import { paint } from './paint'
import { tr } from './lang'
import type { Full } from './Backtest'
import { ink } from './design'
import { loop, whenSized } from './fx'

export type Line = { figures?: Figure[] | null; alone?: boolean; name: string; ind: Indicator; values: Record<string, (number | null)[]> }
export type Clip = { a: number; b: number }

/** Price with each trade drawn from entry to exit. */
export function Monitor({ bars, r, clips, pick, lines, onPick, step }: { step?: (d: number) => void; bars: Bars; r?: Full; clips: Clip[]; pick?: number; lines: Line[]; onPick: (k: number) => void }) {
  const box = useRef<HTMLDivElement>(null), cover = useRef<HTMLCanvasElement>(null), legend = useRef<HTMLDivElement>(null)
  const chart = useRef<IChartApi>(null), kept = useRef<{ name: string; from: number; to: number }>(null)
  const now = useRef({ pick, r, clips }); now.current = { pick, r, clips }
  const n = bars.time.length, last = bars.close[n - 1] ?? 1, digits = last >= 1000 ? 2 : last >= 10 ? 2 : 5

  useEffect(() => {
    const soft = ink('--soft')
    const c = createChart(box.current!, { autoSize: true, layout: { background: { color: 'transparent' }, textColor: soft, fontFamily: ink('--num'), fontSize: 12, panes: { separatorColor: ink('--line') } }, grid: { vertLines: { color: ink('--grid') }, horzLines: { color: ink('--grid') } }, crosshair: { mode: 0 }, rightPriceScale: { borderVisible: false }, localization: axis(bars.quality.step_seconds).localization, timeScale: { borderVisible: false, timeVisible: bars.quality.step_seconds < 86400, minBarSpacing: 0.05, tickMarkFormatter: axis(bars.quality.step_seconds).tick as any } })
    const up = ink('--rise'), down = ink('--fall'), list: { s: ISeriesApi<any>; row: (i: number) => any }[] = []
    const v = c.addSeries(HistogramSeries, { priceScaleId: 'vol', lastValueVisible: false, priceLineVisible: false }); v.priceScale().applyOptions({ scaleMargins: { top: 0.88, bottom: 0 } })
    list.push({ s: v, row: i => ({ time: bars.time[i] as Time, value: bars.volume[i], color: (bars.close[i] >= bars.open[i] ? up : down) + '38' }) })
    const s = c.addSeries(CandlestickSeries, { upColor: up, downColor: down, wickUpColor: up, wickDownColor: down, borderVisible: false, priceLineVisible: false, lastValueVisible: false, priceFormat: { type: 'price', precision: digits, minMove: 10 ** -digits } })
    list.push({ s, row: i => ({ time: bars.time[i] as Time, open: bars.open[i], high: bars.high[i], low: bars.low[i], close: bars.close[i] }) })
    for (const { s, row } of list) s.setData(bars.time.map((_, i) => row(i)))
    // The indicators of the strategy, drawn as everywhere else: events and hours on the price, curves under it.
    const thin = [false], flags: SeriesMarker<Time>[] = [], lanes = { ribbon: 0, window: 0 }
    lines.forEach((l, k) => { const p = paint(c, s, bars.time, l.ind, l.values, k + 1, thin.length, digits, lanes, l.figures, l.alone); flags.push(...p.flags); if (p.used) thin.push(p.thin) })
    if (flags.length) createSeriesMarkers(s, flags.sort((x, y) => (x.time as number) - (y.time as number)))
    c.panes().forEach((p, i) => p.setStretchFactor(i ? thin[i] ? .35 : 1 : 4))
    chart.current = c
    const old = kept.current?.name === bars.name ? kept.current : null
    let placed = false
    const wait = whenSized(box.current!, () => { c.timeScale().setVisibleLogicalRange(old ?? { from: Math.max(-2, n - 151), to: n + 7 }); placed = true })

    const index = new Map(bars.time.map((t, i) => [t, i]))
    let over = -1
    c.subscribeCrosshairMove(p => { over = p.time == null ? -1 : index.get(p.time as number) ?? -1 })
    const hit = (x: number, y: number) => { const X = (i: number) => c.timeScale().logicalToCoordinate(i as any) ?? -1e6, q = now.current; return q.clips.findLastIndex((k, i) => { if (k.a < 0) return false; const t = q.r!.trades[i], ya = s.priceToCoordinate(t.entry) ?? -1e6, yb = s.priceToCoordinate(t.exit) ?? -1e6; return x > X(k.a) - 6 && x < X(k.b) + 6 && y > Math.min(ya, yb) - 8 && y < Math.max(ya, yb) + 8 }) }
    c.subscribeClick(p => { if (p.point && !p.paneIndex && now.current.r) { const k = hit(p.point.x, p.point.y); if (k >= 0) onPick(k) } })
    const stop = loop(() => {
      const el = cover.current, q = now.current
      if (!el) return
      const w = el.clientWidth, H = el.clientHeight, d = devicePixelRatio || 1
      if (el.width !== Math.round(w * d) || el.height !== Math.round(H * d)) { el.width = Math.round(w * d); el.height = Math.round(H * d) }
      const g = el.getContext('2d')!, ts = c.timeScale(), W = ts.width(), ph = c.panes()[0].getHeight(), full = H - ts.height()
      g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, H); g.save(); g.beginPath(); g.rect(0, 0, W, full); g.clip()
      const X = (i: number) => ts.logicalToCoordinate(i as any) ?? -1e6, R = ts.getVisibleLogicalRange()
      if (q.r && R) { g.save(); g.beginPath(); g.rect(0, 0, W, ph); g.clip(); q.clips.forEach((k, i) => {
        if (k.a < 0 || k.b < R.from - 1 || k.a > R.to + 1) return
        const t = q.r!.trades[i], y1 = s.priceToCoordinate(t.entry), y2 = s.priceToCoordinate(t.exit)
        if (y1 == null || y2 == null) return
        const x1 = X(k.a), x2 = X(k.b), won = t.pnl > 0, col = won ? up : down, me = i === q.pick
        g.fillStyle = col + (me ? '3d' : '22'); g.fillRect(x1, Math.min(y1, y2), Math.max(1, x2 - x1), Math.max(1, Math.abs(y2 - y1)))
        g.strokeStyle = col; g.lineWidth = me ? 2 : 1.25; g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke()
        const u = me ? 6 : 4.5, z = t.side > 0 ? 1 : -1; g.fillStyle = ink('--text'); g.beginPath(); g.moveTo(x1, y1 + z * 2); g.lineTo(x1 - u, y1 + z * (2 + u * 1.6)); g.lineTo(x1 + u, y1 + z * (2 + u * 1.6)); g.fill()
        g.fillStyle = col; g.fillRect(x2 - 3, y2 - 3, 6, 6)
        if (me) { g.lineWidth = 1; g.setLineDash([4, 3]); g.strokeRect(x1 + .5, Math.min(y1, y2) + .5, x2 - x1, Math.abs(y2 - y1)); g.setLineDash([]) }
      }); g.restore() }
      g.restore()
      const i = over >= 0 ? over : n - 1, m = bars.close[i] / bars.open[i] - 1
      const text = `O ${bars.open[i].toFixed(digits)}   H ${bars.high[i].toFixed(digits)}   L ${bars.low[i].toFixed(digits)}   C ${bars.close[i].toFixed(digits)}   ${m >= 0 ? '+' : ''}${(m * 100).toFixed(2)}%`
      if (legend.current && legend.current.textContent !== text) legend.current.textContent = text
    })
    return () => { wait(); const v = placed ? c.timeScale().getVisibleLogicalRange() : null; if (v) kept.current = { name: bars.name, from: v.from, to: v.to }; stop(); chart.current = null; c.remove() }
  }, [bars, lines])

  // Without this, a test that stops before the last bars would open on prices with no trade.
  const framed = useRef('')
  useEffect(() => {
    const b = clips.at(-1)?.b ?? -1
    if (b < 0 || framed.current === bars.name || !box.current) return
    framed.current = bars.name
    if (b < n - 140) return whenSized(box.current, () => setTimeout(() => chart.current?.timeScale().setVisibleLogicalRange({ from: b - 130, to: b + 20 }), 60))
  }, [clips])

  useEffect(() => {
    const k = pick == null ? undefined : clips[pick]
    if (!k || k.a < 0 || !chart.current) return
    const v = chart.current.timeScale().getVisibleLogicalRange(), room = Math.max(35, (k.b - k.a) * 0.8)
    if (!v || k.a < v.from || k.b > v.to || v.to - v.from > 400) chart.current.timeScale().setVisibleLogicalRange({ from: k.a - room, to: k.b + room })
  }, [pick, clips])

  const t = pick == null ? undefined : r?.trades[pick]
  return <div className="mo"><div className="mo-head"><div ref={legend} />{lines.map((l, i) => <span key={l.name}><i style={{ background: `var(--line${'ABCDE'[i % 5]})` }} />{l.name}</span>)}<span className="grow" />
      {t && <b className={t.pnl >= 0 ? 'up' : 'down'}>{`${tr(t.side > 0 ? 'Achat' : 'Vente')} ${t.k + 1}, ${cash(t.pnl, r!.cur, 2)}, ${num(t.r)}${r!.stop ? ' R' : '%'}`}</b>}
      {step && !!r?.trades.length && <div className="cv-span"><button aria-label="Trade précédent" title="Trade précédent (↑)" onClick={() => step(-1)}><ChevronLeft size={13} /></button><button aria-label="Trade suivant" title="Trade suivant (↓)" onClick={() => step(1)}><ChevronRight size={13} /></button></div>}</div>
    <div className="mo-body"><div ref={box} className="mo-fill" /><canvas ref={cover} /></div></div>
}
