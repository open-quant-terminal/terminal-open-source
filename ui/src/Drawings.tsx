import type { IChartApi, ISeriesApi } from 'lightweight-charts'
import { useEffect, useRef, useState, type RefObject } from 'react'
import { num, type Bars } from './api'
import { ink } from './design'
import { loop } from './fx'
import { tr } from './lang'

type Kind = 'line' | 'level' | 'fib' | 'box' | 'measure'
type Point = { t: number; p: number }
type Shape = { kind: Kind; a: Point; b: Point }
const TOOLS: Record<Kind, [string, string]> = {
  line: ['Droite de tendance', 'M4 20L20 4M4 20h.01M20 4h.01'], level: ['Niveau de prix', 'M3 12h18'], fib: ['Retracement de Fibonacci', 'M3 4h18M3 10h18M3 14h18M3 20h18'],
  box: ['Zone', 'M4 7h16v10H4z'], measure: ['Mesurer', 'M12 3v18M8 7l4-4 4 4M8 17l4 4 4-4'],
}
const FIB = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1]
const read = (k: string): Shape[] => { try { return JSON.parse(localStorage.getItem(k) ?? '[]') } catch { return [] } }

/** Drawings are kept by date and price, so they stay in place when the chart moves or new bars arrive. */
export function Drawings({ chart, series, bars, digits }: { chart: RefObject<IChartApi | null>; series: RefObject<ISeriesApi<'Candlestick'> | null>; bars: Bars; digits: number }) {
  const key = 'drawings:' + bars.name
  const [tool, setTool] = useState<Kind>(), [items, setItems] = useState(() => read(key)), [sel, setSel] = useState(-1)
  const canvas = useRef<HTMLCanvasElement>(null), knobs = [useRef<HTMLDivElement>(null), useRef<HTMLDivElement>(null)], draft = useRef<Shape>(null), from = useRef([0, 0])
  const now = useRef({ items, sel }); now.current = { items, sel }
  const save = (next: Shape[]) => { setItems(next); localStorage.setItem(key, JSON.stringify(next)) }
  const n = bars.time.length, step = bars.quality.step_seconds || 60, last = bars.time[n - 1]

  const index = (t: number) => {
    if (t >= last) return n - 1 + (t - last) / step
    let a = 0, b = n - 1
    while (a < b) { const m = (a + b + 1) >> 1; if (bars.time[m] <= t) a = m; else b = m - 1 }
    return a
  }
  const x = (t: number) => chart.current?.timeScale().logicalToCoordinate(index(t) as any) ?? null
  const y = (p: number) => series.current?.priceToCoordinate(p) ?? null
  const point = (e: { clientX: number; clientY: number }): Point | null => {
    const r = canvas.current!.getBoundingClientRect(), i = chart.current?.timeScale().coordinateToLogical(e.clientX - r.left), p = series.current?.coordinateToPrice(e.clientY - r.top)
    if (i == null || p == null) return null
    return { t: i < 0 ? bars.time[0] : i < n ? bars.time[i] : last + (i - n + 1) * step, p: p as number }
  }

  useEffect(() => loop(() => {
    const el = canvas.current, c = chart.current
    if (!el || !c) return
    const w = c.timeScale().width(), h = c.panes()[0].getHeight(), k = devicePixelRatio || 1
    if (el.width !== Math.round(w * k) || el.height !== Math.round(h * k)) { el.width = Math.round(w * k); el.height = Math.round(h * k); el.style.width = w + 'px'; el.style.height = h + 'px' }
    const g = el.getContext('2d')!
    g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, w, h); g.font = `11.5px ${ink('--num')}`
    const all = draft.current ? [...now.current.items, draft.current] : now.current.items
    all.forEach((s, i) => {
      const ax = x(s.a.t), ay = y(s.a.p), bx = x(s.b.t), by = y(s.b.p)
      if (ax == null || ay == null || bx == null || by == null) return
      const on = i === now.current.sel
      g.lineWidth = on ? 2 : 1.4; g.strokeStyle = g.fillStyle = ink('--accent'); g.globalAlpha = 1
      const line = (x1: number, y1: number, x2: number, y2: number) => { g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke() }
      if (s.kind === 'line') line(ax, ay, bx, by)
      else if (s.kind === 'level') { line(0, ay, w, ay); g.fillText(s.a.p.toFixed(digits), 8, ay - 5) }
      else if (s.kind === 'fib') {
        const l = Math.min(ax, bx), r = Math.max(ax, bx, l + 60)
        FIB.forEach((f, j) => {
          const Y = by + (ay - by) * f, P = s.b.p + (s.a.p - s.b.p) * f
          if (j) { g.globalAlpha = 0.06 + 0.02 * (j % 2); const q = by + (ay - by) * FIB[j - 1]; g.fillRect(l, Math.min(Y, q), r - l, Math.abs(Y - q)) }
          g.globalAlpha = 0.9; line(l, Y, r, Y); g.fillText(`${(f * 100).toFixed(1)}%  ${P.toFixed(digits)}`, r + 6, Y + 4)
        })
      } else {
        const up = s.b.p >= s.a.p
        if (s.kind === 'measure') g.strokeStyle = g.fillStyle = ink(up ? '--up' : '--down')
        g.globalAlpha = 0.13; g.fillRect(Math.min(ax, bx), Math.min(ay, by), Math.abs(bx - ax), Math.abs(by - ay))
        g.globalAlpha = 1; g.strokeRect(Math.min(ax, bx), Math.min(ay, by), Math.abs(bx - ax), Math.abs(by - ay))
        if (s.kind === 'measure') { g.fillStyle = ink('--text'); g.fillText(`${up ? '+' : ''}${((s.b.p / s.a.p - 1) * 100).toFixed(2)}%  ${num(s.b.p - s.a.p, digits)}  ${Math.round(Math.abs(index(s.b.t) - index(s.a.t)))} ${tr('bougies')}`, Math.min(ax, bx) + 4, Math.min(ay, by) - 6) }
      }
      g.globalAlpha = 1
    })
    const s = now.current.items[now.current.sel]
    knobs.forEach((r, i) => {
      const q = s && (i ? s.b : s.a), X = q && x(q.t), Y = q && y(q.p), el = r.current
      if (el) { el.hidden = X == null || Y == null || X < 0 || X > w || Y! < 0 || Y! > h || (s!.kind === 'level' && i === 1); if (!el.hidden) el.style.transform = `translate(${X}px, ${Y}px)` }
    })
  }), [bars])

  // Click on a drawing to select it.
  useEffect(() => {
    const c = chart.current
    if (!c) return
    const hit = (e: { point?: { x: number; y: number }; paneIndex?: number }) => {
      if (!e.point || e.paneIndex) { setSel(-1); return }
      const { x: X, y: Y } = e.point
      setSel(now.current.items.findLastIndex(s => {
        const ax = x(s.a.t), ay = y(s.a.p), bx = x(s.b.t), by = y(s.b.p)
        if (ax == null || ay == null || bx == null || by == null) return false
        if (s.kind === 'level') return Math.abs(Y - ay) < 6
        if (s.kind === 'line') { const l = (bx - ax) ** 2 + (by - ay) ** 2 || 1, t = Math.min(1, Math.max(0, ((X - ax) * (bx - ax) + (Y - ay) * (by - ay)) / l)); return Math.hypot(X - ax - t * (bx - ax), Y - ay - t * (by - ay)) < 7 }
        return X > Math.min(ax, bx) - 5 && X < Math.max(ax, bx) + 5 && Y > Math.min(ay, by) - 5 && Y < Math.max(ay, by) + 5
      }))
    }
    c.subscribeClick(hit)
    return () => { if (chart.current === c) c.unsubscribeClick(hit) }
  }, [bars])

  useEffect(() => {
    const press = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest?.('input, textarea, select')) return
      if (e.key === 'Escape') { draft.current = null; setTool(undefined); setSel(-1) }
      if ((e.key === 'Delete' || e.key === 'Backspace') && now.current.sel >= 0) { save(now.current.items.filter((_, i) => i !== now.current.sel)); setSel(-1) }
    }
    addEventListener('keydown', press)
    return () => removeEventListener('keydown', press)
  }, [])

  const commit = () => { const s = draft.current; draft.current = null; if (s) { save([...now.current.items, s]); setSel(now.current.items.length) } setTool(undefined) }
  const drag = (i: number) => (e: React.PointerEvent) => {
    e.preventDefault(); e.currentTarget.setPointerCapture(e.pointerId)
    const el = e.currentTarget as HTMLElement
    const move = (m: PointerEvent) => { const q = point(m); if (q) setItems(all => all.map((s, k) => k === now.current.sel ? { ...s, [i ? 'b' : 'a']: q } : s)) }
    const up = () => { el.removeEventListener('pointermove', move); save(now.current.items) }
    el.addEventListener('pointermove', move); el.addEventListener('pointerup', up, { once: true })
  }
  return <>
    <canvas ref={canvas} className={'drawings' + (tool ? ' active' : '')}
      onPointerDown={e => { const p = point(e); if (!p || !tool) return; if (draft.current) { draft.current.b = p; commit(); return } draft.current = { kind: tool, a: p, b: p }; from.current = [e.clientX, e.clientY]; if (tool === 'level') commit() }}
      onPointerMove={e => { const p = point(e); if (p && draft.current) draft.current.b = p }}
      onPointerUp={e => { if (draft.current && Math.hypot(e.clientX - from.current[0], e.clientY - from.current[1]) > 6) commit() }} />
    {knobs.map((r, i) => <div key={i} ref={r} className="knob" hidden onPointerDown={drag(i)} />)}
    <div className="tools" role="toolbar" aria-label="Outils de dessin">
      {(Object.entries(TOOLS) as [Kind, [string, string]][]).map(([k, [name, d]]) => <button key={k} title={name} aria-label={name} aria-pressed={tool === k} onClick={() => { draft.current = null; setSel(-1); setTool(tool === k ? undefined : k) }}><svg viewBox="0 0 24 24"><path d={d} /></svg></button>)}
      {sel >= 0 && <button title="Effacer ce tracé" aria-label="Effacer ce tracé" onClick={() => { save(items.filter((_, i) => i !== sel)); setSel(-1) }}><svg viewBox="0 0 24 24"><path d="M5 7h14M9 7V4h6v3M7 7l1 13h8l1-13" /></svg></button>}
    </div>
  </>
}
