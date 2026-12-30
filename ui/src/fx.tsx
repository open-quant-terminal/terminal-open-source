import { useEffect, useRef, useState } from 'react'

export const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches
export const ease = (t: number) => 1 - (1 - Math.min(1, Math.max(0, t))) ** 4

/** Calls draw on every frame until it returns false. */
export function loop(draw: (ms: number) => boolean | void) {
  let id = 0, start = 0
  const step = (now: number) => { start ||= now; if (draw(now - start) !== false) id = requestAnimationFrame(step) }
  id = requestAnimationFrame(step)
  return () => cancelAnimationFrame(id)
}

/** A number that rolls to its new value. */
export function Count({ value, format }: { value: number | null | undefined; format: (v: number | null | undefined) => string }) {
  const el = useRef<HTMLSpanElement>(null), from = useRef<number | null>(null)
  useEffect(() => {
    if (value == null || still()) { if (el.current) el.current.textContent = format(value); return }
    const a = from.current ?? value * 0.97 // close to the real value: a price must never look wrong
    return loop(ms => {
      const v = a + (value - a) * ease(ms / 700)
      from.current = v
      if (el.current) el.current.textContent = format(ms >= 700 ? value : v)
      return ms < 700
    })
  }, [value])
  return <span ref={el} />
}

/** Canvas sized for the screen density. Redraws when the box changes. */
export function useCanvas(draw: (c: CanvasRenderingContext2D, w: number, h: number) => void, deps: unknown[]) {
  const ref = useRef<HTMLCanvasElement>(null)
  const [size, setSize] = useState([0, 0])
  useEffect(() => {
    const o = new ResizeObserver(([e]) => setSize([Math.round(e.contentRect.width), Math.round(e.contentRect.height)]))
    o.observe(ref.current!)
    return () => o.disconnect()
  }, [])
  useEffect(() => {
    const el = ref.current!, [w, h] = size, k = devicePixelRatio || 1
    if (!w || !h) return
    if (el.width !== Math.round(w * k) || el.height !== Math.round(h * k)) { el.width = Math.round(w * k); el.height = Math.round(h * k) }
    const c = el.getContext('2d')!
    c.setTransform(k, 0, 0, k, 0, 0)
    c.clearRect(0, 0, w, h)
    draw(c, w, h)
  }, [size, ...deps])
  return ref
}

/** Runs once the box really has a size. A price chart framed at zero width would push its candles out of sight. */
export function whenSized(el: HTMLElement, run: () => void) {
  let id = 0
  const o = new ResizeObserver(([e]) => { if (e.contentRect.width > 20 && e.contentRect.height > 20) { o.disconnect(); id = requestAnimationFrame(() => { id = requestAnimationFrame(run) }) } })
  o.observe(el)
  return () => { o.disconnect(); cancelAnimationFrame(id) }
}
