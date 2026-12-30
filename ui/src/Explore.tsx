import { useEffect, useMemo, useRef } from 'react'
import { num } from './api'
import { ink } from './design'
import { loop, still } from './fx'
import { tr } from './lang'

/** A made-up score over two settings: one wide hill, one narrow peak, one false one. */
const hill = (x: number, y: number) => .78 * Math.exp(-((x - .68) ** 2 / .035 + (y - .62) ** 2 / .05)) + .9 * Math.exp(-((x - .27) ** 2 / .0022 + (y - .3) ** 2 / .003)) + .42 * Math.exp(-((x - .2) ** 2 / .03 + (y - .8) ** 2 / .02)) + .06 * Math.sin(9 * x) * Math.cos(7 * y)
type Try = { x: number; y: number; v: number }

/** The order in which a search method would try that ground: the same idea as the real engine, small enough to be drawn. */
export function trail(engine: string, count = 130): Try[] {
  let seed = 20; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647, bell = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(6.2832 * rnd()), inside = (v: number) => Math.max(.01, Math.min(.99, v))
  const out: Try[] = [], add = (x: number, y: number) => { const t = { x: inside(x), y: inside(y), v: 0 }; t.v = hill(t.x, t.y); out.push(t); return t }, best = (l: Try[], n: number) => [...l].sort((a, b) => b.v - a.v).slice(0, n)
  const herd = Array.from({ length: 12 }, () => [rnd(), rnd()] as const)
  if (engine === 'grid') for (let i = 0; i < 121; i++) add((i % 11 + .5) / 11, (Math.floor(i / 11) + .5) / 11)
  else if (engine === 'sobol') { const h = (i: number, b: number) => { let f = 1, r = 0; while (i) { f /= b; r += f * (i % b); i = Math.floor(i / b) } return r }; for (let i = 1; i <= count; i++) add(h(i, 2), h(i, 3)) }
  else if (engine.startsWith('bayes')) while (out.length < count) { if (out.length < 22 || rnd() < .18) add(rnd(), rnd()); else { const b = best(out, 8), c = b[Math.floor(rnd() * b.length)], s = .13 * (1 - out.length / count) + .025; add(c.x + bell() * s, c.y + bell() * s) } }
  else if (engine === 'cmaes') { let mx = .35, my = .6, s = .24; while (out.length < count) { const g = Array.from({ length: 10 }, () => add(mx + bell() * s, my + bell() * s)), b = best(g, 4); mx = b.reduce((a, p) => a + p.x, 0) / 4; my = b.reduce((a, p) => a + p.y, 0) / 4; s = Math.max(.012, s * .84) } }
  else if (engine === 'genetic') { let g = herd.map(([x, y]) => add(x, y)); while (out.length < count) { const p = best(g, 5), pick = () => p[Math.floor(rnd() * p.length)]; g = [...p.slice(0, 2), ...Array.from({ length: 10 }, () => add(pick().x + bell() * .035, pick().y + bell() * .035))] } }
  else if (engine === 'diff_evolution') { const g = herd.map(([x, y]) => add(x, y)); while (out.length < count) g.forEach((p, i) => { const q = () => g[Math.floor(rnd() * g.length)], a = q(), b = q(), t = best(g, 1)[0], n = add(p.x + .5 * (t.x - p.x) + .6 * (a.x - b.x), p.y + .5 * (t.y - p.y) + .6 * (a.y - b.y)); if (n.v > p.v) g[i] = n }) }
  else if (engine === 'swarm') { const g = herd.map(([x, y]) => { const t = add(x, y); return { t, own: t, vx: 0, vy: 0 } }); while (out.length < count) { const top = best(g.map(p => p.own), 1)[0]; for (const p of g) { p.vx = .6 * p.vx + .7 * rnd() * (p.own.x - p.t.x) + .8 * rnd() * (top.x - p.t.x); p.vy = .6 * p.vy + .7 * rnd() * (p.own.y - p.t.y) + .8 * rnd() * (top.y - p.t.y); p.t = add(p.t.x + p.vx, p.t.y + p.vy); if (p.t.v > p.own.v) p.own = p.t } } }
  else if (engine === 'annealing') { let p = add(.15, .75); while (out.length < count) { const heat = 1 - out.length / count, n = add(p.x + bell() * (.03 + .12 * heat), p.y + bell() * (.03 + .12 * heat)); if (n.v > p.v || rnd() < Math.exp((n.v - p.v) / (.02 + .16 * heat))) p = n } }
  else if (engine === 'direct') { const boxes = [{ x: .5, y: .5, s: .5, t: add(.5, .5) }]; while (out.length < count) { boxes.sort((a, b) => b.t.v + b.s * .9 - a.t.v - a.s * .9); const b = boxes.shift()!, s = b.s / 3; for (const i of [-1, 0, 1]) for (const j of [-1, 0, 1]) { const x = b.x + 2 * s * i, y = b.y + 2 * s * j; boxes.push({ x, y, s, t: i || j ? add(x, y) : b.t }) } } }
  else if (engine === 'nelder_mead') while (out.length < count) { const x = rnd() * .8 + .1, y = rnd() * .8 + .1; let s = [add(x, y), add(x + .1, y), add(x, y + .1)]; for (let i = 0; i < 26 && out.length < count; i++) { s = best(s, 3); const cx = (s[0].x + s[1].x) / 2, cy = (s[0].y + s[1].y) / 2, r = add(2 * cx - s[2].x, 2 * cy - s[2].y); if (r.v > s[2].v) s[2] = r; else { const k = add((cx + s[2].x) / 2, (cy + s[2].y) / 2); if (k.v > s[2].v) s[2] = k; else s = [s[0], add((s[0].x + s[1].x) / 2, (s[0].y + s[1].y) / 2), add((s[0].x + s[2].x) / 2, (s[0].y + s[2].y) / 2)] } } }
  else for (let i = 0; i < count; i++) add(rnd(), rnd())
  return out.slice(0, count)
}

/** How the chosen engine walks: the ground on the left, the best score found so far on the right. It is an example, never the user's own prices. */
export function Explore({ engine }: { engine: string }) {
  const el = useRef<HTMLCanvasElement>(null), list = useMemo(() => trail(engine), [engine]), high = useMemo(() => { let top = -1; return list.map(t => top = Math.max(top, t.v)) }, [list])
  useEffect(() => { let last = -1, wide = 0, look = ''; const ground = document.createElement('canvas')
    return loop(ms => { const cv = el.current; if (!cv) return; const w = cv.clientWidth, h = cv.clientHeight, d = devicePixelRatio || 1, n = still() ? list.length : Math.min(list.length, Math.floor(ms % 13000 / 62)), tone = ink('--panel') + ink('--series'); if (!w || !h || n === last && wide === w * h && look === tone) return
      if (wide !== w * h || look !== tone) { cv.width = w * d; cv.height = h * d; ground.width = 90; ground.height = 60; const g = ground.getContext('2d')!, c = ink('--series'); for (let i = 0; i < 90; i++) for (let j = 0; j < 60; j++) { const v = Math.max(0, hill((i + .5) / 90, 1 - (j + .5) / 60)); g.globalAlpha = Math.min(1, Math.floor(v * 9) / 9 * .62 + .03); g.fillStyle = c; g.fillRect(i, j, 1, 1) } }
      last = n; wide = w * h; look = tone
      const g = cv.getContext('2d')!, P = 12, F = 18, W = Math.round((w - 3 * P) * .56), H = h - P - F, x2 = W + 2 * P + 26, W2 = w - x2 - P; g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h); g.font = `11px ${ink('--num')}`; g.textBaseline = 'middle'
      g.imageSmoothingEnabled = true; g.drawImage(ground, P, P, W, H); g.strokeStyle = ink('--line'); g.strokeRect(P + .5, P + .5, W, H)
      let top = 0; for (let i = 1; i < n; i++) if (list[i].v > list[top].v) top = i
      for (let i = 0; i < n; i++) { const t = list[i], age = n - i, x = P + t.x * W, y = P + (1 - t.y) * H; g.globalAlpha = age < 14 ? 1 : .55; g.fillStyle = ink(age < 14 ? '--strong' : '--mid'); g.beginPath(); g.arc(x, y, age < 14 ? 2.6 : 1.7, 0, 7); g.fill() } g.globalAlpha = 1
      if (n) { const t = list[top], x = P + t.x * W, y = P + (1 - t.y) * H; g.strokeStyle = ink('--accent'); g.lineWidth = 1.5; g.strokeRect(x - 6, y - 6, 12, 12); g.lineWidth = 1 }
      g.strokeStyle = ink('--grid'); g.fillStyle = ink('--soft'); g.textAlign = 'right'; for (let i = 0; i <= 2; i++) { const y = P + i / 2 * H; g.beginPath(); g.moveTo(x2, y); g.lineTo(x2 + W2, y); g.stroke(); g.fillText(num(1 - i / 2, 1), x2 - 6, y) }
      g.strokeStyle = ink('--lineA'); g.lineWidth = 2; g.beginPath(); for (let i = 0; i < n; i++) { const x = x2 + i / (list.length - 1) * W2, y = P + (1 - Math.max(0, high[i])) * H; if (i) g.lineTo(x, y); else g.moveTo(x, y) } g.stroke(); g.lineWidth = 1
      g.fillStyle = ink('--mid'); g.textAlign = 'left'; g.fillText(tr('Deux réglages, terrain inventé'), P, h - 8); g.fillText(tr('Meilleur score, essai après essai'), x2, h - 8)
    }) }, [list, high])
  return <canvas ref={el} className="explore" role="img" aria-label={tr('Exemple de recherche')} />
}
