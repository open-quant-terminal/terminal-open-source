import { useEffect, useRef, useState } from 'react'
import { brief, num, type LogLine, type Path, type Run } from './api'
import { ink } from './design'
import { ease, loop, still } from './fx'
import { setting, Strip } from './Kit'
import { tr } from './lang'
import { nice } from './Plots'
import { clock, Journal, useTick } from './Run'

export type Knob = { label: string; low: number; high: number; integer: boolean; value: number }
export type Relief = { labels: string[]; axes: number[][]; grid: (number | null)[][]; at: number[]; before: number[]; plateau: number | null }
type G = CanvasRenderingContext2D
const said = (v: number, whole: boolean) => num(v, whole ? 0 : 2)
/** Two colours of the interface, mixed. */
const rgb = (h: string) => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)), mix = (a: string, b: string, t: number) => { const x = rgb(a), y = rgb(b), k = Math.min(1, Math.max(0, t)); return `rgb(${x.map((v, i) => Math.round(v + (y[i] - v) * k)).join()})` }
const fit = (cv: HTMLCanvasElement) => { const w = cv.clientWidth, h = cv.clientHeight, d = devicePixelRatio || 1, g = cv.getContext('2d')!; const fresh = cv.width !== Math.round(w * d) || cv.height !== Math.round(h * d); if (fresh) { cv.width = Math.round(w * d); cv.height = Math.round(h * d) } g.setTransform(d, 0, 0, d, 0, 0); return { g, w, h, d, fresh } }

/** What the search does, trial by trial. A fast machine ends in a second: the trials are then played at a speed the eye can follow. */
export function Search({ run, busy, knobs, budget, done }: { run?: Run; busy: boolean; knobs: Knob[]; budget: number; done: () => void }) {
  const points = run?.points ?? [], at = useRef(0), [seen, setSeen] = useState(0), box = useRef({ points, busy, done, paths: run?.paths ?? [] }); box.current = { points, busy, done, paths: run?.paths ?? [] }
  const now = useTick(busy), log = run?.log ?? [], start = log[0] ? Date.parse(log[0].at) : now
  useEffect(() => {
    let last = 0, wait = 0, shown = -1
    return loop(ms => {
      const b = box.current, dt = Math.min(.1, (ms - last) / 1000); last = ms
      const speed = Math.max(28, Math.max(budget, b.points.length) / 7)
      at.current = still() ? b.points.length : Math.min(b.points.length, at.current + dt * speed)
      const k = Math.floor(at.current)
      if (k !== shown) { shown = k; setSeen(k) }
      if (!b.busy && at.current >= b.points.length) { wait += dt; if (wait > (still() ? 0 : 1.1)) { b.done(); return false } } else wait = 0
    })
  }, [])
  const before = log.find(l => l.kind === 'search')?.before as number | undefined, played = points.slice(0, seen), best = Math.max(-Infinity, ...played.map(p => p[0] ?? -Infinity)), top = Number.isFinite(best) ? best : undefined
  const lines = log.filter(l => l.kind !== 'trial' || l.n <= seen).filter(l => seen >= points.length || !['judged', 'relief', 'verdict'].includes(l.kind)) as LogLine[]
  const stage = seen < points.length || run?.stage === 'search' || !run?.stage ? 0 : run.stage === 'unseen' ? 1 : 2, spent = log.length ? ((busy ? now : Date.parse(log.at(-1)!.at)) - start) / 1000 : 0
  const steps = ['Recherche des réglages', 'Jugement sur le jamais vu', 'Mesure du relief']
  return <div className="run search"><header className="run-head"><ol>{steps.map((l, i) => <li key={l} className={i < stage || !busy && seen >= points.length ? 'done' : i === stage ? 'now' : ''}><i>{i < stage || !busy && seen >= points.length ? '✓' : i + 1}</i>{l}</li>)}</ol><span>{!busy && seen < points.length ? `${tr('Calculé en')} ${spent.toFixed(1)} s, ${tr('rejoué ici')}` : clock(spent)}<button className="link" onClick={() => { at.current = points.length; if (!busy) done() }}>Passer</button></span></header>
    <Strip list={[['Essais', `${num(seen, 0)} / ${num(budget, 0)}`], ['Sharpe de départ', num(before)], ['Meilleur trouvé', num(top), top], ['Gain', top == null || before == null ? '–' : `${top >= before ? '+' : ''}${num(top - before)}`, top == null || before == null ? null : top - before], ['Bougies relues', num(seen * (log.find(l => l.kind === 'search')?.bars ?? 0), 0)]]} />
    <div className="search-body">
      <section className="sx-tile th"><header><h2>Chaque fil est un réglage complet, joué en backtest</h2><span className="scale"><i />{tr('Sharpe faible')}<u />{tr('élevé')}</span></header><Threads box={box} at={at} knobs={knobs} before={before} /></section>
      <section className="sx-tile cl"><header><h2>Score de chaque essai</h2><span className="legend-row"><span><i style={{ background: 'var(--up)' }} />meilleur</span><span><i style={{ background: 'var(--bench)' }} />départ</span></span></header><Climb box={box} at={at} budget={budget} before={before} /></section>
      <section className="sx-tile mo2"><header><h2>Le capital se transforme</h2><span>période d'apprentissage</span></header><Morph box={box} at={at} /></section>
      <Journal log={lines} busy={busy || seen < points.length} /></div>
    <div className="search-bar" role="progressbar" aria-valuenow={Math.round(seen / budget * 100)} aria-label={tr('Avancement')}><i style={{ width: `${Math.min(100, seen / Math.max(1, budget) * 100)}%` }} /></div></div>
}
type Feed = React.RefObject<{ points: (number | null)[][]; paths: Path[] }>
type At = React.RefObject<number>
const range = (p: (number | null)[][]) => { const v = p.map(x => x[0]).filter((x): x is number => x != null).sort((a, b) => a - b); return v.length ? [v[Math.floor(v.length * .05)], v.at(-1)!] : [0, 1] }

/** One vertical axis per setting, the score at the end. A trial draws itself through the axes, then stays as a thread, darker when it scores well. */
function Threads({ box, at, knobs, before }: { box: Feed; at: At; knobs: Knob[]; before?: number }) {
  const el = useRef<HTMLCanvasElement>(null), given = useRef({ knobs, before }); given.current = { knobs, before }
  useEffect(() => {
    const cv = el.current!, back = document.createElement('canvas'); let laid = 0, key = ''
    return loop(ms => {
      const { g, w, h, d, fresh } = fit(cv); if (!w || !h) return
      const { points } = box.current, { knobs, before } = given.current, n = Math.min(points.length, Math.floor(at.current)), axes = knobs.length + 1, L = 58, X = (j: number) => L + j / (axes - 1 || 1) * (w - 2 * L), T = 42, B = h - 34, Y = (u: number) => B - u * (B - T)
      const [lo, hi] = range(points.slice(0, n)), S = (s: number) => Math.min(1, Math.max(0, (s - lo) / (hi - lo || 1)))
      const trace = (c: G, p: (number | null)[], part = 1) => { // smooth from axis to axis
        const ys = [...p.slice(1).map(u => Y(u!)), Y(S(p[0] ?? lo))], end = (axes - 1) * part; c.beginPath(); c.moveTo(X(0), ys[0]); let tip = [X(0), ys[0]]
        for (let i = 0; i < end; i++) { const t = Math.min(1, end - i), N = part === 1 ? 14 : 18; for (let k = 1; k <= N * t; k++) { const q = k / N, e = q * q * (3 - 2 * q); tip = [X(i + q), ys[i] + (ys[i + 1] - ys[i]) * e]; c.lineTo(tip[0], tip[1]) } }
        c.stroke(); return tip }
      const shape = [lo.toFixed(1), hi.toFixed(1), axes].join(), b = back.getContext('2d')!
      if (fresh || shape !== key || n < laid) { key = shape; laid = 0; back.width = cv.width; back.height = cv.height; b.setTransform(d, 0, 0, d, 0, 0) }
      const pale = ink('--edge'), full = ink('--lineB'), late = still() ? 0 : 8
      for (; laid < n - late || (laid < n && at.current >= points.length); laid++) { const p = points[laid]; if (p[0] == null) continue; const q = S(p[0]); b.strokeStyle = mix(pale, full, q ** 1.6); b.globalAlpha = .1 + .42 * q ** 3; b.lineWidth = 1; trace(b, p) }
      g.clearRect(0, 0, w, h); g.drawImage(back, 0, 0, w, h)
      for (let i = laid; i < n; i++) { const p = points[i], t = (at.current - i) / late; if (p[0] == null) continue; g.strokeStyle = ink('--series'); g.globalAlpha = .85; g.lineWidth = 1.5; const [x, y] = trace(g, p, Math.min(1, ease(t))); g.fillStyle = g.strokeStyle; g.beginPath(); g.arc(x, y, 2.6, 0, 7); g.fill() }
      g.globalAlpha = 1
      let top: (number | null)[] | undefined; for (let i = 0; i < n; i++) if (points[i][0] != null && (!top || points[i][0]! > top[0]!)) top = points[i]
      if (knobs.length) { const p = [before ?? null, ...knobs.map(k => Math.min(1, Math.max(0, (k.value - k.low) / (k.high - k.low || 1))))]; g.strokeStyle = ink('--mid'); g.setLineDash([5, 4]); g.lineWidth = 1.4; trace(g, p); g.setLineDash([]) }
      g.font = `12px ${ink('--num')}`; g.textBaseline = 'middle'; g.textAlign = 'center'
      for (let j = 0; j < axes; j++) { const k = knobs[j], x = X(j); g.strokeStyle = ink(k ? '--edge' : '--strong'); g.lineWidth = k ? 1 : 2; g.beginPath(); g.moveTo(x, T); g.lineTo(x, B); g.stroke(); g.fillStyle = ink('--text'); const name = k ? setting(k.label) : 'Sharpe'; g.fillText(name, Math.max(g.measureText(name).width / 2 + 8, x), 14); g.fillStyle = ink('--soft'); g.fillText(k ? said(k.high, k.integer) : num(hi), x, 30); g.fillText(k ? said(k.low, k.integer) : num(lo), x, B + 14) }
      if (top) { g.strokeStyle = ink('--up'); g.lineWidth = 2.6; trace(g, top)
        const ys = [...top.slice(1).map(u => Y(u!)), Y(S(top[0]!))]
        ys.forEach((y, j) => { const k = knobs[j]; g.fillStyle = ink('--panel'); g.strokeStyle = ink('--up'); g.lineWidth = 2; g.beginPath(); g.arc(X(j), y, 4.5, 0, 7); g.fill(); g.stroke(); const t = k ? said(k.integer ? Math.round(k.low + top![j + 1]! * (k.high - k.low)) : k.low + top![j + 1]! * (k.high - k.low), k.integer) : num(top![0]), W = g.measureText(t).width + 10, x = j === axes - 1 ? X(j) - W - 9 : X(j) + 9; g.fillStyle = ink('--up'); g.beginPath(); g.roundRect(x, y - 9, W, 18, 2); g.fill(); g.fillStyle = ink('--on'); g.fillText(t, x + W / 2, y + .5) })
        if (!still()) for (let k = 0; k < 5; k++) { const f = (ms / 2600 + k / 5) % 1 * (axes - 1), i = Math.min(axes - 2, Math.floor(f)), q = f - i, e = q * q * (3 - 2 * q); g.fillStyle = ink('--up'); g.globalAlpha = .9 * Math.sin(Math.PI * f / (axes - 1)); g.beginPath(); g.arc(X(f), ys[i] + (ys[i + 1] - ys[i]) * e, 3, 0, 7); g.fill() } g.globalAlpha = 1 }
      if (!points.length) { g.fillStyle = ink('--soft'); g.fillText(tr('Premier backtest…'), w / 2, h / 2) }
    })
  }, [])
  return <div className="arena"><canvas ref={el} role="img" aria-label={tr('Réglages essayés et leur score')} /></div>
}

/** Every trial as a dot, the best so far as a staircase. */
function Climb({ box, at, budget, before }: { box: Feed; at: At; budget: number; before?: number }) {
  const el = useRef<HTMLCanvasElement>(null), given = useRef({ budget, before }); given.current = { budget, before }
  useEffect(() => { let low = 0, high = 1
    return loop(() => { const { g, w, h } = fit(el.current!); if (!w || !h) return
      const { points } = box.current, { budget, before } = given.current, n = Math.min(points.length, Math.floor(at.current)), v = points.slice(0, n), [a, b] = range(v), R = 40, W = w - R
      const lo = Math.min(a, before ?? a), hi = Math.max(b, before ?? b), pad = (hi - lo) * .12 || .5; low += (lo - pad - low) * .12; high += (hi + pad - high) * .12
      const X = (i: number) => 8 + (i + 1) / Math.max(budget, points.length) * (W - 16), Y = (s: number) => 6 + (high - Math.max(low, s)) / (high - low || 1) * (h - 12)
      g.clearRect(0, 0, w, h); g.font = `11.5px ${ink('--num')}`; g.textBaseline = 'middle'; g.lineWidth = 1
      for (const t of nice(low, high, 4)) { g.strokeStyle = ink('--grid'); g.beginPath(); g.moveTo(0, Y(t)); g.lineTo(W, Y(t)); g.stroke(); g.fillStyle = ink('--soft'); g.fillText(String(+t.toFixed(2)), W + 6, Y(t)) }
      if (before != null) { g.strokeStyle = ink('--bench'); g.setLineDash([5, 4]); g.beginPath(); g.moveTo(0, Y(before)); g.lineTo(W, Y(before)); g.stroke(); g.setLineDash([]) }
      let best = -Infinity; const steps: [number, number][] = [], r = n > 600 ? 1.6 : 2.5
      v.forEach((p, i) => { if (p[0] == null) return; const age = at.current - i; g.globalAlpha = age < 6 ? 1 : .38; g.fillStyle = ink('--series'); g.beginPath(); g.arc(X(i), Y(p[0]), age < 6 ? r + 2 : r, 0, 7); g.fill(); if (p[0] > best) { best = p[0]; steps.push([i, best]) } }); g.globalAlpha = 1
      if (steps.length) { g.strokeStyle = ink('--up'); g.lineWidth = 2.2; g.beginPath(); steps.forEach(([i, s], k) => { if (k) g.lineTo(X(i), Y(steps[k - 1][1])); g.lineTo(X(i), Y(s)) }); g.lineTo(X(n - 1), Y(best)); g.stroke(); const [i, s] = steps.at(-1)!, age = (at.current - i) / 14; g.fillStyle = ink('--up'); g.beginPath(); g.arc(X(i), Y(s), 4, 0, 7); g.fill(); if (age < 1) { g.globalAlpha = 1 - age; g.beginPath(); g.arc(X(i), Y(s), 4 + age * 18, 0, 7); g.stroke(); g.globalAlpha = 1 } }
    }) }, [])
  return <div className="arena"><canvas ref={el} role="img" aria-label={tr('Score de chaque essai')} /></div>
}

/** The account of the best setting so far takes over from the one before it. */
function Morph({ box, at }: { box: Feed; at: At }) {
  const el = useRef<HTMLCanvasElement>(null)
  useEffect(() => { let now: number[] = [], low = .9, high = 1.1
    return loop(() => { const { g, w, h } = fit(el.current!); if (!w || !h) return
      const all = box.current.paths, first = all.find(p => p.n === 0)?.line, goal = all.filter(p => p.n > 0 && p.n <= at.current).at(-1)?.line ?? first; g.clearRect(0, 0, w, h); if (!first || !goal) return
      if (now.length !== goal.length) now = [...first.slice(0, goal.length)]
      now = goal.map((v, i) => (now[i] ?? v) + (v - (now[i] ?? v)) * (still() ? 1 : .11))
      const v = [...first, ...goal]; low += (Math.min(...v) - low) * .11; high += (Math.max(...v) - high) * .11
      const R = 58, W = w - R, pad = (high - low) * .08 || .01, X = (i: number, n: number) => i / (n - 1) * W, Y = (s: number) => 5 + (high + pad - s) / (high - low + 2 * pad) * (h - 10)
      g.font = `11.5px ${ink('--num')}`; g.textBaseline = 'middle'; for (const t of nice(low, high, 4)) { g.lineWidth = 1; g.strokeStyle = ink('--grid'); g.beginPath(); g.moveTo(0, Y(t)); g.lineTo(W, Y(t)); g.stroke(); g.fillStyle = ink('--soft'); g.fillText(brief((t - 1) * 100) + '%', W + 6, Y(t)) }
      g.beginPath(); now.forEach((s, i) => g.lineTo(X(i, now.length), Y(s))); for (let i = first.length - 1; i >= 0; i--) g.lineTo(X(i, first.length), Y(first[i])); g.fillStyle = ink('--up') + '22'; g.fill()
      g.lineJoin = 'round'; for (const [l, c, k] of [[first, '--bench', 1.5], [now, '--up', 2.2]] as const) { g.beginPath(); l.forEach((s, i) => g.lineTo(X(i, l.length), Y(s))); g.strokeStyle = ink(c); g.lineWidth = k; g.stroke() }
    }) }, [])
  return <div className="arena"><canvas ref={el} role="img" aria-label={tr('Capital avant et après')} /></div>
}

/** The score as a landscape. Each corner is a measured backtest; it turns slowly and follows the hand. */
export function Surface({ r }: { r: Relief }) {
  const el = useRef<HTMLCanvasElement>(null), turn = useRef({ a: .7, tilt: .62, drag: false, x: 0, y: 0, idle: 0 }), mouse = useRef<{ x: number; y: number } | null>(null), [tip, setTip] = useState<{ x: number; y: number; text: string[] }>()
  useEffect(() => {
    const flat = r.grid.flat().filter((v): v is number => v != null), lo = Math.min(...flat), hi = Math.max(...flat), I = r.grid.length, J = r.grid[0].length; let last = 0, told = ''
    const place = (axis: number[], v: number) => { if (v <= axis[0]) return 0; for (let i = 1; i < axis.length; i++) if (v <= axis[i]) return i - 1 + (v - axis[i - 1]) / (axis[i] - axis[i - 1]); return axis.length - 1 }
    return loop(ms => {
      const { g, w, h } = fit(el.current!), t = turn.current; if (!w || !h || !flat.length) return
      if (!t.drag && !still() && ms > t.idle) t.a += (ms - last) * .00011; last = ms
      const rise = still() ? 1 : ease(ms / 1500), size = Math.min(w / 1.55, h / 1.12), ca = Math.cos(t.a), sa = Math.sin(t.a), H = .46
      const Z = (v: number | null) => v == null ? 0 : ((v - lo) / (hi - lo || 1)) * H * rise
      const P = (i: number, j: number, z: number) => { const x = i / (I - 1) - .5, y = j / (J - 1) - .5, a = x * ca - y * sa, b = x * sa + y * ca; return [w / 2 + a * size, h * .6 + b * size * t.tilt - z * size * .9, b] as const }
      const at = (i: number, j: number) => { const a = Math.min(I - 2, Math.floor(i)), b = Math.min(J - 2, Math.floor(j)), u = i - a, v = j - b, q = (x: number, y: number) => Z(r.grid[x][y]); return q(a, b) * (1 - u) * (1 - v) + q(a + 1, b) * u * (1 - v) + q(a, b + 1) * (1 - u) * v + q(a + 1, b + 1) * u * v }
      g.clearRect(0, 0, w, h); g.lineJoin = 'round'
      // The ground, with its grid.
      g.strokeStyle = ink('--line'); g.lineWidth = 1; for (let k = 0; k <= 4; k++) for (const [p, q] of [[P(k / 4 * (I - 1), 0, 0), P(k / 4 * (I - 1), J - 1, 0)], [P(0, k / 4 * (J - 1), 0), P(I - 1, k / 4 * (J - 1), 0)]]) { g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke() }
      const tiles: { z: number; pts: (readonly [number, number, number])[]; v: number | null; light: number }[] = [], v3 = (i: number, j: number) => r.grid[i][j]
      for (let i = 0; i < I - 1; i++) for (let j = 0; j < J - 1; j++) { const c = [v3(i, j), v3(i + 1, j), v3(i + 1, j + 1), v3(i, j + 1)], pts = [P(i, j, Z(c[0])), P(i + 1, j, Z(c[1])), P(i + 1, j + 1, Z(c[2])), P(i, j + 1, Z(c[3]))], ok = c.filter((x): x is number => x != null); tiles.push({ z: pts.reduce((s, p) => s + p[2], 0), pts, v: ok.length ? ok.reduce((a, b) => a + b, 0) / ok.length : null, light: (Z(c[1]) + Z(c[2]) - Z(c[0]) - Z(c[3])) * 1.6 - (Z(c[2]) + Z(c[3]) - Z(c[0]) - Z(c[1])) * .9 }) }
      const cold = ink('--raised'), mid = ink('--series'), deep = ink('--lineB'), hot = ink('--up')
      for (const q of tiles.sort((a, b) => a.z - b.z)) { const u = q.v == null ? 0 : (q.v - lo) / (hi - lo || 1), base = q.v == null ? ink('--grid') : u < .55 ? mix(cold, mid, u / .55) : u < .85 ? mix(mid, deep, (u - .55) / .3) : mix(deep, hot, (u - .85) / .15); g.beginPath(); q.pts.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])); g.closePath(); g.fillStyle = base; g.fill(); g.fillStyle = q.light > 0 ? `rgba(255,255,255,${Math.min(.34, q.light)})` : `rgba(9,20,44,${Math.min(.3, -q.light)})`; g.fill(); g.strokeStyle = 'rgba(255,255,255,.5)'; g.lineWidth = .7; g.stroke() }
      g.font = `12px ${ink('--num')}`; g.textBaseline = 'middle'
      const pin = (i: number, j: number, name: string, col: string, up: number) => { const z = at(i, j), p = P(i, j, z), y = p[1] - up * rise; g.strokeStyle = col; g.lineWidth = 1.6; g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(p[0], y); g.stroke(); g.fillStyle = col; g.beginPath(); g.arc(p[0], p[1], 3.6, 0, 7); g.fill(); const W = g.measureText(name).width + 14, x = Math.min(w - W - 4, Math.max(4, p[0] - W / 2)); g.beginPath(); g.roundRect(x, y - 20, W, 20, 2); g.fill(); g.fillStyle = ink('--on'); g.textAlign = 'center'; g.fillText(name, x + W / 2, y - 9.5) }
      pin(place(r.axes[0], r.before[0]), place(r.axes[1], r.before[1]), tr('Départ'), ink('--mid'), 18); pin(r.at[0], r.at[1], `${tr('Trouvé')} ${num(r.grid[r.at[0]][r.at[1]])}`, ink('--up'), 48)
      // Names of the two axes, on the edges nearest to the eye.
      const side = (name: string, a: readonly [number, number, number], b: readonly [number, number, number]) => { const x = (a[0] + b[0]) / 2, y = (a[1] + b[1]) / 2, dx = x - w / 2, dy = y - h * .6, l = Math.hypot(dx, dy) || 1, W = g.measureText(name).width / 2; g.fillStyle = ink('--mid'); g.textAlign = 'center'; g.fillText(name, Math.min(w - W - 6, Math.max(W + 6, x + dx / l * 30)), Math.min(h - 9, y + dy / l * 20)) }
      const e = [[P(0, 0, 0), P(I - 1, 0, 0)], [P(0, J - 1, 0), P(I - 1, J - 1, 0)]].sort((a, b) => b[0][2] + b[1][2] - a[0][2] - a[1][2])[0], f = [[P(0, 0, 0), P(0, J - 1, 0)], [P(I - 1, 0, 0), P(I - 1, J - 1, 0)]].sort((a, b) => b[0][2] + b[1][2] - a[0][2] - a[1][2])[0]
      side((setting(r.labels[0])), e[0], e[1]); side((setting(r.labels[1])), f[0], f[1])
      const m = mouse.current; let near: [number, number] | undefined, best = 260
      if (m && !t.drag) for (let i = 0; i < I; i++) for (let j = 0; j < J; j++) { const p = P(i, j, Z(r.grid[i][j])), k = (p[0] - m.x) ** 2 + (p[1] - m.y) ** 2 - p[2] * 60; if (k < best) { best = k; near = [i, j] } }
      if (near) { const p = P(near[0], near[1], Z(r.grid[near[0]][near[1]])); g.fillStyle = ink('--panel'); g.strokeStyle = ink('--strong'); g.lineWidth = 2; g.beginPath(); g.arc(p[0], p[1], 4.5, 0, 7); g.fill(); g.stroke() }
      const say = near ? near.join() : ''; if (say !== told) { told = say; setTip(near && m ? { x: m.x, y: m.y, text: [`${(setting(r.labels[0]))} = ${num(r.axes[0][near[0]], Number.isInteger(r.axes[0][near[0]]) ? 0 : 2)}`, `${(setting(r.labels[1]))} = ${num(r.axes[1][near[1]], Number.isInteger(r.axes[1][near[1]]) ? 0 : 2)}`, `Sharpe ${r.grid[near[0]][near[1]] == null ? tr('trop peu de trades') : num(r.grid[near[0]][near[1]])}`] } : undefined) }
    })
  }, [r])
  const spot = (e: React.PointerEvent) => { const b = e.currentTarget.getBoundingClientRect(); return { x: e.clientX - b.left, y: e.clientY - b.top } }
  return <div className="arena relief" onPointerDown={e => { const t = turn.current; t.drag = true; t.x = e.clientX; t.y = e.clientY; e.currentTarget.setPointerCapture(e.pointerId) }} onPointerUp={() => { turn.current.drag = false; turn.current.idle = 1e12 }} onPointerLeave={() => { mouse.current = null }}
    onPointerMove={e => { const t = turn.current; mouse.current = spot(e); if (!t.drag) return; t.a -= (e.clientX - t.x) * .008; t.tilt = Math.min(.95, Math.max(.25, t.tilt + (e.clientY - t.y) * .004)); t.x = e.clientX; t.y = e.clientY }}>
    <canvas ref={el} role="img" aria-label={tr('Relief du score autour du réglage trouvé')} />{tip && <div className="bt-tip" style={{ left: tip.x + 14, top: Math.max(4, tip.y - 60) }}>{tip.text.map(x => <div key={x}>{x}</div>)}</div>}</div>
}
