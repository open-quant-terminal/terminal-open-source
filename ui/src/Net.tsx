import { useEffect, useRef, useState } from 'react'
import type { Node, Tone } from './Core'
import { ink, lookNow } from './design'
import { still } from './fx'

/** One input of the network. `share`: how strong its signal is, 0 to 1. `run`: being worked on right now. */
export type Input = Node & { share?: number; run?: boolean }

// Everything lies on one plane. The disc is written as (distance from the centre, angle): its rings sway a little, each at its own pace.
const SHOW = `uniform vec2 room; uniform float time; uniform float radius;
vec2 put(vec4 p){ if(p.w<.5) return vec2(p.x,p.y+1.6*sin(time*.7+p.x*.021+p.y*.013)); float a=p.y+.085*sin(time*.32+p.x*5.2), r=radius*p.x*(1.+.014*sin(time*.9-p.x*7.+3.*p.y)); return vec2(cos(a),sin(a))*r; }
vec4 screen(vec2 v){ return vec4(v.x/room.x*2.,v.y/room.y*2.,0.,1.); }`
const LINK = `#version 300 es
in vec2 corner; in vec4 a,b,ca,cb; in vec3 beat; uniform float px,wide,grow; ${SHOW} out vec4 hue; out float along; out float side; out float len; flat out vec3 k; out float depth;
void main(){ vec2 u=put(a),v=put(b),d=v-u; float l=max(length(d),.01); vec2 n=vec2(-d.y,d.x)/l; float w=wide+1.;
 gl_Position=screen(mix(u,v,corner.x)+n*corner.y*w); hue=mix(ca,cb,corner.x); along=corner.x; side=corner.y*w; len=l; k=beat; depth=a.w>.5?smoothstep(.36,1.,mix(a.x,b.x,corner.x)):.75; hue.a*=smoothstep(k.z,k.z+.25,grow*1.25); }`
const LINK_INK = `#version 300 es
precision highp float; in vec4 hue; in float along,side,len,depth; flat in vec3 k; uniform float time,wide,dark; out vec4 o;
void main(){ float body=1.-smoothstep(wide*.5-.3,wide*.5+.7,abs(side)); float at=fract(time*k.y+k.x)*1.5-.25, d=(at-along)*len; float tail=d>0.?exp(-d*.055):exp(d*.5); float halo=exp(-side*side*.55);
 float base=.17*(.25+.75*depth), hot=tail*(.35+.65*depth); float a=hue.a*(body*base+halo*hot*.95); vec3 c=mix(hue.rgb,dark>.5?vec3(1.):hue.rgb*.8,tail*.45); o=vec4(c*a,a); }`
const CELL = `#version 300 es
in vec4 a,ca; in vec3 beat; uniform float px,grow; ${SHOW} out vec4 hue; out float lit;
void main(){ float depth=a.w>.5?smoothstep(.3,1.,a.x):.8; gl_Position=screen(put(a)); lit=pow(.5+.5*sin(time*beat.y*6.2832+beat.x*40.),14.); hue=ca; hue.a*=(.3+.7*depth)*smoothstep(beat.z,beat.z+.2,grow*1.25);
 gl_PointSize=px*(a.w>.5?mix(5.,8.5,depth):9.)*(1.+.6*lit); }`
const CELL_INK = `#version 300 es
precision highp float; in vec4 hue; in float lit; uniform float dark; out vec4 o;
void main(){ float r=length(gl_PointCoord-.5)*2.; float dot=1.-smoothstep(.24,.36,r), halo=pow(max(0.,1.-r),2.4)*(.35+.9*lit); float a=hue.a*min(1.,dot+halo*.8); if(a<.004) discard; vec3 c=mix(hue.rgb,dark>.5?vec3(1.):hue.rgb*.7,dot*(.25+.6*lit)); o=vec4(c*a,a); }`

type Cell = { p: [number, number, number, number]; from: number; late: number }
type Shape = { cells: Cell[]; links: [number, number][] }

/** Rings of the disc: distance from the centre, number of neurons. */
const RINGS = [[.45, 26], [.54, 32], [.63, 40], [.72, 48], [.81, 56], [.9, 64], [1, 72]] as const

/** The network itself, on one plane: one entry per card, columns that narrow towards the centre, then rings where everything meets. Each card feeds its own slice of the rings, so its colour can be followed to the middle. */
function wire(inputs: { x: number; y: number }[], R: number): Shape {
  let seed = 11; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647
  const cells: Cell[] = [], links: [number, number][] = [], add = (p: Cell['p'], from: number, late: number) => cells.push({ p, from, late }) - 1, tall = Math.max(R * .8, ...inputs.map(p => Math.abs(p.y)))
  const last = [] as number[]
  for (const s of [-1, 1]) {
    const mine = inputs.map((p, i) => ({ ...p, i })).filter(p => Math.sign(p.x) === s); if (!mine.length) continue
    const x0 = Math.abs(mine[0].x), room = x0 - R * 1.13, columns = room > 190 ? 5 : room > 120 ? 4 : room > 60 ? 3 : 2, n = Math.max(14, mine.length * 4)
    let before = mine.map(p => add([p.x, p.y, 0, 0], p.i, 0))
    for (let l = 1; l <= columns; l++) {
      const u = l / columns, ease = u * u * (3 - 2 * u)
      const now = Array.from({ length: n }, (_, k) => {
        const t = 1 - (k + .5) / n * 2, a = t * .92, arc = l === columns, y = arc ? Math.sin(a) * R * 1.13 : t * (tall * 1.02 + (R * .9 - tall) * ease)
        return add([s * (arc ? Math.cos(a) * R * 1.13 : x0 - (room + R * .3) * u * .93), y, 0, 0], mine[Math.min(mine.length - 1, Math.floor(k / n * mine.length))].i, .11 * l)
      })
      const order = [...before].sort((p, q) => cells[q].p[1] - cells[p].p[1])
      now.forEach((c, k) => { const near = l === 1 ? order.map((b, j) => [Math.abs(j - k / n * order.length + .5), b]).sort((p, q) => p[0] - q[0]).slice(0, 3).map(p => p[1]) : [-2, -1, 0, 1, 2].map(d => order[k + d]).filter(b => b != null); near.forEach(b => links.push([b, c])) })
      before = now
    }
    last.push(...before)
  }
  const owner = (a: number) => { const x = Math.cos(a), y = Math.sin(a); let best = 0, d = 1e9; inputs.forEach((p, i) => { const l = Math.hypot(p.x, p.y * 1.6) || 1, e = 1 - (p.x * x + p.y * 1.6 * y) / l; if (e < d) { d = e; best = i } }); return best }
  const rings = RINGS.map(([r, n], k) => Array.from({ length: n }, (_, i) => { const a = (i + (k % 2) / 2) / n * 2 * Math.PI; return add([r, a, 0, 1], owner(a + (rnd() - .5) * (1.05 - r) * 2.6), .55 + (1 - r) * .7) }))
  const turn = (a: number, b: number) => Math.abs(((a - b) % (2 * Math.PI) + 3 * Math.PI) % (2 * Math.PI) - Math.PI), close = (list: number[], a: number, n: number) => [...list].sort((p, q) => turn(cells[p].p[1], a) - turn(cells[q].p[1], a)).slice(0, n)
  rings.forEach((ring, k) => ring.forEach((c, i) => { const a = cells[c].p[1]; if (k) close(rings[k - 1], a, 3).forEach(b => links.push([c, b])); if (k === rings.length - 1 || !k) links.push([c, ring[(i + 1) % ring.length]]); if (k > 1 && rnd() < .3) links.push([c, close(rings[k - 2], a + (rnd() - .5) * .5, 1)[0]]) }))
  for (const c of last) { const [x, y] = cells[c].p; close(rings.at(-1)!, Math.atan2(y, x), 2).forEach(b => links.push([c, b])) }
  return { cells, links }
}

function compile(gl: WebGL2RenderingContext, vs: string, fs: string) {
  const p = gl.createProgram()!
  for (const [kind, text] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as const) { const s = gl.createShader(kind)!; gl.shaderSource(s, text); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? ''); gl.attachShader(p, s); gl.deleteShader(s) }
  gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) ?? '')
  const spots: Record<string, WebGLUniformLocation | null> = {}
  return { p, u: (n: string) => n in spots ? spots[n] : spots[n] = gl.getUniformLocation(p, n) }
}
const rgb = (name: string) => { const n = parseInt(ink(name).slice(1, 7), 16); return [(n >> 16) / 255, (n >> 8 & 255) / 255, (n & 255) / 255] as const }

/** Everything measured enters by its own card and travels to the centre, where the answer is. The colour of a neuron is the one of the card it listens to: the centre shows the mix. */
export function Net({ small, big, note, tone = '', nodes, busy }: { small: string; big: string; note?: string; tone?: Tone; nodes: Input[]; busy?: boolean }) {
  const box = useRef<HTMLDivElement>(null), cv = useRef<HTMLCanvasElement>(null), [[w, h], size] = useState([0, 0]), [flat, setFlat] = useState(false), [over, setOver] = useState(-1)
  useEffect(() => { const o = new ResizeObserver(([e]) => size([Math.round(e.contentRect.width), Math.round(e.contentRect.height)])); o.observe(box.current!); return () => o.disconnect() }, [])
  const thin = w < 600, half = Math.ceil(nodes.length / 2), wide = Math.min(206, w * .23), inset = Math.max(14, Math.min(72, w * .05)), high = Math.min(50, (h - 28) / Math.max(half, 1) - 7), H = thin ? 300 : h
  const spots = nodes.map((n, i) => { const right = i >= half, k = right ? i - half : i, count = right ? nodes.length - half : half, gap = Math.min((h - 26) / count, high + 48); return { n, right, x: right ? w - wide - inset : inset, y: h / 2 + (k - (count - 1) / 2) * gap } })
  const now = useRef({ nodes, busy, tone, over }); now.current = { nodes, busy, tone, over }
  const kept = useRef({ hue: [] as number[], grow: .3, last: 0, time: 0 }), place = JSON.stringify(spots.map(s => [s.x, s.y]))
  useEffect(() => {
    const el = cv.current!; if (!w || !H) return
    const gl = el.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: true }); if (!gl) { setFlat(true); return }
    let link: ReturnType<typeof compile>, cell: ReturnType<typeof compile>; try { link = compile(gl, LINK, LINK_INK); cell = compile(gl, CELL, CELL_INK) } catch { setFlat(true); return }
    const k = Math.min(2, devicePixelRatio || 1), s = kept.current, calm = still(), free = w / 2 - inset - wide, R = thin ? Math.min(H * .4, w * .36) : Math.max(60, Math.min(H * .44, free * .56, 250)); el.width = w * k; el.height = H * k
    const { cells, links } = wire(thin ? [] : spots.map(p => ({ x: (p.right ? p.x - 20 : p.x + wide + 20) - w / 2, y: h / 2 - p.y })), R), n = Math.max(1, nodes.length)
    if (thin) cells.forEach(c => { c.from = Math.floor(((c.p[1] / 2 / Math.PI) % 1 + 1) % 1 * n) })
    // What never moves is sent once; the colours follow the results.
    const N = cells.length, L = links.length, made: WebGLBuffer[] = [], load = (data: Float32Array, use: number = gl.STATIC_DRAW) => { const b = gl.createBuffer()!; made.push(b); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, use); return b }
    let seed = 5; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647
    const beats = cells.map(c => [rnd(), .05 + .12 * rnd(), c.late * .8]), rhythm = links.map(([a, b]) => { const flatOf = ([x, y, , on]: Cell['p']) => on ? [Math.cos(y) * x * R, Math.sin(y) * x * R] : [x, y], p = flatOf(cells[a].p), q = flatOf(cells[b].p), core = cells[a].p[3] > 0, l = Math.hypot(p[0] - q[0], p[1] - q[1]); return [rnd(), (core ? 9 : 24) / Math.max(30, l) * (.6 + .8 * rnd()), Math.max(cells[a].late, cells[b].late) * .8] })
    const attach = (p: WebGLProgram, list: [string, WebGLBuffer, number, number, number, number][]) => { const o = gl.createVertexArray()!; gl.bindVertexArray(o); for (const [name, b, count, stride, off, each] of list) { const i = gl.getAttribLocation(p, name); if (i < 0) continue; gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, count, gl.FLOAT, false, stride * 4, off * 4); gl.vertexAttribDivisor(i, each) } return o }
    const ends = load(new Float32Array(links.flatMap(([a, b]) => [...cells[a].p, ...cells[b].p]))), tints = new Float32Array(L * 8), inks = new Float32Array(N * 4), linkInk = load(tints, gl.DYNAMIC_DRAW), cellInk = load(inks, gl.DYNAMIC_DRAW)
    const lv = attach(link.p, [['corner', load(new Float32Array([0, -1, 0, 1, 1, -1, 1, 1])), 2, 2, 0, 0], ['a', ends, 4, 8, 0, 1], ['b', ends, 4, 8, 4, 1], ['ca', linkInk, 4, 8, 0, 1], ['cb', linkInk, 4, 8, 4, 1], ['beat', load(new Float32Array(rhythm.flat())), 3, 3, 0, 1]])
    const nv = attach(cell.p, [['a', load(new Float32Array(cells.flatMap(c => c.p))), 4, 4, 0, 0], ['ca', cellInk, 4, 4, 0, 0], ['beat', load(new Float32Array(beats.flat())), 3, 3, 0, 0]])
    let id = 0
    const draw = (ms: number) => {
      const q = now.current, dt = s.last ? Math.min(.05, (ms - s.last) / 1000) : .016, go = calm ? 1 : 1 - Math.exp(-dt * 3.4), dark = lookNow().theme === 'dark'; const gone = s.last ? Math.min(.4, (ms - s.last) / 1000) : .016; s.last = ms
      s.time += calm ? 0 : dt * (q.busy ? 2.1 : 1); s.grow = calm ? 1 : Math.min(1, s.grow + gone / 1.2)
      const rest = rgb('--mid'), aim = q.nodes.map((x, i) => { const on = !!x.tone && !x.off, c = x.run ? rgb('--strong') : on ? rgb(`--${x.tone}`) : rest, force = x.run ? 1 : on ? .45 + .55 * Math.min(1, x.share ?? 1) : .3; return [...c, force * (q.over < 0 ? 1 : q.over === i ? 1.35 : .22)] })
      if (s.hue.length !== n * 4) s.hue = aim.flatMap(a => [...a]); else aim.forEach((a, i) => a.forEach((v, j) => { s.hue[i * 4 + j] += (v - s.hue[i * 4 + j]) * go }))
      cells.forEach((c, i) => { for (let j = 0; j < 4; j++) inks[i * 4 + j] = s.hue[c.from * 4 + j] ?? rest[j] ?? .4 })
      links.forEach(([a, b], i) => { for (let j = 0; j < 4; j++) { tints[i * 8 + j] = inks[a * 4 + j]; tints[i * 8 + 4 + j] = inks[b * 4 + j] } })
      gl.bindBuffer(gl.ARRAY_BUFFER, linkInk); gl.bufferSubData(gl.ARRAY_BUFFER, 0, tints); gl.bindBuffer(gl.ARRAY_BUFFER, cellInk); gl.bufferSubData(gl.ARRAY_BUFFER, 0, inks)
      gl.viewport(0, 0, el.width, el.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, dark ? gl.ONE : gl.ONE_MINUS_SRC_ALPHA)
      for (const p of [link, cell]) { gl.useProgram(p.p); gl.uniform2f(p.u('room'), w, H); gl.uniform1f(p.u('time'), s.time + 4); gl.uniform1f(p.u('radius'), R); gl.uniform1f(p.u('px'), k); gl.uniform1f(p.u('grow'), s.grow); gl.uniform1f(p.u('dark'), dark ? 1 : 0); gl.uniform1f(p.u('wide'), 1)
        if (p === link) { gl.bindVertexArray(lv); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, L) } else { gl.bindVertexArray(nv); gl.drawArrays(gl.POINTS, 0, N) } }
      if (!calm) id = requestAnimationFrame(draw)
    }
    if (calm) draw(16); else id = requestAnimationFrame(draw)
    return () => { cancelAnimationFrame(id); made.forEach(b => gl.deleteBuffer(b)); gl.deleteVertexArray(lv); gl.deleteVertexArray(nv); gl.deleteProgram(link.p); gl.deleteProgram(cell.p) }
  }, [w, H, nodes.length, place, still() && JSON.stringify([nodes.map(n => [n.tone, n.share, n.off]), tone, over])])
  return <div className={'net' + (thin ? ' thin' : '')} ref={box}>
    <canvas ref={cv} style={{ height: H || undefined }} role="img" aria-label={`${small} : ${big}`} />
    {!thin && w > 0 && !flat && <svg aria-hidden="true">{spots.map(({ n, right, x, y }, i) => <path key={n.name} className={`wire ${n.off ? 'none' : ''} ${n.tone ?? ''} ${over === i ? 'on' : ''}`} d={right ? `M${x} ${y}h-14` : `M${x + wide} ${y}h14`} />)}</svg>}
    <div className={'net-mid ' + tone} style={thin ? { top: H / 2 } : undefined}><small>{small}</small><b className={big.length > 9 ? 'long' : ''}>{big}</b>{note && <span>{note}</span>}</div>
    {w > 0 && <div className="net-nodes">{spots.map(({ n, right, x, y }, i) => { const Tag = n.pick ? 'button' : 'div'; return <Tag key={n.name} title={n.title} onClick={n.pick} onPointerEnter={() => setOver(i)} onPointerLeave={() => setOver(-1)} className={'net-node ' + (n.tone ?? '') + (right ? ' right' : '') + (n.off ? ' off' : '') + (n.run ? ' run' : '')} style={thin ? undefined : { left: x, top: y - high / 2, width: wide, height: high }}><b>{n.name}</b><em>{n.value}</em>{(thin || high > 33) && <><span>{n.note}</span><small>{n.side}</small></>}</Tag> })}</div>}</div>
}
