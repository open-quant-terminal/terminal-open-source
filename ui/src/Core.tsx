import { useEffect, useRef, useState } from 'react'
import { Sketch, type Kind } from './Sketch'

export type Tone = 'up' | 'down' | 'warn' | 'rise' | 'fall' | ''
export type Node = { name: string; note?: string; value?: string; side?: string; tone?: Tone; /** From -1 to 1, drawn from the middle of the box. */ bar?: number; off?: boolean; title?: string; pick?: () => void }

/** Factors around a ring: what each part says, and what they say together. An arc of the ring takes the colour of the factor it faces. */
export function Core({ small, big, note, tone = '', nodes }: { small: string; big: string; note?: string; tone?: Tone; nodes: Node[] }) {
  const box = useRef<HTMLDivElement>(null), [[w, h], size] = useState([0, 0])
  useEffect(() => { const o = new ResizeObserver(([e]) => size([e.contentRect.width, e.contentRect.height])); o.observe(box.current!); return () => o.disconnect() }, [])
  const half = Math.ceil(nodes.length / 2), sides = [nodes.slice(0, half), nodes.slice(half)], cx = w / 2, cy = h / 2
  const most = Math.max(...sides.map(s => s.length), 1), high = Math.min(52, (h - 12) / most - 5), wide = Math.min(228, w * .33), r = Math.max(50, Math.min(h * .37, w / 2 - wide - 26, 136))
  const spots = sides.flatMap((s, k) => s.map((n, i) => {
    const gap = Math.min((h - 12) / s.length, high + 42), y = cy + (i - (s.length - 1) / 2) * gap, t = s.length > 1 ? (i / (s.length - 1) - .5) * 2 : 0
    const bend = Math.max(0, cx - r - wide - 22) * Math.min(1, .22 + .62 * t * t), x = k ? w - wide - 6 - bend : 6 + bend, a = t * 1.12
    const px = cx + (k ? 1 : -1) * r * Math.cos(a), py = cy + r * Math.sin(a), from = k ? x : x + wide, mid = (from + px) / 2
    const span = 1.9 / Math.max(3, s.length) * .5, p = (q: number) => `${cx + (k ? 1 : -1) * r * Math.cos(q)} ${cy + r * Math.sin(q)}`
    return { n, x, y: y - high / 2, line: `M${from} ${y}C${mid} ${y} ${mid} ${py} ${px} ${py}`, arc: `M${p(a - span)}A${r} ${r} 0 0 ${k ? 1 : 0} ${p(a + span)}` }
  }))
  return <div className="core" ref={box}>{w > 0 && <><svg aria-hidden="true">{spots.map(({ n, line }) => <path key={n.name} className={'wire' + (n.off ? ' none' : '')} d={line} />)}<circle className="ring" cx={cx} cy={cy} r={r} />{spots.map(({ n, arc }) => n.tone && !n.off ? <path key={n.name} className={'arc ' + n.tone} d={arc} /> : null)}</svg>
    <div className={'core-mid ' + tone} style={{ maxWidth: r * 1.75 }}><small>{small}</small><b style={{ fontSize: Math.max(13, Math.min(big.length > 9 ? 24 : 30, r * 3 / big.length)) }}>{big}</b>{note && <span>{note}</span>}</div>
    {spots.map(({ n, x, y }) => { const Tag = n.pick ? 'button' : 'div', b = Math.max(-1, Math.min(1, n.bar ?? 0)); return <Tag key={n.name} title={n.title} onClick={n.pick} className={'node' + (n.off ? ' off' : '')} style={{ left: x, top: y, width: wide, height: high }}><b>{n.name}</b><em className={n.tone}>{n.value}</em>{high > 34 && <><span>{n.note}</span><small>{n.side}</small></>}{n.bar != null && <i className={n.tone} style={{ left: `${50 + Math.min(0, b) * 50}%`, width: `${Math.max(1, Math.abs(b) * 50)}%` }} />}</Tag> })}</>}</div>
}

/** A share, drawn as a ring. */
export function Dial({ value, big, small, tone = '', size = 108 }: { value: number; big: string; small?: string; tone?: Tone; size?: number }) {
  const r = size / 2 - 6, c = 2 * Math.PI * r
  return <div className="dial" style={{ width: size, height: size }}><svg width={size} height={size} aria-hidden="true"><circle cx={size / 2} cy={size / 2} r={r} strokeWidth="10" /><circle className="val" cx={size / 2} cy={size / 2} r={r} strokeWidth="10" style={{ stroke: `var(--${tone || 'accent'})` }} strokeDasharray={c} strokeDashoffset={c * (1 - Math.max(0, Math.min(1, value)))} /></svg><div><b>{big}</b>{small && <small>{small}</small>}</div></div>
}

export const Steps = ({ list, at }: { list: string[]; at: number }) => <ol className="line-steps">{list.map((s, i) => <li key={s} className={i < at ? 'ok' : i === at ? 'now' : ''}><i>{i < at ? '✓' : i + 1}</i><span>{s}</span></li>)}</ol>

export type Stop = { name: string; what: string; detail?: string[]; tone?: 'main' | 'shut'; pic?: Kind }
/** How something works, station after station. */
export const Path = ({ list }: { list: Stop[] }) => <ol className="stations">{list.map((s, i) => <li key={s.name} className={s.tone ?? ''}><header><i>{i + 1}</i><b>{s.name}</b></header>{s.pic && <Sketch kind={s.pic} />}<p>{s.what}</p>{s.detail && <ul>{s.detail.map(d => <li key={d}>{d}</li>)}</ul>}</li>)}</ol>
