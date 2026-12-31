import { num } from './api'
import { ink } from './design'
import { tr } from './lang'
import { Plot, date, path } from './Plots'

const ZONES: [number, string, string][] = [[25, 'Peur extrême', '--down'], [45, 'Peur', '--down'], [56, 'Neutre', '--mid'], [76, 'Avidité', '--up'], [101, 'Avidité extrême', '--up']]
const zone = (v: number) => ZONES.find(z => v < z[0]) ?? ZONES[4]
/** Fear and greed: where it stands on the scale, where it stood before, then its road through the five zones. */
export function Mood({ values, time }: { values: (number | null)[]; time: (string | number)[] }) {
  const v = values.flatMap((x, i) => x == null ? [] : [{ x, t: typeof time[i] === 'number' ? date(time[i] as number) : String(time[i]).slice(0, 10) }]), now = v.at(-1), n = v.length
  if (!now || n < 2) return <div className="empty">Aucune donnée.</div>
  const [, word, tone] = zone(now.x), before: [string, number][] = [['Hier', 1], ['Il y a 7 jours', 7], ['Il y a 30 jours', 30]]
  const spot = (x: number, r: number) => { const a = Math.PI * (1 - x / 100); return `${(100 + r * Math.cos(a)).toFixed(1)} ${(100 - r * Math.sin(a)).toFixed(1)}` }, hue = (c: string) => `var(${c === '--mid' ? '--strong' : c})`
  return <div className="cz-mood"><div className="cz-mood-now">
      <svg viewBox="0 0 200 112" role="img" aria-label={`${num(now.x, 0)} / 100`}>{ZONES.map(([end, name, c], i) => { const a = (i ? ZONES[i - 1][0] : 0) + (i ? .8 : 0), z = Math.min(100, end) - (i < 4 ? .8 : 0); return <path key={name} d={`M${spot(a, 86)}A86 86 0 0 1 ${spot(z, 86)}`} fill="none" strokeWidth="14" stroke={`color-mix(in srgb, var(${c}) ${name === word ? 100 : 28}%, var(--panel))`}><title>{tr(name)}</title></path> })}
        <path d={`M${spot(now.x, 74)}L${spot(now.x, 98)}`} stroke="var(--panel)" strokeWidth="9" /><path d={`M${spot(now.x, 74)}L${spot(now.x, 98)}`} stroke="var(--strong)" strokeWidth="4" />
        <text x="100" y="84" textAnchor="middle" className="big">{num(now.x, 0)}</text><text x="100" y="105" textAnchor="middle" className="word" style={{ fill: hue(tone) }}>{tr(word)}</text></svg>
      <dl>{before.map(([l, k]) => { const p = v[n - 1 - k]; return <div key={l} title={p && tr(zone(p.x)[1])}><dt>{l}</dt><dd style={{ color: p ? hue(zone(p.x)[2]) : undefined }}>{p ? num(p.x, 0) : '–'}</dd></div> })}</dl></div>
    <div className="cz-mood-road"><Plot label="Peur et avidité" deps={[values]} read={(w, _, p) => { const q = v[Math.round(p.x / (w - 34) * (n - 1))]; return q ? [q.t, `${num(q.x, 0)}  ${tr(zone(q.x)[1])}`] : null }} draw={(g, w, h, p) => { const H = h - 20, W = w - 34, X = (i: number) => i / (n - 1) * W, Y = (x: number) => 6 + (100 - x) / 100 * (H - 12)
      for (const [a, b, c] of [[0, 25, '--down'], [76, 100, '--up']] as const) { g.globalAlpha = .13; g.fillStyle = ink(c); g.fillRect(0, Y(b), W, Y(a) - Y(b)) } g.globalAlpha = 1
      g.textBaseline = 'middle'; for (const x of [25, 50, 75]) { g.strokeStyle = ink('--grid'); g.beginPath(); g.moveTo(0, Y(x)); g.lineTo(W, Y(x)); g.stroke(); g.fillStyle = ink('--soft'); g.textAlign = 'left'; g.fillText(String(x), W + 8, Y(x)) }
      path(g, v.map(q => q.x), X, Y); g.strokeStyle = ink('--strong'); g.lineWidth = 1.6; g.stroke(); g.lineWidth = 1; g.fillStyle = ink('--strong'); g.beginPath(); g.arc(W, Y(now.x), 3.5, 0, 7); g.fill()
      g.fillStyle = ink('--soft'); for (const [q, a] of [[0, 'left'], [.5, 'center'], [1, 'right']] as const) { g.textAlign = a; g.fillText(v[Math.round(q * (n - 1))].t, q * W, h - 7) }
      if (p && p.x < W) { g.strokeStyle = ink('--edge'); g.beginPath(); g.moveTo(p.x, 0); g.lineTo(p.x, H); g.stroke() } }} /></div></div>
}
