import { useEffect, useMemo, useRef, useState } from 'react'
import { api, num } from './api'
import type { Level } from './Chart'
import { Empty } from './Kit'
import { tr } from './lang'

type Mark = { id: string; label: string; price: number; raw: number; away_pct: number; why: string }
type Strike = { strike: number; raw: number; call_gex: number; put_gex: number; net: number; oi: number }
export type Gex = { underlying: string; spot: number; asof: string; delay: string; source: string; bucket: string; buckets: { id: string; label: string; expiries: number }[]; levels: Mark[]; strikes: Strike[]; net: number; unit: string; flip: number | null; regime: { id: string; label: string; why: string }; move: { expiry: string; pct: number; price: number; iv: number } | null; put_call: number | null; assumption: string; conversion: { needed: boolean; say: string }; notes: string[] }

const INK: Record<string, string> = { call_wall: '--up', put_wall: '--down', flip: '--warn', max_pain: '--bench', move_up: '--series', move_down: '--series' }, FIRST = ['call_wall', 'put_wall', 'flip', 'max_pain']
const SHORT: Record<string, string> = { move_up: 'Attendu, haut', move_down: 'Attendu, bas', oi_1: 'Positions 1', oi_2: 'Positions 2', oi_3: 'Positions 3' }
const read = <T,>(k: string, v: T): T => { try { return JSON.parse(localStorage.getItem(k) ?? '') } catch { return v } }
const big = (v: number) => { const a = Math.abs(v), [d, u] = a >= 1e9 ? [1e9, 'Md'] : a >= 1e6 ? [1e6, 'M'] : a >= 1e3 ? [1e3, 'k'] : [1, '']; return `${num(v / d, a / d >= 100 ? 0 : 1)} ${tr(u)}$` }

/** Option levels of the market on screen: read when shown, then again every ten minutes. */
export function useGex(symbol: string) {
  const [on, setOn] = useState(() => read('gex-on', false)), [bucket, setBucket] = useState(() => read('gex-bucket', 'month')), [shown, setShown] = useState<string[]>(() => read('gex-levels', FIRST)), [r, setR] = useState<Gex>(), [bad, setBad] = useState(''), [busy, setBusy] = useState(false)
  useEffect(() => { for (const [k, v] of [['gex-on', on], ['gex-bucket', bucket], ['gex-levels', shown]] as const) localStorage.setItem(k, JSON.stringify(v)) }, [on, bucket, shown])
  useEffect(() => { setR(undefined); setBad('') }, [symbol])
  useEffect(() => {
    if (!on || !symbol) return
    let live = true
    const ask = () => { setBusy(true); api<Gex>(`/gex?symbol=${encodeURIComponent(symbol)}&bucket=${bucket}`).then(x => { if (live) { setR(x); setBad('') } }).catch(e => { if (live) { setR(undefined); setBad(e.message) } }).finally(() => live && setBusy(false)) }
    ask(); const t = setInterval(ask, 600000)
    return () => { live = false; clearInterval(t) }
  }, [on, symbol, bucket])
  const levels = useMemo<Level[]>(() => on && r ? r.levels.filter(l => shown.includes(l.id)).map(l => ({ price: l.price, color: INK[l.id] ?? '--soft', title: tr(l.label) })) : [], [on, r, shown])
  return { on, setOn, bucket, setBucket, shown, flip: (id: string) => setShown(shown.includes(id) ? shown.filter(x => x !== id) : [...shown, id]), r, bad, busy, levels }
}

/** Ladder of strikes, puts on the left and calls on the right, with the price in its place. */
export function Options({ g, price }: { g: ReturnType<typeof useGex>; price: number }) {
  const { r } = g, d = price > 1000 ? 0 : price > 10 ? 2 : 4
  const box = useRef<HTMLDivElement>(null), [room, setRoom] = useState(20)
  useEffect(() => { if (!box.current) return; const o = new ResizeObserver(e => setRoom(Math.max(8, Math.floor((e[0].contentRect.height - 20) / 12)))); o.observe(box.current); return () => o.disconnect() }, [!r])
  const rungs = useMemo(() => r ? [...r.strikes].sort((a, b) => Math.abs(a.strike - r.spot) - Math.abs(b.strike - r.spot)).slice(0, room).sort((a, b) => b.strike - a.strike) : [], [r, room])
  if (g.bad) return <div className="answer"><b>Pas de niveaux d'options ici</b><span>{g.bad}</span></div>
  if (!r) return <Empty>Lecture de la chaîne d'options…</Empty>
  const top = Math.max(1, ...rungs.map(s => Math.max(Math.abs(s.call_gex), Math.abs(s.put_gex)))), now = rungs.findIndex(s => s.strike < price), at = new Map(r.levels.filter(l => ['call_wall', 'put_wall', 'max_pain'].includes(l.id)).map(l => [l.raw, l]))
  return <div className="gex"><div className="gex-top"><b className={r.regime.id === 'positive' ? 'up' : r.regime.id === 'negative' ? 'down' : ''}>{r.regime.label}</b><span title={tr(r.unit)}>{big(r.net)}</span><p>{r.regime.why}</p></div>
    <nav className="seg" aria-label="Échéances">{r.buckets.map(b => <button key={b.id} aria-pressed={r.bucket === b.id} disabled={!b.expiries || g.busy} title={`${b.expiries} ${tr('échéances')}`} onClick={() => g.setBucket(b.id)}>{b.label}</button>)}</nav>
    <div className="rungs" ref={box}><header><span>puts</span><span>strike</span><span>calls</span></header>{rungs.map((s, i) => <div key={s.raw} className={(i === now ? 'now ' : '') + (at.has(s.raw) ? 'peak' : '')} title={`${tr('Strike')} ${num(s.raw, s.raw % 1 ? 2 : 0)} · calls ${big(s.call_gex)} · puts ${big(s.put_gex)}${at.has(s.raw) ? ` · ${tr(at.get(s.raw)!.label)}` : ''}`}>
      <i className="put"><u style={{ width: `${Math.abs(s.put_gex) / top * 100}%` }} /></i><b>{num(s.strike, d)}</b><i className="call"><u style={{ width: `${Math.abs(s.call_gex) / top * 100}%` }} /></i></div>)}</div>
    <ul className="gex-levels">{r.levels.map(l => <li key={l.id} title={tr(l.why)}><label className="check"><input type="checkbox" checked={g.shown.includes(l.id)} onChange={() => g.flip(l.id)} /><i style={{ background: `var(${INK[l.id] ?? '--soft'})` }} /><span>{SHORT[l.id] ?? l.label}</span></label><b>{num(l.price, d)}</b><span>{`${l.price >= price ? '+' : ''}${num((l.price / price - 1) * 100, 1)}%`}</span></li>)}</ul>
    <div className="gex-foot">{r.move && <p>{`${tr('Mouvement attendu')} ±${num(r.move.pct, 1)}% ${tr('au')} ${r.move.expiry.slice(8, 10)}/${r.move.expiry.slice(5, 7)}`}</p>}<p>{r.assumption}</p>{r.conversion.needed && <p>{r.conversion.say}</p>}{r.notes.map(n => <p key={n}>{n}</p>)}<p>{`${tr(r.source)}, ${tr('options sur')} ${r.underlying}. ${tr(r.delay)}`}</p></div></div>
}
