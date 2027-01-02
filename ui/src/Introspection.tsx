import { useEffect, useMemo, useRef, useState } from 'react'
import { hasStop, plain, api, cash, day, num, rule, type Cond, type Display } from './api'
import type { Ctx } from './App'
import { question } from './Backtest'
import { ink } from './design'
import { useCanvas } from './fx'
import { Choose, Desk, Empty, Tile, tone } from './Kit'
import { tr } from './lang'
import { Stage, useReplay, type Deal, type OHLC, type Serie } from './Stage'

type Line = { k: number; side: number; pnl: number; move: number; best: number; worst: number; bars: number; reason: string; time: string }
type Rule = { cond: Cond; a: number | null; b: number | null; ok: boolean; strip: boolean[] }
type Detail = OHLC & Deal & { k: number; total: number; size: number; reason: string; costs: number; trade: Line; entry_rules: Rule[]; exit_rules: Rule[]; series: (Serie & { params: object })[]; display: Record<string, Display>; held: boolean[] }

const CAUSE: Record<string, string> = { signal: 'Signal de sortie', stop: 'Stop touché', target: 'Objectif atteint', end: 'Fin des données' }
const FILTERS: [string, string, (t: Line) => boolean][] = [['all', 'Tous', () => true], ['win', 'Gagnants', t => t.pnl > 0], ['loss', 'Perdants', t => t.pnl <= 0], ['long', 'Achats', t => t.side > 0], ['short', 'Ventes', t => t.side < 0], ['stop', 'Stops', t => t.reason === 'stop'], ['back', 'Gains rendus', t => t.pnl <= 0 && t.best >= 1]]

/** A trade chosen on another screen, named by the time it was opened. */
export const wanted: { time?: string } = {}
export function Introspection(c: Ctx) {
  const [rows, setRows] = useState<Line[]>(), [k, setK] = useState(0), [filter, setFilter] = useState('all'), [d, setD] = useState<Detail>(), [speed, setSpeed] = useState(14)
  const body = question(c)?.body ?? {}
  const kept = useRef(''), shownAt = useRef('') // coming back to the screen changes nothing
  useEffect(() => {
    if (!c.spec || !c.dataset || kept.current === JSON.stringify(body)) return
    let on = true
    setRows(undefined); setD(undefined); setK(0)
    api<Line[]>('/introspect', body).then(r => { if (on) { kept.current = JSON.stringify(body); setRows(r) } }).catch(c.fail)
    return () => { on = false }
  }, [c.spec, c.dataset, c.money, c.unseen])
  useEffect(() => { const i = wanted.time ? rows?.findIndex(x => x.time === wanted.time) ?? -1 : -1; if (rows) wanted.time = undefined; if (i >= 0) { setFilter('all'); setK(i) } }, [rows])
  useEffect(() => {
    const who = `${kept.current} ${k}`
    if (!rows?.length || !rows[k] || shownAt.current === who) return
    let on = true
    api<Detail>('/introspect/trade', { ...body, k: rows[k].k }).then(x => { if (on) { shownAt.current = who; setD(x) } }).catch(c.fail)
    return () => { on = false }
  }, [rows, k])
  const list = useMemo(() => (rows ?? []).filter(FILTERS.find(f => f[0] === filter)![2]), [rows, filter])
  const place = list.findIndex(t => t.k === k)
  const jump = (step: number) => { if (list.length) setK(list[(Math.max(place, step > 0 && place < 0 ? -1 : 0) + step + list.length) % list.length].k) }
  const r = useReplay(d, d ? Math.max(0, d.decision_bar - 12) : 0, d ? d.time.length - 1 : 0, speed)
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input, select, textarea, button')) return
      if (e.key === 'ArrowRight') jump(1); else if (e.key === 'ArrowLeft') jump(-1); else if (e.key === ' ') { e.preventDefault(); r.toggle() }
    }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  })
  const strips = useMemo(() => d?.entry_rules.map(x => ({ label: rule(x.cond), ok: x.strip })) ?? [], [d])
  const unit = hasStop(c.spec) ? ' R' : '%', t = d?.trade
  const closed = d && r.at >= d.exit_bar
  const at = (s: number) => day(new Date(s * 1000).toISOString()), cur = c.money.currency ?? '$', digits = d && d.entry >= 100 ? 2 : d && d.entry >= 10 ? 3 : 5, price = (v: number) => num(v, digits)
  const same = t ? rows?.filter(x => (x.pnl >= 0) === (t.pnl >= 0)) ?? [] : [], like = same.reduce((n, x) => n + x.pnl, 0) / (same.length || 1), rank = t ? (rows ?? []).filter(x => x.pnl > t.pnl).length + 1 : 0
  const held = !!d?.held[d.decision_bar - 1] && !d.entry_rules.every(x => x.ok)
  return <div className="sx-inst rows"><Desk c={c} />
    {c.spec && !!rows?.length && <div className="sx-ribbon bar"><button aria-label="Trade précédent" title="Trade précédent (←)" className="plain" onClick={() => jump(-1)}>‹</button><b>{`Trade ${k + 1} / ${rows.length}`}</b><button aria-label="Trade suivant" title="Trade suivant (→)" className="plain" onClick={() => jump(1)}>›</button>
      <p>{t && `${day(t.time)}, ${t.bars} ${tr('bougies')}`}</p>
      <div className="chips" role="group" aria-label="Filtrer les trades">{FILTERS.map(([id, l, f]) => <button key={id} aria-pressed={filter === id} onClick={() => { setFilter(id); const first = rows.find(f); if (first && !f(rows[k])) setK(first.k) }}>{l}<small>{rows.filter(f).length}</small></button>)}</div></div>}
    {!c.spec ? <Choose c={c} /> : rows && !rows.length ? <Empty>Cette stratégie n'a fait aucun trade sur ces données.</Empty> : <div className="sx-page p-intro">
      <Tile name="Déroulé du trade" area="st" note="l'ordre part à l'ouverture qui suit la décision">{d ? <div className="intro"><div><Stage bars={d} series={d.series} display={d.display} at={r.at} deal={d} strips={strips} /></div>
        <div className="player"><button className="primary" onClick={r.toggle}>{r.playing ? 'Pause' : 'Rejouer'}</button><input type="range" aria-label="Position dans le trade" min={0} max={d.time.length - 1} step={0.05} value={r.at} onChange={e => r.seek(+e.target.value)} />
          <label>Vitesse<select value={speed} onChange={e => setSpeed(+e.target.value)}><option value={5}>Lente</option><option value={14}>Normale</option><option value={40}>Rapide</option></select></label></div></div> : <Empty>Ouverture du trade…</Empty>}</Tile>
      <Tile name="Tous les trades" area="ma" note={`${tr('en')} ${unit.trim()}. ${tr('Trait plein : résultat. Ombre : meilleur et pire moment. Clique pour en ouvrir un.')}`}>{rows && <TradeMap rows={rows} shown={new Set(list.map(x => x.k))} k={k} pick={setK} />}</Tile>
      <Tile name="Ce trade" area="wy">{d && t && <div className="case">
        <header className={!closed ? '' : t.pnl >= 0 ? 'won' : 'lost'}><small>{closed ? t.pnl >= 0 ? 'Trade gagnant' : 'Trade perdant' : 'Trade en cours'}</small><b className={closed ? tone(t.pnl) : 'muted'}>{closed ? `${t.pnl >= 0 ? '+' : ''}${cash(t.pnl, cur, 2)}` : '…'}</b><span>{closed ? CAUSE[d.reason] : 'Appuie sur Rejouer pour voir la suite'}</span></header>
        <dl className="legs"><div><dt>{d.side > 0 ? 'Achat' : 'Vente'}</dt><dd>{price(d.entry)}</dd><small>{at(d.time[d.entry_bar])}</small></div><div><dt>Sortie</dt><dd>{closed ? price(d.exit) : '…'}</dd><small>{closed ? at(d.time[d.exit_bar]) : ''}</small></div></dl>
        <Range t={t} unit={unit} lit={!!closed} />
        <h2>Pourquoi il a ouvert</h2>
        {held && <p className="muted">Les conditions étaient réunies plus tôt. La stratégie gardait son sens et attendait de pouvoir entrer.</p>}
        {d.entry_rules.map((x, i) => <Check key={i} n={i + 1} r={x} lit={r.at >= d.decision_bar} />)}
        <h2>Pourquoi il a fermé</h2>
        <p className={closed ? '' : 'muted'}>{closed ? d.reason === 'stop' ? `${tr('Le prix a touché le stop, placé à')} ${price(d.stop ?? d.exit)}.` : d.reason === 'trail' ? `${tr('Le stop avait suivi le prix. Il a été touché à')} ${price(d.exit)}.` : d.reason === 'time' ? 'La durée ou les horaires de la stratégie étaient atteints.' : d.reason === 'target' ? `${tr("Le prix a atteint l'objectif, placé à")} ${price(d.goal ?? d.exit)}.` : d.reason === 'end' ? 'Les données se terminent : le trade est fermé au dernier prix.' : 'Le signal de sortie est arrivé.' : 'en attente'}</p>
        {d.exit_rules.map((x, i) => <Check key={i} r={x} lit={!!closed} />)}
        <h2>Le détail</h2>
        <dl className="lines"><div><dt>Taille</dt><dd>{num(d.size, 4)}</dd></div>{d.stop != null && <div><dt>Stop de départ</dt><dd>{price(d.stop)}</dd></div>}{d.goal != null && <div><dt>Objectif</dt><dd>{price(d.goal)}</dd></div>}<div><dt>Durée</dt><dd>{`${t.bars} ${tr(t.bars > 1 ? 'bougies' : 'bougie')}`}</dd></div>
          {closed && <><div><dt>Avant frais</dt><dd className={tone(t.pnl + d.costs)}>{cash(t.pnl + d.costs, cur, 2)}</dd></div><div><dt>Frais</dt><dd>{cash(-d.costs, cur, 2)}</dd></div>
            <div><dt>{t.pnl >= 0 ? 'Gain moyen des gagnants' : 'Perte moyenne des perdants'}</dt><dd>{cash(like, cur, 2)}</dd></div><div><dt>Rang parmi tous les trades</dt><dd>{`${rank} / ${rows!.length}`}</dd></div></>}</dl></div>}</Tile></div>}
  </div>
}

const short = (v: number | null) => v == null ? '–' : num(v, Math.abs(v) >= 1000 ? 1 : Math.abs(v) >= 10 ? 2 : 4)
function Check({ r, n, lit }: { r: Rule; n?: number; lit: boolean }) {
  return <div className={'check-row' + (lit ? r.ok ? ' ok' : ' no' : '')}><i>{lit ? r.ok ? '✓' : '×' : n ?? '·'}</i><div><code>{rule(r.cond)}</code><span>{lit && ((r.cond.within ?? 1) > 1 || !plain(r.cond)) ? r.ok ? 'vu dans les dernières bougies' : 'pas vu récemment' : lit ? `${short(r.a)} ${tr('contre')} ${short(r.b)}` : 'en attente'}</span></div></div>
}

/** How far the trade went against and for you, and where it was closed. */
function Range({ t, unit, lit }: { t: Line; unit: string; lit: boolean }) {
  const m = Math.max(t.best, t.worst, Math.abs(t.move), 0.1), at = (v: number) => 50 + v / m * 48, d = unit === '%' ? 1 : 2
  return <div className={'reach' + (lit ? ' lit' : '')}><dl><div><dt>Pire</dt><dd className="down">{lit ? `−${num(t.worst, d)}${unit}` : '…'}</dd></div><div><dt>Sortie</dt><dd>{lit ? `${t.move > 0 ? '+' : ''}${num(t.move, d)}${unit}` : '…'}</dd></div><div><dt>Meilleur</dt><dd className="up">{lit ? `+${num(t.best, d)}${unit}` : '…'}</dd></div></dl>
    <div className="rail">{lit && <><i className="bad" style={{ left: `${at(-t.worst)}%`, right: '50%' }} /><i className="good" style={{ left: '50%', right: `${100 - at(t.best)}%` }} /><b style={{ left: `${at(t.move)}%` }} /></>}<u /></div></div>
}

function TradeMap({ rows, shown, k, pick }: { rows: Line[]; shown: Set<number>; k: number; pick: (k: number) => void }) {
  const m = Math.max(1, ...rows.map(r => Math.min(6, Math.max(r.best, r.worst))))
  const ref = useCanvas((c, w, h) => {
    const UP = ink('--up'), DOWN = ink('--down'), s = w / rows.length, mid = h * 0.52, y = (v: number) => mid - Math.max(-m, Math.min(m, v)) / m * (v > 0 ? mid - 6 : h - mid - 8)
    c.fillStyle = ink('--picked'); c.fillRect(k * s - 2, 0, Math.max(s, 2) + 4, h)
    rows.forEach((r, i) => {
      const on = shown.has(r.k), wide = Math.max(1, s * 0.7)
      c.globalAlpha = on ? 0.28 : 0.08; c.fillStyle = UP; c.fillRect(i * s, y(r.best), wide, mid - y(r.best)); c.fillStyle = DOWN; c.fillRect(i * s, mid, wide, y(-r.worst) - mid)
      c.globalAlpha = on ? 1 : 0.18; c.fillStyle = r.pnl >= 0 ? UP : DOWN; c.fillRect(i * s, Math.min(mid, y(r.move)), wide, Math.max(2, Math.abs(y(r.move) - mid)))
    })
    c.globalAlpha = 1; c.strokeStyle = ink('--edge'); c.beginPath(); c.moveTo(0, mid); c.lineTo(w, mid); c.stroke(); c.fillStyle = ink('--accent'); c.fillRect(k * s - 2, h - 3, Math.max(s, 2) + 4, 3)
  }, [rows, shown, k])
  return <canvas ref={ref} className="trade-map" onClick={e => { const b = e.currentTarget.getBoundingClientRect(); pick(Math.min(rows.length - 1, Math.floor((e.clientX - b.left) / b.width * rows.length))) }} />
}
