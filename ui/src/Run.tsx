import { useEffect, useRef, useState } from 'react'
import { num, pct, type LogLine, type Path, type Run } from './api'
import { ink } from './design'
import { ease, loop, still, useCanvas } from './fx'
import { Strip, setting, type Figure } from './Kit'
import { tr } from './lang'

/** What a mass test looks like while it runs: each strategy draws its account, the bar underneath keeps one stripe per strategy, the journal says what happens. */
export type Stage = readonly [id: string, label: string]
type Goal = { targets: number[]; loss: number }
const COLOR = (s: number) => s === 4 ? '--up' : s === 3 ? '--bench' : '--down'

const LEVEL: Record<string, [string, string]> = { trial: ['MIEUX', 'good'], verdict: ['FIN', 'good'], best: ['MIEUX', 'good'], end: ['FIN', 'good'], ranked: ['FIN', 'good'], failed: ['ERREUR', 'bad'] }
const DRAW: Record<string, string> = { static: 'fixe', trailing_eod: 'suiveuse, en fin de journée', trailing_intraday: 'suiveuse, en temps réel' }
/** The server gives facts, the sentences are written here. */
function say(l: LogLine): string {
  switch (l.kind) {
    case 'prices': return `Lecture des prix : ${l.market}, ${l.tf}`
    case 'rules': return `Règles du compte : ${l.targets.length ? `${tr('objectif')} ${l.targets.map((t: number) => pct(t, 1)).join(' + ')}` : tr('financé dès le départ')}, ${tr('perte max')} ${pct(l.max_loss, 1)} ${tr(DRAW[l.drawdown])}`
    case 'start': return `${l.count} stratégies à tester sur ${num(l.bars, 0)} bougies`
    case 'best': return `${tr('Nouvelle meilleure')} : ${l.name}, ${pct(l.rate, 0)} ${tr('de réussite sur le passé')}, ${tr('risque')} ${num(l.risk * 100)}%`
    case 'sharpe': return `${tr('Nouvelle meilleure')} : ${l.name}, Sharpe ${num(l.rate)}`
    case 'done': return `${l.n} / ${l.count} testées, ${l.kept} gardées, ${l.few} sans assez de trades`
    case 'sorted': return `Tri terminé : ${l.kept} classées sur le passé, les ${l.top} premières passent sur les jours jamais vus`
    case 'ranked': return `Classement terminé : ${l.kept} avec assez de trades, ${l.top} affichées`
    case 'end': return `${tr('Verdict sur')} ${l.days} ${tr('jours jamais vus')} : ${pct(l.unseen, 0)} ${tr('de réussite')}, ${tr('contre')} ${pct(l.past, 0)} ${tr('sur le passé')}`
    case 'search': return `${l.count} essais au plus, ${l.settings} réglages, ${num(l.bars, 0)} bougies d'apprentissage, ${num(l.kept, 0)} gardées de côté`
    case 'trial': return `${tr('Essai')} ${l.n} : Sharpe ${num(l.rate)}, ${l.labels.map((x: string, i: number) => `${setting(x)} = ${num(l.values[i], Number.isInteger(l.values[i]) ? 0 : 2)}`).join(', ')}`
    case 'judged': return `Recherche finie : le meilleur réglage est joué sur ${num(l.bars, 0)} bougies jamais vues`
    case 'relief': return `Mesure du relief autour du meilleur réglage : ${l.count} backtests de plus`
    case 'verdict': return `${tr('Sur les données jamais vues : Sharpe')} ${num(l.before)} ${tr('avant')}, ${num(l.after)} ${tr('après')}`
    case 'engine': return `${l.name} : Sharpe ${num(l.train)} ${tr('appris')}, ${num(l.test)} ${tr('jamais vu')}`
    case 'fold': return `${tr('Période')} ${l.n} / ${l.count}, ${String(l.start).slice(0, 10)} ${tr('à')} ${String(l.end).slice(0, 10)} : ${pct(l.return)}`
    case 'failed': return l.why
    default: return l.kind
  }
}

export function Console({ run, busy, stages, goal, extra = [] }: { run?: Run; busy: boolean; stages: readonly Stage[]; goal?: Goal; extra?: Figure[] }) {
  const now = useTick(busy), log = run?.log ?? [], begun = log[0] ? Date.parse(log[0].at) : now, end = busy ? now : log.length ? Date.parse(log.at(-1)!.at) : now
  const at = run?.state === 'done' ? stages.length : Math.max(0, stages.findIndex(s => s[0] === run?.stage)), share = run && run.total ? run.done / run.total : 0
  const loading = (run as { live?: { loading?: number } } | undefined)?.live?.loading
  const spent = Math.max(0, (end - begun) / 1000), speed = run && spent > 1 ? run.done / spent : 0
  return <div className="run">
    <header className="run-head"><ol>{stages.map(([id, label], i) => <li key={id} className={i < at ? 'done' : i === at && busy ? 'now' : ''}><i>{i < at ? '✓' : i + 1}</i>{label}{id === 'prices' && i === at && busy && loading != null && loading < 1 && ` ${num(loading * 100, 0)}%`}</li>)}</ol><span>{clock(spent)}{busy && speed > 0 && run!.done < run!.total && <> {tr('écoulées, encore')} {clock((run!.total - run!.done) / speed)}</>}</span></header>
    <Strip list={[['Testées', run ? `${num(run.done, 0)} / ${num(run.total, 0)}` : '–'], ['Par seconde', speed ? num(speed, 0) : '–'], ...extra]} />
    <div className="run-body"><section className="sx-tile"><header><h2>{goal ? 'Un compte simulé par stratégie, sur le passé' : 'Capital de chaque stratégie'}</h2><span className="legend-row"><span><i style={{ background: 'var(--up)' }} />{goal ? 'réussi' : 'gagnante'}</span><span><i style={{ background: 'var(--down)' }} />{goal ? 'perdu' : 'perdante'}</span>{goal && <span><i style={{ background: 'var(--bench)' }} />temps écoulé</span>}</span></header>
        <Arena paths={run?.paths ?? []} goal={goal} busy={busy} />
        <Stripes rates={run?.rates ?? []} total={run?.total ?? 1} share={share} busy={busy} best={!goal} /></section>
      <Journal log={log} busy={busy} /></div>
  </div>
}
export const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`
export function useTick(on: boolean) { const [t, set] = useState(Date.now()); useEffect(() => { if (!on) return; set(Date.now()); const id = setInterval(() => set(Date.now()), 500); return () => clearInterval(id) }, [on]); return t }

/** Lines draw themselves one after the other, stay as a trace, and pile up on the right where they end. */
function Arena({ paths, goal, busy }: { paths: Path[]; goal?: Goal; busy: boolean }) {
  const el = useRef<HTMLCanvasElement>(null), feed = useRef({ paths, goal, busy }); feed.current = { paths, goal, busy }
  useEffect(() => {
    const cv = el.current!, back = document.createElement('canvas'), LIFE = 900, SIDE = 104
    let seen = new Set<number>(), live: { p: Path; born: number }[] = [], rest: Path[] = [], shape = '', size = '', next = 0
    rest = feed.current.paths.slice(0, still() || !feed.current.busy ? undefined : -10); seen = new Set(rest.map(p => p.n)) // already drawn before the screen was left
    return loop(ms => {
      const { paths, goal, busy } = feed.current, w = cv.clientWidth, h = cv.clientHeight, d = devicePixelRatio || 1
      if (!w || !h) return
      if (paths.length < seen.size && !paths.some(p => seen.has(p.n))) { seen.clear(); live = []; rest = []; shape = ''; next = 0 } // another run
      const fresh = paths.filter(p => !seen.has(p.n)), gap = Math.max(12, 250 / Math.max(1, fresh.length))
      for (const p of fresh) { seen.add(p.n); if (still()) rest.push(p); else { next = Math.max(ms, next + gap); live.push({ p, born: Math.min(next, ms + 600) }) } }
      if (size !== `${w} ${h} ${d}`) { size = `${w} ${h} ${d}`; for (const c of [cv, back]) { c.width = Math.round(w * d); c.height = Math.round(h * d) } shape = '' }
      const all = paths, days = goal ? Math.max(20, quant(all.map(p => p.days), .97)) : 1
      const top = goal ? 1 + Math.max(...goal.targets, goal.loss * .6) * 1.25 : Math.max(1.05, quant(all.map(p => Math.max(...p.line)), .95)), low = goal ? 1 - goal.loss * 1.15 : Math.min(.95, quant(all.map(p => Math.min(...p.line)), .05))
      const W = w - SIDE, X = (p: Path, i: number) => 8 + Math.min(1.02, goal ? i / Math.max(1, p.line.length - 1) * p.days / days : i / Math.max(1, p.line.length - 1)) * (W - 16), Y = (v: number) => 10 + (top - Math.min(top, Math.max(low, v))) / (top - low) * (h - 20)
      const trace = (g: CanvasRenderingContext2D, p: Path, part: number) => { const m = (p.line.length - 1) * part; g.beginPath(); for (let i = 0; i <= Math.floor(m); i++) g.lineTo(X(p, i), Y(p.line[i])); const k = Math.floor(m), f = m - k, v = p.line[k] + ((p.line[k + 1] ?? p.line[k]) - p.line[k]) * f; g.lineTo(X(p, m), Y(v)); g.stroke(); return [X(p, m), Y(v)] }
      const now = [days, top, low].map(v => v.toPrecision(2)).join(), b = back.getContext('2d')!
      const ghost = (p: Path) => { b.strokeStyle = ink(COLOR(p.state)); b.globalAlpha = .13; b.lineWidth = 1; trace(b, p, 1) }
      if (now !== shape) { shape = now; b.setTransform(d, 0, 0, d, 0, 0); b.clearRect(0, 0, w, h); rest.forEach(ghost) }
      const g = cv.getContext('2d')!; g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h)
      g.font = `11.5px ${ink('--num')}`; g.textBaseline = 'middle'
      // The rules of the account, or the starting capital.
      for (const [v, c, t] of goal ? [...[...new Set(goal.targets)].map(x => [1 + x, '--up', `+${pct(x, 0)}`] as const), [1, '--soft', tr('départ')] as const, [1 - goal.loss, '--down', `-${pct(goal.loss, 0)}`] as const] : [[1, '--soft', tr('départ')] as const]) { g.strokeStyle = g.fillStyle = ink(c); g.globalAlpha = .7; g.lineWidth = 1; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(0, Y(v)); g.lineTo(W, Y(v)); g.stroke(); g.setLineDash([]); g.globalAlpha = 1; g.textAlign = 'right'; g.fillText(t, w - 4, Y(v)) }
      g.drawImage(back, 0, 0, w, h)
      // Where the accounts end.
      const N = Math.max(12, Math.round(h / 9)), bins = Array.from({ length: N }, () => [0, 0, 0])
      for (const p of rest) { const i = Math.min(N - 1, Math.max(0, Math.floor((Y(p.line.at(-1)!) - 5) / (h - 10) * N))); bins[i][p.state === 4 ? 0 : p.state === 3 ? 1 : 2]++ }
      const most = Math.max(1, ...bins.map(x => x[0] + x[1] + x[2]))
      bins.forEach((x, i) => { let left = W + 4; x.forEach((k, j) => { const a = k / most * (SIDE - 50); g.fillStyle = ink(['--up', '--bench', '--down'][j]); g.fillRect(left, 5 + i * (h - 10) / N, a, Math.max(1, (h - 10) / N - 1)); left += a }) })
      const keep: typeof live = []
      for (const x of live) {
        const t = (ms - x.born) / LIFE
        if (t < 0) { keep.push(x); continue }
        const c = ink(COLOR(x.p.state)), draw = ease(t / .8), out = Math.max(0, (t - .8) / .2)
        g.strokeStyle = t < .75 ? ink('--series') : c; g.lineWidth = 1.7; g.globalAlpha = 1 - out * .8
        const [px, py] = trace(g, x.p, t >= .8 ? 1 : draw)
        g.fillStyle = g.strokeStyle; g.beginPath(); g.arc(px, py, 2.8, 0, 7); g.fill()
        if (t > .75) { const q = (t - .75) / .25; g.globalAlpha = 1 - q; g.beginPath(); g.arc(px, py, 3 + q * 11, 0, 7); g.stroke() }
        g.globalAlpha = 1
        if (t >= 1) { rest.push(x.p); ghost(x.p) } else keep.push(x)
      }
      live = keep
      if (!all.length) { g.fillStyle = ink('--soft'); g.textAlign = 'center'; g.fillText(tr(busy ? 'Les premières stratégies arrivent…' : 'Aucun tracé gardé pour ce calcul.'), W / 2, h / 2 - 16) }
    })
  }, [])
  return <div className="arena"><canvas ref={el} role="img" aria-label={tr('Comptes simulés pendant le calcul')} /></div>
}
const quant = (v: number[], q: number) => v.length ? [...v].sort((a, b) => a - b)[Math.floor(q * (v.length - 1))] : 1

/** The progress bar: one stripe per tested strategy, taller and darker when it does well, pale when it did not trade enough. */
function Stripes({ rates, total, share, busy, best }: { rates: number[]; total: number; share: number; busy: boolean; best: boolean }) {
  const ref = useCanvas((g, w, h) => {
    const n = Math.max(1, total), W = Math.max(1, w / n), top = best ? Math.max(1, ...rates) : 1, base = ink('--series'), cols = Math.ceil(Math.min(w, n))
    const slot = Array(cols).fill(-2)
    rates.forEach((r, i) => { const k = Math.min(cols - 1, Math.floor(i / n * cols)); slot[k] = Math.max(slot[k], best ? r <= -90 ? -1 : Math.max(0, r) : r) })
    slot.forEach((r, k) => { if (r === -2) return; const x = k / cols * w, v = Math.max(0, r) / top, tall = r < 0 ? h * .25 : h * (.35 + .65 * v); g.fillStyle = r < 0 ? ink('--edge') : base; g.globalAlpha = r < 0 ? .7 : .3 + .7 * v; g.fillRect(x, h - tall, Math.max(1, Math.max(W, w / cols) - (W > 3 ? 1 : 0)), tall) })
    g.globalAlpha = 1
    if (busy) { const x = share * w; g.fillStyle = ink('--accent'); g.fillRect(Math.min(w - 2, x), 0, 2, h) }
  }, [rates.length, total, share, busy])
  return <div className="stripes" role="progressbar" aria-valuenow={Math.round(share * 100)} aria-label={tr('Avancement')}><div><canvas ref={ref} /></div><b>{pct(share, 0)}</b></div>
}

export function Journal({ log, busy }: { log: LogLine[]; busy: boolean }) {
  const box = useRef<HTMLDivElement>(null), stick = useRef(true), [ok, setOk] = useState(false)
  useEffect(() => { if (stick.current && box.current) box.current.scrollTop = box.current.scrollHeight }, [log.length])
  const line = (l: LogLine) => `${new Date(l.at).toTimeString().slice(0, 8)}  ${tr((LEVEL[l.kind] ?? ['INFO'])[0]).padEnd(8)}${tr(say(l))}`
  return <section className="journal-win"><header><h2>Journal</h2><button onClick={() => navigator.clipboard.writeText(log.map(line).join('\n')).then(() => setOk(true))}>{ok ? 'Copié' : 'Copier'}</button></header>
    <div ref={box} onScroll={e => { const b = e.currentTarget; stick.current = b.scrollHeight - b.scrollTop - b.clientHeight < 30 }}>{log.map((l, i) => { const [name, cls] = LEVEL[l.kind] ?? ['INFO', '']; return <p key={i} className={cls}><time>{new Date(l.at).toTimeString().slice(0, 8)}</time><b>{name}</b><span>{say(l)}</span></p> })}{busy && <p><i className="caret" /></p>}</div></section>
}
