import { day, num, pct } from './api'
import { Empty } from './Kit'
import { tr } from './lang'
import { Countdown } from './macro/kit'

export type Health = { state: 'stopped' | 'error' | 'closed' | 'late' | 'ok'; label: string; say: string; last_bar: string; last_close: string; next_close: string; next_read: string | null; delay: number | null; bars_read: number; decisions: number; entries: number
  decision: { time: string; action: 'buy' | 'sell' | 'close' | 'none'; reason: string; say: string; conditions: { side: string; met: number; of: number }[] } }
export type Held = { n: number; state: 'open' | 'closed'; side: number; entry_time: string; exit_time: string | null; entry: number; exit: number | null; stop: number | null; goal: number | null; size: number; pnl: number; x: number; r: number | null; reason: string | null; match: 'none' | 'same' | 'extra' | 'held' }
const LAMP: Record<Health['state'], string> = { ok: 'live', closed: '', stopped: '', late: 'armed', error: 'bad' }, DO: Record<string, [string, string]> = { buy: ['Achat', 'up'], sell: ['Vente', 'down'], close: ['Fermeture', 'warn'], none: ['Rien à faire', ''] }
const WHY: Record<string, string> = { stop: 'stop', target: 'objectif', signal: 'signal', reverse: 'retournement', time: 'heure ou durée', trail: 'stop suiveur' }

/** Is the session alive, what did it read last, and what did it decide. */
export function Pulse({ h }: { h: Health }) {
  const [act, cls] = DO[h.decision.action] ?? DO.none
  return <div className="pulse"><div title={h.say}><small>État de la session</small><b><i className={'lamp ' + LAMP[h.state]} />{h.label}</b><span>{h.say}</span></div>
    <div><small>Dernière bougie lue</small><b>{day(h.last_close).slice(5)}</b><span>{`${num(h.bars_read, 0)} ${tr('bougies depuis le départ')}`}</span></div>
    <div><small>Prochaine lecture</small><b>{h.state === 'stopped' ? '–' : <Countdown to={h.next_read ?? h.next_close} />}</b><span>{h.state === 'stopped' ? 'session arrêtée' : day(h.next_close).slice(5)}</span></div>
    <div className="wide" title={h.decision.say}><small>Dernière décision</small><b className={cls}>{act}</b><span>{h.decision.say}</span></div>
    {h.decision.conditions.length > 0 && <div><small>Conditions réunies</small><b className="met">{h.decision.conditions.map(x => <em key={x.side}><i>{x.side === 'long' ? 'Achat' : 'Vente'}</i>{`${x.met}/${x.of}`}</em>)}</b><span>à la dernière clôture</span></div>}</div>
}

/** Every position of a session, the open one first, next to what the backtest did on the same bars. */
export function Positions({ rows }: { rows: Held[] }) {
  if (!rows.length) return <Empty>Aucune position pour l'instant. La stratégie décide à chaque bougie fermée et entre à l'ouverture suivante.</Empty>
  const d = rows[0].entry > 10 ? 2 : 5, most = Math.max(1e-12, ...rows.map(r => Math.abs(r.x)))
  return <table className="held"><thead><tr><th>N°</th><th>État</th><th>Sens</th><th>Entrée</th><th>Sortie</th><th className="n">Prix entrée</th><th className="n">Prix sortie</th><th className="n">Stop</th><th className="n">Objectif</th><th className="n">Résultat</th><th className="n">R</th><th>Backtest</th></tr></thead><tbody>{rows.map(t => <tr key={t.n} className={t.state === 'open' ? 'on' : ''}><td>{t.n}</td>
    <td>{t.state === 'open' ? <><i className="lamp live" />{tr('ouverte')}</> : <span className="muted">{t.reason ? WHY[t.reason] ?? t.reason : 'fermée'}</span>}</td><td className={t.side > 0 ? 'up' : 'down'}>{t.side > 0 ? 'Achat' : 'Vente'}</td><td>{day(t.entry_time).slice(5)}</td><td>{t.exit_time ? day(t.exit_time).slice(5) : '–'}</td>
    <td className="n">{num(t.entry, d)}</td><td className="n">{num(t.exit, d)}</td><td className="n">{num(t.stop, d)}</td><td className="n">{num(t.goal, d)}</td><td className={'n share-bar ' + (t.x >= 0 ? 'up' : 'down')} style={{ ['--w' as string]: `${Math.abs(t.x) / most * 100}%` }}>{pct(t.x, 2)}</td><td className="n">{num(t.r)}</td>
    <td>{t.match === 'same' ? <span className="up">identique</span> : t.match === 'held' ? <span className="muted" title="Quand la séance a démarré, le backtest avait déjà une position ouverte. Il ne pouvait pas prendre celle-ci.">au départ</span> : t.match === 'extra' ? <span className="warn">absent du backtest</span> : <span className="muted">–</span>}</td></tr>)}</tbody></table>
}
