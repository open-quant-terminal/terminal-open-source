import { num, pct } from './api'
import type { Ctx } from './App'
import { looked, question } from './Backtest'
import { Group, Tile, title } from './Kit'
import { tr } from './lang'

/** The portfolio, tested on a prop account beside the strategy on screen: the latter is never replaced. */
export type TeamOf = { on: boolean; method: string }
export type Info = { kept: { name: string; dataset: string; weight: number; size: number; pass?: number | null; risk?: number; allocation?: number }[]; left: { name: string; dataset: string; why: 'twin' | 'still'; twin: string | null; correlation: number | null }[]; days: number; correlation: number; method: string }
export const FEWEST = 5

/** What the prop screens test: one question, one key, the markets it reads. */
export function subject(c: Ctx) {
  if (c.team?.on && c.basket.length >= FEWEST) {
    const unseen = Math.max(.1, c.unseen || .3), ask = { items: c.basket, method: c.team.method, money: { ...c.money, currency: undefined }, unseen }, datasets = [...new Set(c.basket.map(x => x.dataset))]
    return { team: true, key: JSON.stringify(ask), body: { ...ask, reveal: false }, unseen, datasets, name: `${tr('Portefeuille de')} ${c.basket.length} ${tr('stratégies')}`, where: datasets.map(title).join(', '), look: () => datasets.forEach(dataset => looked({ dataset, unseen })) }
  }
  const q = question(c); if (!q) return
  const { dataset, spec, ...rest } = q.body
  return { team: false, key: q.key, body: { ...rest, items: [{ dataset, spec }] }, unseen: c.unseen, datasets: [c.dataset], name: c.spec!.name, where: title(c.dataset), look: () => looked({ dataset: c.dataset, unseen: c.unseen }) }
}

export function Source({ c }: { c: Ctx }) {
  const on = !!c.team?.on && c.basket.length >= FEWEST, method = c.team?.method ?? 'risk_parity', few = c.basket.length < FEWEST
  return <Group name="Ce que je teste"><div className="chips source"><button aria-pressed={!on} onClick={() => c.setTeam({ on: false, method })}>Stratégie affichée</button>
    <button aria-pressed={on} title={few ? 'Il faut au moins 5 stratégies dans le portefeuille. Un clic ouvre cet onglet.' : undefined} onClick={() => few ? c.go('folio') : c.setTeam({ on: true, method })}>{`${tr('Portefeuille')} (${c.basket.length})`}</button></div></Group>
}

/** Who stayed, who left, and what each one would do alone on the same account. */
export const Members = ({ t, pass }: { t: Info; pass: number }) => { const alone = Math.max(...t.kept.map(k => k.pass ?? 0)); return <Tile name="Portefeuille décorrélé" area="te" note={`${tr('corrélation moyenne')} ${num(t.correlation)}`}><table className="members"><thead><tr><th>Stratégie</th><th>Marché</th><th className="n">Part</th><th className="n" title="Risque par trade donné à cette stratégie sur le compte">Risque</th><th className="n" title="Challenges réussis par cette stratégie seule, au même risque qu'à l'origine, sur les jours appris">Seule</th></tr></thead>
  <tbody>{t.kept.map((k, i) => <tr key={i}><td title={k.name}>{k.name}</td><td className="muted">{title(k.dataset)}</td><td className="n">{pct(k.weight, 0)}</td><td className="n">{pct(k.risk, 2)}</td><td className="n">{pct(k.pass, 0)}</td></tr>)}
    <tr className="sum"><td>Ensemble</td><td /><td className="n">100%</td><td /><td className={'n ' + (pass >= alone ? 'up' : 'down')}>{pct(pass, 0)}</td></tr></tbody></table>
  {t.left.length > 0 && <><h3 className="bandlet">Laissées de côté</h3><dl className="lines wide">{t.left.map((l, i) => <div key={i}><dt>{l.name}</dt><dd>{l.why === 'still' ? tr('aucun trade') : `${tr('copie de')} ${l.twin}, ${num(l.correlation)}`}</dd></div>)}</dl></>}</Tile> }

/** A screen that waits for its run: what will be read, what it takes, one button. */
export const Ready = ({ name, say, list, go, off, label, children }: { name: string; say: string; list: [string, string][]; go: () => void; off?: boolean; label: string; children?: React.ReactNode }) => <div className="await"><div><h2>{name}</h2><p>{say}</p>{children}
  <dl>{list.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl><button className="primary" disabled={off} onClick={go}>{label}</button></div></div>
