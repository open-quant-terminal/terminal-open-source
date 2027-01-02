import { useState, type ReactNode } from 'react'
import { tr } from './lang'
import { OUTPUTS, plain, rule, show, type Cond, type Exits, type Indicator, type Level, type Operand, type Size, type Spec } from './api'
import { GROUPS } from './Sheets'
import { setting as word } from './words'

const PRICES: Record<string, string> = { close: 'Clôture', open: 'Ouverture', high: 'Plus haut', low: 'Plus bas', volume: 'Volume', hl2: 'Milieu haut-bas', hlc3: 'Moyenne haut-bas-clôture', ohlc4: 'Moyenne des 4 prix' }
const OPS = [['>', 'est au-dessus de'], ['<', 'est en dessous de'], ['cross_up', 'croise au-dessus de'], ['cross_down', 'croise en dessous de'], ['>=', 'est au moins à'], ['<=', 'est au plus à'], ['==', 'est égal à'], ['!=', 'est différent de']]
const SIDES = [['long', 'Acheter quand', 'up'], ['exit_long', "Sortir de l'achat quand", 'up'], ['short', 'Vendre quand', 'down'], ['exit_short', 'Sortir de la vente quand', 'down']] as const
export const LONGER = ['5m', '15m', '30m', '1h', '4h', '1d', '1w']
export const BLANK: Spec = { name: 'Ma stratégie', family: 'Perso', long: [{ a: { ind: 'RSI', p: { timeperiod: 14 } }, op: '<', b: 30 }], short: [], exit_long: [{ a: { ind: 'RSI', p: { timeperiod: 14 } }, op: '>', b: 55 }], exit_short: [], sl_atr: 2, tp_atr: 0, atr: 14 }
const FIRST: Cond = { a: 'close', op: '>', b: { ind: 'SMA', p: { timeperiod: 50 } } }

function Term({ x, set, catalog, label }: { x: Operand; set: (x: Operand) => void; catalog: Indicator[]; label: string }) {
  const groups = Object.entries(Object.groupBy(catalog, i => i.group)) as [string, Indicator[]][]
  const read = typeof x === 'object' && 'ind' in x ? x : undefined, past = typeof x === 'object' && 'price' in x ? x : undefined, formula = typeof x === 'object' && 'calc' in x
  const price = typeof x === 'string' ? x : past?.price, lag = read?.lag ?? past?.lag ?? 0, tf = read?.tf ?? past?.tf ?? ''
  const now = read ? catalog.find(i => i.name === read.ind)?.group ?? '' : '', [family, setFamily] = useState(''), shown = groups.find(([g]) => g === (family || now))
  const pick = (v: string) => set(v === '#' ? 0 : v in PRICES ? v : { ind: v, p: { ...catalog.find(i => i.name === v)?.params } })
  const when = (d: { lag?: number; tf?: string }) => { const t = { lag, tf, ...d }, more = { ...(t.lag ? { lag: t.lag } : {}), ...(t.tf ? { tf: t.tf } : {}) }
    if (read) { const { lag: _, tf: __, ...r } = read; set({ ...r, ...more }) } else if (price) set(t.lag || t.tf ? { price, ...more } : price) }
  return <div className="term">
    <select aria-label={label} value={formula ? '=' : typeof x === 'number' ? '#' : price ?? `@${family || now}`} onChange={e => { const v = e.target.value; if (v === '=') return; if (v[0] !== '@') { setFamily(''); return pick(v) } setFamily(v.slice(1)); const first = groups.find(([g]) => g === v.slice(1))?.[1][0]; if (first) pick(first.name) }}>
      {formula && <option value="=">Une formule</option>}<option value="#">Un nombre</option><optgroup label="Prix">{Object.entries(PRICES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</optgroup>
      <optgroup label="Indicateurs">{groups.map(([g, list]) => <option key={g} value={`@${g}`} disabled={list[0].locked}>{`${tr(GROUPS[g] ?? g)} (${list[0].locked ? tr('flux futures requis') : list.length})`}</option>)}</optgroup></select>
    {formula && <code title="Une formule se change dans la discussion avec l'IA.">{show(x)}</code>}
    {read && <select aria-label="Indicateur" value={read.ind} onChange={e => pick(e.target.value)}>{shown?.[1].map(i => <option key={i.name} value={i.name}>{i.name}</option>)}</select>}
    {typeof x === 'number' && <input type="number" step="any" aria-label="Valeur" value={x} onChange={e => { const v = e.target.valueAsNumber; if (!Number.isNaN(v)) set(v) }} />}
    {read && <>
      {(OUTPUTS[read.ind]?.length ?? 1) > 1 && <select aria-label="Ligne" value={read.out ?? 0} onChange={e => set({ ...read, out: +e.target.value })}>{OUTPUTS[read.ind].map((o, i) => <option key={o} value={i}>{o}</option>)}</select>}
      {Object.entries(read.p ?? {}).map(([k, v]) => <label key={k}>{word(k)}<input type="number" step="any" value={v} onChange={e => { const n = e.target.valueAsNumber; if (!Number.isNaN(n)) set({ ...read, p: { ...read.p, [k]: n } }) }} /></label>)}</>}
    {(read || price) && <><label>Unité<select value={tf} onChange={e => when({ tf: e.target.value })}><option value="">celle du test</option>{LONGER.map(t => <option key={t}>{t}</option>)}</select></label>
      <label>il y a (bougies)<input type="number" min={0} max={500} value={lag} onChange={e => { const n = e.target.valueAsNumber; if (n >= 0) when({ lag: Math.round(n) }) }} /></label></>}
  </div>
}

/** One condition, chosen in menus. A group shows its own conditions. */
export function CondRow({ c, put, catalog, drop }: { c: Cond; put: (c: Cond) => void; catalog: Indicator[]; drop?: () => void }) {
  const within = <label title="1 : vrai sur cette bougie. 10 : vrai au moins une fois sur les 10 dernières.">Valable (bougies)<input type="number" min={1} max={200} value={c.within ?? 1} onChange={e => { const n = Math.round(e.target.valueAsNumber); if (n >= 1 && n <= 200) put({ ...c, within: n > 1 ? n : undefined }) }} /></label>
  const remove = drop && <button className="ghost" aria-label="Retirer la condition" onClick={drop}>×</button>
  if (!plain(c)) {
    const list = 'any' in c ? c.any : 'all' in c ? c.all : [c.not], as = (l: Cond[]) => 'not' in c ? put({ ...c, not: l[0] }) : 'any' in c ? put({ ...c, any: l }) : put({ ...c, all: l })
    return <div className="cond group"><div className="row"><b>{'any' in c ? 'Au moins une de ces conditions' : 'all' in c ? 'Toutes ces conditions' : 'Le contraire de cette condition'}</b>{within}{remove}</div>
      {list.map((x, i) => <CondRow key={i} c={x} catalog={catalog} put={y => as(list.map((z, k) => k === i ? y : z))} drop={list.length > 1 ? () => as(list.filter((_, k) => k !== i)) : undefined} />)}
      {!('not' in c) && <button disabled={list.length >= 10} onClick={() => as([...list, FIRST])}>{'any' in c ? 'Ajouter un choix' : 'Ajouter une condition'}</button>}</div>
  }
  return <div className="cond"><Term label="Première valeur" x={c.a} set={a => put({ ...c, a })} catalog={catalog} />
    <select aria-label="Comparaison" value={c.op} onChange={e => put({ ...c, op: e.target.value })}>{OPS.map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
    <Term label="Deuxième valeur" x={c.b} set={b => put({ ...c, b })} catalog={catalog} />{within}{remove}
    <code>{rule(c)}</code></div>
}

const KINDS = [['atr', 'ATR'], ['points', 'points'], ['percent', '% du prix'], ['r', 'fois le stop']]
const ZONES = [['America/New_York', 'New York'], ['America/Chicago', 'Chicago'], ['Europe/Paris', 'Paris'], ['Europe/London', 'Londres'], ['Europe/Berlin', 'Francfort'], ['Asia/Tokyo', 'Tokyo'], ['Asia/Hong_Kong', 'Hong Kong'], ['Australia/Sydney', 'Sydney'], ['UTC', 'UTC']]
const DAYS = ['lundi', 'mardi', 'mercredi', 'jeudi', 'vendredi', 'samedi', 'dimanche']
const Num = ({ label, v, set, min = 0, max = 1e9, step = .25 }: { label: string; v: number; set: (v: number) => void; min?: number; max?: number; step?: number }) =>
  <label>{label}<input type="number" step={step === 1 ? 1 : 'any'} min={min} max={max} value={v} onChange={e => { const x = e.target.valueAsNumber; if (x >= min && x <= max) set(step === 1 ? Math.round(x) : x) }} /></label>
const Line = ({ name, on, turn, children }: { name: string; on: boolean; turn: (on: boolean) => void; children?: ReactNode }) =>
  <div className={'way-out' + (on ? ' on' : '')}><label className="check"><input type="checkbox" checked={on} onChange={e => turn(e.target.checked)} />{name}</label>{on && children}</div>

/** Everything that closes a position, and when one may open. */
function Outs({ spec, set }: { spec: Spec; set: (s: Spec) => void }) {
  const e = spec.exits ?? {}, h = spec.hours, lim = spec.limits ?? {}
  const clean = <T extends object>(o: T) => { const l = Object.entries(o).filter(([, v]) => v !== undefined); return l.length ? Object.fromEntries(l) as T : undefined }
  const exits = (d: Partial<Exits>, more: Partial<Spec> = {}) => set({ ...spec, ...more, exits: clean({ ...e, ...d }) }), limits = (d: typeof lim) => set({ ...spec, limits: clean({ ...lim, ...d }) })
  const size = (x: Size, put: (x: Size) => void, r = true) => <><Num label="Distance" v={x.v} max={x.kind === 'points' ? 1e9 : 100} set={v => v > 0 && put({ ...x, v })} />
    <label>Mesure<select value={x.kind} onChange={q => put({ ...x, kind: q.target.value })}>{KINDS.filter(([k]) => r || k !== 'r').map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label></>
  const main = (k: 'stop' | 'target', old: 'sl_atr' | 'tp_atr', name: string, start: number) => { const x = e[k] ?? (spec[old] ? { kind: 'atr', v: spec[old] } : undefined)
    const put = (y?: Size | Level) => y && 'v' in y && y.kind === 'atr' ? exits({ [k]: undefined }, { [old]: y.v }) : exits({ [k]: y }, { [old]: 0 })
    return <Line name={name} on={!!x} turn={on => put(on ? { kind: 'atr', v: start } : undefined)}>{x && ('v' in x ? size(x, put, k === 'target') : <><code>{`${x.long !== undefined ? `${tr('Achat')} ${show(x.long)}` : ''} ${x.short !== undefined ? `${tr('Vente')} ${show(x.short)}` : ''}`}</code>{k === 'stop' && <label className="check"><input type="checkbox" checked={!!x.follow} onChange={q => put({ ...x, follow: q.target.checked || undefined })} />Suit le niveau à chaque bougie</label>}<button onClick={() => put({ kind: 'atr', v: start })}>Remplacer par une distance</button></>)}</Line> }
  return <section className="side-rules outs"><h2>Sorties, horaires et limites</h2>
    {main('stop', 'sl_atr', 'Stop', 2)}{main('target', 'tp_atr', 'Objectif', 3)}
    <Line name="Stop suiveur" on={!!e.trail} turn={on => exits({ trail: on ? { kind: 'atr', v: 2, start: 0 } : undefined })}>{e.trail && <>{size(e.trail, x => exits({ trail: { ...e.trail, ...x } }))}<Num label="Démarre après un gain de" v={e.trail.start ?? 0} set={start => exits({ trail: { ...e.trail!, start } })} /></>}</Line>
    <Line name="Ramener le stop à l'entrée" on={!!e.breakeven} turn={on => exits({ breakeven: on ? { kind: 'atr', v: 1 } : undefined })}>{e.breakeven && size(e.breakeven, x => exits({ breakeven: x }))}</Line>
    <Line name="Fermer par morceaux" on={!!e.partials} turn={on => exits({ partials: on ? [{ kind: 'atr', v: 1, share: .5 }] : undefined })}>{e.partials?.map((p, i) => { const put = (x: Partial<typeof p>) => exits({ partials: e.partials!.map((y, k) => k === i ? { ...y, ...x } : y) })
      return <div className="row" key={i}>{size(p, put)}<Num label="Part fermée (%)" v={Math.round(p.share * 100)} min={1} max={99} step={1} set={v => put({ share: v / 100 })} />{e.partials!.length > 1 && <button className="ghost" aria-label="Retirer ce morceau" onClick={() => exits({ partials: e.partials!.filter((_, k) => k !== i) })}>×</button>}</div> })}
      {(e.partials?.length ?? 3) < 3 && <button onClick={() => exits({ partials: [...e.partials!, { kind: 'atr', v: 2, share: .25 }] })}>Ajouter un morceau</button>}</Line>
    <Line name="Sortir après un nombre de bougies" on={!!e.bars} turn={on => exits({ bars: on ? 20 : undefined })}><Num label="Bougies" v={e.bars ?? 20} min={1} max={100000} step={1} set={bars => exits({ bars })} /></Line>
    <Line name="Horaires" on={!!h} turn={on => set({ ...spec, hours: on ? { from: '09:30', to: '16:00', zone: 'America/New_York', flat: true } : undefined })}>{h && <>
      <label>De<input type="time" value={h.from} onChange={q => q.target.value && set({ ...spec, hours: { ...h, from: q.target.value } })} /></label><label>À<input type="time" value={h.to === '24:00' ? '00:00' : h.to} onChange={q => q.target.value && set({ ...spec, hours: { ...h, to: q.target.value } })} /></label>
      <label>Heure de<select value={h.zone ?? 'UTC'} onChange={q => set({ ...spec, hours: { ...h, zone: q.target.value } })}>{ZONES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
      <label className="check"><input type="checkbox" checked={!!h.flat} onChange={q => set({ ...spec, hours: { ...h, flat: q.target.checked } })} />Tout fermer à la fin</label>
      <div className="chips">{DAYS.map((d, i) => { const l = h.days ?? [0, 1, 2, 3, 4, 5, 6], on = l.includes(i); return <button key={d} aria-pressed={on} disabled={on && l.length === 1} onClick={() => { const n = on ? l.filter(x => x !== i) : [...l, i].sort(); const { days: _, ...r } = h; set({ ...spec, hours: n.length === 7 ? r : { ...r, days: n } }) }}>{d}</button> })}</div></>}</Line>
    <Line name="Nombre de trades par jour" on={!!lim.day} turn={on => limits({ day: on ? 2 : undefined })}><Num label="Au plus" v={lim.day ?? 2} min={1} max={1000} step={1} set={day => limits({ day })} /></Line>
    <Line name="Attendre après un trade" on={!!lim.wait} turn={on => limits({ wait: on ? 5 : undefined })}><Num label="Bougies" v={lim.wait ?? 5} min={1} max={10000} step={1} set={wait => limits({ wait })} /></Line>
  </section>
}

/** Same JSON as everywhere else, filled with menus. */
export function Builder({ spec, set, catalog }: { spec: Spec; set: (s: Spec) => void; catalog: Indicator[] }) {
  const change = (side: typeof SIDES[number][0], list: Cond[]) => set({ ...spec, [side]: list })
  return <div className="builder">
    <div className="row"><label>Nom<input value={spec.name} onChange={e => set({ ...spec, name: e.target.value })} /></label><Num label="Période de l'ATR" v={spec.atr} min={1} max={500} step={1} set={atr => set({ ...spec, atr })} /></div>
    {SIDES.map(([side, title, tone]) => { const list = spec[side] ?? []
      return <section key={side} className={'side-rules ' + tone}><h2>{title}{list.length > 1 && <small>toutes ces conditions sont vraies</small>}</h2>
        {list.map((c, i) => <CondRow key={i} c={c} put={d => change(side, list.map((x, k) => k === i ? d : x))} catalog={catalog} drop={() => change(side, list.filter((_, k) => k !== i))} />)}
        <div className="row"><button disabled={list.length >= 10} onClick={() => change(side, [...list, FIRST])}>Ajouter une condition</button><button disabled={list.length >= 10} onClick={() => change(side, [...list, { any: [FIRST, { a: { ind: 'RSI', p: { timeperiod: 14 } }, op: '<', b: 30 }] }])}>Ajouter un choix (ou)</button></div></section> })}
    <Outs spec={spec} set={set} />
  </div>
}
