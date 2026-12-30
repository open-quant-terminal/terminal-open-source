import { useState } from 'react'
import { tr } from './lang'
import { OUTPUTS, rule, type Cond, type Indicator, type Operand, type Spec } from './api'
import { GROUPS } from './Sheets'
import { setting as word } from './words'

const PRICES: Record<string, string> = { close: 'Clôture', open: 'Ouverture', high: 'Plus haut', low: 'Plus bas', volume: 'Volume' }
const OPS = [['>', 'est au-dessus de'], ['<', 'est en dessous de'], ['cross_up', 'croise au-dessus de'], ['cross_down', 'croise en dessous de']]
const SIDES = [['long', 'Acheter quand', 'up'], ['exit_long', "Sortir de l'achat quand", 'up'], ['short', 'Vendre quand', 'down'], ['exit_short', 'Sortir de la vente quand', 'down']] as const
export const BLANK: Spec = { name: 'Ma stratégie', family: 'Perso', long: [{ a: { ind: 'RSI', p: { timeperiod: 14 } }, op: '<', b: 30 }], short: [], exit_long: [{ a: { ind: 'RSI', p: { timeperiod: 14 } }, op: '>', b: 55 }], exit_short: [], sl_atr: 2, tp_atr: 0, atr: 14 }

function Term({ x, set, catalog, label }: { x: Operand; set: (x: Operand) => void; catalog: Indicator[]; label: string }) {
  const groups = Object.entries(Object.groupBy(catalog, i => i.group)) as [string, Indicator[]][]
  const now = typeof x === 'object' ? catalog.find(i => i.name === x.ind)?.group ?? '' : '', [family, setFamily] = useState(''), shown = groups.find(([g]) => g === (family || now))
  const pick = (v: string) => set(v === '#' ? 0 : v in PRICES ? v : { ind: v, p: { ...catalog.find(i => i.name === v)?.params } })
  return <div className="term">
    <select aria-label={label} value={typeof x === 'number' ? '#' : typeof x === 'string' ? x : `@${family || now}`} onChange={e => { const v = e.target.value; if (v[0] !== '@') { setFamily(''); return pick(v) } setFamily(v.slice(1)); const first = groups.find(([g]) => g === v.slice(1))?.[1][0]; if (first) pick(first.name) }}>
      <option value="#">Un nombre</option><optgroup label="Prix">{Object.entries(PRICES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</optgroup>
      <optgroup label="Indicateurs">{groups.map(([g, list]) => <option key={g} value={`@${g}`} disabled={list[0].locked}>{`${tr(GROUPS[g] ?? g)} (${list[0].locked ? tr('flux futures requis') : list.length})`}</option>)}</optgroup></select>
    {typeof x === 'object' && <select aria-label="Indicateur" value={x.ind} onChange={e => pick(e.target.value)}>{shown?.[1].map(i => <option key={i.name} value={i.name}>{i.name}</option>)}</select>}
    {typeof x === 'number' && <input type="number" step="any" aria-label="Valeur" value={x} onChange={e => { const v = e.target.valueAsNumber; if (!Number.isNaN(v)) set(v) }} />}
    {typeof x === 'object' && <>
      {(OUTPUTS[x.ind]?.length ?? 1) > 1 && <select aria-label="Ligne" value={x.out ?? 0} onChange={e => set({ ...x, out: +e.target.value })}>{OUTPUTS[x.ind].map((o, i) => <option key={o} value={i}>{o}</option>)}</select>}
      {Object.entries(x.p ?? {}).map(([k, v]) => <label key={k}>{word(k)}<input type="number" step="any" value={v} onChange={e => { const n = e.target.valueAsNumber; if (!Number.isNaN(n)) set({ ...x, p: { ...x.p, [k]: n } }) }} /></label>)}
      <label>il y a (bougies)<input type="number" min={0} max={500} value={x.lag ?? 0} onChange={e => { const n = e.target.valueAsNumber; if (n >= 0) set({ ...x, lag: Math.round(n) }) }} /></label></>}
  </div>
}

/** One condition, chosen in menus. */
export function CondRow({ c, put, catalog, drop }: { c: Cond; put: (d: Partial<Cond>) => void; catalog: Indicator[]; drop?: () => void }) {
  return <div className="cond"><Term label="Première valeur" x={c.a} set={a => put({ a })} catalog={catalog} />
            <select aria-label="Comparaison" value={c.op} onChange={e => put({ op: e.target.value })}>{OPS.map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
            <Term label="Deuxième valeur" x={c.b} set={b => put({ b })} catalog={catalog} /><label title="1 : vrai sur cette bougie. 10 : vrai au moins une fois sur les 10 dernières.">Valable (bougies)<input type="number" min={1} max={200} value={c.within ?? 1} onChange={e => { const n = Math.round(e.target.valueAsNumber); if (n >= 1 && n <= 200) put({ within: n > 1 ? n : undefined }) }} /></label>{drop && <button className="ghost" aria-label="Retirer la condition" onClick={drop}>×</button>}
            <code>{rule(c)}</code></div>
}

/** Same JSON as everywhere else, filled with menus. */
export function Builder({ spec, set, catalog }: { spec: Spec; set: (s: Spec) => void; catalog: Indicator[] }) {
  const change = (side: typeof SIDES[number][0], list: Cond[]) => set({ ...spec, [side]: list })
  const n = (k: 'sl_atr' | 'tp_atr' | 'atr', label: string, step: number, min: number) => <label>{label}<input type="number" step={step} min={min} max={k === 'atr' ? 500 : 100} value={spec[k]} onChange={e => { const v = e.target.valueAsNumber; if (v >= min) set({ ...spec, [k]: v }) }} /></label>
  return <div className="builder">
    <div className="row"><label>Nom<input value={spec.name} onChange={e => set({ ...spec, name: e.target.value })} /></label>{n('sl_atr', 'Stop (en ATR, 0 = aucun)', 0.25, 0)}{n('tp_atr', 'Objectif (en ATR, 0 = aucun)', 0.25, 0)}{n('atr', "Période de l'ATR", 1, 1)}</div>
    {SIDES.map(([side, title, tone]) => { const list = spec[side] ?? []
      return <section key={side} className={'side-rules ' + tone}><h2>{title}{list.length > 1 && <small>toutes ces conditions sont vraies</small>}</h2>
        {list.map((c, i) => { const put = (d: Partial<Cond>) => change(side, list.map((x, k) => k === i ? { ...x, ...d } : x))
          return <CondRow key={i} c={c} put={put} catalog={catalog} drop={() => change(side, list.filter((_, k) => k !== i))} /> })}
        <button disabled={list.length >= 10} onClick={() => change(side, [...list, { a: 'close', op: '>', b: { ind: 'SMA', p: { timeperiod: 50 } } }])}>Ajouter une condition</button></section> })}
  </div>
}
