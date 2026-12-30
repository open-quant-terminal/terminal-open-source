import { Play, Trash2 } from 'lucide-react'
import { useSyncExternalStore, type MouseEvent } from 'react'
import type { View } from './App'
import { lang, tr } from './lang'

/** Designs still to be chosen, compared at their real place. The bar shows only on the screens concerned. */
export type Pick = 'E' | 'F' | 'G'
type Item = { id: number; name: string; views: View[]; of: [Pick, string][] }
export const ITEMS: Item[] = [{ id: 11, name: 'Exemples pour Claude', views: ['ai'], of: [['E', 'Six demandes prêtes'], ['F', 'Une demande à écrire'], ['G', 'Selon ce que tu veux faire']] }]

type Box = { on: boolean; picks: Record<number, Pick> }
const KEY = 'designs', heard = new Set<() => void>()
const load = (): Box => { let s: Partial<Box> = {}; try { s = JSON.parse(localStorage.getItem(KEY) ?? '{}') ?? {} } catch { /* unreadable: start again */ } const asked = new URLSearchParams(location.search).get('designs'); return { on: asked ? asked !== '0' : !!s.on, picks: s.picks ?? {} } }
let box = load()
const put = (d: Partial<Box>) => { box = { ...box, ...d }; localStorage.setItem(KEY, JSON.stringify(box)); heard.forEach(f => f()) }
if (new URLSearchParams(location.search).has('designs')) put({})
const listen = (f: () => void) => { heard.add(f); return () => { heard.delete(f) } }
export const useDesigns = () => useSyncExternalStore(listen, () => box)
export const compare = (on: boolean) => put({ on })
/** The design chosen for one item, the first one by default. */
const chosen = (b: Box, i: Item) => i.of.some(o => o[0] === b.picks[i.id]) ? b.picks[i.id] : i.of[0][0]
export const useDesign = (id: number): Pick => chosen(useDesigns(), ITEMS.find(i => i.id === id)!)
/** Is there something to compare on this screen? */
export const useBar = (view: View) => useDesigns().on && ITEMS.some(i => i.views.includes(view))

/** The bar of the comparison, above the status line. */
export function DesignBar({ view }: { view: View }) {
  const b = useDesigns(), here = ITEMS.filter(i => i.views.includes(view))
  if (!b.on || !here.length) return null
  return <aside className="dv-bar" aria-label="Comparer les designs"><div className="dv-items">{here.map(i => <div key={i.id}><b>{i.name}</b><div className="dv-pick" role="group" aria-label={i.name}>{i.of.map(([k, about]) => <button key={k} aria-pressed={chosen(b, i) === k} onClick={() => put({ picks: { ...b.picks, [i.id]: k } })}><b>{k}</b>{` ${tr(about)}`}</button>)}</div></div>)}</div><button onClick={() => put({ on: false })}>Fermer</button></aside>
}

/** Opens a backtest from a list. */
export const Go = ({ run }: { run: (e: MouseEvent) => void }) => <button className="dv-go" title="Lancer le backtest" onClick={run}><Play size={11} fill="currentColor" />Tester</button>
/** Takes something off a list. */
export function Drop({ run, name }: { run: () => void; name?: string }) { const label = name ? `${tr('Retirer')} ${name}` : 'Retirer'; return <button className="dv-bin" title={label} aria-label={label} onClick={run}><Trash2 size={14} /></button> }
/** Pauses and starts again. */
export const Switch = ({ on, name, run }: { on: boolean; name: string; run: () => void }) => <button className="dv-switch" role="switch" aria-checked={on} aria-label={name} title={on ? lang === 'fr' ? 'Couper' : 'Turn off' : 'Rallumer'} onClick={run} />
