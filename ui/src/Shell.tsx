import { ListTree, Waypoints, Activity, NotebookPen, FileCode2, BellRing, Bookmark, PanelLeft, Moon, Sun, BookOpen, Bot, ChartCandlestick, ChartLine, CalendarRange, ChartPie, Gavel, Globe, LayoutDashboard, Microscope, PencilRuler, Plug, Radio, Search, SlidersHorizontal, StepForward, Telescope, Trophy, type LucideIcon } from 'lucide-react'
import { lookNow, onLook, setLook } from './design'
import { lang, setLang } from './lang'
import { compare, useDesigns } from './Variants'
import { useEffect, useRef, useState, useSyncExternalStore, type ReactNode } from 'react'

/** The frame of the software: menus, pages, main action. A screen adds its own menus with `useMenus`. */
export type Entry = { label: string; keys?: string; run: () => void; on?: boolean; off?: boolean } | null
export type Menu = [string, Entry[]]
type Own = { menus: Menu[]; main?: { label: string; run: () => void; off?: boolean } }
const none: Own = { menus: [] }
let bar = none
const heard = new Set<() => void>()
const put = (b: Own) => { bar = b; heard.forEach(f => f()) }
export function useMenus(b: Own, deps: unknown[]) {
  useEffect(() => put(b), deps)
  useEffect(() => () => put(none), [])
}

type Groups = Record<string, Record<string, string>>
const ICON: Record<string, LucideIcon> = { backtest: ChartLine, trades: ListTree, strategies: PencilRuler, mine: Bookmark, analysis: Microscope, optimizer: SlidersHorizontal, intro: StepForward, folio: ChartPie, prop: Trophy, paper: Radio, chart: ChartCandlestick, cockpit: LayoutDashboard, sheets: BookOpen, macro: Globe, tribunal: Gavel, season: CalendarRange, goal: Telescope, alerts: BellRing, lane: Waypoints, flow: Activity, journal: NotebookPen, export: FileCode2, data: Plug, ai: Bot }

/** The toolbar: every screen, by family. */
export const Rail = ({ view, go, groups, wide, pin }: { view: string; go: (id: string) => void; groups: Groups; wide: boolean; pin: () => void }) => <nav className="dock" aria-label="Écrans">{Object.entries(groups).map(([name, pages]) => <section key={name}><h2>{name}</h2>
  {Object.entries(pages).map(([id, label]) => { const I = ICON[id]; return <button key={id} aria-current={id === view ? 'page' : undefined} onClick={() => go(id)}><I size={17} strokeWidth={1.7} /><span>{label}</span></button> })}</section>)}
  <button className="pin" aria-pressed={wide} onClick={pin}><PanelLeft size={17} strokeWidth={1.7} /><span>{wide ? 'Réduire' : 'Afficher les noms'}</span></button></nav>

export function Shell({ file, groups, view, go, find, children }: { file: Entry[]; groups: Groups; view: string; go: (id: string) => void; find: () => void; children?: ReactNode }) {
  const b = useSyncExternalStore(f => { heard.add(f); return () => { heard.delete(f) } }, () => bar), [open, setOpen] = useState(-1), box = useRef<HTMLDivElement>(null)
  const designs = useDesigns(), own = b.menus.find(m => m[0] === 'Fichier')?.[1]
  const menus: Menu[] = [['Fichier', own ? [...own, null, ...file] : file], ...b.menus.filter(m => m[0] !== 'Fichier'), ['Écrans', Object.values(groups).flatMap((g, i): Entry[] => [...(i ? [null] : []), ...Object.entries(g).map(([id, label]) => ({ label, on: id === view, run: () => go(id) }))]).concat([null, { label: 'Comparer les designs', on: designs.on, run: () => compare(!designs.on) }])]]
  useEffect(() => {
    if (open < 0) return
    const out = (e: Event) => { if (!box.current?.contains(e.target as Node)) setOpen(-1) }, key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(-1)
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); e.stopPropagation(); setOpen((open + (e.key === 'ArrowRight' ? 1 : menus.length - 1)) % menus.length) }
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); e.stopPropagation(); const l = [...box.current!.querySelectorAll<HTMLButtonElement>('[role=menu] button:not(:disabled)')], i = l.indexOf(document.activeElement as HTMLButtonElement); l[(i + (e.key === 'ArrowDown' ? 1 : l.length - 1) + (i < 0 && e.key === 'ArrowUp' ? 1 : 0)) % l.length]?.focus() }
    }
    addEventListener('pointerdown', out); addEventListener('keydown', key, true)
    return () => { removeEventListener('pointerdown', out); removeEventListener('keydown', key, true) }
  }, [open, menus.length])
  const { theme } = useSyncExternalStore(onLook, lookNow)
  return <header className="sh">
    <svg className="sh-mark" viewBox="0 0 20 20" aria-hidden="true"><rect width="20" height="20" rx="4.5" /><path d="M5 6l4 4-4 4M11 14h4.5" /></svg>
    <div className="sh-menus" role="menubar" ref={box}>{menus.map(([name, items], i) => <div key={name}>
      <button role="menuitem" aria-haspopup="menu" aria-expanded={open === i} onClick={() => setOpen(open === i ? -1 : i)} onPointerEnter={() => open >= 0 && setOpen(i)}>{name}</button>
      {open === i && <div role="menu" className="sh-menu">{items.map((e, k) => e ? <button key={k} role="menuitem" disabled={e.off} onClick={() => { setOpen(-1); e.run() }}><i>{e.on ? '✓' : ''}</i><span>{e.label}</span>{e.keys && <kbd>{e.keys}</kbd>}</button> : <hr key={k} />)}</div>}
    </div>)}</div>
    <div className="sh-lead">{children}</div>
    <div className="sw" role="group" aria-label="Langue">{(['fr', 'en'] as const).map(l => <button key={l} aria-pressed={lang === l} title={l === 'fr' ? 'Français' : 'English'} onClick={() => l !== lang && setLang(l)}>{l.toUpperCase()}</button>)}</div>
    <div className="sw" role="group" aria-label="Fond">{([['dark', 'Fond noir', Moon], ['light', 'Fond blanc', Sun]] as const).map(([k, l, I]) => <button key={k} aria-pressed={theme === k} aria-label={l} title={l} onClick={() => setLook({ theme: k })}><I size={14} /></button>)}</div>
    <button className="sh-find" aria-label="Chercher partout" title="Chercher partout (⌘K)" onClick={find}><Search size={15} /></button>
    {b.main && <button className="sh-main" disabled={b.main.off} onClick={b.main.run}>{b.main.label}</button>}
  </header>
}
