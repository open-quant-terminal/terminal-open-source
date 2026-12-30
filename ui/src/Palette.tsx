import { useEffect, useMemo, useRef, useState } from 'react'
import { api, type Spec } from './api'

export type Action = { group: string; label: string; hint?: string; run: () => void }
const flat = (s: string) => s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase()

/** Everything reachable from the keyboard: screens, data, indicators, strategies. */
export function Palette({ actions, pick, close }: { actions: Action[]; pick: (s: Spec) => void; close: () => void }) {
  const [q, setQ] = useState(''), [at, setAt] = useState(0), [lib, setLib] = useState<Spec[]>([])
  const box = useRef<HTMLDialogElement>(null), list = useRef<HTMLDivElement>(null)
  useEffect(() => { box.current!.showModal(); api<Spec[]>('/library').then(setLib).catch(() => {}) }, [])
  const hits = useMemo(() => {
    const words = flat(q).split(/\s+/).filter(Boolean), all: Action[] = [...actions, ...lib.map(s => ({ group: 'Stratégies', label: s.name, hint: s.family, run: () => pick(s) }))]
    const ok = all.filter(a => words.every(w => flat(`${a.label} ${a.hint ?? ''} ${a.group}`).includes(w)))
    return (words.length ? ok.sort((a, b) => +flat(b.label).startsWith(words[0]) - +flat(a.label).startsWith(words[0])) : ok.filter(a => a.group !== 'Stratégies' && a.group !== 'Indicateurs')).slice(0, 40)
  }, [q, lib, actions])
  useEffect(() => { list.current?.querySelector('.on')?.scrollIntoView({ block: 'nearest' }) }, [at])
  const go = (a?: Action) => { if (a) { close(); a.run() } }
  return <dialog ref={box} className="palette" aria-label="Recherche rapide" onClose={close} onClick={e => e.target === box.current && close()}>
    <input autoFocus type="text" placeholder="Écran, indicateur, stratégie, données…" aria-label="Recherche rapide" value={q} onChange={e => { setQ(e.target.value); setAt(0) }}
      onKeyDown={e => { if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); setAt((at + (e.key === 'ArrowDown' ? 1 : -1) + hits.length) % (hits.length || 1)) } if (e.key === 'Enter') go(hits[at]) }} />
    <div ref={list} className="hits">{hits.map((a, i) => <button key={a.group + a.label + i} className={i === at ? 'on' : ''} onPointerMove={() => at !== i && setAt(i)} onClick={() => go(a)}><b>{a.label}</b><span>{a.hint}</span><small>{a.group}</small></button>)}{!hits.length && <p className="muted pad">Rien trouvé.</p>}</div>
    <footer><kbd>↑</kbd><kbd>↓</kbd> choisir <kbd>↵</kbd> ouvrir <kbd>esc</kbd> fermer</footer></dialog>
}
