import { ArrowDown, ArrowUp, Bookmark, BookmarkCheck, Download, FolderInput, PencilRuler, Play, Search as Loupe, StickyNote, Trash2 } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { api, day, num, pct, rule, runJob, type Money, type Spec } from './api'
import type { Ctx } from './App'
import { Bar, Empty, Place, Rules, Tile, keptNow, loadKept, title, tone, twin, useJob, useKept, type Kept } from './Kit'
import { lang, tr } from './lang'
import { family } from './words'
import { Drop } from './Variants'

/** Figures of one saved strategy, in the background: the end of the period kept unseen stays out. */
const measure = (dataset: string, ids: string[], money: Money, unseen: number) => runJob('/jobs/measure', { dataset, ids, money, unseen }, () => {}).then(loadKept)

/** The button that keeps the strategy on screen, the same everywhere. */
export function Keeper({ spec, save, cls = 'tool' }: { spec?: Spec; save: () => void; cls?: string }) {
  const list = useKept(), known = twin(spec, list), I = known ? BookmarkCheck : Bookmark
  return <button className={cls + (known ? ' kept' : '')} disabled={!spec} onClick={save} title={known ? 'Déjà dans Mes stratégies. Clique pour changer son nom ou sa note.' : 'Garder cette stratégie dans Mes stratégies (⌘S)'}><I size={15} /><span>{known ? 'Enregistrée' : 'Enregistrer'}</span></button>
}

export function SaveDialog({ spec, close, c }: { spec: Spec; close: () => void; c: Ctx }) {
  const list = useKept() ?? [], known = twin(spec, list), from = known ? undefined : list.find(k => k.spec.id === spec.id) ?? list.find(k => k.spec.name === spec.name)
  const free = (n: string) => { let k = 2, out = n; while (list.some(x => x.spec.name === out)) out = `${n} (${k++})`; return out }
  const [over, setOver] = useState(!!from), [name, setName] = useState(known?.spec.name ?? spec.name), [note, setNote] = useState((known ?? from)?.note ?? ''), [busy, setBusy] = useState(false), [bad, setBad] = useState('')
  const put = async () => {
    setBusy(true)
    try {
      const s = await api<Spec>('/saved', { spec, name, note, replace: known?.spec.id ?? (over ? from?.spec.id : null) })
      await loadKept(); if (c.spec && twin(c.spec, over && from ? [{ spec }, from] : [{ spec }])) c.setSpec(s)
      if (c.dataset && !keptNow()?.find(k => k.spec.id === s.id)?.measure) measure(c.dataset, [s.id!], c.money, c.unseen).catch(() => {})
      close()
    } catch (e) { setBad((e as Error).message); setBusy(false) }
  }
  return <dialog className="keep-box" aria-label="Enregistrer la stratégie" ref={d => { if (d && !d.open) d.showModal() }} onClose={close} onClick={e => { if (e.target === e.currentTarget) close() }}>
    <form onSubmit={e => { e.preventDefault(); put() }}><h1>{known ? 'Stratégie enregistrée' : 'Enregistrer la stratégie'}</h1>
      {from && <div className="choices">{([[true, `${tr('Remplacer')} « ${from.spec.name} »`, 'Les nouvelles règles prennent sa place'], [false, 'Garder les deux', "Une nouvelle ligne, l'ancienne reste"]] as const).map(([v, l, about]) => <button type="button" key={l} aria-pressed={over === v} onClick={() => { setOver(v); setName(v ? from.spec.name : free(from.spec.name)) }}><b>{l}</b><span>{about}</span></button>)}</div>}
      <label>Nom<input autoFocus value={name} maxLength={120} onChange={e => setName(e.target.value)} onFocus={e => e.target.select()} /></label>
      <label>Commentaire<textarea rows={3} maxLength={4000} value={note} placeholder="Pourquoi tu la gardes, ce qu'il reste à vérifier…" onChange={e => setNote(e.target.value)} /></label>
      {bad && <p className="warn">{bad}</p>}
      <footer><button type="button" onClick={close}>Annuler</button><button className="primary" disabled={busy || !name.trim()}>Enregistrer</button></footer></form></dialog>
}

const Curve = ({ v, big }: { v: number[]; big?: boolean }) => {
  const W = big ? 400 : 120, H = big ? 120 : 26, lo = Math.min(1, ...v), hi = Math.max(1, ...v), y = (x: number) => 3 + (hi - x) / (hi - lo || 1) * (H - 6), d = v.map((x, i) => `${i ? 'L' : 'M'}${(i / (v.length - 1 || 1) * W).toFixed(1)} ${y(x).toFixed(1)}`).join('')
  return <svg className={'curve ' + tone(v.at(-1)! - 1)} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden="true">{big && v.length > 1 && <path className="area" d={`${d}L${W} ${H}L0 ${H}Z`} />}<path className="zero" d={`M0 ${y(1)}H${W}`} /><path d={d} /></svg>
}

const COLS = [['name', 'Nom'], ['dataset', 'Mesurée sur'], ['total_return', 'Rendement'], ['sharpe', 'Sharpe'], ['max_drawdown', 'Drawdown max'], ['profit_factor', 'Facteur de profit'], ['trades', 'Trades'], ['saved', 'Enregistrée le']] as const
type Col = typeof COLS[number][0]

/** The strategies kept by the user, with their figures on one market. */
export function Saved(c: Ctx) {
  const list = useKept(), [q, setQ] = useState(''), [by, setBy] = useState<[Col, boolean]>(['saved', true]), [pick, setPick] = useState(''), [gone, setGone] = useState<Kept>()
  useEffect(() => { loadKept().catch(c.fail) }, [])
  const job = useJob<{ count: number }>('measure', c.fail)
  useEffect(() => { if (job.result && !job.busy) loadKept().catch(c.fail) }, [job.result, job.busy])
  const rows = useMemo(() => {
    const [k, down] = by, v = (x: Kept): string | number => k === 'name' ? x.spec.name.toLowerCase() : k === 'saved' ? x.saved ?? '' : k === 'dataset' ? x.measure?.dataset ?? '' : x.measure?.[k] ?? -Infinity
    return (list ?? []).filter(x => `${x.spec.name} ${x.note} ${family(x.spec.family)} ${[...x.spec.long, ...x.spec.short].map(rule).join(' ')}`.toLowerCase().includes(q.toLowerCase())).sort((a, b) => (v(a) < v(b) ? -1 : v(a) > v(b) ? 1 : 0) * (down ? -1 : 1))
  }, [list, q, by])
  const on = rows.find(x => x.spec.id === pick) ?? rows.find(x => x === twin(c.spec, rows)) ?? rows[0], open = (s: Spec) => { c.setSpec(s); c.go('backtest') }
  const drop = async (k: Kept) => { await api(`/mine/${k.spec.id}/remove`, {}); setGone(k); await loadKept() }
  const bring = async (k: Kept) => { await api('/mine', { specs: [k.spec] }); setGone(undefined); await loadKept() }
  const send = (l: Kept[]) => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(l.map(({ spec, note }) => ({ ...spec, note })), null, 2)], { type: 'application/json' })); a.download = l.length === 1 ? `${l[0].spec.name.replace(/[^\p{L}\p{N}]+/gu, '-')}.json` : 'strategies.json'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000) }
  const take = async (f: File) => {
    const found = [JSON.parse(await f.text())].flat() as (Spec & { note?: string })[]
    for (const { note, ...spec } of found) await api('/saved', { spec, name: spec.name || f.name.replace(/\.json$/, ''), note })
    await loadKept(); if (c.dataset) all()
  }
  const all = () => job.start('/jobs/measure', { dataset: c.dataset, ids: (keptNow() ?? []).map(k => k.spec.id), money: { ...c.money, currency: undefined }, unseen: c.unseen })
  const m = on?.measure, unsaved = c.spec && list && !twin(c.spec, list)
  return <div className="sx-inst">
    <div className="tools-bar"><label className="seek"><Loupe size={14} /><input type="search" aria-label="Chercher" placeholder="Nom, indicateur, note…" value={q} onChange={e => setQ(e.target.value)} /></label>
      <div className="subject"><small>Marché</small><Place s={{ dataset: c.dataset, datasets: c.datasets, setDataset: c.openDataset }} /></div>
      <label className="cz-sort">Trier par<select value={by[0]} onChange={e => { const k = e.target.value as Col; setBy([k, k !== 'name' && k !== 'dataset']) }}>{COLS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select><button className="tool" title="Inverser l'ordre" aria-label="Inverser l'ordre" onClick={() => setBy([by[0], !by[1]])}>{by[1] ? <ArrowDown size={15} /> : <ArrowUp size={15} />}</button></label>
      <button className="tool" disabled={!list?.length || !c.dataset || job.busy} onClick={all}><Play size={15} />{job.busy ? `${tr('Calcul')} ${pct(job.share, 0)}` : 'Tester toutes sur ce marché'}</button>
      <nav aria-label="Fichiers"><label className="tool file"><FolderInput size={15} /><span>Importer</span><input type="file" accept=".json" onChange={e => { const f = e.target.files?.[0]; if (f) take(f).catch(c.fail); e.target.value = '' }} /></label>
        <button className="tool" disabled={!rows.length} onClick={() => send(rows)}><Download size={15} /><span>Tout exporter</span></button></nav></div>
    {unsaved && <div className="seal"><Bookmark size={16} /><b>{c.spec!.name}</b><span className="grow">La stratégie ouverte n'est pas encore enregistrée.</span><button className="primary" onClick={() => c.save()}>Enregistrer</button></div>}
    {gone && <div className="seal"><Trash2 size={16} /><b>{gone.spec.name}</b><span className="grow">Retirée de la liste.</span><button onClick={() => bring(gone).catch(c.fail)}>Annuler</button><button className="ghost" aria-label="Fermer" onClick={() => setGone(undefined)}>×</button></div>}
    {job.busy && <Bar value={job.share} />}
    {!list ? <Empty>Chargement…</Empty> : !list.length ? <div className="start"><h1>Aucune stratégie enregistrée</h1><ol>
        <li><b>Crée une stratégie</b><span>En une phrase, ou avec les indicateurs de ton choix.</span><button onClick={() => c.go('strategies')}>Créer une stratégie</button></li>
        <li><b>Clique sur Enregistrer</b><span>Le bouton est en haut de tous les écrans, à côté du nom de la stratégie.</span></li>
        <li><b>Retrouve-la ici</b><span>Avec ses règles, tes notes et ses résultats sur le marché de ton choix.</span></li></ol></div>
    : <div className="sx-page p-mine"><Tile name="Mes stratégies" area="a" note={String(rows.length)}>{!rows.length ? <Empty>Aucune stratégie ne correspond.</Empty> : <div className="cz-strats">{rows.map(x => { const f = x.measure, cells: [string, string, string?][] = [['Rendement', pct(f?.total_return), tone(f?.total_return)], ['Sharpe', num(f?.sharpe)], ['Drawdown max', pct(f?.max_drawdown)], ['Trades', f?.trades == null ? '–' : num(f.trades, 0)]]
          return <article key={x.spec.id} className={'cz-strat' + (x === on ? ' on' : '')} tabIndex={0} aria-label={x.spec.name} onClick={() => setPick(x.spec.id!)} onDoubleClick={() => open(x.spec)} onKeyDown={e => e.key === 'Enter' && e.target === e.currentTarget && setPick(x.spec.id!)}>
            <div className="cz-who"><b>{x.spec.name}</b><span>{(x.spec.long.length ? x.spec.long : x.spec.short).map(rule).join(', ')}</span><small>{[f ? title(f.dataset) : '', x.saved?.slice(0, 10) ?? ''].filter(Boolean).join(', ')}</small>{x.note.trim() ? <p><StickyNote size={13} /><q>{[[x.note.trim()]]/* nested so that the user's words are neither translated nor changed */}</q></p> : <button className="cz-add" onClick={e => { e.stopPropagation(); c.save(x.spec) }}><StickyNote size={13} />Ajouter un commentaire</button>}</div>
            {f?.error ? <p className="cz-none warn">{f.error}</p> : f?.curve ? <Curve v={f.curve} big /> : <p className="cz-none">Pas encore testée sur un marché</p>}
            <dl>{cells.map(([k, v, cls]) => <div key={k}><dt>{k}</dt><dd className={cls}>{v}</dd></div>)}</dl>
            <button className="cz-open" onClick={e => { e.stopPropagation(); open(x.spec) }}>Ouvrir</button></article> })}</div>}</Tile>
      {on && <Tile name="Fiche" area="b" cls="pad" note={family(on.spec.family)}><div className="mine-card" key={on.spec.id}><h1>{on.spec.name}</h1>
        <div className="finish"><button className="primary" onClick={() => open(on.spec)}>Ouvrir le backtest</button><button onClick={() => c.edit(on.spec)}><PencilRuler size={13} />Modifier les règles</button><button onClick={() => c.save(on.spec)}>Renommer</button><button onClick={() => send([on])}>Exporter</button><Drop name={on.spec.name} run={() => drop(on).catch(c.fail)} /></div>
        {m?.curve && <><Curve v={m.curve} big /><dl className="facts"><div><dt>Rendement</dt><dd className={tone(m.total_return)}>{pct(m.total_return)}</dd></div><div><dt>Sharpe</dt><dd>{num(m.sharpe)}</dd></div><div><dt>Drawdown max</dt><dd>{pct(m.max_drawdown)}</dd></div><div><dt>Facteur de profit</dt><dd>{num(m.profit_factor)}</dd></div><div><dt>Gagnants</dt><dd>{pct(m.win_rate)}</dd></div><div><dt>Trades</dt><dd>{m.trades}</dd></div></dl>
          <p className="muted">{`${title(m.dataset)}, ${tr('du')} ${m.start?.slice(0, 10)} ${lang === 'fr' ? 'au' : 'to'} ${m.end?.slice(0, 10)}. ${tr('La période jamais vue reste à part.')}`}</p></>}
        {!m && <p className="muted">Pas encore mesurée : clique sur « Tester toutes sur ce marché ».</p>}
        <h2 className="sub">Règles</h2><Rules spec={on.spec} />
        <h2 className="sub">Commentaire</h2><Note k={on} fail={c.fail} />{on.saved && <p className="muted">{`${tr('Enregistrée le')} ${day(on.saved)}`}</p>}</div></Tile>}</div>}
  </div>
}

/** Saved when the pen leaves the page. */
function Note({ k, fail }: { k: Kept; fail: (e: unknown) => void }) {
  const [v, setV] = useState(k.note)
  return <textarea className="full" rows={4} maxLength={4000} aria-label="Note" value={v} placeholder="Pourquoi tu la gardes, ce qu'il reste à vérifier…" onChange={e => setV(e.target.value)} onBlur={() => { if (v !== k.note) api('/saved', { spec: k.spec, name: k.spec.name, note: v }).then(loadKept).catch(fail) }} />
}
