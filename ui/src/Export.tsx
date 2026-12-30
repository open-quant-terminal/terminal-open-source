import { useEffect, useRef, useState } from 'react'
import { Copy, Download, ExternalLink, FileDown, Upload } from 'lucide-react'
import { api, day, num, pct } from './api'
import type { Ctx } from './App'
import { Core } from './Core'
import { Empty, Group, Tabs, Tile, title } from './Kit'
import { lang, tr } from './lang'
import { Before } from './Designs'

type Cover = { label: string; count: number; total: number; names?: string[]; refused?: string[] }
type Out = { target: string; label: string; file: string; code: string; warnings: string[]; check?: { bars: number; trades: number; exported: number; same: number; ok: boolean; text: string } }
type Leg = { entry_time: string; exit_time: string; entry: number; exit: number; reason: string } | null
type Row = { state: 'matched' | 'missing' | 'extra'; side: number; ours: Leg; platform: Leg; entry_gap?: number; exit_gap?: number; same_exit?: boolean; cause: string | null }
type Match = { platform: string; ours: number; theirs: number; matched: number; missing: number; extra: number; same_exit: number; share: number; median_entry_gap_bps: number | null; causes: { id: string; count: number; text: string }[]; rows: Row[]; summary: string[] }
const HOW: Record<string, string[]> = {
  python: ['Enregistre le fichier dans un dossier.', 'Installe Python, puis numpy et pandas.', 'Lance-le avec un fichier de prix en CSV : il rejoue le backtest et écrit ses trades.'],
  pine: ['Dans TradingView, ouvre l\'éditeur Pine et colle le code.', 'Ajoute-le au graphique, sur le même marché et la même unité de temps.', 'Dans le testeur de stratégie, exporte la liste des trades en CSV et compare-la ici.'],
  mql5: ['Dans MetaEditor, crée un Expert Advisor, colle le code et compile.', 'Lance-le dans le testeur de stratégie de MetaTrader 5.', 'Enregistre le rapport, puis compare-le ici.'],
  ninjascript: ['Dans NinjaTrader, ouvre l\'éditeur NinjaScript, crée une stratégie et colle le code.', 'Compile, puis lance le Strategy Analyzer.', 'Exporte l\'onglet Trades en CSV et compare-le ici.'] }
const ORDER = ['pine', 'mql5', 'ninjascript', 'python'], PLACE: Record<string, string> = { pine: 'TradingView', mql5: 'MetaTrader 5', ninjascript: 'NinjaTrader 8', python: 'Python' }
const STATE: Record<Row['state'], [string, string]> = { matched: ['Retrouvé', 'up'], missing: ['Absent là-bas', 'down'], extra: ['En trop là-bas', 'warn'] }
const file = (name: string, text: string) => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type: 'text/plain' })); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000) }

export function Export(c: Ctx) {
  const [cover, setCover] = useState<Record<string, Cover>>(), [target, setTarget] = useState('pine'), [out, setOut] = useState<Out>(), [why, setWhy] = useState(''), [busy, setBusy] = useState(true), [copied, setCopied] = useState(false), [match, setMatch] = useState<Match>(), [only, setOnly] = useState('diff'), pick = useRef<HTMLInputElement>(null)
  const body = { dataset: c.dataset, spec: c.spec, money: c.money }, key = JSON.stringify(body)
  useEffect(() => { api<Record<string, Cover>>('/export/targets').then(setCover).catch(c.fail) }, [])
  useEffect(() => { setMatch(undefined) }, [key])
  useEffect(() => { if (!c.spec) return; let on = true; setBusy(true); setWhy(''); setCopied(false)
    api<Out>('/export', { ...body, target, lang }).then(r => on && setOut(r)).catch(e => { if (on) { setOut(undefined); setWhy(e.message) } }).finally(() => on && setBusy(false)); return () => { on = false } }, [key, target])
  const compare = (f?: File) => { if (!f) return; const d = new FormData(); d.append('file', f); d.append('test', key); setBusy(true); api<Match>('/export/compare', d).then(setMatch).catch(c.fail).finally(() => setBusy(false)) }
  if (!c.spec) return <Empty>Choisis d'abord une stratégie dans Backtest.</Empty>
  const copy = () => out && navigator.clipboard.writeText(out.code).then(() => setCopied(true)), foot = `${title(c.dataset)}, ${c.spec.name}. ${tr(target === 'mql5' || target === 'ninjascript' ? "Le robot n'envoie aucun ordre réel tant que tu ne changes pas son réglage de sécurité." : "Ce code ne passe aucun ordre réel : il rejoue la stratégie et la dessine.")}`
  const k = out?.check, rows = match?.rows.filter(r => only === 'all' || (only === 'diff' ? r.state !== 'matched' || !r.same_exit : r.state === only)) ?? []
  return <div className="sx-inst rows"><div className="sx-ribbon">
      <Group name="Plateforme">{Object.entries(cover ?? {}).sort(([a], [b]) => ORDER.indexOf(a) - ORDER.indexOf(b)).map(([id, x]) => <button key={id} className="goal two" aria-pressed={id === target} title={`${num(x.count, 0)} / ${num(x.total, 0)} ${tr('indicateurs exportables')}`} onClick={() => setTarget(id)}><b>{PLACE[id] ?? x.label}</b><small>{x.label}</small></button>)}</Group>
      <Group name="Code"><button className="primary tall" disabled={!out || busy} onClick={() => out && file(out.file, out.code)}><Download size={14} />Télécharger</button><button className="tall" disabled={!out || busy} onClick={copy}><Copy size={14} />{copied ? 'Copié' : target === 'pine' ? 'Copier le Pine Script' : 'Copier'}</button>{target === 'pine' && <a className="button tall" href="https://www.tradingview.com/chart/" target="_blank" rel="noreferrer noopener"><ExternalLink size={14} />Ouvrir TradingView</a>}</Group>
      <Group name="Comparer les trades"><button className="tall" onClick={() => api<{ file: string; csv: string }>('/export/trades', body).then(r => file(r.file, r.csv)).catch(c.fail)}><FileDown size={14} />Mes trades en CSV</button><button className="tall" disabled={busy} onClick={() => pick.current?.click()}><Upload size={14} />Déposer ceux de la plateforme</button><input ref={pick} type="file" hidden accept=".csv,.txt,.html,.htm" onChange={e => { compare(e.target.files?.[0]); e.target.value = '' }} /></Group></div>
    <div className={'sx-page p-export' + (match ? ' matched' : '')}>
      <Tile name={out && !why ? out.file : 'Code'} area="co" note={out ? `${out.code.split('\n').length} ${tr('lignes')}` : undefined}>{why ? <Empty>{why}</Empty> : out ? <pre className="source" tabIndex={0}>{out.code.split('\n').map((l, i) => <span key={i} className={/^\s*(#|\/\/)/.test(l) ? 'note-line' : ''}><i>{i + 1}</i><code>{l || ' '}</code>{'\n'}</span>)}</pre> : <Empty>Écriture du code…</Empty>}</Tile>
      {match ? <><Tile name={match.platform} area="ch"><div className="export-core"><Core tone={match.share > .9 ? 'up' : match.share > .5 ? 'warn' : 'down'} small="Trades retrouvés" big={pct(match.share, 0)} note={`${match.matched} / ${match.matched + match.missing}`} nodes={[
          { name: 'Terminal', value: num(match.ours, 0), note: 'trades', tone: '' }, { name: match.platform, value: num(match.theirs, 0), note: 'trades', tone: '' }, { name: 'Même sortie', value: num(match.same_exit, 0), note: 'parmi les retrouvés', tone: 'up' },
          { name: 'Absents là-bas', value: num(match.missing, 0), note: 'seulement ici', tone: match.missing ? 'down' : 'up' }, { name: 'En trop là-bas', value: num(match.extra, 0), note: 'seulement là-bas', tone: match.extra ? 'warn' : 'up' }, { name: "Écart à l'entrée", value: num(match.median_entry_gap_bps), note: 'points de base', tone: '' }]} /></div></Tile>
        <Tile name="D'où viennent les écarts" area="wa"><ul className="warns">{match.summary.map(s => <li key={s}>{s}</li>)}</ul>{match.causes.length > 0 && <table><tbody>{match.causes.map(x => <tr key={x.id}><td>{x.text}</td><td className="n"><b>{num(x.count, 0)}</b></td></tr>)}</tbody></table>}</Tile>
        <Tile name="Trade par trade" area="ro" note={<Tabs list={[['diff', 'Écarts'], ['matched', 'Retrouvés'], ['all', 'Tous']]} on={only} set={setOnly} />}><table><thead><tr><th>État</th><th>Sens</th><th>Entrée</th><th className="n">Terminal</th><th className="n">{match.platform}</th><th>Sortie</th><th className="n">Terminal</th><th className="n">{match.platform}</th><th>Cause</th></tr></thead>
          <tbody>{rows.slice(0, 400).map((r, i) => { const x = r.ours ?? r.platform!; return <tr key={i}><td className={STATE[r.state][1]}>{STATE[r.state][0]}</td><td>{r.side > 0 ? 'Achat' : 'Vente'}</td><td>{day(x.entry_time)}</td><td className="n">{r.ours ? num(r.ours.entry, 4) : '–'}</td><td className="n">{r.platform ? num(r.platform.entry, 4) : '–'}</td><td>{day(x.exit_time)}</td><td className="n">{r.ours ? num(r.ours.exit, 4) : '–'}</td><td className="n">{r.platform ? num(r.platform.exit, 4) : '–'}</td><td>{match.causes.find(z => z.id === r.cause)?.text.split(':')[0].replace(/\.$/, '').trim() ?? ''}</td></tr> })}</tbody></table></Tile></>
      : <><Tile name="La preuve" area="ch">{!k ? <Empty>{why ? 'Rien à vérifier.' : 'Vérification…'}</Empty> : <div className={'match ' + (k.ok ? 'up' : 'down')}><b>{`${num(k.same, 0)} / ${num(k.trades, 0)}`}</b><span>trades identiques</span><p>{k.text}</p></div>}</Tile>
        {out && <Before place={PLACE[target]} steps={HOW[target] ?? []} notes={out.warnings} foot={foot} copy={copy} save={() => file(out.file, out.code)} copied={copied} />}</>}
    </div></div>
}
