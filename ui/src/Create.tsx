import { find } from './find'
import { Blocks, LibraryBig, MessageSquareText, Plus, SlidersHorizontal } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { api, type Indicator, type Spec } from './api'
import type { Ctx } from './App'
import { BLANK, Builder } from './Builder'
import { Empty, Keep, Rules, Tile, title } from './Kit'
import { lang, tr } from './lang'
import { Library } from './Library'
import { GROUPS as FAMILY } from './Sheets'
import { setting as word } from './words'
import { Say } from './Writer'

export type Market = { id: string; label: string; kind: string }
export type Markets = { kinds: Record<string, string>; markets: Market[]; styles: string[] }

export function MarketPick({ markets, value, set, own }: { markets?: Markets; value: string; set: (v: string) => void; own?: string }) {
  return <select aria-label="Marché" value={value} onChange={e => set(e.target.value)}>
    {own && <option value="">{own}</option>}
    {markets && Object.entries(markets.kinds).map(([k, label]) => <optgroup key={k} label={label}>{markets.markets.filter(m => m.kind === k).map(m => <option key={m.id} value={m.id}>{m.label}</option>)}</optgroup>)}</select>
}

const WAYS = [['say', 'Décrire ou coller', 'Une phrase, ou ton script Pine, MQL5, Python', MessageSquareText], ['pick', 'Assembler', 'Choisir ses indicateurs', Blocks], ['menus', 'Réglage fin', 'Chaque condition à la main', SlidersHorizontal], ['lib', 'Bibliothèque', 'Prêtes, ou générées en masse', LibraryBig]] as const

/** Ways to get a strategy, from the simplest to the most detailed. All of them give the same JSON. */
export function Create(c: Ctx) {
  const [tab, setTab] = useState<typeof WAYS[number][0]>('say'), [draft, setDraft] = useState<Spec>(c.spec ?? BLANK)
  const [markets, setMarkets] = useState<Markets>(), [market, setMarket] = useState(c.dataset ? '' : 'nasdaq'), [tf, setTf] = useState('1h'), [busy, setBusy] = useState('')
  useEffect(() => { api<Markets>('/markets').then(setMarkets).catch(c.fail) }, [])
  const test = async (spec: Spec, m = market, t = tf) => {
    setBusy(m ? 'Téléchargement des prix…' : 'Test…')
    try { if (m) await c.reload((await api<{ name: string }>('/markets/open', { market: m, tf: t })).name); c.setSpec(spec); c.go('backtest') } catch (e) { c.fail(e) } finally { setBusy('') }
  }
  const open = async () => { if (!market) return c.dataset; const { name } = await api<{ name: string }>('/markets/open', { market, tf }); await c.reload(name); return name }
  const where = <div className="where"><MarketPick markets={markets} value={market} set={setMarket} own={c.dataset ? title(c.dataset) : undefined} />
    {market && <select aria-label="Unité" value={tf} onChange={e => setTf(e.target.value)}>{c.timeframes.map(t => <option key={t}>{t}</option>)}</select>}</div>
  const edit = (s: Spec) => { const { id: _, ...x } = s; setDraft(x); setTab('menus') }
  useEffect(() => { if (c.draft) edit(c.draft.spec) }, [c.draft?.n])
  const finish = (s?: Spec, again?: () => void) => <div className="finish">{where}<button className="primary" disabled={!s || !!busy} onClick={() => s && test(s)}>{busy || 'Tester'}</button>
    {again && <button disabled={!s} onClick={again}>Modifier</button>}<button disabled={!s} onClick={() => s && c.save(s)}>Enregistrer</button></div>
  return <div className="sx-inst"><div className="ways" role="tablist">{WAYS.map(([k, l, about, I]) => <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}><I size={19} strokeWidth={1.6} /><b>{l}</b><span>{about}</span></button>)}</div>
    <Keep on={tab} show={{
      say: () => <Say c={c} finish={finish} edit={edit} place={(m, t) => { if (m) setMarket(m); if (t) setTf(t) }} open={open} />,
      pick: () => <Pick c={c} finish={finish} edit={edit} />,
      menus: () => <div className="sx-page p-make2"><Tile name="Conditions" area="a" cls="pad"><Builder spec={draft} set={setDraft} catalog={c.catalog} /></Tile><Result spec={draft}>{finish(draft)}</Result></div>,
      lib: () => <Library {...c} /> }} /></div>
}

/** The strategy obtained, at the same place whatever the way it was made. */
const Result = ({ spec, note, children, none, name = 'Stratégie obtenue' }: { spec?: Spec; note?: string; children?: React.ReactNode; none?: React.ReactNode; name?: string }) => <Tile name={name} area="b" note={note} cls={spec ? 'pad result' : ''}>{spec ? <><h1>{spec.name}</h1><Rules spec={spec} />{children}</> : none ?? <Empty>Les règles s'affichent ici, prêtes à être testées ou modifiées.</Empty>}</Tile>

type Finish = (s?: Spec, again?: () => void) => React.ReactNode

type Item = { name: string; params: Record<string, number> }
const USUAL = [['MACD', 'MACD'], ['EMA', 'Moyenne exponentielle'], ['SMA', 'Moyenne mobile'], ['RSI', 'RSI'], ['SUPERTREND', 'Supertrend'], ['BBANDS', 'Bollinger'], ['STOCH', 'Stochastique'], ['ICHIMOKU', 'Ichimoku'], ['ADX', 'ADX, force de tendance'], ['VWAP', 'VWAP'], ['DONCHIAN', 'Donchian'], ['HALFTREND', 'HalfTrend']]

/** Every indicator that can be put in a strategy, by family. */
function Pantry({ list, add }: { list: Indicator[]; add: (name: string) => void }) {
  const [g, setG] = useState(''), [q, setQ] = useState(''), groups = useMemo(() => Object.entries(FAMILY).filter(([k]) => list.some(i => i.group === k)), [list])
  const hit = q ? find(list, q) : list.filter(i => i.group === g)
  return <><h2 className="sub">Ajouter</h2><div className="pantry"><nav aria-label="Familles"><input type="search" aria-label="Chercher un indicateur" placeholder="Divergence, order block…" value={q} onChange={e => setQ(e.target.value)} />
      {[['', 'Les plus utilisés'], ...groups].map(([k, l]) => <button key={k} aria-pressed={!q && g === k} onClick={() => { setQ(''); setG(k) }}>{l}<small>{k ? list.filter(i => i.group === k).length : USUAL.length}</small></button>)}</nav>
    <div>{!q && !g ? USUAL.map(([k, l]) => <button key={k} onClick={() => add(k)}><Plus size={13} /><b>{tr(l)}</b><span>{lang === 'fr' && list.find(i => i.name === k)?.what}</span></button>) : hit.length ? hit.slice(0, 120).map(i => <button key={i.name} onClick={() => add(i.name)}><Plus size={13} /><b>{i.name.replace(/^CDL/, '')}</b><span>{lang === 'fr' ? i.what : i.label}</span></button>) : <p className="muted">Aucun indicateur ne correspond.</p>}</div></div></>
}

function Pick({ c, finish, edit }: { c: Ctx; finish: Finish; edit: (s: Spec) => void }) {
  const get = (n: string): Item => ({ name: n, params: { ...c.catalog.find(i => i.name === n)?.params } })
  const [items, setItems] = useState<Item[]>([{ name: 'MACD', params: { fastperiod: 12, slowperiod: 26, signalperiod: 9 } }, { name: 'SMA', params: { timeperiod: 50 } }])
  const [direction, setDirection] = useState('both'), [stop, setStop] = useState(2), [target, setTarget] = useState(3), [spec, setSpec] = useState<Spec>(), [why, setWhy] = useState('')
  const body = JSON.stringify({ items, direction, stop, target })
  useEffect(() => { let on = true; if (!items.length) { setSpec(undefined); return }; api<Spec>('/recipe', JSON.parse(body)).then(s => { if (on) { setSpec(s); setWhy('') } }).catch(e => { if (on) { setSpec(undefined); setWhy(e.message) } }); return () => { on = false } }, [body])
  const usable = useMemo(() => c.catalog.filter((i: Indicator) => i.role && !i.locked), [c.catalog])
  const number = (label: string, v: number, set: (v: number) => void) => <label>{label}<input type="number" min={0} max={100} step={0.25} value={v} onChange={e => { const x = e.target.valueAsNumber; if (x >= 0) set(x) }} /></label>
  return <div className="sx-page p-make2"><Tile name="Indicateurs" area="a" cls="pad">
      <p className="muted">Choisis tes indicateurs. Le premier donne le signal, les autres doivent être d'accord.</p>
      {items.map((x, n) => <div className="block" key={n}><span className="rank-no">{n + 1}</span><b>{x.name}</b><span className="muted">{n ? 'confirme' : 'déclenche'}</span>
        <div>{Object.entries(x.params).slice(0, 4).map(([k, v]) => <label key={k}>{word(k)}<input type="number" step="any" value={v} onChange={e => { const z = e.target.valueAsNumber; if (!Number.isNaN(z)) setItems(items.map((y, m) => m === n ? { ...y, params: { ...y.params, [k]: z } } : y)) }} /></label>)}</div>
        <button className="ghost" aria-label={`Retirer ${x.name}`} onClick={() => setItems(items.filter((_, m) => m !== n))}>×</button></div>)}
      {items.length < 5 && <Pantry list={usable} add={n => setItems([...items, get(n)])} />}
      <h2 className="sub">Sens et sorties</h2><div className="row"><label>Sens<select value={direction} onChange={e => setDirection(e.target.value)}><option value="both">Achat et vente</option><option value="long">Achat seulement</option><option value="short">Vente seulement</option></select></label>{number('Stop (ATR)', stop, setStop)}{number('Objectif (ATR)', target, setTarget)}</div></Tile>
    <Result spec={spec} none={why ? <p className="note warn">{why}</p> : <Empty>Ajoute un premier indicateur.</Empty>}>{finish(spec, () => spec && edit(spec))}</Result></div>
}
