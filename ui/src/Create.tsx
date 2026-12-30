import { Path } from './Core'
import { find } from './find'
import { Blocks, LibraryBig, MessageSquareText, PencilLine, Plus, SlidersHorizontal } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { api, runJob, type Indicator, type Spec } from './api'
import type { Ctx } from './App'
import { BLANK, Builder } from './Builder'
import { Empty, Keep, Rules, Tile, title } from './Kit'
import { lang, tr } from './lang'
import { Library } from './Library'
import { GROUPS as FAMILY } from './Sheets'
import { setting as word } from './words'

export type Market = { id: string; label: string; kind: string }
export type Markets = { kinds: Record<string, string>; markets: Market[]; styles: string[] }
type AI = { id: string; label: string; ready: boolean; models: string[]; model: string; url?: string; key?: boolean }
type Made = { spec: Spec; market: string | null; tf: string | null; notes: string[]; used: string[]; picked: boolean; by: string; failed?: string }

export function MarketPick({ markets, value, set, own }: { markets?: Markets; value: string; set: (v: string) => void; own?: string }) {
  return <select aria-label="Marché" value={value} onChange={e => set(e.target.value)}>
    {own && <option value="">{own}</option>}
    {markets && Object.entries(markets.kinds).map(([k, label]) => <optgroup key={k} label={label}>{markets.markets.filter(m => m.kind === k).map(m => <option key={m.id} value={m.id}>{m.label}</option>)}</optgroup>)}</select>
}

const TAGS = [['Nasdaq', '5m', 'MACD'], ['Or', '1h', 'Croisement'], ['Bitcoin', '1h', 'Retournement'], ['S&P 500', '5m', 'Cassure']]
const SAMPLES = ['Une stratégie en 5 minutes sur le Nasdaq avec un MACD et une moyenne mobile 50', "Croisement EMA 20 et EMA 50 sur l'or en 1 heure, stop 2 ATR, ratio 2", 'RSI sous 30 avec tendance EMA 200 sur le Bitcoin en 1 heure', "Cassure du range d'ouverture sur le S&P 500 en 5 minutes"]
const WAYS = [['say', 'Décrire', 'Une phrase, les règles sont écrites', MessageSquareText], ['pick', 'Assembler', 'Choisir ses indicateurs', Blocks], ['menus', 'Réglage fin', 'Chaque condition à la main', SlidersHorizontal], ['lib', 'Bibliothèque', 'Prêtes, ou générées en masse', LibraryBig]] as const

/** Ways to get a strategy, from the simplest to the most detailed. All of them give the same JSON. */
export function Create(c: Ctx) {
  const [tab, setTab] = useState<typeof WAYS[number][0]>('say'), [draft, setDraft] = useState<Spec>(c.spec ?? BLANK)
  const [markets, setMarkets] = useState<Markets>(), [market, setMarket] = useState(c.dataset ? '' : 'nasdaq'), [tf, setTf] = useState('1h'), [busy, setBusy] = useState('')
  useEffect(() => { api<Markets>('/markets').then(setMarkets).catch(c.fail) }, [])
  const test = async (spec: Spec, m = market, t = tf) => {
    setBusy(m ? 'Téléchargement des prix…' : 'Test…')
    try { if (m) await c.reload((await api<{ name: string }>('/markets/open', { market: m, tf: t })).name); c.setSpec(spec); c.go('backtest') } catch (e) { c.fail(e) } finally { setBusy('') }
  }
  const where = <div className="where"><MarketPick markets={markets} value={market} set={setMarket} own={c.dataset ? title(c.dataset) : undefined} />
    {market && <select aria-label="Unité" value={tf} onChange={e => setTf(e.target.value)}>{c.timeframes.map(t => <option key={t}>{t}</option>)}</select>}</div>
  const edit = (s: Spec) => { const { id: _, ...x } = s; setDraft(x); setTab('menus') }
  useEffect(() => { if (c.draft) edit(c.draft.spec) }, [c.draft?.n])
  const finish = (s?: Spec, again?: () => void) => <div className="finish">{where}<button className="primary" disabled={!s || !!busy} onClick={() => s && test(s)}>{busy || 'Tester'}</button>
    {again && <button disabled={!s} onClick={again}>Modifier</button>}<button disabled={!s} onClick={() => s && c.save(s)}>Enregistrer</button></div>
  return <div className="sx-inst"><div className="ways" role="tablist">{WAYS.map(([k, l, about, I]) => <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}><I size={19} strokeWidth={1.6} /><b>{l}</b><span>{about}</span></button>)}</div>
    <Keep on={tab} show={{
      say: () => <Say c={c} finish={finish} edit={edit} place={(m, t) => { if (m) setMarket(m); if (t) setTf(t) }} />,
      pick: () => <Pick c={c} finish={finish} edit={edit} />,
      menus: () => <div className="sx-page p-make2"><Tile name="Conditions" area="a" cls="pad"><Builder spec={draft} set={setDraft} catalog={c.catalog} /></Tile><Result spec={draft}>{finish(draft)}</Result></div>,
      lib: () => <Library {...c} /> }} /></div>
}

/** The strategy obtained, at the same place whatever the way it was made. */
const Result = ({ spec, note, children, none, name = 'Stratégie obtenue' }: { spec?: Spec; note?: string; children?: React.ReactNode; none?: React.ReactNode; name?: string }) => <Tile name={name} area="b" note={note} cls={spec ? 'pad result' : ''}>{spec ? <><h1>{spec.name}</h1><Rules spec={spec} />{children}</> : none ?? <Empty>Les règles s'affichent ici, prêtes à être testées ou modifiées.</Empty>}</Tile>

type Finish = (s?: Spec, again?: () => void) => React.ReactNode

function Say({ c, finish, edit, place }: { c: Ctx; finish: Finish; edit: (s: Spec) => void; place: (m: string | null, t: string | null) => void }) {
  const [text, setText] = useState(''), [ais, setAis] = useState<AI[]>([]), [who, setWho] = useState('builtin'), [busy, setBusy] = useState(false), [made, setMade] = useState<Made>(), [change, setChange] = useState('')
  const load = () => api<{ provider: string; list: AI[] }>('/ai').then(r => { setAis(r.list); setWho(r.provider) }).catch(c.fail)
  useEffect(() => { load() }, [])
  const ask = async (t: string, current?: Spec) => {
    if (!t.trim()) return
    setBusy(true)
    try { const r = await runJob<Made>('/jobs/create', { text: t, provider: who, lang, current }, () => {}); setMade(r); setChange(''); place(r.market, r.tf) } catch (e) { c.fail(e) } finally { setBusy(false) }
  }
  const name = (id: string) => ais.find(a => a.id === id)?.label ?? id
  return <div className="sx-page p-say"><Tile name="Décris ta stratégie" area="a" cls="say">
      <form className="prompt" onSubmit={e => { e.preventDefault(); ask(text) }}>
        <textarea aria-label="Décris ta stratégie" rows={4} placeholder={tr(SAMPLES[0])} value={text} onChange={e => setText(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask(text) } }} />
        <div><span><PencilLine size={14} />{`${tr('Écrite par :')} ${tr(name(who))}`}</span><button className="primary" disabled={busy || !text.trim()}>{busy ? 'Écriture…' : 'Créer'}</button></div></form>
      <h2 className="sub">Exemples</h2><div className="samples">{SAMPLES.map((s, i) => <button key={s} disabled={busy} onClick={() => { const x = tr(s); setText(x); ask(x) }}><small>{TAGS[i].map(t => <i key={t}>{tr(t)}</i>)}</small><span>{s}</span></button>)}</div></Tile>
    <Tile name="Qui écrit la stratégie" area="c" note={name(who)}><Assistants list={ais} who={who} done={load} fail={c.fail} /></Tile>
    {busy ? <Tile name="Stratégie obtenue" area="b"><Empty>Écriture…<div className="progress"><i className="unknown" /></div></Empty></Tile> : !made && c.spec ? <Result name="Stratégie en cours" spec={c.spec}>{finish(c.spec, () => edit(c.spec!))}<p className="muted">La stratégie créée prendra cette place, avec ses règles.</p><h2 className="sub">Comment une phrase devient une stratégie</h2><Path list={[
      { name: 'Lire', what: 'Le moteur intégré reconnaît les mots : marché, unité de temps, indicateurs et leurs chiffres, seuils, stop, objectif, heures. Sans IA et sans internet.' },
      { name: 'Traduire', what: "Chaque idée devient une condition d'achat et sa condition de vente en miroir." },
      { name: 'Vérifier', what: "Un indicateur inconnu ou une valeur impossible est refusé. Ce qui a été compris est affiché.", tone: 'main' },
      { name: 'Tester', what: "La stratégie part dans le backtest. Rien n'est promis avant ce test." }]} /></Result> : <Result spec={made?.spec} note={made && name(made.by)}>{made && <>
      {made.failed && <p className="warn">{`${name(made.failed)} n'a pas rendu une stratégie valable. Le moteur intégré a pris le relais.`}</p>}
      {made.notes.length > 0 && <ul className="muted">{made.notes.map(n => <li key={n}>{n}</li>)}</ul>}
      {finish(made.spec, () => edit(made.spec))}
      {made.by !== 'builtin' && <form className="row" onSubmit={e => { e.preventDefault(); ask(change, made.spec) }}><input className="grow" aria-label="Demander une modification" placeholder="Demander une modification : stop plus large, seulement à l'achat…" value={change} onChange={e => setChange(e.target.value)} /><button disabled={!change.trim()}>Modifier avec l'IA</button></form>}
      <p className="muted">Lis les règles avant de tester. Une stratégie écrite en quelques secondes n'a aucune raison d'être gagnante.</p></>}</Result>}</div>
}

const ABOUT: Record<string, string> = { builtin: 'Sans IA, sans internet, répond tout de suite', claude: 'Ton abonnement Claude, par Claude Code', codex: 'Ton abonnement ChatGPT, par Codex', ollama: 'Modèle local, rien ne sort de ton ordinateur', lmstudio: 'Modèle local, rien ne sort de ton ordinateur', anthropic: 'Avec ta clé, payé à l\'usage', custom: 'Toute adresse compatible OpenAI' }
const HOW: Record<string, string> = { claude: "Installe Claude Code puis connecte-toi avec la commande « claude auth login »", codex: 'Installe Codex puis connecte-toi avec la commande « codex login »', ollama: 'Installe Ollama puis lance « ollama pull qwen2.5:7b-instruct »', lmstudio: 'Ouvre LM Studio et démarre son serveur local.', anthropic: 'Colle ta clé ci-dessous.', custom: "Donne l'adresse, par exemple https://openrouter.ai/api/v1" }

function Assistants({ list, who, done, fail }: { list: AI[]; who: string; done: () => void; fail: (e: unknown) => void }) {
  const a = list.find(x => x.id === who), [model, setModel] = useState(''), [url, setUrl] = useState(''), [key, setKey] = useState('')
  useEffect(() => { setModel(a?.model ?? ''); setUrl(a?.url ?? ''); setKey('') }, [a])
  const choose = (id: string, m = list.find(x => x.id === id)?.model ?? '', u = '') => api('/ai', { provider: id, model: m, url: u }).then(done).catch(fail)
  const secret = who === 'anthropic' ? 'ANTHROPIC_API_KEY' : who === 'custom' ? 'AI_API_KEY' : ''
  return <section className="writers"><div>{list.map(x => <button key={x.id} aria-pressed={x.id === who} onClick={() => choose(x.id)}><b>{x.label}</b><em className={x.ready ? 'up' : ''}><i className={'lamp ' + (x.ready ? 'live' : '')} />{x.ready ? 'prêt' : 'à connecter'}</em><span>{ABOUT[x.id]}</span></button>)}</div>
    {a && !a.ready && <p className="warn">{HOW[a.id]}</p>}
    {a && a.id !== 'builtin' && <form className="row" onSubmit={async e => { e.preventDefault(); try { if (key && secret) await api('/keys', { name: secret, value: key }); await choose(who, model, url) } catch (x) { fail(x) } }}>
      {who === 'custom' && <label>Adresse<input type="url" value={url} onChange={e => setUrl(e.target.value)} placeholder="https://…/v1" /></label>}
      {secret && <label>Clé<input type="password" autoComplete="off" value={key} placeholder={a.ready && who === 'anthropic' || a.key ? tr('enregistrée') : ''} onChange={e => setKey(e.target.value)} /></label>}
      <label>Modèle{a.models.length ? <select value={model} onChange={e => setModel(e.target.value)}><option value="">Automatique</option>{a.models.map(m => <option key={m}>{m}</option>)}</select> : <input value={model} placeholder={tr('Automatique')} onChange={e => setModel(e.target.value)} />}</label>
      <button>Enregistrer</button></form>}
    <p className="note">L'IA reçoit ta phrase et la liste des indicateurs. Elle rend des règles, jamais du code : le terminal les vérifie avant de les tester.</p></section>
}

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
