import { Check, ExternalLink, FileUp, HardDriveDownload, Sparkles, TriangleAlert, Undo2, X } from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { api, pct, runJob, type Spec, type Test } from './api'
import type { Ctx } from './App'
import { Empty, Rules, Tile, title } from './Kit'
import { lang, tr } from './lang'

type Choice = { id: string; label: string; free: boolean; read: number; write: number }
type Local = { program: boolean; running: boolean; models: string[]; memory: number; advised: string; size: number; room: boolean; choices: { id: string; size: number; fits: boolean }[] }
type AI = { id: string; label: string; ready: boolean; models: string[]; model: string; url?: string; key?: boolean; choices?: Choice[]; local?: Local; services?: { id: string; label: string; url: string; page: string }[] }
type Why = { what: string; why: string }
type Made = { spec: Spec; market: string | null; tf: string | null; notes: string[]; by: string; model?: string; failed?: string; same?: boolean; report?: { kept: string[]; changed: Why[]; missing: Why[] }; audit?: { numbers: number[]; parts: string[] } }
type Turn = { asked: string; made: Made; result?: Test['metrics'] }

const TAGS = [['Nasdaq', '5m', 'MACD'], ['Or', '1h', 'Croisement'], ['Bitcoin', '1h', 'Retournement'], ['S&P 500', '5m', 'Cassure']]
const SAMPLES = ['Une stratégie en 5 minutes sur le Nasdaq avec un MACD et une moyenne mobile 50', "Croisement EMA 20 et EMA 50 sur l'or en 1 heure, stop 2 ATR, ratio 2", 'RSI sous 30 avec tendance EMA 200 sur le Bitcoin en 1 heure', "Cassure du range d'ouverture sur le S&P 500 en 5 minutes"]
const IDEAS = ['Stop plus large', 'Ajoute un stop suiveur', 'Seulement à New York', "Seulement à l'achat", 'Ferme la moitié à 1 R', '2 trades par jour au plus']
const CODE = /\/\/@version|\bstrategy\s*[.(]|\bindicator\s*\(|\bta\.\w+\s*\(|\bOnTick\s*\(|\bOnBarUpdate\s*\(|#property\b|\bdef\s+\w+\s*\(|\bimport\s+\w+|\binput(?:\.\w+)?\s*\(/i
const PARTS: Record<string, string> = { trail_order: 'un stop suiveur dont la distance et le départ semblent inversés ici', trail: 'un stop suiveur', partial: 'une sortie partielle', other_timeframe: 'une autre unité de temps', hours: 'des horaires', pending: 'des ordres en attente (limite ou stop)', pyramiding: 'plusieurs entrées dans le même sens', only_buys: "des achats seulement, alors que les règles vendent aussi" }
const LOCAL = ['ollama', 'lmstudio']

/** One box for a sentence or a script, a discussion to correct it, and its test beside it. */
export function Say({ c, finish, edit, place, open }: { c: Ctx; finish: (s?: Spec, again?: () => void) => ReactNode; edit: (s: Spec) => void; place: (m: string | null, t: string | null) => void; /** Loads the market chosen, and gives its name. */ open: () => Promise<string | null> }) {
  const [text, setText] = useState(''), [ais, setAis] = useState<AI[]>([]), [who, setWho] = useState('builtin'), [busy, setBusy] = useState(''), [turns, setTurns] = useState<Turn[]>([]), [change, setChange] = useState(''), [trying, setTrying] = useState(false), [on, setOn] = useState<string | null>(null)
  const pick = useRef<HTMLInputElement>(null), end = useRef<HTMLDivElement>(null)
  const load = () => api<{ provider: string; list: AI[] }>('/ai').then(r => { setAis(r.list); setWho(r.provider); return r }).catch(e => { c.fail(e) })
  useEffect(() => { load() }, [])
  useEffect(() => { if (turns.length > 1) end.current?.scrollIntoView({ block: 'nearest' }) }, [turns.length, busy])
  const ai = ais.find(a => a.id === who), code = CODE.test(text), smart = who !== 'builtin' && !!ai?.ready, last = turns.at(-1), name = (id: string) => tr(ais.find(a => a.id === id)?.label ?? id)
  const tested = async (spec: Spec, data: string) => (await api<Test>('/backtest', { ...c.money, dataset: data, spec })).metrics
  const ask = async (t: string, again = false) => {
    if (!t.trim() || busy) return
    setBusy(t)
    try {
      const made = await runJob<Made>('/jobs/create', { text: t, provider: who, lang, current: again ? last?.made.spec : undefined, before: again ? turns.map(x => x.asked) : [] }, () => {})
      const result = again && on && !made.same ? await tested(made.spec, on).catch(() => undefined) : again && made.same ? last?.result : undefined
      setTurns([...(again ? turns : []), { asked: t, made, result }]); setChange('')
      if (!again) { setOn(null); place(made.market, made.tf) }
    } catch (e) { c.fail(e) } finally { setBusy('') }
  }
  const tryIt = async () => {
    if (!last) return
    setTrying(true)
    try { const data = await open(); if (data) { const result = await tested(last.made.spec, data); setOn(data); setTurns(turns.map((t, i) => i === turns.length - 1 ? { ...t, result } : t)) } } catch (e) { c.fail(e) } finally { setTrying(false) }
  }
  const read = async (f?: File) => { if (f) { if (f.size > 200_000) c.fail(new Error(tr('Ce fichier est trop long pour être une stratégie.'))); else setText(await f.text()) } }
  return <div className="sx-page p-say"><Tile name="Ta stratégie" area="a" cls="say">
      <form className="prompt" onSubmit={e => { e.preventDefault(); ask(text) }} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); read(e.dataTransfer.files[0]) }}>
        <textarea className={code ? 'code' : ''} spellCheck={!code} aria-label="Ta stratégie" rows={9} placeholder={tr('Décris-la en une phrase, ou colle ton script ici (Pine, MQL5, NinjaScript, Python)')} value={text} onChange={e => setText(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !text.includes('\n') && !code) { e.preventDefault(); ask(text) } }} />
        <div><span><button type="button" onClick={() => pick.current?.click()}><FileUp size={14} />Ouvrir un fichier</button><input ref={pick} type="file" hidden accept=".pine,.txt,.mq4,.mq5,.mqh,.py,.cs,.js" onChange={e => { read(e.target.files?.[0]); e.target.value = '' }} />{code && <small>{`${tr('Script de')} ${text.split('\n').length} ${tr('lignes')}`}</small>}</span>
          <button className="primary" disabled={!!busy || !text.trim() || code && !smart}>{busy && !turns.length ? 'Écriture…' : code ? 'Traduire' : 'Créer'}</button></div></form>
      {code && !smart ? <div className="need"><TriangleAlert size={17} /><p><b>C'est un script : il faut une IA pour le lire.</b><span>Branche celle du bas, elle est gratuite et se connecte en un clic.</span></p></div> : !code && <>
      <h2 className="sub">Exemples</h2><div className="samples">{SAMPLES.map((s, i) => <button key={s} disabled={!!busy} onClick={() => { const x = tr(s); setText(x); ask(x) }}><small>{TAGS[i].map(t => <i key={t}>{tr(t)}</i>)}</small><span>{s}</span></button>)}</div></>}</Tile>
    <Tile name="Qui lit et écrit" area="c" note={ai ? name(who) : ''}><Assistants list={ais} who={who} done={load} fail={c.fail} /></Tile>
    {!last ? <Tile name="Stratégie obtenue" area="b">{busy ? <Wait who={who} code={code} /> : <Empty><b>La stratégie s'écrit ici.</b><span>Tu vois ce qui a été gardé, adapté ou laissé de côté, puis tu la corriges en lui parlant.</span></Empty>}</Tile>
      : <Tile name="Stratégie obtenue" area="b" note={name(last.made.by) + (last.made.model ? `, ${last.made.model}` : '')} cls="talk"><div className="talk-in">
        <h1>{last.made.spec.name}</h1><Rules spec={last.made.spec} />
        {last.made.failed && <p className="warn">{`${name(last.made.failed)} ${tr("n'a pas rendu une stratégie valable. Le moteur intégré a pris le relais.")}`}</p>}
        <Report m={turns[0].made} first={turns.length === 1} />
        {finish(last.made.spec, () => edit(last.made.spec))}
        <Result turns={turns} on={on} trying={trying} test={tryIt} />
        {turns.length > 1 && <ol className="turns">{turns.slice(1).map((t, i) => <li key={i}><p>{t.asked}</p>{t.made.notes.map(n => <span key={n}>{n}</span>)}{t.made.report && [...t.made.report.changed, ...t.made.report.missing].map(x => <span key={x.what} className="warn">{`${x.what}${x.why ? `. ${x.why}` : ''}`}</span>)}
          {i === turns.length - 2 && <button className="ghost" disabled={!!busy} onClick={() => setTurns(turns.slice(0, -1))}><Undo2 size={13} />Revenir à la version d'avant</button>}</li>)}</ol>}
        {busy && turns.length > 0 && <Wait who={who} code={false} />}<div ref={end} /></div>
        {smart ? <form className="speak" onSubmit={e => { e.preventDefault(); ask(change, true) }}><div className="chips">{IDEAS.map(x => <button type="button" key={x} disabled={!!busy} onClick={() => ask(tr(x), true)}>{x}</button>)}</div>
          <div className="row"><input className="grow" aria-label="Corriger la stratégie" placeholder={tr('Corrige-la ou pose une question')} value={change} maxLength={4000} onChange={e => setChange(e.target.value)} /><button className="primary" disabled={!change.trim() || !!busy}>Envoyer</button></div></form>
          : <p className="note">Avec une IA branchée, tu la corriges ici en lui parlant.</p>}</Tile>}</div>
}

const Wait = ({ who, code }: { who: string; code: boolean }) => <Empty>{code ? 'Lecture du script…' : 'Écriture…'}{LOCAL.includes(who) && <span>Un modèle installé sur ton ordinateur peut prendre une à trois minutes.</span>}<div className="progress"><i className="unknown" /></div></Empty>

/** What became of the request: taken as it is, adapted, left out. Then what the terminal found by itself, whatever the assistant says. */
function Report({ m, first }: { m: Made; first: boolean }) {
  const r = m.report, gone = m.audit, [all, setAll] = useState(false)
  if (!r) return m.notes.length ? <ul className="muted">{m.notes.map(n => <li key={n}>{n}</li>)}</ul> : null
  if (!first) return null
  const bad = !!gone && gone.parts.length + gone.numbers.length > 0
  return <div className="bilan">{m.notes.map(n => <p key={n} className="muted">{n}</p>)}
    {r.missing.length > 0 && <section className="out"><h3><X size={14} />Laissé de côté</h3>{r.missing.map(x => <p key={x.what}><b>{x.what}</b>{x.why && <span>{x.why}</span>}</p>)}</section>}
    {r.changed.length > 0 && <section className="near"><h3><TriangleAlert size={14} />Adapté</h3>{r.changed.map(x => <p key={x.what}><b>{x.what}</b>{x.why && <span>{x.why}</span>}</p>)}</section>}
    {r.kept.length > 0 && <section className="kept"><h3><Check size={14} />Gardé tel quel</h3>{(all ? r.kept : r.kept.slice(0, 4)).map(x => <p key={x}>{x}</p>)}{r.kept.length > 4 && !all && <button className="ghost" onClick={() => setAll(true)}>Tout voir</button>}</section>}
    {gone && <section className={bad ? 'near' : 'kept'}><h3>{bad ? <TriangleAlert size={14} /> : <Check size={14} />}Relecture du terminal</h3>{bad ? <>
      {gone.parts.map(k => <p key={k}>{`${tr('Le script contient')} ${tr(PARTS[k] ?? k)}${k === 'only_buys' || k === 'trail_order' ? '' : `, ${tr('pas les règles')}`}.`}</p>)}
      {gone.numbers.length > 0 && <p>{`${tr('Nombres du script absents des règles')} ${gone.numbers.join(', ')}. ${tr("Ce n'est pas forcément une erreur : vérifie à quoi ils servent.")}`}</p>}</> : <p>Tous les nombres du script se retrouvent dans les règles.</p>}</section>}</div>
}

const FIGURES: [string, string, (v: number) => string, number][] = [['total_return', 'Rendement', v => pct(v), 1], ['max_drawdown', 'Pire baisse', v => pct(v), 1], ['trades', 'Trades', v => String(v), 0], ['win_rate', 'Gagnants', v => pct(v, 0), 1]]
function Result({ turns, on, trying, test }: { turns: Turn[]; on: string | null; trying: boolean; test: () => void }) {
  const now = turns.at(-1)!.result, was = [...turns.slice(0, -1)].reverse().find(t => t.result)?.result
  return <div className="quick"><header><b>Essai rapide</b>{now && on && <small>{title(on)}</small>}<span className="grow" /><button disabled={trying} onClick={test}>{trying ? 'Test…' : now ? 'Relancer' : 'Essayer ici'}</button></header>
    {now ? <dl>{FIGURES.map(([k, l, say]) => { const v = now[k], w = was?.[k]; return <div key={k}><dt>{l}</dt><dd>{v == null ? '–' : say(v)}</dd>{w != null && w !== v && <small>{`${tr('avant')} ${say(w)}`}</small>}</div> })}</dl> : <p className="muted">Les chiffres se mettent ensuite à jour à chaque correction.</p>}
    {now?.trades === 0 && <p className="warn">Aucun trade sur ces prix. L'historique est peut-être trop court pour l'indicateur le plus lent, ou les conditions ne sont jamais vraies ensemble.</p>}
    {turns.filter(t => t.result).length > 3 && <p className="warn">À force de corriger, on finit par coller au passé. Garde des dates jamais vues pour la fin.</p>}</div>
}

const ABOUT: Record<string, string> = { builtin: 'Lit une phrase simple, sans internet', claude: 'Ton abonnement Claude, par Claude Code', codex: 'Ton abonnement ChatGPT, par Codex', ollama: 'Installée chez toi, rien ne sort', lmstudio: 'Installée chez toi, rien ne sort', anthropic: "Avec ta clé, payé à l'usage", custom: 'Gemini, Groq, Mistral, DeepSeek, Kimi, Qwen', openrouter: 'Un clic, aucune clé à copier' }
const HOW: Record<string, string> = { claude: "Installe Claude Code puis connecte-toi avec la commande « claude auth login »", codex: 'Installe Codex puis connecte-toi avec la commande « codex login »', lmstudio: 'Ouvre LM Studio et démarre son serveur local.', anthropic: 'Colle ta clé ci-dessous.', custom: 'Choisis un service, ouvre sa page, crée une clé et colle-la ici.' }
const ORDER = ['openrouter', 'ollama', 'custom', 'builtin', 'claude', 'codex', 'lmstudio', 'anthropic']

type P = { list: AI[]; who: string; done: () => Promise<unknown>; fail: (e: unknown) => void }
function Assistants({ list, who, done, fail }: P) {
  const [look, setLook] = useState(''), id = look || who, a = list.find(x => x.id === id), sorted = [...list].sort((x, y) => ORDER.indexOf(x.id) - ORDER.indexOf(y.id))
  const choose = (k: string, m = list.find(x => x.id === k)?.model ?? '', u = '') => api('/ai', { provider: k, model: m, url: u }).then(done).catch(fail)
  return <section className="writers"><div>{sorted.map(x => <button key={x.id} aria-pressed={x.id === id} onClick={() => { setLook(x.id); if (x.ready) choose(x.id) }}><b>{x.id === 'openrouter' ? <><Sparkles size={13} />{tr(x.label)}</> : x.label}</b><em className={x.ready ? 'up' : ''}><i className={'lamp ' + (x.ready ? 'live' : '')} />{x.ready ? x.id === who ? 'en service' : 'prêt' : 'à connecter'}</em><span>{ABOUT[x.id]}</span></button>)}</div>
    {a && <section className="plug">{a.id === 'openrouter' ? <Free a={a} choose={choose} done={done} fail={fail} /> : a.id === 'ollama' ? <Home a={a} choose={choose} done={done} fail={fail} /> : a.id !== 'builtin' ? <Other key={a.id} a={a} choose={choose} done={done} fail={fail} /> : <p className="muted">Reconnaît le marché, l'unité de temps, les indicateurs, les seuils, le stop et l'objectif. Il ne lit pas les scripts.</p>}</section>}
    <p className="note">{a && LOCAL.includes(a.id) || a?.id === 'builtin' ? "Rien ne sort de ton ordinateur." : "L'IA reçoit ce que tu écris ou colles ici, et rien d'autre."} Elle rend des règles, jamais du code : le terminal les vérifie avant de les tester.</p></section>
}

type Plug = { a: AI; choose: (k: string, m?: string, u?: string) => Promise<unknown>; done: () => Promise<unknown>; fail: (e: unknown) => void }
/** The free models, opened by signing in on OpenRouter. */
function Free({ a, choose, done, fail }: Plug) {
  const [wait, setWait] = useState<{ url: string; opened: boolean }>()
  useEffect(() => {
    if (!wait || a.ready) return
    const t = setInterval(done, 2000), stop = setTimeout(() => setWait(undefined), 600_000)
    return () => { clearInterval(t); clearTimeout(stop) }
  }, [wait, a.ready])
  const price = (m: Choice) => `${m.label} (${m.read < 1 ? m.read.toFixed(2) : m.read.toFixed(1)}$)`
  if (a.ready) return <div className="row"><label>Modèle<select value={a.model} onChange={e => choose(a.id, e.target.value)}><option value="">Automatique, le meilleur gratuit libre</option>
      <optgroup label="Gratuits">{a.choices?.filter(m => m.free).map(m => <option key={m.id} value={m.id}>{m.label}</option>)}</optgroup><optgroup label="Payants, prix pour un million de mots lus">{a.choices?.filter(m => !m.free).map(m => <option key={m.id} value={m.id}>{price(m)}</option>)}</optgroup></select></label>
    <button onClick={() => api('/ai/openrouter/logout', {}).then(done).catch(fail)}>Débrancher</button><p className="muted">50 demandes gratuites par jour, 20 par minute. Un modèle occupé laisse la place au suivant. Un service gratuit peut garder ce que tu envoies : pour une stratégie secrète, prends Ollama.</p></div>
  return <div className="one-click"><button className="primary tall" disabled={!!wait} onClick={() => api<{ url: string; opened: boolean }>('/ai/openrouter/login', {}).then(setWait).catch(fail)}><Sparkles size={15} />{wait ? 'En attente de ton accord…' : 'Connecter une IA gratuite'}</button>
    {wait ? <p>{wait.opened ? 'La page est ouverte dans ton navigateur. Accepte, puis reviens ici.' : 'Ouvre cette page, accepte, puis reviens ici.'} <a href={wait.url} target="_blank" rel="noreferrer noopener">Ouvrir la page<ExternalLink size={12} /></a> <button className="ghost" onClick={() => setWait(undefined)}>Annuler</button></p>
      : <p className="muted">Une page OpenRouter s'ouvre : tu crées un compte gratuit ou tu te connectes, tu acceptes, et c'est branché. Pas de carte bancaire.</p>}</div>
}

/** A model on this computer, through Ollama. */
function Home({ a, choose, done, fail }: Plug) {
  const l = a.local, [name, setName] = useState(''), [at, setAt] = useState<number>()
  if (!l) return null
  const want = name || l.advised, one = l.choices.find(x => x.id === want)
  const install = async () => { setAt(0); try { await runJob('/jobs/ollama', { name: want }, v => setAt(v)); await done() } catch (e) { fail(e) } finally { setAt(undefined) } }
  if (!l.running) return <div className="one-click"><a className="button primary tall" href="https://ollama.com/download" target="_blank" rel="noreferrer noopener"><HardDriveDownload size={15} />{l.program ? 'Ollama est installé, ouvre-le' : 'Télécharger Ollama'}</a><button onClick={() => done()}>C'est fait</button><p className="muted">Un programme gratuit qui fait tourner l'IA chez toi. Le modèle s'installe ensuite d'ici.</p></div>
  return <div className="row">{l.models.length > 0 && <label>Modèle<select value={a.model} onChange={e => choose(a.id, e.target.value)}><option value="">Automatique</option>{l.models.map(m => <option key={m}>{m}</option>)}</select></label>}
    <label>{l.models.length ? 'En installer un autre' : 'Modèle à installer'}<select value={want} onChange={e => setName(e.target.value)}>{l.choices.map(x => <option key={x.id} value={x.id}>{`${x.id}, ${x.size} ${lang === 'fr' ? 'Go' : 'GB'}${x.id === l.advised ? ` (${tr('conseillé')})` : x.fits ? '' : ` (${tr('trop lourd ici')})`}`}</option>)}</select></label>
    <button className={l.models.length ? '' : 'primary'} disabled={at !== undefined || l.models.includes(want) || !l.room && want === l.advised} onClick={install}>{at !== undefined ? `${Math.round(at * 100)}%` : l.models.includes(want) ? 'Installé' : 'Installer'}</button>
    <p className="muted">{!l.room && one?.id === l.advised ? 'Pas assez de place sur le disque pour ce modèle.' : `${tr('Ton ordinateur a')} ${l.memory} ${lang === 'fr' ? 'Go' : 'GB'} ${tr("de mémoire. Un petit modèle se trompe plus souvent sur un long script : relis bien le bilan.")}`}</p></div>
}

function Other({ a, choose, fail }: Plug) {
  const [model, setModel] = useState(a.model), [url, setUrl] = useState(a.url ?? ''), [key, setKey] = useState(''), secret = a.id === 'anthropic' ? 'ANTHROPIC_API_KEY' : a.id === 'custom' ? 'AI_API_KEY' : ''
  const site = a.services?.find(s => s.url === url)
  return <>{!a.ready && <p className="warn">{HOW[a.id]}</p>}<form className="row" onSubmit={async e => { e.preventDefault(); try { if (a.id === 'custom') await api('/ai', { provider: a.id, model, url }); if (key && secret) await api('/keys', { name: secret, value: key }); setKey(''); await choose(a.id, model, url) } catch (x) { fail(x) } }}>
    {a.id === 'custom' && <><label>Service<select value={site?.id ?? ''} onChange={e => { const s = a.services?.find(x => x.id === e.target.value); setUrl(s?.url ?? ''); setModel('') }}><option value="">Une autre adresse</option>{a.services?.map(s => <option key={s.id} value={s.id}>{s.label}</option>)}</select></label>
      {site ? <a className="button" href={site.page} target="_blank" rel="noreferrer noopener">Créer une clé<ExternalLink size={12} /></a> : <label>Adresse<input type="url" value={url} onChange={e => setUrl(e.target.value)} placeholder="https://…/v1" /></label>}</>}
    {secret && <label>Clé<input type="password" autoComplete="off" value={key} placeholder={a.ready && a.id === 'anthropic' || a.key ? tr('enregistrée') : ''} onChange={e => setKey(e.target.value)} /></label>}
    <label>Modèle{a.models.length ? <select value={model} onChange={e => setModel(e.target.value)}><option value="">Automatique</option>{a.models.map(m => <option key={m}>{m}</option>)}</select> : <input value={model} placeholder={tr('Automatique')} onChange={e => setModel(e.target.value)} />}</label>
    <button>Enregistrer</button></form></>
}
