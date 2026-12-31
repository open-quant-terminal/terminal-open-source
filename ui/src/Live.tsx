import { Activity, Play, Square } from 'lucide-react'
import { Path } from './Core'
import { useEffect, useMemo, useState } from 'react'
import { api, day, num, pct, type Connector, type Spec, type Test } from './api'
import type { Ctx } from './App'
import { Options, useGex } from './Options'
import { PriceChart, type Layer, type Level } from './Chart'
import { AssetHead } from './ChartView'
import { NAMES } from './Connect'
import { ink } from './design'
import { Pulse, type Health } from './Follow'
import { Count } from './fx'
import { Choice, Empty, Field, Group, Tabs, Tile, useStrategies } from './Kit'
import { tr } from './lang'
import { Lines } from './Plots'
import { Asks } from './Designs'
import { useDesign } from './Variants'

type Link = { armed: boolean; symbol: string; max_amount: number; max_loss: number; currency: string; equity: number; day_equity: number; error: string | null; log: { at: string; text: string }[] }
type Sess = { id: string; symbol: string; tf: string; connector: string; stopped?: string; spec: Spec; armed: boolean; error?: string | null }
type State = Sess & { name: string; cash: number; equity: number; bars: number; last_bar: string; last_price: number; open: { side: number; entry: number; size: number; time: string; stop: number | null; goal: number | null } | null; feed: string; next_order: number; trades: Test['trades']; curve: number[]; link: Link | null; health?: Health }
type Broker = { id: string; name: string; ready: boolean }
type Closed = Test['trades'][number] & { stop?: number | null; goal?: number | null }
const sign = (v: number) => v >= 0 ? 'n up' : 'n down'

/** The server writes its journal in English; these are the sentences it uses. */
const FR: [RegExp, string][] = [[/^Armed on (.+)\. Waiting.*/, 'Armé sur $1. Attend le prochain changement de signal.'], [/^Disarmed by the user/, 'Désarmé par toi.'], [/^Disarmed: the terminal restarted/, 'Désarmé : le terminal a redémarré.'], [/^Closing order sent/, 'Ordre de clôture envoyé.'],
  [/^Buy order sent: (.+)/, "Ordre d'achat envoyé : $1"], [/^Sell order sent: (.+)/, 'Ordre de vente envoyé : $1'], [/^Signal too old.*/, 'Signal trop ancien, aucune position ouverte.'], [/^Daily loss limit reached: (.+)/, 'Perte maximale du jour atteinte : $1'], [/^Session stopped/, 'Session arrêtée.'],
  [/^POSITION MAY STILL BE OPEN: (.+)/, 'LA POSITION EST PEUT-ÊTRE ENCORE OUVERTE, vérifie chez le courtier : $1'], [/^the position is not closed yet.*/, "La position n'est pas encore fermée (marché fermé ?) : aucune nouvelle position ouverte."]]
const fr = (s: string) => { const f = FR.find(([r]) => r.test(s)); return f ? tr(s.replace(f[0], f[1])) : s }

type Feed = { connector: string; symbol: string; tf: string }
const LAST: Feed = (() => { try { return JSON.parse(localStorage.getItem('live-feed') ?? '') } catch { return { connector: 'crypto', symbol: 'kraken:BTC/USD', tf: '15m' } } })()

/** One screen: the live price, the strategy attached to it, and the positions it takes. */
export function Paper({ layers, ...c }: Ctx & { layers: Layer[] }) {
  const [cons, setCons] = useState<Connector[]>([]), [list, setList] = useState<Sess[]>([]), [sel, setSel] = useState(''), [brokers, setBrokers] = useState<Broker[]>([])
  const [live, setLive] = useState<State>(), [busy, setBusy] = useState(''), [f, setF] = useState(LAST), [src, setSrc] = useState<Feed & { name: string }>(), [low, setLow] = useState<'pos' | 'sess'>('pos')
  const load = () => api<Sess[]>('/paper').then(setList).catch(c.fail)
  useEffect(() => { load(); api<Connector[]>('/connectors').then(x => setCons(x.filter(k => k.live))).catch(c.fail); api<Broker[]>('/brokers').then(setBrokers).catch(c.fail) }, [])
  // Which source feeds the market on screen.
  useEffect(() => { let on = true; if (!c.dataset) { setSrc(undefined); return }; api<Feed | null>(`/datasets/${c.dataset}/source`).then(x => on && setSrc(x ? { ...x, name: c.dataset } : undefined)).catch(() => on && setSrc(undefined)); return () => { on = false } }, [c.dataset])
  const here = (s: Sess) => !!src && s.connector === src.connector && s.symbol === src.symbol && s.tf === src.tf
  // The session of the market on screen, unless another one was picked.
  useEffect(() => { setLow(list.some(x => !x.stopped && here(x)) ? 'pos' : 'sess'); setSel(s => list.some(x => x.id === s && here(x)) ? s : list.find(x => !x.stopped && here(x))?.id ?? '') }, [src, list.length])
  // The form names the feed that is on the chart.
  useEffect(() => { if (src && cons.some(k => k.id === src.connector)) setF({ connector: src.connector, symbol: src.symbol, tf: src.tf }) }, [src, cons])
  const bar = c.bars?.time.at(-1)
  useEffect(() => {
    if (!sel) { setLive(undefined); return }
    let on = true
    const tick = () => { api<State>('/paper/' + sel).then(x => on && setLive(x)).catch(e => on && c.fail(e)); load() }
    tick(); const t = setInterval(tick, 15000)
    return () => { on = false; clearInterval(t) }
  }, [sel, bar])
  const s = live?.id === sel ? live : undefined
  const work = async (name: string, go: () => Promise<unknown>) => { setBusy(name); try { await go() } catch (e) { c.fail(e) } finally { setBusy('') } }
  /** Opens the feed: the stored series if there is one, else its last 1000 bars. */
  const plug = async (x: Feed) => { const known = (await Promise.all(c.datasets.map(async d => ({ d, s: await api<Feed | null>(`/datasets/${d}/source`) })))).find(k => k.s && k.s.connector === x.connector && k.s.symbol === x.symbol.trim() && k.s.tf === x.tf); const name = known?.d ?? (await api<{ name: string }>('/datasets/fetch', { ...x, bars: 1000 })).name; localStorage.setItem('live-feed', JSON.stringify(x)); if (name !== c.dataset) await c.reload(name) }
  const attach = () => work('attach', async () => { const { id } = await api<{ id: string }>('/paper', { connector: src!.connector, symbol: src!.symbol, tf: src!.tf, spec: c.spec, money: c.money }); await load(); setSel(id); setLow('pos') })
  const act = (go: () => Promise<unknown>) => work('act', async () => { await go(); await load(); if (sel) setLive(await api<State>('/paper/' + sel)) })
  const show = (x: Sess) => work('plug', async () => { setF({ connector: x.connector, symbol: x.symbol, tf: x.tf }); if (!here(x)) await plug(x); setSel(x.id); setLow('pos') })
  const shelf = useStrategies(c.fail), ready = cons.find(k => k.id === f.connector)?.ready, running = !!s && !s.stopped, streams = !!c.feed && !!cons.some(k => k.id === src?.connector)
  const price = c.tick?.close ?? c.bars?.close.at(-1) ?? s?.last_price ?? 0, d = price > 10 ? 2 : 5, o = s?.open, gain = o ? o.side * o.size * (price - o.entry) : 0, risk = o?.stop ? gain / (Math.abs(o.entry - o.stop) * o.size) : null
  const curve = useMemo(() => s && s.curve.length > 1 ? { rows: [{ name: 'Capital', values: s.curve, color: ink('--series'), width: 1.8 }], at: s.curve.map((_, i) => `${i + 1}`) } : undefined, [s])
  const marks = useMemo(() => { if (!s) return undefined; const now = c.bars?.time.at(-1); return { trades: [...s.trades, ...(o && now ? [{ ...o, entry_time: o.time, exit_time: o.time, exit: o.entry, pnl: 0, reason: 'open' }] : [])] as Test['trades'] } }, [s])
  const levels: Level[] = o ? [{ price: o.entry, color: '--series', title: tr(o.side > 0 ? 'Achat' : 'Vente') }, ...(o.stop ? [{ price: o.stop, color: '--down', title: tr('Stop') }] : []), ...(o.goal ? [{ price: o.goal, color: '--up', title: tr('Objectif') }] : [])] : []
  const gex = useGex(c.dataset)
  const same = !s || JSON.stringify([list.find(x => x.id === sel)?.spec.long, list.find(x => x.id === sel)?.spec.short]) === JSON.stringify([c.spec?.long, c.spec?.short])
  return <div className="sx-inst"><div className="sx-ribbon live-steps">
      <Group name="1. Le flux en direct"><label>Connexion<select value={f.connector} onChange={e => setF({ ...f, connector: e.target.value, symbol: cons.find(k => k.id === e.target.value)?.example ?? '' })}>{cons.map(k => <option key={k.id} value={k.id}>{NAMES[k.id] ?? k.label}</option>)}</select></label>
        <label>Symbole<input list="live-symbols" value={f.symbol} onChange={e => setF({ ...f, symbol: e.target.value })} /><datalist id="live-symbols">{cons.find(k => k.id === f.connector)?.popular.map(p => <option key={p} value={p} />)}</datalist></label><label>Unité<select className="thin" value={f.tf} onChange={e => setF({ ...f, tf: e.target.value })}>{c.timeframes.map(t => <option key={t}>{t}</option>)}</select></label>
        {ready || !cons.length ? <button className="plain" disabled={!!busy || !f.symbol.trim()} onClick={() => work('plug', () => plug(f))}>{busy === 'plug' ? 'Connexion…' : 'Connecter le flux'}</button> : <button className="plain" onClick={() => c.go('data')}>Ajouter mes identifiants</button>}</Group>
      <Group name="2. La stratégie"><label>Règles<Choice s={{ ...shelf, spec: c.spec, setSpec: c.setSpec }} /></label><Field label="Capital" value={c.money.cash} step={1000} min={1} w={86} set={v => c.setMoney({ ...c.money, cash: v })} /><Field label="Risque (%)" value={c.money.risk} by={100} step={.1} min={.0001} max={1} set={v => c.setMoney({ ...c.money, risk: v })} />
        {running ? <button className="stop" disabled={!!busy} onClick={() => act(() => api(`/paper/${sel}/stop`, {}))}>Arrêter la session</button> : <button className="primary" disabled={!!busy || !c.spec || !streams} title={streams ? undefined : tr("Connecte d'abord un flux en direct")} onClick={attach}>{busy === 'attach' ? 'Démarrage…' : 'Lancer sur ce flux'}</button>}</Group>
      <p>{running ? <><i className="lamp live" />{`${list.find(x => x.id === sel)?.spec.name} ${tr('tourne en argent fictif.')}`}</> : streams ? 'Le flux arrive. Choisis une stratégie et lance-la : ses positions apparaîtront sur le graphique.' : 'Connecte un flux pour voir le prix bouger ici.'}</p></div>
    <div className={'sx-page p-live' + (s ? '' : ' idle') + (gex.on ? ' opts' : '')}>
      {s?.health && <div className="lane-top"><Pulse h={s.health} /></div>}
      <section className="sx-tile" style={{ gridArea: 'ch' }}>{c.bars ? <><AssetHead c={c}>{o && <strong className={gain >= 0 ? 'up' : 'down'}>{`${tr(o.side > 0 ? 'Achat en cours' : 'Vente en cours')} ${gain >= 0 ? '+' : ''}${num(gain)}`}</strong>}<button className="gex-on" aria-pressed={gex.on} onClick={() => gex.setOn(!gex.on)}>{gex.busy && !gex.r ? 'Lecture des options…' : "Niveaux d'options"}</button></AssetHead><div className="st-in"><PriceChart bars={c.bars} layers={same ? layers : []} test={marks} tick={c.tick} levels={[...levels, ...gex.levels]} /></div></> : <Empty>Aucun flux connecté.</Empty>}</section>
      {gex.on && <Tile name="Options, gamma par strike" area="gx"><Options g={gex} price={price} /></Tile>}
      <Tile name="Compte" area="ac" cls={s ? 'pad' : ''} note={s && (s.stopped ? 'arrêté' : 'argent fictif')}>{!s ? <Path list={[{ name: 'Connecter le flux', pic: 'play', what: 'Les prix arrivent en direct. Le terminal garde chaque bougie fermée.', tone: streams ? undefined : 'main' }, { name: 'Lancer une stratégie', pic: 'rules', what: 'Elle lit chaque bougie à sa fermeture et entre à la bougie suivante, en argent fictif.', tone: streams ? 'main' : undefined }, { name: 'Suivre', pic: 'rank', what: 'Chaque position est comparée à ce que le backtest a pris.' }]} /> : <>
        <p className="big"><Count value={s.equity} format={v => num(v)} /> <small className={s.equity >= s.cash ? 'up' : 'down'}>{s.equity >= s.cash ? '+' : ''}{pct(s.equity / s.cash - 1, 2)}</small></p>
        <dl className="facts"><div><dt>Position</dt><dd>{o ? tr(o.side > 0 ? 'Achat' : 'Vente') : 'aucune'}</dd></div><div><dt>À la prochaine bougie</dt><dd>{s.health ? { buy: 'achat', sell: 'vente', close: 'fermeture', none: 'rien' }[s.health.decision.action] : 'rien'}</dd></div><div><dt>Trades fermés</dt><dd>{s.trades.length}</dd></div><div><dt>Bougies depuis le départ</dt><dd>{s.bars}</dd></div></dl>
        {curve ? <div className="fixed small"><Lines label="Capital" rows={curve.rows} at={curve.at} base={s.cash} say={v => num(v, 0)} area /></div> : <p className="muted">{`${tr('La courbe commence à la prochaine bougie fermée')} (${s.tf}).`}</p>}</>}</Tile>
      <section className="sx-tile" style={{ gridArea: 'po' }}><Tabs on={low} set={setLow} list={[['pos', 'Positions et trades'], ['sess', `Sessions (${list.length})`]]} /><div className="st-in">{low === 'pos' ? !s ? <Empty>Aucune session sur ce flux.</Empty> : <table><thead><tr><th>État</th><th>Sens</th><th>Entrée</th><th>Sortie</th><th className="n">Prix entrée</th><th className="n">Prix actuel ou sortie</th><th className="n">Stop</th><th className="n">Objectif</th><th className="n">Taille</th><th className="n">Résultat</th></tr></thead><tbody>
          {o && <tr className="on"><td><i className="lamp live" />ouverte</td><td>{o.side > 0 ? 'Achat' : 'Vente'}</td><td>{day(o.time)}</td><td /><td className="n">{num(o.entry, d)}</td><td className="n">{num(price, d)}</td><td className="n">{num(o.stop, d)}</td><td className="n">{num(o.goal, d)}</td><td className="n">{num(o.size, 4)}</td><td className={sign(gain)}><b>{num(gain)}</b>{risk != null && ` (${num(risk)} R)`}</td></tr>}
          {[...s.trades].reverse().map((t, i) => <tr key={i}><td className="muted">fermée</td><td>{t.side > 0 ? 'Achat' : 'Vente'}</td><td>{day(t.entry_time)}</td><td>{day(t.exit_time)}</td><td className="n">{num(t.entry, d)}</td><td className="n">{num(t.exit, d)}</td><td className="n">{num((t as Closed).stop, d)}</td><td className="n">{num((t as Closed).goal, d)}</td><td className="n">{num(t.size, 4)}</td><td className={sign(t.pnl)}>{num(t.pnl)}</td></tr>)}
          {!o && !s.trades.length && <tr><td colSpan={10} className="muted">Aucune position pour l'instant. La stratégie décide à chaque bougie fermée et entre à l'ouverture suivante.</td></tr>}</tbody></table>
        : list.length ? <table><thead><tr><th>État</th><th>Flux</th><th>Stratégie</th><th className="n">Clique une ligne pour l'afficher</th></tr></thead><tbody>{list.map(x => <tr key={x.id} className={'click' + (sel === x.id ? ' on' : '')} onClick={() => show(x)}><td><i className={'lamp ' + (x.error ? 'bad' : x.armed ? 'armed' : x.stopped ? '' : 'live')} />{x.error ? 'source injoignable' : x.armed ? 'ordres sur compte démo' : x.stopped ? 'arrêtée' : 'en cours, papier'}</td><td>{`${x.symbol} ${x.tf}`}</td><td>{x.spec.name}</td><td className="n"><span className="cz-acts" onClick={e => e.stopPropagation()}><button disabled={!!busy || x.armed} title={x.armed ? "Désarme d'abord le compte démo" : x.stopped ? 'Relit les bougies manquées et continue' : 'La session reste dans la liste, tu peux la reprendre'} onClick={() => act(() => api(`/paper/${x.id}/${x.stopped ? 'resume' : 'stop'}`, {}))}>{x.stopped ? <Play size={13} /> : <Square size={12} />}{x.stopped ? 'Reprendre' : 'Arrêter'}</button><button title="Compare cette session à son backtest" onClick={() => { sessionStorage.setItem('follow', x.id); c.go('lane') }}><Activity size={13} />Suivre</button></span></td></tr>)}</tbody></table> : <Empty>Aucune session.</Empty>}</div></section>
      {s ? <Orders s={s} b={brokers.find(x => x.id === s.connector)} busy={!!busy} act={act} /> : null}</div>
  </div>
}

function Orders({ s, b, busy, act }: { s: State; b?: Broker; busy: boolean; act: (w: () => Promise<unknown>) => void }) {
  const [amount, setAmount] = useState(1000), [loss, setLoss] = useState(100), [ok, setOk] = useState(false)
  const l = s.link, field = (label: string, v: number, set: (v: number) => void) => <label>{label}<input type="number" min={1} value={v} onChange={e => { const x = e.target.valueAsNumber; if (x > 0) set(x) }} /></label>
  return <Tile name="Ordres sur compte démo" area="or" cls={'pad orders' + (l?.armed ? ' armed' : '')} note={<b className={l?.armed ? 'warn' : 'muted'}>{l?.armed ? 'ARMÉ' : 'désarmé'}</b>}>
    {l?.armed ? <><dl className="facts"><div><dt>Compte démo</dt><dd>{num(l.equity)} {l.currency}</dd></div><div><dt>Aujourd'hui</dt><dd className={l.equity >= l.day_equity ? 'up' : 'down'}>{num(l.equity - l.day_equity)}</dd></div><div><dt>Position max</dt><dd>{num(l.max_amount, 0)}</dd></div><div><dt>Perte max du jour</dt><dd>{num(l.max_loss, 0)}</dd></div></dl>
      <button className="danger" disabled={busy} onClick={() => act(() => api(`/paper/${s.id}/disarm`, {}))}>Tout fermer et désarmer</button></>
      : !b ? <p className="muted">Disponible pour les sessions branchées sur Alpaca ou OANDA. Celle-ci reste en papier.</p> : !b.ready ? <p className="muted">Ajoute tes clés {b.name} dans Connexions.</p> : s.stopped ? <p className="muted">Session arrêtée.</p> : <>
        <p>Les prochains signaux partiront sur ton compte {b.name}. Argent fictif : ce terminal ne connaît que les adresses de démonstration.</p>
        <div className="row">{field('Montant max par position', amount, setAmount)}{field('Perte max du jour', loss, setLoss)}</div>
        <label className="check"><input type="checkbox" checked={ok} onChange={e => setOk(e.target.checked)} />J'ai compris que les ordres partiront seuls</label>
        <button className="primary" disabled={busy || !ok} onClick={() => { setOk(false); act(() => api(`/paper/${s.id}/arm`, { max_amount: amount, max_loss: loss })) }}>Armer le compte démo</button>
        <p className="muted">Le terminal doit rester ouvert et l'ordinateur éveillé. Au redémarrage, tout est désarmé. Une position déjà ouverte reste chez le courtier avec son stop.</p></>}
    {l?.error && <p className="down">{fr(l.error)}</p>}
    {l && <div className="journal">{[...l.log].reverse().slice(0, 40).map((x, i) => <p key={i}><time >{day(x.at)}</time>{fr(x.text)}</p>)}</div>}
  </Tile>
}

export function Assistant({ mcp, market, plan }: { mcp: string; market: string; plan: string }) {
  const path = `${/\s/.test(mcp) ? `"${mcp}"` : mcp} -m openterminal.mcp_server`
  const cmds = [['Claude Code', `claude mcp add --scope user terminal-open-source -- ${path}`], ['Codex', `codex mcp add terminal-open-source -- ${path}`]]
  const tools: [string, string][] = [["L'écran ouvert", 'marché, indicateurs, stratégie'], ['Les marchés enregistrés', 'la liste et les bougies'], ['Tous les indicateurs', 'calculés sur ton marché'], ['Le backtest', 'avec tes frais'], ["L'optimiseur", 'recherche de réglages'], ['Les contrôles', 'hasard, frais, régimes, Monte-Carlo']], closed: [string, string][] = [['Tes clés', 'jamais transmises'], ['Les ordres', 'aucun passage possible'], ['Les sessions en direct', 'ni démarrage ni arrêt']]
  const design = useDesign(11), [ok, setOk] = useState('')
  const copy = (x: string) => navigator.clipboard.writeText(x).then(() => setOk(x))
  return <div className="sx-inst"><div className="sx-page p-two flowing"><Tile name="Brancher Claude ou Codex" area="a" cls="pad"><p>Lance une de ces commandes une seule fois. Elle contient déjà le bon chemin sur cet ordinateur.</p>
      {cmds.map(([n, x]) => <div className="cmd" key={n}><b>{n}</b><code>{x}</code><button onClick={() => copy(x)}>{ok === x ? 'Copié' : 'Copier'}</button></div>)}
      <p className="muted">Ce que tu lui fais lire est envoyé au fournisseur de l'assistant.</p></Tile>
    <Asks d={design} market={market} plan={plan} />
    <Tile name="Ce que ton assistant peut faire" area="b"><table className="rights"><tbody>{tools.map(([x, y]) => <tr key={x}><td><i className="yes">✓</i></td><td><b>{x}</b></td><td>{y}</td></tr>)}{closed.map(([x, y]) => <tr key={x} className="no"><td><i>×</i></td><td><b>{x}</b></td><td>{y}</td></tr>)}</tbody></table></Tile>
    <Tile name="Le trajet d'une demande" area="f" note="tout se passe sur ton ordinateur, sauf l'assistant"><Path list={[
      { name: 'Toi', pic: 'ask', what: 'Tu écris ta demande dans Claude Code ou Codex, avec ton abonnement.' },
      { name: "L'assistant", pic: 'pick', what: "Il choisit l'outil du terminal dont il a besoin. Il ne reçoit que la réponse de cet outil.", detail: ['Lire l\'écran', 'Lister les marchés', 'Lire des bougies', 'Calculer un indicateur', 'Tester une stratégie', 'Optimiser', 'Contrôler'] },
      { name: 'Le pont local', pic: 'bridge', what: "Un petit programme du terminal, lancé par la commande ci-dessus. Il lit et calcule.", detail: ["N'ouvre pas le fichier des clés", 'Ne peut passer aucun ordre'], tone: 'main' },
      { name: 'Le terminal', pic: 'play', what: 'Le même moteur que l\'écran Backtest fait le calcul, avec les mêmes frais.' },
      { name: 'La réponse', pic: 'answer', what: "Des chiffres calculés, que l'assistant commente. Il peut se tromper dans ses mots : vérifie la stratégie dans Backtest." }]} /></Tile></div></div>
}
