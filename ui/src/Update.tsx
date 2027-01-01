import { Download } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from './api'
import { useJob } from './Kit'
import { tr } from './lang'

type State = { current: string; latest: string | null; notes: string; available: boolean; mode: 'app' | 'source' | 'off'; error: string | null }
const STEP: [number, string][] = [[85, 'Essai de la nouvelle version'], [35, 'Installation'], [15, 'Téléchargement'], [0, 'Copie de ton travail']]

/** The version in the status line. Says when a newer one exists, installs it, starts it again. The work is stored elsewhere and copied first. */
export function Update({ version }: { version?: string }) {
  const [s, setS] = useState<State>(), [open, setOpen] = useState(false), [say, setSay] = useState(''), [saved, setSaved] = useState(''), [turning, setTurning] = useState(false)
  const bad = (e: unknown) => setSay((e as Error).message), job = useJob<{ version: string; backup: string }>('update', bad), at = job.share * 100
  const look = (force = false) => api<State>('/update' + (force ? '?force=true' : '')).then(x => { setS(x); setSay(x.error ? 'GitHub ne répond pas. Réessaie plus tard.' : force && !x.available ? 'Tu as la dernière version.' : '') }).catch(bad)
  useEffect(() => { look(); const t = setInterval(look, 6 * 3600e3); return () => clearInterval(t) }, [])
  const restart = async () => {
    setTurning(true)
    try { await api('/update/restart', {}) } catch (e) { setTurning(false); return bad(e) }
    for (let i = 0; i < 90; i++) { await new Promise(r => setTimeout(r, 1000)); try { const x = await api<{ version: string }>('/status'); if (x.version !== version || i > 20) return location.reload() } catch { /* still starting */ } }
    setTurning(false); setSay("Le terminal n'est pas revenu. Rouvre-le depuis ton bureau.")
  }
  const save = () => api<{ file: string; folder: string }>('/backup', {}).then(r => setSaved(`${r.folder}/${r.file}`)).catch(bad)
  const news = s?.available && s.latest
  return <><button className={'ver' + (news ? ' new' : '')} title={tr('Version et mises à jour')} onClick={() => setOpen(true)}>{news ? <><Download size={12} />{`${tr('Version')} ${s.latest} ${tr('disponible')}`}</> : `v${version ?? ''}`}</button>
    {open && <dialog className="keep-box ver-box" aria-label="Version et mises à jour" ref={d => { if (d && !d.open) d.showModal() }} onClose={() => setOpen(false)} onClick={e => { if (e.target === e.currentTarget) setOpen(false) }}><form onSubmit={e => e.preventDefault()}>
      <header><h2>Version et mises à jour</h2><button className="ghost" aria-label="Fermer" onClick={() => setOpen(false)}>×</button></header>
      <dl><div><dt>Ta version</dt><dd>{version}</dd></div><div><dt>Dernière version</dt><dd>{s?.latest ?? '–'}</dd></div></dl>
      {news && s.notes && <pre>{s.notes}</pre>}
      <p>{s?.mode === 'app' ? "Ton travail est rangé à part du programme. Une copie est faite avant chaque mise à jour, et l'ancienne version revient si la nouvelle ne démarre pas." : s?.mode === 'source' ? 'Tu utilises le code du projet. Mets-le à jour avec git pull, tes modifications restent.' : 'Ce terminal tourne depuis le code du projet. Pour le mettre à jour, lance git pull dans son dossier, puis rouvre-le.'}</p>
      {job.busy && <div className="ver-run"><i><u style={{ width: `${Math.max(3, at)}%` }} /></i><span>{STEP.find(([k]) => at >= k)![1]}</span></div>}
      {turning && <p>Le terminal redémarre…</p>}{say && <p className="warn">{say}</p>}{saved && <p className="ver-path">{`${tr('Copie enregistrée ici.')} ${saved}`}</p>}
      <footer>{job.result && !job.busy ? <button className="primary" disabled={turning} onClick={restart}>Redémarrer sur la nouvelle version</button> : news && s.mode === 'app' ? <button className="primary" disabled={job.busy} onClick={() => { setSay(''); job.start('/jobs/update', {}) }}>Mettre à jour</button> : s && s.mode !== 'off' && <button onClick={() => look(true)}>Chercher une mise à jour</button>}
        <button onClick={save}>Sauvegarder mon travail</button></footer></form></dialog>}</>
}
