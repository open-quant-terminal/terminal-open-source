import { Component, type ReactNode } from 'react'

/** One screen that breaks must not take the whole terminal down: the others keep working, and this one can be opened again. */
export class Guard extends Component<{ children: ReactNode }, { error?: Error }> {
  state: { error?: Error } = {}
  static getDerivedStateFromError(error: Error) { return { error } }
  render() {
    const { error } = this.state
    if (!error) return this.props.children
    return <div className="empty stack" role="alert"><b>Cet écran a rencontré une erreur.</b><p>Le reste du terminal continue de fonctionner.</p><code>{error.message}</code><div className="row"><button className="primary" onClick={() => this.setState({ error: undefined })}>Rouvrir l'écran</button></div></div>
  }
}
