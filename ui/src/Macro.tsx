import { useState } from 'react'
import type { Ctx } from './App'
import { Keep, Tabs } from './Kit'
import './macro.css'
import { Growth, Jobs, Prices } from './macro/Economy'
import { Agenda, Assets, Positions } from './macro/Markets'
import { Money, Risk } from './macro/Money'
import { Overview } from './macro/Overview'
import { Rates } from './macro/Rates'

export { Countdown, Keys, Spark, useClock, when, type Calendar, type Event } from './macro/kit'

const TABS = [['home', "Vue d'ensemble"], ['rates', 'Taux et courbe'], ['prices', 'Inflation'], ['jobs', 'Emploi'], ['growth', 'Croissance'], ['money', 'Fed et liquidité'], ['risk', 'Crédit et stress'], ['positions', 'Positions'], ['assets', 'Actifs croisés'], ['agenda', 'Calendrier']] as const
export function Macro(c: Ctx) {
  const [on, set] = useState<(typeof TABS)[number][0]>('home')
  return <div className="sx-inst"><Tabs list={TABS} on={on} set={set} /><Keep on={on} show={{ home: () => <Overview {...c} />, rates: () => <Rates />, prices: () => <Prices />, jobs: () => <Jobs />, growth: () => <Growth />, money: () => <Money />, risk: () => <Risk />, positions: () => <Positions />, assets: () => <Assets />, agenda: () => <Agenda {...c} /> }} /></div>
}
