import { lang } from './lang'

/** Names that come from the server or from TA-Lib, said in plain words. A name that is not here is shown as it is. */
const SETTINGS: Record<string, [string, string]> = {
  timeperiod: ['Période', 'Period'], n: ['Bougies', 'Bars'], period: ['Période', 'Period'], fastperiod: ['Rapide', 'Fast'], fast: ['Rapide', 'Fast'], slowperiod: ['Lente', 'Slow'], slow: ['Lente', 'Slow'], signalperiod: ['Signal', 'Signal'], signal: ['Signal', 'Signal'],
  mult: ['Multiple', 'Multiple'], multiplier: ['Multiple', 'Multiple'], factor: ['Multiple', 'Multiple'], matype: ['Type de moyenne', 'Average type'], penetration: ['Pénétration', 'Penetration'], nbdev: ['Écarts types', 'Deviations'], nbdevup: ['Écarts en haut', 'Deviations up'], nbdevdn: ['Écarts en bas', 'Deviations down'],
  fastk_period: ['%K rapide', 'Fast %K'], slowk_period: ['%K lent', 'Slow %K'], slowd_period: ['%D lent', 'Slow %D'], fastd_period: ['%D rapide', 'Fast %D'], slowk_matype: ['Moyenne de %K', '%K average'], slowd_matype: ['Moyenne de %D', '%D average'], fastd_matype: ['Moyenne de %D', '%D average'],
  smooth: ['Lissage', 'Smoothing'], size: ['Taille mini', 'Min size'], bins: ['Tranches', 'Slices'], area: ['Zone (%)', 'Area (%)'], start: ['Début', 'Start'], end: ['Fin', 'End'], window: ['Fenêtre', 'Window'], lag: ['Décalage', 'Shift'], tol: ['Tolérance', 'Tolerance'], days: ['Jours', 'Days'], edge: ['Bord (%)', 'Edge (%)'], look: ['Bougies regardées', 'Bars looked at'], wide: ['Fois plus lent', 'Times slower'], minutes: ['Minutes', 'Minutes'],
  mid: ['Moyenne', 'Middle'], trend: ['Tendance', 'Trend'], ratio: ['Rapport', 'Ratio'], pause: ['Pause', 'Pause'], wait: ['Attente', 'Wait'], decay: ['Mémoire', 'Decay'], k: ['Pas', 'Step'], alpha: ['Alpha', 'Alpha'], beta: ['Bêta', 'Beta'],
  conversion: ['Conversion', 'Conversion'], base: ['Base', 'Base'], span: ['Span B', 'Span B'], atrperiod: ["Période de l'ATR", 'ATR period'], annualization: ['Annualisation', 'Annualisation'], acceleration: ['Accélération', 'Acceleration'], maximum: ['Maximum', 'Maximum'], emaperiod: ['Période EMA', 'EMA period'],
}
const FAMILIES: Record<string, string> = {
  'Moving average cross': 'Croisement de moyennes', 'Price vs average': 'Prix contre moyenne', 'RSI reversal': 'Retournement RSI', 'RSI momentum': 'Élan RSI', 'Bollinger reversal': 'Retournement Bollinger', 'Bollinger breakout': 'Cassure Bollinger', 'Donchian breakout': 'Cassure Donchian', 'Keltner breakout': 'Cassure Keltner',
  Momentum: 'Élan', 'Z-score reversal': 'Retournement Z-score', 'CCI reversal': 'Retournement CCI', 'Williams %R reversal': 'Retournement Williams %R', 'ADX trend': 'Tendance ADX', 'Parabolic SAR': 'SAR parabolique', 'Money flow reversal': 'Retournement MFI', 'Session breakout': 'Cassure de session', Random: 'Au hasard',
}
export const setting = (k: string) => SETTINGS[k]?.[lang === 'fr' ? 0 : 1] ?? k
/** `SUPERTREND mult (2)` as people say it: what the setting is, then the indicator. */
export const knob = (l: string) => { const m = l.match(/^(\S+) (\S+) \(.*\)$/); return m ? `${setting(m[2])} ${m[1]}` : l }
export const family = (f: string) => lang === 'fr' ? FAMILIES[f] ?? f : f
