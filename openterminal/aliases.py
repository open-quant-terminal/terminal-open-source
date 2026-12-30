"""Other names people type when they look for an indicator, in French and in English."""
from __future__ import annotations

from .indicators import CATALOG, PACKS

_OLDER = """
SMA|moyenne mobile simple, moyenne mobile, mms, ma, moving average, mm200, mm50, sma 200, sma 50
EMA|moyenne mobile exponentielle, mme, moyenne exponentielle, ema200, ema50, ema20, ema 200, ema 50, ema 20
WMA|moyenne mobile pondérée
HMA|hull, moyenne de hull
RMA|smma, moyenne de wilder, smoothed moving average
VWMA|moyenne pondérée par le volume
MAENV|enveloppe, enveloppes, envelopes
BBANDS|bollinger, bandes de bollinger, bb
PERCENTB|bollinger %b, pourcentage b
BBW|largeur des bandes de bollinger, bollinger width, coefficient of variation, coefficient de variation
KELTNER|canal de keltner, keltner channels
KC|canal de keltner
DONCHIAN|canal de donchian, plus haut plus bas, turtle, tortues, breakout, cassure
ICHIMOKU|nuage, kumo, tenkan, kijun, chikou, senkou
SUPERTREND|super trend, super tendance
SAR|sar parabolique, parabolic, psar
VOLRATIO|short/long volatility, connors 6/100, volatilité courte sur longue
WIDTH|donchian width, largeur du donchian
ATRRANK|atr percentile, rang de l'atr
DOWNSHARE|downside semivariance, volatilité baissière
CE|chandelier exit, stop chandelier
CKSP|stop chande
UTBOT|ut bot, atr trailing stop, stop suiveur, trailing stop
REGCHANNEL|canal de régression
LINEARREG|régression linéaire, lsma, least squares, end-point moving average
RSI|force relative, surachat, survente, overbought, oversold
STOCH|stochastique, stochastic, slow stochastic, full stochastic, smoothed williams %r
STOCHF|stochastique rapide
STOCHRSI|stochastique rsi, stoch rsi
MACD|convergence divergence, macd histogram, histogramme, osma
ADX|force de la tendance, trend strength, dmi
PLUS_DI|di+, +di, dmi
MINUS_DI|di-, -di, dmi
CCI|commodity channel
WILLR|williams, %r, percent r
AO|awesome, bill williams, elliott wave oscillator, ewo
MOM|élan, momentum
ROC|taux de variation, variation
SQZMOM|squeeze momentum, squeeze, compression
SQUEEZE|ttm squeeze, compression
WAVETREND|wt, wave trend, cipher, vumanchu, market cipher
QQE|qqe mod
STC|schaff
ATR|volatilité, amplitude moyenne, range moyen
NATR|atr en pourcentage, atr %
ADR|range journalier moyen, average daily range
STDDEV|écart-type, écart type, volatilité
REALVOL|volatilité réalisée, volatilité historique, historical volatility
OBV|volume cumulé, on balance
AD|accumulation distribution, accumulation/distribution
CMF|chaikin, flux d'argent, intraday intensity
MFI|flux d'argent, money flow
RVOL|volume relatif, relative volume, volume inhabituel
VWAP|prix moyen pondéré par le volume, vwap du jour, session vwap, volume weighted average price
VWAPBANDS|vwap bands, bandes vwap, écart-type vwap, vwap deviation, vwap standard deviation
WEEKVWAP|vwap hebdomadaire, vwap de la semaine
MONTHVWAP|vwap mensuel, vwap du mois
RVWAP|vwap glissant, rolling vwap
ANCHOREDVWAP|avwap, anchored vwap, vwap ancré, midas, vwap swing high, vwap swing low
VWAPDIST|distance au vwap, écart au vwap
TWAP|time weighted average price
OPENRANGE|orb, opening range breakout, opening range, cassure d'ouverture, range d'ouverture, range ouverture, orb crypto, orb utc
SESSION|session, séance, haut et bas de session
ASIARANGE|range asiatique, session asie, asian session
LONDONRANGE|range de londres, session londres, london session, london killzone
NYRANGE|range de new york, session new york, new york session
MONDAYRANGE|range du lundi, first day of the week
PREVDAY|pdh, pdl, pdc, plus haut de la veille, plus bas de la veille, previous day high, clôture de la veille, previous close
PREVWEEK|pwh, pwl, plus haut de la semaine dernière, previous week high
PREVMONTH|pmh, pml, plus haut du mois dernier
DAYOPEN|ouverture du jour, open du jour, daily open
WEEKOPEN|ouverture de la semaine, weekly open
MONTHOPEN|ouverture du mois, monthly open
PIVOT|points pivots, pivot points, r1, s1, r2, s2
PIVOTFIB|pivots fibonacci
CAMARILLA|pivots camarilla, h3, l3, h4, l4
FIBO|fibonacci, retracement, 0.618, 61.8
FIBOTARGET|fibonacci, extension, projection
SRLEVEL|support, résistance, support et résistance
TRENDLINE|ligne de tendance, droite de tendance, trend line
ROUNDNUMBER|chiffre rond, nombre rond, niveau psychologique
SWING|swing high, swing low, sommet, creux
ZIGZAG|zig zag
FRACTAL|fractale, fractales
VPROFILE|volume profile, profil de volume, poc, vah, val, value area, vpvr, profil visible
DAYPROFILE|volume profile, poc de la veille, value area, market profile
FVG|fair value gap, imbalance, déséquilibre
FVGZONE|fair value gap, imbalance, déséquilibre, fvg
IFVG|inversion fvg, inverse fair value gap
ORDERBLOCK|order block, ob, bloc d'ordres, smc, smart money
BREAKER|breaker block
BOSCHOCH|bos, choch, break of structure, change of character, cassure de structure, smc, smart money concepts
MSS|market structure shift, changement de structure
SWEEP|prise de liquidité, liquidity grab, liquidity sweep, stop hunt, chasse aux stops, smc
EQHL|equal highs, equal lows, sommets égaux, creux égaux
LIQUIDITY|liquidité, buy side, sell side, bsl, ssl
PREMIUM|premium, discount, équilibre, dealing range
OTE|optimal trade entry
KILLZONE|kill zone, killzones
JUDAS|judas swing, faux départ, asia sweep
CRT|candle range theory
DELTA|delta, acheteurs vendeurs, footprint, order flow
CVD|delta cumulé, cumulative delta, order flow
ABSORPTION|absorption
GAP|écart d'ouverture, gap d'ouverture
INSIDE|inside bar, bougie intérieure
OUTSIDE|outside bar, bougie extérieure
NARROW|nr7, narrow range
STREAK|bougies de suite, bougies consécutives, consecutive closes
HA|heikin ashi, heiken ashi
PINBAR|pin bar, mèche, rejet, tail bar
INSIDEBREAK|cassure inside bar
DOUBLE|double sommet, double creux, double top, double bottom
HEADSHOULDERS|tête et épaules, épaule tête épaule, ete
TRIANGLE|triangle, cassure de triangle
WEDGE|biseau, wedge
FLAG|drapeau, flag, fanion, high tight flag
BREAKRETEST|cassure et retest, break and retest, pullback sur niveau
RSIDIV|divergence, divergence rsi
MACDDIV|divergence macd
SPRING|wyckoff, upthrust
TDSETUP|td sequential, demark, 9 de demark
MASTACK|alignement des moyennes, moyennes alignées, triple cross, triple croisement
PULLBACK|repli, retour sur la moyenne
MADISTANCE|distance à la moyenne, écart à la moyenne
ZSCORE|retour à la moyenne, mean reversion, z score
HOUR|heure, filtre horaire
WEEKDAY|jour de la semaine, lundi, vendredi
DRAWDOWN|baisse depuis le plus haut, buy the dip
CDLENGULFING|avalement, englobante, engulfing
CDLHAMMER|marteau, hammer
CDLSHOOTINGSTAR|étoile filante, shooting star
CDLHANGINGMAN|pendu, hanging man
CDLINVERTEDHAMMER|marteau inversé
ELDERIMPULSE|elder impulse, impulse system
CDLDOJI|doji, indécision
CDLDRAGONFLYDOJI|doji libellule
CDLGRAVESTONEDOJI|doji pierre tombale
CDLMORNINGSTAR|étoile du matin
CDLEVENINGSTAR|étoile du soir
CDLHARAMI|harami, femme enceinte
CDLPIERCING|pénétrante haussière
CDLDARKCLOUDCOVER|nuage noir, couverture en nuage noir
CDL3WHITESOLDIERS|trois soldats blancs
CDL3BLACKCROWS|trois corbeaux noirs
CDLMARUBOZU|marubozu, bougie pleine
ERI|elder ray, bulls power, bears power
SMI|dss blau, stochastique de blau
WOODIESCCI|turbo cci
DISPARITY|levy relative strength, rsl, bias, mayer multiple
PVO|volume macd, macd du volume
UPVOLUME|up/down volume ratio
EFI|force index, indice de force
MARKETFI|range per volume, bw mfi
SHARPE|risk-adjusted momentum
CTI|correlation trend, tendance par corrélation
SINCEOPEN|minutes depuis l'ouverture
DEMA|leader ema, double exponentielle
ALPHABETA|holt, constant-gain kalman
T3|tillson, coral
MASLOPE|angle de la moyenne
MIDPRICE|tether line
FVGMIDDLE|consequent encroachment, ce
PSY|up-day share
PERCENTRANK|quantile rank, rang
AUTOCORR|autocorrélation
FOSC|forecast error
IBS|closing strength, force de clôture
EFFORT|vsa, volume spread analysis
NODEMAND|vsa, volume spread analysis
CLIMAX|vsa
MAMA|fama, mesa
CMOU|directional efficiency, signed efficiency ratio, efficacité directionnelle
CDLSPINNINGTOP|toupie
"""
WORDS = {k: v for k, v in (line.split("|") for line in _OLDER.strip().splitlines())} | {e.name: e.words for e in PACKS.values() if e.words}
assert set(WORDS) <= set(CATALOG), sorted(set(WORDS) - set(CATALOG))
