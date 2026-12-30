"""How the chart must draw each output of each indicator. Served with the catalogue (GET /api/indicators, field `display`).

{"outputs": {output: {"label", "draw", "pane", ...}}, "bounds", "guides", "decimals", ...}

draw    line    a curve
        hist    bars from 0
        step    a level that holds, then jumps: never joined by a slope
        zone    a filled band between this output and the one named by "to"
        dots    a point: at its value (Parabolic SAR), or at the bar when "at" says "above" or "below" (an event without direction)
        arrow   an event: up below the bar when positive, down above the bar when negative, nothing at 0
        state   a regime that lasts: a coloured strip, never a curve. "states" names the values
        fill    on a line: tint the band up to this other output, by which of the two is on top
        hidden  not drawn alone: "paints" names the output whose colour it gives (1 up, -1 down)
pane    price (on the candles) or own
tone    up or down, when the output belongs to one side
fit     false: the price scale must ignore this output, else a far level flattens the candles
axis    2: another scale, on the left of the same pane
format  price (decimals of the market), volume (K, M, B) or auto (3 significant digits): then `decimals` is null
bounds  limits of the pane, null on a free side. guides: horizontal lines to draw
warmup  bars needed before the value stops depending on where the history starts, at the default settings (gap under 0.1 %). Or a calendar unit. "start": it always
        depends on the first bar, only its moves can be read, never its level
needs   volume or intraday. empty: the sentence to show when the market does not give it
robust  true: a few huge bars, scale the pane on the 2nd to 98th percentiles of what is in view
candles the four outputs that form candles
"""
from __future__ import annotations

import re
from functools import lru_cache

from .derived import BASE, READINGS
from .indicators import _PERIOD, CATALOG
from .sheets import BOUNDS
from .stance import NEUTRAL, READ, SIGNED


def _set(text: str) -> set[str]:
    return set(text.split())


def _table(text: str) -> dict[str, str]:
    return {k.strip(): v.strip() for k, v in (line.split("|") for line in text.strip().splitlines())}


# ---------------------------------------------------------------- short names of the outputs, in French

LABEL = _table("""
upper|Bande haute
upperband|Bande haute
middle|Milieu
middleband|Milieu
lower|Bande basse
lowerband|Bande basse
upper1|Bande haute 1
upper2|Bande haute 2
upper3|Bande haute 3
lower1|Bande basse 1
lower2|Bande basse 2
lower3|Bande basse 3
high|Haut
low|Bas
open|Ouverture
close|Clôture
price|Prix
signal|Ligne signal
histogram|Histogramme
trigger|Déclencheur
average|Moyenne
fast|Rapide
slow|Lente
vwap|VWAP
pivot|Pivot
r1|Résistance 1
r2|Résistance 2
r3|Résistance 3
r4|Résistance 4
s1|Support 1
s2|Support 2
s3|Support 3
s4|Support 4
resistance|Résistance
support|Support
bull_top|Zone d'achat, haut
bull_bottom|Zone d'achat, bas
bear_top|Zone de vente, haut
bear_bottom|Zone de vente, bas
top|Haut de zone
bottom|Bas de zone
bull|Acheteurs
bear|Vendeurs
bulls|Acheteurs
bears|Vendeurs
buy|Compte achat
sell|Compte vente
up|Hausse
down|Baisse
from_high|Depuis le plus haut
from_low|Depuis le plus bas
poc|Prix le plus échangé (POC)
vah|Haut de valeur (VAH)
val|Bas de valeur (VAL)
trend|Tendance
macd|MACD
macdsignal|Ligne signal
macdhist|Histogramme
macdv|MACD-V
macdvsignal|Ligne signal
macdvhist|Histogramme
rsi|RSI
slowk|%K
slowd|%D
fastk|%K
fastd|%D
k|%K
d|%D
j|%J
kst|KST
kstsignal|Ligne signal
kvo|KVO
kvosignal|Ligne signal
smi|SMI
smisignal|Ligne signal
fisher|Fisher
aroondown|Aroon bas
aroonup|Aroon haut
bullpower|Force acheteuse
bearpower|Force vendeuse
swinghigh|Sommet confirmé
swinglow|Creux confirmé
plusvi|VI+
minusvi|VI-
wt1|WaveTrend
wt2|Ligne signal
jaw|Mâchoire
teeth|Dents
lips|Lèvres
long|Stop des achats
short|Stop des ventes
highstop|Stop haut
lowstop|Stop bas
conversion|Tenkan
base|Kijun
span_a|Nuage, bord A
span_b|Nuage, bord B
mama|MAMA
fama|FAMA
zigzag|Zig Zag
haopen|Ouverture HA
hahigh|Haut HA
halow|Bas HA
haclose|Clôture HA
sine|Sinus
leadsine|Sinus en avance
inphase|Partie en phase
quadrature|Partie en quadrature
warning|Alerte
dev1|Stop 1
dev2|Stop 2
dev3|Stop 3
session|Session
cycle|Cycle
day|Jour
week|Semaine
angle|Angle
level|Niveau
ema|EMA
bars|Bougies écoulées
highs|Sommets de suite
lows|Creux de suite
high_count|Compte des hauts
low_count|Compte des bas
since_high|Depuis le dernier haut
since_low|Depuis le dernier bas
fast_top|Bande rapide, haut
fast_bottom|Bande rapide, bas
slow_top|Bande lente, haut
slow_bottom|Bande lente, bas
strong|Extrême fort
weak|Extrême faible
buy_side|Liquidité au-dessus
sell_side|Liquidité en dessous
internal|Structure interne
external|Structure externe
side|Signal
count|Nombre
direction|Direction
zone|Zone de prix
""")
OWN = {n: dict(x.split("=") for x in rest) for n, *rest in (line.split("|") for line in """
KDJ|k=%K|d=%D|j=%J
MACZ|line=MAC-Z
TDI|price=RSI lissé|signal=Ligne signal|base=Base
MACDCOLOR|colour=Couleur|slope=Pente
SQZMOM|momentum=Momentum|squeeze=Compression
CORRCYCLE|real=Partie réelle|imaginary=Partie imaginaire|angle=Angle du cycle|state=Régime
VOSS|voss=Prédicteur|filter=Filtre
BANDPASS|signal=Filtre|trigger=Déclencheur
TRUNCBP|truncated=Filtre tronqué|bandpass=Filtre complet
ONSETTREND|early=Alerte|late=Confirmation
PRECISIONTREND|trend=Tendance|speed=Vitesse
CYBERCYCLE|cycle=Cycle|trigger=Déclencheur
GATOR|upper=Mâchoire et dents|lower=Dents et lèvres
WOODIESCCI|cci=CCI|turbo=CCI rapide
RWI|up=Marche haussière|down=Marche baissière
MACDLEADER|leader=MACD Leader|macd=MACD
TCF|up=Continuation haussière|down=Continuation baissière
TRENDDETECT|index=Force|direction=Direction
RSIZONES|rsi=RSI|upper=Seuil haut|lower=Seuil bas
COMPOSITE|line=Composite|fast=Moyenne rapide|slow=Moyenne lente
RAINBOWOSC|line=Oscillateur|width=Largeur
ARBR|ar=AR, ambiance|br=BR, volonté
SSL|up=Ligne haute|down=Ligne basse
BOSCHOCH|bos=Cassure (BOS)|choch=Changement (CHoCH)|trend=Structure
DOUBLEBB|upper2=Bande haute, 2 écarts|upper1=Bande haute, 1 écart|middle=Milieu|lower1=Bande basse, 1 écart|lower2=Bande basse, 2 écarts|zone=Zone de prix
FIBBB|up1000=Bande haute 1|up618=Bande haute 0.618|up382=Bande haute 0.382|middle=Milieu|low382=Bande basse 0.382|low618=Bande basse 0.618|low1000=Bande basse 1
FIBATR|up4236=Bande haute 4.236|up2618=Bande haute 2.618|up1618=Bande haute 1.618|middle=Milieu|low1618=Bande basse 1.618|low2618=Bande basse 2.618|low4236=Bande basse 4.236
FIBO|r382=Retracement 38.2 %|r500=Retracement 50 %|r618=Retracement 61.8 %
FIBOTARGET|t1272=Extension 127.2 %|t1618=Extension 161.8 %
TURTLECHANNEL|upper=Entrée achat|lower=Entrée vente|exit_long=Sortie achat|exit_short=Sortie vente|side=Sens
DINAPOLI|d3x3=Moyenne 3 avancée de 3|d7x5=Moyenne 7 avancée de 5|d25x5=Moyenne 25 avancée de 5
HULLBAND|hull=Hull|earlier=Hull, 2 bougies avant|side=Sens
EMACLOUD|fast=EMA rapide|slow=EMA lente|side=Sens
ANDEAN|bull=Acheteurs|bear=Vendeurs|signal=Ligne signal
ALPHABETA|level=Prix filtré|slope=Vitesse
CMAUHL|average=Moyenne corrigée|price=Filtre du prix
ZLEC|line=Moyenne corrigée|ema=EMA
ITREND|line=Tendance|trigger=Déclencheur
CPR|upperband=Haut du CPR|middleband=Pivot|lowerband=Bas du CPR
DAYCPR|top=Haut du CPR|pivot=Pivot|bottom=Bas du CPR
WEEKCPR|top=Haut du CPR|pivot=Pivot|bottom=Bas du CPR
MONTHCPR|top=Haut du CPR|pivot=Pivot|bottom=Bas du CPR
PREVDAY|high=Haut de la veille|low=Bas de la veille|close=Clôture de la veille
PREVWEEK|high=Haut semaine passée|low=Bas semaine passée|close=Clôture semaine passée
PREVMONTH|high=Haut mois passé|low=Bas mois passé|close=Clôture mois passé
PREVQUARTER|high=Haut trimestre passé|low=Bas trimestre passé
PREVYEAR|high=Haut année passée|low=Bas année passée
DAYOPEN|open=Ouverture du jour
WEEKOPEN|open=Ouverture de la semaine
MONTHOPEN|open=Ouverture du mois
QUARTEROPEN|open=Ouverture du trimestre
YEAROPEN|open=Ouverture de l'année
MIDNIGHT|open=Minuit à New York
OPENAT|open=Ouverture à l'heure choisie
RTHCLOSE|close=Clôture de séance
ATH|high=Plus haut historique
PREVHOUR|high=Haut de l'heure passée|low=Bas de l'heure passée
HILO52|high=Plus haut 52 semaines|low=Plus bas 52 semaines
DIST52|from_high=Écart au haut 52 sem.|from_low=Écart au bas 52 sem.
PREVDAYMID|middle=Milieu de la veille
PREVWEEKMID|middle=Milieu semaine passée
HALFBACK|middle=Milieu du jour
ORBMID|middle=Milieu de l'ouverture
SWING|high=Dernier sommet|low=Dernier creux
EQHL|high=Sommets égaux|low=Creux égaux
IBEXT|up50=Extension haute 50 %|down50=Extension basse 50 %|up100=Extension haute 100 %|down100=Extension basse 100 %|up200=Extension haute 200 %|down200=Extension basse 200 %
ORBTARGETS|up1=Objectif haut 1|down1=Objectif bas 1|up2=Objectif haut 2|down2=Objectif bas 2
PRICEMODE|mode=Prix le plus visité
RBREAKER|break_up=Cassure haute|sell_setup=Préparation vente|sell_enter=Entrée vente|buy_enter=Entrée achat|buy_setup=Préparation achat|break_down=Cassure basse
SQUARE9|up=Écart au niveau haut|down=Écart au niveau bas
RTHGAPFILL|level=Niveau à combler|side=Sens
CMEGAP|level=Niveau à combler|side=Sens
STDVPROJ|x1=Projection 1|x2=Projection 2|x25=Projection 2.5|x4=Projection 4
FVGMIDDLE|bull=Milieu du gap haussier|bear=Milieu du gap baissier
OPENGAPS|bull=Gaps haussiers ouverts|bear=Gaps baissiers ouverts
AMDPHASE|phase=Phase|side=Sens de la manipulation
TURTLETREND|fast=Tendance 20|slow=Tendance 55
SARSTATE|side=Sens|bars=Bougies dans ce sens
OBVM|obv=OBV|signal=Moyenne
NVISIGNAL|nvi=NVI|signal=Moyenne
VPCI|vpci=VPCI|signal=Ligne signal
OPEX|day=Jour d'échéance|week=Semaine d'échéance
QUADWITCH|day=Jour d'échéance|week=Semaine d'échéance
MOONPHASE|age=Âge de la lune, en jours|light=Part éclairée
SEMIVOL|up=Volatilité à la hausse|down=Volatilité à la baisse
NIGHTVOL|day=Volatilité de séance|night=Volatilité hors séance
THERMOMETER|heat=Température|average=Moyenne
DAMIANI|vol=Volatilité|threshold=Seuil
WADDAH|up=Poussée haussière|down=Poussée baissière|explosion=Explosion|dead=Zone morte
STAGE|stage=Phase|side=Changement
MEASUREDMOVE|target=Objectif|side=Sens
TDCOUNTDOWN|buy=Compte achat|sell=Compte vente|side=13 atteint
TDCOMBO|buy=Compte achat|sell=Compte vente|side=13 atteint
BBIBOLL|middle=BBI
VWAPEXTREME|from_high=VWAP depuis le haut|from_low=VWAP depuis le bas
ANCHOREDVWAP|from_high=VWAP depuis le sommet|from_low=VWAP depuis le creux
LINREGCANDLES|signal=Moyenne
SUPERPASS|line=Filtre|upper=Seuil haut|lower=Seuil bas
STMACD|line=MACD stochastique
OTT|average=Moyenne|line=Stop suiveur|side=Sens
PMAX|average=Moyenne|line=Stop suiveur|side=Sens
ZIGZAG|zigzag=Dernier extrême|trend=Sens|pivotidx=Numéro du pivot
""".strip().splitlines())}
OWN["MURREY"] = {f"line{k}": f"Ligne {k}/8" for k in range(9)}
OWN["RAINBOWMA"] = {f"r{k}": f"Moyenne lissée {k} fois" for k in range(1, 11)}
# Indicators with one output: what the curve is. The others keep their code (RSI, EMA, ATR...), known by everyone.
ALONE = _table("""
AC|Accélérateur AC
AD|Ligne A/D
ADAPTLAGUERRE|Laguerre adaptatif
ADAPTCCI|CCI adaptatif
ADAPTRSI|RSI adaptatif
ADAPTSTOCH|Stochastique adaptatif
ACPERIOD|Période du cycle
INSTPERIOD|Période du cycle
HT_DCPERIOD|Période du cycle
HT_DCPHASE|Phase du cycle
HT_TRENDLINE|Tendance de Hilbert
HT_TRENDMODE|Tendance ou cycle
ADR|Amplitude des bougies
AHRENS|Moyenne d'Ahrens
AO|Awesome Oscillator
ARMSMA|Moyenne d'Arms
AROONOSC|Oscillateur Aroon
ATRMA|EMA réglée sur l'ATR
AVGDEV|Écart moyen
AVGPRICE|Prix moyen
MEDPRICE|Prix médian
TYPPRICE|Prix typique
WCLPRICE|Prix pondéré
BBW|Largeur des bandes
BLACKMANMA|Moyenne de Blackman
HAMMINGMA|Moyenne de Hamming
HANNMA|Moyenne de Hann
EPANMA|Moyenne d'Epanechnikov
FIBMA|Moyenne de Fibonacci
PASCALMA|Moyenne de Pascal
CUBEDWMA|Moyenne au cube
SQUAREWMA|Moyenne au carré
SQRTWMA|Moyenne en racine
SYMWMA|Moyenne symétrique
BOP|Rapport de force
BUTTER3|Butterworth 3 pôles
SWAK_BUTTER|Butterworth
SWAK_GAUSS|Filtre gaussien
SWAK_BP|Passe-bande
SWAK_HP|Passe-haut
SWAK_2PHP|Passe-haut 2 pôles
ROOFING|Filtre Roofing
CG|Centre de gravité
CHOP|Indice de choppiness
CHOPTR|Indice de choppiness
COPPOCK|Courbe de Coppock
CORREL|Corrélation haut et bas
CYBERNETIC|Oscillateur Cybernetic
DAILYMA|Moyenne du jour
DAMPEDHOLT|Holt amorti
HWMA|Holt-Winters
DECYCLER|Decycler
DISPLACEDMA|Moyenne décalée
DOSC|Oscillateur dérivé
EFI|Indice de force
EHLERSFILTER|Filtre d'Ehlers
ELEGANT|Oscillateur Elegant
EMV|Facilité de mouvement
ER|Efficacité de Kaufman
FOSC|Écart à la prévision
HARMEAN|Moyenne harmonique
GEOMEAN|Moyenne géométrique
RMSMEAN|Moyenne quadratique
HODGESLEHMANN|Hodges-Lehmann
IBS|Place de la clôture
KALMAN|Filtre de Kalman
LAGUERRE|Filtre de Laguerre
LINEARREG|Régression linéaire
LINEARREG_ANGLE|Angle de la droite
LINEARREG_INTERCEPT|Départ de la droite
LINEARREG_SLOPE|Pente de la droite
TSF|Prévision linéaire
MARKETFI|Facilitation du marché
MASSI|Mass Index
MCGD|McGinley
MCNICHOLL|EMA de McNicholl
MEDIAN|Médiane
MIDPOINT|Milieu des clôtures
MIDPRICE|Milieu haut et bas
MINUS_DI|DI-
PLUS_DI|DI+
MINUS_DM|DM-
PLUS_DM|DM+
MOM|Momentum
MULTIEMA|EMA répétée
NADARAYA|Nadaraya-Watson
RQKERNEL|Noyau rationnel
ONEEURO|Filtre One Euro
OPTTRACK|Filtre optimal
PERCENTB|%B
PERCENTILE|Percentile
PERCENTRANK|Rang en %
POLYREG|Régression polynomiale
PSY|Ligne psychologique
RECMEDIAN|Oscillateur médian
ROC|Variation en %
ROCP|Variation
ROCR|Rapport au prix passé
ROCR100|Rapport au prix passé
ROGERSSATCHELL|Vol. Rogers-Satchell
RVOL|Volume relatif
SAR|SAR parabolique
SAREXT|SAR parabolique
SHARPE|Ratio de Sharpe
SORTINO|Ratio de Sortino
SI|Swing Index
ASI|Swing Index cumulé
SKEW|Asymétrie
KURTOSIS|Aplatissement
BETA|Bêta haut et bas
STDDEV|Écart type
VAR|Variance
TRANGE|Amplitude vraie
TRIMMEAN|Moyenne tronquée
WINSORMEAN|Moyenne winsorisée
ULCER|Ulcer Index
ULCER_ROLL|Ulcer Index
UNIVERSALOSC|Oscillateur universel
VAMA|Moyenne et volatilité
VWEMA|EMA pondérée en volume
VWHMA|Hull pondérée en volume
WILLR|Williams %R
ZLSMA|Régression sans retard
DELTA|Delta estimé
DELTASHARE|Delta en % du volume
CVD|Delta cumulé du jour
CVDROLL|Delta cumulé
BVC|Volume classé
VPIN|Toxicité du flux
EFFORT|Effort contre résultat
WEISWAVE|Vague de volume
UPVOLUME|Volume en hausse
TIMEVOLUME|Volume contre l'habitude
AMIHUD|Illiquidité
KYLE|Impact sur le prix
ROLLSPREAD|Spread de Roll
CORWIN|Spread estimé
ABDIRANALDO|Spread estimé
HOUR|Heure (UTC)
WEEKDAY|Jour de la semaine
MINUTE|Minute du jour
NYHOUR|Heure de New York
MONTHDAY|Jour du mois
MONTH|Mois
SESSIONID|Session
SINCEOPEN|Minutes depuis New York
SINCELONDON|Minutes depuis Londres
MONTHEND|Jours avant fin de mois
QUARTER|Trimestre
WEEKOFYEAR|Semaine de l'année
YEARDAY|Jour de l'année
WEEKOFMONTH|Semaine du mois
TRADINGDAY|Jour de bourse du mois
HALLOWEEN|Jours dans la saison
BAROFDAY|Bougie du jour
FUNDINGTIME|Minutes avant financement
STREAK|Bougies de suite
GAP|Gap d'ouverture
BODY|Corps de la bougie
AVGBODY|Corps moyen
WICKSHARE|Part des mèches
WICKS|Pression des mèches
HARUN|Bougies HA de suite
RANGESHRINK|Amplitudes qui baissent
INSIDECOUNT|Bougies dans la mère
PREMIUM|Place dans le range
KILLZONE|Kill zone
SILVERBULLET|Silver Bullet
VWAPZ|Écart au VWAP
VWAPSLOPE|Pente du VWAP
VWAPABOVE|Temps passé au-dessus
VWAPTWAP|Écart VWAP et TWAP
VWAPMA|Moyenne du VWAP
VWAPCROSSES|Croisements du VWAP
VWAPWIDTH|Largeur des bandes
VWAPDIST|Écart au VWAP
VWAPPREVDAY|VWAP de la veille
VWAPPREVWEEK|VWAP semaine passée
VWAPPREVMONTH|VWAP mois passé
WEEKVWAP|VWAP de la semaine
MONTHVWAP|VWAP du mois
VWAPQUARTER|VWAP du trimestre
VWAPYEAR|VWAP de l'année
RVWAP|VWAP glissant
TWAP|TWAP
RSIVOL|RSI du volume
VOLUMEZ|Volume, en écarts types
OBVOSC|Oscillateur OBV
OBVRSI|RSI de l'OBV
NETVOL|Volume net
VWRSI|RSI pondéré en volume
VWMOM|Momentum et volume
VOLACC|Accumulation de volume
WEEKDAYVOL|Volume du même jour
RVOLDAY|Volume relatif du jour
DISTDAYS|Jours de distribution
SMARTMONEY|Smart Money Index
PVCORR|Corrélation prix volume
VOLPCT|Percentile du volume
DOLLARVOL|Valeur échangée
CUMMF|Flux cumulé
VOLTREND|Tendance du volume
TDPRESSURE|Pression TD
BETTERVOLUME|Type de volume
MFCOLOR|Couleur du volume
PVRANK|Rang prix volume
DEMANDINDEX|Indice de demande
IFISHMFI|MFI transformé
IFISHRSI|RSI transformé
IFISHSTOCH|Stochastique transformé
FISHERRSI|Fisher du RSI
ATRRANK|Percentile de l'ATR
REALVOL|Volatilité réalisée
PARKINSON|Vol. Parkinson
GARMANKLASS|Vol. Garman-Klass
YANGZHANG|Vol. Yang-Zhang
HISTVOL|Volatilité annualisée
HODGESTOMPKINS|Vol. Hodges-Tompkins
GARCH|Volatilité GARCH
GJRGARCH|Volatilité GJR
BIPOWER|Volatilité sans sauts
EWMAVOL|Volatilité EWMA
VOLRATIO|Rapport de volatilité
ATRRATIO|ATR court sur long
WIDTH|Largeur du canal
KELTNERWIDTH|Largeur du canal
RIBBONWIDTH|Largeur du ruban
KUMOTHICK|Épaisseur du nuage
CPRWIDTH|Largeur du CPR
ORBWIDTH|Largeur de l'ouverture
ADRPCT|Amplitude moyenne du jour
AWR|Amplitude de la semaine
BBWP|Percentile de largeur
WVF|VIX Fix
HVPERCENTILE|Percentile de volatilité
HVRANK|Rang de volatilité
SCHWAGERVR|Ratio de Schwager
JUMPSHARE|Part des sauts
VOLOFVOL|Vol. de la volatilité
TRZ|Amplitude, écarts types
TRRANK|Percentile d'amplitude
VOLCONE|Place dans le cône
RANGEPCT|Amplitude en %
VOLREGIME|Régime de volatilité
KAUFMANVOL|Volatilité du chemin
ATRSLOPE|Pente de l'ATR
SQUEEZEPRO|Compression
SQUEEZE|Compression
VOLTARGET|Exposition conseillée
CVI|Volatilité de Chaikin
VOLCLUSTER|Mémoire de volatilité
CROSSAGE|Depuis le croisement
MAGAP|Écart des moyennes
ABOVECOUNT|Moyennes sous le prix
RIBBONORDER|Ordre du ruban
ABOVESHARE|Clôtures au-dessus
KIJUNDIST|Écart à la Kijun
TRIPLEST|Accord des 3 lignes
RSQUARED|R² de la tendance
QINDICATOR|Qualité de tendance
DMIOSC|DI+ moins DI-
MARKETSTATE|État du marché
HHLLCOUNT|Hautes moins basses
CMI|Indice de choppiness
CHOPZONE|Angle de la moyenne
BBTREND|BBTrend
AUTOCORR|Autocorrélation
ENTROPY|Entropie
APEN|Entropie approchée
SAMPEN|Entropie d'échantillon
PERMEN|Entropie d'ordre
HURST|Exposant de Hurst
IQR|Écart interquartile
VRTEST|Test du ratio de variance
VARRATIO|Ratio de variance
CALMAR|Ratio de Calmar
GAINPAIN|Gain sur perte
GAINLOSS|Gain sur perte
HISTVAR|Valeur à risque
CVAR|Perte moyenne extrême
RACHEV|Ratio de Rachev
TAILRATIO|Rapport des extrêmes
KELLY|Fraction de Kelly
UNDERWATER|Bougies sous le sommet
MAXDD|Pire baisse
DRAWDOWN|Baisse depuis le haut
RUNUP|Hausse depuis le bas
PAININDEX|Pain Index
PSR|Sharpe probable
KRATIO|K-Ratio
HALFLIFE|Demi-vie
OUZ|Score de retour
ADF|Test ADF
KPSS|Test KPSS
DFA|Exposant DFA
KATZFD|Dimension de Katz
SEVCIKFD|Dimension de Sevcik
PETROSIANFD|Dimension de Petrosian
HIGUCHIFD|Dimension de Higuchi
TRENDT|t de la tendance
REGZ|Écart à la droite
MANNKENDALL|Test de Mann-Kendall
THEILSEN|Pente de Theil-Sen
ROBUSTZ|Score robuste
RETURNZ|Score de la bougie
JARQUEBERA|Test de Jarque-Bera
CUSUMBREAK|Test CUSUM
LJUNGBOX|Test de Ljung-Box
RUNSTEST|Test des séries
ARCHLM|Test ARCH
HILLTAIL|Indice de queue
STREAKPROB|Chance de hausse
NEXTDRIFT|Suite habituelle
WAVELETNOISE|Part du bruit
PRICEDENSITY|Densité du prix
OBTR|OBTR
MADISTANCE|Écart à la moyenne
MASLOPE|Pente de la moyenne
DAYMOVE|Mouvement du jour
WEEKMOVE|Mouvement de la semaine
MONTHMOVE|Mouvement du mois
YEARMOVE|Mouvement de l'année
DAYUSED|Amplitude déjà faite
DOWNSHARE|Part des baisses
WEEKDAYDRIFT|Habitude de ce jour
HOURDRIFT|Habitude de cette heure
MONTHDRIFT|Habitude de ce mois
TRENDTEMPLATE|Critères remplis
GAPFILL|Gap comblé
CAMPAIGN|Accumulation nette
ROUNDNUMBER|Écart au nombre rond
RTHGAP|Gap de séance
WEEKENDGAP|Gap du week-end
KCPERCENT|Place dans le canal
RATING|Note technique
DISPARITY|Écart à la moyenne
ACCEL|Accélération
CLENOW|Score de Clenow
TSMOM|Momentum de tendance
MOMATR|Momentum en ATR
CUMRSI|RSI cumulé
TRENDSCORE|TrendScore
CR|CR
CROSSPRICE|Prix du croisement
TI65|TI65
GOLDENCROSS|Sens
DYMI|RSI dynamique
PINBALL|RSI Pinball
LAGUERRERSI|RSI de Laguerre
ZSCORE|Z-Score
ULTOSC|Ultimate Oscillator
VWAPASIA|VWAP d'Asie
VWAPLONDON|VWAP de Londres
VWAPNY|VWAP de New York
VWAPGLOBEX|VWAP de la nuit
VWAPGAP|VWAP depuis le gap
VWAPHIGHVOL|VWAP depuis le pic
VWAPDAYS|VWAP sur plusieurs jours
TSI|True Strength Index
CMF|Chaikin Money Flow
MFI|Money Flow Index
OBV|Volume cumulé (OBV)
ADOSC|Oscillateur de Chaikin
WAD|Williams A/D
STC|Schaff Trend Cycle
CMO|Momentum de Chande
SUPERTREND|Supertrend
VWMACD|MACD en volume
SMIERGODIC|SMI Ergodic
VIGOR|Relative Vigor
GANNHILO|Gann HiLo
UTBOT|Stop UT Bot
RANGEFILTER|Range Filter
HALFTREND|HalfTrend
TRENDMAGIC|Trend Magic
GMMAOSC|Oscillateur Guppy
HULLMACD|MACD de Hull
KAMAMACD|MACD de Kaufman
DEMAMACD|MACD en DEMA
PROJOSC|Oscillateur de projection
SPECIALK|Special K
TRIXSIGNAL|TRIX
IMPULSEMACD|Impulse MACD
LBR310|Oscillateur 3-10
STOCHCG|Stochastique du CG
FISHERCG|Fisher du CG
STOCHCYBER|Stochastique du cycle
VOLSTOP|Stop de volatilité
CHANDELIER|Stop Chandelier
PIVOTST|Supertrend des pivots
ATRHOLDMA|Moyenne retenue
SAFEZONE|Stop SafeZone
FOLLOWLINE|Follow Line
SWINGSTOP|Stop de structure
BARSTOP|Stop par bougies
RENKO|Brique Renko
RENKOPCT|Brique Renko
RANGEBARS|Barre de range
PNF|Colonne point et figure
KAGI|Ligne Kagi
LINEBREAK|Three Line Break
VOLOSC|Oscillateur de volume
TWIGGS|Flux de Twiggs
MADH|MADH
DSSBRESSERT|DSS Bressert
SMOOTHCCI|CCI lissé
SMOOTHRSI|RSI lissé
SLOWRSI|RSI lent
CUTLERRSI|RSI de Cutler
KASEPEAK|Kase Peak
KASECD|Kase CD
TRENDFLEX|Trendflex
REFLEX|Reflex
ROCKETRSI|Rocket RSI
RSIHANN|RSI de Hann
EVENSINE|Sinus régulier
MESASTOCH|Stochastique MESA
INERTIA|Inertie
DEMARKER|DeMarker
""")

# ---------------------------------------------------------------- facts measured on real markets (futures 5 min and 1 h, forex, shares, crypto)

# Bars before the last 300 values agree within 0.1 % with a longer history. Absent: only the length of the window is needed.
WARMUP = {k: _set(v) for k, v in {
 60: """
    ABSSTRENGTH AC ADOSC AO AOCROSS AOSAUCER APEN ARMSMA ATRBANDS ATRCHANNEL AUTOCORR BBIBOLL BBTREND BOWTIE BUTTER3 BVC BWZONE CAMARILLA CKSP COOPER180 CPRWIDTH CUSUMFILTER CVDROLL CVI
    DAMPEDHOLT DAYBIAS DAYCOLOR DAYCPR DAYPROFILE DEMARK DEVSTOP DICROSS DOWNSHARE DOWTREND EFI EHMA ELDERIMPULSE EMACROSS ENGULFTREND ENTROPY ERI EVENSINE EWO EXPANSION FISHER HASMOOTH
    HIGUCHIFD IFISHRSI IFVG IMPLIEDFVG INSIDEDAY IQR JUMP JUMPSHARE KALMAN KATZFD KST KSTEXT KUMOTWIST KYLE LAGUERRE LWBREAK MACDCROSS MACDEXT MACDTURN MACDZERO MACZ MASSI MFIDIV MITIGATION
    MULTIEMA NADARAYA NRTR OPENLOCATION OPTTRACK ORDERBLOCK OTT OVERNIGHT PERMEN PETROSIANFD PIVOT PIVOTFIB PREVDAY PREVDAYMID PSO RBREAKER REGTREND REGZ REMA RETURNZ ROCKETRSI ROLLSPREAD
    ROUNDING RQKERNEL RSIDIV RSIEXIT RTHGAP RTHGAPFILL RUNSTEST RVWAPBANDS SAMPEN SEVCIKFD SMOOTHCCI SQZMOM SSF3 STARC STOCHDIV SUPPLYDEMAND SWINGTREND TCF TDCOUNTDOWN THMA TII TRENDDETECT
    TRENDLINE TRENDT TRIPLEST TRIPLETOP TRZ TURTLECHANNEL UTBOT VOLRATIO VOLSTOP VOLUMEBAR VREVERSAL VWAPGAP VWAPHIGHVOL VWAPMA VWAPPREVDAY WEDGE WOODIE ZLEC""",
 125: """
    ABOVESHARE ADF ADRBANDS ADRTARGET ADXSTATE ADXTURN ADXVMA ALLIGATOR ALPHABETA ALWAYSIN APO ARCHLM ARSI ATR ATRMA ATRSLOPE CHOPZONE CLENOW CMAUHL COMPOSITE CRSI CUSUMBREAK DAYUSED
    DEMANDINDEX DMIOSC DSMA DSO DSSBRESSERT DTI DUALTHRUST ELEGANT EMA EMAWAVE EWMAVOL EXHAUSTION FIBATR FRAMA GAINPAIN GATOR GDEMA HALFLIFE HILLTAIL HODGESTOMPKINS HULLBAND HULLMACD HURST
    ICHIMOKU INERTIA JARQUEBERA KAGI KASECD KASEPEAK KC KELLY KELTNER KIJUNDIST KIRSHENBAUM KPSS KRATIO KUMOBREAK KUMOTHICK LJUNGBOX MACD MACDCOLOR MACDFIX MAXDD MCGD MCNICHOLL MINUS_DI
    MINUS_DM MONDAYRANGE MURREY NATR NWENV NWOG OBVOLUME OBVOSC OBVRSI OPENGAPS OUZ PAININDEX PERCENTILE PERCENTRANK PIVOTST PLUS_DI PLUS_DM PMAX PPO PRICEMODE PROPULSION PSR PULLBACK PVO
    PZO QEMA QQE QUANTCHANNEL RAFF RAVI RECMEDIAN REGCHANNEL REGPERCENT RMI RMTA RSI RSIBANDS RSISWING RSIVOL RVI RVIR RWISTATE SLOWRSI SMI SMIERGODIC SQUEEZEBREAK SROC STOCHRSI SUPERTREND
    TDCOMBO TDI THERMOMETER TI65 TRIXSIGNAL TRRANK TURTLETREND UPI VARRATIO VIDYA VIDYASD VOLBREAK VOLCLUSTER VOLOFVOL VOLPCT VPIN VPROFILE VRTEST VWAPDAYS VWAPDIST VWAPSLOPE VWEMA VWMACD
    VWRSI VZO WAVELETNOISE WAVETREND WEEKOPEN WEEKVWAP WVFSIGNAL ZLSMA""",
 250: """
    ABOVECOUNT ADAPTLAGUERRE ADX ADXR AHRENS ANDEAN ATRRANK ATRRATIO AUTOENVELOPE BARCOUNT BOMAR BREAKER CALMAR CE CHANDELIER CMEGAP CMO CROSSAGE CVAR CYBERCYCLE CYBERNETIC DAYTREND DECYCLER
    DEMA DEMAMACD DFA DMH DOSC DOUBLESEVEN DRAWDOWN DX EMACLOUD EVWMA FIBBB FISHERRSI GARCH GAUSSCHANNEL GJRGARCH GMMA GMMAOSC GOLDENCROSS HISTVAR HT_DCPERIOD HT_DCPHASE HT_PHASOR HT_SINE
    HT_TRENDLINE HT_TRENDMODE HWCHANNEL HWMA INDUCEMENT INSTPERIOD INTEXT ITREND KAMA KAMAMACD KCPERCENT KELTNERWIDTH MACDLEADER MACDV MADISTANCE MAGAP MAMA MARKETSTATE MASLOPE MESASTOCH MMI
    MOMATR MULTIDOWN NARROWDAY NIGHTVOL ORBWIDTH PMO PREVWEEK PREVWEEKSWEEP R3 RACHEV REFLEX RIBBONWIDTH RMA ROOFING RSI2 RSIZONES RUNUP SINCEEXTREME SRLEVEL STAGE STC STMACD STOCHCYBER
    STRETCH SUPERPASS SWINGCOUNT TAILRATIO TEMA TRENDFLEX TRENDTEMPLATE TRIX TSI TWIGGS UNDERWATER UNIVERSALOSC VAMA VOSS VWAPEXTREME WEEKENDGAP ZLEMA ZLTEMA""",
 500: """
    ACPERIOD ADAPTCCI ADAPTRSI ADAPTSTOCH ADRPCT ATRHOLDMA BANDPASS BBWP DAILYMA DAMIANI DARVAS DAYCHANNEL DECYCLEOSC DSP EQHL EXPMOVE GCHANNEL HVPERCENTILE HVRANK IMPULSEMACD KVO LADDER
    LIQUIDITY LMSMA MONTHOPEN MONTHVWAP ONSETTREND QINDICATOR RANGEFILTER RATING RIBBONORDER SWAK_BP TRIPLESCREEN TSMOM VFI VOLCONE VOLREGIME VWAPSTACK WEEKBIAS""",
 1000: """
    AWR MASTACK PRECISIONTREND RVOLDAY SPECIALK TIMEVOLUME TMABANDS TRUNCBP WADDAH WEEKDAYVOL""",
 2000: """
    HOURDRIFT PREVMONTH""",
 3500: """
    VEGAS WEEKDAYDRIFT""",
}.items()}
START = _set("""
    AD ASI ATH CUMMF DIST52 HILO52 MONTHDRIFT NEXTDRIFT NVI NVISIGNAL OBTR OBV OBVM PNF PVI PVT RANGEBARS RENKO RENKOPCT SMARTMONEY STREAKPROB TVI WAD ZIGZAG""")
PRICE_UNIT = _set("""
    AC ADR AO APO ATR AVGDEV CYBERCYCLE DEMAMACD DPO ERI GATOR HT_PHASOR HULLMACD KAMAMACD LINEARREG_SLOPE MACD MACDEXT MACDFIX MACDLEADER MINUS_DM MOM PLUS_DM QSTICK ROOFING
    SQZMOM STDDEV SWAK_2PHP SWAK_BP SWAK_HP TRANGE VWMACD WAD""")  # shown with the decimals of the market
VOLUME_UNIT = _set("""
    AD ADOSC CUMMF CVD CVDROLL DELTA DOLLARVOL EFI KVO NETVOL OBV OBVM PVT TVI WEISWAVE""")  # shown as K, M, B
ANY_UNIT = _set("AMIHUD ASI EMV LINEARREG_ANGLE MARKETFI SI VAR")  # the size changes with the market
DECIMALS = {n: k for k, v in {0: """
    ABOVECOUNT AMDPHASE BARCOUNT BAROFDAY BETTERVOLUME BOSCHOCH CAMPAIGN CHOPZONE CROSSAGE CUMRSI DISTDAYS FRACTAL FUNDINGTIME GAPFILL HALLOWEEN HARUN HHLLCOUNT HOUR HT_DCPHASE
    HT_TRENDMODE INSIDECOUNT INTEXT KILLZONE MARKETSTATE MFCOLOR MINUTE MONTH MONTHDAY MONTHEND OPENGAPS OPEX PVRANK QUADWITCH QUARTER QUARTERS RANGESHRINK
    RIBBONORDER SARSTATE SESSIONID SINCEEXTREME SINCELONDON SINCEOPEN SQUEEZE SQUEEZEPRO SQZMOM STAGE STREAK SWINGCOUNT TDCOMBO TDCOUNTDOWN TDSETUP TRADINGDAY
    TRENDSCORE TRENDTEMPLATE TRIPLEST TRRANK TURTLETREND UNDERWATER VOLPCT VOLREGIME VWAPCROSSES WEEKDAY WEEKOFMONTH WEEKOFYEAR YEARDAY""",
 1: """
    CR ABOVESHARE ACPERIOD ADAPTCCI ADAPTRSI ADAPTSTOCH ADX ADXR ARBR AROON AROONOSC ATRRANK BBWP BODY BVC CCI CHOP CHOPTR CMI CMO CMOU COMPOSITE CRSI CUTLERRSI CVI DAYUSED DELTASHARE
    DEMANDINDEX DOWNSHARE DSSBRESSERT DTI DX DYMI FVE HALFLIFE HT_DCPERIOD HVPERCENTILE HVRANK IMI INERTIA INSTPERIOD JARQUEBERA JUMPSHARE KDJ KELLY KYLE LAGUERRERSI
    LINEARREG_ANGLE MACDV MASSI MESASTOCH MFI MINUS_DI MMI MOONPHASE NYHOUR OBTR OBVRSI ORBWIDTH PERCENTRANK PFE PINBALL PLUS_DI PREMIUM PROJOSC PSR PSY PVO PZO QQE RAINBOWOSC RCI
    RMI RSI RSIVOL RSIZONES RSQUARED RVI RVIR SLOWRSI SMI SMOOTHCCI SMOOTHRSI SPECIALK STC STOCH STOCHF STOCHRSI STREAKPROB TDI TDPRESSURE TDREI TII TRENDDETECT TSI TTF ULTOSC
    UPVOLUME VFI VOLCONE VOLOFVOL VOLOSC VROC VWAPABOVE VWRSI VZO WAVELETNOISE WAVETREND WICKSHARE WILLR WOODIESCCI""",
 2: """
    NVI NVISIGNAL PVI ROCR100 TI65 ADF ADRPCT ATRSLOPE AWR BBW CLENOW COPPOCK DIST52 DMIOSC DOSC DRAWDOWN FISHER GAINLOSS HILLTAIL HISTVOL KASEPEAK KAUFMANVOL KELTNERWIDTH KIJUNDIST KPSS KST
    KSTEXT LJUNGBOX MADISTANCE MANNKENDALL MAXDD MOMATR MONTHDRIFT MONTHMOVE OBVOSC PAININDEX PRICEDENSITY QINDICATOR RUNUP SAMPEN SHARPE SMARTMONEY
    SMIERGODIC SORTINO STMACD TAILRATIO TCF TRENDT TSMOM UPI VOLTARGET VOLTREND VWAPZ WADDAH WICKS WIDTH YEARMOVE ZSCORE""",
 4: """
    ROCR ABSSTRENGTH DMH HOURDRIFT KRATIO MACDCOLOR MASLOPE NEXTDRIFT PMO ROCP ROGERSSATCHELL THEILSEN TRIX TRIXSIGNAL TRUNCBP VOLACC VOLCLUSTER VPCI VWAPSLOPE VWAPTWAP"""}.items()
            for n in v.split()}  # 3 for the others
NEEDS_VOLUME = _set("""
    ABSORPTION AD ADOSC AMIHUD ANCHOREDVWAP ARMSMA BETTERVOLUME CAMPAIGN CLIMAX CMF CUMMF CVD CVDROLL DAYPROFILE DELTA DELTADIV DELTASHARE DEMANDINDEX DISTDAYS DOLLARVOL EFFORT EFI EMV EVWMA
    FIBBB FVE IFISHMFI KVO KYLE MACZ MARKETFI MARUBOZUVOL MFCOLOR MFI MFIDIV MFO MONTHVWAP NETVOL NODEMAND NVI NVISIGNAL OBV OBVDIV OBVM OBVOLUME OBVOSC OBVRSI ORBVOLUME
    POCKETPIVOT PVCORR PVI PVO PVRANK PVT RSIVOL RVOL RVOLDAY RVWAP RVWAPBANDS SPRING STOPVOLUME TDPRESSURE TIMEVOLUME TRIPLESCREEN TVI TWIGGS UPVOLUME VFI VOLACC VOLDRY VOLOSC VOLPCT
    VOLSPIKE VOLTREND VOLUMEBAR VOLUMEBREAK VOLUMEZ VPCI VPIN VPROFILE VROC VWAP VWAPABOVE VWAPASIA VWAPBANDS VWAPBANDTOUCH VWAPCROSSES VWAPDAYS VWAPDIST VWAPEXTREME VWAPGAP VWAPGLOBEX
    VWAPHIGHVOL VWAPLONDON VWAPMA VWAPMONTHBANDS VWAPNY VWAPNYBANDS VWAPPREVDAY VWAPPREVMONTH VWAPPREVWEEK VWAPQUARTER VWAPRECLAIM VWAPREJECT VWAPSLOPE VWAPSTACK VWAPTOUCH VWAPTWAP
    VWAPWEEKBANDS VWAPWIDTH VWAPYEAR VWAPZ VWEMA VWHMA VWMA VWMACD VWMOM VWRSI VZO WEEKDAYVOL WEEKVWAP WEISWAVE""")
NEEDS_INTRADAY = _set("""
    AMDPHASE ASIARANGE BAROFDAY CBDR CRAB FIRSTGAP FIRSTHOUR HOURDRIFT IB IBEXT JUDAS KILLZONE LONDONBREAK LONDONDAY LONDONRANGE LONDONSWEEP LUNCHHOUR MACROTIME MIDNIGHT NYHOUR
    NYRANGE OHOL OPENAT OPENLOCATION OPENRANGE ORBASIA ORBBREAK ORBCANDLE ORBFAIL ORBFRANKFURT ORBGLOBEX ORBLONDON ORBMID ORBNY ORBRETEST ORBSIDE ORBTARGETS ORBVOLUME ORBWIDTH
    OVERLAP OVERNIGHT POWERHOUR PREMARKET PREVHOUR QUARTERS RTHCLOSE RTHGAP RTHGAPFILL SESSION SESSIONID SILVERBULLET SINCEOPEN SMARTMONEY TOKYORANGE VWAPASIA VWAPBANDTOUCH
    VWAPCROSSES VWAPGLOBEX VWAPLONDON VWAPNY VWAPNYBANDS VWAPRECLAIM VWAPREJECT VWAPSLOPE VWAPTOUCH VWAPWIDTH VWAPZ""")

# ---------------------------------------------------------------- how each output is drawn

BLOCS = ("Levels", "ICT and SMC", "Order Flow")
CURVES = {"ANCHOREDVWAP", "VWAPEXTREME"}  # they are filed with the levels, yet they move at each bar
STEPS = _set("""ATRHOLDMA BARSTOP CHANDELIER CKSP CROSSPRICE DAILYMA DARVAS DEVSTOP DONCHIAN FOLLOWLINE GCHANNEL HALFTREND KAGI LINEBREAK MEASUREDMOVE NRTR OTT.line PIVOTST PMAX.line PNF PREVHOUR
    QUANTCHANNEL RANGEBARS RANGEFILTER RENKO RENKOPCT SAFEZONE SUPERTREND SWINGSTOP TIRONE TRENDMAGIC TURTLECHANNEL UTBOT VOLSTOP VWAPPREVDAY VWAPPREVMONTH VWAPPREVWEEK ZIGZAG""")
FILLS = {"ICHIMOKU": ("span_a", "span_b"), "EMACLOUD": ("fast", "slow"), "HULLBAND": ("hull", "earlier")}
PAINTS = {"DOUBLEBB": "middle", "OTE": "top", "FIRSTGAP": "top", "LADDER": "fast_top", "EMACLOUD": "fast", "HULLBAND": "hull", "HASMOOTH": "close", "SSL": "up", "MEASUREDMOVE": "target",
          "CMEGAP": "level", "RTHGAPFILL": "level", "ZIGZAG": "zigzag"}
CANDLES = {"HA": ("haopen", "hahigh", "halow", "haclose"), "HASMOOTH": ("open", "high", "low", "close"), "LINREGCANDLES": ("open", "high", "low", "close")}
BARS = _set("""AC ACCEL AO BODY DELTA DELTASHARE DOLLARVOL ERI GAP GATOR HARUN NETVOL OPENGAPS RANGESHRINK STREAK TDSETUP UPVOLUME VOLUMEZ WEISWAVE WICKS SQZMOM.momentum
    WADDAH.up WADDAH.down INSIDECOUNT DISTDAYS RVOL RVOLDAY TIMEVOLUME AMIHUD MARKETFI TRANGE HHLLCOUNT""")
DOWN = _set("bear bears bearpower sell down swinghigh bear_top bear_bottom short bearish")
UP = _set("bull bulls bullpower buy up swinglow bull_top bull_bottom long")
FACING = {"SSL", "SEMIVOL", "SQUARE9", "ORBTARGETS"}  # here up and down are places, not the sides of the market

ON = {"0": "Non", "1": "Oui"}
SIDES = {"-1": "Baisse", "0": "Neutre", "1": "Hausse"}
# Regimes: they last. Every other output named side, hit or window is an event of one bar.
REGIMES = _set("""ADXSTATE ALWAYSIN AMDPHASE.side AROONSTATE ATRCHANNEL BANDWALK BOSCHOCH.trend BWZONE CHIKOU CHOPSTATE CORRCYCLE.state DAYBIAS DAYCOLOR DAYTREND DOUBLESEVEN DOWTREND
    ELDERIMPULSE GANNSWING GOLDENCROSS INTEXT MASTACK MULTIDOWN OHOL OPENLOCATION ORBCANDLE ORBSIDE R3 REGTREND RWISTATE SARSTATE.side STAGE.side STRUCTURE SWINGTREND TRIPLESCREEN TTMTREND
    TURNTUESDAY TURTLETREND VOLBREAK VWAPSTACK WEEKBIAS""")
WINDOWS = _set("FIRSTFRIDAY FIRSTHOUR INSIDEDAY LUNCHHOUR MACROTIME NARROWDAY OPEX OVERLAP POWERHOUR QUADWITCH SANTARALLY SQUEEZE TURNOFMONTH WVFSIGNAL")
STATES = {k.strip(): dict(x.split("=") for x in v.split(",")) for k, v in (line.split("|") for line in """
AMDPHASE.phase|0=Hors phase,1=Accumulation,2=Manipulation,3=Distribution
BETTERVOLUME|0=Normal,1=Excès d'achat,2=Excès de vente,3=Volume sans avancée,4=Excès sans avancée,5=Volume mort
HT_TRENDMODE|0=Cycle,1=Tendance
KILLZONE|0=Hors zone,1=Asie,2=Londres,3=New York,4=Clôture de Londres
MACDCOLOR.colour|-2=Descend sous zéro,-1=Remonte sous zéro,1=Faiblit au-dessus,2=Monte au-dessus
MARKETSTATE|0=Range,1=Tendance,2=Volatil
MFCOLOR|0=Neutre,1=Vert,2=Pâle,3=Faux,4=Écrasé
PVRANK|1=Prix et volume montent,2=Prix monte sans volume,3=Prix et volume baissent,4=Prix baisse avec volume
QUARTER|1=T1,2=T2,3=T3,4=T4
QUARTERS.session|1=Asie,2=Londres,3=New York,4=Après-midi
QUARTERS.cycle|1=Cycle 1,2=Cycle 2,3=Cycle 3,4=Cycle 4
SESSIONID|0=Pause,1=Asie,2=Londres,3=New York
SILVERBULLET|0=Hors zone,1=3 h,2=10 h,3=14 h
SQUEEZEPRO|0=Aucune,1=Légère,2=Moyenne,3=Forte
SQZMOM.squeeze|-1=Relâchée,0=Entre les deux,1=Légère,2=Moyenne,3=Forte
STAGE.stage|1=Base,2=Hausse,3=Sommet,4=Baisse
TRIPLEST|-3=Baisse nette,-2=Baisse,-1=Plutôt en baisse,0=Partagé,1=Plutôt en hausse,2=Hausse,3=Hausse nette
VOLREGIME|0=Calme,1=Normal,2=Agité
WEEKDAY|0=Lundi,1=Mardi,2=Mercredi,3=Jeudi,4=Vendredi,5=Samedi,6=Dimanche
""".strip().splitlines())}
# Stretches of time. They are shaded on the price, over the bars they cover: a curve under the chart would hide what they are for.
# Name written on the shade, and the longest bar, in seconds, that still falls inside: a 4-hour bar opened at 3:00 is not a Silver Bullet hour.
WHEN = {k: (name, int(top)) for k, name, top in (line.split("|") for line in """
AMDPHASE.phase||3600
FIRSTFRIDAY|Premier vendredi|86400
FIRSTHOUR|Première heure|1800
KILLZONE||3600
LUNCHHOUR|Pause de midi|3600
MACROTIME|Macro|600
OPEX.week|Semaine d'échéance|86400
OVERLAP|Londres et New York|3600
POWERHOUR|Dernière heure|3600
QUADWITCH.week|Semaine d'échéance|86400
QUARTERS.session||1800
SANTARALLY|Rallye de Noël|86400
SESSIONID||3600
SILVERBULLET|Silver Bullet|3600
TURNOFMONTH|Changement de mois|86400
""".strip().splitlines())}
AXIS2 = {"CORRCYCLE.angle", "SARSTATE.bars", "MACDCOLOR.slope", "MOONPHASE.light"}

# ---------------------------------------------------------------- scale of the pane

FAR = _set("CROSSPRICE DAILYMA HURSTBANDS MAENV MONTHVWAP REGPERCENT STDVPROJ VWAPMONTHBANDS VWAPPREVMONTH VWAPPREVWEEK VWAPQUARTER VWAPWEEKBANDS VWAPYEAR")  # like every level, they may sit far away
# These never use the whole of their range: a fixed scale would flatten them.
FREE = _set("ADX ADXR AUTOCORR CHOPZONE CMF CORREL DMIOSC DRAWDOWN ENTROPY MAXDD MINUS_DI MMI PAININDEX PERMEN PLUS_DI RSIVOL STREAKPROB TSI TWIGGS VOLCLUSTER VPIN WAVELETNOISE WICKS WICKSHARE")
GUIDES = {n: list(g) for g, names in {
    (30, 70): "RSI RMI IMI CUTLERRSI SMOOTHRSI ADAPTRSI OBVRSI VWRSI DYMI ULTOSC PINBALL RSIVOL",
    (20, 80): "STOCH STOCHF STOCHRSI MFI LAGUERRERSI KDJ ADAPTSTOCH MESASTOCH DSSBRESSERT PROJOSC TII SLOWRSI",
    (25, 75): "STC PSY VOLREGIME", (-100, 0, 100): "CCI ADAPTCCI SMOOTHCCI WOODIESCCI TTF", (-80, -50, -20): "WILLR",
    (-2, 0, 2): "ZSCORE MACZ RETURNZ REGZ VWAPZ OUZ TRENDT MANNKENDALL ROCKETRSI DSO QINDICATOR VRTEST",
    (20,): "DX", (20, 25): "ADX ADXR", (38.2, 61.8): "CHOP CHOPTR", (20, 60): "CMI", (5, 95): "CRSI", (-50, 0, 50): "CMO CMOU AROONOSC", (-40, 0, 40): "SMI VZO",
    (0, 0.5, 1): "PERCENTB KCPERCENT", (0.3, 0.7): "DEMARKER",
    (0.2, 0.8): "IBS", (1,): "RVOL RVOLDAY VORTEX ROCR GAINLOSS RACHEV TAILRATIO VARRATIO VOLRATIO ATRRATIO RWI TIMEVOLUME", (100,): "ROCR100 CR ARBR DAYUSED",
    (50,): "VWAPABOVE ABOVESHARE STREAKPROB UPVOLUME DOWNSHARE PREMIUM PERCENTRANK INERTIA QQE", (0.5,): "HURST DFA SCHWAGERVR", (26.5, 27): "MASSI", (9, 13): "TDSETUP", (13,): "TDCOMBO TDCOUNTDOWN",
    (-60, 0, 60): "WAVETREND", (-45, 0, 45): "TDREI", (-0.5, 0, 0.5): "CTI RATING IFISHRSI IFISHSTOCH IFISHMFI",
    # levels published with each one, or the 5% threshold of the test
    (40, 50, 60): "RVI RVIR", (-150, -50, 0, 50, 150): "MACDV", (-0.9, -0.2, 0, 0.2, 0.9): "PSO", (-10, 0, 10): "STMACD TRENDSCORE", (-40, -15, 0, 15, 40): "PZO",
    (-25, 0, 25): "DTI", (0, 2): "TRZ VOLUMEZ", (-3, 0, 3): "ROBUSTZ", (3,): "RAVI", (-5, 0, 5): "CHOPZONE", (50, 95): "PSR",
    (100, 105): "TI65", (35, 100): "CUMRSI", (32, 50, 68): "TDI", (-2.9, 0): "ADF", (0.46,): "KPSS", (6,): "JARQUEBERA", (1.36,): "CUSUMBREAK", (3.8,): "ARCHLM", (5,): "DISTDAYS",
    (1.5,): "HIGUCHIFD",
}.items() for n in names.split()}
ROBUST = _set("GAP HALFLIFE QINDICATOR VROC WEEKDAYVOL")  # a few huge bars: the pane must be scaled on the 2nd to 98th percentiles of the bars in view

NO_VOLUME = "Cet indicateur lit le volume. Ce marché n'en fournit pas."
NO_INTRADAY = "Cet indicateur demande des bougies plus courtes qu'une journée."
MORE = "Il faut plus d'historique pour calculer cette valeur."

_CURVED = _set("CUMRSI HT_DCPHASE NVI NVISIGNAL PVI ROCR100 TI65 TRRANK VOLPCT HALLOWEEN CHOPZONE CAMPAIGN")
_CENTRED = _set("""ADF ATRSLOPE BANDPASS COMPOSITE CVI CYBERCYCLE DECYCLEOSC DEMAMACD ERI FISHER FISHERCG GAP HT_PHASOR HT_SINE HULLMACD KAMAMACD KST KSTEXT KURTOSIS KVO LBR310 MACD MACDEXT MACDFIX
    GATOR MACDLEADER MACDV OBTR PMO PVO ROUNDNUMBER RUNSTEST SI SKEW SPECIALK TCF TRIXSIGNAL TRZ VIGOR VOLOSC VOLTREND VOLUMEZ VOSS VROC VRTEST VWMACD""")


# ---------------------------------------------------------------- readings made on another indicator, see derived.py

SAME = {"GAP", "PACE", "DAY"}  # they keep the unit of the indicator
for _n, (_b, _k, _) in BASE.items():
    for _t in (NEEDS_VOLUME, NEEDS_INTRADAY, *((PRICE_UNIT, VOLUME_UNIT, ANY_UNIT) if _k in SAME else ()), *((ROBUST, FREE) if _k == "DAY" else ())):
        if _b in _t:
            _t.add(_n)
    if _k in SAME and _b in DECIMALS:
        DECIMALS[_n] = DECIMALS[_b] + (_k != "DAY")
    elif _k in ("RANK", "USUAL", "PLACE"):
        DECIMALS[_n] = 1
        GUIDES[_n] = {"RANK": [20, 80], "USUAL": [100], "PLACE": [0, 100]}[_k]
    if _k == "DAY":
        STEPS.add(_n)
        if _b in _CENTRED:
            _CENTRED.add(_n)
        if _b in GUIDES:
            GUIDES[_n] = GUIDES[_b]
        if _b in BOUNDS:
            BOUNDS[_n] = BOUNDS[_b]
    if _b in START:
        START.add(_n)
    else:
        _w = next((k for k, v in WARMUP.items() if _b in v), 0) + READINGS[_k].params.get("look", 0)
        if _w:
            WARMUP[next((k for k in WARMUP if k >= _w), 3500)].add(_n)


def _in(table, name: str, out: str) -> bool:
    return name in table or f"{name}.{out}" in table


def label(name: str, out: str) -> str:
    """Short name of an output. The curve that carries the indicator takes its name, the others say what they are."""
    if name in BASE and out != "signal":
        return f"{READINGS[BASE[name][1]].short} {BASE[name][0].replace('_', ' ')}"[:28]
    if out in OWN.get(name, {}):
        return OWN[name][out]
    if m := re.fullmatch(r"ema(\d+)", out):
        return f"EMA {m[1]}"
    if len(CATALOG[name].outputs) == 1 and name in ALONE:
        return ALONE[name]
    if _in(REGIMES, name, out) and out == "side":
        return "Sens"
    if name in WINDOWS:
        return "Actif"
    return LABEL.get(out) or ("Signal" if out in ("integer", "hit", "window") else ALONE.get(name, name.replace("_", " ")))


def _own(name: str, out: str) -> dict:
    d = _shape(name, out)
    if d["draw"] != "state":
        return d
    if when := WHEN.get(name) or WHEN.get(f"{name}.{out}"):
        return {**d, "draw": "window", "pane": "price"} | ({"name": when[0]} if when[0] else {})
    # A regime alone is a ribbon at the foot of the price. Next to its own curve, it stays with it.
    if all(_shape(name, o)["draw"] in ("state", "arrow") or _shape(name, o)["pane"] == "price" for o in CATALOG[name].outputs):
        return {**d, "pane": "price"}
    return d


def _shape(name: str, out: str) -> dict:
    states = STATES.get(name) if len(CATALOG[name].outputs) == 1 else STATES.get(f"{name}.{out}")
    if states:
        return {"draw": "state", "pane": "own", "states": states}
    if _in(REGIMES, name, out):
        return {"draw": "state", "pane": "own", "states": SIDES}
    if name in WINDOWS:
        return {"draw": "state", "pane": "own", "states": ON}
    if name == "CDLGRAVESTONEDOJI":  # TA-Lib gives it +100, yet it shows that high prices were refused: never an arrow up
        return {"draw": "dots", "pane": "price", "at": "above", "tone": "down"}
    if out == "hit" or name in NEUTRAL:
        return {"draw": "dots", "pane": "price", "at": "below"}
    if out in ("side", "integer", "bos", "choch", "swinghigh", "swinglow"):
        return {"draw": "arrow", "pane": "price"}
    step = name in STEPS or DECIMALS.get(name) == 0 and name not in PRICE_UNIT and name not in _CURVED
    return {"draw": "hist" if "hist" in out or _in(BARS, name, out) else "step" if step else "line", "pane": "own"}


def _price(name: str, out: str) -> dict:
    ind = CATALOG[name]
    if name in CANDLES and out in CANDLES[name]:
        return {"draw": "line", "pane": "price"}
    if out in ind.off_price:
        to = PAINTS.get(name, "line" if "line" in ind.outputs else None) if out in ("side", "trend", "zone") else None
        return {"draw": "hidden", "pane": "price"} | ({"paints": to} if to else {})
    fit = {"fit": False} if name in FAR or ind.group in BLOCS else {}
    top, bottom = out == "top" or out.endswith("_top"), out == "bottom" or out.endswith("_bottom")
    if (top or bottom) and "pivot" not in ind.outputs:
        return {"draw": "zone", "pane": "price", "to": out.replace("top", "bottom")} | fit if top else {"draw": "hidden", "pane": "price"} | fit
    if name in ("SAR", "SAREXT"):
        return {"draw": "dots", "pane": "price"}
    if name in FILLS and out == FILLS[name][0]:
        return {"draw": "line", "pane": "price", "fill": FILLS[name][1]} | fit
    step = _in(STEPS, name, out) or ind.group in BLOCS and name not in CURVES
    return {"draw": "step" if step else "line", "pane": "price"} | fit


def _bounds(name: str) -> list | None:
    b = BOUNDS.get(name)
    if not b:
        return None
    if name == "MOONPHASE":
        return [0, 30]  # the age, the share of light has its own scale
    if name in FREE:
        b = (0 if b[0] == 0 else None, 0 if b[1] == 0 else None)
    return None if b == (None, None) else list(b)


@lru_cache(None)
def describe(name: str) -> dict:
    """draw: line, hist, step, zone, dots, arrow, state (a ribbon), window (a stretch of time, shaded), hidden. pane: on the price, or under it."""
    ind = CATALOG[name]
    outputs = {}
    for o in ind.outputs:
        d = {"label": label(name, o)} | (_price if ind.overlay else _own)(name, o)
        if name not in FACING and d["draw"] != "hidden" and o in UP | DOWN:
            d["tone"] = "up" if o in UP else "down"
        if f"{name}.{o}" in AXIS2:
            d["axis"] = 2
        outputs[o] = d
    curves = [d for d in outputs.values() if d["pane"] == "own" and d["draw"] != "state"]
    out: dict = {"outputs": outputs, "bounds": None, "guides": [], "decimals": None}
    if ind.overlay or name in PRICE_UNIT:
        out["format"] = "price"
    elif name in VOLUME_UNIT:
        out["format"] = "volume"
    elif name in ANY_UNIT:
        out["format"] = "auto"
    else:
        out["decimals"] = DECIMALS.get(name, 0 if not curves else 3)
    if curves:
        out["bounds"] = _bounds(name)
        kind = READ.get(name, ("",))
        out["guides"] = GUIDES.get(name) or ([kind[1]] if kind[0] == "value" else [0] if _signed(name) else [])
    if name in ROBUST:
        out["robust"] = True
    if name in CANDLES:
        out["candles"] = list(CANDLES[name])
    if name in START:
        out["warmup"] = "start"
    elif name in _PERIOD:
        unit, back = _PERIOD[name]
        out["warmup"] = f"2 {unit}s" if back else unit
    elif bars := next((k for k, v in WARMUP.items() if name in v), 0):
        out["warmup"] = bars
    if top := next((t for k, (_, t) in WHEN.items() if k.split(".")[0] == name), None):
        out["max_step"] = top
        out["too_long"] = (f"Demande des bougies de {top // 60} minutes ou moins." if top < 3600 else "Demande des bougies d'une heure ou moins." if top == 3600
                           else "Demande des bougies d'un jour ou moins.")
    needs = ["volume"] * (name in NEEDS_VOLUME) + ["intraday"] * (name in NEEDS_INTRADAY)
    if needs:
        out["needs"] = needs
    out["empty"] = NO_VOLUME if "volume" in needs else NO_INTRADAY if needs else MORE
    return out


def _signed(name: str) -> bool:
    b = BOUNDS.get(name)
    return bool(b and b[0] is not None and b[1] is not None and b[0] < 0 < b[1]) or name in SIGNED or READ.get(name, ("",))[0] == "signed" or name in _CENTRED
