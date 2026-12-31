"""Indicator sheets: what it is, how to read it, where it shows up, and proof that it is the right one."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import concepts
from .aliases import WORDS
from .connectors import demo
from .derived import BASE, READINGS
from .indicators import CATALOG, PACKS, Cache
from .reference import compare
from .stance import NEUTRAL

# name | what it measures | how to read it
_TEXT = """
SMA|Moyenne simple des n dernières clôtures.|Le prix au-dessus indique une tendance haussière sur cette durée. Elle réagit avec retard.
EMA|Moyenne qui donne plus de poids aux clôtures récentes.|Même lecture que la SMA, avec moins de retard et plus de faux signaux.
WMA|Moyenne dont les poids augmentent régulièrement jusqu'à la dernière clôture.|Entre la SMA et l'EMA en réactivité.
DEMA|Deux EMA combinées pour réduire le retard, 2 × EMA − EMA de l'EMA.|Colle au prix, mais dépasse dans les retournements.
TEMA|Trois EMA combinées pour réduire encore le retard.|Très réactive, utile pour un déclencheur, bruyante comme filtre.
TRIMA|Moyenne d'une moyenne, le poids est maximal au milieu de la fenêtre.|Très lisse, très en retard.
KAMA|Moyenne qui accélère quand le prix avance droit et ralentit quand il hésite.|Presque plate dans un marché sans direction.
MAMA|Moyenne d'Ehlers réglée sur la phase du cycle, avec sa suiveuse FAMA.|Le croisement des deux lignes signale un changement de tendance.
T3|EMA appliquée six fois avec un facteur de correction.|Lisse avec peu de retard. Peut dépasser le prix.
MA|Moyenne mobile dont le type se choisit par un paramètre.|Se lit comme le type choisi. 0 donne une SMA.
HMA|Moyenne de Hull, des WMA combinées pour enlever le retard.|Le changement de pente se voit tôt.
ALMA|Moyenne pondérée par une cloche décalée vers les prix récents.|Bon compromis entre lissage et retard.
RMA|Moyenne lissée de Wilder, utilisée dans le RSI et l'ATR.|Équivaut à une EMA d'environ 2n − 1 périodes.
VWMA|Moyenne des clôtures pondérée par le volume.|Au-dessus de la SMA quand les gros volumes ont eu lieu sur les prix hauts.
VIDYA|EMA dont la vitesse dépend de la force du mouvement.|Ralentit quand le marché manque d'élan.
ZLEMA|EMA calculée sur un prix corrigé de son retard.|Réagit vite, dépasse dans les retournements.
MCGD|Moyenne de McGinley, dont la vitesse s'adapte à l'écart avec le prix.|Suit le prix de près sans s'en décrocher.
FRAMA|Moyenne réglée sur la dimension fractale du prix.|Rapide en tendance, lente dans le bruit.
SSF|Filtre d'Ehlers qui retire les oscillations trop courtes.|Tendance lisse avec un retard réduit.
SWAK_BUTTER|Filtre passe-bas de Butterworth, série d'Ehlers.|Garde les mouvements longs et retire le bruit.
SWAK_GAUSS|Filtre passe-bas gaussien, série d'Ehlers.|Lissage doux avec peu de retard.
HT_TRENDLINE|Tendance obtenue en retirant le cycle dominant (transformée de Hilbert).|Le prix qui s'en éloigne longtemps signale une tendance.
MIDPOINT|Milieu entre la plus haute et la plus basse clôture.|Centre de la zone récente.
MIDPRICE|Milieu entre le plus haut et le plus bas.|Centre du canal récent.
BBANDS|Moyenne entourée de deux bandes placées à k écarts-types.|Des bandes serrées indiquent un marché calme. Toucher une bande n'est pas un signal à lui seul.
KC|Canal placé à plusieurs ATR autour de la moyenne exponentielle du prix typique (haut + bas + clôture) / 3.|Une clôture dehors montre un mouvement inhabituel pour la volatilité.
KELTNER|EMA entourée de deux bandes placées à k ATR.|Plus régulier que Bollinger, car l'ATR varie plus lentement. L'ATR a ici la même durée que l'EMA.
ACCBANDS|Bandes calculées à partir de l'écart entre haut et bas.|Deux clôtures dehors peuvent signaler une accélération.
MAENV|Moyenne entourée de deux lignes à pourcentage fixe.|Montre les écarts à la moyenne, sans tenir compte de la volatilité.
DONCHIAN|Plus haut et plus bas des n dernières bougies.|Une clôture au-delà du canal précédent est une cassure.
ICHIMOKU|Deux lignes de milieu de zone, et un nuage projeté vers l'avant.|Au-dessus du nuage, la tendance est haussière. Dedans, elle est indécise.
ALLIGATOR|Trois moyennes lissées et décalées, appelées mâchoire, dents et lèvres.|Emmêlées, le marché dort. Écartées et ordonnées, il est en tendance.
CPR|Zone centrale calculée sur la bougie précédente avec son haut, son bas et sa clôture. Pour celle de la veille en intraday, prends Daily Central Pivot Range.|Une zone étroite précède souvent une séance plus directionnelle.
CE|Stop suiveur placé à plusieurs ATR du plus haut ou du plus bas.|Sert à sortir d'une position gagnante.
CKSP|Deux stops suiveurs basés sur l'ATR, un pour chaque sens.|Le franchissement du stop met fin à la tendance suivie.
SAR|Points qui se rapprochent du prix à mesure que la tendance avance.|Quand le prix touche un point, il passe de l'autre côté.
SAREXT|SAR avec des réglages séparés pour l'achat et la vente.|Comme le SAR.
SUPERTREND|Ligne à k ATR du prix, qui change de côté quand elle est cassée.|Sous le prix, tendance haussière. Au-dessus, baissière.
ZIGZAG|Relie les retournements qui dépassent un seuil.|Aide à voir la structure. Le dernier trait bouge encore, il suit l'extrême du mouvement en cours jusqu'à son retournement.
AVGDEV|Écart moyen entre la clôture et sa moyenne.|Monte avec l'agitation du prix.
AVGPRICE|Moyenne de l'ouverture, du haut, du bas et de la clôture.|Un prix résumé par bougie.
MEDPRICE|Milieu entre le haut et le bas de la bougie.|Un prix résumé qui ignore la clôture.
TYPPRICE|Moyenne du haut, du bas et de la clôture.|Base du CCI, du MFI et du VWAP.
WCLPRICE|Moyenne du haut et du bas avec une clôture comptée deux fois.|Un prix résumé qui favorise la clôture.
HA|Bougies recalculées pour lisser le mouvement.|Une suite de la même couleur montre une tendance. Ce ne sont pas des prix réellement échangés.
RSI|Part des hausses dans les mouvements récents, de 0 à 100.|Au-dessus de 70, hausse forte. Sous 30, baisse forte. Il peut y rester longtemps.
CMO|Hausses moins baisses, rapportées au total, de −100 à 100.|Au-dessus de 0, les hausses dominent. Version lissée.
CMOU|Formule d'origine de Chande, avec des sommes simples au lieu du lissage du CMO.|Plus nerveux que le CMO.
CRSI|Moyenne de trois mesures, le RSI court, le RSI des séries et le rang de la variation.|Cherche les excès de très court terme.
STOCHRSI|Stochastique appliqué au RSI.|Dit où se trouve le RSI dans sa zone récente. Très nerveux. La zone couvre ici 5 bougies, comme dans TA-Lib. Beaucoup de graphiques en prennent 14.
STOCH|Place de la clôture dans la zone haut-bas récente, lissée.|Au-dessus de 80, proche des plus hauts. Sous 20, proche des plus bas.
STOCHF|Stochastique peu lissé.|Plus rapide et plus bruyant que le STOCH.
KDJ|Stochastique avec une troisième ligne J qui amplifie l'écart.|J peut sortir de 0-100, l'élan est alors extrême.
SMI|Distance de la clôture au milieu de la zone récente, lissée deux fois.|Au-dessus de 0, le prix est dans la moitié haute.
PSO|Stochastique lissé puis ramené entre −1 et 1.|Au-delà de 0.9 ou de -0.9, excès net. La sortie de cette zone, puis de celle de 0.2 ou de -0.2, signale un retournement possible.
WILLR|Place de la clôture dans la zone récente, de −100 à 0.|Au-dessus de −20, proche des plus hauts. Sous −80, proche des plus bas.
CCI|Écart du prix typique à sa moyenne, rapporté à l'écart habituel.|Au-delà de ±100, le mouvement sort de l'ordinaire.
MACD|Écart entre deux EMA, avec sa ligne de signal et leur différence.|Au-dessus de 0, l'EMA rapide domine. L'histogramme montre l'accélération.
MACDEXT|MACD dont le type de chaque moyenne se choisit.|Les réglages de départ prennent des moyennes simples. Mets 1 aux trois types pour retrouver le MACD classique, en EMA.
MACDFIX|MACD aux réglages fixes 12 et 26.|Comme le MACD.
MACDV|MACD divisé par l'ATR.|Se compare d'un marché à l'autre. Au-delà de 150 ou de -150, le mouvement est excessif selon Spiroglou. Entre -50 et 50, le marché est neutre.
APO|Écart entre deux moyennes, en prix.|Au-dessus de 0, la moyenne rapide domine.
PPO|Écart entre deux moyennes, en pourcentage.|Comme l'APO, comparable entre marchés.
MOM|Prix actuel moins prix d'il y a n bougies.|Au-dessus de 0, le prix a monté sur la durée.
ROC|Variation en pourcentage sur n bougies.|Au-dessus de 0, le prix a monté.
ROCP|Variation sur n bougies, en proportion.|0.01 veut dire 1%.
ROCR|Prix actuel divisé par le prix d'il y a n bougies.|1 veut dire inchangé.
ROCR100|Même rapport, multiplié par 100.|100 veut dire inchangé.
TRIX|Variation d'une EMA appliquée trois fois.|Filtre les petits mouvements. Se lit autour de 0.
TSI|Variation du prix lissée deux fois, rapportée à son amplitude.|Au-dessus de 0, l'élan est haussier.
KST|Somme pondérée de quatre variations lissées, avec un signal.|Le croisement du signal montre un changement d'élan long.
KSTEXT|KST dont le type de moyenne se choisit.|Comme le KST.
COPPOCK|Somme de deux variations, lissée par une WMA.|Conçu pour repérer les creux longs, en données mensuelles.
AO|Écart entre deux moyennes simples du milieu des bougies.|Au-dessus de 0, l'élan court dépasse l'élan long.
AC|Awesome Oscillator moins sa propre moyenne.|Montre l'accélération avant le changement d'élan.
DOSC|RSI lissé deux fois, moins sa moyenne.|Se lit autour de 0 comme un histogramme.
DPO|Clôture d'il y a n / 2 + 1 bougies, moins la moyenne des n dernières clôtures.|Isole les cycles courts en retirant la tendance. Il décrit un cycle avec retard, il ne donne pas la tendance du moment.
FOSC|Écart en pourcentage entre le prix et la prévision linéaire.|Au-dessus de 0, le prix dépasse sa trajectoire.
FISHER|Transforme la place du prix pour accentuer les extrêmes, avec un déclencheur.|Les pointes marquent des excès.
CG|Centre de gravité des prix dans la fenêtre.|Oscille avec peu de retard autour de -(n + 1) / 2, soit -5.5 pour 10 bougies. Il monte quand les prix récents sont les plus hauts.
STC|Stochastique appliqué deux fois au MACD, de 0 à 100.|Change d'état vite, puis reste collé à 0 ou 100.
WAVETREND|Écart du prix à sa moyenne, lissé, avec un signal.|Les croisements loin de 0 sont les plus suivis.
SQZMOM|Élan, et état de compression quand Bollinger passe à l'intérieur de Keltner.|Un état de 1 à 3 signale un marché serré, 3 étant le plus serré. -1 = la compression est finie. 0 = entre les deux. La sortie de compression libère souvent un mouvement.
IBS|Place de la clôture dans sa propre bougie, de 0 à 1.|Proche de 0, clôture au plus bas. Proche de 1, au plus haut.
IMI|RSI calculé sur l'écart ouverture-clôture.|Mesure la pression à l'intérieur des bougies.
BOP|Écart ouverture-clôture rapporté à la taille de la bougie.|Positif, les acheteurs ont fini la bougie en force.
QSTICK|Moyenne de l'écart clôture moins ouverture.|Au-dessus de 0, les bougies haussières dominent.
PSY|Part des bougies en hausse sur la fenêtre.|50 est l'équilibre.
ADX|Force de la tendance, sans son sens, de 0 à 100.|Sous 20, pas de tendance claire. Au-dessus de 25, tendance installée.
ADXR|Moyenne de l'ADX actuel et d'un ADX passé.|ADX plus lent.
DX|Force directionnelle avant lissage.|Comme l'ADX, en plus bruyant.
PLUS_DI|Part du mouvement haussier dans la volatilité.|Au-dessus de MINUS_DI, les acheteurs dominent.
MINUS_DI|Part du mouvement baissier dans la volatilité.|Au-dessus de PLUS_DI, les vendeurs dominent.
PLUS_DM|Mouvement haussier lissé, en prix.|Sert à calculer PLUS_DI.
MINUS_DM|Mouvement baissier lissé, en prix.|Sert à calculer MINUS_DI.
AROON|Temps écoulé depuis le plus bas et le plus haut récents, de 0 à 100.|Aroon haut proche de 100, des plus hauts viennent d'être faits.
AROONOSC|Aroon haut moins Aroon bas.|Au-dessus de 0, les plus hauts sont plus récents.
VORTEX|Deux lignes qui comparent les mouvements vers le haut et vers le bas.|Leur croisement signale un changement de sens.
ER|Distance parcourue en ligne droite, divisée par le chemin total.|1 = mouvement droit. 0 = beaucoup de bruit.
VHF|Amplitude de la fenêtre, divisée par le chemin parcouru.|Élevé, tendance. Bas, marché sans direction.
CHOP|Mesure si le prix avance ou tourne en rond, de 0 à 100.|Élevé, marché haché. Bas, tendance.
CHOPTR|CHOP avec une zone qui compte les écarts d'ouverture.|Comme le CHOP.
CTI|Corrélation entre le prix et une ligne droite, de −1 à 1.|Proche de 1, montée régulière.
ERI|Écart du haut et du bas à une EMA, soit la force acheteuse et la force vendeuse.|Force acheteuse positive, le haut dépasse la moyenne.
FRACTAL|Signale un plus haut ou un plus bas entouré de bougies moins extrêmes.|100 quand le point est confirmé, donc quelques bougies après lui. 0 sinon.
GATOR|Écarts entre les lignes de l'Alligator.|Les barres grandissent quand la tendance s'ouvre.
SI|Compare une bougie à la précédente avec les quatre prix.|Positif, poussée haussière. limitmove est la variation maximale permise en une séance chez Wilder. Il règle la taille de l'indicateur, pas son sens.
ASI|Cumul du Swing Index.|Suit le prix. Sert à confirmer une cassure. Le niveau de départ est arbitraire, seule la forme compte.
ULTOSC|Pression acheteuse mesurée sur trois durées, de 0 à 100.|Au-dessus de 70 ou sous 30, excès.
WAD|Cumul des avancées et reculs par rapport à la clôture précédente.|Une divergence avec le prix signale un essoufflement.
MFI|RSI qui tient compte du volume, de 0 à 100.|Au-dessus de 80 ou sous 20, flux extrême.
HT_DCPERIOD|Durée du cycle dominant, en bougies.|Sert à régler d'autres indicateurs.
HT_DCPHASE|Position dans le cycle dominant, en degrés.|Avance régulièrement quand le marché suit un cycle.
HT_PHASOR|Les deux composantes du cycle dominant.|Entrée technique pour d'autres calculs.
HT_SINE|Sinus de la phase du cycle, et sa version avancée.|Les croisements annoncent un retournement si le marché est cyclique.
HT_TRENDMODE|1 en tendance, 0 en cycle.|Dit quel type d'outil utiliser.
SWAK_2PHP|Filtre qui retire la tendance, à deux pôles.|Ne laisse que les mouvements courts, autour de 0.
SWAK_BP|Filtre qui ne garde que les cycles d'une certaine durée.|Oscille autour de 0 au rythme choisi.
SWAK_HP|Filtre qui retire la tendance.|Ne laisse que les mouvements courts.
BETA|Sensibilité entre deux séries. Ici, le haut et le bas des bougies.|Utile surtout entre deux actifs différents.
CORREL|Corrélation entre deux séries. Ici, le haut et le bas des bougies.|1 = évolution identique. Utile surtout entre deux actifs.
KURTOSIS|Poids des valeurs extrêmes dans la fenêtre.|Élevé, des écarts rares mais forts.
SKEW|Déséquilibre entre valeurs hautes et basses.|Négatif, les écarts vers le bas sont plus marqués.
LINEARREG|Fin de la droite qui résume les n dernières clôtures.|Se lit comme une moyenne rapide.
LINEARREG_ANGLE|Angle de cette droite, en degrés.|Dépend de l'échelle du prix, ne se compare pas entre actifs.
LINEARREG_INTERCEPT|Début de cette droite.|Sert à tracer la droite avec sa pente.
LINEARREG_SLOPE|Pente de cette droite, en prix par bougie.|Au-dessus de 0, la tendance monte.
TSF|Droite prolongée d'une bougie.|C'est un prolongement, pas une prévision fiable.
MEDIAN|Valeur du milieu des dernières clôtures.|Comme une moyenne, mais insensible aux pics.
PERCENTILE|Niveau sous lequel se trouve une part choisie des clôtures.|50 donne la médiane.
PERCENTRANK|Part des valeurs passées inférieures à la valeur actuelle.|100 = au plus haut de la fenêtre.
SHARPE|Rendement moyen divisé par sa volatilité, sur la fenêtre.|Élevé, hausse régulière. Il est ramené à l'année avec 252 bougies, ce qui n'est juste que sur des bougies d'un jour. Change annualization pour une autre unité.
SORTINO|Comme le Sharpe, en ne comptant que la volatilité baissière.|Ne pénalise pas les hausses brusques. Il est ramené à l'année avec 252 bougies, ce qui n'est juste que sur des bougies d'un jour. Change annualization pour une autre unité.
STDDEV|Dispersion des clôtures autour de leur moyenne.|Monte avec l'agitation et avec la tendance.
VAR|Carré de l'écart-type.|Comme l'écart-type, dans une unité au carré.
ZSCORE|Écart à la moyenne, en nombre d'écarts-types.|Au-delà de ±2, l'écart est inhabituel.
ADR|Taille moyenne des bougies, du bas au haut.|Donne l'amplitude à attendre d'une bougie. C'est celle d'une journée seulement sur des bougies d'un jour.
ATR|Amplitude moyenne des bougies, écarts d'ouverture compris.|Sert à placer un stop adapté à la volatilité.
NATR|ATR en pourcentage du prix.|Se compare d'un actif à l'autre.
TRANGE|Amplitude d'une bougie, écart d'ouverture compris.|Un pic montre une bougie hors norme.
BBW|Largeur des bandes de Bollinger.|Très bas, marché comprimé.
PERCENTB|Place du prix dans les bandes de Bollinger.|1 = bande haute. 0 = bande basse. Il peut en sortir.
CVI|Variation de l'écart haut-bas lissé.|Une forte montée accompagne souvent la panique.
MASSI|Cumul des élargissements de l'amplitude.|Une bosse suivie d'un repli peut annoncer un retournement.
ROGERSSATCHELL|Volatilité calculée avec les quatre prix, correcte même en tendance.|Plus précise que l'écart-type des clôtures. 0.2 veut dire 20% par an. Elle est ramenée à l'année avec 252 bougies, ce qui n'est juste que sur des bougies d'un jour. Change annualization pour une autre unité.
REALVOL|Écart-type des variations du prix, en pourcentage par bougie.|Monte quand les variations s'agrandissent.
RVI|RSI appliqué à l'écart-type.|Au-dessus de 50, la volatilité accompagne la hausse. Dorsey s'en sert pour confirmer un autre signal, avec 60 et 40 comme seuils plus exigeants.
RVIR|RVI calculé sur les hauts et les bas.|Comme le RVI, avec les mêmes seuils de 40, 50 et 60. C'est la version révisée de Dorsey.
ULCER|Profondeur moyenne des baisses depuis le plus haut.|Élevé, baisses longues ou profondes.
ULCER_ROLL|Ulcer Index avec un plus haut glissant.|Comme l'Ulcer Index.
AD|Cumul du volume, pondéré par la place de la clôture dans la bougie.|Monte quand le volume va aux clôtures hautes.
ADOSC|Écart entre deux EMA de la ligne A/D.|Au-dessus de 0, l'accumulation accélère.
CMF|Volume pondéré par la place de la clôture, sur une fenêtre.|Positif, pression acheteuse.
OBV|Ajoute le volume les jours de hausse, le retire les jours de baisse.|Une divergence avec le prix signale un essoufflement.
PVT|Cumul du volume pondéré par la variation du prix.|Comme l'OBV, en tenant compte de l'ampleur.
PVI|Suit le prix seulement quand le volume augmente.|Censé refléter le grand public.
NVI|Suit le prix seulement quand le volume diminue.|Censé refléter les professionnels.
PVO|Écart en pourcentage entre deux EMA du volume.|Au-dessus de 0, le volume accélère.
EFI|Variation du prix multipliée par le volume, lissée.|Au-dessus de 0, les acheteurs poussent.
EMV|Déplacement du prix rapporté au volume nécessaire.|Élevé, le prix monte facilement.
KVO|Écart entre deux EMA d'un flux de volume signé, avec un signal.|Le croisement du signal montre un changement de flux.
MARKETFI|Amplitude de la bougie divisée par le volume.|Mouvement obtenu par unité de volume.
RVOL|Volume actuel comparé à la moyenne des bougies précédentes.|2 = deux fois plus d'échanges que d'habitude.
VWAP|Prix moyen de la journée pondéré par le volume, depuis minuit UTC.|Au-dessus, les acheteurs du jour sont gagnants en moyenne.
HOUR|Heure de la bougie, en UTC.|Sert à limiter une stratégie à certaines heures.
WEEKDAY|Jour de la semaine, 0 pour lundi, 6 pour dimanche.|Sert à filtrer certains jours.
CDL2CROWS|Une grande bougie haussière, puis deux baissières, la première après un écart vers le haut.|Baissier.
CDL3BLACKCROWS|Trois grandes bougies baissières de suite, chacune clôturant plus bas.|Baissier.
CDL3INSIDE|Une petite bougie contenue dans la précédente, puis une confirmation.|Haussier ou baissier selon la confirmation.
CDL3LINESTRIKE|Trois bougies dans un sens, puis une grande qui les efface toutes.|Continuation selon la théorie.
CDL3OUTSIDE|Une bougie qui englobe la précédente, puis une confirmation.|Haussier ou baissier selon la confirmation.
CDL3STARSINSOUTH|Trois bougies baissières de plus en plus petites.|Haussier, la baisse s'épuise.
CDL3WHITESOLDIERS|Trois grandes bougies haussières de suite, chacune clôturant plus haut.|Haussier.
CDLABANDONEDBABY|Un doji isolé par un écart de chaque côté.|Retournement. Très rare.
CDLADVANCEBLOCK|Trois bougies haussières dont les corps rétrécissent.|Baissier, la hausse s'essouffle.
CDLBELTHOLD|Grande bougie qui ouvre à son extrême, sans mèche de ce côté.|Suit le sens de la bougie.
CDLBREAKAWAY|Écart, trois bougies de poursuite, puis retour dans l'écart.|Retournement.
CDLCLOSINGMARUBOZU|Grande bougie sans mèche du côté de la clôture.|Suit le sens de la bougie.
CDLCONCEALBABYSWALL|Quatre bougies baissières, la dernière englobant la troisième.|Haussier. Très rare.
CDLCOUNTERATTACK|Deux bougies opposées qui clôturent au même niveau.|Retournement possible.
CDLDARKCLOUDCOVER|Après une bougie haussière, ouverture au-dessus puis clôture sous son milieu.|Baissier.
CDLDOJI|Ouverture et clôture presque égales.|Indécision.
CDLDOJISTAR|Doji séparé par un écart d'une grande bougie.|Retournement à confirmer.
CDLDRAGONFLYDOJI|Doji avec une longue mèche basse.|Rejet des prix bas.
CDLENGULFING|Corps qui recouvre celui de la bougie opposée précédente.|Suit le sens de la seconde bougie.
CDLEVENINGDOJISTAR|Grande hausse, doji en écart, puis baisse marquée.|Baissier.
CDLEVENINGSTAR|Grande hausse, petite bougie en écart, puis baisse marquée.|Baissier.
CDLGAPSIDESIDEWHITE|Deux bougies haussières semblables côte à côte, après un écart.|Continuation.
CDLGRAVESTONEDOJI|Doji avec une longue mèche haute.|Rejet des prix hauts. TA-Lib le note toujours +100, mais il penche à la baisse.
CDLHAMMER|Petit corps en haut et longue mèche basse, près du plus bas de la bougie précédente.|Haussier s'il arrive après une baisse. La tendance n'est pas vérifiée, regarde-la sur le graphique.
CDLHANGINGMAN|Même forme que le marteau, mais près du plus haut de la bougie précédente.|Baissier s'il arrive après une hausse. La tendance n'est pas vérifiée, regarde-la sur le graphique.
CDLHARAMI|Petit corps contenu dans le grand corps précédent.|Pause ou retournement.
CDLHARAMICROSS|Doji contenu dans le grand corps précédent.|Pause ou retournement.
CDLHIGHWAVE|Petit corps et très longues mèches des deux côtés.|Forte indécision, sans direction. Le signe du résultat est seulement la couleur de la bougie.
CDLHIKKAKE|Bougie intérieure, puis fausse cassure.|Sens opposé à la fausse cassure.
CDLHIKKAKEMOD|Hikkake avec une condition de plus sur les clôtures.|Sens opposé à la fausse cassure.
CDLHOMINGPIGEON|Petite bougie baissière contenue dans une grande bougie baissière.|Haussier.
CDLIDENTICAL3CROWS|Trois baissières qui ouvrent à la clôture précédente.|Baissier.
CDLINNECK|Après une baisse, une bougie haussière qui clôture juste dans le corps précédent.|Baissier, continuation.
CDLINVERTEDHAMMER|Petit corps en bas et longue mèche haute, en écart sous le corps précédent.|Haussier à confirmer, s'il arrive après une baisse. La tendance n'est pas vérifiée, regarde-la sur le graphique.
CDLKICKING|Deux grandes bougies opposées sans mèches, séparées par un écart.|Suit la seconde bougie. Très rare.
CDLKICKINGBYLENGTH|Kicking dont le sens est donné par la plus grande des deux.|Suit la plus grande bougie. Très rare.
CDLLADDERBOTTOM|Série de baissières, puis une forte hausse en écart.|Haussier.
CDLLONGLEGGEDDOJI|Doji avec une ou deux longues mèches.|Indécision.
CDLLONGLINE|Bougie au corps bien plus grand que d'habitude, avec de petites mèches.|Suit le sens de la bougie.
CDLMARUBOZU|Grande bougie presque sans mèches.|Un camp a dominé toute la période.
CDLMATCHINGLOW|Deux baissières qui clôturent au même niveau.|Haussier, un support apparaît.
CDLMATHOLD|Grande hausse, petite pause, puis reprise.|Haussier, continuation.
CDLMORNINGDOJISTAR|Grande baisse, doji en écart, puis hausse marquée.|Haussier.
CDLMORNINGSTAR|Grande baisse, petite bougie en écart, puis hausse marquée.|Haussier.
CDLONNECK|Après une baisse, une haussière qui clôture au plus bas précédent.|Baissier, continuation.
CDLPIERCING|Après une baissière, ouverture plus bas puis clôture au-dessus de son milieu.|Haussier.
CDLRICKSHAWMAN|Doji à longues mèches, avec le corps au milieu.|Indécision.
CDLRISEFALL3METHODS|Grande bougie, trois petites en sens inverse, puis reprise.|Continuation.
CDLSEPARATINGLINES|Deux bougies opposées qui ouvrent au même prix.|Continuation dans le sens de la seconde.
CDLSHOOTINGSTAR|Petit corps en bas et longue mèche haute, en écart au-dessus du corps précédent.|Baissier s'il arrive après une hausse. La tendance n'est pas vérifiée, regarde-la sur le graphique.
CDLSHORTLINE|Bougie au corps et aux mèches courts.|Peu d'activité, sans direction. Le signe du résultat est seulement la couleur de la bougie.
CDLSPINNINGTOP|Petit corps et mèches plus longues que le corps.|Indécision, sans direction. Le signe du résultat est seulement la couleur de la bougie.
CDLSTALLEDPATTERN|Trois haussières dont la dernière est petite.|Baissier, la hausse cale.
CDLSTICKSANDWICH|Une haussière entre deux baissières qui clôturent au même niveau.|Haussier.
CDLTAKURI|Doji avec une mèche basse très longue.|Rejet marqué des prix bas.
CDLTASUKIGAP|Écart, puis bougie opposée qui ne le comble pas.|Continuation.
CDLTHRUSTING|Après une baisse, une haussière qui clôture sous le milieu du corps précédent.|Baissier, continuation.
CDLTRISTAR|Trois dojis de suite, celui du milieu en écart.|Retournement. Très rare.
CDLUNIQUE3RIVER|Grande baisse, petit corps avec un nouveau plus bas, puis petite haussière.|Haussier. Rare.
CDLUPSIDEGAP2CROWS|Après une hausse, deux baissières en écart, la seconde englobant la première.|Baissier.
CDLXSIDEGAP3METHODS|Écart comblé par une troisième bougie opposée.|Continuation.
PIVOT|Niveaux calculés avec le haut, le bas et la clôture de la veille.|Zones surveillées dans la journée, avec les supports sous le pivot et les résistances au-dessus. Le dimanche soir compte avec le lundi, donc le lundi lit bien le vendredi.
PIVOTFIB|Pivots de la veille écartés selon les ratios de Fibonacci.|Se lit comme les pivots classiques.
CAMARILLA|Niveaux serrés autour de la clôture de la veille.|r3 et s3 servent souvent au retour, r4 et s4 à la cassure.
WOODIE|Pivots de la veille avec une clôture comptée deux fois.|Se lit comme les pivots classiques.
DEMARK|Pivots de DeMark, qui dépendent du sens de la veille.|Un seul support et une seule résistance pour la journée.
PREVDAY|Haut, bas et clôture de la veille.|Leur cassure ou leur rejet sert de repère en intraday. Le jour change à minuit UTC, et le dimanche soir compte avec le lundi.
PREVWEEK|Haut, bas et clôture de la semaine précédente.|Repères plus lents, utiles sur les unités de 1 h et plus.
DAYOPEN|Prix d'ouverture du jour, à minuit UTC.|Au-dessus, la journée est haussière jusqu'ici.
WEEKOPEN|Prix d'ouverture de la semaine.|Au-dessus, la semaine est haussière jusqu'ici. Elle commence au dimanche soir quand le marché ferme le week-end.
DAYRANGE|Haut et bas de la journée en cours.|S'élargit au fil du jour. Un nouveau haut montre que la journée avance encore.
SESSION|Haut et bas d'une session, avec ses heures en UTC.|Se construit pendant la session, puis reste jusqu'à la suivante. Les heures ne suivent pas l'heure d'été.
OPENRANGE|Haut et bas des premières minutes de séance, heure de départ en UTC.|N'apparaît qu'une fois la période finie. Sa cassure est un déclencheur connu. Wall Street ouvre à 13.5 en été et 14.5 en hiver, prends plutôt ORBNY qui suit l'heure d'été.
SWING|Dernier sommet et dernier creux confirmés.|Un sommet est connu n bougies après, jamais avant.
WEEKVWAP|Prix moyen pondéré par le volume depuis le début de la semaine.|Repère du prix payé en moyenne cette semaine.
MONTHVWAP|Prix moyen pondéré par le volume depuis le début du mois.|Repère du prix payé en moyenne ce mois-ci.
VWAPBANDS|VWAP du jour entouré de bandes à k écarts-types.|Loin des bandes, le prix est étiré par rapport aux échanges du jour.
RVWAP|VWAP calculé sur les n dernières bougies.|Comme une moyenne mobile qui compte les volumes.
TWAP|Prix moyen de la journée, sans tenir compte du volume.|Utile quand le volume manque ou n'est pas fiable.
EVWMA|Moyenne qui bouge d'autant plus que le volume est élevé.|Reste immobile quand presque rien ne s'échange.
VOLOSC|Écart en % entre deux moyennes du volume.|Au-dessus de 0, le volume récent augmente.
VZO|Part du volume échangé sur les clôtures en hausse, de -100 à 100.|Au-dessus de 0, le volume accompagne la hausse.
VWMACD|MACD calculé sur des moyennes pondérées par le volume.|Se lit comme le MACD.
VOLUMEZ|Volume comparé à son habitude, en écarts-types.|Au-dessus de 2, le volume est inhabituel.
TWIGGS|Flux d'argent de Twiggs, qui tient compte des écarts d'ouverture.|Au-dessus de 0, les achats dominent.
SMIERGODIC|Élan lissé deux fois, avec sa ligne de signal.|Le croisement des deux lignes marque un changement d'élan.
VIGOR|Compare le corps des bougies à leur amplitude.|Au-dessus de son signal, les clôtures se font plutôt en haut.
RCI|Compare l'ordre des prix à l'ordre du temps, de -100 à 100.|Proche de 100, le prix monte presque sans recul.
LAGUERRERSI|RSI calculé sur un filtre de Laguerre, de 0 à 100.|Va plus vite aux extrêmes et y reste en tendance.
QQE|RSI lissé et son stop suiveur.|Le croisement des deux lignes donne le sens.
WOODIESCCI|Un CCI normal et un CCI rapide.|Le rapide prévient, le normal confirme.
ELDERIMPULSE|Sens commun de l'EMA et de l'histogramme du MACD.|1 = tout monte. -1 = tout baisse. 0 = désaccord.
RATING|Vote moyen de 11 moyennes et 7 oscillateurs, de -1 à 1.|Proche de 1, presque tous sont haussiers. Ce n'est pas une prévision. Le vote ressemble à celui de TradingView, sans être le même.
PMO|Variation du prix lissée deux fois, avec son signal.|Se lit comme le MACD, mais se compare d'un actif à l'autre.
RMI|RSI calculé sur un écart de plusieurs bougies.|Reste plus longtemps haut ou bas en tendance.
DISPARITY|Écart en % entre le prix et sa moyenne.|Un écart extrême montre un prix étiré.
PFE|Efficacité du trajet du prix, de -100 à 100. Une bougie vaut 1% de mouvement, pour comparer tous les marchés (l'original compte 1 point).|Proche de 100 ou de -100, le prix avance droit.
TII|Part des écarts à la moyenne qui sont positifs, de 0 à 100.|Au-dessus de 80, tendance haussière nette. Sous 20, baissière. Les écarts comptés sont ceux de la moitié la plus récente de la durée, soit 30 bougies pour une moyenne de 60 comme chez son auteur, M. H. Pee.
RWI|Compare le trajet du prix à celui d'un hasard pur.|Au-dessus de 1, le mouvement dépasse le hasard attendu. Version simple sur une seule durée, alors que Poulos garde la plus forte valeur de plusieurs durées.
AMOM|Écart en % entre une EMA de n bougies et une SMA de 2n + 1.|Au-dessus de 0, l'élan est haussier.
SSL|Moyennes des hauts et des bas, inversées quand le prix les casse.|side vaut 1 en tendance haussière et -1 en baissière.
GANNHILO|Moyenne des hauts ou des bas, selon le côté du prix.|Sous le prix, haussier. Au-dessus, baissier.
UTBOT|Stop suiveur placé à k ATR du prix.|side change quand le prix franchit la ligne.
RANGEFILTER|Ligne qui ignore les mouvements trop petits.|Plate quand le marché hésite. side donne le sens.
HALFTREND|Ligne de tendance basée sur les hauts et bas récents.|side passe à 1 ou -1 au retournement confirmé.
TRENDMAGIC|Stop suiveur dont le sens vient du CCI.|Sous le prix, haussier. Au-dessus, baissier.
TTMTREND|Compare la clôture au milieu des bougies précédentes.|1 au-dessus, -1 en dessous, 0 à égalité.
GMMA|Douze EMA, six courtes et six longues.|Deux groupes écartés montrent une tendance suivie par tous.
EHMA|Moyenne de Hull construite avec des EMA.|Rapide et lisse, dépasse dans les retournements.
THMA|Moyenne de Hull à trois étages.|Encore plus réactive que la Hull.
SWMA|Moyenne dont les poids suivent une sinusoïde.|Lisse, avec un retard d'une demi-fenêtre.
GEOMEAN|Moyenne géométrique des clôtures.|Presque égale à la SMA, un peu en dessous.
LAGUERRE|Filtre de Laguerre à quatre étages, sur le milieu de la bougie.|Suit la tendance avec un seul réglage.
DECYCLER|Prix dont Ehlers retire les oscillations courtes.|Tendance presque sans retard.
REGCHANNEL|Droite de régression entourée de deux bandes.|Hors des bandes, le prix est loin de sa trajectoire récente.
ROOFING|Garde seulement les cycles de durée moyenne.|Oscille autour de 0, sans tendance ni bruit.
CYBERCYCLE|Cycle isolé par Ehlers et sa valeur précédente.|Leur croisement signale un retournement du cycle.
SQUEEZE|Vaut 1 quand Bollinger tient dans Keltner.|Marché comprimé. Ne dit pas dans quel sens il sortira.
PARKINSON|Volatilité calculée avec les hauts et les bas.|Plus précise que celle des clôtures, ignore les écarts d'ouverture.
GARMANKLASS|Volatilité calculée avec les quatre prix de la bougie.|Se lit comme une volatilité par bougie, en %.
YANGZHANG|Volatilité qui compte aussi les écarts d'ouverture.|La plus complète pour les actions et les indices.
ATRRANK|Rang de l'ATR parmi ses n dernières valeurs, de 0 à 100.|Proche de 100, le marché est plus agité que d'habitude.
VOLRATIO|Volatilité récente divisée par la volatilité longue.|Au-dessus de 1, l'agitation augmente.
WIDTH|Largeur du canal de Donchian en % du prix.|Un canal étroit indique une compression.
HURST|Façon dont l'écart du prix grandit avec le temps.|Au-dessus de 0.5, le prix a eu tendance à persister. En dessous, à revenir.
AUTOCORR|Lien entre une variation et une précédente, de -1 à 1.|Proche de 0 la plupart du temps, le passé proche dit peu de choses.
ENTROPY|Désordre des hausses et des baisses, de 0 à 1.|Proche de 1, autant de hausses que de baisses.
TDSETUP|Compte les clôtures sous ou au-dessus de celle d'il y a 4 bougies.|Un compte de 9 est lu comme un essoufflement par les adeptes de DeMark.
STREAK|Nombre de clôtures de suite dans le même sens.|Positif en hausse, négatif en baisse.
NARROW|Vaut 1 si la bougie est la plus petite des n dernières.|Une amplitude très faible précède parfois une accélération.
INSIDE|Vaut 1 si la bougie tient dans la précédente.|Pause. Sa cassure sert de déclencheur.
OUTSIDE|Vaut 1 si la bougie dépasse la précédente des deux côtés.|Forte hésitation ou retournement.
FVG|Écart laissé entre la première et la troisième bougie.|1 = écart haussier. -1 = écart baissier.
STRUCTURE|Dernière cassure d'un sommet ou d'un creux.|1 après une cassure haussière, -1 après une cassure baissière.
GAP|Écart en % entre l'ouverture et la clôture précédente.|Surtout utile sur les actions et les indices.
BODY|Part du corps dans la bougie, de -100 à 100.|Proche de 100, la bougie clôture sur son haut.
MINUTE|Minute de la journée, de 0 à 1439, en UTC.|Sert à limiter les entrées à un créneau précis.
NYHOUR|Heure de New York, heure d'été comprise.|9.5 correspond à l'ouverture de Wall Street toute l'année.
MONTHDAY|Jour du mois, de 1 à 31.|Sert à tester les débuts et fins de mois.
MONTH|Mois, de 1 à 12.|Sert à tester une saison.
BOSCHOCH|Clôture au-delà du dernier sommet ou creux. BOS, dans le sens de la tendance. CHOCH, contre elle.|1 = cassure haussière, -1 = baissière. trend garde le sens de la dernière.
MSS|Changement de structure (CHOCH) fait par une bougie de déplacement.|1 = retournement haussier franc. -1 = baissier. Rare, donc à tester sur une longue période.
SWINGTREND|Compare les deux derniers sommets et les deux derniers creux.|1 = sommets et creux montent. -1 = ils descendent. 0 = structure mélangée.
ORDERBLOCK|Zone de la dernière bougie opposée à l'origine d'une cassure de structure.|Zone d'achat (bull) ou de vente (bear), effacée par une clôture de l'autre côté. D'autres définitions existent.
BREAKER|Order block cassé en clôture, il change de camp.|Une zone d'achat cassée devient une zone de vente, et l'inverse, jusqu'à une nouvelle cassure.
FVGZONE|Dernier écart de prix (fair value gap) pas encore comblé, à la hausse et à la baisse.|Affichée jusqu'à ce que le prix la traverse. size écarte les petits écarts, en ATR.
IFVG|Fair value gap traversé en clôture, il joue ensuite dans l'autre sens.|Un écart haussier traversé devient une zone de vente, et l'inverse.
BPR|Partie commune d'un écart haussier et d'un écart baissier proches.|Zone où le prix est passé vite dans les deux sens. Affichée n bougies après sa création.
VOLIMBALANCE|Corps de deux bougies qui ne se touchent pas alors que leurs mèches se touchent.|1 = écart haussier. -1 = baissier. Presque absent des marchés ouverts en continu.
DISPLACEMENT|Bougie dont le corps dépasse mult fois la moyenne des n précédents, et remplit au moins 60% de la bougie.|1 = poussée haussière. -1 = baissière.
SWEEP|Prix qui dépasse le dernier sommet ou creux confirmé puis clôture du bon côté.|1 = creux balayé puis repris. -1 = sommet balayé puis perdu. Chaque niveau ne sert qu'une fois.
TURTLESOUP|Faux départ sous le plus bas, ou au-dessus du plus haut, des n dernières bougies, quand cet extrême a au moins quatre bougies.|1 = plus bas dépassé puis repris en clôture. -1 = l'inverse au-dessus. Règle de Linda Raschke, à lire en jour à l'origine.
EQHL|Deux sommets, ou deux creux, presque au même prix.|Vu comme une réserve de stops. Disparaît une fois dépassé. tol = écart accepté, en ATR.
LIQUIDITY|Sommet au-dessus et creux en dessous les plus proches, pas encore dépassés.|Sert d'objectif possible. La présence réelle de stops à ces prix ne se voit pas dans les bougies.
PREMIUM|Place du prix entre le dernier creux et le dernier sommet, de 0 à 100.|Sous 50, zone discount. Au-dessus de 50, zone premium.
OTE|Zone entre 62% et 79% de retracement de la dernière jambe.|side vaut 1 après une jambe haussière (zone d'achat), -1 après une jambe baissière.
KILLZONE|Plage horaire de New York, avec 1 Asie 20h-0h, 2 Londres 2h-5h, 3 New York 7h-10h, 4 clôture de Londres 10h-12h.|0 en dehors. Sert de filtre d'horaire, heure d'été comprise.
SILVERBULLET|Les trois heures Silver Bullet à New York, 1 pour 3h, 2 pour 10h, 3 pour 14h.|0 en dehors. Demande des bougies d'une heure ou moins.
MIDNIGHT|Prix d'ouverture à minuit, heure de New York.|Au-dessus, jour en premium. En dessous, en discount. Vide si le marché n'est pas ouvert à minuit, comme les actions ou le dimanche soir.
ASIARANGE|Plus haut et plus bas de la dernière session asiatique terminée, de 20h à minuit à New York.|Connu à partir de minuit seulement, jamais pendant la session.
JUDAS|Range asiatique dépassé puis repris en clôture, entre minuit et 5h à New York.|1 = le bas a été balayé. -1 = le haut a été balayé.
NWOG|Écart entre la dernière clôture de la semaine et la réouverture du dimanche, 17h à New York pour les devises, 18h pour les futures.|Deux lignes, le haut et le bas de l'écart. Presque nul sur les cryptos, cotées sans arrêt.
NDOG|Écart entre la clôture et l'ouverture de la journée de trading, à 18h à New York.|Même lecture que le NWOG, chaque jour. Fait pour les futures et les CFD sur indice : les devises n'ont pas de pause à cette heure, l'écart y est presque toujours nul.
DELTA|Volume acheteur moins volume vendeur, estimé par la place de la clôture dans la bougie.|C'est une estimation, le vrai delta demande chaque transaction. Positif, clôture dans le haut.
DELTASHARE|Delta estimé rapporté au volume des n dernières bougies, en %.|100 = que des clôtures au plus haut. -100 = que des clôtures au plus bas.
CVD|Delta estimé cumulé depuis le début de la journée, en UTC.|Monte quand les bougies clôturent haut avec du volume. À comparer au prix.
CVDROLL|Delta estimé cumulé sur les n dernières bougies.|Au-dessus de 0, pression acheteuse sur la période.
DELTADIV|Nouvel extrême du prix que le delta cumulé ne confirme pas.|1 = nouveau plus bas, delta plus haut. -1 = l'inverse. Une divergence peut durer longtemps.
BVC|Part acheteuse nette du volume selon la taille du mouvement (Easley, López de Prado, O'Hara).|100 = volume jugé tout acheteur. -100 = tout vendeur.
VPIN|Déséquilibre moyen entre acheteurs et vendeurs, de 0 à 1, calculé sur des bougies de temps.|Valeur haute, flux à sens unique. La version d'origine utilise des tranches de volume égal.
ABSORPTION|Gros volume sur une bougie plus petite que d'habitude.|1 = clôture dans le haut, vendeurs absorbés. -1 = clôture dans le bas.
EFFORT|Volume rapporté à la taille de la bougie, tous deux comparés à leur moyenne.|Au-dessus de 1, beaucoup de volume pour peu de mouvement.
CLIMAX|Volume et taille de bougie très au-dessus de leur moyenne.|1 = bougie haussière. -1 = baissière. Peut marquer un départ ou une fin de mouvement.
NODEMAND|Petite bougie avec moins de volume que les deux précédentes.|-1 = hausse sans acheteurs. 1 = baisse sans vendeurs. Vient de l'analyse volume et prix (VSA).
WEISWAVE|Volume cumulé de chaque vague de prix, en plus à la hausse et en moins à la baisse.|Une vague se termine quand le prix se retourne de mult ATR. Compare le volume des vagues entre elles.
UPVOLUME|Part du volume échangé sur les bougies en hausse, en %.|Au-dessus de 50, le volume accompagne la hausse.
TIMEVOLUME|Volume rapporté à sa moyenne à la même heure, sur les derniers jours.|2 = deux fois le volume habituel à cette heure-là. L'heure est en UTC.
VPROFILE|Prix le plus échangé (POC) des n dernières bougies et zone qui contient 70% du volume.|vah et val = haut et bas de cette zone. Le volume d'une bougie est réparti sur sa hauteur.
DAYPROFILE|POC et zone de valeur de la journée précédente, en UTC.|Niveaux fixes toute la journée. Plus les bougies sont petites, plus ils sont justes.
AMIHUD|Mouvement du prix, en %, par million échangé (Amihud, 2002).|Valeur haute, marché peu liquide, un ordre y déplace le prix.
KYLE|Mouvement du prix, en points de base, pour une bougie moyenne de volume dans un seul sens (Kyle, 1985).|Valeur haute, le flux déplace beaucoup le prix. Négatif, le prix résiste au flux.
ROLLSPREAD|Spread estimé par l'aller-retour des clôtures, en % du prix (Roll, 1984).|0 quand les clôtures ne font pas d'aller-retour. Ordre de grandeur, pas le spread de ton courtier.
CORWIN|Spread estimé avec les plus hauts et plus bas de deux bougies, en % (Corwin et Schultz, 2012).|Même usage que le précédent. Faux si le marché ouvre souvent en écart.
PINBAR|Bougie avec une longue mèche d'un seul côté, le prix est allé loin puis a été refusé.|1 = longue mèche en bas. -1 = longue mèche en haut. La mèche doit dépasser ratio fois le corps. Compte surtout sur un niveau connu.
INSIDEBREAK|Clôture au-delà de la bougie mère après une bougie contenue dedans.|1 = clôture au-dessus. -1 = en dessous. La petite bougie est une pause, la cassure donne le sens.
FAKEY|Fausse cassure après une bougie intérieure, le prix sort de la bougie mère puis clôture dedans.|1 = sortie par le bas refusée. -1 = sortie par le haut refusée.
TWOBAR|Deux bougies opposées de suite, la première clôture à un bout, la seconde efface tout.|1 = baisse puis hausse. -1 = hausse puis baisse. Très fréquent, à filtrer avec une tendance ou un niveau.
KEYREVERSAL|Nouvel extrême des n dernières bougies, puis clôture au-delà de la bougie précédente dans l'autre sens.|1 = nouveau plus bas puis clôture au-dessus du haut précédent. -1 = l'inverse.
THREEBAR|Retournement en trois bougies, la deuxième fait l'extrême, la troisième clôture au-delà d'elle.|1 = creux au milieu puis clôture au-dessus. -1 = sommet au milieu puis clôture en dessous.
WICKS|Mèches du bas moins mèches du haut, en part de la hauteur des n dernières bougies.|Au-dessus de 0, les baisses sont plus souvent refusées que les hausses.
DOUBLE|Double creux et double sommet, deux extrêmes presque au même prix au bout d'un mouvement, puis cassure de la ligne de cou, le point entre les deux.|1 = double creux validé. -1 = double sommet validé. tol = écart accepté entre les deux, en ATR. Signal donné à la clôture qui casse.
HEADSHOULDERS|Épaule-tête-épaule et sa version inversée, validées par la cassure de la ligne de cou, la droite qui joint les deux points entre la tête et les épaules.|1 = figure inversée, haussière. -1 = figure baissière. Rare, peu de signaux, donc peu de trades pour juger.
TRIANGLE|Sommets de plus en plus bas et creux de plus en plus hauts, puis clôture hors des deux droites qui les joignent, avant leur pointe.|1 = sortie par le haut. -1 = par le bas.
WEDGE|Biseau, deux droites qui montent, ou descendent, en se rapprochant, puis clôture hors du biseau.|1 = biseau descendant cassé par le haut. -1 = biseau montant cassé par le bas.
ABCD|Figure harmonique, deux jambes de même longueur séparées par un retour de 38.2% à 88.6%.|1 = la seconde jambe baissière est finie. -1 = la seconde jambe haussière est finie. tol = écart de longueur accepté.
FLAG|Drapeau, un mouvement fort, une courte pause qui en garde plus de la moitié, puis une clôture hors de la pause.|1 = drapeau haussier. -1 = baissier. mult = force du mouvement en ATR. pause = bougies de repos, avec celle qui casse.
BREAKRETEST|Dernier sommet ou creux cassé en clôture, puis retesté sans être reperdu.|1 = ancien sommet devenu support. -1 = ancien creux devenu résistance. wait = bougies laissées au retour.
TRENDLINE|Droites tracées toutes seules, par les deux derniers sommets s'ils baissent, par les deux derniers creux s'ils montent.|Une clôture au-delà de la droite est une cassure de ligne de tendance. Absente quand les sommets ou creux ne penchent pas du bon côté.
SRLEVEL|Support et résistance les plus proches, parmi les 20 derniers sommets et creux, touchés au moins deux fois.|tol = écart accepté entre deux touches, en ATR. Absents quand aucun prix n'a servi deux fois.
FIBO|Retracements de 38.2%, 50% et 61.8% de la dernière jambe confirmée.|Zones de retour possibles. La jambe est connue n bougies après sa fin, jamais avant.
FIBOTARGET|Extensions de 127.2% et 161.8% de la dernière jambe confirmée.|Sert d'objectif possible au-delà de l'extrême.
ROUNDNUMBER|Distance au prix rond le plus proche, en %.|Proche de 0, le prix est sur un chiffre rond, par exemple 2300 sur l'or. Négatif, il est juste en dessous.
PREVMONTH|Plus haut, plus bas et clôture du mois précédent, en UTC.|Niveaux fixes tout le mois. Une clôture au-delà est une cassure mensuelle.
MONTHOPEN|Prix d'ouverture du mois, en UTC.|Au-dessus, mois en hausse. En dessous, mois en baisse.
MONDAYRANGE|Plus haut et plus bas du dernier lundi terminé, en UTC.|Connu à partir du mardi. Beaucoup de traders attendent la sortie de cette zone.
LONDONRANGE|Plus haut et plus bas de la dernière session de Londres terminée, de 2h à 5h à New York.|Connu à partir de 5h à New York. Une cassure pendant la session américaine est un signal classique.
NYRANGE|Plus haut et plus bas de la dernière séance de New York terminée, de 9h30 à 16h.|Connu après 16h à New York. Sert de repère pour la nuit et le lendemain.
VOLUMEBAR|Plus haut et plus bas de la bougie la plus échangée des n dernières.|Une clôture hors de cette bougie montre quel camp a pris le dessus.
ANCHOREDVWAP|Prix moyen payé depuis le dernier sommet, et depuis le dernier creux.|Au-dessus de la première ligne, les acheteurs du sommet sont de nouveau gagnants. Sous la seconde, ceux du creux perdent.
ADRBANDS|Ouverture du jour plus et moins l'amplitude moyenne des derniers jours.|Aux bords, le prix a déjà fait une journée normale. days = nombre de jours de la moyenne.
RSIDIV|Divergence du RSI, le prix fait un nouvel extrême, le RSI ne suit pas.|1 = creux plus bas, RSI plus haut. -1 = l'inverse. Donné n bougies après le creux, quand il est confirmé.
HIDDENDIV|Divergence cachée du RSI, elle va dans le sens de la tendance.|1 = creux plus haut, RSI plus bas. -1 = sommet plus bas, RSI plus haut.
MACDDIV|Divergence entre le prix et le MACD 12 et 26.|1 = creux plus bas, MACD plus haut. -1 = l'inverse.
STOCHDIV|Divergence entre le prix et le stochastique.|1 = creux plus bas, stochastique plus haut. -1 = l'inverse.
OBVDIV|Divergence entre le prix et le volume cumulé (OBV).|1 = creux plus bas sans volume vendeur pour suivre. -1 = l'inverse.
MFIDIV|Divergence entre le prix et le Money Flow Index.|1 = creux plus bas, MFI plus haut. -1 = l'inverse. Demande un volume réel.
MASTACK|Trois moyennes exponentielles rangées dans l'ordre.|1 = rapide au-dessus de moyenne au-dessus de lente. -1 = l'inverse. 0 = pas de tendance nette.
PULLBACK|Retour du prix sur sa moyenne pendant une tendance, avec clôture du bon côté.|1 = repli acheté. -1 = rebond vendu. trend = durée de la moyenne qui donne le sens.
MADISTANCE|Distance entre le prix et sa moyenne exponentielle, en ATR.|Loin de 0, prix étiré. Utile pour ne pas entrer trop tard, ou pour jouer le retour.
MASLOPE|Pente de la moyenne exponentielle, en ATR par bougie.|Au-dessus de 0, la moyenne monte. Proche de 0, marché sans direction.
VWAPDIST|Distance entre le prix et le VWAP du jour, en ATR.|Loin de 0, prix étiré par rapport au prix moyen payé dans la journée.
DRAWDOWN|Baisse depuis la plus haute clôture des n dernières bougies, en %.|0 = au plus haut. -10 = 10% en dessous. Sert à acheter les baisses, ou à les éviter.
RUNUP|Hausse depuis la plus basse clôture des n dernières bougies, en %.|0 = au plus bas. Élevé, le mouvement est déjà bien avancé.
DAYMOVE|Mouvement depuis l'ouverture du jour, en %, en UTC.|Au-dessus de 0, journée en hausse.
DAYUSED|Part de l'amplitude habituelle déjà faite aujourd'hui, en %.|100 = le prix a déjà fait une journée normale. Au-delà, il reste souvent moins de place.
DAYTREND|Tendance des bougies du jour vue depuis une petite unité, dernière clôture contre sa moyenne.|1 = tendance haussière. -1 = baissière. Ne lit que les journées terminées.
DAYCOLOR|Couleur de la bougie de la veille.|1 = veille en hausse. -1 = veille en baisse.
EWMAVOL|Volatilité qui donne plus de poids aux bougies récentes, en % par bougie (méthode RiskMetrics).|Monte, marché plus agité. Plus decay est proche de 1, plus la mémoire est longue.
DOWNSHARE|Part de la volatilité qui vient des baisses, en %.|Au-dessus de 50, les baisses sont plus violentes que les hausses.
JUMP|Mouvement d'une bougie bien plus grand que d'habitude.|1 = saut à la hausse. -1 = à la baisse. mult = nombre d'écarts types. Souvent une annonce.
VARRATIO|Compare la variance sur k bougies à celle d'une bougie (Lo et MacKinlay).|Au-dessus de 1, les mouvements se prolongent. En dessous, ils s'annulent. Proche de 1, hasard. Calcul simple, sans la correction des petits échantillons.
ALPHABETA|Filtre qui suit le prix et sa vitesse, comme pour un radar.|level = prix filtré. slope = vitesse en % par bougie, au-dessus de 0 quand le prix monte.
SPRING|Wyckoff, fausse sortie du range avec du volume, reprise en clôture.|1 = spring, sous le range puis dedans. -1 = upthrust, au-dessus puis dedans.
STOPVOLUME|Très gros volume, clôture en baisse mais dans la moitié haute de la bougie, ou l'inverse.|1 = la baisse est absorbée. -1 = la hausse est absorbée.
VOLUMEBREAK|Clôture au-delà des n dernières bougies avec plus de volume que d'habitude.|1 = cassure haussière. -1 = baissière. mult = volume demandé, en multiple de la moyenne.
CAMPAIGN|Bougies en hausse sur volume croissant moins bougies en baisse sur volume croissant.|Au-dessus de 0, accumulation. En dessous, distribution. Inspiré des distribution days de William O'Neil.
CRT|Candle Range Theory, le prix prend un seul côté de la bougie précédente puis clôture dedans.|1 = le bas a été pris. -1 = le haut a été pris. Souvent utilisé en 4h ou en jour.
CISD|Changement de livraison, clôture au-delà de l'ouverture de la dernière série de bougies opposées.|1 = la série baissière est annulée. -1 = la série haussière est annulée.
REJECTION|Zone de la mèche au dernier creux et au dernier sommet confirmés.|Deux zones, celle d'achat au dernier creux et celle de vente au dernier sommet. Annulée par une clôture au travers.
FVGMIDDLE|Milieu du dernier fair value gap ouvert, aussi appelé consequent encroachment.|bull = gap haussier. bear = gap baissier. Beaucoup de traders ICT y placent leur entrée.
DAYBIAS|Sens probable du jour d'après la veille, a-t-elle cassé ou refusé les extrêmes de l'avant-veille ?|1 = clôture au-dessus, ou bas refusé. -1 = l'inverse. Une règle simple, à tester comme les autres.
MACROTIME|Les huit fenêtres courtes appelées macros par ICT, de 2h33 à 15h45 à New York.|1 = dans une macro. 2h33 à 3h, 4h03 à 4h30, 8h50 à 9h10, 9h50 à 10h10, 10h50 à 11h10, 11h50 à 12h10, 13h10 à 13h40, 15h15 à 15h45. Demande des bougies de 5 minutes ou moins.
QUARTERS|Quarterly Theory, la journée coupée en quatre sessions de 6h, chacune en quatre cycles de 90 minutes.|Compte à partir de 18h à New York. session vaut 1 pour l'Asie, 2 pour Londres, 3 pour New York, 4 pour l'après-midi. cycle va de 1 à 4.
SESSIONID|Session en cours, heure de New York, avec 1 Asie 18h-2h, 2 Londres 2h-8h, 3 New York 8h-17h.|0 pendant la pause de 17h. Sert de filtre d'horaire, heure d'été comprise.
SINCEOPEN|Minutes depuis l'ouverture de la bourse de New York à 9h30.|Négatif avant l'ouverture. Entre 0 et 30, la première demi-heure.
MONTHEND|Jours restants avant la fin du mois.|0 = dernier jour. Sert à tester les effets de fin et de début de mois.
"""
TEXT = {k: (a, b) for k, a, b in (line.split("|") for line in _TEXT.strip().splitlines())}
TEXT |= {e.name: (e.what, e.read) for e in PACKS.values()}

# Limits that the values can never cross.
BOUNDS = {
    **dict.fromkeys(["RSI", "STOCH", "STOCHF", "STOCHRSI", "ADX", "ADXR", "DX", "PLUS_DI", "MINUS_DI", "AROON", "ULTOSC", "MFI", "PERCENTRANK", "STC",
                     "IMI", "PSY", "LAGUERRERSI", "RMI", "TII", "ATRRANK", "PREMIUM", "UPVOLUME", "DOWNSHARE", "CRSI", "RVI", "RVIR", "CHOPTR"], (0, 100)),
    **dict.fromkeys(["CMO", "CMOU", "AROONOSC", "TSI", "SMI", "RCI", "VZO", "SMIERGODIC", "PFE", "BODY", "DELTASHARE", "BVC", "WICKS"], (-100, 100)),
    **dict.fromkeys(["CTI", "CORREL", "BOP", "CMF", "RATING", "PSO", "HT_SINE",
                     "AUTOCORR", "TWIGGS", "FVG", "STRUCTURE", "ELDERIMPULSE", "TTMTREND", "BOSCHOCH", "MSS", "SWINGTREND", "VOLIMBALANCE", "DISPLACEMENT",
                     "SWEEP", "TURTLESOUP", "JUDAS", "DELTADIV", "ABSORPTION", "CLIMAX", "NODEMAND", *(x[0] for x in concepts.LIST if x[4] == concepts.SIDE)], (-1, 1)),
    **dict.fromkeys(["IBS", "ER", "HT_TRENDMODE", "ENTROPY", "SQUEEZE", "INSIDE", "OUTSIDE", "NARROW", "VPIN", "MACROTIME"], (0, 1)),
    "WILLR": (-100, 0), "HOUR": (0, 23), "WEEKDAY": (0, 6), "MINUTE": (0, 1439), "NYHOUR": (0, 24), "MONTHDAY": (1, 31), "MONTH": (1, 12), "KILLZONE": (0, 4), "SILVERBULLET": (0, 3), "QUARTERS": (1, 4), "SESSIONID": (0, 3),
    "SINCEOPEN": (-570, 869), "MONTHEND": (0, 30), "DRAWDOWN": (-100, 0),
    **dict.fromkeys(["ATR", "ROGERSSATCHELL", "VORTEX", "NATR", "TRANGE", "STDDEV", "VAR", "ADR", "BBW", "REALVOL", "ULCER", "ULCER_ROLL", "AVGDEV", "RVOL", "VHF",
                     "PARKINSON", "GARMANKLASS", "YANGZHANG", "VOLRATIO", "WIDTH", "EFFORT", "TIMEVOLUME", "AMIHUD", "ROLLSPREAD", "CORWIN", "RUNUP", "DAYUSED", "EWMAVOL", "VARRATIO"], (0, None)),
}
BOUNDS |= {e.name: e.bounds for e in PACKS.values() if e.bounds}


@lru_cache(1)
def example() -> Cache:
    """Synthetic bars with opening gaps, long enough for rare candle patterns to appear."""
    n = 60_000
    d = demo("SHEETS", "1h", n)
    rng = np.random.default_rng(5)
    typical = float((d["high"] - d["low"]).div(d["close"]).median())
    gap = np.where(rng.random(n) < 0.35, rng.normal(0, typical * 0.7, n), 0)
    body = np.log(d["close"] / d["open"]).to_numpy() * rng.choice([0.03, 0.4, 1, 2], n, p=[0.12, 0.28, 0.4, 0.2])
    prev = np.r_[0, np.cumsum(gap + body - (gap + body).mean())[:-1]]
    o = 100 * np.exp(prev * 0.35 + gap)
    c = o * np.exp(body)
    wick = np.abs(rng.normal(0, typical * 0.35, (2, n))) * rng.choice([0, 0.05, 1, 2.5], (2, n), p=[0.2, 0.2, 0.4, 0.2])
    out = d.assign(open=o, close=c, high=np.maximum(o, c) * (1 + wick[0]), low=np.minimum(o, c) * (1 - wick[1]))
    return Cache(out)


def is_pattern(name: str) -> bool:
    return CATALOG[name].group == "Pattern Recognition"


def _bars(df: pd.DataFrame) -> dict:
    return {"time": (df["timestamp"].astype("int64") // 10**9).tolist(), **{c: df[c].tolist() for c in ("open", "high", "low", "close", "volume")}}


def _stretch(name: str, df: pd.DataFrame) -> float:
    """How many bars of the chart make one bar of the longest calculation: a reading may be made on daily bars, or on a slower twin."""
    base, key, _ = BASE.get(name, ("", "", ()))
    return len(df) / df["timestamp"].dt.floor("D").nunique() if key == "DAY" else READINGS[key].params.get("wide", 1) if key else 1


def checks(name: str, cache: Cache, params: dict) -> list[dict]:
    """Every line is computed on the user's own bars, now. state: ok, bad or none (not verifiable)."""
    df = cache.df.tail(3000).reset_index(drop=True)
    ind, local = CATALOG[name], Cache(df)
    values = local.get(name, params)
    full = {k: type(v)(params.get(k, v)) for k, v in ind.params.items()}
    out = []

    def add(label, state, detail):
        out.append({"label": label, "state": state, "detail": detail})

    k = int(len(df) * 0.8)
    early = Cache(df.iloc[:k]).get(name, params)
    same = all(np.allclose(a[:k], b, rtol=1e-6, atol=1e-7, equal_nan=True) for a, b in zip(values, early, strict=True))
    add("Ne lit pas le futur", "ok" if same else "bad", "Mêmes valeurs quand on retire les dernières bougies" if same else "Les valeurs passées changent")
    ref = compare(name, df, full, values)
    if ref is None:
        add("Seconde formule", "none", "Bougie reconnue par TA-Lib, à contrôler à l'œil sur les exemples" if is_pattern(name)
            else "Pas de seconde version pour ces réglages, donc non recoupé")
    elif not ref["points"] or (not ref["ok"] and len(df) / 3 < 8 * max([50, *full.values()]) * _stretch(name, df)):  # smoothed averages need time to converge
        add("Seconde formule", "none", "Pas assez de bougies pour comparer")
    else:
        add("Seconde formule", "ok" if ref["ok"] else "bad", (f"Aucun écart sur {ref['points']} valeurs" if ref["gap"] == 0 else f"Écart maximal {ref['gap']:.1e} sur {ref['points']} valeurs"))
    if name in BOUNDS:
        lo, hi = BOUNDS[name]
        v = np.concatenate([x[np.isfinite(x)] for x in values])
        good = len(v) > 0 and (lo is None or v.min() >= lo - 1e-6) and (hi is None or v.max() <= hi + 1e-6)
        limits = f"entre {lo} et {hi}" if hi is not None else f"au-dessus de {lo}"
        add("Reste dans ses limites", "ok" if good else "bad" if len(v) else "none",
            f"Attendu {limits}, observé de {v.min():.4g} à {v.max():.4g}" if len(v) else "Aucune valeur")
    if ind.overlay:
        near = []
        for o, v in zip(ind.outputs, values, strict=True):
            m = np.isfinite(v) & (v != 0)
            if o not in ind.off_price and m.any():
                near.append(float(np.median(np.abs(v[m] / df["close"].to_numpy()[m] - 1))))
        add("À l'échelle du prix", "none" if not near else "ok" if max(near) < 0.25 else "bad",
            f"Écart médian au prix {max(near) * 100:.2f}%" if near else "Aucune valeur")
    return out


MOMENTS = ("arrow", "dots", "window")


def sheet(name: str, cache: Cache, params: dict | None = None, bars: int = 160) -> dict:
    ind = CATALOG[name]
    from .display import describe  # it reads the bounds written here
    from .figures import FIGURES, figures, moved
    params = params or {}
    df = cache.df
    what, read = TEXT[name]
    values = cache.get(name, params)
    out = {"name": name, "label": ind.label, "group": ind.group, "what": what, "read": read, "formula": PACKS[name].formula if name in PACKS else None, "params": {**ind.params, **params},
           "bounds": BOUNDS.get(name), "checks": checks(name, cache, params), "warmup": int(max(np.argmax(np.isfinite(v)) for v in values))}
    if is_pattern(name):
        hits = np.flatnonzero(np.nan_to_num(values[0]))
        out["found"] = {"count": len(hits), "bars": len(df)}
        source = "data"
        if not len(hits):
            source, df = "example", example().df
            values = example().get(name)
            hits = np.flatnonzero(np.nan_to_num(values[0]))
        out["source"] = source if len(hits) else "none"
        out["examples"] = [{**_bars(df.iloc[max(0, i - 11):i + 5]), "at": int(min(i, 11)), "sign": 0 if name in NEUTRAL else -1 if name == "CDLGRAVESTONEDOJI" else int(np.sign(values[0][i]))}
                           for i in hits[::-1][:6]]
        return out
    end, shown = len(df), describe(name)
    moments = [v for o, v in zip(ind.outputs, values, strict=True) if shown["outputs"][o]["draw"] in MOMENTS]
    if moments and all(d["draw"] in (*MOMENTS, "state", "hidden") for d in shown["outputs"].values()):  # a rare event: the picture goes back to where it happens
        hits = np.flatnonzero(np.nan_to_num(np.abs(moments).max(axis=0)) != 0)
        out["found"] = {"count": len(hits), "bars": len(df)}
        if len(hits) and hits[-1] < len(df) - bars // 3:
            end = min(len(df), int(hits[-1]) + bars // 3)
    first = max(0, end - bars)
    out["bars"] = _bars(df.iloc[first:end])
    out["series"] = [{"name": name, "output": o, "values": v[first:end].tolist()} for o, v in zip(ind.outputs, values, strict=True)]
    out["display"] = {name: shown}
    drawn = figures(name, df, params)
    if drawn is not None:
        out["figures"], out["alone"] = [f for f in moved(drawn, first) if (f["a"] if f["kind"] == "box" else f["points"][0][0]) < end - first], name in FIGURES
    step = float(df["timestamp"].diff().dt.total_seconds().median()) if len(df) > 1 else 0.0
    if step > shown.get("max_step", step):
        out["checks"].insert(0, {"label": "Durée des bougies", "state": "none", "detail": shown["too_long"]})
        out["too_long"] = shown["too_long"]
    return out


@lru_cache(1)
def gallery() -> dict:
    """Miniatures of the whole catalogue, all drawn on the same example."""
    from .display import describe
    df, n = example().df.iloc[:1500].reset_index(drop=True), 64
    cache = Cache(df)
    items = []
    for ind in CATALOG.values():
        item = {"name": ind.name, "label": ind.label, "group": ind.group, "what": TEXT[ind.name][0], "words": WORDS.get(ind.name, ""), "overlay": ind.overlay}
        if is_pattern(ind.name):
            v = example().get(ind.name)[0]
            hits = np.flatnonzero(np.nan_to_num(v))
            if len(hits):
                i = int(hits[len(hits) // 2])
                part = example().df.iloc[max(0, i - 6):i + 2]
                item["candles"] = [[round(float(x), 5) for x in row] for row in part[["open", "high", "low", "close"]].to_numpy()]
                item["at"] = min(i, 6)
        else:
            values, how = cache.get(ind.name), describe(ind.name)["outputs"]
            events = [np.nan_to_num(v) != 0 for o, v in zip(ind.outputs, values, strict=True) if how[o]["draw"] in MOMENTS]
            hits = np.flatnonzero(np.any(events, axis=0)) if events else []
            end = min(len(df), int(hits[-1]) + 16) if len(hits) else len(df)  # the stretch where it speaks
            drawn = [(how[o]["draw"], v[end - n:end]) for o, v in zip(ind.outputs, values, strict=True) if how[o]["draw"] != "hidden" or o not in ind.off_price]
            item["draw"] = ["line" if d in ("hidden", "zone", "step", "hist") else d for d, _ in drawn]
            item["lines"] = [[round(float(x), 6) if np.isfinite(x) and not (ind.overlay and x == 0) else None for x in v] for _, v in drawn]
            item["from"] = end - n
        items.append(item)
    return {"price": [round(float(x), 5) for x in df["close"]], "items": items}
