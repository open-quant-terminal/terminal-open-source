# Comment les calculs sont contrôlés

[← Retour à l'accueil du projet](../README.md)

## Comment les tests évitent de te mentir

- Une décision prise à la clôture s'exécute à l'ouverture suivante. C'est le moteur qui décale, la stratégie ne peut pas l'oublier.
- Si le stop et l'objectif sont dans la même bougie, le stop est compté en premier.
- Après un stop ou un objectif, la stratégie ne reprend le même sens que sur un nouveau signal, jamais parce que l'ancien dure encore.
- Si le prix saute par-dessus le stop, la sortie se fait au prix d'ouverture.
- Spread, glissement et commission sont payés à l'entrée et à la sortie.
- L'optimiseur ne reçoit que les 70% premiers de l'historique. Le reste sert à vérifier.
- La colonne « Fiabilité » (Sharpe déflaté) tient compte du nombre d'essais.

Le moteur est comparé à un second moteur écrit à part sur des centaines de stratégies.

## Frais

Chaque test paie le spread, le glissement, la commission et les nuits. Par défaut, le terminal applique les frais habituels du marché testé, sans réglage à faire. Ce sont des estimations pour un petit compte (décembre 2026) : tape ceux de ton broker pour les remplacer, le bouton *Auto* revient aux frais du marché.

| Marché | Spread et glissement | Commission par côté | Nuits, par an |
| --- | --- | --- | --- |
| Futures | 1 tick et un demi-tick | 3$ par contrat standard (10$ sur Bitcoin et Ethereum) | 0, le prix du contrat contient déjà les intérêts |
| Forex | 0.3 à 2 pb selon la paire, puis 0.3 pb | 0.35 pb | écart entre les taux des deux devises, plus 1% |
| Or, argent, platine au comptant | 0.6 à 10 pb, puis 0.3 pb | 0.35 pb | taux du dollar payé à l'achat et reçu à la vente, plus 1% |
| CFD sur indices | 0.6 à 2.5 pb pour les plus courants, puis 0.5 pb | 0 | taux de la devise payé à l'achat et reçu à la vente, plus 3% |
| CFD sur pétrole, gaz, obligations | 2 à 15 pb, puis 1 pb | 0 | 3% |
| CFD sur crypto | 5 à 15 pb, puis 1 pb | 0 | 20% à l'achat, 5% à la vente |
| Crypto au comptant | 0.2 à 2.5 pb, puis 0.5 à 2 pb | selon la plateforme, 0.07% à 0.60% | vente seulement, 5% d'emprunt |
| Crypto perpétuels | 0.2 à 2 pb, puis 0.5 à 2 pb | selon la plateforme, 0.03% à 0.09% | achat seulement, 0.01% toutes les 8 heures |
| Actions américaines | 1 cent, puis 1 pb | un demi-cent par action | vente seulement, 0.5% d'emprunt |

Le swap change avec le sens de la position. Un vendeur peut recevoir de l'argent, par exemple sur l'or quand le taux du dollar dépasse la marge du broker. Les nuits des brokers sont comptées à 17 h à New York, trois le mercredi pour le forex et les métaux, trois le vendredi pour les autres CFD, aucune le week-end.

Les taux viennent de la Banque des règlements internationaux ([taux directeurs](https://data.bis.org/topics/CBPOL)), jour par jour depuis 1999 et mois par mois avant. Chaque nuit utilise le taux connu ce jour-là. Après la dernière date du fichier `openterminal/rates.json` (21 décembre 2026), le dernier taux est gardé.

Ce qui reste approché : les marges des brokers, le financement réel des perpétuels qui change toutes les 8 heures, et l'emprunt d'une action rare. Les spreads et les commissions d'aujourd'hui sont appliqués à tout l'historique. Les réglages sont dans `openterminal/costs.py` et `openterminal/nights.py`.

L'onglet *Brut et net* du backtest rejoue les mêmes règles sans aucun frais et montre l'écart. Les deux courbes s'arrêtent avant la période jamais vue.

## Limites

Limites connues : pas de carnet d'ordres, et la perte du jour du simulateur prop firm utilise le pire point de chaque bougie, sans connaître l'ordre exact des prix à l'intérieur. Les jours des règles prop firm vont de minuit à minuit UTC : l'ouverture du dimanche soir y compte comme un jour à part.

La perte maximum par trade s'entend au stop et hors frais. Avec les frais, un trade perdant coûte un peu plus que le risque choisi, et davantage si le prix saute par-dessus le stop.

Les cours d'actions et les taux passés sont ceux que la source publie aujourd'hui. Les chiffres macro sont dans leur version révisée, pas celle connue le jour même : ils servent à lire le contexte, pas à tester une stratégie.

Les filtres à mémoire longue (Laguerre, Decycler, Roofing…) donnent une valeur dès les premières bougies, avant de s'être stabilisés. Laisse passer une centaine de bougies avant de t'y fier.

## Stop suiveur, sorties partielles et horaires

- Le stop suiveur et le retour à l'entrée bougent à la clôture d'une bougie et comptent à partir de la suivante. Dans une même bougie, on ne sait pas si le plus haut est venu avant le plus bas.
- Si une bougie touche à la fois le stop et une sortie partielle, le stop passe d'abord, sur toute la position.
- Un trade fermé en plusieurs fois est écrit une seule fois, à son prix moyen.
- Un niveau du mauvais côté du prix (un stop au-dessus d'un achat) ne donne aucun trade.
- Deux moteurs écrits séparément jouent des stratégies tirées au hasard avec toutes ces sorties et doivent donner les mêmes trades.

## Comment les indicateurs sont contrôlés

Chaque fiche refait ces contrôles sur tes propres données :

- les valeurs passées ne changent pas quand on retire les dernières bougies ;
- chaque indicateur est recalculé par une seconde formule, écrite à part, et l'écart est affiché ;
- ceux qui ont des limites connues (RSI entre 0 et 100…) doivent y rester ;
- ce qui est dessiné sur les bougies doit être à l'échelle du prix.

Deux formules d'accord prouvent que le calcul suit sa définition. Elles ne prouvent ni que l'indicateur fait gagner, ni que cette définition est la seule : quand un auteur a plusieurs versions, ou que la nôtre est simplifiée, la fiche le dit.

## Un portefeuille sur un compte de prop firm

- Chaque stratégie est jouée sur son marché, avec les frais de ce marché. Les comptes sont additionnés bougie par bougie : deux creux ne s'ajoutent que s'ils tombent au même moment.
- Deux stratégies corrélées à plus de 0.7 font le même pari. Une seule reste.
- Les corrélations et les parts sont calculées sur les jours appris seulement. La période jamais vue de tous les marchés commence au premier jour gardé de côté par l'un d'eux. Un marché récent mélangé à un marché très long peut donc laisser trop peu de jours, et le terminal le dit.

## L'optimisation du compte

- Les jours appris sont coupés en deux. Un réglage est choisi sur le début, puis comparé à l'ancien sur la suite, avec les mêmes tirages. Il est gardé seulement si l'écart dépasse ce que le hasard donne.
- Les frais, les nuits et le prix du compte sont comptés.
- Après un retrait, la limite de perte suiveuse est placée au plus dur. Le vrai règlement de la firme peut être plus souple.
- Limites : les jours futurs peuvent ne pas ressembler aux jours rejoués, et un challenge payé reste un pari.
