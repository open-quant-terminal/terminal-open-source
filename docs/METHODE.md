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
| Futures | 1 tick et un demi-tick | 3$ par contrat standard (10$ sur Bitcoin et Ethereum) | 0 |
| Forex et métaux au comptant | 0.3 à 5 pb selon la paire, puis 0.3 pb | 0.35 pb | 1% |
| CFD et indices | 1 à 5 pb pour les plus courants, puis 1 pb | 0 | 3% |
| Crypto au comptant | 1 à 4 pb, puis 1 à 3 pb | selon la plateforme, 0.07% à 0.60% | 0 |
| Crypto perpétuels | 1 à 4 pb, puis 1 à 3 pb | selon la plateforme, 0.03% à 0.06% | 0 |
| Actions américaines | 1 cent, puis 1 pb | un demi-cent par action | 0 |

Ce qui manque : le taux directeur des CFD, l'écart de taux entre deux devises, le financement des perpétuels et l'emprunt d'actions pour vendre. Les frais d'aujourd'hui sont appliqués à tout l'historique. Les réglages sont dans `openterminal/costs.py`.

L'onglet *Brut et net* du backtest rejoue les mêmes règles sans aucun frais et montre l'écart. Les deux courbes s'arrêtent avant la période jamais vue.

## Limites

Limites connues : pas de carnet d'ordres, et la perte du jour du simulateur prop firm utilise le pire point de chaque bougie, sans connaître l'ordre exact des prix à l'intérieur.

## Comment les indicateurs sont contrôlés

Chaque fiche refait ces contrôles sur tes propres données :

- les valeurs passées ne changent pas quand on retire les dernières bougies ;
- chaque indicateur est recalculé par une seconde formule, écrite à part, et l'écart est affiché ;
- ceux qui ont des limites connues (RSI entre 0 et 100…) doivent y rester ;
- ce qui est dessiné sur les bougies doit être à l'échelle du prix.

Deux formules d'accord prouvent que le calcul suit sa définition. Elles ne prouvent ni que l'indicateur fait gagner, ni que cette définition est la seule : quand un auteur a plusieurs versions, ou que la nôtre est simplifiée, la fiche le dit.
