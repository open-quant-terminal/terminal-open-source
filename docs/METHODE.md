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

Limites connues : pas de coût de financement des positions gardées la nuit, pas de carnet d'ordres, et la perte du jour du simulateur prop firm utilise le pire point de chaque bougie, sans connaître l'ordre exact des prix à l'intérieur.

## Comment les indicateurs sont contrôlés

Chaque fiche refait ces contrôles sur tes propres données :

- les valeurs passées ne changent pas quand on retire les dernières bougies ;
- chaque indicateur est recalculé par une seconde formule, écrite à part, et l'écart est affiché ;
- ceux qui ont des limites connues (RSI entre 0 et 100…) doivent y rester ;
- ce qui est dessiné sur les bougies doit être à l'échelle du prix.

Deux formules d'accord prouvent que le calcul suit sa définition. Elles ne prouvent ni que l'indicateur fait gagner, ni que cette définition est la seule : quand un auteur a plusieurs versions, ou que la nôtre est simplifiée, la fiche le dit.
