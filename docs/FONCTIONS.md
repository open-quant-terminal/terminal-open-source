# Tout ce que fait le terminal

[← Retour à l'accueil du projet](../README.md)

- **Vue du marché** : la surveillance du marché ouvert sur une page : prix, volume à chaque prix, régime actuel, tes marchés et tes stratégies.
- **Graphique** : bougies avec Lightweight Charts et plus de 2800 indicateurs et figures : TA-Lib, une centaine de VWAP, ranges d'ouverture (ORB) et niveaux, les moyennes et canaux connus, 49 indicateurs ICT et SMC (order blocks, fair value gaps, BOS et CHOCH, kill zones…), les figures de price action et harmoniques, les divergences, Wyckoff, la saisonnalité et 20 d'order flow. La recherche comprend les noms courants : « orb », « nuage », « tête et épaules ». L'order flow est estimé à partir des bougies : sans les ordres un par un, ce n'est pas un vrai carnet. Il reste fermé tant qu'aucun flux futures n'est connecté. Tracés : droites, niveaux, Fibonacci, zones, mesure.
- **Macro** : dix pages tirées des sources officielles, sans clé : régime économique, taux et courbe, inflation, emploi, croissance, Fed et liquidité, crédit et stress, positions des spéculateurs (CFTC), actifs croisés et calendrier. Une clé FRED gratuite complète les dates.
- **Connexions** : 77 plateformes crypto sans compte, Yahoo, brokers CFD et futures, fournisseurs de données ([le détail](CONNEXIONS.md)), fichiers CSV. Le graphique se met à jour en direct. Un bouton teste chaque connexion.
- **Créer** : décris ta stratégie en une phrase, colle ton script Pine, MQL5, NinjaScript ou Python, assemble des indicateurs en deux clics, ou règle tout par menus. 1000 stratégies classiques sont fournies.
- **Mes stratégies** : enregistre une stratégie avec une note (⌘S), compare-les toutes sur un même marché, exporte-les ou importe celles d'un autre.
- **Prop firm** : 404 comptes de 24 firmes, avec leurs règles et la date où elles ont été lues. Un bouton génère 500 à 2000 stratégies, montre le calcul en direct avec son journal, et mesure leur réussite sur des jours jamais vus. Tu peux aussi simuler ta stratégie sur un compte, ou la comparer sur tous.
- **Optimiser le compte** (onglet de Prop firm) : cherche le risque pendant le challenge, la forme de la stratégie, le risque une fois financé et la façon de retirer. Trois buts : réussir, aller vite, gagner plus. Chaque réglage est choisi sur le début des jours appris et contrôlé sur la suite. Ce qui n'est pas prouvé n'est pas gardé. Le même plan est ensuite joué sur les autres prop firms.
- **Backtest** : l'écran d'ouverture. Une part de l'historique (30% au départ) reste sous scellé : tu règles sur le reste, puis tu la dévoiles une fois. Une barre d'outils lance le test, choisit la stratégie et le marché, connecte des données et mène aux autres écrans. La liste des flux se cherche, se trie et se filtre, et un flux peut être réservé au direct. Un bouton charge tout l'historique de la source. Puis capital, drawdown, achats et ventes séparés, mois, distribution, MAE/MFE et liste des trades exportable.
- **Analyse** : neuf contrôles qui disent si le résultat tient.
  - *Monte-Carlo* : milliers d'histoires possibles avec tes trades, risque de perte et drawdown à prévoir.
  - *Régimes de marché* : la courbe, les trades et le verdict de la stratégie dans chacun des cinq régimes.
  - *Robustesse* : quatre questions, oui ou non : frais doublés, réglages voisins, autres stops, hasard.
  - *Taille de position* : croissance et chute selon la taille, avec Kelly et demi-Kelly.
  - *Heures et jours* : résultat selon le moment d'entrée.
- **Brut et net** : dans le backtest, la courbe sans aucun frais à côté de la courbe après frais, avec le total payé en spread, glissement, commission et nuits. Les frais du marché testé s'appliquent seuls, tu peux mettre les tiens.
- **Face au benchmark** : dans le backtest, ta stratégie à côté du même marché acheté et gardé, ou d'un indice, avec l'alpha et s'il dépasse le hasard.
- **Recherche par objectif** : tu donnes un but, un compte et une limite de perte. Le terminal fabrique des stratégies, trie, affine, écarte les doublons, puis ouvre une seule fois une période jamais vue. Il dit aussi quand il ne trouve rien de solide.
- **Tribunal** : douze épreuves jugent une stratégie, avec des règles écrites d'avance : hasard, frais doublés, retard d'une bougie, nombre d'essais, période jamais vue…
- **Exporter** : le code en Python, Pine Script, MQL5 ou NinjaScript, et la comparaison avec les trades de ta plateforme. Les calculs de l'export sont rejoués ici et doivent donner les mêmes trades. MQL5 et NinjaScript n'ont pas été compilés dans leur logiciel.
- **Portefeuille** : plusieurs stratégies ensemble, corrélations et quatre répartitions du risque. Un onglet compare aussi les marchés entre eux. À partir de 5 stratégies, « Tester en prop firm » écarte celles qui se copient, partage le risque et ouvre le simulateur, sans toucher à la stratégie affichée.
- **Trade par trade** : chaque trade se rejoue bougie par bougie, avec les règles qui l'ont ouvert et fermé, son pire et son meilleur moment.
- **Indicateurs** : chaque indicateur se dessine sur tes données, avec son explication et ses contrôles.
- **Optimiseur** : 13 moteurs (bayésien par processus gaussien, TPE, CMA-ES, génétique, évolution différentielle, essaim…) comparés à budget égal, et un walk-forward. La recherche s'anime en direct, puis montre l'avant et l'après sur des données jamais vues, et si on peut y croire.
- **Saisonnalité** : heures, jours, mois et séances, avec une correction pour le nombre de cases regardées.
- **Journal** : l'historique de ton courtier (MetaTrader, NinjaTrader, Tradovate, TradingView, Interactive Brokers, Binance, Bybit, ou un tableau CSV ou Excel). Rien n'est envoyé sur internet.
- **Suivi du live** : ton compte réel ou simulé dans le couloir que son backtest rend possible, avec une limite prévue pour être regardée chaque jour.
- **Marché en direct** : carte de chaleur du carnet, footprint, financement et positions ouvertes, options Bitcoin et Ethereum, blockchain, communiqués des banques centrales, opérations des dirigeants américains. Sans clé.
- **Alertes** : Telegram et Discord, avec heures silencieuses.
- **Live papier** : le graphique du flux en direct, ta stratégie dessus avec de l'argent fictif, ses positions, son stop et son objectif. Tu peux aussi armer un compte de démonstration Alpaca ou OANDA.
- **Assistant IA** : Claude ou Codex peut lire ton écran et lancer des tests (serveur MCP).

Les 1000 stratégies fournies n'ont pas d'avantage démontré. Elles servent de base de travail.

L'interface est en français ou en anglais (bouton en haut à droite, à côté du fond noir ou blanc).

## Créer ta stratégie, ou amener la tienne

Dans **Créer**, une seule case. Écris une phrase (« Une stratégie en 5 minutes sur le Nasdaq avec un MACD et une moyenne mobile 50 »), ou colle ton script entier. Un fichier peut aussi être glissé dedans.

1. Branche une IA, une seule fois. Le bouton **Connecter une IA gratuite** ouvre la page OpenRouter. Tu te connectes, tu acceptes, c'est fini. Aucune clé à copier, pas de carte bancaire.
2. Colle ton script et clique **Traduire**.
3. Lis le bilan. Il dit ce qui a été gardé, adapté ou laissé de côté. Le terminal relit ensuite le script sans IA et nomme les chiffres et les parties qu'il ne retrouve pas.
4. Corrige en lui parlant, « stop plus large », « seulement à New York ». L'essai rapide se remet à jour à chaque fois, et tu peux revenir à la version d'avant.
5. Pour être sûr de la traduction, exporte la liste des trades de ta plateforme et compare-la dans **Export du code**.

| Qui lit et écrit | Ce qu'il faut |
|---|---|
| IA gratuite | Un compte OpenRouter gratuit. 50 demandes par jour. Les modèles gratuits changent, le terminal prend la liste du jour et passe au suivant quand l'un est occupé. Les modèles payants (DeepSeek, Qwen, Kimi) sont au choix, sur ton compte. |
| Ollama, LM Studio | Un modèle sur ton ordinateur. Rien ne sort. Avec Ollama, le terminal conseille un modèle selon ta mémoire et l'installe d'un clic. Un petit modèle se trompe plus souvent. |
| Autre IA | Ta clé chez Gemini, Groq, Mistral, DeepSeek, Kimi, Qwen ou toute adresse compatible OpenAI |
| Claude Code, Codex | Le programme installé et connecté à ton compte |
| API Claude | Ta clé, et `pip install -e ".[claude]"` |
| Moteur intégré | Rien. Il lit une phrase simple en français ou en anglais. Ce n'est pas une IA et il ne lit pas les scripts. |

Un service gratuit en ligne peut garder ce que tu lui envoies. Pour une stratégie secrète, prends Ollama.

L'IA rend des règles, jamais du code. Le terminal les vérifie avant le test et ne lance jamais ton script.

### Ce qu'une stratégie peut dire

- **Conditions** : indicateurs et prix comparés ou croisés, « et », « ou », « pas », vrai sur les N dernières bougies.
- **Formules** : additions, moyennes, plus haut ou plus bas de N bougies d'une valeur, nombre de bougies depuis un événement.
- **Plusieurs unités de temps** : de 5 minutes à une semaine. Seules les grandes bougies déjà fermées sont lues.
- **Sorties** : stop et objectif en ATR, en points, en pourcentage, en multiple du stop ou sur un niveau de prix, fixe ou qui suit ce niveau à chaque bougie (Supertrend, plus bas récent), stop suiveur, stop ramené à l'entrée, jusqu'à 3 sorties partielles, sortie après N bougies.
- **Horaires et limites** : heures et jours dans le fuseau de ton choix, tout fermer à la fin, nombre de trades par jour, attente après un trade.

Ce que le moteur ne sait pas faire, et que le bilan dit : les ordres en attente (limite ou stop), plusieurs entrées empilées, les décisions à chaque tick.

L'export vers Pine, MQL5, NinjaTrader et Python suit les conditions et la plupart des formules. Les nouvelles sorties, les horaires, les limites et les autres unités de temps ne s'exportent pas encore, le terminal le dit au lieu de les oublier. Les ordres sur compte démo demandent un stop et un objectif simples.

## Les ordres automatiques

- Le terminal ne connaît que les adresses de démonstration d'Alpaca et d'OANDA. Aucun ordre ne peut partir sur un compte réel.
- C'est éteint par défaut, et de nouveau éteint à chaque démarrage.
- Montant maximal par position et perte maximale du jour. Quand elle est atteinte, tout est fermé et désarmé.
- Un signal reçu trop tard n'ouvre rien. Une fermeture qui échoue est retentée jusqu'à ce que la position soit fermée.

Cette partie est testée avec de faux serveurs, pas encore avec un vrai compte de démonstration.
