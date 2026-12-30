# Connexions et données

[← Retour à l'accueil du projet](../README.md)

## Connexions, et ce qui a été vérifié

| Source | Vérifié le 30 décembre 2026 |
|---|---|
| Crypto (Coinbase, Hyperliquid, Binance, Kraken, Bybit, OKX…) | Vrais prix reçus, sans compte. `scripts/check_feeds.py` refait le contrôle. |
| Dukascopy (minutes depuis 2003), archive Binance (minutes depuis 2017) | Sans clé. Binance : usage personnel, sans revente. Dukascopy : aucune condition publiée trouvée pour ce flux, la vérifier avant tout autre usage que personnel |
| 25 flux gratuits du marché en direct | Tous ont répondu. Le bouton « Vérifier les flux » refait le contrôle et montre les conditions de chacun. |
| Yahoo Finance, Twelve Data, EODHD | Vrais prix reçus |
| cTrader, TradeLocker, Capital.com, IG, TopstepX, Tradovate, Massive, Tiingo, Databento | Le vrai serveur répond et refuse un faux identifiant. Lecture des prix testée avec de faux serveurs. |
| Rithmic | Le vrai serveur donne la liste des prop firms. Lecture des prix testée avec de fausses réponses. |
| Interactive Brokers, OANDA, Alpaca, Alpha Vantage, London Strategic Edge | De faux serveurs seulement |
| MetaTrader 4 et 5 | Logique du pont testée hors de MetaTrader, pas encore compilée dans MetaEditor |

Tradovate demande un accès API payant, que beaucoup de comptes de prop firm n'ont pas. Rithmic : `pip install -e ".[rithmic]"`. Interactive Brokers : `pip install -e ".[ib]"`.
London Strategic Edge se met à jour à chaque bougie fermée, sans prix entre deux. Avec la même clé sur un autre programme, préfère 5 minutes ou plus. Le terminal garde la moitié du quota du jour de côté (`OPENTERMINAL_LSE_RESERVE`).
IG, Databento, EODHD et Alpha Vantage se chargent à la demande, sans mise à jour en direct.

### Bibliothèque gratuite

117 marchés sans compte ni clé, dont un pack de départ de six (S&P 500, Nasdaq 100, or, EUR/USD, SPY, Bitcoin). Rien n'est livré avec le terminal, chaque série est demandée à la source quand tu cliques.
Toutes les bougies sont datées à leur ouverture, en UTC. L'écran « Tes séries et leurs horaires » mesure le décalage entre deux séries.
Chaque série dit ce qu'elle est (future, CFD, comptant, perpétuel). Un compte futures refuse des prix de CFD. Yahoo met les contrats futures bout à bout sans ajuster, avec un saut d'environ 1% à chaque changement.

### Niveaux d'options

Murs des calls et des puts, bascule du gamma, max pain, mouvement attendu. Sur les indices, actions et ETF américains, l'or, l'argent, le pétrole et sept cryptos. Positions ouvertes de la veille pour les États-Unis, en direct pour les cryptos (Deribit). Le sens des positions des teneurs de marché est une hypothèse, personne ne le publie.
