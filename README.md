<div align="center">
  <img src="docs/images/logo.svg" width="72" alt="">
  <h1>Terminal Open Source</h1>
  <p><b>Le terminal de recherche que tu peux ouvrir, comprendre et modifier.</b><br>Gratuit. Il tourne sur ton ordinateur, et ton travail y reste.</p>
  <img alt="Licence MIT" src="https://img.shields.io/badge/licence-MIT-F4F0E4?style=flat-square">
  <img alt="Python 3.11 ou plus" src="https://img.shields.io/badge/python-3.11%2B-F4F0E4?style=flat-square">
  <img alt="Windows, Mac, Linux" src="https://img.shields.io/badge/Windows%20%7C%20Mac%20%7C%20Linux-F4F0E4?style=flat-square">
  <img alt="Français et anglais" src="https://img.shields.io/badge/fran%C3%A7ais%20%7C%20english-F4F0E4?style=flat-square">
  <p><a href="#installer">Installer</a> &nbsp; <a href="docs/FONCTIONS.md">Fonctions</a> &nbsp; <a href="docs/METHODE.md">Méthode</a> &nbsp; <a href="docs/CONNEXIONS.md">Données</a> &nbsp; <a href="https://discord.gg/BMWenR9JXW">Discord</a> &nbsp; <a href="README.en.md">English</a></p>
</div>

<img src="docs/images/backtest.jpg" alt="L'écran de backtest">

Tu as une idée de trading. Est-ce qu'elle tient, ou est-ce que tu as juste eu de la chance sur trois mois de graphique ? Pour répondre sérieusement, il faut des données propres, des frais réalistes et des tests qui cherchent à te donner tort. Les outils qui font ça se vendent souvent plusieurs milliers d'euros.

Celui-ci est gratuit et son code est ouvert. Tu écris ton idée en une phrase, tu la testes, et si un chiffre te paraît bizarre, tu peux aller lire comment il est calculé.

## Installer

```powershell
# Windows, PowerShell
irm https://github.com/open-quant-terminal/terminal-open-source/releases/latest/download/install.ps1 | iex
```

```bash
# Mac, Linux
curl -fsSL https://github.com/open-quant-terminal/terminal-open-source/releases/latest/download/install.sh | sh
```

Colle la ligne de ton système et laisse faire. Tu n'as ni Python ni mot de passe administrateur à prévoir, compte juste 700 Mo. Le terminal s'ouvre dans ton navigateur, et les premiers marchés gratuits arrivent en moins d'une minute avec une bonne connexion.

### Mettre à jour

1. Ouvre ton terminal et clique sur le numéro de version, tout en bas à droite.
2. Clique sur « Chercher une mise à jour », puis sur « Mettre à jour ».
3. À la fin, clique sur « Redémarrer sur la nouvelle version ».

Tes stratégies, ton journal, tes réglages et tes clés restent en place. Si le terminal ne revient pas au bout d'une minute, ferme sa fenêtre et rouvre-le depuis ton bureau. En dernier recours, recolle la ligne d'installation de ton système, elle met aussi à jour.

Pour désinstaller ou partir du code, tout est dans le [guide d'installation](docs/INSTALLATION.md).

## Ce que tu peux faire

<table>
  <tr>
    <td width="33%" valign="top"><br><img src="docs/images/icons/pencil-line.svg" width="40" alt=""><br><br><b>Créer</b><br>Écris ton idée en une phrase, colle ton script Pine ou MQL5, ou assemble-la avec plus de 2800 indicateurs et figures. 1000 stratégies d'exemple pour démarrer.<br><br></td>
    <td width="33%" valign="top"><br><img src="docs/images/icons/chart-line.svg" width="40" alt=""><br><br><b>Tester</b><br>Spread, glissement, commission et nuits sont comptés d'office. 30% de l'historique reste caché jusqu'à ce que tu décides de l'ouvrir.<br><br></td>
    <td width="33%" valign="top"><br><img src="docs/images/icons/shield-check.svg" width="40" alt=""><br><br><b>Vérifier</b><br>Douze épreuves, Monte-Carlo, régimes de marché, walk-forward et 13 moteurs d'optimisation pour voir si ça tient.<br><br></td>
  </tr>
  <tr></tr>
  <tr>
    <td width="33%" valign="top"><br><img src="docs/images/icons/trophy.svg" width="40" alt=""><br><br><b>Viser une prop firm</b><br>404 comptes de 24 firmes, avec leurs règles. Le terminal génère des stratégies et les juge sur des jours jamais vus.<br><br></td>
    <td width="33%" valign="top"><br><img src="docs/images/icons/globe.svg" width="40" alt=""><br><br><b>Suivre les marchés</b><br>Graphiques, macro officielle, saisonnalité, carnet d'ordres, options et corrélations.<br><br></td>
    <td width="33%" valign="top"><br><img src="docs/images/icons/radio.svg" width="40" alt=""><br><br><b>La faire tourner</b><br>En direct, avec de l'argent fictif. Tu peux connecter plein de plateformes, dont cTrader, TradeLocker, Capital.com, Tradovate et 77 plateformes crypto.<br><br></td>
  </tr>
  <tr></tr>
  <tr>
    <td width="33%" valign="top"><br><img src="docs/images/icons/file-code.svg" width="40" alt=""><br><br><b>L'exporter</b><br>Ta stratégie ressort en Python, Pine Script, MQL5 ou NinjaScript.<br><br></td>
    <td width="33%" valign="top"><br><img src="docs/images/icons/plug.svg" width="40" alt=""><br><br><b>Brancher tes données</b><br>117 marchés sans créer de compte. Ajoute ton broker, ton fournisseur de données ou tes fichiers CSV.<br><br></td>
    <td width="33%" valign="top"><br><img src="docs/images/icons/bot.svg" width="40" alt=""><br><br><b>Ajouter une IA</b><br>Si tu veux. Elle lit ton écran et lance des tests, et un modèle qui tourne chez toi convient aussi.<br><br></td>
  </tr>
</table>

Le détail de chaque écran est dans [la liste des fonctions](docs/FONCTIONS.md), et l'état de chaque connexion dans [la page des données](docs/CONNEXIONS.md).

## À quoi ça ressemble

<table>
  <tr>
    <td width="50%" valign="top"><a href="docs/images/create.jpg"><img src="docs/images/create.jpg" alt="Une phrase, une stratégie"></a><br><br><b>Une phrase, une stratégie</b><br>Tu écris ce que tu veux ou tu colles ton script, le terminal en fait des règles claires. Tu les relis, puis tu testes.<br><br></td>
    <td width="50%" valign="top"><a href="docs/images/generator.jpg"><img src="docs/images/generator.jpg" alt="Le générateur de stratégies"></a><br><br><b>Le générateur de stratégies</b><br>Il en fabrique 500 d'un coup, garde les meilleures et les rejoue sur des jours qu'elles n'ont jamais vus.<br><br></td>
  </tr>
  <tr></tr>
  <tr>
    <td width="50%" valign="top"><a href="docs/images/indicators.jpg"><img src="docs/images/indicators.jpg" alt="2842 indicateurs et figures"></a><br><br><b>2842 indicateurs et figures</b><br>Chacun est dessiné sur tes données, avec une explication simple. Un clic et il passe sur ton graphique.<br><br></td>
    <td width="50%" valign="top"><a href="docs/images/prop.jpg"><img src="docs/images/prop.jpg" alt="Le simulateur de prop firm"></a><br><br><b>Le simulateur de prop firm</b><br>Des milliers de challenges rejoués jour par jour, avec les vraies règles du compte et la taille à prendre.<br><br></td>
  </tr>
  <tr></tr>
  <tr>
    <td width="50%" valign="top"><a href="docs/images/verdict.jpg"><img src="docs/images/verdict.jpg" alt="Le verdict"></a><br><br><b>Le verdict</b><br>Douze épreuves, et des règles fixées avant le test. Good, doute ou échec.<br><br></td>
    <td width="50%" valign="top"><a href="docs/images/macro.jpg"><img src="docs/images/macro.jpg" alt="La macro"></a><br><br><b>La macro</b><br>Taux, inflation, emploi et liquidité, directement aux sources officielles.<br><br></td>
  </tr>
</table>

<sub>Captures faites avec une stratégie d'exemple. Ces résultats sont simulés sur le passé et ne disent rien des résultats futurs.</sub>

## Ouvert, pour de vrai

<table>
  <tr>
    <td width="50%" valign="top"><br><img src="docs/images/icons/scale.svg" width="40" alt=""><br><br><b>Licence MIT</b><br>Tu peux lire le code, le modifier, le partager et t'en servir dans tes propres projets.<br><br></td>
    <td width="50%" valign="top"><br><img src="docs/images/icons/house.svg" width="40" alt=""><br><br><b>Tout reste chez toi</b><br>Stratégies, journal et réglages sont des fichiers sur ton ordinateur. Tu n'as pas de compte à créer et personne ne mesure ce que tu fais.<br><br></td>
  </tr>
  <tr></tr>
  <tr>
    <td width="50%" valign="top"><br><img src="docs/images/icons/lock-open.svg" width="40" alt=""><br><br><b>Aucune fonction bloquée</b><br>Il n'existe pas de version payante. Ce que tu vois, tu peux t'en servir.<br><br></td>
    <td width="50%" valign="top"><br><img src="docs/images/icons/git-pull-request.svg" width="40" alt=""><br><br><b>On l'améliore ensemble</b><br>Tu proposes un changement, il est relu, puis il arrive chez tout le monde par le bouton de mise à jour.<br><br></td>
  </tr>
</table>

## Un backtest qui évite de te mentir

Quand une décision est prise à la clôture, l'ordre part à l'ouverture suivante. Si le stop et l'objectif tombent dans la même bougie, le stop compte en premier. Tu vois la courbe brute à côté de la courbe après frais, et un second moteur, écrit à part, doit retrouver les mêmes trades.

Les stratégies fournies sont des bases de travail, aucune n'a d'avantage démontré. Les règles et les limites connues sont écrites dans [la méthode](docs/METHODE.md).

## Tes clés et tes ordres

Tes clés restent dans un fichier que seule ta session peut lire, et partent uniquement vers le service auquel elles appartiennent. Le terminal ne répond qu'à ton ordinateur.

Côté ordres, rien ne peut partir sur un compte réel. Le terminal sait seulement passer des ordres sur les comptes de démonstration Alpaca et OANDA, et cette option est éteinte au départ.

Tu as trouvé une faille ? Voici [comment la signaler](SECURITY.md).

## Participer

Un bug, une idée, un indicateur qui manque, [ouvre un ticket](https://github.com/open-quant-terminal/terminal-open-source/issues) ou passe en parler sur [le Discord](https://discord.gg/BMWenR9JXW). Si tu veux proposer du code, les étapes sont dans [le guide de contribution](CONTRIBUTING.md), et la suite prévue dans [la feuille de route](docs/ROADMAP.md).

<sub>Outil éducatif, pas un conseil en investissement. Le trading comporte un risque de perte en capital, et les résultats passés ou simulés ne garantissent rien. Licence [MIT](LICENSE), projets utilisés et leurs licences dans [THIRD_PARTY.md](THIRD_PARTY.md).</sub>
