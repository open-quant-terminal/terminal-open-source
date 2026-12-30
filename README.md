<div align="center">
  <img src="docs/images/logo.svg" width="72" alt="">
  <h1>Terminal Open Source</h1>
  <p><b>Un terminal de recherche quantitative, gratuit et modifiable.</b><br>Teste tes stratégies sur ton ordinateur, avec tes données, et garde tout chez toi.</p>
  <img alt="Licence MIT" src="https://img.shields.io/badge/licence-MIT-F4F0E4?style=flat-square">
  <img alt="Python 3.11 ou plus" src="https://img.shields.io/badge/python-3.11%2B-F4F0E4?style=flat-square">
  <img alt="Windows, Mac, Linux" src="https://img.shields.io/badge/Windows%20%7C%20Mac%20%7C%20Linux-F4F0E4?style=flat-square">
  <img alt="Français et anglais" src="https://img.shields.io/badge/fran%C3%A7ais%20%7C%20english-F4F0E4?style=flat-square">
  <p><a href="#installer">Installer</a> &nbsp; <a href="docs/FONCTIONS.md">Fonctions</a> &nbsp; <a href="docs/METHODE.md">Méthode</a> &nbsp; <a href="docs/CONNEXIONS.md">Données</a> &nbsp; <a href="CONTRIBUTING.md">Contribuer</a> &nbsp; <a href="README.en.md">English</a></p>
</div>

<img src="docs/images/backtest.jpg" alt="L'écran de backtest">

Des terminaux de trading se vendent plusieurs milliers d'euros. Celui-ci est gratuit, son code est ouvert, et tu peux vérifier chaque calcul. Pas de compte à créer, pas de version payante, pas de serveur qui garde tes stratégies.

## Installer

```powershell
# Windows, PowerShell
irm https://github.com/open-quant-terminal/terminal-open-source/releases/latest/download/install.ps1 | iex
```

```bash
# Mac, Linux
curl -fsSL https://github.com/open-quant-terminal/terminal-open-source/releases/latest/download/install.sh | sh
```

Rien à préparer avant : ni Python, ni git, ni mot de passe administrateur. Compte environ 700 Mo. Le terminal s'ouvre dans ton navigateur et télécharge ses premiers marchés gratuits.

Mise à jour, désinstallation et installation depuis le code : [docs/INSTALLATION.md](docs/INSTALLATION.md).

## Ce que tu peux faire

| | |
|---|---|
| **Créer une stratégie** | Par une phrase, avec des menus ou en assemblant des indicateurs. Plus de 2800 indicateurs et figures, 1000 stratégies d'exemple. |
| **La tester** | Frais, glissement, stops et objectifs. 30% de l'historique reste caché, tu l'ouvres une seule fois à la fin. |
| **Savoir si elle tient** | Douze épreuves, Monte-Carlo, régimes de marché, 13 moteurs d'optimisation, walk-forward. |
| **Viser une prop firm** | 404 comptes de 24 firmes avec leurs règles. Le terminal cherche des stratégies et mesure leur réussite sur des jours jamais vus. |
| **Suivre les marchés** | Graphiques, macro officielle, saisonnalité, order flow, options, corrélations. |
| **La faire tourner** | Argent fictif en direct, compte de démonstration Alpaca ou OANDA, alertes Telegram et Discord. |
| **L'emporter** | Export en Python, Pine Script, MQL5 et NinjaScript. |
| **Brancher tes données** | 117 marchés sans compte, 77 plateformes crypto, brokers, fournisseurs de données, fichiers CSV. |
| **Travailler avec une IA** | Claude, Codex ou un modèle local peut lire ton écran et lancer des tests. C'est en option. |

La liste complète est dans [docs/FONCTIONS.md](docs/FONCTIONS.md).

<table>
  <tr>
    <td width="50%"><img src="docs/images/verdict.jpg" alt="Le verdict"><br><b>Le verdict</b><br>Douze épreuves, avec des règles écrites avant le test.</td>
    <td width="50%"><img src="docs/images/prop.jpg" alt="La prop firm"><br><b>La prop firm</b><br>Des milliers de comptes simulés, jour par jour.</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/images/macro.jpg" alt="La macro"><br><b>La macro</b><br>Taux, inflation, emploi et liquidité, aux sources officielles.</td>
    <td width="50%"><img src="docs/images/trades.jpg" alt="Trade par trade"><br><b>Trade par trade</b><br>Où le stop est trop large, où le gain a été rendu.</td>
  </tr>
</table>

<sub>Captures faites avec une stratégie d'exemple. Résultats simulés sur le passé, ils ne disent rien des résultats futurs.</sub>

## Ouvert, pour de vrai

- **Licence MIT.** Tu peux lire le code, le modifier, le partager et l'utiliser dans tes projets.
- **Tout tourne chez toi.** Tes stratégies, ton journal et tes réglages sont des fichiers sur ton ordinateur. Aucune mesure d'audience, aucun compte.
- **Aucune fonction bloquée.** Il n'existe pas de version payante.
- **Une amélioration profite à tous.** Tu la proposes, elle est relue, puis elle arrive chez tout le monde par le bouton de mise à jour.

## Un backtest qui évite de te mentir

Une décision prise à la clôture s'exécute à l'ouverture suivante. Si le stop et l'objectif tombent dans la même bougie, le stop compte en premier. Les frais du marché testé (spread, glissement, commission, nuits) sont comptés d'office, et le backtest montre la courbe brute et la courbe nette. Un second moteur, écrit à part, doit retrouver les mêmes trades.

Les stratégies fournies n'ont pas d'avantage démontré : ce sont des bases de travail. Les règles et les limites connues sont dans [docs/METHODE.md](docs/METHODE.md).

## Tes clés et tes ordres

- Tes clés restent dans un fichier que seule ta session peut lire. Elles partent uniquement vers le service auquel elles appartiennent.
- Le terminal n'est accessible que depuis ton ordinateur. Les autres sites et les autres machines sont refusés.
- Aucun ordre ne peut partir sur un compte réel. Les comptes de démonstration sont éteints au départ.

Une faille à signaler : [SECURITY.md](SECURITY.md).

## Contribuer

Un bug, une idée, un indicateur manquant : ouvre une issue. Pour proposer du code, [CONTRIBUTING.md](CONTRIBUTING.md) explique les étapes. La suite prévue est dans [docs/ROADMAP.md](docs/ROADMAP.md).

## Avertissement

Outil éducatif, pas un conseil en investissement. Le trading comporte un risque de perte en capital. Les résultats passés ou simulés ne garantissent rien.

Licence [MIT](LICENSE). Projets utilisés et leurs licences : [THIRD_PARTY.md](THIRD_PARTY.md).
