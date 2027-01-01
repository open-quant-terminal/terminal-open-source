# Installer, mettre à jour, modifier

[← Retour à l'accueil du projet](../README.md)

## Installer

Il ne faut rien avoir avant : ni Python, ni git, ni intelligence artificielle, ni mot de passe administrateur. Compte environ 700 Mo.

**Windows** : ouvre le menu Démarrer, tape `PowerShell`, ouvre-le, colle cette ligne et valide.

```powershell
irm https://github.com/open-quant-terminal/terminal-open-source/releases/latest/download/install.ps1 | iex
```

**Mac et Linux** : ouvre l'application Terminal, colle cette ligne et valide.

```bash
curl -fsSL https://github.com/open-quant-terminal/terminal-open-source/releases/latest/download/install.sh | sh
```

Le terminal s'ouvre tout seul dans ton navigateur. Les fois suivantes, double-clique sur « Terminal Open Source » sur ton bureau (dans le menu des applications sous Linux). Pour l'arrêter, ferme sa fenêtre noire.

## Mettre à jour

1. Ouvre ton terminal et regarde tout en bas à droite. Le numéro de version est un bouton. Il affiche « Version … disponible » quand une nouvelle version existe.
2. Clique dessus, puis sur « Mettre à jour ». Si ce bouton n'est pas là, clique d'abord sur « Chercher une mise à jour », car le terminal ne regarde tout seul qu'une fois par jour.
3. Laisse-le travailler quelques minutes, puis clique sur « Redémarrer sur la nouvelle version ».

Si le terminal ne revient pas au bout d'une minute, ferme sa fenêtre et rouvre-le depuis ton bureau. En dernier recours, recolle la ligne d'installation de ton système. Elle installe la dernière version et garde ton travail.

Si tu utilises le code du projet, lance `git pull` dans son dossier, puis rouvre le terminal.

Tu ne perds rien :

- ton travail (stratégies, journal, réglages, données, clés) est dans le dossier `.terminal-open-source` de ta session, le programme dans `TerminalOpenSource`. Une mise à jour ne touche que le second ;
- une copie de ton travail est faite avant, dans `.terminal-open-source/backups`, sans les clés ni les prix ;
- la nouvelle version est essayée avant de remplacer l'ancienne. Si elle ne démarre pas, l'ancienne revient toute seule.

Le terminal regarde une fois par jour sur GitHub s'il existe une nouvelle version. Il n'envoie rien. `OPENTERMINAL_NO_UPDATE=1` coupe cette vérification.

Pour désinstaller, supprime le dossier `TerminalOpenSource` et le raccourci. Supprime aussi `.terminal-open-source` si tu veux effacer ton travail.

## Windows bloque un fichier

Windows 11 peut afficher « Une stratégie de contrôle d'application a bloqué ce fichier ». Sa protection refuse les fichiers trop récents pour être connus de Microsoft. Ne la désactive pas. Installe la dernière version du terminal, qui utilise des bibliothèques plus anciennes.

Avec une copie prise par `git clone`, dans le dossier du terminal :

```powershell
git pull
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m openterminal
```

Si Claude ou Codex était déjà branché, retire l'ancienne connexion, puis copie la nouvelle commande dans l'écran Assistant IA. Pour Claude Code :

```powershell
claude mcp remove terminal-open-source -s user
```

Si le blocage continue, envoie le message affiché sur le Discord.

## Modifier le code

Il faut Python 3.11 ou plus, et git.

```bash
git clone https://github.com/open-quant-terminal/terminal-open-source.git terminal-open-source
cd terminal-open-source
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m openterminal
```

Sous Windows, dans PowerShell :

```powershell
git clone https://github.com/open-quant-terminal/terminal-open-source.git terminal-open-source
cd terminal-open-source
py -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m openterminal
```

Une version prise ainsi se met à jour avec `git pull`, qui garde tes modifications. [CONTRIBUTING.md](../CONTRIBUTING.md) explique comment proposer une amélioration à tout le monde.

En option, un cœur en Rust accélère l'ouverture des séries et la lecture des fichiers. Sans lui, tout marche avec les mêmes résultats. Il faut [Rust](https://rustup.rs) 1.89 ou plus, puis une commande :

```bash
.venv/bin/pip install ./native
```

`scripts/bench_loading.py` mesure la différence sur ton ordinateur.

Au premier lancement, le terminal télécharge tout seul les marchés gratuits de sa bibliothèque : Binance, Coinbase, Hyperliquid, Yahoo Finance et Dukascopy, sans compte ni clé. Les premiers arrivent en quelques secondes, tu peux lancer un backtest tout de suite. Dukascopy est le plus lent. Un terminal fermé en route reprend au lancement suivant. Les prix vont de chaque source à ton ordinateur, aucun n'est dans ce dépôt, et les conditions de chaque source s'appliquent. Pour ne rien télécharger : `openterminal --no-download`.

Le terminal s'ouvre sur http://127.0.0.1:8765. Il n'est accessible que depuis ton ordinateur.
