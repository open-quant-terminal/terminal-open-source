# Proposer une amélioration

Tout le monde peut lire le code, le modifier chez soi et proposer un changement. Personne ne peut changer la version des autres sans l'accord de la personne qui tient le projet.

1. Sur GitHub, clique sur **Fork** : tu obtiens ta propre copie.
2. Modifie-la, puis vérifie qu'elle passe les contrôles :
   ```bash
   .venv/bin/ruff check openterminal tests scripts
   .venv/bin/python scripts/leak_guard.py --all
   .venv/bin/python -m pytest -q
   ```
   Si tu touches à l'interface : `cd ui && npm ci && npm run build`.
3. Ouvre une **pull request** avec une phrase sur ce que ça change et pourquoi. Les contrôles tournent tout seuls sur Windows, Mac et Linux.
4. Le changement est relu, puis accepté ou non. Il arrive chez tout le monde à la version suivante, par le bouton de mise à jour.

Une idée ou un bug sans code : ouvre une **issue**.

## Règles du projet

- Un indicateur nouveau vient avec sa formule en mots et une seconde version écrite à part. Les tests comparent les deux et vérifient qu'aucune valeur ne lit une bougie future.
- Aucune clé, aucun compte, aucune donnée de marché dans le code.
- Un fichier de l'utilisateur qui change de forme : augmente `FORMAT` dans `openterminal/update.py` et ajoute la conversion dans `MIGRATIONS`.

## Sortir une version (pour la personne qui tient le projet)

1. Monte le numéro dans `pyproject.toml` et `openterminal/__init__.py`, le même dans les deux.
2. Pousse l'étiquette `v` suivie du numéro : `git tag v0.2.0 && git push origin v0.2.0`.
3. GitHub fabrique les fichiers, les installe sur Windows, Mac et Linux, puis prépare un brouillon. Relis-le et clique sur **Publish** : les terminaux installés le voient dans la journée.
