#!/bin/sh
# Starts the version named in current.txt. Closing this window stops the terminal.
cd "$(dirname "$0")" || exit 1
OPENTERMINAL_APP=$PWD; export OPENTERMINAL_APP
again=""
echo "Terminal Open Source est ouvert dans ton navigateur. Garde cette fenêtre ouverte, ferme-la pour l'arrêter."
while :; do
  "versions/$(cat current.txt)/bin/python" -m openterminal $again "$@"
  code=$?
  if [ $code -eq 75 ]; then again="--no-browser"; continue; fi
  if [ $code -ne 0 ] && [ -f pending.txt ] && [ -f previous.txt ]; then
    echo "La nouvelle version n'a pas démarré. Retour à la version $(cat previous.txt)."
    rm -f pending.txt; cp previous.txt current.txt; continue
  fi
  exit $code
done
