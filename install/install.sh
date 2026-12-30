#!/bin/sh
# Installs Terminal Open Source on macOS or Linux. Nothing is needed before: no Python, no git, no administrator password.
#   curl -fsSL https://github.com/@REPO@/releases/latest/download/install.sh | sh
# Everything goes in ~/TerminalOpenSource. The user's work goes in ~/.terminal-open-source and is never touched here.
set -eu
main() {
  FILES=${OPENTERMINAL_FILES:-https://github.com/@REPO@/releases/latest/download}
  APP=${OPENTERMINAL_APP:-$HOME/TerminalOpenSource}
  TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
  get() { curl -fsSL --retry 3 "$FILES/$1" -o "$TMP/$1"; }
  say() { printf '\n%s\n' "$1"; }

  say "1/4  Préparation"
  mkdir -p "$APP/bin" "$APP/versions"
  get VERSION; get SHA256SUMS
  V=$(tr -d '[:space:]' < "$TMP/VERSION")
  case $V in *[!0-9.]*|"") echo "Version illisible, réessaie plus tard."; exit 1;; esac
  if [ ! -x "$APP/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$APP/bin" UV_NO_MODIFY_PATH=1 INSTALLER_NO_MODIFY_PATH=1 sh >/dev/null 2>&1
  fi

  say "2/4  Téléchargement de la version $V"
  W=terminal_open_source-$V-py3-none-any.whl
  for f in "$W" requirements.lock start.sh; do
    get "$f"
    want=$(awk -v f="$f" '$2==f {print $1}' "$TMP/SHA256SUMS")
    if command -v sha256sum >/dev/null; then got=$(sha256sum "$TMP/$f" | cut -d' ' -f1); else got=$(shasum -a 256 "$TMP/$f" | cut -d' ' -f1); fi
    if [ -z "$want" ] || [ "$want" != "$got" ]; then echo "Le fichier $f reçu n'est pas celui qui a été publié. Rien n'a été installé."; exit 1; fi
  done

  say "3/4  Installation (une à trois minutes)"
  export UV_PYTHON_INSTALL_DIR="$APP/python" UV_CACHE_DIR="$APP/cache"
  rm -rf "$APP/versions/$V"
  "$APP/bin/uv" venv --quiet --python 3.12 --managed-python "$APP/versions/$V"
  "$APP/bin/uv" pip install --quiet --python "$APP/versions/$V/bin/python" --constraint "$TMP/requirements.lock" "$TMP/$W"
  mkdir "$TMP/home"
  OPENTERMINAL_HOME="$TMP/home" "$APP/versions/$V/bin/python" -m openterminal --check
  cp "$TMP/start.sh" "$APP/start.sh"; chmod +x "$APP/start.sh"
  printf '%s' "$V" > "$APP/current.txt"

  say "4/4  Raccourci"
  if [ "$(uname)" = Darwin ]; then
    D="${OPENTERMINAL_DESKTOP:-$HOME/Desktop}/Terminal Open Source.command"
    printf '#!/bin/sh\nexec "%s/start.sh"\n' "$APP" > "$D"; chmod +x "$D"
  else
    mkdir -p "$HOME/.local/share/applications"
    D="$HOME/.local/share/applications/terminal-open-source.desktop"
    printf '[Desktop Entry]\nType=Application\nName=Terminal Open Source\nExec="%s/start.sh"\nTerminal=true\nCategories=Office;Finance;\n' "$APP" > "$D"
  fi
  say "C'est installé. Pour l'ouvrir : le raccourci « Terminal Open Source »."
  echo "$D"
  if [ -z "${OPENTERMINAL_NO_START:-}" ]; then exec "$APP/start.sh"; fi
}
main
