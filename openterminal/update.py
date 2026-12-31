"""New versions, installed beside the old one. Nothing of the user is touched: the work lives in the data folder, the program in another.

    ~/TerminalOpenSource/            made by install/install.sh or install.ps1
        bin/uv                       fetches Python and the libraries
        versions/0.2.0/              one folder per version
        current.txt                  the version to start
        previous.txt, pending.txt    the one before, and "not proven yet": the starter goes back if the new one does not start
    ~/.terminal-open-source/         the user's work, see data.home()
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

import httpx

from . import REPO, __version__, data

FORMAT = 1                                          # how the files of the user are written
MIGRATIONS: dict[int, Callable[[Path], None]] = {}  # from this format to the next one
HEAVY = {"datasets", "cache", "macro", "backups"}   # can be downloaded again, or already a copy
RESTART = 75                                        # exit code that asks the starter for another turn
DAY = 86_400
_lock = threading.Lock()


def number(version: str) -> tuple[int, ...]:
    if not re.fullmatch(r"\d{1,4}\.\d{1,4}\.\d{1,4}", version):
        raise ValueError(f"unknown version: {version[:40]!r}")
    return tuple(map(int, version.split(".")))


def folder() -> Path | None:
    """Where the installer put the program, None when it runs from the source code."""
    root = Path(sys.prefix).resolve().parent.parent
    return root if Path(sys.prefix).resolve().parent.name == "versions" and (root / "current.txt").exists() else None


def base() -> str:
    """Address of the files of the latest release, empty while the project has none."""
    return os.environ.get("OPENTERMINAL_FILES") or (f"https://github.com/{REPO}/releases/latest/download" if REPO else "")


def _get(name: str, limit: int = 200_000_000) -> bytes:
    url = f"{base()}/{name}"
    if url.startswith("file://"):
        return Path(url[7:]).read_bytes()
    if not url.startswith("https://"):
        raise ValueError("updates only come over https")
    out = bytearray()
    with httpx.stream("GET", url, follow_redirects=True, timeout=30) as r:
        r.raise_for_status()
        for part in r.iter_bytes():
            out += part
            if len(out) > limit:
                raise ValueError(f"{name}: file too large")
    return bytes(out)


# ---------------------------------------------------------------- the user's files

def backup(why: str) -> Path:
    """Copy of the user's work, without the prices (they can be downloaded again) nor the keys (a secret has one place only). The last ten are kept."""
    home = data.home()
    out = home / "backups"
    out.mkdir(exist_ok=True)
    path = out / f"{time.strftime('%Y%m%d-%H%M%S')}-{re.sub(r'[^a-z0-9.]+', '-', why.lower())}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(home.rglob("*")):
            part = f.relative_to(home)
            if f.is_file() and part.parts[0] not in HEAVY and part.stem != "keys":
                z.write(f, part.as_posix())
    for old in sorted(out.glob("*.zip"))[:-10]:
        old.unlink()
    return path


def open_home() -> None:
    """Brings the user's files to the format of this version, after a copy. Refuses files written by a newer version instead of damaging them."""
    path = data.home() / "format.json"
    now = json.loads(path.read_text())["format"] if path.exists() else 1
    if now > FORMAT:
        raise SystemExit("Tes données viennent d'une version plus récente du terminal. Installe la dernière version pour les ouvrir, rien n'a été modifié.")
    if now < FORMAT:
        backup(f"format-{now}")
        for step in range(now, FORMAT):
            MIGRATIONS[step](data.home())
    if now != FORMAT or not path.exists():
        path.write_text(json.dumps({"format": FORMAT}))


# ---------------------------------------------------------------- the program

def check(force: bool = False) -> dict:
    """What is installed and what exists. Asks the network once a day at most."""
    home = folder()
    out = {"current": __version__, "latest": None, "notes": "", "available": False, "mode": "app" if home else "source", "error": None}
    if not base() or os.environ.get("OPENTERMINAL_NO_UPDATE"):
        return out | {"mode": "off"}
    memory = data.home() / "cache" / "update.json"
    try:
        kept = json.loads(memory.read_text())
    except (OSError, ValueError):
        kept = {}
    if force or not 0 <= time.time() - kept.get("at", 0) < DAY:
        try:
            latest = _get("VERSION", 100).decode().strip()
            number(latest)
            kept = {"at": time.time(), "latest": latest, "notes": _get("NOTES.md", 100_000).decode()[:6000]}
            memory.parent.mkdir(exist_ok=True)
            memory.write_text(json.dumps(kept))
        except (OSError, ValueError, httpx.HTTPError) as e:
            return out | {"error": str(e)[:200]}
    return out | {"latest": kept["latest"], "notes": kept["notes"], "available": number(kept["latest"]) > number(__version__)}


def _run(*command: str | Path, **env: str) -> None:
    r = subprocess.run([str(c) for c in command], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800, env={**os.environ, **env}, check=False)
    if r.returncode:
        raise RuntimeError((r.stderr or r.stdout).strip()[-600:])


def python_of(version: Path) -> Path:
    return version / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def install(tell: Callable[..., None] = lambda *a, **k: None) -> dict:
    """Prepares the new version beside this one, tries it, then points the starter at it. Until the last line, nothing has changed."""
    home = folder()
    if not home:
        raise ValueError("this terminal runs from its source code: update it with git pull")
    if not _lock.acquire(blocking=False):
        raise ValueError("an update is already running")
    try:
        new = check(force=True)
        if new["error"]:
            raise ValueError(new["error"])
        if not new["available"]:
            raise ValueError("this is already the latest version")
        version = new["latest"]
        tell(5, "backup")
        saved = backup(f"avant-{version}")
        tell(15, "download")
        sums = dict(reversed(line.split()) for line in _get("SHA256SUMS", 10_000).decode().splitlines() if line.strip())
        wheel, lock = f"terminal_open_source-{version}-py3-none-any.whl", "requirements.lock"
        files = home / "download"
        shutil.rmtree(files, ignore_errors=True)
        files.mkdir()
        for name in (wheel, lock):
            body = _get(name)
            if hashlib.sha256(body).hexdigest() != sums.get(name):
                raise ValueError(f"{name}: the file received is not the one published")
            (files / name).write_bytes(body)
        tell(35, "install")
        place = home / "versions" / version
        shutil.rmtree(place, ignore_errors=True)  # left by an attempt that failed
        env = {"UV_PYTHON_INSTALL_DIR": str(home / "python"), "UV_CACHE_DIR": str(home / "cache"), "VIRTUAL_ENV": ""}
        uv = home / "bin" / ("uv.exe" if os.name == "nt" else "uv")
        try:
            _run(uv, "venv", "--python", "3.12", "--managed-python", place, **env)
            _run(uv, "pip", "install", "--python", python_of(place), "--constraint", files / lock, files / wheel, **env)
            tell(85, "try")
            trial = files / "home"
            trial.mkdir()
            _run(python_of(place), "-m", "openterminal", "--check", OPENTERMINAL_HOME=str(trial))
        except Exception:
            shutil.rmtree(place, ignore_errors=True)
            raise
        (home / "previous.txt").write_text(__version__)
        (home / "pending.txt").write_text(version)
        turn = home / "current.new"
        turn.write_text(version)
        turn.replace(home / "current.txt")
        shutil.rmtree(files, ignore_errors=True)
        return {"version": version, "backup": saved.name}
    finally:
        _lock.release()


def started() -> None:
    """This version answers: it is proven. Older ones go, except the one before."""
    home = folder()
    if not home or not (home / "pending.txt").exists():
        return
    (home / "pending.txt").unlink()
    keep = {__version__, (home / "previous.txt").read_text().strip() if (home / "previous.txt").exists() else ""}
    for v in (home / "versions").iterdir():
        if re.fullmatch(r"\d+\.\d+\.\d+", v.name) and v.name not in keep:
            shutil.rmtree(v, ignore_errors=True)
