"""Builds the files of a release in dist/release: what install.sh, install.ps1 and the update button download.

    python scripts/release.py --repo owner/name        (the interface must be built first: npm run build in ui/)
Needs uv. Works on a copy: the source keeps an empty REPO, so a copy of the code never looks for updates.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--version", help="the tag of the release, checked against the code")
    p.add_argument("--notes", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "dist" / "release")
    a = p.parse_args()
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", a.repo):
        p.error("--repo owner/name")
    version = re.search(r'^version = "(.+)"', (ROOT / "pyproject.toml").read_text(encoding="utf8"), re.M)[1]
    said = re.search(r'^__version__ = "(.+)"', (ROOT / "openterminal/__init__.py").read_text(encoding="utf8"), re.M)[1]
    if version != said or a.version and a.version.removeprefix("v") != version:
        p.error(f"the versions differ: pyproject {version}, code {said}, tag {a.version}")
    if not (ROOT / "openterminal/static/index.html").exists():
        p.error("build the interface first: npm run build in ui/")
    shutil.rmtree(a.out, ignore_errors=True)
    a.out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as t:
        copy = Path(t) / "src"
        copy.mkdir()
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copy(ROOT / name, copy)
        shutil.copytree(ROOT / "openterminal", copy / "openterminal", ignore=shutil.ignore_patterns("__pycache__"))
        init = copy / "openterminal/__init__.py"
        init.write_text(init.read_text(encoding="utf8").replace('REPO = ""', f'REPO = "{a.repo}"'), encoding="utf8")
        subprocess.run(["uv", "build", "--wheel", "--out-dir", str(a.out), str(copy)], check=True)
        # Libraries at least 45 days old: Windows 11 refuses compiled files it has never seen.
        old, now = (f"{datetime.now(UTC) - timedelta(days=n):%Y-%m-%dT00:00:00Z}" for n in (45, -1))
        # Two follow the sites they read and stay fresh. TA-Lib: 0.8.4 brought indicators we need, and runs on a PC with that protection.
        dates = {"yfinance": now, "ccxt": now, "ta-lib": max(old, "2026-12-06T00:00:00Z")}
        fresh = [x for name, day in dates.items() for x in ("--exclude-newer-package", f"{name}={day}")]
        lock = ["--exclude-newer", old, *fresh, "--universal", "--python-version", "3.12", "--no-header", "--no-annotate", "-o", str(a.out / "requirements.lock")]
        subprocess.run(["uv", "pip", "compile", "--quiet", *lock, str(copy / "pyproject.toml")], check=True)
    for f in (ROOT / "install").iterdir():
        body = f.read_bytes().replace(b"\r\n", b"\n").replace(b"@REPO@", a.repo.encode())
        (a.out / f.name).write_bytes(body.replace(b"\n", b"\r\n") if f.suffix == ".cmd" else body)  # cmd.exe loses its labels in a file without \\r
    (a.out / "NOTES.md").write_text(a.notes.read_text(encoding="utf8") if a.notes else f"Version {version}\n", encoding="utf8")
    (a.out / "VERSION").write_text(version)
    (a.out / ".gitignore").unlink(missing_ok=True)
    files = sorted(f for f in a.out.iterdir() if f.is_file())
    (a.out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n" for f in files), newline="\n")
    print(*(f.name for f in files), sep="\n")


if __name__ == "__main__":
    main()
