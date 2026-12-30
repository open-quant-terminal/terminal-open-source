"""Blocks a commit that contains private names, home paths, secrets or data files.

Scans the staged content (what would really be published), or every tracked file
with --all. Private words live outside the repository, one per line, in the file
named by LEAK_GUARD_WORDS (default ~/.config/terminal-open-source/private-words.txt),
so that the list itself is never published.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

WORDS_FILE = Path(os.environ.get(
    "LEAK_GUARD_WORDS", Path.home() / ".config/terminal-open-source/private-words.txt"))
PATTERNS = {
    "home path": re.compile(r"(/Users/|/home/|C:\\Users\\)(?!runner\b)[A-Za-z0-9._-]+"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "token": re.compile(r"\b(sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|xox[abp]-[\w-]{10,})"),
    "hardcoded secret": re.compile(
        r"(?i)(api[_-]?key|secret|token|password)[\"']?\s*[:=]\s*[\"'][A-Za-z0-9_\-/+]{16,}[\"']"),
}
FORBIDDEN_FILES = re.compile(r"(?i)(^|/)\.env($|\.(?!example$))|\.(parquet|sqlite3?|db|pem|key|csv|ex5|set|pine)$")
MAX_BYTES = 1_000_000


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def scan(name: str, content: bytes, words: list[str]) -> list[str]:
    problems = []
    if FORBIDDEN_FILES.search(name):
        problems.append(f"{name}: file type not allowed")
    if len(content) > MAX_BYTES:
        problems.append(f"{name}: larger than {MAX_BYTES} bytes")
    text = content.decode("utf-8", "ignore")
    low = (name + "\n" + text).lower()
    for i, w in enumerate(words, 1):
        if w in low:
            problems.append(f"{name}: private word #{i}")
    for label, pattern in PATTERNS.items():
        m = pattern.search(text)
        if m:
            problems.append(f"{name}:{text[:m.start()].count(chr(10)) + 1}: {label}")
    return problems


def main() -> int:
    everything = "--all" in sys.argv
    words = []
    if WORDS_FILE.exists():
        words = [w.strip().lower() for w in WORDS_FILE.read_text().splitlines() if w.strip()]
    elif not os.environ.get("CI"):
        print(f"leak guard: {WORDS_FILE} is missing, private words are not checked", file=sys.stderr)
    cmd = ["ls-files", "-z"] if everything else ["diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"]
    names = [n for n in git(*cmd).decode().split("\0") if n]
    problems = [p for n in names for p in scan(n, git("show", f":{n}"), words)]
    for p in problems:
        print("BLOCKED", p, file=sys.stderr)
    print(f"leak guard: {len(names)} files, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
