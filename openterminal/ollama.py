"""Ollama: a model on the computer of the user. Nothing leaves it, and it is free."""
from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import sys
from pathlib import Path

import httpx

URL = "http://127.0.0.1:11434"
# memory of the computer from which a model is comfortable, name, size to download. Sizes read on the Ollama library.
ADVISED = ((30, "qwen3.6:35b", 22.6), (12, "qwen3.5:9b", 6.6), (0, "qwen3.5:4b", 3.3))


def memory() -> float:
    """Memory of this computer, in GB. 0 when it cannot be read."""
    try:
        if sys.platform == "win32":
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *((k, ctypes.c_ulonglong) for k in ("total", "free", "a", "b", "c", "d", "e"))]
            s = Status()
            s.length = ctypes.sizeof(s)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return s.total / 2**30
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (OSError, ValueError, AttributeError):
        return 0.0


def program() -> bool:
    places = [Path("/usr/local/bin/ollama"), Path("/opt/homebrew/bin/ollama"), Path("/Applications/Ollama.app"), Path(os.environ.get("LOCALAPPDATA", "/none")) / "Programs/Ollama/ollama.exe"]
    return shutil.which("ollama") is not None or any(p.exists() for p in places)


def installed() -> list[str] | None:
    """Models ready to use, the most capable first. None when Ollama does not answer."""
    try:
        r = httpx.Client(timeout=3).get(f"{URL}/api/tags")
        r.raise_for_status()
        rows = [m for m in r.json()["models"] if "embed" not in m["name"] and "completion" in (m.get("capabilities") or ["completion"])]
        return [m["name"] for m in sorted(rows, key=lambda m: -m.get("size", 0))]
    except (httpx.HTTPError, ValueError, KeyError):
        return None


def status() -> dict:
    have, gb = installed(), memory()
    free = shutil.disk_usage(Path.home()).free / 1e9
    name, size = next((n, s) for least, n, s in ADVISED if gb >= least)
    return {"program": have is not None or program(), "running": have is not None, "models": have or [], "memory": round(gb), "advised": name, "size": size, "room": free > size + 5,
            "choices": [{"id": n, "size": s, "fits": gb >= least} for least, n, s in reversed(ADVISED)]}


def pull(name: str, tell) -> dict:
    """Downloads a model through Ollama. `tell(percent)` raises when the user stops it."""
    if not re.fullmatch(r"[\w./-]{1,80}(:[\w.-]{1,60})?", name):
        raise ValueError("unknown model name")
    try:
        with httpx.Client(timeout=httpx.Timeout(600, connect=5)).stream("POST", f"{URL}/api/pull", json={"model": name}) as r:
            if r.status_code >= 400:
                raise ValueError(f"Ollama answered {r.status_code}")
            parts: dict[str, tuple[int, int]] = {}
            for line in r.iter_lines():
                x = json.loads(line) if line.strip() else {}
                if x.get("error"):
                    raise ValueError(f"Ollama: {str(x['error'])[:200]}")
                if x.get("total"):
                    parts[x.get("digest", "")] = x.get("completed", 0), x["total"]
                done, total = (sum(p[i] for p in parts.values()) for i in (0, 1))
                tell(round(100 * done / total) if total else 0)
    except httpx.HTTPError:
        raise ValueError("Ollama cannot be reached: open it, then try again") from None
    return {"model": name}


def chat(messages: list[dict], model: str) -> str:
    """Its own route, not the compatible one: that one cuts a long request without a word."""
    room = min(32768, max(8192, 4096 * (1 + (sum(len(m["content"]) for m in messages) // 3 + 4096) // 4096)))
    body = {"model": model, "messages": messages, "stream": False, "format": "json", "think": False, "options": {"temperature": 0, "num_ctx": room, "num_predict": 4096}}
    r = httpx.Client(timeout=httpx.Timeout(900, connect=5)).post(f"{URL}/api/chat", json=body)
    if r.status_code == 400 and "think" in r.text:
        r = httpx.Client(timeout=httpx.Timeout(900, connect=5)).post(f"{URL}/api/chat", json={k: v for k, v in body.items() if k != "think"})
    if r.status_code >= 400:
        raise ValueError(f"Ollama answered {r.status_code}: {r.text[:200]}")
    return r.json()["message"]["content"] or ""
