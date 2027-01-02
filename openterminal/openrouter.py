"""OpenRouter: one free account opens many models. The user signs in on its site and comes back with a key of their own; no password goes through here.

Nothing is sent to it until the user has connected it, and then only what they ask the assistant to read.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import threading
import time
from urllib.parse import urlencode

import httpx

from .connectors import set_key

SITE = "https://openrouter.ai"
URL = f"{SITE}/api/v1"
KEY = "OPENROUTER_API_KEY"
# What reads a script best comes first. The list of the day decides: a name that is gone is skipped, a new one goes after.
FREE = ("z-ai/glm", "deepseek/", "qwen/", "moonshotai/", "nvidia/nemotron-3-ultra", "nvidia/nemotron-3.5-super", "prime-intellect/", "particle-ai/", "google/gemma-4-31b", "google/gemma")
CHEAP = ("deepseek/", "qwen/", "moonshotai/", "z-ai/")
MOST = 1.5   # dollars per million words read, for the short list of cheap models
_lock = threading.Lock()
_waiting: dict[str, tuple[str, float]] = {}
_list: tuple[float, list[dict]] = (0.0, [])


def login(port: int) -> str:
    """The page where the user accepts. The secret stays here: the code that comes back is worth nothing without it."""
    state, secret = secrets.token_urlsafe(24), secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(secret.encode()).digest()).rstrip(b"=").decode()
    with _lock:
        for k in [k for k, (_, at) in _waiting.items() if time.time() - at > 600]:
            _waiting.pop(k)
        _waiting[state] = secret, time.time()
    return f"{SITE}/auth?" + urlencode({"callback_url": f"http://localhost:{port}/api/ai/openrouter/back", "code_challenge": challenge, "code_challenge_method": "S256", "state": state,
                                        "key_label": "Terminal Open Source"})


def expected(state: str) -> bool:
    with _lock:
        return any(hmac.compare_digest(k.encode(), state.encode()) and time.time() - at < 600 for k, (_, at) in _waiting.items())


def finish(code: str, state: str) -> None:
    with _lock:
        secret, at = _waiting.pop(state, ("", 0.0))
    if not secret or time.time() - at > 600:
        raise ValueError("this connection has expired: start it again from the terminal")
    try:
        r = httpx.Client(timeout=20).post(f"{URL}/auth/keys", json={"code": code, "code_verifier": secret, "code_challenge_method": "S256"})
        key = r.json().get("key") if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError, AttributeError):
        key = None
    if not isinstance(key, str) or not key:
        raise ValueError("OpenRouter did not give the key: start again from the terminal")
    set_key(KEY, key)


def _price(m: dict, k: str) -> float:
    try:
        return float(m["pricing"][k]) * 1e6
    except (KeyError, TypeError, ValueError):
        return float("nan")


def models(force: bool = False) -> list[dict]:
    """[{id, label, free, read, write}], the free ones first, then a few that cost next to nothing. Kept one hour."""
    global _list
    if _list[1] and not force and time.time() - _list[0] < 3600:
        return _list[1]
    try:
        r = httpx.Client(timeout=8).get(f"{URL}/models")
        r.raise_for_status()
        rows = r.json()["data"]
    except (httpx.HTTPError, ValueError, KeyError):
        return _list[1]
    talk = [m for m in rows if (m.get("architecture") or {}).get("output_modalities") == ["text"] and not m["id"].startswith("~") and (m.get("context_length") or 0) >= 32000]

    def rank(m, order):
        return next((i for i, p in enumerate(order) if m["id"].startswith(p)), len(order)), -(m.get("created") or 0)

    def row(m, free):
        return {"id": m["id"], "label": str(m.get("name") or m["id"]).split(": ")[-1].replace(" (free)", "")[:60], "free": free, "read": _price(m, "prompt"), "write": _price(m, "completion")}
    free = sorted((m for m in talk if m["id"].endswith(":free")), key=lambda m: rank(m, FREE))
    cheap = []
    for p in CHEAP:
        mine = [m for m in talk if m["id"].startswith(p) and ":" not in m["id"] and 0 < _price(m, "prompt") <= MOST]
        cheap += sorted(mine, key=lambda m: -(m.get("created") or 0))[:3]
    if free or cheap:
        _list = time.time(), [*(row(m, True) for m in free), *(row(m, False) for m in cheap)]
    return _list[1]


def chain(model: str) -> list[str]:
    """What to try, in order. A free model is often busy: the next one answers. A paid one is never chosen in the place of the user."""
    free = [m["id"] for m in models() if m["free"]]
    if model and not model.endswith(":free"):
        return [model]
    return list(dict.fromkeys([*([model] if model else []), *free[:5], "openrouter/free"]))
