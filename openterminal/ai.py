"""Creates a strategy with the assistant the user already has: Claude Code, Codex, a local model, or an API.

The assistant only writes JSON. That JSON goes through strategy.validate and nothing it sends is ever executed.
Its tools are turned off and it runs in an empty folder.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import threading
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from . import sentence
from .aliases import WORDS
from .common import get_key, has_key
from .data import TIMEFRAMES, home, swap
from .indicators import CATALOG, PACKS
from .markets import MARKETS
from .strategy import spec_id, validate

LOCAL = {"ollama": "http://127.0.0.1:11434/v1", "lmstudio": "http://127.0.0.1:1234/v1"}
LABELS = {"builtin": "Moteur intégré", "claude": "Claude Code", "codex": "Codex", "ollama": "Ollama", "lmstudio": "LM Studio", "anthropic": "API Claude", "custom": "Autre IA"}
CLAUDE = "claude-opus-5-6"
USUAL = """SMA EMA WMA HMA KAMA VWMA MACD RSI STOCH STOCHRSI BBANDS KELTNER DONCHIAN ICHIMOKU SUPERTREND SAR ADX CCI WILLR MFI OBV VWAP AROON TRIX ROC MOM ZSCORE ATR PREVDAY
OPENRANGE PIVOT SWING STRUCTURE BOSCHOCH ORDERBLOCK FVGZONE SWEEP ASIARANGE KILLZONE CVDROLL DELTADIV ABSORPTION VPROFILE
HALFTREND UTBOT QQE SSL HOUR NYHOUR WEEKDAY CDLENGULFING CDLHAMMER CDLDOJI SQUEEZE VOLUMEZ LINEARREG_SLOPE""".split()


class AIError(ValueError):
    pass


def _file() -> Path:
    return home() / "ai.json"


def settings() -> dict:
    base = {"provider": "builtin", "models": {}, "url": ""}
    return {**base, **json.loads(_file().read_text())} if _file().exists() else base


def save_settings(provider: str, model: str = "", url: str = "") -> dict:
    if provider not in LABELS:
        raise ValueError("unknown assistant")
    if url and (urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).hostname):
        raise ValueError("the address must start with http:// or https://")
    if url and urlsplit(url).scheme == "http" and urlsplit(url).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("use https for an address outside this computer: your key would travel in clear")
    s = settings()
    s["provider"] = provider
    s["models"][provider] = model.strip()
    if provider == "custom":
        s["url"] = url.strip().rstrip("/")
    tmp = _file().with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(s))
    swap(tmp, _file())
    return s


def _models(url: str, key: str = "") -> list[str]:
    r = httpx.Client(timeout=4).get(f"{url}/models", headers={"Authorization": f"Bearer {key}"} if key else {})
    r.raise_for_status()
    return [m["id"] for m in r.json()["data"] if "embed" not in m["id"]]


def _program(name: str) -> str | None:
    extra = [Path.home() / ".local/bin", Path("/opt/homebrew/bin"), Path("/usr/local/bin")]
    return shutil.which(name) or next((str(p / n) for p in extra for n in (name, f"{name}.exe") if (p / n).is_file()), None)


def available() -> list[dict]:
    """What can be used now on this computer."""
    out = []
    s = settings()
    for k, label in LABELS.items():
        x = {"id": k, "label": label, "ready": False, "models": [], "model": s["models"].get(k, "")}
        if k == "builtin":
            x["ready"] = True
        elif k in ("claude", "codex"):
            x["ready"] = _program(k) is not None
        elif k in LOCAL:
            try:
                x["models"] = _models(LOCAL[k])
                x["ready"] = bool(x["models"])
            except (httpx.HTTPError, ValueError, KeyError):
                pass
        elif k == "anthropic":
            x["ready"] = has_key("ANTHROPIC_API_KEY")
        else:
            x.update(ready=bool(s["url"]), url=s["url"], key=has_key("AI_API_KEY"))
        out.append(x)
    return out


COMMON = set("the and for with les des une sur par dans pour avec est moyenne average price volume bandes bands index indicator indicateur strategie strategy oscillator".split())


def _plain(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c))


def guide(text: str, short: bool) -> str:
    """What the assistant needs to know. Small local models get a shorter list of indicators."""
    words = set(re.findall(r"[A-Z0-9_]{2,}", text.upper()))
    typed = {_plain(w) for w in re.findall(r"\w{3,}", text)}
    asked = [n for n, i in CATALOG.items() if n in words or typed & set(re.findall(r"\w{3,}", _plain(f"{i.label} {WORDS.get(n, '')}"))) - COMMON]
    keep = {*USUAL, *asked[:40 if short else 200]} | (set() if short else set(CATALOG) - set(PACKS))
    names = [n for n in CATALOG if n in keep]
    lines = [f"{n}({', '.join(f'{k}={v:g}' for k, v in i.params.items())})" + (f" -> {', '.join(f'{k}:{o}' for k, o in enumerate(i.outputs))}" if len(i.outputs) > 1 else "")
             for n in names for i in [CATALOG[n]]]
    return f"""You turn a trader's request into one trading strategy, written as JSON. Answer with one JSON object and nothing else:
{{"market": one of {json.dumps(list(MARKETS))} or null, "tf": one of {json.dumps(list(TIMEFRAMES))} or null, "strategy": {{...}}, "explanation": "2 short sentences, in the language of the request"}}

"strategy" has these fields:
- "name": short name. "family": "IA".
- "long", "short", "exit_long", "exit_short": lists of conditions. All the conditions of a list must be true together. Use [] for an unused list. 1 to 4 conditions are enough.
- "sl_atr", "tp_atr": stop and target as a multiple of the ATR, 0 for none. "atr": period of the ATR, 14.
A condition is {{"a": operand, "op": ">" or "<" or "cross_up" or "cross_down", "b": operand}}.
A condition may add "within": N, true if it held on one of the last N bars. Use it when a one-bar signal (divergence, sweep, candle pattern) must agree with another one.
An operand is a number, or a price "open", "high", "low", "close", "volume", or {{"ind": NAME, "p": {{parameters}}, "out": line number, "lag": bars ago}}.
Rules: "short" mirrors "long" unless the user wants one direction. Comparing the close with a channel high or low needs "lag": 1. HOUR is in UTC, NYHOUR is New York time (9.5 is 9:30).
Never promise a result. If the request is vague, choose simple and classic rules.

Example for "MACD with a 50 moving average on the Nasdaq, 5 minutes":
{{"market": "nasdaq", "tf": "5m", "strategy": {{"name": "MACD + SMA 50", "family": "IA",
"long": [{{"a": {{"ind": "MACD"}}, "op": "cross_up", "b": {{"ind": "MACD", "out": 1}}}}, {{"a": "close", "op": ">", "b": {{"ind": "SMA", "p": {{"timeperiod": 50}}}}}}],
"short": [{{"a": {{"ind": "MACD"}}, "op": "cross_down", "b": {{"ind": "MACD", "out": 1}}}}, {{"a": "close", "op": "<", "b": {{"ind": "SMA", "p": {{"timeperiod": 50}}}}}}],
"exit_long": [], "exit_short": [], "sl_atr": 2, "tp_atr": 3, "atr": 14}}, "explanation": "..."}}

Indicators, with default parameters and numbered lines:
{chr(10).join(lines)}"""


def extract(answer: str) -> dict:
    """First JSON object found in the answer."""
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", answer):
        try:
            x, _ = decoder.raw_decode(answer[m.start():])
        except ValueError:
            continue
        if isinstance(x, dict) and ("strategy" in x or "long" in x):
            return x if "strategy" in x else {"strategy": x}
    raise AIError("the assistant did not answer with a strategy")


def tidy(x: dict) -> dict:
    """Checks the strategy with the same rules as any other one, after removing harmless extras."""
    s = x["strategy"]
    if not isinstance(s, dict):
        raise AIError("the strategy must be an object")
    keep = {"name", "family", "long", "short", "exit_long", "exit_short", "sl_atr", "tp_atr", "atr"}
    s = {k: v for k, v in s.items() if k in keep and v is not None}
    s = {"family": "IA", "sl_atr": 0, "tp_atr": 0, "atr": 14, "long": [], "short": [], **s, "name": str(s.get("name") or "Stratégie IA")[:100]}
    try:
        for side in ("long", "short", "exit_long", "exit_short"):
            for c in s.get(side, []):
                for k in ("a", "b"):
                    o = c[k]
                    if isinstance(o, str) and re.fullmatch(r"-?\d+(\.\d+)?", o.strip()):
                        c[k] = float(o)
                    elif isinstance(o, dict):
                        o = c[k] = {q: v for q, v in o.items() if q in ("ind", "p", "out", "lag") and v is not None}
                        name = o.get("ind")
                        if name in CATALOG:
                            wrong = set(o.get("p") or {}) - set(CATALOG[name].params)
                            if wrong:
                                raise AIError(f"{name}: unknown parameters {sorted(wrong)}, expected {list(CATALOG[name].params)}")
        validate(s)
    except (KeyError, TypeError, AttributeError) as e:
        raise AIError(f"badly formed condition: {type(e).__name__} {e}") from e
    s["id"] = spec_id(s)
    return {"spec": s, "market": x.get("market") if x.get("market") in MARKETS else None, "tf": x.get("tf") if x.get("tf") in TIMEFRAMES else None,
            "notes": [str(x["explanation"])[:600]] if x.get("explanation") else [], "used": [], "picked": False}


# ---------------------------------------------------------------- the assistants

def _run(cmd: list[str], text: str, folder: str, who: str) -> str:
    try:
        r = subprocess.run(cmd, input=text, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240, cwd=folder)
    except subprocess.TimeoutExpired:
        raise AIError(f"{who} did not answer within 4 minutes") from None
    if r.returncode:
        why = (r.stderr.strip() or r.stdout.strip()).splitlines()
        raise AIError(f"{who}: {why[-1][:240] if why else 'unknown error'}")
    return r.stdout


def _claude(system: str, text: str, model: str) -> str:
    exe = _program("claude")
    if not exe:
        raise AIError("Claude Code is not installed on this computer")
    with tempfile.TemporaryDirectory() as folder:
        cmd = [exe, "-p", "--output-format", "text", "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"]
        if exe.lower().endswith((".cmd", ".bat")):  # Windows cuts the arguments of such a program at the first line break
            text = f"{system}\n\nRequest:\n{text}"
        else:
            cmd += ["--system-prompt", system]
        return _run([*cmd, *(["--model", model] if model else [])], text, folder, "Claude Code")


def _codex(system: str, text: str, model: str) -> str:
    exe = _program("codex")
    if not exe:
        raise AIError("Codex is not installed on this computer")
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "answer.txt"
        cmd = [exe, "exec", "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "-o", str(out)]
        _run([*cmd, *(["--model", model] if model else []), "-"], f"{system}\n\nRequest:\n{text}", folder, "Codex")
        return out.read_text("utf-8") if out.exists() else ""


def _compatible(url: str, key: str, system: str, text: str, model: str, who: str) -> str:
    try:
        model = model or _models(url, key)[0]
        body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]}
        if url in LOCAL.values():
            body.update(temperature=0, response_format={"type": "json_object"}) if url == LOCAL["ollama"] else body.update(temperature=0)
        r = httpx.Client(timeout=300).post(f"{url}/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"} if key else {})
        if r.status_code in (401, 403):
            raise AIError(f"{who} refused the key")
        if r.status_code >= 400:
            raise AIError(f"{who} answered {r.status_code}: {r.text[:200]}")
        return r.json()["choices"][0]["message"]["content"] or ""
    except httpx.HTTPError as e:
        raise AIError(f"{who} cannot be reached ({type(e).__name__})") from None
    except (KeyError, IndexError, ValueError) as e:
        if isinstance(e, AIError):
            raise
        raise AIError(f"{who} gave an unreadable answer") from None


def _anthropic(system: str, text: str, model: str) -> str:
    try:
        import anthropic
    except ImportError:
        raise AIError("the Claude API needs one more package: pip install 'terminal-open-source[claude]'") from None
    try:
        r = anthropic.Anthropic(api_key=get_key("ANTHROPIC_API_KEY")).beta.messages.create(
            model=model or CLAUDE, max_tokens=16000, system=system, messages=[{"role": "user", "content": text}], output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    except anthropic.AuthenticationError:
        raise AIError("the Claude API refused the key") from None
    except anthropic.APIStatusError as e:
        raise AIError(f"the Claude API answered {e.status_code}: {str(e.message)[:200]}") from None
    except anthropic.APIConnectionError:
        raise AIError("the Claude API cannot be reached") from None
    if r.stop_reason == "refusal":
        raise AIError("Claude declined this request: word it differently")
    if r.stop_reason == "max_tokens":
        raise AIError("Claude's answer was cut: ask for a simpler strategy")
    return "".join(b.text for b in r.content if b.type == "text")


def ask(provider: str, system: str, text: str, model: str = "") -> str:
    if provider == "claude":
        return _claude(system, text, model)
    if provider == "codex":
        return _codex(system, text, model)
    if provider == "anthropic":
        return _anthropic(system, text, model)
    if provider in LOCAL:
        return _compatible(LOCAL[provider], "", system, text, model, LABELS[provider])
    url = settings()["url"]
    if not url:
        raise AIError("add the address of your AI first")
    return _compatible(url, get_key("AI_API_KEY") if has_key("AI_API_KEY") else "", system, text, model, urlsplit(url).hostname or "the AI")


def create(text: str, provider: str | None = None, lang: str = "fr", current: dict | None = None) -> dict:
    """Strategy for a sentence. With `current`, the assistant changes that strategy instead of starting again."""
    if not text.strip():
        raise ValueError("write a sentence first")
    s = settings()
    provider = provider or s["provider"]
    if provider not in LABELS:
        raise ValueError("unknown assistant")
    if provider == "builtin":
        return {**sentence.read(text, lang), "by": provider}
    text = text[:4000]
    request = text if current is None else f"Current strategy:\n{json.dumps(validate(current))}\n\nChange it as follows, and give the whole strategy back:\n{text}"
    system, model = guide(text, provider in LOCAL), s["models"].get(provider, "")
    answer = ask(provider, system, request, model)
    try:
        out = tidy(extract(answer))
    except ValueError as e:  # one chance to correct itself, with the reason
        again = f"{request}\n\nYour previous answer was refused: {e}. Previous answer:\n{answer[:3000]}\nGive the corrected JSON."
        answer = ask(provider, system, again, model)
        try:
            out = tidy(extract(answer))
        except ValueError:
            if current is not None:
                raise
            return {**sentence.read(text, lang), "by": "builtin", "failed": provider}
    heard = sentence.read(text, lang) if current is None else {"market": None, "tf": None}  # what the sentence says wins over a guess
    return {**out, "market": heard["market"] or (out["market"] if current is None else None), "tf": heard["tf"] or (out["tf"] if current is None else None), "by": provider}
