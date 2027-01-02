"""Creates a strategy with an assistant: a free model through OpenRouter, one on this computer, the one the user already has, or any API.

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

from . import ollama, openrouter, rules, sentence, translate
from .aliases import WORDS
from .common import get_key, has_key
from .connectors import set_key
from .data import TIMEFRAMES, home, swap
from .indicators import CATALOG, PACKS
from .markets import MARKETS
from .strategy import spec_id, validate

LOCAL = {"ollama": "http://127.0.0.1:11434/v1", "lmstudio": "http://127.0.0.1:1234/v1"}
LABELS = {"builtin": "Moteur intégré",
          "openrouter": "IA gratuite", "claude": "Claude Code", "codex": "Codex", "ollama": "Ollama", "lmstudio": "LM Studio", "anthropic": "API Claude", "custom": "Autre IA"}
SERVICES = (  # other places that give a key, all of them compatible. The user opens an account there
    {"id": "gemini", "label": "Google Gemini", "url": "https://generativelanguage.googleapis.com/v1beta/openai", "page": "https://aistudio.google.com/apikey"},
    {"id": "groq", "label": "Groq", "url": "https://api.groq.com/openai/v1", "page": "https://console.groq.com/keys"},
    {"id": "mistral", "label": "Mistral", "url": "https://api.mistral.ai/v1", "page": "https://console.mistral.ai/api-keys"},
    {"id": "deepseek", "label": "DeepSeek", "url": "https://api.deepseek.com/v1", "page": "https://platform.deepseek.com/api_keys"},
    {"id": "kimi", "label": "Kimi", "url": "https://api.moonshot.ai/v1", "page": "https://platform.moonshot.ai/console/api-keys"},
    {"id": "qwen", "label": "Qwen", "url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "page": "https://modelstudio.console.alibabacloud.com"})
LONGEST = 60_000   # characters of a script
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
        url = url.strip().rstrip("/")
        if urlsplit(url).netloc != urlsplit(s["url"]).netloc and has_key("AI_API_KEY"):
            set_key("AI_API_KEY", "")  # a key only goes to the place that gave it
        s["url"] = url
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
        elif k == "openrouter":
            x["ready"] = has_key(openrouter.KEY)
            x["choices"] = openrouter.models() if x["ready"] else []
            x["models"] = [m["id"] for m in x["choices"]]
        elif k == "ollama":
            x["local"] = ollama.status()
            x["models"], x["ready"] = x["local"]["models"], bool(x["local"]["models"])
        elif k in LOCAL:
            try:
                x["models"] = _models(LOCAL[k])
                x["ready"] = bool(x["models"])
            except (httpx.HTTPError, ValueError, KeyError):
                pass
        elif k == "anthropic":
            x["ready"] = has_key("ANTHROPIC_API_KEY")
        else:
            x.update(ready=bool(s["url"]), url=s["url"], key=has_key("AI_API_KEY"), services=SERVICES)
        out.append(x)
    return out


COMMON = set("the and for with les des une sur par dans pour avec est moyenne average price volume bandes bands index indicator indicateur strategie strategy oscillator".split())


def _plain(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c))


def guide(text: str, short: bool, code: bool = False, lang: str = "fr") -> str:
    """What the assistant needs to know. Small local models get a shorter list of indicators."""
    words = set(re.findall(r"[A-Z0-9]{2,}", text.upper()))
    typed = {_plain(w) for w in re.findall(r"\w{3,}", text)}
    asked = [n for n, i in CATALOG.items() if n in words or typed & set(re.findall(r"\w{3,}", _plain(f"{i.label} {WORDS.get(n, '')}"))) - COMMON]
    usual = USUAL[:36] if short else USUAL
    keep = {*usual, *asked[:25 if short else 200]} | (set() if short else set(CATALOG) - set(PACKS))
    return translate.guide([f"{n}({', '.join(f'{k}={v:g}' for k, v in i.params.items())})" + (f" -> {', '.join(f'{k}:{o}' for k, o in enumerate(i.outputs))}" if len(i.outputs) > 1 else "")
                            for n, i in CATALOG.items() if n in keep], code, lang)


def extract(answer: str) -> dict:
    """First JSON object found in the answer."""
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", answer):
        try:
            x, _ = decoder.raw_decode(answer[m.start():])
        except ValueError:
            continue
        if isinstance(x, dict) and ("strategy" in x or "long" in x or "short" in x):
            return x if "strategy" in x else {"strategy": x}
    raise AIError("the assistant did not answer with a strategy")


KNOWN = {"ind": ("ind", "p", "out", "lag", "tf"), "price": ("price", "lag", "tf"), "calc": ("calc", "x", "n", "when", "lag")}


def _clean(o):
    """An operand without its harmless extras: numbers written as text, empty fields."""
    if isinstance(o, str) and re.fullmatch(r"-?\d+(\.\d+)?", o.strip()):
        return float(o)
    if not isinstance(o, dict):
        return o
    kind = next((k for k in KNOWN if k in o), None)
    if kind is None:
        raise AIError(f"unknown operand {json.dumps(o)[:120]}")
    o = {k: v for k, v in o.items() if k in KNOWN[kind] and v is not None and not (k in ("lag", "out") and v == 0) and not (k == "p" and not v)}
    if kind == "price" and len(o) == 1:
        return o["price"]
    if kind == "calc":
        if "x" in o:
            o["x"] = [_clean(v) for v in (o["x"] if isinstance(o["x"], list) else [o["x"]])]
        if "when" in o:
            o["when"] = [_cond(c) for c in (o["when"] if isinstance(o["when"], list) else [o["when"]])]
    if kind == "ind" and o["ind"] in CATALOG:
        name = o["ind"]
        wrong = set(o.get("p") or {}) - set(CATALOG[name].params)
        if wrong:
            raise AIError(f"{name}: unknown parameters {sorted(wrong)}, expected {list(CATALOG[name].params)}")
    return o


def _cond(c):
    if not isinstance(c, dict):
        raise AIError("a condition must be an object")
    c = {k: v for k, v in c.items() if k in ("a", "op", "b", "any", "all", "not", "within") and v is not None}
    if c.get("within") == 1:
        c.pop("within")
    for k in ("any", "all"):
        if k in c:
            c[k] = [_cond(x) for x in c[k]]
    if "not" in c:
        c["not"] = _cond(c["not"])
    return {**c, **{k: _clean(c[k]) for k in ("a", "b") if k in c}}


def _never(c: dict) -> None:
    """A price compared with the highest high that already holds its own bar: the condition is never true, and nothing would say so."""
    for x in [*c.get("any", []), *c.get("all", []), *([c["not"]] if "not" in c else [])]:
        _never(x)
    for a, b, more in ((c.get("a"), c.get("b"), (">", "cross_up")), (c.get("b"), c.get("a"), ("<", "cross_down"))):
        for first, second, calc, far in ((a, b, "highest", "high"), (b, a, "lowest", "low")):
            if c.get("op") in more and first in ("open", "high", "low", "close") and isinstance(second, dict) and second.get("calc") == calc and not second.get("lag") \
                    and second.get("x") in ([far], [first]):
                raise AIError(f'{first} can never be beyond the {calc} {far} of bars that include its own: put "lag": 1 on {calc}')


def _notes(rows, pair: bool) -> list:
    out = []
    for r in rows if isinstance(rows, list) else []:
        if pair:
            r = r if isinstance(r, dict) else {"what": r}
            if r.get("what"):
                out.append({"what": str(r["what"])[:200], "why": str(r.get("why") or "")[:300]})
        elif r:
            out.append(str(r)[:200])
    return out[:12]


def tidy(x: dict) -> dict:
    """Checks the strategy with the same rules as any other one, after removing harmless extras."""
    s = x["strategy"]
    if not isinstance(s, dict):
        raise AIError("the strategy must be an object")
    keep = {"name", "long", "short", "exit_long", "exit_short", "sl_atr", "tp_atr", "atr", "exits", "hours", "limits"}
    s = {k: v for k, v in s.items() if k in keep and v is not None and not (k in ("exits", "hours", "limits") and not v)}
    s = {"sl_atr": 0, "tp_atr": 0, "atr": 14, "long": [], "short": [], **s, "family": "IA", "name": str(s.get("name") or "Stratégie IA")[:100]}
    try:
        for side in rules.SIDES:
            if side in s:
                s[side] = [_cond(c) for c in s[side] or []]
        if "exits" in s:
            e = s["exits"] = {k: v for k, v in s["exits"].items() if v}
            for k, old in (("stop", "sl_atr"), ("target", "tp_atr")):
                if k in e:
                    for side in ("long", "short"):
                        if side in e[k]:
                            e[k][side] = _clean(e[k][side])
                    if e[k].get("kind") == "level":
                        e[k] = {a: v for a, v in e[k].items() if a in ("kind", "long", "short", "follow") and v not in (None, False)}
                    s[old] = 0  # the exact one was given: it wins over the usual one
            if not e:
                del s["exits"]
        validate(s)
        for side in rules.SIDES:
            for c in s.get(side) or []:
                _never(c)
    except (KeyError, TypeError, AttributeError) as e:
        raise AIError(f"badly formed strategy: {type(e).__name__} {e}") from e
    s["id"] = spec_id(s)
    return {"spec": s, "market": x.get("market") if x.get("market") in MARKETS else None, "tf": x.get("tf") if x.get("tf") in TIMEFRAMES else None,
            "notes": [str(x["explanation"])[:600]] if x.get("explanation") else [], "used": [], "picked": False,
            "report": {"kept": _notes(x.get("kept"), False), "changed": _notes(x.get("changed"), True), "missing": _notes(x.get("missing"), True)}}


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


def _free(system: str, text: str, model: str) -> tuple[str, str]:
    """(answer, model that gave it). A free model that is busy or gone gives way to the next one."""
    key, why = get_key(openrouter.KEY), ""
    for m in openrouter.chain(model):
        try:
            r = httpx.Client(timeout=httpx.Timeout(240, connect=10)).post(f"{openrouter.URL}/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={
                "model": m, "max_tokens": 16000, "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]})
            body = r.json()
        except (httpx.HTTPError, ValueError) as e:
            why = f"OpenRouter cannot be reached ({type(e).__name__})"
            continue
        error = body.get("error") if isinstance(body, dict) else None
        if r.status_code in (401, 403) and not (error and "moderation" in str(error).lower()):
            raise AIError("OpenRouter refused the key: connect it again")
        if r.status_code == 402:
            raise AIError("OpenRouter: this model is paid and your account has no credit. Choose a free model, or add credit on their site")
        if r.status_code == 429 and "per-day" in str(error):
            raise AIError("OpenRouter: the free requests of the day are used up. Try again tomorrow, or choose another assistant")
        if r.status_code == 404 and "data policy" in str(error):
            why = "OpenRouter: your privacy settings block the free models. Allow them on openrouter.ai/settings/privacy"
            continue
        try:
            answer = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            answer = ""
        if r.status_code < 400 and answer:
            return answer, str(body.get("model") or m)
        why = f"OpenRouter answered {r.status_code}: {str((error or {}).get('message') if isinstance(error, dict) else error or 'empty answer')[:200]}"
    raise AIError(why or "no free model answers now: try again in a minute")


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
    return asked(provider, system, text, model)[0]


def asked(provider: str, system: str, text: str, model: str = "") -> tuple[str, str]:
    """(answer, name of the model when it is known)."""
    return _free(system, text, model) if provider == "openrouter" else (_ask(provider, system, text, model), model)


def _ask(provider: str, system: str, text: str, model: str) -> str:
    if provider == "claude":
        return _claude(system, text, model)
    if provider == "codex":
        return _codex(system, text, model)
    if provider == "anthropic":
        return _anthropic(system, text, model)
    if provider == "ollama":
        have = ollama.installed()
        if not (model or have):
            raise AIError("Ollama does not answer: open it, then install a model" if have is None else "no model in Ollama: install one first")
        try:
            return ollama.chat([{"role": "system", "content": system}, {"role": "user", "content": text}], model if model in (have or [model]) else have[0])
        except httpx.HTTPError as e:
            raise AIError(f"Ollama cannot be reached ({type(e).__name__})") from None
    if provider in LOCAL:
        return _compatible(LOCAL[provider], "", system, text, model, LABELS[provider])
    url = settings()["url"]
    if not url:
        raise AIError("add the address of your AI first")
    return _compatible(url, get_key("AI_API_KEY") if has_key("AI_API_KEY") else "", system, text, model, urlsplit(url).hostname or "the AI")


def create(text: str, provider: str | None = None, lang: str = "fr", current: dict | None = None, before: list[str] | None = None) -> dict:
    """Strategy for a sentence or a script. With `current`, the assistant changes that strategy instead of starting again; `before`: what was asked earlier."""
    if not text.strip():
        raise ValueError("write a sentence first")
    s = settings()
    provider = provider or s["provider"]
    if provider not in LABELS:
        raise ValueError("unknown assistant")
    code = current is None and translate.is_code(text)
    if provider == "builtin":
        if code:
            raise ValueError("this is a script: only an assistant can read it. Connect the free one, it takes one click")
        return {**sentence.read(text, lang), "by": provider}
    if len(text) > LONGEST:
        raise ValueError(f"this text is too long: {LONGEST} characters at most")
    if code:
        request = f"Script to translate:\n<script>\n{text}\n</script>"
    elif current is None:
        request = text
    else:
        past = "".join(f"- {b[:500]}\n" for b in (before or [])[-8:])
        request = (f"Current strategy:\n{json.dumps(validate(current))}\n\n" + (f"Already asked and done:\n{past}\n" if past else "") +
                   f"The user now says:\n{text}\n\nIf this asks for a change, change only that and give the whole strategy back. \"changed\" and \"missing\" are then about this request only. "
                   f"If it is only a question, answer it in \"explanation\" and set \"strategy\" to null.")
    system, model = guide(text if current is None else f"{text} {json.dumps(current)}", provider in LOCAL, code, lang), s["models"].get(provider, "")
    answer, by = asked(provider, system, request, model)
    for left in (2, 1, 0):  # two chances to correct itself, with the reason
        try:
            x = extract(answer)
            if current is not None and not x.get("strategy"):
                return {"spec": current, "market": None, "tf": None, "notes": [str(x.get("explanation") or "")[:1500]], "used": [], "picked": False, "by": provider, "model": by, "same": True}
            out = tidy(x)
            break
        except ValueError as e:
            if not left:
                if current is not None or code:
                    raise AIError("the assistant did not manage to write valid rules. Try again, or choose another model") from e
                return {**sentence.read(text, lang), "by": "builtin", "failed": provider}
            answer, by = asked(provider, system, f"{request}\n\nYour previous answer was refused: {e}. Previous answer:\n{answer[:6000]}\nGive the corrected JSON.", model)
    if code:
        out = _reread(out, text, lambda t: asked(provider, system, f"{request}\n\nYour answer:\n{answer[:8000]}\n\n{t}", model)[0])
    heard = sentence.read(text, lang) if current is None and not code else {"market": None, "tf": None}  # what the sentence says wins over a guess
    return {**out, "market": heard["market"] or (out["market"] if current is None else None), "tf": heard["tf"] or (out["tf"] if current is None else None), "by": provider, "model": by}


def _reread(out: dict, text: str, again) -> dict:
    """The script is compared with the rules. What is absent is asked once more; what is still absent is shown to the user."""
    left = translate.audit(text, out["spec"])
    if left["numbers"] or left["parts"]:
        try:
            second = tidy(extract(again(f"Compared with the script, these are absent from your strategy. Numbers: {left['numbers']}. Parts: {left['parts']}. "
                                        "Put back those that change the trades. only_buys means that the script never sells short: empty \"short\". "
                                        "trail_order means that v and start are swapped: trail_offset is v, trail_points is start. "
                                         "Put in \"missing\" those the engine cannot do. Ignore those that only serve the display. Give the whole JSON.")))
            new = translate.audit(text, second["spec"])
            if len(new["numbers"]) + len(new["parts"]) <= len(left["numbers"]) + len(left["parts"]):
                out, left = second, new
        except ValueError:
            pass  # the first answer was valid: it stays
    return {**out, "audit": left}
