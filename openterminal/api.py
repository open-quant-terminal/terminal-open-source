"""Local web server. It listens on this computer only and refuses requests coming from other sites."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from . import (
    __version__,
    ai,
    analysis,
    broker,
    common,
    connectors,
    correlation,
    data,
    feeds,
    figures,
    introspect,
    macro,
    markets,
    ollama,
    openrouter,
    orderflow,
    paper,
    portfolio,
    prop,
    prop_plan,
    report,
    research,
    robust,
    rules,
    sheets,
    stance,
    team,
    trades,
    update,
)
from . import costs as costing
from . import library as market_library
from .display import describe
from .engine import Account, Costs, Result
from .indicators import CATALOG, Cache
from .macro_pages import PARTS as MACRO_PAGES
from .native import chart
from .optimize import ENGINES, optimize, setting_value, tunables
from .strategy import STYLES, generate, library, run, signals, spec_id, validate

LOCAL = {"127.0.0.1", "localhost", "::1", "testserver"}
MAX_UPLOAD = 200_000_000


def clean(x: Any) -> Any:
    """JSON has no NaN or infinity."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in list(x.items())}  # a running job may add a key meanwhile
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [clean(v) for v in x.tolist()]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


class Reply(JSONResponse):
    def render(self, content: Any) -> bytes:
        return super().render(clean(content))


app = FastAPI(title="Terminal Open Source", version=__version__)


def _back(request: Request) -> bool:
    """The only page another site may open: the return from OpenRouter, with the word given when leaving."""
    return request.method == "GET" and request.url.path == "/api/ai/openrouter/back" and openrouter.expected(request.query_params.get("state", ""))


@app.middleware("http")
async def local_only(request: Request, call_next):
    host = urlsplit(f"//{request.headers.get('host', '')}").hostname
    origin = request.headers.get("origin")
    if host not in LOCAL or (origin and urlsplit(origin).netloc != request.headers.get("host")) or request.headers.get("sec-fetch-site") == "cross-site" and not _back(request):
        return JSONResponse({"detail": "local access only"}, 403)
    return await call_next(request)


def _error(status: int):
    async def handler(_: Request, e: Exception):
        return JSONResponse({"detail": str(e).strip("'\"")}, status)
    return handler


app.add_exception_handler(ValueError, _error(400))
app.add_exception_handler(KeyError, _error(404))
app.add_exception_handler(PermissionError, _error(401))
app.add_exception_handler(broker.BrokerError, _error(502))

# ---------------------------------------------------------------- data

_caches: OrderedDict[tuple, Cache] = OrderedDict()
_cache_lock = threading.Lock()


FLOW = "order flow needs a futures feed: connect one first"


def flow_check(*names: str) -> None:
    """Order flow is only offered once a futures feed is connected: elsewhere the volume does not say who bought and who sold."""
    if any(CATALOG[n].group == orderflow.F for n in names if n in CATALOG) and not common.futures_ready():
        raise ValueError(FLOW)


def reads(spec: dict) -> list[str]:
    return [x["ind"] for x in rules.indicators(spec)]


def drawable(spec: dict) -> bool:
    """False for a random strategy that reads the order flow while no futures feed is connected."""
    return common.futures_ready() or not any(CATALOG[n].group == orderflow.F for n in reads(spec))


def cache_for(name: str, spec: dict | None = None) -> Cache:
    if spec:
        flow_check(*reads(spec))
    df_path = data._path(name)
    if not df_path.exists():
        raise KeyError(f"unknown dataset: {name}")
    key = (str(df_path), df_path.stat().st_mtime_ns)
    with _cache_lock:
        if key not in _caches:
            _caches[key] = Cache(data.load(name))
            while len(_caches) > 3:
                _caches.popitem(last=False)
        _caches.move_to_end(key)
        return _caches[key]


class Key(BaseModel):
    name: str
    value: str


class Fetch(BaseModel):
    connector: str
    symbol: str
    tf: str
    bars: int = Field(5000, ge=100, le=200_000)


@app.get("/api/status")
def status():
    page = STATIC / "index.html"
    return {"version": __version__, "indicators": len(CATALOG), "build": f"{__version__}-{page.stat().st_mtime_ns if page.exists() else 0}-{STARTED}",
            "engines": {k: v[0] for k, v in ENGINES.items()}, "timeframes": list(data.TIMEFRAMES), "methods": portfolio.METHODS,
            "labels": {m.symbol: m.label for m in markets.MARKETS.values() if m.kind != "crypto"},
            "fred": connectors.has_key("FRED_API_KEY"),
            "mcp": sys.executable}


@app.get("/api/connectors")
def list_connectors():
    return [{"id": c.id, "label": c.label, "note": c.note, "keys": [{"name": k, "set": connectors.has_key(k)} for k in c.keys], "group": c.group,
             "live": c.every > 0, "popular": c.popular, "page": c.page, "catalogue": c.id in connectors.CATALOGUES, "example": c.example, "ready": all(map(connectors.has_key, c.keys))}
            for c in connectors.CONNECTORS.values()]


class Probe(BaseModel):
    symbol: str
    tf: str = "1h"


@app.post("/api/connectors/{name}/test")
def test_connector(name: str, q: Probe):
    """Asks the source for a few bars and says what came back."""
    df, ms = _read(name, q.symbol, q.tf, 100)
    last = df.iloc[-1]
    return Reply({"bars": len(df), "price": float(last["close"]), "last": last["timestamp"].isoformat(), "ms": ms})


def _read(name: str, symbol: str, tf: str, bars: int):
    if name not in connectors.CONNECTORS or tf not in data.TIMEFRAMES:
        raise ValueError("unknown connector or timeframe")
    start = time.monotonic()
    try:
        df = connectors.CONNECTORS[name].fetch(symbol.strip(), tf, bars)
    except (ValueError, PermissionError):
        raise
    except Exception as e:
        raise HTTPException(502, f"{connectors.CONNECTORS[name].label}: {type(e).__name__}: {str(e)[:200]}") from e
    return df, round((time.monotonic() - start) * 1000)


@app.get("/api/catalogue/{name}")
def catalogue(name: str, market: str = "", q: str = "", markets: bool = False, offset: int = Query(0, ge=0), limit: int = Query(60, ge=1, le=200)):
    """What a source holds: its markets, or the symbols that match a search."""
    if name not in connectors.CATALOGUES:
        raise KeyError(f"no catalogue for {name}")
    groups, search = connectors.CATALOGUES[name]
    try:
        return {"markets": groups()} if markets else search(market.strip(), q.strip(), offset, limit)
    except (ValueError, PermissionError):
        raise
    except Exception as e:
        raise HTTPException(502, f"{connectors.CONNECTORS[name].label}: {type(e).__name__}") from e


@app.get("/api/venues")
def venues():
    """Crypto exchanges checked without an account, then the others known by the library."""
    import ccxt
    return {"checked": connectors.VENUES, "others": [v for v in ccxt.exchanges if v not in connectors.VENUES]}


@app.get("/api/venues/{venue}")
def pairs(venue: str, q: str = ""):
    ex, lock = connectors.exchange(venue)
    try:
        with lock:
            markets = ex.load_markets()
    except Exception as e:
        raise HTTPException(502, f"{venue}: {type(e).__name__}") from e
    want = q.upper().strip()
    hits = [s for s, m in markets.items() if want in s.upper() and m.get("active") is not False and not m.get("option")]
    first, money = ("BTC/", "ETH/", "SOL/"), ("/USDT", "/USD", "/USDC", "/EUR")
    return {"total": len(markets), "pairs": sorted(hits, key=lambda s: (not s.startswith(want or first), not s.split(':')[0].endswith(money), len(s), s))[:80]}


@app.get("/api/rithmic")
def rithmic_systems():
    return {"systems": feeds.rithmic_systems()}


@app.get("/api/metatrader")
def metatrader():
    """Folders watched, charts received, and the program to install."""
    here = Path(__file__).parent / "metatrader"
    return {"received": sorted(feeds.bridge_files()), "found": any(p.parent.exists() for p in feeds.bridge_folders()),
            "programs": {"MetaTrader 5": str(here / "TerminalBridge.mq5"), "MetaTrader 4": str(here / "TerminalBridge.mq4")}}


@app.post("/api/keys")
def put_key(k: Key):
    connectors.set_key(k.name, k.value)
    return {"saved": k.name}


@app.get("/api/datasets")
def datasets():
    return [n for n in data.names() if not n.startswith("paper-")]


@app.get("/api/feeds")
def feeds_on_hand():
    """Every stored series with its source, its history, and whether it is kept for live prices."""
    return {"feeds": connectors.feeds_on_hand(), "futures": common.futures_ready()}


class Use(BaseModel):
    use: str


@app.post("/api/datasets/{name}/use")
def dataset_use(name: str, q: Use):
    src = connectors.origin(name)
    if src and data.source(name) is None:
        data.set_source(name, src["connector"], src["symbol"], src["tf"])
    data.set_use(name, q.use)
    return {"use": q.use}


@app.post("/api/datasets/{name}/extend")
def extend(name: str):
    """Asks the source for all the history it can give, in the background, and adds it to what is stored."""
    src = connectors.origin(name)
    if src is None or src["connector"] not in connectors.CONNECTORS:
        raise ValueError("this series has no source: import a longer file")
    most, con = connectors.deepest(src["connector"], src["symbol"]), connectors.CONNECTORS[src["connector"]]
    if not most:
        raise ValueError("this source bills or rations what is read: choose the number of bars in Connections")

    def work(tell):
        before, *_ = data.extent(name)
        at = 0

        def move(share):
            nonlocal at
            at = min(99, int(100 * share))
            tell(at)
        token = common.tell.set(move)
        try:
            if con.older and most >= connectors.TESTABLE and most != connectors.SHALLOW.get(src["symbol"].partition(":")[0].lower()):  # only what is missing, saved piece by piece
                def reached(df):
                    tell(at, stage="history", live={"bars": len(df), "start": df["timestamp"].iloc[0].isoformat()})
                try:
                    out = connectors.lengthen(name, src, reached)
                except (ValueError, PermissionError):
                    raise
                except Exception as e:
                    raise ValueError(f"{con.label} ne répond pas ({type(e).__name__}). Ce qui a été lu est gardé. Relance pour continuer.") from e
                size, start, end = data.extent(name)
                return {"name": name, "bars": size, "start": start, "end": end, **out}
            df, _ = _read(src["connector"], src["symbol"], src["tf"], most)
        finally:
            common.tell.reset(token)
        df, repaired = data.repair(df)
        old = data.load(name)
        if len(df) < len(old) and df["timestamp"].iloc[-1] < old["timestamp"].iloc[-1] - 3 * old["timestamp"].diff().median():
            raise ValueError("the source sent an older and shorter history: yours is kept")
        data.merge(name, df)
        data.set_source(name, src["connector"], src["symbol"], src["tf"], repaired)
        size, start, end = data.extent(name)
        return {"name": name, "before": before, "bars": size, "start": start, "end": end}
    return submit("extend", 100, work)


@app.get("/api/datasets/{name}/extend/estimate")
def extend_estimate(name: str):
    """What the whole history would cost, before asking for it. Reads no price."""
    src = connectors.origin(name)
    if src is None or src["connector"] not in connectors.CONNECTORS:
        raise ValueError("this series has no source: import a longer file")
    size, start, end = data.extent(name)
    here = {"name": name, "bars": size, "start": start, "end": end}
    if not connectors.deepest(src["connector"], src["symbol"]):
        return Reply({**here, "metered": True, "enough": False, "say": "Cette source facture ou limite ce qui est lu. Choisis le nombre de bougies dans Connexions."})
    if src["connector"] != "lse":
        return Reply({**here, "metered": False, "enough": True, "say": "Cette source ne compte pas ce qui est lu."})
    try:
        return Reply({**here, **connectors.lse_estimate(src["symbol"], src["tf"], start, end)})
    except (ValueError, PermissionError):
        raise
    except Exception as e:
        raise HTTPException(502, f"London Strategic Edge ne répond pas ({type(e).__name__}).") from e


@app.get("/api/watch")
def watch():
    """Last prices of the stored series, for the overview."""
    out = []
    for name in datasets()[:200]:
        close = pd.read_parquet(data._path(name), columns=["close"])["close"].to_numpy()[-90:]
        out.append({"name": name, "close": close, "change": close[-1] / close[0] - 1})
    return Reply(out)


@app.post("/api/datasets/fetch")
def fetch(q: Fetch):
    df, _ = _read(q.connector, q.symbol, q.tf, q.bars)
    df, repaired = data.repair(df)
    name = data.merge(data.safe_name(q.connector, q.symbol, q.tf), df)
    data.set_source(name, q.connector, q.symbol.strip(), q.tf, repaired)
    return {"name": name, "quality": data.quality(df), "note": df.attrs.get("note")}


@app.post("/api/datasets/upload")
def upload(file: UploadFile):
    raw = file.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise ValueError("file larger than 200 MB")
    df = data.read_csv(raw)
    name = data.save(data.safe_name("csv", Path(file.filename or "file").stem), df)
    market_library.forget(name)
    return {"name": name, "quality": data.quality(df)}


@app.get("/api/datasets/{name}")
def dataset(name: str, limit: int = 50_000):
    df = cache_for(name).df
    part = df.tail(max(1, min(limit, 50_000)))
    head = {"name": name, "quality": {**data.quality(df), "repaired": (data.source(name) or {}).get("repaired", 0)}, "offset": len(df) - len(part)}
    if (columns := chart(part)) is not None:
        return Response(Reply(head).body[:-1] + b"," + columns + b"}", media_type="application/json")
    return Reply({**head, "time": seconds(part["timestamp"]), **{c: part[c].tolist() for c in data.COLUMNS[1:]}})


@app.get("/api/datasets/{name}/source")
def dataset_source(name: str):
    return Reply(data.source(name))


LATE = 600  # seconds without a price before a source is said to be behind


@app.get("/api/datasets/{name}/live")
def live(name: str):
    """Bars that arrived since the last one stored, and the one still forming. Only the finished ones are kept."""
    src = data.source(name)
    con = connectors.CONNECTORS.get(src["connector"]) if src else None
    if con is None or not con.every:
        return {"live": False}
    stored = data.load(name)
    if con.since:  # a rationed source: one question per closed bar, and never the one still forming
        began = time.monotonic()
        new = paper.poll(name, con.id, src["symbol"], src["tf"], stored)
        a = paper._asked[name]
        if a["error"] and new is not None:
            raise ValueError(a["error"])
        if new is not None and len(new):
            stored = data.normalize(pd.concat([stored, new], ignore_index=True))
            data.save(name, stored)
            following = paper.next_bar(stored["timestamp"], data.TIMEFRAMES[src["tf"]], con.id, src["symbol"])
        else:
            following = a["next"]
        now = pd.Timestamp.now(tz="UTC")
        return Reply({"live": True, "mode": "close", "every": 10, "added": 0 if new is None else len(new), "ms": round((time.monotonic() - began) * 1000), "bar": None,
                      "next_close": (following + pd.Timedelta(seconds=data.TIMEFRAMES[src["tf"]])).isoformat(), "market_closed": bool(following > now), "error": a["error"]})
    step = data.TIMEFRAMES[src["tf"]]
    behind = (pd.Timestamp.now(tz="UTC") - stored["timestamp"].iloc[-1]).total_seconds() / step
    token = common.forming.set(True)
    try:
        df, ms = _read(src["connector"], src["symbol"], src["tf"], int(min(max(behind, 1) + 3, 5000)))
    finally:
        common.forming.reset(token)
    closed = common.closed_only(df, src["tf"])
    new, done = (x[x["timestamp"] > stored["timestamp"].iloc[-1]] for x in (df, closed))
    if len(done):
        if closed["timestamp"].iloc[0] > stored["timestamp"].iloc[-1]:  # more is missing than one question brings
            connectors.lengthen(name, src, forward=True)
        else:
            data.save(name, data.follow(stored, closed))
    now = new[~new["timestamp"].isin(done["timestamp"])].tail(1)
    late = None
    if now.empty:  # nothing of the bar that should be forming: a market that is closed, or a source behind the clock
        after = data.load(name)["timestamp"]
        wait = (pd.Timestamp.now(tz="UTC") - paper.next_bar(after, step, con.id, src["symbol"])).total_seconds()
        late = round(wait / 60) if wait > LATE else None
    return Reply({"live": True, "mode": "stream", "every": con.every, "added": len(done), "ms": ms, "late": late,
                  "bar": None if now.empty else {"time": seconds(now["timestamp"])[0], **{c: float(now[c].iloc[0]) for c in data.COLUMNS[1:]}}})


def seconds(ts) -> list[int]:
    return ts.dt.as_unit("s").astype("int64").tolist()


# ---------------------------------------------------------------- indicators and strategies

class Compute(BaseModel):
    dataset: str
    name: str
    params: dict[str, float] = {}
    limit: int = 50_000


@app.get("/api/indicators")
def indicators():
    ready = common.futures_ready()
    return [{"name": i.name, "label": i.label, "what": sheets.TEXT[i.name][0], "words": sheets.WORDS.get(i.name, ""), "group": i.group, "params": i.params, "outputs": i.outputs, "overlay": i.overlay,
             "off_price": i.off_price, "role": stance.role(i.name), "locked": i.group == orderflow.F and not ready,
             "display": describe(i.name)}
            for i in CATALOG.values()]


@app.post("/api/indicators/compute")
def compute(q: Compute):
    flow_check(q.name)
    cache = cache_for(q.dataset)
    k = max(1, min(q.limit, 50_000))
    values = cache.get(q.name, q.params)
    df = cache.df
    drawn = figures.figures(q.name, df, q.params)
    return Reply({"outputs": {o: v[-k:] for o, v in zip(CATALOG[q.name].outputs, values, strict=True)},
                  "figures": None if drawn is None else figures.moved(drawn, max(0, len(df) - k)), "alone": q.name in figures.FIGURES})


@app.get("/api/sheets")
def get_gallery():
    return Reply(sheets.gallery())


@app.post("/api/sheets/{name}")
def get_sheet(name: str, q: Compute):
    if name not in CATALOG:
        raise KeyError(f"unknown indicator: {name}")
    flow_check(name)
    return Reply(sheets.sheet(name, cache_for(q.dataset), q.params))


class Money(BaseModel):
    cash: float = Field(10_000, gt=0)
    risk: float = Field(0.01, gt=0, le=1)
    allocation: float = Field(1, gt=0, le=20)
    max_leverage: float = Field(5, gt=0, le=500)
    allow_short: bool = True
    spread_bps: float = Field(2, ge=0, le=1000)
    slippage_bps: float = Field(1, ge=0, le=1000)
    commission_bps: float = Field(1, ge=0, le=1000)
    financing: float = Field(0, ge=0, le=100)
    auto: bool = False  # the usual costs of the market tested, instead of the four above
    rates: bool = False  # one's own costs, with the market rate of each night kept on top

    def split(self, dataset: str | None = None) -> dict:
        v = self.model_dump()
        auto, rates, own = v.pop("auto"), v.pop("rates"), Costs(**{k: v.pop(k) for k in ("spread_bps", "slippage_bps", "commission_bps", "financing")})
        if dataset and (auto or rates):
            usual = costing.suggest(dataset)[0]
            own = usual if auto else replace(own, carry=usual.carry)
        return {"costs": own, "account": Account(**v)}


class Test(BaseModel):
    dataset: str
    spec: dict
    money: Money = Money()
    account: str | None = Field(None, max_length=120)  # a prop account: its rules decide which prices are allowed
    instrument: Literal["future"] | None = None  # "future" when real futures are wanted, whatever the account


@app.get("/api/datasets/{name}/costs")
def dataset_costs(name: str):
    """What a trade usually costs on this market, and why."""
    c, text = costing.suggest(name)
    return {**asdict(c), "say": text}


@app.get("/api/library")
def get_library():
    return library()


# ---------------------------------------------------------------- create from a sentence, keep one's own strategies

@app.get("/api/markets")
def list_markets():
    return {"kinds": markets.KINDS, "markets": [{"id": m.id, "label": m.label, "kind": m.kind} for m in markets.MARKETS.values()],
            "styles": list(STYLES)}


@app.get("/api/markets/plan")
def plan_market(market: str, tf: str, account: str | None = None):
    """The prices a prop search would take, before it starts. Never fails for a lack of history, it says it."""
    try:
        return {"level": "ok", "say": "", "daily": False, **markets.plan(market, tf, market_library.account_kind(account))}
    except markets.TooShort as e:
        return {"level": "refuse", "say": str(e), "daily": e.daily}


class Open(BaseModel):
    market: str
    tf: str
    instrument: Literal["future"] | None = None


@app.post("/api/markets/open")
def open_market(q: Open):
    return markets.choose(q.market, q.tf, q.instrument)


class Recipe(BaseModel):
    items: list[dict] = Field(min_length=1, max_length=5)
    direction: str = "both"
    stop: float = Field(2, ge=0, le=100)
    target: float = Field(3, ge=0, le=100)


@app.post("/api/recipe")
def recipe(q: Recipe):
    flow_check(*(str(i.get("name", i.get("ind", ""))) for i in q.items))
    return stance.combine(q.items, q.direction, q.stop, q.target)


@app.get("/api/ai")
def ai_list():
    return {"provider": ai.settings()["provider"], "list": ai.available()}


class Assistant(BaseModel):
    provider: str
    model: str = Field("", max_length=200)
    url: str = Field("", max_length=500)


@app.post("/api/ai")
def ai_choose(q: Assistant):
    ai.save_settings(q.provider, q.model, q.url)
    return ai_list()


@app.post("/api/ai/openrouter/login")
def openrouter_login(request: Request):
    """Opened by the program itself: the page may be shown in its own window, which is no place for a sign-in."""
    url = openrouter.login(request.url.port or 80)
    try:
        return {"url": url, "opened": webbrowser.open(url)}
    except webbrowser.Error:
        return {"url": url, "opened": False}


@app.post("/api/ai/openrouter/logout")
def openrouter_logout():
    connectors.set_key(openrouter.KEY, "")
    if ai.settings()["provider"] == "openrouter":
        ai.save_settings("builtin")
    return ai_list()


@app.get("/api/ai/openrouter/back")
def openrouter_back(state: str = "", code: str = ""):
    try:
        openrouter.finish(code, state)
        ai.save_settings("openrouter", ai.settings()["models"].get("openrouter", ""))
        good, say = True, "C'est branché. Tu peux fermer cette page et revenir au terminal.<br><br>Connected. Close this page and go back to the terminal."
    except ValueError:
        good, say = False, "La connexion n'a pas abouti. Recommence depuis le terminal.<br><br>The connection failed. Start again from the terminal."
    return Response(f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'><title>Terminal Open Source</title>"
                    f"<body style='margin:0;display:grid;place-items:center;height:100vh;background:#000;color:#fff;font:16px system-ui;text-align:center'><p>{say}</p>",
                    200 if good else 400, media_type="text/html", headers={"Referrer-Policy": "no-referrer", "Cache-Control": "no-store"})


class Model(BaseModel):
    name: str = Field(max_length=150)


@app.post("/api/jobs/ollama")
def job_ollama(q: Model):
    def work(tick):
        got = ollama.pull(q.name, tick)
        ai.save_settings("ollama", q.name)
        return got
    return submit("ollama", 100, work, apart=True)


class Wish(BaseModel):
    text: str = Field(max_length=ai.LONGEST)
    provider: str | None = None
    lang: str = "fr"
    current: dict | None = None
    before: list[str] = Field(default=[], max_length=50)


@app.post("/api/jobs/create")
def job_create(q: Wish):
    def work(tick):
        made = ai.create(q.text, q.provider, q.lang, q.current, q.before)
        flow_check(*reads(made.get("spec") or {}))
        return made
    return submit("create", 1, work)


_mine_lock = threading.Lock()


def _stored(name: str, empty):
    f = data.home() / name
    return json.loads(f.read_text()) if f.exists() else empty


def _store(name: str, value) -> None:
    f = data.home() / name
    tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value))
    data.swap(tmp, f)


def _mine() -> list[dict]:
    return _stored("strategies.json", [])


def _keep(rows: list[dict]) -> None:
    _store("strategies.json", rows)


def _about(sid: str, **new) -> None:
    """What goes with a saved strategy without being part of its rules: note, date, last measure. Called with the lock held."""
    notes = _stored("notes.json", {})
    notes[sid] = {**notes.get(sid, {}), **new}
    _store("notes.json", notes)


@app.get("/api/mine")
def mine():
    return _mine()


class Several(BaseModel):
    specs: list[dict] = Field(min_length=1, max_length=1000)


@app.post("/api/mine")
def mine_add(q: Several):
    new = [{**validate(s), "id": spec_id(s)} for s in q.specs]
    with _mine_lock:
        ids = {s["id"] for s in new}
        rows = [*new, *(s for s in _mine() if s["id"] not in ids)][:5000]
        _keep(rows)
        known, now = _stored("notes.json", {}), datetime.now(UTC).isoformat()
        _store("notes.json", {**{s["id"]: {"saved": now} for s in new}, **known})
    return {"count": len(rows)}


@app.post("/api/mine/{sid}/remove")
def mine_remove(sid: str):
    with _mine_lock:  # the note stays: saving the same rules again brings it back
        _keep([s for s in _mine() if s["id"] != sid])
    return {}


class Saved(BaseModel):
    spec: dict
    name: str = Field(min_length=1, max_length=120)
    note: str | None = Field(None, max_length=4000)
    replace: str | None = None


@app.get("/api/saved")
def saved():
    notes = _stored("notes.json", {})
    return Reply([{"spec": s, "note": "", "saved": None, "measure": None, **notes.get(s["id"], {})} for s in _mine()])


@app.post("/api/saved")
def save_one(q: Saved):
    """Keeps a strategy under a name. `replace` is the saved strategy that this one takes the place of."""
    if not q.name.strip():
        raise ValueError("give the strategy a name")
    spec = {**validate({k: v for k, v in q.spec.items() if k != "id"}), "name": q.name.strip()}
    spec["id"] = spec_id(spec)
    with _mine_lock:
        rows, notes = _mine(), _stored("notes.json", {})
        same = {spec["id"], q.replace}
        at = next((i for i, s in enumerate(rows) if s["id"] in same), 0)
        rows = [s for s in rows if s["id"] not in same]
        old = notes.get(q.replace or "", {}) | notes.get(spec["id"], {})
        _keep([*rows[:at], spec, *rows[at:]][:5000])
        _about(spec["id"], saved=old.get("saved") or datetime.now(UTC).isoformat(), note=old.get("note", "") if q.note is None else q.note.strip())
    return spec


class Measure(BaseModel):
    dataset: str
    ids: list[str] = Field(min_length=1, max_length=5000)
    money: Money = Money()
    unseen: float = Field(0.3, ge=0, le=0.6)


@app.post("/api/jobs/measure")
def job_measure(q: Measure):
    """The saved strategies on one market. The end of the period, kept unseen in the backtest, stays out of these figures."""
    df = cache_for(q.dataset).df
    cache = Cache(df.iloc[:len(df) - int(len(df) * q.unseen)].reset_index(drop=True))
    wanted = [s for s in _mine() if s["id"] in set(q.ids)]

    def work(tick):
        done = {}
        for i, s in enumerate(wanted):
            try:
                flow_check(*reads(s))
                r = run(s, cache, **q.money.split(q.dataset))
                m = {k: r.metrics.get(k) for k in ("total_return", "sharpe", "max_drawdown", "profit_factor", "win_rate", "trades")}
                curve = r.equity[np.linspace(0, len(r.equity) - 1, min(80, len(r.equity))).astype(int)]
                done[s["id"]] = clean({**m, "curve": (curve / q.money.cash).round(5).tolist(), "dataset": q.dataset, "on": datetime.now(UTC).isoformat(),
                                       "start": cache.df["timestamp"].iloc[0].isoformat(), "end": cache.df["timestamp"].iloc[-1].isoformat()})
            except (ValueError, PermissionError) as e:
                done[s["id"]] = {"error": str(e), "dataset": q.dataset, "on": datetime.now(UTC).isoformat()}
            tick(i + 1)
        with _mine_lock:
            for sid, m in done.items():
                _about(sid, measure=m)
        return {"count": len(done)}
    return submit("measure", max(1, len(wanted)), work)


class Period(Test):
    start: date | None = None
    end: date | None = None
    unseen: float = Field(0, ge=0, le=0.6)
    reveal: bool = False


def window(q: Period) -> tuple[Cache, int, int, int]:
    """The prices, the first and last bar this question may read, and the end of its period. The part kept aside is out until `reveal`."""
    cache = cache_for(q.dataset, q.spec)
    a, b, _, last = report.split_at(cache, *(d.isoformat() if d else None for d in (q.start, q.end)), q.unseen, q.reveal)
    return cache, a, b, last


def known(q: Period) -> tuple[Result, Cache]:
    """The backtest on the bars it may read: the same trades as the Backtest screen."""
    cache, a, b, _ = window(q)
    return report.tested(q.spec, cache, *q.money.split(q.dataset).values(), a, b)[:2]


def by_size(q: Period, scales=prop.SCALES) -> dict[float, Result]:
    """The same backtest with smaller and larger positions."""
    cache, a, b, _ = window(q)
    costs, account = q.money.split(q.dataset).values()
    return {float(s): report.tested(q.spec, cache, costs, prop.resized(account, s), a, b)[0] for s in scales}


def readable(q: Period) -> Cache:
    """Only the bars it may read, for the studies that run many backtests of their own."""
    cache, a, b, _ = window(q)
    return cache if (a, b) == (0, len(cache.df)) else Cache(cache.df.iloc[a:b].reset_index(drop=True))


@app.post("/api/backtest")
def do_backtest(q: Period):
    r = known(q)[0]
    step = max(1, len(r.equity) // 3000)
    idx = np.unique(np.r_[np.arange(0, len(r.equity), step), len(r.equity) - 1])
    return Reply({"metrics": r.metrics, "trades": r.trades_table(2000), "trades_total": len(r.trades), "tunables": [p.label for p in tunables(q.spec)],
                  "time": seconds(r.timestamps.iloc[idx]), "equity": r.equity[idx]})


@app.post("/api/sizing")
def sizing(q: Period):
    """What the same trades give when positions are smaller or larger."""
    return Reply(robust.sizing(known(q)[0]))


class Names(BaseModel):
    names: list[str] = Field(max_length=200)
    majors: bool = False
    without: list[str] = Field([], max_length=200)


@app.post("/api/correlation")
def correlated(q: Names):
    """Do these markets move together? One line per asset, daily changes, on the days they share."""
    for n in q.names:
        cache_for(n)  # refuses a name that is not a series of the terminal
    return Reply(correlation.study(q.names, q.majors, q.without))


@app.post("/api/report")
def do_report(q: Period):
    day = lambda d: d.isoformat() if d else None  # noqa: E731
    return Reply(report.full(q.spec, cache_for(q.dataset, q.spec), **q.money.split(q.dataset), start=day(q.start), end=day(q.end), unseen=q.unseen, reveal=q.reveal))


@app.post("/api/trades")
def do_trades(q: Period):
    """What the list of trades does not say: how they live, when they win, what other exits would have given."""
    day = lambda d: d.isoformat() if d else None  # noqa: E731
    return Reply(trades.review(q.spec, cache_for(q.dataset, q.spec), **q.money.split(q.dataset), start=day(q.start), end=day(q.end), unseen=q.unseen, reveal=q.reveal))


@app.post("/api/analysis")
def do_analysis(q: Period):
    return Reply(analysis.report(known(q)[0]))


class Draw(Period):
    method: str = "bootstrap"
    paths: int = Field(2000, ge=100, le=10_000)
    skip: float = Field(0, ge=0, le=0.9)
    limit: float = Field(0.2, gt=0, lt=1)


@app.post("/api/montecarlo")
def do_monte_carlo(q: Draw):
    return Reply(robust.monte_carlo(known(q)[0], q.method, q.paths, q.skip, q.limit))


@app.post("/api/regimes")
def do_regimes(q: Period):
    return Reply(robust.by_regime(*known(q)))


class Item(BaseModel):
    dataset: str
    spec: dict


class Portfolio(BaseModel):
    items: list[Item] = Field(min_length=2, max_length=30)
    method: str = "equal"
    money: Money = Money()
    unseen: float = Field(0.3, ge=0.1, le=0.6)
    reveal: bool = False


def share_days(items: list[Item], caches: list[Cache], when: pd.Timestamp, least: int):
    """Refuses with the names of the two markets in the way: the one that starts last, and the one whose days kept aside come first."""
    first = [c.df["timestamp"].iloc[0] for c in caches]
    if (when - max(first)).days >= least:
        return
    young, old = items[int(np.argmax(first))].dataset, items[int(np.argmin(first))].dataset
    say = lambda name: name.split("_", 1)[-1].rsplit("_", 1)[0]  # noqa: E731
    raise ValueError(f"Trop peu de jours en commun. {say(young)} commence le {max(first):%d/%m/%Y}, la période jamais vue commence le {when:%d/%m/%Y} à cause de {say(old)}. "
                     f"Charge plus d'historique pour {say(young)}, ou retire l'un des deux marchés.")


@app.post("/api/portfolio")
def do_portfolio(q: Portfolio):
    caches = [cache_for(i.dataset, i.spec) for i in q.items]
    results = [run(i.spec, c, **q.money.split(i.dataset)) for i, c in zip(q.items, caches, strict=True)]
    seal = min(c.df["timestamp"].iloc[len(c.df) - max(1, int(len(c.df) * q.unseen))] for c in caches)  # the first bar any of these screens keeps aside
    share_days(q.items, caches, seal, 30)
    return Reply(portfolio.combine(results, [str(i.spec.get("name", "?")) for i in q.items], q.method, 1 - q.unseen, q.reveal, seal))


# ---------------------------------------------------------------- macro

@app.get("/api/macro/{part}")
def get_macro(part: str):
    parts = {"calendar": macro.calendar, "mood": macro.mood, **MACRO_PAGES}
    if part not in parts:
        raise KeyError("unknown page")
    return Reply(parts[part]())


@app.post("/api/introspect")
def trades_map(q: Period):
    cache = readable(q)
    return Reply(introspect.overview(run(q.spec, cache, **q.money.split(q.dataset)), cache, signals(q.spec, cache)[1]))


class OneTrade(Period):
    k: int = Field(ge=0)


@app.post("/api/introspect/trade")
def one_trade(q: OneTrade):
    return Reply(introspect.explain(q.spec, readable(q), q.k, **q.money.split(q.dataset)))


class Rules(BaseModel):
    """Same fields as prop.Rules, checked. Everything is a share of the account size."""
    targets: list[float] = Field([0.10, 0.05], max_length=4)
    max_loss: float = Field(0.10, gt=0, le=1)
    drawdown: str = "static"
    drawdown_funded: str = ""
    lock: float | None = None
    lock_funded: float | None = None
    daily_loss: float = Field(0.05, ge=0, le=1)
    daily_ends_account: bool = True
    min_days: int = Field(4, ge=0, le=365)
    max_days: int = Field(0, ge=0, le=1000)
    consistency: float = Field(0, ge=0, le=1)
    consistency_funded: float = Field(0, ge=0, le=1)
    payout_days: int = Field(0, ge=0, le=365)
    payout_traded_days: int = Field(0, ge=0, le=365)
    payout_winning_days: int = Field(0, ge=0, le=365)
    payout_day_profit: float = Field(0, ge=0, le=1)
    payout_profit: float = Field(0, ge=0, le=1)
    payout_minimum: float = Field(0, ge=0, le=1)
    payout_cap: float = Field(0, ge=0, le=10)
    payout_part: float = Field(1, gt=0, le=1)
    payout_buffer: float = Field(0, ge=0, le=1)
    share: float = Field(0.8, ge=0, le=1)
    price: float = Field(0, ge=0, le=1)
    monthly: bool = False
    activation: float = Field(0, ge=0, le=1)
    refunded: bool = False

    def rules(self) -> prop.Rules:
        return prop.Rules(**{**self.model_dump(), "targets": tuple(self.targets)})


class PropTest(Period):
    rules: Rules = Rules()
    scale: float = Field(1, gt=0, le=20)
    part: Literal["all", "past", "unseen"] = "all"


@app.get("/api/prop")
def prop_accounts():
    book = prop.catalogue()
    return Reply({"checked_on": book["checked_on"], "limit": prop.LIMIT, "accounts": [{**a, "rules": asdict(r) if (r := prop.rules_of(a)) else None} for a in book["accounts"]]})


def replayed(at, scale: float, part: str, opened: bool, rules: prop.Rules) -> dict:
    """`at(size, opened)` is the backtest at a size, up to the days kept aside or beyond. These are not even played before they are opened."""
    sizes = {*(float(s) for s in prop.SCALES), float(scale)}
    runs = {s: prop.daily(at(s, False)) for s in sizes}
    past, calendar = runs[scale]
    days = {"past": past}
    if opened:
        full = {s: prop.daily(at(s, True)) for s in sizes}
        days["all"] = full[scale][0]
        days["unseen"] = prop.Days(*(x[len(past.ret):] for x in days["all"]))
    part = part if part in days else "past"
    by_part = {k: prop.challenge((d, calendar), rules) if len(d.ret) >= 30 else None for k, d in days.items()}
    if by_part[part] is None:
        raise ValueError("at least 30 days of history are needed")
    sized = {float(s): (runs if part == "past" else full)[float(s)] for s in prop.SCALES}
    if part == "unseen":
        sized = {s: (prop.Days(*(x[len(past.ret):] for x in d)), c) for s, (d, c) in sized.items()}
    return {**by_part[part], "part": part, "opened": "all" in days, "by_part": {k: v and {"pass": v["pass"], "days": v["days_of_history"]} for k, v in by_part.items()},
            "by_scale": prop.sizes(sized, rules)}


@app.post("/api/challenge")
def do_challenge(q: PropTest):
    rules = q.rules.rules()
    prices = market_library.used(q.dataset, q.account, rules, q.instrument)
    shut, wide = q.model_copy(update={"reveal": False}), q.model_copy(update={"reveal": True})
    return Reply({**replayed(lambda s, opened: by_size(wide if opened else shut, [s])[s], q.scale, q.part, q.reveal or not q.unseen, rules), **prices})


class Team(BaseModel):
    """One strategy or several, each on its own market, under the rules of one prop account."""
    items: list[Item] = Field(min_length=1, max_length=30)
    method: str = "risk_parity"
    money: Money = Money()
    unseen: float = Field(0.3, ge=0, le=0.6)
    reveal: bool = False
    start: date | None = None  # read for one strategy alone, as on the Backtest screen
    end: date | None = None
    rules: Rules = Rules()
    account: str | None = Field(None, max_length=120)
    instrument: Literal["future"] | None = None

    def seats(self) -> list[team.Seat]:
        """Each strategy with the costs of its own market. All of them stop at the first bar any market keeps aside."""
        caches = [cache_for(i.dataset, validate(i.spec)) for i in self.items]
        if len(caches) == 1:
            a, _, seal, last = report.split_at(caches[0], *(d.isoformat() if d else None for d in (self.start, self.end)), self.unseen, False)
            spans = [(a, seal, last)]
        elif self.unseen:
            when = min(c.df["timestamp"].iloc[len(c.df) - max(1, int(len(c.df) * self.unseen))] for c in caches)
            share_days(self.items, caches, when, 60)
            spans = [(0, int(c.df["timestamp"].searchsorted(when)), len(c.df)) for c in caches]
        else:
            spans = [(0, len(c.df), len(c.df)) for c in caches]
        if min(seal - a for a, seal, _ in spans) < 3:
            raise ValueError("Ces stratégies n'ont pas assez de jours en commun. Prends des marchés dont les prix couvrent la même période.")
        return [team.Seat(str(i.spec.get("name", "?")), i.dataset, i.spec, c, *self.money.split(i.dataset).values(), *span) for i, c, span in zip(self.items, caches, spans, strict=True)]

    def mix(self) -> tuple[team.Mix, dict | None]:
        if len(self.items) == 1:
            return team.alone(self.seats()[0]), None
        if len(self.items) < team.FEWEST:
            raise ValueError(f"Il faut au moins {team.FEWEST} stratégies dans le portefeuille.")
        return team.build(self.seats(), self.method)

    def prices(self) -> dict:
        return market_library.used(list(dict.fromkeys(i.dataset for i in self.items)), self.account, self.rules.rules(), self.instrument)


class TeamTest(Team):
    scale: float = Field(1, gt=0, le=20)
    part: Literal["all", "past", "unseen"] = "all"


@app.post("/api/challenge/team")
def do_team_challenge(q: TeamTest):
    rules, prices = q.rules.rules(), q.prices()
    mix, info = q.mix()
    out = replayed(mix.result, q.scale, q.part, q.reveal or not q.unseen, rules)
    if info:  # each one alone, on the learned days, with the size the account would give it
        for x, s in zip(info["kept"], mix.seats, strict=True):
            days, calendar = prop.daily(s.result())
            x["pass"] = float(prop.rates(days, rules, [1.0], 2000, calendar=calendar)[0]) if len(days.ret) >= 30 else None
            x["risk"], x["allocation"] = s.account.risk * x["size"], s.account.allocation * x["size"]
    return Reply({**out, "team": info, **prices})


# ---------------------------------------------------------------- long jobs

_pool = ThreadPoolExecutor(2, "job")
_jobs: OrderedDict[str, dict] = OrderedDict()
_stops: dict[str, threading.Event] = {}


class Stopped(BaseException):
    """The user stopped the job. Not an Exception: no `except Exception` on the way may swallow it."""


def submit(kind: str, total: int, work, apart: bool = False) -> dict:
    """Runs in the background, two at a time; `apart`: beside them, for a long download that must not hold back a backtest. `tell` moves the bar and feeds the journal and the drawing of the screen."""
    jid = uuid.uuid4().hex[:12]
    job = {"id": jid, "kind": kind, "state": "waiting", "stage": "", "done": 0, "total": total, "log": [], "paths": [], "rates": [], "points": [], "live": {}}
    _jobs[jid], halt = job, threading.Event()
    _stops[jid] = halt
    for old in [k for k, v in _jobs.items() if v["state"] in ("done", "failed", "cancelled")][:-20]:
        _jobs.pop(old, None)

    def tell(done: int, stage: str | None = None, log: tuple | None = None, path: dict | None = None, rate: float | None = None, point: list | None = None, live: dict | None = None):
        if halt.is_set():
            raise Stopped
        job["done"] = done
        if live:  # what the screen draws while it runs: each call replaces the keys it names
            job["live"] = {**job["live"], **live}
        if stage:
            job["stage"] = stage
        if log:
            job["log"] = [*job["log"], {"at": datetime.now(UTC).isoformat(), "kind": log[0], **log[1]}][-300:]
        if path:
            job["paths"] = [*job["paths"], path][-60:]
        if rate is not None:
            job["rates"].append(round(rate, 3))
        if point is not None and len(job["points"]) < 5000:
            job["points"].append(point)

    def go():
        if halt.is_set():
            job["state"] = "cancelled"
            _stops.pop(jid, None)
            return
        job["state"] = "running"
        try:
            job["result"] = clean(work(tell))
            job.update(state="done", done=total)
        except Stopped:
            job["state"] = "cancelled"
        except Exception as e:
            why = f"{e}" if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"
            halt.clear()
            tell(job["done"], log=("failed", {"why": why}))
            job.update(error=why, state="failed")
        finally:
            _stops.pop(jid, None)
    if apart:
        threading.Thread(target=go, daemon=True, name=kind).start()
    else:
        _pool.submit(go)
    return {"id": jid}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in _jobs:
        raise KeyError("unknown job")
    return Reply(_jobs[jid])


@app.post("/api/jobs/{jid}/cancel")
def job_cancel(jid: str):
    """Asks a job to stop. It does at its next step, and one that was waiting never starts."""
    if jid not in _jobs:
        raise KeyError("unknown job")
    if halt := _stops.get(jid):
        halt.set()
        if _jobs[jid]["state"] == "waiting":
            _jobs[jid]["state"] = "cancelled"
    return {"id": jid, "state": _jobs[jid]["state"]}


class Screen(BaseModel):
    dataset: str
    source: str = "random"
    count: int = Field(1000, ge=10, le=20_000)
    seed: int = Field(0, ge=0)
    min_trades: int = Field(30, ge=1)
    money: Money = Money()
    account: str | None = Field(None, max_length=120)
    instrument: Literal["future"] | None = None


@app.post("/api/jobs/screen")
def job_screen(q: Screen):
    prices, cache = market_library.used(q.dataset, q.account, None, q.instrument), cache_for(q.dataset)
    specs = library() if q.source == "library" else generate(q.count, q.seed, usable=drawable)
    return submit("screen", len(specs), lambda tick: {**research.screen(specs, cache, min_trades=q.min_trades, tell=tick, **q.money.split(q.dataset)), **prices})


class PropSearch(BaseModel):
    market: str | None = None
    dataset: str | None = None
    tf: str = "1h"
    count: int = Field(500, ge=50, le=5000)
    seed: int = Field(0, ge=0)
    style: str = "any"
    rules: Rules = Rules()
    money: Money = Money()
    account: str | None = Field(None, max_length=120)
    instrument: Literal["future"] | None = None


@app.post("/api/jobs/prop")
def job_prop(q: PropSearch):
    specs, rules = generate(q.count, q.seed, q.style, drawable), q.rules.rules()
    futures = q.instrument == "future" or market_library.account_kind(q.account, rules) == "futures"
    if q.dataset:
        market_library.used(q.dataset, q.account, rules, q.instrument)  # says now that these prices do not suit, not at the end of a queue
        if short := market_library.too_short([q.dataset]):
            raise ValueError(short)
    else:
        markets.plan(q.market or "nasdaq", q.tf, "futures" if futures else None)

    def work(tick):
        tick(0, stage="prices", log=("prices", {"market": q.dataset or q.market or "nasdaq", "tf": q.tf}))
        got = {"name": q.dataset, "note": None} if q.dataset else markets.long(q.market or "nasdaq", q.tf, "futures" if futures else None, lambda share: tick(0, live={"loading": share}))
        name = got["name"]
        prices = market_library.used(name, q.account, rules, q.instrument)
        if got["note"]:
            prices["data"]["warnings"].insert(0, got["note"])
        tick(0, live={"data": prices["data"]})
        out = prop.search(specs, cache_for(name), rules, tell=tick, **q.money.split(name))
        return {**out, "dataset": name, **prices}
    return submit("prop", len(specs), work)


@app.post("/api/jobs/firms")
def job_firms(q: Period):
    """The strategy on screen, in every account whose rules are known."""
    result = by_size(q)
    prices = market_library.used(q.dataset, None, None, q.instrument)
    suits = {k: {x: v for x, v in market_library.judge([q.dataset], k).items() if x != "proposals"} for k in ("futures", "cfd", "crypto")}
    return submit("firms", len(prop.catalogue()["accounts"]), lambda tick: {"rows": prop.compare(result, tell=tick), "suits": suits, **prices})


class PlanJob(Team):
    goal: Literal["pass", "fast", "money"] = "pass"
    rivals: bool = True


@app.post("/api/jobs/prop-plan")
def job_plan(q: PlanJob):
    """Tunes the account for one strategy or for the portfolio. See `prop_plan`."""
    rules, prices = q.rules.rules(), q.prices()
    mix, info = q.mix()
    book = prop.catalogue()["accounts"]
    here = next((a for a in book if a["id"] == q.account), None)
    others: dict[str, dict] = {}
    if q.rivals and here:  # one account per programme, the closest in size
        for a in sorted(book, key=lambda a: abs((a["size"] or 0) - (here["size"] or 0))):
            if a["kind"] == here["kind"] and prop.rules_of(a) and bool(a["targets"]) == bool(rules.targets):
                others.setdefault(a["firm"] + a["program"], a)
    rivals = {a["id"]: prop.rules_of(a) for a in others.values()}

    def work(tick):
        return {**prop_plan.search(mix, rules, q.goal, q.reveal or not q.unseen, rivals, tick), "team": info, **prices}
    return submit("prop-plan", prop_plan.steps(mix), work)


class Optim(Test):
    engine: str = "bayes_tpe"
    budget: int = Field(200, ge=10, le=5000)
    seed: int = 0
    min_trades: int = Field(30, ge=1)
    unseen: float = Field(0.3, ge=0.1, le=0.6)


@app.post("/api/tunables")
def get_tunables(q: Test):
    """The settings an optimiser would move, their range, and where they stand now."""
    cache_for(q.dataset, q.spec)
    spec = validate(q.spec)
    return [{"label": p.label, "low": p.low, "high": p.high, "integer": p.integer, "value": setting_value(spec, p.paths[0])} for p in tunables(spec)]


@app.post("/api/jobs/optimize")
def job_optimize(q: Optim):
    cache = cache_for(q.dataset, q.spec)
    validate(q.spec)
    prices = market_library.used(q.dataset, q.account, None, q.instrument)
    return submit("optimize", q.budget, lambda tick: {
        **optimize(q.spec, cache, q.engine, q.budget, q.seed, 1 - q.unseen, min_trades=q.min_trades, tell=tick, relief=True, **q.money.split(q.dataset)), **prices})


@app.post("/api/jobs/compare")
def job_compare(q: Optim):
    """Same strategy, same budget, every engine. The part kept aside stays closed: the engines are told apart on the end of the learned part."""
    cache = cache_for(q.dataset, q.spec)
    cache = Cache(cache.df.iloc[:report.split_at(cache, unseen=q.unseen)[1]].reset_index(drop=True))
    validate(q.spec)
    prices = market_library.used(q.dataset, q.account, None, q.instrument)

    def work(tick):
        rows = []
        for i, e in enumerate(ENGINES):
            r = optimize(q.spec, cache, e, min(q.budget, 500), q.seed, 1 - q.unseen, min_trades=q.min_trades, **q.money.split(q.dataset))
            rows.append({k: r[k] for k in ("engine", "distinct", "train_sharpe", "test_sharpe", "deflated_sharpe", "spec", "enough_trades")})
            tick(i + 1, stage="compare", log=("engine", {"name": e, "train": r["train_sharpe"], "test": r["test_sharpe"]}))
        return {"rows": rows, **prices}
    return submit("compare", len(ENGINES), work)


class Walk(Optim):
    folds: int = Field(5, ge=2, le=20)


@app.post("/api/jobs/walkforward")
def job_walk(q: Walk):
    cache = cache_for(q.dataset, q.spec)
    cache = Cache(cache.df.iloc[:report.split_at(cache, unseen=q.unseen)[1]].reset_index(drop=True))
    validate(q.spec)
    prices = market_library.used(q.dataset, q.account, None, q.instrument)
    return submit("walkforward", q.folds, lambda tick: {**research.walk_forward(q.spec, cache, q.folds, q.engine, q.budget, q.seed, tell=tick, **q.money.split(q.dataset)), **prices})


class Solid(Period):
    tries: int = Field(1, ge=1, le=1_000_000)


@app.post("/api/jobs/robust")
def job_robust(q: Solid):
    validate(q.spec)
    cache = readable(q)
    prices = market_library.used(q.dataset, q.account, None, q.instrument)
    return submit("robust", robust.steps(q.spec), lambda tick: {**robust.full(q.spec, cache, tries=q.tries, progress=tick, **q.money.split(q.dataset)), **prices})


# ---------------------------------------------------------------- paper trading

class PaperStart(BaseModel):
    spec: dict
    connector: str
    symbol: str
    tf: str
    money: Money = Money()


@app.get("/api/paper")
def paper_list():
    linked = broker.links()
    return Reply([{**s, "error": paper.errors.get(sid), "armed": bool(linked.get(sid, {}).get("armed"))} for sid, s in paper.sessions().items()])


@app.post("/api/paper")
def paper_start(q: PaperStart):
    flow_check(*reads(q.spec))
    return {"id": paper.start(q.spec, q.connector, q.symbol.strip(), q.tf, q.money.model_dump())}


@app.get("/api/paper/{sid}")
def paper_get(sid: str):
    return Reply({**paper.refresh(sid), "link": broker.links().get(sid)})


@app.post("/api/paper/{sid}/stop")
def paper_stop(sid: str):
    if broker.links().get(sid, {}).get("armed"):
        broker.disarm(sid, why="Session stopped")
    paper.stop(sid)
    return {"stopped": sid}


@app.get("/api/brokers")
def brokers():
    return broker.available()


@app.post("/api/brokers/{name}/test")
def broker_test(name: str):
    """Reads the demo account. Sends nothing."""
    return Reply(broker.connect(name).account())


class Arm(BaseModel):
    max_amount: float = Field(gt=0)
    max_loss: float = Field(gt=0)


@app.post("/api/paper/{sid}/resume")
def paper_resume(sid: str):
    paper.resume(sid)
    return {"ok": True}


@app.post("/api/paper/{sid}/arm")
def paper_arm(sid: str, q: Arm):
    return Reply(broker.arm(sid, q.max_amount, q.max_loss))


@app.post("/api/paper/{sid}/disarm")
def paper_disarm(sid: str):
    return Reply(broker.disarm(sid))


# ---------------------------------------------------------------- what the user is looking at, for the AI assistant

class View(BaseModel):
    dataset: str | None = None
    indicators: list[dict] = Field([], max_length=30)
    strategy: dict | None = None
    money: Money = Money()
    unseen: float = Field(0.3, ge=0, le=0.6)


@app.post("/api/view")
def set_view(v: View):
    f = data.home() / "view.json"
    tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(v.model_dump()))
    data.swap(tmp, f)
    return {}


STATIC = Path(__file__).parent / "static"
STARTED = int(time.time())  # a page opened before the last start may be out of date


from . import alerts  # noqa: E402
from .routes import ALL as _MORE  # noqa: E402  (these files use the helpers above)

for _router in _MORE:
    app.include_router(_router)


@app.get("/{path:path}", include_in_schema=False)
def front(path: str):
    if path.startswith("api/"):
        raise KeyError("unknown address")
    target = (STATIC / path).resolve()
    if path and target.is_file() and target.is_relative_to(STATIC.resolve()):
        return FileResponse(target)
    if (STATIC / "index.html").exists():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})  # after an update, the browser must not show the old screens
    return JSONResponse({"detail": "interface not built: run npm install && npm run build in ui/"}, 404)


def gather_free() -> dict:
    """One download of the free markets at a time, whoever asks."""
    running = next((j for j in _jobs.values() if j["kind"] == "gather" and j["state"] in ("waiting", "running")), None)
    if running:
        return {"id": running["id"]}

    def work(tell):
        out = market_library.gather(tell)
        if out.get("again"):
            later = threading.Timer(out["again"], lambda: market_library.gathering() == "on" and gather_free())
            later.daemon = True
            later.start()
        return out
    return submit("gather", 100, work, apart=True)


def _answers(url: str) -> bool:
    import httpx
    try:
        return "indicators" in httpx.get(f"{url}/api/status", timeout=1.5, trust_env=False).json()
    except (httpx.HTTPError, ValueError):
        return False


def _leave(code: int, followers: list, wait: float = 5) -> None:
    """Ends the program now. A plain exit would wait for every file still queued in a download: half an hour on the first day, with the new version stuck behind it."""
    for halt in list(_stops.values()):
        halt.set()
    end = time.monotonic() + wait  # what is being written gets the time to finish
    for t in followers:
        t.join(max(0, end - time.monotonic()))
    while _stops and time.monotonic() < end:
        time.sleep(0.05)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _proven(server, stop: threading.Event) -> None:
    """A new version is kept once it answers."""
    while not server.started:
        if server.should_exit or stop.wait(0.1):
            return
    update.started()


def main() -> None:
    import uvicorn
    p = argparse.ArgumentParser(prog="openterminal")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--no-download", action="store_true", help="do not fetch the free markets at the first start")
    p.add_argument("--window", action="store_true", help="open in its own window (pip install 'terminal-open-source[desktop]')")
    p.add_argument("--check", action="store_true", help="load everything, then leave: used by the installer before it trusts a version")
    a = p.parse_args()
    if a.check:
        if not (STATIC / "index.html").exists():
            raise SystemExit("the interface is missing from this build")
        Cache(connectors.demo("DEMO", "1h", 300)).get("RSI")
        print(f"{__version__} ok")
        return
    url = f"http://127.0.0.1:{a.port}"
    if _answers(url):  # opened twice: show the one that runs
        print(f"already open: {url}")
        if not a.no_browser:
            webbrowser.open(url)
        return
    update.open_home()
    first = not data.names()
    if first:
        data.save("demo_DEMO_1h", connectors.demo("DEMO", "1h", 8000))
    if not a.no_download and (first or market_library.gathering() == "on"):
        gather_free()
    broker.disarm_all()
    stop = threading.Event()
    followers = [threading.Thread(target=paper.follow, args=(stop, broker.tick), daemon=True, name="live"), threading.Thread(target=alerts.follow, args=(stop,), daemon=True, name="alerts")]
    for t in followers:
        t.start()
    server = app.state.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=a.port, log_level="warning", timeout_graceful_shutdown=5))
    threading.Thread(target=_proven, args=(server, stop), daemon=True, name="proven").start()
    if a.window:
        try:
            import webview
        except ImportError:
            p.error("--window needs pywebview: pip install 'terminal-open-source[desktop]'")
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        while not server.started and t.is_alive():
            time.sleep(0.05)
        if not server.started:
            raise SystemExit(f"port {a.port} is already used: try --port")
        webview.create_window("Terminal Open Source", url, width=1500, height=940, background_color="#05070c")
        webview.start()
        server.should_exit = True
        t.join(5)
    else:
        if not a.no_browser:
            threading.Timer(1.0, webbrowser.open, [url]).start()
        server.run()
    stop.set()
    if getattr(app.state, "restart", False):
        _leave(update.RESTART, followers)


if __name__ == "__main__":
    main()
