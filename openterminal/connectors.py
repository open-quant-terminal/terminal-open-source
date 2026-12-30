"""Data connectors. Each user brings their own keys; no market data ships with the project."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta
from urllib.parse import quote

import httpx
import numpy as np
import pandas as pd
from ccxt.base.errors import NetworkError

from . import feeds
from .common import _keys_file, _saved, closed_only, forming, get_key, has_key, tell  # noqa: F401  (has_key is used through this module)
from .data import TIMEFRAMES, day_bars, normalize, read_csv


@dataclass(frozen=True)
class Connector:
    id: str
    label: str
    note: str
    keys: tuple[str, ...]
    example: str
    fetch: Callable[[str, str, int], pd.DataFrame]
    group: str = "free"
    every: int = 0             # seconds between two refreshes of a live chart, 0 = this source is not meant for it
    popular: tuple[str, ...] = ()
    page: str = ""             # where the user gets a key or reads the rules
    most: int = 200_000        # bars one request for "everything" may ask. 0: never automatic, the source bills or rations what is read
    since: Callable[[str, str, pd.Timestamp], pd.DataFrame] | None = None  # closed bars opened after a time, for a source that rations what is read
    older: Callable[[str, str, pd.Timestamp], Iterator[pd.DataFrame]] | None = None  # history before a time, newest piece first


until: ContextVar = ContextVar("until", default=None)  # a source that pages by date reads the bars before this time instead of the last ones


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


EXTRA_KEYS = ("FRED_API_KEY", "ANTHROPIC_API_KEY", "AI_API_KEY")


def set_key(name: str, value: str) -> None:
    if name not in {*EXTRA_KEYS, *(k for c in CONNECTORS.values() for k in c.keys)}:
        raise ValueError("unknown key name")
    f = _keys_file()
    keys = _saved()
    if f.exists() and not keys and f.read_text().strip() not in ("", "{}"):  # damaged: put aside, not erased
        f.replace(f.with_suffix(".damaged"))
    if value.strip():
        keys[name] = value.strip()
    else:
        keys.pop(name, None)
    tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as out:
        json.dump(keys, out)
    tmp.replace(f)
    feeds.TOKENS.clear()  # the next request logs in with the new key


# ---------------------------------------------------------------- sources

def demo(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """Synthetic random walk with volatility clustering. It has no edge, by construction."""
    rng = np.random.default_rng(abs(hash_text(symbol)) % 2**32)
    sub = 8
    vol = np.empty(bars)
    v = 1.0
    shocks = rng.normal(size=bars)
    for i in range(bars):
        v = 0.94 * v + 0.06 * (1 + 0.9 * abs(shocks[i]))
        vol[i] = v
    scale = 0.012 * np.sqrt(TIMEFRAMES[tf] / 86400)
    steps = rng.normal(size=(bars, sub)) * (vol * scale / np.sqrt(sub))[:, None]
    path = 100 * np.exp(np.cumsum(steps.ravel()) - np.cumsum(np.repeat((vol * scale) ** 2 / (2 * sub), sub)))
    path = path.reshape(bars, sub)
    opens = np.r_[100.0, path[:-1, -1]]
    end = pd.Timestamp("2026-01-01", tz="UTC")
    return normalize(pd.DataFrame({
        "timestamp": pd.date_range(end=end, periods=bars, freq=f"{TIMEFRAMES[tf]}s"),
        "open": opens, "high": np.maximum(opens, path.max(axis=1)), "low": np.minimum(opens, path.min(axis=1)),
        "close": path[:, -1], "volume": rng.gamma(4, 250, bars) * vol}))


def hash_text(s: str) -> int:
    import zlib
    return zlib.crc32(s.encode())


YAHOO_DAYS = {"1m": 7, "5m": 59, "15m": 59, "30m": 59, "1h": 729, "4h": 729}


def false_opens(df: pd.DataFrame, step: int) -> pd.DataFrame:
    """Yahoo sometimes writes a wrong first price in a futures bar (30/10/2026, 19 h UTC: S&P and Nasdaq open 2.6 % and 4.7 % above the price of the second before, and are back at once).
    Such an open is replaced by the previous close when all is true: the bar follows the previous one without a hole, the open is an extreme of the bar, it is more than 1 % and
    twenty usual moves away, and the bar gives back two thirds of it or more. The extreme it had made is replaced too."""
    before, t = df["close"].shift(), df["timestamp"]
    jump = df["open"] / before - 1
    usual = (df["close"] / df["open"] - 1).abs().rolling(200, min_periods=20).median().shift()
    bad = ((t - t.shift()).dt.total_seconds().eq(step) & jump.abs().gt(0.01) & jump.abs().gt(20 * usual) & (df["close"] / before - 1).abs().lt(jump.abs() / 3)
           & (df["open"].eq(df["high"]) & jump.gt(0) | df["open"].eq(df["low"]) & jump.lt(0)))
    if not bad.any():
        return df
    df = df.assign(open=df["open"].where(~bad, before))
    ends = df[["open", "close"]]
    high, low = df["high"].where(~(bad & jump.gt(0)), ends.max(axis=1)), df["low"].where(~(bad & jump.lt(0)), ends.min(axis=1))
    return df.assign(high=np.maximum(high, ends.max(axis=1)), low=np.minimum(low, ends.min(axis=1)))


@feeds.by_hour
def yahoo(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """Futures follow one contract after the other, without any adjustment: a jump stays at each change. A daily futures bar goes from 18 h to 17 h in New York and closes
    at the settlement price, which can lie outside the prices traded: its range is then widened. Days without a price, or at a negative one (oil, April 2020), are left out.
    Daily bars of currencies: since the end of 2010 this source writes the opening price again as the close (1 bp apart, for days that move 50 bp). The close is therefore
    the open of the next day, which it equalled until then. A finished day without a next one yet is left out: Friday appears on Monday."""
    import yfinance as yf
    limit = YAHOO_DAYS.get(tf)
    raw = yf.Ticker(symbol).history(period=f"{limit}d" if limit else "max", interval=tf, auto_adjust=True)
    if raw.empty:
        raise ValueError(f"Yahoo returned nothing for {symbol}")
    raw = raw.reset_index().rename(columns={"Datetime": "timestamp", "Date": "timestamp"})[["timestamp", "Open", "High", "Low", "Close", "Volume"]]
    if tf == "1d" and symbol.upper().endswith("=X"):
        today = raw["timestamp"].iloc[-1].date() >= pd.Timestamp.now(raw["timestamp"].dt.tz).date()
        raw = raw.assign(Close=raw["Open"].shift(-1).fillna(raw["Close"])).iloc[:None if today else -1]
    price = raw[["Open", "High", "Low", "Close"]]
    good = (price > 0).all(axis=1)
    if tf == "1d" and good.any():
        raw = raw[good].assign(High=price.max(axis=1), Low=price.min(axis=1))
    df = normalize(raw)
    if symbol.upper().endswith("=F") and tf != "1d":
        if tf == "1h":  # on American half days this source only has four bars, opened at the half hour, and nothing else
            df = df[df["timestamp"].dt.minute == 0]
        df = false_opens(df.reset_index(drop=True), TIMEFRAMES[tf])
    return closed_only(day_bars(df) if tf == "1d" else df, tf).tail(bars).reset_index(drop=True)


# Exchanges that sent fresh BTC candles to scripts/check_feeds.py on 2026-12-30, without any account.
VENUES = tuple("""aster backpack bequant bigone binance binancecoinm binanceus binanceusdm bingx bit2me bitbank bitfinex bitget bithumb bitopro bitrue bitso bitstamp
bitteam bittrade bitvavo blofin btcturk btse bullish bybit bybiteu bybitid coinbase coinbaseexchange coinbaseinternational coinsph cryptocom deepcoin
delta deribit derive digifinex dydx extended fmfwio foxbit gate gateeu gemini grvt hashkey hibachi hitbtc hollaex htx hyperliquid indodax kraken
krakenfutures kucoin kucoinfutures lbank lighter mercado mexc myokx okx okxus onetrading p2b pacifica phemex poloniex revolutx tokocrypto toobit upbit
weex whitebit woo xt""".split())
_moved: set[tuple[str, str]] = set()  # (exchange, timeframe) whose bars do not open on the UTC grid
SHALLOW = {"kraken": 720, "hyperliquid": 5000}  # some exchanges only publish their last bars, whatever is asked
TESTABLE = 1000  # below that many bars, a source is good for live prices and not for a backtest
_exchanges: dict[str, tuple] = {}
_guard = threading.Lock()


def exchange(venue: str) -> tuple:
    """One connection per exchange, kept open: its list of markets is long to load. Returns (exchange, lock)."""
    import ccxt
    if venue not in ccxt.exchanges:
        raise ValueError(f"unknown exchange: {venue}")
    with _guard:
        if venue not in _exchanges:
            _exchanges[venue] = (getattr(ccxt, venue)({"enableRateLimit": True, "timeout": 20000}), threading.Lock())
        return _exchanges[venue]


def crypto(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    venue, _, pair = symbol.partition(":")
    if not pair:
        venue, pair = "binance", symbol
    venue = venue.lower()
    if venue == "hyperliquid" and ":" in pair:
        return feeds.hyperliquid(pair, tf, bars)
    ex, lock = exchange(venue)
    if tf in ("4h", "1d") and "1h" in (ex.timeframes or {}) and (tf not in ex.timeframes or (venue, tf) in _moved):
        n = TIMEFRAMES[tf] // 3600  # some open their day at 8 h or 16 h UTC, some have no 4h bar: rebuilt from the hours, like every other source
        return feeds.four_hours(crypto(symbol, "1h", min(bars * n + n, 60_000)), bars, tf)
    if tf not in (ex.timeframes or {}):
        raise ValueError(f"{venue} has no {tf} bars")
    step = TIMEFRAMES[tf] * 1000
    now = ex.milliseconds() if until.get() is None else int(until.get().timestamp() * 1000)
    since = now - (bars + 1) * step
    rows: dict[int, list] = {}

    def read(at: float, limit: int = 1000 if venue in ("binance", "bybit") else 500) -> list:
        for left in (2, 1, 0):  # a long history is hundreds of requests: one that fails is asked again
            try:
                return [r for r in ex.fetch_ohlcv(pair, tf, since=int(at), limit=limit) if r[0] not in rows and r[0] <= now and None not in r[:5]]
            except NetworkError:
                if not left:
                    raise
                time.sleep(1)
    with lock:
        ex.load_markets()
        if pair not in ex.markets:
            base = pair.split("/")[0].upper()
            near = [m for m in ex.markets if m.startswith(base + "/")][:6]
            raise ValueError(f"{venue} does not list {pair}" + (f". It has: {', '.join(near)}" if near else ""))
        first, ahead, empty = since, tell.get(), 0
        if bars > 20_000 and not read(since):  # asked from before the listing: some venues answer nothing at all, the first bar is searched
            low = since
            high = now - 300 * step
            while high - low > 200 * step:
                mid = (low + high) / 2
                low, high = (low, mid) if read(mid) else (mid, high)
            first = since = high
        while len(rows) <= bars + 1 and since <= now:  # some venues refuse a page that starts in the future
            page = read(since)
            if page:
                rows.update({r[0]: r for r in page})
                since, empty = max(rows) + step, 0
            else:  # a hole in what the venue kept: the search goes on further, with longer and longer steps
                empty += 1
                since += 250 * step * 2 ** min(empty - 1, 6)
                if empty > 40:
                    break
            if ahead:
                start = max(first, min(rows))
                ahead(min(1.0, (since - start) / max(1, now - start)))
    if not rows:
        raise ValueError(f"{venue} returned nothing for {pair}")
    keys = sorted(rows)
    cut = max((i for i in range(1, len(keys)) if keys[i] - keys[i - 1] > 30 * 86_400_000), default=0)  # a few lost bars, then months of nothing: they are left out
    if any(k % step for k in keys[-3:]) and tf in ("4h", "1d") and "1h" in ex.timeframes:
        _moved.add((venue, tf))
        return crypto(symbol, tf, bars)
    df = pd.DataFrame([rows[k][:6] for k in keys[cut:]], columns=["timestamp", "open", "high", "low", "close", "volume"])
    return closed_only(normalize(df), tf).tail(bars).reset_index(drop=True)


LSE = "https://download.londonstrategicedge.com"


LSE_SAYS = {"key-unknown": "cette clé n'est pas reconnue. Copie-la de nouveau depuis ton compte", "key-missing": "aucune clé n'a été envoyée",
            "plan-required": "ce marché n'est pas dans ton offre", "market-not-in-plan": "ce marché n'est pas dans ton offre", "level-required": "ce marché n'est pas dans ton offre",
            "history-limit": "ton offre ne remonte pas aussi loin", "export-too-wide": "trop d'historique en une demande. Demande moins de bougies",
            "rows-exhausted": "ta clé a utilisé toutes ses lignes du jour. Elle repart après minuit UTC", 
            "allowance-exhausted": "ta clé a utilisé son volume de la semaine. Elle repart lundi à minuit UTC",
            "calls-exhausted": "trop de demandes cette minute. Réessaie dans un instant", "exports-busy": "ta clé télécharge déjà autre chose. Réessaie dans un instant",
            "connections-exhausted": "ta clé télécharge déjà autre chose. Réessaie dans un instant", "data-unavailable": "aucun prix pour ce marché sur cette période",
            "symbol-unknown": "symbole inconnu. Choisis-le dans la liste", "pair-unknown": "symbole inconnu. Choisis-le dans la liste", "market-unknown": "marché inconnu. Choisis-le dans la liste"}
LSE_SOON = ("calls-exhausted", "exports-busy", "connections-exhausted")
LSE_WINDOW = 360        # days per export: 518 400 minutes at most, far under the 2.5 million one export may read
LSE_RESERVE = 0.5       # share of the daily rows never touched, for the other programs that use the same key. OPENTERMINAL_LSE_RESERVE changes it
LSE_ROWS = {"crypto": 1440, "forex": 1030, "commodities": 1000, "indices": 1000, "futures": 1000}  # minutes a day, weekends included in the average
LSE_YEARS = 10
_lse_busy = threading.Lock()  # one export at a time
_lse_usage: list = []         # [when it was read, the answer]
_lse_first: dict[str, str] = {}
_lse_last: dict[tuple, tuple] = {}


class SourceLimit(ValueError):
    """The source, or the reserve, says stop. `wait`: seconds before it is worth asking again."""
    def __init__(self, text: str, code: str = "", wait: float = 60):
        super().__init__(text)
        self.code, self.wait = code, wait


def lse_client() -> httpx.Client:
    return httpx.Client(base_url=LSE, headers={"X-API-Key": get_key("LSE_API_KEY")}, timeout=120)


def lse_ask(http: httpx.Client, path: str, params: dict | None = None, patient: bool = False) -> httpx.Response:
    """Says in plain words why the source refused. `patient`: a long download waits its turn, a live session comes back later."""
    for left in (3, 2, 1, 0) if patient else (0,):
        r = http.get(path, params=params)
        if not r.is_error:
            return r
        try:
            body = r.json()
        except ValueError:
            body = {}
        body = body if isinstance(body, dict) else {}
        code = body.get("code") or ""
        soon = code in LSE_SOON or (r.status_code == 429 and code not in ("rows-exhausted", "allowance-exhausted"))
        after = r.headers.get("Retry-After", "")
        wait = min(float(after), 3600.0) if after.replace(".", "", 1).isdigit() else 30.0
        if left and (soon or r.status_code >= 500) and wait <= 120:
            time.sleep(wait)
            continue
        text = f"London Strategic Edge, {LSE_SAYS.get(code) or ('trop de demandes. Réessaie dans un instant' if soon else body.get('message') or f'erreur {r.status_code}')}."
        if soon or code in ("rows-exhausted", "allowance-exhausted"):
            raise SourceLimit(text, code or "calls-exhausted", wait if soon else min(3600.0, _to_midnight()))
        raise SourceRefusal(text, code)


class SourceRefusal(ValueError):
    def __init__(self, text: str, code: str = ""):
        super().__init__(text)
        self.code = code


def _to_midnight() -> float:
    return (_now().normalize() + pd.Timedelta(days=1, seconds=60) - _now()).total_seconds()


def lse_reserve() -> float:
    try:
        return min(1.0, max(0.0, float(os.environ.get("OPENTERMINAL_LSE_RESERVE", LSE_RESERVE))))
    except ValueError:
        return LSE_RESERVE


def lse_usage(http: httpx.Client, age: float = 0) -> dict:
    """What the key has used today. Asking reads no row. `age`: seconds an earlier answer stays good."""
    now = _now()
    if not _lse_usage or not 0 <= (now - _lse_usage[0]).total_seconds() < age or _lse_usage[0].date() != now.date():
        _lse_usage[:] = [now, lse_ask(http, "/v3/usage").json()]
    return _lse_usage[1]


def lse_left(u: dict) -> float:
    """Rows this terminal may still read today, once the share of the other programs is set aside."""
    rows = u.get("rows") if isinstance(u.get("rows"), dict) else {}
    if not rows.get("per_day"):
        if str(u.get("plan") or "free").lower() == "free":
            raise SourceLimit("London Strategic Edge ne dit pas combien de lignes il reste sur ta clé. Rien n'est lu, pour ne pas gêner tes autres programmes.", "usage-unknown", 900)
        return float("inf")
    return rows["per_day"] * (1 - lse_reserve()) - (rows.get("used_today") or 0)


def lse_export(symbol: str, tf: str, start: pd.Timestamp, end: pd.Timestamp, patient: bool = False) -> pd.DataFrame | None:
    """Closed bars opened from `start` (included) to `end` (excluded). None: nothing was quoted. The source counts the minutes read, whatever the timeframe."""
    market, _, name = symbol.partition(":")
    if not name:
        raise ValueError("Écris le marché puis le symbole, par exemple forex:EUR_USD.")
    need = max(1, int(np.ceil((end - start).total_seconds() / 60)))
    params = {"market": market, "symbol": name, "timeframe": tf, "from": f"{start:%Y-%m-%d %H:%M:%S}", "to": f"{end:%Y-%m-%d %H:%M:%S}", "format": "csv", "adjusted": "1", "data": "candles"}
    if not _lse_busy.acquire(timeout=600 if patient else 5):
        raise SourceLimit("Un autre téléchargement London Strategic Edge est en cours. La lecture reprend juste après.", "exports-busy", 30)
    try:
        with lse_client() as http:
            u = lse_usage(http, 0 if need > 20_000 else 600)
            if str(u.get("plan") or "free").lower() == "free" and (not (u.get("rows") or {}).get("per_day") or need > lse_left(u)):  # never refused on an old answer
                u = lse_usage(http)
            if need > lse_left(u):
                raise SourceLimit(f"La part du jour de ce terminal est utilisée chez London Strategic Edge. {lse_reserve():.0%} de tes lignes restent gardées pour tes autres programmes. "
                                  "La lecture reprend après minuit UTC.", "reserve", min(3600.0, _to_midnight()))
            try:
                r = lse_ask(http, "/v3/export", params, patient)
                if r.status_code == 202:
                    job = r.json()["job_id"]
                    for _ in range(200 if patient else 10):
                        info = lse_ask(http, f"/v3/jobs/{quote(str(job), safe='')}", patient=patient).json()
                        if info.get("status") == "ready":
                            break
                        if info.get("status") in ("failed", "expired"):
                            if "no stored data" in str(info.get("error")):
                                return None
                            raise ValueError("London Strategic Edge n'a pas pu préparer cet historique. Réessaie plus tard.")
                        time.sleep(3)
                    else:
                        raise SourceLimit("London Strategic Edge prépare encore ces prix. Réessaie dans un instant.", "pending", 60)
                    r = lse_ask(http, f"/v3/jobs/{quote(str(job), safe='')}/file", patient=patient)
            except SourceRefusal as e:
                if e.code in ("data-unavailable", "date-not-trading"):
                    return None
                raise
            if isinstance(u.get("rows"), dict):  # until the next answer, this reading is counted at its highest price
                u["rows"]["used_today"] = (u["rows"].get("used_today") or 0) + need
    finally:
        _lse_busy.release()
    if b"\n" not in r.content.strip():  # a title and nothing else
        return None
    df = read_csv(r.content)
    df = df[(df["timestamp"] >= start) & (df["timestamp"] < end)]
    df = closed_only(df, tf, _now())
    return df if len(df) else None


def lse_markets() -> list[dict]:
    """Markets this key can read as candles. Listing reads no row of the daily allowance."""
    with lse_client() as http:
        found = lse_ask(http, "/v3/markets").json()["markets"]
    return [{"id": m["folder"], "label": m.get("label") or m.get("name") or m["folder"], "size": m.get("pairs"), "open": m.get("allowed") is not False}
            for m in found if (m.get("capabilities") or {}).get("candles", True) and m.get("enabled") is not False]


def lse_symbols(market: str, q: str, offset: int = 0, limit: int = 60) -> dict:
    params = {"limit": limit, "offset": offset, "sort": "popular", **({"market": market} if market else {}), **({"q": q} if q else {})}
    with lse_client() as http:
        r = lse_ask(http, "/v3/pairs", params).json()

    def day(p, *names):
        found = next((str(p[k]) for k in names if p.get(k)), "")
        return found[:10] if re.match(r"\d{4}-\d{2}-\d{2}", found) else ""
    return {"total": r.get("total"), "symbols": [{"id": f"{p.get('folder') or market}:{p['symbol']}", "label": p["symbol"], "name": p.get("name") or "", "market": p.get("folder") or market,
                                                  "from": day(p, "tick_first", "listed_date"), "until": day(p, "delisted_date") if p.get("active") is False else ""} for p in r["pairs"]]}


def duka_markets() -> list[dict]:
    kinds = [k for _, k, _, _ in feeds.DUKA.values()]
    names = {"indices": "Indices", "forex": "Forex", "metals": "Métaux", "energy": "Énergie", "stocks": "Actions et ETF"}
    return [{"id": k, "label": v, "size": kinds.count(k), "open": True} for k, v in names.items()]


def duka_symbols(market: str, q: str, offset: int = 0, limit: int = 60) -> dict:
    short: dict[str, list[str]] = {}
    for k, v in feeds.DUKA_NAMES.items():
        short.setdefault(v, []).append(k)
    want = q.strip().upper().replace("/", "")
    hits = [{"id": (short.get(n) or [n])[0], "label": (short.get(n) or [n])[0], "name": label, "market": kind, "from": f"{year}-01-01", "until": ""} for n, (label, kind, _, year) in feeds.DUKA.items()
            if market in ("", kind) and want in " ".join((n, label.upper().replace("/", ""), *short.get(n, ())))]
    return {"total": len(hits), "symbols": hits[offset:offset + limit]}


HYPER_KINDS = {"crypto": "Crypto", "indices": "Indices", "stocks": "Actions", "metals": "Métaux", "energy": "Énergie", "forex": "Forex", "other": "Autres"}


def hyper_markets() -> list[dict]:
    from .openfeeds import hyper_perps
    rows = hyper_perps()["perps"]
    return [{"id": k, "label": v, "size": n, "open": True} for k, v in HYPER_KINDS.items() if (n := sum(r["kind"] == k for r in rows))]


def hyper_symbols(market: str, q: str, offset: int = 0, limit: int = 60) -> dict:
    from .openfeeds import hyper_perps
    want = q.strip().upper()
    hits = [{"id": r["coin"], "label": r["coin"], "name": r["place"], "market": r["kind"], "from": "", "until": ""} for r in hyper_perps()["perps"]
            if market in ("", r["kind"]) and want in r["coin"].upper()]
    return {"total": len(hits), "symbols": hits[offset:offset + limit]}


# Sources that publish the list of what they hold: (its markets, a search in one of them or in all).
CATALOGUES: dict[str, tuple[Callable[[], list[dict]], Callable[[str, str, int, int], dict]]] = {"lse": (lse_markets, lse_symbols), "dukascopy": (duka_markets, duka_symbols),
                                                                                                "hyperliquid": (hyper_markets, hyper_symbols)}


def lse_begin(symbol: str) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    """The first day the plan can read, and the first day the source announces for this symbol."""
    market, _, name = symbol.partition(":")
    with lse_client() as http:
        first = str((lse_usage(http, 600).get("data_history") or {}).get("first") or "")[:10]
    if symbol not in _lse_first:
        _lse_first[symbol] = next((p["from"] for p in lse_symbols(market, name)["symbols"] if p["id"] == symbol), "")
    floor = pd.Timestamp(first, tz="UTC") if re.fullmatch(r"\d{4}-\d{2}-\d{2}", first) else _now().normalize() - pd.DateOffset(years=LSE_YEARS)
    return floor, pd.Timestamp(_lse_first[symbol], tz="UTC") if _lse_first[symbol] else None


def lse_older(symbol: str, tf: str, end: pd.Timestamp) -> Iterator[pd.DataFrame]:
    """The whole history before `end`, one window after the other, the newest first. It ends at the real first price, or at the first day of the plan."""
    floor, first = lse_begin(symbol)
    start_from, ahead = end, tell.get()
    goal = max(floor, first) if first is not None else floor
    while end > floor:
        start = max(end - pd.Timedelta(days=LSE_WINDOW), floor)
        df = lse_export(symbol, tf, start, end, patient=True)
        if df is not None:
            yield df
        elif first is None or start <= first:  # nothing in a year, and nothing announced before
            break
        end = start
        if ahead:
            ahead(min(1.0, (start_from - end) / max(start_from - goal, pd.Timedelta(days=1))))


def lse_since(symbol: str, tf: str, after: pd.Timestamp) -> pd.DataFrame:
    """The closed bars opened after `after`, each asked once. The question stops at the last close: the forming bar is never read."""
    step = pd.Timedelta(seconds=TIMEFRAMES[tf])
    start = after + step
    stop = start + (_now() - start) // step * step
    seen = _lse_last.get((symbol, tf))
    if seen and seen[0] <= start and seen[1] == stop:  # the chart and a session follow the same market
        return seen[2][seen[2]["timestamp"] >= start].reset_index(drop=True)
    parts, at = [], start
    try:
        while at < stop:
            end = min(at + pd.Timedelta(days=LSE_WINDOW) // step * step, stop)
            df = lse_export(symbol, tf, at, end)
            if df is not None:
                parts.append(df)
            at = end
    except SourceLimit:
        if not parts:
            raise
    if not parts:
        return pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[ns, UTC]"), **{c: pd.Series(dtype="float64") for c in ("open", "high", "low", "close", "volume")}})
    out = normalize(pd.concat(parts, ignore_index=True))
    if at >= stop:
        _lse_last[symbol, tf] = (start, stop, out)
    return out


def lse(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """London Strategic Edge (not the London Stock Exchange). Symbol: market:symbol, e.g. forex:EUR_USD. The last `bars` bars, read by windows from the newest.
    When a limit is met, what was read is kept and `attrs["note"]` says where it stopped."""
    wide = 6 if "stocks" in symbol.partition(":")[0] and tf != "1d" else 1.6  # a stock is quoted 32 hours out of 168
    step, ahead = TIMEFRAMES[tf], tell.get()
    end = _now().ceil("min") if forming.get() else _now().floor(f"{step}s")
    with lse_client() as http:
        given = str((lse_usage(http, 600).get("data_history") or {}).get("first") or "")[:10]
    floor = pd.Timestamp(given, tz="UTC") if re.fullmatch(r"\d{4}-\d{2}-\d{2}", given) else _now().normalize() - pd.DateOffset(years=LSE_YEARS)
    parts, count, span, note, first = [], 0, 0.0, "", None
    while count < bars and end > floor:
        span = min(LSE_WINDOW * 86400.0, max((bars - count) * step * wide, 5 * 86400.0, 2 * span if not parts else 0))
        start = max(end - pd.Timedelta(seconds=span), floor).floor("D")
        try:
            df = lse_export(symbol, tf, start, end, patient=True)
            if df is None and first is None:
                first = lse_begin(symbol)[1]
        except SourceLimit as e:
            if not parts:
                raise
            note = f"{e} Historique lu depuis le {parts[-1]['timestamp'].iloc[0]:%d/%m/%Y}."
            break
        if df is not None:
            parts.append(df)
            count += len(df)
        elif start <= first if first is not None else span >= 300 * 86400:
            break
        end = start
        if ahead:
            ahead(min(1.0, count / bars))
    if not parts:
        raise ValueError(f"London Strategic Edge n'a aucun prix pour {symbol}.")
    out = normalize(pd.concat(parts[::-1], ignore_index=True)).tail(bars).reset_index(drop=True)
    if note:
        out.attrs["note"] = note
    return out


def lines(n: float) -> str:
    if n < 1e6:
        return f"{n:,.0f} lignes".replace(",", " ")
    return f"{n / 1e6:.1f} million{'s' if n >= 2e6 else ''} de lignes".replace(".", ",")


def lse_estimate(symbol: str, tf: str, start: str, end: str) -> dict:
    """What completing a series from `start` to `end` would read. The question itself reads no row."""
    floor, first = lse_begin(symbol)
    with lse_client() as http:
        u = lse_usage(http)
    goal, now = max(floor, first) if first is not None else floor, _now()
    old = max(0.0, (pd.Timestamp(start) - goal) / pd.Timedelta(days=1))
    new = max(0.0, (now - pd.Timestamp(end)) / pd.Timedelta(days=1))
    rows = round((old + new) * LSE_ROWS.get(symbol.partition(":")[0], 700 if "stocks" in symbol else 1440))
    left, per_day = lse_left(u), (u.get("rows") or {}).get("per_day")
    # A window is only opened when its highest price fits: 1440 minutes a day.
    most = LSE_WINDOW * 1440
    enough = left == float("inf") or rows <= left - (most if old > LSE_WINDOW else 0) or (old + new) * 1440 <= left
    daily = per_day * (1 - lse_reserve()) if per_day else None
    if old < 7 and new < 1:
        say = "Cette série contient déjà tout ce que ton offre permet de lire."
    elif not per_day:
        say = f"Environ {lines(rows)} à lire. Ton offre n'a pas de limite par jour."
    else:
        say = f"Environ {lines(rows)} à lire, soit {rows / per_day:.0%} de ta journée. " + (
            f"{lse_reserve():.0%} restent toujours gardés pour tes autres programmes." if enough else
            "Il n'en reste pas assez aujourd'hui. Ce qui est lu sera gardé et la suite reprendra après minuit UTC.")
    return {"metered": True, "rows": rows, "per_day": per_day, "used_today": (u.get("rows") or {}).get("used_today"), "share": rows / per_day if per_day else None,
            "left": max(0, int(left)) if per_day else None, "reserve": lse_reserve(), "enough": bool(enough), "days": max(1, int(np.ceil(rows / daily))) if daily else 1,
            "exports": int(np.ceil(old / LSE_WINDOW)) + (new > 0), "from": goal.date().isoformat(), "announced": first.date().isoformat() if first is not None else None,
            "plan": u.get("plan"), "say": say}


def _paged(name: str) -> Callable[[str, str, pd.Timestamp], Iterator[pd.DataFrame]]:
    """History before a date for a source whose own loop pages by date."""
    def older(symbol: str, tf: str, end: pd.Timestamp) -> Iterator[pd.DataFrame]:
        token = until.set(end)
        try:
            df = CONNECTORS[name].fetch(symbol, tf, deepest(name, symbol))
        except ValueError as e:
            if "returned nothing" in str(e):
                return
            raise
        finally:
            until.reset(token)
        yield df
    return older


def join(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Adds bars around a stored series. The stored bars win, except when the source has changed the scale of its prices since (a split): they are then put on the new scale.
    Both are already normalized: only the times are compared, nothing is sorted or checked again when the pieces follow each other."""
    a, b = (x["timestamp"].to_numpy("datetime64[ns]").view("int64") for x in (old, new))
    if not (len(a) and len(b) and (a[1:] > a[:-1]).all() and (b[1:] > b[:-1]).all()):
        old, new = (normalize(x) for x in (old, new))
        a, b = (x["timestamp"].to_numpy("datetime64[ns]").view("int64") for x in (old, new))
    at = np.searchsorted(a, b)
    same = a[np.minimum(at, len(a) - 1)] == b
    moved = False
    if same.sum() >= 2:
        ratio = new["close"].to_numpy()[same] / old["close"].to_numpy()[at[same]]
        low, mid, high = np.quantile(ratio, [0.1, 0.5, 0.9])
        if abs(mid - 1) > 0.002 and high - low < 0.001 * mid:
            old, moved = old.assign(**{c: old[c] * mid for c in ("open", "high", "low", "close")}), True
    before, after = (at == 0) & ~same, at == len(a)
    out = pd.concat([x for x in (new[before], old, new[after]) if len(x)], ignore_index=True)
    inside = ~(before | after | same)
    if inside.any():  # bars the stored series lacked in its middle
        out = normalize(pd.concat([out, new[inside]], ignore_index=True))
    return out, moved


def strange(old: pd.DataFrame, new: pd.DataFrame) -> bool:
    """An older piece that does not touch the series, at prices that have nothing to do with it: another market, or invented prices."""
    first, last = old.iloc[0], new.iloc[-1]
    return bool(first["timestamp"] - last["timestamp"] > pd.Timedelta(days=30) and not 1 / 3 < first["open"] / last["close"] < 3)


def lengthen(name: str, src: dict, reached: Callable[[pd.DataFrame], None] | None = None) -> dict:
    """Reads only what a stored series lacks: what came after its last bar, then what came before its first one. Each piece is put aside on disk as soon as it is read,
    and the series is written once, at the end, or when the download stops for any reason. After a power cut, the next call finds the pieces."""
    from . import data
    con, symbol, tf = CONNECTORS[src["connector"]], src["symbol"], src["tf"]
    lap = pd.Timedelta(days=15 if tf == "1d" else 4)  # bars read twice, to see if the scale of the prices has changed
    seen, kept = data.extent(name), data.load(name)
    before, repaired, moved, note, complete, pieces = len(kept), 0, False, None, True, data.aside(name)
    for p in pieces:  # left by a download that was cut
        df = pd.read_parquet(p)
        if not strange(kept, df) and df["timestamp"].iloc[0] <= kept["timestamp"].iloc[-1] and df["timestamp"].iloc[-1] >= kept["timestamp"].iloc[0]:
            kept, m = join(kept, df)
            moved = moved or m
    count = len(pieces)

    def keep(df: pd.DataFrame) -> None:
        nonlocal kept, repaired, moved, count
        if df.empty:
            return
        if strange(kept, df):
            raise ValueError("Les prix plus anciens reçus ne ressemblent pas à cette série. Ils n'ont pas été ajoutés.")
        df, n = data.repair(df)
        data.set_aside(name, count, df)
        count += 1
        kept, m = join(kept, df)
        repaired, moved = repaired + n, moved or m
        if reached:
            reached(kept)

    def settle() -> None:
        nonlocal kept
        if not count:
            return
        if data.extent(name) != seen:  # the live chart has added its last bars meanwhile
            stored = data.load(name)
            kept = pd.concat([kept, stored[stored["timestamp"] > kept["timestamp"].iloc[-1]]], ignore_index=True)
        data.save(name, kept)
        data.set_source(name, con.id, symbol, tf, repaired)
        for p in data.aside(name):
            p.unlink(missing_ok=True)
    try:
        behind = (_now() - kept["timestamp"].iloc[-1]).total_seconds() / TIMEFRAMES[tf]
        if behind >= 2:
            if con.since:
                new = con.since(symbol, tf, kept["timestamp"].iloc[-1] - lap)
            else:
                new = con.fetch(symbol, tf, int(min(behind + 5 + lap.total_seconds() / TIMEFRAMES[tf], deepest(con.id, symbol))))
            if len(new) and new["timestamp"].iloc[0] > kept["timestamp"].iloc[-1] + max(pd.Timedelta(days=5), 3 * pd.Timedelta(seconds=TIMEFRAMES[tf])):
                raise ValueError("Cette série est trop ancienne pour être raccordée aux derniers prix. Charge-la de nouveau dans Connexions.")
            if len(new):
                keep(new)
        for df in con.older(symbol, tf, kept["timestamp"].iloc[0] + lap):
            keep(df[df["timestamp"] < kept["timestamp"].iloc[0] + lap])
    except SourceLimit as e:
        note, complete = f"{e} Historique gardé depuis le {kept['timestamp'].iloc[0]:%d/%m/%Y}. Relance pour continuer.", False
    finally:
        settle()
    if moved:
        note = " ".join(filter(None, (note, "La source a changé l'échelle de ses prix, sans doute après une division de l'action. Les anciennes bougies ont été mises à la même échelle.")))
    return {"before": before, "complete": complete, "note": note}


ALPACA_DATA = "https://data.alpaca.markets"
ALPACA_KEYS = ("ALPACA_KEY_ID", "ALPACA_SECRET_KEY")


def alpaca_headers() -> dict:
    return {"APCA-API-KEY-ID": get_key(ALPACA_KEYS[0]), "APCA-API-SECRET-KEY": get_key(ALPACA_KEYS[1])}


@feeds.by_hour
def alpaca(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """US stocks, free IEX feed, adjusted for splits."""
    frame = {"1m": "1Min", "5m": "5Min", "15m": "15Min", "30m": "30Min", "1h": "1Hour", "4h": "4Hour", "1d": "1Day"}[tf]
    # The market is open about 32 hours out of 168: ask for a wider window, then keep what was requested.
    end = until.get() or _now()
    start = end - timedelta(seconds=bars * TIMEFRAMES[tf] * (1.6 if tf == "1d" else 6) + 5 * 86400)
    params = {"timeframe": frame, "start": f"{start:%Y-%m-%dT%H:%M:%SZ}", "limit": 10000, "feed": "iex", "adjustment": "split",
              **({"end": f"{end:%Y-%m-%dT%H:%M:%SZ}"} if until.get() is not None else {})}
    rows: list = []
    with httpx.Client(base_url=ALPACA_DATA, headers=alpaca_headers(), timeout=30) as http:
        for _ in range(100):
            r = http.get(f"/v2/stocks/{quote(symbol.upper(), safe='')}/bars", params=params)
            r.raise_for_status()
            page = r.json()
            rows += page.get("bars") or []
            if not page.get("next_page_token"):
                break
            params["page_token"] = page["next_page_token"]
    if not rows:
        raise ValueError(f"Alpaca returned nothing for {symbol}")
    df = pd.DataFrame(rows)[["t", "o", "h", "l", "c", "v"]].rename(columns={"t": "timestamp"})
    df = normalize(df)
    return closed_only(day_bars(df) if tf == "1d" else df, tf).tail(bars).reset_index(drop=True)


OANDA = "https://api-fxpractice.oanda.com"
OANDA_KEYS = ("OANDA_TOKEN", "OANDA_ACCOUNT")


def oanda_headers() -> dict:
    return {"Authorization": f"Bearer {get_key(OANDA_KEYS[0])}", "Accept-Datetime-Format": "UNIX"}


@feeds.by_hour
def oanda(symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """Forex, indices and metals from an OANDA practice account, mid prices."""
    gran = {"1m": "M1", "5m": "M5", "15m": "M15", "30m": "M30", "1h": "H1", "4h": "H4", "1d": "D"}[tf]
    rows: list = []
    params: dict = {"granularity": gran, "price": "M", "dailyAlignment": 0, "alignmentTimezone": "UTC",
                    "count": min(bars + 1, 5000), **({"to": f"{until.get().timestamp():.0f}"} if until.get() is not None else {})}
    with httpx.Client(base_url=OANDA, headers=oanda_headers(), timeout=30) as http:
        while len(rows) < bars:
            r = http.get(f"/v3/instruments/{quote(symbol.upper(), safe='')}/candles", params=params)
            r.raise_for_status()
            page = [c for c in r.json()["candles"] if (c["complete"] or forming.get()) and (not rows or float(c["time"]) < float(rows[0]["time"]))]
            if not page:
                break
            rows = page + rows
            params["to"] = page[0]["time"]
    if not rows:
        raise ValueError(f"OANDA returned nothing for {symbol}")
    df = pd.DataFrame([{"timestamp": float(c["time"]), "open": c["mid"]["o"], "high": c["mid"]["h"], "low": c["mid"]["l"], "close": c["mid"]["c"],
                        "volume": c["volume"]} for c in rows])
    df = normalize(df)
    return (day_bars(df) if tf == "1d" else df).tail(bars).reset_index(drop=True)


STOCKS = ("SPY", "QQQ", "AAPL", "NVDA", "TSLA", "MSFT")
FX = ("EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "US100", "US500")
FUTURES = ("NQ", "ES", "MNQ", "MES", "GC", "CL")

CONNECTORS = {c.id: c for c in [
    Connector("crypto", "Plateformes crypto", "Public prices, exchange:pair", (), "binance:BTC/USDT", crypto, "free", 3,
              ("binance:BTC/USDT", "coinbase:BTC/USD", "hyperliquid:BTC/USDC:USDC", "kraken:ETH/USD", "bybit:SOL/USDT", "okx:BTC/USDT"), older=_paged("crypto")),
    Connector("hyperliquid", "Hyperliquid", "Sans clé, en direct. Perpétuels crypto, indices, actions, métaux et pétrole. Les 5000 dernières bougies de chaque unité de temps", (), "BTC",
              feeds.hyperliquid, "free", 2, ("BTC", "ETH", "SOL", "HYPE", "xyz:SP500", "xyz:XYZ100", "xyz:GOLD", "xyz:CL", "xyz:NVDA"),
              "https://hyperliquid.gitbook.io/hyperliquid-docs", feeds.HYPER_BARS),
    Connector("yahoo", "Yahoo Finance", "Unofficial, personal use only, delayed", (), "NQ=F", yahoo, "free", 30,
              ("NQ=F", "ES=F", "SPY", "AAPL", "EURUSD=X", "GC=F", "^NDX", "^FCHI")),
    Connector("dukascopy", "Dukascopy", "Sans clé. Minutes depuis 2003 pour le forex et les métaux, 2012 pour les indices et l'énergie, 2017 pour les actions. "
              "Prix de vente de la banque, jusqu'à la veille. "
              "Le premier chargement peut prendre une minute. Aucune condition d'usage trouvée pour ce flux", (), "EURUSD",
              feeds.dukascopy, "free", 0, ("EURUSD", "XAUUSD", "US100", "US500", "GER40", "FRA40", "WTI", "GBPJPY"),
              "https://www.dukascopy.com/swiss/english/marketwatch/historical/", 1_000_000),
    Connector("binancearchive", "Archive Binance", "Sans clé. Minutes depuis 2017, plus rapide qu'en direct, jusqu'à la veille. Usage personnel, sans revente", (), "BTC/USDT",
              feeds.binance_archive, "free", 0, ("BTC/USDT", "ETH/USDT", "SOL/USDT", "BTC/USDT:USDT", "XAU/USDT:USDT", "XAG/USDT:USDT"),
              "https://github.com/binance/binance-public-data", 6_000_000),
    Connector("demo", "Démo", "Random prices, for trying the terminal offline", (), "DEMO", demo),

    Connector("metatrader", "MetaTrader 4 and 5", "Any broker or prop firm, through our Expert Advisor", (), "EURUSD", feeds.metatrader, "cfd", 1, FX),
    Connector("ctrader", "cTrader", "Open API, any cTrader broker", ("CTRADER_CLIENT_ID", "CTRADER_CLIENT_SECRET", "CTRADER_ACCESS_TOKEN", "CTRADER_ACCOUNT_ID"),
              "EURUSD", feeds.ctrader, "cfd", 10, FX, "https://openapi.ctrader.com"),
    Connector("tradelocker", "TradeLocker", "Prop firms and brokers on TradeLocker", ("TRADELOCKER_EMAIL", "TRADELOCKER_PASSWORD", "TRADELOCKER_SERVER"),
              "EURUSD", feeds.tradelocker, "cfd", 5, FX, "https://tradelocker.com"),
    Connector("capital", "Capital.com", "CFD, free account", ("CAPITAL_API_KEY", "CAPITAL_LOGIN", "CAPITAL_PASSWORD"), "EURUSD", feeds.capital, "cfd", 5,
              ("EURUSD", "GBPUSD", "GOLD", "US100", "US500", "BTCUSD"), "https://open-api.capital.com"),
    Connector("ig", "IG", "CFD, 10,000 bars a week", ("IG_API_KEY", "IG_LOGIN", "IG_PASSWORD"), "CS.D.EURUSD.CFD.IP", feeds.ig, "cfd", 0,
              ("CS.D.EURUSD.CFD.IP", "IX.D.NASDAQ.IFE.IP", "CS.D.CFEGOLD.CFE.IP"), "https://labs.ig.com", 0),
    Connector("oanda", "OANDA (practice)", "Forex, indices and metals, practice account", OANDA_KEYS, "EUR_USD", oanda, "cfd", 3,
              ("EUR_USD", "GBP_USD", "XAU_USD", "NAS100_USD", "SPX500_USD"), "https://developer.oanda.com", older=_paged("oanda")),

    Connector("topstep", "TopstepX", "Topstep accounts, ProjectX API", ("TOPSTEPX_USER", "TOPSTEPX_API_KEY"), "NQ", feeds.topstep, "futures", 5, FUTURES,
              "https://gateway.docs.projectx.com"),
    Connector("tradovate", "Tradovate", "Needs their paid API access", ("TRADOVATE_USER", "TRADOVATE_PASSWORD", "TRADOVATE_CID", "TRADOVATE_SECRET"), "MNQH7",
              feeds.tradovate, "futures", 15, ("MNQH7", "NQH7", "MESH7", "ESH7"), "https://api.tradovate.com"),
    Connector("rithmic", "Rithmic", "Prop firms on Rithmic, contract:exchange", ("RITHMIC_USER", "RITHMIC_PASSWORD", "RITHMIC_SYSTEM"), "NQH7:CME",
              feeds.rithmic, "futures", 15, ("NQH7:CME", "MNQH7:CME", "ESH7:CME", "GCG7:COMEX"), "https://www.rithmic.com/apis"),
    Connector("ib", "Interactive Brokers", "TWS or IB Gateway open on this computer", (), "STK:AAPL", feeds.interactive, "futures", 15,
              ("STK:AAPL", "FX:EURUSD", "FUT:NQ@CME", "FUT:ES@CME"), "https://www.interactivebrokers.com/campus/ibkr-api-page/", 20_000),
    Connector("databento", "Databento", "CME futures, billed by volume read", ("DATABENTO_API_KEY",), "NQ.v.0", feeds.databento, "futures", 0,
              ("NQ.v.0", "ES.v.0", "GC.v.0", "CL.v.0"), "https://databento.com", 0),

    Connector("lse", "London Strategic Edge", "Needs your own key, market:symbol", ("LSE_API_KEY",), "forex:EUR_USD", lse, "data", 60,
              ("forex:EUR_USD", "forex:GBP_USD"), "https://londonstrategicedge.com", since=lse_since, older=lse_older, most=4_000_000),
    Connector("alpaca", "Alpaca", "US stocks, free account, IEX prices", ALPACA_KEYS, "SPY", alpaca, "data", 5, STOCKS, "https://alpaca.markets", older=_paged("alpaca")),
    Connector("twelvedata", "Twelve Data", "Stocks, forex, crypto, free key", ("TWELVEDATA_API_KEY",), "AAPL", feeds.twelvedata, "data", 60,
              ("AAPL", "QQQ", "EUR/USD", "XAU/USD", "BTC/USD"), "https://twelvedata.com", 5000),
    Connector("massive", "Massive (Polygon)", "Stocks, forex, crypto, indices", ("MASSIVE_API_KEY",), "AAPL", feeds.massive, "data", 15,
              ("AAPL", "QQQ", "C:EURUSD", "X:BTCUSD", "I:NDX"), "https://massive.com"),
    Connector("tiingo", "Tiingo", "Stocks, forex, crypto, free key", ("TIINGO_API_KEY",), "AAPL", feeds.tiingo, "data", 60, ("AAPL", "QQQ", "fx:eurusd", "crypto:btcusd"),
              "https://www.tiingo.com"),
    Connector("eodhd", "EODHD", "World stocks, forex, indices", ("EODHD_API_KEY",), "AAPL.US", feeds.eodhd, "data", 0,
              ("AAPL.US", "MC.PA", "EURUSD.FOREX", "NDX.INDX", "BTC-USD.CC"), "https://eodhd.com"),
    Connector("alphavantage", "Alpha Vantage", "US stocks, last 100 bars with the free key", ("ALPHAVANTAGE_API_KEY",), "IBM", feeds.alphavantage, "data", 0, STOCKS,
              "https://www.alphavantage.co", 100),
]}


def deepest(connector: str, symbol: str) -> int:
    """How many bars this source can give at most."""
    c = CONNECTORS[connector]
    return SHALLOW.get(symbol.partition(":")[0].lower(), c.most) if connector == "crypto" else c.most


def origin(name: str) -> dict | None:
    """Where a series comes from: what was written with it, or, for older files, what its name says without doubt."""
    from . import data
    src = data.source(name)
    parts = name.split("_")
    if src or len(parts) != 3 or parts[0] not in CONNECTORS or CONNECTORS[parts[0]].group != "free":
        return src
    symbol = parts[1]
    if parts[0] == "crypto":
        bits = symbol.split("-")
        if len(bits) != 3:
            return None
        symbol = f"{bits[0]}:{bits[1]}/{bits[2]}"
    return {"connector": parts[0], "symbol": symbol, "tf": parts[2]} if data.safe_name(parts[0], symbol, parts[2]) == name else None


LSE_KINDS = {"forex": "forex", "crypto": "crypto", "indices": "indices", "futures": "futures", "commodities": "other"}


def feeds_on_hand() -> list[dict]:
    """Every stored series: where it comes from, how much history it holds, and what it can serve for."""
    from . import data, library, markets
    known = {m.symbol: (m.label, m.kind) for m in markets.MARKETS.values()}
    out = []
    for name in data.names():
        if name.startswith("paper-"):
            continue
        src = origin(name) or {}
        con = src.get("connector") or name.split("_")[0]
        c = CONNECTORS.get(con)
        symbol = src.get("symbol") or "_".join(name.split("_")[1:-1]) or name
        size, start, end = data.extent(name)
        label, kind = known.get(symbol, (None, None))
        if con in ("crypto", "binancearchive"):
            kind = "crypto"
        elif con == "hyperliquid":
            kind = {"index": "indices"}.get(kind or "") or next((e.family for e in library.ENTRIES.values() if e.symbol == symbol and e.family != "perps"), "crypto" if ":" not in symbol else "other")
        elif con == "dukascopy":
            label, kind = feeds.DUKA.get(feeds.DUKA_NAMES.get(symbol, symbol), (None, "other"))[:2]
        elif con == "lse":
            kind = LSE_KINDS.get(symbol.partition(":")[0], "stocks" if "stocks" in symbol.partition(":")[0] else "other")
        elif kind is None:
            kind = "futures" if c and c.group == "futures" else "forex" if symbol.upper().endswith("=X") or symbol.startswith("forex:") else "other"
        shallow = bool(c and src and 0 < deepest(con, symbol) < TESTABLE)
        use = src.get("use") or ("live" if shallow else "both" if c and c.every and src else "test")
        about = library.nature(name)
        out.append({"name": name, "connector": con, "source": c.label if c else "CSV", "instrument": about["instrument"], "instrument_label": library.INSTRUMENTS[about["instrument"]],
                    "asset": about["asset"], "title": library.title(about), "clock": library.clock(name, about), "venue": symbol.partition(":")[0] if con == "crypto" and ":" in symbol else "",
                    "symbol": symbol, "label": label, "kind": kind, "tf": src.get("tf") or name.split("_")[-1], "bars": size, "start": start, "end": end,
                    "use": use, "forced": shallow, "live": bool(c and c.every and src), "more": bool(c and src and deepest(con, symbol) > 0 and con != "demo")})
    return out
