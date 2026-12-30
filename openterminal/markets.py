"""Markets a beginner can name, and a free source for each. Prices are downloaded once, then refreshed when they get old."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import data, feeds


@dataclass(frozen=True)
class Market:
    id: str
    label: str
    kind: str
    symbol: str
    words: tuple[str, ...]
    deep: str = ""  # the same market at Dukascopy: years of minutes without a key, quotes of a bank and not of the exchange


MARKETS = {m.id: m for m in [
    Market("nasdaq", "Nasdaq 100", "indices", "NQ=F", ("nasdaq", "nas100", "us100", "ndx", "nq", "mnq", "ustec"), "US100"),
    Market("sp500", "S&P 500", "indices", "ES=F", ("s&p", "sp500", "sp 500", "us500", "spx", "es", "mes"), "US500"),
    Market("dow", "Dow Jones", "indices", "YM=F", ("dow", "us30", "dji", "ym", "mym"), "US30"),
    Market("russell", "Russell 2000", "indices", "RTY=F", ("russell", "us2000", "rty", "m2k"), "US2000"),
    Market("dax", "DAX 40", "indices", "^GDAXI", ("dax", "ger40", "de40"), "GER40"),
    Market("cac", "CAC 40", "indices", "^FCHI", ("cac", "fra40"), "FRA40"),
    Market("gold", "Or", "metals", "GC=F", ("gold", "xauusd", "xau", "l'or", "sur or", "gc", "mgc"), "XAUUSD"),
    Market("silver", "Argent", "metals", "SI=F", ("silver", "xagusd", "l'argent"), "XAGUSD"),
    Market("oil", "Pétrole WTI", "energy", "CL=F", ("oil", "petrole", "wti", "crude", "usoil"), "WTI"),
    Market("eurusd", "EUR/USD", "forex", "EURUSD=X", ("eurusd", "eur/usd", "euro dollar", "euro"), "EURUSD"),
    Market("gbpusd", "GBP/USD", "forex", "GBPUSD=X", ("gbpusd", "gbp/usd", "cable", "livre"), "GBPUSD"),
    Market("usdjpy", "USD/JPY", "forex", "USDJPY=X", ("usdjpy", "usd/jpy", "yen"), "USDJPY"),
    Market("audusd", "AUD/USD", "forex", "AUDUSD=X", ("audusd", "aud/usd"), "AUDUSD"),
    Market("btc", "Bitcoin", "crypto", "BTC/USDT", ("bitcoin", "btc", "btcusd", "btcusdt")),
    Market("eth", "Ethereum", "crypto", "ETH/USDT", ("ethereum", "eth", "ether", "ethusd")),
    Market("sol", "Solana", "crypto", "SOL/USDT", ("solana", "sol", "solusd")),
    Market("spy", "SPY", "stocks", "SPY", ("spy",), "SPYUSUSD"),
    Market("apple", "Apple", "stocks", "AAPL", ("apple", "aapl"), "AAPLUSUSD"),
    Market("nvidia", "Nvidia", "stocks", "NVDA", ("nvidia", "nvda"), "NVDAUSUSD"),
    Market("tesla", "Tesla", "stocks", "TSLA", ("tesla", "tsla"), "TSLAUSUSD"),
]}
KINDS = {"indices": "Indices", "forex": "Forex", "metals": "Métaux", "energy": "Énergie", "crypto": "Crypto", "stocks": "Actions"}
VENUES = ("binance", "bybit", "okx", "coinbase")
BARS = {"1m": 20_000, "5m": 30_000, "15m": 25_000, "30m": 20_000, "1h": 18_000, "4h": 6_000, "1d": 5_000}


def choose(market: str, tf: str, instrument: str | None = None) -> dict:
    """A local series for this market, downloaded or refreshed if needed, and what it really is.
    With instrument="future", only the future of this market will do: nothing stands in for it. Otherwise the first source that answers wins, and when it is not the usual one, `note` says it."""
    from . import library
    if market not in MARKETS or tf not in data.TIMEFRAMES:
        raise ValueError("unknown market or timeframe")
    m = MARKETS[market]
    if instrument == "future":
        futures = library.futures_for(m.id if m.id in library.ASSETS else None, tf)
        options = [(x["connector"], x["symbol"]) for x in futures if x["tf"] == tf]
        if not options:
            raise ValueError(f"{m.label} n'a pas de future gratuit. Choisis par exemple Nasdaq 100, S&P 500, l'or ou le pétrole WTI.")
    elif m.kind == "crypto":
        options = [("crypto", f"{v}:{m.symbol.replace('USDT', 'USD') if v == 'coinbase' else m.symbol}") for v in VENUES]
    else:
        options = [("yahoo", m.symbol)]
        if m.deep:
            options.append(("dukascopy", m.deep))
    why = None
    if m.kind == "crypto" and instrument != "future":  # the same coin on another exchange is the same thing: what is stored comes first
        options.sort(key=lambda o: not _fresh(data.safe_name(*o, tf), tf))
    for i, (con, symbol) in enumerate(options):
        name = data.safe_name(con, symbol, tf)
        if not _fresh(name, tf):
            try:
                name = library.install(con, symbol, tf, BARS[tf])["name"]
            except Exception as e:  # a source can be down, or closed to some countries: the next one is tried
                why = e
                continue
        n = library.nature(name)
        other = i > 0 and m.kind != "crypto"
        note = f"Yahoo ne répond pas. Ces prix viennent de {n['source']} ({library.INSTRUMENTS[n['instrument']]}), pas du marché habituel." if other else None
        return {"name": name, "instrument": n["instrument"], "instrument_label": library.INSTRUMENTS[n["instrument"]], "source": n["source"], "substitute": other, "note": note}
    raise ValueError(f"Aucun prix pour {m.label} en {tf}. {str(why)[:160]}")


def _fresh(name: str, tf: str) -> bool:
    if name not in data.names():
        return False
    size, _, end = data.extent(name)
    age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(end)).total_seconds()
    return size >= min(3000, BARS[tf]) and age < max(4 * 86400, 20 * data.TIMEFRAMES[tf])


def ensure(market: str, tf: str) -> str:
    """Name of the series of `choose`."""
    return choose(market, tf)["name"]


# ---------------------------------------------------------------- years of prices, for a search under prop firm rules

class TooShort(ValueError):
    def __init__(self, say: str, daily: bool):
        super().__init__(say)
        self.daily = daily  # the daily bars of the same market go back far enough


def _sources(m: Market, tf: str, kind: str | None) -> list[tuple[str, str]]:
    """The free sources that hold enough years of this market, in the kind of prices the account trades."""
    from . import library
    if kind == "futures":
        future = library.ASSETS[m.id][2] if m.id in library.ASSETS else ""
        options = [("yahoo", future)] if future else []
    elif m.kind == "crypto":
        options = [("binancearchive", m.symbol), ("crypto", f"coinbase:{m.symbol.replace('USDT', 'USD')}")]
    else:
        options = [("dukascopy", m.deep)] + ([("yahoo", m.symbol)] if not m.symbol.endswith("=F") else [])
    days = {con: library.SOURCES[con][2].get(tf) for con, _ in options}
    return [o for o in options if days[o[0]] is not None and (days[o[0]] == 0 or days[o[0]] >= library.MIN_YEARS * 365)]


def plan(market: str, tf: str, kind: str | None = None) -> dict:
    """Which prices a search would take: the longest series already stored, else a free source to read. Raises TooShort when nothing goes back far enough."""
    from . import library
    if market not in MARKETS or tf not in data.TIMEFRAMES:
        raise ValueError("unknown market or timeframe")
    m = MARKETS[market]
    asset = m.id if m.id in library.ASSETS else m.symbol.lower()
    stored = []
    for n in data.names():
        if n.startswith("paper-"):
            continue
        x = library.nature(n)
        if x["asset"] != asset or x["tf"] != tf or x["instrument"] in ("synthetic", "unknown", "index") or (x["instrument"] == "future") != (kind == "futures"):
            continue
        age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(data.extent(n)[2])).days
        if age <= 30 and (long := library.years(n)) >= library.MIN_YEARS:
            stored.append((long, n, x))
    options = _sources(m, tf, kind)
    if stored:
        long, name, x = max(stored, key=lambda s: s[0])
        return {"name": name, "stored": True, "source": x["source"], "instrument_label": library.INSTRUMENTS[x["instrument"]], "years": round(long, 1), "options": options}
    if not options:
        daily = tf != "1d" and bool(_sources(m, "1d", kind))
        if kind == "futures" and not daily:
            raise TooShort(f"{m.label} n'a pas de future gratuit. Choisis par exemple Nasdaq 100, S&P 500, l'or ou le pétrole WTI.", False)
        raise TooShort(f"Aucune source gratuite ne donne {library.MIN_YEARS} ans de {'futures' if kind == 'futures' else 'prix'} {m.label} en {tf}."
                       + (" Passe en 1 jour, ou charge un historique plus long depuis une source avec clé." if daily else ""), daily)
    n = library.nature(data.safe_name(*options[0], tf))
    kinds = library.identify(*options[0])[1]
    return {"name": None, "stored": False, "source": n["source"], "instrument_label": library.INSTRUMENTS[kinds], "years": library.GOOD_YEARS, "options": options,
            "slow": options[0][0] == "dukascopy" and data.TIMEFRAMES[tf] < 3600}  # one file per day, one connection


def long(market: str, tf: str, kind: str | None = None, ahead=None) -> dict:
    """The series of `plan`, downloaded if needed."""
    from . import library
    p, why = plan(market, tf, kind), None
    if p["stored"]:
        return {"name": p["name"], "note": None}
    open_share = 1 if MARKETS[market].kind == "crypto" else 5 / 7
    bars = max(BARS["1d"] if tf == "1d" else 0, int(library.GOOD_YEARS * 366 * 86400 / data.TIMEFRAMES[tf] * open_share))
    least = bars * library.MIN_YEARS // library.GOOD_YEARS + 1
    for con, symbol in p["options"]:
        try:
            try:
                name = library.install(con, symbol, tf, bars, ahead)["name"]
            except feeds.Busy:  # the files already read are kept, the newest first: they may be enough
                name = library.install(con, symbol, tf, least, ahead)["name"]
        except Exception as e:  # a source can be down: the next one is tried
            why = e
            continue
        if library.years(name) >= library.MIN_YEARS - 0.05:
            return {"name": name, "note": None}
        why = why or library.too_short([name])
    if isinstance(why, feeds.Busy):
        raise why
    raise ValueError(f"Aucun historique de {library.MIN_YEARS} ans pour {MARKETS[market].label} en {tf}. {str(why)[:200]}")
