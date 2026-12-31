"""Free markets offered at the start, what each stored series really is (future, CFD, spot...), and whether two series share the same clock.

Nothing is shipped with the terminal and nothing is downloaded before the user asks: each user reads the prices at the source, for their own use.

Clock: a bar carries its OPEN time in UTC, whatever the source. 4h bars open at 0, 4, 8, 12, 16, 20 h UTC. A daily bar is stamped 00:00 UTC of its trading day.
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd

from . import common, connectors, data, feeds

INSTRUMENTS = {"future": "Future", "cfd": "CFD", "spot": "Comptant", "perp": "Perpétuel", "index": "Indice", "share": "Action ou ETF", "synthetic": "Prix inventés", "unknown": "Nature inconnue"}
FAMILIES = {"futures": "Futures", "indices": "Indices", "forex": "Forex", "metals": "Métaux", "energy": "Énergie", "stocks": "Actions et ETF",
            "spot": "Crypto au comptant", "perps": "Crypto perpétuels"}

# asset: (name, names used by the sources, future at Yahoo, (tick, dollars per point))
ASSETS: dict[str, tuple[str, set[str], str, tuple[float, float] | None]] = {k: (label, set(words.split()), future, tick) for k, label, words, future, tick in [
    ("nasdaq", "Nasdaq 100", "NQ MNQ ENQ NAS100 US100 NDX USTEC USATECHIDXUSD XYZ100 NASDAQ100 NASDAQ NAS100USD", "NQ=F", (0.25, 20)),
    ("sp500", "S&P 500", "ES MES EP SP500 US500 SPX GSPC SPX500 USA500IDXUSD SPX500USD", "ES=F", (0.25, 50)),
    ("dow", "Dow Jones", "YM MYM US30 DJI DJIA DOW USA30IDXUSD US30USD", "YM=F", (1, 5)),
    ("russell", "Russell 2000", "RTY M2K RUT US2000 USSC2000IDXUSD SMALL2000 US2000USD", "RTY=F", (0.1, 50)),
    ("dax", "DAX 40", "GDAXI DAX GER40 DE40 DEUIDXEUR FDAX DE30EUR", "", None), ("cac", "CAC 40", "FCHI CAC FRA40 FRAIDXEUR FCE FR40EUR", "", None),
    ("stoxx", "Euro Stoxx 50", "STOXX50E EU50 EUSIDXEUR FESX EU50EUR", "", None), ("ftse", "FTSE 100", "FTSE UK100 GBRIDXGBP UK100GBP", "", None),
    ("nikkei", "Nikkei 225", "N225 JPN225 JPNIDXJPY JP225 NKD JP225USD", "", None), ("vix", "VIX", "VIX VX", "", None),
    ("gold", "Or", "GC MGC GCE XAUUSD GOLD XAU XAUUSDT", "GC=F", (0.1, 100)), ("silver", "Argent", "SI SIL SIE XAGUSD SILVER XAG XAGUSDT", "SI=F", (0.005, 5000)),
    ("copper", "Cuivre", "HG MHG CPE COPPER COPPERCMDUSD", "HG=F", (0.0005, 25000)), ("platinum", "Platine", "PL PLATINUM XPTUSD", "PL=F", (0.1, 50)),
    ("oil", "Pétrole WTI", "CL MCL CLE WTI USOIL LIGHTCMDUSD OIL WTICOUSD", "CL=F", (0.01, 1000)), ("brent", "Pétrole Brent", "BZ BRENT UKOIL BRENTCMDUSD BRENTOIL BCOUSD", "BZ=F", (0.01, 1000)),
    ("natgas", "Gaz naturel", "NG QG NGE NATGAS GASCMDUSD NATGASUSD", "NG=F", (0.001, 10000)),
    ("bond10", "Taux américain 10 ans", "ZN TY TYA", "ZN=F", (0.015625, 1000)), ("bond30", "Taux américain 30 ans", "ZB US USA", "ZB=F", (0.03125, 1000)),
    ("eurusd", "EUR/USD", "EURUSD EUR 6E M6E EU6 E7", "6E=F", (0.00005, 125000)), ("gbpusd", "GBP/USD", "GBPUSD GBP 6B M6B BP6", "6B=F", (0.0001, 62500)),
    ("usdjpy", "USD/JPY", "USDJPY JPY 6J JY6", "6J=F", (0.0000005, 12500000)), ("audusd", "AUD/USD", "AUDUSD AUD 6A M6A DA6", "6A=F", (0.00005, 100000)),
    ("usdcad", "USD/CAD", "USDCAD CAD 6C CA6", "6C=F", (0.00005, 100000)), ("usdchf", "USD/CHF", "USDCHF CHF 6S SF6", "6S=F", (0.00005, 125000)),
    ("corn", "Maïs", "ZC", "ZC=F", (0.25, 50)), ("soy", "Soja", "ZS", "ZS=F", (0.25, 50)), ("wheat", "Blé", "ZW", "ZW=F", (0.25, 50)),
    ("btc", "Bitcoin", "BTC XBT BTCUSD BTCUSDT BTCUSDC BTCEUR UBTC MBT", "BTC=F", (5, 5)), ("eth", "Ethereum", "ETH ETHUSD ETHUSDT ETHUSDC MET", "ETH=F", (0.5, 50)),
    ("sol", "Solana", "SOL SOLUSD SOLUSDT SOLUSDC", "", None),
]}
WORDS = {w: k for k, (_, words, _, _) in ASSETS.items() for w in words}


def _note() -> dict:
    f = data.home() / "library.json"
    try:
        return {k: v for k, v in json.loads(f.read_text("utf-8")).items() if isinstance(v, dict)} if f.exists() else {}
    except ValueError:
        return {}


_lock = threading.Lock()


def declare(name: str, instrument: str | None = None, zone: str | None = None) -> dict:
    """What the user knows about an imported file: what it is, and the clock it was written with (its times were read as UTC). The clock can be set once."""
    data.extent(name) if name in data.names() else data.load(name)
    if connectors.origin(name):
        raise ValueError("Cette série vient d'une source connue. Sa nature et ses horaires sont déjà réglés.")
    with _lock:
        notes = _note()
        mine = notes.get(name, {})
        if instrument is not None:
            if instrument not in INSTRUMENTS or instrument in ("synthetic", "unknown"):
                raise ValueError("Choisis future, cfd, spot, perp, index ou share.")
            mine["instrument"] = instrument
        if zone is not None:
            if mine.get("zone"):
                raise ValueError(f"Les horaires de cette série ont déjà été convertis depuis {mine['zone']}. Importe le fichier de nouveau pour changer.")
            data.save(name, to_utc(data.load(name), zone))
            mine["zone"] = zone
        notes[name] = mine
        _write(data.home() / "library.json", notes)
    return {"name": name, **mine}


def to_utc(df: pd.DataFrame, zone: str) -> pd.DataFrame:
    """Times of a file read as UTC but written with another clock. `broker` is the usual one of MetaTrader servers: 7 hours ahead of New York all year, so that the day changes at 17 h there.
    The hour that does not exist or comes twice at a change of time is left out."""
    local = df["timestamp"].dt.tz_localize(None)
    try:
        if zone == "broker":
            t = (local - pd.Timedelta(hours=7)).dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
        else:
            t = local.dt.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
    except (KeyError, ValueError) as e:
        raise ValueError("Fuseau inconnu. Écris par exemple Europe/Paris, America/New_York ou broker.") from e
    out = df.assign(timestamp=t.dt.tz_convert("UTC")).dropna(subset=["timestamp"])
    return data.normalize(out)


# ---------------------------------------------------------------- what a series is

@lru_cache(4096)
def identify(connector: str, symbol: str) -> tuple[str | None, str]:
    """(asset, instrument) of a symbol, from its source and the way the source writes it."""
    s = symbol.strip()
    up, place = s.upper(), ""
    if ":" in up and connector in ("lse", "massive", "tiingo", "ib", "crypto", "hyperliquid"):
        place, _, up = up.partition(":")
    kind = {"yahoo": "share", "dukascopy": "cfd", "binancearchive": "spot", "crypto": "spot", "hyperliquid": "perp", "alpaca": "share", "alphavantage": "share", "topstep": "future",
            "tradovate": "future",
             "rithmic": "future", "databento": "future", "demo": "synthetic"}.get(connector, "cfd" if (c := connectors.CONNECTORS.get(connector)) and c.group == "cfd" else "unknown")
    if connector == "yahoo":
        kind = "future" if up.endswith("=F") else "index" if up.startswith("^") else "spot" if up.endswith("=X") or re.search(r"-(USD|EUR|GBP)$", up) else "share"
        up = re.sub(r"(=F|=X)$|^\^", "", up)
        if kind == "share":
            return (up.lower(), kind)
    elif connector == "dukascopy":
        up = re.sub(r"[/\s_.-]", "", up)
        up = feeds.DUKA_NAMES.get(up, up)
        family = feeds.DUKA.get(up, ("", ""))[1]
        kind = "spot" if family == "forex" or up in ("XAUUSD", "XAGUSD") else "cfd"
        if family == "stocks":
            return (up.removesuffix("USUSD").lower(), kind)
    elif connector in ("crypto", "binancearchive"):
        pair = up if connector == "crypto" else s.upper()
        coin, _, settled = pair.partition(":")
        kind = "spot" if not settled else "future" if "-" in settled else "perp"
        up = coin.split("/")[0]
    elif connector == "hyperliquid":
        up = feeds.hyper_coin(s).rpartition(":")[2]
        if up not in WORDS:
            return (up.lower(), kind)
    elif connector == "lse":
        kind = {"FUTURES": "future", "FOREX": "spot", "CRYPTO": "spot", "INDICES": "index", "COMMODITIES": "cfd"}.get(place, "share" if "STOCK" in place or "ETF" in place else "unknown")
        if kind == "share":
            return (up.lower(), kind)
    elif connector == "ib":
        kind = {"FUT": "future", "FX": "spot"}.get(place, "share")
        up = up.partition("@")[0]
    elif connector == "massive":
        kind = {"C": "spot", "X": "spot", "I": "index"}.get(place, "share")
    elif connector == "tiingo":
        kind = "spot" if place else "share"
    elif connector == "eodhd":
        up, _, tail = up.rpartition(".")
        kind = {"FOREX": "spot", "CC": "spot", "INDX": "index"}.get(tail, "share")
    elif connector == "twelvedata":
        kind = "spot" if "/" in up else "index" if up in WORDS and WORDS[up] in ("nasdaq", "sp500", "dow", "russell", "vix") else "share"
    elif connector == "alpaca" and "/" in up:
        kind = "spot"
    if kind == "future" and connector in ("topstep", "tradovate", "rithmic", "databento"):
        m = re.fullmatch(r"CON\.F\.US\.([A-Z0-9]+)\.\w+", up)
        up = m[1] if m else re.sub(r"[FGHJKMNQUVXZ]\d{1,2}$", "", re.sub(r"\.[CVN]\.\d+$", "", up.partition(":")[0]))
    if kind == "share":
        return (up.lower(), kind)
    plain = re.sub(r"[/\s_.-]", "", up)
    if connector in ("ig", "metatrader") and plain not in WORDS:
        plain = next((w for w in sorted(WORDS, key=len, reverse=True) if len(w) >= 5 and w in plain), {"IXDNASDAQIFEIP": "NASDAQ", "CSDCFEGOLDCFEIP": "GOLD"}.get(plain, plain))
    asset = WORDS.get(plain)
    return (asset or plain.lower() or None, kind)


def nature(name: str) -> dict:
    """What a stored series is: its source, its asset, its instrument. Only an imported file can be of an unknown kind."""
    src = connectors.origin(name)
    if src:
        asset, kind = identify(src["connector"], src["symbol"])
        c = connectors.CONNECTORS.get(src["connector"])
        return {"connector": src["connector"], "source": c.label if c else src["connector"], "symbol": src["symbol"], "tf": src["tf"], "asset": asset, "instrument": kind}
    mine = _note().get(name, {})
    return {"connector": None, "source": "Prix inventés" if name.startswith("demo_") else "Fichier importé", "symbol": name, "tf": tf_of(name), "asset": None,
            "instrument": "synthetic" if name.startswith("demo_") else mine.get("instrument", "unknown")}


def tf_of(name: str) -> str | None:
    last = name.rpartition("_")[2]
    if last in data.TIMEFRAMES:
        return last
    step = np.median(np.diff(_stamps(name)[-500:])) if name in data.names() else 0
    return next((k for k, v in data.TIMEFRAMES.items() if v == step), None)


_stamp_kept: dict[tuple, np.ndarray] = {}


def _stamps(name: str) -> np.ndarray:
    """The last 500 opening times."""
    path = data._path(name)
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _stamp_kept:
        if len(_stamp_kept) > 60:
            _stamp_kept.clear()
        _stamp_kept[key] = pd.read_parquet(path, columns=["timestamp"])["timestamp"].tail(500).dt.as_unit("s").astype("int64").to_numpy()
    return _stamp_kept[key]


DAYS = {"future": "Séance de 18 h à 17 h, heure de New York. La clôture est le prix de compensation.", "share": "Séance de la bourse.", "index": "Séance de la bourse.",
        "crypto": "Journée de 0 h à 24 h UTC."}


def clock(name: str, about: dict | None = None) -> dict:
    """When the bars of a series open, read on the bars themselves. `ok` is False when they are not on the common grid."""
    n, t = about or nature(name), _stamps(name)[-400:]
    step = data.TIMEFRAMES.get(n["tf"] or "", 0)
    if not step or len(t) < 2:
        return {"zone": "UTC", "stamp": "open", "ok": True, "say": "Heure d'ouverture de la bougie, en UTC."}
    off, count = np.unique(t % min(step, 86400), return_counts=True)
    off = off[count >= 0.05 * len(t)]  # a few odd bars do not decide for the series
    if n["tf"] == "1d":
        ok = bool((off == 0).all())
        what = ("Journée de 0 h à 24 h UTC, le dimanche soir compte avec le lundi." if n["connector"] == "dukascopy"
                else "Journée de Londres." if n["connector"] == "yahoo" and n["symbol"].endswith("=X")
                else DAYS["crypto"] if n["connector"] in ("crypto", "hyperliquid", "binancearchive") or (n["connector"] == "yahoo" and "-USD" in n["symbol"])
                else DAYS.get(n["instrument"], "") if n["connector"] == "yahoo" else "")
        first = "Une bougie par jour de bourse, datée à 0 h UTC." if ok else "Les jours de cette série ne sont pas datés à 0 h UTC. Charge-la de nouveau."
        return {"zone": "UTC", "stamp": "day", "ok": ok, "say": f"{first} {what}".strip()}
    if n["tf"] == "4h":
        ok = bool((off == 0).all())
        hours = sorted({int(x) // 3600 % 4 for x in off})
        return {"zone": "UTC", "stamp": "open", "ok": ok, "say": "Bougies ouvertes à 0, 4, 8, 12, 16 et 20 h UTC." if ok else
                f"Bougies ouvertes {' ou '.join(map(str, hours))} h après la grille commune. Prends des bougies de 1 h pour comparer avec une autre source."}
    late = sorted({int(x) // 60 for x in off})
    return {"zone": "UTC", "stamp": "open", "ok": True, "say": "Heure d'ouverture de la bougie, en UTC." + (f" Les heures commencent à la minute {late[-1]}, comme la bourse." if late[-1] else "")}


def title(n: dict) -> str:
    """A name for people: Nasdaq 100, Apple, AAPL, BNB. Never the raw writing of the source."""
    if n["asset"] in ASSETS:
        return ASSETS[n["asset"]][0]
    if n["asset"] is None:
        return n["symbol"]
    return next((e.label.partition(",")[0] for e in ENTRIES.values() if e.symbol.upper() in (n["asset"].upper(), f"{n['asset'].upper()}/USDT")), n["asset"].upper())


def describe(name: str) -> dict:
    """The `data` block that goes with every result: which prices were used."""
    n = nature(name)
    size, start, end = data.extent(name)
    label = title(n)
    tick = ASSETS[n["asset"]][3] if n["instrument"] == "future" and n["asset"] in ASSETS else None
    out = {"name": name, "label": label, **n, "instrument_label": INSTRUMENTS[n["instrument"]], "bars": size, "start": start, "end": end,
           "tick": tick[0] if tick else None, "tick_bps": None, "warnings": []}
    if tick:
        out["tick_bps"] = round(tick[0] / last_price(name) * 1e4, 3)
    if n["instrument"] == "future" and n["connector"] == "yahoo":
        out["warnings"].append(ROLL)
    if n["instrument"] == "future" and n["asset"] in ("usdjpy", "usdcad", "usdchf"):
        out["warnings"].append("Ce future cote la devise en dollars, l'inverse de la paire. Quand la paire monte, lui baisse.")
    return out


def last_price(name: str) -> float:
    return float(pd.read_parquet(data._path(name), columns=["close"])["close"].iloc[-1])


ROLL = ("Yahoo met bout à bout les contrats sans ajuster les prix. Le saut du changement de contrat, environ 1 % chaque trimestre sur les indices américains, compte comme un vrai mouvement.")


# ---------------------------------------------------------------- futures or not

def account_kind(account: str | None, rules=None) -> str | None:
    """futures, cfd or crypto. Without the name of the account, its rules say it when every firm that sells exactly these rules is of one kind."""
    from . import prop
    book = prop.catalogue()["accounts"]
    if account:
        a = next((a for a in book if a["id"] == account), None)
        if a is None:
            raise ValueError("Ce compte n'est pas dans la liste. Choisis un compte de prop firm.")
        return a["kind"]
    if rules is None or rules == prop.Rules():
        return None
    kinds = {a["kind"] for a in book if prop.rules_of(a) == rules}
    return kinds.pop() if len(kinds) == 1 else None


def futures_for(asset: str | None, tf: str | None = None) -> list[dict]:
    """Real futures of the same asset: stored first, then the free one."""
    if asset not in ASSETS:
        return []
    out = [{"name": n, "connector": x["connector"], "symbol": x["symbol"], "tf": x["tf"], "stored": True, "label": f"{ASSETS[asset][0]} {x['symbol']} {x['tf']}"}
           for n in data.names() if not n.startswith("paper-") and (x := nature(n))["instrument"] == "future" and x["asset"] == asset]
    out.sort(key=lambda x: x["tf"] != tf)
    free, tf = ASSETS[asset][2], tf or "1h"
    if free and not any(x["symbol"] == free and x["tf"] == tf for x in out):
        out.append({"name": data.safe_name("yahoo", free, tf), "connector": "yahoo", "symbol": free, "tf": tf, "stored": False, "label": f"{ASSETS[asset][0]} {free} {tf}"})
    return out


MIN_YEARS, GOOD_YEARS = 3, 5  # a search for a prop account refuses less than the first, and downloads the second


def years(name: str) -> float:
    _, start, end = data.extent(name)
    return (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25


def too_short(names: list[str]) -> str:
    """What to say when some of these prices do not go back far enough for a search under prop firm rules, or nothing."""
    bad = [f"{title(nature(n))} {nature(n)['tf'] or ''}".strip() + f" ({years(n):.1f} ans)" for n in names if years(n) < MIN_YEARS - 0.05]
    return f"Pas assez d'historique pour cette recherche, il faut au moins {MIN_YEARS} ans. Trop court ici, {', '.join(bad)}." if bad else ""


def judge(names: list[str], kind: str | None) -> dict:
    """Do these prices suit the account? `level`: ok, warn, or refuse for a futures account fed with something else than futures."""
    says, props, level = [], [], "ok"
    for name in names:
        n = nature(name)
        what, label = n["instrument"], title(n)
        if what == "synthetic":
            level = "warn" if level == "ok" else level
            says.append("Ces prix sont inventés. Le résultat ne dit rien d'un vrai marché.")
        elif kind == "futures" and what == "unknown":
            level = "warn" if level == "ok" else level
            says.append(f"L'origine de {name} n'est pas connue. Vérifie que ce fichier contient bien des prix de futures.")
        elif kind == "futures" and what != "future":
            near = futures_for(n["asset"], n["tf"])
            props += near
            level = "refuse"
            go = (f"Prends {near[0]['label']}, déjà chargé." if near and near[0]["stored"] else f"Charge {near[0]['label']} chez Yahoo Finance, gratuit et sans clé." if near else
                  "Choisis un marché qui a un future, par exemple Nasdaq 100 NQ=F ou S&P 500 ES=F, gratuits chez Yahoo Finance.")
            says.append(f"Ce compte se trade sur des futures, et {label} de {n['source']} n'en est pas un ({INSTRUMENTS[what]}). {go}")
        elif kind == "cfd" and what == "future":
            level = "warn" if level == "ok" else level
            says.append(f"Ce compte se trade sur des CFD, et {label} de {n['source']} est un future. Les prix se ressemblent, mais les horaires, les frais et les sauts de contrat diffèrent.")
        elif kind == "crypto" and n["asset"] not in ("btc", "eth", "sol") and n["connector"] not in ("crypto", "hyperliquid", "binancearchive"):
            level = "warn" if level == "ok" else level
            says.append(f"Ce compte se trade sur des cryptos, et {label} de {n['source']} n'en est pas une.")
    return {"level": level, "say": " ".join(dict.fromkeys(says)), "proposals": props}


def used(names: str | list[str], account: str | None = None, rules=None, instrument: str | None = None) -> dict:
    """To call before a search: refuses a futures account without futures, and returns what goes with the result. `instrument`: "future" when the user asked for futures without naming an account."""
    names = [names] if isinstance(names, str) else list(names)
    kind = "futures" if instrument == "future" else account_kind(account, rules)
    j = judge(names, kind)
    if j["level"] == "refuse":
        raise ValueError(j["say"])
    rows = [describe(n) for n in names]
    if j["say"]:
        rows[0]["warnings"].insert(0, j["say"])
    return {"data": rows[0], **({"all_data": rows} if len(rows) > 1 else {}), "account_kind": kind}


# ---------------------------------------------------------------- the free library

@dataclass(frozen=True)
class Entry:
    family: str
    label: str
    connector: str
    symbol: str
    since: str            # first daily price, read at the source on 2026-12-30
    tf: str = "1h"        # what one click installs
    start: bool = False   # part of the small pack suggested at the first start
    best: str = ""


PERSONAL = "Usage personnel, interface non officielle"
SOURCES = {  # delay, conditions, days of history by timeframe (0: everything), live
    "yahoo": ("Une quinzaine de minutes de retard au plus", PERSONAL, {"5m": 59, "15m": 59, "30m": 59, "1h": 729, "4h": 729, "1d": 0}),
    "dukascopy": ("Jusqu'à la veille", "Aucune condition trouvée pour ce flux, usage personnel conseillé", {"1m": 1860, "5m": 1860, "15m": 1860, "30m": 1860, "1h": 0, "4h": 0, "1d": 0}),
    "binancearchive": ("Jusqu'à la veille", "CC BY-NC-SA 4.0, trading personnel autorisé, pas de revente", {"1m": 0, "5m": 0, "15m": 0, "30m": 0, "1h": 0, "4h": 0, "1d": 0}),
    "crypto": ("En direct", "Données publiques, usage personnel selon les conditions de la plateforme", {"1m": 0, "5m": 0, "15m": 0, "1h": 0, "4h": 0, "1d": 0}),
    "hyperliquid": ("En direct", "Données publiques, usage personnel selon les conditions de Hyperliquid", {k: v * feeds.HYPER_BARS / 86400 for k, v in data.TIMEFRAMES.items()}),
}
LONG, LIVE, BOTH = "Backtest long", "Direct", "Backtest et direct"


def _entries() -> dict[str, Entry]:
    out: list[Entry] = []
    for row in """ES=F S&P 500=2000-09-18 NQ=F Nasdaq 100=2000-09-18 YM=F Dow Jones=2002-04-05 RTY=F Russell 2000=2017-07-10 GC=F Or=2000-08-30 SI=F Argent=2000-08-30 HG=F Cuivre=2000-08-30
        PL=F Platine=1997-10-29 CL=F Pétrole WTI=2000-08-23 BZ=F Pétrole Brent=2007-07-30 NG=F Gaz naturel=2000-08-30 ZN=F Taux américain 10 ans=2000-09-21 ZB=F Taux américain 30 ans=2000-09-21
        6E=F Euro=2000-09-12 6B=F Livre sterling=2000-10-05 6J=F Yen japonais=2000-09-13 6A=F Dollar australien=2000-11-08 6C=F Dollar canadien=2000-05-23 6S=F Franc suisse=2000-11-10
        ZC=F Maïs=2000-07-17 ZS=F Soja=2000-09-15 ZW=F Blé=2000-07-17 BTC=F Bitcoin CME=2017-12-18 ETH=F Ethereum CME=2021-02-05""".split("\n"):
        out += [Entry("futures", m[2], "yahoo", m[1], m[3], start=m[1] in ("ES=F", "NQ=F", "GC=F"), best=BOTH) for m in re.finditer(r"(\w+=F) (.+?)=(\d{4}-\d\d-\d\d)", row)]
    index = {"^GSPC": ("S&P 500", "1928-01-24"), "^NDX": ("Nasdaq 100", "1985-10-01"), "^DJI": ("Dow Jones", "1992-01-02"), "^RUT": ("Russell 2000", "1987-09-10"), "^GDAXI": ("DAX 40", "1987-12-30"),
             "^FCHI": ("CAC 40", "1990-03-01"), "^STOXX50E": ("Euro Stoxx 50", "2007-03-30"), "^FTSE": ("FTSE 100", "1984-01-03"), "^N225": ("Nikkei 225", "1965-01-05"), "^VIX": ("VIX", "1990-01-02")}
    out += [Entry("indices", label, "yahoo", s, since, "1d", best=LONG) for s, (label, since) in index.items()]
    short = {}
    for k, v in feeds.DUKA_NAMES.items():
        short.setdefault(v, k)
    for n, (label, family, _, year) in feeds.DUKA.items():
        out.append(Entry(family, label, "dukascopy", short.get(n, n), f"{year}-01-01", start=n == "EURUSD", best=LONG))
    out += [Entry("forex", label, "yahoo", f"{label.replace('/', '')}=X", since, best=LIVE) for label, since in
            (("EUR/USD", "2003-12-01"), ("GBP/USD", "2003-12-01"), ("USD/JPY", "1996-10-30"), ("AUD/USD", "2006-05-16"), ("USD/CHF", "2003-09-17"), ("USD/CAD", "2003-09-17"))]
    out += [Entry("stocks", label, "yahoo", s, since, "1d", s == "SPY", BOTH) for s, label, since in
            (("SPY", "SPY, S&P 500", "1993-01-29"), ("QQQ", "QQQ, Nasdaq 100", "1999-03-10"), ("IWM", "IWM, Russell 2000", "2000-05-26"), ("GLD", "GLD, or", "2004-11-18"),
             ("TLT", "TLT, obligations", "2002-07-30"),
             ("AAPL", "Apple", "1980-12-12"), ("MSFT", "Microsoft", "1986-03-13"), ("NVDA", "Nvidia", "1999-01-22"), ("AMZN", "Amazon", "1997-05-15"), ("GOOGL", "Alphabet", "2004-08-19"),
             ("META", "Meta", "2012-05-18"), ("TSLA", "Tesla", "2010-06-29"), ("MC.PA", "LVMH", "2000-01-03"))]
    out += [Entry("spot", label, "binancearchive", s, since, start=s == "BTC/USDT", best=LONG) for s, label, since in
            (("BTC/USDT", "Bitcoin", "2017-08-17"), ("ETH/USDT", "Ethereum", "2017-08-17"), ("SOL/USDT", "Solana", "2020-08-01"), ("BNB/USDT", "BNB", "2017-11-01"), ("XRP/USDT", "XRP", "2018-05-01"))]
    out += [Entry("spot", label, "crypto", f"coinbase:{s}", since, best=BOTH) for s, label, since in
            (("BTC/USD", "Bitcoin", "2015-07-20"), ("ETH/USD", "Ethereum", "2016-05-18"), ("SOL/USD", "Solana", "2021-06-17"), ("BTC/EUR", "Bitcoin en euros", "2015-04-23"))]
    out += [Entry("perps", label, "binancearchive", f"{s}:USDT", since, best=LONG) for s, label, since in
            (("BTC/USDT", "Bitcoin", "2020-01-01"), ("ETH/USDT", "Ethereum", "2020-01-01"), ("SOL/USDT", "Solana", "2020-09-01"))]
    out += [Entry(family, label, "hyperliquid", s, since, best=LIVE) for family, s, label, since in
            (("perps", "BTC", "Bitcoin", "2020-08-19"), ("perps", "ETH", "Ethereum", "2020-08-19"), ("perps", "SOL", "Solana", "2020-09-14"), ("perps", "HYPE", "Hyperliquid", "2024-12-05"),
             ("indices", "xyz:SP500", "S&P 500, perpétuel", "2026-03-18"), ("indices", "xyz:XYZ100", "Nasdaq 100, perpétuel", "2025-10-13"), ("metals", "xyz:GOLD", "Or, perpétuel", "2025-12-22"),
             ("energy", "xyz:CL", "Pétrole WTI, perpétuel", "2026-01-06"), ("stocks", "xyz:NVDA", "Nvidia, perpétuel", "2025-11-12"))]
    return {f"{e.connector}|{e.symbol}": e for e in out}


ENTRIES = _entries()
DEEP = {("binancearchive", "1h"): 100_000, ("crypto", "1h"): 100_000}  # the first download takes the whole history where the source gives it quickly
BARS = {"1m": 20_000, "5m": 30_000, "15m": 25_000, "30m": 20_000, "1h": 30_000, "4h": 10_000, "1d": 12_000}  # what one click reads. "Tout l'historique" goes further


def _depth(e: Entry) -> list[dict]:
    today = datetime.now(UTC).date()
    return [{"tf": tf, "from": max(date.fromisoformat(e.since), today - timedelta(days=int(d)) if d else date.min).isoformat()} for tf, d in SOURCES[e.connector][2].items()]


def catalogue() -> dict:
    """The free markets by family, with what is already stored for each."""
    stored: dict[str, list[dict]] = {}
    for n in data.names():
        src = None if n.startswith("paper-") else connectors.origin(n)
        if src:
            size, start, end = data.extent(n)
            stored.setdefault(f"{src['connector']}|{src['symbol']}", []).append({"name": n, "tf": src["tf"], "bars": size, "start": start, "end": end})
    rows = []
    for i, e in ENTRIES.items():
        c, (delay, terms, _) = connectors.CONNECTORS[e.connector], SOURCES[e.connector]
        asset, kind = identify(e.connector, e.symbol)
        rows.append({"id": i, "family": e.family, "label": e.label, "asset": asset, "source": "Coinbase" if e.symbol.startswith("coinbase:") else c.label, "connector": e.connector, "symbol": e.symbol,
                     "instrument": kind, "instrument_label": INSTRUMENTS[kind], "since": e.since, "depth": _depth(e), "tf": e.tf, "delay": delay, "live": c.every > 0, "terms": terms, "page": c.page,
                     "best": e.best, "starter": e.start, "stored": stored.get(i, []), "note": ROLL if kind == "future" else ""})
    return {"families": [{"id": k, "label": v, "count": sum(r["family"] == k for r in rows)} for k, v in FAMILIES.items()], "markets": rows, "starter": [r["id"] for r in rows if r["starter"]],
            "instruments": INSTRUMENTS, "stored": len(stored), "say": "Gratuit et sans clé. Les prix vont de la source à ton ordinateur, pour ton usage personnel."}


def install(connector: str, symbol: str, tf: str, bars: int, ahead=None) -> dict:
    """Reads a market and stores it, like the Connections page. Returns what is stored."""
    token = common.tell.set(ahead)
    try:
        df = connectors.CONNECTORS[connector].fetch(symbol, tf, bars)
    finally:
        common.tell.reset(token)
    df, repaired = data.repair(df)
    name = data.merge(data.safe_name(connector, symbol, tf), df)
    data.set_source(name, connector, symbol, tf, repaired)
    size, start, end = data.extent(name)
    return {"name": name, "bars": size, "start": start, "end": end}


class _Halt(Exception):
    pass


def split_id(i: str) -> tuple[str, str]:
    """An id of the library, with another timeframe if wanted: yahoo|NQ=F or yahoo|NQ=F@5m."""
    base, _, tf = i.rpartition("@") if "@" in i else (i, "", "")
    e = ENTRIES.get(base)
    if e is None:
        raise ValueError(f"{i} n'est pas dans la bibliothèque. Choisis un marché de la liste.")
    if tf and tf not in SOURCES[e.connector][2]:
        raise ValueError(f"{e.label} n'existe pas en {tf} chez cette source.")
    return base, tf or e.tf


# Dukascopy refuses after about a thousand files, some eleven markets: those most people trade come first
USEFUL = {f"dukascopy|{s}": k for k, s in enumerate(
    "EURUSD XAUUSD US100 US500 GER40 GBPUSD USDJPY WTI US30 FRA40 XAGUSD GBPJPY EURJPY AUDUSD USDCAD USDCHF UK100 BRENT NATGAS US2000 EU50 JPN225".split())}


def everything() -> list[str]:
    """Every free market not stored yet, the most useful ones first: each source then goes on with its own list."""
    have = {(s["connector"], s["symbol"], s["tf"]) for n in data.names() if not n.startswith("paper-") and (s := connectors.origin(n))}
    return sorted((i for i, e in ENTRIES.items() if (e.connector, e.symbol, e.tf) not in have), key=lambda i: (not ENTRIES[i].start, USEFUL.get(i, len(USEFUL))))


def forget(name: str) -> None:
    """A file imported again under the same name is another file: what was said about the first one no longer holds."""
    with _lock:
        notes = _note()
        if notes.pop(name, None) is not None:
            _write(data.home() / "library.json", notes)


def _write(f, value) -> None:
    tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value), "utf-8")
    data.swap(tmp, f)


def gathering(state: str | None = None) -> str | None:
    """Where the first download stands: "on" goes on at the next start, "stopped" and "done" never start again alone, None was never asked."""
    p = data.home() / "gather.json"  # never the file where the notes about imported series are kept
    if state:
        _write(p, {"state": state})
        return state
    try:
        return json.loads(p.read_text("utf-8")).get("state")
    except (OSError, ValueError):
        return None


AGAIN = 2100  # seconds before a source that was busy is asked again, an hour if it still gives nothing. Measured on 31/12/2026: Dukascopy stays closed about half an hour
TRIES = 3    # a market that fails for another reason is asked again twice, then left for the button
_failed: dict[str, int] = {}
_pause = 0


def gather(tell) -> dict:
    """Downloads every free market from its source to this computer. Stopped by the user, it stays stopped; cut by a closed terminal, it goes on at the next start."""
    global _pause
    if gathering() != "on":  # asked by the user: everything gets a new chance
        _failed.clear()
        _pause = 0
    ids = [i for i in everything() if _failed.get(i, 0) < TRIES]
    gathering("on")
    if not ids:
        gathering("done")
        return {"ready": 0, "total": 0, "markets": [], "say": "Tous les marchés gratuits sont déjà sur ton ordinateur."}
    try:
        out = pack(ids, tell, True)
    except Exception:
        raise
    except BaseException:  # the user pressed stop
        gathering("stopped")
        raise
    busy = [m for m in out["markets"] if m.get("busy")]
    for m in out["markets"]:
        if not m["ok"] and not m.get("busy"):
            _failed[m["id"]] = _failed.get(m["id"], 0) + 1
    if busy or any(0 < _failed.get(m["id"], 0) < TRIES for m in out["markets"] if not m["ok"]):
        source = busy[0]["source"] if busy else ""
        _pause = min(3600, _pause * 2) if _pause and busy and not any(m["ok"] and m["source"] == source for m in out["markets"]) else AGAIN
        why = f"{source} demande une pause" if busy else "Une source n'a pas répondu"
        return {**out, "again": _pause, "say": f"{len(ENTRIES) - len(everything())} marchés prêts sur {len(ENTRIES)}. {why}, la suite reprend toute seule dans {_pause // 60} minutes."}
    gathering("done")
    return out


def pack(ids: list[str], tell, deep: bool = False) -> dict:
    """Installs several markets, one source beside the other, one market after the other at each source. One that fails does not stop the rest."""
    todo = list(dict.fromkeys(split_id(i) for i in ids))
    share, rows, stop = dict.fromkeys(todo, 0.0), {}, threading.Event()
    lines: dict[str, list] = {}
    for k in todo:
        lines.setdefault(ENTRIES[k[0]].connector, []).append(k)

    def run(keys):
        for k in keys:
            e = ENTRIES[k[0]]

            def ahead(x, k=k):
                if stop.is_set():
                    raise _Halt
                share[k] = min(1.0, float(x))
            row = {"id": k[0], "label": e.label, "source": connectors.CONNECTORS[e.connector].label, "tf": k[1]}
            if stop.is_set():
                return
            try:
                rows[k] = {**row, "ok": True, **install(e.connector, e.symbol, k[1], deep and DEEP.get((e.connector, k[1])) or BARS[k[1]], ahead)}
            except _Halt:
                return
            except feeds.Busy as x:  # asking again at once would only make it worse: the rest of this source waits
                for j in keys[keys.index(k):]:
                    rows[j] = {**row, "id": j[0], "label": ENTRIES[j[0]].label, "tf": j[1], "ok": False, "busy": True, "error": str(x)}
                    share[j] = 1.0
                return
            except Exception as x:  # said for this market, the others go on
                rows[k] = {**row, "ok": False, "error": str(x) if isinstance(x, (ValueError, PermissionError)) else f"La source ne répond pas ({type(x).__name__}). Réessaie plus tard."}
            share[k] = 1.0

    def view():
        return {"markets": [rows.get(k) or {"id": k[0], "label": ENTRIES[k[0]].label, "tf": k[1], "share": round(share[k], 3)} for k in todo],
                "ready": sum(r["ok"] for r in rows.values()), "total": len(todo)}
    pool = ThreadPoolExecutor(len(lines))
    try:
        jobs = [pool.submit(run, keys) for keys in lines.values()]
        said: set = set()
        while True:
            over = all(j.done() for j in jobs)
            new = [k for k in list(rows) if k not in said]
            said.update(new)
            tell(int(100 * sum(share.values()) / len(todo)) if not over else 100, stage="download", live=view())
            for k in new:
                tell(int(100 * sum(share.values()) / len(todo)), log=("market", {x: rows[k].get(x) for x in ("label", "tf", "ok", "bars", "error")}))
            if over:
                break
            time.sleep(0.25)
        for j in jobs:
            j.result()
    finally:
        stop.set()
        pool.shutdown(wait=False)
    good = [rows[k] for k in todo if rows[k]["ok"]]
    say = (f"{len(good)} marchés prêts sur {len(todo)}." if len(todo) > 1 else "Marché prêt." if good else "Ce marché n'a pas pu être chargé.") + (
        " Relance les autres dans quelques minutes, ce qui est déjà lu est gardé." if len(good) < len(todo) else "")
    return {"ready": len(good), "total": len(todo), "markets": [rows[k] for k in todo], "say": say}


# ---------------------------------------------------------------- do two series share the same clock

SURE, WIDE = 0.5, 14   # correlation under which nothing is said, hours searched on each side


def _grid(df: pd.DataFrame, step: int) -> pd.Series:
    """Move inside each bar (open to close), by number of steps since 1970. Nothing crosses a hole or a night."""
    t = df["timestamp"].dt.as_unit("s").astype("int64").to_numpy()
    return pd.Series(np.log(df["close"].to_numpy() / df["open"].to_numpy()), index=(t - t % step) // step).groupby(level=0).last()


def _corr(a: pd.Series, b: pd.Series, k: int) -> tuple[float | None, int]:
    """Correlation of a(t) with b(t + k steps)."""
    b = b.copy()
    b.index = b.index - k
    both = pd.concat([a, b], axis=1, join="inner").to_numpy()
    if len(both) < 30 or both[:, 0].std() == 0 or both[:, 1].std() == 0:
        return None, len(both)
    return float(np.corrcoef(both.T)[0, 1]), len(both)


def seasons(index: pd.Index, step: int) -> np.ndarray:
    """0 winter, 1 summer in New York and in Paris, 2 the weeks when only one of the two has changed its clocks."""
    t = pd.DatetimeIndex(pd.to_datetime(np.asarray(index) * step, unit="s", utc=True))
    ny, eu = (_dst(t, z) for z in ("America/New_York", "Europe/Paris"))
    return np.where(ny != eu, 2, ny.astype(int))


def _dst(t: pd.DatetimeIndex, zone: str) -> np.ndarray:
    local = t.tz_convert(zone)
    off = (local.tz_localize(None) - t.tz_localize(None)).total_seconds().to_numpy()
    return off != {"America/New_York": -18000, "Europe/Paris": 3600}[zone]


def shift(x: pd.DataFrame, y: pd.DataFrame, step_x: int, step_y: int) -> dict:
    """How many bars late the second series is stamped, measured on the moves inside each bar: the lag where they look the same.
    Measured apart in summer, in winter, and in the weeks when America and Europe do not have the same time difference: a wrong summer time only shows in one of them."""
    step = max(step_x, step_y)
    phase = [int(d["timestamp"].iloc[-1].timestamp()) % min(step, 3600) for d in (x, y)]
    if step_x != step_y:
        name = next(k for k, v in data.TIMEFRAMES.items() if v == step)
        x, y = (d if s == step else feeds.resample(d, name) for d, s in ((x, step_x), (y, step_y)))
    elif phase[0] != phase[1]:
        raise ValueError("Ces deux séries n'ouvrent pas leurs bougies à la même minute, une action commence à la demie. Compare-les avec des bougies de 30 min ou moins.")
    a, b = _grid(x, step), _grid(y, step)
    lags = {str(k): _corr(a, b, k) for k in range(-3, 4)}
    part, seen = {}, {}
    which = seasons(a.index, step)
    for i, label in enumerate(("hiver", "été", "semaines décalées")):
        s = a[which == i]
        got = {k: _corr(s, b, k) for k in range(-3, 4)}
        if got[0][1] >= 30 and (c := {k: v[0] for k, v in got.items() if v[0] is not None}):
            best = max(c, key=c.get)
            part[label] = {"n": got[0][1], "lag": best, "corr": round(c[best], 3), "at_zero": round(c.get(0, 0.0), 3)}
            seen[label] = best if c[best] >= SURE else None
    known = {int(k): v[0] for k, v in lags.items() if v[0] is not None}
    best = max(known, key=known.get) if known else None
    if best is None or known[best] < SURE or (abs(best) == 3 and known[best] < 0.8):  # further than three bars: hours are searched
        hour = max(step, 3600)
        ha, hb = (_grid(feeds.resample(d, "1h"), 3600) if step < 3600 else g for d, g in ((x, a), (y, b)))
        far = {k: c for k in range(-WIDE * 3600 // hour, WIDE * 3600 // hour + 1) if (c := _corr(ha, hb, k)[0]) is not None}
        if far and (top := max(far, key=far.get)) and far[top] >= SURE:
            hours = top * hour / 3600
            return {"aligned": False, "sure": True, "lag_bars": hours * 3600 / step, "shift_minutes": round(hours * 60), "corr": round(far[top], 3),
                    "lags": {k: None if v[0] is None else round(v[0], 3) for k, v in lags.items()}, "n": lags["0"][1], "seasons": part, "gap_bp": None,
                    "say": f"La seconde série est datée {abs(hours):g} h trop {'tard' if hours > 0 else 'tôt'} par rapport à la première."}
    corr = known.get(best) if best is not None else None
    sure = corr is not None and corr >= SURE
    moved = sorted({v for v in seen.values() if v is not None})
    ok = sure and best == 0 and moved in ([0], [])
    j = pd.concat([x.set_index("timestamp")["close"], y.set_index("timestamp")["close"]], axis=1, join="inner").to_numpy()
    if not sure:
        say = "Pas assez de points communs pour juger. Prends deux séries du même marché, sur la même période." if not known else (
            "Ces deux séries ne bougent pas assez ensemble pour comparer leurs horaires. Prends le même marché.")
    elif ok:
        say = "Les deux séries ont la même horloge" + (", été comme hiver." if {"hiver", "été"} <= set(seen) else " sur la période commune.")
    elif len(moved) > 1:
        say = "Le décalage change avec l'heure d'été. L'une des deux séries n'est pas en UTC."
    else:
        say = f"La seconde série est datée {abs(best) * step // 60} min trop {'tard' if best > 0 else 'tôt'} par rapport à la première."
    return {"aligned": ok, "sure": sure, "lag_bars": best, "shift_minutes": None if best is None else best * step // 60, "corr": None if corr is None else round(corr, 3),
            "lags": {k: None if v[0] is None else round(v[0], 3) for k, v in lags.items()}, "n": lags["0"][1], "seasons": part,
            "gap_bp": round(float(np.median(np.abs(j[:, 1] / j[:, 0] - 1)) * 1e4), 1) if len(j) else None, "say": say}


def align(a: str, b: str) -> dict:
    """`shift` on two stored series, over their last 60,000 bars."""
    steps, frames = [], []
    for n in (a, b):
        df = data.load(n).tail(60_000)
        tf = tf_of(n)
        if tf is None:
            raise ValueError(f"L'unité de temps de {n} n'est pas reconnue.")
        steps.append(data.TIMEFRAMES[tf])
        frames.append(df)
    out = shift(*frames, *steps)
    return {"a": {"name": a, "clock": clock(a)["say"]}, "b": {"name": b, "clock": clock(b)["say"]}, "bar_minutes": max(steps) // 60, **out}
