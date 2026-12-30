"""Do the markets on hand move together? One line per asset, whatever the number of feeds that quote it.

Two feeds of Bitcoin are not two markets: they are grouped, the longest one speaks for the asset, and the others serve to check its prices.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from . import connectors, data, markets

MOST, FEWEST, RECENT = 16, 60, 60
FUNDS = {"spy": "sp500", "voo": "sp500", "ivv": "sp500", "gspc": "sp500", "qqq": "nasdaq", "ixic": "nasdaq", "dia": "dow",
         "iwm": "russell", "gld": "gold", "slv": "silver", "uso": "oil", "ibit": "btc"}
MAJORS = ("sp500", "nasdaq", "russell", "dax", "gold", "silver", "oil", "eurusd", "gbpusd", "usdjpy", "btc", "eth")


def _bare(symbol: str) -> str:
    return re.sub(r"(=F|=X|\.[A-Za-z]+)$", "", symbol.split(":")[-1]).strip("^").replace("/", "").replace("-", "").replace("_", "").lower()


def underlying(name: str) -> tuple[str, str]:
    """(key, label) of the asset behind a feed: BTC/USD, BTC/USDC and BTCUSDT are Bitcoin, ES=F and SPY are the S&P 500."""
    symbol = (connectors.origin(name) or {}).get("symbol")
    if not symbol:  # read in the file name: connector_SYMBOL_timeframe
        symbol = re.sub(r"_[0-9]+[a-zA-Z]+$", "", name)
        if m := re.match(r"^crypto_[a-z0-9]+-([A-Z0-9]+)-([A-Z0-9]+)", symbol):
            symbol = f"{m[1]}/{m[2]}"
        elif "_" in symbol:
            symbol = re.sub(r"^futures-", "", symbol.split("_", 1)[1])
    pair = re.match(r"^(?:[a-z0-9]+:)?([A-Za-z0-9]+)/([A-Za-z0-9]+)", symbol)
    root = _bare(symbol)
    base = pair[1].lower() if pair and pair[2].upper() in ("USD", "USDT", "USDC", "USDE", "FDUSD", "BUSD", "DAI") else None
    for x in (root, base, re.sub(r"(usdt|usdc|usd)$", "", root)):
        if not x:
            continue
        x = FUNDS.get(x, x)
        m = next((m for m in markets.MARKETS.values() if x == m.id or x in m.words or x == _bare(m.symbol)), None)
        if m:
            return m.id, m.label
    return (base or root), (base or root).upper()


def daily(df: pd.DataFrame) -> pd.Series:
    ts = pd.DatetimeIndex(df["timestamp"])
    return pd.Series(df["close"].to_numpy("float64"), index=ts).groupby(ts.floor("D")).last()


def bets(c: np.ndarray) -> float:
    """How many independent markets would spread the risk as much: exponential of the entropy of the eigenvalues."""
    w = np.clip(np.linalg.eigvalsh(c), 0, None)
    w = w[w > 1e-12] / w.sum()
    return float(np.exp(-(w * np.log(w)).sum()))


def order(c: np.ndarray) -> list[int]:
    """Markets that move together stand next to each other."""
    if len(c) < 3:
        return list(range(len(c)))
    d = np.sqrt(np.clip((1 - c) / 2, 0, None))
    np.fill_diagonal(d, 0)
    return leaves_list(linkage(squareform((d + d.T) / 2, checks=False), "average", optimal_ordering=True)).tolist()


def _majors() -> list[str]:
    def get(m):
        try:
            return markets.ensure(m, "1d")
        except Exception:  # one closed source must not hide the others
            return None
    with ThreadPoolExecutor(6) as pool:
        return [n for n in pool.map(get, MAJORS) if n]


def study(names: list[str], majors: bool = False, without: tuple | list = ()) -> dict:
    """`without`: assets left out by the user. They stay in the list of groups, to be put back."""
    groups: dict[str, dict] = {}
    for name in dict.fromkeys([*names, *(_majors() if majors else [])]):
        key, label = underlying(name)
        g = groups.setdefault(key, {"key": key, "label": label, "feeds": []})
        g["feeds"].append((name, daily(data.load(name))))
    kept, short = [], []
    for g in groups.values():
        g["feeds"].sort(key=lambda f: -len(f[1]))
        (kept if len(g["feeds"][0][1]) >= FEWEST else short).append(g)
    checks = []
    for g in groups.values():
        first, x = g["feeds"][0]
        for name, y in g["feeds"][1:]:
            both = pd.concat([x, y], axis=1, join="inner").dropna()
            both = both.iloc[:-1]  # the last day is still running, and the feeds were not read at the same minute
            ch = both.pct_change().dropna()
            moves = len(ch) >= 5 and ch.std().min() > 0
            level = both.iloc[:, 1] / both.iloc[:, 0]
            scale = float(level.median()) if len(level) else np.nan
            checks.append({"label": g["label"], "a": first, "b": name, "days": len(both), "correlation": float(ch.corr().iloc[0, 1]) if moves else None,
                           "gap": float((level / scale - 1).abs().median()) if len(level) >= 5 else None, "same_price": bool(abs(scale - 1) < 0.02)})
    out = {"groups": [{"key": g["key"], "label": g["label"], "used": g["feeds"][0][0], "feeds": [f[0] for f in g["feeds"]], "days": len(g["feeds"][0][1])} for g in groups.values()],
           "short": [g["label"] for g in short], "checks": checks, "labels": []}
    kept = sorted((g for g in kept if g["key"] not in without), key=lambda g: -len(g["feeds"][0][1]))[:MOST]
    if len(kept) < 2:
        return out
    table = pd.DataFrame({g["label"]: g["feeds"][0][1] for g in kept}).dropna()
    x = table.pct_change().dropna()
    x = x.loc[:, x.std() > 0]
    if len(x) < 20 or x.shape[1] < 2:
        raise ValueError("these markets share fewer than 20 days")
    c = x.corr().to_numpy()
    x = x.iloc[:, order(c)]
    c, last = x.corr().to_numpy(), x.tail(RECENT).corr().to_numpy()
    # Out of the worst tenth of days of one market, how many are among the worst of the other: 10% by chance.
    # A correlation measured on the bad days of the whole list would be wrong: choosing days on their sum pushes the markets apart.
    worst = (x.rank(method="first") <= max(1, len(x) // 10)).to_numpy("float64")
    stress = worst.T @ worst / worst.sum(axis=0)[0] if len(x) >= 100 else None
    at = np.unique(np.linspace(min(RECENT, len(x)) - 1, len(x) - 1, min(160, len(x))).astype(int))
    pairs = []
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            line = x.iloc[:, i].rolling(RECENT, min_periods=20).corr(x.iloc[:, j]).to_numpy()[at] if len(x) > RECENT + 20 else None
            pairs.append({"a": x.columns[i], "b": x.columns[j], "all": c[i, j], "recent": last[i, j], "stress": None if stress is None else stress[i, j],
                          "low": None if line is None else float(np.nanmin(line)), "high": None if line is None else float(np.nanmax(line)), "line": line})
    pairs.sort(key=lambda p: -abs(p["all"]))
    return {**out, "labels": list(x.columns), "matrix": c, "recent": last, "stress": stress, "pairs": pairs, "bets": bets(c), "bets_recent": bets(np.nan_to_num(last)),
            "days": len(x), "start": x.index[0].isoformat(), "end": x.index[-1].isoformat(), "time": (x.index[at].as_unit("s").astype("int64")).tolist(), "window": RECENT}
