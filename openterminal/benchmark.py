"""A strategy next to a benchmark: the same market held, another series, or an index. Same days, same start."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import Account, Costs, backtest
from .indicators import Cache
from .macro import cached
from .report import split_at
from .strategy import signals

INDICES = {"SPX": "S&P 500", "RUT": "Russell 2000", "DJX": "Dow Jones"}


def index(code: str) -> pd.Series:
    """Daily closes of an index, dividends not included."""
    from . import macro_sources as src
    got = cached(f"bench_{code.lower()}", 6, lambda: src.cboe(code, "1990-01-01"))
    if not got["data"]:
        raise ConnectionError("Cet indice ne répond pas. Réessaie dans un moment ou choisis un autre repère.")
    return pd.Series(got["data"]["v"], pd.to_datetime(got["data"]["t"]))


def daily(ts: pd.Series, values: np.ndarray) -> pd.Series:
    """Last value of each UTC day."""
    day = pd.DatetimeIndex(ts).tz_convert("UTC").tz_localize(None).normalize()
    return pd.Series(np.asarray(values, float), day).groupby(level=0).last()


def figures(v: np.ndarray, r: np.ndarray, per_year: float) -> dict:
    years, total, sd = len(r) / per_year, v[-1] / v[0] - 1, r.std(ddof=1)
    return {"return": float(total), "cagr": float((1 + total) ** (1 / years) - 1) if years >= 0.25 and total > -1 else None, "volatility": float(sd * np.sqrt(per_year)),
            "sharpe": float(r.mean() / sd * np.sqrt(per_year)) if sd > 1e-12 else 0.0, "drawdown": float((v / np.maximum.accumulate(v) - 1).min())}


def measure(own: pd.Series, other: pd.Series) -> dict:
    """Both series on the days they share. beta: slope of the strategy's changes on the benchmark's. alpha: what is left a year once that share is removed,
    with its t statistic (ordinary least squares, no risk-free rate). same_risk: return of the strategy once its size gives it the volatility of the benchmark."""
    both = pd.concat([own, other], axis=1, join="inner").dropna()
    if len(both) < 21:
        raise ValueError("Moins de 20 jours en commun avec ce repère. Choisis-en un autre ou allonge la période.")
    s, b = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
    if min(s.min(), b.min()) <= 0:
        raise ValueError("Le capital ou le repère tombe à zéro : la comparaison n'a pas de sens.")
    x, y = b[1:] / b[:-1] - 1, s[1:] / s[:-1] - 1
    n, span = len(x), (both.index[-1] - both.index[0]).days / 365.25
    per_year = n / span
    vx, dx = float(((x - x.mean()) ** 2).sum()), x - x.mean()
    beta = float((dx * y).sum() / vx) if vx > 1e-18 else 0.0
    alpha = float(y.mean() - beta * x.mean())
    rest = y - alpha - beta * x
    error = float(np.sqrt((rest**2).sum() / (n - 2) * (1 / n + x.mean() ** 2 / vx))) if vx > 1e-18 else 0.0
    gap, sx, sy = y - x, x.std(ddof=1), y.std(ddof=1)
    size = float(sx / sy) if sy > 1e-12 else 0.0
    scaled = np.cumprod(np.maximum(1 + size * y, 0))
    up, down = x > 0, x < 0
    last = both.groupby(both.index.year).last()
    before = last.shift().fillna(both.iloc[0])
    years = (last / before - 1).to_numpy()
    months = both.groupby(both.index.to_period("M")).last()
    m = (months / months.shift().fillna(both.iloc[0]) - 1).to_numpy()
    at = np.unique(np.linspace(0, n, min(n + 1, 1500)).astype(int))
    return {
        "days": n, "years": float(span), "start": both.index[0].date().isoformat(), "end": both.index[-1].date().isoformat(), "own": figures(s, y, per_year), "other": figures(b, x, per_year),
        "beta": beta, "alpha": alpha * per_year, "alpha_t": alpha / error if error > 1e-15 else None, "correlation": float(np.corrcoef(x, y)[0, 1]) if min(sx, sy) > 1e-12 else None,
        "tracking": float(gap.std(ddof=1) * np.sqrt(per_year)), "information": float(gap.mean() / gap.std(ddof=1) * np.sqrt(per_year)) if gap.std(ddof=1) > 1e-12 else None,
        "excess": float(s[-1] / s[0] - b[-1] / b[0]), "same_risk": {"size": size, "return": float(scaled[-1] - 1)},
        "up_capture": float(y[up].mean() / x[up].mean()) if up.any() else None, "down_capture": float(y[down].mean() / x[down].mean()) if down.any() else None,
        "months": len(m), "months_ahead": int((m[:, 0] > m[:, 1]).sum()), "by_year": [{"year": int(k), "own": float(p), "other": float(q)} for k, (p, q) in zip(last.index, years, strict=True)],
        "time": [int(t.timestamp()) for t in both.index[at]], "curve_own": (s / s[0])[at], "curve_other": (b / b[0])[at],
    }


def compare(spec: dict, cache: Cache, against: str, other: Cache | None = None, costs: Costs = Costs(), account: Account = Account(), start: str | None = None, end: str | None = None,
            unseen: float = 0.0, reveal: bool = False) -> dict:
    """`against`: "" for the same market held, "index:SPX" for an index, else the name of the series given in `other`.
    The part kept aside stays closed here too."""
    a, b, _, _ = split_at(cache, start, end, unseen, reveal)
    df = cache.df.iloc[a:b].reset_index(drop=True)
    res = backtest(df, *(x[a:b] for x in signals(spec, cache)), costs, account)
    own, first, until = daily(res.timestamps, res.equity), df["timestamp"].iloc[0], df["timestamp"].iloc[-1]
    zero = first.tz_convert("UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
    if against.startswith("index:"):
        code = against[6:]
        if code not in INDICES:
            raise KeyError(f"unknown benchmark: {code}")
        line, name = index(code), INDICES[code]
        past = line[line.index <= zero]
        begin = float(past.iloc[-1]) if len(past) and (zero - past.index[-1]).days < 7 else None
        line = line[(line.index > zero) & (line.index <= own.index[-1])]
    else:
        d = (other or cache).df
        d = d[(d["timestamp"] >= first) & (d["timestamp"] <= until)]
        if d.empty:
            raise ValueError("Ce repère n'a aucun prix sur la période testée.")
        line, name = daily(d["timestamp"], d["close"].to_numpy()), against
        begin = float(d["open"].iloc[0]) if (d["timestamp"].iloc[0] - first).days < 7 else None
    if begin:  # both start from the money before the first bar
        own.loc[zero], line.loc[zero] = account.cash, begin
    return {"against": against, "name": name, **measure(own.sort_index(), line.sort_index())}
