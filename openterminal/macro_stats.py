"""Arithmetic of the macro screen: no network here, every function is tested. Changes of rates are in points, 1 point is 100 basis points."""
from __future__ import annotations

import bisect
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

Line = dict[str, list]


def before(t: list[str], day: str) -> int | None:
    """Position of the last value known on that day."""
    i = bisect.bisect_right(t, day) - 1
    return i if i >= 0 else None


def back(day: str, days: int = 0, months: int = 0) -> str:
    d = date.fromisoformat(day)
    if months:
        y, m = divmod(d.year * 12 + d.month - 1 - months, 12)
        last = (date(y + (m == 11), (m + 1) % 12 + 1, 1) - timedelta(days=1)).day
        d = date(y, m + 1, min(d.day, last))
    return (d - timedelta(days=days)).isoformat()


def change(x: Line, days: int = 0, months: int = 0) -> float | None:
    """Difference with the value known that long ago. None when the series starts later."""
    if not x["t"]:
        return None
    i = before(x["t"], back(x["t"][-1], days, months))
    return None if i is None else x["v"][-1] - x["v"][i]


def rank(v: list[float]) -> float | None:
    """Share of earlier values below the last one, from 0 to 100. Ties count for half."""
    if len(v) < 11:
        return None
    last, past = v[-1], v[:-1]
    return 100 * (sum(x < last for x in past) + 0.5 * sum(x == last for x in past)) / len(past)


def score(v: list[float]) -> float | None:
    """Distance from the average, in standard deviations."""
    if len(v) < 11:
        return None
    s = float(np.std(v, ddof=1))
    return (v[-1] - float(np.mean(v))) / s if s > 1e-12 else None


def last_years(x: Line, years: int) -> Line:
    i = bisect.bisect_left(x["t"], back(x["t"][-1], months=12 * years)) if x["t"] else 0
    return {"t": x["t"][i:], "v": x["v"][i:]}


def thin(x: Line, size: int) -> Line:
    """One value out of n, counted from the end: the latest one always stays."""
    step = max(1, math.ceil(len(x["t"]) / size))
    return {k: x[k][::-1][::step][::-1] for k in ("t", "v")}


def summary(x: Line, years: int = 10) -> dict | None:
    """What a row of the dashboard says about a series."""
    if not x["t"]:
        return None
    w = last_years(x, years)
    return {"value": x["v"][-1], "date": x["t"][-1], "change": x["v"][-1] - x["v"][-2] if len(x["v"]) > 1 else None, "month": change(x, months=1), "year": change(x, months=12),
            "rank": rank(w["v"]), "score": score(w["v"]), "since": w["t"][0], "line": thin(last_years(x, 2), 60)["v"]}


def combine(a: Line, b: Line, f) -> Line:
    """Only on dates both series have."""
    other = dict(zip(b["t"], b["v"], strict=True))
    t = [d for d in a["t"] if d in other]
    mine = dict(zip(a["t"], a["v"], strict=True))
    return {"t": t, "v": [f(mine[d], other[d]) for d in t]}


# ---------------------------------------------------------------- monthly series

def growth(x: Line, months: int, yearly: bool = True) -> Line:
    """Change in % over n months, as a yearly rate if asked. A month missing at the source leaves a hole, it is never filled."""
    known = {t[:7]: v for t, v in zip(x["t"], x["v"], strict=True)}
    t, v = [], []
    for day, now in zip(x["t"], x["v"], strict=True):
        old = known.get(back(day[:7] + "-01", months=months)[:7])
        if old:
            t.append(day)
            v.append(100 * ((now / old) ** (12 / months if yearly else 1) - 1))
    return {"t": t, "v": v}


def steps(x: Line) -> Line:
    """Difference with the month before."""
    known = {t[:7]: v for t, v in zip(x["t"], x["v"], strict=True)}
    rows = [(t, v - known[p]) for t, v in zip(x["t"], x["v"], strict=True) if (p := back(t[:7] + "-01", months=1)[:7]) in known]
    return {"t": [r[0] for r in rows], "v": [r[1] for r in rows]}


def sahm(unemployment: Line) -> Line:
    """Three month average of the unemployment rate, minus its lowest three month average of the twelve months before (Sahm, 2019). 0.5 has marked the start of recessions."""
    s = pd.Series(unemployment["v"], index=pd.PeriodIndex([d[:7] for d in unemployment["t"]], freq="M")).asfreq("M")
    mean = s.rolling(3, min_periods=2).mean()  # one month was never surveyed
    gap = (mean - mean.shift(1).rolling(12, min_periods=11).min()).where(s.notna()).dropna()
    return {"t": [f"{p}-01" for p in gap.index], "v": [float(v) for v in gap]}


def regime(growth_line: Line, inflation_line: Line, months: int = 12) -> list[dict]:
    """Growth against its trend, inflation against its own past year. Only months both series cover."""
    both = combine(growth_line, inflation_line, lambda a, b: (a, b))
    names = {(True, True): "overheating", (True, False): "expansion", (False, True): "stagflation", (False, False): "slowdown"}
    return [{"date": t, "growth": g, "inflation": i, "name": names[g >= 0, i > 0]} for t, (g, i) in zip(both["t"], both["v"], strict=True)][-months - 1:]


# ---------------------------------------------------------------- yield curve

def forwards(par: dict[float, float]) -> dict:
    """Zero-coupon curve worked out of par yields, half year by half year, then the rates it implies for later. In %, compounded twice a year."""
    x = sorted(par)
    grid = np.arange(0.5, min(30, x[-1]) + 0.25, 0.5)
    coupon = PchipInterpolator(x, [par[k] for k in x])(grid) / 100
    price: list[float] = []
    for c in coupon:
        price.append((1 - c / 2 * sum(price)) / (1 + c / 2))
    df = {0.0: 1.0, **{float(g): p for g, p in zip(grid, price, strict=True)}}

    def rate(a: float, b: float) -> float:
        return 200 * ((df[a] / df[b]) ** (1 / (2 * (b - a))) - 1)
    ends = [float(g) for g in grid if g == int(g)]
    return {"zero": {g: rate(0, g) for g in ends}, "year": {g - 1: rate(g - 1, g) for g in ends}, "rate": rate}


def five_five(five: float, ten: float) -> float:
    """Average of years 6 to 10 implied by the 5 and 10 year rates, with the formula FRED uses for its 5-year, 5-year forward."""
    return 200 * (((1 + ten / 200) ** 20 / (1 + five / 200) ** 10) ** 0.1 - 1)


def move(short: float, long: float, still: float = 0.02) -> str:
    """Name of a move of the curve from the changes of the 2 and 10 year yields. Bull means yields fall and bonds rise."""
    slope, level = long - short, (long + short) / 2
    if abs(slope) < still - 1e-9:
        return "still" if abs(level) < still - 1e-9 else "bull_parallel" if level < 0 else "bear_parallel"
    return ("bull" if level < 0 else "bear") + ("_steepener" if slope > 0 else "_flattener")


def bond_returns(yields: Line, years: float) -> Line:
    """Index of a bond always renewed at par, estimated from its yield alone: interest of the days passed, then the price at the new yield."""
    level, out = 100.0, [100.0]
    for i in range(1, len(yields["t"])):
        c, y = yields["v"][i - 1] / 100, yields["v"][i] / 100
        days = (date.fromisoformat(yields["t"][i]) - date.fromisoformat(yields["t"][i - 1])).days
        n = 2 * years
        price = c / y * (1 - (1 + y / 2) ** -n) + (1 + y / 2) ** -n if y > 1e-9 else 1 + c * years
        level *= price + c * days / 365
        out.append(level)
    return {"t": yields["t"], "v": out}


# ---------------------------------------------------------------- markets

HORIZONS = {"day": None, "week": {"days": 7}, "month": {"months": 1}, "quarter": {"months": 3}, "year": {"months": 12}}


def performance(x: Line) -> dict:
    """Returns against the last price known at each past date, yearly volatility over 21 sessions, distance to the highest close of the year."""
    last, day = x["v"][-1], x["t"][-1]
    out: dict = {"value": last, "date": day}
    for name, ago in HORIZONS.items():
        i = len(x["v"]) - 2 if ago is None else before(x["t"], back(day, **ago))
        out[name] = last / x["v"][i] - 1 if i is not None and i >= 0 else None
    i = before(x["t"], f"{int(day[:4]) - 1}-12-31")
    out["ytd"] = last / x["v"][i] - 1 if i is not None else None
    week = [(t, v) for t, v in zip(x["t"][-45:], x["v"][-45:], strict=True) if date.fromisoformat(t).weekday() < 5][-22:]
    logs = np.diff(np.log([v for _, v in week]))
    out["volatility"] = float(np.std(logs, ddof=1) * math.sqrt(252)) if len(logs) == 21 else None
    out["peak"] = last / max(last_years(x, 1)["v"]) - 1
    out["line"] = thin(last_years(x, 1), 60)["v"]
    return out


def returns(lines: dict[str, Line], calendar: list[str]) -> pd.DataFrame:
    """Daily returns on the days of one market. A day an asset did not quote is a hole, not a zero."""
    out = {}
    for k, x in lines.items():
        s = pd.Series(x["v"], index=x["t"], dtype=float)
        s = s[s.index.isin(calendar)]
        out[k] = s.pct_change(fill_method=None)
    return pd.DataFrame(out).reindex(calendar)


def correlations(moves: pd.DataFrame, window: int) -> list[list[float | None]]:
    c = moves.tail(window).corr(min_periods=max(20, window * 2 // 3))
    return [[None if math.isnan(v) else float(v) for v in row] for row in c.to_numpy()]


def rolling_correlation(moves: pd.DataFrame, a: str, b: str, window: int = 63) -> Line:
    s = moves[[a, b]].dropna()
    r = s[a].rolling(window).corr(s[b]).dropna()
    return {"t": list(r.index), "v": [float(v) for v in r]}


APPETITE = {"trend": 1, "small": 1, "fear": -1, "term": 1, "credit": -1}


def appetite(spx: Line, rut: Line, vix: Line, vix3m: Line, credit: Line, window: int = 504) -> dict | None:
    """Five market signs, each turned into its rank over the two years before that day, then averaged. 100 is full appetite for risk. Nothing here looks ahead."""
    f = pd.DataFrame({k: pd.Series(x["v"], index=x["t"], dtype=float) for k, x in (("spx", spx), ("rut", rut), ("vix", vix), ("vix3m", vix3m), ("credit", credit))}).sort_index()
    f["credit"] = f["credit"].ffill(limit=7)  # published two days late
    f = f[f["spx"].notna()]
    signs = pd.DataFrame({"trend": f["spx"] / f["spx"].rolling(200).mean() - 1, "small": f["rut"].pct_change(63, fill_method=None) - f["spx"].pct_change(63, fill_method=None),
                          "fear": f["vix"], "term": f["vix3m"] / f["vix"], "credit": f["credit"]})
    ranks = signs.rolling(window, min_periods=window // 2).rank(pct=True) * 100
    for k, way in APPETITE.items():
        if way < 0:
            ranks[k] = 100 - ranks[k]
    total = ranks.mean(axis=1, skipna=False).dropna()
    if total.empty:
        return None
    day = total.index[-1]
    return {"date": day, "value": float(total.iloc[-1]), "parts": {k: {"rank": float(ranks.loc[day, k]), "value": float(signs.loc[day, k])} for k in APPETITE},
            "line": {"t": list(total.index), "v": [float(v) for v in total]}}


# ---------------------------------------------------------------- futures positions

def nets(rows: list[dict], long: str, short: str) -> Line:
    """Longs minus shorts, in % of all open contracts."""
    good = sorted((r["report_date_as_yyyy_mm_dd"][:10], 100 * (float(r[long]) - float(r[short])) / float(r["open_interest_all"])) for r in rows
                  if float(r.get("open_interest_all") or 0) > 0 and long in r and short in r)
    return {"t": [g[0] for g in good], "v": [g[1] for g in good]}


def positions(legacy: list[dict], groups: dict[str, tuple[str, str]], fine: list[dict], years: int = 3) -> dict | None:
    """One market: speculators against hedgers, rank and distance over three years, and who stands behind in the finer report."""
    spec = nets(legacy, "noncomm_positions_long_all", "noncomm_positions_short_all")
    hedge = nets(legacy, "comm_positions_long_all", "comm_positions_short_all")
    if len(spec["t"]) < 12:
        return None
    newest = max(legacy, key=lambda r: r["report_date_as_yyyy_mm_dd"])
    held = [(r["report_date_as_yyyy_mm_dd"][:10], float(r["open_interest_all"])) for r in legacy if float(r.get("open_interest_all") or 0) > 0]
    held.sort()
    known = {"t": [h[0] for h in held], "v": [h[1] for h in held]}
    i = before(known["t"], back(known["t"][-1], days=6))  # the report came out twice a week in December 2026: a week is counted in days, not in reports
    recent, other = last_years(spec, years)["v"], last_years(hedge, years)["v"]
    behind = {k: nets(fine, *pair) for k, pair in groups.items()}
    return {"date": spec["t"][-1], "net": spec["v"][-1], "contracts": float(newest["noncomm_positions_long_all"]) - float(newest["noncomm_positions_short_all"]),
            "week": change(spec, days=6), "month": change(spec, days=27), "rank": rank(recent), "score": score(recent), "low": min(recent), "high": max(recent),
            "hedgers": hedge["v"][-1], "hedgers_rank": rank(other), "open": held[-1][1], "open_change": held[-1][1] / known["v"][i] - 1 if i is not None else None, "weeks": len(recent),
            "line": [round(v, 2) for v in recent], "history": {"t": spec["t"], "spec": [round(v, 2) for v in spec["v"]], "hedge": [round(v, 2) for v in hedge["v"]]},
            "behind": {k: {"net": x["v"][-1], "week": change(x, days=6), "date": x["t"][-1]} for k, x in behind.items() if len(x["v"]) > 1}}
