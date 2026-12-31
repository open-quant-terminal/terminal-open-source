"""Does this market behave differently at certain hours, days or months? Each average comes with the reasons to doubt it.

One observation = one trade a person could take: buy at the open of the hour (or session), sell at its close; for a day, from the close of the day
before to its own close; for a month, from close to close. Returns are simple, a session or an hour counts once a day.

How a cell is judged
- `excess`: its mean minus the mean of all the cells of the same table. A market that rises makes every hour green: that is not a season.
  Sessions do not last the same time: each is compared with what the average hour would have earned over its own length.
- `p`: score test with random signs. Under "no season", the sum over a week of (1 if in the cell - share of the cell) x (return - what is usual) is as likely up as down.
  Whole weeks are flipped together (months for the table of months): what happens inside a week, and hours more nervous than others, stay as they are.
- `p_all`: the same draws, compared with the largest value over every cell of every table on the screen. Hundreds of cells are looked at: this one counts.
- the first 70% of the history finds, its two halves must agree, and the last 30%, never used to choose, must agree too.
- `net`: the mean in the direction of the trade, minus the costs of one round trip and the nights it lasted.
Only a cell that passes everything is `kept`.
"""
from __future__ import annotations

from datetime import timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr, USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday

from .engine import Costs
from .nights import shares

CLOCKS = {"UTC": "UTC", "New York": "America/New_York", "Paris": "Europe/Paris"}
SHARE = 0.7      # part that finds, the rest confirms
MIN_CELL = 20    # observations of the first part below which nothing is concluded
LEVEL = 0.05
DRAWS = 2000
SESSIONS = ("asia", "london", "new_york", "after")
LABELS = {"hour": "Heure", "weekday": "Jour de la semaine", "day": "Jour du mois", "month": "Mois", "trading_day": "Jour de bourse du mois", "turn": "Passage de mois",
          "holiday": "Veille de jour férié américain", "session": "Séance", "matrix": "Heure et jour"}
NEEDS = "Il faut au moins 60 jours d'historique pour chercher une saisonnalité. Charge plus de barres dans Connexions."


class Closed(AbstractHolidayCalendar):
    """Days the New York stock exchange is closed."""
    rules = [Holiday("New Year", month=1, day=1, observance=lambda d: d + timedelta(days=1) if d.weekday() == 6 else d), USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
             Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday), Holiday("Independence", month=7, day=4, observance=nearest_workday),
             USLaborDay, USThanksgivingDay, Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


@lru_cache(1)
def closed_days() -> pd.DatetimeIndex:
    return Closed().holidays("1970-01-01", f"{pd.Timestamp.now().year + 2}-12-31")


def eves(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Last weekday before each closed day of the New York exchange. Known in advance."""
    off = closed_days()
    off = off[(off >= start) & (off <= end + pd.Timedelta(days=10)) & (off.day_of_week < 5)]
    out = off - pd.Timedelta(days=1)
    for _ in range(4):
        out = out.where((out.day_of_week < 5) & ~out.isin(off), out - pd.Timedelta(days=1))
    return out


# ---------------------------------------------------------------- observations

def _groups(df: pd.DataFrame, by: list) -> pd.DataFrame:
    g = df.groupby(by, sort=False)
    out = g.agg(open=("open", "first"), close=("close", "last"), ts=("ts", "first"), bars=("ts", "size"), buy=("buy", "sum"), sell=("sell", "sum"))
    return out.assign(**{k: out[k] - g[k].first() for k in ("buy", "sell")})  # bought at the open: what was due before it is not paid


def tables(df: pd.DataFrame, clock: str = "UTC", costs: Costs = Costs()) -> dict[str, pd.DataFrame]:
    """One table per way of cutting time: columns key (the cell, None = not one of them), x (return), w (length, 1 except for sessions), when (date of the trade), week (what is flipped together),
    buy and sell (nights paid by each side while it lasts)."""
    if clock not in CLOCKS:
        raise ValueError("Choisis l'heure UTC, de New York ou de Paris.")
    step = df["timestamp"].diff().dt.total_seconds().median()
    whole = step >= 86400  # daily bars carry a date, not an hour: no clock to change
    utc = df["timestamp"]
    d = pd.DataFrame({"ts": utc, "open": df["open"].to_numpy(), "close": df["close"].to_numpy()})
    d["buy"], d["sell"] = shares(utc, costs.financing, costs.carry)
    loc = (utc if whole else utc.dt.tz_convert(CLOCKS[clock])).dt.tz_localize(None)
    d["date"], d["hour"] = loc.dt.normalize(), loc.dt.hour
    weekend = not (d["date"].dt.day_of_week == 5).mean() > 0.02
    if weekend:  # the market sleeps on Saturday: what trades on Sunday evening belongs to Monday, a few bars after midnight to Friday
        wd = d["date"].dt.day_of_week
        day = d["date"] + pd.to_timedelta(np.where(wd == 6, 1, np.where(wd == 5, -1, 0)), unit="D")
    else:
        day = d["date"]
    d["day"] = day
    out = {}

    def table(name, f, key, when=None):
        when = f["ts"] if when is None else when
        naive = pd.DatetimeIndex(when).tz_localize(None) if pd.DatetimeIndex(when).tz is not None else pd.DatetimeIndex(when)
        week = naive.to_period("M" if name == "month" else "W").astype("int64").to_numpy()
        t = pd.DataFrame({"key": key, "x": f["x"].to_numpy(float), "w": f["bars"].to_numpy(float) if name == "session" else 1.0, "when": naive, "week": week,
                          "buy": f["buy"].to_numpy(float), "sell": f["sell"].to_numpy(float)}).dropna(subset=["x"])
        if len(t):
            out[name] = t.reset_index(drop=True)
    if step <= 14400:
        h = _groups(d, ["date", "hour"]).reset_index()
        h["x"] = h["close"] / h["open"] - 1
        table("hour", h, h["hour"].astype(int))
        table("matrix", h, h["date"].dt.day_of_week * 24 + h["hour"])
    if step <= 3600:
        ny = utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
        m = (ny.dt.hour * 60 + ny.dt.minute).to_numpy()
        of = np.select([(m >= 1080) | (m < 180), m < 570, m < 960], [0, 1, 2], 3)
        s = _groups(d.assign(of=of, date=(ny + pd.Timedelta(hours=6)).dt.normalize()), ["date", "of"]).reset_index()
        s["x"] = s["close"] / s["open"] - 1
        table("session", s, s["of"].astype(int))
    days = d.groupby("day").agg(close=("close", "last"), ts=("ts", "first"), buy=("buy", "sum"), sell=("sell", "sum"))
    days["x"] = days["close"].pct_change()
    i = days.index
    table("weekday", days, i.day_of_week, i)
    table("day", days, i.day, i)
    ym = i.to_period("M")
    rank = pd.Series(1, index=i).groupby(ym).cumsum().to_numpy().astype(float)
    if i[0].day > 4:
        rank[ym == ym[0]] = np.nan  # the month began before the file
    table("trading_day", days, rank, i)
    # Last trading day of the month: read on the calendar, never on the bars that follow.
    if weekend:
        nxt = pd.DatetimeIndex(np.busday_offset(i.to_numpy().astype("datetime64[D]"), 1, roll="forward", holidays=closed_days().to_numpy().astype("datetime64[D]")))
    else:
        nxt = i + pd.Timedelta(days=1)
    turn = np.where((nxt.to_period("M") != ym) | (rank <= 3), 1.0, 0.0)
    turn[np.isnan(rank) & (turn == 0)] = np.nan
    table("turn", days, turn, i)
    if len(i) > 250:
        table("holiday", days, i.isin(eves(i[0], i[-1])).astype(float), i)
    month = days["close"].groupby(ym).last()
    f = pd.DataFrame({"x": month.pct_change(), "buy": days["buy"].groupby(ym).sum(), "sell": days["sell"].groupby(ym).sum()})
    if i[-1].to_period("M") == nxt[-1].to_period("M"):
        f.iloc[-1] = np.nan  # the current month is not over
    table("month", f, f.index.month, f.index.to_timestamp())
    return out


# ---------------------------------------------------------------- judgement

def _score(t: pd.DataFrame, cells: np.ndarray) -> np.ndarray:
    """One line per week, one column per cell: the sum whose sign is drawn."""
    ok = t["key"].notna().to_numpy()
    key, x, w = t["key"].to_numpy(float)[ok], t["x"].to_numpy()[ok], t["w"].to_numpy()[ok]
    week = np.unique(t["week"].to_numpy()[ok], return_inverse=True)[1]
    y = x - w * x.sum() / w.sum()
    at = np.searchsorted(cells, key)
    s = np.zeros((week.max() + 1, len(cells)))
    np.add.at(s, (week, at), y)
    share = np.bincount(at, w, minlength=len(cells)) / w.sum()
    return s - np.bincount(week, y)[:, None] * share


def judge(tabs: dict[str, pd.DataFrame], draws: int = DRAWS, seed: int = 0) -> tuple[dict[str, np.ndarray], int]:
    """p and p_all of every cell of every table, on the rows given. Returns also the number of cells looked at."""
    rng = np.random.default_rng(seed)
    real, drawn, where = [], [], []
    for name, t in tabs.items():
        cells = np.unique(t["key"].dropna().to_numpy(float))
        s = _score(t, cells)
        count = t["key"].value_counts().reindex(cells).to_numpy()
        size = np.sqrt((s**2).sum(axis=0))
        live = (size > 1e-15) & (count >= MIN_CELL)
        if name in ("turn", "holiday"):
            live &= cells == 1  # the other one is only the rest of the days
        size = np.where(live, size, np.inf)
        signs = np.random.default_rng([seed, len(s)]).choice(np.array([-1.0, 1.0]), (draws, len(s))) if name != "month" else rng.choice(np.array([-1.0, 1.0]), (draws, len(s)))
        real.append(np.abs(s.sum(axis=0)) / size)  # tables cut by the same weeks share their draws: what they have in common is kept
        drawn.append(np.abs(signs @ s) / size)
        where += [(name, c, bool(k)) for c, k in zip(cells, live, strict=True)]
    z, d = np.concatenate(real), np.concatenate(drawn, axis=1)
    top = d.max(axis=1)
    p = (1 + (d >= z - 1e-12).sum(axis=0)) / (draws + 1)
    p_all = (1 + (top[:, None] >= z - 1e-12).sum(axis=0)) / (draws + 1)
    return {(n, c): (float(p[i]), float(p_all[i])) if ok else (None, None) for i, (n, c, ok) in enumerate(where)}, sum(ok for *_, ok in where)


def _error(t: pd.DataFrame, x: np.ndarray, rows: np.ndarray) -> float:
    """Standard error of a mean when the trades of the same week may be linked."""
    s = np.bincount(np.unique(t["week"].to_numpy()[rows], return_inverse=True)[1], x - x.mean())
    g = len(s)
    return float(np.sqrt((s**2).sum() * g / max(1, g - 1)) / len(x))


def _mean(x: np.ndarray) -> float | None:
    return float(x.mean()) if len(x) else None


def _verdict(c: dict, reveal: bool = True) -> str:
    if c["rest"]:
        return "rest"
    if c["p_all"] is None:
        return "few"
    if c["p_all"] > LEVEL:
        return "luck"
    if c["halves"][0] * c["excess_past"] <= 0 or c["halves"][1] * c["excess_past"] <= 0 or reveal and (c["unseen_excess"] is None or c["unseen_excess"] * c["excess_past"] <= 0):
        return "unstable"
    if c["net"] <= 0 or reveal and c["unseen_net"] <= 0 or c["excess_past"] * c["side"] <= 0:
        return "costs"
    return "kept" if reveal else "past"


def study(df: pd.DataFrame, clock: str = "UTC", costs: Costs = Costs(), draws: int = DRAWS, seed: int = 0, curve: bool = True, share: float = SHARE,
          reveal: bool = True) -> dict:
    """Every figure of a cell is read on the first `share` of the bars, as in the backtest. The end is only read by the names in `unseen_`, and by none of them until `reveal`."""
    k, end = len(df) - int(len(df) * round(1 - share, 9)), df["timestamp"].iloc[-1]
    seal = df["timestamp"].iloc[k] if k < len(df) else end + pd.Timedelta(days=1)
    if not reveal:
        df = df.iloc[:k].reset_index(drop=True)
    tabs = tables(df, clock, costs)
    days = len(tabs.get("weekday", ()))
    if days < 60:
        raise ValueError(NEEDS)
    first, last = df["timestamp"].iloc[0], df["timestamp"].iloc[-1]
    cut, half = seal.tz_localize(None), (first + (min(seal, end) - first) / 2).tz_localize(None)
    # The past is cut out of the prices first: a day or a session open at the cut never carries what came after it.
    past = tables(df.iloc[:k].reset_index(drop=True), clock, costs) if k < len(df) else tabs
    ps, cells = judge({k: t for k, t in past.items() if len(t) > 1}, draws, seed)
    fee = 2 * (costs.fill() + costs.commission_bps / 1e4)
    out, kept = {}, []
    for name, t in past.items():
        after = tabs[name][tabs[name]["when"] > t["when"].max()] if k < len(df) else t.iloc[:0]
        t = pd.concat([t.assign(seen=True), after.assign(seen=False)], ignore_index=True)
        t = t[t["key"].notna()]
        x, key, when = t["x"].to_numpy(), t["key"].to_numpy(float), t["when"].to_numpy()
        seen = t["seen"].to_numpy(bool)
        parts = {"past": seen, "a": seen & (when < half), "b": seen & (when >= half), "unseen": ~seen}
        w = t["w"].to_numpy()
        over = {k: np.where(m, x - w * x[m].sum() / max(w[m].sum(), 1e-12), np.nan) for k, m in parts.items()}  # return minus what is usual for its length
        rows = []
        for c in np.unique(key):
            on = key == c
            v = x[on & seen]
            if not len(v):
                continue
            gap = {k: _mean(y[on & parts[k]]) for k, y in over.items()}
            new = x[on & parts["unseen"]]
            m, e = float(v.mean()), _error(t, v, on & seen)
            way = 1 if m >= 0 else -1
            held = t["buy" if way > 0 else "sell"].to_numpy()
            nights, later = float(held[on & seen].mean()), held[on & parts["unseen"]]
            p, p_all = ps.get((name, c), (None, None))
            r = {"key": int(c), "n": len(v), "mean": m, "median": float(np.median(v)), "hit": float((v > 0).mean()), "low": m - 1.96 * e, "high": m + 1.96 * e, "excess": gap["past"] or 0.0,
                 "rest": name in ("turn", "holiday") and c == 0,
                 "side": way, "net": float(way * m - fee - nights), "nights": nights,
                 "p": p, "p_all": p_all, "stable": bool(gap["a"] and gap["b"] and gap["a"] * gap["b"] > 0), "excess_past": gap["past"] or 0.0,
                 "halves": [gap["a"] or 0.0, gap["b"] or 0.0], "n_unseen": len(new),
                 "unseen_net": float(way * new.mean() - fee - later.mean()) if len(new) else None,
                 "unseen_mean": float(new.mean()) if len(new) else None, "unseen_excess": gap["unseen"]}
            r["verdict"] = _verdict(r, reveal)
            if r["verdict"] in ("kept", "past"):
                kept.append({"table": name, "key": r["key"], "side": way})
            rows.append(r)
        out[name] = {"label": LABELS[name], "mean": _mean(x[parts["past"]]), "n": int(parts["past"].sum()), "cells": rows}
    return {"clock": clock, "start": first.isoformat(), "end": last.isoformat(), "days": days, "cut": cut.isoformat(), "revealed": reveal, "cells": cells, "expected_by_luck": round(cells * LEVEL, 1),
            "looks_good_alone": sum(p is not None and p <= LEVEL for p, _ in ps.values()), "level": LEVEL, "draws": draws, "cost": fee,
            "tables": out, "kept": kept, "years": yearly(df, cut) if curve else None,
            "say": _say(cells, kept, sum(p is not None and p <= LEVEL for p, _ in ps.values()))}


def _say(cells: int, kept: list, alone: int) -> str:
    end = "Aucune ne résiste à toutes les vérifications." if not kept else "Une seule résiste à toutes les vérifications." if len(kept) == 1 else f"{len(kept)} résistent à toutes les vérifications."
    return f"{cells} cases regardées. {alone} semblent bonnes prises seules, le hasard en donne environ {round(cells * LEVEL)}. {end}"


def yearly(df: pd.DataFrame, cut: pd.Timestamp | None = None) -> dict | None:
    """Average path of a year, from 0 on January 1st, one point a week, with the range between years (10 to 90%). Only whole years count,
    and only those over before `cut`; the current one is drawn apart."""
    close = df.groupby(df["timestamp"].dt.floor("D").dt.tz_localize(None))["close"].last()
    grid = np.arange(0, 53) * 7
    rows, now = {}, None
    for y in close.index.year.unique():
        c = close[close.index.year == y]
        before = close[close.index < f"{y}-01-01"]
        if not len(before) and c.index[0].day_of_year > 7:
            continue
        base = before.iloc[-1] if len(before) else c.iloc[0]
        line = c.reindex(pd.date_range(f"{y}-01-01", periods=365)).ffill().fillna(base).to_numpy() / base - 1
        done = c.index[-1] >= pd.Timestamp(f"{y}-12-28")
        if done and cut is not None and c.index[-1] >= cut:
            continue
        if done:
            rows[int(y)] = line[grid[:-1]].tolist() + [float(c.iloc[-1] / base - 1)]
        else:
            now = {"year": int(y), "line": line[grid[grid < c.index[-1].day_of_year]].tolist()}
    if not rows:
        return None
    a = np.array(list(rows.values()))
    return {"day": grid.tolist(), "years": list(rows), "count": len(rows), "mean": a.mean(axis=0).tolist(), "low": np.percentile(a, 10, axis=0).tolist() if len(a) >= 5 else None,
            "high": np.percentile(a, 90, axis=0).tolist() if len(a) >= 5 else None, "lines": a.tolist() if len(a) <= 30 else None, "now": now, "enough": len(a) >= 10,
            "up": float((a[:, -1] > 0).mean())}
