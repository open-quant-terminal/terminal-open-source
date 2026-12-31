"""How the trades live: the road from entry to exit, the hours that pay, and what tighter exits would have given."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

from .engine import Account, Costs
from .indicators import Cache
from .introspect import last_bar
from .nights import shares
from .report import split_at, tested

STEPS = 41
DAYS, HOURS = 7, 24


@njit(cache=True)
def _roads(high, low, close, t, unit, steps):
    """Best, worst and current move of each trade at `steps` equal moments of its life, in R."""
    out = np.zeros((len(t), 3, steps))
    for i in range(len(t)):
        a, b, side, entry, leave = int(t[i, 0]), int(t[i, 1]), t[i, 2], t[i, 3], t[i, 4]
        n = b - a + 1  # each held bar, then the exit price
        best, worst, now, at = 0.0, 0.0, 0.0, 0
        was = (0.0, 0.0, 0.0)
        for j in range(n):
            if j < n - 1:
                up, down, last = high[a + j], low[a + j], close[a + j]
            else:
                up, down = last_bar(high[b], low[b], leave, side, int(t[i, 7]))
                last = leave
            good, bad = (up - entry, entry - down) if side > 0 else (entry - down, up - entry)
            was = (best, worst, now)
            best, worst, now = max(best, good / unit[i]), max(worst, bad / unit[i]), (last - entry) * side / unit[i]
            while at < steps and at / (steps - 1) * n <= j + 1 + 1e-9:
                f = at / (steps - 1) * n - j
                for q, (x, y) in enumerate(((was[0], best), (was[1], worst), (was[2], now))):
                    out[i, q, at] = x + (y - x) * f
                at += 1
        for q, v in enumerate((best, worst, now)):
            out[i, q, steps - 1] = v
    return out


@njit(cache=True)
def _exits(open_, high, low, t, unit, real, comm, slip, due, stops, goals):
    """Average result of the same entries with a tighter stop and target. An infinite level changes nothing.
    `due`: nights paid for one unit since the first bar, by a buyer then by a seller."""
    out, hit = np.zeros((len(stops), len(goals))), np.zeros((len(stops), len(goals)))
    for i in range(len(t)):
        a, b, side, entry, leave = int(t[i, 0]), int(t[i, 1]), t[i, 2], t[i, 3], t[i, 4]
        for x in range(len(stops)):
            for y in range(len(goals)):
                got, won = real[i], real[i] > 0
                for j in range(a, b + 1):
                    kept = (due[0 if side > 0 else 1, j] - due[0 if side > 0 else 1, a]) / unit[i]
                    first = entry if j == a else open_[j]
                    why = int(t[i, 7]) if j == b else -1
                    up, down = high[j], low[j]
                    if why == 0:  # left at the open
                        up = down = first
                    elif why == 2:  # its own target closed it: nothing beyond
                        up, down = (max(first, leave), down) if side > 0 else (up, min(first, leave))
                    good, bad = (up - entry, down - entry) if side > 0 else (entry - down, entry - up)
                    gap = (first - entry) * side / unit[i]
                    if bad / unit[i] <= -stops[x]:  # both levels in one bar: the stop is counted
                        got = min(gap, -stops[x])
                        got -= (entry * comm + (entry + got * side * unit[i]) * (comm + slip)) / unit[i] + kept
                        won = False
                        break
                    if why != 1 and good / unit[i] >= goals[y]:  # its own stop comes first too
                        got = goals[y] - (entry * comm + (entry + goals[y] * side * unit[i]) * (comm + slip)) / unit[i] - kept
                        won = got > 0
                        break
                out[x, y] += got
                hit[x, y] += won
    return out / len(t), hit / len(t)


def _levels(v: np.ndarray, shares: tuple[float, ...]) -> list[float]:
    """Round levels inside what the trades really reached."""
    out = []
    for q in np.quantile(v, shares):
        if q > 0:
            p = 10 ** np.floor(np.log10(q))
            out.append(float(np.round(q / p * 2) / 2 * p))
    return sorted(set(out))


def _table(when: pd.DatetimeIndex, r: np.ndarray, pnl: np.ndarray) -> dict:
    at = np.asarray(when.day_of_week, dtype=int) * HOURS + np.asarray(when.hour, dtype=int)
    count, sums, money = (np.bincount(at, weights=w, minlength=DAYS * HOURS).reshape(DAYS, HOURS) for w in (np.ones(len(r)), r, pnl))
    return {"count": count.astype(int).tolist(), "r": sums.tolist(), "pnl": money.tolist()}


def review(spec: dict, cache: Cache, costs: Costs = Costs(), account: Account = Account(), start: str | None = None, end: str | None = None,
           unseen: float = 0.0, reveal: bool = False) -> dict:
    """Same period and same trades as the report: the part kept aside stays closed until `reveal`."""
    a, b, _, _ = split_at(cache, start, end, unseen, reveal)
    res, cut, unit, stop = tested(spec, cache, costs, account, a, b)
    t = res.trades
    if not len(t):
        return {"trades": 0}
    o, h, lo, c = (cut.df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    real = t[:, 6] / (unit * t[:, 5])
    road = _roads(h, lo, c, t, unit, STEPS)
    win = t[:, 6] > 0

    def mean(who: np.ndarray) -> dict | None:
        if not who.any():
            return None
        m = road[who].mean(axis=0)
        return {"count": int(who.sum()), "best": m[0].tolist(), "worst": m[1].tolist(), "now": m[2].tolist()}

    protected = bool((stop > 0).all())
    stops = [.25, .5, .75] if protected else _levels(road[:, 1, -1], (.3, .5, .7, .85))
    goals = [.5, 1., 1.5, 2., 3.] if protected else _levels(road[:, 0, -1], (.3, .5, .7, .85, .95))
    due = np.cumsum(shares(cut.df["timestamp"], costs.financing, costs.carry) * np.r_[0.0, c[:-1]], axis=1)
    given, won = _exits(o, h, lo, t, unit, real, costs.commission_bps / 1e4, costs.fill(), due, np.array([*stops, np.inf]), np.array([*goals, np.inf]))
    when = pd.DatetimeIndex(res.timestamps)[t[:, 0].astype(int)]
    return {"trades": len(t), "stop": protected, "all": mean(np.ones(len(t), bool)), "win": mean(win), "loss": mean(~win),
            "exits": {"stops": [*stops, None], "goals": [*goals, None], "r": given.tolist(), "won": won.tolist()},
            "clock": {"utc": _table(when, real, t[:, 6]), "paris": _table(when.tz_convert("Europe/Paris"), real, t[:, 6])}}
