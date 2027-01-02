"""Why a trade was opened, what happened during it, why it was closed."""
from __future__ import annotations

import numpy as np
from numba import njit

from . import rules
from .display import describe
from .engine import REASONS, Account, Costs, Result, paid
from .indicators import CATALOG, Cache
from .strategy import _all, _operand, run, signals


@njit(cache=True)
def last_bar(high, low, leave, side, why):
    """Highest and lowest price counted on the bar that closed a trade. Closed on a signal, it left at the open; on its stop, nothing worse and no gain is sure.
    On its target, what the bar did against it counts, since it may have come first; at the end of the prices or of its hours, the whole bar was lived."""
    if why == 2:
        return (leave, min(low, leave)) if side > 0 else (max(high, leave), leave)
    return (max(high, leave), min(low, leave)) if why in (3, 4) else (leave, leave)


def excursions(cache: Cache, t: np.ndarray) -> tuple[float, float]:
    """Best and worst price move during the trade, in price. On the exit bar the worst point counts, and the best one only if it is sure."""
    a, b, side, entry, leave = int(t[0]), int(t[1]), t[2], t[3], t[4]
    up, down = last_bar(float(cache.df["high"].iloc[b]), float(cache.df["low"].iloc[b]), leave, side, int(t[7]))
    high = np.r_[cache.df["high"].to_numpy()[a:b], up, entry]
    low = np.r_[cache.df["low"].to_numpy()[a:b], down, entry]
    return (high.max() - entry, entry - low.min()) if side > 0 else (entry - low.min(), high.max() - entry)


@njit(cache=True)
def _sweep(high, low, t):
    out = np.empty((len(t), 2))
    for i in range(len(t)):
        a, b, entry, leave = int(t[i, 0]), int(t[i, 1]), t[i, 3], t[i, 4]
        up, down = last_bar(high[b], low[b], leave, t[i, 2], int(t[i, 7]))
        up, down = max(entry, up), min(entry, down)
        for j in range(a, b):
            up, down = max(up, high[j]), min(down, low[j])
        out[i, 0], out[i, 1] = (up - entry, entry - down) if t[i, 2] > 0 else (entry - down, up - entry)
    return out


def excursions_all(cache: Cache, trades: np.ndarray) -> np.ndarray:
    """The same as `excursions` for every trade at once, one row each."""
    return _sweep(cache.df["high"].to_numpy(), cache.df["low"].to_numpy(), trades)


def overview(result: Result, cache: Cache, stop: np.ndarray) -> list[dict]:
    """One line per trade. r = result divided by the amount at risk, or None without a stop."""
    out = []
    for k, t in enumerate(result.trades):
        d = float(stop[int(t[0]) - 1])
        best, worst = excursions(cache, t)
        unit = d if d > 0 else t[3] / 100  # without a stop: percent of the entry price
        out.append({"k": k, "side": int(t[2]), "pnl": t[6], "move": (t[4] - t[3]) * t[2] / unit, "best": best / unit, "worst": worst / unit,
                    "bars": int(t[1] - t[0]), "reason": REASONS[int(t[7])], "time": result.timestamps.iloc[int(t[0])].isoformat()})
    return out


def _uses(spec: dict) -> list[dict]:
    seen: dict[str, dict] = {}
    for x in rules.indicators(spec):
        if not x.get("tf"):  # a line of another timeframe has not the same bars
            seen.setdefault(x["ind"] + str(sorted((x.get("p") or {}).items())), x)
    return list(seen.values())


def explain(spec: dict, cache: Cache, k: int, costs: Costs = Costs(), account: Account = Account(), before: int = 70, after: int = 25) -> dict:
    target, stop, goal, _ = signals(spec, cache)
    res = run(spec, cache, costs, account)
    if not 0 <= k < len(res.trades):
        raise KeyError("unknown trade")
    t = res.trades[k]
    first, last, side = int(t[0]), int(t[1]), int(t[2])
    n = len(cache.df)
    a, b = max(0, first - before), min(n, last + after + 1)
    decide = first - 1
    d, g = float(stop[decide]), float(goal[decide])
    name = "long" if side > 0 else "short"

    def rows(which: str, at: int):
        return [{"cond": c, **{k: float(_operand(c[k], cache)[at]) if k in c else None for k in ("a", "b")}, "ok": bool(_all([c], cache)[at]),
                 "strip": _all([c], cache)[a:b].tolist()} for c in spec.get(which) or []]

    df = cache.df.iloc[a:b]
    leave = max(last - 1, 0)
    exits = rows("exit_" + name, leave) if int(t[7]) == 0 else []
    opposite = rows("short" if side > 0 else "long", leave) if int(t[7]) == 0 else []
    series = []
    for x in _uses(spec):
        info = CATALOG[x["ind"]]
        for o, v in zip(info.outputs, cache.get(x["ind"], x.get("p")), strict=True):
            series.append({"name": info.name, "output": o, "params": x.get("p") or {}, "values": v[a:b].tolist()})
    return {
        "k": k, "total": len(res.trades), "start": a, "entry_bar": first - a, "exit_bar": last - a, "decision_bar": decide - a,
        "time": (df["timestamp"].astype("int64") // 10**9).tolist(), **{c: df[c].tolist() for c in ("open", "high", "low", "close", "volume")},
        "side": side, "entry": t[3], "exit": t[4], "size": t[5], "pnl": t[6], "reason": REASONS[int(t[7])],
        "stop": t[3] - side * d if d > 0 else None, "goal": t[3] + side * g if g > 0 else None,
        "costs": float(sum(x[0] for x in paid(res.trades[k:k + 1], costs).values())),
        "trade": overview(Result(res.timestamps, res.equity, res.worst, res.position, res.trades[k:k + 1], {}), cache, stop)[0],
        "entry_rules": rows(name, decide), "exit_rules": exits if any(r["ok"] for r in exits) else opposite, "series": series, "display": {s["name"]: describe(s["name"]) for s in series},
        "held": (np.sign(target[a:b]) == side).tolist(),
    }
