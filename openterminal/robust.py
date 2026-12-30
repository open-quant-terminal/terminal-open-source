"""Is a good backtest solid, or lucky? Monte-Carlo, market regimes, harsher costs, other settings, random entries, unseen data."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd

from .engine import Account, Costs, Result, backtest
from .indicators import Cache
from .metrics import bar_returns, bars_per_year, deflated_sharpe
from .optimize import apply, setting_value, tunables
from .strategy import run, signals

METHODS = ("bootstrap", "shuffle", "blocks")
SIZES = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
MIN_TRADES = 30          # below this, a figure per group says almost nothing
FACTORS = (0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5)
TIMES = (0.0, 1.0, 1.5, 2.0, 3.0)
STOPS = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
GOALS = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0)
Tick = Callable[[int], None]


def shares(r: Result) -> np.ndarray:
    """Result of each trade as a share of the capital it was taken with."""
    if not len(r.trades):
        return np.array([])
    before = r.equity[np.maximum(r.trades[:, 0].astype(int) - 1, 0)]
    return np.clip(r.trades[:, 6] / np.where(before > 0, before, np.inf), -0.999, None)


# ---------------------------------------------------------------- Monte-Carlo

def _draw(share: np.ndarray, paths: int, method: str, skip: float, rng: np.random.Generator) -> np.ndarray:
    n = len(share)
    if method == "shuffle":
        out = rng.permuted(np.tile(share, (paths, 1)), axis=1)
    elif method == "blocks":  # keeps winning and losing streaks together
        size = max(2, round(n ** (1 / 3)))
        first = rng.integers(0, n, (paths, n // size + 1))
        out = share[((first[:, :, None] + np.arange(size)) % n).reshape(paths, -1)[:, :n]]
    else:
        out = share[rng.integers(0, n, (paths, n))]
    return np.where(rng.random(out.shape) < skip, 0.0, out) if skip else out


def _fall(curve: np.ndarray) -> np.ndarray:
    return (curve / np.maximum.accumulate(curve, axis=1) - 1).min(axis=1)


def _bins(v: np.ndarray, real: float | None = None, n: int = 40) -> dict:
    lo, hi = np.percentile(v, [0.5, 99.5])
    if real is not None:
        lo, hi = min(lo, real), max(hi, real)
    if hi - lo < 1e-9:
        lo, hi = lo - 0.005, hi + 0.005
    near = max(float(np.percentile(v, 97)), lo if real is None else real)
    more = near < lo + 0.6 * (hi - lo)  # a few huge draws would crush all the others in one bar: they share the last one
    if more:
        hi = near + 0.02 * (near - lo)
    count, _ = np.histogram(np.clip(v, lo, hi), n, (lo, hi))
    return {"count": count.tolist(), "low": float(lo), "high": float(hi), "more": more}


def monte_carlo(r: Result, method: str = "bootstrap", paths: int = 2000, skip: float = 0.0, limit: float = 0.2, seed: int = 0) -> dict:
    """Thousands of other histories made with the same trades. Position size stays a share of the capital."""
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    if not 100 <= paths <= 10_000 or not 0 <= skip <= 0.9 or not 0 < limit < 1:
        raise ValueError("paths between 100 and 10000, skip between 0 and 0.9, limit between 0 and 1")
    share = shares(r)[-5000:]
    if len(share) < 10:
        raise ValueError("Il faut au moins 10 trades pour une simulation Monte-Carlo.")
    rng, n = np.random.default_rng(seed), len(share)
    at = np.unique(np.linspace(0, n, min(120, n + 1)).astype(int))
    kept, end, fall = [], {k: [] for k in SIZES}, {k: [] for k in SIZES}
    size = max(1, 2_000_000 // n)  # by batches: thousands of trades times thousands of paths would fill the memory
    for a in range(0, paths, size):
        draw = _draw(share, min(size, paths - a), method, skip, rng)
        for k in SIZES:
            curve = np.c_[np.ones(len(draw)), np.cumprod(1 + np.clip(draw * k, -0.999, None), axis=1)]
            end[k].append(curve[:, -1] - 1)
            fall[k].append(_fall(curve))
            if k == 1:
                kept.append(curve[:, at])
    curves = np.concatenate(kept)
    final, worst = np.concatenate(end[1.0]), np.concatenate(fall[1.0])
    own = np.r_[1, np.cumprod(1 + share)]
    own_fall = float(_fall(own[None])[0])
    return {
        "method": method, "paths": paths, "trades": n, "skip": skip, "limit": limit, "at": at.tolist(),
        "bands": np.percentile(curves, [5, 25, 50, 75, 95], axis=0).tolist(), "samples": curves[:: max(1, paths // 40)][:40].tolist(), "real": own[at].tolist(),
        "final": {**_bins(final, own[-1] - 1), "real": float(own[-1] - 1), "p5": float(np.percentile(final, 5)), "p50": float(np.median(final)), "p95": float(np.percentile(final, 95))},
        "drawdown": {**_bins(worst, own_fall), "real": own_fall, "p5": float(np.percentile(worst, 5)), "p50": float(np.median(worst)), "p95": float(np.percentile(worst, 95))},
        "loss": float((final < 0).mean()), "beyond": float((worst <= -limit).mean()),
        "sizes": [{"scale": k, "median": float(np.median(e := np.concatenate(end[k]))), "low": float(np.percentile(e, 5)), "loss": float((e < 0).mean()),
                   "drawdown": float(np.percentile(f := np.concatenate(fall[k]), 5)), "beyond": float((f <= -limit).mean()), "half": float((f <= -0.5).mean())} for k in SIZES],
    }


# ---------------------------------------------------------------- market regimes

def sizing(r: Result, paths: int = 1000, seed: int = 0) -> dict:
    """Average growth per trade, and the falls that come with it, for the same trades taken smaller or larger. The size with the best growth is Kelly's."""
    x = shares(r)
    if len(x) < 10:
        raise ValueError("at least 10 trades are needed")
    rng = np.random.default_rng(seed)
    n = min(len(x), 500)
    draws = x[rng.integers(0, len(x), (paths, n))]
    worst = -x.min() if x.min() < 0 else 0.0

    def growth(f: float) -> float | None:
        return None if f * worst >= 1 else float(np.log1p(f * x).mean())

    def falls(f: float) -> tuple[float, float]:
        path = np.cumprod(np.maximum(1 + f * draws, 0), axis=1)
        down = (path / np.maximum(np.maximum.accumulate(path, axis=1), 1) - 1).min(axis=1)
        return float(np.median(down)), float(np.percentile(down, 5))
    top, best = min(1000.0, 0.999 / worst) if worst else 1000.0, 0.0
    if x.mean() > 0:  # growth is concave: one peak
        lo, hi = 0.0, top
        for _ in range(80):
            a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            lo, hi = (a, hi) if growth(a) < growth(b) else (lo, b)
        best = (lo + hi) / 2
    reach = min(top, max(2.0, best * 2.2)) if best else min(top, 3.0)
    rows = []
    for f in np.linspace(0, reach, 45):
        mid, low = falls(f)
        rows.append({"scale": float(f), "growth": growth(f), "drawdown": mid, "low": low})
    marks = {}
    for name, f in (("now", 1.0), ("half", best / 2), ("kelly", best)):
        g = growth(f)
        mid, low = falls(f)
        marks[name] = {"scale": f, "growth": g, "after": None if g is None else float(np.expm1(g * 100)), "drawdown": mid, "low": low}
    return {"rows": rows, "marks": marks, "trades": len(x), "per_story": n}


REGIMES = ("up", "down", "calm", "choppy", "wild")


def regimes(cache: Cache, span: int = 20, memory: int = 500) -> np.ndarray:
    """Regime of each bar, read with the past only: -1 while there is not enough history, then an index in REGIMES."""
    df = cache.df
    close = df["close"].astype("float64")
    vol = pd.Series(cache.get("ATR", {"timeperiod": 14})[0]) / close.reset_index(drop=True).abs()
    rank = vol.rolling(memory, min_periods=memory // 5).rank(pct=True).to_numpy()
    close = close.reset_index(drop=True)
    move = close - close.shift(span)
    path = close.diff().abs().rolling(span).sum()
    straight = (move.abs() / path.where(path > 0)).fillna(0).to_numpy()  # 1 = straight line, 0 = back and forth
    adx = cache.get("ADX", {"timeperiod": 14})[0]
    trend = (adx >= 25) & (straight >= 0.3)
    up = move.to_numpy() > 0
    out = np.select([rank >= 0.9, trend & up, trend, rank < 0.4], [4, 0, 1, 2], 3)
    out[np.isnan(rank) | np.isnan(adx) | np.isnan(move.to_numpy())] = -1
    return out


def by_regime(r: Result, cache: Cache, seed: int = 0) -> dict:
    kind, share = regimes(cache), shares(r)
    known = kind >= 0
    ts = pd.DatetimeIndex(r.timestamps)
    # A trade belongs to the regime read at the close where it was decided, one bar before the entry.
    mine = kind[np.maximum(r.trades[:, 0].astype(int) - 1, 0)] if len(share) else np.array([], int)
    rng, rows = np.random.default_rng(seed), []
    close = cache.df["close"].to_numpy("float64")
    step = np.r_[0, np.diff(np.log(np.where(close > 0, close, np.nan)))]
    for i, name in enumerate(REGIMES):
        x, pnl = share[mine == i], r.trades[mine == i, 6]
        loss = -pnl[pnl < 0].sum()
        means = x[rng.integers(0, len(x), (1000, len(x)))].mean(axis=1) if 5 <= len(x) <= 20_000 else None
        here = np.r_[False, kind[:-1] == i]
        rows.append({"regime": name, "time": float((kind == i).sum() / max(1, known.sum())), "market": float(np.expm1(np.nansum(step[here]))),
                     "trades": len(x), "net": float(pnl.sum()), "win_rate": float((pnl > 0).mean()) if len(x) else None, "profit_factor": float(pnl[pnl > 0].sum() / loss) if loss > 0 else None,
                     "average": float(x.mean()) if len(x) else None, "low": float(np.percentile(means, 5)) if means is not None else None,
                     "high": float(np.percentile(means, 95)) if means is not None else None,
                     "enough": len(x) >= MIN_TRADES, "curve": (np.r_[1.0, np.cumprod(1 + x)][np.unique(np.linspace(0, len(x), min(120, len(x) + 1)).astype(int))]).tolist()})
    at = np.unique(np.linspace(0, len(kind) - 1, min(1500, len(kind))).astype(int))
    since = len(kind) - 1 - int(np.flatnonzero(np.r_[True, kind[1:] != kind[:-1]])[-1])
    return {"rows": rows, "unknown": int((mine < 0).sum()), "now": REGIMES[kind[-1]] if known[-1] else None, "since": since + 1,
            "time": (ts[at].astype("int64") // 10 ** {"s": 0, "ms": 3, "us": 6, "ns": 9}[ts.unit]).tolist(), "price": close[at], "kind": kind[at]}


# ---------------------------------------------------------------- stress on costs and settings

def _brief(r: Result) -> dict:
    m = r.metrics
    return {"return": m["total_return"], "sharpe": m["sharpe"], "drawdown": m["max_drawdown"], "profit_factor": m["profit_factor"], "trades": m["trades"]}


def cost_stress(spec: dict, cache: Cache, costs: Costs, account: Account) -> dict:
    """Same signals, dearer execution. Rows: spread and slippage. Columns: commission."""
    s = signals(spec, cache)
    def go(a: float, b: float) -> Result:
        return backtest(cache.df, *s, replace(costs, spread_bps=costs.spread_bps * a, slippage_bps=costs.slippage_bps * a, commission_bps=costs.commission_bps * b), account)
    grid = [[go(a, b).metrics["total_return"] for b in TIMES] for a in TIMES]
    limit = None
    if grid[0][0] > 0 and costs.fill() + costs.commission_bps > 0:
        lo, hi = 0.0, 1.0
        while hi < 64 and go(hi, hi).metrics["net_profit"] > 0:
            lo, hi = hi, hi * 2
        if hi < 64:
            for _ in range(10):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if go(mid, mid).metrics["net_profit"] > 0 else (lo, mid)
            limit = lo
    return {"times": list(TIMES), "grid": grid, "break_even": limit, "double": grid[TIMES.index(2.0)][TIMES.index(2.0)], "free": costs.fill() + costs.commission_bps == 0}


def sensitivity(spec: dict, cache: Cache, costs: Costs, account: Account, tick: Tick = lambda n: None) -> dict:
    """Each setting moved alone, the others unchanged. A solid idea does not collapse when a number changes a little."""
    rows, near = [], []
    for p in tunables(spec)[:12]:
        base = setting_value(spec, p.paths[0])
        values = sorted({max(1, round(base * f)) if p.integer else round(base * f, 4) for f in FACTORS} | {base})
        points = []
        for v in values:
            try:
                b = _brief(run(apply(spec, [p], [v]), cache, costs, account))
            except ValueError:  # some combinations make no sense, a fast average slower than the slow one for example
                continue
            points.append({"value": v, **b})
            if v != base:
                near.append(b["return"] > 0)
        rows.append({"label": p.label, "base": base, "points": points})
        tick(1)
    return {"rows": rows, "tested": len(near), "winners": float(np.mean(near)) if near else None}


def exits(spec: dict, cache: Cache, costs: Costs, account: Account) -> dict:
    """Every stop against every target, with the same entries."""
    target = signals(spec, cache)[0]
    atr = cache.get("ATR", {"timeperiod": int(spec.get("atr", 14))})[0]
    zero = np.zeros(len(target))
    grid = [[_brief(backtest(cache.df, target, atr * a if a else zero, atr * b if b else zero, costs, account)) for b in GOALS] for a in STOPS]
    return {"stops": list(STOPS), "goals": list(GOALS), "grid": [[x["return"] for x in row] for row in grid], "drawdown": [[x["drawdown"] for x in row] for row in grid],
            "stop": float(spec.get("sl_atr", 0)), "goal": float(spec.get("tp_atr", 0)), "winners": float(np.mean([x["return"] > 0 for row in grid for x in row]))}


# ---------------------------------------------------------------- luck

def random_entries(spec: dict, cache: Cache, costs: Costs, account: Account, paths: int = 300, seed: int = 0, tick: Tick = lambda n: None) -> dict:
    """The same positions (number, length, side) placed at random dates, with the same stops, sizes and costs."""
    target, sl, tp = signals(spec, cache)
    done = backtest(cache.df, target, sl, tp, costs, account)
    real, way = done.metrics["total_return"], np.sign(target)
    first = done.trades[:, 0].astype(int) - 1  # bar of each decision
    change = np.r_[np.flatnonzero(way[1:] != way[:-1]) + 1, len(way)]
    last = np.minimum(change[np.searchsorted(change, first, side="right")], np.r_[first[1:], len(way)])  # the wish ends, or the next trade starts
    hold, side = last - first, done.trades[:, 2].astype(int)
    idle = int(len(way) - hold.sum())
    if len(hold) < 10:
        return {"paths": 0, "real": real, "p": None}
    rng, got = np.random.default_rng(seed), []
    for i in range(paths):
        order = rng.permutation(len(hold))
        gaps = np.diff(np.r_[0, np.sort(rng.integers(0, idle + 1, len(hold))), idle])  # the idle bars, cut at random
        n = np.empty(2 * len(hold) + 1, int)
        v = np.zeros_like(n)
        n[::2], n[1::2], v[1::2] = gaps, hold[order], side[order]
        want = np.repeat(v, n)
        want[(np.cumsum(n) - n)[1::2]] *= 2  # each one is a new signal
        got.append(backtest(cache.df, want, sl, tp, costs, account).metrics["total_return"])
        if i % 50 == 49:
            tick(1)
    x = np.array(got)
    return {"paths": paths, "real": real, "p": float((1 + (x >= real).sum()) / (paths + 1)), "median": float(np.median(x)), "p95": float(np.percentile(x, 95)), **_bins(x, real)}


# ---------------------------------------------------------------- periods

def slice_of(r: Result, a: int, b: int) -> dict:
    """One stretch of a longer backtest. Trades count where they close."""
    eq, closed = r.equity[max(a - 1, 0):b], r.trades[(r.trades[:, 1] >= a) & (r.trades[:, 1] < b), 6]
    x, loss = bar_returns(eq), -closed[closed < 0].sum()
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    ts = r.timestamps
    return {"start": ts.iloc[a].isoformat(), "end": ts.iloc[b - 1].isoformat(), "return": float(eq[-1] / eq[0] - 1) if eq[0] > 0 else 0.0,
            "sharpe": float(x.mean() / sd * np.sqrt(bars_per_year(ts))) if sd > 1e-12 else 0.0, "drawdown": float((eq / np.maximum.accumulate(eq) - 1).min()) if eq[0] > 0 else 0.0,
            "trades": len(closed), "win_rate": float((closed > 0).mean()) if len(closed) else None, "profit_factor": float(closed[closed > 0].sum() / loss) if loss > 0 else None}


def periods(r: Result, parts: int = 6, share: float = 0.7) -> dict:
    n, cut = len(r.equity), int(len(r.equity) * share)
    edges = np.linspace(0, n, parts + 1).astype(int)
    return {"learned": slice_of(r, 0, cut), "unseen": slice_of(r, cut, n), "parts": [slice_of(r, a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]}


# ---------------------------------------------------------------- everything together

def _check(name: str, value: float | None, ok: bool | None, need: str) -> dict:
    return {"name": name, "value": value, "state": "none" if ok is None or value is None else "ok" if ok else "bad", "need": need}


def steps(spec: dict) -> int:
    return len(tunables(spec)[:12]) + 6 + 5


def full(spec: dict, cache: Cache, costs: Costs = Costs(), account: Account = Account(), tries: int = 1, seed: int = 0, progress: Tick = lambda n: None) -> dict:
    """Every test, then a list of checks. Passing them all is no promise: it only removes the usual illusions."""
    done = 0

    def tick(n: int) -> None:
        nonlocal done
        done += n
        progress(done)
    if len(cache.df) < 100:
        raise ValueError("Il faut au moins 100 bougies.")
    r = run(spec, cache, costs, account)
    k = len(r.trades)
    if k < 10:
        raise ValueError("Il faut au moins 10 trades pour contrôler une stratégie.")
    mc, reg, when = monte_carlo(r, paths=1000, seed=seed), by_regime(r, cache, seed), periods(r)
    tick(1)
    cost = cost_stress(spec, cache, costs, account)
    tick(2)
    sens = sensitivity(spec, cache, costs, account, tick)
    out = exits(spec, cache, costs, account)
    tick(2)
    luck = random_entries(spec, cache, costs, account, seed=seed, tick=tick)
    x = bar_returns(r.equity)
    # Spread of the Sharpe of strategies without any edge over this many bars: what luck alone produces.
    dsr = deflated_sharpe(x, np.array([-1.0, 1.0]) / np.sqrt(2 * len(x)), tries)
    good = sum(p["return"] > 0 for p in when["parts"])
    pnl = np.sort(r.trades[:, 6])
    few = float(pnl[: k - max(1, round(k * 0.05))].sum())
    pf = when["unseen"]["profit_factor"]
    checks = [
        _check("trades", k, k >= 100, "100"),
        _check("unseen", pf, pf is not None and pf > 1 if when["unseen"]["trades"] >= 10 else None, "1"),
        _check("parts", good, good >= 4, "4"),
        _check("luck", luck["p"], luck["p"] is not None and luck["p"] < 0.05, "0.05"),
        _check("tries", dsr, dsr >= 0.95, "0.95"),
        _check("costs", cost["double"], None if cost["free"] else cost["double"] > 0, "0"),
        _check("settings", sens["winners"], sens["winners"] is not None and sens["winners"] >= 0.7, "0.7"),
        _check("few", few, few > 0, "0"),
        _check("monte_carlo", mc["loss"], mc["loss"] < 0.05, "0.05"),
    ]
    return {"metrics": r.metrics, "tries": tries, "checks": checks, "passed": sum(c["state"] == "ok" for c in checks), "regimes": reg, "periods": when,
            "costs": cost, "sensitivity": sens, "exits": out, "luck": luck}
