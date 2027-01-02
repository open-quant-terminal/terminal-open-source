"""The full report of one backtest: curves, statistics by side, every trade with its best and worst moment."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from .engine import REASONS, Account, Costs, Result, backtest, paid
from .indicators import Cache
from .introspect import excursions_all
from .robust import slice_of
from .rules import has_stop
from .strategy import signals


def by_hour(when: pd.DatetimeIndex, pnl: np.ndarray) -> list[float]:
    """Money made by the trades entered at each hour, on the clock carried by `when`."""
    return np.bincount(np.asarray(when.hour, dtype=int), weights=pnl, minlength=24).tolist()


def keep(values: np.ndarray, most: int = 1600) -> np.ndarray:
    """Positions to draw: the lowest and highest point of each slice, so that no peak or drop disappears."""
    n = len(values)
    if n <= most:
        return np.arange(n)
    edges = np.linspace(0, n, most // 2 + 1).astype(int)
    out = {0, n - 1}
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        out.update((a + int(values[a:b].argmin()), a + int(values[a:b].argmax())))
    return np.array(sorted(out))


def longest(flags: np.ndarray) -> int:
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def side(pnl: np.ndarray, r: np.ndarray, bars: np.ndarray) -> dict:
    win, loss = pnl[pnl > 0], pnl[pnl < 0]
    def mean(x):
        return float(x.mean()) if len(x) else None
    return {"trades": len(pnl), "net": float(pnl.sum()), "gross_win": float(win.sum()), "gross_loss": float(loss.sum()), "win_rate": len(win) / len(pnl) if len(pnl) else None,
            "profit_factor": float(win.sum() / -loss.sum()) if len(loss) else None, "average": mean(pnl), "average_win": mean(win), "average_loss": mean(loss),
            "payoff": float(win.mean() / -loss.mean()) if len(win) and len(loss) else None, "best": float(pnl.max()) if len(pnl) else None, "worst": float(pnl.min()) if len(pnl) else None,
            "average_r": mean(r), "wins_in_a_row": longest(pnl > 0), "losses_in_a_row": longest(pnl < 0), "bars_win": mean(bars[pnl > 0]), "bars_loss": mean(bars[pnl < 0])}


def split_at(cache: Cache, start: str | None = None, end: str | None = None, unseen: float = 0.0, reveal: bool = False) -> tuple[int, int, int, int]:
    """First bar tested, first bar not tested, start of the part kept aside, end of the period asked for."""
    ts = cache.df["timestamp"]
    a = int(ts.searchsorted(pd.Timestamp(start, tz="UTC"))) if start else 0
    b = int(ts.searchsorted(pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1))) if end else len(ts)
    if b - a < 3:
        raise ValueError("Cette période contient moins de 3 bougies.")
    seal, last = b - int((b - a) * unseen) if unseen else b, b
    if unseen and min(seal - a, b - seal) < 3:
        raise ValueError("Cette période contient moins de 3 bougies.")
    if not reveal:
        b = seal
    return a, b, seal, last


def tested(spec: dict, cache: Cache, costs: Costs, account: Account, a: int, b: int) -> tuple[Result, Cache, np.ndarray, np.ndarray]:
    """The backtest on bars a to b, the bars it read, and the size of one R for each trade: its stop, or one percent of the entry price."""
    # Indicators read the bars before the period too: they are ready on its first day.
    target, stop, goal, more = (x[a:b] for x in signals(spec, cache))
    cut = Cache(cache.df.iloc[a:b].reset_index(drop=True))
    res = backtest(cut.df, target, stop, goal, more, costs, account)
    t = res.trades
    d = stop[np.maximum(t[:, 0].astype(int) - 1, 0)]
    return res, cut, np.where(d > 0, d, t[:, 3] / 100), d


def full(spec: dict, cache: Cache, costs: Costs = Costs(), account: Account = Account(), start: str | None = None, end: str | None = None,
         unseen: float = 0.0, reveal: bool = False) -> dict:
    """`unseen` is the share of the period kept aside, at the end. Until `reveal`, nothing computed on it leaves this function."""
    ts = cache.df["timestamp"]
    a, b, seal, last = split_at(cache, start, end, unseen, reveal)
    res, cut, unit, _ = tested(spec, cache, costs, account, a, b)
    t, eq = res.trades, res.equity
    first = t[:, 0].astype(int)
    pnl, bars = t[:, 6], t[:, 1] - t[:, 0]
    r = pnl / (unit * t[:, 5])
    moves = excursions_all(cut, t) / unit[:, None]
    bill = paid(t, costs)
    fees = sum(bill.values())
    free = tested(spec, cache, Costs(0, 0, 0), account, a, b)[0]  # the same rules on the same bars, without any cost
    close = cut.df["close"].to_numpy()
    hold = account.cash * close / cut.df["open"].iloc[0]
    fall = eq / np.maximum.accumulate(eq) - 1
    at = keep(eq)
    when = pd.DatetimeIndex(res.timestamps)
    window = max(20, min(100, len(pnl) // 5))
    month = pd.Series(eq, index=when.tz_localize(None)).groupby(when.tz_localize(None).to_period("M")).last()
    change = month / month.shift().fillna(eq[0]) - 1
    under = np.flatnonzero(fall >= 0)
    flat = np.diff(np.r_[under, len(eq) - 1])
    k = int(flat.argmax())
    split = None
    if unseen:
        n = seal - a
        split = {"share": unseen, "revealed": reveal, "at": int(ts.iloc[seal].timestamp()), "until": int(ts.iloc[last - 1].timestamp()), "bars": last - seal,
                 "learned": slice_of(res, 0, n), "unseen": slice_of(res, n, last - a) if reveal else None}
    skip = max(0, len(t) - 20000)  # the latest trades are listed
    opened, closed = ([x.isoformat() for x in when[t[skip:, i].astype(int)]] for i in (0, 1))
    return {
        "metrics": res.metrics, "start": when[0].isoformat(), "end": when[-1].isoformat(), "bars": len(eq), "split": split, "first": ts.iloc[0].isoformat(), "last": ts.iloc[-1].isoformat(),
        "stop": has_stop(spec),
        "time": (res.timestamps.iloc[at].astype("int64") // 10**9).tolist(), "equity": eq[at], "hold": hold[at], "drawdown": fall[at],
        "hold_return": float(hold[-1] / account.cash - 1), "hold_drawdown": float((hold / np.maximum.accumulate(hold) - 1).min()),
        "longest_under_days": float((when[min(under[k] + flat[k], len(eq) - 1)] - when[under[k]]).total_seconds() / 86400), "fees": float(fees.sum()),
        "bill": {k: float(v.sum()) for k, v in bill.items()}, "costs": asdict(costs),
        "raw": {"equity": free.equity[at], "metrics": free.metrics},
        "all": side(pnl, r, bars), "long": side(pnl[t[:, 2] > 0], r[t[:, 2] > 0], bars[t[:, 2] > 0]), "short": side(pnl[t[:, 2] < 0], r[t[:, 2] < 0], bars[t[:, 2] < 0]),
        "reasons": [{"reason": w, "count": int((t[:, 7] == i).sum()), "net": float(pnl[t[:, 7] == i].sum())} for i, w in enumerate(REASONS)],
        "months": [{"year": p.year, "month": p.month, "value": float(v)} for p, v in change.items()],
        "hours": by_hour(when[first], pnl), "hours_paris": by_hour(when[first].tz_convert("Europe/Paris"), pnl),
        "window": window, "rolling": (pd.Series(r).rolling(window).mean()).tolist(),
        "trades": [{"k": i, "side": int(x[2]), "entry_time": opened[i - skip], "exit_time": closed[i - skip], "entry": x[3], "exit": x[4], "size": x[5], "pnl": x[6], "r": r[i],
                    "best": moves[i, 0], "worst": moves[i, 1], "bars": int(bars[i]), "fees": fees[i], "reason": REASONS[int(x[7])]} for i, x in enumerate(t[skip:], skip)],
        "trades_total": len(t),
    }
