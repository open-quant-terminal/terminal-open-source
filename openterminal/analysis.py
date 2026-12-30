"""Closer look at one backtest: months, drawdowns, hours and days."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import Result
from .report import by_hour


def report(r: Result) -> dict:
    ts = pd.DatetimeIndex(r.timestamps)
    eq = pd.Series(r.equity, index=ts)
    month = eq.groupby(ts.tz_localize(None).to_period("M")).last()
    change = month / month.shift().fillna(r.equity[0]) - 1
    peak = np.maximum.accumulate(r.equity)
    step = max(1, len(eq) // 1500)
    down = pd.Series(r.equity / peak - 1).rolling(step, min_periods=1).min().iloc[::step]
    pnl, start = r.trades[:, 6], r.trades[:, 0].astype(int)
    when = ts[start] if len(start) else ts[:0]
    return {
        "months": [{"year": p.year, "month": p.month, "value": float(v)} for p, v in change.items()],
        "drawdown": down.tolist(), "drawdown_time": (r.timestamps.iloc[::step].astype("int64") // 10**9).tolist(),
        "hours": by_hour(when, pnl), "hours_paris": by_hour(when.tz_convert("Europe/Paris"), pnl), "weekdays": [float(pnl[when.day_of_week == d].sum()) for d in range(7)],
        "pnl": pnl[-3000:].tolist(),
    }
