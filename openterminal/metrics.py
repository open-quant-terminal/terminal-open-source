"""Performance statistics and corrections for multiple testing."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

EULER = 0.5772156649015329


def bars_per_year(ts: pd.Series) -> float:
    years = (ts.iloc[-1] - ts.iloc[0]).total_seconds() / (365.25 * 86400)
    return (len(ts) - 1) / years if years > 0 else 252.0


def bar_returns(equity: np.ndarray) -> np.ndarray:
    prev = equity[:-1]
    return np.where(prev > 0, equity[1:] / np.where(prev > 0, prev, 1) - 1, 0.0)


def fair_returns(equity: np.ndarray) -> np.ndarray:
    """The returns a strategy is judged on. An account that was emptied is measured in money, on what it started with:
    in percent, its gains before the fall could outweigh a loss of everything and give it a good Sharpe."""
    return bar_returns(equity) if len(equity) < 2 or equity.min() > 0 or equity[0] <= 0 else np.diff(equity) / equity[0]


def compute(ts: pd.Series, equity: np.ndarray, position: np.ndarray, trades: np.ndarray) -> dict[str, float]:
    r = fair_returns(equity)
    bpy = bars_per_year(ts)
    std = r.std(ddof=1) if len(r) > 1 else 0.0
    down = np.sqrt(np.mean(np.minimum(r, 0) ** 2)) if len(r) else 0.0
    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1
    years = (len(equity) - 1) / bpy
    total = equity[-1] / equity[0] - 1
    # Annualising a few weeks gives absurd figures: below a quarter it is not reported.
    cagr = (1 + total) ** (1 / years) - 1 if years >= 0.25 and total > -1 else (-1.0 if total <= -1 else None)
    pnl = trades[:, 6] if len(trades) else np.array([])
    win, loss = pnl[pnl > 0], pnl[pnl < 0]
    worst = float(dd.min())
    held = np.asarray(position != 0)
    if len(trades):  # a trade closed inside a bar was in the market during that bar
        held[trades[trades[:, 7] != 0, 1].astype(int)] = True
    return {
        "net_profit": float(equity[-1] - equity[0]), "total_return": float(total), "cagr": cagr,
        "sharpe": float(r.mean() / std * np.sqrt(bpy)) if std > 1e-12 else 0.0,
        "sortino": float(r.mean() / down * np.sqrt(bpy)) if down > 1e-12 else 0.0,
        "max_drawdown": worst, "calmar": float(cagr / -worst) if cagr is not None and worst < 0 else None,
        "profit_factor": float(win.sum() / -loss.sum()) if len(loss) else None,
        "win_rate": float(len(win) / len(pnl)) if len(pnl) else 0.0,
        "expectancy": float(pnl.mean()) if len(pnl) else 0.0,
        "trades": len(pnl), "exposure": float(held.mean()), "years": float(years),
    }


def deflated_sharpe(returns: np.ndarray, trial_sharpes: np.ndarray, trials: int | None = None) -> float:
    """Probability that the true Sharpe is positive once the number of attempts is accounted for
    (Bailey and Lopez de Prado, 2014). Sharpes are per bar, not annualised."""
    r = np.asarray(returns)
    n = trials or len(trial_sharpes)
    if len(r) < 10 or r.std(ddof=1) < 1e-12:
        return 0.0
    sr = r.mean() / r.std(ddof=1)
    spread = np.std(trial_sharpes, ddof=1) if len(trial_sharpes) > 1 else 0.0
    best_by_luck = spread * ((1 - EULER) * norm.ppf(1 - 1 / n) + EULER * norm.ppf(1 - 1 / (n * np.e))) if n > 1 else 0.0
    var = 1 - skew(r) * sr + (kurtosis(r, fisher=False) - 1) / 4 * sr**2
    return float(norm.cdf((sr - best_by_luck) * np.sqrt(len(r) - 1) / np.sqrt(max(var, 1e-12))))
