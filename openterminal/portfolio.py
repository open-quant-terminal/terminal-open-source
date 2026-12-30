"""Several strategies together. Weights are learned on the first part and judged on the rest."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import Result
from .metrics import bars_per_year

METHODS = {"equal": "Equal weights", "inverse_vol": "Inverse volatility", "risk_parity": "Equal risk contribution", "min_variance": "Minimum variance"}


def daily(r: Result) -> pd.Series:
    eq = pd.Series(r.equity, index=pd.DatetimeIndex(r.timestamps)).resample("1D").last().dropna()
    return eq.clip(lower=1e-9).pct_change().dropna()


def weights(train: np.ndarray, method: str) -> np.ndarray:
    n = train.shape[1]
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    cov = np.atleast_2d(np.cov(train.T)) + np.eye(n) * 1e-12
    if method == "equal":
        return np.full(n, 1 / n)
    w = 1 / np.sqrt(np.diag(cov))
    w /= w.sum()
    if method == "inverse_vol":
        return w
    if method == "min_variance":
        from scipy.optimize import minimize
        scale = np.trace(cov) / n
        res = minimize(lambda x: x @ cov @ x / scale, w, jac=lambda x: 2 * cov @ x / scale, bounds=[(0, 1)] * n, method="SLSQP",
                       constraints={"type": "eq", "fun": lambda x: x.sum() - 1, "jac": lambda x: np.ones(n)}, options={"maxiter": 500, "ftol": 1e-12})
        w = np.clip(res.x, 0, None)
        return w / w.sum()
    x = w.copy()  # risk parity: cyclical coordinate descent on x_i (cov x)_i = 1/n
    for _ in range(500):
        old = x.copy()
        for i in range(n):
            b = cov[i] @ x - cov[i, i] * x[i]
            x[i] = (-b + np.sqrt(b * b + 4 * cov[i, i] / n)) / (2 * cov[i, i])
        if np.abs(x - old).max() < 1e-10 * np.abs(x).max():
            break
    return x / x.sum()


def _stats(r: np.ndarray, per_year: float) -> dict:
    curve = np.cumprod(1 + r)
    full = np.r_[1, curve]
    sd = r.std(ddof=1) if len(r) > 1 else 0
    return {"return": float(full[-1] - 1), "sharpe": float(r.mean() / sd * np.sqrt(per_year)) if sd > 1e-12 else 0.0,
            "max_drawdown": float((full / np.maximum.accumulate(full) - 1).min()), "volatility": float(sd * np.sqrt(per_year))}


def combine(results: list[Result], names: list[str], method: str = "equal", share: float = 0.7, reveal: bool = True, seal: pd.Timestamp | None = None) -> dict:
    """The weights come from the first `share` of the days, all of them over before `seal`. Until `reveal`, nothing computed on the others leaves this function."""
    if not 2 <= len(results) <= 30:
        raise ValueError("a portfolio needs 2 to 30 strategies")
    table = pd.concat([daily(r) for r in results], axis=1, join="outer")
    first, last = max(s.first_valid_index() for _, s in table.items()), min(s.last_valid_index() for _, s in table.items())
    table = table.loc[first:last].fillna(0.0)  # a closed market is a day without a move
    if len(table) < 40:
        raise ValueError("these strategies share fewer than 40 days of history")
    x, k = table.to_numpy(), int(len(table) * share)
    if seal is not None:
        k = min(k, int((pd.DatetimeIndex(table.index).tz_localize(None) < seal.tz_convert(None).floor("D")).sum()))
    if k < 20:
        raise ValueError("these strategies share fewer than 40 days of history")
    w = weights(x[:k], method)
    days, shown = len(table), len(table) if reveal else k
    table, x = table.iloc[:shown], x[:shown]
    total, py = x @ w, bars_per_year(pd.Series(table.index))
    sd = x.std(axis=0)
    corr = np.eye(x.shape[1])
    live = sd > 1e-12
    corr[np.ix_(live, live)] = np.corrcoef(x[:, live].T) if live.sum() > 1 else 1.0
    cov = np.atleast_2d(np.cov(x[:k].T))
    var = float(w @ cov @ w)
    return {
        "method": method, "days": days, "split": k, "revealed": reveal, "time": (table.index.astype("datetime64[s, UTC]").astype("int64")).tolist(),
        "curve": np.cumprod(1 + total).tolist(), "curves": np.cumprod(1 + x, axis=0).T.tolist(), "correlation": corr.tolist(),
        "items": [{"name": n, "weight": float(w[i]), "risk": float(w[i] * (cov @ w)[i] / var) if var > 0 else 0.0, "train": _stats(x[:k, i], py),
                   "test": _stats(x[k:, i], py) if reveal else None} for i, n in enumerate(names)],
        "train": _stats(total[:k], py), "test": _stats(total[k:], py) if reveal else None,
    }
