"""Mass testing and walk-forward."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .engine import Account, Costs
from .indicators import Cache
from .metrics import bar_returns, bars_per_year, deflated_sharpe, fair_returns
from .optimize import optimize, slice_sharpe, split
from .strategy import run


def screen(specs: list[dict], cache: Cache, share: float = 0.7, min_trades: int = 30, costs: Costs = Costs(),
           account: Account = Account(), tell: Callable | None = None) -> dict:
    """Ranks on the training part, then shows what the same strategies did on the unseen part."""
    df = cache.df
    k = split(df, share)
    ann = np.sqrt(bars_per_year(df["timestamp"]))
    rows, rets, best = [], [], 0.0
    if tell:
        tell(0, stage="test", log=("start", {"count": len(specs), "bars": len(df)}))
    for i, s in enumerate(specs):
        r = run(s, cache, costs, account)
        (a, na), (b, nb) = slice_sharpe(r, 0, k), slice_sharpe(r, k, len(df))
        rows.append({"id": s.get("id"), "name": s["name"], "family": s["family"], "spec": s, "train": a, "test": b, "train_trades": na,
                     "test_trades": nb, "total_return": r.metrics["total_return"], "max_drawdown": r.metrics["max_drawdown"]})
        rets.append(fair_returns(r.equity[:k]).astype("float32") if na >= min_trades else None)
        if tell:
            line = r.equity[::max(1, len(r.equity) // 60)] / account.cash
            tell(i + 1, rate=float(a * ann) if na >= min_trades else -99.0, path={"n": i, "state": 4 if r.equity[-1] >= account.cash else 2, "days": len(line), "line": line.round(4).tolist()})
            if na >= min_trades and a * ann > best:
                best = float(a * ann)
                tell(i + 1, log=("sharpe", {"name": s["name"], "rate": best}))
    order = [i for i in np.argsort([-r["train"] for r in rows]) if rets[i] is not None]
    sharpes = np.array([rows[i]["train"] for i in order])
    cloud = [[round(float(v), 3) for v in (rows[i]["train"] * ann, rows[i]["test"] * ann, rows[i]["max_drawdown"] * 100, rows[i]["train_trades"])]
             for i in order[:6000]]
    top = []
    for i in order[:100]:
        r = rows[i]
        r["deflated_sharpe"] = deflated_sharpe(rets[i].astype("float64"), sharpes, len(specs))
        r["train_sharpe"], r["test_sharpe"] = r.pop("train") * ann, r.pop("test") * ann
        top.append(r)
    head = top[:20]
    if tell:
        tell(len(specs), stage="check", log=("ranked", {"kept": len(order), "top": len(top)}))
    return {"tested": len(specs), "eligible": len(order), "split_bar": k, "rows": top, "cloud": cloud,
            "profitable_in_train": int((sharpes > 0).sum()),
            "top20_train_sharpe": float(np.mean([r["train_sharpe"] for r in head])) if head else None,
            "top20_test_sharpe": float(np.mean([r["test_sharpe"] for r in head])) if head else None,
            "survivors": sum(r["deflated_sharpe"] > 0.95 and r["test_sharpe"] > 0 for r in top)}


def walk_forward(spec: dict, cache: Cache, folds: int = 5, engine: str = "bayes_tpe", budget: int = 60, seed: int = 0,
                 costs: Costs = Costs(), account: Account = Account(), tell: Callable | None = None) -> dict:
    """Optimise on the past, trade the next block, move forward. Indicators keep their history between blocks."""
    df = cache.df
    if not 2 <= folds <= 20:
        raise ValueError("between 2 and 20 folds")
    block = len(df) // (folds + 1)
    if block < 100:
        raise ValueError("not enough bars for that many folds")
    rows, chained = [], []
    for f in range(folds):
        a, b = block * (f + 1), block * (f + 2) if f < folds - 1 else len(df)
        past = Cache(df.iloc[:a].reset_index(drop=True))
        best = optimize(spec, past, engine, budget, seed + f, share=0.8, min_trades=10, costs=costs, account=account)
        res = run(best["spec"], Cache(df.iloc[:b].reset_index(drop=True)), costs, account)
        sr, n = slice_sharpe(res, a, b)
        r = bar_returns(res.equity)[a - 1:b - 1]
        chained.append(r)
        rows.append({"start": df["timestamp"].iloc[a].isoformat(), "end": df["timestamp"].iloc[b - 1].isoformat(), "trades": n,
                     "sharpe": sr * np.sqrt(bars_per_year(df["timestamp"])), "return": float(np.prod(1 + r) - 1), "params": best["params"]})
        if tell:
            tell(f + 1, stage="walk", log=("fold", {"n": f + 1, "count": folds, "return": rows[-1]["return"], "start": rows[-1]["start"], "end": rows[-1]["end"]}))
    r = np.concatenate(chained)
    curve = np.cumprod(1 + r)
    fair = fair_returns(np.r_[1.0, curve])
    sd = fair.std(ddof=1)
    return {"folds": rows, "positive_folds": sum(x["return"] > 0 for x in rows), "return": float(curve[-1] - 1),
            "sharpe": float(fair.mean() / sd * np.sqrt(bars_per_year(df["timestamp"]))) if sd > 1e-12 else 0.0, "equity": curve.tolist(),
            "start_bar": block}
