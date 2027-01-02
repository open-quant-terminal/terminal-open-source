"""Thirteen search engines behind one interface.

Every engine works on the unit cube and gets exactly the same budget, so they can be compared fairly.
The score is computed on the training part only; the test part is read once, for the winner.
"""
from __future__ import annotations

import copy
import itertools
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import optuna
from scipy import optimize as sco
from scipy.stats import norm, qmc

from . import rules
from .derived import BASE
from .engine import Account, Costs
from .indicators import CATALOG, Cache
from .metrics import deflated_sharpe, fair_returns
from .strategy import run

optuna.logging.set_verbosity(optuna.logging.ERROR)


class Spent(Exception):
    """The budget is used up."""


# ---------------------------------------------------------------- parameters of a strategy

@dataclass(frozen=True)
class Param:
    label: str
    paths: tuple[tuple, ...]   # same value written in several places (long and short mirror)
    low: float
    high: float
    integer: bool

    def value(self, u: float) -> float:
        v = self.low + min(max(u, 0.0), 1.0) * (self.high - self.low)
        return int(round(v)) if self.integer else round(v, 4)


# Not settings to search: the kind of average, the days of a year, a rate, a unit.
FIXED = {"annualization", "riskfreerate", "mar", "year", "years", "volumedivisor", "startvalue", "offsetonreverse", "tick", "limitmove", "degree"}
CLOCKS = {"start", "end", "hour"}                                                  # hours of the day
SHARES = {"percentile", "area", "high", "low", "zone", "share", "level"}          # out of 100
UNIT = {"vfactor", "gamma", "alpha", "beta", "decay", "offset", "phi", "na", "nb", "nc", "mu", "v", "penetration", "shrink", "fit", "fastlimit", "slowlimit", "efficiency"}  # under 1
RANGE = {("SWAK_BP", "delta"): (0.05, 0.3), ("SQZMOM", "factornarrow"): (0.5, 1.2), ("SQZMOM", "factornormal"): (1.25, 1.8), ("SQZMOM", "factorwide"): (1.85, 4.0),
         ("OBVOLUME", "mult"): (0.6, 2.4), ("IMPLIEDFVG", "mult"): (0.75, 3.0)}


def span(name: str, p: str, v: float) -> tuple[float, float] | None:
    """Lowest and highest value worth trying around v, None when it is not a setting to search. v is always inside."""
    if "matype" in p or p in FIXED:
        return None
    integer = isinstance(CATALOG[name].params[p], int)
    if (at := (BASE.get(name, (name,))[0], p)) in RANGE:
        low, high = RANGE[at]
    elif p in CLOCKS:
        low, high = 0, 23
    elif integer:
        low, high = max(2, round(v / 3)), max(4, round(v * 3))
    else:
        low, high = v / 3, v * 3
        if p in UNIT and 0 < v < 1:
            high = min(high, (1 + v) / 2)
        elif p in SHARES and 1 < v < 100 and CATALOG[name].params[p] < 100:
            high = min(high, (100 + v) / 2)
    return (min(low, v), max(high, v)) if high > low else None


def tunables(spec: dict) -> list[Param]:
    """Indicator parameters, those left at their usual value included, then stop and target. Identical ones are tuned together to keep the mirror."""
    groups: dict[tuple, list[tuple]] = {}
    for x, at in rules.operands(spec):
        if isinstance(x, dict) and "ind" in x:
            for p, v in {**CATALOG[x["ind"]].params, **(x.get("p") or {})}.items():
                groups.setdefault((x["ind"], p, v), []).append((*at, "p", p))
    out = []
    for (name, p, v), paths in groups.items():
        integer = isinstance(CATALOG[name].params[p], int)
        limits = span(name, p, v)
        if limits is None:
            continue
        low, high = limits
        out.append(Param(f"{name} {p} ({v:g})", tuple(paths), low, high, integer))
    for k in ("sl_atr", "tp_atr"):
        if v := spec.get(k):
            out.append(Param(k, ((k,),), min(0.5, v), max(8.0, v), False))  # the starting value is always one of the choices
    for k in ("stop", "target", "trail", "breakeven"):
        if v := (spec.get("exits") or {}).get(k, {}).get("v"):
            most = v * 3 if spec["exits"][k]["kind"] == "points" else max(v, min(100.0, v * 3))
            out.append(Param(f"{k} ({spec['exits'][k]['kind']})", (("exits", k, "v"),), v / 3, most, False))
    if v := (spec.get("exits") or {}).get("bars"):
        out.append(Param("bars", (("exits", "bars"),), max(1, round(v / 3)), max(4, v * 3), True))
    return out


def apply(spec: dict, params: list[Param], values: list[float]) -> dict:
    s = copy.deepcopy(spec)
    s.pop("id", None)
    for p, v in zip(params, values, strict=True):
        for path in p.paths:
            node = s
            for step in path[:-1]:
                node = node.setdefault("p", {}) if step == "p" else node[step]
            node[path[-1]] = v
    return s


# ---------------------------------------------------------------- engines: f(objective, dims, budget, seed)
# objective maps a point of [0,1]^d to a score to MAXIMISE and raises Spent when the budget is used up.

Objective = Callable[[np.ndarray], float]


def _optuna(sampler: Callable[[int, int], optuna.samplers.BaseSampler]):
    def engine(f: Objective, d: int, budget: int, seed: int):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            study = optuna.create_study(direction="maximize", sampler=sampler(seed, budget))
            while True:
                study.optimize(lambda t: f(np.array([t.suggest_float(f"x{i}", 0, 1) for i in range(d)])), n_trials=budget)
    return engine


def _random(f, d, budget, seed):
    rng = np.random.default_rng(seed)
    while True:
        f(rng.random(d))


def _grid(f, d, budget, seed):
    side = max(2, int(budget ** (1 / d)))
    pts = np.array(list(itertools.islice(itertools.product(np.linspace(0, 1, side), repeat=d), 200_000)))
    np.random.default_rng(seed).shuffle(pts)
    for x in pts:
        f(x)


def _sobol(f, d, budget, seed):
    for x in qmc.Sobol(d, seed=seed).random_base2(int(np.ceil(np.log2(max(2, budget)))) + 1):
        f(x)


def _gp(f, d, budget, seed):
    """Bayesian optimisation: Gaussian process with expected improvement."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel
    rng = np.random.default_rng(seed)
    xs = list(qmc.Sobol(d, seed=seed).random_base2(4 if budget >= 32 else 3))
    ys = [f(x) for x in xs]
    while True:
        y = np.array(ys)
        keep = np.argsort(y)[-150:] if len(y) > 200 else np.arange(len(y))
        z = (y[keep] - y[keep].mean()) / (y[keep].std() or 1)
        model = GaussianProcessRegressor(Matern(0.3, (0.05, 3), nu=2.5) + WhiteKernel(0.05, (1e-4, 1)), random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(np.array(xs)[keep], z)
        best = xs[int(np.argmax(y))]
        cand = np.vstack([rng.random((800, d)), np.clip(best + rng.normal(0, 0.08, (200, d)), 0, 1)])
        mu, sd = model.predict(cand, return_std=True)
        gain = mu - z.max() - 0.01
        u = gain / np.maximum(sd, 1e-9)
        x = cand[int(np.argmax(gain * norm.cdf(u) + sd * norm.pdf(u)))]
        xs.append(x)
        ys.append(f(x))


def _de(f, d, budget, seed):
    sco.differential_evolution(lambda x: -f(x), [(0, 1)] * d, seed=seed, maxiter=budget, popsize=max(4, min(15, budget // (8 * d) or 4)),
                               tol=0, polish=False)


def _anneal(f, d, budget, seed):
    sco.dual_annealing(lambda x: -f(x), [(0, 1)] * d, seed=seed, maxiter=budget, no_local_search=True)


def _direct(f, d, budget, seed):
    sco.direct(lambda x: -f(x), [(0, 1)] * d, maxfun=budget * 4, maxiter=budget * 4, vol_tol=0, len_tol=1e-9)


def _nelder(f, d, budget, seed):
    rng = np.random.default_rng(seed)
    while True:  # restarts
        sco.minimize(lambda x: -f(np.clip(x, 0, 1)), rng.random(d), method="Nelder-Mead", options={"initial_simplex": np.clip(
            np.vstack([(p := rng.random(d)), p + np.eye(d) * 0.25]), 0, 1), "maxfev": max(20, budget // 4)})


def _pso(f, d, budget, seed):
    rng = np.random.default_rng(seed)
    m = max(6, min(30, budget // 10))
    x, v = rng.random((m, d)), rng.normal(0, 0.1, (m, d))
    best_x, best_y = x.copy(), np.array([f(p) for p in x])
    while True:
        lead = best_x[int(np.argmax(best_y))]
        v = 0.7 * v + 1.5 * rng.random((m, d)) * (best_x - x) + 1.5 * rng.random((m, d)) * (lead - x)
        x = np.clip(x + v, 0, 1)
        for i in range(m):
            y = f(x[i])
            if y > best_y[i]:
                best_x[i], best_y[i] = x[i].copy(), y


S = optuna.samplers
ENGINES: dict[str, tuple[str, Callable]] = {
    "bayes_gp": ("Bayesian, Gaussian process", _gp),
    "bayes_tpe": ("Bayesian, TPE", _optuna(lambda s, b: S.TPESampler(seed=s))),
    "bayes_tpe_joint": ("Bayesian, multivariate TPE", _optuna(lambda s, b: S.TPESampler(seed=s, multivariate=True))),
    "cmaes": ("CMA-ES", _optuna(lambda s, b: S.CmaEsSampler(seed=s))),
    "genetic": ("Genetic (NSGA-II)", _optuna(lambda s, b: S.NSGAIISampler(seed=s, population_size=max(6, min(40, b // 8))))),
    "diff_evolution": ("Differential evolution", _de),
    "swarm": ("Particle swarm", _pso),
    "annealing": ("Simulated annealing", _anneal),
    "direct": ("DIRECT", _direct),
    "nelder_mead": ("Nelder-Mead with restarts", _nelder),
    "sobol": ("Sobol sequence", _sobol),
    "grid": ("Grid", _grid),
    "random": ("Random", _random),
}


def maximize(engine: str, f: Callable[[np.ndarray], float], d: int, budget: int, seed: int = 0) -> tuple[np.ndarray, float, list[float]]:
    if engine not in ENGINES:
        raise ValueError(f"unknown engine: {engine}")
    if d < 1:
        raise ValueError("nothing to optimise")
    seen: list[tuple[np.ndarray, float]] = []

    def counted(x):
        if len(seen) >= budget:
            raise Spent
        x = np.clip(np.asarray(x, "float64"), 0, 1)
        y = float(f(x))
        seen.append((x, y if np.isfinite(y) else -1e9))
        return seen[-1][1]

    try:
        ENGINES[engine][1](counted, d, budget, seed)
    except Spent:
        pass
    x, y = max(seen, key=lambda t: t[1])
    return x, y, [s for _, s in seen]


# ---------------------------------------------------------------- optimise a strategy

def split(df, share: float = 0.7):
    k = int(len(df) * share)
    if k < 100 or len(df) - k < 50:
        raise ValueError("not enough bars: at least 170 are needed")
    return k


def slice_sharpe(result, a: int, b: int) -> tuple[float, int]:
    """Per-bar Sharpe and trades closed, between bars a and b."""
    r = fair_returns(result.equity[max(a - 1, 0):b])
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    n = int(((result.trades[:, 1] >= a) & (result.trades[:, 1] < b)).sum()) if len(result.trades) else 0
    return (float(r.mean() / sd) if sd > 1e-12 else 0.0), n


BLOCKS, SIDE = 10, 15


def setting_value(spec: dict, path: tuple) -> float:
    if len(path) > 2 and path[-2] == "p":  # left at its usual value: not written in the strategy
        x = spec
        for step in path[:-2]:
            x = x[step]
        return float((x.get("p") or {}).get(path[-1], CATALOG[x["ind"]].params[path[-1]]))
    for step in path:
        spec = spec[step]
    return float(spec)


def luck_sharpe(sharpes: np.ndarray, n: int) -> float:
    """Best Sharpe that n worthless settings would show by chance, given how much the trials differ."""
    if n < 2 or len(sharpes) < 2:
        return 0.0
    g = 0.5772156649015329
    return float(np.std(sharpes, ddof=1) * ((1 - g) * norm.ppf(1 - 1 / n) + g * norm.ppf(1 - 1 / (n * np.e))))


def overfitting(blocks: list[np.ndarray]) -> float | None:
    """Probability of backtest overfitting (Bailey, Borwein, Lopez de Prado, Zhu, 2014): how often the best trial of one half
    of the blocks falls in the worse half of the ranking on the other blocks. All of it inside the training part."""
    if len(blocks) < 10:
        return None
    b = np.stack(blocks)  # trials x (sum, squares) x blocks
    halves = list(itertools.combinations(range(BLOCKS), BLOCKS // 2))

    def sharpe(cols):
        s, q = b[:, 0, cols].sum(axis=1), b[:, 1, cols].sum(axis=1)
        return s / np.sqrt(np.maximum(q, 1e-18))
    bad = 0
    for h in halves:
        rest = [i for i in range(BLOCKS) if i not in h]
        out = sharpe(rest)
        pick = int(np.argmax(sharpe(list(h))))
        rank = ((out < out[pick]).sum() + 0.5 * ((out == out[pick]).sum() - 1) + 1) / (len(out) + 1)
        bad += rank <= 0.5
    return bad / len(halves)


def weights_of(params: list[Param], memo: dict) -> list[float]:
    """Share of the differences between trials that each setting explains alone (correlation ratio over six groups)."""
    rows = [(v, s) for v, (s, _) in memo.items() if s > -1]
    if len(rows) < 12:
        return [0.0] * len(params)
    x, y = np.array([v for v, _ in rows], float), np.array([s for _, s in rows])
    total = ((y - y.mean()) ** 2).sum() or 1.0
    out = []
    for j in range(x.shape[1]):
        group = np.searchsorted(np.unique(np.quantile(x[:, j], np.linspace(0, 1, 7)[1:-1])), x[:, j], side="right")
        parts = [y[group == g] for g in np.unique(group)]
        inside = sum(((p - p.mean()) ** 2).sum() for p in parts)
        out.append(float(max(0.0, 1 - inside / total * (len(y) - 1) / max(1, len(y) - len(parts)))))
    return out


def surface(spec: dict, params: list[Param], values: list[float], weight: list[float], train: Cache, costs: Costs, account: Account, min_trades: int, ann: float) -> dict:
    """The two settings that matter most, moved over their whole range, the others at their best. Every point is a real backtest of the training part."""
    order = sorted(range(len(params)), key=lambda i: -weight[i])[:2]
    axes = []
    for i in order:
        p = params[i]
        axes.append(sorted({p.value(u) for u in np.linspace(0, 1, SIDE)} | {values[i]}))
    grid = []
    for a in axes[0]:
        row = []
        for b in axes[1]:
            v = list(values)
            v[order[0]], v[order[1]] = a, b
            try:
                sr, n = slice_sharpe(run(apply(spec, params, v), train, costs, account), 0, len(train.df))
                row.append(float(sr * ann) if n >= min_trades else None)
            except ValueError:
                row.append(None)
        grid.append(row)
    at = [axes[j].index(values[i]) for j, i in enumerate(order)]
    best = grid[at[0]][at[1]]
    near = [grid[i][j] for i in range(max(0, at[0] - 2), min(len(axes[0]), at[0] + 3)) for j in range(max(0, at[1] - 2), min(len(axes[1]), at[1] + 3)) if [i, j] != at]
    hold = [g is not None and best is not None and best > 0 and g >= 0.7 * best for g in near]
    return {"labels": [params[i].label for i in order], "axes": axes, "grid": grid, "at": at, "before": [setting_value(spec, params[i].paths[0]) for i in order],
            "plateau": float(np.mean(hold)) if hold else None}


def brief(r, k: int) -> dict:
    from .robust import slice_of
    return {"train": slice_of(r, 0, k), "test": slice_of(r, k, len(r.equity))}


def curves(before, after, k: int, ts, cash: float) -> dict:
    """Both accounts on the same dates, and the date where the unseen part begins."""
    at = np.unique(np.r_[np.linspace(0, len(ts) - 1, min(900, len(ts))).astype(int), k])
    return {"time": ts.iloc[at].dt.as_unit("s").astype("int64").tolist(), "split": int(np.searchsorted(at, k)),
            "curve_before": before.equity[at], "curve_after": after.equity[at], "cash": cash}


def optimize(spec: dict, cache: Cache, engine: str = "bayes_tpe", budget: int = 200, seed: int = 0, share: float = 0.7,
             min_trades: int = 30, costs: Costs = Costs(), account: Account = Account(), tell: Callable | None = None, relief: bool = False) -> dict:
    """`tell` follows the search from outside: every trial, every new best. `relief` measures the surface around the winner."""
    if not 10 <= budget <= 5000:
        raise ValueError("budget between 10 and 5000")
    df = cache.df
    k = split(df, share)
    params = tunables(spec)
    train = Cache(df.iloc[:k].reset_index(drop=True))  # the search physically cannot see the test part
    memo: dict[tuple, tuple[float, float]] = {}
    from .metrics import bars_per_year
    ann = np.sqrt(bars_per_year(df["timestamp"]))
    edges = np.linspace(0, k - 1, BLOCKS + 1).astype(int)
    blocks: list[np.ndarray] = []  # sums of each trial on each block of the training part, for the overfitting test
    top = [-9.0]

    def shape(equity):
        return (equity[::max(1, len(equity) // 90)] / account.cash).round(4).tolist()

    def show(values, r, sr, kept):
        n = len(memo)
        point = [round(float(sr * ann), 3) if kept else None, *(round((v - p.low) / ((p.high - p.low) or 1), 3) for p, v in zip(params, values, strict=True))]
        better = kept and sr > top[0]
        if better:
            top[0] = sr
        tell(min(budget, n), stage="search", point=point, path={"n": n, "state": 4, "days": 0, "line": shape(r.equity)} if better else None,
             log=("trial", {"n": n, "rate": float(sr * ann), "values": [float(v) for v in values], "labels": [p.label for p in params]}) if better else None)

    def score(x):
        values = tuple(p.value(u) for p, u in zip(params, x, strict=True))
        if values not in memo:
            try:
                r = run(apply(spec, params, values), train, costs, account)
                sr, n = slice_sharpe(r, 0, k)
                # Always below any real result, and better when closer to the minimum: the search still knows where to go.
                memo[values] = (max(sr, -0.999) if n >= min_trades else -2 + n / min_trades, sr)
                x = fair_returns(r.equity)
                if n >= min_trades and len(blocks) < 5000:
                    blocks.append(np.array([np.add.reduceat(v, edges[:-1]) for v in (x[:edges[-1]], x[:edges[-1]] ** 2)]))
            except ValueError:
                r, sr, n = None, 0.0, 0
                memo[values] = (-3.0, 0.0)
            if tell:
                show(values, r, sr, r is not None and n >= min_trades)
        return memo[values][0]

    if tell:
        first = run(spec, train, costs, account)
        tell(0, stage="search", log=("search", {"count": budget, "bars": k, "settings": len(params), "kept": len(df) - k, "before": float(slice_sharpe(first, 0, k)[0] * ann)}),
             path={"n": 0, "state": 2, "days": 0, "line": shape(first.equity)})
    x, best, history = maximize(engine, score, len(params), budget, seed)
    values = [p.value(u) for p, u in zip(params, x, strict=True)]
    winner = apply(spec, params, values)
    if tell:
        tell(budget, stage="unseen", log=("judged", {"bars": len(df) - k}))
    full = run(winner, cache, costs, account)
    before = run(spec, cache, costs, account)
    (tr, ntr), (te, nte) = slice_sharpe(full, 0, k), slice_sharpe(full, k, len(df))
    (btr, _), (bte, _) = slice_sharpe(before, 0, k), slice_sharpe(before, k, len(df))
    trials = np.array([s for _, s in memo.values()])
    kept = np.array([s for s, _ in memo.values() if s > -1])
    weight = weights_of(params, memo)
    extra = {}
    if relief:
        extra = {"before": brief(before, k), "after": brief(full, k), **curves(before, full, k, df["timestamp"], account.cash), "relief": None}
        if len(params) > 1:
            if tell:
                tell(budget, stage="relief", log=("relief", {"count": SIDE * SIDE}))
            extra["relief"] = surface(spec, params, values, weight, train, costs, account, min_trades, ann)
    luck = luck_sharpe(kept, max(1, len(memo)))
    if tell:
        tell(budget, log=("verdict", {"before": float(bte * ann), "after": float(te * ann)}))
    return {
        **extra, "luck_sharpe": float(luck * ann) if len(kept) > 1 else None, "overfit": overfitting(blocks),
        "settings": [{"label": p.label, "low": p.low, "high": p.high, "integer": p.integer, "before": setting_value(spec, p.paths[0]), "after": v, "weight": w}
                     for p, v, w in zip(params, values, weight, strict=True)],
        "engine": engine, "evaluations": len(history), "distinct": len(memo), "split_bar": k,
        "params": [{"label": p.label, "value": v} for p, v in zip(params, values, strict=True)], "spec": winner,
        "enough_trades": best > -1 and ntr >= min_trades,
        "train_sharpe": tr * ann, "test_sharpe": te * ann, "train_trades": ntr, "test_trades": nte,
        "before_train_sharpe": btr * ann, "before_test_sharpe": bte * ann,
        "deflated_sharpe": deflated_sharpe(fair_returns(full.equity[:k]), trials, max(1, len(memo))),
        "trials": [[*map(float, v), float(s * ann) if s > -1 else None] for v, (s, _) in memo.items()][:2000],
        "history": [float(v * ann) if v > -1 else None for v in np.maximum.accumulate(history)],
    }
