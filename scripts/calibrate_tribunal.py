"""Measures the tribunal where the truth is known: markets without any edge, then markets with a planted one.

python scripts/calibrate_tribunal.py noise 900 | cheap 900 | picked 200 | power 60 | search 300 | find 30 [first seed]        (count of verdicts, or of markets)
"""
from __future__ import annotations

import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

from openterminal.connectors import demo
from openterminal.engine import Costs
from openterminal.indicators import Cache
from openterminal.prop import catalogue, rules_of
from openterminal.seeker import search
from openterminal.strategy import cond, generate, ind, make, run
from openterminal.tribunal import judge

BARS = 15_000
ACCOUNT = next(a["id"] for a in catalogue()["accounts"] if a["targets"] == [0.1, 0.05] and a["drawdown"] == "static" and rules_of(a))


@njit(cache=True)
def _path(shock, vol, edge, look, way):
    """Close to close moves whose mean follows (way 1) or fights (way -1) the sign of the last `look` bars."""
    n = len(shock)
    p = np.zeros(n)
    for i in range(1, n):
        push = np.sign(p[i - 1] - p[i - 1 - look]) if i > look else 0.0
        p[i] = p[i - 1] + vol * (shock[i] + edge * way * push)
    return p


def market(seed: int, edge: float = 0.0, bars: int = BARS, look: int = 20, way: int = 1, drift: float = 0.0, tail: float = 4.0) -> pd.DataFrame:
    """Fat-tailed random walk. `edge` is the planted mean of a bar, in standard deviations of a bar. `drift` is the same for a plain rise."""
    rng = np.random.default_rng(seed)
    vol = 0.0025
    p = _path(rng.standard_t(tail, bars) / np.sqrt(tail / (tail - 2)) + drift, vol, edge, look, way)
    c = 100 * np.exp(p)
    o = np.r_[100.0, c[:-1]]
    up, down = (np.abs(rng.normal(0, vol * 0.4, bars)) for _ in range(2))
    return pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=bars, freq="1h", tz="UTC"), "open": o, "high": np.maximum(o, c) * (1 + up),
                         "low": np.minimum(o, c) * (1 - down), "close": c, "volume": rng.gamma(4, 250, bars)})


def follower(look: int = 20, way: int = 1) -> dict:
    x = ind("ROC", timeperiod=look)
    return make("test", "planted", [cond(x, ">" if way > 0 else "<", 0)], [cond(x, "<" if way > 0 else ">", 0)])


def quiet(seed: int) -> Cache:
    return Cache([lambda: demo(f"N{seed}", "1h", BARS), lambda: market(seed), lambda: market(seed, drift=0.01)][seed % 3]())


CHEAP = Costs(0.2, 0.1, 0.1)   # ten to twenty times less than usual: costs no longer condemn the lucky ones


def one_noise(seed: int, costs: Costs = Costs()):
    r = judge(generate(1, seed)[0], quiet(seed), costs, reveal=True, seed=seed)
    return seed % 3, r["sample"]["trades"], r["verdict"]["name"], {t["id"]: t["state"] for t in r["trials"]}


def one_picked(seed: int):
    """The best of 100 on the learned part, judged with the true number of attempts, then as if it had been the only one."""
    c = quiet(seed)
    past = Cache(c.df.iloc[:int(BARS * 0.7)].reset_index(drop=True))
    best = max(generate(100, seed + 10_000), key=lambda s: (lambda r: r.metrics["sharpe"] if len(r.trades) >= 30 else -9)(run(s, past)))
    return [judge(best, c, reveal=True, tries=t, seed=seed)["verdict"]["name"] for t in (100, 1)]


def one_edge(job):
    seed, edge, way = job
    s, c = follower(way=way), Cache(market(seed, edge, way=way))
    r = judge(s, c, reveal=True, seed=seed)
    return edge, way, r["metrics"]["sharpe"], r["verdict"]["name"], {t["id"]: t["state"] for t in r["trials"]}


def one_search(job):
    """A whole search. On a market without edge, any « solid » is false. On a planted one, the found strategy is right when it made money for the planted reason."""
    seed, edge, goal = job
    r = search(goal, {"m": market(seed, edge, way=-1 if seed % 2 else 1) if edge or seed % 2 else demo(f"S{seed}", "1h", BARS)}, ACCOUNT if goal != "capital" else None,
               minutes=5, most=1000, seed=seed, remember=False)
    p = [s["p_corrected"] for s in r["sheets"]]
    return edge, goal, r["outcome"], min(p, default=1.0) <= 0.05, (r["risk"]["overfit"] or 0, r["risk"]["loses_after"] or 0), r["risk"]["beats_luck"], r["risk"]["attempts"], r["seconds"]


def main() -> None:
    what, n, first = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0
    with ProcessPoolExecutor(6) as pool:
        if what in ("noise", "cheap"):
            rows = list(pool.map(one_noise, range(first, first + n), [Costs() if what == "noise" else CHEAP] * n, chunksize=5))
            for kind, name in enumerate(("clustered volatility", "fat tails", "fat tails, rising")):
                print(name, Counter(r[2] for r in rows if r[0] == kind))
            print("all", Counter(r[2] for r in rows), "| 30 trades or more", Counter(r[2] for r in rows if r[1] >= 30))
            for k in rows[0][3]:
                print(k, Counter(r[3][k] for r in rows if r[1] >= 30))
        elif what in ("search", "find"):
            edges = (0.0,) if what == "search" else (0.03, 0.05, 0.07, 0.1)
            rows = list(pool.map(one_search, [(first + 7000 + i, e, g) for e in edges for i in range(n) for g in (("capital", "challenge", "funded")[i % 3],)]))
            for e in edges:
                for goal in ("capital", "challenge", "funded", None):
                    x = [r for r in rows if r[0] == e and goal in (None, r[1])]
                    over = np.mean([r[4] for r in x], axis=0).round(2)
                    print("edge", e, goal or "all", len(x), "found", sum(r[2] == "found" for r in x), "| sealed test passed", sum(r[3] for r in x), "| overfit", over[0], "loses after", over[1],
                          "| beats luck", sum(r[5] for r in x), "| attempts", round(float(np.mean([r[6] for r in x]))), "| seconds", round(float(np.mean([r[7] for r in x])), 1))
        elif what == "picked":
            rows = list(pool.map(one_picked, range(first, first + n)))
            print("true count", Counter(r[0] for r in rows), "| hidden count", Counter(r[1] for r in rows))
        else:
            jobs = [(1000 + first + i, e, w) for w in (1, -1) for e in (0.0, 0.02, 0.03, 0.04, 0.05, 0.07) for i in range(n)]
            rows = list(pool.map(one_edge, jobs, chunksize=4))
            for w in (1, -1):
                for e in sorted({r[0] for r in rows}):
                    x = [r for r in rows if r[0] == e and r[1] == w]
                    print("way", w, "edge", e, "sharpe", round(float(np.mean([r[2] for r in x])), 2), Counter(r[3] for r in x),
                          {k: sum(r[4][k] != "pass" for r in x) for k in x[0][4]})
    print("costs:", Costs())


if __name__ == "__main__":
    main()
