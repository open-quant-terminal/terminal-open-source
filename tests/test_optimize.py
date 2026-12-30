import numpy as np
import pytest

from openterminal.indicators import Cache
from openterminal.optimize import ENGINES, maximize, optimize, tunables
from openterminal.strategy import library


@pytest.mark.parametrize("engine", list(ENGINES))
def test_engine_finds_a_smooth_peak_within_budget(engine):
    calls = []

    def f(x):
        calls.append(1)
        return -float(((x - np.array([0.3, 0.7])) ** 2).sum())
    x, y, hist = maximize(engine, f, 2, 80, seed=1)
    assert len(calls) == len(hist) <= 80
    assert len(hist) == 80 or engine == "grid"
    assert y > -0.02, (engine, x, y)


@pytest.mark.parametrize("engine", ["bayes_gp", "bayes_tpe", "cmaes", "genetic", "swarm", "random"])
def test_same_seed_same_result(engine):
    def f(x):
        return float(np.sin(9 * x[0]) + x[1])
    a, b = maximize(engine, f, 2, 40, 7), maximize(engine, f, 2, 40, 7)
    assert a[2] == b[2]


def test_long_and_short_share_parameters():
    s = library()[0]
    assert len(tunables(s)) == 2


def test_test_part_does_not_influence_the_choice(bars):
    s = library()[20]
    other = bars.copy()
    k = int(len(bars) * 0.7)
    cols = ["open", "high", "low", "close"]
    other.loc[k:, cols] = other.loc[k:, cols] * 1.7
    a = optimize(s, Cache(bars), "random", 40, min_trades=5)
    b = optimize(s, Cache(other), "random", 40, min_trades=5)
    assert a["spec"] == b["spec"] and a["test_sharpe"] != b["test_sharpe"]


def test_trials_are_yearly_and_hide_the_invalid_ones(cache):
    from openterminal.strategy import library
    spec = next(s for s in library() if s["name"].startswith("RSI"))
    r = optimize(spec, cache, budget=40, min_trades=30)
    real = [t[-1] for t in r["trials"] if t[-1] is not None]
    assert real and abs(max(real) - r["train_sharpe"]) < 0.02 * max(1, abs(r["train_sharpe"]))
    assert abs(max(h for h in r["history"] if h is not None) - max(real)) < 1e-9
    strict = optimize(spec, cache, budget=20, min_trades=100_000)
    assert all(t[-1] is None for t in strict["trials"]) and not strict["enough_trades"]


def test_starting_exits_stay_inside_the_search_range():
    """A wide target (9 ATR) or a tight stop (0.2 ATR) must remain one of the choices."""
    params = {p.label: p for p in tunables({"sl_atr": 0.2, "tp_atr": 9.0})}
    assert (params["sl_atr"].low, params["sl_atr"].high) == (0.2, 8.0)
    assert (params["tp_atr"].low, params["tp_atr"].high) == (0.5, 9.0)
