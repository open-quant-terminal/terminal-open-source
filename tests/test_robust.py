import numpy as np
import pandas as pd
import pytest

from openterminal import data, robust
from openterminal.engine import Account, Costs, backtest
from openterminal.indicators import Cache
from openterminal.strategy import library, run


@pytest.fixture(scope="module")
def some(bars):
    return next(s for s in library() if s["sl_atr"] and len(run(s, Cache(bars)).trades) > 40)


@pytest.fixture(scope="module")
def result(bars, some):
    return run(some, Cache(bars))


def test_shares_rebuild_the_account(result):
    # The capital before a trade already holds the previous ones: compounding the shares gives the final capital.
    assert np.prod(1 + robust.shares(result)) == pytest.approx(result.equity[-1] / result.equity[0], rel=1e-3)


def test_shuffle_changes_the_road_not_the_end(result):
    a = robust.monte_carlo(result, "shuffle", 500)
    assert a["final"]["p5"] == pytest.approx(a["final"]["p95"]) == pytest.approx(a["final"]["real"])
    assert a["drawdown"]["p5"] < a["drawdown"]["p95"] <= 0


@pytest.mark.parametrize("method", robust.METHODS)
def test_monte_carlo_shape(result, method):
    a = robust.monte_carlo(result, method, 400, skip=0.1)
    b = np.array(a["bands"])
    assert (np.diff(b, axis=0) >= -1e-12).all() and (b[:, 0] == 1).all() and len(a["samples"]) == 40
    assert sum(a["final"]["count"]) == sum(a["drawdown"]["count"]) == 400
    one = next(s for s in a["sizes"] if s["scale"] == 1)
    assert one["loss"] == a["loss"] and one["beyond"] == a["beyond"]
    deep = [s["drawdown"] for s in a["sizes"]]
    assert deep == sorted(deep, reverse=True)  # a larger size never makes the falls smaller
    assert a == robust.monte_carlo(result, method, 400, skip=0.1)


def test_bootstrap_agrees_with_theory(result):
    x = np.log1p(robust.shares(result))
    a = robust.monte_carlo(result, "bootstrap", 10_000)
    assert np.log1p(a["final"]["p50"]) == pytest.approx(x.sum(), abs=4 * x.std() * np.sqrt(len(x)) / 100)


def test_blocks_keep_neighbours_together():
    share = np.arange(1, 28) / 1e3
    out = robust._draw(share, 50, "blocks", 0, np.random.default_rng(0))
    same = np.isclose(np.diff(out, axis=1), 1e-3) | np.isclose(np.diff(out, axis=1), -26e-3)
    assert same.mean() > 0.6


def test_monte_carlo_refuses_nonsense(result):
    for bad in ({"method": "x"}, {"paths": 5}, {"skip": 1}, {"limit": 0}):
        with pytest.raises(ValueError):
            robust.monte_carlo(result, **bad)
    few = backtest(pd.DataFrame({"timestamp": pd.date_range("2025", periods=5, tz="UTC"), "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}), np.zeros(5))
    with pytest.raises(ValueError):
        robust.monte_carlo(few)


def test_regimes_never_read_the_future(bars):
    whole = robust.regimes(Cache(bars))
    for k in (700, 1500, 2400):
        assert (robust.regimes(Cache(bars.iloc[:k].reset_index(drop=True))) == whole[:k]).all()
    assert set(np.unique(whole)) <= set(range(-1, 5)) and (whole[:100] == -1).all()


def _walk(step, noise, n=900):
    rng = np.random.default_rng(1)
    c = 100 * np.exp(np.cumsum(step + noise * rng.standard_normal(n)))
    return pd.DataFrame({"timestamp": pd.date_range("2024", periods=n, freq="1h", tz="UTC"), "open": c, "high": c * 1.002, "low": c * 0.998, "close": c, "volume": 1.0})


def test_regimes_name_the_obvious():
    up, down = robust.regimes(Cache(_walk(0.002, 0.0004))), robust.regimes(Cache(_walk(-0.002, 0.0004)))
    calm = robust.regimes(Cache(_walk(0, 0.0004)))
    assert (up == 1).sum() == 0 and (up == 0).sum() > 500
    assert (down == 0).sum() == 0 and (down == 1).sum() > 500
    assert np.isin(calm[calm >= 0], (0, 1)).mean() < 0.3


def test_every_trade_has_one_regime(result, bars):
    a = robust.by_regime(result, Cache(bars))
    assert sum(x["trades"] for x in a["rows"]) + a["unknown"] == len(result.trades)
    assert sum(x["time"] for x in a["rows"]) == pytest.approx(1)
    assert a["now"] in robust.REGIMES and a["since"] >= 1 and len(a["time"]) == len(a["price"]) == len(a["kind"])
    assert a["time"][-1] == int(bars["timestamp"].iloc[-1].timestamp())
    for x in a["rows"]:
        if x["low"] is not None:
            assert x["low"] <= x["average"] <= x["high"]


def test_dearer_execution_never_helps(bars, some):
    a = robust.cost_stress(some, Cache(bars), Costs(), Account())
    g = np.array(a["grid"])
    assert (np.diff(g, axis=1) <= 1e-9).all()  # commission alone does not move the fills
    assert g[1, 1] == pytest.approx(run(some, Cache(bars)).metrics["total_return"])
    if a["break_even"]:
        k = a["break_even"]
        assert run(some, Cache(bars), Costs(2 * k * 0.98, k * 0.98, k * 0.98)).metrics["net_profit"] > 0


def test_sensitivity_and_exits_hold_the_real_point(bars, some):
    cache, real = Cache(bars), run(some, Cache(bars)).metrics["total_return"]
    a = robust.sensitivity(some, cache, Costs(), Account())
    assert a["rows"]
    for row in a["rows"]:
        assert next(p for p in row["points"] if p["value"] == row["base"])["return"] == pytest.approx(real)
    e = robust.exits(some, cache, Costs(), Account())
    assert e["grid"][e["stops"].index(some["sl_atr"])][e["goals"].index(some["tp_atr"])] == pytest.approx(real)


def test_random_entries_keep_the_positions(bars, some, monkeypatch):
    from openterminal.strategy import signals
    seen, true = [], robust.backtest

    def spy(df, target, *a):
        seen.append(target)
        return true(df, target, *a)
    monkeypatch.setattr(robust, "backtest", spy)
    a = robust.random_entries(some, Cache(bars), Costs(), Account(), paths=20)
    want = signals(some, Cache(bars))[0]
    assert len(seen) == 21 and 0 < a["p"] <= 1
    for t in seen:
        assert len(t) == len(want) and [(np.sign(t) == s).sum() for s in (-1, 0, 1)] == [(np.sign(want) == s).sum() for s in (-1, 0, 1)]
    assert {(np.abs(t) == 2).sum() for t in seen[1:]} == {len(run(some, Cache(bars)).trades)}  # as many entries as the real ones
    assert not np.array_equal(seen[1], seen[2])


def test_a_real_edge_beats_luck_and_noise_does_not():
    rng = np.random.default_rng(3)
    n = 4000
    step = rng.normal(0, 0.002, n)
    step[1:] += 0.6 * np.sign(step[:-1]) * 0.002  # yesterday's direction carries on: a true, simple edge
    c = 100 * np.exp(np.cumsum(step))
    o = np.r_[100, c[:-1]]
    df = pd.DataFrame({"timestamp": pd.date_range("2022", periods=n, freq="1h", tz="UTC"), "open": o, "high": np.maximum(o, c) * 1.0005, "low": np.minimum(o, c) * 0.9995, "close": c, "volume": 1.0})
    roc = {"ind": "ROC", "p": {"timeperiod": 1}}
    spec = {"name": "x", "family": "y", "long": [{"a": roc, "op": ">", "b": 0}, {"a": roc, "op": ">", "b": 0.05}], "short": [], "exit_long": [{"a": roc, "op": "<", "b": 0.05}]}
    free = Costs(0, 0, 0)
    assert robust.random_entries(spec, Cache(df), free, Account(), 100)["p"] < 0.02
    df[["open", "high", "low", "close"]] = df[["open", "high", "low", "close"]].iloc[0].to_numpy() * 1.0
    noise = _walk(0, 0.002, 3000)
    assert robust.random_entries(spec, Cache(noise), free, Account(), 100)["p"] > 0.02


def test_periods_follow_each_other(result):
    a = robust.periods(result)
    assert np.prod([1 + p["return"] for p in a["parts"]]) == pytest.approx(result.equity[-1] / result.equity[0])
    assert (1 + a["learned"]["return"]) * (1 + a["unseen"]["return"]) == pytest.approx(result.equity[-1] / result.equity[0])
    assert sum(p["trades"] for p in a["parts"]) == a["learned"]["trades"] + a["unseen"]["trades"] == len(result.trades)


def test_more_tries_never_make_it_more_credible(bars, some):
    got = {t: next(c["value"] for c in robust.full(some, Cache(bars), tries=t)["checks"] if c["name"] == "tries") for t in (1, 50, 5000)}
    assert got[1] >= got[50] >= got[5000]


def test_routes(bars, some):
    import time

    from fastapi.testclient import TestClient

    from openterminal.api import app
    data.save("d", bars)
    web, q = TestClient(app), {"dataset": "d", "spec": some}
    assert web.post("/api/montecarlo", json={**q, "method": "blocks", "paths": 200}).json()["paths"] == 200
    assert web.post("/api/montecarlo", json={**q, "method": "none"}).status_code == 400
    assert len(web.post("/api/regimes", json=q).json()["rows"]) == 5
    job = web.post("/api/jobs/robust", json={**q, "tries": 20}).json()
    for _ in range(300):
        s = web.get("/api/jobs/" + job["id"]).json()
        if s["state"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert s["state"] == "done" and len(s["result"]["checks"]) == 9 and s["done"] == s["total"]
