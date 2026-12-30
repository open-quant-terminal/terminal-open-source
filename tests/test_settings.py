"""What the screen asks for is what the engine receives: every setting, on every route, against a direct run."""
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from openterminal import data, paper
from openterminal.api import app
from openterminal.engine import Account, Costs
from openterminal.indicators import Cache
from openterminal.strategy import library, run

BASE = {"cash": 25_000, "risk": 0.02, "allocation": 0.5, "max_leverage": 3, "allow_short": True, "spread_bps": 4, "slippage_bps": 2, "commission_bps": 3}
CHANGES = [{}, {"cash": 80_000}, {"risk": 0.004}, {"allocation": 1.5}, {"max_leverage": 0.4}, {"allow_short": False}, {"spread_bps": 40}, {"slippage_bps": 20}, {"commission_bps": 25}]


@pytest.fixture
def web(bars):
    data.save("d", bars)
    return TestClient(app)


def split(m):
    return Costs(m["spread_bps"], m["slippage_bps"], m["commission_bps"]), Account(m["cash"], m["risk"], m["allocation"], m["max_leverage"], m["allow_short"])


@pytest.fixture(scope="module")
def specs():
    s = library()[300]
    return [{**s, "sl_atr": 2, "tp_atr": 3}, {**s, "sl_atr": 0, "tp_atr": 0}]


@pytest.mark.parametrize("change", CHANGES, ids=str)
def test_every_setting_reaches_the_engine(web, bars, specs, change):
    money = {**BASE, **change}
    moved = 0
    for spec in specs:
        want = run(spec, Cache(data.load("d")), *split(money))
        got = web.post("/api/report", json={"dataset": "d", "spec": spec, "money": money, "unseen": 0}).json()
        assert got["metrics"]["net_profit"] == pytest.approx(want.metrics["net_profit"], rel=1e-9)
        assert got["metrics"]["max_drawdown"] == pytest.approx(want.metrics["max_drawdown"], rel=1e-9)
        assert got["trades_total"] == len(want.trades)
        moved += want.equity[-1] != run(spec, Cache(data.load("d")), *split(BASE)).equity[-1]
    assert moved or not change, "a setting without any effect"


def test_the_optimiser_result_is_the_backtest(web, specs):
    """Same settings, same split: the figures of the optimiser are those the backtest screen shows afterwards."""
    from openterminal.optimize import optimize
    cache = Cache(data.load("d"))
    costs, account = split(BASE)
    o = optimize(specs[0], cache, "random", 25, 0, 0.7, 5, costs, account, relief=True)
    shown = web.post("/api/report", json={"dataset": "d", "spec": o["spec"], "money": BASE, "unseen": 0.3}).json()
    assert shown["metrics"]["total_return"] == pytest.approx(o["after"]["train"]["return"], abs=2e-3)
    whole = run(o["spec"], cache, costs, account)
    assert o["after"]["train"]["trades"] + o["after"]["test"]["trades"] == len(whole.trades)


def test_paper_uses_the_account_of_the_screen(bars, specs):
    start = bars["timestamp"].iloc[-900].isoformat()
    s = {"id": "s", "connector": "demo", "symbol": "X", "tf": "1h", "spec": specs[0], "start": start, "cash": BASE["cash"]}
    a, b = paper.evaluate({**s, "money": BASE}, bars), paper.evaluate({**s, "money": {**BASE, "risk": 0.001}}, bars)
    assert abs(a["equity"] - BASE["cash"]) > abs(b["equity"] - BASE["cash"]) * 3 and a["risk"] == 0.02
    assert paper.evaluate(s, bars)["risk"] == 0.01  # a session opened before keeps the settings it started with


def test_a_changed_future_changes_no_closed_trade(bars):
    cut, rng = 2200, np.random.default_rng(3)
    other = bars.copy()
    p = bars["close"].iloc[cut - 1] * np.exp(np.cumsum(rng.normal(0, 0.02, len(bars) - cut)))
    for k, v in (("open", np.r_[bars["close"].iloc[cut - 1], p[:-1]]), ("close", p)):
        other.loc[other.index[cut:], k] = v
    other["high"], other["low"] = other[["open", "high", "close"]].max(axis=1), other[["open", "low", "close"]].min(axis=1)
    a, b = Cache(bars), Cache(other)
    for s in library()[::9]:
        x, y = run(s, a, account=replace(Account(), risk=0.005)), run(s, b, account=replace(Account(), risk=0.005))
        assert np.array_equal(x.equity[:cut], y.equity[:cut]), s["name"]
        assert np.array_equal(x.trades[x.trades[:, 1] < cut], y.trades[y.trades[:, 1] < cut]), s["name"]
