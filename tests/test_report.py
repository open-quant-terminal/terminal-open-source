import numpy as np
import pytest

from openterminal import data, report
from openterminal.engine import Account, Costs
from openterminal.indicators import Cache
from openterminal.strategy import library, run


@pytest.fixture
def some(bars):
    return next(s for s in library() if len(run(s, Cache(bars)).trades) > 30 and s["sl_atr"])


def test_same_numbers_as_the_engine(bars, some):
    cache = Cache(bars)
    a, r = report.full(some, cache), run(some, cache)
    pnl = r.trades[:, 6]
    assert a["metrics"] == r.metrics
    assert [t["pnl"] for t in a["trades"]] == pytest.approx(pnl.tolist())
    assert a["all"]["net"] == pytest.approx(r.equity[-1] - r.equity[0])
    assert a["long"]["net"] + a["short"]["net"] == pytest.approx(a["all"]["net"])
    assert sum(x["net"] for x in a["reasons"]) == pytest.approx(a["all"]["net"])
    assert sum(a["hours"]) == pytest.approx(a["all"]["net"])
    assert np.prod([1 + m["value"] for m in a["months"]]) == pytest.approx(r.equity[-1] / r.equity[0])
    assert min(a["drawdown"]) == pytest.approx(r.metrics["max_drawdown"])  # thinning keeps the worst point
    assert a["hold_return"] == pytest.approx(bars["close"].iloc[-1] / bars["open"].iloc[0] - 1)


def test_a_stop_without_gap_costs_one_r(bars, some):
    a = report.full(some, Cache(bars), Costs(0, 0, 0))
    stops = [t["r"] for t in a["trades"] if t["reason"] == "stop"]
    assert stops and max(stops) <= -1 + 1e-9 and np.median(stops) == pytest.approx(-1)
    assert all(t["worst"] >= -min(t["r"], 0) - 1e-9 and t["best"] >= t["r"] - 1e-9 for t in a["trades"])


def test_period(bars, some):
    cache, mid = Cache(bars), bars["timestamp"].iloc[len(bars) // 2].date().isoformat()
    a = report.full(some, cache, start=mid)
    assert a["start"][:10] >= mid and a["bars"] < len(bars)
    assert all(t["entry_time"][:10] >= mid for t in a["trades"])
    whole = {t["entry_time"]: t["entry"] for t in report.full(some, cache)["trades"]}
    assert sum(t["entry_time"] in whole for t in a["trades"]) >= len(a["trades"]) - 2  # indicators are already warm
    with pytest.raises(ValueError):
        report.full(some, cache, start="2100-01-01")


def test_no_trade(bars, some):
    a = report.full({**some, "long": [{"a": "close", "op": "<", "b": 0}], "short": []}, Cache(bars), account=Account())
    assert a["trades"] == [] and a["all"]["win_rate"] is None


def test_route(bars, some):
    from fastapi.testclient import TestClient

    from openterminal.api import app
    data.save("d", bars)
    r = TestClient(app).post("/api/report", json={"dataset": "d", "spec": some, "start": "", "end": None})
    assert r.status_code == 422
    r = TestClient(app).post("/api/report", json={"dataset": "d", "spec": some})
    assert r.status_code == 200 and r.json()["trades_total"] > 30
