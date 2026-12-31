"""Every screen that runs a test pays the costs of the market tested, once, nights included. Read where the engine receives them."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from openterminal import costs as costing
from openterminal import data, engine
from openterminal.connectors import demo
from openterminal.engine import Costs
from openterminal.strategy import library

NAME = "dukascopy_EURUSD_1h"
FEES = Costs(0.3, 0.3, 0.35, 1.0, "fx:EUR:USD")


def prices(count):
    df = demo("EURUSD", "1h", count)
    df[["open", "high", "low", "close"]] *= 1.1 / df["close"].iloc[-1]
    data.save(NAME, df)


@pytest.fixture
def place(monkeypatch, tmp_path):
    """The terminal on an invented EUR/USD, and the costs given to the engine at each run: (fill, commission, nights of a buyer, nights of a seller)."""
    monkeypatch.setenv("OPENTERMINAL_HOME", str(tmp_path))
    prices(9000)
    from openterminal.api import app
    seen, real = [], engine._run

    def spy(*a):
        seen.append((round(a[12] * 1e4, 6), round(a[13] * 1e4, 6), *(np.sign(a[14].sum(axis=1)) if a[14].any() else (0, 0))))
        return real(*a)
    monkeypatch.setattr(engine, "_run", spy)
    return TestClient(app, base_url="http://127.0.0.1"), seen


def call(place, path, body):
    web, seen = place
    r = web.post("/api/" + path, json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    if path.startswith("jobs/"):
        jid = out["id"]
        for _ in range(1200):
            out = web.get(f"/api/jobs/{jid}").json()
            if out["state"] in ("done", "failed"):
                break
            time.sleep(0.1)
        assert out["state"] == "done", out.get("error")
        out = out["result"]
    return out, set(seen)


def usual():
    assert costing.suggest(NAME)[0] == FEES
    return (round(FEES.fill() * 1e4, 6), 0.35, 1, 1)


SPEC = {**library()[0], "sl_atr": 2, "tp_atr": 4}
BASE = {"dataset": NAME, "spec": SPEC, "money": {"auto": True}}


@pytest.mark.parametrize("path, more", [
    ("backtest", {}), ("trades", {}), ("analysis", {}), ("montecarlo", {}), ("regimes", {}), ("introspect", {}), ("introspect/trade", {"k": 0}), ("challenge", {"rules": {"targets": [0.08]}}),
    ("benchmark", {"against": ""}), ("jobs/optimize", {"budget": 20, "engine": "random"}), ("jobs/walkforward", {"budget": 10, "folds": 2, "engine": "random"}), ("jobs/firms", {})])
def test_one_strategy(place, path, more):
    _, seen = call(place, path, {**BASE, **more})
    assert {(*s[:2], *map(abs, s[2:])) for s in seen} == {usual()}


def test_portfolio(place):
    _, seen = call(place, "portfolio", {"items": [{"dataset": NAME, "spec": s} for s in library()[:2]], "money": {"auto": True}})
    assert {(*s[:2], *map(abs, s[2:])) for s in seen} == {usual()}


@pytest.mark.parametrize("path, more", [
    ("jobs/screen", {"count": 20}), ("jobs/prop", {"count": 50, "rules": {"targets": [0.08]}}), ("jobs/seeker", {"goal": "capital", "datasets": [NAME], "minutes": 0.2, "attempts": 20})])
def test_searches(place, path, more):
    if path == "jobs/prop":
        prices(28_000)  # three years at least
    _, seen = call(place, path, {"dataset": NAME, "money": {"auto": True}, **more})
    assert {(*s[:2], *map(abs, s[2:])) for s in seen} == {usual()}


def test_report_has_only_one_free_run(place):
    out, seen = call(place, "report", BASE)
    assert {(*s[:2], *map(abs, s[2:])) for s in seen} == {usual(), (0, 0, 0, 0)}
    assert out["bill"]["financing"] != 0
    assert out["fees"] == pytest.approx(sum(out["bill"].values()))
    gross = sum((t["exit"] - t["entry"]) * t["side"] * t["size"] for t in out["trades"])  # prices already hold the spread and the slippage
    assert gross - out["bill"]["commission"] - out["bill"]["financing"] == pytest.approx(out["metrics"]["net_profit"], abs=1e-6)


def test_stress_only_multiplies(place):
    _, seen = call(place, "jobs/robust", BASE)
    one = usual()
    assert one in {(*s[:2], *map(abs, s[2:])) for s in seen}
    ratio = {round(s[0] / one[0], 6) for s in seen}
    assert 1.0 in ratio and min(ratio) >= 0


def test_python_export_pays_the_same(place):
    out, _ = call(place, "export", {**BASE, "target": "python"})
    code = out.get("code") or out.get("text")
    assert "CARRY = 'fx:EUR:USD'" in code and "FINANCING = 1.0" in code
    space = {"__name__": "copy"}
    exec(code, space)
    df = data.load(NAME)
    trades, equity = space["backtest"](df)
    from openterminal.indicators import Cache
    from openterminal.strategy import run
    mine = run(SPEC, Cache(df), FEES)
    np.testing.assert_allclose(equity, mine.equity, rtol=1e-9)
    assert len(trades) == len(mine.trades)


def test_tribunal(place):
    _, seen = call(place, "jobs/tribunal", BASE)
    one = usual()
    kinds = {(*s[:2], *map(abs, s[2:])) for s in seen}
    assert one in kinds and (0, 0, 0, 0) not in kinds
    assert {round(s[0] / one[0], 6) for s in seen} == {round(s[1] / one[1], 6) for s in seen}  # the trial of dearer costs, the same factor everywhere


def test_seasons(place):
    out, _ = call(place, "seasonality", {"dataset": NAME, "money": {"auto": True}})
    assert out["cost"] == pytest.approx(2 * (0.45 + 0.35) / 1e4)
    day, hour = out["tables"]["weekday"]["cells"], out["tables"]["hour"]["cells"]
    for c in day + hour:
        assert c["net"] == pytest.approx(c["side"] * c["mean"] - out["cost"] - c["nights"])
    assert any(c["nights"] for c in day) and max(abs(c["nights"]) for c in day) < 0.001
    assert not any(c["nights"] for c in hour)  # bought at the open of an hour, sold at its close: no night between two bars
