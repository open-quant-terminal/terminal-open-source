"""Live against backtest: a faithful account stays inside even when it is looked at every day, a broken one leaves."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from openterminal import corridor, data, journal, paper, robust
from openterminal.api import app, cache_for
from openterminal.connectors import demo
from openterminal.strategy import run


def lot(kind, r, n, edge=0.1):
    """n trades and the hours between them."""
    if kind == "stops":
        x = np.where(r.random(n) < 0.4, 1.7, -1.0) * r.lognormal(0, 0.2, n) + edge - 0.08
    elif kind == "scalp":
        x = np.where(r.random(n) < 0.9, 0.15, -1.0) * r.lognormal(0, 0.3, n) + edge - 0.035
    else:
        x = r.normal(edge, 1, n)
    return x * 0.005, r.exponential(10, n)


def test_false_alarms_over_200_trades_looked_at_one_by_one():
    n, out, watch, band = 240, 0, 0, 0
    for s in range(n):
        r = np.random.default_rng([7, s])
        kind = ("stops", "scalp", "normal")[s % 3]
        x, g = lot(kind, r, (40, 100, 300)[s // 3 % 3])
        y, h = lot(kind, r, 200)
        cal = corridor.calibrate(x, g, 200, 1000, s)
        st = corridor.status(cal, y, h)
        out += st["status"] == "out"
        watch += st["status"] != "in"
        low, high = np.percentile(cal["draws"]["result"], [5, 95], axis=0)
        band += ((np.cumsum(y) < low) | (np.cumsum(y) > high))[4:].any()
    assert out / n <= 0.05
    assert 0.08 < watch / n < 0.30
    assert band / n > 0.3  # what the plain 90% band would have cried


def test_the_status_never_changes_its_mind():
    """Seen at trade 60 or at trade 200, the first exit is the same: looking later cannot erase it."""
    r = np.random.default_rng(0)
    x, g = lot("normal", r, 300)
    y, h = lot("normal", r, 200, edge=-0.6)
    cal = corridor.calibrate(x, g, 200)
    last = corridor.status(cal, y, h)
    first = next(k for k in range(1, 201) if corridor.status(cal, y[:k], h[:k])["status"] == "out")
    assert last["status"] == "out" and last["since"] == first and last["side"] == "below"


@pytest.mark.parametrize("what", ["result", "wins", "time"])
def test_a_broken_strategy_leaves_the_corridor(what):
    found = 0
    for s in range(20):
        r = np.random.default_rng([3, s])
        x, g = lot("stops", r, 300)
        y, h = lot("stops", r, 150)
        if what == "result":
            y = y - 0.004
        elif what == "wins":  # same average, but many small wins turned into losses
            won = y > 0
            y = np.where(won & (r.random(150) < 0.7), -1e-5, y)
        else:
            h = h * 3
        found += corridor.status(corridor.calibrate(x, g, 150, 1000, s), y, h)["status"] == "out"
    assert found >= 18


def test_silence_counts():
    r = np.random.default_rng(1)
    x, g = lot("normal", r, 300)
    y, h = lot("normal", r, 20)
    cal = corridor.calibrate(x, g, 21)
    assert corridor.status(cal, y, h, 15)["status"] == "in"
    s = corridor.status(cal, y, h, 1500)
    assert (s["status"], s["why"], s["side"]) == ("out", "time", "above")


def test_needed_is_right():
    """Independent check: play the strategy without its edge and count how many leave before that trade."""
    r = np.random.default_rng(2)
    x = r.normal(0.35, 1, 1000)
    g = np.full(1000, 5.0) + r.random(1000)
    cal = corridor.calibrate(x, g, 200)
    k = corridor.needed(cal, x)
    assert not k["beyond"] and 60 < k["trades"] < 200
    gone = [corridor.status(cal, y := r.normal(0, x.std(), k["trades"]), np.full(len(y), g.mean()))["status"] == "out" for _ in range(400)]
    assert 0.7 < np.mean(gone) < 0.9
    assert corridor.needed(cal, -x) == {"trades": None, "beyond": False}


def test_bands_against_theory():
    """Normal trades, long backtest: the 90% band is mean x k plus or minus 1.645 sd x sqrt(k + k²/m)."""
    r = np.random.default_rng(4)
    x = r.normal(0.1, 1, 2000)
    d = corridor.calibrate(x, np.ones(2000) + r.random(2000), 200, 6000)["draws"]["result"]
    for k in (10, 50, 200):
        half = 1.645 * x.std() * np.sqrt(k + k**2 / 2000)
        low, high = np.percentile(d[:, k - 1], [5, 95])
        assert abs(low - (x.mean() * k - half)) < 0.12 * half and abs(high - (x.mean() * k + half)) < 0.12 * half


def test_slippage_by_hand():
    t = pd.date_range("2025-01-01", periods=12, freq="1D", tz="UTC")
    theory = pd.DataFrame({"entry": t, "exit": t + pd.Timedelta(hours=5), "side": [1, -1] * 6, "price": 100.0, "out": 101.0, "x": 0.01})
    live = theory.drop(index=3).assign(entry=lambda d: d["entry"] + pd.Timedelta(seconds=20), price=lambda d: 100 + 0.05 * d["side"] + np.arange(11) * 1e-4).reset_index(drop=True)
    live = pd.concat([live, live.tail(1).assign(entry=t[-1] + pd.Timedelta(hours=8))], ignore_index=True)
    s = corridor.slippage(live, theory, 3600, 2.0)
    assert (s["matched"], s["missed"], s["extra"]) == (11, 1, 1) and s["mean"] == pytest.approx(5, abs=0.2) and s["worse"]
    r = np.random.default_rng(0)
    fair = [corridor.slippage(theory.assign(price=100 + r.normal(0, 0.05, 12)), theory, 3600, 0)["worse"] for _ in range(200)]
    assert np.mean(fair) <= 0.05


def test_routes():
    spec = {"name": "x", "family": "t", "long": [{"a": {"ind": "EMA", "p": {"timeperiod": 5}}, "op": ">", "b": {"ind": "EMA", "p": {"timeperiod": 15}}}],
            "short": [{"a": {"ind": "EMA", "p": {"timeperiod": 5}}, "op": "<", "b": {"ind": "EMA", "p": {"timeperiod": 15}}}], "sl_atr": 2, "tp_atr": 3, "atr": 14}
    bars = demo("TEST", "1h", 5000)
    data.save("d", bars)
    data.save("paper-s1", bars)
    paper._write({"s1": {"id": "s1", "spec": spec, "connector": "crypto", "symbol": "x", "tf": "1h", "cash": 10_000.0,
                         "start": bars["timestamp"].iloc[4000].isoformat(), "stopped": "2030-01-01T00:00:00+00:00"}})
    web = TestClient(app)
    a = web.post("/api/corridor", json={"kind": "paper", "id": "s1", "dataset": "d"}).json()
    view = paper.evaluate(paper.sessions()["s1"], bars)
    assert a["trades"] == len(view["trades"]) == len(a["live"]) > 20 and a["backtest_period"][1] < view["start"] and a["label"] in corridor.STATUS.values()
    res = run(spec, cache_for("d"))
    assert a["backtest_trades"] == sum(t["exit_time"] < view["start"] for t in res.trades_table())
    assert a["tests"]["average"]["backtest"] == pytest.approx(robust.shares(res)[:a["backtest_trades"]].mean())
    unseen = web.post("/api/corridor", json={"kind": "paper", "id": "s1", "dataset": "d", "part": "unseen"}).json()
    assert 30 <= unseen["backtest_trades"] < a["backtest_trades"]

    rows = [{"symbol": "X", "currency": "", "side": t["side"], "size": 1, "entry": t["entry"] * (1 + t["side"] * 5e-4), "exit": t["exit"], "gross": t["pnl"], "fees": 0, "net": t["pnl"], "mult": 1,
             "entry_time": t["entry_time"], "exit_time": t["exit_time"]} for t in view["trades"]]
    journal._store({"id": "a" * 12, "name": "j", "created": "", "sources": [], "trades": rows})
    q = {"kind": "journal", "id": "a" * 12, "dataset": "d", "spec": spec}
    j = web.post("/api/corridor", json=q).json()
    assert j["slippage"]["matched"] >= 0.8 * len(rows) and j["slippage"]["mean"] == pytest.approx(5, abs=0.1) and j["slippage"]["worse"] and "moins bonnes" in j["say"]
    assert j["live"][-1] == pytest.approx(sum(t["pnl"] for t in view["trades"]) / 10_000)
    assert web.post("/api/corridor", json={**q, "spec": None}).status_code == 400
    assert web.post("/api/corridor", json={**q, "symbol": "Y"}).status_code == 400
    assert web.post("/api/corridor", json={"kind": "paper", "id": "none", "dataset": "d"}).status_code == 404
    data.save("few", bars.iloc[3900:].reset_index(drop=True))
    assert "au moins 30" in web.post("/api/corridor", json={"kind": "paper", "id": "s1", "dataset": "few"}).json()["detail"]


def test_a_position_newer_than_the_backtest_is_not_called_extra(monkeypatch):
    """The compared series may stop before the live one: what came after has nothing to be compared with."""
    from openterminal import data, paper
    from openterminal.routes import corridor as route
    n = 400
    t = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    close = 100 + 5 * np.sin(np.arange(n) / 6)
    bars = pd.DataFrame({"timestamp": t, "open": close, "high": close + .2, "low": close - .2, "close": close, "volume": 1.0})
    rule = [{"a": {"ind": "EMA", "p": {"timeperiod": 3}}, "op": ">", "b": {"ind": "EMA", "p": {"timeperiod": 9}}}]
    back = [{**rule[0], "op": "<"}]
    s = {"id": "z", "name": "z", "connector": "demo", "symbol": "Z", "tf": "1h", "start": t[200].isoformat(), "cash": 10000.0,
         "spec": {"name": "z", "family": "t", "long": rule, "short": back, "sl_atr": 0, "tp_atr": 0, "atr": 14}}
    monkeypatch.setattr(paper, "sessions", lambda: {"z": s})
    monkeypatch.setattr(paper, "refresh", lambda sid: {"name": "z", "last_bar": None, "last_price": 1.0, "health": {}})
    monkeypatch.setattr(data, "names", lambda: ["other_Z_1h"])
    monkeypatch.setattr(data, "load", lambda name: bars if name == "paper-z" else bars.iloc[:300].reset_index(drop=True))
    r = route.follow("z", "other_Z_1h")
    late = [p for p in r["positions"] if pd.Timestamp(p["entry_time"]) > t[299]]
    assert r["backtest"]["source"] == "other" and late and all(p["match"] == "none" for p in late)
    extra = [p["n"] for p in r["positions"] if p["match"] == "extra"]
    assert r["backtest"]["matched"] > 0 and r["backtest"]["extra"] == len(extra) and extra in ([], [1])  # the first one only: the backtest already held it


def test_shape_by_hand():
    """Average win, average loss and time in a position, for the account and for the backtest. No trade gives no figure."""
    def lots(xs, hours, start):
        t = pd.Timestamp(start, tz="UTC")
        return corridor.table([{"entry_time": (t + pd.Timedelta(days=i)).isoformat(), "exit_time": (t + pd.Timedelta(days=i, hours=h)).isoformat(), "side": 1, "entry": 100.0, "exit": 101.0, "x": x}
                               for i, (x, h) in enumerate(zip(xs, hours, strict=True))])
    past, live = lots([0.02, -0.01] * 20, [2, 4] * 20, "2024-01-01"), lots([0.03, 0.01, -0.02], [1, 2, 3], "2025-01-01")
    s = corridor.study(past, live, paths=200)["shape"]
    assert s["backtest"] == pytest.approx({"win": 0.02, "loss": -0.01, "held": 3})
    assert s["live"] == pytest.approx({"win": 0.02, "loss": -0.02, "held": 2})
    assert corridor.study(past, live.iloc[:0], paths=200)["shape"]["live"] == {"win": None, "loss": None, "held": None}
