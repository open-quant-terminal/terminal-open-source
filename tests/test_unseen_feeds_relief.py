"""Period kept aside, choice of the feed, order flow behind a futures feed, what the optimiser tells."""
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from openterminal import common, connectors, data, report
from openterminal.api import app
from openterminal.connectors import demo
from openterminal.indicators import Cache
from openterminal.optimize import luck_sharpe, optimize, overfitting, setting_value, tunables
from openterminal.strategy import library

FLOW = {"name": "flow", "family": "x", "long": [{"a": {"ind": "CVDROLL", "p": {"n": 20}}, "op": ">", "b": 0}], "short": [], "sl_atr": 2, "tp_atr": 3, "atr": 14}


@pytest.fixture
def web(bars, monkeypatch):
    for c in connectors.CONNECTORS.values():
        for k in c.keys:
            monkeypatch.delenv(k, raising=False)
    data.save("d", bars)
    return TestClient(app)


def done(web, r):
    assert r.status_code == 200, r.text
    for _ in range(1200):
        j = web.get(f"/api/jobs/{r.json()['id']}").json()
        if j["state"] in ("done", "failed"):
            return j
        time.sleep(0.05)
    raise AssertionError("job too long")


# ---------------------------------------------------------------- unseen period

def test_sealed_period_changes_nothing_that_is_shown(bars):
    """Prices after the seal can be anything: a sealed report does not move by a cent."""
    s, k = library()[20], len(bars) - int(len(bars) * 0.3)
    other = bars.copy()
    cols = ["open", "high", "low", "close"]
    other.loc[k:, cols] = other.loc[k:, cols] * 3
    a, b = (report.full(s, Cache(x), unseen=0.3) for x in (bars, other))
    assert a["metrics"] == b["metrics"] and a["trades"] == b["trades"] and np.array_equal(a["equity"], b["equity"])
    assert a["split"]["unseen"] is None and not a["split"]["revealed"] and a["bars"] == k
    assert a["split"]["at"] == int(bars["timestamp"].iloc[k].timestamp()) and max(a["time"]) < a["split"]["at"]


def test_reveal_adds_the_end_and_keeps_the_start(bars):
    s = library()[20]
    sealed, whole = report.full(s, Cache(bars), unseen=0.3), report.full(s, Cache(bars), unseen=0.3, reveal=True)
    plain = report.full(s, Cache(bars))
    assert whole["metrics"] == plain["metrics"] and plain["split"] is None
    assert whole["split"]["learned"]["return"] == pytest.approx(sealed["split"]["learned"]["return"], abs=0.02)  # a trade open at the seal is closed there
    both = whole["split"]
    assert (1 + both["learned"]["return"]) * (1 + both["unseen"]["return"]) == pytest.approx(1 + whole["metrics"]["total_return"])
    assert both["learned"]["trades"] + both["unseen"]["trades"] == whole["trades_total"]


def test_seal_too_short():
    with pytest.raises(ValueError):
        report.full(library()[0], Cache(demo("A", "1h", 6)), unseen=0.1)


# ---------------------------------------------------------------- feeds

def test_feeds_say_what_they_serve_for(web, bars):
    data.save("crypto_kraken-BTC-USD_1h", bars)
    data.set_source("crypto_kraken-BTC-USD_1h", "crypto", "kraken:BTC/USD", "1h")
    data.save("yahoo_NQ-F_1h", bars)
    data.set_source("yahoo_NQ-F_1h", "yahoo", "NQ=F", "1h")
    data.save("paper-1", bars)
    r = web.get("/api/feeds").json()
    by = {f["name"]: f for f in r["feeds"]}
    assert set(by) == {"d", "crypto_kraken-BTC-USD_1h", "yahoo_NQ-F_1h"} and not r["futures"]
    assert by["crypto_kraken-BTC-USD_1h"]["use"] == "live" and by["crypto_kraken-BTC-USD_1h"]["forced"]
    assert by["yahoo_NQ-F_1h"]["use"] == "both" and by["yahoo_NQ-F_1h"]["bars"] == 3000 and by["yahoo_NQ-F_1h"]["kind"] == "indices"
    assert by["d"]["use"] == "test" and not by["d"]["more"]
    assert web.post("/api/datasets/yahoo_NQ-F_1h/use", json={"use": "live"}).status_code == 200
    data.set_source("yahoo_NQ-F_1h", "yahoo", "NQ=F", "1h")  # a new download keeps the choice
    assert {f["name"]: f["use"] for f in web.get("/api/feeds").json()["feeds"]}["yahoo_NQ-F_1h"] == "live"
    assert web.post("/api/datasets/d/use", json={"use": "live"}).status_code == 400
    assert web.post("/api/datasets/yahoo_NQ-F_1h/use", json={"use": "x"}).status_code == 400


def test_extend_adds_older_bars(web, bars, monkeypatch):
    asked = []

    def fetch(symbol, tf, n):
        asked.append(n)
        common.tell.get()(0.5)
        return bars.iloc[:2600]
    monkeypatch.setitem(connectors.CONNECTORS, "yahoo", connectors.Connector("yahoo", "Y", "", (), "X", fetch, every=30))
    data.save("yahoo_X_1h", bars.iloc[2500:])
    data.set_source("yahoo_X_1h", "yahoo", "X", "1h")
    j = done(web, web.post("/api/datasets/yahoo_X_1h/extend"))
    assert j["result"] == {"name": "yahoo_X_1h", "before": 500, "bars": 3000, "start": bars["timestamp"].iloc[0].isoformat(), "end": bars["timestamp"].iloc[-1].isoformat()}
    assert asked == [200_000] and data.quality(data.load("yahoo_X_1h"))["gaps"] == 0
    assert web.post("/api/datasets/d/extend").status_code == 400
    data.save("databento_NQ_1h", bars)
    data.set_source("databento_NQ_1h", "databento", "NQ.v.0", "1h")
    r = web.post("/api/datasets/databento_NQ_1h/extend")  # billed by volume: never asked in one click
    assert r.status_code == 400 and "bills" in r.json()["detail"]


def test_pieces_that_do_not_touch_are_not_glued(bars):
    data.save("x", bars.iloc[:500])
    data.merge("x", bars.iloc[2000:])
    assert len(data.load("x")) == 1000


def test_impossible_prices_are_repaired_and_counted(bars):
    df = bars.iloc[:100].reset_index(drop=True).copy()
    df.loc[40, ["open", "low"]] = 0.06
    df.loc[60, "high"] = df.loc[60, "close"] * 9
    df.loc[80:, ["open", "high", "low", "close"]] *= 0.3  # a split: the move lasts, it is not touched
    out, n = data.repair(df)
    assert n == 2 and out.loc[40, "low"] > 1 and out.loc[60, "high"] < df.loc[60, "close"] * 2
    assert out.loc[80:].equals(df.loc[80:])
    assert (out["low"] <= out[["open", "close"]].min(axis=1)).all() and (out["high"] >= out[["open", "close"]].max(axis=1)).all()


def test_a_replaced_series_is_kept_aside(bars):
    data.save("x", bars.iloc[:500])
    data.merge("x", bars.iloc[2000:])
    kept = list((data._path("x").parent / "replaced").glob("x.*.parquet"))
    assert len(kept) == 1 and len(pd.read_parquet(kept[0])) == 500 and data.names() == ["x"]


def test_extend_never_loses_history(web, bars, monkeypatch):
    monkeypatch.setitem(connectors.CONNECTORS, "yahoo", connectors.Connector("yahoo", "Y", "", (), "X", lambda *a: bars.iloc[:3], every=30))
    data.save("yahoo_X_1h", bars.iloc[1000:])
    j = done(web, web.post("/api/datasets/yahoo_X_1h/extend"))
    assert j["state"] == "failed" and "yours is kept" in j["error"] and len(data.load("yahoo_X_1h")) == 2000


@pytest.mark.parametrize("silent", [True, False, "hole"])
def test_crypto_finds_the_first_bar(monkeypatch, silent):
    """Asked from long before the listing, some exchanges answer nothing and others start at the first bar. Both give the whole history."""
    now = int(pd.Timestamp.now(tz="UTC").floor("h").timestamp() * 1000)
    step, listed = 3_600_000, now - 30_000 * 3_600_000
    calls = []

    class Venue:
        timeframes = {"1h": "1h"}
        markets = {"BTC/USD": {}}

        def milliseconds(self):
            return now

        def load_markets(self):
            pass

        def fetch_ohlcv(self, pair, tf, since, limit):
            calls.append(since)
            if since < listed and silent:
                return []
            if silent == "hole" and since < now - 60_000 * step:  # three lost bars, then years of nothing
                t = now - 60_000 * step
                return [[t + k * step, 1, 2, 0.5, 1.5, 9] for k in range(3)]
            if silent == "hole" and since < listed - limit * step:
                return []
            first = max(since, listed)
            first += -first % step
            return [[t, 1, 2, 0.5, 1.5, 9] for t in range(first, min(now, first + limit * step), step)]
    import threading
    monkeypatch.setitem(connectors._exchanges, "fake", (Venue(), threading.Lock()))
    monkeypatch.setattr(connectors, "exchange", lambda v: connectors._exchanges[v])
    seen = []
    token = common.tell.set(seen.append)
    df = connectors.crypto("fake:BTC/USD", "1h", 200_000)
    common.tell.reset(token)
    assert 29_600 <= len(df) <= 30_000 and data.quality(df)["gaps"] == 0 and len(calls) < 90
    assert seen == sorted(seen) and 0.9 < seen[-1] <= 1


# ---------------------------------------------------------------- order flow

def test_order_flow_waits_for_a_futures_feed(web, bars, monkeypatch):
    def locked():
        return {i["name"] for i in web.get("/api/indicators").json() if i["locked"]}
    assert "CVD" in locked() and "RSI" not in locked()
    for path, body in (("/api/backtest", {"dataset": "d", "spec": FLOW}), ("/api/report", {"dataset": "d", "spec": FLOW}), ("/api/jobs/optimize", {"dataset": "d", "spec": FLOW}),
                       ("/api/indicators/compute", {"dataset": "d", "name": "CVD"}), ("/api/sheets/CVD", {"dataset": "d", "name": "CVD"}),
                       ("/api/recipe", {"items": [{"name": "CVDROLL"}]}), ("/api/paper", {"spec": FLOW, "connector": "yahoo", "symbol": "X", "tf": "1h"})):
        r = web.post(path, json=body)
        assert r.status_code == 400 and "futures feed" in r.json()["detail"], path
    monkeypatch.setenv("DATABENTO_API_KEY", "fake")
    assert not locked() and web.post("/api/backtest", json={"dataset": "d", "spec": FLOW}).status_code == 200


def test_a_futures_series_opens_order_flow_too(web, bars):
    data.save("ib_FUT-NQ-CME_1h", bars)
    assert common.futures_ready()


# ---------------------------------------------------------------- optimiser

def test_overfitting_probability():
    rng = np.random.default_rng(0)
    def blocks(x):
        return [np.array([[p.sum() for p in np.array_split(r, 10)], [(p**2).sum() for p in np.array_split(r, 10)]]) for r in x]
    noise = [overfitting(blocks(rng.normal(size=(60, 2000)))) for _ in range(12)]
    assert 0.35 < np.mean(noise) < 0.75  # no setting is better than another
    good = rng.normal(size=(60, 2000))
    good[7] += 0.25
    assert overfitting(blocks(good)) < 0.05
    assert overfitting([]) is None


def test_luck_grows_with_trials():
    x = np.random.default_rng(1).normal(0, 0.02, 500)
    assert 0 < luck_sharpe(x, 20) < luck_sharpe(x, 500) < 0.08 and luck_sharpe(x[:1], 1) == 0


def test_optimiser_tells_its_search(bars):
    s, seen = library()[20], []
    a = optimize(s, Cache(bars), "random", 40, min_trades=5, tell=lambda n, **k: seen.append({"n": n, **k}), relief=True)
    b = optimize(s, Cache(bars), "random", 40, min_trades=5)
    assert a["spec"] == b["spec"]  # watching changes nothing
    points = [x["point"] for x in seen if x.get("point")]
    assert len(points) == a["distinct"] and all(-0.001 <= u <= 1.001 for p in points for u in p[1:])
    lines = [x["path"]["n"] for x in seen if x.get("path")]
    assert lines[0] == 0 and lines == sorted(set(lines))
    g = a["relief"]
    assert g["grid"][g["at"][0]][g["at"][1]] == pytest.approx(a["train_sharpe"], rel=0.05)
    assert a["time"][a["split"]] == int(bars["timestamp"].iloc[int(len(bars) * 0.7)].timestamp())
    assert a["after"]["test"]["sharpe"] == pytest.approx(a["test_sharpe"], rel=0.02)
    assert [x["before"] for x in a["settings"]] == [setting_value(s, p.paths[0]) for p in tunables(s)]
    assert all(0 <= x["weight"] <= 1 for x in a["settings"])


def test_optimiser_route(web):
    s = library()[20]
    t = web.post("/api/tunables", json={"dataset": "d", "spec": s}).json()
    assert t and all(x["low"] <= x["value"] <= x["high"] for x in t if not x["label"].endswith("atr"))
    j = done(web, web.post("/api/jobs/optimize", json={"dataset": "d", "spec": s, "budget": 20, "min_trades": 5, "unseen": 0.4, "engine": "random"}))
    assert j["state"] == "done" and len(j["points"]) == j["result"]["distinct"] and [x["kind"] for x in j["log"]][0] == "search" and j["log"][-1]["kind"] == "verdict"
    assert j["result"]["split_bar"] == 1800


# ---------------------------------------------------------------- size of positions, markets that move together

def test_kelly_on_a_known_game(monkeypatch):
    """A coin that pays 1 for 1 and wins 60% of the time: Kelly is 20% of the capital."""
    from openterminal import robust
    x = np.r_[np.full(600, 0.01), np.full(400, -0.01)]
    monkeypatch.setattr(robust, "shares", lambda r: x)
    out = robust.sizing(None)
    assert out["marks"]["kelly"]["scale"] == pytest.approx(20, rel=0.01)  # 20 times a bet of 1%
    assert out["marks"]["half"]["growth"] < out["marks"]["kelly"]["growth"] and out["marks"]["half"]["drawdown"] > out["marks"]["kelly"]["drawdown"]
    monkeypatch.setattr(robust, "shares", lambda r: -x)
    assert robust.sizing(None)["marks"]["kelly"]["scale"] == 0


def test_markets_are_grouped_by_asset(web, bars):
    from openterminal import correlation
    for name, want in (("crypto_coinbase-BTC-USD_1h", "btc"), ("crypto_hyperliquid-BTC-USDC-USDC_1h", "btc"), ("crypto_binance-ETH-BTC_1h", "ethbtc"), ("yahoo_ES=F_1h", "sp500"),
                       ("yahoo_SPY_1d", "sp500"),
                       ("lse_futures-SP500_1h", "sp500"), ("yahoo_NQ=F_5m", "nasdaq"), ("yahoo_EURUSD=X_15m", "eurusd"), ("yahoo_GC=F_1h", "gold")):
        assert correlation.underlying(name)[0] == want, name
    rng = np.random.default_rng(1)

    def move(k):
        ret = np.diff(np.log(bars["close"]), prepend=np.log(bars["close"].iloc[0]))
        p = 100 * np.exp(np.cumsum(ret * k + rng.normal(0, ret.std() * 0.5, len(ret))))
        return bars.assign(open=p, high=p * 1.001, low=p * 0.999, close=p)
    twin = bars.assign(**{c: bars[c] * 1.0004 for c in ("open", "high", "low", "close")})
    for name, df in (("crypto_coinbase-BTC-USD_1h", bars), ("crypto_kraken-BTC-USD_1h", twin.tail(2000)), ("yahoo_ES=F_1h", move(1)), ("yahoo_GC=F_1h", move(-1)), ("yahoo_CL=F_1h", bars.tail(200))):
        data.save(name, df)
    r = web.post("/api/correlation", json={"names": ["crypto_coinbase-BTC-USD_1h", "crypto_kraken-BTC-USD_1h", "yahoo_ES=F_1h", "yahoo_GC=F_1h", "yahoo_CL=F_1h"]}).json()
    assert sorted(r["labels"]) == ["Bitcoin", "Or", "S&P 500"] and r["short"] == ["Pétrole WTI"]
    assert {p["a"] for p in r["pairs"]} | {p["b"] for p in r["pairs"]} == set(r["labels"]) and len(r["pairs"]) == 3
    a, b = (r["labels"].index(x) for x in ("Bitcoin", "S&P 500"))
    assert r["matrix"][a][b] > 0.6 and r["matrix"][a][r["labels"].index("Or")] < -0.6
    assert 1 < r["bets"] < 2.5
    assert r["stress"][a][a] == 1 and r["stress"][a][b] > 0.2 > r["stress"][a][r["labels"].index("Or")]
    check = r["checks"][0]
    assert check["correlation"] == pytest.approx(1) and check["gap"] == pytest.approx(0, abs=1e-9) and check["same_price"]
    assert web.post("/api/sizing", json={"dataset": "crypto_coinbase-BTC-USD_1h", "spec": library()[20]}).status_code == 200


def test_number_of_bets():
    from openterminal import correlation
    assert correlation.bets(np.eye(4)) == pytest.approx(4) and correlation.bets(np.ones((4, 4))) == pytest.approx(1)


def test_origin_of_older_files(bars):
    for name, want in (("crypto_coinbase-BTC-USD_1h", "coinbase:BTC/USD"), ("yahoo_GC=F_1h", "GC=F"), ("crypto_x-A-B-C_1h", None), ("myfile", None)):
        data.save(name, bars)
        assert (connectors.origin(name) or {}).get("symbol") == want
