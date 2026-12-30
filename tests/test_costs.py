"""Costs of each market, nights, and the raw curve beside the net one."""
import numpy as np
import pandas as pd
import pytest

from openterminal import costs as costing
from openterminal import report
from openterminal.api import Money
from openterminal.connectors import demo
from openterminal.engine import Account, Costs, backtest, paid
from openterminal.indicators import Cache
from openterminal.strategy import library


def bars(days, price=100.0):
    t = pd.to_datetime([f"2024-01-{d:02d}" for d in days], utc=True)
    return pd.DataFrame({"timestamp": t, **dict.fromkeys(("open", "high", "low", "close"), price), "volume": 1.0})


@pytest.mark.parametrize("side", [1, -1])
def test_nights_are_paid_weekend_included(side):
    df = bars([4, 5, 8, 9])  # Thursday, Friday, Monday, Tuesday: bought on Friday, closed on Tuesday
    r = backtest(df, np.full(4, side), costs=Costs(0, 0, 0, 36.5), account=Account(cash=1000))
    assert r.equity[-1] == pytest.approx(1000 - 1000 * 0.001 * 4)
    assert r.trades[0][6] == pytest.approx(-4)
    assert paid(r.trades, Costs(0, 0, 0, 36.5))["financing"].sum() == pytest.approx(4)


def test_no_night_inside_a_day():
    df = bars([4, 4, 4, 4])
    df["timestamp"] += pd.to_timedelta(range(4), unit="h")
    assert backtest(df, np.ones(4), costs=Costs(0, 0, 0, 50)).equity[-1] == 10_000


def kind(connector, symbol, price):
    return costing.for_feed(connector, symbol, "1h", price)


def test_each_market_has_its_own_costs():
    nq, eur, btc, perp = kind("yahoo", "NQ=F", 25_000), kind("dukascopy", "EURUSD", 1.1), kind("crypto", "binance:BTC/USDT", 90_000), kind("crypto", "bybit:BTC/USDT:USDT", 90_000)
    assert nq.spread_bps == pytest.approx(0.1) and nq.commission_bps == pytest.approx(3 / 500_000 * 1e4, abs=1e-3) and nq.financing == 0
    assert eur.financing == costing.FOREX_NIGHTS and eur.commission_bps < 1
    assert btc.commission_bps == 10 and perp.commission_bps == 5.5 and btc.financing == perp.financing == 0
    assert kind("dukascopy", "USATECHIDXUSD", 25_000).financing == costing.CFD_NIGHTS
    assert kind("yahoo", "AAPL", 250).financing == 0


@pytest.mark.parametrize("asset", [*costing.library.ASSETS, "unknown", None])
@pytest.mark.parametrize("instrument", list(costing.library.INSTRUMENTS))
def test_never_free_nor_absurd(asset, instrument):
    for price in (0.0, 0.5, 100.0, 50_000.0):
        c, text = costing.estimate({"connector": None, "symbol": "X", "tf": "1h", "asset": asset, "instrument": instrument}, price)
        assert not c.free() and text
        assert min(c.spread_bps, c.slippage_bps, c.commission_bps, c.financing) >= 0


def test_own_costs_win_unless_auto(monkeypatch):
    monkeypatch.setattr(costing, "suggest", lambda d: (Costs(9, 9, 9, 9), ""))
    assert Money(spread_bps=4).split("x")["costs"] == Costs(4, 1, 1)
    assert Money(spread_bps=4, auto=True).split("x")["costs"] == Costs(9, 9, 9, 9)
    assert Money(auto=True).split()["costs"] == Costs()


def test_raw_curve_and_bill():
    cache, spec = Cache(demo("RAW", "1h", 3000)), library()[0]
    c = Costs(2, 1, 1, 3)
    r = report.full(spec, cache, c, unseen=0.3)
    none = report.full(spec, cache, Costs(0, 0, 0), unseen=0.3)
    assert r["raw"]["metrics"]["net_profit"] == none["metrics"]["net_profit"]
    assert len(r["raw"]["equity"]) == len(r["equity"]) == len(r["time"])
    assert max(r["time"]) < r["split"]["at"]  # the raw curve stops at the seal too
    assert sum(r["bill"].values()) == pytest.approx(r["fees"]) and min(r["bill"].values()) >= 0 and none["fees"] == 0
    assert sum(t["pnl"] for t in r["trades"]) == pytest.approx(r["metrics"]["net_profit"])


def test_live_session_keeps_the_costs_of_its_market(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENTERMINAL_HOME", str(tmp_path))
    from openterminal import paper
    monkeypatch.setattr(paper, "_opening", lambda *a: demo("LIVE", "1h", 400))
    auto, own = (paper.start(library()[0], "crypto", "binance:BTC/USDT", "1h", Money(auto=a, commission_bps=3).model_dump()) for a in (True, False))
    kept = paper.sessions()
    assert kept[auto]["money"]["commission_bps"] == 10 and kept[own]["money"]["commission_bps"] == 3
