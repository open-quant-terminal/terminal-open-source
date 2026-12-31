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
    assert btc.commission_bps == 10 and perp.commission_bps == 5.5 and btc.carry == "borrow:5" and perp.carry == "perp"
    assert kind("dukascopy", "USATECHIDXUSD", 25_000).financing == costing.CFD_NIGHTS
    assert kind("yahoo", "AAPL", 250).carry == "borrow:0.5"
    assert kind("dukascopy", "BTCUSD", 90_000).financing == costing.CRYPTO_CFD_NIGHTS
    assert (eur.carry, kind("yahoo", "EURSGD=X", 1.4).carry, kind("dukascopy", "XAUUSD", 4000).carry, kind("dukascopy", "DEUIDXEUR", 24_000).carry) == ("fx:EUR:USD", "", "metal:USD", "cfd:EUR")


@pytest.mark.parametrize("connector, symbol, carry", [
    ("lse", "forex:EUR_USD", "fx:EUR:USD"), ("lse", "forex:XAU_USD", "metal:USD"), ("oanda", "XAU_USD", "metal:USD"), ("oanda", "NAS100_USD", "cfd:USD"), ("oanda", "BTC_USD", "hold:15"),
    ("dukascopy", "AAPLUSUSD", "cfd:USD"), ("dukascopy", "LIGHTCMDUSD", "cfd"), ("alpaca", "BTC/USD", "borrow:5"), ("hyperliquid", "xyz:NAS100", "perp"), ("tradovate", "NQZ6", ""),
    ("crypto", "bybit:SOL/USDT:USDT", "perp"), ("capital", "EURUSD", "fx:EUR:USD"), ("twelvedata", "SPX", "cfd:USD")])
def test_nights_of_each_market(connector, symbol, carry):
    assert kind(connector, symbol, 100.0).carry == carry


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


def held(first, last, side, carry, margin=0.0, step="1D", hour=0):
    """What a position of 1000 pays from the second bar to the last, at a price that does not move."""
    t = pd.date_range(f"{first} {hour:02d}:00", f"{last} {hour:02d}:00", freq=step, tz="UTC")
    df = pd.DataFrame({"timestamp": t, **dict.fromkeys(("open", "high", "low", "close"), 100.0), "volume": 1.0})
    c = Costs(0, 0, 0, margin, carry)
    r = backtest(df, np.full(len(t), side), costs=c, account=Account(cash=1000))
    assert paid(r.trades, c)["financing"].sum() == pytest.approx(1000 - r.equity[-1], abs=1e-9)
    assert r.trades[:, 6].sum() == pytest.approx(r.equity[-1] - 1000, abs=1e-9)
    return 1000 - r.equity[-1]


def test_forex_swap_by_hand():
    """June 2024: the dollar at 5.375%, the euro at 4.25%. A week holds seven nights."""
    year = 1000 / 100 / 365
    table = costing.nights.table()["rates"]
    usd, eur = ([v for d, v in table[k] if d <= "2024-06-20"][-1] for k in ("USD", "EUR"))
    assert (usd, eur) == (5.375, 4.25)
    assert held("2024-06-17", "2024-06-25", 1, "fx:EUR:USD") == pytest.approx(7 * (usd - eur) * year)
    assert held("2024-06-17", "2024-06-25", -1, "fx:EUR:USD") == pytest.approx(-7 * (usd - eur) * year)
    assert held("2024-06-17", "2024-06-25", 1, "fx:EUR:USD", 1.0) == pytest.approx(7 * (usd - eur + 1) * year)
    assert held("2024-06-17", "2024-06-25", -1, "fx:EUR:USD", 1.0) == pytest.approx(7 * (1 - usd + eur) * year)


def test_triple_night_and_time_of_the_day():
    year = 1000 / 100 / 365
    def one(day, carry):  # held around 21h UTC, which is 17h in New York in summer
        t = pd.date_range(f"2024-06-{day} 18:00", periods=6, freq="1h", tz="UTC")
        df = pd.DataFrame({"timestamp": t, **dict.fromkeys(("open", "high", "low", "close"), 100.0), "volume": 1.0})
        return (1000 - backtest(df, np.ones(6), costs=Costs(0, 0, 0, 3.65, carry), account=Account(cash=1000)).equity[-1]) / (3.65 * year)
    assert [round(one(d, "cfd")) for d in (17, 18, 19, 20, 21, 22)] == [1, 1, 1, 1, 3, 0]
    assert [round((one(d, "metal:USD") * 3.65) / (3.65 + 5.375)) for d in (17, 18, 19, 20, 21, 22)] == [1, 1, 3, 1, 1, 0]


def test_index_perpetual_and_loans_by_hand():
    year = 1000 / 100 / 365
    assert held("2024-06-17", "2024-06-25", 1, "cfd:USD", 3) == pytest.approx(7 * (3 + 5.375) * year)
    assert held("2024-06-17", "2024-06-25", -1, "cfd:USD", 3) == pytest.approx(7 * (3 - 5.375) * year)
    assert held("2024-06-17", "2024-06-25", 1, "perp") == pytest.approx(1000 * 0.0001 * 3 * 7)  # 0.01% three times a day
    assert held("2024-06-17", "2024-06-25", -1, "perp") == 0
    assert held("2024-06-17", "2024-06-25", -1, "borrow:5") == pytest.approx(7 * 5 * year) and held("2024-06-17", "2024-06-25", 1, "borrow:5") == 0
    assert [held("2024-06-17", "2024-06-25", side, "hold:15", 5) / (8 * year) for side in (1, -1)] == pytest.approx([20 * 7 / 8, 5 * 7 / 8])


def test_rates_are_those_of_the_day():
    """The past must not change when a bank decides something later."""
    from openterminal.nights import nightly, table
    t = pd.Series(pd.date_range("2022-01-03", "2023-12-29", freq="4h", tz="UTC"))
    all_ = table()["rates"]
    early = {k: [x for x in all_[k] if x[0] <= "2022-12-31"] for k in ("EUR", "USD")}
    a, b = nightly(t, 1, "fx:EUR:USD", all_), nightly(t, 1, "fx:EUR:USD", early)
    n = int((t < "2022-12-31").sum())
    np.testing.assert_array_equal(a[:, :n], b[:, :n])
    assert not np.array_equal(a, b)


def test_timeframe_does_not_change_the_swap():
    assert held("2024-06-03", "2024-06-29", 1, "fx:EUR:USD", 1, "1h") == pytest.approx(held("2024-06-03", "2024-06-29", 1, "fx:EUR:USD", 1, "1D"), rel=0.06)


def test_own_costs_can_keep_the_market_rate(monkeypatch):
    monkeypatch.setattr(costing, "suggest", lambda d: (Costs(9, 9, 9, 9, "fx:EUR:USD"), ""))
    assert Money(spread_bps=4, financing=2, rates=True).split("x")["costs"] == Costs(4, 1, 1, 2, "fx:EUR:USD")
    assert Money(spread_bps=4, financing=0).split("x")["costs"].carry == ""
