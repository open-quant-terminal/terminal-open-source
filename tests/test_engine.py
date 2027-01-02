import numpy as np
import pandas as pd
import pytest

from openterminal.engine import Account, Costs, backtest

from .conftest import make_bars

FREE = Costs(0, 0, 0)
FLAT = (100, 101, 99, 100)


def go(rows, target, sl=0.0, tp=0.0, costs=FREE, **acc):
    n = len(rows)
    return backtest(make_bars(rows), np.array(target), np.full(n, float(sl)), np.full(n, float(tp)), None, costs, Account(cash=1000, **acc))


def test_executes_at_next_open():
    r = go([FLAT, (102, 105, 101, 104), (106, 107, 105, 106), FLAT], [1, 0, 0, 0])
    t = r.trades[0]
    assert (t[0], t[1], t[3], t[4]) == (1, 2, 102, 106)
    assert r.equity[-1] == pytest.approx(1000 * 106 / 102)


def test_last_signal_cannot_trade():
    assert len(go([FLAT] * 4, [0, 0, 0, 1]).trades) == 0


def test_stop_before_target_in_same_bar():
    r = go([FLAT, (100, 120, 80, 100), FLAT], [1, 1, 1], sl=5, tp=5)
    assert r.trades[0][4] == 95 and r.trades[0][7] == 1
    assert r.trades[0][6] == pytest.approx(-10)  # exactly 1% of 1000


def test_gap_through_stop_fills_at_open():
    r = go([FLAT, FLAT, (90, 91, 89, 90), FLAT], [1, 1, 1, 1], sl=5)
    assert r.trades[0][4] == 90
    s = go([FLAT, FLAT, (110, 111, 109, 110), FLAT], [-1] * 4, sl=5)
    assert s.trades[0][4] == 110


def test_no_reentry_on_same_signal_after_stop():
    rows = [FLAT, (100, 100, 90, 95)] + [FLAT] * 4
    assert len(go(rows, [1] * 6, sl=5).trades) == 1
    assert len(go(rows, [1, 1, 0, 1, 1, 1], sl=5).trades) == 2


def test_flat_signal_closes_position():
    r = go([FLAT] * 5, [1, 1, 0, 0, 0])
    assert r.trades[0][1] == 3 and r.trades[0][7] == 0


def test_costs_paid_on_both_fills():
    r = go([(100, 100, 100, 100)] * 4, [1, 0, 0, 0], costs=Costs(10, 5, 10))
    buy, sell = 100 * 1.001, 100 * 0.999
    size = 1000 / buy
    assert r.equity[-1] == pytest.approx(1000 + (sell - buy) * size - (buy + sell) * size * 0.001)


def test_trades_sum_to_equity(bars):
    rng = np.random.default_rng(1)
    target = np.repeat(rng.integers(-1, 2, 300), 10)
    r = backtest(bars, target, np.full(3000, 1.0), np.full(3000, 1.5))
    assert len(r.trades) > 50
    assert r.trades[:, 6].sum() == pytest.approx(r.equity[-1] - r.equity[0])


def test_short_is_mirror_of_long():
    up = [FLAT, FLAT, (100, 104, 100, 103), FLAT]
    down = [FLAT, FLAT, (100, 100, 96, 97), FLAT]
    assert go(up, [1] * 4, 2, 3).trades[0][6] == pytest.approx(go(down, [-1] * 4, 2, 3).trades[0][6])


def test_short_can_be_forbidden():
    assert len(go([FLAT] * 5, [-1] * 5, allow_short=False).trades) == 0


def test_unknown_stop_means_no_trade():
    assert len(go([FLAT] * 5, [1] * 5, sl=np.nan).trades) == 0


def test_ruin_stops_everything():
    rows = [FLAT, FLAT, (100, 100, 60, 60), (60, 200, 60, 200), FLAT, FLAT]
    r = go(rows, [1] * 6, allocation=5.0)
    assert r.equity[-1] <= 0 and len(r.trades) == 1
    assert r.trades[:, 6].sum() == pytest.approx(r.equity[2] - 1000)


def test_future_does_not_change_the_past(bars):
    target = np.repeat(np.random.default_rng(2).integers(-1, 2, 300), 10)
    full = backtest(bars, target)
    cut = backtest(bars.iloc[:2000], target[:2000])
    assert np.allclose(full.equity[:1999], cut.equity[:1999])


@pytest.mark.parametrize("side", [1, -1])
def test_pure_luck_earns_nothing(side):
    """On prices drawn at random, a target 1.5 times further than the stop is reached first 40% of the time, never more."""
    rng, hits, gains = np.random.default_rng(3), [], []
    for _ in range(8):
        x = 100 * np.exp(np.r_[0, np.cumsum(rng.normal(-5e-7, .001, 120_000))])
        inside = x[:-1].reshape(3000, 40)
        close = x[40::40]
        bars = pd.DataFrame({"timestamp": pd.date_range("2020", periods=3000, freq="1h", tz="UTC"), "open": x[:-1:40], "high": np.maximum(inside.max(1), close),
                             "low": np.minimum(inside.min(1), close), "close": close, "volume": 1.0})
        room = close * 0.004
        t = backtest(bars, np.full(3000, 2 * side), room, room * 1.5, None, Costs(0, 0, 0)).trades
        t = t[(t[:, 7] == 1) | (t[:, 7] == 2)]
        hits += list(t[:, 7] == 2)
        gains += list((t[:, 4] - t[:, 3]) * side / (t[:, 3] * 0.004))
    assert abs(np.mean(hits) - 0.4) < 0.015
    assert abs(np.mean(gains)) < 0.04


def test_an_emptied_account_loses_all_and_never_looks_good():
    n = 400
    r = np.where(np.arange(n) % 2, .04, -.02)
    r[300] = -.97
    c = 100 * np.cumprod(1 + r)
    o = np.r_[100, c[:-1]]
    df = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC"), "open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c, "volume": 1.})
    x = backtest(df, np.ones(n, int), costs=Costs(2, 1, 1), account=Account(allocation=10, max_leverage=10))
    m = x.metrics
    assert m["total_return"] == pytest.approx(-1) and m["max_drawdown"] == pytest.approx(-1) and m["sharpe"] < 0 and m["sortino"] < 0
    assert x.equity[-1] - x.equity[0] == pytest.approx(x.trades[:, 6].sum()) and len(x.trades) == 1
    from openterminal.optimize import slice_sharpe
    dead = int(np.argmax(x.equity <= 0))
    assert slice_sharpe(x, 0, dead)[0] > 0 > slice_sharpe(x, 0, n)[0]  # nothing of the fall is known before it


def test_time_in_the_market_counts_trades_closed_in_their_bar():
    n = 50
    df = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"), "open": 100., "high": 101., "low": 99., "close": 100., "volume": 1.})
    r = backtest(df, np.full(n, 2), np.full(n, .5), np.full(n, .5), None, Costs(0, 0, 0))
    assert len(r.trades) == n - 1 and r.metrics["exposure"] == pytest.approx(1 - 1 / n)
