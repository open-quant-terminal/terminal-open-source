"""The report on a long series: same figures as trade by trade, and the latest trades listed."""
import numpy as np

from openterminal import connectors, introspect
from openterminal.engine import backtest
from openterminal.report import full
from openterminal.strategy import Cache

CROSS = {"name": "x", "sl_atr": 0.0, "tp_atr": 0.0, "atr": 14,
         **{side: [{"a": {"ind": "SMA", "p": {"timeperiod": 2}}, "op": op, "b": {"ind": "SMA", "p": {"timeperiod": 3}}}] for side, op in (("long", ">"), ("short", "<"))}}


def test_every_excursion_at_once_is_the_same_as_one_by_one():
    df = connectors.demo("DEMO", "1h", 3000)
    r = backtest(df, np.sign(np.sin(np.arange(len(df)) / 7)))
    cache = Cache(df)
    assert len(r.trades) > 50 and {-1.0, 1.0} <= set(r.trades[:, 2])
    np.testing.assert_array_equal(introspect.excursions_all(cache, r.trades), np.array([introspect.excursions(cache, t) for t in r.trades]))


def test_no_trade():
    assert introspect.excursions_all(Cache(connectors.demo("DEMO", "1h", 50)), np.empty((0, 8))).shape == (0, 2)


def test_the_latest_trades_are_listed():
    cache = Cache(connectors.demo("DEMO", "1h", 80_000))
    r = full(CROSS, cache)
    assert r["trades_total"] > 20_000 and len(r["trades"]) == 20_000
    assert r["trades"][-1]["k"] == r["trades_total"] - 1 and r["trades"][0]["k"] == r["trades_total"] - 20_000
    assert all(a["exit_time"] <= b["entry_time"] for a, b in zip(r["trades"][:-1], r["trades"][1:], strict=True))
    assert r["trades"][-1]["entry_time"] >= r["start"] and r["trades"][-1]["exit_time"] <= r["end"]
