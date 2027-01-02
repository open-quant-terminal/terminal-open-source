"""Formulas, longer timeframes, groups, exits, hours and limits."""
import numpy as np
import pandas as pd
import pytest

from openterminal import rules
from openterminal.connectors import demo
from openterminal.engine import Account, Costs, backtest
from openterminal.indicators import Cache
from openterminal.optimize import apply, setting_value, tunables
from openterminal.strategy import cond, ind, run, signals, spec_id, validate

FREE = Costs(0, 0, 0)
BASE = {"name": "x", "family": "x", "long": [cond("close", ">", ind("SMA", timeperiod=20))], "short": [], "sl_atr": 2, "tp_atr": 0, "atr": 14}
RICH = {**BASE, "long": [
    {"any": [cond({"price": "close", "tf": "4h"}, ">", {"ind": "EMA", "p": {"timeperiod": 20}, "tf": "4h"}), {"not": cond("hl2", "<", 50)}]},
    cond({"calc": "div", "x": [{"calc": "sub", "x": ["close", {"calc": "lowest", "x": ["low"], "n": 20}]}, {"calc": "stdev", "x": ["close"], "n": 20}]}, ">=", 1),
    {"all": [cond({"calc": "since", "when": [cond("close", "cross_up", ind("SMA", timeperiod=10))]}, "<", 12)], "within": 3}],
    "short": [cond({"calc": "value", "when": [cond(ind("RSI"), ">", 60)], "x": ["high"]}, "<", "close"), cond({"calc": "count", "when": [cond("close", "<", "open")], "n": 5}, ">", 2),
              cond({"calc": "if", "when": [cond("close", ">", "open")], "x": [1, {"calc": "rank", "x": ["close"], "n": 30}]}, "!=", 1)],
    "sl_atr": 0, "exits": {"stop": {"kind": "level", "long": {"calc": "lowest", "x": ["low"], "n": 10}, "short": {"calc": "highest", "x": ["high"], "n": 10}},
                           "target": {"kind": "r", "v": 3}, "trail": {"kind": "r", "v": 1, "start": 1}, "partials": [{"kind": "r", "v": 1, "share": .5}],
                           "breakeven": {"kind": "r", "v": .8}, "bars": 40},
    "hours": {"from": "08:00", "to": "20:00", "zone": "Europe/Paris", "days": [0, 1, 2, 3, 4], "flat": True}, "limits": {"day": 3, "wait": 2}}


def bars_of(rows, freq="1h", start="2025-01-06"):
    return pd.DataFrame([(t, *r, 1.0) for t, r in zip(pd.date_range(start, periods=len(rows), freq=freq, tz="UTC"), rows, strict=True)],
                        columns=["timestamp", "open", "high", "low", "close", "volume"])


@pytest.mark.parametrize("tf", ["15m", "1h"])
def test_nothing_reads_the_future(tf):
    """Cut anywhere, the past gives the same decisions: longer timeframes, levels and hours included."""
    df = demo("RULES", tf, 3000)
    whole = signals(RICH, Cache(df))
    assert (np.abs(whole[0]) == 2).sum() > 10
    for n in (777, 1500, 2203):
        for a, b in zip(whole, signals(RICH, Cache(df.iloc[:n].reset_index(drop=True))), strict=True):
            np.testing.assert_allclose(a[:n], b, rtol=1e-9)
    assert len(run(RICH, Cache(df)).trades) > 10


def test_a_longer_bar_is_read_once_closed():
    df = bars_of([(i, i + 1, i - 1, i + .5) for i in range(10, 34)], start="2025-01-06 00:00")
    v = rules.value({"price": "close", "tf": "4h"}, Cache(df))
    assert np.isnan(v[:3]).all() and v[3] == 13.5 and (v[3:7] == 13.5).all() and v[7] == 17.5  # the bar of 03:00 closes at 04:00, with the first 4h bar
    assert rules.value({"price": "high", "tf": "4h", "lag": 1}, Cache(df))[7] == 14
    with pytest.raises(ValueError, match="longer"):
        rules.value({"price": "close", "tf": "15m"}, Cache(df))


def test_sunday_evening_belongs_to_monday():
    t = pd.date_range("2025-01-02", "2025-01-09", freq="1h", tz="UTC", inclusive="left")
    t = t[~((t.day_of_week == 5) | (t.day_of_week == 6) & (t.hour < 22))]
    df = pd.DataFrame({"timestamp": t, **{k: 1.0 for k in ("open", "high", "low", "close", "volume")}})
    days = rules.longer(df, "1d")[0]
    assert 6 not in days["timestamp"].dt.day_of_week.tolist() and days.loc[days["timestamp"] == "2025-01-06", "volume"].iloc[0] == 26
    assert rules.longer(df, "1w")[0]["volume"].tolist() == [48, 74]


def test_formulas_match_pandas(cache):
    c = cache.df["close"]
    def v(k, n=None, x="close", **more): return rules.value({"calc": k, "x": [x], **({"n": n} if n else {}), **more}, cache)  # noqa: E704
    for k, want in {"sma": c.rolling(20).mean(), "highest": c.rolling(20).max(), "stdev": c.rolling(20).std(ddof=0), "change": c.diff(20), "sum": c.rolling(20).sum(),
                    "wma": c.rolling(20).apply(lambda y: np.average(y, weights=range(1, 21)), raw=True)}.items():
        np.testing.assert_allclose(v(k, 20), want, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(v("sma", 20), cache.get("SMA", {"timeperiod": 20})[0], rtol=1e-8)
    np.testing.assert_allclose(v("rma", 14)[500:], c.ewm(alpha=1 / 14, adjust=False).mean()[500:], rtol=1e-6)
    np.testing.assert_allclose(v("sma", 20, lag=3)[30:], c.rolling(20).mean().shift(3)[30:], rtol=1e-8)
    assert np.isnan(rules.value({"calc": "div", "x": ["close", 0]}, cache)).all()


def test_unknown_is_never_true():
    cache = Cache(demo("UNKNOWN", "1h", 60))
    late = cond("close", ">", ind("SMA", timeperiod=50))
    assert not rules.holds({"not": late}, cache)[0][:49].any()
    assert rules.holds({"any": [late, cond("close", ">", 0)]}, cache)[0].all()
    assert not rules.holds({"not": {"all": [late, cond("close", ">", 0)]}}, cache)[0][:49].any()


def go(rows, want, exits, sl=0., **more):
    spec, df = {**BASE, "sl_atr": 0, "exits": exits, **more}, bars_of(rows)
    t = np.array(want)
    s, g, m = rules.distances(spec, Cache(df), t, np.full(len(t), sl), np.zeros(len(t)))
    return backtest(df, t, s, g, m, FREE, Account(cash=1000, risk=.1, max_leverage=100)).trades_table()


def test_trailing_stop_by_hand():
    """Bought at 100, stop 5 points behind the best price: 110 seen, so 105, hit on the next bar and not on the one that made the high."""
    r = go([(100, 100, 100, 100), (100, 110, 99, 109), (109, 109, 104, 104), (104, 104, 104, 104)], [2, 1, 1, 1], {"trail": {"kind": "points", "v": 5}})
    assert r[0]["exit"] == 105 and r[0]["reason"] == "trail" and r[0]["size"] == 20
    r = go([(100, 100, 100, 100), (100, 103, 99, 102), (102, 102, 96, 97), (97, 97, 97, 97)], [2, 1, 1, 1], {"stop": {"kind": "points", "v": 8}, "trail": {"kind": "points", "v": 2, "start": 4}})
    assert r[0]["reason"] == "end"  # never 4 points ahead: the stop stays at 92


def test_partials_and_breakeven_by_hand():
    rows = [(100, 100, 100, 100), (100, 106, 99, 105), (105, 105, 99, 100), (100, 100, 100, 100)]
    r = go(rows, [2, 1, 1, 1], {"stop": {"kind": "points", "v": 5}, "partials": [{"kind": "r", "v": 1, "share": .5}], "breakeven": {"kind": "r", "v": 1}})
    assert len(r) == 1 and r[0]["size"] == 20 and r[0]["exit"] == pytest.approx(102.5) and r[0]["pnl"] == pytest.approx(50) and r[0]["reason"] == "trail"
    r = go([rows[0], (100, 106, 94, 100), *rows[2:]], [2, 1, 1, 1], {"stop": {"kind": "points", "v": 5}, "partials": [{"kind": "r", "v": 1, "share": .5}]})
    assert r[0]["pnl"] == -100  # both in one bar: the stop comes first, on the whole position


def test_a_stop_that_follows_a_level():
    """Lows of 96, 99, 101, 98: the stop goes 96, 99, 101, and a lower low never brings it back."""
    rows = [(100, 101, 96, 100), (100, 104, 99, 103), (103, 106, 101, 105), (105, 105, 98, 99), (99, 99, 99, 99)]
    stop = {"kind": "level", "long": "low"}
    r = go(rows, [2, 1, 1, 1, 1], {"stop": {**stop, "follow": True}})
    assert r[0]["exit"] == 101 and r[0]["reason"] == "trail" and r[0]["size"] == 25
    assert go(rows, [2, 1, 1, 1, 1], {"stop": stop})[0]["reason"] == "end"
    assert rules.moving({"exits": {"stop": {**stop, "follow": True}}}) and not rules.moving({"exits": {"stop": stop}})
    with pytest.raises(ValueError, match="unknown fields"):
        rules.Check().exits({"target": {**stop, "follow": True}}, True)


def test_level_stop_and_percent_target():
    rows = [(100, 101, 96, 100), (100, 104, 99, 103), (103, 103, 95, 97), (97, 97, 97, 97)]
    r = go(rows, [2, 1, 1, 1], {"stop": {"kind": "level", "long": "low"}, "target": {"kind": "percent", "v": 10}})
    assert r[0]["exit"] == 96 and r[0]["size"] == 25
    assert go(rows, [2, 1, 1, 1], {"stop": {"kind": "level", "long": {"calc": "add", "x": ["close", 1]}}}) == []  # a stop above the price: no trade
    assert go(rows, [-2, -1, -1, -1], {"stop": {"kind": "level", "long": "low"}}) == []  # no level was given for a sale


def test_bars_wait_and_trades_per_day():
    flat = [(100, 100, 100, 100)] * 30
    r = go(flat, [2] * 30, {"bars": 3}, limits={"day": 2})
    assert [(t["entry_time"][11:13], t["exit_time"][11:13], t["reason"]) for t in r[:2]] == [("01", "04", "time"), ("04", "07", "time")]
    assert [t["entry_time"][:10] for t in r] == ["2025-01-06"] * 2 + ["2025-01-07"] * 2
    r = go(flat, [2] * 30, {"bars": 3}, limits={"wait": 5})
    assert [t["entry_time"][11:13] for t in r[:2]] == ["01", "09"]


def test_hours_by_hand():
    """New York from 9:30 to 16:00, winter and summer, out at the close of the last bar."""
    for day, first in (("2025-01-06", "14:30"), ("2025-07-07", "13:30")):
        df = pd.concat([demo("H", "15m", 200)]).assign(timestamp=pd.date_range(day, periods=200, freq="15min", tz="UTC"))
        spec = {**BASE, "long": [cond("close", ">", 0)], "sl_atr": 0, "hours": {"from": "09:30", "to": "16:00", "zone": "America/New_York", "flat": True}}
        r = run(spec, Cache(df), FREE).trades_table()
        assert len(r) == 2 and all(t["reason"] == "time" for t in r)
        assert pd.Timestamp(r[0]["entry_time"]) == pd.Timestamp(f"{day} {first}", tz="UTC") + pd.Timedelta(minutes=15)  # decided at the close of the first bar
        assert pd.Timestamp(r[0]["exit_time"]).tz_convert("America/New_York").strftime("%H:%M") == "15:45"
        assert r[0]["exit"] == df.set_index("timestamp")["close"][pd.Timestamp(r[0]["exit_time"])]
    night = {"from": "22:00", "to": "02:00", "days": [4]}
    t = pd.Series(pd.date_range("2025-01-06", periods=24 * 7, freq="1h", tz="UTC"))
    assert t[rules.opening(night, t)[0]].dt.strftime("%a%H").tolist() == ["Fri22", "Fri23", "Sat00", "Sat01"]
    with pytest.raises(ValueError, match="one day"):
        rules.opening(night, pd.Series(pd.date_range("2025", periods=5, freq="1D", tz="UTC")))


@pytest.mark.parametrize("bad", [
    {"long": [{"any": []}]}, {"long": [{"a": "close", "op": "~", "b": 1}]}, {"long": [cond({"calc": "eval", "x": ["close"]}, ">", 1)]}, {"long": [cond({"ind": "RSI", "tf": "7m"}, ">", 1)]},
    {"long": [cond({"calc": "sma", "x": ["close"], "n": -3}, ">", 1)]}, {"long": [cond({"price": "close", "lag": -1}, ">", 1)]}, {"long": [cond({"calc": "add", "x": ["close"]}, ">", 1)]},
    {"exits": {"stop": {"kind": "points", "v": 5}}}, {"exits": {"trail": {"kind": "points", "v": 0}}}, {"exits": {"partials": [{"kind": "r", "v": 1, "share": .6}] * 2}}, {"exits": {"x": 1}},
    {"sl_atr": 0, "exits": {"target": {"kind": "r", "v": 2}}}, {"hours": {"from": "9h", "to": "16:00"}}, {"hours": {"from": "09:00", "to": "16:00", "zone": "Mars"}}, {"limits": {"day": 0}},
    {"long": [cond(float("nan"), ">", 1)]}, {"long": [cond("close", ">", ["x"])]}])
def test_refused(bad):
    with pytest.raises(ValueError):
        validate({**BASE, **bad})


def test_too_deep_is_refused():
    x = "close"
    for _ in range(40):
        x = {"calc": "abs", "x": [x]}
    with pytest.raises(ValueError, match="too long"):
        validate({**BASE, "long": [cond(x, ">", 1)]})


def test_old_strategies_keep_their_number_and_all_settings_are_found():
    assert spec_id(BASE) == spec_id({**BASE, "exits": {}, "hours": {}, "limits": {}}) != spec_id(RICH)
    found = {p.label: p for p in tunables(RICH)}
    assert {"EMA timeperiod (20)", "SMA timeperiod (10)", "RSI timeperiod (14)"} <= set(found)
    p = found["RSI timeperiod (14)"]
    assert setting_value(RICH, p.paths[0]) == 14 and setting_value(apply(RICH, [p], [9]), p.paths[0]) == 9
    assert {x["ind"] for x in rules.indicators(RICH)} == {"EMA", "SMA", "RSI"} and rules.has_stop(RICH) and rules.rich(RICH) == ["exits", "hours", "limits", "tf"]
