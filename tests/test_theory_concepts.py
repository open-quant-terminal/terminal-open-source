"""Price action, ICT, calendar, volume: each case is worked out by hand from the published rule, not from our own second formula."""
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from openterminal.display import describe
from openterminal.extra import trading_day
from openterminal.indicators import CATALOG, Cache
from openterminal.reference import compare
from openterminal.sheets import TEXT
from openterminal.stance import stance, strength

NY = ZoneInfo("America/New_York")


def candles(rows, start="2025-01-06", freq="1D"):
    o, h, low, c = np.array(rows, float).T
    return pd.DataFrame({"timestamp": pd.date_range(start, periods=len(rows), freq=freq, tz="UTC"), "open": o, "high": h, "low": low, "close": c, "volume": 1.0})


def market(start="2025-01-06", days=40, minutes=60, closed=True):
    """Hourly currencies: open from Sunday 17:00 to Friday 17:00 in New York, or a market that never closes."""
    t = pd.date_range(start, periods=days * 1440 // minutes, freq=f"{minutes}min", tz="UTC")
    if closed:
        t = t[(t.tz_convert(NY) + pd.Timedelta(hours=7)).day_of_week < 5]
    r = np.random.default_rng(2)
    c = 100 * np.exp(np.cumsum(r.normal(0, .002, len(t))))
    o = np.r_[100, c[:-1]]
    return pd.DataFrame({"timestamp": t, "open": o, "high": np.maximum(o, c) + r.random(len(t)) * .1, "low": np.minimum(o, c) - r.random(len(t)) * .1, "close": c,
                         "volume": r.integers(50, 900, len(t)).astype(float)})


# ---------------------------------------------------------------- a Sunday evening is not a day

@pytest.mark.parametrize("start", ["2025-01-06", "2025-07-07"])
def test_on_monday_the_day_before_is_friday(start):
    df = market(start)
    t, (high, low, close) = df["timestamp"], Cache(df).get("PREVDAY")
    friday = (t.dt.day_of_week == 4) & (t < t.iloc[0] + pd.Timedelta(days=5))
    evening_or_monday = ((t.dt.day_of_week == 6) | (t.dt.day_of_week == 0)) & (t > t[friday].max()) & (t < t[friday].max() + pd.Timedelta(days=4))
    assert (t[evening_or_monday].dt.day_of_week == 6).any()
    assert (high[evening_or_monday] == df["high"][friday].max()).all() and (low[evening_or_monday] == df["low"][friday].min()).all()
    assert (close[evening_or_monday] == df["close"][friday].iloc[-1]).all()


def test_the_week_opens_on_sunday_evening_and_a_market_without_weekend_keeps_its_sunday():
    df = market()
    t, (week,) = df["timestamp"], Cache(df).get("WEEKOPEN")
    first = int(np.flatnonzero(t.dt.day_of_week == 6)[0])
    assert (week[first:first + 24] == df["open"][first]).all()
    always = market(closed=False)
    assert (trading_day(always) == always["timestamp"].dt.floor("D")).all()


@pytest.mark.parametrize("name", ["PREVDAY", "PREVWEEK", "PIVOT", "VWAP", "WEEKVWAP", "CVD", "DAYPROFILE", "DAYCPR", "WEEKPIVOT", "DAYBIAS", "EIGHTYTWENTY", "ADRBANDS", "WEEKDAYDRIFT", "CCI_DAY"])
def test_both_formulas_agree_with_a_closed_weekend_and_nothing_reads_ahead(name):
    df = market(days=90)
    values, k = Cache(df).get(name), int(len(df) * .7)
    assert compare(name, df, dict(CATALOG[name].params), values)["ok"]
    for a, b in zip(values, Cache(df.iloc[:k]).get(name), strict=True):
        np.testing.assert_allclose(a[:k], b, rtol=1e-7, atol=1e-7)


# ---------------------------------------------------------------- ICT hours

@pytest.mark.parametrize("day", ["2025-01-15", "2025-07-16"])
def test_the_eight_macros_on_the_clock_of_new_york(day):
    t = pd.date_range(f"{day} 00:00", periods=1440, freq="1min", tz=NY)
    df = candles([(100, 101, 99, 100)] * 1440).assign(timestamp=t.tz_convert("UTC"))
    on = Cache(df).get("MACROTIME")[0].astype(int)
    edges = np.flatnonzero(np.diff(np.r_[0, on, 0]))
    got = [f"{a // 60}:{a % 60:02d}-{b // 60}:{b % 60:02d}" for a, b in edges.reshape(-1, 2)]
    assert got == ["2:33-3:00", "4:03-4:30", "8:50-9:10", "9:50-10:10", "10:50-11:10", "11:50-12:10", "13:10-13:40", "15:15-15:45"]


@pytest.mark.parametrize("hour,seen", [(3, -1), (4, -1), (5, 0), (9, 0)])
def test_a_judas_swing_ends_at_five_in_new_york(hour, seen):
    t = pd.date_range("2025-01-14 18:00", periods=20, freq="1h", tz=NY)
    df = candles([(100, 101, 99, 100)] * 20).assign(timestamp=t.tz_convert("UTC"))
    df.loc[t.hour == hour, "high"] = 103.0
    side = Cache(df).get("JUDAS")[0]
    assert side[np.flatnonzero(t.hour == hour)[0]] == seen


def test_the_midnight_open_exists_only_when_the_market_trades_at_midnight():
    df = market()
    there, (level,) = df["timestamp"].dt.tz_convert(NY), Cache(df).get("MIDNIGHT")
    assert np.isnan(level[(there.dt.day_of_week == 6).to_numpy()]).all()
    at = np.flatnonzero((there.dt.hour == 0) & (there.dt.day_of_week == 1))[0]
    assert (level[at:at + 24] == df["open"][at]).all()
    share = candles([(100, 101, 99, 100)] * 14, "2025-01-14 14:30", "30min")
    assert np.isnan(Cache(share).get("MIDNIGHT")[0]).all()


# ---------------------------------------------------------------- Turtle Soup

@pytest.mark.parametrize("age,seen", [(3, 0), (4, 1), (10, 1)])
def test_turtle_soup_wants_an_extreme_at_least_four_sessions_old(age, seen):
    rows = [(100, 101, 99, 100)] * 30
    rows[29 - age] = (100, 101, 95, 100)
    rows[29] = (100, 101, 94, 97)
    df = candles(rows)
    assert Cache(df).get("TURTLESOUP")[0][29] == seen
    turned = df.assign(open=200 - df["open"], high=200 - df["low"], low=200 - df["high"], close=200 - df["close"])
    assert Cache(turned).get("TURTLESOUP")[0][29] == -seen


# ---------------------------------------------------------------- what is drawn

def test_hesitation_candles_show_no_direction():
    for name in ("CDLHIGHWAVE", "CDLSPINNINGTOP", "CDLSHORTLINE", "CDLDOJI"):
        assert describe(name)["outputs"]["integer"]["draw"] == "dots" and stance(name) is None, name
    assert strength("CDLSPINNINGTOP") is None and strength("CDLDOJI")


def test_a_gravestone_never_points_up():
    o = describe("CDLGRAVESTONEDOJI")["outputs"]["integer"]
    assert (o["draw"], o["at"], o["tone"]) == ("dots", "above", "down")


def test_events_volume_and_limits():
    assert describe("CRT")["outputs"]["side"] == {"label": describe("CRT")["outputs"]["side"]["label"], "draw": "arrow", "pane": "price"}
    assert describe("TDREI")["guides"] == [-45, 0, 45]
    for name in ("VWAPYEAR", "BETTERVOLUME"):
        assert "volume" in describe(name)["needs"]


def test_the_sheets_say_what_the_code_does():
    for name in ("CDLHAMMER", "CDLHANGINGMAN", "CDLINVERTEDHAMMER", "CDLSHOOTINGSTAR"):
        assert "tendance n'est pas vérifiée" in TEXT[name][1], name
    assert "quatre bougies" in TEXT["TURTLESOUP"][0] and "5h" in TEXT["JUDAS"][0] and "4h03" in TEXT["MACROTIME"][1] and "minuit" in TEXT["MIDNIGHT"][1]


def test_no_asian_range_on_daily_bars():
    """In summer a daily bar dated 00:00 UTC is dated 20:00 in New York."""
    df = candles([(100, 101 + i % 3, 99, 100) for i in range(60)], "2025-06-02")
    assert np.isnan(Cache(df).get("ASIARANGE")).all()


@pytest.mark.parametrize("name", ["PREVDAY", "PREVWEEK", "DAYOPEN", "WEEKOPEN", "DAYRANGE", "PIVOT", "VWAP", "WEEKVWAP"])
def test_the_exports_count_the_same_days(name):
    from openterminal.exporters.kernels import KERNELS

    from .test_export import values
    df, params = market(), CATALOG[name].params
    assert name in KERNELS
    for a, b in zip(Cache(df).get(name, params), values(name, params, df, 60), strict=True):
        np.testing.assert_allclose(a, np.array(b), rtol=1e-7, atol=1e-7)
