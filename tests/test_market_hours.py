"""Indicators that depend on the hours of a market: currencies reopen on Sunday at 17:00 in New York, futures at 18:00. And sizes equal to the last digit."""
import numpy as np
import pandas as pd
import pytest

from openterminal.indicators import Cache


def week(reopen, seed=1, tf="1h", at="2024-01-02", n=40):
    """Hours of a market closed from Friday 17:00 to Sunday `reopen`, New York time, with a jump over each weekend."""
    t = pd.date_range(at, periods=n * 24, freq=tf, tz="UTC")
    ny = t.tz_convert("America/New_York")
    shut = (ny.day_of_week == 5) | ((ny.day_of_week == 4) & (ny.hour >= 17)) | ((ny.day_of_week == 6) & (ny.hour < reopen))
    if reopen == 18:
        shut |= ny.hour == 17
    t = t[~shut]
    r = np.random.default_rng(seed).normal(0, .001, len(t))
    back = np.r_[False, np.diff(t.asi8) > pd.Timedelta(hours=30).as_unit(t.unit).asm8.astype("int64")]
    o = 100 * np.exp(np.cumsum(np.r_[0, r[:-1]] + np.where(back, .01, 0)))
    c = o * np.exp(r)
    return pd.DataFrame({"timestamp": t, "open": o, "high": np.maximum(o, c) * 1.0002, "low": np.minimum(o, c) * .9998, "close": c, "volume": 5.0}), back


def ask(df, name, **params):
    return [np.asarray(x, "float64") for x in Cache(df).get(name, params)]


@pytest.mark.parametrize("reopen", [17, 18])
def test_the_gap_of_the_week(reopen):
    df, back = week(reopen)
    top, bottom = ask(df, "NWOG")
    for i in np.flatnonzero(back):
        pair = df["close"].iloc[i - 1], df["open"].iloc[i]
        assert (top[i + 3], bottom[i + 3]) == pytest.approx((max(pair), min(pair))) and top[i] / bottom[i] > 1.005


@pytest.mark.parametrize("reopen", [17, 18])
def test_a_constant_volume_is_an_ordinary_day(reopen):
    x = ask(week(reopen)[0], "RVOLDAY", days=10)[0]
    x = x[np.isfinite(x)][24:]  # the first day of the table is cut
    assert len(x) > 300 and x == pytest.approx(np.ones(len(x)))


def test_a_session_over_midnight():
    df, _ = week(17)
    hi, lo = ask(df, "SESSION", start=22, end=6)
    t = df["timestamp"]
    for i in np.flatnonzero((t.dt.hour >= 22) | (t.dt.hour < 6)):
        start = (t[i] - pd.Timedelta(hours=6)).floor("D") + pd.Timedelta(hours=22)
        part = df[(t >= start) & (t <= t[i])]
        assert (hi[i], lo[i]) == (part["high"].max(), part["low"].min())
    a, b = ask(df, "OPENRANGE", start=22, minutes=60)
    for i in np.flatnonzero(t.dt.hour == 23):
        assert (a[i], b[i]) == (df["high"][i - 1], df["low"][i - 1])


@pytest.mark.parametrize("name", ["NRBREAK", "IDNR4", "HIDDENSMASH", "LIZARD", "EXPANSION", "EIGHTYTWENTY", "NARROW"])
def test_tenths_and_whole_numbers_give_the_same_signals(name):
    rng = np.random.default_rng(4)
    c = 1000 + np.cumsum(rng.integers(-6, 7, 15_000))
    o = np.r_[1000, c[:-1]]
    df = pd.DataFrame({"timestamp": pd.date_range("2022-01-03", periods=len(c), freq="1h", tz="UTC"), "open": o, "high": np.maximum(o, c) + rng.integers(0, 5, len(c)),
                       "low": np.minimum(o, c) - rng.integers(0, 5, len(c)), "close": c, "volume": 1.0}).astype({k: "float64" for k in ("open", "high", "low", "close")})
    tenths = df.assign(**{k: (df[k] / 10).round(1) for k in ("open", "high", "low", "close")})
    a, b = ask(df, name)[0], ask(tenths, name)[0]
    assert np.array_equal(a, b, equal_nan=True) and np.nansum(np.abs(a)) > 0


def test_a_flat_market_has_no_side():
    df = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=50, freq="1h", tz="UTC"), **{k: 100.0 for k in ("open", "high", "low", "close")}, "volume": 1.0})
    assert not ask(df, "TTMTREND")[0].any()
