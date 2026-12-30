"""The ICT, Smart Money and order flow indicators: two versions that must agree everywhere, then small cases checked by hand."""
import numpy as np
import pandas as pd
import pytest

from openterminal import concepts, orderflow, smc
from openterminal.connectors import demo
from openterminal.indicators import CATALOG, Cache
from openterminal.reference_concepts import CONCEPTS
from openterminal.reference_flow import FLOW
from openterminal.stance import stance
from openterminal.strategy import make, run

from .conftest import make_bars

NAMES = [x[0] for x in [*smc.LIST, *orderflow.LIST, *concepts.LIST]]
SECOND = FLOW | CONCEPTS


def rough(bars, seed=3):
    """Opening gaps, equal prices, flat bars, bars without volume, holes in time: what real sources send."""
    r = np.random.default_rng(seed)
    d = bars.copy()
    jump = np.where(r.random(len(d)) < 0.4, r.normal(0, 0.003, len(d)), 0)
    d["open"] = d["open"] * (1 + jump)
    d[["open", "high", "low", "close"]] = d[["open", "high", "low", "close"]].round(1)
    d["high"], d["low"] = d[["open", "high", "close"]].max(axis=1), d[["open", "low", "close"]].min(axis=1)
    flat = r.random(len(d)) < 0.02
    for k in ("open", "high", "low"):
        d.loc[flat, k] = d.loc[flat, "close"]
    d.loc[r.random(len(d)) < 0.02, "volume"] = 0.0
    return d[r.random(len(d)) > 0.03].reset_index(drop=True)


def same(name, d, params):
    a, b = Cache(d).get(name, params), SECOND[name](d, {**CATALOG[name].params, **params})
    b = b if isinstance(b, tuple) else (b,)
    assert len(a) == len(b)
    for o, x, y in zip(CATALOG[name].outputs, a, b, strict=True):
        cut = slice(-399, None) if name == "VPROFILE" else slice(None)  # the slow version only covers the end
        np.testing.assert_allclose(x[cut], np.asarray(y, float)[cut], rtol=1e-7, atol=1e-7, equal_nan=True, err_msg=f"{name} {o}")


@pytest.mark.parametrize("name", NAMES)
def test_both_versions_agree_on_every_bar(name, bars):
    """Missing values included: a zone must appear and disappear on the same bar in both."""
    same(name, bars, {})
    same(name, rough(bars), {})


@pytest.mark.parametrize("name", [n for n in NAMES if CATALOG[n].params])
def test_both_versions_agree_with_other_settings(name, bars):
    p = {k: type(v)({"n": max(3, v // 2 + 1), "mult": v * 0.7, "size": 0.3, "tol": 0.5, "bins": 17, "area": 60, "days": 4, "ratio": 1.4,
                       "pause": 3, "wait": 8, "timeperiod": 9, "fast": 8, "mid": 21, "slow": 55, "trend": 60, "lag": 3, "decay": 0.9, "k": 3, "alpha": 0.3, "beta": 0.05}[k])
         for k, v in CATALOG[name].params.items()}
    same(name, rough(bars, 8), p)


@pytest.mark.parametrize("tf", ["5m", "4h", "1d"])
def test_both_versions_agree_on_other_timeframes(tf):
    d = rough(demo("ZONES", tf, 1500))
    for name in NAMES:
        same(name, d, {})


@pytest.mark.parametrize("name", NAMES)
def test_every_cut_gives_the_same_past(name, bars):
    """Bar by bar, not only at one cut: what was shown live is what the backtest reads."""
    d = rough(bars).iloc[:400]
    full = Cache(d).get(name)
    for k in range(330, 400, 7):
        for a, b in zip(full, Cache(d.iloc[:k]).get(name), strict=True):
            np.testing.assert_allclose(a[:k], b, rtol=1e-6, atol=1e-6, equal_nan=True, err_msg=f"{name} {k}")


def get(d, name, **p):
    return [x.tolist() for x in Cache(d).get(name, p)]


def test_gap_zone_by_hand():
    d = make_bars([(10, 11, 9, 10), (10, 13, 10, 13), (13, 15, 12, 14), (14, 14, 11.5, 13), (13, 13, 10.5, 12), (12, 12, 9, 9.5), (9.5, 12.5, 9, 12.4)])
    top, bottom, *_ = get(d, "FVGZONE")
    assert top[2:4] == [12, 12] and bottom[2:4] == [11, 11]  # gap between 11 and 12
    assert np.isnan(top[4])  # the fifth bar trades at 10.5: filled
    lines = get(d, "IFVG")
    assert lines[2][5] == 12 and lines[3][5] == 11  # closed below: now a selling zone
    assert np.isnan(lines[2][6])  # closed back above 12: cancelled


def test_sweep_needs_a_close_back_inside():
    base = [(10, 11, 9, 10), (10, 10.5, 8, 9), (9, 11, 9, 10.5)]  # swing low at 8, known one bar later with n = 1
    back = make_bars([*base, (10, 10, 7.5, 9)])
    gone = make_bars([*base, (10, 10, 7.5, 7.8)])
    assert get(back, "SWEEP", n=1)[0][-1] == 1
    assert get(gone, "SWEEP", n=1)[0][-1] == 0


def test_structure_turns_only_against_the_trend():
    rows = [(10, 11, 9, 10), (10, 12, 10, 11), (11, 11.5, 9.5, 10), (10, 13, 10, 12.5),  # above 12: first break
            (12.5, 14, 12, 13), (13, 13, 11, 11.5), (11.5, 12.5, 11.4, 12), (12, 12, 9, 9.2)]  # below 11: against the trend
    bos, choch, trend = get(make_bars(rows), "BOSCHOCH", n=1)
    assert bos[3] == 1 and choch[7] == -1 and trend[3:7] == [1] * 4 and trend[7] == -1


def test_new_york_hours_follow_daylight_saving():
    def zone(day, hour):
        d = make_bars([(1, 1, 1, 1)] * 24)
        d["timestamp"] = pd.date_range(day, periods=24, freq="1h", tz="UTC")
        return Cache(d).get("KILLZONE")[0][hour]
    assert zone("2025-07-01", 11) == 3 and zone("2025-01-15", 11) == 0 and zone("2025-01-15", 12) == 3  # 7:00 in New York


def test_asian_range_is_unknown_during_the_session():
    d = make_bars([(5, 6 + i, 4, 5) for i in range(30)])
    d["timestamp"] = pd.date_range("2025-01-15 00:00", periods=30, freq="1h", tz="UTC")  # 19:00 the day before in New York
    high = get(d, "ASIARANGE")[0]
    assert np.isnan(high[:5]).all() and high[5] == 6 + 4  # from 20:00 to midnight: bars 1 to 4
    assert high[24:29] == [10] * 5  # and kept until the next session is over


def test_delta_and_profile_by_hand():
    d = make_bars([(10, 12, 8, 12), (10, 12, 8, 8), (10, 12, 8, 10), (10, 10, 10, 10)])
    assert get(d, "DELTA")[0] == [1, -1, 0, 0]
    d = make_bars([(10, 11, 10, 11), (11, 12, 11, 12), (11, 12, 11, 12), (12, 13, 12, 13)])
    poc, vah, val = (x[-1] for x in get(d, "VPROFILE", n=4, bins=3, area=50))
    assert (poc, vah, val) == pytest.approx((11.5, 12, 11))  # half of the volume between 11 and 12


def test_known_spread_is_found():
    """Prices that bounce between bid and ask around a moving middle: Roll must find the spread put in."""
    r = np.random.default_rng(1)
    mid = 100 * np.exp(np.cumsum(r.normal(0, 0.0002, 40_000)))
    c = mid * (1 + 0.0005 * r.choice([-1, 1], len(mid)))
    d = make_bars(np.c_[c, c, c, c])
    assert np.nanmean(Cache(d).get("ROLLSPREAD", {"n": 500})[0]) == pytest.approx(0.1, rel=0.1)


@pytest.mark.parametrize("name", [n for n in NAMES if stance(n)])
def test_each_direction_can_be_traded(name):
    d = rough(demo("TRADE", "1h", 4000))
    up, down = stance(name)
    res = run(make("t", name, [up], [down], None, None, 2, 3), Cache(d))
    assert len(res.trades) > (0 if name in ("CLIMAX", "MSS", "HEADSHOULDERS", "ABCD", "JUMP", "PREVMONTH", "STOPVOLUME") else 10), len(res.trades)


def test_patterns_by_hand():
    assert get(make_bars([(10, 10.2, 7, 10.1), (10, 13, 9.8, 10.1)]), "PINBAR")[0] == [1, -1]
    # down, up, down to the same price, then above the middle: a double bottom, told once
    legs = [(12, 12, 11, 11), (11, 11, 8, 9), (9, 10, 9, 10), (10, 12, 10, 11.5), (11.5, 11.6, 9, 9.5), (9.5, 9.6, 8.1, 9), (9, 10, 9, 10), (10, 12.5, 10, 12.4), (12.4, 13, 12.2, 12.9)]
    d = make_bars([(12, 13, 12, 12.5)] * 15 + legs)
    assert get(d, "DOUBLE", n=1)[0][-8:] == [0] * 6 + [1, 0]
    # swing high at 12, broken, then touched again without a close below
    d = make_bars([(10, 11, 9, 10), (10, 12, 10, 11), (11, 11.5, 10, 11), (11, 13, 11, 12.8), (12.8, 13.2, 12.5, 13), (13, 13, 11.9, 12.6)])
    assert get(d, "BREAKRETEST", n=1)[0] == [0, 0, 0, 0, 0, 1]
    assert get(make_bars([(10, 12, 9, 11), (11, 11.5, 8, 10), (10, 12, 7, 11)]), "CRT")[0] == [0, 1, 0]  # both sides taken: nothing


def test_sessions_know_only_what_is_over():
    d = make_bars([(5, 6 + i, 4, 5) for i in range(30)])
    d["timestamp"] = pd.date_range("2025-01-13 00:00", periods=30, freq="1h", tz="UTC")  # a Monday
    monday = get(d, "MONDAYRANGE")[0]
    assert np.isnan(monday[:24]).all() and monday[24:] == [6 + 23] * 6
    london = get(d, "LONDONRANGE")[0]  # 2:00 to 5:00 in New York is 7:00 to 10:00 UTC in winter
    assert np.isnan(london[:10]).all() and london[10] == 6 + 9


def test_divergence_needs_a_confirmed_swing():
    d = demo("DIV", "1h", 4000)
    v, rsi, low = (np.array(x) for x in (get(d, "RSIDIV")[0], get(d, "RSI")[0], d["low"]))
    hits = np.flatnonzero(v == 1)
    assert len(hits) > 3
    for i in hits:
        k = i - 5
        assert low[k] == low[k - 5:i + 1].min()
        before = [j for j in range(5, k) if low[j] == low[j - 5:j + 6].min()][-1]
        assert low[k] < low[before] and rsi[k] > rsi[before]
