"""Seasonality: noise must not pass, a planted effect must be found."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from openterminal import data, seasonality
from openterminal.api import app
from openterminal.engine import Costs

FREE = Costs(0, 0, 0)


def walk(seed, years=1.5, step=3600, week=True, drift=0.0, ar=0.0, plant=None):
    """Fat tails, nervous afternoons, volatility that comes in waves. `plant`: extra log return per bar, from the timestamps."""
    r = np.random.default_rng(seed)
    ts = pd.date_range("2018-01-01", periods=int(years * 365 * 86400 / step), freq=f"{step}s", tz="UTC")
    ts = ts[ts.day_of_week < 5] if week else ts
    n = len(ts)
    wave = np.exp(np.convolve(r.normal(0, 0.05, n + 299), np.exp(-np.arange(300) / 100), "valid"))
    x = r.standard_t(4, n) / np.sqrt(2) * (1 + 1.5 * ((ts.hour >= 13) & (ts.hour < 17))) * wave * 0.002 * np.sqrt(step / 3600) + drift
    for i in range(1, n) if ar else ():
        x[i] += ar * x[i - 1]
    if plant:
        x = x + plant(ts)
    c = 100 * np.exp(np.cumsum(x))
    o = np.r_[100, c[:-1]]
    return pd.DataFrame({"timestamp": ts, "open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c, "volume": 1.0})


def cell(r, table, key):
    return next(c for c in r["tables"][table]["cells"] if c["key"] == key)


def test_noise_rarely_passes():
    """200 markets without any season: rising ones, linked bars, crypto weeks, daily bars. At most 5% may show one cell."""
    kinds = [{}, {"drift": 1e-4, "week": False}, {"ar": 0.2}, {"step": 86400, "years": 15}]
    found = lucky = 0
    alone = []
    for s in range(200):
        r = seasonality.study(walk(s, **kinds[s % 4]), "New York", FREE, draws=400, curve=False)
        found += bool(r["kept"])
        lucky += any(c["p_all"] is not None and c["p_all"] <= 0.05 for t in r["tables"].values() for c in t["cells"])
        alone.append(r["looks_good_alone"] / r["cells"])
    assert found <= 10
    assert lucky <= 17  # the correction alone: 5% expected, 17 has one chance in 50 to be passed by luck
    assert 0.03 < np.mean(alone) < 0.07  # and each cell taken alone lies one time in twenty, as it should


def test_planted_hour_is_found_with_the_right_clock():
    def plant(ts):
        return np.where(ts.tz_convert("America/New_York").hour == 10, 0.0015, 0)
    hits = 0
    for s in range(8):
        r = seasonality.study(walk(100 + s, years=4, plant=plant), "New York", FREE, draws=400, curve=False)
        hits += {"table": "hour", "key": 10, "side": 1} in r["kept"]
    assert hits >= 7
    assert abs(cell(r, "hour", 10)["mean"] - 0.0015) < 3 * (cell(r, "hour", 10)["high"] - cell(r, "hour", 10)["low"]) / 3.92
    dear = seasonality.study(walk(107, years=4, plant=plant), "New York", Costs(10, 5, 5), draws=400, curve=False)
    assert cell(dear, "hour", 10)["verdict"] == "costs" and not dear["kept"]


def test_an_effect_that_died_is_not_kept():
    r = seasonality.study(walk(5, years=4, plant=lambda ts: np.where((ts.hour == 10) & (ts < "2020-08-01"), 0.003, np.where(ts.hour == 10, -0.001, 0))), "UTC", FREE, draws=400)
    assert cell(r, "hour", 10)["p_all"] < 0.05 and cell(r, "hour", 10)["verdict"] == "unstable"


def test_planted_day_turn_and_eve():
    d = walk(3, years=25, step=86400, plant=lambda ts: np.where(ts.day_of_week == 1, 0.004, 0))
    assert {"table": "weekday", "key": 1, "side": 1} in seasonality.study(d, "UTC", FREE, draws=400)["kept"]
    first = lambda ts: pd.Series(1, ts).groupby([ts.year, ts.month]).cumsum().to_numpy() <= 3  # noqa: E731
    r = seasonality.study(walk(4, years=25, step=86400, plant=lambda ts: np.where(first(ts), 0.006, 0)), "UTC", FREE, draws=400)
    assert {"table": "turn", "key": 1, "side": 1} in r["kept"] and cell(r, "turn", 0)["p"] is None


def test_p_agrees_with_a_textbook_test():
    """Independent days, same nervousness: a Student test must say about the same."""
    r = np.random.default_rng(0)
    gaps = []
    for _ in range(25):
        n = 1500
        when = pd.bdate_range("2010-01-01", periods=n)
        key = when.day_of_week.to_numpy().astype(float)
        x = r.normal(0, 1, n) + 0.12 * (key == 2)
        t = pd.DataFrame({"key": key, "x": x, "w": 1.0, "when": when, "week": when.to_period("W").astype("int64")})
        ps, cells = seasonality.judge({"weekday": t}, 4000)
        assert cells == 5
        gaps += [ps["weekday", k][0] - stats.ttest_ind(x[key == k], x[key != k]).pvalue for k in range(5)]
        assert all(b >= a for a, b in ps.values())
    assert np.abs(gaps).mean() < 0.03 and np.abs(np.mean(gaps)) < 0.01


def test_averages_by_hand():
    d = walk(1, years=1)
    r = seasonality.study(d, "Paris", FREE, draws=100, share=1)
    hour = d["timestamp"].dt.tz_convert("Europe/Paris").dt.hour
    x = d["close"] / d["open"] - 1
    for k in (0, 9, 23):
        c = cell(r, "hour", k)
        assert np.isclose(c["mean"], x[hour == k].mean()) and np.isclose(c["median"], x[hour == k].median()) and c["n"] == (hour == k).sum() and np.isclose(c["hit"], (x[hour == k] > 0).mean())
    utc = seasonality.study(d, "UTC", FREE, draws=100, share=1)["tables"]["weekday"]["cells"]
    days = d.groupby(d["timestamp"].dt.date)["close"].last().pct_change().dropna()
    assert np.isclose(utc[0]["mean"], days[[k.weekday() == 0 for k in days.index]].mean())
    assert sum(c["n"] for c in utc) == len(days)


def test_calendar_of_new_york():
    off = {str(d.date()) for d in seasonality.Closed().holidays("2024-01-01", "2025-01-02")}
    assert off == {"2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25", "2025-01-01"}
    assert "2021-12-31" not in {str(d.date()) for d in seasonality.Closed().holidays("2021-12-01", "2022-01-31")}  # a New Year on Saturday is not replaced
    eve = {str(d.date()) for d in seasonality.eves(pd.Timestamp("2024-01-02"), pd.Timestamp("2024-12-31"))}
    assert {"2024-01-12", "2024-03-28", "2024-07-03", "2024-11-27", "2024-12-24", "2024-12-31"} <= eve and "2024-12-25" not in eve


def test_turn_of_month_never_reads_the_next_bar():
    d = walk(2, years=3, step=86400)
    whole = seasonality.tables(d)["turn"].set_index("when")["key"]
    for n in range(300, 345, 2):
        part = seasonality.tables(d.iloc[:n])["turn"].set_index("when")["key"]
        assert part.iloc[-1] == whole[part.index[-1]] and part.equals(whole[part.index])


def test_sunday_evening_belongs_to_monday():
    ts = pd.date_range("2024-01-07 23:00", periods=24 * 7 * 20, freq="1h", tz="UTC")
    ts = ts[(ts.day_of_week < 4) | ((ts.day_of_week == 4) & (ts.hour < 22)) | ((ts.day_of_week == 6) & (ts.hour >= 23))]
    c = 100 + np.random.default_rng(0).normal(0, 0.1, len(ts)).cumsum()
    r = seasonality.tables(pd.DataFrame({"timestamp": ts, "open": c, "high": c, "low": c, "close": c, "volume": 1.0}))
    assert set(r["weekday"]["key"]) == {0, 1, 2, 3, 4} and 6 in set(r["matrix"]["key"] // 24)


def test_yearly_curve():
    ts = pd.date_range("2010-01-01", "2020-06-30", freq="1D", tz="UTC")
    c = 100 * np.exp(0.1 * (ts.day_of_year / 365)) * np.exp(0.1 * (ts.year - 2010))
    y = seasonality.yearly(pd.DataFrame({"timestamp": ts, "close": c}))
    assert y["count"] == 10 and y["years"][-1] == 2019 and y["now"]["year"] == 2020 and y["enough"]
    assert abs(y["mean"][-1] - (np.exp(0.1) - 1)) < 0.002 and abs(y["mean"][26] - (np.exp(0.05) - 1)) < 0.003


def test_route(bars):
    data.save("d", bars)
    data.save("short", bars.head(300))
    web = TestClient(app)
    r = web.post("/api/seasonality", json={"dataset": "d", "clock": "Paris"}).json()
    assert r["cells"] >= 25 and r["cost"] == pytest.approx(0.0006) and "cases regardées" in r["say"] and set(r["tables"]) >= {"hour", "weekday", "session", "matrix", "turn"}
    assert web.post("/api/seasonality", json={"dataset": "short"}).status_code == 400
    assert web.post("/api/seasonality", json={"dataset": "d", "clock": "Mars"}).status_code == 400
