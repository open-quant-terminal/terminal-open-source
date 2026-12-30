import numpy as np
import pandas as pd
import pytest

from openterminal import benchmark, report
from openterminal.engine import Account, Costs
from openterminal.indicators import Cache
from openterminal.strategy import library

ALWAYS = {"name": "hold", "long": [{"a": {"ind": "SMA", "p": {"timeperiod": 2}}, "op": ">", "b": 0}], "short": [], "sl_atr": 0, "tp_atr": 0}


def line(r, start="2020-01-01"):
    return pd.Series(100 * np.cumprod(1 + np.r_[0, r]), pd.bdate_range(start, periods=len(r) + 1))


def test_planted_slope_and_edge():
    rng = np.random.default_rng(3)
    x = rng.normal(0.0004, 0.01, 2500)
    y = 0.0005 + 0.6 * x + rng.normal(0, 0.004, 2500)
    m = benchmark.measure(line(y), line(x))
    slope, base = np.polyfit(x, y, 1)
    assert m["beta"] == pytest.approx(slope) == pytest.approx(0.6, abs=0.03)
    assert m["alpha"] == pytest.approx(base * m["days"] / m["years"]) and m["alpha_t"] > 4
    assert m["own"]["return"] == pytest.approx(np.prod(1 + y) - 1)
    assert m["excess"] == pytest.approx(np.prod(1 + y) - np.prod(1 + x))
    assert np.prod([1 + v["own"] for v in m["by_year"]]) == pytest.approx(np.prod(1 + y))


def test_noise_has_no_edge():
    from scipy.stats import linregress
    hits = 0
    for k in range(200):
        rng = np.random.default_rng(k)
        x, y = rng.normal(0, 0.01, 500), rng.normal(0, 0.01, 500)
        m = benchmark.measure(line(y), line(x))
        fit = linregress(x, y)
        assert m["alpha_t"] == pytest.approx(fit.intercept / fit.intercept_stderr)
        hits += abs(m["alpha_t"]) > 1.96
    assert hits <= 20  # about 5% by luck


def test_itself_is_neutral():
    m = benchmark.measure(line(np.tile([0.01, -0.005], 100)), line(np.tile([0.01, -0.005], 100)))
    assert m["beta"] == pytest.approx(1) and m["alpha"] == pytest.approx(0, abs=1e-9) and m["excess"] == pytest.approx(0) and m["same_risk"]["size"] == pytest.approx(1) and m["information"] is None


def test_same_figures_as_the_report(bars):
    spec, cache = next(s for s in library() if s["sl_atr"]), Cache(bars)
    a, b = report.full(spec, cache, unseen=0.3), benchmark.compare(spec, cache, "", unseen=0.3)
    assert b["own"]["return"] == pytest.approx(a["metrics"]["total_return"]) and b["other"]["return"] == pytest.approx(a["hold_return"])
    assert b["end"] == a["end"][:10] < bars["timestamp"].iloc[-1].date().isoformat()  # the kept part stays closed


def test_holding_equals_the_market(bars):
    m = benchmark.compare(ALWAYS, Cache(bars), "", costs=Costs(0, 0, 0), account=Account(max_leverage=1))
    assert m["beta"] == pytest.approx(1, abs=0.02) and m["correlation"] > 0.99


def test_index_and_short_history(bars, monkeypatch):
    days = pd.date_range("2000-01-01", "2030-01-01", freq="B")
    monkeypatch.setattr(benchmark, "index", lambda code: pd.Series(np.arange(len(days)) + 1000.0, days))
    m = benchmark.compare(ALWAYS, Cache(bars), "index:SPX")
    assert m["name"] == "S&P 500" and m["other"]["return"] > 0 and m["end"] <= bars["timestamp"].iloc[-1].date().isoformat()
    with pytest.raises(KeyError):
        benchmark.compare(ALWAYS, Cache(bars), "index:NOPE")
    with pytest.raises(ValueError):
        benchmark.compare(ALWAYS, Cache(bars.iloc[:200].reset_index(drop=True)), "")
