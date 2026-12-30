"""All the indicators on markets that break formulas: a halt, a flat price, tiny and huge prices, no volume, a handful of bars, a future that changes, a calendar cut short."""
import warnings

import numpy as np
import pandas as pd
import pytest

from openterminal.connectors import demo
from openterminal.derived import BASE
from openterminal.indicators import _DUST_KEEP, _DUST_PRICE, _DUST_UNIT, _PERIOD, CATALOG, Cache

from .conftest import make_bars

PRICES = ["open", "high", "low", "close"]
HALT = slice(900, 1300)


@pytest.fixture(scope="module")
def halted():
    """A normal market, 400 bars at one same price, then the market again."""
    d = demo("HALT", "1h", 1800)
    d.loc[HALT, PRICES] = d["close"].iloc[899]
    d.loc[HALT, "volume"] = 0.0
    return Cache(d)


@pytest.fixture(scope="module")
def markets(bars):
    few = bars.iloc[:900].reset_index(drop=True)
    flat = few.assign(**dict.fromkeys(PRICES, 0.1), volume=1.0)
    return {"flat": Cache(flat), "no volume": Cache(few.assign(volume=0.0)), "30 bars": Cache(few.iloc[:30]), "3 bars": Cache(few.iloc[:3]), "1 bar": Cache(few.iloc[:1])}


@pytest.fixture(scope="module")
def sizes(bars):
    few = bars.iloc[:900].reset_index(drop=True)

    def scaled(k):
        d = few.copy()
        d[PRICES] *= k
        return Cache(d)
    return Cache(few), scaled(2.0 ** -30), scaled(2.0 ** 20)


@pytest.fixture(scope="module")
def futures(bars):
    """The same past, then a crash that never happened."""
    d = bars.iloc[:900].reset_index(drop=True)
    other = d.copy()
    other.loc[700:, PRICES] = other.loc[700:, PRICES].iloc[::-1].to_numpy() * 0.6
    other.loc[700:, "volume"] = other.loc[700:, "volume"].to_numpy()[::-1] * 7
    return Cache(d), Cache(other)


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_strange_markets(name, markets, halted):
    ind = CATALOG[name]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for what, c in {**markets, "halt": halted}.items():
            out = c.get(name)
            assert len(out) == len(ind.outputs), what
            for v in out:
                assert v.dtype == np.float64 and v.shape == (len(c.df),) and not np.isinf(v).any(), what
    if name == "JARQUEBERA":  # one move among 99 zeros is, rightly, as far from a bell curve as can be
        return
    for o, v in zip(ind.outputs, halted.get(name), strict=True):  # no value from another planet while nothing trades
        usual = np.abs(np.r_[v[300:HALT.start], v[HALT.stop + 300:]])
        still = np.abs(v[HALT])
        if np.isfinite(usual).any() and np.isfinite(still).any() and np.nanmax(usual) > 0:
            assert np.nanmax(still) <= 1e3 * np.nanmax(usual), (o, np.nanmax(still), np.nanmax(usual))


@pytest.mark.parametrize("name", sorted(_DUST_PRICE | _DUST_UNIT))
def test_no_dust_around_zero(name, halted):
    """Late in a halt an oscillator is 0 or has a size, never 1e-15: its sign would open trades."""
    px = halted.df["close"].iloc[HALT.start]
    for k, v in enumerate(halted.get(name)):
        w = np.abs(v[HALT])
        w = w[np.isfinite(w) & (w > 0)]
        assert k in _DUST_KEEP.get(name, ()) or not len(w) or w.min() > (1e-11 * px if name in _DUST_PRICE else 1e-9)


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_the_size_of_the_price_does_not_matter(name, sizes):
    if BASE.get(name, (name,))[0] in ("ROUNDNUMBER", "SQUARE9", "LINEARREG_ANGLE"):  # built on the number itself
        return
    for a, tiny, huge in zip(*(c.get(name) for c in sizes), strict=True):
        ok = np.isfinite(a)
        for b, k in ((tiny, 2.0 ** -30), (huge, 2.0 ** 20)):
            assert (np.isfinite(b) == ok).all()
            size = np.abs(a[ok]).max(initial=0)
            if size:
                power = round(np.log2(max(np.abs(b[ok]).max(), 1e-300) / size) / np.log2(k))
                assert power in (-1, 0, 1, 2)
                np.testing.assert_allclose(b[ok] / k ** power, a[ok], rtol=1e-6, atol=(1e-3 if name.startswith("FISHER") else 1e-6) * size)


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_another_future_changes_nothing(name, futures):
    for a, b in zip(*(c.get(name) for c in futures), strict=True):
        np.testing.assert_allclose(a[:700], b[:700], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("name", sorted(_PERIOD))
def test_a_period_cut_by_the_start_of_the_data_gives_nothing(name):
    unit, back = _PERIOD[name]
    d = demo("CUT", "1d", 1500)
    d["timestamp"] = pd.date_range("2020-02-12", periods=len(d), freq="1D", tz="UTC")  # a Wednesday, in the middle of everything
    first = {"week": ["2020-02-17", "2020-02-24"], "month": ["2020-03-01", "2020-04-01"], "quarter": ["2020-04-01", "2020-07-01"], "year": ["2021-01-01", "2022-01-01"]}[unit][back]
    whole = (d["timestamp"] >= first).to_numpy()
    for v in Cache(d).get(name):
        assert np.isnan(v[~whole]).all() and np.isfinite(v[whole]).any()


def test_a_year_that_starts_after_the_holiday_is_whole():
    d = demo("CUT", "1d", 400)
    d["timestamp"] = pd.date_range("2020-01-03", periods=len(d), freq="1D", tz="UTC")
    v, = Cache(d).get("YEAROPEN")
    assert v[0] == d["open"].iloc[0] and v[-1] == d["open"].iloc[(d["timestamp"] >= "2021-01-01").to_numpy().argmax()]


def test_known_answers_of_the_corrected_formulas():
    rng = np.random.default_rng(3)
    c = 100 + np.r_[rng.normal(0, 1, 60).cumsum(), np.zeros(120)]
    c[60:] = c[59]
    d = make_bars([(x, x + (0.5 if i < 60 else 0), x - (0.5 if i < 60 else 0), x) for i, x in enumerate(c)])
    k = Cache(d)
    assert np.isnan(k.get("SORTINO")[0][-50:]).all()  # no loss to divide by
    assert (k.get("CVI")[0][-1] == 0) or np.isnan(k.get("CVI")[0][-1])
    for name in ("MADISTANCE", "MASLOPE", "MOMATR"):
        v = k.get(name)[0]
        assert np.nanmax(np.abs(v)) < 1e4, name
    assert np.isnan(k.get("VARRATIO")[0][-1])
    assert all(len(v) == 3 for v in Cache(d.iloc[:3]).get("RMI", {"n": 14, "momentum": 5}))
