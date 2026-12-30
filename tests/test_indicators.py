import numpy as np
import pytest

from openterminal.indicators import CATALOG, Cache

from .conftest import GAPS, LONG, YEARS


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_never_reads_the_future(name, bars):
    full = Cache(bars.iloc[:700]).get(name)
    cut = Cache(bars.iloc[:600]).get(name)
    assert len(full) == len(CATALOG[name].outputs)
    for a, b in zip(full, cut, strict=True):
        assert len(a) == 700
        np.testing.assert_allclose(a[:600], b, rtol=1e-6, atol=1e-7, err_msg=name)


SLOW = {"AWR", "CMEGAP", "DAILYMA", "DAYCHANNEL", "EXPMOVE", "SPECIALK", "VEGAS", "VWAPNYBANDS", "WEEKDAYDRIFT", "WEEKDAYVOL",
        "MONTHCAMARILLA", "MONTHCPR", "MONTHDEMARK", "MONTHPIVOT", "MONTHPIVOTFIB", "MONTHWOODIE", "PREVMONTH", "VWAPPREVMONTH"}  # they need weeks of bars first


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_gives_values(name, bars, days, gappy, long):
    rare = {"OPENRANGE": 200, "ORDERBLOCK": 100, "BREAKER": 30, "FVGZONE": 100, "IFVG": 100, "EQHL": 30, "FVGMIDDLE": 100, "TRENDLINE": 150,
            **dict.fromkeys(("GAPFILL", "UNICORN", "MITIGATION", "OBVOLUME", "PROPULSION", "IMPLIEDFVG", "LIQVOID"), 30)}  # a zone or a range is not always there
    c = days if name in YEARS else gappy if name in GAPS else long if name in LONG else Cache(bars.iloc[:700]) if name not in SLOW else Cache(bars)
    for v in c.get(name):
        assert np.isfinite(v).sum() > rare.get(name, 300)


def test_known_values(bars):
    c = bars["close"]
    cache = Cache(bars)
    np.testing.assert_allclose(cache.get("SMA", {"timeperiod": 20})[0][19:], c.rolling(20).mean()[19:])
    up, mid, dn = cache.get("DONCHIAN")
    assert up[500] == bars["high"][481:501].max() and dn[500] == bars["low"][481:501].min()
    change = c.diff().to_numpy()[1:15]
    rsi = 100 * change.clip(0).sum() / np.abs(change).sum()
    assert cache.get("RSI")[0][14] == pytest.approx(rsi)


def test_rejects_unknown():
    with pytest.raises(ValueError):
        Cache(None).get("NOPE")
    with pytest.raises(ValueError):
        Cache(None).get("RSI", {"bad": 1})


def test_settings_out_of_range_are_brought_back(bars):
    c = Cache(bars)
    for name, p in (("FRAMA", {"timeperiod": 19}), ("ALMA", {"offset": 1.4}), ("EWMAVOL", {"decay": 1.2})):
        assert np.isfinite(c.get(name, p)[0]).sum() > 1000
