"""Classic and derived indicators held against the published theory: one test per mistake that was found and fixed.

The expected values are written here from the definitions, without reference*.py.
"""
import re

import numpy as np
import pytest

from openterminal.connectors import demo
from openterminal.derived import AGAINST, ARROWS, BASE, READINGS, lengths
from openterminal.display import NEEDS_INTRADAY, NEEDS_VOLUME, describe
from openterminal.indicators import CATALOG, PACKS, Cache
from openterminal.reference import REFERENCE
from openterminal.sheets import BOUNDS, TEXT, checks
from openterminal.stance import STRENGTH, stance


@pytest.fixture(scope="module")
def c():
    return Cache(demo("THEORY", "1h", 3000))


def test_trend_intensity_counts_30_gaps_to_an_average_of_60(c):
    """M. H. Pee, Trend Intensity Index, 2002."""
    close = c.df["close"].to_numpy()
    gaps = [close[i] - close[i - 59:i + 1].mean() for i in range(2970, 3000)]
    up = sum(g for g in gaps if g > 0)
    assert CATALOG["TII"].params == {"n": 60}
    assert c.get("TII")[0][-1] == pytest.approx(100 * up / sum(abs(g) for g in gaps))


def test_no_text_shows_its_own_code():
    for e in PACKS.values():
        assert not re.search(r"[{}]", e.what + e.read + e.formula), e.name


def test_the_slower_twin_keeps_the_length_of_the_year(c):
    """A slower CLENOW or CALMAR multiplies its window, not the number of bars in a year."""
    assert "year" not in lengths(CATALOG["CLENOW"].params) + lengths(CATALOG["CALMAR"].params)
    for name in ("CLENOW", "CALMAR"):
        p = CATALOG[name].params
        want = c.get(name)[0] - c.get(name, {**p, "n": 3 * p["n"]})[0]
        assert np.allclose(c.get(f"{name}_PACE")[0], want, equal_nan=True)


@pytest.mark.parametrize("name", [n for n, (b, k, _) in BASE.items() if b in AGAINST and k in ARROWS])
def test_an_arrow_up_never_marks_a_rising_bearish_measure(name, c):
    base, key, (out, *_) = BASE[name]
    x, side = c.get(base)[out], c.get(name)[0]
    up, down = np.flatnonzero(side > 0), np.flatnonzero(side < 0)
    assert len(up) and len(down)
    if key == "RECORD":
        assert all(x[i] > np.max(x[i - 50:i]) for i in down) and all(x[i] < np.min(x[i - 50:i]) for i in up)
    else:
        assert (x[up] < x[up - 1]).all() and (x[down] > x[down - 1]).all()


def test_the_curves_of_a_bearish_measure_are_read_the_other_way():
    for name, (b, k, _) in BASE.items():
        if b in AGAINST and k not in ARROWS:
            up, down = stance(name)
            assert (up["op"], down["op"]) == ("<", ">"), name
            assert "monte quand le prix baisse" in TEXT[name][1]
    assert stance("PLUS_DI_GAP")[0]["op"] == ">"


def test_the_gravestone_doji_is_bearish_in_its_readings():
    c = Cache(demo("STONES", "1h", 20000).assign(open=lambda d: d["low"] + 0.02 * (d["high"] - d["low"]), close=lambda d: d["low"] + 0.03 * (d["high"] - d["low"])))
    assert (c.get("CDLGRAVESTONEDOJI")[0] > 0).any()
    side = c.get("CDLGRAVESTONEDOJI_EDGE")[0]
    assert (side < 0).any() and not (side > 0).any()


def test_the_price_moves_inside_the_atr_bands(c):
    """Bands centred on the close always hold it at 50: those of the bar before are used."""
    up, _, down = c.get("ATRBANDS")
    close, place = c.df["close"].to_numpy(), c.get("ATRBANDS_PLACE")[0]
    assert np.allclose(place[100:], 100 * (close[100:] - down[99:-1]) / (up[99:-1] - down[99:-1]))
    assert np.std(place[100:]) > 5


def test_the_middle_of_a_bearish_gap_is_the_level_above(c):
    for key in ("SWEEP", "RETEST", "HOLD"):
        assert [CATALOG["FVGMIDDLE"].outputs[o] for o in BASE[f"FVGMIDDLE_{key}"][2]] == ["bear", "bull"]
    up, down = stance("FVGMIDDLE")
    assert CATALOG["FVGMIDDLE"].outputs[up["b"].get("out", 0)] == "bear" and CATALOG["FVGMIDDLE"].outputs[down["b"].get("out", 0)] == "bull"


def test_a_daily_twin_keeps_the_zero_line():
    for name, (b, k, _) in BASE.items():
        if k == "DAY" and 0 in describe(b)["guides"]:
            assert 0 in describe(name)["guides"], name


def test_relative_volatility_index_gives_a_direction():
    """Donald Dorsey: above 50 the volatility goes with the rise. It is not a measure of agitation."""
    assert "RVI" not in STRENGTH and stance("RVI")[0]["b"] == 50
    assert "calme" in TEXT["RVI_CALM"][1]


LEVELS = {"RVI": [40, 50, 60], "RVIR": [40, 50, 60], "MACDV": [-150, -50, 0, 50, 150], "PSO": [-0.9, -0.2, 0, 0.2, 0.9], "ADX": [20, 25], "SLOWRSI": [20, 80], "STMACD": [-10, 0, 10],
          "PZO": [-40, -15, 0, 15, 40], "VZO": [-40, 0, 40], "TTF": [-100, 0, 100], "DTI": [-25, 0, 25], "CMI": [20, 60], "ROCKETRSI": [-2, 0, 2], "RAVI": [3], "CUSUMBREAK": [1.36],
          "ADF": [-2.9, 0], "ROBUSTZ": [-3, 0, 3], "TDI": [32, 50, 68], "RSIZONES": [50]}


@pytest.mark.parametrize("name", LEVELS)
def test_the_lines_drawn_are_the_published_levels(name):
    assert describe(name)["guides"] == LEVELS[name]


def test_limits_of_the_scales(c):
    for name, limits in {"CRSI": (0, 100), "RVI": (0, 100), "RVIR": (0, 100), "CHOPTR": (0, 100), "PSO": (-1, 1), "HT_SINE": (-1, 1), "ROGERSSATCHELL": (0, None), "VORTEX": (0, None)}.items():
        assert BOUNDS[name] == limits
        for v in c.get(name):
            assert np.nanmin(v) >= limits[0] and (limits[1] is None or np.nanmax(v) <= limits[1])


def test_the_swing_index_is_not_a_price():
    assert describe("SI")["format"] == describe("ASI")["format"] == "auto"


def test_the_sheet_warns_of_what_the_setting_does():
    assert "simples" in TEXT["MACDEXT"][1] and CATALOG["MACDEXT"].params["fastmatype"] == 0
    for name in ("SHARPE", "SORTINO", "ROGERSSATCHELL"):
        assert "252" in TEXT[name][1] and CATALOG[name].params["annualization"] == 252
    assert describe("ADR")["outputs"]["real"]["label"] == "Amplitude des bougies"


def test_a_setup_of_daily_bars_is_not_refused_on_them():
    assert "HOLYGRAIL" not in NEEDS_INTRADAY  # Linda Raschke wrote it for any bar


def test_center_of_gravity_turns_around_its_published_middle(c):
    assert np.nanmedian(c.get("CG")[0]) == pytest.approx(-5.5, abs=0.01)


def test_detrended_price_compares_a_past_close(c):
    close = c.df["close"].to_numpy()
    assert c.get("DPO")[0][-1] == pytest.approx(close[-12] - close[-20:].mean(), abs=1e-9)


def test_each_reading_names_the_curve_it_reads():
    for name, (b, _, outs) in BASE.items():
        if len(CATALOG[b].outputs) > 1:
            assert all(CATALOG[b].outputs[o] in PACKS[name].formula for o in outs[:2]), name
    assert all("toutes ses durées multipliées" not in r.formula for r in READINGS.values())


def test_nothing_is_read_in_a_volume_that_does_not_exist(c):
    """PVRANK gave its classes 1 and 3, RSIVOL and OBVRSI a 50, NVI a 1000, MFI a 0 that a rule "below 20" takes for an excess."""
    assert "volume" in describe("PVRANK")["needs"]
    mute = Cache(c.df.tail(1500).reset_index(drop=True).assign(volume=0.0))
    for name in NEEDS_VOLUME:
        for (o, d), v in zip(describe(name)["outputs"].items(), mute.get(name), strict=True):
            assert not np.isfinite(v).any() or d["draw"] in ("arrow", "dots") and not np.nan_to_num(v).any(), (name, o)


def test_every_indicator_that_reads_the_volume_announces_it(c):
    r = np.random.default_rng(1)
    other = Cache(c.df.assign(volume=c.df["volume"] * r.uniform(.3, 3, len(c.df))))
    for name in CATALOG:
        if name not in NEEDS_VOLUME:
            assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(c.get(name), other.get(name), strict=True)), name


@pytest.mark.parametrize("name", ["SWAK_BP_DAY", "SWAK_HP_DAY", "SWAK_2PHP_DAY", "PLUS_DI_DAY", "PLUS_DM_DAY", "MINUS_DI_DAY", "MINUS_DM_DAY", "KVO_PACE", "KVO_DAY", "PMO_DAY"])
@pytest.mark.parametrize("closed", [False, True])
def test_only_the_first_value_separates_the_two_formulas(name, closed):
    """On 75 days they differ, on the same 75 days with years before them they do not: each starts its smoothing its own way, and that start fades. The sheet then gives no verdict."""
    df = demo("PAST", "1h", 40000)
    if closed:
        df = df[df["timestamp"].dt.day_of_week != 5].reset_index(drop=True)
    p, last = CATALOG[name].params, 1800

    def gap(d):
        other = REFERENCE[name](d, p)
        a, b = Cache(d).get(name)[0][-1200:], np.asarray(other[0] if isinstance(other, tuple) else other, float)[-1200:]
        return np.nanmax(np.abs(a - b)) / np.nanmean(np.abs(a))
    short = df.tail(last).reset_index(drop=True)
    assert gap(df) < 1e-7 < gap(short)
    assert not [x for x in checks(name, Cache(short), {}) if x["state"] == "bad"]
