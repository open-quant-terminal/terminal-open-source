"""The drawings of the chart patterns, divergences and levels: on real looking markets, then on figures made by hand whose points are known beforehand."""
import re
from itertools import groupby

import numpy as np
import pandas as pd
import pytest

from openterminal.figures_patterns import _RANGES, _SHAPES, _SIGNALS, ENGLISH, MOST, PATTERNS
from openterminal.indicators import CATALOG, Cache

RARE = {"GARTLEY", "BAT", "BUTTERFLY", "CRAB", "DEEPCRAB", "SHARK", "CYPHER", "FIVEZERO", "THREEDRIVES", "ISLAND", "VCP"}
FREE = {"ROUNDING"}  # a fitted curve. Everything else sits on a high, a low or a close, but for the end of a line carried on


def last(f):
    return max(x for x, _ in f["points"]) if f["kind"] == "path" else f["b"]


def frames(bars, gappy):
    return {"bars": bars, "gappy": gappy.df}


@pytest.mark.parametrize("where", ["bars", "gappy"])
@pytest.mark.parametrize("name", sorted(PATTERNS))
def test_well_formed_and_never_ahead(name, where, bars, gappy):
    df = frames(bars, gappy)[where]
    m, p = len(df), dict(CATALOG[name].params)
    out = PATTERNS[name](df, p)
    assert out or name in RARE or where == "bars"
    assert len(out) <= MOST and [z["a"] if z["kind"] == "box" else z["points"][0][0] for z in out] == sorted(z["a"] if z["kind"] == "box" else z["points"][0][0] for z in out)
    touch = [df[k].to_numpy() for k in ("high", "low", "close")]
    for z in out:
        assert 0 <= z["known"] < m and z["side"] in (-1, 0, 1)
        assert not any(c in z["text"] for c in ":—")
        if z["kind"] == "box":
            assert 0 <= z["a"] <= z["known"] and (z["b"] is None or z["a"] <= z["b"] < m) and z["top"] >= z["bottom"]
            assert z["top"] in df["high"].to_numpy()[z["a"]:z["known"] + 1] and z["bottom"] in df["low"].to_numpy()[z["a"]:z["known"] + 1]
            continue
        x = [k for k, _ in z["points"]]
        assert x == sorted(x) and 0 <= x[0] and x[-1] < m and np.isfinite([v for _, v in z["points"]]).all()
        assert not z["names"] or len(z["names"]) == len(x)
        if name not in FREE and not z["dash"] and "%" not in z["text"]:
            flat = len(x) == 2 and z["points"][0][1] == z["points"][1][1]
            edge = name in ("TRIANGLE", "ASCTRIANGLE", "DESCTRIANGLE", "WEDGE", "CHANNELBREAK", "BROADENING", "TRENDLINE")
            for k, v in z["points"][:-1] if edge or flat else z["points"]:
                if not (edge and flat):
                    assert any(t[k] == v for t in touch), (z, k)


@pytest.mark.parametrize("where", ["bars", "gappy"])
@pytest.mark.parametrize("name", sorted({*_SHAPES, *_SIGNALS}))
def test_one_figure_per_signal(name, where, bars, gappy):
    df = frames(bars, gappy)[where]
    side = np.nan_to_num(Cache(df).get(name)[0])
    out = sorted(PATTERNS[name](df, dict(CATALOG[name].params)), key=lambda z: z["known"])
    seen = {k: list(g) for k, g in groupby(out, key=lambda z: z["known"])}
    want = np.flatnonzero(side)
    assert list(seen) == want[len(want) - len(seen):].tolist() and (len(seen) == len(want) or len(out) > MOST - 5)
    sizes = {len(g) for g in seen.values()}
    assert len(sizes) <= 1, sizes
    for i, g in seen.items():
        assert {z["side"] for z in g} <= {int(side[i]), 0}
        assert all(last(z) <= i for z in g)  # nothing drawn from what came after


@pytest.mark.parametrize("name", sorted({*_SHAPES, *_SIGNALS}))
def test_same_drawing_without_the_future(name, gappy):
    p, whole = dict(CATALOG[name].params), PATTERNS[name](gappy.df, dict(CATALOG[name].params))
    if len(whole) > MOST - 50:
        pytest.skip("the oldest figures are cut")
    k = 6000
    short = PATTERNS[name](gappy.df.iloc[:k].reset_index(drop=True), p)
    assert short == [z for z in whole if z["known"] < k]


@pytest.mark.parametrize("name", sorted(_RANGES))
def test_a_range_is_the_one_of_the_indicator(name, bars):
    """The box holds exactly the high and low of its bars, and the two lines are the values the indicator shows."""
    df = bars
    top, bot = Cache(df).get(name)[:2]
    out = PATTERNS[name](df, dict(CATALOG[name].params))
    covered = np.zeros(len(df), bool)
    for z in out:
        if z["kind"] == "box":
            assert z["top"] == df["high"][z["a"]:z["b"] + 1].max() and z["bottom"] == df["low"][z["a"]:z["b"] + 1].min()
            assert (top[z["known"]], bot[z["known"]]) == (z["top"], z["bottom"])
            covered[z["known"]] = True
        else:
            (a, v), (b, _) = z["points"]
            assert (top[z["known"]:b + 1] == v).all() or (bot[z["known"]:b + 1] == v).all()
            covered[a:b + 1] = True
    shown = np.isfinite(top) & (name != "SESSION")  # a session still running has no final range
    assert covered[shown].all()


@pytest.mark.parametrize("name", ["TRENDLINE", "SWING", "SRLEVEL", "FIBO", "FIBOTARGET", "MEASUREDMOVE"])
def test_lines_pass_by_the_values_of_the_indicator(name, bars):
    values = Cache(bars).get(name)
    for z in PATTERNS[name](bars, dict(CATALOG[name].params)):
        (a, u), (b, v) = z["points"][-2:]
        if len(z["points"]) > 2 and name == "MEASUREDMOVE" or z["dash"] and name != "MEASUREDMOVE" or z["known"] > b:
            continue
        for k in {z["known"], b}:
            y = u + (v - u) * (k - a) / (b - a) if b > a else v
            assert any(np.isclose(x[k], y, rtol=1e-9) for x in values), (z, k)


def test_every_text_has_its_english(bars, gappy):
    same = {"", "Quasimodo", "Triangle", "Rectangle", "AB=CD", "Three Drives", "Shark", "Gartley", "Bat", "Deep Crab", "Cypher", "5-0", "1-2-3", "VCP", "Retest", "Sweep", "Spring", "Upthrust", "Base",
            "Div. RSI", "Div. MACD", "Div. stoch.", "Div. OBV", "Div. MFI", "ORB", "IB", "CBDR", "Session", "Tokyo", "New York", "Darvas", "Volume", "PDH", "PDL", "PWH", "PWL", "50%", "Rh",
            *"XABCD012345"}
    for df in (bars, gappy.df):
        for name, fn in PATTERNS.items():
            for z in fn(df, dict(CATALOG[name].params)):
                words = {t for t in (z["text"], *z.get("names", ())) if not re.fullmatch(r"[\d.]+%?", t)}
                assert words <= same | set(ENGLISH), name


# ---------------------------------------------------------------- figures made by hand

def market(*points, wick=.05):
    """Straight legs through the given closes: (bar, close). High and low are the close plus or minus the wick."""
    x, y = zip(*points, strict=True)
    c = np.interp(np.arange(x[-1] + 1), x, y)
    return pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=len(c), freq="1h", tz="UTC"), "open": c, "high": c + wick, "low": c - wick, "close": c, "volume": 1.0})


def mirror(df):
    return df.assign(open=200 - df["open"], high=200 - df["low"], low=200 - df["high"], close=200 - df["close"])


def draw(name, df, **p):
    p = {**CATALOG[name].params, **p}
    return PATTERNS[name](df, p), np.flatnonzero(Cache(df).get(name, p)[0])


def bars_of(z):
    return [k for k, _ in z["points"]]


def test_double_top_by_hand():
    df = market((0, 90), (20, 90), (30, 110), (40, 100), (50, 110), (65, 95))
    (shape, neck), at = draw("DOUBLE", df)
    # the turning points: the low before the rise is one of the flat bars, then 30, 40, 50, and the first close under the low of bar 40
    assert bars_of(shape)[1:] == [30, 40, 50, 61] and at.tolist() == [61] and shape["side"] == -1 and shape["text"] == "Double sommet"
    assert shape["points"][1][1] == pytest.approx(110.05) and neck["points"] == [[40, pytest.approx(99.95)], [61, pytest.approx(99.95)]]
    (shape, _), at = draw("DOUBLE", mirror(df))
    assert bars_of(shape)[1:] == [30, 40, 50, 61] and shape["side"] == 1 and shape["text"] == "Double creux"


def test_two_equal_tops_after_a_fall_are_not_a_double_top():
    """A pattern of reversal needs a rise to turn: here the first top comes from above the neckline."""
    df = market((0, 130), (20, 105), (30, 110), (40, 100), (50, 110), (65, 95))
    assert not draw("DOUBLE", df)[0]


def test_head_and_shoulders_by_hand():
    """Neckline from 100 to 102: at bar 80 it stands at 103."""
    df = market((0, 80), (10, 90), (20, 80), (30, 110), (40, 100), (50, 120), (60, 102), (70, 110), (90, 90))
    (shape, neck), at = draw("HEADSHOULDERS", df)
    assert bars_of(shape)[:-1] == [20, 30, 40, 50, 60, 70] and shape["names"] == ["", "Épaule", "", "Tête", "", "Épaule", ""] and shape["side"] == -1
    c, line = df["close"].to_numpy(), 99.95 + 2 / 20 * (np.arange(len(df)) - 40)
    want = next(i for i in range(75, len(df)) if c[i] < line[i])
    assert at.tolist() == [want] and neck["points"][2] == [want, pytest.approx(line[want])]
    assert c[want] > 99.95  # the lowest of the two troughs is not broken yet: the neckline leans


def test_triangle_by_hand():
    df = market((0, 100), (10, 90), (20, 120), (30, 95), (40, 115), (50, 100), (60, 119))
    (top, bot), at = draw("TRIANGLE", df)
    assert bars_of(top)[:2] == [20, 40] and bars_of(bot)[:2] == [30, 50]
    line = 115.05 - 5 / 20 * (at[0] - 40)
    assert top["points"][2] == [at[0], pytest.approx(line)] and df["close"][at[0]] > line > df["close"][at[0] - 1] and top["side"] == 1


def test_a_triangle_is_over_after_its_tip():
    """Edges that lose 5 and win 5 on 20 bars, 10 apart at bar 50: they meet before bar 80."""
    df = market((0, 100), (10, 90), (20, 115), (30, 96), (40, 110), (50, 101), (58, 103.5), (66, 103.5), (100, 103.6), (110, 125))
    out, at = draw("TRIANGLE", df)
    assert all(i < 80 for i in at)


def test_wedge_edges_really_come_together():
    """Lows that rise by more than the highs, but on many more bars: the edges open, it is no wedge."""
    df = market((0, 100), (5, 90), (45, 120), (50, 95), (56, 122), (80, 80))
    q = [z for z in draw("WEDGE", df, n=2)[0] if bars_of(z)[0] in (5, 45)]
    assert not q
    df = market((0, 100), (10, 90), (20, 110), (30, 98), (40, 114), (50, 106), (60, 116), (80, 90))
    out, at = draw("WEDGE", df)
    top, bot = out[:2]
    assert bars_of(bot)[0] < bars_of(bot)[1] and top["side"] == -1
    (a, u), (b, v), (i, w) = bot["points"]
    assert df["close"][i] < w and w == pytest.approx(v + (v - u) / (b - a) * (i - b))


def test_a_new_high_inside_a_broadening_is_not_a_breakout():
    df = market((0, 100), (10, 105), (20, 95), (30, 110), (40, 90), (52, 111.5), (70, 100))
    assert not draw("BROADENING", df)[0]
    out, at = draw("BROADENING", market((0, 100), (10, 105), (20, 95), (30, 110), (40, 90), (60, 130)))
    assert bars_of(out[0])[:2] == [10, 30] and bars_of(out[1])[:2] == [20, 40] and out[0]["side"] == 1


def test_gartley_by_hand():
    """X 100, A 200, B at 0.618 of XA, C at 0.6 of AB, D at 0.786 of XA."""
    x, a = 100, 200
    b = a - .618 * (a - x)
    c = b + .6 * (a - b)
    d = a - .786 * (a - x)
    df = market((0, 150), (10, x), (30, a), (45, b), (57, c), (70, d), (85, 160), wick=.01)
    (z,), at = draw("GARTLEY", df)
    assert bars_of(z) == [10, 30, 45, 57, 70] and z["names"] == list("XABCD") and z["fill"] and z["known"] == 73 == at[0] and z["side"] == 1
    assert [v for _, v in z["points"]] == pytest.approx([x, a, b, c, d], abs=.02)


def test_abcd_and_wolfe_by_hand():
    (z,), at = draw("ABCD", market((0, 150), (10, 200), (30, 100), (42, 150), (62, 50), (75, 100)))
    assert bars_of(z) == [10, 30, 42, 62] and z["side"] == 1 and at.tolist() == [67]
    out, at = draw("WOLFE", market((0, 130), (10, 100), (20, 115), (30, 95), (40, 108), (52, 88), (65, 110)))
    wave = next(z for z in out if z["names"])
    assert bars_of(wave) == [10, 20, 30, 40, 52] and wave["side"] == 1 and at.tolist() == [55]
    target = next(z for z in out if z["text"] == "Objectif")
    assert bars_of(target) == [10, 40, 55]


@pytest.mark.parametrize("name", ["RSIDIV", "MACDDIV", "STOCHDIV"])
def test_divergence_by_hand(name):
    """A hard fall, a bounce, then a slow fall to a slightly lower low."""
    df = market((0, 120), (30, 119), (40, 90), (55, 105), (90, 89), (105, 100))
    out, at = draw(name, df)
    z = next(z for z in out if z["known"] == 95)
    assert bars_of(z) == [40, 90] and z["side"] == 1 and [v for _, v in z["points"]] == pytest.approx([89.95, 88.95])
    turned = next(z for z in draw(name, mirror(df))[0] if z["known"] == 95)
    assert bars_of(turned) == [40, 90] and turned["side"] == -1


def test_trendline_and_its_sweep_by_hand():
    df = market((0, 100), (10, 90), (20, 105), (30, 95), (45, 112), (50, 110))
    lines = [z for z in PATTERNS["TRENDLINE"](df, {"n": 5}) if z["side"] == 1]
    assert [z["points"][:2] for z in lines] == [[[10, pytest.approx(89.95)], [30, pytest.approx(94.95)]]] and lines[0]["known"] == 35 and bars_of(lines[0])[2] == len(df) - 1
    df.loc[50, "low"] = 98.0  # the line stands at 99.95 there
    (z,), at = draw("LINESWEEP", df)
    assert at.tolist() == [50] and z["points"][2] == [50, pytest.approx(99.95)]


def test_mother_bars_by_hand():
    from .conftest import make_bars
    df = make_bars([(10, 11, 9, 10), (10, 15, 5, 12), (12, 13, 8, 11), (11, 17, 10, 16), (16, 16.5, 15, 16)])
    (z,), at = draw("INSIDEBREAK", df)
    assert (z["a"], z["b"], z["top"], z["bottom"], z["side"]) == (1, 3, 15, 5, 1) and at.tolist() == [3]
    first, second = PATTERNS["MOTHERBAR"](df, {})
    assert (first["a"], first["b"], first["known"]) == (1, 3, 2) and (second["a"], second["b"]) == (3, None)


def test_break_and_retest_starts_at_the_swing():
    from .conftest import make_bars
    df = make_bars([(10, 11, 9, 10), (10, 12, 10, 11), (11, 11.5, 10, 11), (11, 13, 11, 12.8), (12.8, 13.2, 12.5, 13), (13, 13, 11.9, 12.6)])
    (z,), _ = draw("BREAKRETEST", df, n=1)
    assert z["points"] == [[1, 12.0], [5, 12.0]] and z["side"] == 1


def test_opening_range_by_hand():
    t = pd.date_range("2025-01-15 14:00", periods=20, freq="15min", tz="UTC")  # 9:00 in New York
    c = np.r_[100, 100, 101, 102, 101, np.arange(103, 118)].astype(float)
    df = pd.DataFrame({"timestamp": t, "open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1.0})
    square, high, low = PATTERNS["ORBNY"](df, {"minutes": 30})
    assert (square["a"], square["b"], square["top"], square["bottom"], square["known"]) == (2, 3, 103, 100, 3)
    assert high["points"] == [[3, 103.0], [19, 103.0]] and low["points"] == [[3, 100.0], [19, 100.0]]
    out, at = draw("ORBBREAK", df)
    assert at.tolist() == [6] and out[1]["points"] == [[3, 103.0], [6, 103.0]]


def test_no_figure_on_a_handful_of_bars(bars):
    for name, fn in PATTERNS.items():
        assert isinstance(fn(bars.iloc[:4].reset_index(drop=True), dict(CATALOG[name].params)), list), name
