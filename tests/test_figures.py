"""The drawing of a concept and the values read by the strategies must tell the same story, bar by bar."""
import numpy as np
import pytest

from openterminal.figures import FIGURES, figures, moved
from openterminal.indicators import CATALOG, Cache

from .conftest import make_bars


@pytest.mark.parametrize("name", sorted(FIGURES))
def test_figures_are_well_formed(name, cache, gappy):
    found = 0
    for c in (cache, gappy):
        n = len(c.df)
        for f in figures(name, c.df, {}):
            found += 1
            if f["kind"] == "box":
                assert 0 <= f["a"] <= f["known"] < n and f["top"] >= f["bottom"]
                assert f["b"] is None or f["known"] <= f["b"] < n
            else:
                bars = [i for i, _ in f["points"]]
                assert bars == sorted(bars) and 0 <= bars[0] and bars[-1] < n and f["known"] < n
    assert found or name == "LIQVOID"  # needs several gaps in a row: see the test on hand-made bars


@pytest.mark.parametrize("name", ["ORDERBLOCK", "BREAKER", "FVGZONE", "IFVG", "MITIGATION", "OBVOLUME", "PROPULSION", "REJECTION", "SUPPLYDEMAND", "IMPLIEDFVG"])
def test_the_zone_read_by_a_rule_is_a_zone_on_the_chart(name, cache, gappy):
    for c in (cache, gappy):
        values, n = c.get(name, {}), len(c.df)
        shapes = figures(name, c.df, {})
        for side, a, b in ((1, 0, 1), (-1, 2, 3)):
            seen = {}
            for f in shapes:
                if f["side"] == side:
                    for i in range(f["known"], n if f["b"] is None else f["b"]):
                        seen.setdefault(i, set()).add((f["top"], f["bottom"]))
            bars = np.flatnonzero(~np.isnan(values[a]))
            lost = [i for i in bars if i >= max(0, shapes[0]["known"] if len(shapes) == 3000 else 0) and (values[a][i], values[b][i]) not in seen.get(i, ())]
            assert not lost, (name, side, lost[:5])


def test_order_block_is_the_last_opposite_candle_before_the_move():
    rows = [(10, 11, 9, 10.5), (10.5, 12, 10, 11.5), (11.5, 15, 11, 14), (14, 14.2, 12, 12.5), (12.5, 13, 11, 11.5), (11.5, 11.8, 10.5, 10.9), (10.9, 11.4, 10.6, 11.3),
            (11.3, 13, 11.2, 12.8), (12.8, 14.5, 12.6, 14.4), (14.4, 16, 14.3, 15.8), (15.8, 17, 15.5, 16.5), (16.5, 16.6, 9, 9.5)]
    df = make_bars(rows)
    (f,) = [f for f in figures("ORDERBLOCK", df, {"n": 2}) if f["side"] > 0]
    assert (f["a"], f["known"], f["b"], f["top"], f["bottom"]) == (5, 9, 11, 11.8, 10.5)
    (line,) = [f for f in figures("BOSCHOCH", df, {"n": 2}) if f["side"] > 0]
    assert line["points"] == [[2, 15.0], [9, 15.0]] and line["text"] == "BOS"
    (after,) = [f for f in figures("BREAKER", df, {"n": 2}) if f["side"] < 0]
    assert (after["a"], after["known"], after["b"], after["top"]) == (5, 11, None, 11.8)


def test_a_far_swing_still_gives_its_own_origin():
    """The old rule looked a fixed number of bars back and took a dip in the middle of the climb."""
    low = [20, 21, 25, 21, 18, 15, 12, *np.arange(12.5, 24, .35), 26]
    rows = [(x, x + .5, x - .5, x - .3 if i < 7 or i == 30 else x + .3) for i, x in enumerate(low)]
    df = make_bars(rows)
    up = [f for f in figures("ORDERBLOCK", df, {"n": 2}) if f["side"] > 0]
    assert 6 in [f["a"] for f in up]


def test_signals_and_lines_agree(cache):
    for name, k in (("BOSCHOCH", None), ("MSS", 0), ("SWEEP", 0), ("TURTLESOUP", 0), ("CISD", 0), ("JUDAS", 0), ("CRT", 0)):
        v = cache.get(name, {})
        side = v[0] + v[1] if k is None else v[k]
        got = {(f["known"], f["side"]) for f in figures(name, cache.df, {})}
        want = {(int(i), int(side[i])) for i in np.flatnonzero(side)}
        assert want and got == want, name


def test_moving_the_window_keeps_what_is_still_seen(cache):
    shapes = figures("ORDERBLOCK", cache.df, {})
    cut = moved(shapes, 1000)
    assert 0 < len(cut) < len(shapes) and all(f["b"] is None or f["b"] >= 0 for f in cut)
    assert set(FIGURES) <= set(CATALOG) and Cache(cache.df)


def test_a_void_joins_the_gaps_that_follow_one_another():
    df = make_bars([(10, 10.5, 9.5, 10.2), (10.2, 13, 10.1, 12.9), (12.9, 16, 11, 15.8), (15.8, 19, 14, 18.7), (18.7, 19, 16.5, 17), (17, 17.2, 10, 10.1)])
    (f,) = figures("LIQVOID", df, {})
    assert (f["a"], f["top"], f["bottom"], f["side"]) == (1, 16.5, 10.5, 1)
