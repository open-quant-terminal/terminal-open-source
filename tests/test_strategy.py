import json

import numpy as np
import pytest

from openterminal.indicators import Cache
from openterminal.strategy import cond, generate, ind, library, make, run, signals, validate


def test_library_is_1000_distinct_valid_strategies():
    lib = library()
    assert len(lib) == 1000 == len({s["id"] for s in lib}) == len({s["name"] for s in lib})
    for s in lib:
        validate(json.loads(json.dumps(s)))


def test_generator_is_reproducible_and_distinct():
    a = generate(500, 3)
    assert a == generate(500, 3) and a != generate(500, 4)
    assert len({s["id"] for s in a}) == 500


@pytest.mark.parametrize("source", ["library", "random"])
def test_signals_never_read_the_future(source, bars):
    specs = library()[::25] if source == "library" else generate(40, 5)
    full, cut = Cache(bars), Cache(bars.iloc[:2000])
    for s in specs:
        for a, b in zip(signals(s, full), signals(s, cut), strict=True):
            np.testing.assert_allclose(a[:2000], b, rtol=1e-6, atol=1e-9, err_msg=s["name"])


def test_every_family_trades(cache):
    seen = {}
    for s in library()[::7]:
        seen[s["family"]] = seen.get(s["family"], 0) + len(run(s, cache).trades)
    assert all(seen.values()), seen


def test_refuses_negative_lag_and_unknown_fields():
    s = make("x", "x", [cond("close", ">", ind("SMA", 0, -1, timeperiod=5))], [])
    with pytest.raises(ValueError, match="future"):
        validate(s)
    with pytest.raises(ValueError):
        validate({"long": [cond("close", ">", 1)], "code": "x"})


def test_cross_fires_once(bars):
    s = make("x", "x", [cond(ind("EMA", timeperiod=5), "cross_up", ind("EMA", timeperiod=20))], [])
    from openterminal.strategy import _all
    hit = _all(s["long"], Cache(bars))
    assert hit.sum() > 10 and not (hit[1:] & hit[:-1]).any()


def test_within_looks_back_only(bars):
    from openterminal.strategy import _all
    cache = Cache(bars)
    c = {"a": {"ind": "RSIDIV"}, "op": ">", "b": 0}
    hit, wide = _all([c], cache), _all([{**c, "within": 10}], cache)
    assert hit.any() and wide.sum() > hit.sum()
    assert wide.tolist() == [bool(hit[max(0, i - 9):i + 1].any()) for i in range(len(hit))]
    assert _all([{**c, "within": 1}], cache).tolist() == hit.tolist()


def test_two_one_bar_signals_can_meet(bars):
    from openterminal import stance
    s = stance.combine([{"name": "MACD"}, {"name": "SWEEP"}, {"name": "SMA", "params": {"timeperiod": 50}}])
    assert [c.get("within") for c in s["long"]] == [None, stance.RECENT, None]
    assert stance.combine([{"name": "SWEEP"}, {"name": "SMA"}])["long"][0].get("within") is None
    with pytest.raises(ValueError, match="within"):
        validate({**s, "long": [{**s["long"][0], "within": 500}]})


def test_a_second_signal_trades_again_after_a_stop():
    """Two hammers in a row, no opposite signal between them: the second one counts too. Without a new signal, no new trade."""
    from openterminal.engine import Account, Costs, backtest

    from .conftest import make_bars
    rows = [[100, 101, 99, 100], [100, 101, 99, 100], [100, 100, 90, 95], [95, 96, 94, 95], [95, 96, 94, 95], [95, 96, 94, 95], [95, 96, 94, 95]]
    stop, none = np.full(7, 3.0), np.zeros(7)
    once = backtest(make_bars(rows), np.array([2, 1, 1, 1, 1, 1, 1]), stop, none, None, Costs(0, 0, 0), Account())
    twice = backtest(make_bars(rows), np.array([2, 1, 1, 1, 2, 1, 1]), stop, none, None, Costs(0, 0, 0), Account())
    assert [t["reason"] for t in once.trades_table()] == ["stop"]
    assert [(t["reason"], int(x[0])) for t, x in zip(twice.trades_table(), twice.trades, strict=True)] == [("stop", 1), ("end", 5)]


def test_the_entry_mark_is_on_the_first_bar_of_each_signal(cache):
    x = {"ind": "CDLENGULFING"}
    s = {"name": "x", "family": "y", "long": [cond(x, ">", 0)], "short": [], "sl_atr": 2, "tp_atr": 3}
    t, v = signals(s, cache)[0], cache.get("CDLENGULFING")[0]
    up = v > 0
    assert ((t == 2) == (up & ~np.r_[False, up[:-1]])).all() and set(t) <= {0, 1, 2}
    assert len(run(s, cache).trades) > 20
