import numpy as np
import pytest

from openterminal import report, trades
from openterminal.connectors import demo
from openterminal.engine import Account, Costs
from openterminal.indicators import Cache
from openterminal.strategy import library, run

FREE = Costs(0, 0, 0)


@pytest.fixture
def some(bars):
    return next(s for s in library() if len(run(s, Cache(bars)).trades) > 30 and s["sl_atr"] and s["tp_atr"])


def test_the_road_ends_where_the_report_says(bars, some):
    a, b = trades.review(some, Cache(bars)), report.full(some, Cache(bars))
    assert a["trades"] == b["trades_total"] and a["win"]["count"] + a["loss"]["count"] == a["trades"]
    assert a["all"]["best"][-1] == pytest.approx(np.mean([t["best"] for t in b["trades"]]))
    assert a["all"]["worst"][-1] == pytest.approx(np.mean([t["worst"] for t in b["trades"]]))
    assert (np.diff(a["all"]["best"]) >= -1e-12).all() and (np.diff(a["all"]["worst"]) >= -1e-12).all()
    assert a["all"]["best"][0] == a["all"]["now"][0] == 0


def test_other_exits_are_what_the_engine_gives(bars, some):
    """A tighter target at the same entries: the engine itself, trade by trade, when both runs took the same trades."""
    cache = Cache(bars)
    a, b = trades.review(some, cache, FREE), report.full(some, cache, FREE)
    given = np.array(a["exits"]["r"])
    assert given[-1, -1] == pytest.approx(b["all"]["average_r"])  # no level changed
    k = a["exits"]["goals"].index(1.0)
    base, new = run(some, cache, FREE), report.full({**some, "tp_atr": some["sl_atr"]}, cache, FREE)
    old = {int(t[0]): t for t in base.trades}
    same = [t["r"] for t in new["trades"] if int((bars["timestamp"] == t["entry_time"]).to_numpy().argmax()) in old]
    if len(same) == len(old) == new["trades_total"]:
        assert given[-1, k] == pytest.approx(np.mean(same))


def test_exits_by_hand():
    o, h, low, inf = np.array([100., 100, 101, 104]), np.array([100., 102, 105, 104]), np.array([100., 99, 100.5, 103]), np.inf
    t = np.array([[1., 3, 1, 100, 104, 1, 4, 0]])
    out, won = trades._exits(o, h, low, t, np.array([2.]), np.array([2.]), 0., 0., np.zeros((2, 4)), np.array([.25, .5, .75, inf]), np.array([.5, 1., 2., inf]))
    assert out[0].tolist() == [-.25] * 4        # 99 is under 99.5
    assert out[1].tolist() == [-.5] * 4         # 99 touches it exactly: the stop is counted first
    assert out[2].tolist() == [.5, 1, 2, 2] and out[3].tolist() == [.5, 1, 2, 2]
    assert won[:2].sum() == 0 and won[2:].all()
    short = np.array([[1., 3, -1, 100, 104, 1, -4, 1]])  # the stop hit inside the last bar does not worsen a tighter one
    assert trades._exits(o, h, low, short, np.array([2.]), np.array([-2.]), 0., 0., np.zeros((2, 4)), np.array([.75]), np.array([inf]))[0][0, 0] == -.75

    due = np.array([[0., 1, 2, 3], [0., 0, 0, 0]])  # one paid each night by a buyer, half an R
    assert trades._exits(o, h, low, t, np.array([2.]), np.array([2.]), 0., 0., due, np.array([inf]), np.array([2.]))[0][0, 0] == 1.5


def test_a_tighter_stop_is_what_the_engine_would_have_done():
    """Trades closed within a bar or two, where a table reading only the extremes of a bar would invent gains."""
    cache, spec = Cache(demo("LUCK", "1h", 20_000)), {**library()[0], "sl_atr": .5, "tp_atr": .5}
    x = trades.review(spec, cache, FREE)["exits"]
    for k in (.25, .5, .75):
        real = report.full({**spec, "sl_atr": .5 * k}, cache, FREE)["all"]["average_r"] * k
        assert x["r"][x["stops"].index(k)][-1] == pytest.approx(real, abs=.002)


def test_the_worst_point_of_a_winner_counts_its_last_bar():
    from openterminal.introspect import last_bar
    assert last_bar(110., 90., 105., 1, 2) == (105, 90) and last_bar(110., 90., 95., -1, 2) == (110, 95)
    assert last_bar(110., 90., 95., 1, 1) == (95, 95) and last_bar(110., 90., 100., 1, 0) == (100, 100) and last_bar(110., 90., 100., 1, 3) == (110, 90)


def test_nights_weigh_on_tighter_exits_too():
    bars = demo("NIGHTS", "4h", 3000)
    spec = {**library()[0], "sl_atr": 6, "tp_atr": 20}
    free, dear = (trades.review(spec, Cache(bars), Costs(0, 0, 0, f)) for f in (0, 90))
    a, b = np.array(free["exits"]["r"]), np.array(dear["exits"]["r"])
    assert (b < a).all() and (a - b)[0, 0] < (a - b)[-1, -1]  # the shorter the trade, the fewer nights


def test_the_clock_counts_every_trade(bars, some):
    a, b = trades.review(some, Cache(bars)), report.full(some, Cache(bars))
    for zone, hours in (("utc", "hours"), ("paris", "hours_paris")):
        x = a["clock"][zone]
        assert np.sum(x["count"]) == a["trades"] and np.sum(x["r"]) == pytest.approx(sum(t["r"] for t in b["trades"]))
        assert np.sum(x["pnl"], axis=0) == pytest.approx(b[hours])


def test_the_sealed_part_stays_closed(bars, some):
    whole, shut, seen = (trades.review(some, Cache(bars), unseen=u, reveal=v)["trades"] for u, v in ((0, False), (.3, False), (.3, True)))
    assert shut < seen == whole


def test_without_a_stop_and_without_a_trade(bars, some):
    a = trades.review({**some, "sl_atr": 0, "tp_atr": 0}, Cache(bars), Costs(), Account())
    assert not a["stop"] and all(x > 0 for x in a["exits"]["stops"][:-1])
    never = {**some, "long": [{"a": "close", "op": "<", "b": 0}], "short": []}
    assert trades.review(never, Cache(bars)) == {"trades": 0}
