"""Every indicator of the catalogue can come out of the random generator and be tuned by the optimiser."""
import random

import numpy as np
import pytest

from openterminal.connectors import demo
from openterminal.engine import Account, Costs
from openterminal.indicators import CATALOG, Cache
from openterminal.optimize import apply, setting_value, tunables
from openterminal.stance import CLOCK, FLAG, GAUGE, STATE, context
from openterminal.strategy import SIDES, generate, run, stance, strength, validate


def names(spec):
    return {x["ind"] for side in SIDES for c in spec.get(side) or [] for x in (c["a"], c["b"]) if isinstance(x, dict)}


@pytest.fixture(scope="module")
def bars():
    return demo("DRAWN", "1h", 1500)


def test_nothing_is_left_out():
    left = {n for n in CATALOG if not (stance(n) or strength(n) or context(n, random.Random(0)))}
    assert left == {"CDLHIGHWAVE", "CDLSPINNINGTOP", "CDLSHORTLINE"}  # hesitation candles whose sign is only their colour: nothing to buy or to sell
    seen = set()
    for seed in range(200):
        for s in generate(1000, seed):
            seen |= names(s)
        if len(seen) == len(CATALOG) - len(left):
            break
    assert seen == set(CATALOG) - left


def test_each_moment_has_one_reading():
    groups = [set(CLOCK), set(STATE), set(FLAG), set(GAUGE)]
    assert sum(map(len, groups)) == len(set().union(*groups))
    assert not any(stance(n) or strength(n) for g in groups for n in g)


def test_random_strategies_run(bars):
    cache = Cache(bars)
    traded = 0
    for s in generate(150, 9):
        validate(s)
        traded += len(run(s, cache, Costs(), Account()).trades) > 0
    assert traded > 75


def test_what_the_data_cannot_feed_is_left_out():
    flow = {n for n, i in CATALOG.items() if i.group == "Order Flow"}
    got = generate(2000, 1, usable=lambda s: not names(s) & flow)
    assert len(got) == 2000 and not any(names(s) & flow for s in got)


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_the_optimiser_range_is_always_accepted(name, bars):
    i = CATALOG[name]
    spec = {"long": [{"a": {"ind": name}, "op": ">", "b": 0}]}  # settings left at their usual value
    for p in tunables(spec):
        now = setting_value(spec, p.paths[0])
        assert p.low <= now <= p.high
        for v in (p.low, p.high):
            other = apply(spec, [p], [v])
            assert setting_value(other, p.paths[0]) == v
            out = i.compute(bars, **{**i.params, **other["long"][0]["a"]["p"]})
            assert all(len(np.asarray(x)) == len(bars) for x in (out if isinstance(out, (tuple, list)) else [out]))
