import numpy as np
import pytest

from openterminal.connectors import demo
from openterminal.indicators import Cache
from openterminal.metrics import deflated_sharpe
from openterminal.research import screen, walk_forward
from openterminal.strategy import generate, library


def test_no_edge_is_found_in_random_prices():
    res = screen(generate(300, 11), Cache(demo("NOISE", "1h", 6000)))
    assert res["tested"] == 300 and res["eligible"] > 100
    assert res["survivors"] <= 3
    assert res["top20_test_sharpe"] < res["top20_train_sharpe"]


def test_deflation_gets_stricter_with_more_trials():
    rng = np.random.default_rng(0)
    r = rng.normal(0.05, 1, 2000)
    t = rng.normal(0, 0.02, 100)
    assert deflated_sharpe(r, t, 10) > deflated_sharpe(r, t, 10_000)


def test_walk_forward_blocks_are_consecutive(bars):
    w = walk_forward(library()[20], Cache(bars), folds=3, engine="random", budget=15)
    assert len(w["folds"]) == 3
    assert len(w["equity"]) == len(bars) - w["start_bar"]
    assert np.prod([1 + f["return"] for f in w["folds"]]) - 1 == pytest.approx(w["return"])
