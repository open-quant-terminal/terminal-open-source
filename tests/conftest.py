import os
import tempfile

os.environ["OPENTERMINAL_HOME"] = tempfile.mkdtemp(prefix="openterminal-tests-")  # a thread that outlives its test must never find the real folder

import numpy as np
import pandas as pd
import pytest

from openterminal.connectors import demo
from openterminal.derived import BASE
from openterminal.indicators import Cache


@pytest.fixture(autouse=True)
def own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENTERMINAL_HOME", str(tmp_path))


@pytest.fixture(scope="session")
def bars():
    return demo("TEST", "1h", 3000)


YEARS = {"PREVYEAR", "HILO52", "DIST52", "MONTHDRIFT", "PREVQUARTER", "YEAROPEN", "YEARMOVE", "VWAPYEAR", "QUARTEROPEN", "VWAPQUARTER"}  # levels of the past quarter or year: read on daily bars


GAPS = {"GAPFILL", "UNICORN", "IMPLIEDFVG", "ISLAND", "GAPGO", "OOPS"}  # they need jumps between bars, which the demo has not
YEARS |= {n for n, (b, *_) in BASE.items() if b in YEARS}
GAPS |= {n for n, (b, *_) in BASE.items() if b in GAPS}


@pytest.fixture(scope="session")
def gappy():
    d = demo("GAPS", "1h", 9000)
    rng = np.random.default_rng(1)
    shift = np.exp(np.cumsum(np.where(rng.random(len(d)) < 0.08, rng.normal(0, 0.012, len(d)), 0)))
    d[["open", "high", "low", "close"]] = d[["open", "high", "low", "close"]].mul(shift, axis=0)
    return Cache(d)


LONG = {n for n, (_, k, _) in BASE.items() if k in ("DAY", "RANK", "USUAL", "PACE", "GAP")} - YEARS - GAPS  # they need many days before their first value, or before both versions meet


@pytest.fixture(scope="session")
def long():
    return Cache(demo("LONG", "4h", 9000))


@pytest.fixture(scope="session")
def days():
    return Cache(demo("TEST", "1d", 3000))


@pytest.fixture(scope="session")
def cache(bars):
    return Cache(bars)


def make_bars(rows):
    a = np.array(rows, float)
    return pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=len(a), freq="1h", tz="UTC"),
                         "open": a[:, 0], "high": a[:, 1], "low": a[:, 2], "close": a[:, 3], "volume": 1.0})


def pytest_collection_modifyitems(config, items):
    """TEST_PART=2/4 runs the second quarter only: the checks on GitHub share the work between several machines."""
    part = os.environ.get("TEST_PART")
    if part:
        k, n = map(int, part.split("/"))
        items[:] = items[k - 1::n]
