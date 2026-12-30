"""Paper sessions: a stop can be undone, and the open position shows the levels it was opened with."""
import numpy as np
import pytest

from openterminal import paper


@pytest.fixture
def store(monkeypatch):
    kept = {}
    monkeypatch.setattr(paper, "sessions", lambda: {k: dict(v) for k, v in kept.items()})
    monkeypatch.setattr(paper, "_write", lambda x: (kept.clear(), kept.update(x)))
    return kept


def test_resume_only_removes_the_stop(store):
    store["a"] = {"id": "a", "start": "2026-01-01T00:00:00+00:00", "cash": 5000.0, "stopped": "2026-01-02T00:00:00+00:00"}
    store["b"] = {"id": "b", "stopped": "2026-01-03T00:00:00+00:00"}
    paper.resume("a")
    assert store["a"] == {"id": "a", "start": "2026-01-01T00:00:00+00:00", "cash": 5000.0}
    assert "stopped" in store["b"]
    with pytest.raises(KeyError):
        paper.resume("missing")


@pytest.mark.parametrize("side", [1, -1])
def test_open_position_has_its_stop_and_goal(bars, side):
    always = [{"a": "close", "op": ">", "b": 0}]
    spec = {"name": "x", "family": "t", "long": always if side > 0 else [], "short": always if side < 0 else [], "sl_atr": 20, "tp_atr": 28, "atr": 14}
    session = {"id": "s", "connector": "demo", "symbol": "DEMO", "tf": "1h", "spec": spec, "start": bars["timestamp"].iloc[-60].isoformat(), "cash": 10000.0}
    p = paper.evaluate(session, bars)["open"]
    assert p["side"] == side
    distance = side * (p["entry"] - p["stop"])
    assert distance > 0 and np.isclose(side * (p["goal"] - p["entry"]), distance * 7 / 5)
    assert p["time"] >= session["start"]


def test_no_level_when_the_strategy_has_none(bars):
    spec = {"name": "x", "family": "t", "long": [{"a": "close", "op": ">", "b": 0}], "short": [], "sl_atr": 0, "tp_atr": 0, "atr": 14}
    p = paper.evaluate({"id": "s", "connector": "demo", "symbol": "DEMO", "tf": "1h", "spec": spec, "start": bars["timestamp"].iloc[-60].isoformat(), "cash": 10000.0}, bars)["open"]
    assert p["stop"] is None and p["goal"] is None
