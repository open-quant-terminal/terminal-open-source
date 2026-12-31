"""The first download of the free markets, and the history a live session finds by itself. No network."""
import json
import threading

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from openterminal import api, connectors, corridor, data, library, paper
from openterminal.connectors import demo
from openterminal.routes import corridor as route

web = TestClient(api.app, base_url="http://127.0.0.1:8765")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENTERMINAL_HOME", str(tmp_path))
    library._failed.clear()
    monkeypatch.setattr(library, "_pause", 0)
    before = set(threading.enumerate())
    yield tmp_path
    for t in set(threading.enumerate()) - before:  # a download that was stopped finishes its last market: never in the folder of the next test
        if t.name.startswith("ThreadPoolExecutor"):
            t.join(10)


def store(connector, symbol, tf, bars):
    name = data.merge(data.safe_name(connector, symbol, tf), bars)
    data.set_source(name, connector, symbol, tf, 0)
    return name


def fake(monkeypatch, asked, bad=()):
    def install(connector, symbol, tf, bars, ahead=None):
        asked.append((connector, symbol, bars))
        if symbol in bad:
            raise ValueError("no")
        return {"name": store(connector, symbol, tf, demo(symbol, tf, 300)), "bars": 300, "start": "", "end": ""}
    monkeypatch.setattr(library, "install", install)


def test_everything_comes_once_and_the_first_ones_first(home, monkeypatch):
    asked = []
    fake(monkeypatch, asked, bad=("GC=F",))
    ids = library.everything()
    assert len(ids) == len(library.ENTRIES) and all(library.ENTRIES[i].start for i in ids[:6])
    out = library.gather(lambda *a, **k: None)
    assert out["ready"] == out["total"] - 1 and out["again"] == library.AGAIN and library.gathering() == "on"
    assert [s for c, s, _ in asked if c == "dukascopy"][:4] == ["EURUSD", "XAUUSD", "US100", "US500"]
    assert "again" in library.gather(lambda *a, **k: None)  # a market that fails is asked three times, then left
    assert "again" not in library.gather(lambda *a, **k: None) and library.gathering() == "done"
    assert [s for _, s, _ in asked].count("GC=F") == 3
    assert {c for c, _, _ in asked} == {"yahoo", "dukascopy", "binancearchive", "crypto", "hyperliquid"}
    assert max(b for c, _, b in asked if c == "binancearchive") == 100_000
    assert library.everything() == ["yahoo|GC=F"]


def test_stopped_stays_stopped(home, monkeypatch):
    fake(monkeypatch, [])

    def tell(*a, **k):
        raise api.Stopped
    with pytest.raises(api.Stopped):
        library.gather(tell)
    assert library.gathering() == "stopped"
    (home / "gather.json").write_text("broken", "utf-8")
    assert library.gathering() is None


def test_a_long_download_does_not_hold_back_the_others(home, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(library, "gather", lambda tell: gate.wait(20) and {})
    a, b = web.post("/api/jobs/gather").json(), web.post("/api/jobs/gather").json()
    assert a == b and web.get("/api/library/gather").json()["job"] == a["id"]
    done = threading.Event()
    api.submit("x", 1, lambda tell: done.set())
    assert done.wait(5)
    gate.set()


def finished(job: str) -> dict:
    """A shared machine can be ten times slower than ours: the wait is long, and a job that fails says why."""
    for _ in range(1200):
        j = web.get(f"/api/jobs/{job}").json()
        if j["state"] not in ("waiting", "running"):
            break
        threading.Event().wait(0.05)
    assert j["state"] == "done", j
    return j


SPEC = {"name": "x", "long": [{"a": {"ind": "SMA", "p": {"timeperiod": 5}}, "op": "cross_up", "b": {"ind": "SMA", "p": {"timeperiod": 20}}}],
        "short": [{"a": {"ind": "SMA", "p": {"timeperiod": 5}}, "op": "cross_down", "b": {"ind": "SMA", "p": {"timeperiod": 20}}}]}


def test_a_session_finds_its_own_history(home, monkeypatch):
    bars = demo("LIVE", "1h", 4000)
    start = bars["timestamp"].iloc[3800]
    s = {"id": "s1", "spec": SPEC, "connector": "crypto", "symbol": "kraken:BTC/USD", "tf": "1h", "cash": 10_000.0, "start": start.isoformat(), "stopped": start.isoformat()}
    (home / "paper.json").write_text(json.dumps({"s1": s}), "utf-8")
    monkeypatch.setattr(paper, "sessions", lambda: {"s1": s})
    data.save("paper-s1", bars.iloc[3790:].reset_index(drop=True))
    own = store("crypto", "kraken:BTC/USD", "1h", bars.iloc[3700:].reset_index(drop=True))
    store("yahoo", "GC=F", "1h", bars)  # long, but gold
    short = web.post("/api/corridor", json={"kind": "paper", "id": "s1"}).json()
    assert short["status"] is None and short["dataset"] == own and 0 < short["seen"] < corridor.MIN_BACKTEST and short["positions"]

    def install(connector, symbol, tf, n, ahead=None):
        if connector == "crypto" and symbol.startswith("kraken"):
            raise ValueError("busy")
        return {"name": store(connector, symbol, tf, bars)}
    monkeypatch.setattr(library, "install", install)
    job = web.post("/api/jobs/corridor/s1").json()["id"]
    j = finished(job)
    assert j["result"]["enough"] and j["result"]["dataset"].startswith("binancearchive") and len(j["result"]["notes"]) == 1
    r = web.post("/api/corridor", json={"kind": "paper", "id": "s1"}).json()
    assert r["status"] in ("early", "in", "watch", "out") and r["dataset"].startswith("binancearchive")
    assert r["backtest"]["source"] == "same"  # each position is still compared on the market of the session


def test_trades_before_the_session_are_counted_right(home):
    bars = demo("COUNT", "1h", 1000)
    name = store("crypto", "kraken:BTC/USD", "1h", bars)
    start = bars["timestamp"].iloc[600]
    s = {"spec": SPEC, "start": start.isoformat(), "cash": 10_000.0}
    from openterminal.strategy import run
    res = run(SPEC, api.cache_for(name), *paper._money(s))
    want = sum(pd.Timestamp(t["exit_time"]) < start for t in res.trades_table() if t["reason"] != "end")
    assert route._before(s, name) == want > 0 and np.isfinite(want)


def test_a_source_that_counts_is_never_asked_alone(home, monkeypatch):
    s = {"id": "s2", "spec": SPEC, "connector": "lse", "symbol": "forex:ZZZ_YYY", "tf": "1h", "cash": 1e4, "start": "2026-01-01T00:00:00+00:00"}
    monkeypatch.setattr(paper, "sessions", lambda: {"s2": s})
    monkeypatch.setattr(library, "install", lambda *a, **k: pytest.fail("asked"))
    job = web.post("/api/jobs/corridor/s2").json()["id"]
    j = finished(job)
    assert j["result"]["enough"] is False and j["result"]["notes"]
    assert connectors.CONNECTORS["lse"]


def test_a_busy_source_is_left_alone_and_asked_again_later(home, monkeypatch):
    from openterminal import feeds
    asked = []

    def install(connector, symbol, tf, bars, ahead=None):
        asked.append(connector)
        if connector == "dukascopy":
            raise feeds.Busy("pause")
        return {"name": store(connector, symbol, tf, demo(symbol, tf, 50)), "bars": 50, "start": "", "end": ""}
    monkeypatch.setattr(library, "install", install)
    out = library.gather(lambda *a, **k: None)
    assert asked.count("dukascopy") == 1 and out["again"] == library.AGAIN and library.gathering() == "on"
    assert len(out["markets"]) == out["total"] and {i.split("|")[0] for i in library.everything()} == {"dukascopy"}


def test_the_rest_comes_by_itself_after_each_pause(home, monkeypatch):
    """The source gives eleven markets, then refuses, as Dukascopy does. Nobody touches anything until the last one."""
    from openterminal import feeds
    given, passes = [], []

    def install(connector, symbol, tf, bars, ahead=None):
        if connector == "dukascopy":
            if len(given) == 11:
                passes.append(list(given))
                given.clear()
                raise feeds.Busy("pause")
            given.append(symbol)
        return {"name": store(connector, symbol, tf, demo(symbol, tf, 50)), "bars": 50, "start": "", "end": ""}
    monkeypatch.setattr(library, "install", install)
    monkeypatch.setattr(library, "AGAIN", 0.05)
    api.gather_free()
    for _ in range(600):
        if library.gathering() == "done":
            break
        threading.Event().wait(0.05)
    assert library.gathering() == "done" and library.everything() == [] and len(passes) == 3
    assert {"EURUSD", "XAUUSD", "US100", "US500", "GER40"} <= set(passes[0]) and "AAPLUSUSD" not in passes[0]


def test_the_pauses_grow_and_can_be_stopped(home, monkeypatch):
    from openterminal import feeds

    def install(connector, symbol, tf, bars, ahead=None):
        if connector == "dukascopy":
            raise feeds.Busy("pause")
        return {"name": store(connector, symbol, tf, demo(symbol, tf, 50)), "bars": 50, "start": "", "end": ""}
    monkeypatch.setattr(library, "install", install)
    outs = [library.gather(lambda *a, **k: None) for _ in range(4)]
    assert [o["again"] for o in outs] == [2100, 3600, 3600, 3600]
    assert outs[1]["say"].startswith(f"{len(library.ENTRIES) - len(library.everything())} marchés prêts sur {len(library.ENTRIES)}. Dukascopy")
    r = web.post("/api/library/gather/stop").json()
    assert r["state"] == "stopped" and r["job"] is None and library.gathering() == "stopped"


def test_foreign_prices_are_never_put_in_front_of_a_series(home, monkeypatch):
    """Seen on 30/12/2026: 300 invented bars at 100, five months before a real Bitcoin series at 62,000."""
    real = demo("R", "1h", 400)
    real[["open", "high", "low", "close"]] *= 600
    real["timestamp"] += pd.Timedelta(days=150)
    store("crypto", "coinbase:BTC/USD", "1h", real)
    name = data.safe_name("crypto", "coinbase:BTC/USD", "1h")
    con = connectors.CONNECTORS["crypto"]
    from dataclasses import replace
    monkeypatch.setattr(connectors, "_now", lambda: real["timestamp"].iloc[-1])
    monkeypatch.setitem(connectors.CONNECTORS, "crypto", replace(con, older=lambda *a: iter([demo("X", "1h", 300)])))
    with pytest.raises(ValueError, match="ne ressemblent pas"):
        connectors.lengthen(name, data.source(name))
    assert len(data.load(name)) == 400
