"""London Strategic Edge against a faithful stand-in: the whole history, the daily allowance, and a live session. No network, no real key."""
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from openterminal import alerts, connectors, corridor, data, paper
from openterminal.api import app
from openterminal.engine import backtest
from openterminal.indicators import Cache
from openterminal.strategy import signals

from .fake_lse import FakeLSE

EMA = [{"ind": "EMA", "p": {"timeperiod": n}} for n in (3, 8)]
SPEC = {"name": "x", "family": "t", "long": [{"a": EMA[0], "op": ">", "b": EMA[1]}], "short": [{"a": EMA[0], "op": "<", "b": EMA[1]}], "sl_atr": 1, "tp_atr": 1.5, "atr": 14}
NAME = "lse_forex-EUR_USD_1h"


def done(web, r):
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    for _ in range(1200):
        j = web.get(f"/api/jobs/{jid}").json()
        if j["state"] in ("done", "failed", "cancelled"):
            return j
        time.sleep(0.05)
    raise TimeoutError


@pytest.fixture
def web():
    return TestClient(app)


def truth(s, tf="1h"):
    f = s.bars[s.bars.index < s.now].resample({"1h": "1h", "4h": "4h", "15m": "15min"}[tf]).agg({"open": "first", "close": "last"}).dropna()
    return f[f.index + pd.Timedelta({"15m": "15min"}.get(tf, tf)) <= s.now]


def recent(tf="1h", bars=1000):
    data.save(NAME, connectors.lse("forex:EUR_USD", tf, bars))
    data.set_source(NAME, "lse", "forex:EUR_USD", tf)


def test_ten_years_without_gap_or_double(web, monkeypatch):
    s = FakeLSE("2026-12-30 15:20").plug(monkeypatch)
    recent()
    assert len(data.load(NAME)) == 1000
    before = s.used
    e = web.get(f"/api/datasets/{NAME}/extend/estimate").json()
    assert s.used == before and e["enough"] and 0.25 < e["share"] < 0.35 and e["days"] == 1
    j = done(web, web.post(f"/api/datasets/{NAME}/extend"))
    assert j["state"] == "done" and j["result"]["complete"] and j["result"]["note"] is None
    d, t = data.load(NAME), truth(s)
    assert (d["timestamp"].to_numpy() == t.index.as_unit("ns").tz_convert("UTC").to_numpy()).all() and np.allclose(d["close"], t["close"])
    assert str(d["timestamp"].iloc[0])[:7] in ("2016-12", "2017-01")
    assert abs((s.used - before) / e["rows"] - 1) < 0.05 and max(x[3] for x in s.exports) < 2_500_000
    used = s.used
    j = done(web, web.post(f"/api/datasets/{NAME}/extend"))  # nothing new: only the four days read twice
    assert j["result"]["complete"] and len(data.load(NAME)) == len(t) and s.used - used < 10_000
    s.now += pd.Timedelta(days=1)
    used, asked = s.used, len(s.exports)
    done(web, web.post(f"/api/datasets/{NAME}/extend"))
    assert sum(x[3] for x in s.exports[asked:]) < 20_000 and len(data.load(NAME)) == len(truth(s))


def test_stops_at_the_first_price(web, monkeypatch):
    s = FakeLSE("2026-12-30 15:20", first="2024-06-03").plug(monkeypatch)
    recent()
    done(web, web.post(f"/api/datasets/{NAME}/extend"))
    assert str(data.load(NAME)["timestamp"].iloc[0])[:10] == "2024-06-03" and len(s.exports) < 8


def test_half_of_the_day_is_left_and_the_next_day_goes_on(web, monkeypatch):
    s = FakeLSE("2026-12-30 15:20", per_day=4_000_000).plug(monkeypatch)
    recent()
    e = web.get(f"/api/datasets/{NAME}/extend/estimate").json()
    assert not e["enough"] and e["days"] == 2 and "minuit UTC" in e["say"]
    j = done(web, web.post(f"/api/datasets/{NAME}/extend"))
    r = j["result"]
    assert j["state"] == "done" and not r["complete"] and "minuit UTC" in r["note"] and "gardé depuis le" in r["note"]
    assert 1_000_000 < s.used <= 2_000_000
    first = r["bars"]
    for _ in range(4):
        s.now += pd.Timedelta(days=1)
        r = done(web, web.post(f"/api/datasets/{NAME}/extend"))["result"]
        assert s.used <= 2_000_000
        if r["complete"]:
            break
    d, t = data.load(NAME), truth(s)
    assert r["complete"] and r["bars"] > first and d["timestamp"].iloc[0] < pd.Timestamp("2017-01-03", tz="UTC")  # the ten years of the plan move with the day
    assert len(d) == (t.index >= d["timestamp"].iloc[0]).sum()


def test_the_other_programs_come_first(web, monkeypatch):
    s = FakeLSE("2026-12-30 15:20").plug(monkeypatch)
    recent()
    s.used = 6_300_000
    r = done(web, web.post(f"/api/datasets/{NAME}/extend"))["result"]
    assert not r["complete"] and s.used == 6_300_000
    with pytest.raises(connectors.SourceLimit, match="50%|50 %"):
        connectors.lse("forex:EUR_USD", "1h", 20_000)
    monkeypatch.setenv("OPENTERMINAL_LSE_RESERVE", "0.2")
    assert len(connectors.lse("forex:EUR_USD", "1h", 2000)) == 2000
    s.per_day, s.plan = None, "free"
    connectors._lse_usage.clear()
    with pytest.raises(connectors.SourceLimit, match="ne dit pas"):
        connectors.lse("forex:EUR_USD", "1h", 100)
    s.plan = "pro"
    assert len(connectors.lse("forex:EUR_USD", "1h", 100)) == 100
    assert connectors.lse_estimate("forex:EUR_USD", "1h", "2026-01-01T00:00:00+00:00", "2026-12-30T00:00:00+00:00")["share"] is None


def test_busy_and_queued(monkeypatch):
    s = FakeLSE("2026-12-30 15:20").plug(monkeypatch)
    s.queued, s.refuse = True, [s.no(429, "exports-busy", **{"Retry-After": "7"}), s.no(503, "")]
    assert len(connectors.lse("forex:EUR_USD", "4h", 50)) == 50 and s.slept >= 37


def test_a_partial_answer_is_kept_and_says_so(monkeypatch):
    FakeLSE("2026-12-30 15:20", per_day=2_400_000).plug(monkeypatch)
    df = connectors.lse("forex:EUR_USD", "1h", 60_000)
    assert 10_000 < len(df) < 20_000 and "Historique lu depuis le" in df.attrs["note"]


def test_an_exchange_only_reads_what_is_missing(monkeypatch):
    """Crypto pages by date: the older bars and the few new ones, nothing in between."""
    step, now = 3_600_000, 1_797_000_000_000 // 3_600_000 * 3_600_000 + 60_000
    first, asked = now - 9000 * step, []

    class Exchange:
        timeframes, markets, rateLimit = {"1h": "1h"}, {"A/B": {}}, 0

        def milliseconds(self):
            return now

        def load_markets(self):
            pass

        def fetch_ohlcv(self, pair, tf, since, limit):
            start = max(since, first) // step * step + (step if since % step else 0)
            asked.append(start)
            return [[t, 1.0, 2.0, 0.5, 1.5, t / 1e12] for t in range(start, min(now, start + limit * step), step)]
    monkeypatch.setattr(connectors, "exchange", lambda v: (Exchange(), __import__("threading").Lock()))
    monkeypatch.setattr(connectors, "_now", lambda: pd.Timestamp(now, unit="ms", tz="UTC"))
    monkeypatch.setattr("openterminal.common.datetime", type("D", (), {"now": staticmethod(lambda tz=None: pd.Timestamp(now, unit="ms", tz="UTC"))}))
    data.save("crypto_x", connectors.crypto("okx:A/B", "1h", 3000).iloc[:-20])
    data.set_source("crypto_x", "crypto", "okx:A/B", "1h")
    held = data.load("crypto_x")["timestamp"].iloc[0]
    asked.clear()
    r = connectors.lengthen("crypto_x", data.source("crypto_x"))
    d = data.load("crypto_x")
    assert r["complete"] and len(d) >= 8998 and data.quality(d)["gaps"] == 0 and d["timestamp"].is_unique
    middle = [t for t in asked if held + pd.Timedelta(days=5) < pd.Timestamp(t, unit="ms", tz="UTC") < pd.Timestamp(now, unit="ms", tz="UTC") - pd.Timedelta(days=8)]
    assert not middle


def test_a_split_does_not_break_the_series(monkeypatch):
    s = FakeLSE("2026-12-30 15:20", first="2025-06-02").plug(monkeypatch)
    recent()
    old = data.load(NAME)["close"].iloc[5]
    s.scale = 0.25
    r = connectors.lengthen(NAME, data.source(NAME))
    d = data.load(NAME)
    assert "échelle" in r["note"] and d["close"].pct_change().abs().max() < 0.02 and np.isclose(d["close"], old / 4).any()


# ---------------------------------------------------------------- live

def play(s, sid, until, every=20):
    """The background loop, one turn every 20 seconds."""
    out, v = [], None
    while s.now < pd.Timestamp(until, tz="UTC"):
        s.now += pd.Timedelta(seconds=every)
        a = paper._asked.get(f"paper-{sid}")
        if v is None or a is None or s.now >= a["due"]:  # between two questions, a turn reads the same file
            v = paper.refresh(sid)
        out.append((s.now, v))
    return out


def light(monkeypatch):
    """The account is only computed when a bar arrives: weeks are played in seconds."""
    real, kept = paper.evaluate, {}

    def evaluate(session, bars):
        key = (session["id"], len(bars))
        if key not in kept:
            kept[key] = real(session, bars)
        return kept[key]
    monkeypatch.setattr(paper, "evaluate", evaluate)


def test_a_session_reads_each_closed_bar_once_and_trades(monkeypatch):
    light(monkeypatch)
    s = FakeLSE("2026-12-14 09:07", first="2025-11-03", latency=5).plug(monkeypatch)
    sid = paper.start(SPEC, "lse", "forex:EUR_USD", "15m")
    begun, asked = len(data.load(f"paper-{sid}")), len(s.exports)
    seen = play(s, sid, "2026-12-15 09:07")
    b, t = data.load(f"paper-{sid}"), truth(s, "15m")
    mine = t[t.index >= b["timestamp"].iloc[0]]
    assert (b["timestamp"].to_numpy() == mine.index.to_numpy()).all() and np.allclose(b["close"], mine["close"])  # none missing, none twice, none still forming
    assert len(b) - begun == 96 == len(s.exports) - asked and sum(x[3] for x in s.exports[asked:]) == 96 * 15
    v = seen[-1][1]
    assert len(v["trades"]) > 5 and {x["reason"] for x in v["trades"]} >= {"stop", "target"}
    # the same rules on the same bars, computed apart
    c = Cache(b)
    target, sl, tp, more = signals(SPEC, c)
    target = np.where(b["timestamp"] > pd.Timestamp(paper.sessions()[sid]["start"]), target, 0)  # the open that follows the start bar had already passed
    r = backtest(b, target, sl, tp, more, *paper._money(paper.sessions()[sid]))
    assert v["equity"] == pytest.approx(r.equity[-1])
    for x in v["trades"]:
        assert x["entry_time"] > v["start"]
        if x["reason"] == "stop":
            assert x["exit"] == pytest.approx(x["stop"], rel=1e-3)
        if x["reason"] == "target":
            assert x["exit"] == pytest.approx(x["goal"], rel=1e-3)
    opened = [y["open"] for _, y in seen if y["open"]]
    assert opened and all(o["side"] * (o["entry"] - o["stop"]) > 0 for o in opened)
    # a restart forgets nothing
    paper._asked.clear()
    s.now += pd.Timedelta(seconds=20)
    again = paper.refresh(sid)
    assert again["trades"] == v["trades"] and again["equity"] == v["equity"]


def test_weekend_hole_429_and_empty_quota(monkeypatch):
    light(monkeypatch)
    s = FakeLSE("2026-12-11 19:30", first="2025-11-03").plug(monkeypatch)  # a Friday
    sid = paper.start(SPEC, "lse", "forex:EUR_USD", "1h")
    play(s, sid, "2026-12-11 22:05")
    n, calls = len(data.load(f"paper-{sid}")), len(s.calls)
    play(s, sid, "2026-12-13 21:55", 300)
    h = paper.health(paper.sessions()[sid], b := data.load(f"paper-{sid}"), *_parts(sid, b))
    assert len(s.calls) == calls and h["market_closed"] and h["state"] == "closed" and h["next_bar"][:16] == "2026-12-13T22:00" and h["delay"] == 0
    play(s, sid, "2026-12-14 01:05")
    assert len(data.load(f"paper-{sid}")) == n + 3
    # three hours never quoted
    s.holes = [("2026-12-14 02:00", "2026-12-14 05:00")]
    calls = len(s.calls)
    play(s, sid, "2026-12-14 04:55")
    b = data.load(f"paper-{sid}")
    assert paper.health(paper.sessions()[sid], b, *_parts(sid, b))["state"] == "late" and len(s.calls) - calls < 25
    play(s, sid, "2026-12-14 07:05")
    b = data.load(f"paper-{sid}")
    assert [str(t)[11:13] for t in b["timestamp"].tail(4)] == ["00", "01", "05", "06"]
    # too many requests: a wait, a sentence, then the bar
    s.refuse = [s.no(429, "calls-exhausted", **{"Retry-After": "60"})]
    said = play(s, sid, "2026-12-14 08:00:40")
    b = data.load(f"paper-{sid}")
    h = paper.health(paper.sessions()[sid], b, *_parts(sid, b))
    assert said and h["state"] == "error" and "trop de demandes" in h["errors"][0] and paper.errors[sid]
    play(s, sid, "2026-12-14 08:03")
    assert len(data.load(f"paper-{sid}")) == len(b) + 1 and sid not in paper.errors
    # the day is used up by the other programs: no price is read until midnight, then everything comes back
    s.used, n, asked = 12_500_000, len(data.load(f"paper-{sid}")), len(s.exports)
    connectors._lse_usage.clear()
    play(s, sid, "2026-12-14 23:59", 60)
    b = data.load(f"paper-{sid}")
    h = paper.health(paper.sessions()[sid], b, *_parts(sid, b))
    assert len(s.exports) == asked and len(b) == n and "autres programmes" in h["errors"][0] and h["decision"]
    play(s, sid, "2026-12-15 01:30", 60)
    assert len(data.load(f"paper-{sid}")) == n + 17 and s.used < 2000


def _parts(sid, b):
    res, first, sigs, cache = paper.account(paper.sessions()[sid], b)
    return first, res, sigs, cache


@pytest.mark.parametrize(("tf", "step"), [("1m", 1), ("5m", 5), ("15m", 15), ("1h", 60), ("4h", 240)])
def test_what_a_day_costs(monkeypatch, tf, step):
    monkeypatch.setattr(paper, "evaluate", lambda session, bars: {})
    s = FakeLSE("2026-12-15 00:00:10", first="2025-11-03", latency=3).plug(monkeypatch)
    sid = paper.start(SPEC, "lse", "forex:EUR_USD", tf)
    warm = s.used
    n = len(s.calls)
    part = 4 if tf == "1m" else 1  # six hours are enough for the minutes
    play(s, sid, f"{pd.Timestamp('2026-12-15 00:00:15') + pd.Timedelta(days=1 / part)}")
    rows = sum(x[3] for x in s.exports) - warm
    assert rows * part == 1440 and s.calls[n:].count("/v3/export") * part == 1440 // step and len(s.calls) - n <= (1440 // step + min(1440 // step, 145)) // part + 5
    print(tf, "warm-up", warm, "day", rows * part, "exports", 1440 // step, "calls", (len(s.calls) - n) * part)


def test_the_stored_series_warms_up_a_session(monkeypatch):
    s = FakeLSE("2026-12-15 09:10", first="2025-11-03").plug(monkeypatch)
    recent()
    s.now += pd.Timedelta(hours=2)
    used = s.used
    sid = paper.start(SPEC, "lse", "forex:EUR_USD", "1h")
    assert s.used - used == 120 and paper.sessions()[sid]["start"][:13] == "2026-12-15T10"


def test_chart_follows_closed_bars_only(web, monkeypatch):
    s = FakeLSE("2026-12-15 09:10", first="2025-11-03").plug(monkeypatch)
    recent()
    assert next(c for c in web.get("/api/connectors").json() if c["id"] == "lse")["live"]
    r = web.get(f"/api/datasets/{NAME}/live").json()
    assert r["live"] and r["mode"] == "close" and r["added"] == 0 and r["bar"] is None and r["next_close"][:16] == "2026-12-15T10:00"
    used = s.used
    for _ in range(30):
        s.now += pd.Timedelta(minutes=2)
        web.get(f"/api/datasets/{NAME}/live")
    assert s.used - used == 60 and data.load(NAME)["timestamp"].iloc[-1].hour == 9


def test_an_alert_costs_no_more_than_a_session(web, monkeypatch):
    s = FakeLSE("2026-12-10 09:10", first="2025-11-03").plug(monkeypatch)  # a Thursday
    recent()
    src, asked = data.source(NAME), len(s.exports)
    for k in range(4 * 24 * 12):  # four days with a weekend, a turn every 5 minutes, the chart open next to it
        s.now += pd.Timedelta(minutes=5)
        alerts._update(NAME, src, s.now.to_pydatetime())
        if k % 3 == 0:
            web.get(f"/api/datasets/{NAME}/live")
    b, t = data.load(NAME), truth(s)
    assert (b["timestamp"].to_numpy() == t[t.index >= b["timestamp"].iloc[0]].index.to_numpy()).all()
    assert sum(x[3] for x in s.exports[asked:]) == (len(b) - 1000) * 60 == (len(s.exports) - asked) * 60
    s.used, n = 6_300_000, len(s.exports)
    connectors._lse_usage.clear()
    s.now += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="autres programmes"):
        alerts._update(NAME, src, s.now.to_pydatetime())
    assert len(s.exports) == n


# ---------------------------------------------------------------- what is said

def one(long, bars, **kw):
    spec = {"name": "x", "family": "t", "long": long, "short": [], "sl_atr": 0, "tp_atr": 0, "atr": 14, **kw}
    s = {"id": "s", "connector": "lse", "symbol": "forex:X", "tf": "1h", "spec": spec, "start": bars["timestamp"].iloc[-60].isoformat(), "cash": 10000.0}
    return paper.evaluate(s, bars)["health"]


def test_why_nothing_was_taken(bars):
    up, down = {"a": "close", "op": ">", "b": 0}, {"a": "close", "op": "<", "b": 0}
    late = {"a": {"ind": "HOUR"}, "op": ">", "b": 24}
    assert one([up], bars)["decision"]["reason"] == "in_position" and one([down], bars)["decision"]["reason"] == "no_signal"
    d = one([up, late], bars)["decision"]
    assert d["reason"] == "hours" and d["conditions"] == [{"side": "long", "met": 1, "of": 2}]
    hit = one([up], bars, sl_atr=0.5, tp_atr=0.5)
    assert hit["decision"]["reason"] == "wait_new" and hit["entries"] == 1
    assert one([down], bars, short=[up])["decision"]["reason"] == "in_position"
    assert one([{"a": "close", "op": ">", "b": {"ind": "SMA", "p": {"timeperiod": 5000}}}], bars)["decision"]["reason"] == "warming"
    last = float(bars["close"].iloc[-1])
    just = one([{"a": "close", "op": ">", "b": last - 1e-9}, {"a": "close", "op": "<", "b": last + 1e-9}], bars)["decision"]
    assert (just["reason"], just["action"]) == ("enter_long", "buy")
    assert all(":" not in x and x.endswith(".") for x in paper.SAY.values())


def test_next_bar():
    def ts(start, n, freq):
        return pd.Series(pd.date_range(start, periods=n, freq=freq, tz="UTC"))
    friday = ts("2026-12-11 20:55", 5, "1min").iloc[:5]
    assert str(paper.next_bar(ts("2026-12-11 05:00", 1020, "1min"), 60, "lse", "forex:EUR_USD"))[:16] == "2026-12-13 22:00"
    assert str(paper.next_bar(ts("2026-12-11 05:00", 1020, "1min"), 60, "lse", "crypto:BTCUSDT"))[:16] == "2026-12-11 22:00"
    assert str(paper.next_bar(friday, 60, "crypto", "x"))[:16] == "2026-12-11 21:00"
    days = pd.Series(pd.date_range("2026-10-01", "2026-12-11", freq="B", tz="UTC"))
    assert str(paper.next_bar(days, 86400, "yahoo", "SPY"))[:10] == "2026-12-14"
    hours = pd.Series([t for t in pd.date_range("2026-11-02 14:30", "2026-12-11 21:00", freq="1h", tz="UTC") if t.day_of_week < 5 and 14 <= t.hour < 21])
    assert str(paper.next_bar(hours, 3600, "lse", "us_stocks:SPY"))[:16] == "2026-12-14 14:30"  # the night too


def test_follow_shows_the_open_position_and_its_twin(web, monkeypatch):
    light(monkeypatch)
    s = FakeLSE("2026-12-14 09:07", first="2026-06-01").plug(monkeypatch)
    recent(bars=2000)
    sid = paper.start(SPEC, "lse", "forex:EUR_USD", "1h")
    q = {"kind": "paper", "id": sid, "dataset": NAME}
    empty = web.post("/api/corridor", json=q).json()
    assert (empty["status"], empty["label"], empty["positions"]) == ("early", "Trop tôt pour juger", []) and "Aucun trade" in empty["say"]
    states = set()
    for _ in range(40):
        s.now += pd.Timedelta(hours=1)
        f = web.get(f"/api/paper/{sid}/positions", params={"dataset": NAME}).json()
        v = paper.refresh(sid)
        assert f["result"]["total"] == pytest.approx(v["equity"] - 10_000) == pytest.approx(f["result"]["closed"] + f["result"]["open"], abs=1e-6)
        states.add((f["counts"]["open"], f["counts"]["closed"] > 0))
    assert {x[0] for x in states} == {0, 1}
    r = web.post("/api/corridor", json=q).json()
    assert r["status"] == "early" and r["trades"] == r["counts"]["closed"] < corridor.EARLY and r["backtest"]["source"] == "same"
    assert r["backtest"]["matched"] >= 0.7 * len(r["positions"])
    for p in r["positions"]:
        assert p["match"] in ("same", "extra", "held") and (p["twin"] is None or abs(pd.Timestamp(p["twin"]["entry_time"]) - pd.Timestamp(p["entry_time"])) <= pd.Timedelta(hours=1))
    late = sorted(r["positions"], key=lambda p: pd.Timestamp(p["entry_time"]))[1:]
    assert all(p["match"] != "held" for p in late)  # only the first one can meet a position opened before the session
    assert "trades : " not in r["say"] and all(":" not in x for x in r["notes"])
    assert web.get(f"/api/paper/{sid}/positions").json()["backtest"]["source"] is None


def test_one_trade_is_not_reassuring():
    r = np.random.default_rng(0)
    t = pd.date_range("2025-01-01", periods=101, freq="1D", tz="UTC")
    past = pd.DataFrame({"entry": t, "exit": t + pd.Timedelta(hours=3), "side": 1, "price": 1.0, "out": 1.0, "x": r.normal(0.001, 0.01, 101)})
    a = corridor.study(past.iloc[:100], past.iloc[100:])
    assert (a["status"], a["label"]) == ("early", "Trop tôt pour juger") and a["say"].startswith("1 trade fermé,")
    many = past.iloc[:25].assign(x=-0.05)
    assert corridor.study(past, many.iloc[:10])["status"] == "out"  # a real accident is said at once
