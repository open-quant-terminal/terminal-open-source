"""Order book and trades of Hyperliquid by WebSocket, against made up messages. No network."""
import contextlib
import json
import threading
import time

import pytest

from openterminal import openfeeds as o


@pytest.fixture(autouse=True)
def fresh():
    yield
    for r, _ in o._recorders.values():
        r.stop.set()
    for d in (o._recorders, o._copies):
        d.clear()


def side(first, step, n, size=1.0):
    return [{"px": str(round(first + i * step, 6)), "sz": str(size + i), "n": 1} for i in range(n)]


def book(coin, bid, ask, step, n, size=1.0, ago=300):
    return {"channel": "l2Book", "data": {"coin": coin, "time": int(time.time() * 1000) - ago, "levels": [side(bid, -step, n, size), side(ask, step, n, size)]}}


def trades(coin, *rows):
    return {"channel": "trades", "data": [{"coin": coin, "side": s, "px": str(p), "sz": str(q), "time": t, "tid": i} for i, s, p, q, t in rows]}


CTX = {"channel": "activeAssetCtx", "data": {"coin": "BTC", "ctx": {
    "funding": "0.0000125", "openInterest": "100", "prevDayPx": "48000", "dayNtlVlm": "2000000", "markPx": "48480", "oraclePx": "48500", "impactPxs": ["1", "2"]}}}


def test_steps_follow_the_size_of_the_price():
    assert o.hyper_steps(48738) == (10, {"nSigFigs": 4}, 100)
    assert o.hyper_steps(7348)[:2] == (1, {"nSigFigs": 4})
    assert o.hyper_steps(1700)[:2] == (0.5, {"nSigFigs": 5, "mantissa": 5})
    assert o.hyper_steps(1.0)[:2] == (0.0002, {"nSigFigs": 5, "mantissa": 2})
    assert o.hyper_steps(0.0731)[0] == pytest.approx(0.00001)


def test_fresh_levels_replace_the_old_ones_up_to_their_edge():
    deep = [[100, 1], [99, 1], [98, 1], [97, 1]]
    assert o.merge(deep, [[101, 5], [99, 7]], False) == [[101, 5], [99, 7], [98, 1], [97, 1]]
    assert o.merge([[101, 1], [102, 1], [103, 1]], [[102, 4]], True) == [[102, 4], [103, 1]]  # the best offer was taken: it is gone
    assert o.merge(deep, [], False) == deep


def test_messages_become_a_book_a_tape_and_figures():
    r = o.HyperRecorder("BTC", 48485)
    r.EVERY = -1  # a photo at each message, whatever the rounding of the clock
    r.take(book("BTC", 48480, 48490, 10, 20))
    r.take(book("BTC", 48400, 48500, 100, 20, size=50))
    r.take({"channel": "bbo", "data": {"coin": "BTC", "time": int(time.time() * 1000), "bbo": [{"px": "48484", "sz": "1"}, {"px": "48486", "sz": "1"}]}})
    r.take(book("BTC", 48480, 48490, 10, 5, size=9))
    r.take(book("ETH", 1, 2, 1, 20))
    r.take(CTX)
    t = int(time.time() // 60 * 60000)
    r.take(trades("BTC", (2, "A", 48484, 0.5, t + 5), (1, "B", 48486, 2, t + 1)))
    r.take(trades("BTC", (2, "A", 48484, 0.5, t + 5), (3, "B", 48486, 1, t + 9)))
    a = r.read(0)
    s = a["books"][-1]
    assert (s["bid"], s["ask"], s["mid"]) == (48484, 48486, 48485) and s["bids"][:2] == [[48480, 9], [48470, 10]] and len(s["bids"]) == len(s["asks"]) == 20
    assert s["bids"][5] == [48430, 6]  # beyond the five fresh levels, the last full book
    assert (a["step"], a["unit"], a["how"], a["error"], a["holes"]) == (10, "BTC", "websocket", None, 0) and 0 <= a["delay_ms"] < 2000
    assert a["trades"] == [[t + 1, 48486, 2, 1], [t + 5, 48484, 0.5, -1], [t + 9, 48486, 1, 1]] and a["trade"] == 3
    assert r.read(a["now"], 2)["trades"] == [[t + 9, 48486, 1, 1]] and not r.read(a["now"], 3)["trades"]
    assert len(r.read(0, 99)["trades"]) == 3  # a number from before a restart: everything again
    assert a["footprint"][0]["buy"] == 3 and a["footprint"][0]["delta"] == 2.5
    f = a["facts"]
    assert (f["oi_usd"], f["volume_usd"], f["oracle"]) == (4848000, 2000000, 48500) and f["day_pct"] == pytest.approx(1) and f["year_pct"] == pytest.approx(0.00125 * 8760)
    assert a["near"]["0.1"] and a["near"]["1"] and a["near"]["0.5"] is None  # the fine book stops before, and the coarse one is too coarse at that distance


def test_a_cut_line_says_what_it_missed():
    r = o.HyperRecorder("xyz:SP500", 7348)
    t = int(time.time() // 60 * 60000)
    r.take(trades("xyz:SP500", (1, "B", 7348, 1, t)))
    r.take(trades("xyz:SP500", (2, "B", 7348, 1, t + 1)))
    r.joined = False
    r.take(trades("xyz:SP500", (2, "B", 7348, 1, t + 1), (3, "A", 7348, 1, t + 2)))
    assert r.holes == 0
    r.joined = False
    r.take(trades("xyz:SP500", (9, "B", 7348, 1, t + 5)))
    assert r.holes == 1 and r.read(0)["unit"] == "SP500"


class Line:
    def __init__(self, messages):
        self.messages, self.sent = list(messages), []

    def send(self, m):
        self.sent.append(json.loads(m))

    def recv(self, timeout=None):
        if not self.messages:
            raise ConnectionError
        return json.dumps(self.messages.pop(0))


def test_the_line_is_opened_again_and_closed_when_nobody_looks(monkeypatch):
    lines, closed = [], []

    @contextlib.contextmanager
    def line():
        lines.append(Line([book("BTC", 48480, 48490, 10, 20)]))
        try:
            yield lines[-1]
        finally:
            closed.append(1)
    monkeypatch.setattr(o, "hyper_line", line)
    monkeypatch.setattr(o, "hyper_book", lambda coin: {"mid": 48485.0})
    monkeypatch.setattr(o.HyperRecorder, "IDLE", 1.6)
    o.flow("hyperliquid", "btc")
    r, thread = o._recorders[("hyperliquid", "BTC")]
    time.sleep(0.3)
    assert o.flow("hyperliquid", "BTC")["books"] and r.error  # cut after its only message
    time.sleep(1)
    assert len(lines) >= 2 and {m["subscription"]["type"] for m in lines[0].sent} == {"l2Book", "bbo", "trades", "activeAssetCtx"}
    thread.join(5)
    assert not thread.is_alive() and len(closed) == len(lines)


def test_a_fourth_market_takes_the_place_of_the_one_left(monkeypatch):
    class Quiet(o.Recorder):
        def __init__(self, ago):
            self.asked, self.stop = time.monotonic() - ago, threading.Event()

        def run(self):
            self.stop.wait(5)
    a = [o._settle(("x", str(i)), lambda ago=ago: Quiet(ago)) for i, ago in enumerate((1, 30, 2))]
    o._settle(("x", "new"), lambda: Quiet(0))
    assert a[1].stop.is_set() and not a[0].stop.is_set() and ("x", "1") not in o._recorders
    with pytest.raises(ValueError, match="Trois marchés"):
        o._settle(("x", "more"), lambda: Quiet(0))


def test_older_trades_join_the_ones_known():
    class Venue:
        markets = {"BTC/USDT": {}}

        def fetch_trades(self, pair, limit=None, params=None):
            start = params["fromId"] if params else 5000
            return [{"id": str(i), "timestamp": now - (6000 - i) * 100, "price": 100.0, "amount": 1.0, "side": "buy"} for i in range(start, min(start + 1000, 6000))]
    now = int(time.time() * 1000)
    r = o.Recorder("binance", "BTC/USDT", Venue(), threading.Lock())
    r.step = 0.02
    r.trades()
    r.extras()
    got = [t[0] for t in r.read(0)["trades"]]
    assert len(got) == len(set(got)) == 6000 and min(got) == now - 600000 and r.last_id == "5999" and r.holes == 0
