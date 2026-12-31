"""Every connection against a fake server: no network, no real key."""
import json
from datetime import UTC, datetime, timedelta

import httpx
import numpy as np
import pandas as pd
import pytest

from openterminal import analysis, broker, connectors, data, macro, paper, portfolio
from openterminal.indicators import Cache
from openterminal.strategy import library, run


@pytest.fixture
def web(monkeypatch):
    """Sends every httpx call to a function and keeps the requests."""
    seen = []
    real = httpx.Client

    def install(answer):
        def handle(req):
            seen.append(req)
            return answer(req)
        monkeypatch.setattr(httpx, "Client", lambda **kw: real(**{**kw, "transport": httpx.MockTransport(handle)}))
        return seen
    return install


@pytest.fixture
def keys(monkeypatch):
    for k in (*connectors.ALPACA_KEYS, *connectors.OANDA_KEYS, "LSE_API_KEY"):
        monkeypatch.setenv(k, "fake")


def stamps(n, tf=3600):
    end = pd.Timestamp.now(tz="UTC").floor("h")
    return [end - pd.Timedelta(seconds=tf * i) for i in range(n, 0, -1)]


LSE_USAGE = {"plan": "free", "rows": {"used_today": 0, "per_day": 12_500_000}, "data_history": {"first": "2016-01-01"}}


def test_lse_direct_and_queued(web, keys, monkeypatch):
    connectors._lse_usage.clear()
    monkeypatch.setattr(connectors.time, "sleep", lambda s: None)
    csv = "timestamp,open,high,low,close,volume\n" + "\n".join(f"{t.isoformat()},1,2,0.5,1.5,9" for t in stamps(20))
    states = iter(["pending", "ready"])

    def answer(req):
        if req.url.path == "/v3/usage":
            return httpx.Response(200, json=LSE_USAGE)
        if req.url.path == "/v3/export":
            return httpx.Response(202, json={"job_id": "j"}) if "GBP" in str(req.url) else httpx.Response(200, text=csv)
        return httpx.Response(200, text=csv) if req.url.path.endswith("/file") else httpx.Response(200, json={"status": next(states)})
    seen = web(answer)
    assert len(connectors.lse("forex:EUR_USD", "1h", 10)) == 10
    assert len(connectors.lse("forex:GBP_USD", "1h", 10)) == 10
    assert all(r.headers["X-API-Key"] == "fake" and "fake" not in str(r.url) for r in seen)


def test_lse_real_columns_catalogue_and_refusals(web, keys):
    """The columns are those of their documentation: the time holds the whole date, and the day is repeated."""
    rows = "\n".join(f'"{t:%Y-%m-%d %H:%M:%S}",1,2,0.5,1.5,9,3,"{t:%Y-%m-%d}"' for t in stamps(20))

    def answer(req):
        p = req.url.params
        if req.url.path == "/v3/usage":
            return httpx.Response(200, json=LSE_USAGE)
        if req.url.path == "/v3/markets":
            caps = {"candles": True}
            return httpx.Response(200, json={"plan": "free", "markets": [
                {"folder": "forex", "label": "Forex", "pairs": 2, "capabilities": caps, "allowed": True, "enabled": True},
                {"folder": "futures", "label": "Futures", "pairs": 33, "capabilities": caps, "allowed": False, "enabled": True},
                {"folder": "news", "label": "News", "capabilities": {"candles": False}}]})
        if req.url.path == "/v3/pairs":
            assert p.get("q") == "eur" and "market" not in p and (p["offset"], p["limit"]) == ("120", "60")
            return httpx.Response(200, json={"total": 1, "pairs": [{"folder": "forex", "symbol": "EUR_USD", "name": "Euro / US Dollar", "tick_first": "2015-01-02 00:00:00", "active": True}]})
        if p["symbol"] == "NOPE":
            return httpx.Response(429, json={"code": "rows-exhausted", "message": "x"})
        return httpx.Response(200, text='"time","open","high","low","close","volume","trades","date"\n' + rows)
    web(answer)
    df = connectors.lse("forex:EUR_USD", "1h", 10)
    assert len(df) == 10 and df["timestamp"].iloc[-1] == stamps(1)[0]
    assert [(m["id"], m["open"]) for m in connectors.lse_markets()] == [("forex", True), ("futures", False)]
    one = connectors.lse_symbols("", "eur", 120)["symbols"][0]
    assert (one["id"], one["market"], one["from"], one["until"]) == ("forex:EUR_USD", "forex", "2015-01-02", "")
    with pytest.raises(ValueError, match="minuit UTC"):
        connectors.lse("forex:NOPE", "1h", 10)


def test_alpaca_pages(web, keys):
    t = stamps(30)

    def answer(req):
        half = t[15:] if req.url.params.get("page_token") else t[:15]
        return httpx.Response(200, json={"bars": [{"t": x.isoformat(), "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 3} for x in half],
                                         "next_page_token": None if req.url.params.get("page_token") else "p2"})
    seen = web(answer)
    df = connectors.alpaca("spy", "1h", 25)
    assert len(df) == 25 and len(seen) == 2 and data.quality(df)["gaps"] == 0


def test_oanda_pages_backwards_and_skips_the_forming_bar(web, keys):
    t = [x.timestamp() for x in stamps(12)]

    def answer(req):
        to = float(req.url.params.get("to", 1e12))
        rows = [x for x in t if x < to][-5:]
        return httpx.Response(200, json={"candles": [{"time": f"{x:.9f}", "complete": x != t[-1], "volume": 1,
                                                      "mid": {"o": "1", "h": "2", "l": "0.5", "c": "1.5"}} for x in rows]})
    web(answer)
    df = connectors.oanda("EUR_USD", "1h", 10)
    assert len(df) == 10 and data.quality(df)["gaps"] == 0 and df["timestamp"].iloc[-1].timestamp() == t[-2]


def test_rounding_dust_is_accepted_but_not_errors():
    def one(high):
        return pd.DataFrame({"timestamp": ["2025-01-01", "2025-01-02"], "open": [1.0, 1.0], "high": [high, 2.0], "low": [0.5, 0.5], "close": [1.0, 1.5]})
    assert data.normalize(one(1 - 2e-16))["high"][0] == 1.0
    with pytest.raises(ValueError, match="impossible"):
        data.normalize(one(0.999))


# ---------------------------------------------------------------- macro

def test_calendar_formats():
    ics = "BEGIN:VEVENT\r\nSUMMARY:GDP (Third Estimate)\\, 3rd Quar\r\n ter 2027\r\nDTSTART:20271222T133000Z\r\nEND:VEVENT\r\n"
    e = macro.parse_ics(ics, "BEA")[0]
    assert e["title"] == "GDP (Third Estimate), 3rd Quarter 2027" and e["high"] and e["time"].startswith("2027-12-22T13:30")
    raw = b"\xef\xbb\xbf" + json.dumps({"events": [
        {"title": "FOMC Meeting", "type": "FOMC", "month": "2026-07", "days": "28, 29", "time": "2:00 p.m."},
        {"title": "x", "type": "Data", "month": "2026-01", "days": "5", "time": ""}, {"note": "no title"}]}).encode()
    fed = macro.parse_fed(raw)
    assert [x["time"][:16] for x in fed] == ["2026-07-29T18:00", "2026-01-05T05:00"]  # summer and winter time
    assert fed[0]["high"] and fed[1]["all_day"]


def test_fed_meetings_page():
    def row(m, d):
        return f'<div class="fomc-meeting__month col"><strong>{m}</strong></div>\n <div class="fomc-meeting__date col">{d}</div>'
    raw = "<h4><a>2027 FOMC Meetings</a></h4>" + row("January", "26-27") + row("Apr/May", "30-1*") + row("August", "22 (notation vote)")
    assert [e["time"][:16] for e in macro.parse_fomc(raw)] == ["2027-01-27T19:00", "2027-05-01T18:00"]


def test_macro_keeps_the_last_copy_when_the_source_is_down():
    def broken():
        raise ConnectionError("site answered 500")
    assert macro.cached("x", 1, lambda: [1])["data"] == [1]
    old = macro.cached("x", 0, broken)
    assert old["data"] == [1] and old["error"] == "site answered 500"
    assert macro.cached("never", 1, broken)["data"] is None


def test_macro_errors_never_show_the_key(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda *a, **k: httpx.Response(400))
    with pytest.raises(ConnectionError) as e:
        macro._get("https://api.stlouisfed.org/x", {"api_key": "SECRET"})
    assert "SECRET" not in str(e.value)


# ---------------------------------------------------------------- demo orders

class Fake:
    name = "fake"

    def __init__(self):
        self.held, self.equity, self.sent, self.stuck, self.down = 0.0, 10_000.0, [], False, False

    def account(self):
        if self.down:
            raise broker.BrokerError("down")
        return {"equity": self.equity, "currency": "USD", "blocked": False}

    def check(self, s):
        pass

    def position(self, s):
        return self.held

    def flatten(self, s):
        if self.down:
            raise broker.BrokerError("down")
        self.sent.append("flat")
        self.held = self.held if self.stuck else 0.0

    def open(self, symbol, side, size, price, stop, goal, ref):
        self.sent.append((side, size, stop, goal, ref))
        self.held = side * size
        return size


NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)


def view(side, hours=0, stop=2.0, price=100.0):
    return {"next_order": side, "last_bar": (NOW - timedelta(hours=1) + timedelta(hours=hours)).isoformat(), "last_price": price,
            "next_stop": stop, "next_goal": 3.0}


@pytest.fixture
def armed(monkeypatch):
    s = {"id": "s", "connector": "alpaca", "symbol": "SPY", "tf": "1h", "spec": {}}
    monkeypatch.setattr(paper, "sessions", lambda: {"s": s})
    monkeypatch.setattr(paper, "refresh", lambda sid: view(1))
    b = Fake()
    broker.arm("s", 1000, 200, b)
    return b


def go(b, v, hours=0):
    return broker.tick("s", b, v, NOW + timedelta(hours=hours), patience=0)


def test_arming_does_not_join_a_running_move(armed):
    go(armed, view(1, 1), 1)
    assert armed.sent == []
    go(armed, view(-1, 2), 2)
    side, size, stop, goal, ref = armed.sent[0]
    assert side == -1 and size == 10 and stop == 2 and goal == 3  # 1000 allowed / 100


def test_a_new_signal_on_the_same_side_trades_again_once_out(armed):
    go(armed, view(-1, 1), 1)
    go(armed, {**view(-1, 2), "fresh": True}, 2)  # still in: nothing to do
    assert len(armed.sent) == 1
    armed.held = 0  # stopped by the broker
    go(armed, view(-1, 3), 3)  # the old signal still holds: not enough
    assert len(armed.sent) == 1
    go(armed, {**view(-1, 4), "fresh": True}, 4)
    assert len(armed.sent) == 2 and armed.sent[1][0] == -1


def test_one_decision_per_bar_and_risk_size(armed):
    go(armed, view(-1, 1, stop=20), 1)
    go(armed, view(-1, 1, stop=20), 1)
    go(armed, view(1, 1), 1)  # same bar, other answer: ignored
    assert len(armed.sent) == 1 and armed.sent[0][1] == 5  # 1% of 10000 / 20


def test_reversal_closes_first_and_waits(armed):
    go(armed, view(-1, 1), 1)
    armed.stuck = True
    link = go(armed, view(1, 2), 2)
    assert armed.sent[1:] == ["flat"] and "not closed" in link["error"]


def test_a_failed_close_is_tried_again(armed):
    go(armed, view(-1, 1), 1)
    armed.stuck = True
    go(armed, view(0, 2), 2)
    armed.stuck = False
    go(armed, view(0, 2), 2.001)  # too soon
    assert armed.held
    link = go(armed, view(0, 2), 2.1)
    assert armed.held == 0 and armed.sent[1:] == ["flat", "flat"]
    assert not go(armed, view(0, 3), 3)["closing"] and link["armed"]


def test_late_signal_closes_but_never_opens(armed):
    go(armed, view(-1, 1), 1)
    go(armed, view(1, 2), 30)
    assert armed.held == 0 and armed.sent[1:] == ["flat"]


def test_daily_loss_closes_and_disarms(armed):
    go(armed, view(-1, 1), 1)
    armed.equity = 9_800
    link = go(armed, view(-1, 2), 2)
    assert not link["armed"] and armed.held == 0
    go(armed, view(1, 3), 3)
    assert armed.sent[1:] == ["flat"]


def test_the_switch_works_when_the_broker_is_down(armed):
    armed.down = True
    link = broker.disarm("s", True, armed)
    assert not broker.links()["s"]["armed"] and "MAY STILL BE OPEN" in link["error"]


def test_a_failed_order_is_not_repeated(armed, monkeypatch):
    def boom(*a):
        armed.sent.append("try")
        raise broker.BrokerError("refused")
    monkeypatch.setattr(armed, "open", boom)
    assert go(armed, view(-1, 1), 1)["error"] == "refused"
    go(armed, view(-1, 1), 1)
    go(armed, view(-1, 2), 2)
    assert armed.sent == ["try"]


def test_restart_disarms(armed):
    broker.disarm_all()
    assert not broker.links()["s"]["armed"]


def test_only_demo_addresses():
    text = (data.Path(broker.__file__).read_text("utf-8") + data.Path(connectors.__file__).read_text("utf-8"))
    assert "https://api.alpaca.markets" not in text and "api-fxtrade" not in text
    assert broker.ALPACA.startswith("https://paper-api.") and broker.OANDA.startswith("https://api-fxpractice.")


def test_alpaca_waits_for_the_stop_to_be_cancelled(keys):
    seen, open_ = [], [[{"id": "a"}], [{"id": "a"}], []]

    def answer(req):
        seen.append(req.method + req.url.path)
        return httpx.Response(200, json=open_.pop(0) if req.method == "GET" else {})
    b = broker.Alpaca(httpx.MockTransport(answer))
    b.pause = 0
    b.flatten("SPY")
    assert seen == ["GET/v2/orders", "DELETE/v2/orders/a", "GET/v2/orders", "GET/v2/orders", "DELETE/v2/positions/SPY"]


def test_alpaca_order_shape(keys):
    seen = []

    def answer(req):
        seen.append(req)
        return httpx.Response(404 if "positions" in req.url.path else 200, json={})
    b = broker.Alpaca(httpx.MockTransport(answer))
    assert b.position("SPY") == 0
    assert b.open("SPY", 1, 10.9, 100.0, 2.0, 3.0, "id") == 10
    body = json.loads(seen[-1].content)
    assert body["order_class"] == "bracket" and body["stop_loss"]["stop_price"] == "98.00" and body["take_profit"]["limit_price"] == "103.00"
    with pytest.raises(broker.BrokerError):
        b.open("SPY", 1, 0.5, 100.0, 2.0, 0, "id")


def test_oanda_order_shape_and_cancel(keys):
    seen = []

    def answer(req):
        seen.append(req)
        if req.url.path.endswith("/instruments"):
            return httpx.Response(200, json={"instruments": [{"displayPrecision": 5, "tradeUnitsPrecision": 0, "minimumTradeSize": "1"}]})
        return httpx.Response(201, json={"orderCancelTransaction": {"reason": "MARKET_HALTED"}})
    b = broker.Oanda(httpx.MockTransport(answer))
    with pytest.raises(broker.BrokerError, match="MARKET_HALTED"):
        b.open("EUR_USD", -1, 900.7, 1.1, 0.002, 0, "id")
    order = json.loads(seen[-1].content)["order"]
    assert order["units"] == "-900" and order["stopLossOnFill"]["price"] == "1.10200" and "takeProfitOnFill" not in order


# ---------------------------------------------------------------- portfolio and analysis

@pytest.mark.parametrize("method", portfolio.METHODS)
def test_portfolio(cache, method):
    rs = [run(s, cache) for s in library()[:4]]
    p = portfolio.combine(rs, list("abcd"), method)
    w = [i["weight"] for i in p["items"]]
    assert abs(sum(w) - 1) < 1e-9 and min(w) >= -1e-9
    assert np.allclose(np.diag(p["correlation"]), 1) and p["curve"][-1] > 0
    assert abs(sum(i["risk"] for i in p["items"]) - 1) < 1e-9
    if method == "risk_parity":
        assert np.ptp([i["risk"] for i in p["items"]]) < 1e-4


def test_portfolio_weights_ignore_the_test_part(bars):
    rs = [run(s, Cache(bars)) for s in library()[:3]]
    before = portfolio.combine(rs, list("abc"), "min_variance")
    k = int(len(bars) * 0.8)
    rs[0].equity[k:] *= np.linspace(1, 3, len(bars) - k)
    after = portfolio.combine(rs, list("abc"), "min_variance")
    assert [i["weight"] for i in before["items"]] == [i["weight"] for i in after["items"]]


def test_analysis_adds_up(cache):
    r = run(library()[0], cache)
    a = analysis.report(r)
    assert np.prod([1 + m["value"] for m in a["months"]]) == pytest.approx(r.equity[-1] / r.equity[0])
    assert sum(a["hours"]) == pytest.approx(r.trades[:, 6].sum()) == pytest.approx(sum(a["weekdays"]))
    assert min(a["drawdown"]) == pytest.approx(r.metrics["max_drawdown"])


def test_paper_background_loop_survives_a_broken_source(monkeypatch):
    import threading
    stop, ticks = threading.Event(), []
    monkeypatch.setattr(paper, "sessions", lambda: {"bad": {}, "good": {}, "old": {"stopped": "x"}})

    def refresh(sid):
        if sid == "bad":
            raise ConnectionError("no network")
    monkeypatch.setattr(paper, "refresh", refresh)
    paper.follow(stop, lambda sid: (ticks.append(sid), stop.set()), every=0.01)
    assert ticks == ["good"] and "no network" in paper.errors["bad"]


def test_another_local_site_cannot_command_the_terminal():
    from fastapi.testclient import TestClient

    from openterminal.api import app
    c = TestClient(app, base_url="http://localhost:8765")
    for origin, code in (("http://localhost:3000", 403), ("https://evil.example", 403), ("http://localhost:8765", 404)):
        assert c.post("/api/paper/none/disarm", headers={"origin": origin}).status_code == code
