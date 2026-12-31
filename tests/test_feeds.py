"""Data vendors, CFD brokers and futures platforms against fake servers that answer like the real ones. No network, no real key."""
import json
import sys
import threading
import types
from datetime import UTC, datetime, timedelta

import httpx
import numpy as np
import pandas as pd
import pytest

from openterminal import common, connectors, data, feeds
from tests.test_connections import web  # noqa: F401


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    feeds.TOKENS.clear()
    for c in connectors.CONNECTORS.values():
        for k in c.keys:
            monkeypatch.setenv(k, "7" if k in ("TRADOVATE_CID", "CTRADER_ACCOUNT_ID") else f"secret-{k}")
    yield
    feeds.TOKENS.clear()


def times(n=30, step=3600):
    end = pd.Timestamp.now(tz="UTC").floor("h")
    return [end - pd.Timedelta(seconds=step * i) for i in range(n - 1, -1, -1)]  # the last one is still forming


def ms(t):
    return int(t.timestamp() * 1000)


def ok(df, n=29):
    assert len(df) == n and list(df.columns) == data.COLUMNS
    assert df["timestamp"].iloc[-1] == times()[-2]
    assert df[["open", "high", "low", "close"]].iloc[0].tolist() == [1, 2, 0.5, 1.5]


def test_vendors(web):  # noqa: F811
    T, bar = times(), {"open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 3}
    text = {k: str(v) for k, v in bar.items()}
    ny = [t.tz_convert("America/New_York") for t in T]

    def answer(r):
        host, path = r.url.host, r.url.path
        if host == "api.twelvedata.com":
            return httpx.Response(200, json={"status": "ok", "values": [{"datetime": f"{t:%Y-%m-%d %H:%M:%S}", **text} for t in reversed(T)]})
        if host == "api.massive.com":
            half = T[15:] if r.url.params.get("cursor") else T[:15]
            d = {"results": [{"t": ms(t), "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 3} for t in half]}
            return httpx.Response(200, json=d if r.url.params.get("cursor") else {**d, "next_url": f"https://api.massive.com{path}?cursor=x"})
        if host == "api.tiingo.com":
            rows = [{"date": t.isoformat(), **bar} for t in T]
            return httpx.Response(200, json=[{"priceData": rows}] if "crypto" in path else rows)
        if host == "eodhd.com":
            return httpx.Response(200, json=[{"timestamp": int(t.timestamp()), **bar} for t in T])
        if host == "www.alphavantage.co":
            rows = {f"{t:%Y-%m-%d %H:%M:%S}": {f"{i}. {k}": v for i, (k, v) in enumerate(text.items(), 1)} for t in ny}
            return httpx.Response(200, json={"Meta Data": {}, "Time Series (60min)": rows})
        if path == "/v0/metadata.get_dataset_range":
            return httpx.Response(200, json={"start": "2010-06-06T00:00:00.000000000Z", "end": f"{T[-1]:%Y-%m-%dT%H:%M:%S}.000000000Z"})
        q = dict(httpx.QueryParams(r.content.decode()))
        a = pd.Timestamp(q["start"], tz="UTC")
        b = pd.Timestamp(q["end"], tz="UTC") if "end" in q else a + pd.Timedelta(minutes=1)  # as their documentation says
        return httpx.Response(200, text="\n".join(json.dumps({"hd": {"ts_event": f"{t:%Y-%m-%dT%H:%M:%S}.000000000Z"}, **text}) for t in T if a <= t < b))
    seen = web(answer)
    for name, symbols in {"twelvedata": ["AAPL"], "massive": ["AAPL", "C:EURUSD"], "tiingo": ["AAPL", "fx:eurusd", "crypto:btcusd"], "eodhd": ["AAPL.US"],
                          "alphavantage": ["IBM"], "databento": ["NQ.v.0", "NQH7"]}.items():
        for s in symbols:
            ok(connectors.CONNECTORS[name].fetch(s, "1h", 100))
    assert {r.url.host for r in seen} == {"api.twelvedata.com", "api.massive.com", "api.tiingo.com", "eodhd.com", "www.alphavantage.co", "hist.databento.com"}
    form = seen[-1].content.decode()
    assert "stype_in=raw_symbol" in form and "NQH7" in form


def test_eodhd_adjusts_the_whole_bar(web):  # noqa: F811
    web(lambda r: httpx.Response(200, json=[{"date": f"2024-01-0{d}", "open": 100, "high": 120, "low": 80, "close": 100, "adjusted_close": 25, "volume": 1}
                                            for d in (2, 3)]))
    assert feeds.eodhd("AAPL.US", "1d", 100)[["open", "high", "low", "close"]].iloc[0].tolist() == [25, 30, 20, 25]


def test_resample_and_forming_bar(web):  # noqa: F811
    t = pd.date_range("2025-01-06 08:00", periods=8, freq="1h", tz="UTC")
    d = pd.DataFrame({"timestamp": t, "open": range(1, 9), "high": range(11, 19), "low": np.arange(1, 9) / 10, "close": range(2, 10), "volume": 1.0})
    r = feeds.resample(d, "4h")
    assert r["timestamp"].dt.hour.tolist() == [8, 12] and r.iloc[0, 1:].tolist() == [1, 14, 0.1, 5, 4]
    T = times()
    web(lambda r: httpx.Response(200, json=[{"timestamp": int(x.timestamp()), "open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 3} for x in T]))
    token = common.forming.set(True)
    try:
        assert feeds.eodhd("AAPL.US", "1h", 100)["timestamp"].iloc[-1] == T[-1]
    finally:
        common.forming.reset(token)
    assert feeds.eodhd("AAPL.US", "1h", 100)["timestamp"].iloc[-1] == T[-2]


def test_capital_and_ig(web):  # noqa: F811
    T, side = times(), lambda v: {"bid": v - 0.1, "ask": v + 0.1}

    def answer(r):
        if r.method == "POST":
            if "demo" in r.url.host and r.url.host.endswith("ig.com"):
                return httpx.Response(401, json={"errorCode": "error.security.invalid-details"})  # real account: the second address answers
            return httpx.Response(200, json={}, headers={"CST": "c", "X-SECURITY-TOKEN": "x"})
        assert r.headers["CST"] == "c" and r.headers["X-SECURITY-TOKEN"] == "x"
        lo, hi = (pd.Timestamp(r.url.params[k], tz="UTC") if k in r.url.params else None for k in ("from", "to"))
        rows = [t for t in T if lo is None or lo <= t <= hi]
        if not rows:
            return httpx.Response(404, json={"errorCode": "error.prices.not-found"})
        return httpx.Response(200, json={"prices": [{"snapshotTimeUTC": f"{t:%Y-%m-%dT%H:%M:%S}", "openPrice": side(1), "highPrice": side(2), "lowPrice": side(0.5),
                                                     "closePrice": side(1.5), "lastTradedVolume": 3} for t in rows]})
    seen = web(answer)
    ok(feeds.capital("EURUSD", "1h", 100).round(9))
    ok(feeds.ig("CS.D.EURUSD.CFD.IP", "1h", 100).round(9))
    feeds.ig("CS.D.EURUSD.CFD.IP", "1h", 100)
    posts = [r.url.host for r in seen if r.method == "POST"]
    assert posts == ["demo-api-capital.backend-capital.com", "demo-api.ig.com", "api.ig.com"]  # one login, reused


def test_a_refused_login_is_not_repeated(web, monkeypatch):  # noqa: F811
    seen = web(lambda r: httpx.Response(200, json={"success": False, "errorCode": 3}))
    for _ in range(5):
        with pytest.raises(feeds.FeedError, match="wrong username"):
            feeds.topstep("NQ", "1h", 100)
    assert len(seen) == 1
    connectors.set_key("TOPSTEPX_API_KEY", "new")
    with pytest.raises(feeds.FeedError):
        feeds.topstep("NQ", "1h", 100)
    assert len(seen) == 2


def test_tradelocker(web):  # noqa: F811
    T = times()

    def answer(r):
        p = r.url.path
        if p.endswith("/token"):
            return httpx.Response(201, json={"accessToken": "a", "refreshToken": "b"})
        assert r.headers["Authorization"] == "Bearer a"
        if p.endswith("/all-accounts"):
            return httpx.Response(200, json={"accounts": [{"id": "9", "accNum": "2", "status": "ACTIVE"}]})
        assert r.headers["accNum"] == "2"
        if p.endswith("/9/instruments"):
            return httpx.Response(200, json={"d": {"instruments": [{"name": "EURUSD", "tradableInstrumentId": 5, "routes": [{"id": 1, "type": "TRADE"}, {"id": 8, "type": "INFO"}]}]}})
        assert r.url.params["routeId"] == "8" and r.url.params["resolution"] == "1H"
        return httpx.Response(200, json={"d": {"barDetails": [{"t": ms(t), "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 3} for t in T]}})
    web(answer)
    ok(feeds.tradelocker("eurusd", "1h", 100))
    with pytest.raises(feeds.FeedError, match="EURUSD"):
        feeds.tradelocker("EURCHF", "1h", 100)


def test_topstep_picks_the_active_contract(web):  # noqa: F811
    T = times()

    def answer(r):
        body = json.loads(r.content)
        if r.url.path.endswith("loginKey"):
            return httpx.Response(200, json={"success": True, "token": "t", "errorCode": 0})
        if r.url.path.endswith("search"):
            return httpx.Response(200, json={"contracts": [{"id": "CON.MNQ", "name": "MNQH7", "activeContract": True}, {"id": "CON.OLD", "name": "NQZ6", "activeContract": False},
                                                           {"id": "CON.NQ", "name": "NQH7", "activeContract": True}]})
        assert body["contractId"] == "CON.NQ" and (body["unit"], body["unitNumber"]) == (3, 1)
        return httpx.Response(200, json={"success": True, "bars": [{"t": t.isoformat(), "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 3} for t in reversed(T)]})
    web(answer)
    ok(feeds.topstep("NQ", "1h", 100))


@pytest.fixture
def socket(monkeypatch):
    """A real WebSocket server on this computer."""
    from websockets.sync.client import connect
    from websockets.sync.server import serve
    servers = []

    def install(talk):
        s = serve(talk, "127.0.0.1", 0)
        servers.append(s)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        monkeypatch.setattr(feeds, "connect_ws", lambda url: connect(f"ws://127.0.0.1:{s.socket.getsockname()[1]}"))
    yield install
    for s in servers:
        s.shutdown()


def test_tradovate(web, socket):  # noqa: F811
    T = times()
    web(lambda r: httpx.Response(200, json={"accessToken": "a", "mdAccessToken": "md"}))

    def talk(ws):
        ws.send("o")
        assert ws.recv() == "authorize\n1\n\nmd"
        ws.send("h")
        ws.send('a[{"s":200,"i":1}]')
        got = [ws.recv(), ws.recv()]
        ask = json.loads(next(g for g in got if g.startswith("md/getChart")).split("\n")[3])
        assert ask["symbol"] == "MNQH7" and ask["chartDescription"]["elementSize"] == 60
        rows = [{"timestamp": t.isoformat(), "open": 1, "high": 2, "low": 0.5, "close": 1.5, "upVolume": 2, "downVolume": 1} for t in T]
        ws.send("a" + json.dumps([{"s": 200, "i": 2, "d": {"historicalId": 1}}]))
        ws.send("a" + json.dumps([{"e": "chart", "d": {"charts": [{"id": 1, "bars": rows}]}}]))
        ws.send("a" + json.dumps([{"e": "chart", "d": {"charts": [{"id": 1, "eoh": True}]}}]))
    socket(talk)
    ok(feeds.tradovate("mnqh7", "1h", 100))


def test_tradovate_without_market_data(web, socket):  # noqa: F811
    web(lambda r: httpx.Response(200, json={"accessToken": "a", "mdAccessToken": "md"}))

    def talk(ws):
        ws.send("o")
        ws.recv()
        ws.send('a[{"s":200,"i":1}]')
        ws.recv()
        ws.send('a[{"s":200,"i":2,"d":{"errorText":"Symbol is inaccessible","errorCode":"UnknownSymbol"}}]')
    socket(talk)
    with pytest.raises(feeds.FeedError, match="inaccessible"):
        feeds.tradovate("MNQH7", "1h", 100)


def test_ctrader(socket):
    T, seen = times(), []

    def talk(ws):
        for raw in ws:
            m = json.loads(raw)
            kind, p = m["payloadType"], m["payload"]
            seen.append(kind)
            back = {}
            if kind == 2114:
                back = {"symbol": [{"symbolId": 4, "symbolName": "EURUSD"}]}
            if kind == 2137:
                assert p["symbolId"] == 4 and p["period"] == 9
                inside = [t for t in T if p["fromTimestamp"] <= ms(t) <= p["toTimestamp"]]
                back = {"trendbar": [{"utcTimestampInMinutes": int(t.timestamp() / 60), "low": "50000", "deltaOpen": "50000", "deltaHigh": "150000", "deltaClose": "100000",
                                      "volume": "3"} for t in inside]}
            ws.send(json.dumps({"payloadType": 51, "payload": {}}))  # heartbeat in the middle
            ws.send(json.dumps({"clientMsgId": m["clientMsgId"], "payloadType": kind + 1, "payload": back}))
    socket(talk)
    ok(feeds.ctrader("EURUSD", "1h", 100))
    assert seen[:4] == [2100, 2102, 2114, 2137]


def test_ctrader_refusal_is_not_repeated(socket):
    seen = []

    def talk(ws):
        for raw in ws:
            seen.append(1)
            ws.send(json.dumps({"clientMsgId": json.loads(raw)["clientMsgId"], "payloadType": 2142, "payload": {"errorCode": "CH_CLIENT_AUTH_FAILURE"}}))
    socket(talk)
    for _ in range(3):
        with pytest.raises(feeds.FeedError, match="AUTH_FAILURE"):
            feeds.ctrader("EURUSD", "1h", 100)
    assert len(seen) == 2  # demo, then live, then never again until the key changes


def bridge_file(folder, name, T, end=True):
    body = "time,open,high,low,close,volume\r\n" + "".join(f"{int(t.timestamp())},1,2,0.5,1.5,3\r\n" for t in T)
    (folder / name).write_text(body + ("#end\r\n" if end else ""))


def test_metatrader_bridge(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENTERMINAL_MT_FOLDER", str(tmp_path / "mt"))
    (tmp_path / "mt").mkdir()
    with pytest.raises(feeds.FeedError, match="Expert Advisor"):
        feeds.metatrader("EURUSD", "1h", 100)
    bridge_file(tmp_path / "mt", "EURUSD.pro_1h.csv", times())
    ok(feeds.metatrader("eurusd.PRO", "1h", 100))
    bridge_file(tmp_path / "mt", "BTC_USD_1h.csv", times(), end=False)
    monkeypatch.setattr(feeds.time, "sleep", lambda s: None)
    with pytest.raises(feeds.FeedError, match="incomplete"):
        feeds.metatrader("BTC/USD", "1h", 100)


def test_rithmic_bars_carry_their_start():
    t = times()[3]
    bar = {"open_price": 1, "high_price": 2, "low_price": 0.5, "close_price": 1.5, "volume": 3}
    assert feeds.rithmic_rows([{"marker": int(t.timestamp()) + 3600, **bar}], "1h")[0]["timestamp"] == t
    assert feeds.rithmic_rows([{"marker": 20260115, **bar}], "1d")[0]["timestamp"] == datetime(2026, 1, 15, tzinfo=UTC)


def test_interactive_brokers(monkeypatch):
    T, asked = times(), {}

    class IB:
        async def connectAsync(self, host, port, clientId, timeout, readonly):
            assert readonly
            if port != 4002:
                raise ConnectionRefusedError

        async def qualifyContractsAsync(self, c):
            asked["contract"] = c

        async def reqHistoricalDataAsync(self, c, end, length, size, what, rth, fmt, timeout):
            asked.update(length=length, size=size, what=what)
            return [types.SimpleNamespace(date=t.to_pydatetime(), open=1, high=2, low=0.5, close=1.5, volume=3) for t in T]

        def disconnect(self):
            asked["closed"] = True
    fake = types.SimpleNamespace(IB=IB, Forex=lambda n: ("FX", n), ContFuture=lambda n, e: ("FUT", n, e), Stock=lambda *a: a)
    monkeypatch.setitem(sys.modules, "ib_async", fake)
    ok(feeds.interactive("FUT:NQ@CME", "1h", 100))
    assert asked["contract"] == ("FUT", "NQ", "CME") and asked["what"] == "TRADES" and asked["closed"]
    feeds.interactive("FX:EURUSD", "1h", 100)
    assert asked["what"] == "MIDPOINT"


@pytest.mark.parametrize("status", [401, 429, 500])
def test_errors_are_sentences_and_never_show_a_secret(web, status):  # noqa: F811
    web(lambda r: httpx.Response(status, json={"message": "no"}))
    for name in ("twelvedata", "massive", "tiingo", "eodhd", "alphavantage", "databento", "capital", "ig", "tradelocker", "topstep", "tradovate"):
        c = connectors.CONNECTORS[name]
        with pytest.raises(feeds.FeedError) as e:
            c.fetch(c.example, "1h", 100)
        assert "secret" not in str(e.value) and "http" not in str(e.value)


def test_unreachable(web):  # noqa: F811
    def down(r):
        raise httpx.ConnectError("no route")
    web(down)
    for name in ("twelvedata", "databento", "capital", "tradovate"):
        with pytest.raises(feeds.FeedError, match="cannot be reached"):
            connectors.CONNECTORS[name].fetch(connectors.CONNECTORS[name].example, "1h", 100)


def test_live_endpoint_keeps_finished_bars_only(monkeypatch):
    from fastapi.testclient import TestClient

    from openterminal.api import app
    now = pd.Timestamp.now(tz="UTC").floor("min")
    grid = pd.date_range(now - timedelta(minutes=200), now, freq="1min")
    full = pd.DataFrame({"timestamp": grid, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 1.0})
    con = connectors.CONNECTORS["crypto"]
    monkeypatch.setitem(connectors.CONNECTORS, "crypto", connectors.Connector(**{**con.__dict__, "fetch": lambda s, tf, n: common.closed_only(full, tf).tail(n)}))
    data.save("live", full.iloc[:-5])
    web_ = TestClient(app)
    assert web_.get("/api/datasets/live/live").json() == {"live": False}
    data.set_source("live", "crypto", "x:Y", "1m")
    r = web_.get("/api/datasets/live/live").json()
    assert r["added"] == 4 and r["bar"]["time"] == int(now.timestamp())
    assert data.load("live")["timestamp"].iloc[-1] == grid[-2]
    r = web_.post("/api/connectors/crypto/test", json={"symbol": "x:Y"}).json()
    assert r["bars"] == 100 and r["price"] == 1.5


# ---------------------------------------------------------------- free archives

def bi5(rows, point=1e5):
    import lzma
    a = np.array([(t, round(o * point), round(c * point), round(low * point), round(h * point), v) for t, o, h, low, c, v in rows], feeds._BAR)
    return lzma.compress(a.tobytes(), format=lzma.FORMAT_ALONE)


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(feeds.time, "sleep", lambda s: None)
    feeds._duka_http.clear()
    yield
    feeds._duka_http.clear()


def test_dukascopy_reads_the_archive(web, quick):  # noqa: F811
    today = datetime.now(UTC).date()

    def answer(r):
        y, m, *rest = r.url.path.split("/")[3:]
        if rest[0].startswith("BID_candles_hour"):  # the last bar of each month is far away from the others on purpose
            return httpx.Response(200, content=bi5([(0, 1.0, 1.2, 0.9, 1.1, 5), (3600, 1.1, 1.1, 1.1, 1.1, 0), (7200, 1.1, 1.3, 1.0, 1.2, 7)]))
        if datetime(int(y), int(m) + 1, int(rest[0]), tzinfo=UTC).date() == today:
            return httpx.Response(404)
        return httpx.Response(200, content=bi5([(0, 1.0, 1.2, 0.9, 1.1, 5), (60, 1.1, 1.1, 1.1, 1.1, 0), (120, 1.1, 1.3, 1.0, 1.2, 7)]))
    seen = web(answer)
    d = feeds.dukascopy("eur/usd", "1m", 5)
    assert len(d) == 5 and d["timestamp"].iloc[-1].strftime("%H:%M") == "00:02" and d["timestamp"].iloc[-1].date() < today
    assert d.iloc[-1, 1:].tolist() == [1.1, 1.3, 1.0, 1.2, 7] and (d["volume"] > 0).all()  # the flat minute without a quote is not a bar
    assert not any(r.url.path.split("/")[4:6] == ["00", "00"] for r in seen) and all(int(r.url.path.split("/")[4]) < 12 for r in seen)  # months start at 00
    assert all(datetime(int(r.url.path.split("/")[3]), int(r.url.path.split("/")[4]) + 1, int(r.url.path.split("/")[5])).weekday() != 5 for r in seen)
    before = len(seen)
    feeds.dukascopy("EURUSD", "1m", 5)
    assert len(seen) - before <= 2  # finished days come from the disk
    h = feeds.dukascopy("EURUSD", "4h", 60)
    assert h.iloc[-1, 1:].tolist() == [1.0, 1.3, 0.9, 1.2, 12] and (h["timestamp"].dt.hour % 4 == 0).all()
    assert all("terminal-open-source" in r.headers["user-agent"] for r in seen)


def test_dukascopy_gives_five_days_a_week(web, quick):  # noqa: F811
    def answer(r):
        y, m, *rest = r.url.path.split("/")[3:]
        if not rest[0].startswith("BID_candles_hour"):
            return httpx.Response(404)
        rows = []
        for t in pd.date_range(f"{y}-{int(m) + 1:02d}-01", periods=pd.Period(f"{y}-{int(m) + 1:02d}").days_in_month * 24, freq="1h"):
            if t.weekday() < 4 or t.weekday() == 4 and t.hour < 22 or t.weekday() == 6 and t.hour >= 22:
                k = 1.5 if t.weekday() == 6 else 1.0  # Sunday evening opens higher
                rows.append((int((t - t.replace(day=1, hour=0)).total_seconds()), k, k, k, k, 1))
        return httpx.Response(200, content=bi5(rows))
    web(answer)
    d = feeds.dukascopy("EURUSD", "1d", 40)
    assert len(d) == 40 and set(d["timestamp"].dt.dayofweek) == {0, 1, 2, 3, 4}
    monday = d[d["timestamp"].dt.dayofweek == 0].iloc[-1]
    assert (monday["open"], monday["high"], monday["close"], monday["volume"]) == (1.5, 1.5, 1.0, 26)


def test_splits_are_undone_and_crashes_are_not():
    t = [0, 3600, 90000, 93600, 180000, 183600]

    def series(p):
        return pd.DataFrame({"timestamp": t, "open": p, "high": p, "low": p, "close": p, "volume": 10.0})
    d = feeds.undo_splits(series([1000.0, 1010, 100, 101, 34, 34]))  # ten for one, then three for one
    assert d["close"].round(2).tolist() == [33.33, 33.67, 33.33, 33.67, 34, 34] and d["volume"].tolist() == [300, 300, 30, 30, 10, 10]
    assert feeds.undo_splits(series([1.0, 1, 10, 10, 10, 10]))["close"].tolist() == [10.0] * 6  # one for ten
    for crash in ([100.0, 40, 40, 40, 40, 40], [100.0, 100, 41, 41, 41, 41], [100.0, 100, 130, 130, 130, 130]):  # inside a session, no whole ratio, a real rise
        assert feeds.undo_splits(series(crash))["close"].tolist() == crash


def test_dukascopy_says_why_it_fails(web, quick, monkeypatch):  # noqa: F811
    seen = web(lambda r: httpx.Response(503))
    with pytest.raises(feeds.FeedError, match="saturé"):
        feeds.dukascopy("XAUUSD", "1h", 100)
    assert len(seen) == 6
    web(lambda r: httpx.Response(403))
    feeds._duka_http.clear()
    with pytest.raises(feeds.FeedError, match="refuse"):
        feeds.dukascopy("XAUUSD", "1h", 100)
    web(lambda r: httpx.Response(200, content=b"not a file"))
    feeds._duka_http.clear()
    with pytest.raises(feeds.FeedError, match="abîmé"):
        feeds.dukascopy("XAUUSD", "1h", 100)
    with pytest.raises(feeds.FeedError, match="ne connaît pas"):
        feeds.dukascopy("NOPE", "1h", 100)


def zipped(rows, title=False):
    import io
    import zipfile
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("x.csv", ("open_time,open,high,low,close,volume,close_time\n" if title else "") + "\n".join(",".join(map(str, r)) + ",0" for r in rows))
    return f.getvalue()


def test_binance_archive(web, quick):  # noqa: F811
    today = datetime.now(UTC).date()

    def answer(r):
        name = r.url.path.split("/")[-1]
        stamp = name[:-4].split("-1h-")[1]
        whole = len(stamp) == 7
        assert whole == ("/monthly/" in r.url.path) and stamp < f"{today}"
        start = pd.Timestamp(stamp + ("-01" if whole else ""), tz="UTC")
        if start < pd.Timestamp(today, tz="UTC") - pd.Timedelta(days=200):
            return httpx.Response(404)
        n = start.days_in_month * 24 if whole else 24
        unit = 10**3 if "futures" in r.url.path else 10**6
        return httpx.Response(200, content=zipped([(int(t.timestamp()) * unit, 1, 2, 0.5, 1.5, 3) for t in pd.date_range(start, periods=n, freq="1h")], "futures" in r.url.path))
    seen = web(answer)
    for symbol, folder in (("BTC/USDT", "/data/spot/"), ("xau/usdt:usdt", "/data/futures/um/")):
        seen.clear()
        d = feeds.binance_archive(symbol, "1h", 2000)
        assert len(d) == 2000 and data.quality(d)["gaps"] == 0 and d.iloc[0, 1:].tolist() == [1, 2, 0.5, 1.5, 3]
        assert d["timestamp"].iloc[-1] == pd.Timestamp(today, tz="UTC") - pd.Timedelta(hours=1) and all(folder in r.url.path for r in seen)
    assert len(feeds.binance_archive("BTC/USDT", "1h", 50000)) < 24 * 201  # stops at the listing
    web(lambda r: httpx.Response(404))
    with pytest.raises(feeds.FeedError, match="n'a pas"):
        feeds.binance_archive("NOPE/USDT", "1h", 100)


def test_two_coins_of_the_same_name_are_not_glued(web, quick):  # noqa: F811
    stop = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=70)

    def answer(r):
        if "/monthly/" not in r.url.path:
            return httpx.Response(404)
        start = pd.Timestamp(r.url.path[-11:-4] + "-01", tz="UTC")
        if start < stop - pd.Timedelta(days=90):
            return httpx.Response(404)
        days = [t for t in pd.date_range(start, periods=start.days_in_month) if not stop <= t < stop + pd.Timedelta(days=12)]
        return httpx.Response(200, content=zipped([(int(t.timestamp() * 1000), *([80] * 4 if t < stop else [2] * 4), 1) for t in days]))
    web(answer)
    d = feeds.binance_archive("LUNA/USDT", "1d", 300)
    assert set(d["close"]) == {2.0} and d["timestamp"].iloc[0] == stop + pd.Timedelta(days=12)


def test_free_archives_are_offered_without_a_key():
    for name in ("dukascopy", "binancearchive"):
        c = connectors.CONNECTORS[name]
        assert not c.keys and c.group == "free" and not c.every and "Sans clé" in c.note
    groups, search = connectors.CATALOGUES["dukascopy"]
    assert sum(g["size"] for g in groups()) == len(feeds.DUKA) == search("", "", 0, 500)["total"]
    assert [s["id"] for s in search("", "nasdaq")["symbols"]] == ["US100"] and {s["id"] for s in search("metals", "")["symbols"]} == {"XAUUSD", "XAGUSD", "COPPER"}
    from openterminal import markets
    assert all(feeds.DUKA_NAMES.get(m.deep, m.deep) in feeds.DUKA for m in markets.MARKETS.values() if m.deep)
