"""Free sources without a key, against small recorded answers. No network."""
import io
import json
import time
import zipfile
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from openterminal import openfeeds as o


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    for d in (o._state, o._copies, o._last, o._recorders):
        d.clear()
    monkeypatch.setattr(o.Source, "pause", 0, raising=False)
    monkeypatch.setattr(o, "SOURCES", {k: o.Source(**{**s.__dict__, "pause": 0}) for k, s in o.SOURCES.items()})


@pytest.fixture
def net(monkeypatch):
    def install(answer):
        seen = []

        def handle(r):
            seen.append(r)
            x = answer(r)
            return x if isinstance(x, httpx.Response) else httpx.Response(200, content=x) if isinstance(x, bytes) else httpx.Response(200, json=x)
        monkeypatch.setattr(o, "transport", httpx.MockTransport(handle))
        return seen
    return install


class Venue:
    """An exchange that behaves like the library: `trades` are served by page, from an id when asked."""
    timeframes = {}

    def __init__(self, market=None, page=1000):
        self.markets = {"BTC/USDT": market or {}}
        self.trades, self.page, self.levels = [], page, ([[99.98, 2], [99.97, 1], [99.5, 5], [98, 7]], [[100.02, 1], [100.03, 3], [100.5, 5], [102, 7]])

    def load_markets(self):
        return self.markets

    def fetch_order_book(self, pair, limit=None):
        return {"bids": self.levels[0], "asks": self.levels[1]}

    def fetch_trades(self, pair, limit=None, params=None):
        if params:
            return [t for t in self.trades if int(t["id"]) >= params["fromId"]][:self.page]
        return self.trades[-self.page:]


@pytest.fixture
def venue(monkeypatch):
    import threading

    from openterminal import connectors

    def install(v):
        monkeypatch.setattr(connectors, "exchange", lambda name: (v, threading.Lock()))
        return v
    return install


def trade(i, t, side, price, amount=1.0):
    return {"id": str(i), "timestamp": int(t * 1000), "side": side, "price": price, "amount": amount}


def test_book(venue):
    venue(Venue())
    b = o.book("binance", "btc/usdt", step=0.1)
    assert b["mid"] == 100 and b["spread_bp"] == pytest.approx(4.0008, abs=1e-3) and b["reach_pct"] == pytest.approx(2)
    assert b["bids"][:2] == [[99.9, 3], [99.5, 5]] and b["asks"][:2] == [[100.1, 4], [100.5, 5]]  # buy orders go down, sell orders go up
    near = b["near"]["0.1"]
    assert near["buy"] == pytest.approx(99.98 * 2 + 99.97) and near["sell"] == pytest.approx(100.02 + 300.09) and near["imbalance"] == pytest.approx((299.93 - 400.11) / 700.04)
    v = Venue()
    v.levels = (v.levels[0][:2], v.levels[1][:2])
    venue(v)
    o._copies.clear()
    assert o.book()["near"] == {"0.1": None, "0.25": None, "0.5": None, "1": None}  # too short to say
    with pytest.raises(ValueError, match="Pas de prix"):
        o.book(step=50)
    for bad in (("nope", "BTC/USDT"), ("binance", "../x"), ("binance", "ETH/USDT")):
        with pytest.raises(ValueError):
            o.book(*bad)


def test_contracts_are_counted_in_coins():
    assert o._coins({}, 50000, 2) == 2 and o._coins({"contract": True, "contractSize": 0.01}, 50000, 2) == 0.02
    assert o._coins({"contract": True, "contractSize": 10, "inverse": True}, 50000, 100) == 0.02
    assert [o.nice_step(p) for p in (50000, 3000, 1.07, 100)] == [10, 1, 0.0005, 0.02]
    assert o._tick(100.3, 0.1) == 100.3 and o._tick(100.3, 0.1, True) == 100.3 and o._tick(100.34, 0.1) == 100.3 and o._tick(100.34, 0.1, True) == 100.4


@pytest.mark.parametrize("name", ["binance", "kraken"])
def test_recorder_files_each_trade_once(name):
    import threading
    v = Venue(page=50)
    t0 = time.time() // 60 * 60 - 300
    v.trades = [trade(i, t0 + 30 + i, "buy" if i % 3 else "sell", 100 + i % 2) for i in range(40)]
    r = o.Recorder(name, "BTC/USDT", v, threading.Lock())
    r.turn()
    v.trades += [trade(i, t0 + 30 + i, "buy" if i % 3 else "sell", 100 + i % 2) for i in range(40, 70)]
    r.turn()
    r.turn()
    f = r.read(0)["footprint"]
    assert sum(m["trades"] for m in f) == 70 and r.holes == 0
    for m in f:
        mine = [t for t in v.trades if t["timestamp"] // 60000 * 60 == m["at"]]
        assert m["buy"] == sum(t["amount"] for t in mine if t["side"] == "buy") and m["delta"] == m["buy"] - m["sell"]
        assert {p: (b, s) for p, b, s in m["levels"]} == {p: tuple(sum(t["amount"] for t in mine if t["price"] == p and t["side"] == s) for s in ("buy", "sell")) for p in {t["price"] for t in mine}}
    assert not f[0]["complete"] and f[1]["complete"]  # the first minute was already under way
    now = r.read(0)["now"]
    assert not r.read(now)["books"] and len(r.read(0)["books"]) == 3
    v.page = 1000 if name == "binance" else 50
    v.trades += [trade(i, t0 + 200 + i / 100, "buy", 100) for i in range(70, 2400)]
    r.turn()
    f = r.read(0)["footprint"]
    n = sum(m["trades"] for m in f)
    assert next(m for m in f if m["at"] == t0 + 180)["complete"] == (name == "binance")
    assert (n, r.holes) == ((2400, 0) if name == "binance" else (120, 1))  # elsewhere a page without a known trade is a hole, and it is said


def test_recording_stops_when_nobody_looks(venue, monkeypatch):
    venue(Venue())
    monkeypatch.setattr(o.Recorder, "EVERY", 0.05)
    monkeypatch.setattr(o.Recorder, "IDLE", 0.3)
    o.flow()
    thread = o._recorders[("binance", "BTC/USDT")][1]
    time.sleep(0.15)
    assert o.flow()["books"] and thread.is_alive()
    thread.join(3)
    assert not thread.is_alive()


def perp_answers(r):
    now, u = int(time.time() * 1000), r.url
    if u.host == "api.hyperliquid.xyz":
        return {"perpDexs": [None], "perpCategories": [], "metaAndAssetCtxs": [{"universe": [{"name": "BTC"}]}, [
            {"funding": "0.0000125", "markPx": "50000", "oraclePx": "50000", "openInterest": "100", "dayNtlVlm": "1", "prevDayPx": "50000"}]]}[json.loads(r.content)["type"]]
    return {
        "/fapi/v1/premiumIndex": {"markPrice": "50000", "indexPrice": "50050", "lastFundingRate": "0.0001", "nextFundingTime": now},
        "/fapi/v1/openInterest": {"openInterest": "100"}, "/futures/data/globalLongShortAccountRatio": [{"longShortRatio": "3", "timestamp": now}],
        "/fapi/v1/fundingInfo": [{"symbol": "BTCUSDT", "fundingIntervalHours": 4}],
        "/v5/market/tickers": {"retCode": 0, "result": {"list": [{"markPrice": "50000", "indexPrice": "50000", "fundingRate": "-0.0001", "fundingIntervalHour": "8", "nextFundingTime": str(now),
                                                                  "openInterest": "200", "singleOpenInterest": "100"}]}},
        "/v5/market/account-ratio": {"retCode": 0, "result": {"list": [{"buyRatio": "0.6", "sellRatio": "0.4"}]}},
        "/api/v5/public/instruments": {"code": "0", "data": [{"ctVal": "0.01"}]},
        "/api/v5/public/liquidation-orders": {"code": "0", "data": [{"details": [
            {"bkPx": "50000", "side": "sell", "sz": "2", "ts": str(now)}, {"bkPx": "50000", "side": "buy", "sz": "4", "ts": str(now - 5000)}]}]},
    }.get(u.path, {"code": "51001", "data": []})


def test_derivatives(net):
    net(perp_answers)
    d = o.derivatives("btc")
    a, b, h = d["venues"]
    assert (h["venue"], h["hours"], h["oi"], h["long_pct"]) == ("Hyperliquid", 1, 100, None) and h["year_pct"] == pytest.approx(0.00125 * 8760)
    assert (a["funding_pct"], a["hours"], a["long_pct"], a["oi_usd"]) == (0.01, 4, 75, 5e6) and a["year_pct"] == pytest.approx(0.01 * 6 * 365) and a["basis_bp"] == pytest.approx(-9.99, abs=0.01)
    assert b["oi"] == 100 and b["long_pct"] == pytest.approx(60) and b["year_pct"] == pytest.approx(-10.95)  # one side only, like the others
    assert d["oi_usd"] == 1.5e7 and d["year_pct"] == pytest.approx((21.9 - 10.95 + 10.95) / 3) and d["missing"] == ["OKX ne propose pas ce contrat"]
    assert [(x["side"], x["size"], x["usd"]) for x in d["liquidations"]] == [("long", 0.02, 1000), ("short", 0.04, 2000)]
    with pytest.raises(ValueError, match="nom court"):
        o.derivatives("BTC/USDT")


def test_history_never_shows_a_figure_before_it_is_known(net):
    hour = int(time.time()) // 3600 * 3600

    def answer(r):
        if "fundingRate" in r.url.path:
            return [{"fundingTime": (hour - 7200) * 1000, "fundingRate": "0.0001"}]
        if "openInterestHist" in r.url.path:
            return [{"timestamp": (hour - h * 3600) * 1000, "sumOpenInterest": str(h), "sumOpenInterestValue": "9"} for h in (2, 1, 0)]
        if "takerlong" in r.url.path:  # stamped with the start of the hour it measures
            return [{"timestamp": (hour - h * 3600) * 1000, "buySellRatio": str(10 + h)} for h in (2, 1)]
        return [{"timestamp": (hour - h * 3600) * 1000, "longShortRatio": "1"} for h in (2, 1, 0)]
    net(answer)
    d = o.derivatives_history("BTC", 1)
    assert d["time"] == [hour - 7200, hour - 3600, hour] and d["oi"] == [2, 1, 0] and d["long_pct"] == [50] * 3
    assert d["taker_ratio"] == [None, 12, 11] and d["funding"]["pct"] == [0.01]


def test_long_history_reads_the_archive_once(net):
    today = datetime.now(UTC).date()

    def answer(r):
        if "fundingRate" in r.url.path:
            return []
        day = r.url.path[-14:-4]
        if day == f"{today - timedelta(days=3)}":
            return httpx.Response(404)
        f = io.BytesIO()
        with zipfile.ZipFile(f, "w") as z:
            z.writestr("m.csv", "create_time,symbol,sum_open_interest,sum_open_interest_value,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
                       + "\n".join(f"{day} {h:02d}:{m}:00,BTCUSDT,{h},5,3,1" for h in range(24) for m in ("00", "05")))
        return f.getvalue()
    seen = net(answer)
    d = o.derivatives_history("BTC", 25)
    assert len(d["time"]) == 24 * 24 and d["missing_days"] == 1 and d["time"] == sorted(d["time"]) and d["oi"][:3] == [0, 1, 2] and d["long_pct"][0] == 75
    o._copies.clear()
    before = len(seen)
    o.derivatives_history("BTC", 25)
    assert len(seen) - before == 2  # the rates, and the missing day


def test_max_pain_by_hand():
    # at 100 nobody is paid, at 90 the put of 100 pays 10 x 5, at 110 the call of 100 pays 10 x 2
    assert o.max_pain({100: 2, 110: 4}, {100: 5, 90: 1}) == 100
    assert o.max_pain({90: 1}, {110: 1, 90: 0}) in (90, 110) and o.max_pain({}, {}) is None


def test_options(net):
    def row(name, mark, oi, iv=50):
        return {"instrument_name": name, "underlying_price": 50000, "mark_price": mark, "bid_price": None, "ask_price": mark, "mark_iv": iv, "open_interest": oi, "volume": 1}
    net(lambda r: {"result": [row("BTC-26MAR27-50000-C", 0.1, 10), row("BTC-26MAR27-50000-P", 0.1, 5, 60), row("BTC-1JAN27-40000-P", 0.01, 2), row("BTC-26MAR27-odd", 1, 1)]})
    d = o.options("btc")
    assert d["expiry"] == "2027-03-26" and [e["expiry"] for e in d["expiries"]] == ["2027-01-01", "2027-03-26"]
    assert d["expiries"][1]["put_call"] == 0.5 and d["expiries"][1]["iv"] == 55 and d["expiries"][0]["put_call"] is None
    assert d["chain"] == [{"strike": 50000, "call": {"bid": None, "ask": 5000, "mark": 5000, "iv": 50, "oi": 10, "volume": 1},
                           "put": {"bid": None, "ask": 5000, "mark": 5000, "iv": 60, "oi": 5, "volume": 1}}]
    assert o.options("BTC", "2027-01-01")["chain"][0]["call"] is None
    for a in (("BTC", "2030-01-01"), ("SOL",)):
        with pytest.raises(ValueError):
            o.options(*a)


RSS = b"""\xef\xbb\xbf<?xml version="1.0"?><rss version="2.0"><channel><title>T</title><link>https://x</link>
<item><title><![CDATA[Rate   <b>decision</b>]]></title><link>https://x/1</link><pubDate>Wed, 23 Dec 2026 08:30:00 EST</pubDate></item>
<item><title>Bad link</title><link>javascript:alert(1)</link></item><item><title>No date</title><link>https://x/2</link><pubDate>soon</pubDate></item>
<item><title>Tomorrow</title><link>https://x/3</link><pubDate>Wed, 23 Dec 2099 08:30:00 GMT</pubDate></item></channel></rss>"""
RDF = b"""<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns="http://purl.org/rss/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/">
<channel><title>T</title></channel><item><title>Speech</title><link>https://x/s</link><dc:date>2026-12-22T10:00:00+11:00</dc:date></item></rdf:RDF>"""


def test_news(net):
    net(lambda r: RSS if "federalreserve" in r.url.host else RDF if "rba" in r.url.host else httpx.Response(403))
    d = o.news("fed,rba,ecb")
    assert [(i["title"], i["at"]) for i in d["items"]] == [("Rate decision", "2026-12-23T13:30:00+00:00"), ("Speech", "2026-12-21T23:00:00+00:00"), ("No date", None)]
    assert len(d["missing"]) == 1 and "403" in d["missing"][0]
    for raw in (b'<!DOCTYPE x [<!ENTITY a "b">]><rss/>', b"<html"):
        with pytest.raises(ValueError):
            o.parse_feed(raw)
    with pytest.raises(ValueError):
        o.news("nope")


def form4(code, shares, price, side):
    return f"""<nonDerivativeTransaction><transactionDate><value>2026-12-15-05:00</value></transactionDate><transactionCoding><transactionCode>{code}</transactionCode></transactionCoding>
<transactionAmounts><transactionShares><value>{shares}</value></transactionShares><transactionPricePerShare>{price}</transactionPricePerShare>
<transactionAcquiredDisposedCode><value>{side}</value></transactionAcquiredDisposedCode></transactionAmounts></nonDerivativeTransaction>"""


def test_insiders(net):
    doc = f"""<?xml version="1.0"?><ownershipDocument><reportingOwner><reportingOwnerId><rptOwnerName>DOE JANE</rptOwnerName></reportingOwnerId><reportingOwnerRelationship>
<isDirector>0</isDirector><isOfficer>true</isOfficer><officerTitle>CFO</officerTitle></reportingOwnerRelationship></reportingOwner><aff10b5One>1</aff10b5One><nonDerivativeTable>
{form4("M", 100, '<footnoteId id="F1"/>', "A")}{form4("S", 100, "<value>10.5</value>", "D")}{form4("P", 3, "<value>10</value>", "A")}</nonDerivativeTable></ownershipDocument>""".encode()
    recent = {"form": ["8-K", "4", "4"], "accessionNumber": ["0-0-0", "0001-26-01", "0001-26-02"], "primaryDocument": ["a.htm", "xslF345X06/form4.xml", "form4.xml"],
              "acceptanceDateTime": ["x", "2026-12-17T23:33:55.000Z", "2026-12-16T01:00:00.000Z"], "filingDate": ["", "2026-12-17", "2026-12-15"]}

    def answer(r):
        if "tickers" in r.url.path:
            return {"0": {"cik_str": 1067983, "ticker": "BRK-B", "title": "BERKSHIRE"}}
        if "submissions" in r.url.path:
            assert r.url.path.endswith("CIK0001067983.json")
            return {"filings": {"recent": recent}}
        assert "@" not in r.headers["user-agent"] and "xsl" not in r.url.path
        return doc if "000126 01".replace(" ", "") in r.url.path else httpx.Response(500)
    seen = net(answer)
    d = o.insiders("brk.b")
    assert d["company"] == "BERKSHIRE" and d["forms"] == 2 and d["unread"] == 1 and d["first"] == "2026-12-15"
    assert [(t["code"], t["price"], t["value"], t["gained"]) for t in d["trades"]] == [("M", None, None, True), ("S", 10.5, 1050, False), ("P", 10, 30, True)]
    assert d["trades"][0]["known"] == "2026-12-17T23:33:55+00:00" and d["trades"][0]["date"] == "2026-12-15" and d["trades"][0]["role"] == "CFO" and d["trades"][0]["planned"]
    assert d["buys"] == {"trades": 1, "people": 1, "usd": 30} and d["sells"]["usd"] == 1050  # an exercise is not a purchase
    n = len(seen)
    o.insiders("BRK.B")
    assert len(seen) == n
    for bad in ("ZZZ", "../x"):
        with pytest.raises(ValueError):
            o.insiders(bad)


def test_onchain_survives_a_source_that_is_down(net):
    def answer(r):
        if "catalog" in r.url.path:
            return {"data": [{"asset": "btc", "metrics": [{"metric": "AdrActCnt", "frequencies": [{"frequency": "1d"}]}, {"metric": "PriceUSD", "frequencies": [{"frequency": "1b"}]}]}]}
        if "timeseries" in r.url.path:
            assert r.url.params["metrics"] == "AdrActCnt"
            return {"data": [{"time": "2026-12-28T00:00:00.000000000Z", "AdrActCnt": "5"}]}
        if "stable" in r.url.host:
            return [{"date": "1798416000", "totalCirculatingUSD": {"peggedUSD": 3}}]
        return httpx.Response(500)
    net(answer)
    d = o.onchain()
    assert d["chain"]["series"]["AdrActCnt"]["values"] == [5] and d["stablecoins"] == {"time": ["2026-12-28"], "usd": [3]} and d["locked"] is None and len(d["missing"]) == 2


@pytest.mark.parametrize("status,words", [(429, "attends une minute"), (403, "refuse l'accès"), (500, "réessaie")])
def test_errors_are_french_sentences(net, status, words):
    net(lambda r: httpx.Response(status))
    with pytest.raises(ValueError, match=words):
        o.ask("sec", "https://data.sec.gov/x")
    s = next(x for x in o.sources() if x["id"] == "sec")
    assert s["ok"] is False and words in s["error"] and "http" not in s["error"]


def test_the_last_copy_is_shown_with_its_age(net, monkeypatch):
    state = {"down": False}
    net(lambda r: httpx.Response(500) if state["down"] else RSS)
    o.news("fed")
    state["down"] = True
    at, copy = o._copies["news:fed"]
    o._copies["news:fed"] = (at - 700, copy)
    d = o.news("fed")
    assert len(d["items"]) == 2 and "Réserve fédérale" in d["missing"][0]


def test_requests_are_spaced(net, monkeypatch):
    net(lambda r: {})
    monkeypatch.setitem(o.SOURCES, "sec", o.Source(**{**o.SOURCES["sec"].__dict__, "pause": 0.1}))
    start = time.monotonic()
    for _ in range(3):
        o.ask("sec", "https://data.sec.gov/x")
    assert time.monotonic() - start >= 0.16  # two pauses of 0.1, read on a Windows clock that moves by steps of 0.016


def test_routes(net, venue):
    from fastapi.testclient import TestClient

    from openterminal.api import app
    venue(Venue())
    net(perp_answers)
    web = TestClient(app, base_url="http://localhost")
    s = web.get("/api/openfeeds").json()["sources"]
    assert len(s) == len(o.SOURCES) and all(x["licence"] and x["delay"] and x["page"].startswith("https://") and x["key"] is False for x in s)
    assert web.get("/api/openfeeds/book").json()["mid"] == 100
    assert web.get("/api/openfeeds/derivatives").json()["oi_usd"] == 1.5e7
    r = web.get("/api/openfeeds/options?coin=SOL")
    assert r.status_code == 400 and "BTC et ETH" in r.json()["detail"]
    assert json.loads(web.get("/api/openfeeds?check=true").content)["sources"][0]["id"] == "exchanges"
