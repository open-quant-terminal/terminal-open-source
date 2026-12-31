import json
import time

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from openterminal import api, connectors, data, feeds, library, markets, openfeeds, prop


def bars(n=2000, tf="1h", end="2026-12-01", seed=1, price=100.0):
    step = pd.Timedelta(seconds=data.TIMEFRAMES[tf])
    t = pd.date_range(end=pd.Timestamp(end, tz="UTC"), periods=n, freq=step)
    r = np.random.default_rng(seed).normal(0, 0.003, n)
    c = price * np.exp(np.cumsum(r))
    o = c / np.exp(r)
    return data.normalize(pd.DataFrame({"timestamp": t, "open": o, "high": np.maximum(o, c) * 1.0005, "low": np.minimum(o, c) * 0.9995, "close": c, "volume": 1.0}))


def store(connector, symbol, tf="1h", df=None):
    name = data.save(data.safe_name(connector, symbol, tf), bars(tf=tf) if df is None else df)
    data.set_source(name, connector, symbol, tf)
    return name


@pytest.fixture
def web():
    with TestClient(api.app) as w:
        yield w


@pytest.mark.parametrize("connector,symbol,asset,kind", [
    ("yahoo", "NQ=F", "nasdaq", "future"), ("yahoo", "^NDX", "nasdaq", "index"), ("yahoo", "EURUSD=X", "eurusd", "spot"), ("yahoo", "SPY", "spy", "share"), ("yahoo", "BTC-USD", "btc", "spot"),
    ("yahoo", "ES", "es", "share"), ("dukascopy", "US100", "nasdaq", "cfd"), ("dukascopy", "XAUUSD", "gold", "spot"), ("dukascopy", "WTI", "oil", "cfd"), ("crypto", "coinbase:BTC/USD", "btc", "spot"),
    ("crypto", "binance:BTC/USDT:USDT", "btc", "perp"), ("binancearchive", "BTC/USDT:USDT", "btc", "perp"), ("hyperliquid", "xyz:SP500", "sp500", "perp"), ("lse", "futures:SP500", "sp500", "future"),
    ("alpaca", "BTC/USD", "btc", "spot"), ("alpaca", "AAPL", "aapl", "share"), ("twelvedata", "SPX", "sp500", "index"),
    ("lse", "us_stocks:AAPL", "aapl", "share"), ("topstep", "CON.F.US.ENQ.H27", "nasdaq", "future"), ("tradovate", "MNQH7", "nasdaq", "future"), ("rithmic", "GCG7:COMEX", "gold", "future"),
    ("databento", "NQ.v.0", "nasdaq", "future"), ("ib", "FUT:NQ@CME", "nasdaq", "future"), ("oanda", "NAS100_USD", "nasdaq", "cfd"), ("ig", "IX.D.NASDAQ.IFE.IP", "nasdaq", "cfd"),
    ("metatrader", "US100.cash", "nasdaq", "cfd"), ("demo", "DEMO", "demo", "synthetic")])
def test_every_source_says_what_it_sells(connector, symbol, asset, kind):
    assert library.identify(connector, symbol) == (asset, kind)


def test_names_for_people():
    for con, symbol, want in (("lse", "us_stocks:AAPL", "Apple"), ("lse", "us_stocks:ZZZT", "ZZZT"), ("crypto", "bitfinex:BTC/USDT", "Bitcoin"), ("crypto", "okx:PEPE/USDT", "PEPE")):
        assert library.title(library.nature(store(con, symbol))) == want


def test_catalogue(web):
    name = store("yahoo", "NQ=F")
    r = web.get("/api/library/markets").json()
    rows = {m["id"]: m for m in r["markets"]}
    assert len(rows) == len(r["markets"]) > 100
    assert set(r["starter"]) <= set(rows) and len(r["starter"]) <= 8
    nq = rows["yahoo|NQ=F"]
    assert nq["instrument"] == "future" and nq["family"] == "futures" and [s["name"] for s in nq["stored"]] == [name]
    assert all(m["instrument"] == "future" for m in r["markets"] if m["family"] == "futures")
    assert all(m["delay"] and m["terms"] and m["best"] and m["depth"] and m["asset"] for m in r["markets"])
    assert not any(":" in m[k] for m in r["markets"] for k in ("label", "delay", "terms", "best", "note", "instrument_label"))
    assert all(m["connector"] in connectors.CONNECTORS and not connectors.CONNECTORS[m["connector"]].keys for m in r["markets"])
    assert isinstance(web.get("/api/library").json(), list)  # the strategies keep their address


def test_pack_goes_on_after_a_failure(web, monkeypatch):
    def fetch(symbol, tf, n):
        if symbol == "ES=F":
            raise ValueError("Yahoo ne répond pas.")
        return bars(300, tf)
    monkeypatch.setitem(connectors.CONNECTORS, "yahoo", connectors.CONNECTORS["yahoo"].__class__(**{**connectors.CONNECTORS["yahoo"].__dict__, "fetch": fetch}))
    j = web.post("/api/jobs/library", json={"ids": ["yahoo|ES=F", "yahoo|NQ=F@4h", "yahoo|SPY"]}).json()["id"]
    for _ in range(100):
        s = web.get(f"/api/jobs/{j}").json()
        if s["state"] not in ("waiting", "running"):
            break
        time.sleep(0.05)
    assert s["state"] == "done" and (s["result"]["ready"], s["result"]["total"]) == (2, 3)
    assert [m["ok"] for m in s["result"]["markets"]] == [False, True, True] and s["result"]["markets"][0]["error"] == "Yahoo ne répond pas."
    assert "yahoo_NQ=F_4h" in data.names() and connectors.origin("yahoo_NQ=F_4h")["symbol"] == "NQ=F"
    assert web.post("/api/jobs/library", json={"ids": ["nope"]}).status_code == 400
    assert web.post("/api/jobs/library", json={"ids": ["yahoo|NQ=F@1m"]}).status_code == 400


# ---------------------------------------------------------------- clocks

@pytest.mark.parametrize("late", [-3, -1, 0, 1, 2, 9])
def test_shift_is_found(late):
    a = bars(3000)
    b = a.assign(timestamp=a["timestamp"] + pd.Timedelta(hours=late))
    r = library.shift(a, b, 3600, 3600)
    assert r["shift_minutes"] == late * 60 and r["corr"] > 0.99 and r["aligned"] == (late == 0) and r["sure"]


def test_wrong_summer_time_is_found():
    """A series written with New York's clock as if it never changed: right in winter, one hour off in summer."""
    a = bars(9000)
    dst = library._dst(pd.DatetimeIndex(a["timestamp"]), "America/New_York")
    b = data.normalize(a.assign(timestamp=a["timestamp"] + pd.to_timedelta(dst.astype(int), unit="h")))
    r = library.shift(a, b, 3600, 3600)
    assert not r["aligned"] and r["seasons"]["hiver"]["lag"] == 0 and r["seasons"]["été"]["lag"] == 1 and "été" in r["say"]


def test_strangers_are_not_judged():
    r = library.shift(bars(seed=1), bars(seed=2), 3600, 3600)
    assert not r["sure"] and not r["aligned"]


def test_align_route_with_two_sizes(web):
    a = bars(8000, "15m")
    r = web.get("/api/library/align", params={"a": store("yahoo", "NQ=F", "15m", a), "b": store("dukascopy", "US100", "1h", feeds.resample(a, "1h"))}).json()
    assert r["aligned"] and r["bar_minutes"] == 60 and r["corr"] > 0.999


def test_clock_text():
    even = bars(400, "4h", "2026-12-01 08:00")
    assert library.clock(store("yahoo", "NQ=F", "4h", even))["ok"]
    odd = library.clock(store("metatrader", "US100", "4h", even.assign(timestamp=even["timestamp"] + pd.Timedelta(hours=2))))
    assert not odd["ok"] and "2 h après" in odd["say"]
    h = bars(400)
    h.loc[395:, "timestamp"] += pd.Timedelta(minutes=30)
    assert "30" not in library.clock(store("yahoo", "ES=F", "1h", h))["say"]


def test_imported_file(web):
    t = pd.date_range("2026-01-05", periods=400, freq="1h", tz="UTC")
    name = data.save("csv_x", bars(400).assign(timestamp=t))
    assert library.nature(name)["instrument"] == "unknown"
    assert web.post("/api/library/about", json={"name": name, "instrument": "future", "zone": "Europe/Paris"}).status_code == 200
    assert data.load(name)["timestamp"].iloc[0] == pd.Timestamp("2026-01-04 23:00", tz="UTC") and library.nature(name)["instrument"] == "future"
    assert web.post("/api/library/about", json={"name": name, "zone": "UTC"}).status_code == 400
    b = library.to_utc(bars(2).assign(timestamp=pd.to_datetime(["2026-01-06 00:00", "2026-07-07 00:00"], utc=True)), "broker")
    assert [x.hour for x in b["timestamp"]] == [22, 21]  # 17 h in New York


# ---------------------------------------------------------------- futures or not

def account(kind):
    return next(a for a in prop.catalogue()["accounts"] if a["kind"] == kind and prop.rules_of(a))


def test_futures_account_refuses_a_cfd(web):
    cfd, fut = store("dukascopy", "US100"), store("yahoo", "NQ=F")
    a, spec = account("futures"), api.library()[0]
    rules = web.get("/api/prop").json()["accounts"]
    rules = next(x["rules"] for x in rules if x["id"] == a["id"])
    for url, body in (("/api/jobs/prop", {"dataset": cfd, "account": a["id"], "rules": rules}), ("/api/challenge", {"dataset": cfd, "spec": spec, "account": a["id"], "rules": rules}),
                      ("/api/jobs/optimize", {"dataset": cfd, "spec": spec, "account": a["id"]}), ("/api/jobs/screen", {"dataset": cfd, "instrument": "future"}),
                      ("/api/jobs/walkforward", {"dataset": cfd, "spec": spec, "instrument": "future"}), ("/api/jobs/seeker", {"goal": "challenge", "datasets": [cfd], "account": a["id"]})):
        r = web.post(url, json=body)
        assert r.status_code == 400 and "n'en est pas un" in r.json()["detail"] and "NQ=F" in r.json()["detail"], (url, r.json())
    r = web.post("/api/challenge", json={"dataset": fut, "spec": spec, "account": a["id"], "rules": rules})
    assert r.status_code == 200 and r.json()["data"]["instrument"] == "future" and r.json()["account_kind"] == "futures" and r.json()["data"]["tick"] == 0.25
    ok = web.get("/api/library/check", params={"datasets": fut, "account": account("cfd")["id"]}).json()
    assert ok["level"] == "warn"
    assert web.get("/api/library/check", params={"datasets": cfd, "account": account("cfd")["id"]}).json()["level"] == "ok"


def test_rules_alone_say_the_kind():
    a = account("futures")
    twins = {x["kind"] for x in prop.catalogue()["accounts"] if prop.rules_of(x) == prop.rules_of(a)}
    assert library.account_kind(None, prop.rules_of(a)) == ("futures" if twins == {"futures"} else None)
    assert library.account_kind(None, prop.Rules()) is None


def test_no_silent_cfd(monkeypatch):
    asked = []

    def install(con, symbol, tf, n, ahead=None):
        asked.append(symbol)
        if con == "yahoo":
            raise ValueError("panne")
        return {"name": store(con, symbol, tf)}
    monkeypatch.setattr(library, "install", install)
    with pytest.raises(ValueError, match="Nasdaq"):
        markets.choose("nasdaq", "1h", "future")
    assert asked == ["NQ=F"]
    r = markets.choose("nasdaq", "1h")
    assert r["substitute"] and r["instrument"] == "cfd" and "Dukascopy" in r["note"]
    with pytest.raises(ValueError, match="pas de future gratuit"):
        markets.choose("dax", "1h", "future")


def years_of(n, tf="1h"):
    step = data.TIMEFRAMES[tf]
    return bars(int(n * 365.25 * 86400 / step), tf, str(pd.Timestamp.now(tz="UTC").floor("D").tz_localize(None)))


def test_prop_search_wants_three_years(web, monkeypatch):
    cfd, fut = account("cfd")["id"], account("futures")["id"]
    short = store("dukascopy", "US100", "1h", years_of(2))
    for url, body in (("/api/jobs/prop", {"dataset": short, "account": cfd}), ("/api/jobs/seeker", {"goal": "challenge", "datasets": [short], "account": cfd})):
        r = web.post(url, json=body)
        assert r.status_code == 400 and "au moins 3 ans" in r.json()["detail"], (url, r.json())
    ask = {"datasets": short, "account": cfd}
    assert web.get("/api/library/check", params=ask).json()["level"] == "ok"  # only a search needs years
    assert web.get("/api/library/check", params={**ask, "search": True}).json()["level"] == "refuse"
    p = web.get("/api/markets/plan", params={"market": "nasdaq", "tf": "1h", "account": fut}).json()
    assert p["level"] == "refuse" and p["daily"]  # Yahoo gives two years of hourly futures
    r = web.post("/api/jobs/prop", json={"market": "nasdaq", "tf": "1h", "account": fut})
    assert r.status_code == 400 and "3 ans" in r.json()["detail"]
    assert web.get("/api/markets/plan", params={"market": "nasdaq", "tf": "1d", "account": fut}).json()["instrument_label"] == "Future"
    p = web.get("/api/markets/plan", params={"market": "nasdaq", "tf": "1h", "account": cfd}).json()
    assert (p["stored"], p["source"], p["instrument_label"]) == (False, library.nature(short)["source"], "CFD")


def test_the_longest_series_of_the_right_kind_is_taken(monkeypatch):
    asked = []

    def install(con, symbol, tf, n, ahead=None):
        asked.append((con, symbol, n))
        return {"name": store(con, symbol, tf, years_of(5, tf))}
    monkeypatch.setattr(library, "install", install)
    store("yahoo", "NQ=F", "1h", years_of(2))
    a = markets.long("nasdaq", "1h", "cfd")
    assert a["name"] == data.safe_name("dukascopy", "US100", "1h") and asked[0][:2] == ("dukascopy", "US100") and asked[0][2] >= 5 * 365 * 24 * 5 / 7
    assert markets.long("nasdaq", "1h", "cfd") == a and len(asked) == 1  # stored: nothing is read again
    assert markets.long("nasdaq", "1d", "futures")["name"] == data.safe_name("yahoo", "NQ=F", "1d")
    future = store("lse", "futures:NQ", "1h", years_of(4))
    assert library.nature(future)["instrument"] == "future" and markets.long("nasdaq", "1h", "futures")["name"] == future


def test_a_tired_source_gives_the_three_years_it_already_sent(monkeypatch):
    asked = []

    def install(con, symbol, tf, n, ahead=None):
        asked.append(n)
        if len(asked) == 1:
            raise feeds.Busy("saturé")
        return {"name": store(con, symbol, tf, years_of(3, tf))}
    monkeypatch.setattr(library, "install", install)
    assert library.years(markets.long("dax", "15m", "cfd")["name"]) > 2.9 and asked[1] < asked[0]

    def busy(*a, **k):
        raise feeds.Busy("saturé, relance")
    monkeypatch.setattr(library, "install", busy)
    with pytest.raises(feeds.Busy, match="relance"):
        markets.long("dow", "15m", "cfd")


def test_every_market_has_years_somewhere():
    for m in markets.MARKETS:
        for tf in ("15m", "30m", "1h", "4h", "1d"):
            assert markets.plan(m, tf)["options"], (m, tf)
    with pytest.raises(markets.TooShort, match="pas de future gratuit"):
        markets.plan("dax", "1h", "futures")


# ---------------------------------------------------------------- keyed sources: what the bars are turned into

def ny_futures(step=60, days=12, late=0):
    """Hours of a futures session, 18 h to 17 h in New York, without the closed hour."""
    t = pd.date_range("2026-11-02", periods=days * 24 * 60 // step, freq=f"{step}min", tz="America/New_York")
    return t[(t.hour != 17) & (t.day_of_week < 5)] + pd.Timedelta(minutes=late)


def test_bars_stamped_at_their_end_are_seen():
    for step in (60, 30, 5):
        ok, late = (pd.Series(ny_futures(step, late=x).tz_convert("UTC")) for x in (0, step))
        assert not feeds.stamped_at_end(ok, step * 60, "futures") and feeds.stamped_at_end(late, step * 60, "futures")
    t = pd.date_range("2026-11-02", periods=12 * 48, freq="30min", tz="America/New_York")
    day = t[(t.strftime("%H:%M") >= "09:30") & (t.strftime("%H:%M") < "16:00")]
    assert not feeds.stamped_at_end(pd.Series(day), 1800, "us") and feeds.stamped_at_end(pd.Series(day + pd.Timedelta(minutes=30)), 1800, "us")


def test_day_is_the_trading_day():
    """Midnight in London, New York, Paris, 17 h or 18 h the evening before in New York, 0 h UTC: always the same date."""
    want = pd.Timestamp("2026-07-07", tz="UTC")
    for zone, at in (("UTC", "2026-07-07 00:00"), ("Europe/London", "2026-07-07 00:00"), ("Europe/Paris", "2026-07-07 00:00"), ("America/New_York", "2026-07-07 00:00"),
                     ("America/New_York", "2026-07-06 17:00"), ("America/New_York", "2026-07-06 18:00")):
        assert data.day_bars(bars(1).assign(timestamp=[pd.Timestamp(at, tz=zone).tz_convert("UTC")]))["timestamp"][0] == want, (zone, at)


def test_sunday_evening_goes_with_monday():
    t = pd.to_datetime(["2026-11-06", "2026-11-08", "2026-11-09", "2026-11-10"], utc=True)
    df = pd.DataFrame({"timestamp": t, "open": [1, 5, 6, 7], "high": [2, 9, 7, 8], "low": [1, 4, 5, 6], "close": [2, 6, 7, 8], "volume": [1, 1, 10, 1]})
    df = df.astype({c: float for c in ("open", "high", "low", "close", "volume")})
    out = data.day_bars(df)
    assert len(out) == 3 and out.iloc[1][["open", "high", "low", "close", "volume"]].tolist() == [5, 9, 4, 7, 11]
    week = df.assign(timestamp=pd.to_datetime(["2026-11-07", "2026-11-08", "2026-11-09", "2026-11-10"], utc=True))
    assert len(data.day_bars(week)) == 4  # crypto: Saturday is open, Sunday is a day


def test_four_hours_on_the_common_grid():
    asked = []

    @feeds.by_hour
    def broker(symbol, tf, n):
        asked.append(tf)
        return bars(100, "1h", "2026-11-10 22:00")
    out = broker("X", "4h", 10)
    assert asked == ["1h"] and set(out["timestamp"].dt.hour) <= {0, 4, 8, 12, 16, 20} and len(out) == 10


# ---------------------------------------------------------------- Yahoo, exchanges off the grid

def test_false_open_is_replaced_and_real_moves_stay():
    df = bars(300, price=28000)
    df.loc[250, ["open", "high"]] = df["close"][249] * 1.047
    out = connectors.false_opens(df, 3600)
    assert out["open"][250] == df["close"][249] and out["high"][250] == max(df["close"][249], df["close"][250])
    assert out.drop(index=250).equals(df.drop(index=250)) and data.normalize(out).equals(out)
    real = bars(300)
    real.loc[250:, ["open", "high", "low", "close"]] *= 1.05  # stays there: a real gap, or a change of contract
    real.loc[250, "low"] = real["open"][250]
    assert connectors.false_opens(real, 3600).equals(real)


def test_yahoo_day(monkeypatch):
    import yfinance
    t = pd.DatetimeIndex(["2020-04-17", "2020-04-20", "2020-04-21"], tz="America/New_York", name="Date")
    raw = pd.DataFrame({"Open": [18.0, 17.7, 11.0], "High": [18.5, 17.8, 12.0], "Low": [17.0, -40.0, 10.5], "Close": [18.6, -37.6, 11.5], "Volume": [1, 1, 1]}, index=t)
    monkeypatch.setattr(yfinance.Ticker, "history", lambda self, **k: raw)
    df = connectors.yahoo("CL=F", "1d", 10)
    assert [str(x) for x in df["timestamp"]] == ["2020-04-17 00:00:00+00:00", "2020-04-21 00:00:00+00:00"] and df["high"][0] == 18.6


def test_yahoo_currency_day_closes_at_the_next_open(monkeypatch):
    import yfinance
    t = pd.DatetimeIndex(["2026-07-06", "2026-07-07", "2026-07-08"], tz="Europe/London", name="Date")
    raw = pd.DataFrame({"Open": [1.10, 1.12, 1.11], "High": [1.125, 1.13, 1.12], "Low": [1.09, 1.105, 1.10], "Close": [1.1001, 1.1201, 1.1101], "Volume": 0}, index=t)
    monkeypatch.setattr(yfinance.Ticker, "history", lambda self, **k: raw)
    df = connectors.yahoo("EURUSD=X", "1d", 10)
    assert df["close"].tolist() == [1.12, 1.11] and str(df["timestamp"][0]) == "2026-07-06 00:00:00+00:00"


def test_exchange_whose_day_opens_elsewhere(monkeypatch):
    hours = bars(24 * 30, "1h", "2026-12-20 23:00")

    class Ex:
        def milliseconds(self):
            return int(pd.Timestamp("2026-12-21", tz="UTC").timestamp() * 1000)

        markets = {"BTC/USDT": {}}
        timeframes, has = {"1h": "1h", "1d": "1d"}, {"fetchOHLCV": True}

        def load_markets(self):
            return {"BTC/USDT": {}}

        def fetch_ohlcv(self, pair, tf, since=None, limit=None, params=None):
            d = hours if tf == "1h" else feeds.resample(hours, "1d").assign(timestamp=lambda x: x["timestamp"] + pd.Timedelta(hours=16))
            rows = [[int(r.timestamp.timestamp() * 1000), r.open, r.high, r.low, r.close, r.volume] for r in d.itertuples()]
            return [r for r in rows if since is None or r[0] >= since][:limit or 1000]
    monkeypatch.setattr(connectors, "exchange", lambda v: (Ex(), __import__("threading").Lock()))
    monkeypatch.setattr(connectors, "_moved", set())
    df = connectors.crypto("htx:BTC/USDT", "1d", 5)
    assert set(df["timestamp"].dt.hour) == {0} and ("htx", "1d") in connectors._moved
    want = feeds.resample(hours, "1d").set_index("timestamp")
    assert np.allclose(df["close"], want["close"].reindex(df["timestamp"]))


# ---------------------------------------------------------------- Hyperliquid

def test_hyperliquid_names():
    assert [feeds.hyper_coin(x) for x in ("btc", "BTC/USDC:USDC", "XYZ-SP500/USDC:USDC", "xyz:sp500", "KPEPE/USDC:USDC", "kaito")] == ["BTC", "BTC", "xyz:SP500", "xyz:SP500", "kPEPE", "KAITO"]


def candle(t, c, coin="BTC", tf="1m"):
    return {"t": t, "T": t + 59_999, "s": coin, "i": tf, "o": str(c), "h": str(c + 1), "l": str(c - 1), "c": str(c), "v": "2", "n": 3}


def test_hyperliquid_candles(monkeypatch):
    now = int(time.time()) // 60 * 60_000
    seen = []

    def answer(request):
        q = json.loads(request.content)["req"]
        seen.append(q)
        return httpx.Response(500, json=None) if q["coin"] == "NOPE" else httpx.Response(200, json=[candle(now - k * 60_000, 100 + k) for k in range(5, -1, -1)])
    monkeypatch.setattr(feeds, "client", lambda *a, **k: httpx.Client(transport=httpx.MockTransport(answer)))
    df = feeds.hyperliquid("BTC", "1m", 100)
    assert len(df) == 5 and df["timestamp"].iloc[-1].timestamp() * 1000 == now - 60_000  # the open one is not given
    assert seen[0]["interval"] == "1m" and seen[0]["coin"] == "BTC"
    with pytest.raises(ValueError, match="ne connaît pas NOPE"):
        feeds.hyperliquid("NOPE", "1m", 100)


def test_hyperliquid_stream_waits_for_its_history():
    s = feeds._HyperStream()
    s.thread = __import__("threading").current_thread()  # no line is opened
    assert s.read("BTC", "1m", 3) is None
    s.take({"channel": "candle", "data": candle(180_000, 5)})
    assert s.read("BTC", "1m", 3) is None  # no history yet
    s.fill("BTC", "1m", [candle(k * 60_000, k) for k in range(4)], time.monotonic() + 1)
    assert [float(r["c"]) for r in s.read("BTC", "1m", 3)] == [1, 2, 5]  # the live bar wins over the older copy
    s.take({"channel": "candle", "data": candle(240_000, 6)})
    assert [float(r["c"]) for r in s.read("BTC", "1m", 3)] == [2, 5, 6]
    s.heard -= 60
    assert s.read("BTC", "1m", 3) is None  # silent line: the question goes to the server again


def test_hyperliquid_markets(monkeypatch, web):
    def ctx(px, prev="100"):
        return {"funding": "0.0000125", "markPx": px, "oraclePx": px, "openInterest": "10", "dayNtlVlm": px, "prevDayPx": prev}

    def answer(request):
        q = json.loads(request.content)
        body = {"perpDexs": [None, {"name": "xyz", "fullName": "XYZ"}], "perpCategories": [["xyz:SP500", "indices"], ["xyz:GOLD", "commodities"]],
                "metaAndAssetCtxs": [{"universe": [{"name": "xyz:SP500", "maxLeverage": 50}, {"name": "xyz:GOLD"}, {"name": "xyz:OLD", "isDelisted": True}]}, [ctx("7000"), ctx("3500"), ctx("1")]]
                if q.get("dex") == "xyz" else [{"universe": [{"name": "BTC", "maxLeverage": 40}]}, [ctx("110")]],
                "l2Book": {"time": 1_798_000_000_000, "levels": [[{"px": "99", "sz": "2", "n": 1}], [{"px": "101", "sz": "1", "n": 1}]]}}.get(q["type"])
        return httpx.Response(200, json=body)
    monkeypatch.setattr(openfeeds, "transport", httpx.MockTransport(answer))
    openfeeds._copies.clear()
    r = web.get("/api/hyperliquid").json()
    assert [(p["coin"], p["kind"], p["place"]) for p in r["perps"]] == [("xyz:SP500", "indices", "XYZ"), ("xyz:GOLD", "metals", "XYZ"), ("BTC", "crypto", "Hyperliquid")]
    btc = r["perps"][-1]
    assert btc["oi_usd"] == 1100 and btc["day_pct"] == pytest.approx(10) and btc["year_pct"] == pytest.approx(0.00125 * 24 * 365)
    b = web.get("/api/hyperliquid/book").json()
    assert b["mid"] == 100 and b["imbalance"] == pytest.approx((198 - 101) / 299)
    openfeeds._copies.clear()
