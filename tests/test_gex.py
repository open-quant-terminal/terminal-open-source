import math

import httpx
import numpy as np
import pandas as pd
import pytest

from openterminal import data, gex, library, openfeeds


def chain(rows):
    """(strike, call, open interest), 30 days, volatility 20 %, forward = spot."""
    return pd.DataFrame([{"expiry": "2027-01-29", "t": 30 / 365, "strike": float(k), "call": c, "price": 1.0, "carry": 1.0, "disc": 1.0, "iv": 0.2, "units": float(u)} for k, c, u in rows])


def test_known_price_and_gamma():
    """Hull's example: S 42, K 40, r 10 %, volatility 20 %, 6 months: call 4.76, put 0.81. Gamma by a formula written apart."""
    d = math.exp(-0.05)
    assert gex.black(True, 42 / d, 40, 0.5, 0.2, d) == pytest.approx(4.76, abs=0.005)
    assert gex.black(False, 42 / d, 40, 0.5, 0.2, d) == pytest.approx(0.81, abs=0.005)
    d1 = (math.log(42 / 40) + (0.1 + 0.02) * 0.5) / (0.2 * math.sqrt(0.5))
    assert gex.gamma(42, 42 / d, 40, 0.5, 0.2, d) == pytest.approx(math.exp(-d1 * d1 / 2) / math.sqrt(2 * math.pi) / (42 * 0.2 * math.sqrt(0.5)))


def test_parity_and_curvature():
    for f, k, t, v in ((100, 90, 0.1, 0.3), (100, 120, 1, 0.5), (100, 100, 0.01, 0.1)):
        c, p = (float(gex.black(x, f, k, t, v, 0.97)) for x in (True, False))
        assert c - p == pytest.approx(0.97 * (f - k))
        h, b = 0.01, lambda s, f=f, k=k, t=t, v=v: float(gex.black(True, s * f / 100, k, t, v, 0.97))
        assert (b(100 + h) - 2 * b(100) + b(100 - h)) / h**2 == pytest.approx(float(gex.gamma(100, f, k, t, v, 0.97)), rel=1e-3)


def test_volatility_comes_back():
    k = np.array([80.0, 100, 125])
    v = np.array([0.35, 0.2, 0.28])
    assert np.allclose(gex.vol(gex.black(k >= 100, 100, k, 0.2, v), k >= 100, 100, k, 0.2), v)
    assert np.isnan(gex.vol(5.0, True, 100, 90, 0.1))  # under its intrinsic value


def test_one_strike_book():
    m = gex.measure(chain([(100, True, 1000)]), 100)
    want = float(gex.gamma(100, 100, 100, 30 / 365, 0.2)) * 1000 * 100**2 * 0.01
    assert m["net"] == pytest.approx(want) and m["call_wall"] == 100 and m["put_wall"] is None and m["flip"] is None and m["max_pain"] == 100
    assert gex.measure(chain([(100, False, 1000)]), 100)["net"] == pytest.approx(-want)
    assert gex.measure(chain([(100, True, 1000), (100, False, 1000)]), 100)["net"] == pytest.approx(0)
    assert m["move"] == pytest.approx(100 * 0.2 * math.sqrt(30 / 365))


def test_flip_between_two_equal_walls():
    """Puts at 95, calls at 105, same size: the sign changes where both gammas are equal, d1 opposite, S² = 95·105·exp(-v²T)."""
    m = gex.measure(chain([(95, False, 1000), (105, True, 1000)]), 100)
    assert m["flip"] == pytest.approx(math.sqrt(95 * 105 * math.exp(-0.04 * 30 / 365)), rel=1e-4)
    assert (m["call_wall"], m["put_wall"]) == (105, 95)
    assert gex.net_at(chain([(95, False, 1000), (105, True, 1000)]), np.array([90.0, 110.0])).tolist()[0] < 0


def test_conversion_reads_the_same_moments():
    t = pd.date_range("2026-12-01 14:00", periods=40, freq="5min", tz="UTC").as_unit("us")
    under = pd.Series(np.linspace(600, 620, 40), index=t)
    chart = under * 41.5
    assert gex.convert(chart, under)["ratio"] == pytest.approx(41.5)
    late = pd.Series(chart.to_numpy(), index=t + pd.Timedelta(days=3))
    with pytest.raises(ValueError, match="même moment"):
        gex.convert(late, under)


def test_where_the_options_are():
    def at(con, symbol):
        name = data.save(data.safe_name(con, symbol, "1h"), pd.DataFrame({"timestamp": pd.date_range("2026-12-01", periods=3, freq="1h", tz="UTC"),
                                                                                **dict.fromkeys(("open", "high", "low", "close", "volume"), 1.0)}))
        data.set_source(name, con, symbol, "1h")
        return gex.target(name)[2:4]
    assert at("yahoo", "ES=F") == ("yahoo", "^SPX") and at("dukascopy", "US100") == ("yahoo", "QQQ") and at("hyperliquid", "xyz:NVDA") == ("yahoo", "NVDA")
    assert at("hyperliquid", "BTC") == at("crypto", "coinbase:BTC/USD") == ("deribit", "BTC") and gex.target("spy")[3] == "SPY" and gex.target("BTC")[2] == "deribit"
    for con, s in (("yahoo", "EURUSD=X"), ("yahoo", "^GDAXI"), ("yahoo", "ZC=F")):
        with pytest.raises(ValueError, match="Aucune chaîne"):
            at(con, s)
    assert set(gex.CHAINS) <= set(library.ASSETS)


def test_deribit_answer(monkeypatch):
    from datetime import UTC, datetime, timedelta
    day = (datetime.now(UTC) + timedelta(days=10)).strftime("%d%b%y").upper().lstrip("0")

    def answer(request):
        if "book_summary" not in request.url.path:
            return httpx.Response(200, json={"result": []})
        base = "BTC" if request.url.params["currency"] == "BTC" else "BTC_USDC"
        return httpx.Response(200, json={"result": [{"instrument_name": f"{base}-{day}-{k}-{s}", "mark_iv": 50,
                                                     "underlying_price": 50100, "estimated_delivery_price": 50000, "mark_price": 0.01, "open_interest": q}
                                                    for k, s, q in ((45000, "P", 30), (45000, "C", 1), (50000, "C", 5), (50000, "P", 5), (55000, "C", 40), (55000, "P", 1))]})
    monkeypatch.setattr(openfeeds, "transport", httpx.MockTransport(answer))
    openfeeds._copies.clear()
    r = gex.levels("BTC")
    level = {x["id"]: x["price"] for x in r["levels"]}
    assert (level["call_wall"], level["put_wall"], r["spot"], r["source"]) == (55000, 45000, 50000, "Deribit")
    assert next(s for s in r["strikes"] if s["strike"] == 55000)["call_oi"] == 80  # both kinds of options are added
    assert r["assumption"] and not r["conversion"]["needed"] and r["net"] == pytest.approx(sum(s["net"] for s in r["strikes"])) == pytest.approx(sum(e["net"] for e in r["expiries"]))
    texts = [x[k] for x in r["levels"] for k in ("label", "why")] + [r["assumption"], r["delay"], r["regime"]["why"], r["conversion"]["say"], *r["notes"]]
    assert not any(":" in t or ";" in t for t in texts)
    openfeeds._copies.clear()
