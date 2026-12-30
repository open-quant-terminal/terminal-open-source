"""How each output is drawn (openterminal/display.py), held against the values it really gives."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from openterminal import api
from openterminal.derived import BASE
from openterminal.display import CANDLES, PRICE_UNIT, STATES, VOLUME_UNIT, describe
from openterminal.indicators import _PERIOD, CATALOG, Cache
from openterminal.stance import NEUTRAL

from .conftest import GAPS, YEARS

DRAWS = {"line", "hist", "step", "zone", "dots", "arrow", "state", "window", "hidden"}
VIEW = 200  # bars on screen


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_the_description_is_complete(name):
    ind, d = CATALOG[name], describe(name)
    assert list(d["outputs"]) == list(ind.outputs)
    json.dumps(d, allow_nan=False)
    shown = [o for o in d["outputs"].values() if o["draw"] != "hidden"]
    assert shown and len({o["label"] for o in shown}) == len(shown), "two outputs with the same name"
    for o, x in d["outputs"].items():
        assert x["draw"] in DRAWS and x["pane"] in ("price", "own")
        assert 0 < len(x["label"]) <= 28 and not set(x["label"]) & set(":;—_"), x["label"]
        for link in ("to", "fill", "paints"):
            assert x.get(link, o) in ind.outputs
        if x["draw"] == "hidden":  # never by mistake: a direction flag, or the other edge of a zone
            assert o in ind.off_price or any(y.get("to") == o for y in d["outputs"].values())
        assert ("states" in x) == (x["draw"] in ("state", "window"))
        assert x["draw"] not in ("arrow", "window") or x["pane"] == "price", "an event or an hour belongs on the price"
    assert (d["decimals"] is None) == ("format" in d)
    if ind.overlay:
        assert all(x["pane"] == "price" and x["draw"] not in ("hist", "state", "arrow") for x in d["outputs"].values()) and d["bounds"] is None and not d["guides"]
    lo, hi = d["bounds"] or (None, None)
    assert all((lo is None or lo <= g) and (hi is None or g <= hi) for g in d["guides"]), "a guide outside the pane"


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_the_description_fits_the_values(name, bars, days, gappy):
    ind, d = CATALOG[name], describe(name)
    cache = days if name in YEARS else gappy if name in GAPS else Cache(bars)
    df, px = cache.df, cache.df["close"].to_numpy()
    high, low = df["high"].to_numpy(), df["low"].to_numpy()
    lo, hi = d["bounds"] or (None, None)
    for (o, x), v in zip(d["outputs"].items(), cache.get(name), strict=True):
        ok = np.isfinite(v)
        if not ok.any():
            continue
        w = v[ok]
        if x["draw"] in ("state", "window"):
            assert set(np.unique(w)) <= {float(k) for k in x["states"]}, (o, np.unique(w))
        elif x["draw"] == "arrow" or "at" in x:
            assert set(np.unique(np.sign(w))) <= {-1.0, 0.0, 1.0} and len(np.unique(w)) <= 5, o
            assert (np.count_nonzero(w) < 0.45 * len(v)), (o, "too frequent for a marker")
            if "at" in x:
                assert w.min() >= 0 or name in NEUTRAL, "an event with a direction needs an arrow"
        elif x["draw"] == "hidden":
            if o not in ind.off_price:
                assert np.median(np.abs(w / px[ok] - 1)) < 0.3
        elif x["pane"] == "price":
            assert w.min() > 0 and np.median(np.abs(w / px[ok] - 1)) < (0.8 if name in YEARS else 0.3), (o, "far from the price")
            if x.get("fit", True):  # what is allowed to move the price scale never flattens the candles
                squeeze = []
                for a in range(len(v) - VIEW, len(v) // 2, -VIEW):
                    z = v[a:a + VIEW][ok[a:a + VIEW]]
                    if len(z):
                        top, bottom = high[a:a + VIEW].max(), low[a:a + VIEW].min()
                        squeeze.append((max(top, z.max()) - min(bottom, z.min())) / (top - bottom))
                assert not squeeze or np.median(squeeze) < 2, (o, squeeze)
        else:
            assert "axis" in x or (lo is None or w.min() >= lo - 1e-9) and (hi is None or w.max() <= hi + 1e-9), (o, "outside its bounds")
            assert np.median(np.abs(w / px[ok] - 1)) > 0.02, (o, "at price level, yet in its own pane")
            if len(np.unique(w)) > 8 and "format" not in d:
                assert len(np.unique(w.round(d["decimals"]))) > min(20, len(np.unique(w)) * 0.3), (o, "too few decimals")
            if x["draw"] == "line" and not d.get("robust"):  # no curve crushed by its own outliers, on a usual screen
                spread = [np.ptp(np.percentile(z, (5, 95))) / np.ptp(z) for a in range(len(v) - VIEW, len(v) // 2, -VIEW) if len(z := v[a:a + VIEW][ok[a:a + VIEW]]) > 50 and np.ptp(z) > 0]
                assert not spread or np.median(spread) > 0.2, (o, spread)


def test_curves_that_share_a_pane_share_a_scale(bars):
    for name, ind in CATALOG.items():
        d = describe(name)["outputs"]
        own = [k for k, o in enumerate(ind.outputs) if d[o]["pane"] == "own" and d[o]["draw"] in ("line", "hist", "step") and "axis" not in d[o]]
        if ind.overlay or len(own) < 2 or name in YEARS:
            continue
        v = [x[-600:] for k, x in enumerate(Cache(bars).get(name)) if k in own]
        size = [np.nanpercentile(np.abs(x), 95) for x in v if np.isfinite(x).any()]
        assert max(size) < 60 * max(min(size), max(size) / 1e9) or name == "WADDAH", (name, size)


def test_units_follow_the_market(bars):
    """Price x 1024 multiplies the outputs shown as prices, volume x 1024 those shown as volumes, and nothing else."""
    dear, busy = bars.copy(), bars.copy()
    dear[["open", "high", "low", "close"]] *= 1024.0
    busy["volume"] *= 1024.0
    a, b, c = Cache(bars), Cache(dear), Cache(busy)
    for name, ind in CATALOG.items():
        if ind.overlay or BASE.get(name, (name,))[0] in ("ROUNDNUMBER", "SQUARE9", "LINEARREG_ANGLE", "FISHER") or ind.group == "Pattern Recognition":
            continue
        d = describe(name)
        curves = [k for k, o in enumerate(ind.outputs) if d["outputs"][o]["draw"] not in ("state", "window", "arrow")]
        for k in curves:
            x, y, z = (np.nanmedian(np.abs(q.get(name)[k])) if np.isfinite(q.get(name)[k]).any() else 0 for q in (a, b, c))
            if x > 0:
                grows = y / x > 2, z / x > 2
                assert grows[0] == (name in PRICE_UNIT) or name in VOLUME_UNIT or d.get("format") == "auto", (name, "price", y / x)
                assert grows[1] == (name in VOLUME_UNIT) or d.get("format") == "auto", (name, "volume", z / x)


def test_what_a_market_must_give_is_announced(bars):
    """Without volume, an indicator that turns empty or flat says so. The others do not raise a false alarm."""
    mute = Cache(bars.assign(volume=0.0))
    full = Cache(bars)

    def alive(c, name):
        return any(len(np.unique(v[np.isfinite(v)])) > 1 for v in c.get(name))
    for name in CATALOG:
        needs = "volume" in describe(name).get("needs", [])
        if alive(full, name):
            assert alive(mute, name) != needs or needs and name in ("TRIPLESCREEN", "VPROFILE", "DAYPROFILE", "ARMSMA", "FIBBB"), name


def test_examples():
    assert describe("RSI") == {"outputs": {"real": {"label": "RSI", "draw": "line", "pane": "own"}}, "bounds": [0, 100], "guides": [30, 70], "decimals": 1, "warmup": 125,
                               "empty": "Il faut plus d'historique pour calculer cette valeur."}
    macd = describe("MACD")["outputs"]
    assert [macd[o]["draw"] for o in ("macd", "macdsignal", "macdhist")] == ["line", "line", "hist"] and describe("MACD")["format"] == "price"
    assert describe("PIVOT")["outputs"]["r1"] == {"label": "Résistance 1", "draw": "step", "pane": "price", "fit": False}
    zone = describe("ORDERBLOCK")["outputs"]["bull_top"]
    assert (zone["draw"], zone["to"], zone["tone"]) == ("zone", "bull_bottom", "up")
    assert describe("SUPERTREND")["outputs"]["side"] == {"label": "Signal", "draw": "hidden", "pane": "price", "paints": "line"}
    assert describe("SPRING")["outputs"]["side"]["draw"] == "arrow" and describe("INSIDE")["outputs"]["hit"]["at"] == "below"
    zone = describe("KILLZONE")["outputs"]["zone"]
    assert (zone["states"]["2"], zone["draw"], zone["pane"]) == ("Londres", "window", "price") and describe("SILVERBULLET")["max_step"] == 3600
    assert describe("YEAROPEN")["warmup"] == "year" and describe("MONTHPIVOT")["warmup"] == "2 months" and describe("OBV")["warmup"] == "start"
    assert describe("HA")["candles"] == list(CANDLES["HA"])


def test_the_tables_name_real_outputs():
    names = {n for n in CATALOG} | {f"{n}.{o}" for n, i in CATALOG.items() for o in i.outputs}
    from openterminal import display as m
    for table in (m.OWN, m.ALONE, m.START, m.PRICE_UNIT, m.VOLUME_UNIT, m.ANY_UNIT, m.DECIMALS, m.NEEDS_VOLUME, m.NEEDS_INTRADAY, m.STEPS, m.FILLS, m.PAINTS, m.CANDLES, m.BARS, m.FACING, m.REGIMES,
                  m.WINDOWS, m.WHEN, STATES, m.AXIS2, m.FAR, m.FREE, m.GUIDES, m.ROBUST, _PERIOD, m._CURVED, m._CENTRED, *m.WARMUP.values()):
        assert not set(table) - names


def test_served_with_the_catalogue():
    got = {i["name"]: i["display"] for i in TestClient(api.app).get("/api/indicators").json()}
    assert len(got) == len(CATALOG) and got["MACD"] == describe("MACD")
