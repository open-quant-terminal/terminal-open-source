import numpy as np
import pytest

from openterminal import introspect, sheets
from openterminal.indicators import CATALOG, Cache
from openterminal.packs import entries
from openterminal.reference import REFERENCE, compare
from openterminal.strategy import generate, library, run, signals

from .conftest import GAPS, LONG, YEARS


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_two_independent_versions_agree(name, bars, cache, days, gappy, long):
    c = days if name in YEARS else gappy if name in GAPS else long if name in LONG else cache
    r = compare(name, c.df, CATALOG[name].params, c.get(name))
    assert r["ok"] and r["points"] > (300 if name in GAPS else 500), r


def test_every_indicator_has_a_second_version():
    assert set(REFERENCE) == set(CATALOG)
    assert len({e.name for e in entries()}) == len(entries())


def test_comparison_catches_a_wrong_curve(bars, cache):
    assert not compare("SMA", bars, {"timeperiod": 30}, cache.get("SMA", {"timeperiod": 31}))["ok"]
    assert not compare("RSI", bars, {"timeperiod": 14}, cache.get("CMO"))["ok"]


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_every_sheet_is_complete_and_passes_its_checks(name, cache):
    s = sheets.sheet(name, cache)
    assert s["what"] and s["read"]
    assert not [c for c in s["checks"] if c["state"] == "bad"], s["checks"]
    assert "series" in s or s["found"]["count"] >= 0


def test_no_orphan_text():
    assert set(sheets.TEXT) == set(CATALOG)


def test_gallery_covers_everything():
    items = sheets.gallery()["items"]
    assert len(items) == len(CATALOG)
    missing = [i["name"] for i in items if "lines" not in i and "candles" not in i]
    assert len(missing) <= 6, missing


def test_trades_are_explained_by_their_rules(cache):
    checked = 0
    for s in [*library()[::90], *generate(6, 2)]:
        res = run(s, cache)
        for k in range(0, len(res.trades), max(1, len(res.trades) // 4)):
            e = introspect.explain(s, cache, k)
            assert e["exit_bar"] < len(e["time"]) and e["entry_bar"] == e["decision_bar"] + 1
            held_before = e["held"][e["decision_bar"] - 1]
            assert all(r["ok"] for r in e["entry_rules"]) or held_before
            t = e["trade"]
            assert t["best"] >= -1e-9 and t["worst"] >= -1e-9 and -t["worst"] - 1e-9 <= t["move"] <= t["best"] + 1e-9
            if e["reason"] == "stop":
                assert e["stop"] is not None and t["move"] <= -1 + 1e-6
            checked += 1
    assert checked > 30


def test_overview_matches_trades(cache):
    s = library()[300]
    r = run(s, cache)
    rows = introspect.overview(r, cache, signals(s, cache)[1])
    assert np.allclose([x["pnl"] for x in rows], r.trades[:, 6])


def test_only_real_prices_are_drawn_on_the_price(bars):
    """Prices times 400: what is drawn on the candles must follow. A curve that happens to be near the price must not."""
    big = bars.assign(**{c: bars[c] * 400 for c in ("open", "high", "low", "close")})
    a, b = Cache(bars), Cache(big)
    for name, ind in CATALOG.items():
        for out, x, y in zip(ind.outputs, a.get(name), b.get(name), strict=True):
            m = np.isfinite(x) & np.isfinite(y) & (x != 0)
            m[:300] = False
            if not m.any():
                continue
            follows = abs(np.median(y[m] / x[m]) - 400) < 1 and abs(np.median(x[m] / bars["close"].to_numpy()[m]) - 1) < 0.25
            assert follows == (ind.overlay and out not in ind.off_price), (name, out)


def test_an_unknown_average_type_is_not_compared(bars):
    assert compare("MA", bars, {"timeperiod": 30, "matype": 6}, Cache(bars).get("MA", {"timeperiod": 30, "matype": 6})) is None
    assert compare("PPO", bars, {"fastperiod": 5, "slowperiod": 9, "matype": 2}, Cache(bars).get("PPO", {"fastperiod": 5, "slowperiod": 9, "matype": 2}))["ok"]


@pytest.mark.parametrize("part", range(4))  # in pieces, to be run side by side
@pytest.mark.parametrize("change", ["cheap", "no volume", "short"])
def test_no_false_alarm_on_unusual_data(bars, change, part):
    d = bars.copy()
    if change == "cheap":
        d[["open", "high", "low", "close"]] *= 1e-4
    elif change == "no volume":
        d["volume"] = 0.0
    else:
        d = d.tail(60).reset_index(drop=True)
    c = Cache(d)
    for name in list(CATALOG)[part::4]:
        assert not [x for x in sheets.checks(name, c, {}) if x["state"] == "bad"], name
