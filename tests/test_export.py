"""Exports: the kernels against the catalogue, the exported files run without the terminal, the comparison of two lists of trades."""
import json
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from openterminal import data
from openterminal.connectors import demo
from openterminal.derived import BASE
from openterminal.engine import Account, Costs
from openterminal.exporters import CATALOG, MINUTES, NOTES, TARGETS, check, compare, core, coverage, export, exportable, python_target, rows, same_trades
from openterminal.exporters.kernels import KERNELS
from openterminal.indicators import Cache
from openterminal.stance import stance, strength
from openterminal.strategy import cond, generate, ind, library, make, run, signals

from .export_lab import Pine, compiler, mql_to_cpp, ninja_to_cpp, run_cpp

FREE = Costs(0, 0, 0)


def spec(*long, short=(), out=(), sl=1.5, tp=3, name="Example"):
    return {"name": name, "long": list(long), "short": list(short), "exit_long": list(out), "exit_short": [], "sl_atr": sl, "tp_atr": tp, "atr": 14}


CROSS = spec(cond(ind("EMA", timeperiod=10), "cross_up", ind("EMA", timeperiod=30)), short=[cond(ind("EMA", timeperiod=10), "cross_down", ind("EMA", timeperiod=30))])
MIXED = spec({**cond(ind("MACD"), "cross_up", ind("MACD", 1)), "within": 4}, cond(ind("RSI"), "<", 70), cond("volume", ">", 0),
             short=[cond("close", "cross_down", ind("SUPERTREND"))], out=[cond(ind("HOUR"), ">", 20)])
BANDS = spec(cond("close", "cross_up", ind("BBANDS", 2)), short=[cond(ind("SESSION"), "<", "close"), cond(ind("ADX"), ">", 20)], sl=2, tp=0)

PERIODS = spec(cond("close", "cross_up", ind("WEEKOPEN")), cond("close", ">", ind("MONTHOPEN")), cond(ind("MONTHVWAP"), ">", 0), cond(ind("PREVMONTH", 1), ">", 0),
               short=[cond("close", "cross_down", ind("WEEKVWAP"))], out=[cond("close", "cross_down", ind("PREVWEEK", 2))], sl=3)


FORMULAS = spec({"any": [cond({"calc": "sub", "x": ["hl2", {"calc": "sma", "x": ["close"], "n": 12}], "lag": 1}, "cross_up", 0),
                         cond("close", ">=", {"calc": "add", "x": [{"calc": "highest", "x": ["high"], "n": 15, "lag": 1}, {"calc": "mul", "x": [ind("ATR"), .2]}]})], "within": 2},
                cond({"calc": "since", "when": [cond("close", "cross_up", ind("SMA", timeperiod=9))]}, "<=", 15), cond({"calc": "div", "x": ["close", {"calc": "wma", "x": ["low"], "n": 7}]}, ">", 1),
                short=[{"all": [cond({"calc": "change", "x": ["close"], "n": 3}, "<", 0), cond({"calc": "value", "when": [cond(ind("RSI"), ">", 55)], "x": ["low"]}, ">", "close")]}])


def bare(r):
    return [(int(t[0]), int(t[1]), int(t[2]), float(t[3]), float(t[4]), ("signal", "stop", "target", "end")[int(t[7])]) for t in r.trades]


def agree(mine, other, tol=1e-7):
    assert len(mine) == len(other)
    for a, b in zip(mine, other, strict=True):
        assert a[:3] == b[:3] and a[5] == b[5] and abs(a[3] / b[3] - 1) < tol and abs(a[4] / b[4] - 1) < tol, (a, b)


# ---------------------------------------------------------------- calculations

def values(name, params, df, minutes):
    """The kernel alone, printed in the mode that stops on any missing value compared."""
    g = core.Graph(minutes)
    outs, p = KERNELS[name](g, **params), core.PythonPrinter(g, True)
    src = ["import math", "nan = float('nan')", python_target._SURE, "def f(df):", "    n = len(df)",
           "    open, high, low, close, volume = (df[k].astype('float64').tolist() for k in ('open', 'high', 'low', 'close', 'volume'))"]
    src += [f"    {k} = {v}" for k, v in python_target._CLOCK.items()]
    for b in g.blocks:
        src += [*(f"    {o} = [nan] * n" for o in b.outs), "    for i in range(n):", *p.body(b.code[0].body, 2)]
    space = {"pd": pd, "np": np}
    exec("\n".join([*src, f"    return {', '.join(outs)},"]), space)
    return space["f"](df)


def test_every_kernel_equals_the_catalogue():
    """Same values, same missing bars, on prices that move by steps of 2: ties and flat bars included."""
    df, bad = demo("F3", "1h", 1000), []
    df[["open", "high", "low", "close"]] = (df[["open", "high", "low", "close"]] / 2).round() * 2
    cache = Cache(df)
    for name in sorted(set(KERNELS) - {"ZSCORE"}):  # on a flat window the terminal gives 0 or nothing, by the rounding of a rolling sum
        params = CATALOG[name].params
        for want, got in zip(cache.get(name, params), values(name, params, df, 60), strict=True):
            got = np.array(got)
            if (np.isnan(want) != np.isnan(got)).any() or not np.nanmax(np.abs(want - got)) <= 1e-7 * max(np.nanmean(np.abs(want)), 1e-9):
                bad.append(name)
    assert not bad


@pytest.mark.parametrize("cut", [0, 24, 48, 100, 144, 150, 600])
def test_a_cut_first_period_is_left_out_by_both(cut):
    """The data starts on any day: open, range and VWAP of a week or a month wait for the first whole one, in the catalogue and in the exports."""
    at = pd.date_range("2023-12-31", periods=24 * 100, freq="h", tz="UTC")
    c = 100 + np.cumsum(np.random.default_rng(4).normal(0, 0.2, len(at)))
    df = pd.DataFrame({"timestamp": at, "open": c, "high": c + 0.3, "low": c - 0.3, "close": c + 0.1, "volume": 5.0}).iloc[cut:].reset_index(drop=True)
    day, cache = df["timestamp"].dt.day, Cache(df)
    monday, first = np.flatnonzero(df["timestamp"].dt.day_of_week == 0)[0], np.flatnonzero(day == 1)[0]
    first = 0 if day[0] <= 5 else first
    monday = 0 if df["timestamp"][0].day_of_week <= 1 else monday
    for name in ("WEEKOPEN", "WEEKVWAP", "PREVWEEK", "MONTHOPEN", "MONTHVWAP", "PREVMONTH"):
        for want, got in zip(cache.get(name, {}), values(name, {}, df, 60), strict=True):
            np.testing.assert_allclose(got, want, rtol=1e-9, err_msg=name)
            begin = np.flatnonzero(~np.isnan(want))[0]
            assert begin == (monday if "WEEK" in name else first) or name.startswith("PREV") and begin > (monday if "WEEK" in name else first), (name, begin)


def test_exported_python_runs_alone_and_gives_the_same_trades(tmp_path):
    """A process without our package, numba or TA-Lib."""
    guard = tmp_path / "guard.py"
    guard.write_text("import sys, runpy\nclass No:\n    def find_spec(self, n, p=None, t=None):\n        if n.split('.')[0] in ('numba', 'openterminal', 'talib'):\n            raise ImportError(n)\n"
                     "sys.meta_path.insert(0, No())\nsys.argv = sys.argv[1:]\nrunpy.run_path(sys.argv[0], run_name='__main__')\n")
    seen = 0
    for k, (s, tf, m) in enumerate([(CROSS, "1h", 60), (MIXED, "5m", 5), (BANDS, "4h", 240), (library()[500], "1d", 1440), (generate(1, 4)[0], "15m", 15)]):
        df, money = demo(f"SUB{k}", tf, 1500), (Costs(4, 2, 1), Account(cash=20_000, risk=0.02))
        (tmp_path / "s.py").write_text(export(s, "python", m, costs=money[0], account=money[1])["code"], "utf-8")
        df.to_csv(tmp_path / "bars.csv", index=False)
        ran = subprocess.run([sys.executable, "-I", "-W", "ignore", str(guard), str(tmp_path / "s.py"), str(tmp_path / "bars.csv"), str(tmp_path / "out.csv")], capture_output=True, cwd=tmp_path)
        assert ran.returncode == 0, ran.stderr.decode(errors="replace")[-2000:]
        o, mine = pd.read_csv(tmp_path / "out.csv"), rows(run(s, Cache(df), *money))
        other = [(pd.Timestamp(a).isoformat(), pd.Timestamp(b).isoformat(), d, x, y, r) for a, b, d, x, y, r in zip(o.entry_time, o.exit_time, o.side, o.entry, o.exit, o.reason, strict=True)]
        assert len(mine) == len(other) == same_trades(mine, other), s["name"]
        seen += len(mine)
    assert seen > 100


@pytest.mark.parametrize("s", [CROSS, MIXED, BANDS, PERIODS, FORMULAS])
def test_pine_text_gives_the_same_trades(s):
    df = demo("PINE", "1h", 2400 if s is PERIODS else 1200)
    mine = bare(run(s, Cache(df), FREE))
    assert len(mine) > 10
    agree(mine, Pine(export(s, "pine", 60, costs=FREE)["code"]).run(df, 60))


@pytest.mark.skipif(not compiler(), reason="no C++ compiler")
@pytest.mark.parametrize("target", ["mql5", "ninjascript"])
@pytest.mark.parametrize("s", [MIXED, PERIODS, FORMULAS])
def test_robots_give_the_same_trades_and_send_nothing_by_default(s, target, tmp_path):
    df = demo("ROBOT", "1h", 3600 if s is PERIODS else 1200)
    df = df[df["timestamp"].dt.day_of_week < 5].reset_index(drop=True)  # closed at the weekend, when the clock of the server changes
    code = export(s, target, 60, costs=FREE)["code"]
    cpp = mql_to_cpp(code, 60) if target == "mql5" else ninja_to_cpp(code)
    trades, sent = run_cpp(cpp, df, tmp_path)
    agree(bare(run(s, Cache(df), FREE)), trades)
    assert sent > 10
    live, sent = run_cpp(cpp, df, tmp_path, live=True)
    assert live == [] and sent == 0


# ---------------------------------------------------------------- refusals and text

def test_what_cannot_be_said_exactly_is_refused_by_name():
    for target in ("pine", "mql5", "ninjascript"):
        with pytest.raises(ValueError, match="APEN"):
            export(spec(cond(ind("APEN"), ">", 0)), target, 60)
    for name in sorted(python_target.REFUSED):
        with pytest.raises(ValueError, match=name):
            export(spec(cond(ind(name), ">", 0)), "python", 60)
    for more, name in (({"sl_atr": 1, "exits": {"trail": {"kind": "r", "v": 1}}}, "stop suiveur"), ({"hours": {"from": "09:00", "to": "12:00"}}, "horaires"),
                       ({"long": [cond({"price": "close", "tf": "1d"}, ">", 1)]}, "autre unité")):
        for target in TARGETS:
            with pytest.raises(ValueError, match=name):
                export({**CROSS, **more}, target, 60)
    with pytest.raises(ValueError, match="7 minutes"):
        export(CROSS, "pine", 7)
    with pytest.raises(ValueError, match="Export inconnu"):
        export(CROSS, "cobol", 60)


@pytest.mark.parametrize("part", range(8))
def test_every_reading_exports_and_gives_the_same_positions(part):
    """What exportable() promises is kept: the file of each reading takes the same position on every bar once started."""
    df, bad = demo("EXPO", "1h", 1500), []
    cache = Cache(df)
    for name in list(BASE)[part::8]:
        st = stance(name)
        a, b = st if st else (strength(name), strength(name, None, False))
        s = make("Essai", name, [a], [b], sl=2, tp=3)
        if not exportable(name, "python"):
            with pytest.raises(ValueError, match=BASE[name][0]):
                export(s, "python", 60)
            continue
        space = {"__name__": "exported"}
        exec(export(s, "python", 60)["code"].replace("from numba import njit", "raise ImportError"), space)  # numba would compile each file
        if (space["compute"](df)[0] != signals(s, cache)[0].astype(int))[400:].any():
            bad.append(name)
    assert not bad


def test_coverage_counts():
    c = coverage()
    assert c["python"]["count"] == sum(exportable(n, "python") for n in CATALOG) > 0.98 * len(CATALOG)
    assert all(c[t]["count"] == len(KERNELS) for t in ("pine", "mql5", "ninjascript"))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("lang", ["fr", "en"])
def test_header_and_safety(target, lang):
    evil = spec(cond("close", ">", ind("SMA")), name='x"*/ */ \n import os # me@mail.com /srv/someone/file "; {evil} ${x}')
    out = export(evil, target, 60, "BTC-USD", lang=lang)
    code = out["code"]
    assert "me@mail" not in code and "someone" not in code and "\n import os" not in code and "{evil}" not in code
    assert NOTES["promise"][lang == "en"] in code and "BTC-USD" in code and "60 min" in code
    if target in ("mql5", "ninjascript"):
        assert re.search(r"EnableTrading\s*=\s*false", code) and not re.search(r"EnableTrading\s*=\s*true", code)
    if target == "python":
        compile(code, "s.py", "exec")
        assert "openterminal" not in code


def test_french_texts():
    for fr, en in [*NOTES.values(), *((v, "") for v in compare.CAUSES.values())]:
        assert ";" not in fr and "—" not in fr and not re.search(r"\b(vous|votre|vos)\b", fr, re.I) and fr != en


# ---------------------------------------------------------------- list of trades of another platform

@pytest.fixture(scope="module")
def ours():
    df = demo("SHEET", "1h", 3000)
    df = df[df["timestamp"].dt.day_of_week < 5].reset_index(drop=True)
    costs = Costs(4, 2, 1)
    return compare.ours(run(CROSS, Cache(df), costs), costs), run(CROSS, Cache(df), FREE), costs


def test_prices_before_costs_are_the_market_prices(ours):
    """Entries at the open of a bar: the price without costs is known from the free run."""
    free = {t["entry_time"][:19]: t["entry"] for t in ours[1].trades_table()}
    same = [(t["entry"], free[t["entry_time"].isoformat()]) for t in ours[0] if t["entry_time"].isoformat() in free]
    assert len(same) > 30 and all(abs(a / b - 1) < 1e-9 for a, b in same)
    assert compare.sheet(ours[0]).count("\n") == len(ours[0]) + 1


def tv(trades, hours=0):
    out = ["Trade #,Type,Signal,Date/Time,Price USD,Contracts,Profit USD"]
    for k, t in enumerate(trades, 1):
        side, h = "long" if t["side"] > 0 else "short", pd.Timedelta(hours=hours)
        out += [f"{k},Exit {side},{t['reason']},{t['exit_time'] + h:%Y-%m-%d %H:%M},{t['exit']!r},1,0", f"{k},Entry {side},Long,{t['entry_time'] + h:%Y-%m-%d %H:%M},{t['entry']!r},1,0"]
    return "\n".join(out).encode()


def mt(trades, hours=0):
    out = ["Trade History Report", "Time\tDeal\tSymbol\tType\tDirection\tVolume\tPrice\tOrder\tComment"]
    h = pd.Timedelta(hours=hours)
    for t in trades:
        a, b = ("buy", "sell") if t["side"] > 0 else ("sell", "buy")
        out += [f"{t['entry_time'] + h:%Y.%m.%d %H:%M:%S}\t1\tX\t{a}\tin\t1\t{t['entry']!r}\t1\t", f"{t['exit_time'] + h:%Y.%m.%d %H:%M:%S}\t2\tX\t{b}\tout\t1\t{t['exit']!r}\t2\tsl"]
    return "\n".join(out).encode("utf-16")


def nt(trades, hours=0):
    out = ["Trade number;Instrument;Market pos.;Qty;Entry price;Exit price;Entry time;Exit time;Entry name;Exit name"]
    h = pd.Timedelta(hours=hours)
    for k, t in enumerate(trades, 1):
        p = [repr(float(t[x])).replace(".", ",") for x in ("entry", "exit")]
        out.append(f"{k};X;{'Long' if t['side'] > 0 else 'Short'};1;{p[0]};{p[1]};{t['entry_time'] + h:%d/%m/%Y %H:%M:%S};{t['exit_time'] + h:%d/%m/%Y %H:%M:%S};Long;Stop loss")
    return "\n".join(out).encode()


@pytest.mark.parametrize(("write", "name", "hours"), [(tv, "TradingView", -5), (mt, "MetaTrader 5", 3), (nt, "NinjaTrader", 9), (tv, "TradingView", 0)])
def test_same_list_in_three_formats(ours, write, name, hours):
    r = compare.compare(ours[0], write(ours[0], hours), 60, ours[2])
    assert (r["platform"], r["clock_minutes"]) == (name, hours * 60)
    assert r["matched"] == r["same_exit"] == len(ours[0]) and r["missing"] == r["extra"] == 0 and r["causes"] == []


def test_planted_differences_are_found(ours):
    """Two trades removed, one invented, one price moved by 0.5 %, one exit moved by three days."""
    a = ours[0]
    b = [dict(t) for t in a]
    b[10]["entry"] *= 1.005
    b[20]["exit_time"] = b[20]["entry_time"] + pd.Timedelta(days=30)
    new = {**b[30], "side": -b[30]["side"], "entry_time": b[30]["exit_time"] - pd.Timedelta(minutes=60), "exit_time": b[30]["exit_time"]}
    r = compare.compare(a, tv([*b[:5], *b[6:15], *b[16:], new]), 60, ours[2])
    assert (r["matched"], r["missing"], r["extra"]) == (len(a) - 2, 2, 1)
    assert r["same_exit"] == len(a) - 3 and r["worst_entry_gap_bps"] == pytest.approx(50, abs=0.01) and r["median_entry_gap_bps"] == pytest.approx(0, abs=1e-6)
    found = {c["id"]: c["count"] for c in r["causes"]}
    assert found["feed"] == 1 and found["exit"] == 1
    gone = {x["ours"]["entry_time"] for x in r["rows"] if x["state"] == "missing"}
    assert gone == {a[5]["entry_time"].isoformat(), a[15]["entry_time"].isoformat()}


def test_small_sample_and_unknown_files(ours):
    r = compare.compare(ours[0][:8], tv(ours[0][:8]), 60, ours[2])
    assert any("trop peu" in x for x in r["summary"])
    for raw, word in ((b"a,b\n1,2", "non reconnue"), (b"PK\x03\x04", "Excel")):
        with pytest.raises(ValueError, match=word):
            compare.read(raw)


@pytest.mark.parametrize(("text", "value"), [("1,234.50", 1234.5), ("1 234,50", 1234.5), ("1.234,50", 1234.5), ("$-5", -5), ("(12.5)", -12.5),
                                              ("0,123", 0.123), ("64,250", 64250), ("1.08532", 1.08532)])
def test_numbers(text, value):
    assert compare.amount(text) == value


# ---------------------------------------------------------------- routes

def test_routes():
    from openterminal.api import app
    web = TestClient(app, headers={"origin": "http://127.0.0.1:8765", "host": "127.0.0.1:8765"})
    data.save("demo_1h", demo("ROUTE", "1h", 1500))
    q = {"dataset": "demo_1h", "spec": CROSS}
    assert web.get("/api/export/targets").json()["pine"]["count"] == len(KERNELS)
    for target in TARGETS:
        r = web.post("/api/export", json={**q, "target": target})
        assert r.status_code == 200, r.text
        assert r.json()["check"]["ok"] and r.json()["check"]["trades"] == r.json()["check"]["same"] > 10
    r = web.post("/api/export", json={**q, "spec": spec(cond(ind("APEN"), ">", 0)), "target": "pine"})
    assert r.status_code == 400 and "APEN" in r.text
    sheet = web.post("/api/export/trades", json=q).json()
    table = [x.split(",") for x in sheet["csv"].splitlines()[1:]]
    assert sheet["count"] == len(table) > 10
    trades = [{"entry_time": pd.Timestamp(x[1]), "exit_time": pd.Timestamp(x[2]), "side": 1 if x[3] == "long" else -1, "entry": float(x[4]), "exit": float(x[5]), "reason": x[10]} for x in table]
    r = web.post("/api/export/compare", files={"file": ("t.csv", tv(trades, 2))}, data={"test": json.dumps(q)}).json()
    assert r["matched"] == len(table) and r["clock_minutes"] == 120
    assert web.post("/api/export/compare", files={"file": ("t.csv", b"x")}, data={"test": json.dumps(q)}).status_code == 400


def test_check_is_not_blind():
    """The proof shown to the user must fail when the export is wrong."""
    df = demo("BLIND", "1h", 1500)
    assert check(CROSS, df, 60)["same"] == check(CROSS, df, 60)["trades"] > 10
    mine = rows(run(CROSS, Cache(df)))
    wrong = rows(run({**CROSS, "tp_atr": 3.1}, Cache(df)))
    assert same_trades(mine, wrong) < len(mine)
    assert set(MINUTES) >= {60, 1440}
