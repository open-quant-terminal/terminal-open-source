"""Strategies are plain JSON, never code: they can be generated, optimised, shared and checked safely.

{"name": "...", "family": "...",
 "long":  [{"a": operand, "op": ">", "b": operand}, ...],   every condition must hold to enter
 "short": [...],
 "exit_long": [...], "exit_short": [...],                    optional, every condition must hold to leave
 "sl_atr": 2.0, "tp_atr": 3.0, "atr": 14}                    0 = none

operand: a number, a price name ("close"), or {"ind": "RSI", "p": {"timeperiod": 14}, "out": 0, "lag": 0}
op: > < cross_up cross_down
A condition can carry "within": 10. It then holds when it was true on at least one of the last 10 bars, the current one included.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import random
from collections.abc import Callable

import numpy as np
from numba import njit

from .derived import BASE
from .engine import Account, Costs, Result, backtest
from .indicators import CATALOG, Cache
from .stance import BREAKOUT, CLOCK, FLAG, GAUGE, MORE, READ, STATE, STRENGTH, ZONES, context, recent, stance, strength

PRICES = ("open", "high", "low", "close", "volume")
OPS = (">", "<", "cross_up", "cross_down")
SIDES = ("long", "short", "exit_long", "exit_short")


def validate(spec: dict) -> dict:
    extra = set(spec) - {"name", "family", "id", "sl_atr", "tp_atr", "atr", *SIDES}
    if extra:
        raise ValueError(f"unknown fields: {sorted(extra)}")
    if not spec.get("long") and not spec.get("short"):
        raise ValueError("a strategy needs at least one entry condition")
    for side in SIDES:
        conds = spec.get(side) or []
        if len(conds) > 10:
            raise ValueError(f"{side}: 10 conditions at most")
        for c in conds:
            if not isinstance(c, dict) or not {"a", "op", "b"} <= set(c):
                raise ValueError(f"{side}: each condition needs a, op and b")
            if c["op"] not in OPS:
                raise ValueError(f"unknown operator: {c['op']}")
            if not 1 <= int(c.get("within") or 1) <= 200:
                raise ValueError("within must be between 1 and 200 bars")
            for x in (c["a"], c["b"]):
                _check_operand(x)
    for k in ("sl_atr", "tp_atr"):
        if not 0 <= float(spec.get(k, 0)) <= 100:
            raise ValueError(f"{k} must be between 0 and 100")
    if not 1 <= int(spec.get("atr", 14)) <= 500:
        raise ValueError("atr must be between 1 and 500")
    return spec


def _check_operand(x) -> None:
    if isinstance(x, bool) or x is None:
        raise ValueError("invalid operand")
    if isinstance(x, (int, float)):
        return
    if isinstance(x, str):
        if x not in PRICES:
            raise ValueError(f"unknown price: {x}")
        return
    ind = CATALOG.get(x.get("ind"))
    if ind is None:
        raise ValueError(f"unknown indicator: {x.get('ind')}")
    if not 0 <= int(x.get("out", 0)) < len(ind.outputs):
        raise ValueError(f"{ind.name}: output out of range")
    if not 0 <= int(x.get("lag", 0)) <= 500:
        raise ValueError("lag must be between 0 and 500: a negative lag would read the future")


def _operand(x, cache: Cache) -> np.ndarray:
    n = len(cache.df)
    if isinstance(x, (int, float)):
        return np.full(n, float(x))
    if isinstance(x, str):
        return cache.df[x].to_numpy("float64")
    v = cache.get(x["ind"], x.get("p"))[int(x.get("out", 0))]
    lag = int(x.get("lag", 0))
    return np.r_[np.full(min(lag, n), np.nan), v[:max(0, n - lag)]] if lag else v


def _all(conds: list | None, cache: Cache) -> np.ndarray:
    n = len(cache.df)
    if not conds:
        return np.zeros(n, bool)
    ok = np.ones(n, bool)
    for c in conds:
        a, b = _operand(c["a"], cache), _operand(c["b"], cache)
        if c["op"] == ">":
            hit = a > b
        elif c["op"] == "<":
            hit = a < b
        else:
            above = a > b if c["op"] == "cross_up" else a < b
            before = a <= b if c["op"] == "cross_up" else a >= b  # False on NaN, so no signal on the first value
            hit = above & np.r_[False, before[:-1]]
        k = int(c.get("within") or 1)
        if k > 1:  # bars since the last time it was true
            i = np.arange(n)
            last = np.maximum.accumulate(np.where(hit, i, -k))
            hit = i - last < k
        ok &= hit
    return ok


@njit(cache=True)
def _hold(long, short, out_long, out_short):
    n = len(long)
    t = np.zeros(n, np.int64)
    s = before = 0
    for i in range(n):
        if s > 0 and out_long[i] or s < 0 and out_short[i]:
            s = 0
        now = 1 if long[i] and not short[i] else -1 if short[i] and not long[i] else 0
        if now != 0:
            s = now
        t[i] = 2 * s if now != 0 and now != before else s
        before = now
    return t


def signals(spec: dict, cache: Cache) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wanted position at each close (1, -1 or 0; 2 or -2 on the bar where the entry signal has just appeared), stop distance, target distance (in price)."""
    validate(spec)
    parts = [_all(spec.get(s), cache) for s in SIDES]
    atr = cache.get("ATR", {"timeperiod": int(spec.get("atr", 14))})[0]
    zeros = np.zeros(len(cache.df))
    sl, tp = float(spec.get("sl_atr", 0)), float(spec.get("tp_atr", 0))
    return _hold(*parts), atr * sl if sl else zeros, atr * tp if tp else zeros


def run(spec: dict, cache: Cache, costs: Costs = Costs(), account: Account = Account()) -> Result:
    return backtest(cache.df, *signals(spec, cache), costs, account)


# ---------------------------------------------------------------- building blocks

def ind(name: str, out: int = 0, lag: int = 0, **p) -> dict:
    x = {"ind": name}
    if p:
        x["p"] = p
    if out:
        x["out"] = out
    if lag:
        x["lag"] = lag
    return x


def cond(a, op, b) -> dict:
    return {"a": a, "op": op, "b": b}


def make(family: str, name: str, long, short, xl=None, xs=None, sl=0.0, tp=0.0) -> dict:
    s = {"name": name, "family": family, "long": long, "short": short, "sl_atr": sl, "tp_atr": tp, "atr": 14}
    if xl:
        s["exit_long"] = xl
    if xs:
        s["exit_short"] = xs
    s["id"] = spec_id(s)
    return s


def spec_id(s: dict) -> str:
    core = {k: v for k, v in s.items() if k not in ("id", "name", "family")}
    return hashlib.sha1(json.dumps(core, sort_keys=True).encode()).hexdigest()[:10]


def _pair(family, name, a, b, ops=(">", "<"), **kw):
    return make(family, name, [cond(a, ops[0], b)], [cond(a, ops[1], b)], **kw)


def _reversal(family, name, x, lo, hi, mid, **kw):
    return make(family, name, [cond(x, "<", lo)], [cond(x, ">", hi)], [cond(x, ">", mid)], [cond(x, "<", mid)], **kw)


def library() -> list[dict]:
    """1000 textbook strategies. None has a demonstrated edge: they are raw material, not signals."""
    out: list[dict] = []
    risks = [(0.0, 0.0), (1.5, 3.0), (2.0, 2.0), (3.0, 6.0)]
    crosses = [(5, 20), (8, 21), (10, 30), (10, 50), (12, 26), (20, 50), (20, 100), (50, 100), (50, 200)]
    for sl, tp in risks:
        r = {"sl": sl, "tp": tp}
        tag = f" · SL {sl:g} TP {tp:g} ATR" if sl else ""
        for ma in ("SMA", "EMA", "WMA", "DEMA", "KAMA"):
            for f, s in crosses:
                out.append(_pair("Moving average cross", f"{ma} {f}/{s}{tag}", ind(ma, timeperiod=f), ind(ma, timeperiod=s), **r))
        for n in (10, 20, 50, 100, 200):
            for ma in ("SMA", "EMA", "WMA"):
                out.append(_pair("Price vs average", f"Close vs {ma} {n}{tag}", "close", ind(ma, timeperiod=n), **r))
        for n in (7, 14, 21):
            for lo in (20, 25, 30, 35):
                out.append(_reversal("RSI reversal", f"RSI {n} {lo}/{100 - lo}{tag}", ind("RSI", timeperiod=n), lo, 100 - lo, 50, **r))
        for n in (7, 14, 21, 28):
            for d in (0, 5, 10):
                x = ind("RSI", timeperiod=n)
                out.append(make("RSI momentum", f"RSI {n} above {50 + d}{tag}", [cond(x, ">", 50 + d)], [cond(x, "<", 50 - d)], **r))
        for f, s, g in ((12, 26, 9), (8, 17, 9), (5, 35, 5), (20, 50, 10)):
            p = {"fastperiod": f, "slowperiod": s, "signalperiod": g}
            out.append(_pair("MACD", f"MACD {f}/{s}/{g} signal{tag}", ind("MACD", **p), ind("MACD", 1, **p), **r))
            out.append(_pair("MACD", f"MACD {f}/{s}/{g} zero{tag}", ind("MACD", **p), 0, **r))
        for n in (10, 20, 30, 50):
            for k in (1.5, 2.0, 2.5):
                p = {"timeperiod": n, "nbdevup": k, "nbdevdn": k}
                up, mid, dn = (ind("BBANDS", i, **p) for i in range(3))
                out.append(make("Bollinger reversal", f"Bollinger {n}/{k:g} fade{tag}", [cond("close", "<", dn)], [cond("close", ">", up)],
                                [cond("close", ">", mid)], [cond("close", "<", mid)], **r))
                out.append(make("Bollinger breakout", f"Bollinger {n}/{k:g} break{tag}", [cond("close", ">", up)], [cond("close", "<", dn)],
                                [cond("close", "<", mid)], [cond("close", ">", mid)], **r))
        for n in (10, 20, 40, 55, 80, 100):
            for m in (2, 3):
                out.append(make("Donchian breakout", f"Donchian {n}/{n // m}{tag}",
                                [cond("close", ">", ind("DONCHIAN", 0, 1, n=n))], [cond("close", "<", ind("DONCHIAN", 2, 1, n=n))],
                                [cond("close", "<", ind("DONCHIAN", 2, 1, n=n // m))], [cond("close", ">", ind("DONCHIAN", 0, 1, n=n // m))], **r))
        for n in (10, 20, 50):
            for k in (1.0, 1.5, 2.0):
                out.append(make("Keltner breakout", f"Keltner {n}/{k:g}{tag}", [cond("close", ">", ind("KELTNER", 0, n=n, mult=k))],
                                [cond("close", "<", ind("KELTNER", 2, n=n, mult=k))], [cond("close", "<", ind("KELTNER", 1, n=n, mult=k))],
                                [cond("close", ">", ind("KELTNER", 1, n=n, mult=k))], **r))
        for n in (7, 10, 14, 20):
            for k in (2.0, 3.0, 4.0):
                out.append(_pair("Supertrend", f"Supertrend {n}/{k:g}{tag}", ind("SUPERTREND", 1, n=n, mult=k), 0, **r))
        for n in (5, 10, 20, 50, 100):
            out.append(_pair("Momentum", f"ROC {n}{tag}", ind("ROC", timeperiod=n), 0, **r))
            out.append(_pair("Momentum", f"Regression slope {n}{tag}", ind("LINEARREG_SLOPE", timeperiod=n), 0, **r))
        for n in (10, 20, 50, 100):
            for z in (1.0, 1.5, 2.0, 2.5):
                out.append(_reversal("Z-score reversal", f"Z-score {n}/{z:g}{tag}", ind("ZSCORE", n=n), -z, z, 0, **r))
        for n in (14, 20):
            for lv in (100, 150, 200):
                out.append(_reversal("CCI reversal", f"CCI {n}/{lv}{tag}", ind("CCI", timeperiod=n), -lv, lv, 0, **r))
        for n in (7, 14, 28):
            for lv in (10, 20):
                out.append(_reversal("Williams %R reversal", f"Williams {n}/{lv}{tag}", ind("WILLR", timeperiod=n), -100 + lv, -lv, -50, **r))
        for n in (10, 14, 20):
            for lv in (20, 25, 30):
                strong = cond(ind("ADX", timeperiod=n), ">", lv)
                p, m = ind("PLUS_DI", timeperiod=n), ind("MINUS_DI", timeperiod=n)
                out.append(make("ADX trend", f"DMI {n} with ADX > {lv}{tag}", [cond(p, ">", m), strong], [cond(p, "<", m), strong],
                                [cond(p, "<", m)], [cond(p, ">", m)], **r))
        for a, b in ((0.02, 0.2), (0.01, 0.1), (0.03, 0.3)):
            out.append(_pair("Parabolic SAR", f"SAR {a:g}/{b:g}{tag}", "close", ind("SAR", acceleration=a, maximum=b), **r))
        out.append(_pair("VWAP", f"Close vs daily VWAP{tag}", "close", ind("VWAP"), **r))
        for n in (7, 14, 21):
            out.append(_reversal("Money flow reversal", f"MFI {n}{tag}", ind("MFI", timeperiod=n), 20, 80, 50, **r))
        for hrs in ((7, 11), (13, 17), (0, 6)):
            window = [cond(ind("HOUR"), ">", hrs[0] - 1), cond(ind("HOUR"), "<", hrs[1])]
            done = [cond(ind("HOUR"), ">", hrs[1] - 1)]
            for n in (10, 20, 40):
                out.append(make("Session breakout", f"Breakout {n} between {hrs[0]}h and {hrs[1]}h UTC{tag}",
                                [cond("close", ">", ind("DONCHIAN", 0, 1, n=n)), *window],
                                [cond("close", "<", ind("DONCHIAN", 2, 1, n=n)), *window], done, done, **r))
    seen, unique = set(), []
    for s in out:
        if s["id"] not in seen:
            seen.add(s["id"])
            unique.append(s)
    # Completed with trend-filtered variants, spread evenly over the families.
    for s, n in itertools.product(unique[:], (100, 200)):
        if len(unique) >= 1000:
            break
        if s["family"] in ("Moving average cross", "Price vs average"):
            continue
        v = copy.deepcopy(s)
        trend = ind("EMA", timeperiod=n)
        v["long"].append(cond("close", ">", trend))
        v["short"].append(cond("close", "<", trend))
        v["name"] += f" · trend {n}"
        v["id"] = spec_id(v)
        if v["id"] not in seen:
            seen.add(v["id"])
            unique.append(v)
    return unique[:1000]


# ---------------------------------------------------------------- random generation

LENGTHS = (5, 7, 10, 14, 20, 30, 50, 80, 100)
KEEP = {"annualization", "riskfreerate", "matype", "nbdevup", "nbdevdn", "year", "start", "end", "percentile"}


def _params(rng: random.Random, name: str) -> dict:
    """The usual settings, or the same ones made faster or slower together."""
    k = rng.choice([1, 1, 0.5, 0.75, 1.5, 2])
    out = {}
    for p, v in CATALOG[name].params.items():
        if p not in KEEP and isinstance(v, int) and v >= 3 and "type" not in p and "shift" not in p:
            out[p] = max(2, round(v * k))
    return out


def _any(rng: random.Random, names: list[str]) -> str:
    """Half of the time an indicator, half of the time a reading made on one: there are three times more readings, they would drown the rest."""
    made = rng.random() < 0.5
    while ((name := rng.choice(names)) in BASE) != made:
        pass
    return name


def _reversal_pair(rng: random.Random):
    """Buys weakness and sells strength."""
    n = rng.choice(LENGTHS)
    if rng.random() < 0.4:  # candle figures and zones where the price comes back
        name = rng.choice(FIGURES if rng.random() < 0.7 else ZONE)
        return stance(name, _params(rng, name))
    kind = rng.randrange(5)
    if kind == 0:
        x, d = ind(rng.choice(["RSI", "MFI"]), timeperiod=n), rng.choice([10, 15, 20, 25])
        return cond(x, "<", 50 - d), cond(x, ">", 50 + d)
    if kind == 1:
        z, x = rng.choice([1.0, 1.5, 2.0, 2.5]), ind("ZSCORE", n=n)
        return cond(x, "<", -z), cond(x, ">", z)
    if kind == 2:
        d, x = rng.choice([50, 100, 150]), ind("CCI", timeperiod=n)
        return cond(x, "<", -d), cond(x, ">", d)
    if kind == 3:
        k = rng.choice([1.5, 2.0, 2.5])
        p = {"timeperiod": max(10, n), "nbdevup": k, "nbdevdn": k}
        return cond("close", "<", ind("BBANDS", 2, **p)), cond("close", ">", ind("BBANDS", 0, **p))
    x = ind("WILLR", timeperiod=n)
    return cond(x, "<", -85), cond(x, ">", -15)


def _breakout_pair(rng: random.Random):
    kind = rng.randrange(3)
    if kind == 0:
        n, lag = rng.choice(LENGTHS), rng.randint(1, 3)
        return cond("close", ">", ind("DONCHIAN", 0, lag, n=n)), cond("close", "<", ind("DONCHIAN", 2, lag, n=n))
    if kind == 1:
        n, k = rng.choice([10, 20, 50]), rng.choice([1.0, 1.5, 2.0])
        return cond("close", ">", ind("KELTNER", 0, n=n, mult=k)), cond("close", "<", ind("KELTNER", 2, n=n, mult=k))
    name = rng.choice(BREAKS)
    return stance(name, _params(rng, name), cross=True)


def _trend_pair(rng: random.Random):
    if rng.random() < 0.35:
        ma, n = rng.choice(["SMA", "EMA", "WMA", "KAMA", "TEMA", "DEMA", "VWMA"]), rng.choice(LENGTHS)
        a, b = ind(ma, timeperiod=n), ind(ma, timeperiod=n * rng.choice([2, 3, 4]))
        return cond(a, "cross_up", b), cond(a, "cross_down", b)
    name = _any(rng, DIRECTIONAL)
    return stance(name, _params(rng, name), cross=rng.random() < 0.6)


def _filter(rng: random.Random):
    kind = rng.randrange(7)
    if kind == 0:
        return tuple([c] for c in stance(rng.choice(["EMA", "SMA"]), {"timeperiod": rng.choice([50, 100, 200])}))
    if kind == 1:
        name = _any(rng, DIRECTIONAL)
        return tuple([c] for c in stance(name, _params(rng, name)))
    if kind == 2:
        f = [cond(ind("ADX", timeperiod=14), rng.choice([">", "<"]), rng.choice([15, 20, 25, 30]))]
    elif kind == 3:
        name = _any(rng, MEASURES)
        f = [strength(name, _params(rng, name), rng.random() < 0.5)]
    elif kind == 4:
        name = rng.choice(CONTEXT)
        f = context(name, rng, _params(rng, name))
    elif kind == 5:
        name = rng.choice(FIGURES)
        return tuple([c] for c in stance(name))
    else:
        a = rng.randrange(0, 18)
        f = [cond(ind("HOUR"), ">", a - 1), cond(ind("HOUR"), "<", a + rng.choice([4, 6, 8]))]
    return f, f


FIGURES = sorted(n for n, i in CATALOG.items() if i.group == "Pattern Recognition" and stance(n))
DIRECTIONAL = sorted(n for n, i in CATALOG.items() if i.group != "Pattern Recognition" and stance(n))
MEASURES = sorted(STRENGTH)
CONTEXT = sorted({*CLOCK, *STATE, *FLAG, *GAUGE})
ZONE = sorted(ZONES)
BREAKS = sorted({*BREAKOUT, *(n for n, k in {**MORE, **READ}.items() if k[0] == "breakout")} & set(DIRECTIONAL))
STYLES = {"trend": (_trend_pair,), "reversal": (_reversal_pair,), "breakout": (_breakout_pair,), "any": (_trend_pair, _reversal_pair, _breakout_pair)}


def _names(conds: list) -> str:
    seen = [x["ind"] for c in conds for x in (c["a"], c["b"]) if isinstance(x, dict)]
    return " · " + " + ".join(dict.fromkeys(seen)) if seen else ""


def generate(count: int, seed: int = 0, style: str = "any", usable: Callable[[dict], bool] = lambda s: True) -> list[dict]:
    """Random strategies, each different from the others. Same seed, same list. Every indicator of the catalogue can be drawn; `usable` leaves out those this data cannot feed."""
    if not 1 <= count <= 20_000:
        raise ValueError("between 1 and 20000 strategies")
    if style not in STYLES:
        raise ValueError(f"unknown style: {style}")
    rng = random.Random(seed)
    out: dict[str, dict] = {}
    while len(out) < count:
        up, down = rng.choice(STYLES[style])(rng)
        long, short = [up], [down]
        for _ in range(rng.choice([0, 1, 1, 2])):
            a, b = _filter(rng)
            long, short = long + a, short + b
        sl = rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
        s = make("Random", f"Random {seed}-{len(out) + 1:04d}{_names(long)}", recent(long), recent(short), sl=sl, tp=round(sl * rng.choice([1, 1.5, 2, 3]), 2))
        if usable(s):
            out.setdefault(s["id"], s)
    return list(out.values())
