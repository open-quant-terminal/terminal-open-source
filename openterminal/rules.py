"""The words a strategy may use beyond a plain comparison: formulas, other timeframes, groups of conditions, exits, hours and limits.

Everything stays data, never code. Every value at bar i is known at the close of bar i.

operand    a number, a price ("close", "hl2"...), or one of
           {"ind": "RSI", "p": {...}, "out": 0, "lag": 0, "tf": "4h"}      tf: read on longer bars, the last closed one; lag then counts those bars
           {"price": "high", "lag": 1, "tf": "1d"}
           {"calc": "sub", "x": [operand, operand], "lag": 0}              add sub mul div min max (2 to 6 values), abs neg sqrt log sign floor (1 value)
           {"calc": "highest", "x": [operand], "n": 20}                    sma ema rma wma sum highest lowest stdev change rank
           {"calc": "if", "when": [conditions], "x": [then, else]}
           {"calc": "value", "when": [conditions], "x": [operand]}         the operand on the last bar where the conditions held
           {"calc": "since", "when": [conditions]}                         bars since they held, 0 on the bar itself
           {"calc": "count", "when": [conditions], "n": 10}                how many of the last n bars they held
condition  {"a": operand, "op": ">", "b": operand}                         > < >= <= == != cross_up cross_down
           {"any": [conditions]}  {"all": [conditions]}  {"not": condition}
           each may carry "within": 10
exits      {"stop": size, "target": size, "trail": {size, "start": 0}, "breakeven": size, "partials": [{size, "share": 0.5}], "bars": 20}
           size: {"kind": "atr" | "points" | "percent" | "r", "v": 2}, r being the distance of the stop.
           stop and target may also be {"kind": "level", "long": operand, "short": operand}, a price.
           "follow": true on such a stop: read again at each close, it moves with the level and never goes back.
hours      {"from": "09:30", "to": "16:00", "zone": "America/New_York", "days": [0, 1, 2, 3, 4], "flat": true}   flat: nothing is kept after the end
limits     {"day": 2, "wait": 5}                                           trades per day, bars to wait after a trade
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICES = ("open", "high", "low", "close", "volume")
MIXED = {"hl2": ("high", "low"), "hlc3": ("high", "low", "close"), "ohlc4": ("open", "high", "low", "close")}
OPS = (">", "<", ">=", "<=", "==", "!=", "cross_up", "cross_down")
MANY, ONE = ("add", "sub", "mul", "div", "min", "max"), ("abs", "neg", "sqrt", "log", "sign", "floor")
ROLLING = ("sma", "ema", "rma", "wma", "sum", "highest", "lowest", "stdev", "change", "rank")
LOGIC = ("if", "value", "since", "count")
LONGER = {"5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400, "1w": 604800}
ZONES = ("UTC", "America/New_York", "America/Chicago", "Europe/London", "Europe/Paris", "Europe/Berlin", "Asia/Tokyo", "Asia/Hong_Kong", "Australia/Sydney")
KINDS = ("atr", "points", "percent", "r")
EXITS = ("stop", "target", "trail", "breakeven", "partials", "bars")
DEEP, MOST = 10, 400
# columns of the array the engine reads beside target, stop and goal
TRAIL, START, EVEN, PART, BARS, DAY, PER_DAY, WAIT, OUT, UP, DOWN, WIDTH = 0, 1, 2, 3, 9, 10, 11, 12, 13, 14, 15, 16


def _whole(v, low: int, high: int, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or not low <= v <= high:
        raise ValueError(f"{what} must be a whole number between {low} and {high}")
    return int(v)


def _only(x: dict, allowed: set, what: str) -> None:
    extra = set(x) - allowed
    if extra:
        raise ValueError(f"{what}: unknown fields {sorted(map(str, extra))}")


class Check:
    """Refuses anything the engine would not understand, before it reaches it. Counts what it reads: a strategy stays readable."""

    def __init__(self):
        self.seen = 0

    def _count(self, deep: int) -> None:
        self.seen += 1
        if deep > DEEP or self.seen > MOST:
            raise ValueError("this strategy is too long: split it or simplify it")

    def operand(self, x, deep: int = 0) -> None:
        from .indicators import CATALOG
        self._count(deep)
        if isinstance(x, bool) or x is None:
            raise ValueError("invalid operand")
        if isinstance(x, (int, float)):
            if not np.isfinite(x):
                raise ValueError("invalid operand")
            return
        if isinstance(x, str):
            if x not in PRICES and x not in MIXED:
                raise ValueError(f"unknown price: {x}")
            return
        if not isinstance(x, dict):
            raise ValueError("invalid operand")
        if not 0 <= int(x.get("lag", 0) or 0) <= 500:
            raise ValueError("lag must be between 0 and 500: a negative lag would read the future")
        if x.get("tf") is not None and x["tf"] not in LONGER:
            raise ValueError(f"unknown timeframe: {x['tf']}. Choose one of {', '.join(LONGER)}")
        if "calc" in x:
            return self.calc(x, deep)
        if "price" in x:
            _only(x, {"price", "lag", "tf"}, "price")
            return self.operand(x["price"] if isinstance(x["price"], str) else None, deep + 1)
        ind = CATALOG.get(x.get("ind"))
        if ind is None:
            raise ValueError(f"unknown indicator: {x.get('ind')}")
        if not 0 <= int(x.get("out", 0)) < len(ind.outputs):
            raise ValueError(f"{ind.name}: output out of range")

    def calc(self, x: dict, deep: int) -> None:
        k, xs = x["calc"], x.get("x", [])
        if x.get("tf") is not None:
            raise ValueError("a formula has no timeframe of its own: give it to the values inside")
        if k not in (*MANY, *ONE, *ROLLING, *LOGIC):
            raise ValueError(f"unknown calculation: {k}")
        _only(x, {"calc", "x", "lag", *(("n",) if k in ROLLING or k == "count" else ()), *(("when",) if k in LOGIC else ())}, str(k))
        low, high = (2, 6) if k in MANY else (2, 2) if k == "if" else (0, 0) if k in ("since", "count") else (1, 1)
        if not isinstance(xs, list) or not low <= len(xs) <= high:
            raise ValueError(f"{k}: {low if low == high else f'{low} to {high}'} values expected")
        if k in ROLLING or k == "count":
            _whole(x.get("n"), 1, 5000, f"{k}: n")
        if k in LOGIC:
            self.conditions(x.get("when"), str(k), deep + 1, 1)
        for v in xs:
            self.operand(v, deep + 1)

    def conditions(self, conds, where: str, deep: int = 0, least: int = 0) -> None:
        if not isinstance(conds, list) or len(conds) < least:
            raise ValueError(f"{where}: a list of conditions is expected")
        if len(conds) > 10:
            raise ValueError(f"{where}: 10 conditions at most")
        for c in conds:
            self.condition(c, where, deep)

    def condition(self, c, where: str, deep: int = 0) -> None:
        self._count(deep)
        group = [k for k in ("any", "all", "not") if isinstance(c, dict) and k in c]
        if not isinstance(c, dict) or not group and not {"a", "op", "b"} <= set(c):
            raise ValueError(f"{where}: each condition needs a, op and b")
        if not 1 <= int(c.get("within") or 1) <= 200:
            raise ValueError("within must be between 1 and 200 bars")
        if group:
            _only(c, {group[0], "within"}, group[0])
            return self.condition(c["not"], where, deep + 1) if group[0] == "not" else self.conditions(c[group[0]], where, deep + 1, 1)
        if c["op"] not in OPS:
            raise ValueError(f"unknown operator: {c['op']}")
        self.operand(c["a"], deep + 1)
        self.operand(c["b"], deep + 1)

    # -- exits, hours, limits

    def size(self, x, what: str, more: tuple = (), level: bool = False) -> None:
        if not isinstance(x, dict):
            raise ValueError(f"{what}: {{kind, v}} expected")
        if level and x.get("kind") == "level":
            _only(x, {"kind", "long", "short", *(("follow",) if what == "stop" else ())}, what)
            if not isinstance(x.get("follow", False), bool):
                raise ValueError("stop: follow is true or false")
            if "long" not in x and "short" not in x:
                raise ValueError(f"{what}: a level is needed for long or for short")
            for side in ("long", "short"):
                if side in x:
                    self.operand(x[side])
            return
        _only(x, {"kind", "v", *more}, what)
        if x.get("kind") not in KINDS:
            raise ValueError(f"{what}: kind must be one of {', '.join(KINDS)}")
        v = x.get("v")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 1e9 or x["kind"] in ("atr", "percent", "r") and v > 100:
            raise ValueError(f"{what}: v must be above 0" + ("" if x["kind"] == "points" else " and at most 100"))

    def exits(self, e, plain_stop: bool) -> None:
        if not isinstance(e, dict):
            raise ValueError("exits must be an object")
        _only(e, set(EXITS), "exits")
        if "stop" in e:
            self.size(e["stop"], "stop", level=True)
            if e["stop"]["kind"] == "r":
                raise ValueError("stop: r is the distance of the stop itself")
        if "target" in e:
            self.size(e["target"], "target", level=True)
        if "trail" in e:
            self.size(e["trail"], "trail", ("start",))
            s = e["trail"].get("start", 0)
            if isinstance(s, bool) or not isinstance(s, (int, float)) or not 0 <= s <= 1e9:
                raise ValueError("trail: start must be 0 or more")
        if "breakeven" in e:
            self.size(e["breakeven"], "breakeven")
        if "partials" in e:
            p = e["partials"]
            if not isinstance(p, list) or not 1 <= len(p) <= 3:
                raise ValueError("partials: 1 to 3 expected")
            for x in p:
                self.size(x, "partials", ("share",))
                s = x.get("share")
                if isinstance(s, bool) or not isinstance(s, (int, float)) or not 0 < s < 1:
                    raise ValueError("partials: share must be between 0 and 1")
            if sum(x["share"] for x in p) > 1 - 1e-6:
                raise ValueError("partials: the shares must leave something for the last exit")
        if "bars" in e:
            _whole(e["bars"], 1, 100_000, "bars")
        if not plain_stop and "stop" not in e:
            used = [k for k in ("target", "breakeven") if e.get(k, {}).get("kind") == "r"] + ["partials"] * any(x["kind"] == "r" for x in e.get("partials", [])) + ["trail"] * (
                e.get("trail", {}).get("kind") == "r")
            if used:
                raise ValueError(f"{used[0]}: r needs a stop, it is a number of times its distance")


def minute(t) -> int:
    try:
        h, m = str(t).split(":")
        if len(h) in (1, 2) and len(m) == 2 and (0 <= int(h) < 24 and 0 <= int(m) < 60 or (int(h), int(m)) == (24, 0)):
            return int(h) * 60 + int(m)
    except ValueError:
        pass
    raise ValueError("hours: write them 09:30")


def check_hours(x) -> None:
    if not isinstance(x, dict):
        raise ValueError("hours must be an object")
    _only(x, {"from", "to", "zone", "days", "flat"}, "hours")
    if minute(x.get("from")) % 1440 == minute(x.get("to")) % 1440 and not x.get("days"):
        raise ValueError("hours: the start and the end are the same")
    if x.get("zone", "UTC") not in ZONES:
        raise ValueError(f"hours: zone must be one of {', '.join(ZONES)}")
    d = x.get("days")
    if d is not None and (not isinstance(d, list) or not d or any(isinstance(v, bool) or v not in range(7) for v in d)):
        raise ValueError("hours: days are numbers, 0 for Monday to 6 for Sunday")
    if not isinstance(x.get("flat", False), bool):
        raise ValueError("hours: flat is true or false")


def check_limits(x) -> None:
    if not isinstance(x, dict):
        raise ValueError("limits must be an object")
    _only(x, {"day", "wait"}, "limits")
    if "day" in x:
        _whole(x["day"], 1, 1000, "limits: day")
    if "wait" in x:
        _whole(x["wait"], 1, 10_000, "limits: wait")


# ---------------------------------------------------------------- reading a strategy

SIDES = ("long", "short", "exit_long", "exit_short")


def _inside(x, path: tuple):
    """Every operand under this one, itself included, with its path."""
    yield x, path
    if isinstance(x, dict) and "calc" in x:
        for i, v in enumerate(x.get("x") or []):
            yield from _inside(v, (*path, "x", i))
        for c, at in _conds(x.get("when") or [], (*path, "when")):
            yield from _ends(c, at)


def _ends(c: dict, path: tuple):
    for k in ("a", "b"):
        if k in c:
            yield from _inside(c[k], (*path, k))


def _conds(conds: list, path: tuple):
    """Every plain comparison of a list, those of the groups included."""
    for i, c in enumerate(conds):
        yield from _flat(c, (*path, i))


def _flat(c: dict, path: tuple):
    if "not" in c:
        yield from _flat(c["not"], (*path, "not"))
    elif "any" in c or "all" in c:
        k = "any" if "any" in c else "all"
        yield from _conds(c[k], (*path, k))
    else:
        yield c, path


def operands(spec: dict):
    """(operand, path) for everything a strategy reads, formulas and levels included."""
    for side in SIDES:
        for c, at in _conds(spec.get(side) or [], (side,)):
            yield from _ends(c, at)
    for k in ("stop", "target"):
        e = (spec.get("exits") or {}).get(k) or {}
        for side in ("long", "short"):
            if side in e:
                yield from _inside(e[side], ("exits", k, side))


def within(c: dict):
    """Operands of one condition, formulas included."""
    for d, at in _flat(c, ()):
        yield from (x for x, _ in _ends(d, at))


def indicators(spec: dict) -> list[dict]:
    return [x for x, _ in operands(spec) if isinstance(x, dict) and "ind" in x]


def has_stop(spec: dict) -> bool:
    """The size of a position then comes from the risk."""
    e = spec.get("exits") or {}
    return bool(spec.get("sl_atr") or e.get("stop") or e.get("trail") and not e["trail"].get("start"))


def moving(spec: dict) -> bool:
    """Exits decided while the position is open: a single stop and a single target sent with the order cannot say them."""
    e = spec.get("exits") or {}
    return bool(any(e.get(k) for k in ("trail", "breakeven", "partials", "bars")) or e.get("stop", {}).get("follow") or spec.get("limits") or (spec.get("hours") or {}).get("flat"))


def rich(spec: dict) -> list[str]:
    """What this strategy uses beyond the first version of the language, for the places that only know that one."""
    out = [k for k in ("exits", "hours", "limits") if spec.get(k)]
    return out + ["tf"] * any(isinstance(x, dict) and x.get("tf") for x, _ in operands(spec))


# ---------------------------------------------------------------- values

def step_of(t: pd.Series) -> int:
    """Seconds of one bar: the usual gap, closed hours and holes being longer."""
    if len(t) < 2:
        return 0
    return int(t.diff().dt.total_seconds().iloc[1:].median())


def longer(df: pd.DataFrame, tf: str) -> tuple[pd.DataFrame, np.ndarray]:
    """The bars of a longer timeframe, and for each bar the last one that was closed (-1 before the first).
    Days and weeks are UTC ones. A Sunday evening that follows a closed Saturday belongs to Monday."""
    step, size, t = step_of(df["timestamp"]), LONGER[tf], df["timestamp"]
    if size < step or step and size % step:
        raise ValueError(f"{tf} cannot be read on these bars: choose a timeframe that is longer than the one tested")
    if size < 86400:
        at = t.dt.floor(f"{size}s")
    else:
        at = t.dt.floor("D")
        full = set(at[at.dt.day_of_week == 5])
        eve = (at.dt.day_of_week == 6) & ~(at - pd.Timedelta(days=1)).isin(full)
        at = at.where(~eve, at + pd.Timedelta(days=1))
        if tf == "1w":
            at = at - pd.to_timedelta(at.dt.day_of_week, unit="D")
    big = df.assign(timestamp=at).groupby("timestamp", as_index=False, sort=True).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    ends = (big["timestamp"] + pd.Timedelta(seconds=size)).to_numpy()
    return big, np.searchsorted(ends, (t + pd.Timedelta(seconds=step)).to_numpy(), side="right") - 1


def _wider(cache, tf: str):
    from .indicators import Cache
    kept = cache.__dict__.setdefault("_longer", {})
    if tf not in kept:
        big, at = longer(cache.df, tf)
        kept[tf] = Cache(big), at
    return kept[tf]


def _late(v: np.ndarray, lag: int) -> np.ndarray:
    n = len(v)
    return np.r_[np.full(min(lag, n), np.nan), v[:max(0, n - lag)]] if lag else v


def _price(cache, name: str) -> np.ndarray:
    return cache.df[name].to_numpy("float64") if name in PRICES else sum(cache.df[k].to_numpy("float64") for k in MIXED[name]) / len(MIXED[name])


def value(x, cache) -> np.ndarray:
    """An operand at every bar."""
    n = len(cache.df)
    if isinstance(x, (int, float)):
        return np.full(n, float(x))
    if isinstance(x, str):
        return _price(cache, x)
    lag = int(x.get("lag") or 0)
    if x.get("tf"):
        big, at = _wider(cache, x["tf"])
        v = value({k: y for k, y in x.items() if k != "tf"}, big)
        return np.where(at >= 0, v[np.maximum(at, 0)], np.nan)
    if "price" in x:
        return _late(_price(cache, x["price"]), lag)
    if "calc" in x:
        with np.errstate(all="ignore"):
            return _late(_calc(x, cache), lag)
    return _late(cache.get(x["ind"], x.get("p"))[int(x.get("out", 0))], lag)


def _calc(x: dict, cache) -> np.ndarray:
    k, xs, n = x["calc"], [value(v, cache) for v in x.get("x") or []], int(x.get("n") or 0)
    if k in MANY:
        out = xs[0]
        for v in xs[1:]:
            out = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "min": np.minimum, "max": np.maximum}[k](out, v)
        return np.where(np.isfinite(out), out, np.nan)
    if k in ONE:
        out = {"abs": np.abs, "neg": np.negative, "sqrt": np.sqrt, "log": np.log, "sign": np.sign, "floor": np.floor}[k](xs[0])
        return np.where(np.isfinite(out), out, np.nan)
    if k in LOGIC:
        hit, sure = every(x["when"], cache)
        if k == "if":
            return np.where(sure, np.where(hit, xs[0], xs[1]), np.nan)
        i = np.arange(len(hit))
        last = np.maximum.accumulate(np.where(hit, i, -1))
        if k == "since":
            return np.where(last >= 0, i - last, np.nan).astype("float64")
        if k == "value":
            return np.where(last >= 0, xs[0][np.maximum(last, 0)], np.nan)
        return pd.Series(np.where(sure, hit, np.nan).astype("float64")).rolling(n).sum().to_numpy()
    v, s = xs[0], pd.Series(xs[0])
    if k == "change":
        return v - _late(v, n)
    if k in ("ema", "rma"):  # started on the first known value, as ta.ema does
        return s.ewm(alpha=2 / (n + 1) if k == "ema" else 1 / n, adjust=False, min_periods=n).mean().to_numpy().copy()
    r = s.rolling(n)
    if k == "wma":
        w = np.arange(1, n + 1, dtype="float64")
        return sum(_late(v, j) * w[n - 1 - j] for j in range(n)) / w.sum() if n <= 400 else r.apply(lambda y: y @ w / w.sum(), raw=True).to_numpy()
    if k == "rank":  # share of the n bars before that are not above, in percent, as ta.percentrank
        return s.rolling(n + 1).apply(lambda y: 100 * (y[:-1] <= y[-1]).sum() / n, raw=True).to_numpy()
    return {"sma": r.mean, "sum": r.sum, "highest": r.max, "lowest": r.min, "stdev": lambda: r.std(ddof=0)}[k]().to_numpy().copy()


def holds(c: dict, cache) -> tuple[np.ndarray, np.ndarray]:
    """(true, known) at every bar. What cannot be computed yet is never true, nor is its contrary."""
    if "not" in c:
        hit, sure = holds(c["not"], cache)
        hit = sure & ~hit
    elif "any" in c:
        got = [holds(x, cache) for x in c["any"]]
        hit = np.logical_or.reduce([h for h, _ in got])
        sure = hit | np.logical_and.reduce([s for _, s in got])
    elif "all" in c:
        hit, sure = every(c["all"], cache)
    else:
        a, b, op = value(c["a"], cache), value(c["b"], cache), c["op"]
        sure = ~(np.isnan(a) | np.isnan(b))
        if op in ("cross_up", "cross_down"):
            above = a > b if op == "cross_up" else a < b
            before = a <= b if op == "cross_up" else a >= b  # False on NaN, so no signal on the first value
            hit, sure = above & np.r_[False, before[:-1]], sure & np.r_[False, sure[:-1]]
        else:
            hit = sure & {">": np.greater, "<": np.less, ">=": np.greater_equal, "<=": np.less_equal, "==": np.equal, "!=": np.not_equal}[op](a, b)
    k = int(c.get("within") or 1)
    if k > 1:  # bars since the last time it was true
        i = np.arange(len(hit))
        hit = i - np.maximum.accumulate(np.where(hit, i, -k)) < k
        sure = sure | hit
    return hit, sure


def every(conds: list, cache) -> tuple[np.ndarray, np.ndarray]:
    hit, no = np.ones(len(cache.df), bool), np.zeros(len(cache.df), bool)
    sure = hit.copy()
    for c in conds:
        h, s = holds(c, cache)
        hit, sure, no = hit & h, sure & s, no | s & ~h
    return hit, sure | no


# ---------------------------------------------------------------- hours, and what the engine needs for the exits

def clock(t: pd.Series, zone: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minute of the day, day of the week and number of the day, on the clock of a place."""
    here = t.dt.tz_convert(zone)
    plain = here.dt.tz_localize(None)
    return (here.dt.hour * 60 + here.dt.minute).to_numpy(), here.dt.day_of_week.to_numpy(), (plain.dt.floor("D") - pd.Timestamp("1970-01-01")).dt.days.to_numpy()


def opening(hours: dict, t: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(may enter, must be out at the close of this bar)."""
    step = step_of(t)
    if step >= 86400:
        raise ValueError("hours need bars shorter than one day")
    a, b = minute(hours["from"]) % 1440, minute(hours["to"])
    b = b if b == 1440 else b % 1440
    days = hours.get("days") or range(7)

    def inside(at: pd.Series) -> np.ndarray:
        m, d, _ = clock(at, hours.get("zone", "UTC"))
        night = a >= b
        on = (m >= a) | (m < b) if night else (m >= a) & (m < b)
        return on & np.isin(np.where(night & (m < b), (d - 1) % 7, d), list(days))  # after midnight, it is still the session of the day before
    now = inside(t)
    if not hours.get("flat"):
        return now, np.zeros(len(t), bool)
    over = ~now | ~inside(t + pd.Timedelta(seconds=step))
    return ~over, over


def _filled(d: np.ndarray, want: np.ndarray, both: list[np.ndarray]) -> np.ndarray:
    """A distance that depends on the side: the one of the signal, and between two signals the last one known."""
    known = [x for x in both if x is not None]
    other = np.fmin.reduce(known) if known else d
    idle = pd.Series(np.where(other > 0, other, np.nan)).ffill().to_numpy()
    return np.where(want != 0, d, idle)


def distances(spec: dict, cache, target: np.ndarray, sl: np.ndarray, tp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stop and goal as distances, then the columns of the engine. A level on the wrong side of the price gives no trade."""
    e, n = spec.get("exits") or {}, len(target)
    close, way = cache.df["close"].to_numpy("float64"), np.sign(target)
    atr = cache.get("ATR", {"timeperiod": int(spec.get("atr", 14))})[0]
    more = np.zeros((n, WIDTH))

    def far(x: dict, v: float, unit: np.ndarray | None) -> np.ndarray:
        return {"atr": lambda: atr * v, "points": lambda: np.full(n, float(v)), "percent": lambda: close * v / 100, "r": lambda: unit * v}[x["kind"]]()

    def level(x: dict, side: int) -> np.ndarray:
        """Distance from the close, positive on the side asked: +1 for a goal, -1 for a stop."""
        got = [side * s * (value(x[k], cache) - close) if k in x else None for k, s in (("long", 1), ("short", -1))]
        up, down = (np.full(n, np.nan) if g is None else np.where(g > 0, g, np.nan) for g in got)
        return _filled(np.where(way < 0, down, up), way, [g for g in (up, down) if not np.isnan(g).all()])
    trail = e.get("trail")
    if "stop" in e:
        sl = level(e["stop"], -1) if e["stop"]["kind"] == "level" else far(e["stop"], e["stop"]["v"], None)
        if e["stop"].get("follow"):
            for col, side in ((UP, "long"), (DOWN, "short")):
                if side in e["stop"]:
                    more[:, col] = np.nan_to_num(value(e["stop"][side], cache))
    elif trail and not trail.get("start") and not spec.get("sl_atr"):
        sl = far(trail, trail["v"], None)
    if "target" in e:
        tp = level(e["target"], 1) if e["target"]["kind"] == "level" else far(e["target"], e["target"]["v"], sl)
        if e["target"]["kind"] == "level":
            sl = np.where(np.isnan(tp), np.nan, sl)
    if trail:
        more[:, TRAIL], more[:, START] = far(trail, trail["v"], sl), far(trail, trail.get("start") or 0, sl) if trail.get("start") else 0
    if "breakeven" in e:
        more[:, EVEN] = far(e["breakeven"], e["breakeven"]["v"], sl)
    parts = [(far(p, p["v"], sl), p["share"]) for p in e.get("partials") or []]
    parts.sort(key=lambda p: np.nanmedian(p[0]) if (p[0] == p[0]).any() else 0)
    for k, (d, share) in enumerate(parts):
        more[:, PART + 2 * k], more[:, PART + 2 * k + 1] = d, share
    if np.isnan(asked := more[:, :PART + 2 * len(parts)]).any():  # an exit that cannot be computed yet: no trade
        sl = np.where(np.isnan(asked).any(axis=1), np.nan, sl)
    more[:, BARS] = e.get("bars", 0)
    lim, hours = spec.get("limits") or {}, spec.get("hours") or {}
    more[:, DAY] = clock(cache.df["timestamp"], hours.get("zone", "UTC"))[2]
    more[:, PER_DAY], more[:, WAIT] = lim.get("day", 0), lim.get("wait", 0)
    return sl, tp, np.nan_to_num(more)
