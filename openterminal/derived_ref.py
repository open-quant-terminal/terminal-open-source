"""Second version of the readings of derived.py, written from their texts only. Plain loops, no shared code with the first one."""

from __future__ import annotations

import math

import numpy as np

from .reference_extra import monday

NAN = float("nan")


# --- small tools ---

def _list(a):
    return np.asarray(a, dtype=float).tolist()


def _col(df, name):
    return _list(df[name].to_numpy())


def _out(*lists):
    return tuple(np.array(v, dtype=float) for v in lists)


def _missing(*values):
    return any(math.isnan(v) for v in values)


def _eq(a, b):
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def _gt(a, b):
    return a > b and not _eq(a, b)


def _lt(a, b):
    return a < b and not _eq(a, b)


def _ge(a, b):
    return a > b or _eq(a, b)


def _le(a, b):
    return a < b or _eq(a, b)


def _above(a, b, tol):
    """a > b when a gap of at most tol counts as equality."""
    return a - b > tol


def _ema(y, n):
    out = [NAN] * len(y)
    first, e = [], None
    for i, v in enumerate(y):
        if math.isnan(v):
            continue
        if e is None:
            first.append(v)
            if len(first) < n:
                continue
            e = sum(first) / n
        else:
            e = e + 2 / (n + 1) * (v - e)
        out[i] = e
    return out


def _atr(df):
    h, l, c = _col(df, "high"), _col(df, "low"), _col(df, "close")
    tr = [NAN] * len(c)
    for i in range(1, len(c)):
        tr[i] = max(h[i], c[i - 1]) - min(l[i], c[i - 1])
    out = [NAN] * len(c)
    for i in range(14, len(c)):
        mean = sum(tr[i - 13:i + 1]) / 14
        if mean > 1e-8 * c[i]:
            out[i] = mean
    return out


def _rank_list(x, look):
    out = [NAN] * len(x)
    for i in range(look - 1, len(x)):
        window = x[i - look + 1:i + 1]
        if _missing(*window):
            continue
        now, count = x[i], 0.0
        for v in window[:-1]:
            if _eq(v, now):
                count += 0.5
            elif v < now:
                count += 1
        out[i] = 100 * count / (look - 1)
    return out


def _states(x, look):
    """1 above each of the look values before, -1 below each of them, 0 otherwise or when one is missing."""
    out = [0] * len(x)
    for i in range(look, len(x)):
        before, now = x[i - look:i], x[i]
        if _missing(now, *before):
            continue
        if all(_gt(now, v) for v in before):
            out[i] = 1
        elif all(_lt(now, v) for v in before):
            out[i] = -1
    return out


def _signs(s):
    return [1 if v > 0 else -1 if v < 0 else 0 for v in s]


# --- readings made on a curve or a gauge ---

def rank(df, get, p):
    return _out(_rank_list(_list(get()[0]), int(p["look"])))


def gap(df, get, p):
    x = _list(get()[0])
    e = _ema(x, int(p["signal"]))
    return _out([0.0 if _eq(a, b) else a - b for a, b in zip(x, e, strict=True)])


def pace(df, get, p):
    x, y = _list(get()[0]), _list(get(scale=int(p["wide"]))[0])
    return _out([0.0 if _eq(a, b) else a - b for a, b in zip(x, y, strict=True)])


def turn(df, get, p):
    x, look = _list(get()[0]), int(p["look"])
    out = [0] * len(x)
    for i in range(look + 1, len(x)):
        now, last, before = x[i], x[i - 1], x[i - look - 1:i - 1]
        if _missing(now, last, *before):
            continue
        if _gt(now, last) and all(_lt(last, v) for v in before):
            out[i] = 1
        elif _lt(now, last) and all(_gt(last, v) for v in before):
            out[i] = -1
    return _out(out)


def _quantile(ordered, q):
    pos = q * (len(ordered) - 1)
    k = min(max(math.floor(pos), 0), len(ordered) - 1)
    after = min(k + 1, len(ordered) - 1)
    return ordered[k] + (pos - k) * (ordered[after] - ordered[k])


def exit_(df, get, p):
    x, look, edge = _list(get()[0]), int(p["look"]), p["edge"]
    n = len(x)
    bottom, top, out = [NAN] * n, [NAN] * n, [0] * n
    for i in range(look - 1, n):
        window = x[i - look + 1:i + 1]
        if _missing(*window):
            continue
        window = sorted(window)
        bottom[i], top[i] = _quantile(window, edge / 100), _quantile(window, (100 - edge) / 100)
        if i == 0 or _missing(bottom[i - 1]):
            continue
        if _lt(x[i - 1], bottom[i - 1]) and _ge(x[i], bottom[i]):
            out[i] = 1
        elif _gt(x[i - 1], top[i - 1]) and _le(x[i], top[i]):
            out[i] = -1
    return _out(out)


def record(df, get, p):
    state = _states(_list(get()[0]), int(p["look"]))
    out = [0] * len(state)
    for i in range(1, len(state)):
        if state[i] != state[i - 1]:
            out[i] = state[i]
    return _out(out)


def div(df, get, p):
    x, c, look = _list(get()[0]), _col(df, "close"), int(p["look"])
    price = _states(c, look)
    out = [0] * len(x)
    for i in range(look, len(x)):
        window = x[i - look:i + 1]
        if price[i] == 0 or _missing(*window):
            continue
        low, high = min(window), max(window)
        if _eq(low, high):
            continue
        place_ = (x[i] - low) / (high - low)
        if price[i] == -1 and place_ > 0.25 + 1e-9:
            out[i] = 1
        elif price[i] == 1 and place_ < 0.75 - 1e-9:
            out[i] = -1
    return _out(out)


def day(df, get, p):
    dates = monday(df)["timestamp"].dt.floor("D")
    keys = dates.tolist()
    o, h, l, c, v = (_col(df, name) for name in ("open", "high", "low", "close", "volume"))
    starts, days, number = [], [], []
    for i, key in enumerate(keys):
        if i == 0 or key != keys[i - 1]:
            starts.append(i)
            days.append([o[i], h[i], l[i], c[i], v[i]])
        else:
            d = days[-1]
            d[1], d[2], d[3], d[4] = max(d[1], h[i]), min(d[2], l[i]), c[i], d[4] + v[i]
        number.append(len(days) - 1)
    table = {"timestamp": dates.iloc[starts].reset_index(drop=True)}
    for k, name in enumerate(("open", "high", "low", "close", "volume")):
        table[name] = [d[k] for d in days]
    results = []
    for a in get(df=type(df)(table)):
        a = _list(a)
        results.append([a[k - 1] if k > 0 else NAN for k in number])
    return _out(*results)


def usual(df, get, p):
    x, days = _list(get()[0]), int(p["days"])
    hours, minutes = df["timestamp"].dt.hour.tolist(), df["timestamp"].dt.minute.tolist()
    seen = {}
    out = [NAN] * len(x)
    for i, key in enumerate(zip(hours, minutes, strict=True)):
        past = seen.setdefault(key, [])
        if len(past) >= days:
            base = sum(past[-days:]) / days
            if base > 1e-12:
                out[i] = 100 * x[i] / base
        past.append(x[i])
    return _out(out)


def push(df, get, p):
    state, c = _states(_list(get()[0]), int(p["look"])), _col(df, "close")
    out = [0] * len(c)
    for i in range(1, len(c)):
        if state[i] == 1 and state[i - 1] != 1:
            out[i] = 1 if _gt(c[i], c[i - 1]) else -1 if _lt(c[i], c[i - 1]) else 0
    return _out(out)


def calm(df, get, p):
    r = _rank_list(_list(get()[0]), int(p["look"]))
    h, l, c = _col(df, "high"), _col(df, "low"), _col(df, "close")
    out = [0] * len(c)
    for i in range(10, len(c)):
        highs, lows = h[i - 10:i], l[i - 10:i]
        if _missing(r[i - 1], c[i], *highs, *lows) or r[i - 1] > 20 + 1e-9:
            continue
        if _gt(c[i], max(highs)):
            out[i] = 1
        elif _lt(c[i], min(lows)):
            out[i] = -1
    return _out(out)


# --- readings made on a line drawn on the price ---

def slope(df, get, p):
    m, atr, look = _list(get()[0]), _atr(df), int(p["look"])
    out = [NAN] * len(m)
    for i in range(look, len(m)):
        out[i] = (m[i] - m[i - look]) / (look * atr[i])
    return _out(out)


def cross(df, get, p):
    a, b = _list(get()[0]), _list(get(scale=int(p["wide"]))[0])
    side = [0 if abs(u - v) <= 1e-9 * abs(v) else 1 if u > v else -1 if u < v else NAN for u, v in zip(a, b, strict=True)]
    out = [0] * len(a)
    for i in range(1, len(a)):
        if side[i] == 1 and side[i - 1] <= 0:
            out[i] = 1
        elif side[i] == -1 and side[i - 1] >= 0:
            out[i] = -1
    return _out(out)


def bounce(df, get, p):
    m, look = _list(get()[0]), int(p["look"])
    h, l, c = _col(df, "high"), _col(df, "low"), _col(df, "close")
    out = [0] * len(m)
    for i in range(max(look, 1), len(m)):
        now, old, last = m[i], m[i - look], m[i - 1]
        if _missing(now, old, last, h[i], l[i], c[i], c[i - 1]):
            continue
        tol = 1e-9 * abs(now)
        if _above(now, old, tol) and not _above(l[i], now, tol) and _above(c[i], now, tol) and _above(c[i - 1], last, tol):
            out[i] = 1
        elif _above(old, now, tol) and not _above(now, h[i], tol) and _above(now, c[i], tol) and _above(last, c[i - 1], tol):
            out[i] = -1
    return _out(out)


def pulse(df, get, p):
    a, b, atr = _list(get()[0]), _list(get(scale=int(p["wide"]))[0]), _atr(df)
    line = [(a[i] - b[i]) / atr[i] for i in range(len(a))]
    return _out(line, _ema(line, int(p["signal"])))


# --- readings made on a signal ---

def confirm(df, get, p):
    s, wait = _signs(_list(get()[0])), int(p["wait"])
    h, l, c = _col(df, "high"), _col(df, "low"), _col(df, "close")
    out, j = [0] * len(s), None
    for i in range(len(s)):
        if j is not None:
            up, down = _gt(c[i], h[j]), _lt(c[i], l[j])
            if (up and s[j] == 1) or (down and s[j] == -1):
                out[i] = s[j]
            if up or down or i - j >= wait:
                j = None
        if s[i] != 0:
            j = i
    return _out(out)


def fail(df, get, p):
    s, wait = _signs(_list(get()[0])), int(p["wait"])
    h, l, c = _col(df, "high"), _col(df, "low"), _col(df, "close")
    out, j = [0] * len(s), None
    for i in range(len(s)):
        if j is not None:
            up, down = _gt(c[i], h[j]), _lt(c[i], l[j])
            if (down and s[j] == 1) or (up and s[j] == -1):
                out[i] = -s[j]
            if up or down or i - j >= wait:
                j = None
        if s[i] != 0:
            j = i
    return _out(out)


def edge(df, get, p):
    s, look = _signs(_list(get()[0])), int(p["look"])
    h, l = _col(df, "high"), _col(df, "low")
    out = [0] * len(s)
    for i in range(max(look, 3) - 1, len(s)):
        lows, highs = l[i - look + 1:i + 1], h[i - look + 1:i + 1]
        if s[i] == 0 or _missing(*lows, *highs):
            continue
        if s[i] == 1 and _eq(min(l[i - 2:i + 1]), min(lows)):
            out[i] = 1
        elif s[i] == -1 and _eq(max(h[i - 2:i + 1]), max(highs)):
            out[i] = -1
    return _out(out)


# --- readings made on two levels ---

def _levels(get):
    both = get()
    return _list(both[0]), _list(both[1])


def sweep(df, get, p):
    upper, lower = _levels(get)
    h, l, c = _col(df, "high"), _col(df, "low"), _col(df, "close")
    out = [0] * len(c)
    for i in range(1, len(c)):
        u, d = upper[i - 1], lower[i - 1]
        if _missing(h[i], l[i], c[i]):
            continue
        tol = 1e-9 * abs(c[i])
        top = not _missing(u) and _above(h[i], u, tol) and _above(u, c[i], tol)
        bottom = not _missing(d) and _above(d, l[i], tol) and _above(c[i], d, tol)
        out[i] = int(bottom) - int(top)
    return _out(out)


def hold(df, get, p):
    upper, lower = _levels(get)
    c = _col(df, "close")
    out = [0] * len(c)
    for i in range(3, len(c)):
        u, d = upper[i - 3], lower[i - 3]
        if _missing(c[i], c[i - 1], c[i - 2]):
            continue
        if not _missing(u) and _le(c[i - 2], u) and _gt(c[i - 1], u) and _gt(c[i], u):
            out[i] = 1
        elif not _missing(d) and _ge(c[i - 2], d) and _lt(c[i - 1], d) and _lt(c[i], d):
            out[i] = -1
    return _out(out)


def retest(df, get, p):
    upper, lower = _levels(get)
    h, l, c, wait = _col(df, "high"), _col(df, "low"), _col(df, "close"), int(p["wait"])
    out = [0] * len(c)
    side, level, start = 0, NAN, 0
    for i in range(1, len(c)):
        if side == 1:
            if _le(c[i], level):
                side = 0
            elif _le(l[i], level):
                out[i], side = 1, 0
        elif side == -1:
            if _ge(c[i], level):
                side = 0
            elif _ge(h[i], level):
                out[i], side = -1, 0
        if side != 0 and i - start >= wait:
            side = 0
        u, d = upper[i - 1], lower[i - 1]
        if _missing(c[i], c[i - 1]):
            continue
        if not _missing(u) and _gt(c[i], u) and _le(c[i - 1], u):
            side, level, start = 1, u, i
        elif not _missing(d) and _lt(c[i], d) and _ge(c[i - 1], d):
            side, level, start = -1, d, i
    return _out(out)


def place(df, get, p):
    upper, lower = _levels(get)
    c = _col(df, "close")
    out = [NAN] * len(c)
    for i in range(len(c)):
        height = upper[i] - lower[i]
        if height > 1e-8 * c[i]:
            out[i] = 100 * (c[i] - lower[i]) / height
    return _out(out)


REF = {
    "RANK": rank, "GAP": gap, "PACE": pace, "TURN": turn, "EXIT": exit_, "RECORD": record, "DIV": div, "DAY": day,
    "USUAL": usual, "PUSH": push, "CALM": calm, "SLOPE": slope, "CROSS": cross, "BOUNCE": bounce,
    "PULSE": pulse, "CONFIRM": confirm, "FAIL": fail, "EDGE": edge, "SWEEP": sweep, "HOLD": hold, "RETEST": retest, "PLACE": place,
}
