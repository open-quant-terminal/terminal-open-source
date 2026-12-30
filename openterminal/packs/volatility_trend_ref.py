"""Second version of the volatility and trend family, written from the text of each formula alone, bar by bar."""
from __future__ import annotations

import math

import numpy as np

NAN = float("nan")


# ---------------------------------------------------------------- tools

def _get(df):
    return tuple(df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))


def _empty(df, k=1, value=NAN):
    out = [np.full(len(df), float(value)) for _ in range(k)]
    return out if k > 1 else out[0]


def _know(*x):
    return not any(math.isnan(v) for v in x)


def _sd(x, ddof):
    x = [float(v) for v in x]
    if max(x) == min(x):
        return 0.0
    m = math.fsum(x) / len(x)
    return math.sqrt(math.fsum((v - m) ** 2 for v in x) / (len(x) - ddof))


def _windows(x, n, f):
    """f of the last n values, unknown while one is missing."""
    out = np.full(len(x), NAN)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        if not np.isnan(w).any():
            out[i] = f(w)
    return out


def _avg(x, n):
    return _windows(x, n, lambda w: float(w[0] if w.max() == w.min() else np.mean(w)))


def _dev(x, n, ddof):
    def f(w):
        return 0.0 if w.max() == w.min() else float(np.std(w, ddof=ddof))
    return _windows(x, n, f)


def _hi(x, n):
    return _windows(x, n, lambda w: float(w.max()))


def _lo(x, n):
    return _windows(x, n, lambda w: float(w.min()))


def _recursive(x, n, a):
    out, first, y = np.full(len(x), NAN), [], NAN
    for i, v in enumerate(x):
        if math.isnan(v):
            continue
        if len(first) < n:
            first.append(v)
            if len(first) == n:
                y = sum(first) / n
        else:
            y = y + a * (v - y)
        out[i] = y
    return out


def _wilder(x, n):
    return _recursive(x, n, 1 / n)


def _ema(x, n):
    n = max(2, n)
    return _recursive(x, n, 2 / (n + 1))


def _tr(df):
    _, h, low, c = _get(df)
    out = _empty(df)
    for i in range(1, len(c)):
        out[i] = max(h[i], c[i - 1]) - min(low[i], c[i - 1])
    return out


def _atr(df, n):
    return _wilder(_tr(df), n)


def _log(df):
    c = _get(df)[3]
    out = _empty(df)
    for i in range(1, len(c)):
        out[i] = math.log(c[i] / c[i - 1])
    return out


def _simple(df):
    c = _get(df)[3]
    out = _empty(df)
    for i in range(1, len(c)):
        out[i] = c[i] / c[i - 1] - 1
    return out


def _over(a, b):
    return a / b if b != 0 else NAN


def _below(x, n):
    """Share of the n values before this one that are smaller, by more than one part in a billion."""
    out = np.full(len(x), NAN)
    for i in range(n, len(x)):
        w = x[i - n:i]
        if not np.isnan(w).any() and not math.isnan(x[i]):
            out[i] = 100 * sum(1 for v in w if x[i] - v > 1e-9 * abs(x[i])) / n
    return out


def _quantile(w, q):
    s = sorted(w)
    p = q * (len(s) - 1)
    k = min(int(p), len(s) - 2)
    return s[k] + (p - k) * (s[k + 1] - s[k])


def _fit(y):
    """Slope, squared correlation and squared residuals of a straight line on 0..n-1."""
    n = len(y)
    t = np.arange(n) - (n - 1) / 2
    d = y - y.mean()
    sxx, sxy, syy = float(t @ t), float(t @ d), float(d @ d)
    b = sxy / sxx
    e = d - b * t
    r2 = NAN if y.max() == y.min() else sxy * sxy / (sxx * syy)
    return b, r2, float(e @ e), sxx


def _rows(df, f, n, x=None):
    return _windows(_get(df)[3] if x is None else x, n, f)


def _new_york(df):
    return df["timestamp"].dt.tz_convert("America/New_York")


# ---------------------------------------------------------------- volatility

def wvf(df, p):
    _, _, low, c = _get(df)
    top = _hi(c, p["n"])
    return 100 * (top - low) / top


def wvf_signal(df, p):
    w = wvf(df, p)
    m, s, top = _avg(w, p["bands"]), _dev(w, p["bands"], 0), _hi(w, p["lookback"])
    out = _empty(df)
    for i in range(len(w)):
        if _know(m[i], s[i], top[i]):
            out[i] = float(w[i] > 0 and w[i] >= min(m[i] + p["mult"] * s[i], .85 * top[i]) * (1 - 1e-9))
    return out


def _vol(df, n):
    return 100 * _dev(_log(df), n, 1)


def hist_vol(df, p):
    return _vol(df, p["n"]) * math.sqrt(p["year"])


def hv_percentile(df, p):
    return _below(_vol(df, p["n"]), p["window"])


def _rank(w):
    return 100 * _over(w[-1] - w.min(), w.max() - w.min())


def hv_rank(df, p):
    return _windows(_vol(df, p["n"]), p["window"], _rank)


def schwager(df, p):
    _, h, low, c = _get(df)
    n, tr, out = p["n"], _tr(df), _empty(df)
    for i in range(n + 1, len(c)):
        a = max(max(h[i - n:i]), c[i - n - 1])
        b = min(min(low[i - n:i]), c[i - n - 1])
        out[i] = _over(tr[i], a - b)
    return out


def hodges(df, p):
    c = _get(df)[3]
    s = max(1, p["step"])
    n = max(p["n"], 2 * s)
    y = _empty(df)
    for i in range(s, len(c)):
        y[i] = math.log(c[i] / c[i - s])
    m = 1 / (1 - s / n + (s * s - 1) / (3 * n * n))
    return 100 * np.sqrt(_dev(y, n, 0) ** 2 * m / s)


def _garch(df, n, a, g, b):
    t = a + g / 2 + b
    if t > .999:
        a, g, b = (v * .999 / t for v in (a, g, b))
    r = _log(df)
    u, out, v = _avg(r * r, n), _empty(df), NAN
    for i in range(len(r)):
        if math.isnan(u[i]):
            continue
        if math.isnan(v):
            v = u[i]
        else:
            v = (1 - a - g / 2 - b) * u[i] + (a + (g if r[i] < 0 else 0)) * r[i] ** 2 + b * v
        out[i] = 100 * math.sqrt(v)
    return out


def garch(df, p):
    return _garch(df, p["n"], p["alpha"], 0.0, p["beta"])


def gjr(df, p):
    return _garch(df, p["n"], p["alpha"], p["gamma"], p["beta"])


def _pairs(df):
    r = np.abs(_log(df))
    out = _empty(df)
    for i in range(2, len(r)):
        out[i] = r[i] * r[i - 1]
    return out


def bipower(df, p):
    return 100 * np.sqrt(math.pi / 2 * _avg(_pairs(df), p["n"]))


def jump_share(df, p):
    n, r, q, out = max(3, p["n"]), _log(df), _pairs(df), _empty(df)
    for i in range(n, len(r)):
        rv = sum(v * v for v in r[i - n + 1:i + 1])
        bv = math.pi / 2 * n / (n - 1) * sum(q[i - n + 2:i + 1])
        if rv > 0:
            out[i] = min(100.0, max(0.0, 100 * (1 - bv / rv)))
    return out


def semivol(df, p):
    r, n = _log(df), p["n"]
    up = np.array([v if math.isnan(v) else max(v, 0) ** 2 for v in r])
    dn = np.array([v if math.isnan(v) else max(-v, 0) ** 2 for v in r])
    return 100 * np.sqrt(_avg(up, n)), 100 * np.sqrt(_avg(dn, n))


def night_vol(df, p):
    r, n = _log(df), p["n"]
    t = _new_york(df)
    day = [9.5 <= a + b / 60 < 16 for a, b in zip(t.dt.hour, t.dt.minute, strict=True)]
    a, b = _empty(df, 2)
    for i in range(n, len(r)):
        x = [r[j] ** 2 for j in range(i - n + 1, i + 1) if day[j]]
        y = [r[j] ** 2 for j in range(i - n + 1, i + 1) if not day[j]]
        if x:
            a[i] = 100 * math.sqrt(sum(x) / len(x))
        if y:
            b[i] = 100 * math.sqrt(sum(y) / len(y))
    return a, b


def vol_of_vol(df, p):
    v = _vol(df, p["n"])
    return _windows(v, p["window"], lambda w: 100 * _over(_sd(w, 1), float(w.mean())))


def tr_z(df, p):
    return _windows(_tr(df), p["n"], lambda w: _over(w[-1] - w.mean(), _sd(w, 1)))


def tr_rank(df, p):
    return _below(_tr(df), p["n"])


def wide_bar(df, p):
    o, _, _, c = _get(df)
    tr, a, out = _tr(df), _atr(df, p["n"]), _empty(df, 1, 0)
    for i in range(1, len(c)):
        if _know(a[i - 1]) and tr[i] > p["mult"] * a[i - 1]:
            out[i] = 1.0 if c[i] > o[i] else -1.0 if c[i] < o[i] else 0.0
    return out


def range_shrink(df, p):
    _, h, low, _ = _get(df)
    out = _empty(df, 1, 0)
    for i in range(1, len(h)):
        if h[i] - low[i] < h[i - 1] - low[i - 1]:
            out[i] = out[i - 1] + 1
    return out


def nr_inside(df, p):
    _, h, low, _ = _get(df)
    a, k, out = h - low, p["n"] - 1, _empty(df)
    for i in range(k, len(h)):
        out[i] = float(a[i] < min(a[i - k:i]) and h[i] < h[i - 1] and low[i] > low[i - 1])
    return out


def keltner_width(df, p):
    return 100 * 2 * p["mult"] * _atr(df, p["n"]) / _ema(_get(df)[3], p["n"])


def vol_cone(df, p):
    r, total = _log(df), _empty(df, 1, 0)
    for k in (10, 20, 40, 80):
        total = total + _windows(_dev(r, k, 1), p["window"], _rank)
    return total / 4


def range_pct(df, p):
    _, h, low, c = _get(df)
    return 100 * (h - low) / c


def _days(df):
    """For each bar the number of its day, and for each day open, high, low, close."""
    o, h, low, c = _get(df)
    number, days, last = [], [], None
    for i, d in enumerate(df["timestamp"].dt.tz_convert("UTC").dt.date):
        if d != last:
            days.append([o[i], h[i], low[i], c[i]])
            last = d
        x = days[-1]
        x[1], x[2], x[3] = max(x[1], h[i]), min(x[2], low[i]), c[i]
        number.append(len(days) - 1)
    return number, days


def adr_target(df, p):
    _, h, low, _ = _get(df)
    number, days = _days(df)
    n, (up, dn) = p["days"], _empty(df, 2)
    top = bot = NAN
    for i, k in enumerate(number):
        fresh = i == 0 or number[i - 1] != k
        top, bot = (h[i], low[i]) if fresh else (max(top, h[i]), min(bot, low[i]))
        if k >= n:
            a = sum(x[1] - x[2] for x in days[k - n:k]) / n
            up[i], dn[i] = bot + a, top - a
    return up, dn


def exp_move(df, p):
    number, days = _days(df)
    n, (up, dn) = p["days"], _empty(df, 2)
    known = {}
    for i, k in enumerate(number):
        if k < n + 1:
            continue
        if k not in known:
            known[k] = _sd([math.log(days[j][3] / days[j - 1][3]) for j in range(k - n, k)], 1)
        up[i], dn[i] = days[k][0] * (1 + p["mult"] * known[k]), days[k][0] * (1 - p["mult"] * known[k])
    return up, dn


def thermometer(df, p):
    _, h, low, c = _get(df)
    x = _empty(df)
    for i in range(1, len(c)):
        x[i] = 100 * max(h[i] - h[i - 1], low[i - 1] - low[i], 0) / c[i]
    return x, _ema(x, p["n"])


def vol_regime(df, p):
    x = hv_percentile(df, p)
    return np.array([NAN if math.isnan(v) else 2.0 if v > p["high"] else 0.0 if v < p["low"] else 1.0 for v in x])


def vol_break(df, p):
    c, a, out, s = _get(df)[3], _atr(df, p["n"]), _empty(df, 1, 0), 0.0
    for i in range(1, len(c)):
        if _know(a[i - 1]):
            if c[i] > c[i - 1] + p["mult"] * a[i - 1]:
                s = 1.0
            elif c[i] < c[i - 1] - p["mult"] * a[i - 1]:
                s = -1.0
        out[i] = s
    return out


def atr_channel(df, p):
    c = _get(df)[3]
    m, a, out, s = _avg(c, max(2, p["n"])), _atr(df, p["atr"]), _empty(df, 1, 0), 0.0
    for i in range(len(c)):
        if not _know(m[i], a[i]):
            continue
        d = p["mult"] * a[i]
        x, dust = c[i] - m[i], 1e-9 * abs(m[i])
        if (s > 0 and x < -dust) or (s < 0 and x > dust):
            s = 0.0
        if x - d > dust:
            s = 1.0
        elif x + d < -dust:
            s = -1.0
        out[i] = s
    return out


def iqr(df, p):
    return _rows(df, lambda w: 100 * (_quantile(w, .75) - _quantile(w, .25)), p["n"], _log(df))


def abdi(df, p):
    _, h, low, c = _get(df)
    m, k, q = (np.log(h) + np.log(low)) / 2, np.log(c), _empty(df)
    for i in range(1, len(c)):
        q[i] = 4 * (k[i - 1] - m[i - 1]) * (k[i - 1] - m[i])
    return _windows(q, p["n"], lambda w: 100 * math.sqrt(max(0.0, float(w.mean()))))


def _steps(df):
    c = _get(df)[3]
    out = _empty(df)
    out[1:] = np.abs(c[1:] - c[:-1])
    return out


def path_vol(df, p):
    return 100 * _windows(_steps(df), p["n"], lambda w: float(w.sum())) / _get(df)[3]


def avg_body(df, p):
    o, _, _, c = _get(df)
    return _avg(100 * np.abs(c - o) / c, p["n"])


def wick_share(df, p):
    o, h, low, c = _get(df)
    n, out = p["n"], _empty(df)
    for i in range(n - 1, len(c)):
        a = sum(abs(c[j] - o[j]) for j in range(i - n + 1, i + 1))
        b = sum(h[j] - low[j] for j in range(i - n + 1, i + 1))
        if b > 0:
            out[i] = min(100.0, max(0.0, 100 * (1 - a / b)))
    return out


def atr_slope(df, p):
    a, k, out = _atr(df, p["n"]), p["lag"], _empty(df)
    for i in range(k, len(a)):
        if _know(a[i], a[i - k]):
            out[i] = 100 * (_over(a[i], a[i - k]) - 1)
    return out


def atr_ratio(df, p):
    return np.array([_over(x, y) for x, y in zip(_atr(df, p["fast"]), _atr(df, p["slow"]), strict=True)])


def vol_cluster(df, p):
    r, n, out = _log(df) ** 2, max(5, p["n"]), _empty(df)
    for i in range(n + 1, len(r)):
        a, b = r[i - n + 1:i + 1], r[i - n:i]
        x, y = a - a.mean(), b - b.mean()
        d = math.sqrt(float(x @ x) * float(y @ y))
        out[i] = _over(float(x @ y), d)
    return out


def damiani(df, p):
    c, out = _get(df)[3], _empty(df)
    q = atr_ratio(df, p)
    for i in range(len(q)):
        if _know(q[i]):
            back = [out[i - k] if i >= k and _know(out[i - k]) else 0.0 for k in (1, 3)]
            out[i] = q[i] + .5 * (back[0] - back[1])
    a, b = _dev(c, 20, 0), _dev(c, 100, 0)
    return out, np.array([p["level"] - _over(x, y) for x, y in zip(a, b, strict=True)])


def waddah(df, p):
    c = _get(df)[3]
    m = _ema(c, p["fast"]) - _ema(c, p["slow"])
    up, dn = _empty(df, 2)
    for i in range(1, len(c)):
        if _know(m[i], m[i - 1]):
            t = 100 * p["power"] * (m[i] - m[i - 1]) / c[i]
            up[i], dn[i] = max(t, 0), max(-t, 0)
    return up, dn, 100 * 4 * _dev(c, 20, 0) / c, 100 * 3.7 * _atr(df, 100) / c


def squeeze_pro(df, p):
    s, a, out = 2 * _dev(_get(df)[3], p["n"], 0), _avg(_tr(df), p["n"]), _empty(df)
    for i in range(len(s)):
        if _know(s[i], a[i]):
            out[i] = sum(1 for k in (1, 1.5, 2) if s[i] < k * a[i] * (1 - 1e-9))
    return out


def vol_target(df, p):
    v = _vol(df, p["n"]) * math.sqrt(p["year"])
    return np.array([NAN if math.isnan(x) or x == 0 else min(p["cap"], p["target"] / x) for x in v])


# ---------------------------------------------------------------- stops and trends

def vol_stop(df, p):
    c, a = _get(df)[3], _atr(df, p["n"])
    line, side = _empty(df), _empty(df, 1, 0)
    s, best = 0, NAN
    for i in range(len(c)):
        if math.isnan(a[i]):
            continue
        if s == 0:
            s, best = 1, c[i]
        elif (s == 1 and c[i] < line[i - 1]) or (s == -1 and c[i] > line[i - 1]):
            s, best = -s, c[i]
        else:
            best = max(best, c[i]) if s == 1 else min(best, c[i])
        line[i], side[i] = best - s * p["mult"] * a[i], s
    return line, side


def _two_lines(low, high, x, z):
    n = len(x)
    line, side = np.full(n, NAN), np.zeros(n)
    a = b = NAN
    s = 1
    for i in range(n):
        if not _know(low[i], high[i]):
            continue
        if math.isnan(a):
            a, b = low[i], high[i]
        else:
            if x[i] > b:
                s = 1
            elif x[i] < a:
                s = -1
            a = max(a, low[i]) if z[i] > a else low[i]
            b = min(b, high[i]) if z[i] < b else high[i]
        line[i], side[i] = (a if s == 1 else b), s
    return line, side


def _before(x):
    return np.concatenate(([NAN], x[:-1]))


def chandelier(df, p):
    _, h, low, c = _get(df)
    d = p["mult"] * _atr(df, p["n"])
    return _two_lines(_hi(h, p["n"]) - d, _lo(low, p["n"]) + d, c, _before(c))


def sar_state(df, p):
    _, h, low, c = _get(df)
    side, bars = _empty(df, 2, 0)
    step, top = p["step"], max(p["top"], p["step"])
    if len(c) < 2:
        return side, bars
    s, f, age = (1 if c[1] >= c[0] else -1), step, 1
    stop, ext = (low[0], max(h[1], h[0])) if s == 1 else (h[0], min(low[1], low[0]))
    side[1], bars[1] = s, s
    for i in range(2, len(c)):
        stop += f * (ext - stop)
        age += 1
        if s == 1:
            stop = min(stop, low[i - 1], low[i - 2])
            if low[i] <= stop:
                s, stop, ext, f, age = -1, max(ext, h[i]), low[i], step, 1
            elif h[i] > ext:
                ext, f = h[i], min(f + step, top)
        else:
            stop = max(stop, h[i - 1], h[i - 2])
            if h[i] >= stop:
                s, stop, ext, f, age = 1, min(ext, low[i]), h[i], step, 1
            elif low[i] < ext:
                ext, f = low[i], min(f + step, top)
        side[i], bars[i] = s, s * age
    return side, bars


def _pivots(df, n):
    _, h, low, _ = _get(df)
    a, b = _empty(df, 2)
    for i in range(2 * n, len(h)):
        if h[i - n] == max(h[i - 2 * n:i + 1]):
            a[i] = h[i - n]
        if low[i - n] == min(low[i - 2 * n:i + 1]):
            b[i] = low[i - n]
    return a, b


def pivot_st(df, p):
    c = _get(df)[3]
    a, b = _pivots(df, p["n"])
    mid, m = _empty(df), NAN
    for i in range(len(c)):
        x = a[i] if _know(a[i]) else b[i]
        if _know(x):
            m = x if math.isnan(m) else (2 * m + x) / 3
        mid[i] = m
    d = p["mult"] * _atr(df, p["atr"])
    return _two_lines(mid - d, mid + d, c, _before(c))


def _super(df, n, k):
    _, h, low, c = _get(df)
    d = k * _atr(df, n)
    return _two_lines((h + low) / 2 - d, (h + low) / 2 + d, c, _before(c))[1]


def triple_st(df, p):
    return _super(df, 10, 1) + _super(df, 11, 2) + _super(df, 12, 3)


def ott(df, p):
    c = _get(df)[3]
    m, k = _empty(df), p["percent"]
    for i in range(9, len(c)):
        d = [c[j] - c[j - 1] for j in range(i - 8, i + 1)]
        total = sum(abs(v) for v in d)
        a = 2 / (p["n"] + 1) * (abs(sum(d)) / total if total else 0.0)
        m[i] = c[i] if i == 9 else a * c[i] + (1 - a) * m[i - 1]
    line = _two_lines(m * (1 - k / 100), m * (1 + k / 100), m, m)[0]
    o = [x * (200 + k) / 200 if y > x else x * (200 - k) / 200 for x, y in zip(line, m, strict=True)]
    out, side = _empty(df), _empty(df, 1, 0)
    for i in range(2, len(c)):
        out[i] = o[i - 2]
        side[i] = 1 if m[i] > out[i] else -1 if m[i] < out[i] else 0
    return m, out, side


def pmax(df, p):
    _, h, low, _ = _get(df)
    m, d = _ema((h + low) / 2, p["n"]), p["mult"] * _atr(df, p["atr"])
    return (m, *_two_lines(m - d, m + d, m, m))


def held_ema(df, p):
    m, a = _ema(_get(df)[3], p["n"]), _atr(df, p["n"])
    line, side = _empty(df), _empty(df, 1, 0)
    last, s = NAN, 0
    for i in range(len(m)):
        if not _know(m[i], a[i]):
            continue
        if math.isnan(last):
            last = m[i]
        elif abs(m[i] - last) > p["mult"] * a[i]:
            s, last = (1 if m[i] > last else -1), m[i]
        line[i], side[i] = last, s
    return line, side


def dev_stop(df, p):
    _, h, low, c = _get(df)
    d, n = _empty(df), p["n"]
    for i in range(2, len(c)):
        d[i] = max(h[i], h[i - 1], c[i - 2]) - min(low[i], low[i - 1], c[i - 2])
    m, s, fast, slow = _avg(d, n), _dev(d, n, 0), _avg(c, 10), _avg(c, 21)
    out = []
    for f in (0, 1, 2.2, 3.6):
        a, b = _hi(h - m - f * s, p["look"]), _lo(low + m + f * s, p["look"])
        out.append(np.array([NAN if math.isnan(slow[i]) else a[i] if fast[i] - slow[i] > 1e-9 * abs(slow[i]) else b[i] for i in range(len(c))]))
    return tuple(out)


def safe_zone(df, p):
    _, h, low, c = _get(df)
    n, e = p["look"], _ema(c, p["n"])
    a, b, line = _empty(df, 3)
    side, s = _empty(df, 1, 0), 0
    for i in range(n, len(c)):
        u = [max(low[j - 1] - low[j], 0) for j in range(i - n + 1, i + 1)]
        w = [max(h[j] - h[j - 1], 0) for j in range(i - n + 1, i + 1)]
        nu, nw = sum(1 for v in u if v > 0), sum(1 for v in w if v > 0)
        a[i] = low[i] - p["mult"] * (sum(u) / nu if nu else 0)
        b[i] = h[i] + p["mult"] * (sum(w) / nw if nw else 0)
    for i in range(3, len(c)):
        if _know(e[i - 1], a[i - 3]):
            s = 1 if e[i] > e[i - 1] else -1 if e[i] < e[i - 1] else s
            side[i] = s
            if s:
                line[i] = max(a[i - 3:i]) if s == 1 else min(b[i - 3:i])
    return line, side


def follow_line(df, p):
    _, h, low, c = _get(df)
    m, s, a = _avg(c, p["n"]), _dev(c, p["n"], 0), _atr(df, p["atr"])
    line, side = _empty(df), _empty(df, 1, 0)
    last, k = NAN, 0
    for i in range(len(c)):
        new = last
        if _know(m[i], a[i]):
            if c[i] > m[i] + p["mult"] * s[i]:
                new = low[i] - a[i] if math.isnan(last) else max(low[i] - a[i], last)
            elif c[i] < m[i] - p["mult"] * s[i]:
                new = h[i] + a[i] if math.isnan(last) else min(h[i] + a[i], last)
        if _know(new, last):
            k = 1 if new > last else -1 if new < last else k
        line[i], side[i], last = new, k, new
    return line, side


def turtle(df, p):
    _, h, low, _ = _get(df)
    out = []
    for n in (p["fast"], p["slow"]):
        x, s = _empty(df, 1, 0), 0
        for i in range(n, len(h)):
            up, dn = h[i] > max(h[i - n:i]), low[i] < min(low[i - n:i])
            if up != dn:
                s = 1 if up else -1
            x[i] = s
        out.append(x)
    return tuple(out)


def _carry(df, top, bot):
    """Stop on known tops and bottoms, turned by the close."""
    _, h, low, c = _get(df)
    line, side = _empty(df), _empty(df, 1, 0)
    s, x = 0, NAN
    for i in range(len(c)):
        if not _know(top[i], bot[i]):
            continue
        if s == 0:
            s, x = 1, bot[i]
        x = max(x, bot[i]) if s == 1 else min(x, top[i])
        if s == 1 and c[i] < x:
            s, x = -1, max(top[i], h[i])
        elif s == -1 and c[i] > x:
            s, x = 1, min(bot[i], low[i])
        line[i], side[i] = x, s
    return line, side


def _keep(x):
    out, last = [], NAN
    for v in x:
        last = last if math.isnan(v) else v
        out.append(last)
    return out


def swing_stop(df, p):
    a, b = _pivots(df, p["n"])
    return _carry(df, _keep(a), _keep(b))


def bar_stop(df, p):
    _, h, low, _ = _get(df)
    return _carry(df, _before(_hi(h, p["n"])), _before(_lo(low, p["n"])))


def r_squared(df, p):
    return _rows(df, lambda w: 100 * _fit(w)[1], max(3, p["n"]))


def reg_trend(df, p):
    def f(w):
        b, q, _, _ = _fit(w)
        return 0.0 if math.isnan(q) or q < p["floor"] or b == 0 else math.copysign(1, b)
    return np.nan_to_num(_rows(df, f, p["n"]))


def q_indicator(df, p):
    c = _get(df)[3]
    a, b = _ema(c, p["fast"]), _ema(c, p["slow"])
    gap, trend = _empty(df, 2)
    s = move = t = 0
    for i in range(len(c)):
        if not _know(a[i], b[i]):
            continue
        now = 1 if a[i] > b[i] else -1
        if now != s:
            s, move, t = now, 0.0, 0.0
        else:
            move += c[i] - c[i - 1]
            t += 2 / (p["smooth"] + 1) * (move - t)
        gap[i], trend[i] = abs(move - t), t
    noise = 2 * _avg(gap, p["noise"])
    return np.array([_over(x, y) for x, y in zip(trend, noise, strict=True)])


def _efficiency(df, p):
    c, d, n, out = _get(df)[3], _steps(df), p["n"], _empty(df)
    for i in range(n, len(c)):
        out[i] = 100 * _over(c[i] - c[i - n], sum(d[i - n + 1:i + 1]))
    return out


def _dm(df, n):
    _, h, low, _ = _get(df)
    up, dn = _empty(df, 2)
    for i in range(1, len(h)):
        a, b = h[i] - h[i - 1], low[i - 1] - low[i]
        up[i] = a if a > b and a > 0 else 0.0
        dn[i] = b if b > a and b > 0 else 0.0
    a = _atr(df, n)
    return tuple(np.array([100 * _over(x, y) for x, y in zip(_wilder(v, n), a, strict=True)]) for v in (up, dn))


def adx_state(df, p):
    a, b = _dm(df, p["n"])
    x = np.array([NAN if not _know(u, v) else 100 * abs(u - v) / (u + v) if u + v else 0.0 for u, v in zip(a, b, strict=True)])
    adx = _wilder(x, p["n"])
    return np.array([0.0 if not adx[i] > p["level"] or a[i] == b[i] else 1.0 if a[i] > b[i] else -1.0 for i in range(len(x))])


def dmi_osc(df, p):
    a, b = _dm(df, p["n"])
    return a - b


def chop_state(df, p):
    _, h, low, c = _get(df)
    n, tr, out = max(2, p["n"]), _tr(df), _empty(df, 1, 0)
    for i in range(n, len(c)):
        w = max(h[i - n + 1:i + 1]) - min(low[i - n + 1:i + 1])
        total = sum(tr[i - n + 1:i + 1])
        if w > 0 and total > 0 and 100 * math.log10(total / w) / math.log10(n) < p["level"]:
            out[i] = 1.0 if c[i] > c[i - n] else -1.0 if c[i] < c[i - n] else 0.0
    return out


def market_state(df, p):
    c = _get(df)[3]
    q, e = _below(_atr(df, p["n"]) / c, p["window"]), np.abs(_efficiency(df, p)) / 100
    return np.array([NAN if math.isnan(q[i]) else 2.0 if q[i] > 80 else 1.0 if e[i] > p["efficiency"] else 0.0 for i in range(len(c))])


def rwi_state(df, p):
    _, h, low, _ = _get(df)
    tr, out = _tr(df), _empty(df, 1, 0)
    first = max(2, p["first"])
    last = max(first, p["last"])
    for i in range(last, len(h)):
        up = dn = -math.inf
        total = sum(tr[i - first + 2:i + 1])
        for k in range(first, last + 1):
            total += tr[i - k + 1]
            d = total / k * math.sqrt(k)
            if d > 0:
                up, dn = max(up, (h[i] - low[i - k]) / d), max(dn, (h[i - k] - low[i]) / d)
        out[i] = 1.0 if up > 1 >= dn else -1.0 if dn > 1 >= up else 0.0
    return out


def vr_test(df, p):
    x, q, out = np.log(_get(df)[3]), max(2, p["q"]), _empty(df)
    n = max(p["n"], 2 * q)
    m = q * (n - q + 1) * (1 - q / n)
    root = math.sqrt(2 * (2 * q - 1) * (q - 1) / (3 * q * n))
    for i in range(n, len(x)):
        w = x[i - n:i + 1]
        mu = (w[-1] - w[0]) / n
        a = float(np.sum((w[1:] - w[:-1] - mu) ** 2)) / (n - 1)
        b = float(np.sum((w[q:] - w[:-q] - q * mu) ** 2)) / m
        if a > 0:
            out[i] = (b / a - 1) / root
    return out


def since_extreme(df, p):
    _, h, low, _ = _get(df)
    n, (a, b) = p["n"], _empty(df, 2)
    u = v = None
    for i in range(n, len(h)):
        if h[i] > max(h[i - n:i]):
            u = i
        if low[i] < min(low[i - n:i]):
            v = i
        a[i], b[i] = NAN if u is None else i - u, NAN if v is None else i - v
    return a, b


def hhll(df, p):
    _, h, low, _ = _get(df)
    s = _empty(df)
    for i in range(1, len(h)):
        s[i] = 1 if h[i] > h[i - 1] and low[i] > low[i - 1] else -1 if h[i] < h[i - 1] and low[i] < low[i - 1] else 0
    return _windows(s, p["n"], lambda w: float(w.sum()))


def swing_count(df, p):
    out = []
    for x in _pivots(df, p["n"]):
        y, last, k = _empty(df), NAN, NAN
        for i, v in enumerate(x):
            if _know(v):
                k = max(k, 0) + 1 if v > last else min(k, 0) - 1 if v < last else 0
                last = v
            y[i] = k
        out.append(y)
    return tuple(out)


def dow_trend(df, p):
    c, (hi, lo) = _get(df)[3], _pivots(df, p["n"])
    a = a1 = b = b1 = NAN
    out, s = _empty(df, 1, 0), 0
    for i in range(len(c)):
        if _know(hi[i]):
            a, a1 = hi[i], a
        if _know(lo[i]):
            b, b1 = lo[i], b
        if a > a1 and b > b1 and c[i] >= b:
            s = 1
        elif a < a1 and b < b1 and c[i] <= a:
            s = -1
        elif (s == 1 and c[i] < b) or (s == -1 and c[i] > a):
            s = 0
        out[i] = s
    return out


def aroon_state(df, p):
    _, h, low, _ = _get(df)
    n, out = p["n"], _empty(df, 1, 0)
    for i in range(n, len(h)):
        u = min(range(n + 1), key=lambda k: (-h[i - k], k))
        d = min(range(n + 1), key=lambda k: (low[i - k], k))
        u, d = 100 * (n - u) / n, 100 * (n - d) / n
        if u >= p["level"] and d <= 100 - p["level"]:
            out[i] = 1
        elif d >= p["level"] and u <= 100 - p["level"]:
            out[i] = -1
    return out


def exhaustion(df, p):
    _, h, low, c = _get(df)

    def r(n):
        out = _empty(df)
        for i in range(n - 1, len(c)):
            a, b = max(h[i - n + 1:i + 1]), min(low[i - n + 1:i + 1])
            out[i] = -100 * (a - c[i]) / (a - b) if a > b else -50.0
        return out
    x, y, k = _ema(r(p["fast"]), 7), _ema(r(p["slow"]), 3), p["level"]
    top, bot = (x >= -k) & (y >= -k), (x <= k - 100) & (y <= k - 100)
    out = _empty(df, 1, 0)
    for i in range(1, len(c)):
        out[i] = 1 if bot[i - 1] and not bot[i] else -1 if top[i - 1] and not top[i] else 0
    return out


def ladder(df, p):
    _, h, low, _ = _get(df)
    a, b, x, y = _ema(h, p["fast"]), _ema(low, p["fast"]), _ema(h, p["slow"]), _ema(low, p["slow"])
    side = [1.0 if a[i] > x[i] and b[i] > y[i] else -1.0 if a[i] < x[i] and b[i] < y[i] else 0.0 for i in range(len(h))]
    return a, b, x, y, np.array(side)


def choppy(df, p):
    _, h, low, c = _get(df)
    n, out = max(2, p["n"]), _empty(df)
    for i in range(n - 1, len(c)):
        w = max(h[i - n + 1:i + 1]) - min(low[i - n + 1:i + 1])
        if w > 0:
            out[i] = min(100.0, 100 * abs(c[i] - c[i - n + 1]) / w)
    return out


def ravi(df, p):
    c = _get(df)[3]
    a, b = _avg(c, max(2, p["fast"])), _avg(c, max(2, p["slow"]))
    return 100 * np.abs(a - b) / b


def chop_zone(df, p):
    _, h, low, c = _get(df)
    a, b, m, out = _hi(h, p["n"]), _lo(low, p["n"]), _ema(c, p["ema"]), _empty(df)
    for i in range(1, len(c)):
        if _know(a[i], m[i - 1]) and a[i] > b[i]:
            y = (m[i] - m[i - 1]) / ((h[i] + low[i] + c[i]) / 3) * 25 * b[i] / (a[i] - b[i])
            out[i] = np.sign(y) * math.floor(math.degrees(math.atan(abs(y))) + .5)
    return out


def andean(df, p):
    o, _, _, c = _get(df)
    k = 2 / (p["n"] + 1)
    u = d = c[0]
    v = w = c[0] ** 2
    bull, bear = _empty(df, 2)
    for i in range(len(c)):
        x, y = c[i], c[i] ** 2
        u, v = max(x, o[i], u - k * (u - x)), max(y, o[i] ** 2, v - k * (v - y))
        d, w = min(x, o[i], d + k * (x - d)), min(y, o[i] ** 2, w + k * (y - w))
        bull[i], bear[i] = 100 * math.sqrt(max(0, w - d * d)) / x, 100 * math.sqrt(max(0, v - u * u)) / x
    return bull, bear, _ema(np.maximum(bull, bear), p["signal"])


def bb_trend(df, p):
    c = _get(df)[3]
    a, b = _avg(c, p["fast"]), _avg(c, p["slow"])
    s, t = p["mult"] * _dev(c, p["fast"], 0), p["mult"] * _dev(c, p["slow"], 0)
    return 100 * (np.abs((a - s) - (b - t)) - np.abs((a + s) - (b + t))) / a


# ---------------------------------------------------------------- charts without time

def renko(df, p):
    c, a = _get(df)[3], _atr(df, p["n"])
    line, (side, count) = _empty(df), _empty(df, 2, 0)
    top = bot = size = NAN
    s = k = 0
    for i in range(len(c)):
        if math.isnan(a[i]):
            continue
        if math.isnan(top):
            top = bot = c[i]
            size = p["mult"] * a[i]
        if size <= 1e-9 * c[i]:
            size = p["mult"] * a[i]
        else:
            up = dn = False
            while c[i] >= top + size:
                bot, top, s, k, up = top, top + size, 1, max(k, 0) + 1, True
            while not up and c[i] <= bot - size:
                top, bot, s, k, dn = bot, bot - size, -1, min(k, 0) - 1, True
            if up or dn:
                size = p["mult"] * a[i]
        line[i], side[i], count[i] = (bot if s == -1 else top), s, k
    return line, side, count


def _grid(df, size):
    c = _get(df)[3]
    g = math.log(1 + max(size, .01) / 100)
    return c[0], g, [round(math.log(v / c[0]) / g, 9) for v in c]


def renko_pct(df, p):
    first, g, x = _grid(df, p["size"])
    line, side, count = _empty(df, 3)
    k = s = n = 0
    for i, v in enumerate(x):
        if v >= (k + 2 if s == -1 else k + 1):
            t = math.floor(v)
            n = t - k - (s == -1) + (n if s == 1 else 0)
            k, s = t, 1
        elif v <= (k - 2 if s == 1 else k - 1):
            t = math.ceil(v)
            n = -(k - t - (s == 1)) + (n if s == -1 else 0)
            k, s = t, -1
        line[i], side[i], count[i] = first * math.exp(k * g), s, n
    return line, side, count


def range_bars(df, p):
    first, g, x = _grid(df, p["size"])
    line, side, count = _empty(df, 3)
    k = s = n = 0
    for i, v in enumerate(x):
        d = 1 if v >= k + 1 else -1 if v <= k - 1 else 0
        if d:
            t = math.floor(v) if d > 0 else math.ceil(v)
            n = t - k + (n if s == d else 0)
            k, s = t, d
        line[i], side[i], count[i] = first * math.exp(k * g), s, n
    return line, side, count


def pnf(df, p):
    first, g, x = _grid(df, p["size"])
    line, side, count = _empty(df, 3)
    k = s = n = 0
    r = p["reversal"]
    for i, v in enumerate(x):
        u, d = math.floor(v), math.ceil(v)
        if s >= 0 and u >= k + 1:
            n, k, s = n + u - k, u, 1
        elif s <= 0 and d <= k - 1:
            n, k, s = n + d - k, d, -1
        elif s == 1 and d <= k - r:
            n, k, s = d - k, d, -1
        elif s == -1 and u >= k + r:
            n, k, s = u - k, u, 1
        line[i], side[i], count[i] = first * math.exp(k * g), s, n
    return line, side, count


def kagi(df, p):
    c, k = _get(df)[3], p["reversal"] / 100
    line, side, way = _empty(df, 3)
    e, d, s, shoulder, waist = c[0], 0, 0, NAN, NAN
    for i, x in enumerate(c):
        if d >= 0 and x <= e * (1 - k):
            if d == 1:
                shoulder = e
            d, e = -1, x
        elif d <= 0 and x >= e * (1 + k):
            if d == -1:
                waist = e
            d, e = 1, x
        elif (d == 1 and x > e) or (d == -1 and x < e):
            e = x
        if d == 1 and e > shoulder:
            s = 1
        elif d == -1 and e < waist:
            s = -1
        line[i], side[i], way[i] = e, s, d
    return line, side, way


def line_break(df, p):
    c, lines, k = _get(df)[3], [], 0
    line, side, count = _empty(df, 3)
    for i, x in enumerate(c):
        if not lines:
            if x != c[0]:
                lines.append((c[0], x))
                k = 1 if x > c[0] else -1
        else:
            seen = [v for pair in lines[-p["n"]:] for v in pair]
            d = 1 if x > max(seen) else -1 if x < min(seen) else 0
            if d:
                same = d * k > 0
                lines.append((lines[-1][1] if same else lines[-1][0], x))
                k = k + d if same else d
        line[i], side[i], count[i] = (lines[-1][1] if lines else c[0]), np.sign(k), k
    return line, side, count


def _heikin(df):
    o, h, low, c = _get(df)
    out, a, b = [], 0.0, 0.0
    for i in range(len(c)):
        a = (o[0] + c[0]) / 2 if i == 0 else (a + b) / 2
        b = (o[i] + h[i] + low[i] + c[i]) / 4
        out.append((a, max(h[i], a, b), min(low[i], a, b), b))
    return out


def ha_run(df, p):
    out, k = [], 0
    for a, _, _, b in _heikin(df):
        s = 1 if b > a else -1 if b < a else 0
        k = 0 if s == 0 else k + s if k * s > 0 else s
        out.append(float(k))
    return np.array(out)


def ha_doji(df, p):
    return np.array([float(t > d and 100 * abs(b - a) <= p["share"] * (t - d)) for a, t, d, b in _heikin(df)])


# ---------------------------------------------------------------- return and risk

def _falls(w):
    top, out = w[0], []
    for v in w:
        top = max(top, v)
        out.append(100 * (1 - v / top))
    return out


def upi(df, p):
    def f(w):
        u = math.sqrt(sum(d * d for d in _falls(w)) / len(w))
        return _over(100 * (w[-1] / w[0] - 1), u)
    return _rows(df, f, max(2, p["n"]))


def calmar(df, p):
    n = max(2, p["n"])

    def f(w):
        a = math.log(w[-1] / w[0]) * p["year"] / (n - 1)
        return _over(100 * (math.exp(min(20, max(-20, a))) - 1), max(_falls(w)))
    return _rows(df, f, n)


def gain_pain(df, p):
    return _rows(df, lambda w: _over(float(w.sum()), float(np.maximum(-w, 0).sum())), p["n"], _simple(df))


def hist_var(df, p):
    return _rows(df, lambda w: -100 * _quantile(w, 1 - _confidence(p) / 100), max(5, p["n"]), _log(df))


def _confidence(p):
    return min(99.9, max(50, p["level"]))


def _tail(p):
    n = max(5, p["n"])
    return n, max(1, int(n * (100 - _confidence(p)) / 100 + 1e-9))


def cvar(df, p):
    n, k = _tail(p)
    return _rows(df, lambda w: -100 * sum(sorted(w)[:k]) / k, n, _log(df))


def rachev(df, p):
    n, k = _tail(p)

    def f(w):
        s = sorted(w)
        bad = sum(s[:k]) / k
        return sum(s[-k:]) / k / -bad if bad < 0 else NAN
    return _rows(df, f, n, _log(df))


def tail_ratio(df, p):
    return _rows(df, lambda w: _over(abs(_quantile(w, .95)), abs(_quantile(w, .05))), max(5, p["n"]), _log(df))


def kelly(df, p):
    def f(w):
        a, b = [v for v in w if v > 0], [-v for v in w if v < 0]
        if not a or not b:
            return NAN
        q = len(a) / (len(a) + len(b))
        return 100 * (q - (1 - q) * (sum(b) / len(b)) / (sum(a) / len(a)))
    return _rows(df, f, p["n"], _simple(df))


def underwater(df, p):
    return _rows(df, lambda w: float(np.argmax(w[::-1])), max(2, p["n"]))


def max_dd(df, p):
    return _rows(df, lambda w: max(_falls(w)), max(2, p["n"]))


def pain_index(df, p):
    return _rows(df, lambda w: sum(_falls(w)) / len(w), max(2, p["n"]))


def psr(df, p):
    n = max(5, p["n"])

    def f(w):
        d = w - w.mean()
        m2, m3, m4 = (float(np.mean(d ** k)) for k in (2, 3, 4))
        if m2 < 1e-20:
            return NAN
        s = float(w.mean()) / math.sqrt(m2 * n / (n - 1))
        q = 1 - m3 / m2 ** 1.5 * s + (m4 / m2 ** 2 - 1) / 4 * s * s
        return 50 * (1 + math.erf(s * math.sqrt(n - 1) / math.sqrt(q) / math.sqrt(2))) if q > 0 else NAN
    return _rows(df, f, n, _log(df))


def k_ratio(df, p):
    n = max(5, p["n"])

    def f(w):
        b, _, e, sxx = _fit(w)
        return NAN if w.max() == w.min() else _over(b, math.sqrt(e / (n - 2) / sxx) * n)
    return _rows(df, f, n, np.log(_get(df)[3]))


REF = {
    "WVF": wvf, "WVFSIGNAL": wvf_signal, "HISTVOL": hist_vol, "HVPERCENTILE": hv_percentile, "HVRANK": hv_rank, "SCHWAGERVR": schwager,
    "HODGESTOMPKINS": hodges, "GARCH": garch, "GJRGARCH": gjr, "BIPOWER": bipower, "JUMPSHARE": jump_share, "SEMIVOL": semivol, "NIGHTVOL": night_vol,
    "VOLOFVOL": vol_of_vol, "TRZ": tr_z, "TRRANK": tr_rank, "WIDEBAR": wide_bar, "RANGESHRINK": range_shrink, "NRINSIDE": nr_inside,
    "KELTNERWIDTH": keltner_width, "VOLCONE": vol_cone, "RANGEPCT": range_pct, "ADRTARGET": adr_target, "EXPMOVE": exp_move,
    "THERMOMETER": thermometer, "VOLREGIME": vol_regime, "VOLBREAK": vol_break, "ATRCHANNEL": atr_channel, "IQR": iqr, "ABDIRANALDO": abdi,
    "KAUFMANVOL": path_vol, "AVGBODY": avg_body, "WICKSHARE": wick_share, "ATRSLOPE": atr_slope, "ATRRATIO": atr_ratio, "VOLCLUSTER": vol_cluster,
    "DAMIANI": damiani, "WADDAH": waddah, "SQUEEZEPRO": squeeze_pro, "VOLTARGET": vol_target, "VOLSTOP": vol_stop, "CHANDELIER": chandelier,
    "SARSTATE": sar_state, "PIVOTST": pivot_st, "TRIPLEST": triple_st, "OTT": ott, "PMAX": pmax, "ATRHOLDMA": held_ema,
    "DEVSTOP": dev_stop, "SAFEZONE": safe_zone, "FOLLOWLINE": follow_line, "TURTLETREND": turtle, "SWINGSTOP": swing_stop, "BARSTOP": bar_stop,
    "RSQUARED": r_squared, "REGTREND": reg_trend, "QINDICATOR": q_indicator, "ADXSTATE": adx_state, "DMIOSC": dmi_osc,
    "CHOPSTATE": chop_state, "MARKETSTATE": market_state, "RWISTATE": rwi_state, "VRTEST": vr_test, "SINCEEXTREME": since_extreme, "HHLLCOUNT": hhll,
    "SWINGCOUNT": swing_count, "DOWTREND": dow_trend, "AROONSTATE": aroon_state, "EXHAUSTION": exhaustion, "LADDER": ladder, "CMI": choppy, "RAVI": ravi,
    "CHOPZONE": chop_zone, "ANDEAN": andean, "BBTREND": bb_trend, "RENKO": renko, "RENKOPCT": renko_pct, "RANGEBARS": range_bars, "PNF": pnf, "KAGI": kagi,
    "LINEBREAK": line_break, "HARUN": ha_run, "HADOJI": ha_doji, "UPI": upi, "CALMAR": calmar, "GAINPAIN": gain_pain, "HISTVAR": hist_var, "CVAR": cvar,
    "RACHEV": rachev, "TAILRATIO": tail_ratio, "KELLY": kelly, "UNDERWATER": underwater, "MAXDD": max_dd, "PAININDEX": pain_index, "PSR": psr, "KRATIO": k_ratio,
}
