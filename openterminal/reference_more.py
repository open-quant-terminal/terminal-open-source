"""Second formula of the older indicators that had none: loops over the bars, written from the published definitions, sharing no code with the first version.

The candle patterns follow the published rules of TA-Lib, with its default candle settings: each size is compared to the average of the bars just before the bar measured.
"""
from __future__ import annotations

import math
from datetime import timedelta

import numpy as np

NAN = float("nan")


# ---------------------------------------------------------------- shared bricks

def cols(d):
    return tuple(d[k].to_numpy("float64") for k in ("open", "high", "low", "close", "volume"))


def blank(n):
    return np.full(n, NAN)


def rolling(x, n, fn):
    out, n = blank(len(x)), int(n)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        if not np.isnan(w).any():
            out[i] = fn(w)
    return out


def side_of(a, b, size=None):
    """1 above, -1 below, 0 when both are equal but for the rounding of the machine."""
    d, size = a - b, np.abs(b) if size is None else size
    return np.where(np.isnan(d), NAN, (d > 1e-9 * size) * 1.0 - (d < -1e-9 * size) * 1.0)


def sma(x, n):
    return rolling(x, n, np.mean)


def wma(x, n):
    w = np.arange(1, int(n) + 1)
    return rolling(x, n, lambda v: (v * w).sum() / w.sum())


def smooth(x, n, k):
    """Exponential average of weight k, started with the plain average of the first n known values."""
    out, seen, last = blank(len(x)), [], None
    for i, v in enumerate(x):
        if np.isnan(v):
            continue
        if last is None:
            seen.append(v)
            if len(seen) < int(n):
                continue
            last = sum(seen) / len(seen)
        else:
            last += k * (v - last)
        out[i] = last
    return out


def ema(x, n):
    return smooth(x, n, 2 / (n + 1))


def wilder(x, n):
    return smooth(x, n, 1 / n)


def ago(x, k=1):
    out = blank(len(x))
    out[k:] = x[:-k]
    return out


def true_range(h, low, c):
    out = blank(len(c))
    for i in range(1, len(c)):
        out[i] = max(h[i], c[i - 1]) - min(low[i], c[i - 1])
    return out


def strength(x, n, lag=1):
    """Wilder's index on the moves over `lag` bars."""
    move = x - ago(x, lag)
    up, dn = wilder(np.where(np.isnan(move), NAN, np.maximum(move, 0)), n), wilder(np.where(np.isnan(move), NAN, np.maximum(-move, 0)), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 * up / (up + dn)


def commodity(x, n):
    return rolling(x, n, lambda v: (v[-1] - v.mean()) / (0.015 * np.abs(v - v.mean()).mean()) if np.ptp(v) else 0.0)


def ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, a / b, NAN)


def recursion(n, start, first, step):
    """y[i] = step(i, y[i-1], y[i-2]) from bar `start`."""
    y = np.full(n, float(first)) if np.isscalar(first) else np.array(first, "float64")
    for i in range(start, n):
        y[i] = step(i, y[i - 1], y[i - 2])
    return y


# ---------------------------------------------------------------- calendar

def _by_day(d, value, week=False):
    """value(bars of the period so far) on each bar."""
    out, key, seen = [], None, []
    for b in d.itertuples(index=False):
        t = b.timestamp.to_pydatetime()
        k = (t - timedelta(days=t.weekday())).date() if week else t.date()
        if k != key:
            key, seen = k, []
        seen.append(b)
        out.append(value(seen))
    return out


def _day_range(d, p):
    x = _by_day(d, lambda s: (max(b.high for b in s), min(b.low for b in s)))
    return np.array([a for a, _ in x]), np.array([b for _, b in x])


def _hour(t):
    return t.hour + t.minute / 60


def _session(d, p):
    a, z = p["start"], p["end"]
    hi, lo, top, bot, tag = [], [], NAN, NAN, None
    for b in d.itertuples(index=False):
        x, day = _hour(b.timestamp), b.timestamp.date()
        inside = a <= x < z if a <= z else x >= a or x < z
        if inside:
            if a > z and x < z:
                day -= timedelta(days=1)
            top, bot = (b.high, b.low) if day != tag else (max(top, b.high), min(bot, b.low))
            tag = day
        hi.append(top)
        lo.append(bot)
    return hi, lo


def _opening(d, p):
    """The range is drawn from the first bar that closes at the end of the window or later, until midnight."""
    step = d.timestamp.diff().median().total_seconds() / 60
    a = p["start"] * 60
    z = a + max(p["minutes"], step)
    hi, lo, day, top, bot = [], [], None, NAN, NAN
    for b in d.itertuples(index=False):
        if b.timestamp.date() != day:
            day, top, bot = b.timestamp.date(), NAN, NAN
        m = b.timestamp.hour * 60 + b.timestamp.minute
        if a <= m < z:
            top, bot = np.fmax(top, b.high), np.fmin(bot, b.low)
        known = m + step >= z
        hi.append(top if known else NAN)
        lo.append(bot if known else NAN)
    return hi, lo


def _vwap_bands(d, p):
    out, day = [], None
    for b in d.itertuples(index=False):
        if b.timestamp.date() != day:
            day, rows = b.timestamp.date(), []
        rows.append(((b.high + b.low + b.close) / 3, b.volume))
        x, w = np.array(rows).T
        if w.sum() <= 0:
            out.append((NAN, NAN, NAN))
            continue
        m = (x * w).sum() / w.sum()
        s = math.sqrt((w * (x - m) ** 2).sum() / w.sum())
        out.append((m, m + p["mult"] * s, m - p["mult"] * s))
    return tuple(np.array(out).T)


# ---------------------------------------------------------------- momentum

def _squeeze(d, p):
    """Momentum: end of the line fitted on close minus the middle of (channel middle, average). 
    Level: 3, 2, 1 with the bands inside the narrow, normal, wide channel, -1 with both bands outside the wide one, 0 in between."""
    _, h, low, c, _ = cols(d)
    n, m = int(p["kcperiod"]), int(p["bbperiod"])
    base = (rolling(h, n, np.max) + rolling(low, n, np.min)) / 2
    x = c - (base + sma(c, n)) / 2
    t = np.arange(n) - (n - 1) / 2
    end = rolling(x, n, lambda v: v.mean() + (v * t).sum() / (t * t).sum() * (n - 1) / 2)
    dev, unit = p["nbdev"] * rolling(c, m, np.std), sma(true_range(h, low, c), n)
    mid, line = sma(c, m), sma(c, n)
    state = np.zeros(len(c))
    for k, f in ((1, p["factorwide"]), (2, p["factornormal"]), (3, p["factornarrow"])):
        with np.errstate(invalid="ignore"):
            state[(mid + dev < line + f * (1 + 1e-8) * unit) & (mid - dev > line - f * (1 + 1e-8) * unit)] = k  # exactly equal counts as inside
        w = p["factorwide"] * (1 + 1e-8) * unit
        state[(mid + dev > line + w) & (mid - dev < line - w)] = -1
    return end, state


def _stoch_half(x, n):
    """Stochastic smoothed by half, which keeps its value when the window is flat."""
    k, last, out = 0.0, None, blank(len(x))
    for i in range(len(x)):
        if i < n - 1 or np.isnan(x[i - n + 1:i + 1]).any():
            continue
        w = x[i - n + 1:i + 1]
        if np.ptp(w) > 0:
            k = 100 * (x[i] - w.min()) / np.ptp(w)
        last = k if last is None else last + 0.5 * (k - last)
        out[i] = last
    return out


def _schaff(d, p):
    c, n = cols(d)[3], int(p["cycleperiod"])
    return _stoch_half(_stoch_half(ema(c, p["fastperiod"]) - ema(c, p["slowperiod"]), n), n)


def _qqe(d, p):
    """Original version, with a single trailing line that starts again at full distance when the smoothed RSI crosses it."""
    n = p["n"]
    x = ema(strength(cols(d)[3], n), p["smooth"])
    width = p["factor"] * ema(ema(np.abs(x - ago(x)), 2 * n - 1), 2 * n - 1)
    out, line = blank(len(x)), None
    for i in range(1, len(x)):
        if np.isnan(width[i]):
            continue
        old = line
        if line is None or x[i] > line:
            line = x[i] - width[i]
            if old is not None and x[i - 1] > old:
                line = max(line, old)
        elif x[i] < line:
            line = x[i] + width[i]
            if x[i - 1] < old:
                line = min(line, old)
        out[i] = line
    return x, out


def _impulse(d, p):
    c = cols(d)[3]
    a, m = ema(c, p["n"]), ema(c, 12) - ema(c, 26)
    g = m - ema(m, 9)
    up, down = (a > ago(a)) & (g > ago(g)), (a < ago(a)) & (g < ago(g))
    return up * 1.0 - down * 1.0


def _pmo(d, p):
    c = cols(d)[3]
    x = smooth(100 * (c / ago(c) - 1), p["first"], 2 / p["first"])
    line = smooth(10 * x, p["second"], 2 / p["second"])
    s = ema(line, p["signal"])
    return line, s, line - s


def _fractal_efficiency(d, p):
    """Hans Hannula: straight distance over n bars against the path, one bar being worth 1% so that every market reads alike (he used one point)."""
    c, n = cols(d)[3], int(p["n"])
    out = blank(len(c))
    for i in range(n, len(c)):
        path = sum(math.hypot(100 * (c[j] / c[j - 1] - 1), 1) for j in range(i - n + 1, i + 1))
        move = c[i] - c[i - n]
        out[i] = np.sign(move) * 100 * math.hypot(100 * move / c[i - n], n) / path
    return ema(out, p["smooth"])


def _anchored(d, p):
    """Rudy Stefaniuk: exponential average of n bars against the plain average of 2n + 1 bars."""
    c, n = cols(d)[3], int(p["n"])
    return 100 * (ema(c, n) / sma(c, 2 * n + 1) - 1)


def _laguerre(x, g):
    s, out = [[x[0]] * 4], []
    for v in x:
        a = s[-1]
        b = [(1 - g) * v + g * a[0]]
        for k in range(3):
            b.append(-g * b[k] + a[k] + g * a[k + 1])
        s.append(b)
        out.append(b)
    return np.array(out)


def _laguerre_rsi(d, p):
    out = []
    for a in _laguerre(cols(d)[3], p["gamma"]):
        up = sum(max(a[k] - a[k + 1], 0) for k in range(3))
        dn = sum(max(a[k + 1] - a[k], 0) for k in range(3))
        out.append(100 * up / (up + dn) if up + dn else NAN)
    return out


def _twiggs(d, p):
    _, h, low, c, v = cols(d)
    q = ago(c)
    a, b = np.maximum(h, q), np.minimum(low, q)
    flow = np.where(np.isnan(q), NAN, np.where(a > b, (2 * c - a - b) / np.where(a > b, a - b, 1), 0) * v)
    return ratio(wilder(flow, p["n"]), wilder(np.where(np.isnan(q), NAN, v), p["n"]))


def _fisher(d, p):
    _, h, low, _, _ = cols(d)
    x, n = (h + low) / 2, int(p["timeperiod"])
    flat = 1e-9 * np.abs(x)  # a range this small is only rounding
    out, v, f = blank(len(x)), 0.0, 0.0
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        v = 0.33 * 2 * ((x[i] - w.min()) / np.ptp(w) - 0.5 if np.ptp(w) > flat[i] else 0.0) + 0.67 * v
        v = 0.999 if v > 0.99 else -0.999 if v < -0.99 else v
        f = 0.5 * math.log((1 + v) / (1 - v)) + 0.5 * f
        out[i] = f
    return out, ago(out)


def _sure_thing(d, p):
    kinds = {0: sma, 1: ema}
    if p["rocmatype"] not in kinds or p["signalmatype"] not in kinds:
        raise NotImplementedError
    c = cols(d)[3]
    k = sum(j * kinds[p["rocmatype"]](100 * (c / ago(c, int(p[f"roc{j}period"])) - 1), p[f"ma{j}period"]) for j in (1, 2, 3, 4))
    return k, kinds[p["signalmatype"]](k, p["signalperiod"])


def _premier(d, p):
    _, h, low, c, _ = cols(d)
    n = int(p["fastk_period"])
    lo, hi = rolling(low, n, np.min), rolling(h, n, np.max)
    place = np.where(hi == lo, 0.5, ratio(c - lo, hi - lo))  # no range: the middle, as in TA-Lib
    s = ema(ema(0.1 * (100 * place - 50), p["emaperiod"]), p["emaperiod"])
    return (np.exp(s) - 1) / (np.exp(s) + 1)


def _derivative(d, p):
    x = ema(ema(strength(cols(d)[3], p["timeperiod"]), p["firstperiod"]), p["secondperiod"])
    return x - sma(x, p["signalperiod"])


def _gravity(d, p):
    n = int(p["timeperiod"])
    w = np.arange(n, 0, -1)
    return rolling(cols(d)[3], n, lambda v: -(v * w).sum() / v.sum())


def _chop_true(d, p):
    _, h, low, c, _ = cols(d)
    n, q = int(p["timeperiod"]), ago(c)
    a, b = np.where(np.isnan(q), NAN, np.maximum(h, q)), np.where(np.isnan(q), NAN, np.minimum(low, q))
    box = rolling(a, n, np.max) - rolling(b, n, np.min)
    return 100 * np.log10(rolling(a - b, n, np.sum) / box) / math.log10(n)


def _rating(d, p):
    """House composite, with no published formula: this only checks the arithmetic of the votes."""
    _, h, low, c, _ = cols(d)
    votes = [side_of(c, f(c, n)) for n in (10, 20, 30, 50, 100) for f in (sma, ema)] + [side_of(c, wma(2 * wma(c, 5) - wma(c, 9), 3))]

    def outer(x, a, b):
        x = np.round(x, 8)
        return np.where(np.isnan(x), NAN, (x < a) * 1.0 - (x > b) * 1.0)
    place = 100 * ratio(c - rolling(low, 14, np.min), np.array([np.ptp(np.r_[h[max(0, i - 13):i + 1], low[max(0, i - 13):i + 1]]) for i in range(len(c))]))
    m = ema(c, 12) - ema(c, 26)
    up, dn = h - ago(h), ago(low) - low
    plus, minus = (wilder(np.where(np.isnan(up), NAN, np.where((a > b) & (a > 0), a, 0)), 14) for a, b in ((up, dn), (dn, up)))
    trend = wilder(100 * ratio(np.abs(plus - minus), plus + minus), 14)
    votes += [outer(strength(c, 14), 30, 70), outer(sma(place, 3), 20, 80), side_of(m, ema(m, 9), c), np.sign(c - ago(c, 10)), outer(commodity((h + low + c) / 3, 20), -100, 100),
              np.where(trend.round(8) > 20, side_of(plus, minus, plus + minus), 0), outer(place, 20, 80)]
    return sum(votes) / len(votes)


def _zigzag(d, p):
    """Extreme of the leg in progress, its direction and its bar. A leg ends when the price moves back by `sensitivity` % from that extreme.
    No rule is published for a bar that does both: the end of the leg goes first, as in TA-Lib."""
    if p["mintrendlength"] != 1:
        raise NotImplementedError
    _, h, low, _, _ = cols(d)
    k, out, s, at, top, bot = p["sensitivity"] * (1 - 1e-8) / 100, [], 0, 0, 0, 0
    for i in range(len(h)):
        if s == 0:
            top, bot = (i if h[i] > h[top] else top), (i if low[i] < low[bot] else bot)
            if low[i] <= h[top] * (1 - k):
                s, at = -1, i
            elif h[i] >= low[bot] * (1 + k):
                s, at = 1, i
        elif s > 0:
            if low[i] <= h[at] * (1 - k):
                s, at = -1, i
            elif h[i] >= h[at]:
                at = i
        elif h[i] >= low[at] * (1 + k):
            s, at = 1, i
        elif low[i] <= low[at]:
            at = i
        out.append((NAN if s == 0 else h[at] if s > 0 else low[at], s, at))
    return tuple(np.array(out, "float64").T)


# ---------------------------------------------------------------- trend

def _gann(d, p):
    """Krausz: the close against the averages of the highs and of the lows of the bar before, then the average on the side the price has left."""
    _, h, low, c, _ = cols(d)
    a, b = sma(h, p["n"]), sma(low, p["n"])
    line, side, s = blank(len(c)), np.zeros(len(c)), 0
    for i in range(1, len(c)):
        s = 1 if side_of(c[i], a[i - 1]) == 1 else -1 if side_of(c[i], b[i - 1]) == -1 else s
        if s:
            line[i], side[i] = (b[i] if s > 0 else a[i]), s
    return line, side


def _range_filter(d, p):
    c, n = cols(d)[3], int(p["n"])
    r = p["mult"] * ema(ema(np.abs(c - ago(c)), n), 2 * n - 1)
    line, side, y, s = blank(len(c)), np.zeros(len(c)), None, 0
    for i in range(len(c)):
        if np.isnan(r[i]):
            continue
        old = y
        if y is None:
            y = c[i]
        elif c[i] > y:
            y = max(y, c[i] - r[i])
        else:
            y = min(y, c[i] + r[i])
        if old is not None and y != old:
            s = 1 if y > old else -1
        line[i], side[i] = y, s
    return line, side


def _half_trend(d, p):
    """The public script. After a turn the line starts from where the other side stopped."""
    _, h, low, c, _ = cols(d)
    n = int(p["n"])
    top, bot, ah, al = rolling(h, n, np.max), rolling(low, n, np.min), sma(h, n), sma(low, n)
    line, side = blank(len(c)), blank(len(c))
    trend, y, floor, roof = 1, None, low[0], h[0]
    for i in range(n, len(c)):
        before = trend
        if trend > 0:
            floor = max(floor, bot[i])
            if side_of(ah[i], floor) < 0 and c[i] < low[i - 1]:
                trend, roof = -1, top[i]
        else:
            roof = min(roof, top[i])
            if side_of(al[i], roof) > 0 and c[i] > h[i - 1]:
                trend, floor = 1, bot[i]
        if y is None:
            y = floor
        elif trend == before:
            y = max(y, floor) if trend > 0 else min(y, roof)
        line[i], side[i] = y, trend
    return line, side


def _trend_magic(d, p):
    _, h, low, c, _ = cols(d)
    k, r = commodity((h + low + c) / 3, p["n"]).round(8), p["mult"] * sma(true_range(h, low, c), p["period"])
    line, side, y = blank(len(c)), np.zeros(len(c)), None
    for i in range(len(c)):
        if np.isnan(k[i]) or np.isnan(r[i]):
            continue
        x = low[i] - r[i] if k[i] >= 0 else h[i] + r[i]
        y = x if y is None else max(x, y) if k[i] >= 0 else min(x, y)
        line[i], side[i] = y, 1 if k[i] >= 0 else -1
    return line, side


def _ttm(d, p):
    _, h, low, c, _ = cols(d)
    return np.array([0.0 if np.isnan(x) else 1.0 if x > 0 else -1.0 for x in side_of(c, ago(sma((h + low) / 2, p["n"])))])


def _kroll(d, p):
    _, h, low, c, _ = cols(d)
    n, q = p["timeperiod"], p["stopperiod"]
    r = p["multiplier"] * wilder(true_range(h, low, c), n)
    return rolling(rolling(h, n, np.max) - r, q, np.max), rolling(rolling(low, n, np.min) + r, q, np.min)


def _central(d, p):
    """Known before the bar: drawn from the bar before, the wider side on top. It is the pivot range of the session on daily bars only."""
    h, low, c = (ago(x) for x in cols(d)[1:4])
    m, b = (h + low + c) / 3, (h + low) / 2
    return np.maximum(b, 2 * m - b), m, np.minimum(b, 2 * m - b)


def _parabolic(d, p):
    """Wilder's SAR with separate accelerations. Only the automatic start is covered."""
    if p["startvalue"]:
        raise NotImplementedError
    _, h, low, _, _ = cols(d)
    out = blank(len(h))
    side = -1 if low[0] - low[1] > max(h[1] - h[0], 0) else 1
    far, sar = (h[1], low[0]) if side > 0 else (low[1], h[0])
    first, more, most = ({1: p[k + "long"], -1: p[k + "short"]} for k in ("accelerationinit", "acceleration", "accelerationmax"))
    a = min(first[side], most[side])
    for i in range(1, len(h)):
        near, best = (low, h[i]) if side > 0 else (h, low[i])
        if side * (near[i] - sar) <= 0:
            side = -side
            wall = low if side > 0 else h
            sar = min(far, wall[i - 1], wall[i]) if side > 0 else max(far, wall[i - 1], wall[i])
            sar *= 1 - side * p["offsetonreverse"]
            out[i] = sar
            far, a = (h[i] if side > 0 else low[i]), min(first[side], most[side])
        else:
            out[i] = sar
            if side * (best - far) > 0:
                far, a = best, min(a + more[side], most[side])
        sar += a * (far - sar)
        wall = low if side > 0 else h
        sar = min(sar, wall[i - 1], wall[i]) if side > 0 else max(sar, wall[i - 1], wall[i])
    return out


# ---------------------------------------------------------------- averages and filters

def _triple_hull(d, p):
    """THMA(x, n) = WMA(3 WMA(x, n/3) - WMA(x, n/2) - WMA(x, n), n)."""
    c, n = cols(d)[3], int(p["n"])
    return wma(3 * wma(c, n // 3) - wma(c, n // 2) - wma(c, n), n)


def _elastic(d, p):
    *_, c, v = cols(d)
    n, y, out = int(p["n"]), None, blank(len(c))
    for i in range(n - 1, len(c)):
        s = v[i - n + 1:i + 1].sum()
        y = c[i] if y is None else y if s <= 0 else ((s - v[i]) * y + v[i] * c[i]) / s
        out[i] = y
    return out


def _fractal_average(d, p):
    _, h, low, _, _ = cols(d)
    x = (h + low) / 2
    n = int(p["timeperiod"]) // 2 * 2
    m, dim, y, out = n // 2, 1.0, None, blank(len(x))
    for i in range(n - 1, len(x)):
        a = np.ptp(np.r_[h[i - m + 1:i + 1], low[i - m + 1:i + 1]]) / m
        b = np.ptp(np.r_[h[i - n + 1:i - m + 1], low[i - n + 1:i - m + 1]]) / m
        z = np.ptp(np.r_[h[i - n + 1:i + 1], low[i - n + 1:i + 1]]) / n
        if a > 0 and b > 0 and z > 0:
            dim = (math.log(a + b) - math.log(z)) / math.log(2)
        else:
            dim = 1.0  # no range: the average jumps to the price, as in TA-Lib
        k = min(1, max(0.01, math.exp(-4.6 * (dim - 1))))
        y = x[i] if y is None else k * x[i] + (1 - k) * y
        out[i] = y
    return out


def _knife(x, n, c0, b, a1, a2, first):
    """Ehlers, Swiss Army Knife Indicator: y = c0 (b0 x + b1 x[1] + b2 x[2]) + a1 y[1] + a2 y[2]."""
    return recursion(len(x), 2, x if first else 0.0, lambda i, y, z: c0 * (b[0] * x[i] + b[1] * x[i - 1] + b[2] * x[i - 2]) + a1 * y + a2 * z)


def _two_poles(n):
    b = 2.415 * (1 - math.cos(2 * math.pi / n))
    return -b + math.sqrt(b * b + 2 * b)


def _gauss(d, p):
    a = _two_poles(p["timeperiod"])
    return _knife(cols(d)[3], p["timeperiod"], a * a, (1, 0, 0), 2 * (1 - a), -(1 - a) ** 2, True)


def _butter(d, p):
    a = _two_poles(p["timeperiod"])
    return _knife(cols(d)[3], p["timeperiod"], a * a / 4, (1, 2, 1), 2 * (1 - a), -(1 - a) ** 2, True)


def _high_two(d, p):
    a = _two_poles(p["timeperiod"])
    return _knife(cols(d)[3], p["timeperiod"], (1 - a / 2) ** 2, (1, -2, 1), 2 * (1 - a), -(1 - a) ** 2, False)


def _one_pole(w):
    return (math.cos(w) + math.sin(w) - 1) / math.cos(w)


def _high_one(d, p):
    a = _one_pole(2 * math.pi / p["timeperiod"])
    return _knife(cols(d)[3], p["timeperiod"], 1 - a / 2, (1, -1, 0), 1 - a, 0, False)


def _band(d, p):
    w = 2 * math.pi / p["timeperiod"]
    g = 1 / math.cos(2 * w * p["delta"])
    a = g - math.sqrt(g * g - 1)
    return _knife(cols(d)[3], p["timeperiod"], (1 - a) / 2, (1, 0, -1), math.cos(w) * (1 + a), -a, False)


def _supersmooth(x, n, first):
    a = math.exp(-1.414 * math.pi / n)
    b = 2 * a * math.cos(1.414 * math.pi / n)
    return recursion(len(x), 2, x if first else 0.0, lambda i, y, z: (1 - b + a * a) * (x[i] + x[i - 1]) / 2 + b * y - a * a * z)


def _high_pass(x, n):
    a = _one_pole(0.707 * 2 * math.pi / n)
    return recursion(len(x), 2, 0.0, lambda i, y, z: (1 - a / 2) ** 2 * (x[i] - 2 * x[i - 1] + x[i - 2]) + 2 * (1 - a) * y - (1 - a) ** 2 * z)


def _cyber(d, p):
    _, h, low, _, _ = cols(d)
    x, a = (h + low) / 2, p["alpha"]
    s = x.copy()
    for i in range(3, len(x)):
        s[i] = (x[i] + 2 * x[i - 1] + 2 * x[i - 2] + x[i - 3]) / 6
    y = recursion(len(x), 2, 0.0, lambda i, y, z: (1 - a / 2) ** 2 * (s[i] - 2 * s[i - 1] + s[i - 2]) + 2 * (1 - a) * y - (1 - a) ** 2 * z)
    return y, ago(y)


# ---------------------------------------------------------------- Ehlers' Hilbert transform (Rocket Science for Traders)

def _hilbert(x):
    """Cycle measured by the homodyne discriminator: everything the HT_ family and MAMA need."""
    n = len(x)
    s, det, i1, q1, i2, q2, re, im, per, sp = np.zeros((10, n))

    def quad(y, i, k):
        return (0.0962 * y[i] + 0.5769 * y[i - 2] - 0.5769 * y[i - 4] - 0.0962 * y[i - 6]) * k
    ji, jq = np.zeros(n), np.zeros(n)
    for i in range(12, n):
        s[i] = (4 * x[i] + 3 * x[i - 1] + 2 * x[i - 2] + x[i - 3]) / 10
        k = 0.075 * per[i - 1] + 0.54
        det[i] = quad(s, i, k)
        q1[i], i1[i] = quad(det, i, k), det[i - 3]
        ji[i], jq[i] = quad(i1, i, k), quad(q1, i, k)
        i2[i] = 0.2 * (i1[i] - jq[i]) + 0.8 * i2[i - 1]
        q2[i] = 0.2 * (q1[i] + ji[i]) + 0.8 * q2[i - 1]
        re[i] = 0.2 * (i2[i] * i2[i - 1] + q2[i] * q2[i - 1]) + 0.8 * re[i - 1]
        im[i] = 0.2 * (i2[i] * q2[i - 1] - q2[i] * i2[i - 1]) + 0.8 * im[i - 1]
        t, old = per[i - 1], per[i - 1]
        if re[i] and im[i]:
            t = 360 / math.degrees(math.atan(im[i] / re[i]))
        t = max(min(t, 1.5 * old), 0.67 * old)
        per[i] = 0.2 * max(6, min(50, t)) + 0.8 * old
        sp[i] = 0.33 * per[i] + 0.67 * sp[i - 1]
    return s, i1, q1, per, sp


def _phase(x):
    s, _, _, _, sp = _hilbert(x)
    out = np.zeros(len(x))
    for i in range(60, len(x)):
        n = int(sp[i] + 0.5)
        a = 2 * math.pi * np.arange(n) / n
        w = s[i - n + 1:i + 1][::-1]
        real, imag = (0.0 if abs(v) <= 1e-9 * abs(x[i]) else v for v in ((np.sin(a) * w).sum(), (np.cos(a) * w).sum()))
        z = math.degrees(math.atan(real / imag)) if abs(imag) > 0 else 90 * np.sign(real)
        z += 90 + 360 / sp[i] + (180 if imag < 0 else 0)
        out[i] = z - 360 if z > 315 else z
    return out, sp, s


def _instant(x):
    sp, y = _hilbert(x)[4], np.zeros(len(x))
    for i in range(60, len(x)):
        y[i] = x[i - int(sp[i] + 0.5) + 1:i + 1].mean()
    out = blank(len(x))
    for i in range(63, len(x)):
        out[i] = (4 * y[i] + 3 * y[i - 1] + 2 * y[i - 2] + y[i - 3]) / 10
    return out


def _sines(d, p):
    z = np.radians(_phase(cols(d)[3])[0])
    return np.sin(z), np.sin(z + math.pi / 4)


def _mode(d, p):
    x = cols(d)[3]
    (z, sp, s), line = _phase(x), _instant(x)
    a, b = np.sin(np.radians(z)), np.sin(np.radians(z) + math.pi / 4)
    out, days = np.zeros(len(x)), 0
    for i in range(64, len(x)):
        on = 1
        if (a[i] > b[i] and a[i - 1] <= b[i - 1]) or (a[i] < b[i] and a[i - 1] >= b[i - 1]):
            days, on = 0, 0
        days += 1
        if days < 0.5 * sp[i]:
            on = 0
        if 0.67 * 360 / sp[i] < z[i] - z[i - 1] < 1.5 * 360 / sp[i]:
            on = 0
        if line[i] and abs((s[i] - line[i]) / line[i]) >= 0.015:
            on = 1
        out[i] = on
    return out


def _mama(d, p):
    x = cols(d)[3]
    _, i1, q1, _, _ = _hilbert(x)
    z = np.array([math.degrees(math.atan(q / i)) if abs(i) > 1e-9 * abs(v) else 0.0 for i, q, v in zip(i1, q1, x, strict=True)])
    a, b = x.copy(), x.copy()
    for i in range(1, len(x)):
        k = max(p["slowlimit"], p["fastlimit"] / max(1, z[i - 1] - z[i]))
        a[i] = k * x[i] + (1 - k) * a[i - 1]
        b[i] = k / 2 * a[i] + (1 - k / 2) * b[i - 1]
    return a, b


# ---------------------------------------------------------------- volatility, volume and statistics

def _volatility_index(x, p):
    """Dorsey: Wilder's index on the standard deviation, counted up or down with the direction of the price."""
    s, q = rolling(x, p["stddevperiod"], np.std), ago(x)
    up, dn = np.where(np.isnan(s), NAN, np.where(x > q, s, 0)), np.where(np.isnan(s), NAN, np.where(x < q, s, 0))
    a, b = wilder(up, p["timeperiod"]), wilder(dn, p["timeperiod"])
    return 100 * ratio(a, a + b)


def _klinger(d, p):
    _, h, low, c, v = cols(d)
    t, dm = h + low + c, h - low
    out, side, cm = blank(len(c)), 0, 0.0
    for i in range(1, len(c)):
        s = 1 if t[i] > t[i - 1] else -1 if t[i] < t[i - 1] else side
        cm = cm + dm[i] if s == side else dm[i - 1] + dm[i]
        side = s
        out[i] = v[i] * abs(2 * dm[i] / cm - 1) * s * 100 if cm else 0.0
    k = ema(out, p["fastperiod"]) - ema(out, p["slowperiod"])
    return k, ema(k, p["signalperiod"])


def _zone(d, p):
    *_, c, v = cols(d)
    q = ago(c)
    return 100 * ratio(ema(np.where(np.isnan(q), NAN, np.sign(c - q) * v), p["n"]), ema(np.where(np.isnan(q), NAN, v), p["n"]))


def _atr_rank(d, p):
    _, h, low, c, _ = cols(d)
    return rolling(wilder(true_range(h, low, c), p["n"]), p["window"], lambda v: 100 * ((v < v[-1]).sum() + ((v == v[-1]).sum() + 1) / 2) / len(v))


def _returns(d):
    c = cols(d)[3]
    return np.log(c / ago(c))


def _sample(x):
    return np.std(x, ddof=1)


def _vol_ratio(d, p):
    r = _returns(d)
    return ratio(rolling(r, p["fast"], _sample), rolling(r, p["slow"], _sample))


def _hurst(d, p):
    """The spread of the moves over k bars grows like k to the power H."""
    x, ks = np.log(cols(d)[3]), (2, 4, 8, 16)
    y = np.array([np.log(rolling(x - ago(x, k), max(20, p["n"]), _sample)) for k in ks])
    return np.array([NAN if np.isnan(v).any() else np.polyfit(np.log(ks), v, 1)[0] for v in y.T])


def _lagged(d, p):
    r, k = _returns(d), int(p["lag"])
    a, n, out = ago(r, k), int(p["n"]), blank(len(r))
    for i in range(n + k, len(r)):
        out[i] = np.corrcoef(r[i - n + 1:i + 1], a[i - n + 1:i + 1])[0, 1]
    return out


def _disorder(d, p):
    c = cols(d)[3]
    up = np.where(np.isnan(ago(c)), NAN, (c > ago(c)) * 1.0)
    return rolling(up, p["n"], lambda v: -sum(q * math.log2(q) for q in (v.mean(), 1 - v.mean()) if q > 0) + 0.0)


def _body(d, p):
    o, h, low, c, _ = cols(d)
    return [100 * (z - a) / (b - e) if b > e else 0.0 for a, b, e, z in zip(o, h, low, c, strict=True)]


# ---------------------------------------------------------------- candle patterns

class Bar:
    """One candle seen from the bar i, k bars back."""

    __slots__ = ("o", "h", "l", "c", "body", "top", "bot", "up", "dn", "color", "at", "x")

    def __init__(self, x, at):
        self.x, self.at = x, at
        self.o, self.h, self.l, self.c = (x[k][at] for k in range(4))
        self.body, self.top, self.bot = abs(self.c - self.o), max(self.c, self.o), min(self.c, self.o)
        self.up, self.dn, self.color = self.h - self.top, self.bot - self.l, 1 if self.c >= self.o else -1

    def usual(self, kind):
        """Average size of the bars before this one: body over 10, range over 10 or 5, half of the shadows over 10."""
        return self.x[kind][self.at]

    @property
    def long(self):
        return self.body > self.usual("body")

    @property
    def short(self):
        return self.body < self.usual("body")

    @property
    def doji(self):
        return self.body <= 0.1 * self.usual("range")

    @property
    def bald(self):
        return self.up < 0.1 * self.usual("range")

    @property
    def shaved(self):
        return self.dn < 0.1 * self.usual("range")

    @property
    def near(self):
        return 0.2 * self.usual("range5")

    @property
    def far(self):
        return 0.6 * self.usual("range5")

    @property
    def equal(self):
        return 0.05 * self.usual("range5")

    @property
    def tuft(self):
        return self.usual("shadows")


def above(a, b):
    """The body of a is entirely above the body of b."""
    return a.bot > b.top


def below(a, b):
    return a.top < b.bot


def candle(count, rule):
    """rule receives the last `count` candles, oldest first, then the parameters."""
    def fn(d, p):
        o, h, low, c, _ = cols(d)
        x = {0: o, 1: h, 2: low, 3: c, "body": ago(sma(np.abs(c - o), 10)), "range": ago(sma(h - low, 10)), "range5": ago(sma(h - low, 5)),
             "shadows": ago(sma(h - low - np.abs(c - o), 10)) / 2}
        out, b = np.zeros(len(c)), [Bar(x, i) for i in range(len(c))]
        for i in range(12 + count, len(c)):
            out[i] = rule(*b[i - count + 1:i + 1], *p.values()) or 0
        return out
    return fn


def two_crows(a, b, z):
    return -100 * (a.color > 0 and a.long and b.color < 0 and above(b, a) and z.color < 0 and b.c < z.o < b.o and a.o < z.c < a.c)


def black_crows(w, a, b, z):
    return -100 * (w.color > 0 and all(x.color < 0 and x.shaved for x in (a, b, z)) and a.c < b.o < a.o and b.c < z.o < b.o and w.h > a.c > b.c > z.c)


def inside_three(a, b, z):
    good = a.long and not b.body > b.usual("body") and b.top < a.top and b.bot > a.bot and z.color == -a.color and a.color * (z.c - a.o) < 0
    return -100 * a.color * good


def line_strike(a, b, e, z):
    s = a.color
    return 100 * s * (s == b.color == e.color == -z.color and a.bot - a.near <= b.o <= a.top + a.near and b.bot - b.near <= e.o <= b.top + b.near
                      and s * e.c > s * b.c > s * a.c and s * z.o > s * e.c and s * z.c < s * a.o)


def outside_three(a, b, z):
    s = b.color
    return 100 * s * (a.color == -s and s * b.c > s * a.o and s * b.o < s * a.c and s * z.c > s * b.c)


def south_stars(a, b, z):
    return 100 * (a.color == b.color == z.color == -1 and a.long and a.dn > a.body and b.body < a.body and a.c < b.o <= a.h and a.l <= b.l < a.c and not b.dn <= 0.1 * b.usual("range")
                  and z.short and z.shaved and z.bald and z.l > b.l and z.h < b.h)


def white_soldiers(a, b, z):
    return 100 * (all(x.color > 0 and x.bald for x in (a, b, z)) and z.c > b.c > a.c and a.o < b.o <= a.c + a.near and b.o < z.o <= b.c + b.near
                  and b.body > a.body - a.far and z.body > b.body - b.far and z.long)


def abandoned(a, b, z, depth):
    s = a.color
    gap = b.l > a.h and z.h < b.l if s > 0 else b.h < a.l and z.l > b.h
    return 100 * z.color * (a.long and b.doji and z.long and z.color == -s and s * z.c < s * a.c - a.body * depth and gap)


def advance_block(a, b, z):
    if not (a.color == b.color == z.color == 1 and z.c > b.c > a.c and a.o < b.o <= a.c + a.near and b.o < z.o <= b.c + b.near and a.long and a.up < a.tuft):
        return 0
    tired = (b.body < a.body - a.far and z.body < b.body + b.near, z.body < b.body - b.far,
             z.body < b.body < a.body and (z.up > z.tuft or b.up > b.tuft), z.body < b.body and z.up > z.body)
    return -100 * any(tired)


def belt_hold(z):
    return 100 * z.color * (z.long and (z.shaved if z.color > 0 else z.bald))


def breakaway(a, b, e, f, z):
    s = -z.color
    if not (a.long and a.color == b.color == f.color == s):
        return 0
    if s < 0:
        good = below(b, a) and e.h < b.h and e.l < b.l and f.h < e.h and f.l < e.l and b.o < z.c < a.c
    else:
        good = above(b, a) and e.h > b.h and e.l > b.l and f.h > e.h and f.l > e.l and a.c < z.c < b.o
    return 100 * z.color * good


def closing_bald(z):
    return 100 * z.color * (z.long and (z.bald if z.color > 0 else z.shaved))


def baby_swallow(a, b, e, z):
    return 100 * (all(x.color < 0 for x in (a, b, e, z)) and a.bald and a.shaved and b.bald and b.shaved and below(e, b) and e.up > 0.1 * e.usual("range") and e.h > b.c and z.h > e.h and z.l < e.l)


def counterattack(a, z):
    return 100 * z.color * (a.color == -z.color and a.long and z.long and abs(z.c - a.c) <= a.equal)


def dark_cloud(a, z, depth):
    return -100 * (a.color > 0 and a.long and z.color < 0 and z.o > a.h and a.o < z.c < a.c - a.body * depth)


def doji_star(a, z):
    return -100 * a.color * (a.long and z.doji and (above(z, a) if a.color > 0 else below(z, a)))


def engulfing(a, z):
    s = z.color
    if a.color == s or not (s * z.c >= s * a.o and s * z.o <= s * a.c and (z.c != a.o or z.o != a.c)):
        return 0
    return s * (100 if z.o != a.c and z.c != a.o else 80)


def star(evening, doji):
    def fn(a, b, z, depth):
        s = 1 if evening else -1
        middle = b.doji if doji else b.body <= b.usual("body")
        return -100 * s * (a.color == s and a.long and middle and (above(b, a) if evening else below(b, a)) and z.long and z.color == -s and s * z.c < s * a.c - a.body * depth)
    return fn


def side_white(a, b, z):
    up, dn = above(b, a) and above(z, a), below(b, a) and below(z, a)
    return (100 if up else -100) * ((up or dn) and b.color > 0 and z.color > 0 and abs(z.body - b.body) <= b.near and abs(z.o - b.o) <= b.equal)


def hammer(a, z):
    return 100 * (z.short and z.dn > z.body and z.bald and z.bot <= a.l + a.near)


def hanging(a, z):
    return -100 * (z.short and z.dn > z.body and z.bald and z.bot >= a.h - a.near)


def upturned(a, z):
    return 100 * (z.short and z.up > z.body and z.shaved and below(z, a))


def shooting(a, z):
    return -100 * (z.short and z.up > z.body and z.shaved and above(z, a))


def harami(cross):
    def fn(a, z):
        small = z.doji if cross else z.body <= z.usual("body")
        if not (a.long and small and z.top <= a.top and z.bot >= a.bot):
            return 0
        return -a.color * (100 if z.top < a.top and z.bot > a.bot else 80)
    return fn


def _hikkake(modified):
    def fn(d, p):
        _, h, low, c, _ = cols(d)
        near, out, at, side = 0.2 * ago(sma(h - low, 5)), np.zeros(len(c)), -10, 0
        for i in range(12, len(c)):
            s = (h[i] < h[i - 1] and low[i] < low[i - 1]) * 1 - (h[i] > h[i - 1] and low[i] > low[i - 1]) * 1
            good = s and h[i - 1] < h[i - 2] and low[i - 1] > low[i - 2]
            if modified and good:
                j = i - 2
                good = h[j] < h[j - 1] and low[j] > low[j - 1] and (c[j] <= low[j] + near[j] if s > 0 else c[j] >= h[j] - near[j])
            if good:
                at, side, out[i] = i, s, 100 * s
            elif i <= at + 3 and (c[i] > h[at - 1] if side > 0 else c[i] < low[at - 1]):
                out[i], at = 200 * side, -10
        return out
    return fn


def pigeon(a, z):
    return 100 * (a.color == z.color == -1 and a.long and z.body <= z.usual("body") and z.o < a.o and z.c > a.c)


def same_crows(a, b, z):
    return -100 * (all(x.color < 0 and x.shaved for x in (a, b, z)) and a.c > b.c > z.c and abs(b.o - a.c) <= a.equal and abs(z.o - b.c) <= b.equal)


def neck(kind):
    def fn(a, z):
        place = {"in": a.c <= z.c <= a.c + a.equal, "on": abs(z.c - a.l) <= a.equal, "thrust": a.c + a.equal < z.c <= a.c + a.body / 2}[kind]
        return -100 * (a.color < 0 and a.long and z.color > 0 and z.o < a.l and place)
    return fn


def kicking(by_length):
    def fn(a, z):
        good = a.color == -z.color and all(x.long and x.bald and x.shaved for x in (a, z)) and (z.l > a.h if a.color < 0 else z.h < a.l)
        return 100 * (a if by_length and not z.body > a.body else z).color * good
    return fn


def ladder(a, b, e, f, z):
    return 100 * (all(x.color < 0 for x in (a, b, e, f)) and a.o > b.o > e.o and a.c > b.c > e.c and f.up > 0.1 * f.usual("range") and z.color > 0 and z.o > f.o and z.c > f.h)


def mat_hold(a, b, e, f, z, depth):
    floor = a.c - a.body * depth
    return 100 * (a.long and b.short and e.short and f.short and a.color > 0 and b.color < 0 and z.color > 0 and above(b, a) and floor < e.bot < a.c and floor < f.bot < a.c
                  and e.top < b.o and f.top < e.top and z.o > f.c and z.c > max(b.h, e.h, f.h))


def piercing(a, z):
    return 100 * (a.color < 0 and a.long and z.color > 0 and z.long and z.o < a.l and a.c + a.body / 2 < z.c < a.o)


def rickshaw(z):
    m = z.l + (z.h - z.l) / 2
    return 100 * (z.doji and z.dn > z.body and z.up > z.body and z.bot <= m + z.near and z.top >= m - z.near)


def three_methods(a, b, e, f, z):
    s = a.color
    return 100 * s * (a.long and z.long and all(x.short and x.color == -s and x.bot < a.h and x.top > a.l for x in (b, e, f)) and z.color == s
                      and s * f.c < s * e.c < s * b.c and s * z.o > s * f.c and s * z.c > s * a.c)


def separating(a, z):
    return 100 * z.color * (a.color == -z.color and abs(z.o - a.o) <= a.equal and z.long and (z.shaved if z.color > 0 else z.bald))


def stalled(a, b, z):
    return -100 * (a.color == b.color == z.color == 1 and z.c > b.c > a.c and a.long and b.long and b.bald and a.o < b.o <= a.c + a.near and z.short and z.o >= b.c - z.body - b.near)


def sandwich(a, b, z):
    return 100 * (a.color < 0 < b.color and z.color < 0 and b.l > a.c and abs(z.c - a.c) <= a.equal)


def tasuki(a, b, z):
    s = b.color
    return 100 * s * ((above(b, a) if s > 0 else below(b, a)) and z.color == -s and b.bot < z.o < b.top and s * z.c < s * b.o
                      and (z.c > a.top if s > 0 else z.c < a.bot) and abs(b.body - z.body) < b.near)


def tristar(a, b, z):
    if max(a.body, b.body, z.body) > 0.1 * a.usual("range"):
        return 0
    return -100 if above(b, a) and z.top < b.top else 100 if below(b, a) and z.bot > b.bot else 0


def three_river(a, b, z):
    return 100 * (a.long and a.color < 0 and b.color < 0 and b.c > a.c and b.o <= a.o and b.l < a.l and z.short and z.color > 0 and z.o > b.l)


def gap_two_crows(a, b, z):
    return -100 * (a.color > 0 and a.long and b.color < 0 and b.body <= b.usual("body") and above(b, a) and z.color < 0 and z.o > b.o and a.c < z.c < b.c)


def gap_methods(a, b, z):
    s = a.color
    return 100 * s * (b.color == s == -z.color and b.bot < z.o < b.top and a.bot < z.c < a.top and (above(b, a) if s > 0 else below(b, a)))


CANDLES = {
    "CDL2CROWS": (3, two_crows), "CDL3BLACKCROWS": (4, black_crows), "CDL3INSIDE": (3, inside_three), "CDL3LINESTRIKE": (4, line_strike), "CDL3OUTSIDE": (3, outside_three),
    "CDL3STARSINSOUTH": (3, south_stars), "CDL3WHITESOLDIERS": (3, white_soldiers), "CDLABANDONEDBABY": (3, abandoned), "CDLADVANCEBLOCK": (3, advance_block),
    "CDLBELTHOLD": (1, belt_hold), "CDLBREAKAWAY": (5, breakaway), "CDLCLOSINGMARUBOZU": (1, closing_bald), "CDLCONCEALBABYSWALL": (4, baby_swallow),
    "CDLCOUNTERATTACK": (2, counterattack), "CDLDARKCLOUDCOVER": (2, dark_cloud), "CDLDOJI": (1, lambda z: 100 * z.doji), "CDLDOJISTAR": (2, doji_star),
    "CDLDRAGONFLYDOJI": (1, lambda z: 100 * (z.doji and z.bald and z.dn > 0.1 * z.usual("range"))), "CDLENGULFING": (2, engulfing),
    "CDLEVENINGDOJISTAR": (3, star(True, True)), "CDLEVENINGSTAR": (3, star(True, False)), "CDLMORNINGDOJISTAR": (3, star(False, True)), "CDLMORNINGSTAR": (3, star(False, False)),
    "CDLGAPSIDESIDEWHITE": (3, side_white), "CDLGRAVESTONEDOJI": (1, lambda z: 100 * (z.doji and z.shaved and z.up > 0.1 * z.usual("range"))),
    "CDLHAMMER": (2, hammer), "CDLHANGINGMAN": (2, hanging), "CDLINVERTEDHAMMER": (2, upturned), "CDLSHOOTINGSTAR": (2, shooting),
    "CDLHARAMI": (2, harami(False)), "CDLHARAMICROSS": (2, harami(True)), "CDLHIGHWAVE": (1, lambda z: 100 * z.color * (z.short and min(z.up, z.dn) > 2 * z.body)),
    "CDLHOMINGPIGEON": (2, pigeon), "CDLIDENTICAL3CROWS": (3, same_crows), "CDLINNECK": (2, neck("in")), "CDLONNECK": (2, neck("on")), "CDLTHRUSTING": (2, neck("thrust")),
    "CDLKICKING": (2, kicking(False)), "CDLKICKINGBYLENGTH": (2, kicking(True)), "CDLLADDERBOTTOM": (5, ladder),
    "CDLLONGLEGGEDDOJI": (1, lambda z: 100 * (z.doji and max(z.up, z.dn) > z.body)), "CDLLONGLINE": (1, lambda z: 100 * z.color * (z.long and max(z.up, z.dn) < z.tuft)),
    "CDLMARUBOZU": (1, lambda z: 100 * z.color * (z.long and z.bald and z.shaved)), "CDLMATCHINGLOW": (2, lambda a, z: 100 * (a.color == z.color == -1 and abs(z.c - a.c) <= a.equal)),
    "CDLMATHOLD": (5, mat_hold), "CDLPIERCING": (2, piercing), "CDLRICKSHAWMAN": (1, rickshaw), "CDLRISEFALL3METHODS": (5, three_methods), "CDLSEPARATINGLINES": (2, separating),
    "CDLSHORTLINE": (1, lambda z: 100 * z.color * (z.short and max(z.up, z.dn) < z.tuft)), "CDLSPINNINGTOP": (1, lambda z: 100 * z.color * (z.short and min(z.up, z.dn) > z.body)),
    "CDLSTALLEDPATTERN": (3, stalled), "CDLSTICKSANDWICH": (3, sandwich), "CDLTAKURI": (1, lambda z: 100 * (z.doji and z.bald and z.dn > 2 * z.body)),
    "CDLTASUKIGAP": (3, tasuki), "CDLTRISTAR": (3, tristar), "CDLUNIQUE3RIVER": (3, three_river), "CDLUPSIDEGAP2CROWS": (3, gap_two_crows), "CDLXSIDEGAP3METHODS": (3, gap_methods),
}

REF = {
    "HOUR": lambda d, p: [t.hour for t in d.timestamp], "WEEKDAY": lambda d, p: [t.weekday() for t in d.timestamp],
    "DAYOPEN": lambda d, p: _by_day(d, lambda s: s[0].open), "WEEKOPEN": lambda d, p: _by_day(d, lambda s: s[0].open, True), "DAYRANGE": _day_range,
    "SESSION": _session, "OPENRANGE": _opening, "VWAPBANDS": _vwap_bands,
    "SQZMOM": _squeeze, "STC": _schaff, "QQE": _qqe, "ELDERIMPULSE": _impulse, "PMO": _pmo, "RMI": lambda d, p: strength(cols(d)[3], p["n"], int(p["momentum"])),
    "PFE": _fractal_efficiency, "AMOM": _anchored, "LAGUERRERSI": _laguerre_rsi, "TWIGGS": _twiggs, "FISHER": _fisher, "KSTEXT": _sure_thing, "PSO": _premier, "DOSC": _derivative,
    "CG": _gravity, "CHOPTR": _chop_true, "WOODIESCCI": lambda d, p: tuple(commodity(sum(cols(d)[1:4]) / 3, p[k]) for k in ("n", "turbo")),
    "GANNHILO": _gann, "RANGEFILTER": _range_filter, "HALFTREND": _half_trend, "TRENDMAGIC": _trend_magic, "TTMTREND": _ttm, "CKSP": _kroll, "CPR": _central, "SAREXT": _parabolic,
    "THMA": _triple_hull, "EVWMA": _elastic, "FRAMA": _fractal_average, "SWAK_GAUSS": _gauss, "SWAK_BUTTER": _butter, "SWAK_2PHP": _high_two, "SWAK_HP": _high_one, "SWAK_BP": _band,
    "SSF": lambda d, p: _supersmooth(cols(d)[3], p["timeperiod"], True), "LAGUERRE": lambda d, p: _laguerre((cols(d)[1] + cols(d)[2]) / 2, p["gamma"]) @ np.array([1, 2, 2, 1]) / 6,
    "DECYCLER": lambda d, p: cols(d)[3] - _high_pass(cols(d)[3], p["n"]), "ROOFING": lambda d, p: _supersmooth(_high_pass(cols(d)[3], p["slow"]), p["fast"], False), "CYBERCYCLE": _cyber,
    "HT_DCPERIOD": lambda d, p: _hilbert(cols(d)[3])[4], "HT_DCPHASE": lambda d, p: _phase(cols(d)[3])[0], "HT_PHASOR": lambda d, p: _hilbert(cols(d)[3])[1:3], "HT_SINE": _sines,
    "HT_TRENDMODE": _mode, "ZIGZAG": _zigzag, "RATING": _rating, "HT_TRENDLINE": lambda d, p: _instant(cols(d)[3]), "MAMA": _mama,
    "RVI": lambda d, p: _volatility_index(cols(d)[3], p), "RVIR": lambda d, p: (_volatility_index(cols(d)[1], p) + _volatility_index(cols(d)[2], p)) / 2, "KVO": _klinger, "VZO": _zone,
    "ATRRANK": _atr_rank, "VOLRATIO": _vol_ratio, "HURST": _hurst, "AUTOCORR": _lagged, "ENTROPY": _disorder, "BODY": _body,
    "CDLHIKKAKE": _hikkake(False), "CDLHIKKAKEMOD": _hikkake(True), **{k: candle(*v) for k, v in CANDLES.items()},
}
