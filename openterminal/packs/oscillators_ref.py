"""Second version of the oscillators family, written from the text of the formulas only. Plain loops, no shared code with the first one."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

NAN = math.nan
PI = math.pi


# ---------------------------------------------------------------- tools

def cols(d):
    return tuple(d[c].to_numpy(dtype=float).copy() for c in ("open", "high", "low", "close", "volume"))


def lag(x, k=1):
    out = np.full(len(x), NAN)
    if k < len(x):
        out[k:] = x[:len(x) - k]
    return out


def ratio(a, b, other=NAN):
    out = np.full(len(a), NAN)
    for i, (u, v) in enumerate(zip(a, b, strict=True)):
        if u == u and v == v:
            out[i] = u / v if v != 0 else other
    return out


def windows(x, n, fn):
    """fn on each full window, oldest value first."""
    n, out, known = max(1, int(n)), np.full(len(x), NAN), 0
    for i, v in enumerate(x):
        known = known + 1 if v == v else 0
        if known >= n:
            out[i] = fn(x[i - n + 1:i + 1])
    return out


def sma(x, n):
    return windows(x, n, lambda w: float(w.sum()) / len(w))


def total(x, n):
    return windows(x, n, lambda w: float(w.sum()))


def top(x, n):
    return windows(x, n, lambda w: float(w.max()))


def low_of(x, n):
    return windows(x, n, lambda w: float(w.min()))


def spread(w):
    m = float(w.sum()) / len(w)
    return math.sqrt(float(((w - m) ** 2).sum()) / len(w))


def dev(x, n):
    return windows(x, n, lambda w: 0.0 if (w == w[0]).all() else spread(w))


def recursive(x, n, a):
    out, seen, y = np.full(len(x), NAN), [], None
    for i, v in enumerate(x):
        if v != v:
            continue
        if y is None:
            seen.append(v)
            if len(seen) == n:
                y = out[i] = sum(seen) / n
        else:
            y = out[i] = y + a * (v - y)
    return out


def ema(x, n):
    return recursive(x, max(1, int(n)), 2 / (max(1, int(n)) + 1))


def wilder(x, n):
    return recursive(x, max(1, int(n)), 1 / max(1, int(n)))


def wma(x, n):
    w = np.arange(1, int(n) + 1)
    return windows(x, n, lambda v: float((v * w).sum()) / w.sum())


def pos(x):
    return np.array([v if v != v else max(v, 0.0) for v in x])


def share(u, d):
    """100 u / (u + d), 50 when nothing moved."""
    return ratio(100 * u, u + d, 50.0)


def rsi(x, n):
    d = x - lag(x)
    return share(wilder(pos(d), n), wilder(pos(-d), n))


def simple_rsi(x, n):
    d = x - lag(x)
    return share(total(pos(d), n), total(pos(-d), n))


def stoch(x, h, low, n):
    a, b = low_of(low, n), top(h, n)
    return ratio(100 * (x - a), b - a, 50.0)


def middle(h, low, n):
    return (top(h, n) + low_of(low, n)) / 2


def true_range(d):
    _, h, low, c, _ = cols(d)
    p = lag(c)
    return np.array([NAN if q != q else max(a, q) - min(b, q) for a, b, q in zip(h, low, p, strict=True)])


def cross(a, b):
    out = np.zeros(len(a))
    b = np.full(len(a), float(b)) if np.isscalar(b) else b
    for i in range(1, len(a)):
        old, now = (0.0 if abs(a[j] - b[j]) <= 1e-9 * abs(b[j]) else a[j] - b[j] for j in (i - 1, i))
        if now > 0 >= old:
            out[i] = 1
        elif now < 0 <= old:
            out[i] = -1
    return out


def only(x, side):
    return np.where(x == side, float(side), 0.0)


def either(up, down):
    return np.where(up, 1.0, np.where(down, -1.0, 0.0))


def slope(w):
    n = len(w)
    t = np.arange(n) - (n - 1) / 2
    return float((t * w).sum()) / float((t * t).sum()) if n > 1 else 0.0


def end_of_line(w):
    return float(w.sum()) / len(w) + slope(w) * (len(w) - 1) / 2


def pearson(x, y):
    if (x == x[0]).all() or (y == y[0]).all():
        return None
    a, b = x - x.sum() / len(x), y - y.sum() / len(y)
    q = float((a * a).sum()) * float((b * b).sum())
    return float((a * b).sum()) / math.sqrt(q) if q > 0 else None


def up_down(d):
    """DI+, DI- before smoothing."""
    _, h, low, _, _ = cols(d)
    a, b = h - lag(h), lag(low) - low
    p, m = np.where((a > b) & (a > 0), a, 0.0), np.where((b > a) & (b > 0), b, 0.0)
    p[0] = m[0] = NAN
    return p, m


def directional(d, n):
    p, m = up_down(d)
    t = wilder(true_range(d), n)
    return ratio(100 * wilder(p, n), t, 0.0), ratio(100 * wilder(m, n), t, 0.0)


# ---------------------------------------------------------------- filters

def start_of(x):
    for i, v in enumerate(x):
        if v == v:
            return i
    return len(x)


def smoother(x, p):
    a = math.exp(-1.414 * PI / p)
    c2, c3 = 2 * a * math.cos(1.414 * PI / p), -a * a
    y, s = x.copy(), start_of(x)
    for i in range(s + 2, len(x)):
        y[i] = (1 - c2 - c3) * (x[i] + x[i - 1]) / 2 + c2 * y[i - 1] + c3 * y[i - 2]
    return y


def second_order(x, k, b1, b2):
    y, s = np.full(len(x), NAN), start_of(x)
    y[s:s + 2] = 0
    for i in range(s + 2, len(x)):
        y[i] = k * (x[i] - 2 * x[i - 1] + x[i - 2]) + b1 * y[i - 1] + b2 * y[i - 2]
    return y


def alpha(turn):
    return (math.cos(turn) + math.sin(turn) - 1) / math.cos(turn)


def highpass(x, p):
    a = alpha(.707 * 2 * PI / p)
    return second_order(x, (1 - a / 2) ** 2, 2 * (1 - a), -(1 - a) ** 2)


def highpass_new(x, p):
    a = math.exp(-1.414 * PI / p)
    c2, c3 = 2 * a * math.cos(1.414 * PI / p), -a * a
    return second_order(x, (1 + c2 - c3) / 4, c2, c3)


def band(n, width):
    n, width = max(5, n), min(max(width, .01), .9)
    f, g = math.cos(2 * PI / n), 1 / math.cos(2 * PI * width / n)
    return f, g - math.sqrt(g * g - 1)


def bandpass(x, n, width):
    f, s = band(n, width)
    y, k = np.full(len(x), NAN), start_of(x)
    y[k:k + 2] = 0
    for i in range(k + 2, len(x)):
        y[i] = .5 * (1 - s) * (x[i] - x[i - 2]) + f * (1 + s) * y[i - 1] - s * y[i - 2]
    return y


def gain(x):
    out, peak = np.full(len(x), NAN), 0.0
    for i, v in enumerate(x):
        if v == v:
            peak = max(.991 * peak, abs(v))
            out[i] = v / peak if peak > 0 else 0.0
    return out


def fisher(x):
    return np.array([v if v != v else .5 * math.log((1 + v) / (1 - v)) for v in x])


def bounded(x, a, b):
    return np.array([v if v != v else min(max(v, a), b) for v in x])


def rms(x, n):
    return np.sqrt(sma(x * x, n))


def filtered(c):
    return smoother(highpass(c, 48), 10)


def cycle(c):
    """Dominant period of the autocorrelation periodogram."""
    f, out = filtered(c), np.full(len(c), NAN)
    lags, periods = np.arange(3, 49), np.arange(10, 49)
    cosine, sine = (np.array([[g(2 * PI * k / p) for k in lags] for p in periods]) for g in (math.cos, math.sin))
    power, peak, last = np.zeros(len(periods)), 0.0, NAN
    for i in range(50, len(c)):
        now = f[i - 2:i + 1][::-1]
        r = np.zeros(len(lags))
        na = now - now.sum() / 3
        qa = float((na * na).sum())
        for j, k in enumerate(lags):
            old = f[i - k - 2:i - k + 1][::-1]
            b = old - old.sum() / 3
            q = qa * float((b * b).sum())
            if q > 0:
                r[j] = float((na * b).sum()) / math.sqrt(q)
        s = (cosine @ r) ** 2 + (sine @ r) ** 2
        power = .2 * s * s + .8 * power
        peak = max(.995 * peak, float(power.max()))
        good = power >= .5 * peak
        if peak > 0 and good.any():
            last = float((periods * power)[good].sum() / power[good].sum())
        out[i] = last
    return out


# ---------------------------------------------------------------- RSI, stochastic and relatives

def _dss(d, p):
    _, h, low, c, _ = cols(d)
    x = ema(stoch(c, h, low, p["n"]), p["smooth"])
    return ema(stoch(x, x, x, p["n"]), p["smooth"])


def _projection(d, p):
    _, h, low, c, _ = cols(d)
    n = int(p["n"])
    back = np.arange(n - 1, -1, -1)
    up = windows(h, n, lambda w: float((w + back * slope(w)).max()))
    dn = windows(low, n, lambda w: float((w + back * slope(w)).min()))
    x = ratio(100 * (c - dn), up - dn, 50.0)
    return x, ema(x, p["smooth"])


def _inertia(d, p):
    c = cols(d)[3]
    s, q = dev(c, p["vol"]), lag(c)
    bad = np.isnan(s) | np.isnan(q)
    u, v = np.where(bad, NAN, np.where(c > q, s, 0.0)), np.where(bad, NAN, np.where(c < q, s, 0.0))
    return windows(share(wilder(u, p["smooth"]), wilder(v, p["smooth"])), p["n"], end_of_line)


def _dymi(d, p):
    c = cols(d)[3]
    s = dev(c, 5)
    v, out = ratio(s, sma(s, 10)), np.full(len(c), NAN)
    for i in range(len(c)):
        if v[i] != v[i]:
            continue
        m = p["longest"] if v[i] == 0 else min(max(int(round(p["n"] / v[i], 9)), p["shortest"]), p["longest"])
        if i >= m:
            g = [c[j] - c[j - 1] for j in range(i - m + 1, i + 1)]
            u, w = sum(x for x in g if x > 0), -sum(x for x in g if x < 0)
            out[i] = 100 * u / (u + w) if u + w else 50
    return out


def _tdi(d, p):
    r = rsi(cols(d)[3], p["n"])
    b, s = sma(r, p["band"]), 1.6185 * dev(r, p["band"])
    return sma(r, p["price"]), sma(r, p["signal"]), b, b + s, b - s


def _ttf(d, p):
    _, h, low, _, _ = cols(d)
    n = p["n"]
    a, b = top(h, n), low_of(low, n)
    buy, sell = a - lag(b, n), lag(a, n) - b
    return ratio(100 * (buy - sell), .5 * (buy + sell))


def change(c, n=1):
    return 100 * (ratio(c, lag(c, n)) - 1)


def _tcf(d, p):
    x = change(cols(d)[3])
    a, b = pos(x), pos(-x)
    ca, cb = np.zeros(len(x)), np.zeros(len(x))
    for i in range(1, len(x)):
        ca[i] = ca[i - 1] + a[i] if a[i] > 0 else 0
        cb[i] = cb[i - 1] + b[i] if b[i] > 0 else 0
    return total(a - cb, p["n"]), total(b - ca, p["n"])


def _trend_detect(d, p):
    m, n = change(cols(d)[3], p["n"]), p["n"]
    s = total(m, n)
    return np.abs(s) - (total(np.abs(m), 2 * n) - total(np.abs(m), n)), s


def _blau(d, p):
    _, h, low, _, _ = cols(d)
    x = pos(h - lag(h)) - pos(lag(low) - low)

    def smooth(v):
        return ema(ema(ema(v, p["first"]), p["second"]), p["third"])
    return ratio(100 * smooth(x), smooth(np.abs(x)), 0.0)


def four(x):
    return (x + 2 * lag(x) + 2 * lag(x, 2) + lag(x, 3)) / 6


def _zones(d, p):
    r, q = rsi(cols(d)[3], p["n"]), min(max(p["share"], 0), 50) / 100

    def quantile(level):
        def fn(w):
            s, x = sorted(w), (len(w) - 1) * level
            k = min(int(x), len(s) - 1)
            return s[k] + (x - k) * (s[min(k + 1, len(s) - 1)] - s[k])
        return windows(r, p["window"], fn)
    return r, quantile(1 - q), quantile(q)


def _rsi_bands(d, p):
    c, n = cols(d)[3], max(2, p["n"])
    u, v = wilder(pos(c - lag(c)), n), wilder(pos(lag(c) - c), n)

    def price(k):
        k = min(max(k, 1), 99)
        x = (n - 1) * (v * k / (100 - k) - u)
        return np.where(x >= 0, c + x, c + x * (100 - k) / k)
    return price(p["high"]), price(50), price(p["low"])


def _pop(d, p):
    _, h, low, c, _ = cols(d)
    k = sma(stoch(c, h, low, p["n"]), p["smooth"])
    return only(cross(k, p["level"]), 1) + only(cross(k, 100 - p["level"]), -1)


def sign_of(c):
    return np.sign(c - lag(c))


def _pzo(d, p):
    c = cols(d)[3]
    x = c.copy()
    x[0] = NAN
    return ratio(100 * ema(sign_of(c) * c, p["n"]), ema(x, p["n"]))


def _absolute(d, p):
    x = change(cols(d)[3])
    return tuple(ema(ema(pos(s * x), p["n"]), p["smooth"]) for s in (1, -1))


def _mean_back(d, p):
    def fn(w):
        s = sorted(w)
        k = len(s) // 2
        m = s[k] if len(s) % 2 else (s[k - 1] + s[k]) / 2
        a, b = w[:-1], w[1:]
        return 100 * int((((a > m) & (a > b)) | ((a < m) & (a < b))).sum()) / (len(w) - 1)
    return windows(cols(d)[3], p["n"], fn)


def _demarker(d, p):
    _, h, low, _, _ = cols(d)
    a, b = total(pos(h - lag(h)), p["n"]), total(pos(lag(low) - low), p["n"])
    return ratio(a, a + b, .5)


# ---------------------------------------------------------------- DeMark counts

def _count(combo):
    def fn(d, p):
        _, h, low, c, _ = cols(d)
        m = len(c)
        shown, side = {1: np.zeros(m), -1: np.zeros(m)}, np.zeros(m)
        run, box = {1: 0, -1: 0}, {1: None, -1: None}  # box: closes of the counted bars

        def test(s, i):
            closes = box[s]
            if i < 2:
                return
            if s == 1:
                ok = c[i] <= low[i - 2]
            else:
                ok = c[i] >= h[i - 2]
            if ok and combo:
                ok = (low[i] < low[i - 1] and c[i] < c[i - 1]) if s == 1 else (h[i] > h[i - 1] and c[i] > c[i - 1])
                ok = ok and (not closes or s * (closes[-1] - c[i]) > 0)
            if ok and not combo and len(closes) == 12:
                ok = low[i] <= closes[7] if s == 1 else h[i] >= closes[7]
            if ok:
                closes.append(c[i])

        for i in range(m):
            fresh = None
            for s in (1, -1):
                run[s] = run[s] + 1 if i >= 4 and s * (c[i - 4] - c[i]) > 0 else 0
                if run[s] == 9:
                    box[-s] = None
                    if box[s] is None:
                        box[s], fresh = [], s
            for s in (1, -1):
                if box[s] is None:
                    continue
                for j in range(i - 8, i + 1) if combo and fresh == s else (i,):
                    test(s, j)
                shown[s][i] = len(box[s])
                if len(box[s]) == 13:
                    side[i], box[s] = s, None
        return shown[1], shown[-1], side
    return fn


# ---------------------------------------------------------------- CCI, Fisher, Kase, momentum

def cci(d, n):
    _, h, low, c, _ = cols(d)

    def fn(w):
        m = float(w.sum()) / len(w)
        q = .015 * float(np.abs(w - m).sum()) / len(w)
        return (w[-1] - m) / q if q > 1e-13 * abs(m) else 0.0
    return windows((h + low + c) / 3, n, fn)


def squash(x, n):
    return np.tanh(wma(.1 * (x - 50), n))


def money_index(d, n):
    _, h, low, c, v = cols(d)
    t = (h + low + c) / 3
    s = sign_of(t)
    a = np.where(np.isnan(s), NAN, np.where(s > 0, t * v, 0))
    b = np.where(np.isnan(s), NAN, np.where(s < 0, t * v, 0))
    return share(total(a, n), total(b, n))


def _stoch_fish(d, p):
    _, h, low, c, _ = cols(d)
    return squash(stoch(c, h, low, p["n"]), p["smooth"])


def kase(d, p):
    _, h, low, c, _ = cols(d)
    r = np.log(ratio(c, lag(c)))
    v, m = sma(dev(r, 9), 30), len(c)
    lh, ll = np.log(h), np.log(low)
    ks, x = np.arange(int(p["fast"]), int(p["slow"]) + 1), np.full(m, NAN)
    root = np.sqrt(ks)
    for i in range(int(p["slow"]), m):
        if v[i] > 0:
            x[i] = ((lh[i] - ll[i - ks]) / root).max() / v[i] - ((lh[i - ks] - ll[i]) / root).max() / v[i]
    return sma(x, 3)


def _kcd(d, p):
    k = kase(d, p)
    return k - sma(k, p["signal"])


def _gains(d, p):
    def fn(w):
        a, b = [x for x in w if x > 0], [-x for x in w if x < 0]
        return (sum(a) / len(a)) / (sum(b) / len(b)) if a and b else NAN
    return windows(change(cols(d)[3]), p["n"], fn)


def _accel(d, p):
    m = change(cols(d)[3], p["n"])
    return m - lag(m, p["lag"])


def _clenow(d, p):
    n = p["n"]
    t = np.arange(n, dtype=float)

    def fn(w):
        r = pearson(w, t)
        return NAN if r is None else 100 * (math.exp(min(max(slope(w) * p["year"], -20), 20)) - 1) * r * r
    return windows(np.log(cols(d)[3]), n, fn)


def _skip(d, p):
    c = cols(d)[3]
    return 100 * (ratio(lag(c, p["skip"]), lag(c, max(p["n"], p["skip"] + 1))) - 1)


def _mom_atr(d, p):
    c = cols(d)[3]
    return ratio(c - lag(c, p["n"]), wilder(true_range(d), p["n"]))


def _special(d, p):
    c = cols(d)[3]
    table = ((1, 10, 10), (2, 15, 10), (3, 20, 10), (4, 30, 15), (1, 40, 50), (2, 65, 65), (3, 75, 75), (4, 100, 100), (1, 195, 130), (2, 265, 130), (3, 390, 130), (4, 530, 195))
    x = sum(w * sma(change(c, k), m) for w, k, m in table)
    return x, sma(x, 100)


def dust(x, d):
    """0 for a price difference under 1e-9 of the close."""
    return np.array([0.0 if abs(v) <= 1e-9 * abs(c) else v for v, c in zip(x, cols(d)[3], strict=True)])


def awesome(d):
    _, h, low, _, _ = cols(d)
    return sma((h + low) / 2, 5) - sma((h + low) / 2, 34)


def _saucer(d, p):
    a = awesome(d)
    b, now, old = dust(lag(a), d), dust(a - lag(a), d), dust(lag(a) - lag(a, 2), d)
    return either((b > 0) & (old < 0) & (now > 0), (b < 0) & (old > 0) & (now < 0))


def _trix(d, p):
    e = ema(ema(ema(cols(d)[3], p["n"]), p["n"]), p["n"])
    x = change(e)
    s = ema(x, p["signal"])
    return x, s, x - s


def _failure(d, p):
    r = np.array([round(float(v), 8) for v in rsi(cols(d)[3], p["n"])])
    out = np.zeros(len(r))
    for s, x, level in ((1, r, min(p["low"], 50)), (-1, 100 - r, 100 - max(p["high"], 50))):
        is_open, peak, pulled = False, None, False
        for i, v in enumerate(x):
            if v != v:
                continue
            if v < level:
                is_open, peak, pulled = True, None, False
            elif is_open:
                if peak is None:
                    peak = v
                elif v < peak:
                    pulled = True
                elif v > peak:
                    if pulled:
                        out[i], is_open = out[i] + s, False
                    else:
                        peak = v
    return out


def _connors(d, p):
    c = cols(d)[3]
    m, r = dust(c - sma(c, p["trend"]), d), rsi(c, p["n"]).round(8)
    s = either((m > 0) & (r < p["low"]), (m < 0) & (r > p["high"]))
    old = np.concatenate([[0.0], s[:-1]])
    return np.where(s != old, s, 0.0)


def _rsi_exit(d, p):
    r = rsi(cols(d)[3], p["n"])
    return only(cross(r, p["low"]), 1) + only(cross(r, p["high"]), -1)


def _cci_exit(d, p):
    r = cci(d, p["n"]).round(8)
    return only(cross(r, -p["level"]), 1) + only(cross(r, p["level"]), -1)


def _stoch_cross(d, p):
    _, h, low, c, _ = cols(d)
    k = sma(stoch(c, h, low, p["n"]), p["smooth"])
    x, q = cross(k.round(8), sma(k, p["signal"]).round(8)), lag(k).round(8)
    return either((x > 0) & (q < p["zone"]), (x < 0) & (q > 100 - p["zone"]))


def macd(d, p):
    c = cols(d)[3]
    return ema(c, p["fast"]) - ema(c, p["slow"])


def _macd_cross(d, p):
    m = macd(d, p)
    return cross(m, ema(m, p["signal"]))


def _macd_turn(d, p):
    m = macd(d, p)
    x = m - ema(m, p["signal"])
    a, b = lag(x), lag(x, 2)
    return either((x < 0) & (x > a) & (a <= b), (x > 0) & (x < a) & (a >= b))


# ---------------------------------------------------------------- Ichimoku, ADX, Aroon

def cloud(d, p):
    _, h, low, _, _ = cols(d)
    return (middle(h, low, p["conversion"]) + middle(h, low, p["base"])) / 2, middle(h, low, p["span"])


def _thick(d, p):
    a, b = (lag(x, p["base"]) for x in cloud(d, p))
    return 100 * np.abs(a - b) / cols(d)[3]


def _tk(d, p):
    _, h, low, _, _ = cols(d)
    return cross(middle(h, low, p["conversion"]), middle(h, low, p["base"]))


def _chikou(d, p):
    _, h, low, c, _ = cols(d)
    return either(c > lag(h, p["base"]), c < lag(low, p["base"]))


def _kumo(d, p):
    a, b = (lag(x, p["base"]) for x in cloud(d, p))
    c = cols(d)[3]
    return only(cross(c, np.maximum(a, b)), 1) + only(cross(c, np.minimum(a, b)), -1)


def _kijun(d, p):
    _, h, low, c, _ = cols(d)
    return ratio(c - middle(h, low, p["base"]), wilder(true_range(d), p["n"]))


def _adx_turn(d, p):
    a, b = directional(d, p["n"])
    x = wilder(ratio(100 * np.abs(a - b), a + b, 0.0), p["n"])
    u, v = lag(x), lag(x, 2)
    go = (x > u) & (u <= v)
    return either(go & (a > b), go & (a < b))


def _aroon(d, p):
    _, h, low, _, _ = cols(d)
    n = p["n"]
    up = windows(h, n + 1, lambda w: n - int(np.argmax(w[::-1])))
    dn = windows(low, n + 1, lambda w: n - int(np.argmin(w[::-1])))
    return cross(up, dn)


# ---------------------------------------------------------------- other oscillators

def _brown(d, p):
    c = cols(d)[3]
    r = rsi(c, p["n"])
    x = r - lag(r, p["momentum"]) + sma(rsi(c, 3), 3)
    return x, sma(x, p["fast"]), sma(x, p["slow"])


def _impulse(d, p):
    _, h, low, c, _ = cols(d)
    n = p["n"]
    a, b, e = wilder(h, n), wilder(low, n), ema((h + low + c) / 3, n)
    m = 2 * e - ema(e, n)
    x = np.full(len(c), NAN)
    for i in range(len(c)):
        if m[i] == m[i] and a[i] == a[i]:
            x[i] = 100 * ((m[i] - a[i]) if m[i] > a[i] else (m[i] - b[i]) if m[i] < b[i] else 0) / c[i]
    s = sma(x, p["signal"])
    return x, s, x - s


def _rei(d, p):
    _, h, low, c, _ = cols(d)
    x, y = np.full(len(c), NAN), np.full(len(c), NAN)
    for i in range(8, len(c)):
        a, b = h[i] - h[i - 2], low[i] - low[i - 2]
        weak = h[i - 2] < min(c[i - 7], c[i - 8]) and h[i] < min(h[i - 5], h[i - 6])
        strong = low[i - 2] > max(c[i - 7], c[i - 8]) and low[i] > max(low[i - 5], low[i - 6])
        x[i], y[i] = 0 if weak or strong else a + b, abs(a) + abs(b)
    return ratio(100 * total(x, p["n"]), total(y, p["n"]), 0.0)


def _rainbow(d, p):
    c = cols(d)[3]
    r, x = [], c
    for _ in range(10):
        x = (x + lag(x)) / 2
        r.append(x)
    e = top(c, p["n"]) - low_of(c, p["n"])
    return ratio(100 * (c - sum(r) / 10), e), ratio(100 * (np.max(r, axis=0) - np.min(r, axis=0)), e)


def _raschke(d, p):
    c = cols(d)[3]
    x = 100 * (sma(c, p["fast"]) - sma(c, p["slow"])) / c
    return x, sma(x, p["signal"])


def _vote(d, p):
    c = cols(d)[3]
    out = np.zeros(len(c))
    for k in range(int(p["first"]), int(p["last"]) + 1):
        old = lag(c, k)
        out += np.where(np.isnan(old), NAN, np.where(c >= old, 1.0, -1.0))
    return out


def _stmacd(d, p):
    _, h, low, _, _ = cols(d)
    x = ratio(100 * macd(d, p), top(h, p["n"]) - low_of(low, p["n"]), 0.0)
    return x, ema(x, p["signal"])


def _slow_rsi(d, p):
    c = cols(d)[3]
    x = c - ema(c, p["smooth"])
    return share(wilder(pos(x), p["n"]), wilder(pos(-x), p["n"]))


def _bw(d, p):
    a = awesome(d)
    b = a - sma(a, 5)
    x, y = dust(a - lag(a), d), dust(b - lag(b), d)
    return either((x > 0) & (y > 0), (x < 0) & (y < 0))


# ---------------------------------------------------------------- Ehlers

def _flex(tilted):
    def fn(d, p):
        n = int(p["n"])
        f, out, ms = smoother(cols(d)[3], n / 2), np.full(len(d), NAN), None
        for i in range(n, len(f)):
            g = (f[i - n] - f[i]) / n if tilted else 0.0
            x = sum(f[i] + k * g - f[i - k] for k in range(1, n + 1)) / n
            ms = x * x if ms is None else .04 * x * x + .96 * ms
            out[i] = x / math.sqrt(ms) if ms > 0 else 0.0
        return out
    return fn


def centred(x, n):
    return share_signed(*(total(pos(s * (x - lag(x))), n) for s in (1, -1)))


def share_signed(u, v):
    return share(u, v) / 50 - 1


def _rocket(d, p):
    c = cols(d)[3]
    f = smoother(c - lag(c, p["n"] - 1), p["smooth"])
    return fisher(bounded(centred(f, p["n"]), -.999, .999))


def _even(d, p):
    c, w = cols(d)[3], 2 * PI / max(5, p["n"])
    a, x = (1 - math.sin(w)) / math.cos(w), np.zeros(len(d))
    for i in range(1, len(c)):
        x[i] = .5 * (1 + a) * (c[i] - c[i - 1]) + a * x[i - 1]
    f = smoother(x, p["smooth"])
    return ratio(sma(f, 3), rms(f, 3), 0.0)


def _corr_cycle(d, p):
    c, n = cols(d)[3], max(4, int(p["n"]))
    j = np.arange(n)
    one, two = np.cos(2 * PI * j / n), -np.sin(2 * PI * j / n)
    out, old = np.full((4, len(c)), NAN), None
    for i in range(n - 1, len(c)):
        w = c[i - n + 1:i + 1][::-1]
        a, b = round(pearson(w, one) or 0.0, 9), round(pearson(w, two) or 0.0, 9)
        if b:
            t = round(90 + math.degrees(math.atan(a / b)) - (180 if b > 0 else 0), 8)
        else:
            t = old if old is not None else 0.0
        if old is not None and old - t < 270 and t < old:
            t = old
        state = 0 if old is None or abs(t - old) >= 9 else 1 if t >= 0 else -1
        out[:, i] = a, b, t, state
        old = t
    return tuple(out)


def _voss(d, p):
    c = cols(d)[3]
    f, m = bandpass(c, p["n"], p["width"]), 3 * int(p["predict"])
    x = np.zeros(len(c))
    for i in range(len(c)):
        x[i] = (3 + m) / 2 * f[i] - sum((k + 1) / m * x[i - m + k] for k in range(m) if i - m + k >= 0)
    return 100 * x / c, 100 * f / c


def adaptive(half, fn):
    def run(d, p):
        c = cols(d)[3]
        f, dc, out = filtered(c), cycle(c), np.full(len(d), NAN)
        for i in range(len(c)):
            if dc[i] == dc[i]:
                out[i] = fn(f, i, int((dc[i] / 2 if half else dc[i]) + 1e-6))
        return smoother(out, 10)
    return run


def _own_rsi(f, i, m):
    g = np.diff(f[i - m:i + 1])
    u, v = float(g[g > 0].sum()), float(-g[g < 0].sum())
    return 100 * u / (u + v) if u + v > 0 else 50.0


def _own_stoch(f, i, m):
    w = f[i - m + 1:i + 1]
    a, b = w.min(), w.max()
    return 100 * (f[i] - a) / (b - a) if b > a else 50.0


def _own_cci(f, i, m):
    w = f[i - m + 1:i + 1]
    s = spread(w)
    return (f[i] - w.sum() / m) / (.015 * s) if s > 0 else 0.0


def _decycler(d, p):
    c = cols(d)[3]
    return tuple(100 * g * highpass(c - highpass(c, k), k / 2) / c for k, g in ((p["fast"], 1.2), (p["slow"], 1)))


def hann(n):
    return np.array([1 - math.cos(2 * PI * k / (n + 1)) for k in range(1, n + 1)])


def _hann_rsi(d, p):
    c, n = cols(d)[3], int(p["n"])
    w = hann(n)[::-1]

    def fn(g):
        u, v = float((w * np.maximum(g, 0)).sum()), float((w * np.maximum(-g, 0)).sum())
        return (u - v) / (u + v) if u + v > 0 else 0.0
    return windows(c - lag(c), n, fn)


def _hann_dm(d, p):
    n = int(p["n"])
    a, b = up_down(d)
    w = hann(n)[::-1]
    return 100 * windows(wilder(a - b, n), n, lambda x: float((w * x).sum()) / float(w.sum())) / cols(d)[3]


def _passband(d, p):
    c = cols(d)[3]
    a, b, x = 5 / max(6, p["fast"]), 5 / max(6, p["slow"]), np.zeros(len(d))
    for i in range(2, len(c)):
        x[i] = (a - b) * c[i] + (b * (1 - a) - a * (1 - b)) * c[i - 1] + (2 - a - b) * x[i - 1] - (1 - a) * (1 - b) * x[i - 2]
    r = 100 * rms(x, p["window"]) / c
    return 100 * x / c, r, -r


def lead(x, a):
    y, s = np.full(len(x), NAN), start_of(x)
    y[s] = 0
    for i in range(s + 1, len(x)):
        y[i] = (1 + a / 2) * (x[i] - x[i - 1]) + (1 - a) * y[i - 1]
    return y


def _trigger(d, p):
    n, w = max(6, p["n"]), min(max(p["width"], .01), .9)
    x = gain(bandpass(lead(cols(d)[3], alpha(2 * PI * .25 * w / n)), n, w))
    return x, lead(x, alpha(2 * PI * 1.5 * w / n))


def weighted(s):
    return (4 * s + 3 * lag(s) + 2 * lag(s, 2) + lag(s, 3)) / 10


def gravity(d, n):
    _, h, low, _, _ = cols(d)
    n = int(n)
    k = np.arange(n, 0, -1)
    g = windows((h + low) / 2, n, lambda w: (n + 1) / 2 - float((k * w).sum()) / float(w.sum()))
    return weighted(ratio(g - low_of(g, n), top(g, n) - low_of(g, n), 0.0))


def _cg(d, p):
    x = 2 * (gravity(d, p["n"]) - .5)
    return x, .96 * (lag(x) + .02)


def _cg_fisher(d, p):
    x = fisher(1.98 * (gravity(d, p["n"]) - .5))
    return x, lag(x)


def _cyber(d, p):
    _, h, low, _, _ = cols(d)
    a = p["alpha"]
    y = second_order(four((h + low) / 2), (1 - a / 2) ** 2, 2 * (1 - a), -(1 - a) ** 2)
    x = 2 * (weighted(ratio(y - low_of(y, p["n"]), top(y, p["n"]) - low_of(y, p["n"]), 0.0)) - .5)
    return x, .96 * (lag(x) + .02)


def _universal(d, p):
    c = cols(d)[3]
    return gain(smoother((c - lag(c, 2)) / 2, p["n"]))


def _truncated(d, p):
    c, m = cols(d)[3], int(p["bars"])
    f, s = band(p["n"], p["width"])
    out = np.full(len(c), NAN)
    for i in range(m + 1, len(c)):
        y1 = y2 = 0.0
        for j in range(i - m + 1, i + 1):
            y1, y2 = .5 * (1 - s) * (c[j] - c[j - 2]) + f * (1 + s) * y1 - s * y2, y1
        out[i] = 100 * y1 / c[i]
    return out, 100 * bandpass(c, p["n"], p["width"]) / c


def _synthetic(d, p):
    _, h, low, c, _ = cols(d)
    x, dc, out, a, b = (h + low) / 2, cycle(c), np.full(len(d), NAN), None, None
    for i in range(len(c)):
        if dc[i] != dc[i]:
            continue
        if a is None:
            a = b = x[i]
        else:
            a += 2 / (dc[i] / 4 + 1) * (x[i] - a)
            b += 2 / (dc[i] / 2 + 1) * (x[i] - b)
        out[i] = 100 * (a - b) / x[i]
    return out


def _dual(d, p):
    fast, slow = p["fast"], p["slow"]
    x = gain(smoother(highpass(cols(d)[3], slow), fast))
    q = gain(x - lag(x))
    out, last = np.full(len(d), NAN), (fast + slow) / 2
    for i in range(2, len(x)):
        w = q[i] * (x[i] - x[i - 1]) - x[i] * (q[i] - q[i - 1])
        if w > 0:
            last = min(max(2 * PI * (x[i] ** 2 + q[i] ** 2) / w, fast), slow)
        out[i] = last
    return bounded(smoother(out, fast), fast, slow)


def _onset(d, p):
    x = gain(smoother(highpass(cols(d)[3], p["slow"]), p["fast"]))
    return tuple((x + k) / (k * x + 1) for k in (.85, .4))


def _mesa(d, p):
    f = filtered(cols(d)[3])
    return smoother(stoch(f, f, f, p["n"]), 10)


def _scaled(d, p):
    c, n = cols(d)[3], p["n"]
    f = smoother(c - lag(c, 2), n / 2)
    x = ratio(f, rms(f, n), 0.0)
    out, last = np.full(len(c), NAN), NAN
    for i, v in enumerate(x):
        if v == v:
            if abs(v) < 2:
                last = .5 * math.log((1 + v / 2) / (1 - v / 2))
            out[i] = last
    return out


def _elegant(d, p):
    c = cols(d)[3]
    x = c - lag(c, 2)
    return smoother(np.tanh(ratio(x, rms(x, p["window"]), 0.0)), p["n"])


def _cybernetic(d, p):
    f = smoother(highpass_new(cols(d)[3], p["slow"]), p["fast"])
    return ratio(f, rms(f, p["window"]), 0.0)


def _precision(d, p):
    c = cols(d)[3]
    x = highpass_new(c, p["slow"]) - highpass_new(c, p["fast"])
    return 100 * x / c, 100 * p["fast"] / (2 * PI) * (x - lag(x)) / c


def _median(d, p):
    c = cols(d)[3]
    m, a, r = windows(c, 5, lambda w: sorted(w)[2]), alpha(2 * PI / max(5, p["fast"])), np.full(len(c), NAN)
    for i in range(4, len(c)):
        r[i] = m[i] if i == 4 else r[i - 1] + a * (m[i] - r[i - 1])
    return 100 * highpass(r, p["slow"]) / c


# ---------------------------------------------------------------- volume

def running(steps):
    out, s = np.zeros(len(steps)), 0.0
    for i, v in enumerate(steps):
        s += v if v == v and i else 0.0
        out[i] = s
    return out


def obv(d):
    c, v = cols(d)[3:]
    return running(sign_of(c) * v)


def _tvi(d, p):
    c, v = cols(d)[3:]
    x, side, steps = change(c), 0, np.zeros(len(c))
    for i in range(1, len(c)):
        side = 1 if x[i] > p["tick"] else -1 if x[i] < -p["tick"] else side
        steps[i] = side * v[i]
    return running(steps)


def _fve(d, p):
    _, h, low, c, v = cols(d)
    t = (h + low + c) / 3
    m, k = c - (h + low) / 2 + t - lag(t), p["cutoff"] / 100 * c
    f = np.where(np.isnan(m), NAN, either(m > k, m < -k))
    return ratio(100 * total(f * v, p["n"]), total(v, p["n"]), 0.0)


def _vfi(d, p):
    _, h, low, c, v = cols(d)
    t = (h + low + c) / 3
    k, usual = p["cutoff"] * dev(np.log(ratio(t, lag(t))), 30) * c, lag(sma(v, p["n"]))
    x = np.full(len(c), NAN)
    for i in range(1, len(c)):
        if k[i] == k[i] and usual[i] == usual[i]:
            q, m = min(v[i], p["cap"] * usual[i]), t[i] - t[i - 1]
            x[i] = q if m > k[i] else -q if m < -k[i] else 0
    return ema(ratio(total(x, p["n"]), usual), p["smooth"])


def _demand(d, p):
    _, h, low, c, v = cols(d)
    x, n = h + low + 2 * c, p["usual"]
    e, w = sma(top(h, 2) - low_of(low, 2), n), ratio(v, sma(v, n), 0.0)
    buy, sell = np.full(len(c), NAN), np.full(len(c), NAN)
    for i in range(1, len(c)):
        if e[i] != e[i] or w[i] != w[i]:
            continue
        k = min(50, .375 * (x[i] + x[i - 1]) / e[i] * abs(x[i] - x[i - 1]) / min(x[i], x[i - 1])) if e[i] else 0
        less = w[i] * math.exp(-k)
        buy[i], sell[i] = (w[i], less) if x[i] > x[i - 1] else (less, w[i]) if x[i] < x[i - 1] else (w[i], w[i])
    a, b = ema(buy, p["n"]), ema(sell, p["n"])
    return ratio(100 * (a - b), np.maximum(a, b), 0.0)


def _obtr(d, p):
    c = cols(d)[3]
    return running(sign_of(c) * 100 * true_range(d) / c)


def _obvm(d, p):
    x = ema(obv(d), p["smooth"])
    return x, ema(x, p["signal"])


def _obv_osc(d, p):
    x = obv(d)
    return ratio(ema(x, p["fast"]) - ema(x, p["slow"]), sma(cols(d)[4], p["slow"]))


def _net(d, p):
    c, v = cols(d)[3:]
    return sign_of(c) * v


def _vw_rsi(d, p):
    c, v = cols(d)[3:]
    x = (c - lag(c)) * v
    return share(wilder(pos(x), p["n"]), wilder(pos(-x), p["n"]))


def _vw_mom(d, p):
    c, v = cols(d)[3:]
    x = change(c)
    return ratio(total(x * v, p["n"]), total(np.where(np.isnan(x), NAN, v), p["n"]), 0.0)


def _accumulation(d, p):
    _, h, low, c, v = cols(d)
    return ratio(100 * total(v * (c - (h + low) / 2), p["n"]), total(v * c, p["n"]), 0.0)


def against_past(keys, x, n):
    seen, out = {}, np.full(len(x), NAN)
    for i, k in enumerate(keys):
        old = seen.setdefault(k, [])
        if len(old) >= n and sum(old[-n:]) > 0:
            out[i] = x[i] / (sum(old[-n:]) / n)
        old.append(x[i])
    return out


def _same_weekday(d, p):
    return against_past([(t.weekday(), t.hour, t.minute) for t in d["timestamp"]], cols(d)[4], int(p["weeks"]))


def _so_far(d, p):
    s, day, out, when = 0.0, None, [], list(d["timestamp"])
    if {t.weekday() for t in when} >= {4, 6} and 5 not in {t.weekday() for t in when}:  # closed on Saturday, open on Sunday evening
        when = [t.tz_convert("America/New_York").replace(tzinfo=None) + pd.Timedelta(hours=7) for t in when]
    for t, v in zip(when, cols(d)[4], strict=True):
        s, day = v if t.date() != day else s + v, t.date()
        out.append(s)
    return against_past([(t.hour, t.minute) for t in when], np.array(out), int(p["days"]))


def _spike(d, p):
    o, _, _, c, v = cols(d)
    big = v > p["mult"] * lag(sma(v, p["n"]))
    return either(big & (c > o), big & (c < o))


def _dry(d, p):
    v = cols(d)[4]
    return ((v == low_of(v, p["n"])) & (v < p["share"] * lag(sma(v, p["n"])))).astype(float)


def _pocket(d, p):
    c, v = cols(d)[3:]
    n, out = int(p["n"]), np.zeros(len(c))
    for i in range(n + 1, len(c)):
        past = range(i - n, i)
        if c[i] > c[i - 1] and v[i] > max((v[j] for j in past if c[j] < c[j - 1]), default=0):
            out[i] = 1
    return out


def _distribution(d, p):
    c, v = cols(d)[3:]
    n, out = int(p["n"]), np.full(len(c), NAN)
    alive = []
    for i in range(1, len(c)):
        alive = [j for j in alive if j > i - n and c[i] < c[j] * (1 + p["forget"] / 100)]
        if c[i] <= c[i - 1] * (1 - p["drop"] / 100) and v[i] > v[i - 1]:
            alive.append(i)
        if i >= n:
            out[i] = len(alive)
    return out


def _smart(d, p):
    o, _, _, c, _ = cols(d)
    t = d["timestamp"]
    step = float(np.median([x.total_seconds() / 60 for x in t.diff()[1:]]))
    if step > 120:
        return np.full(len(c), NAN)
    out, s = np.zeros(len(c)), 0.0
    for i, x in enumerate(t.dt.tz_convert("America/New_York")):
        m, r = x.hour * 60 + x.minute, 100 * (c[i] / o[i] - 1)
        if m + step > 960 - p["last"] and m < 960:
            s += r
        if m + step > 570 and m < 570 + p["first"]:
            s -= r
        out[i] = s
    return out


def _pv(d, p):
    c, v = cols(d)[3:]
    n, out = int(p["n"]), np.full(len(c), NAN)
    for i in range(n - 1, len(c)):
        r = pearson(c[i - n + 1:i + 1], v[i - n + 1:i + 1])
        out[i] = NAN if r is None else r
    return out


def by_volume(x, v, n):
    return ratio(total(x * v, n), total(np.where(np.isnan(x), NAN, v), n))


def _vpci(d, p):
    c, v = cols(d)[3:]
    a, b = p["fast"], p["slow"]
    x = 100 * (by_volume(c, v, b) / sma(c, b) - 1) * by_volume(c, v, a) / sma(c, a) * ratio(sma(v, a), sma(v, b))
    return x, by_volume(x, v, p["signal"])


def _cumulative(d, p):
    _, h, low, c, v = cols(d)
    t = (h + low + c) / 3
    return running(sign_of(t) * t * v)


def _volume_slope(d, p):
    v = cols(d)[4]
    return ratio(100 * windows(v, p["n"], slope), sma(v, p["n"]), 0.0)


def _arbr(d, p):
    o, h, low, c, _ = cols(d)
    q, n = lag(c), p["n"]
    return ratio(100 * total(h - o, n), total(o - low, n)), ratio(100 * total(pos(h - q), n), total(pos(q - low), n))


def _cr(d, p):
    _, h, low, _, _ = cols(d)
    m = (lag(h) + lag(low)) / 2
    return ratio(100 * total(pos(h - m), p["n"]), total(pos(m - low), p["n"]))


def _pressure(d, p):
    o, h, low, c, v = cols(d)
    return ratio(100 * total(ratio(c - o, h - low, 0.0) * v, p["n"]), total(v, p["n"]), 0.0)


def _better(d, p):
    o, h, low, c, v = cols(d)
    r, up = h - low, np.full(len(d), .5)
    for i in range(len(c)):
        g = c[i] - o[i]
        q = 2 * r[i] - abs(g)
        if g and q:
            up[i] = r[i] / q if g > 0 else (r[i] + g) / q
    n = p["n"]
    a, b, e = up * v * r, (1 - up) * v * r, ratio(v, r, 0.0)
    buy, sell = (c > o) & (a > 0) & (a == top(a, n)), (c < o) & (b > 0) & (b == top(b, n))
    churn, dead = (e > 0) & (e == top(e, n)), v == low_of(v, n)
    top_v = top(v, n)
    return np.array([NAN if t == 0 else 4 if (x or y) and z else 1 if x else 2 if y else 3 if z else 5 if w else 0 for x, y, z, w, t in zip(buy, sell, churn, dead, top_v, strict=True)])


def _nvi(d, p):
    c, v = cols(d)[3:]
    x = np.full(len(c), 1000.0)
    for i in range(1, len(c)):
        x[i] = x[i - 1] * c[i] / c[i - 1] if v[i] < v[i - 1] else x[i - 1]
    return x, ema(x, p["n"])


def _colours(d, p):
    _, h, low, _, v = cols(d)
    m = ratio(h - low, v)
    a, b = np.sign(m - lag(m)), np.sign(v - lag(v))
    names = {(1, 1): 1, (-1, -1): 2, (1, -1): 3, (-1, 1): 4}
    return np.array([names.get((x, y), 0) for x, y in zip(a, b, strict=True)], dtype=float)


def _apirine_flow(d, p):
    _, h, low, _, v = cols(d)
    a, b = h - lag(low), lag(h) - low
    k = ratio(a - b, a + b, 0.0)
    return ratio(total(k * v, p["n"]), total(np.where(np.isnan(k), NAN, v), p["n"]), 0.0)


def _pv_rank(d, p):
    c, v = cols(d)[3:]
    return np.array([NAN] + [(1 if v[i] >= v[i - 1] else 2) if c[i] >= c[i - 1] else (3 if v[i] < v[i - 1] else 4) for i in range(1, len(c))])


REF = {
    "DSSBRESSERT": _dss, "PROJOSC": _projection, "INERTIA": _inertia, "DYMI": _dymi, "TDI": _tdi, "TTF": _ttf, "TCF": _tcf, "TRENDDETECT": _trend_detect, "DTI": _blau,
    "CUTLERRSI": lambda d, p: simple_rsi(cols(d)[3], p["n"]), "SMOOTHRSI": lambda d, p: simple_rsi(four(cols(d)[3]), p["n"]), "RSIVOL": lambda d, p: rsi(cols(d)[4], p["n"]),
    "RSIZONES": _zones, "RSIBANDS": _rsi_bands, "STOCHPOP": _pop, "PZO": _pzo, "ABSSTRENGTH": _absolute, "MMI": _mean_back, "DEMARKER": _demarker,
    "TDCOUNTDOWN": _count(False), "TDCOMBO": _count(True), "SMOOTHCCI": lambda d, p: ema(cci(d, p["n"]), p["smooth"]), "IFISHRSI": lambda d, p: squash(rsi(cols(d)[3], p["n"]), p["smooth"]),
    "IFISHSTOCH": _stoch_fish, "IFISHMFI": lambda d, p: squash(money_index(d, p["n"]), p["smooth"]),
    "FISHERRSI": lambda d, p: fisher(bounded(rsi(cols(d)[3], p["n"]) / 50 - 1, -.999, .999)), "KASEPEAK": kase, "KASECD": _kcd, "GAINLOSS": _gains, "ACCEL": _accel,
    "SROC": lambda d, p: change(ema(cols(d)[3], p["n"]), p["lag"]), "CLENOW": _clenow, "TSMOM": _skip, "MOMATR": _mom_atr, "SPECIALK": _special, "AOSAUCER": _saucer,
    "AOCROSS": lambda d, p: cross(dust(awesome(d), d), 0), "TRIXSIGNAL": _trix, "RSISWING": _failure, "RSI2": _connors, "CUMRSI": lambda d, p: total(rsi(cols(d)[3], p["n"]), p["bars"]),
    "RSIEXIT": _rsi_exit, "CCIEXIT": _cci_exit, "STOCHCROSS": _stoch_cross, "MACDZERO": lambda d, p: cross(macd(d, p), 0), "MACDCROSS": _macd_cross, "MACDTURN": _macd_turn,
    "KUMOTHICK": _thick, "TKCROSS": _tk, "CHIKOU": _chikou, "KUMOBREAK": _kumo, "KIJUNDIST": _kijun, "KUMOTWIST": lambda d, p: cross(*cloud(d, p)),
    "DICROSS": lambda d, p: cross(*directional(d, p["n"])), "ADXTURN": _adx_turn, "AROONCROSS": _aroon, "COMPOSITE": _brown, "IMPULSEMACD": _impulse, "TDREI": _rei, "RAINBOWOSC": _rainbow,
    "LBR310": _raschke, "PINBALL": lambda d, p: rsi(cols(d)[3] - lag(cols(d)[3]), p["n"]), "TRENDSCORE": _vote, "STMACD": _stmacd, "SLOWRSI": _slow_rsi, "BWZONE": _bw,
    "TRENDFLEX": _flex(False), "REFLEX": _flex(True), "ROCKETRSI": _rocket, "EVENSINE": _even, "CORRCYCLE": _corr_cycle, "VOSS": _voss, "ACPERIOD": lambda d, p: cycle(cols(d)[3]),
    "ADAPTRSI": adaptive(True, _own_rsi), "ADAPTSTOCH": adaptive(False, _own_stoch), "ADAPTCCI": adaptive(False, _own_cci), "DECYCLEOSC": _decycler, "RSIHANN": _hann_rsi, "DMH": _hann_dm,
    "SUPERPASS": _passband, "BANDPASS": _trigger, "STOCHCG": _cg, "FISHERCG": _cg_fisher, "STOCHCYBER": _cyber, "UNIVERSALOSC": _universal, "TRUNCBP": _truncated, "DSP": _synthetic,
    "INSTPERIOD": _dual, "ONSETTREND": _onset, "MESASTOCH": _mesa, "DSO": _scaled, "ELEGANT": _elegant, "CYBERNETIC": _cybernetic, "PRECISIONTREND": _precision, "RECMEDIAN": _median,
    "VROC": lambda d, p: change(cols(d)[4], p["n"]), "TVI": _tvi, "FVE": _fve, "VFI": _vfi, "DEMANDINDEX": _demand, "OBTR": _obtr, "OBVM": _obvm, "OBVOSC": _obv_osc,
    "OBVRSI": lambda d, p: rsi(obv(d), p["n"]), "NETVOL": _net, "VWRSI": _vw_rsi, "VWMOM": _vw_mom, "VOLACC": _accumulation, "WEEKDAYVOL": _same_weekday, "RVOLDAY": _so_far, "VOLSPIKE": _spike,
    "VOLDRY": _dry, "POCKETPIVOT": _pocket, "DISTDAYS": _distribution, "SMARTMONEY": _smart, "PVCORR": _pv, "VPCI": _vpci,
    "VOLPCT": lambda d, p: windows(cols(d)[4], p["n"], lambda w: 100 * int((w <= w[-1]).sum()) / len(w)), "DOLLARVOL": lambda d, p: sma(cols(d)[3] * cols(d)[4], p["n"]), "CUMMF": _cumulative,
    "VOLTREND": _volume_slope, "ARBR": _arbr, "CR": _cr, "TDPRESSURE": _pressure, "BETTERVOLUME": _better, "NVISIGNAL": _nvi, "MFCOLOR": _colours, "MFO": _apirine_flow, "PVRANK": _pv_rank,
}
