"""Second version of the averages family, written from the text of the formulas only: plain loops, nothing shared with the first one."""
from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np

NAN = float("nan")
PI = math.pi


# ---------------------------------------------------------------- shared pieces

def get(df, *names):
    out = [np.array([float(x) for x in df[k]]) for k in names]
    return out if len(out) > 1 else out[0]


def blank(n, x=NAN):
    return np.full(n, x)


def whole(x, least):
    return max(least, int(x))


def window(x, n, fn):
    """fn of the n last values, oldest first. Missing as soon as one is missing."""
    out = blank(len(x))
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        if not np.isnan(w).any():
            out[i] = fn(w)
    return out


def weighted(x, weights):
    """weights[0] goes to the current bar."""
    w = np.array(weights, float)[::-1]
    total = w.sum()
    return window(x, len(w), lambda v: float((v * w).sum()) / total)


def sma(x, n):
    n = whole(n, 2)
    return window(x, n, lambda v: float(v.sum()) / n)


def wma(x, n):
    n = whole(n, 2)
    return weighted(x, [n - k for k in range(n)])


def ema(x, n):
    n = whole(n, 2)
    a, out, seen, y = 2 / (n + 1), blank(len(x)), [], NAN
    for i, v in enumerate(x):
        if v != v:
            continue
        if len(seen) < n:
            seen.append(v)
            if len(seen) < n:
                continue
            y = sum(seen) / n
        else:
            y = a * v + (1 - a) * y
        out[i] = y
    return out


def dev(x, n):
    def f(v):
        m = v.sum() / n
        return math.sqrt(max(0.0, float(((v - m) ** 2).sum()) / n))
    return window(x, n, f)


def true_range(df):
    h, low, c = get(df, "high", "low", "close")
    return np.array([NAN] + [max(h[i], c[i - 1]) - min(low[i], c[i - 1]) for i in range(1, len(c))])


def atr(df, n):
    n, t = whole(n, 1), true_range(df)
    out, y = blank(len(t)), NAN
    for i in range(n, len(t)):
        y = float(t[1:n + 1].sum()) / n if i == n else (y * (n - 1) + t[i]) / n
        out[i] = y
    return out


def line_fit(v, w=None):
    """Least squares line on v, oldest first: (value on the last bar, slope per bar)."""
    k = np.arange(len(v), dtype=float) - (len(v) - 1)
    w = np.ones(len(v)) if w is None else w
    s = w.sum()
    mk, mv = (w * k).sum() / s, (w * v).sum() / s
    b = float((w * (k - mk) * (v - mv)).sum() / (w * (k - mk) ** 2).sum())
    return float(mv - b * mk), b


def end_point(x, n):
    return window(x, n, lambda v: line_fit(v)[0])


def fit_error(v):
    a, b = line_fit(v)
    k = np.arange(len(v)) - (len(v) - 1)
    return math.sqrt(float(((v - a - b * k) ** 2).sum()) / (len(v) - 2))


def quantile(v, q):
    s = sorted(v)
    r = q * (len(s) - 1)
    k = min(int(r), len(s) - 1)
    return s[k] + (r - k) * (s[min(k + 1, len(s) - 1)] - s[k])


def median(v):
    s, k = sorted(v), len(v) // 2
    return s[k] if len(s) % 2 else (s[k - 1] + s[k]) / 2


def sign(a, b):
    """Side of a against b, 0 when they differ by less than 1e-9 times b or when one is missing."""
    if a != a or b != b or a == b or abs(a - b) < 1e-9 * abs(b):
        return 0
    return 1 if a > b else -1


def signs(a, b):
    return np.array([float(sign(x, y)) for x, y in zip(a, b, strict=True)])


def ratio(a, b):
    return np.array([x / y if y == y and y != 0 else NAN for x, y in zip(a, b, strict=True)])


def late(x, k):
    return np.array([x[i - k] if i >= k else NAN for i in range(len(x))])


def hide(x, k):
    x = np.array(x, float)
    x[:k] = NAN
    return x


def typical(df):
    h, low, c = get(df, "high", "low", "close")
    return (h + low + c) / 3


def mid(df):
    h, low = get(df, "high", "low")
    return (h + low) / 2


# ---------------------------------------------------------------- weighted averages

def weights(fn, least=2):
    def f(df, p):
        n = whole(p["n"], least)
        return weighted(get(df, "close"), [fn(k, n) for k in range(n)])
    return f


def fibonacci(k, n):
    a, b = 0, 1
    for _ in range(n - k):
        a, b = b, a + b
    return a


def gauss(df, p):
    n, h = whole(p["n"], 2), max(0.1, p["h"])
    return weighted(get(df, "close"), [math.exp(-k * k / (2 * h * h)) for k in range(n)])


def quadratic(df, p):
    n, h, w = whole(p["n"], 2), max(0.1, p["h"]), max(0.01, p["weight"])
    return weighted(get(df, "close"), [(1 + k * k / (2 * w * h * h)) ** -w for k in range(n)])


def poly(df, p):
    d = min(max(int(p["degree"]), 1), 5)
    n = whole(p["n"], d + 2)
    t = np.linspace(-1, 0, n)
    m = np.vander(t, d + 1, increasing=True)
    return window(get(df, "close"), n, lambda v: float(np.linalg.lstsq(m, v, rcond=None)[0][0]))


def lowess(df, p):
    n = whole(p["n"], 4)
    w = np.array([(1 - (k / n) ** 3) ** 3 for k in range(n)])[::-1]
    return window(get(df, "close"), n, lambda v: line_fit(v, w)[0])


def ie2(df, p):
    n = whole(p["n"], 2)

    def f(v):
        a, b = line_fit(v)
        return (b + v.sum() / n + a) / 2
    return window(get(df, "close"), n, f)


def zlsma(df, p):
    n = whole(p["n"], 2)
    a = end_point(get(df, "close"), n)
    return 2 * a - end_point(a, n)


def trimmed(df, p, keep=False):
    n = whole(p["n"], 2)
    k = min(max(int(p["cut"]), 0), (n - 1) // 2)

    def f(v):
        s = sorted(v)[k:n - k]
        if keep:
            s = [s[0]] * k + s + [s[-1]] * k
        return sum(s) / len(s)
    return window(get(df, "close"), n, f)


def hodges(df, p):
    n = whole(p["n"], 2)
    return window(get(df, "close"), n, lambda v: median([(v[i] + v[j]) / 2 for i in range(n) for j in range(i, n)]))


def harmonic(df, p):
    n = whole(p["n"], 2)
    return window(get(df, "close"), n, lambda v: n / float((1 / v).sum()))


def rms(df, p):
    n = whole(p["n"], 2)
    return window(get(df, "close"), n, lambda v: math.sqrt(float((v * v).sum()) / n))


# ---------------------------------------------------------------- exponential averages

def multi(df, p):
    x = get(df, "close")
    for _ in range(min(max(int(p["passes"]), 1), 10)):
        x = ema(x, p["n"])
    return x


def chain(x, n, k):
    out = []
    for _ in range(k):
        x = ema(x, n)
        out.append(x)
    return out


def mcnicholl(df, p):
    a, (x, y) = 2 / (whole(p["n"], 2) + 1), chain(get(df, "close"), p["n"], 2)
    return ((2 - a) * x - y) / (1 - a)


def gdema(df, p):
    x, y = chain(get(df, "close"), p["n"], 2)
    return (1 + p["v"]) * x - p["v"] * y


def zltema(df, p):
    def tema(x):
        a, b, c = chain(x, p["n"], 3)
        return 3 * a - 3 * b + c
    t = tema(get(df, "close"))
    return 2 * t - tema(t)


def qema(df, p):
    a, b, c, d = chain(get(df, "close"), p["n"], 4)
    return 4 * a - 6 * b + 4 * c - d


def rema(df, p):
    c, n, w = get(df, "close"), whole(p["n"], 2), max(0.0, p["weight"])
    a, y = 2 / (n + 1), list(c[:2])
    for i in range(2, len(c)):
        y.append((y[-1] * (1 + 2 * w) + a * (c[i] - y[-1]) - w * y[-2]) / (1 + w))
    return hide(y, n - 1)


def rmta(df, p):
    c, n = get(df, "close"), whole(p["n"], 2)
    a = 2 / (n + 1)
    b, y = c[0] / a, [c[0]]
    for x in c[1:]:
        old, b = b, (1 - a) * b + x
        y.append((1 - a) * y[-1] + a * (x + b - old))
    return hide(y, n - 1)


def ahrens(df, p):
    c, n, y = get(df, "close"), whole(p["n"], 2), []
    for i, x in enumerate(c):
        y.append(float(c[:i + 1].sum()) / (i + 1) if i < n else y[-1] + (x - (y[-1] + y[i - n]) / 2) / n)
    return hide(y, n - 1)


def unit(x):
    return min(max(x, 0.001), 1.0)


def damped(df, p):
    c, (a, b, f) = get(df, "close"), (unit(p[k]) for k in ("alpha", "beta", "phi"))
    n, t, out = c[0], 0.0, [c[0]]
    for x in c[1:]:
        new = a * x + (1 - a) * (n + f * t)
        t, n = b * (new - n) + (1 - b) * f * t, new
        out.append(n)
    return hide(out, 20)


def winters(df, p):
    """Every value, bar 0 included."""
    c, (na, nb, nc) = get(df, "close"), (unit(p[k]) for k in ("na", "nb", "nc"))
    f, v, a, out = c[0], 0.0, 0.0, [c[0]]
    for x in c[1:]:
        f1 = (1 - na) * (f + v + a / 2) + na * x
        v1 = (1 - nb) * (v + a) + nb * (f1 - f)
        a = (1 - nc) * a + nc * (v1 - v)
        f, v = f1, v1
        out.append(f + v + a / 2)
    return np.array(out)


def winters_channel(df, p):
    c, m = get(df, "close"), winters(df, p)
    w, d = 0.0, [0.0]
    for i in range(1, len(c)):
        w = 0.9 * w + 0.1 * (c[i - 1] - m[i - 1]) ** 2
        d.append(p["mult"] * math.sqrt(w))
    return hide(m + d, 20), hide(m, 20), hide(m - d, 20)


def zero_lag(df, p):
    c, n = get(df, "close"), whole(p["n"], 2)
    e, a, y, out = ema(c, n), 2 / (n + 1), None, blank(len(c))
    for i, x in enumerate(c):
        if e[i] != e[i]:
            continue
        if y is None:
            y = e[i]
        else:
            tries = [a * (e[i] + g / 10 * (x - y)) + (1 - a) * y for g in range(-50, 51)]
            y = min(tries, key=lambda z: abs(z - x))
        out[i] = y
    return out, e


def by_volume(x, v, n):
    return ratio(window(x * v, n, np.sum), window(v, n, np.sum))


def volume_hull(df, p):
    c, v = get(df, "close", "volume")
    n = whole(p["n"], 4)
    return by_volume(2 * by_volume(c, v, n // 2) - by_volume(c, v, n), v, max(2, math.isqrt(n)))


def volume_ema(df, p):
    c, v = get(df, "close", "volume")
    return ratio(ema(c * v, p["n"]), ema(v, p["n"]))


def arms(df, p):
    c, v = get(df, "close", "volume")
    n, usual, out = whole(p["n"], 2), sma(v, 50), blank(len(c))
    for i in range(len(c)):
        u = max(0.01, p["factor"]) * usual[i]
        if not u > 0:
            continue
        left, total = float(n), 0.0
        for j in range(i, max(-1, i - 10 * n), -1):
            w = min(v[j] / u, left)
            left, total = left - w, total + w * c[j]
            if left <= 1e-12 * n:
                out[i] = total / n
                break
    return out


def vama(df, p):
    c, e = get(df, "close"), ema(get(df, "close"), p["n"])
    return e + window(c - e, whole(p["look"], 2), lambda v: (max(v) + min(v)) / 2)


# ---------------------------------------------------------------- adaptive averages

def moving_gain(c, a):
    """y = a c + (1 - a) y[1], from the first known a, where y = c."""
    out, y = blank(len(c)), None
    for i in range(len(c)):
        if a[i] == a[i]:
            y = c[i] if y is None else a[i] * c[i] + (1 - a[i]) * y
            out[i] = y
    return out


def atr_ema(df, p):
    n = whole(p["n"], 2)
    k = window(atr(df, n), n, lambda v: (v[-1] - min(v)) / (max(v) - min(v)) if max(v) > min(v) else 0.0)
    return moving_gain(get(df, "close"), 2 / (n * (1 - k / 2) + 1))


def adxvma(df, p):
    c, n = get(df, "close"), whole(p["n"], 2)
    k, up, dn, dp, dm, i_ = 1 / n, 0.0, 0.0, 0.0, 0.0, [0.0]
    y, out = c[0], [c[0]]
    for i in range(1, len(c)):
        d = c[i] - c[i - 1]
        up, dn = (1 - k) * up + k * max(d, 0), (1 - k) * dn + k * max(-d, 0)
        s = up + dn
        dp, dm = (1 - k) * dp + (k * up / s if s else 0), (1 - k) * dm + (k * dn / s if s else 0)
        s = dp + dm
        i_.append((1 - k) * i_[-1] + (k * abs(dp - dm) / s if s else 0))
        w = i_[-n:]
        g = max(w) - min(w)
        v = (w[-1] - min(w)) / g if g > 1e-12 else 0.0
        y = (1 - k * v) * y + k * v * c[i]
        out.append(y)
    return hide(out, 2 * n)


def vidya(df, p):
    c = get(df, "close")
    a, b, k = dev(c, whole(p["n"], 2)), dev(c, whole(p["ref"], 2)), unit(p["alpha"])
    return moving_gain(c, [NAN if x != x or y != y else min(1.0, k * x / y) if y else 0.0 for x, y in zip(a, b, strict=True)])


def uhl(df, p):
    c, n = get(df, "close"), whole(p["n"], 2)
    var, out = dev(c, n) ** 2, []
    for x in (sma(c, n), c):
        y, line = None, blank(len(c))
        for i in range(n - 1, len(c)):
            if y is None:
                y = x[i]
            else:
                e = (y - x[i]) ** 2
                y = y + (1 - var[i] / e) * (x[i] - y) if e > var[i] else y
            line[i] = y
        out.append(line)
    return tuple(out)


def dsma(df, p):
    c, n = get(df, "close"), whole(p["n"], 4)
    a = math.exp(-1.414 * PI / (n / 2))
    b = 2 * a * math.cos(1.414 * PI / (n / 2))
    z = [0.0 if i < 2 else c[i] - c[i - 2] for i in range(len(c))]
    f = [0.0, 0.0]
    for i in range(2, len(c)):
        f.append((1 - b + a * a) * (z[i] + z[i - 1]) / 2 + b * f[-1] - a * a * f[-2])
    f = np.array(f)[:len(c)]
    r = window(f, n, lambda v: math.sqrt(float((v * v).sum()) / n))
    g = [NAN if q != q else min(1.0, 5 / n * abs(x) / q) if q > 1e-12 * y else 0.0 for x, q, y in zip(f, r, c, strict=True)]
    return moving_gain(c, g)


def rsi_average(df, p):
    c, n = get(df, "close"), whole(p["n"], 2)
    d, g, a, b = np.diff(c), blank(len(c)), 0.0, 0.0
    for i in range(n, len(c)):
        if i == n:
            a, b = float(np.maximum(d[:n], 0).sum()) / n, float(np.maximum(-d[:n], 0).sum()) / n
        else:
            a, b = (a * (n - 1) + max(d[i - 1], 0)) / n, (b * (n - 1) + max(-d[i - 1], 0)) / n
        g[i] = 2 * abs((a / (a + b) if a + b else 0.0) - 0.5)
    return moving_gain(c, g)


def lms(df, p):
    c, n, mu = get(df, "close"), whole(p["n"], 2), min(max(p["mu"], 0.0), 1.0)
    w, out, old = np.zeros(n), blank(len(c)), None
    for i in range(n - 1, len(c)):
        if old is not None:
            d, m, y = old
            s = float((d * d).sum())
            w = 0.99 * (w + (mu * (c[i] - y) * d / s if s > n * (1e-12 * m) ** 2 else 0.0))
        v = c[i - n + 1:i + 1][::-1]
        m = float(v.sum()) / n
        d = v - m
        out[i] = m + float((w * d).sum())
        old = d, m, out[i]
    return out


# ---------------------------------------------------------------- filters

def three_poles(df, p, zeros=False):
    c, n = get(df, "close"), whole(p["n"], 4)
    a = math.exp(-PI / n)
    b, k = 2 * a * math.cos(1.738 * PI / n), a * a
    g, y = (1 - b + k) * (1 - k), list(c[:3])
    for i in range(3, len(c)):
        x = (c[i] + 3 * c[i - 1] + 3 * c[i - 2] + c[i - 3]) / 8 if zeros else c[i]
        y.append(g * x + (b + k) * y[-1] - (k + b * k) * y[-2] + k * k * y[-3])
    return hide(y, n - 1)


def itrend(df, p):
    x, a, y = mid(df), unit(p["alpha"]), []
    for i in range(len(x)):
        if i < 2:
            y.append(x[i])
        elif i < 6:
            y.append((x[i] + 2 * x[i - 1] + x[i - 2]) / 4)
        else:
            y.append((a - a * a / 4) * x[i] + a * a / 2 * x[i - 1] - (a - 0.75 * a * a) * x[i - 2] + 2 * (1 - a) * y[-1] - (1 - a) ** 2 * y[-2])
    y = hide(y, 6)
    return y, 2 * y - late(y, 2)


def one_euro(df, p):
    c, low, speed, beta = get(df, "close"), max(1e-4, p["cutoff"]), max(1e-4, p["speed"]), max(0.0, p["beta"])

    def g(f):
        return 1 / (1 + 1 / (2 * PI * f))
    y, v, out = c[0], 0.0, [c[0]]
    for x in c[1:]:
        v += g(speed) * (100 * (x / y - 1) - v)
        y += g(low + beta * abs(v)) * (x - y)
        out.append(y)
    return hide(out, 20)


def kalman(df, p):
    h, low, c = get(df, "high", "low", "close")
    n, out = whole(p["n"], 2), blank(len(c))
    x, r = np.log(c), np.log(h / low) ** 2 / (4 * math.log(2))
    q = max(1e-6, p["q"]) * sma(r, n)
    for i in range(n - 1, len(c)):
        if i == n - 1:
            y, v = x[i], r[i]
        else:
            v += q[i]
            k = v / (v + r[i]) if v + r[i] else 1.0
            y += k * (x[i] - y)
            v *= 1 - k
        out[i] = math.exp(y)
    return out


def tracking(df, p):
    h, low = get(df, "high", "low")
    x, v, w = mid(df), 0.0, 0.0
    y = [x[0]]
    for i in range(1, len(x)):
        v, w = 0.2 * (x[i] - x[i - 1]) + 0.8 * v, 0.1 * (h[i] - low[i]) + 0.8 * w
        s = abs(v / w) if w else 0.0
        a = (-s * s + math.sqrt(s ** 4 + 16 * s * s)) / 8 if w else 1.0
        y.append(a * x[i] + (1 - a) * y[-1])
    return hide(y, 20)


def adaptive_laguerre(df, p):
    x, n = mid(df), whole(p["n"], 5)
    q = [x[0]] * 4
    y, d, m = [x[0]], [0.0], [0.5]
    for i in range(1, len(x)):
        d.append(abs(x[i] - y[-1]))
        w = d[-n:]
        g = max(w) - min(w)
        m.append(0.5 if i < n else (d[-1] - min(w)) / g if g > 1e-12 * x[i] else 0.0)
        b = 1 - (0.5 if i < n else median(m[-5:]))
        new = [(1 - b) * x[i] + b * q[0]]
        for k in range(1, 4):
            new.append(-b * new[-1] + q[k - 1] + b * q[k])
        q = new
        y.append((q[0] + 2 * q[1] + 2 * q[2] + q[3]) / 6)
    return hide(y, 2 * n)


def distance_filter(df, p):
    x, n = mid(df), whole(p["n"], 2)
    k = blank(len(x))
    for i in range(n - 1, len(x)):
        k[i] = sum((x[i] - x[i - j]) ** 2 for j in range(1, n))
    out = blank(len(x))
    for i in range(2 * n - 2, len(x)):
        w = k[i - n + 1:i + 1]
        out[i] = float((w * x[i - n + 1:i + 1]).sum() / w.sum()) if w.sum() else x[i]
    return out


# ---------------------------------------------------------------- channels

def around(m, d):
    return m + d, m, m - d


def high_low_average(df, p):
    a, b = (sma(x, p["n"]) for x in get(df, "high", "low"))
    return a, (a + b) / 2, b


def starc(df, p):
    return around(sma(get(df, "close"), p["n"]), p["mult"] * atr(df, whole(p["period"], 2)))


def keltner_1960(df, p):
    h, low = get(df, "high", "low")
    return around(sma(typical(df), p["n"]), sma(h - low, p["n"]))


def bands(df, p):
    c, n = get(df, "close"), whole(p["n"], 2)
    return c, sma(c, n), dev(c, n)


def double_bands(df, p):
    c, m, s = bands(df, p)
    a, b = p["inner"] * s, p["outer"] * s
    return m + b, m + a, m, m - a, m - b, np.array([float(sign(x, u) > 0) - float(sign(x, v) < 0) for x, u, v in zip(c, m + a, m - a, strict=True)])


def fibonacci_bands(df, p):
    x, v, n = typical(df), get(df, "volume"), whole(p["n"], 2)
    m, d = by_volume(x, v, n), p["mult"] * dev(x, n)
    return m + d, m + .618 * d, m + .382 * d, m, m - .382 * d, m - .618 * d, m - d


def fibonacci_atr(df, p):
    m, a = sma(get(df, "close"), p["n"]), atr(df, whole(p["n"], 2))
    return m + 4.236 * a, m + 2.618 * a, m + 1.618 * a, m, m - 1.618 * a, m - 2.618 * a, m - 4.236 * a


def mad_bands(df, p):
    c, n = get(df, "close"), whole(p["n"], 2)

    def f(v):
        m = median(v)
        return median([abs(x - m) for x in v])
    return around(window(c, n, median), p["mult"] * 1.4826 * window(c, n, f))


def percentile_channel(df, p):
    c, n, q = get(df, "close"), whole(p["n"], 2), min(max(p["pct"], 0.0), 50.0) / 100
    return window(c, n, lambda v: quantile(v, 1 - q)), window(c, n, median), window(c, n, lambda v: quantile(v, q))


def error_bands(df, p):
    c, n = get(df, "close"), whole(p["n"], 3)
    m, e = end_point(c, n), window(c, n, fit_error)
    return tuple(sma(x, p["smooth"]) for x in around(m, p["mult"] * e))


def raff(df, p):
    h, low, c = get(df, "high", "low", "close")
    n = whole(p["n"], 2)
    m, d = blank(len(c)), blank(len(c))
    for i in range(n - 1, len(c)):
        s = slice(i - n + 1, i + 1)
        m[i], b = line_fit(c[s])
        line = m[i] + b * np.arange(1 - n, 1)
        d[i] = max(0.0, float((h[s] - line).max()), float((line - low[s]).max()))
    return around(m, d)


def projection(df, p):
    h, low = get(df, "high", "low")
    n = whole(p["n"], 2)
    k = np.arange(n - 1, -1, -1)
    a = window(h, n, lambda v: float((v + k * line_fit(v)[1]).max()))
    b = window(low, n, lambda v: float((v + k * line_fit(v)[1]).min()))
    return a, (a + b) / 2, b


def g_channel(df, p):
    c, n = get(df, "close"), whole(p["n"], 2)
    a, b = [c[0]], [c[0]]
    for x in c[1:]:
        g = (a[-1] - b[-1]) / n
        a.append(max(x, a[-1]) - g)
        b.append(min(x, b[-1]) + g)
    a, b = hide(a, n - 1), hide(b, n - 1)
    return a, (a + b) / 2, b


def hurst_bands(df, p):
    n = whole(p["n"], 2)
    m, a, b = late(sma(mid(df), n), n // 2 + 1), p["inner"] / 100, p["outer"] / 100
    return m * (1 + b), m * (1 + a), m, m * (1 - a), m * (1 - b)


def bomar(df, p):
    c, q = get(df, "close"), min(max(p["share"], 0.0), 100.0) / 100
    m = sma(c, p["n"])
    return around(m, m * window(np.abs(c / m - 1), whole(p["window"], 2), lambda v: quantile(v, q)))


def turtle(df, p):
    h, low, c = get(df, "high", "low", "close")
    a, b = whole(p["entry"], 1), whole(p["exit"], 1)
    up, dn = late(window(h, a, max), 1), late(window(low, a, min), 1)
    out_long, out_short = late(window(low, b, min), 1), late(window(h, b, max), 1)
    s, side = 0, []
    for i, x in enumerate(c):
        if (s > 0 and x < out_long[i]) or (s < 0 and x > out_short[i]):
            s = 0
        s = 1 if x > up[i] else -1 if x < dn[i] else s
        side.append(float(s))
    return up, dn, out_long, out_short, np.array(side)


def gauss_channel(df, p):
    n, poles = whole(p["n"], 3), min(max(int(p["poles"]), 1), 9)
    b = (1 - math.cos(2 * PI / n)) / (1.414 ** (2 / poles) - 1)
    a = -b + math.sqrt(b * b + 2 * b)
    t = true_range(df)
    h, low, c = get(df, "high", "low", "close")
    t[0] = max(h[0], c[0]) - min(low[0], c[0])

    def g(x):
        for _ in range(poles):
            y = [x[0]]
            for v in x[1:]:
                y.append(a * v + (1 - a) * y[-1])
            x = y
        return hide(x, n - 1)
    return around(g(typical(df)), p["mult"] * g(t))


def displaced(df, p):
    return late(sma(get(df, "close"), p["n"]), whole(p["shift"], 0))


def dinapoli(df, p):
    c = get(df, "close")
    return late(sma(c, 3), 3), late(sma(c, 7), 5), late(sma(c, 25), 5)


def hull(x, n):
    n = whole(n, 4)
    return wma(2 * wma(x, n // 2) - wma(x, n), math.isqrt(n))


def hull_band(df, p):
    a = hull(get(df, "close"), p["n"])
    b = late(a, 2)
    return a, b, signs(a, b)


def regression_percent(df, p):
    m = end_point(get(df, "close"), whole(p["n"], 2))
    return around(m, m * p["pct"] / 100)


def triangle_bands(df, p):
    n = whole(p["n"], 2)
    a, b = ((n + 1) // 2, (n + 1) // 2) if n % 2 else (n // 2, n // 2 + 1)

    def mean(x, k):
        return window(x, k, lambda v: float(v.sum()) / k)
    return around(mean(mean(get(df, "close"), a), b), p["mult"] * atr(df, whole(p["period"], 2)))


def tirone(df, p):
    n = whole(p["n"], 2)
    a, b = window(get(df, "high"), n, max), window(get(df, "low"), n, min)
    return a - (a - b) / 3, (a + b) / 2, b + (a - b) / 3


def kirshenbaum(df, p):
    c = get(df, "close")
    return around(ema(c, p["n"]), p["mult"] * window(c, whole(p["reg"], 3), fit_error))


def high_low_bands(df, p):
    h, low = get(df, "high", "low")
    n = whole(p["n"], 2)
    a, b = sma(h, n) + p["mult"] * dev(h, n), sma(low, n) - p["mult"] * dev(low, n)
    return a, (a + b) / 2, b


def kernel_envelope(df, p):
    c, m = get(df, "close"), gauss(df, p)
    return around(m, p["mult"] * sma(np.abs(c - m), p["n"]))


def keltner_percent(df, p):
    c, d = get(df, "close"), p["mult"] * atr(df, whole(p["n"], 2))
    return ratio(c - (ema(c, p["n"]) - d), 2 * d)


def atr_bands(df, p):
    return around(get(df, "close"), p["mult"] * atr(df, whole(p["n"], 2)))


def elder_envelope(df, p):
    c, n = get(df, "close"), whole(p["window"], 2)
    m = ema(c, p["n"])
    s = window((c / m - 1) ** 2, n, lambda v: math.sqrt(float(v.sum()) / n))
    return m * (1 + p["mult"] * s), m, m * (1 - p["mult"] * s)


def width_percentile(df, p):
    _, m, s = bands(df, p)
    x, n = s / m, whole(p["window"], 2)
    out = blank(len(x))
    for i in range(n, len(x)):
        w = x[i - n:i]
        if not np.isnan(w).any():
            out[i] = 100 * sum(1 for v in w if v - x[i] <= 1e-12) / n
    return out


# ---------------------------------------------------------------- signals of the bands

def squeeze(df, p):
    c, m, s = bands(df, p)
    r = sma(true_range(df), p["n"])
    out = blank(len(c), 0)
    for i in range(1, len(c)):
        if r[i] == r[i] and r[i - 1] == r[i - 1]:
            now, old = (sign(p["bands"] * s[j], p["channel"] * r[j]) < 0 for j in (i, i - 1))
            if old and not now:
                out[i] = sign(c[i], m[i])
    return out


def band_signal(fn):
    def f(df, p):
        h, low = get(df, "high", "low")
        c, m, s = bands(df, p)
        a, b, out = m + p["mult"] * s, m - p["mult"] * s, blank(len(c), 0)
        for i in range(1, len(c)):
            if a[i - 1] != a[i - 1]:
                continue
            up, dn = fn(h, low, c, a, b, i)
            out[i] = float(up) - float(dn)
        return out
    return f


def touch(h, low, c, a, b, i):
    return sign(low[i], b[i]) <= 0 < sign(low[i - 1], b[i - 1]), sign(h[i], a[i]) >= 0 > sign(h[i - 1], a[i - 1])


def comes_back(h, low, c, a, b, i):
    return sign(c[i - 1], b[i - 1]) < 0 <= sign(c[i], b[i]), sign(c[i - 1], a[i - 1]) > 0 >= sign(c[i], a[i])


def goes_out(h, low, c, a, b, i):
    return sign(c[i - 1], a[i - 1]) <= 0 < sign(c[i], a[i]), sign(c[i - 1], b[i - 1]) >= 0 > sign(c[i], b[i])


def band_walk(df, p):
    c, m, s = bands(df, p)
    k, up, dn, out = whole(p["bars"], 1), 0, 0, []
    for x, y, z in zip(c, m, s, strict=True):
        up, dn = (up + 1 if sign(x, y + z) > 0 else 0), (dn + 1 if sign(x, y - z) < 0 else 0)
        out.append(float(up >= k) - float(dn >= k))
    return np.array(out)


# ---------------------------------------------------------------- crossings and ribbons

def side_of(average):
    def f(df, p):
        c = get(df, "close")
        return signs(average(c, p["fast"]), average(c, p["slow"]))
    return f


def crossings(s):
    """1 or -1 on the bar where the side becomes the opposite of the last one."""
    last, out = 0, []
    for x in s:
        out.append(x if x and last and x != last else 0.0)
        last = x or last
    return np.array(out)


def cross_age(df, p):
    out, k = [], NAN
    for x in crossings(side_of(sma)(df, p)):
        k = x if x else k + math.copysign(1, k)
        out.append(k)
    return np.array(out)


def cross_price(df, p):
    c, a, b = get(df, "close"), whole(p["fast"], 2), whole(p["slow"], 3)
    b += a == b
    sa, sb = window(c, a - 1, np.sum), window(c, b - 1, np.sum)
    return (a * sb - b * sa) / (b - a)


def average_gap(df, p):
    c = get(df, "close")
    return ratio(ema(c, p["fast"]) - ema(c, p["slow"]), atr(df, 14))


def above_count(df, p):
    c = get(df, "close")
    s = [sma(c, n) for n in (10, 20, 50, 100, 200)]
    return hide([sum(sign(c[i], x[i]) > 0 for x in s) for i in range(len(c))], 199)


def above_share(df, p):
    c, m = get(df, "close"), sma(get(df, "close"), p["n"])
    n = whole(p["window"], 2)
    x = np.array([NAN if b != b else float(sign(a, b) > 0) for a, b in zip(c, m, strict=True)])
    return window(x, n, lambda v: 100 * v.sum() / n)


def ribbon(df):
    return [ema(get(df, "close"), n) for n in range(20, 60, 5)]


def ribbon_width(df, p):
    r = np.array(ribbon(df))
    return 100 * (r.max(axis=0) - r.min(axis=0)) / get(df, "close")


def ribbon_order(df, p):
    r = ribbon(df)
    x = sum(signs(r[i], r[j]) for i in range(8) for j in range(i + 1, 8))
    return np.where(np.isnan(r[-1]), NAN, 100 * x / 28)


def guppy(df, p):
    c = get(df, "close")
    a, b = (sum(ema(c, n) for n in k) for k in ((3, 5, 8, 10, 12, 15), (30, 35, 40, 45, 50, 60)))
    x = 100 * (a - b) / b
    return x, ema(x, p["signal"])


def daily_average(df, p):
    n, done, day, last, out = whole(p["days"], 1), [], None, NAN, []
    for t, c in zip(df["timestamp"], get(df, "close"), strict=True):
        d = datetime.fromtimestamp(t.timestamp(), UTC).date()
        if day is not None and d != day:
            done.append(last)
        day, last = d, c
        out.append(sum(done[-n:]) / n if len(done) >= n else NAN)
    return np.array(out)


def rainbow(df, p=None):
    x, out = get(df, "close"), []
    for _ in range(10):
        x = (x + late(x, 1)) / 2
        out.append(x)
    return tuple(out)


def bbi(df, p=None):
    c = get(df, "close")
    return (sma(c, 3) + sma(c, 6) + sma(c, 12) + sma(c, 24)) / 4


def bbi_bands(df, p):
    m, n = bbi(df), whole(p["n"], 2)
    s = p["mult"] * dev(m, n) * math.sqrt(n / (n - 1))
    return m + s, m, m - s


def ti65(df, p):
    c = get(df, "close")
    return 100 * sma(c, p["fast"]) / sma(c, p["slow"])


def cloud(df, p):
    c, x = get(df, "close"), mid(df)
    a, b = ema(x, p["fast"]), ema(x, p["slow"])
    return a, b, np.array([float(z > u and z > v) - float(z < u and z < v) for z, u, v in zip(c, a, b, strict=True)])


def stage(df, p):
    c, m = get(df, "close"), sma(get(df, "close"), p["n"])
    old, a, b = late(m, whole(p["lag"], 1)), blank(len(c)), blank(len(c), 0)
    for i in range(len(c)):
        if old[i] == old[i]:
            up = sign(m[i], old[i]) > 0
            a[i] = (2 if up else 1) if sign(c[i], m[i]) > 0 else (3 if up else 4)
            b[i] = {2: 1, 4: -1}.get(int(a[i]), 0)
    return a, b


def template(df, p):
    h, low, c = get(df, "high", "low", "close")
    a, b, d = (sma(c, n) for n in (50, 150, 200))
    old, lo, hi, out = late(d, 22), window(low, 250, min), window(h, 250, max), blank(len(c))
    for i in range(len(c)):
        if old[i] == old[i] and lo[i] == lo[i]:
            x = c[i]
            above = [sign(u, v) > 0 for u, v in ((x, b[i]), (x, d[i]), (b[i], d[i]), (d[i], old[i]), (a[i], b[i]), (a[i], d[i]), (x, a[i]))]
            out[i] = sum((above[0] and above[1], above[2], above[3], above[4] and above[5], above[6], x >= 1.3 * lo[i], x >= 0.75 * hi[i]))
    return out


# ---------------------------------------------------------------- MACD family

def kama(c, n):
    n, step = whole(n, 2), np.abs(np.diff(c))
    y, out = c[n - 1] if len(c) >= n else NAN, blank(len(c))
    for i in range(n, len(c)):
        s = float(step[i - n:i].sum())
        r = abs(c[i] - c[i - n]) / s if s else 1.0
        y += (r * (2 / 3 - 2 / 31) + 2 / 31) ** 2 * (c[i] - y)
        out[i] = y
    return out


def dema(x, n):
    a, b = chain(x, n, 2)
    return 2 * a - b


def macd_with(average, smooth=ema):
    def f(df, p):
        c = get(df, "close")
        x = average(c, p["fast"]) - average(c, p["slow"])
        s = smooth(x, p["signal"])
        return x, s, x - s
    return f


def macd_colour(df, p):
    c, x = get(df, "close"), macd_with(ema)(df, p)[2]
    x = np.array([0.0 if abs(a) <= 1e-9 * b else a for a, b in zip(x, c, strict=True)])
    colour, d = blank(len(c)), x - late(x, 1)
    for i in range(len(c)):
        if d[i] == d[i]:
            e = 1e-9 * c[i]
            colour[i] = (2 if d[i] > e else 1) if x[i] > 0 else (-2 if d[i] < -e else -1) if x[i] < 0 else 0
    return colour, ratio(d, atr(df, 14))


def ewo(df, p):
    c = get(df, "close")
    return 100 * (sma(c, p["fast"]) - sma(c, p["slow"])) / c


def hann_weight(k, n):
    return 1 - math.cos(2 * PI * (k + 1) / (n + 1))


def madh(df, p):
    c, a, d = get(df, "close"), whole(p["fast"], 2), whole(p["cycle"], 2)
    x, y = (weighted(c, [hann_weight(k, n) for k in range(n)]) for n in (a, int(a + d / 2)))
    return 100 * (x - y) / y


def mac_z(df, p):
    c, v = get(df, "close", "volume")
    n = whole(p["slow"], 2)
    d = c - by_volume(c, v, n)

    def real(s):  # a spread that is only rounding noise counts as zero
        return np.where(s <= 1e-12 * c, 0.0, s)
    z = ratio(d, real(np.sqrt(sma(d * d, n))))
    x = z + ratio(sma(c, p["fast"]) - sma(c, n), real(dev(c, n)))
    s = sma(x, p["signal"])
    return x, s, x - s


def regression_candles(df, p):
    r = [end_point(x, whole(p["n"], 2)) for x in get(df, "open", "high", "low", "close")]
    return *r, sma(r[3], p["signal"])


def macd_leader(df, p):
    c = get(df, "close")
    return dema(c, p["fast"]) - dema(c, p["slow"]), ema(c, p["fast"]) - ema(c, p["slow"])


# ---------------------------------------------------------------- setups and trailing line

def setup_91(df, p):
    h, low, c = get(df, "high", "low", "close")
    e, out = ema(c, p["n"]), blank(len(c), 0)
    old, armed, level = 0, 0, NAN
    for i in range(1, len(c)):
        d = e[i] - e[i - 1]
        s = 0 if d != d or abs(d) <= 1e-9 * e[i] else 1 if d > 0 else -1
        if s and s == -old:
            armed, level = s, h[i] if s > 0 else low[i]
        elif armed and s == -armed:
            armed = 0
        elif (armed > 0 and h[i] > level) or (armed < 0 and low[i] < level):
            out[i], armed = armed, 0
        old = s
    return out


def adx(df, n):
    h, low, c = get(df, "high", "low", "close")
    t, m = true_range(df), len(c)
    up, dn = np.zeros(m), np.zeros(m)
    for i in range(1, m):
        u, d = h[i] - h[i - 1], low[i - 1] - low[i]
        up[i], dn[i] = (u if u > 0 and u > d else 0), (d if d > 0 and d > u else 0)
    a, b, x = blank(m), blank(m), blank(m)
    s, dx, y = [float(z[1:n].sum()) for z in (up, dn, t)], [], NAN
    for i in range(n, m):
        s = [z - z / n + w[i] for z, w in zip(s, (up, dn, t), strict=True)]
        a[i], b[i] = (100 * s[0] / s[2], 100 * s[1] / s[2]) if s[2] else (0.0, 0.0)
        k = a[i] + b[i]
        dx.append(100 * abs(a[i] - b[i]) / k if k else dx[-1] if dx else 0.0)
        if i == 2 * n - 1:
            y = sum(dx) / n
        elif i >= 2 * n:
            y = (y * (n - 1) + dx[-1]) / n
        x[i] = y
    return x, a, b


def holy_grail(df, p):
    h, low, c = get(df, "high", "low", "close")
    e, (x, a, b), out = ema(c, p["n"]), adx(df, whole(p["period"], 2)), blank(len(c), 0)
    side, at, wait = 0, 0, whole(p["wait"], 1)
    for i in range(1, len(c)):
        if x[i] != x[i] or e[i - 1] != e[i - 1]:
            continue
        if side and i - at > wait:
            side = 0
        if (side > 0 and h[i] > h[at]) or (side < 0 and low[i] < low[at]):
            out[i], side = side, 0
        if x[i] > p["level"] and x[i] > x[i - 1]:
            if a[i] > b[i] and low[i] <= e[i] and low[i - 1] > e[i - 1]:
                side, at = 1, i
            elif b[i] > a[i] and h[i] >= e[i] and h[i - 1] < e[i - 1]:
                side, at = -1, i
    return out


def rypock(df, p):
    c, k = get(df, "close"), min(max(p["pct"], 0.01), 50.0) / 100
    s, e, line, side = 1, c[0], [], []
    for x in c:
        e = max(e, x) if s > 0 else min(e, x)
        if (s > 0 and x < e * (1 - k)) or (s < 0 and x > e * (1 + k)):
            s, e = -s, x
        line.append(e * (1 - s * k))
        side.append(float(s))
    return np.array(line), np.array(side)


def smooth_ashi(df, p):
    o, h, b, c = (ema(x, p["n"]) for x in get(df, "open", "high", "low", "close"))
    hc, ho = (o + h + b + c) / 4, blank(len(c))
    for i in range(len(c)):
        if hc[i] == hc[i]:
            ho[i] = (ho[i - 1] + hc[i - 1]) / 2 if i and ho[i - 1] == ho[i - 1] else (o[i] + c[i]) / 2
    r = [ema(x, p["smooth"]) for x in (ho, np.maximum(h, np.maximum(ho, hc)), np.minimum(b, np.minimum(ho, hc)), hc)]
    return *r, signs(r[3], r[0])


REF = {
    "PASCALMA": weights(lambda k, n: math.comb(n - 1, k)), "FIBMA": weights(fibonacci), "HAMMINGMA": weights(lambda k, n: 0.54 - 0.46 * math.cos(2 * PI * k / (n - 1))),
    "HANNMA": weights(hann_weight), "BLACKMANMA": weights(lambda k, n: 0.42 - 0.5 * math.cos(2 * PI * k / (n - 1)) + 0.08 * math.cos(4 * PI * k / (n - 1)), 3),
    "EPANMA": weights(lambda k, n: 1 - (k / n) ** 2), "SQRTWMA": weights(lambda k, n: math.sqrt(n - k)), "SQUAREWMA": weights(lambda k, n: (n - k) ** 2),
    "CUBEDWMA": weights(lambda k, n: (n - k) ** 3), "SYMWMA": lambda df, p: weighted(get(df, "close"), [1, 2, 2, 1]), "NADARAYA": gauss, "RQKERNEL": quadratic, "POLYREG": poly,
    "LOWESS": lowess, "IE2": ie2, "ZLSMA": zlsma, "TRIMMEAN": trimmed, "WINSORMEAN": lambda df, p: trimmed(df, p, True), "HODGESLEHMANN": hodges, "HARMEAN": harmonic, "RMSMEAN": rms,
    "MULTIEMA": multi, "MCNICHOLL": mcnicholl, "GDEMA": gdema, "ZLTEMA": zltema, "QEMA": qema, "REMA": rema, "RMTA": rmta, "AHRENS": ahrens, "DAMPEDHOLT": damped,
    "HWMA": lambda df, p: hide(winters(df, p), 20), "ZLEC": zero_lag, "VWHMA": volume_hull, "VWEMA": volume_ema, "ARMSMA": arms, "VAMA": vama, "ATRMA": atr_ema, "ADXVMA": adxvma,
    "VIDYASD": vidya, "CMAUHL": uhl, "DSMA": dsma, "ARSI": rsi_average, "LMSMA": lms, "SSF3": three_poles, "BUTTER3": lambda df, p: three_poles(df, p, True), "ITREND": itrend,
    "ONEEURO": one_euro, "KALMAN": kalman, "OPTTRACK": tracking, "ADAPTLAGUERRE": adaptive_laguerre, "EHLERSFILTER": distance_filter,
    "MAHILO": high_low_average, "EMAWAVE": lambda df, p: tuple(ema(x, p["n"]) for x in get(df, "high", "close", "low")), "STARC": starc, "KELTNER60": keltner_1960,
    "DOUBLEBB": double_bands, "FIBBB": fibonacci_bands, "FIBATR": fibonacci_atr, "MADBANDS": mad_bands, "QUANTCHANNEL": percentile_channel, "SEBANDS": error_bands, "RAFF": raff,
    "PROJBANDS": projection, "GCHANNEL": g_channel, "HURSTBANDS": hurst_bands, "BOMAR": bomar, "TURTLECHANNEL": turtle, "GAUSSCHANNEL": gauss_channel, "DISPLACEDMA": displaced,
    "DINAPOLI": dinapoli, "HULLBAND": hull_band, "REGPERCENT": regression_percent, "TMABANDS": triangle_bands, "TIRONE": tirone, "KIRSHENBAUM": kirshenbaum,
    "BBENVELOPE": high_low_bands, "NWENV": kernel_envelope, "HWCHANNEL": winters_channel, "KCPERCENT": keltner_percent, "SQUEEZEFIRE": squeeze, "BBTOUCH": band_signal(touch),
    "BBRETURN": band_signal(comes_back), "BBBREAK": band_signal(goes_out), "BANDWALK": band_walk, "GOLDENCROSS": side_of(sma), "CROSSAGE": cross_age,
    "EMACROSS": lambda df, p: crossings(side_of(ema)(df, p)), "CROSSPRICE": cross_price, "MAGAP": average_gap, "ABOVECOUNT": above_count, "RIBBONWIDTH": ribbon_width,
    "RIBBONORDER": ribbon_order, "GMMAOSC": guppy, "DAILYMA": daily_average, "ABOVESHARE": above_share, "RAINBOWMA": rainbow, "BBI": bbi, "BBIBOLL": bbi_bands, "TI65": ti65,
    "VEGAS": lambda df, p: tuple(ema(get(df, "close"), n) for n in (12, 144, 169, 576, 676)), "EMACLOUD": cloud, "STAGE": stage, "TRENDTEMPLATE": template,
    "HULLMACD": macd_with(hull), "KAMAMACD": macd_with(kama), "DEMAMACD": macd_with(dema, dema), "MACDCOLOR": macd_colour, "EWO": ewo, "MADH": madh, "MACZ": mac_z,
    "LINREGCANDLES": regression_candles, "SETUP91": setup_91, "HOLYGRAIL": holy_grail, "NRTR": rypock, "ATRBANDS": atr_bands, "AUTOENVELOPE": elder_envelope, "BBWP": width_percentile,
    "MACDLEADER": macd_leader, "HASMOOTH": smooth_ashi,
}
