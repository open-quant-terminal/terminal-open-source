"""Moving averages, filters, bands and channels, and the classic tools built on averages.

In the formulas, bar 0 is the first bar of the data and x[k] is the value of x, k bars before.
"""
from __future__ import annotations

from math import comb

import numpy as np
import talib
from numba import njit
from numpy.lib.stride_tricks import sliding_window_view

from ..extra import S, _smooth, apart, atr, col, div, ema, hlc, in_atr, period, roll, sma, wma
from . import Entry

O, H, T, M, X, A = "Overlap Studies", "Channels", "Trend", "Momentum Indicators", "Volatility Indicators", "Statistic Functions"
BAND, SIDE, THREE = ("upper", "middle", "lower"), ("side",), ("line", "signal", "histogram")


# ---------------------------------------------------------------- helpers

def _n(n, least=2):
    return max(least, int(n))


def _close(df):
    return col(df, "close")


def _mid(df):
    h, low = col(df, "high", "low")
    return (h + low) / 2


def _typ(df):
    h, low, c = hlc(df)
    return (h + low + c) / 3


def _hide(x, k):
    out = np.array(x, "float64")
    out[:max(0, int(k))] = np.nan
    return out


def _back(x, k):
    return S(x).shift(int(k)).to_numpy("float64")


def _fir(x, w):
    """Weighted mean of the last bars, w[0] being the weight of the newest one."""
    w = np.asarray(w, "float64")
    return _hide(np.convolve(x, w / w.sum())[:len(x)], len(w) - 1)


def _over(x, n, fn):
    """fn on every window of n bars, oldest first."""
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1:] = fn(sliding_window_view(x, n))
    return out


def _sgn(a, b):
    """Sign of a - b, 0 when they are equal to 1e-9 or when one is missing."""
    d = a - b
    return np.where(np.abs(d) > 1e-9 * np.abs(b), np.sign(d), 0.0)


@njit(cache=True)
def _sd(x, n, ddof=0):
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        m = 0.0
        for k in range(n):
            m += x[i - k]
        m /= n
        s = 0.0
        for k in range(n):
            s += (x[i - k] - m) ** 2
        s = np.sqrt(s / (n - ddof))
        out[i] = 0.0 if s <= 1e-12 * abs(m) else s
    return out


@njit(cache=True)
def _reg(x, n):
    """Least squares line on n bars: slope per bar, value at the last bar, sum of the squared errors."""
    a, b, e = np.full(len(x), np.nan), np.full(len(x), np.nan), np.full(len(x), np.nan)
    mid = (n - 1) / 2
    base = n * (n * n - 1) / 12
    for i in range(n - 1, len(x)):
        m = 0.0
        for k in range(n):
            m += x[i - k]
        m /= n
        s = 0.0
        for k in range(n):
            s += (mid - k) * (x[i - k] - m)
        s /= base
        z = 0.0
        for k in range(n):
            z += (x[i - k] - m - s * (mid - k)) ** 2
        a[i], b[i], e[i] = s, m + s * mid, z
    return a, b, e


@njit(cache=True)
def _decay(x, a, start):
    """y = a x + (1 - a) y[1], first value taken from x."""
    out = np.full(len(x), np.nan)
    y = np.nan
    for i in range(start, len(x)):
        if np.isnan(x[i]) or np.isnan(a[i]):
            continue
        y = x[i] if np.isnan(y) else a[i] * x[i] + (1 - a[i]) * y
        out[i] = y
    return out


def _vw(x, v, n):
    return div(roll(x * v, n, "sum"), roll(v, n, "sum"))


def _hma(x, n):
    n = _n(n, 4)
    return wma(2 * wma(x, n // 2) - wma(x, n), _n(np.sqrt(n)))


def _dema(x, n):
    a = ema(x, n)
    return 2 * a - ema(a, n)


def _tema(x, n):
    a = ema(x, n)
    b = ema(a, n)
    return 3 * a - 3 * b + ema(b, n)


def _true_range(df):
    h, low, c = hlc(df)
    p = np.r_[c[0], c[:-1]]
    return np.maximum(h, p) - np.minimum(low, p)


def _macd(line, signal, smooth=ema):
    s = smooth(line, signal)
    return line, s, line - s


# ---------------------------------------------------------------- weights fixed in advance

def _kernel(weights, least=2):
    def f(df, n=20):
        n = _n(n, least)
        return _fir(_close(df), weights(np.arange(n), n)),
    return f


def _fib(k, n):
    w = [1.0, 1.0]
    while len(w) < n:
        w.append(w[-1] + w[-2])
    return np.array(w[:n])[::-1]


pascal = _kernel(lambda k, n: np.array([comb(n - 1, int(j)) / 2 ** (n - 1) for j in k]))
fibonacci = _kernel(_fib)
hamming = _kernel(lambda k, n: .54 - .46 * np.cos(2 * np.pi * k / (n - 1)))
hann = _kernel(lambda k, n: 1 - np.cos(2 * np.pi * (k + 1) / (n + 1)))
blackman = _kernel(lambda k, n: .42 - .5 * np.cos(2 * np.pi * k / (n - 1)) + .08 * np.cos(4 * np.pi * k / (n - 1)), 3)
epanechnikov = _kernel(lambda k, n: 1 - (k / n) ** 2)
root_wma = _kernel(lambda k, n: np.sqrt(n - k))
square_wma = _kernel(lambda k, n: (n - k) ** 2.)
cube_wma = _kernel(lambda k, n: (n - k) ** 3.)


def symmetric(df):
    return _fir(_close(df), [1, 2, 2, 1]),


def _nw(c, h, n):
    return _fir(c, np.exp(-(np.arange(_n(n)) / max(h, .1)) ** 2 / 2))


def nadaraya(df, h=8.0, n=50):
    return _nw(_close(df), h, n),


def nadaraya_env(df, h=8.0, n=50, mult=3.0):
    c = _close(df)
    m = _nw(c, h, n)
    d = mult * roll(np.abs(c - m), _n(n))
    return m + d, m, m - d


def rational(df, h=8.0, weight=1.0, n=50):
    k, weight = np.arange(_n(n)), max(weight, .01)
    return _fir(_close(df), (1 + k ** 2 / (2 * weight * max(h, .1) ** 2)) ** -weight),


def polynomial(df, n=30, degree=2):
    degree = min(5, max(1, int(degree)))
    n = _n(n, degree + 2)
    return _fir(_close(df), np.linalg.pinv(np.vander(np.arange(n) / n, degree + 1, increasing=True))[0]),


def lowess(df, n=30):
    n = _n(n, 4)
    k = np.arange(n)
    w = (1 - (k / n) ** 3) ** 3
    a, b, c = w.sum(), (w * k).sum(), (w * k * k).sum()
    return _fir(_close(df), w * (c - b * k) / (a * c - b * b)),


def regression_ie2(df, n=20):
    s, end, _ = _reg(_close(df), _n(n))
    return (s + sma(_close(df), n) + end) / 2,


def zlsma(df, n=32):
    a = _reg(_close(df), _n(n))[1]
    return 2 * a - _reg(a, _n(n))[1],


# ---------------------------------------------------------------- averages that resist odd bars

def trimmed(df, n=20, cut=3):
    n = _n(n)
    k = min(max(0, int(cut)), (n - 1) // 2)
    return _over(_close(df), n, lambda w: np.sort(w, axis=1)[:, k:n - k].mean(axis=1)),


def winsorised(df, n=20, cut=3):
    n = _n(n)
    k = min(max(0, int(cut)), (n - 1) // 2)

    def f(w):
        w = np.sort(w, axis=1)
        return (w[:, k:n - k].sum(axis=1) + k * (w[:, k] + w[:, n - 1 - k])) / n
    return _over(_close(df), n, f),


def hodges(df, n=11):
    n = _n(n)
    a, b = np.triu_indices(n)
    return _over(_close(df), n, lambda w: np.median((w[:, a] + w[:, b]) / 2, axis=1)),


def harmonic(df, n=20):
    return 1 / roll(1 / _close(df), _n(n)),


def quadratic(df, n=20):
    return np.sqrt(roll(_close(df) ** 2, _n(n))),


# ---------------------------------------------------------------- exponential family

def multi_ema(df, n=10, passes=2):
    x = _close(df)
    for _ in range(min(10, max(1, int(passes)))):
        x = ema(x, n)
    return x,


def mcnicholl(df, n=20):
    n = _n(n)
    a, e = 2 / (n + 1), ema(_close(df), n)
    return ((2 - a) * e - ema(e, n)) / (1 - a),


def gdema(df, n=20, v=0.7):
    a = ema(_close(df), n)
    return (1 + v) * a - v * ema(a, n),


def zltema(df, n=20):
    a = _tema(_close(df), n)
    return 2 * a - _tema(a, n),


def qema(df, n=20):
    a = ema(_close(df), n)
    b = ema(a, n)
    c = ema(b, n)
    return 4 * a - 6 * b + 4 * c - ema(c, n),


@njit(cache=True)
def _rema(c, a, lam):
    out = c.copy()
    for i in range(2, len(c)):
        out[i] = (out[i - 1] * (1 + 2 * lam) + a * (c[i] - out[i - 1]) - lam * out[i - 2]) / (1 + lam)
    return out


def rema(df, n=20, weight=0.5):
    n = _n(n)
    return _hide(_rema(_close(df), 2 / (n + 1), max(0.0, weight)), n - 1),


@njit(cache=True)
def _rmta(c, a):
    out = c.copy()
    bot = c[0] / a
    for i in range(1, len(c)):
        b = (1 - a) * bot + c[i]
        out[i] = (1 - a) * out[i - 1] + a * (c[i] + b - bot)
        bot = b
    return out


def rmta(df, n=21):
    n = _n(n)
    return _hide(_rmta(_close(df), 2 / (n + 1)), n - 1),


@njit(cache=True)
def _ahrens(c, n):
    out = np.full(len(c), np.nan)
    total = 0.0
    for i in range(len(c)):
        if i < n:
            total += c[i]
            out[i] = total / (i + 1)
        else:
            out[i] = out[i - 1] + (c[i] - (out[i - 1] + out[i - n]) / 2) / n
    return out


def ahrens(df, n=20):
    n = _n(n)
    return _hide(_ahrens(_close(df), n), n - 1),


@njit(cache=True)
def _damped(c, a, b, phi):
    out = c.copy()
    level, slope = c[0], 0.0
    for i in range(1, len(c)):
        old = level
        level = a * c[i] + (1 - a) * (level + phi * slope)
        slope = b * (level - old) + (1 - b) * phi * slope
        out[i] = level
    return out


def _unit(x):
    return min(1.0, max(.001, float(x)))


def damped(df, alpha=0.2, beta=0.1, phi=0.9):
    return _hide(_damped(_close(df), _unit(alpha), _unit(beta), _unit(phi)), 20),


@njit(cache=True)
def _hw(c, na, nb, nc, nd):
    line, dev = c.copy(), np.zeros(len(c))
    f, v, a, var = c[0], 0.0, 0.0, 0.0
    for i in range(1, len(c)):
        var = (1 - nd) * var + nd * (c[i - 1] - line[i - 1]) ** 2
        f1 = (1 - na) * (f + v + .5 * a) + na * c[i]
        v1 = (1 - nb) * (v + a) + nb * (f1 - f)
        a = (1 - nc) * a + nc * (v1 - v)
        f, v = f1, v1
        line[i], dev[i] = f + v + .5 * a, np.sqrt(var)
    return line, dev


def hwma(df, na=0.2, nb=0.1, nc=0.1):
    return _hide(_hw(_close(df), _unit(na), _unit(nb), _unit(nc), .1)[0], 20),


def hw_channel(df, na=0.2, nb=0.1, nc=0.1, mult=2.0):
    m, d = (_hide(x, 20) for x in _hw(_close(df), _unit(na), _unit(nb), _unit(nc), .1))
    return m + mult * d, m, m - mult * d


@njit(cache=True)
def _error_corrected(c, e, a):
    out = np.full(len(c), np.nan)
    y = np.nan
    for i in range(len(c)):
        if np.isnan(e[i]):
            continue
        if np.isnan(y):
            y = e[i]
        else:
            best, keep = np.inf, y
            for g in range(-50, 51):
                z = a * (e[i] + g / 10 * (c[i] - y)) + (1 - a) * y
                if abs(c[i] - z) < best:
                    best, keep = abs(c[i] - z), z
            y = keep
        out[i] = y
    return out


def error_corrected(df, n=20):
    c, n = _close(df), _n(n)
    e = ema(c, n)
    return _error_corrected(c, e, 2 / (n + 1)), e


# ---------------------------------------------------------------- volume in the weights

def vwhma(df, n=20):
    c, v = col(df, "close", "volume")
    n = _n(n, 4)
    return _vw(2 * _vw(c, v, n // 2) - _vw(c, v, n), v, _n(np.sqrt(n))),


def vwema(df, n=20):
    c, v = col(df, "close", "volume")
    return div(ema(c * v, n), ema(v, n)),


@njit(cache=True)
def _arms(c, v, unit, n):
    out = np.full(len(c), np.nan)
    for i in range(len(c)):
        if not unit[i] > 0:
            continue
        left, total = float(n), 0.0
        for k in range(min(i + 1, 10 * n)):
            w = min(left, v[i - k] / unit[i])
            total += w * c[i - k]
            left -= w
            if left <= 1e-12:
                out[i] = total / n
                break
    return out


def arms(df, n=20, factor=0.67):
    c, v = col(df, "close", "volume")
    return _arms(c, v, max(factor, .01) * roll(v, 50), _n(n)),


# ---------------------------------------------------------------- averages that change their speed

def vama(df, n=50, look=10):
    c = _close(df)
    m = ema(c, n)
    d = c - m
    return m + (roll(d, _n(look), "max") + roll(d, _n(look), "min")) / 2,


def atr_adaptive(df, n=20):
    n = _n(n)
    a = atr(df, n)
    lo, hi = roll(a, n, "min"), roll(a, n, "max")
    k = np.where(np.isnan(hi), np.nan, np.where(hi - lo > 1e-12 * hi, div(a - lo, hi - lo), 0.0))
    return _decay(_close(df), 2 / (n * (1 - k / 2) + 1), 0),


@njit(cache=True)
def _adxvma(c, n):
    out, idx = c.copy(), np.zeros(len(c))
    k = 1 / n
    p = m = ps = ms = s = 0.0
    for i in range(1, len(c)):
        p = (1 - k) * p + k * max(c[i] - c[i - 1], 0)
        m = (1 - k) * m + k * max(c[i - 1] - c[i], 0)
        t = p + m
        ps = (1 - k) * ps + k * (p / t if t > 0 else 0.0)
        ms = (1 - k) * ms + k * (m / t if t > 0 else 0.0)
        t = ps + ms
        s = (1 - k) * s + k * (abs(ps - ms) / t if t > 0 else 0.0)
        idx[i] = s
        w = idx[max(0, i - n + 1):i + 1]
        lo, hi = w.min(), w.max()
        g = k * (s - lo) / (hi - lo) if hi - lo > 1e-12 else 0.0
        out[i] = (1 - g) * out[i - 1] + g * c[i]
    return out


def adxvma(df, n=6):
    n = _n(n)
    return _hide(_adxvma(_close(df), n), 2 * n),


def vidya_sd(df, n=9, ref=30, alpha=0.2):
    c = _close(df)
    a, b = _sd(c, _n(n)), _sd(c, _n(ref))
    k = np.where(b > 0, div(a, b), np.where(np.isnan(b), np.nan, 0.0))
    return _decay(c, np.minimum(1, _unit(alpha) * k), 0),


@njit(cache=True)
def _uhl(x, m, var):
    out = np.full(len(x), np.nan)
    y = np.nan
    for i in range(len(x)):
        if np.isnan(m[i]):
            continue
        if np.isnan(y):
            y = x[i]
        else:
            e = (y - x[i]) ** 2
            if e > var[i]:
                y += (1 - var[i] / e) * (x[i] - y)
        out[i] = y
    return out


def uhl(df, n=20):
    c, n = _close(df), _n(n)
    m, var = roll(c, n), _sd(c, n) ** 2
    return _uhl(m, m, var), _uhl(c, m, var)


def dsma(df, n=40):
    c, n = _close(df), _n(n, 4)
    f = _smooth(np.r_[0, 0, c[2:] - c[:-2]][:len(c)], n / 2)
    rms = np.sqrt(roll(f * f, n))
    k = np.where(rms > 1e-12 * c, div(np.abs(f), rms), np.where(np.isnan(rms), np.nan, 0.0))
    return _decay(c, np.minimum(1, 5 * k / n), 0),


def arsi(df, n=14):
    c = _close(df)
    return _decay(c, 2 * np.abs(talib.RSI(c, _n(n)) / 100 - .5), 0),


@njit(cache=True)
def _lms(c, n, mu):
    out = np.full(len(c), np.nan)
    w, d = np.zeros(n), np.zeros(n)
    guess = power = 0.0
    for i in range(n - 1, len(c)):
        if i >= n:
            e = c[i] - guess
            for k in range(n):
                w[k] = .99 * (w[k] + (mu * e * d[k] / power if power > 0 else 0.0))
        m = 0.0
        for k in range(n):
            m += c[i - k]
        m /= n
        guess, power = m, 0.0
        for k in range(n):
            d[k] = c[i - k] - m
            guess += w[k] * d[k]
            power += d[k] * d[k]
        if power <= n * (1e-12 * m) ** 2:
            power = 0.0
        out[i] = guess
    return out


def lms(df, n=16, mu=0.2):
    return _lms(_close(df), _n(n), min(1.0, max(0.0, mu))),


# ---------------------------------------------------------------- filters from signal processing

@njit(cache=True)
def _three_pole(p, n, average):
    a = np.exp(-np.pi / n)
    b = 2 * a * np.cos(1.738 * np.pi / n)
    c = a * a
    out = p.copy()
    gain = (1 - b + c) * (1 - c)
    for i in range(3, len(p)):
        x = (p[i] + 3 * p[i - 1] + 3 * p[i - 2] + p[i - 3]) / 8 if average else p[i]
        out[i] = gain * x + (b + c) * out[i - 1] - (c + b * c) * out[i - 2] + c * c * out[i - 3]
    return out


def ssf3(df, n=20):
    n = _n(n, 4)
    return _hide(_three_pole(_close(df), n, False), n - 1),


def butter3(df, n=20):
    n = _n(n, 4)
    return _hide(_three_pole(_close(df), n, True), n - 1),


@njit(cache=True)
def _itrend(p, a):
    y = p.copy()
    for i in range(2, len(p)):
        if i < 6:
            y[i] = (p[i] + 2 * p[i - 1] + p[i - 2]) / 4
        else:
            y[i] = (a - a * a / 4) * p[i] + .5 * a * a * p[i - 1] - (a - .75 * a * a) * p[i - 2] + 2 * (1 - a) * y[i - 1] - (1 - a) ** 2 * y[i - 2]
    return y


def itrend(df, alpha=0.07):
    y = _hide(_itrend(_mid(df), _unit(alpha)), 6)
    return y, 2 * y - _back(y, 2)


@njit(cache=True)
def _one_euro(c, low, beta, dcut):
    out = c.copy()
    speed = 0.0
    a = 1 / (1 + 1 / (2 * np.pi * dcut))
    for i in range(1, len(c)):
        speed += a * (100 * (c[i] / out[i - 1] - 1) - speed)
        k = 1 / (1 + 1 / (2 * np.pi * (low + beta * abs(speed))))
        out[i] = out[i - 1] + k * (c[i] - out[i - 1])
    return out


def one_euro(df, cutoff=0.02, beta=0.05, speed=0.1):
    return _hide(_one_euro(_close(df), max(cutoff, 1e-4), max(beta, 0.0), max(speed, 1e-4)), 20),


@njit(cache=True)
def _kalman(c, r, q):
    out = np.full(len(c), np.nan)
    y, p = np.nan, 0.0
    for i in range(len(c)):
        if np.isnan(q[i]):
            continue
        if np.isnan(y):
            y, p = c[i], r[i]
        else:
            p += q[i]
            k = p / (p + r[i]) if p + r[i] > 0 else 1.0
            y += k * (c[i] - y)
            p *= 1 - k
        out[i] = y
    return out


def kalman(df, n=20, q=0.05):
    h, low, c = hlc(df)
    r = np.log(h / low) ** 2 / (4 * np.log(2))
    return np.exp(_kalman(np.log(c), r, max(q, 1e-6) * roll(r, _n(n)))),


@njit(cache=True)
def _tracking(p, spread):
    out = p.copy()
    v = w = 0.0
    for i in range(1, len(p)):
        v = .2 * (p[i] - p[i - 1]) + .8 * v
        w = .1 * spread[i] + .8 * w
        if w > 0:
            x = (v / w) ** 2
            a = (np.sqrt(x * x + 16 * x) - x) / 8
        else:
            a = 1.0
        out[i] = a * p[i] + (1 - a) * out[i - 1]
    return out


def tracking(df):
    h, low = col(df, "high", "low")
    return _hide(_tracking((h + low) / 2, h - low), 20),


@njit(cache=True)
def _adaptive_laguerre(p, n):
    out = p.copy()
    diff, part = np.zeros(len(p)), np.full(len(p), .5)
    a = b = d = e = p[0]
    for i in range(1, len(p)):
        diff[i] = abs(p[i] - out[i - 1])
        g = .5
        if i >= n:
            w = diff[i - n + 1:i + 1]
            lo, hi = w.min(), w.max()
            part[i] = (diff[i] - lo) / (hi - lo) if hi - lo > 1e-12 * p[i] else 0.0
            g = np.median(part[max(0, i - 4):i + 1])
        a1, b1, d1 = a, b, d
        a = g * p[i] + (1 - g) * a
        b = -(1 - g) * a + a1 + (1 - g) * b
        d = -(1 - g) * b + b1 + (1 - g) * d
        e = -(1 - g) * d + d1 + (1 - g) * e
        out[i] = (a + 2 * b + 2 * d + e) / 6
    return out


def adaptive_laguerre(df, n=20):
    n = _n(n, 5)
    return _hide(_adaptive_laguerre(_mid(df), n), 2 * n),


@njit(cache=True)
def _distance(p, n):
    out = np.full(len(p), np.nan)
    weight = np.zeros(len(p))
    for i in range(n - 1, len(p)):
        for k in range(1, n):
            weight[i] += (p[i] - p[i - k]) ** 2
        if i >= 2 * n - 2:
            a = b = 0.0
            for k in range(n):
                a += weight[i - k]
                b += weight[i - k] * p[i - k]
            out[i] = b / a if a > 0 else p[i]
    return out


def distance(df, n=15):
    return _distance(_mid(df), _n(n)),


# ---------------------------------------------------------------- bands and channels

def _band(m, d):
    return m + d, m, m - d


def ma_high_low(df, n=10):
    h, low = col(df, "high", "low")
    a, b = sma(h, n), sma(low, n)
    return a, (a + b) / 2, b


def ema_wave(df, n=34):
    return tuple(ema(x, n) for x in hlc(df)[::2]) + (ema(col(df, "low"), n),)


def starc(df, n=6, period=15, mult=2.0):
    return _band(sma(_close(df), n), mult * atr(df, _n(period)))


def keltner_1960(df, n=10):
    h, low = col(df, "high", "low")
    return _band(sma(_typ(df), n), sma(h - low, n))


def double_bollinger(df, n=20, inner=1.0, outer=2.0):
    c, n = _close(df), _n(n)
    m, s = roll(c, n), _sd(c, n)
    zone = np.where(apart(c, m + inner * s) > 0, 1.0, np.where(apart(c, m - inner * s) < 0, -1.0, 0.0))
    return m + outer * s, m + inner * s, m, m - inner * s, m - outer * s, zone


def fib_bollinger(df, n=200, mult=3.0):
    p, n = _typ(df), _n(n)
    m, d = _vw(p, col(df, "volume"), n), mult * _sd(p, n)
    return m + d, m + .618 * d, m + .382 * d, m, m - .382 * d, m - .618 * d, m - d


def fib_atr(df, n=20):
    m, a = sma(_close(df), n), atr(df, _n(n))
    return m + 4.236 * a, m + 2.618 * a, m + 1.618 * a, m, m - 1.618 * a, m - 2.618 * a, m - 4.236 * a


def mad_bands(df, n=20, mult=2.0):
    c, n = _close(df), _n(n)
    m = _over(c, n, lambda w: np.median(w, axis=1))
    d = _over(c, n, lambda w: np.median(np.abs(w - np.median(w, axis=1)[:, None]), axis=1))
    return _band(m, mult * 1.4826 * d)


def quantiles(df, n=100, pct=5.0):
    c, q = _close(df), min(50.0, max(0.0, pct)) / 100
    return tuple(roll(c, _n(n), "quantile", q=x) for x in (1 - q, .5, q))


def standard_error(df, n=21, mult=2.0, smooth=3):
    n = _n(n, 3)
    _, m, e = _reg(_close(df), n)
    s = np.sqrt(e / (n - 2))
    return tuple(sma(x, smooth) for x in _band(m, mult * s))


@njit(cache=True)
def _raff(h, low, slope, end, n):
    d = np.full(len(h), np.nan)
    for i in range(n - 1, len(h)):
        x = 0.0
        for k in range(n):
            line = end[i] - k * slope[i]
            x = max(x, h[i - k] - line, line - low[i - k])
        d[i] = x
    return d


def raff(df, n=100):
    h, low, c = hlc(df)
    s, m, _ = _reg(c, _n(n))
    return _band(m, _raff(h, low, s, m, _n(n)))


@njit(cache=True)
def _projection(x, slope, n, sign):
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        y = -np.inf
        for k in range(n):
            y = max(y, sign * (x[i - k] + k * slope[i]))
        out[i] = sign * y
    return out


def projection(df, n=14):
    h, low = col(df, "high", "low")
    n = _n(n)
    a, b = _projection(h, _reg(h, n)[0], n, 1.0), _projection(low, _reg(low, n)[0], n, -1.0)
    return a, (a + b) / 2, b


@njit(cache=True)
def _gchannel(c, n):
    a, b = c.copy(), c.copy()
    for i in range(1, len(c)):
        gap = (a[i - 1] - b[i - 1]) / n
        a[i] = max(c[i], a[i - 1]) - gap
        b[i] = min(c[i], b[i - 1]) + gap
    return a, b


def g_channel(df, n=100):
    a, b = (_hide(x, _n(n) - 1) for x in _gchannel(_close(df), _n(n)))
    return a, (a + b) / 2, b


def hurst_bands(df, n=10, inner=1.6, outer=2.6):
    n = _n(n)
    m = _back(sma(_mid(df), n), n // 2 + 1)
    return m * (1 + outer / 100), m * (1 + inner / 100), m, m * (1 - inner / 100), m * (1 - outer / 100)


def bomar(df, n=21, window=125, share=85.0):
    c = _close(df)
    m = sma(c, n)
    k = roll(np.abs(c / m - 1), _n(window), "quantile", q=min(100.0, max(0.0, share)) / 100)
    return _band(m, m * k)


@njit(cache=True)
def _turtle(c, up, dn, xl, xs):
    side = np.zeros(len(c))
    s = 0.0
    for i in range(len(c)):
        if (s > 0 and c[i] < xl[i]) or (s < 0 and c[i] > xs[i]):
            s = 0.0
        if c[i] > up[i]:
            s = 1.0
        elif c[i] < dn[i]:
            s = -1.0
        side[i] = s
    return side


def turtle(df, entry=20, exit=10):
    h, low, c = hlc(df)
    x = [_back(roll(a, _n(n, 1), f), 1) for a, n, f in ((h, entry, "max"), (low, entry, "min"), (low, exit, "min"), (h, exit, "max"))]
    return *x, _turtle(c, *x)


def gaussian_channel(df, n=144, poles=4, mult=1.414):
    n, poles = _n(n, 3), min(9, max(1, int(poles)))
    b = (1 - np.cos(2 * np.pi / n)) / (1.414 ** (2 / poles) - 1)
    a = np.full(len(df), -b + np.sqrt(b * b + 2 * b))
    m, r = _typ(df), _true_range(df)
    for _ in range(poles):
        m, r = _decay(m, a, 0), _decay(r, a, 0)
    return _band(_hide(m, n - 1), mult * r)


def displaced(df, n=20, shift=5):
    return _back(sma(_close(df), n), max(0, int(shift))),


def dinapoli(df):
    c = _close(df)
    return tuple(_back(sma(c, n), k) for n, k in ((3, 3), (7, 5), (25, 5)))


def hull_band(df, n=55):
    a = _hma(_close(df), n)
    b = _back(a, 2)
    return a, b, _sgn(a, b)


def reg_percent(df, n=100, pct=2.0):
    m = _reg(_close(df), _n(n))[1]
    return _band(m, m * pct / 100)


def tma_bands(df, n=20, period=100, mult=2.5):
    return _band(talib.TRIMA(_close(df), _n(n)), mult * atr(df, _n(period)))


def tirone(df, n=20):
    h, low = col(df, "high", "low")
    a, b = roll(h, _n(n), "max"), roll(low, _n(n), "min")
    return a - (a - b) / 3, (a + b) / 2, b + (a - b) / 3


def kirshenbaum(df, n=30, reg=20, mult=1.75):
    c, reg = _close(df), _n(reg, 3)
    return _band(ema(c, n), mult * np.sqrt(_reg(c, reg)[2] / (reg - 2)))


def bollinger_envelope(df, n=20, mult=1.5):
    h, low = col(df, "high", "low")
    n = _n(n)
    a, b = roll(h, n) + mult * _sd(h, n), roll(low, n) - mult * _sd(low, n)
    return a, (a + b) / 2, b


def keltner_percent(df, n=20, mult=2.0):
    c = _close(df)
    m, d = ema(c, n), mult * atr(df, _n(n))
    return in_atr(c - m + d, 2 * d, c),


def _bollinger(df, n, mult):
    c, n = _close(df), _n(n)
    return _band(roll(c, n), mult * _sd(c, n))


def squeeze_fire(df, n=20, bands=2.0, channel=1.5):
    c, n = _close(df), _n(n)
    m, s = roll(c, n), _sd(c, n)
    r = roll(talib.TRANGE(*hlc(df)), n)
    x = apart(s * bands, r * channel)
    on, off = x < 0, x >= 0
    fire = np.r_[False, on[:-1]] & off
    return np.where(fire, _sgn(c, m), 0.0),


def band_touch(df, n=20, mult=2.0):
    h, low, _ = hlc(df)
    a, _, b = _bollinger(df, n, mult)
    x, y = apart(low, b), apart(h, a)
    dn = (x <= 0) & (_back(x, 1) > 0)
    up = (y >= 0) & (_back(y, 1) < 0)
    return dn.astype(float) - up,


def band_return(df, n=20, mult=2.0):
    c = _close(df)
    a, _, b = _bollinger(df, n, mult)
    x, y = apart(c, b), apart(c, a)
    return ((_back(x, 1) < 0) & (x >= 0)).astype(float) - ((_back(y, 1) > 0) & (y <= 0)),


def band_break(df, n=20, mult=2.0):
    c = _close(df)
    a, _, b = _bollinger(df, n, mult)
    x, y = apart(c, b), apart(c, a)
    return ((_back(y, 1) <= 0) & (y > 0)).astype(float) - ((_back(x, 1) >= 0) & (x < 0)),


def band_walk(df, n=20, bars=4):
    c = _close(df)
    a, _, b = _bollinger(df, n, 1.0)
    up, dn = (roll(x.astype(float), _n(bars, 1), "min") for x in (apart(c, a) > 0, apart(c, b) < 0))
    return np.nan_to_num(up) - np.nan_to_num(dn),


# ---------------------------------------------------------------- crossings and ribbons

def golden_cross(df, fast=50, slow=200):
    c = _close(df)
    return _sgn(sma(c, fast), sma(c, slow)),


@njit(cache=True)
def _crossings(s):
    """Bars since the last change of sign (signed, 1 on the bar of the change), and the change itself."""
    age, event = np.full(len(s), np.nan), np.zeros(len(s))
    last, k = 0.0, 0
    for i in range(len(s)):
        if s[i] != 0 and s[i] != last:
            if last != 0:
                k, event[i] = 1, s[i]
            last = s[i]
        elif k:
            k += 1
        if k:
            age[i] = last * k
    return age, event


def cross_age(df, fast=20, slow=50):
    c = _close(df)
    return _crossings(_sgn(sma(c, fast), sma(c, slow)))[0],


def ema_cross(df, fast=9, slow=21):
    c = _close(df)
    return _crossings(_sgn(ema(c, fast), ema(c, slow)))[1],


def cross_price(df, fast=10, slow=20):
    c, p, q = _close(df), _n(fast), _n(slow, 3)
    if p == q:
        q += 1
    a, b = roll(c, p - 1, "sum"), roll(c, q - 1, "sum")
    return (p * b - q * a) / (q - p),


def ma_gap(df, fast=20, slow=50):
    c = _close(df)
    return in_atr(apart(ema(c, fast), ema(c, slow)), atr(df, 14), c),


def above_count(df):
    c = _close(df)
    m = np.array([sma(c, n) for n in (10, 20, 50, 100, 200)])
    return np.where(np.isnan(m).any(axis=0), np.nan, (_sgn(c, m) > 0).sum(axis=0)),


def _ribbon(df):
    return np.array([ema(_close(df), n) for n in range(20, 56, 5)])


def ribbon_width(df):
    m = _ribbon(df)
    return 100 * (m.max(axis=0) - m.min(axis=0)) / _close(df),


def ribbon_order(df):
    m = _ribbon(df)
    a, b = np.triu_indices(len(m), 1)
    return np.where(np.isnan(m).any(axis=0), np.nan, 100 * _sgn(m[a], m[b]).mean(axis=0)),


def guppy_osc(df, signal=13):
    c = _close(df)
    a, b = (np.sum([ema(c, n) for n in g], axis=0) for g in ((3, 5, 8, 10, 12, 15), (30, 35, 40, 45, 50, 60)))
    line = 100 * (a / b - 1)
    return line, ema(line, signal)


def daily_average(df, days=20):
    k = period(df, "day")
    d = df["close"].groupby(k).last().rolling(_n(days, 1)).mean().shift()
    return d.reindex(k).to_numpy("float64"),


def above_share(df, n=50, window=50):
    c = _close(df)
    m = sma(c, n)
    return 100 * roll(np.where(np.isnan(m), np.nan, _sgn(c, m) > 0), _n(window)),


def _rainbow(df):
    x, out = _close(df), []
    for _ in range(10):
        x = roll(x, 2)
        out.append(x)
    return out


def rainbow(df):
    return tuple(_rainbow(df))


def _bbi(df):
    return sum(sma(_close(df), n) for n in (3, 6, 12, 24)) / 4


def bbi(df):
    return _bbi(df),


def bbi_bands(df, n=11, mult=6.0):
    m = _bbi(df)
    return _band(m, mult * _sd(m, _n(n), 1))


def ti65(df, fast=7, slow=65):
    c = _close(df)
    return 100 * sma(c, fast) / sma(c, slow),


def vegas(df):
    return tuple(ema(_close(df), n) for n in (12, 144, 169, 576, 676))


def ema_cloud(df, fast=34, slow=50):
    a, b, c = ema(_mid(df), fast), ema(_mid(df), slow), _close(df)
    return a, b, np.where((c > a) & (c > b), 1.0, np.where((c < a) & (c < b), -1.0, 0.0))


def stage(df, n=150, lag=20):
    c, m = _close(df), sma(_close(df), n)
    old = _back(m, _n(lag, 1))
    up, above = _sgn(m, old) > 0, _sgn(c, m) > 0
    s = np.where(above, np.where(up, 2.0, 1.0), np.where(up, 3.0, 4.0))
    s = np.where(np.isnan(old), np.nan, s)
    return s, np.where(s == 2, 1.0, np.where(s == 4, -1.0, 0.0))


def template(df):
    h, low, c = hlc(df)
    a, b, z = (sma(c, n) for n in (50, 150, 200))
    old = _back(z, 22)
    hi, lo = roll(h, 250, "max"), roll(low, 250, "min")
    def over(x, y):
        return _sgn(x, y) > 0
    rules = (over(c, b) & over(c, z), over(b, z), over(z, old), over(a, b) & over(a, z), over(c, a), c >= 1.3 * lo, c >= .75 * hi)
    return np.where(np.isnan(old) | np.isnan(hi), np.nan, np.sum(rules, axis=0)),


# ---------------------------------------------------------------- differences of averages

def hull_macd(df, fast=12, slow=26, signal=9):
    c = _close(df)
    return _macd(_hma(c, fast) - _hma(c, slow), signal)


def kama_macd(df, fast=12, slow=26, signal=9):
    c = _close(df)
    return _macd(talib.KAMA(c, _n(fast)) - talib.KAMA(c, _n(slow)), signal)


def dema_macd(df, fast=12, slow=26, signal=9):
    c = _close(df)
    return _macd(_dema(c, fast) - _dema(c, slow), signal, _dema)


def macd_colour(df, fast=12, slow=26, signal=9):
    c = _close(df)
    x = _macd(ema(c, fast) - ema(c, slow), signal)[2]
    x = np.where(np.abs(x) > 1e-9 * c, x, 0 * x)
    d = x - _back(x, 1)
    up = d > 1e-9 * c
    dn = d < -1e-9 * c
    out = np.where(x > 0, np.where(up, 2.0, 1.0), np.where(x < 0, np.where(dn, -2.0, -1.0), 0.0))
    return np.where(np.isnan(d), np.nan, out), in_atr(np.where(np.abs(d) > 1e-9 * c, d, 0 * d), atr(df, 14), c)


def elliott(df, fast=5, slow=35):
    c = _close(df)
    return 100 * (sma(c, fast) - sma(c, slow)) / c,


def madh(df, fast=8, cycle=27):
    fast = _n(fast)
    a, b = hann(df, fast)[0], hann(df, int(fast + _n(cycle) / 2))[0]
    return 100 * (a / b - 1),


def mac_z(df, fast=12, slow=25, signal=9):
    c, v = col(df, "close", "volume")
    slow = _n(slow)
    m = _vw(c, v, slow)
    a, b = np.sqrt(roll((c - m) ** 2, slow)), _sd(c, slow)
    a, b = (np.where(x <= 1e-12 * c, 0.0, x) for x in (a, b))
    return _macd(div(c - m, a) + div(sma(c, fast) - sma(c, slow), b), signal, lambda x, n: roll(x, _n(n)))


# ---------------------------------------------------------------- candles rebuilt from averages

def reg_candles(df, n=11, signal=11):
    x = [_reg(y, _n(n))[1] for y in col(df, "open", "high", "low", "close")]
    return *x, sma(x[3], signal)


# ---------------------------------------------------------------- entries built on one average

@njit(cache=True)
def _turn(h, low, e):
    side = np.zeros(len(h))
    want, level = 0.0, np.nan
    for i in range(2, len(h)):
        if np.isnan(e[i - 2]):
            continue
        eps = 1e-9 * e[i]
        now = 1.0 if e[i] - e[i - 1] > eps else -1.0 if e[i] - e[i - 1] < -eps else 0.0
        old = 1.0 if e[i - 1] - e[i - 2] > eps else -1.0 if e[i - 1] - e[i - 2] < -eps else 0.0
        if now != 0 and old == -now:
            want, level = now, h[i] if now > 0 else low[i]
        elif want != 0 and now == -want:
            want = 0.0
        elif want > 0 and h[i] > level:
            side[i], want = 1.0, 0.0
        elif want < 0 and low[i] < level:
            side[i], want = -1.0, 0.0
    return side


def setup_91(df, n=9):
    h, low, c = hlc(df)
    return _turn(h, low, ema(c, n)),


@njit(cache=True)
def _grail(h, low, e, adx, up, dn, level, wait):
    side = np.zeros(len(h))
    want, at = 0.0, 0
    for i in range(1, len(h)):
        if np.isnan(adx[i]) or np.isnan(e[i - 1]):
            continue
        if want > 0 and i - at <= wait and h[i] > h[at]:
            side[i], want = 1.0, 0.0
        elif want < 0 and i - at <= wait and low[i] < low[at]:
            side[i], want = -1.0, 0.0
        if adx[i] > level and adx[i] > adx[i - 1]:
            if up[i] > dn[i] and low[i] <= e[i] and low[i - 1] > e[i - 1]:
                want, at = 1.0, i
            elif dn[i] > up[i] and h[i] >= e[i] and h[i - 1] < e[i - 1]:
                want, at = -1.0, i
    return side


def holy_grail(df, n=20, period=14, level=30.0, wait=5):
    h, low, c = hlc(df)
    k = _n(period)
    return _grail(h, low, ema(c, n), talib.ADX(h, low, c, k), talib.PLUS_DI(h, low, c, k), talib.MINUS_DI(h, low, c, k), level, _n(wait, 1)),


@njit(cache=True)
def _nrtr(c, k):
    line, side = np.full(len(c), np.nan), np.zeros(len(c))
    s, top = 1.0, c[0]
    for i in range(len(c)):
        if s > 0:
            top = max(top, c[i])
            if c[i] < top * (1 - k):
                s, top = -1.0, c[i]
        else:
            top = min(top, c[i])
            if c[i] > top * (1 + k):
                s, top = 1.0, c[i]
        line[i], side[i] = top * (1 - s * k), s
    return line, side


def nrtr(df, pct=2.0):
    return _nrtr(_close(df), min(50.0, max(.01, pct)) / 100)


def atr_bands(df, n=14, mult=2.0):
    return _band(_close(df), mult * atr(df, _n(n)))


def auto_envelope(df, n=22, window=100, mult=2.7):
    c = _close(df)
    m = ema(c, n)
    return _band(m, m * mult * np.sqrt(roll((c / m - 1) ** 2, _n(window))))


@njit(cache=True)
def _share_below(x, n):
    out = np.full(len(x), np.nan)
    for i in range(n, len(x)):
        k = 0
        for j in range(1, n + 1):
            if np.isnan(x[i - j]):
                k = -1
                break
            k += x[i - j] <= x[i] + 1e-12
        if k >= 0:
            out[i] = 100 * k / n
    return out


def bbw_percentile(df, n=13, window=252):
    c, n = _close(df), _n(n)
    return _share_below(_sd(c, n) / roll(c, n), _n(window)),


def macd_leader(df, fast=12, slow=26):
    c = _close(df)
    return _dema(c, fast) - _dema(c, slow), ema(c, fast) - ema(c, slow)


@njit(cache=True)
def _ha_open(o, c, hc):
    out = np.full(len(o), np.nan)
    y = np.nan
    for i in range(len(o)):
        if np.isnan(hc[i]):
            continue
        y = (o[i] + c[i]) / 2 if np.isnan(y) else (y + hc[i - 1]) / 2
        out[i] = y
    return out


def smoothed_ha(df, n=10, smooth=10):
    o, h, low, c = (ema(x, n) for x in col(df, "open", "high", "low", "close"))
    hc = (o + h + low + c) / 4
    ho = _ha_open(o, c, hc)
    x = [ema(y, smooth) for y in (ho, np.maximum(h, np.maximum(ho, hc)), np.minimum(low, np.minimum(ho, hc)), hc)]
    return *x, _sgn(x[3], x[0])


# ---------------------------------------------------------------- the catalogue

_SMA = " SMA(x, n) : moyenne simple des n dernières valeurs, vide tant qu'il en manque une (n ramené à 2 au minimum)."
_EMA = (
    " EMA(x, n) : poids a = 2 / (n + 1), y = a × x + (1 - a) × y[1], démarrée sur la n-ième valeur connue de x par la moyenne simple de ses n premières "
    "valeurs connues, "
        "vide avant (n ramené à 2 au minimum).")
_WMA = " WMA(x, n) : poids n pour la valeur la plus récente, puis n - 1, jusqu'à 1 pour la plus ancienne, divisés par leur somme (n ramené à 2 au minimum)."
_ATR = (
    " ATR(n) : amplitude vraie = max(plus haut, clôture[1]) - min(plus bas, clôture[1]), connue à partir de la barre 1. Première valeur à la barre n = "
    "moyenne simple des n premières "
        "amplitudes vraies, puis ATR = (ATR[1] × (n - 1) + amplitude vraie) / n.")
_SD = " Écart type : celui de la population (division par n), autour de la moyenne simple de la même fenêtre."
_REG = " Droite de régression : moindres carrés des n dernières clôtures sur le numéro de barre."
_ADX = (" ADX : u = plus haut - plus haut[1], d = plus bas[1] - plus bas. M- = d si d > 0 et d > u, sinon 0. M+ = u si u > 0 et u > d, sinon 0. "
        "V = max(plus haut, clôture[1]) - min(plus bas, clôture[1]). Pour chacune des trois séries et N = period, S = somme des barres 1 à N - 1, "
        "puis à partir de la barre N, S = S[1] - S[1] / N + x. DI+ = 100 × S(M+) / S(V), DI- = 100 × S(M-) / S(V), 0 si S(V) est nul. "
        "DX = 100 × abs(DI+ - DI-) / (DI+ + DI-), à partir de la barre N, valeur précédente si le diviseur est nul. "
        "ADX = moyenne simple des N premiers DX à la barre 2 × N - 1, puis (ADX[1] × (N - 1) + DX) / N.")
_TIE = " Deux valeurs qui diffèrent de moins de 1e-9 fois la seconde sont comptées égales."
_FULL = " Vide tant que la fenêtre n'est pas complète. La barre 0 est la première barre."
_LEVEL = ("level",)
_ABOVE = "Un prix au-dessus de la ligne indique une tendance haussière, au-dessous une tendance baissière."


def _line(name, label, params, fn, what, formula, words="", read=_ABOVE):
    return Entry(name, label, O, params, ("line",), True, fn, what, read, formula, words, _LEVEL)


def _weights(name, label, n, fn, what, w, words, least=2):
    return _line(name, label, {"n": n}, fn, what,
                 f"Moyenne pondérée des n dernières clôtures, k = 0 pour la barre actuelle et k = n - 1 pour la plus ancienne. Poids : {w} "
                 f"Résultat = somme(poids × clôture) / somme(poids). n ramené à {least} au minimum.{_FULL}", words)


def _channel(name, label, params, fn, what, read, formula, words="", outputs=BAND, stance=("level", 1), off=()):
    return Entry(name, label, H, params, outputs, True, fn, what, read, formula, words, stance, off)


LIST: list[Entry] = [
    # fixed weights
    _weights("PASCALMA", "Pascal Weighted Moving Average", 20, pascal, "Moyenne dont les poids suivent une ligne du triangle de Pascal, forts au milieu de la fenêtre.",
             "coefficient binomial C(n - 1, k).", "pascal, pwma, triangle de pascal, binomial moving average, moyenne binomiale"),
    _weights("FIBMA", "Fibonacci Weighted Moving Average", 10, fibonacci, "Moyenne dont les poids suivent la suite de Fibonacci, presque tout sur les dernières barres.",
             "suite de Fibonacci F1 = 1, F2 = 1, F3 = 2, F4 = 3..., le poids de k est F(n - k), donc F(n) pour la barre actuelle.",
             "fibonacci weighted, fwma, moyenne fibonacci"),
    _weights("HAMMINGMA", "Hamming Window Moving Average", 20, hamming, "Moyenne lissée par la fenêtre de Hamming du traitement du signal.",
             "0,54 - 0,46 × cos(2 × pi × k / (n - 1)).", "hamming, fenêtre de hamming, hamming filter"),
    _weights("HANNMA", "Hann Window Moving Average", 20, hann, "Moyenne lissée par la fenêtre de Hann, très douce et sans à-coups.",
             "1 - cos(2 × pi × (k + 1) / (n + 1)), version de John Ehlers sans poids nul aux bords.", "hann, hanning, fenêtre de hann, ehlers hann window"),
    _weights("BLACKMANMA", "Blackman Window Moving Average", 20, blackman, "Moyenne lissée par la fenêtre de Blackman, concentrée au milieu de la période.",
             "0,42 - 0,5 × cos(2 × pi × k / (n - 1)) + 0,08 × cos(4 × pi × k / (n - 1)).", "blackman, fenêtre de blackman", 3),
    _weights("EPANMA", "Epanechnikov Kernel Moving Average", 20, epanechnikov, "Moyenne à noyau d'Epanechnikov, le poids baisse en parabole avec l'âge de la barre.",
             "1 - (k / n)².", "epanechnikov, epma, noyau parabolique, epanechnikov kernel"),
    _weights("SQRTWMA", "Square Root Weighted Moving Average", 20, root_wma,
        "Moyenne pondérée par la racine carrée du rang, entre la moyenne simple et la moyenne pondérée.",
             "racine carrée de (n - k).", "square root weighted, srwma, racine carrée, moyenne racine"),
    _weights("SQUAREWMA", "Parabolic Weighted Moving Average", 20, square_wma, "Moyenne pondérée par le carré du rang, plus rapide que la moyenne pondérée classique.",
             "(n - k)².", "parabolic weighted, squared weighted, pwma, swma carré, moyenne parabolique, moyenne au carré"),
    _weights("CUBEDWMA", "Cubed Weighted Moving Average", 20, cube_wma, "Moyenne pondérée par le cube du rang, très proche des dernières clôtures.",
             "(n - k)³.", "cubed weighted, cwma, cubic weighted, moyenne au cube"),
    _line("SYMWMA", "Symmetrically Weighted Moving Average", {}, symmetric, "Moyenne très courte de quatre clôtures avec des poids symétriques.",
          "(clôture + 2 × clôture[1] + 2 × clôture[2] + clôture[3]) / 6. Vide sur les barres 0 à 2.", "symmetrically weighted, swma 4, moyenne symétrique, 1 2 2 1"),
    _line("NADARAYA", "Nadaraya-Watson Kernel (non repainting)", {"h": 8.0, "n": 50}, nadaraya,
        "Régression à noyau gaussien calculée seulement avec le passé, sans repeinture.",
          "Moyenne pondérée des n dernières clôtures, poids exp(-k² / (2 × h²)) avec k = 0 pour la barre actuelle, divisée par la somme des poids. h ramené à "
          f"0,1 au minimum, n à 2.{_FULL}",
          "nadaraya watson, nadarya, gaussian kernel, noyau gaussien, kernel regression, nwe, gaussian moving average"),
    _line("RQKERNEL", "Rational Quadratic Kernel (non repainting)", {"h": 8.0, "weight": 1.0, "n": 50}, rational,
        "Régression à noyau rationnel quadratique, qui garde plus de mémoire que le noyau gaussien.",
          "Moyenne pondérée des n dernières clôtures, poids (1 + k² / (2 × weight × h²)) puissance (-weight), k = 0 pour la barre actuelle, divisée par la somme "
          f"des poids. h ramené à 0,1 au minimum, weight à 0,01, n à 2.{_FULL}",
          "rational quadratic kernel, noyau rationnel, kernel regression"),
    _line("POLYREG", "Polynomial Regression End Point", {"n": 30, "degree": 2}, polynomial, "Dernier point d'une courbe polynomiale ajustée sur les dernières clôtures.",
          "À chaque barre, ajustement par moindres carrés non pondérés d'un polynôme de degré degree sur les n dernières clôtures, valeur du polynôme à la barre "
          f"actuelle. degree limité entre 1 et 5, n ramené à degree + 2 au minimum. Identique au point final d'un filtre de Savitzky-Golay.{_FULL}",
          "savitzky golay, savitsky, sgf, polynomial regression, régression polynomiale, quadratic regression, cubic regression, parabole, lissage polynomial"),
    _line("LOWESS", "LOWESS End Point", {"n": 30}, lowess, "Dernier point d'une droite ajustée localement, où les barres anciennes comptent peu.",
          "Droite de moindres carrés pondérés sur les n dernières clôtures, k = 0 pour la barre actuelle, poids (1 - (k / n)³)³. La valeur est celle de la "
          f"droite en k = 0. Une seule passe, sans repondération robuste. n ramené à 4 au minimum.{_FULL}",
          "lowess, loess, local regression, régression locale, tricube"),
    _line("IE2", "Tillson IE/2", {"n": 20}, regression_ie2,
        "Moyenne de Tim Tillson à mi-chemin entre une moyenne simple avancée de sa pente et une droite de régression.",
          f"(pente + SMA(clôture, n) + valeur de la droite à la barre actuelle) / 2, la pente étant celle de la droite de régression, par barre.{_REG}{_SMA}{_FULL}",
          "tillson, ie/2, ilrs, integral of linear regression slope, tilt, tilted average"),
    _line("ZLSMA", "Zero Lag Least Squares Moving Average", {"n": 32}, zlsma, "Droite de régression corrigée de son retard, très réactive.",
          "L = valeur à la barre actuelle de la droite de régression des n dernières clôtures. Même opération sur les n dernières valeurs de L, notée LL. "
          f"Résultat = 2 × L - LL.{_REG} n ramené à 2 au minimum. Vide avant la barre 2 × n - 2.",
          "zlsma, zero lag lsma, zero lag linear regression, moindres carrés sans retard"),

    # robust
    _line("TRIMMEAN", "Trimmed Mean", {"n": 20, "cut": 3}, trimmed, "Moyenne des dernières clôtures sans les plus hautes ni les plus basses.",
          "Trier les n dernières clôtures, retirer les cut plus grandes et les cut plus petites, moyenne simple du reste. cut limité entre 0 et la partie "
          f"entière de (n - 1) / 2, n ramené à 2 au minimum.{_FULL}",
          "trimmed mean, moyenne tronquée, moyenne élaguée, truncated mean"),
    _line("WINSORMEAN", "Winsorised Mean", {"n": 20, "cut": 3}, winsorised, "Moyenne où les clôtures extrêmes sont ramenées à la valeur ordinaire la plus proche.",
          "Trier les n dernières clôtures, remplacer chacune des cut plus petites par la valeur de rang cut + 1 et chacune des cut plus grandes par la valeur de "
          f"rang n - cut, puis moyenne simple des n valeurs. cut limité entre 0 et la partie entière de (n - 1) / 2, n ramené à 2 au minimum.{_FULL}",
          "winsorized mean, winsorised, winsor, moyenne winsorisée"),
    _line("HODGESLEHMANN", "Hodges-Lehmann Average", {"n": 11}, hodges, "Médiane de toutes les moyennes de deux clôtures de la fenêtre, peu sensible aux mèches.",
          "Sur les n dernières clôtures, former (x_i + x_j) / 2 pour toutes les paires i <= j, i = j compris, puis en prendre la médiane (moyenne des deux "
          f"valeurs centrales si leur nombre est pair). n ramené à 2 au minimum.{_FULL}",
          "hodges lehmann, walsh averages, médiane des moyennes, robust average"),
    _line("HARMEAN", "Harmonic Moving Average", {"n": 20}, harmonic, "Moyenne harmonique des clôtures, toujours un peu sous la moyenne simple.",
          f"n / somme(1 / clôture) sur les n dernières barres. n ramené à 2 au minimum.{_FULL}", "harmonic mean, hama, moyenne harmonique"),
    _line("RMSMEAN", "Quadratic Mean", {"n": 20}, quadratic, "Moyenne quadratique des clôtures, toujours un peu au-dessus de la moyenne simple.",
          f"Racine carrée de la moyenne simple des clôtures au carré sur n barres. n ramené à 2 au minimum.{_FULL}",
          "root mean square, rms, qma, moyenne quadratique, quadratic mean"),

    # exponential family
    _line("MULTIEMA", "Multiple Smoothed EMA", {"n": 10, "passes": 2}, multi_ema, "Moyenne exponentielle appliquée plusieurs fois de suite, plus douce et plus lente.",
          f"EMA(n) de la clôture, puis EMA(n) du résultat, au total passes fois (2 par défaut, limité entre 1 et 10).{_EMA}",
          "double smoothed ema, triple smoothed, ema of ema, dsema, tsema, double lissage, triple lissage"),
    _line("MCNICHOLL", "McNicholl EMA", {"n": 20}, mcnicholl, "Moyenne exponentielle corrigée de son retard par Dennis McNicholl.",
          f"E1 = EMA(clôture, n), E2 = EMA(E1, n), a = 2 / (n + 1). Résultat = ((2 - a) × E1 - E2) / (1 - a).{_EMA}", "mcnicholl, mc nicholl, mnma, better bollinger"),
    _line("GDEMA", "Generalised DEMA", {"n": 20, "v": 0.7}, gdema, "Réglage entre l'EMA et la DEMA, brique de base de la moyenne T3.",
          f"E1 = EMA(clôture, n), E2 = EMA(E1, n). Résultat = (1 + v) × E1 - v × E2. v = 0 donne l'EMA, v = 1 donne la DEMA. Version de Tim Tillson.{_EMA}",
          "generalized dema, gd, tillson gd, dema généralisée"),
    _line("ZLTEMA", "Zero Lag TEMA", {"n": 20}, zltema, "Moyenne triple exponentielle corrigée une seconde fois de son retard.",
          f"TEMA(x) = 3 × E1 - 3 × E2 + E3 avec E1 = EMA(x, n), E2 = EMA(E1, n), E3 = EMA(E2, n). Résultat = 2 × TEMA(clôture) - TEMA(TEMA(clôture)).{_EMA}",
          "zero lag tema, zltema, tema sans retard, vervoort"),
    _line("QEMA", "Quadruple Exponential Moving Average", {"n": 20}, qema, "Suite logique de la DEMA et de la TEMA avec quatre lissages, très nerveuse.",
          f"E1 = EMA(clôture, n), E2 = EMA(E1, n), E3 = EMA(E2, n), E4 = EMA(E3, n). Résultat = 4 × E1 - 6 × E2 + 4 × E3 - E4.{_EMA}", "quadruple ema, qema, quad ema"),
    _line("REMA", "Regularised EMA", {"n": 20, "weight": 0.5}, rema, "Moyenne exponentielle qui pénalise les changements de pente pour rester lisse.",
          "a = 2 / (n + 1), L = weight. y = (y[1] × (1 + 2 × L) + a × (clôture - y[1]) - L × y[2]) / (1 + L). Démarrage : y = clôture aux barres 0 et 1. Vide "
          "avant la barre n - 1. n ramené à 2 au minimum, weight à 0. Version de Chris Satchwell.",
          "regularized ema, rema, satchwell, ema régularisée"),
    _line("RMTA", "Recursive Moving Trendline", {"n": 21}, rmta, "Droite de tendance récursive de Dennis Meyers, qui extrapole la prochaine clôture.",
          "a = 2 / (n + 1). B = (1 - a) × B[1] + clôture. y = (1 - a) × y[1] + a × (clôture + B - B[1]). Démarrage à la barre 0 : B = clôture / a et y = "
          "clôture. Vide avant la barre n - 1. n ramené à 2 au minimum.",
          "recursive moving trendline, rmta, rmto, meyers"),
    _line("AHRENS", "Ahrens Moving Average", {"n": 20}, ahrens, "Moyenne de Richard Ahrens, lissée par sa propre valeur d'il y a n barres.",
          "Pour les barres 0 à n - 1 : y = moyenne simple des clôtures depuis la barre 0. Ensuite y = y[1] + (clôture - (y[1] + y[n]) / 2) / n. Vide avant la "
          "barre n - 1. n ramené à 2 au minimum.", "ahrens, ahma, aria"),
    _line("DAMPEDHOLT", "Damped Trend Holt Average", {"alpha": 0.2, "beta": 0.1, "phi": 0.9}, damped,
        "Lissage de Holt dont la pente s'amortit, pour ne pas dépasser les retournements.",
          "Niveau N = alpha × clôture + (1 - alpha) × (N[1] + phi × P[1]). Pente P = beta × (N - N[1]) + (1 - beta) × phi × P[1]. Démarrage à la barre 0 : N = "
          "clôture, P = 0. Résultat = N, vide sur les barres 0 à 19. alpha, beta et phi limités entre 0,001 et 1.",
          "holt, damped trend, double exponential smoothing, lissage de holt, gardner"),
    _line("HWMA", "Holt-Winters Moving Average", {"na": 0.2, "nb": 0.1, "nc": 0.1}, hwma, "Moyenne qui suit à la fois le niveau, la vitesse et l'accélération du prix.",
          "F = (1 - na) × (F[1] + V[1] + 0,5 × A[1]) + na × clôture. V = (1 - nb) × (V[1] + A[1]) + nb × (F - F[1]). A = (1 - nc) × A[1] + nc × (V - V[1]). "
          "Démarrage à la barre 0 : F = clôture, V = 0, A = 0. Résultat = F + V + 0,5 × A, vide sur les barres 0 à 19. na, nb et nc limités entre 0,001 et 1.",
          "holt winters, holt winter, hwma, triple exponential smoothing, lissage holt-winters"),
    Entry("ZLEC", "Ehlers Error Correcting Average", O, {"n": 20}, ("line", "ema"), True, error_corrected,
        "Moyenne exponentielle qui choisit à chaque barre le gain qui réduit le plus son erreur.",
          "La ligne au-dessus de l'EMA indique une hausse, au-dessous une baisse.",
          "E = EMA(clôture, n), a = 2 / (n + 1). Pour g de -5,0 à 5,0 par pas de 0,1 : z = a × (E + g × (clôture - y[1])) + (1 - a) × y[1]. Garder le z le plus "
          "proche de la clôture (en cas d'égalité, le premier g rencontré en montant). y = z. Démarrage : y = E sur la première barre où E est connue. Sorties : "
          f"y et E. Version de John Ehlers et Ric Way.{_EMA}",
          "zero lag ehlers, error correcting, ehlers way, ec, ema corrigée", ("pair", 0, 1)),

    # volume
    _line("VWHMA", "Volume Weighted Hull Moving Average", {"n": 20}, vwhma, "Moyenne de Hull où les barres à fort volume comptent davantage.",
          "V(x, n) = somme(x × volume) / somme(volume) sur n barres. D = 2 × V(clôture, partie entière de n / 2) - V(clôture, n). Résultat = V(D, partie entière "
          f"de racine(n), 2 au minimum). n ramené à 4 au minimum. Vide si le volume de la fenêtre est nul.{_FULL}",
          "volume weighted hull, vwhma, hull volume"),
    _line("VWEMA", "Volume Weighted EMA", {"n": 20}, vwema, "Moyenne exponentielle pondérée par le volume de chaque barre.",
          f"EMA(clôture × volume, n) / EMA(volume, n). Vide si le dénominateur est nul.{_EMA}", "volume weighted ema, vwema, ema volume"),
    _line("ARMSMA", "Volume Adjusted Moving Average (Arms)", {"n": 20, "factor": 0.67}, arms,
        "Moyenne qui compte en unités de volume plutôt qu'en barres, selon l'idée de Richard Arms.",
          "U = factor × moyenne simple du volume sur 50 barres, prise à la barre actuelle (factor ramené à 0,01 au minimum). En partant de la barre actuelle et "
          "en remontant, chaque barre a le poids volume / U, jusqu'à ce que la somme des poids atteigne n, le dernier poids étant coupé pour tomber juste sur n. "
          "Résultat = somme(poids × clôture) / n. Poids fractionnaires, sans arrondi. Vide si U est nul ou inconnu, ou si 10 × n barres (ou le début des "
          "données) ne suffisent pas. n ramené à 2 au minimum.",
          "volume adjusted moving average, arms, vama volume, equivolume average"),

    # adaptive
    _line("VAMA", "Volatility Adjusted Moving Average", {"n": 50, "look": 10}, vama, "Moyenne exponentielle déplacée vers le milieu des écarts récents du prix.",
          "E = EMA(clôture, n), D = clôture - E. Résultat = E + (plus grand D + plus petit D) / 2 sur look barres, D devant être connu sur toutes. look ramené à "
          f"2 au minimum. Version de Joris Duyck.{_EMA}",
          "volatility adjusted, vama, duyck, volatilité ajustée"),
    _line("ATRMA", "ATR Adaptive EMA", {"n": 20}, atr_adaptive, "Moyenne exponentielle qui accélère quand la volatilité est haute dans sa fourchette récente.",
          "k = (ATR(n) - son minimum sur n barres) / (son maximum - son minimum sur n barres), 0 si maximum et minimum sont égaux. Longueur L = n × (1 - k / 2), "
          "a = 2 / (L + 1). y = a × clôture + (1 - a) × y[1]. Démarrage : y = clôture sur la première barre où k est connu, vide avant. n ramené à 2 au "
          f"minimum.{_ATR}",
          "atr adaptive, ema adaptive volatilité, atr ema"),
    _line("ADXVMA", "ADX Variable Moving Average", {"n": 6}, adxvma, "Moyenne qui reste plate sans tendance et avance quand une force directionnelle apparaît.",
          "k = 1 / n. Tous les états valent 0 à la barre 0 et y = clôture. À partir de la barre 1 : P = (1 - k) × P[1] + k × max(clôture - clôture[1], 0). M "
          "pareil avec max(clôture[1] - clôture, 0). S = P + M. DP = (1 - k) × DP[1] + k × P / S. DM = (1 - k) × DM[1] + k × M / S. I = (1 - k) × I[1] + k × "
          "abs(DP - DM) / (DP + DM). Une division par zéro vaut 0. V = (I - min(I)) / (max(I) - min(I)) sur les n dernières barres, barre 0 comprise (moins au "
          "début), 0 si l'écart ne dépasse pas 1e-12. y = (1 - k × V) × y[1] + k × V × clôture. Vide avant la barre 2 × n. n ramené à 2 au minimum.",
          "adxvma, variable moving average, vma, moyenne variable, chande vma"),
    _line("VIDYASD", "VIDYA on Standard Deviation (1992)", {"n": 9, "ref": 30, "alpha": 0.2}, vidya_sd,
        "Première version de la moyenne de Chande, dont la vitesse suit le rapport de deux écarts types.",
          "k = écart type des clôtures sur n barres / écart type sur ref barres, 0 si ce dernier est nul. a = min(1, alpha × k), alpha limité entre 0,001 et 1. "
          f"y = a × clôture + (1 - a) × y[1]. Démarrage : y = clôture sur la première barre où k est connu, vide avant.{_SD}",
          "vidya standard deviation, vidya 1992, chande, moyenne dynamique"),
    Entry("CMAUHL", "Uhl Corrected Moving Average", O, {"n": 20}, ("average", "price"), True, uhl,
        "Moyenne corrigée d'Andreas Uhl, qui ne bouge que si l'écart dépasse le bruit habituel.",
          "La ligne du prix corrigé au-dessus de celle de la moyenne corrigée indique une hausse, au-dessous une baisse.",
          "V = variance des clôtures sur n barres (carré de l'écart type). Même recette pour x = SMA(clôture, n), sortie average, et pour x = clôture, sortie "
          f"price : e = (y[1] - x)². Si e > V, y = y[1] + (1 - V / e) × (x - y[1]), sinon y = y[1]. Démarrage : y = x à la barre n - 1, vide avant.{_SMA}{_SD}",
          "corrected moving average, uhl, cma, cts, corrected trend step, moyenne corrigée", ("pair", 1, 0)),
    _line("DSMA", "Deviation Scaled Moving Average", {"n": 40}, dsma,
        "Moyenne de John Ehlers qui accélère quand le mouvement est grand par rapport à son écart habituel.",
          "Z = clôture - clôture[2], 0 aux barres 0 et 1. a1 = exp(-1,414 × pi / (n / 2)), b1 = 2 × a1 × cos(1,414 × pi / (n / 2)). F = (1 - b1 + a1²) × (Z + "
          "Z[1]) / 2 + b1 × F[1] - a1² × F[2], F = 0 aux barres 0 et 1. R = racine de la moyenne simple de F² sur n barres. a = min(1, 5 / n × abs(F) / R), 0 si "
          "R ne dépasse pas 1e-12 fois la clôture (le plafond de 1 est un ajout, absent de l'original). y = a × clôture + (1 - a) × y[1]. Démarrage : y = "
          "clôture à la barre n - 1, vide avant. n ramené à 4 au "
          "minimum.",
          "deviation scaled, dsma, ehlers dsma"),
    _line("ARSI", "Adaptive RSI Average", {"n": 14}, arsi, "Moyenne qui accélère quand le RSI s'éloigne de 50 et se fige quand il y revient.",
          "RSI de Wilder sur n barres : première valeur à la barre n avec la moyenne simple des n premières hausses et des n premières baisses, puis lissage de "
          "Wilder m = (m[1] × (n - 1) + x) / n. RSI = 100 × H / (H + B), 0 si H + B est nul. a = 2 × abs(RSI / 100 - 0,5). y = a × clôture + (1 - a) × y[1]. "
          "Démarrage : y = clôture à la barre n, vide avant. n ramené à 2 au minimum.",
          "adaptive rsi, arsi, rsi adaptive moving average, ahrsi"),
    _line("LMSMA", "Adaptive Least Mean Squares Filter", {"n": 16, "mu": 0.2}, lms, "Filtre qui apprend ses poids barre après barre pour prévoir la prochaine clôture.",
          "À chaque barre i >= n - 1 : m = moyenne des n dernières clôtures, d_k = clôture[k] - m pour k = 0 à n - 1, prévision = m + somme(w_k × d_k). Avant de "
          "la calculer, si i >= n, mettre à jour les poids avec les d et la prévision de la barre i - 1 : e = clôture - prévision[1], w_k = 0,99 × (w_k + mu × e "
          "× d_k[1] / somme(d[1]²)), le terme en mu valant 0 si cette somme ne dépasse pas n × (1e-12 × m[1])². Poids de départ : 0. Sortie : la prévision faite "
          "à la barre i. mu limité entre 0 et 1, n ramené à 2 au minimum. Vide avant la barre n - 1.",
          "lms, nlms, least mean squares, filtre adaptatif, adaptive filter, moindres carrés adaptatifs"),

    # signal processing
    _line("SSF3", "Ehlers Three Pole Super Smoother", {"n": 20}, ssf3, "Filtre de John Ehlers à trois pôles, plus lisse que la version à deux pôles.",
          "a = exp(-pi / n), b = 2 × a × cos(1,738 × pi / n) en radians, c = a². y = (1 - b + c) × (1 - c) × clôture + (b + c) × y[1] - (c + b × c) × y[2] + c² "
          "× y[3]. Démarrage : y = clôture aux barres 0, 1 et 2. La clôture remplace ici le prix médian (plus haut + plus bas) / 2 de l'original. Vide avant la "
          "barre n - 1. n ramené à 4 au minimum.",
          "super smoother 3 poles, supersmoother, ehlers, trois pôles"),
    _line("BUTTER3", "Three Pole Butterworth Filter", {"n": 20}, butter3, "Filtre passe-bas de Butterworth à trois pôles, qui coupe nettement les cycles courts.",
          "a = exp(-pi / n), b = 2 × a × cos(1,738 × pi / n) en radians, c = a². y = (1 - b + c) × (1 - c) / 8 × (clôture + 3 × clôture[1] + 3 × clôture[2] + "
          "clôture[3]) + (b + c) × y[1] - (c + b × c) × y[2] + c² × y[3]. Démarrage : y = clôture aux barres 0, 1 et 2. La clôture remplace ici le prix médian "
          "(plus haut + plus bas) / 2 de l'original. Vide avant la barre n - 1. n ramené à 4 "
          "au minimum.",
          "butterworth, 3 pole butterworth, filtre passe-bas, low pass"),
    Entry("ITREND", "Ehlers Instantaneous Trend (2004)", O, {"alpha": 0.07}, ("line", "trigger"), True, itrend,
        "Ligne de tendance presque sans retard de John Ehlers, avec son déclencheur.",
          "Le déclencheur au-dessus de la ligne indique une hausse, au-dessous une baisse.",
          "p = (plus haut + plus bas) / 2, a = alpha limité entre 0,001 et 1. y = (a - a² / 4) × p + 0,5 × a² × p[1] - (a - 0,75 × a²) × p[2] + 2 × (1 - a) × "
          "y[1] - (1 - a)² × y[2]. Démarrage : y = p aux barres 0 et 1, puis y = (p + 2 × p[1] + p[2]) / 4 aux barres 2 à 5. Déclencheur = 2 × y - y[2]. La "
          "ligne est vide avant la barre 6, le déclencheur avant la barre 8.",
          "instantaneous trendline, itl, itrend, ehlers trendline, cybernetic analysis", ("pair", 1, 0)),
    _line("ONEEURO", "One Euro Filter", {"cutoff": 0.02, "beta": 0.05, "speed": 0.1}, one_euro,
        "Filtre qui lisse beaucoup quand le prix bouge peu et suit de près quand il accélère.",
          "Pas de temps = 1 barre, g(f) = 1 / (1 + 1 / (2 × pi × f)). Vitesse v = v[1] + g(speed) × (100 × (clôture / y[1] - 1) - v[1]). f = cutoff + beta × "
          "abs(v). y = y[1] + g(f) × (clôture - y[1]). Démarrage à la barre 0 : y = clôture, v = 0. Vide sur les barres 0 à 19. cutoff et speed ramenés à 0,0001 "
          "au minimum, beta à 0. La vitesse est mesurée en % par rapport à la valeur filtrée pour ne pas dépendre du niveau du prix. Filtre de Casiez, Roussel "
          "et Vogel.",
          "1 euro filter, 1€ filter, one euro, filtre un euro"),
    _line("KALMAN", "Kalman Filter (local level)", {"n": 20, "q": 0.05}, kalman, "Filtre de Kalman qui se fie moins aux barres larges et bruitées.",
          "Travail sur x = ln(clôture). Bruit de mesure R = ln(plus haut / plus bas)² / (4 × ln 2). Bruit du niveau Q = q × moyenne simple de R sur n barres (q "
          "ramené à 0,000001 au minimum, n à 2). P = P[1] + Q, K = P / (P + R), 1 si P + R est nul, y = y[1] + K × (x - y[1]), puis P = (1 - K) × P. Démarrage à "
          "la barre n - 1 : y = x et P = R. Résultat = exp(y), vide avant.",
          "kalman, filtre de kalman, kalman filter, kallman, local level"),
    _line("OPTTRACK", "Ehlers Optimal Tracking Filter", {}, tracking, "Filtre de poursuite de John Ehlers, dont le gain dépend du mouvement comparé à l'amplitude.",
          "p = (plus haut + plus bas) / 2. V = 0,2 × (p - p[1]) + 0,8 × V[1]. W = 0,1 × (plus haut - plus bas) + 0,8 × W[1]. L = abs(V / W). a = (-L² + "
          "racine(L⁴ + 16 × L²)) / 8, a = 1 si W est nul. y = a × p + (1 - a) × y[1]. Démarrage à la barre 0 : V = 0, W = 0, y = p. Vide sur les barres 0 à 19.",
          "optimal tracking, kalata, ehlers kalman, tracking index"),
    _line("ADAPTLAGUERRE", "Ehlers Adaptive Laguerre Filter", {"n": 20}, adaptive_laguerre,
        "Filtre de Laguerre qui règle seul son amortissement selon son erreur récente.",
          "p = (plus haut + plus bas) / 2. D = abs(p - y[1]), 0 à la barre 0. À partir de la barre n : m = (D - min(D)) / (max(D) - min(D)) sur n barres, 0 si "
          "l'écart ne dépasse pas 1e-12 × p. Avant la barre n, m = 0,5. a = médiane des 5 dernières valeurs de m à partir de la barre n, 0,5 avant. L0 = a × p + "
          "(1 - a) × L0[1]. L1 = -(1 - a) × L0 + L0[1] + (1 - a) × L1[1]. L2 et L3 pareil à partir de L1 et L2. y = (L0 + 2 × L1 + 2 × L2 + L3) / 6. Démarrage à "
          "la barre 0 : tout vaut p. Vide avant la barre 2 × n. n ramené à 5 au minimum.",
          "adaptive laguerre, laguerre adaptatif, ehlers laguerre"),
    _line("EHLERSFILTER", "Ehlers Distance Coefficient Filter", {"n": 15}, distance,
        "Moyenne non linéaire qui donne plus de poids aux barres où le prix a beaucoup bougé.",
          "p = (plus haut + plus bas) / 2. Coefficient de chaque barre : C = somme pour k = 1 à n - 1 de (p - p[k])². Résultat = somme(C × p) / somme(C) sur les "
          "n dernières barres, p si la somme des C est nulle. Vide avant la barre 2 × n - 2. n ramené à 2 au minimum.",
          "ehlers filter, distance coefficient, edcf, nonlinear filter, filtre non linéaire"),

    # bands and channels
    _channel("MAHILO", "Moving Average High Low Channel", {"n": 10}, ma_high_low, "Canal formé par la moyenne des plus hauts et la moyenne des plus bas.",
             "Un prix au-dessus du canal montre une hausse, au-dessous une baisse, dedans une hésitation.",
             f"Haut = SMA(plus haut, n), bas = SMA(plus bas, n), milieu = (haut + bas) / 2.{_SMA}",
             "high low moving average, moyenne des plus hauts, moyenne des plus bas, hilo channel, 10.0"),
    _channel("EMAWAVE", "34 EMA Wave", {"n": 34}, ema_wave, "Vague de trois moyennes exponentielles, sur les plus hauts, les clôtures et les plus bas.",
             "Une vague qui monte avec le prix au-dessus indique une hausse, une vague qui descend avec le prix au-dessous une baisse.",
             f"Haut = EMA(plus haut, n), milieu = EMA(clôture, n), bas = EMA(plus bas, n).{_EMA}", "34 ema wave, raghee horn, vague ema, wave, grab candles"),
    _channel("STARC", "STARC Bands", {"n": 6, "period": 15, "mult": 2.0}, starc, "Bandes de Manning Stoller autour d'une moyenne courte, à distance d'ATR.",
             "Un prix proche de la bande haute rend un achat plus risqué, proche de la bande basse une vente plus risquée.",
             f"Milieu = SMA(clôture, n). Haut et bas = milieu plus ou moins mult × ATR(period). period ramené à 2 au minimum.{_SMA}{_ATR}",
             "starc, stoller, stoller average range channel, bandes starc"),
    _channel("KELTNER60", "Original Keltner Channel (1960)", {"n": 10}, keltner_1960,
        "Canal d'origine de Chester Keltner, sur le prix typique et l'amplitude moyenne des barres.",
             "Une clôture au-dessus du canal signale une hausse, au-dessous une baisse.",
             f"Milieu = SMA((plus haut + plus bas + clôture) / 3, n). Haut et bas = milieu plus ou moins SMA(plus haut - plus bas, n).{_SMA}",
             "keltner original, keltner 1960, ten day moving average rule, canal de keltner"),
    _channel("DOUBLEBB", "Double Bollinger Bands", {"n": 20, "inner": 1.0, "outer": 2.0}, double_bollinger,
        "Deux jeux de bandes de Bollinger qui découpent le prix en zones.",
             "La zone vaut 1 dans la partie haute, -1 dans la partie basse et 0 dans la zone neutre du milieu.",
             "Milieu = moyenne simple des n dernières clôtures, s = écart type. Bandes intérieures = milieu plus ou moins inner × s, extérieures avec outer. zone = "
             f"1 si clôture > bande intérieure haute, -1 si clôture < bande intérieure basse, sinon 0 (0 aussi tant que les bandes sont vides).{_SD}{_TIE}{_FULL}",
             "double bollinger, kathy lien, bollinger zones, dbb", ("upper2", "upper1", "middle", "lower1", "lower2", "zone"), ("signed", 5), ("zone",)),
    _channel("FIBBB", "Fibonacci Bollinger Bands", {"n": 200, "mult": 3.0}, fib_bollinger,
        "Bandes de Bollinger découpées aux ratios de Fibonacci autour d'une moyenne pondérée par le volume.",
             "Les bandes extérieures montrent un prix étiré et les bandes intérieures servent de paliers.",
             "p = (plus haut + plus bas + clôture) / 3. Milieu = somme(p × volume) / somme(volume) sur n barres, vide si le volume est nul. D = mult × écart type "
             f"de p sur n barres. Bandes = milieu plus ou moins 0,382 × D, 0,618 × D et D.{_SD}{_FULL}",
             "fibonacci bollinger, fibo bollinger, fbb, bollinger fibonacci", ("up1000", "up618", "up382", "middle", "low382", "low618", "low1000"), ("level", 3)),
    _channel("FIBATR", "Fibonacci ATR Bands", {"n": 20}, fib_atr, "Bandes autour d'une moyenne simple à des multiples d'ATR tirés de Fibonacci.",
             "Un prix qui atteint la troisième bande est très loin de sa moyenne.",
             f"Milieu = SMA(clôture, n). Bandes = milieu plus ou moins 1,618, 2,618 et 4,236 fois ATR(n).{_SMA}{_ATR}",
             "fibonacci bands, bandes fibonacci, atr fibonacci",
             ("up4236", "up2618", "up1618", "middle", "low1618", "low2618", "low4236"), ("level", 3)),
    _channel("MADBANDS", "Median and MAD Bands", {"n": 20, "mult": 2.0}, mad_bands, "Bandes autour de la médiane, avec un écart que les mèches isolées ne gonflent pas.",
             "Un prix hors des bandes est inhabituel par rapport aux dernières barres.",
             "Milieu = médiane des n dernières clôtures. MAD = médiane des écarts absolus de ces n clôtures à cette médiane. Bandes = milieu plus ou moins mult × "
             f"1,4826 × MAD. Médiane d'un nombre pair de valeurs : moyenne des deux centrales. n ramené à 2 au minimum.{_FULL}",
             "median absolute deviation, mad, bandes médiane, robust bollinger, hampel"),
    _channel("QUANTCHANNEL", "Percentile Channel", {"n": 100, "pct": 5.0}, quantiles,
        "Canal qui laisse dehors un pourcentage choisi des clôtures les plus hautes et les plus basses.",
             "Une clôture au-dessus du canal fait partie des plus hautes de la période, au-dessous des plus basses.",
             "Sur les n dernières clôtures : haut = quantile (100 - pct) %, milieu = médiane, bas = quantile pct %. Quantile par interpolation linéaire au rang q × "
             f"(n - 1) des valeurs triées (rang 0 pour la plus petite). pct limité entre 0 et 50, n ramené à 2 au minimum.{_FULL}",
             "quantile channel, percentile channel, canal quantile, centile"),
    _channel("SEBANDS", "Standard Error Bands", {"n": 21, "mult": 2.0, "smooth": 3}, standard_error,
        "Bandes de Jon Andersen autour d'une régression, qui se resserrent quand la tendance est régulière.",
             "Des bandes serrées montrent une tendance nette et des bandes qui s'écartent une tendance qui se dérègle.",
             "m = valeur de la droite à la barre actuelle, e = racine(somme des carrés des écarts à la droite / (n - 2)). Haut, milieu et bas = SMA sur smooth "
             f"barres de m + mult × e, m et m - mult × e. n ramené à 3 au minimum.{_REG}{_SMA}{_FULL}",
             "standard error bands, erreur standard, andersen, seb"),
    _channel("RAFF", "Raff Regression Channel", {"n": 100}, raff, "Canal de Gilbert Raff autour d'une régression, assez large pour contenir toutes les barres.",
             "Un prix collé à un bord est à l'extrême de sa tendance, et il ne sort jamais du canal car celui-ci est recalculé à chaque barre.",
             "Milieu = valeur de la droite à la barre actuelle. D = plus grand écart, sur les n barres, entre le plus haut et la droite ou entre la droite et le "
             f"plus bas (0 au minimum). Haut et bas = milieu plus ou moins D.{_REG}{_FULL}", "raff, raff channel, canal de raff, regression channel"),
    _channel("PROJBANDS", "Projection Bands", {"n": 14}, projection, "Bandes de Mel Widner qui prolongent les extrêmes récents selon la pente de la tendance.",
             "Un prix proche de la bande haute est étiré vers le haut, proche de la bande basse vers le bas.",
             "ph = pente par barre de la régression des n derniers plus hauts, pb = celle des n derniers plus bas. Haut = maximum pour k = 0 à n - 1 de (plus "
             f"haut[k] + k × ph). Bas = minimum pour k = 0 à n - 1 de (plus bas[k] + k × pb). Milieu = (haut + bas) / 2. n ramené à 2 au minimum.{_FULL}",
             "projection bands, widner, bandes de projection"),
    _channel("GCHANNEL", "G-Channel", {"n": 100}, g_channel, "Canal dont les bords suivent les extrêmes puis se rapprochent peu à peu l'un de l'autre.",
             "Une clôture au-dessus du milieu indique une hausse, au-dessous une baisse.",
             "g = (haut[1] - bas[1]) / n. haut = max(clôture, haut[1]) - g. bas = min(clôture, bas[1]) + g. Démarrage à la barre 0 : haut = bas = clôture. Milieu = "
             "(haut + bas) / 2. Vide avant la barre n - 1. n ramené à 2 au minimum.", "g channel, gchannel, g-channel"),
    _channel("HURSTBANDS", "Hurst Cycle Envelopes", {"n": 10, "inner": 1.6, "outer": 2.6}, hurst_bands,
        "Enveloppes en pourcentage autour d'une moyenne retardée d'un demi-cycle, inspirées de J. M. Hurst.",
             "Un prix qui touche une enveloppe se trouve à un extrême possible du cycle.",
             "Milieu = SMA((plus haut + plus bas) / 2, n) d'il y a (partie entière de n / 2) + 1 barres, tracée sans la recentrer. Enveloppes = milieu × (1 plus ou "
             f"moins inner / 100) et milieu × (1 plus ou moins outer / 100).{_SMA}",
             "hurst channel, hurst bands, canal de hurst, enveloppes de cycle", ("upper2", "upper1", "middle", "lower1", "lower2"), ("level", 2)),
    _channel("BOMAR", "Bomar Bands", {"n": 21, "window": 125, "share": 85.0}, bomar, "Enveloppe en pourcentage réglée pour contenir 85 % des clôtures récentes.",
             "Un prix hors des bandes fait partie des écarts les plus grands de la période.",
             "m = SMA(clôture, n). k = quantile share % de abs(clôture / m - 1) sur window barres, par interpolation linéaire au rang q × (window - 1) des valeurs "
             "triées. Haut et bas = m × (1 plus ou moins k). share limité entre 0 et 100, window ramené à 2 au minimum. Version symétrique simplifiée, l'originale "
             f"règle le haut et le bas séparément.{_SMA} Haut et bas vides tant que leur fenêtre n'est pas complète, milieu donné dès que sa moyenne est connue.",
             "bomar, bo-mar, bandes de bomar, enveloppe 85"),
    _channel("TURTLECHANNEL", "Turtle Channels", {"entry": 20, "exit": 10}, turtle, "Canaux des Tortues, avec un canal long pour entrer et un canal court pour sortir.",
             "Le côté vaut 1 pendant un achat, -1 pendant une vente et 0 hors du marché.",
             "upper et lower = plus haut maximal et plus bas minimal des entry barres précédentes, barre actuelle exclue. exit_long et exit_short = plus bas "
             "minimal et plus haut maximal des exit barres précédentes. État au départ : 0. À chaque barre, d'abord la sortie : un achat passe à 0 si clôture < "
             "exit_long, une vente si clôture > exit_short. Ensuite l'entrée : 1 si clôture > upper, sinon -1 si clôture < lower. Comparer à une valeur vide est "
             "faux. Les signaux attendent la clôture, alors que la règle d'origine entre dès le dépassement en séance. Réglage 55 et 20 pour le système long. entry "
             "et exit ramenés à 1 au minimum.",
             "turtle, tortues, turtle trading, dennis, donchian breakout, price channel, price channel shifted, richard dennis, cassure 20 jours, cassure 55 jours, "
             "20-day breakout, 55", ("upper", "lower", "exit_long", "exit_short", "side"), (
             "signed", 4), ("side",)),
    _channel("GAUSSCHANNEL", "Gaussian Channel", {"n": 144, "poles": 4, "mult": 1.414}, gaussian_channel,
        "Canal construit avec un filtre gaussien à plusieurs pôles sur le prix et sur l'amplitude vraie.",
             "Une ligne du milieu qui monte indique une hausse, qui descend une baisse.",
             "b = (1 - cos(2 × pi / n)) / (1,414 puissance (2 / poles) - 1), a = -b + racine(b² + 2 × b). Filtre G(x) = appliquer poles fois de suite y = a × x + "
             "(1 - a) × y[1], chaque passage démarrant à la barre 0 par y = x. Milieu = G((plus haut + plus bas + clôture) / 3). Haut et bas = milieu plus ou moins "
             "mult × G(amplitude vraie), avec amplitude vraie = max(plus haut, clôture[1]) - min(plus bas, clôture[1]), et à la barre 0 la clôture de cette barre à "
             "la place de clôture[1]. Vide avant la barre n - 1. n ramené à 3 au minimum, poles limité entre 1 et 9.",
             "gaussian channel, canal gaussien, gauss channel, ehlers gaussian filter", stance=("rising", 1)),
    _channel("DISPLACEDMA", "Displaced Moving Average", {"n": 20, "shift": 5}, displaced, "Moyenne simple décalée vers l'avant, comparée au prix d'aujourd'hui.",
             _ABOVE, f"SMA(clôture, n) d'il y a shift barres (shift ramené à 0 au minimum).{_SMA}",
                 "displaced moving average, dma, moyenne décalée, shifted average, offset", ("line",), _LEVEL),
    _channel("DINAPOLI", "DiNapoli Displaced Averages", {}, dinapoli, "Les trois moyennes décalées de Joe DiNapoli, 3x3, 7x5 et 25x5.",
             "Une série de clôtures du même côté de la 3x3 montre une poussée forte.",
             f"SMA(clôture, 3) d'il y a 3 barres, SMA(clôture, 7) d'il y a 5 barres, SMA(clôture, 25) d'il y a 5 barres.{_SMA}",
             "dinapoli, 3x3, 7x5, 25x5, di napoli, displaced", ("d3x3", "d7x5", "d25x5"), ("level", 0)),
    _channel("HULLBAND", "Hull Band", {"n": 55}, hull_band, "Bande entre la moyenne de Hull et sa valeur deux barres plus tôt.",
             "Le côté vaut 1 quand la moyenne de Hull monte et -1 quand elle descend.",
             "H = WMA(2 × WMA(clôture, partie entière de n / 2) - WMA(clôture, n), partie entière de racine(n)). Sorties : H, H[2] et côté = signe de H - H[2], 0 "
             f"si l'une manque. n ramené à 4 au minimum.{_WMA}{_TIE}",
             "hull suite, hull band, hull ribbon, bande de hull", ("hull", "earlier", "side"), ("signed", 2), ("side",)),
    _channel("REGPERCENT", "Linear Regression Percent Bands", {"n": 100, "pct": 2.0}, reg_percent, "Droite de régression entourée de deux lignes à un pourcentage fixe.",
             "Un prix hors des lignes est loin de sa tendance moyenne.",
             f"Milieu = valeur de la droite à la barre actuelle. Haut et bas = milieu × (1 plus ou moins pct / 100). n ramené à 2 au minimum.{_REG}{_FULL}",
             "linear regression envelope, régression pourcentage, percent bands"),
    _channel("TMABANDS", "Triangular Average Bands (non repainting)", {"n": 20, "period": 100, "mult": 2.5}, tma_bands,
        "Bandes d'ATR autour d'une moyenne triangulaire, sans recentrage donc sans repeinture.",
             "Un prix hors des bandes est étiré par rapport à sa moyenne.",
             "Milieu = moyenne triangulaire de la clôture sur n barres : moyenne simple d'une moyenne simple, de longueurs (n + 1) / 2 deux fois si n est impair, n "
             f"/ 2 et n / 2 + 1 si n est pair. Haut et bas = milieu plus ou moins mult × ATR(period).{_ATR} n et period ramenés à 2 au minimum. Haut et bas vides "
             "tant que leur fenêtre n'est pas complète, milieu donné dès que sa moyenne est connue.",
             "tma bands, triangular moving average bands, tma centered, bandes triangulaires"),
    _channel("TIRONE", "Tirone Levels", {"n": 20}, tirone, "Niveaux de John Tirone qui partagent la fourchette récente en tiers.",
             "Un prix dans le tiers haut montre une force relative, dans le tiers bas une faiblesse.",
             "Hx = plus haut maximal et Bn = plus bas minimal sur n barres, barre actuelle comprise. Haut = Hx - (Hx - Bn) / 3, milieu = (Hx + Bn) / 2, bas = Bn + "
             f"(Hx - Bn) / 3.{_FULL}", "tirone, niveaux de tirone, thirds, tiers"),
    _channel("KIRSHENBAUM", "Kirshenbaum Bands", {"n": 30, "reg": 20, "mult": 1.75}, kirshenbaum,
        "Bandes de Paul Kirshenbaum, une moyenne exponentielle entourée de l'erreur d'une régression.",
             "Les bandes restent serrées dans une tendance régulière et s'écartent dans un marché désordonné.",
             "Milieu = EMA(clôture, n). e = racine(somme des carrés des écarts des reg dernières clôtures à leur droite de moindres carrés / (reg - 2)). Haut et "
             f"bas = milieu plus ou moins mult × e. reg ramené à 3 au minimum.{_EMA} Haut et bas vides tant que leur fenêtre n'est pas complète, milieu donné dès "
             "que sa moyenne est connue.",
             "kirshenbaum, linear regression error bands"),
    _channel("BBENVELOPE", "Bollinger Envelope on High and Low", {"n": 20, "mult": 1.5}, bollinger_envelope,
        "Bandes de Bollinger calculées à part sur les plus hauts et sur les plus bas.",
             "Un prix hors de l'enveloppe est étiré même en comptant les mèches.",
             "Haut = moyenne simple des plus hauts sur n barres + mult × leur écart type. Bas = moyenne simple des plus bas - mult × leur écart type. Milieu = "
             f"(haut + bas) / 2.{_SD}{_FULL}", "bollinger envelope, enveloppe de bollinger, bollinger high low"),
    _channel("NWENV", "Nadaraya-Watson Envelope (non repainting)", {"h": 8.0, "n": 50, "mult": 3.0}, nadaraya_env,
        "Enveloppe autour de la régression de Nadaraya-Watson, calculée seulement avec le passé.",
             "Un prix hors de l'enveloppe est étiré par rapport à la courbe.",
             "Milieu = moyenne des n dernières clôtures pondérée par exp(-k² / (2 × h²)), k = 0 pour la barre actuelle. E = moyenne simple de abs(clôture - milieu) "
             "sur n barres. Haut et bas = milieu plus ou moins mult × E. h ramené à 0,1 au minimum. n ramené à 2 au minimum. Milieu vide avant la barre n - 1, haut "
             "et bas avant la barre 2 × n - 2.",
             "nadaraya watson envelope, nwe, enveloppe nadaraya, kernel envelope"),
    _channel("HWCHANNEL", "Holt-Winters Channel", {"na": 0.2, "nb": 0.1, "nc": 0.1, "mult": 2.0}, hw_channel,
        "Canal autour de la moyenne de Holt-Winters, large comme les écarts récents de la clôture à cette moyenne.",
             "Un prix hors du canal s'écarte de la moyenne plus que d'habitude.",
             "F = (1 - na) × (F[1] + V[1] + 0,5 × A[1]) + na × clôture. V = (1 - nb) × (V[1] + A[1]) + nb × (F - F[1]). A = (1 - nc) × A[1] + nc × (V - V[1]). "
             "Milieu m = F + V + 0,5 × A. W = 0,9 × W[1] + 0,1 × (clôture[1] - m[1])². Haut et bas = m plus ou moins mult × racine(W). Démarrage à la barre 0 : F = "
             "m = clôture, V = A = W = 0. Vide sur les barres 0 à 19. na, nb et nc limités entre 0,001 et 1.",
             "holt winters channel, hwc, canal holt-winters"),
    Entry("KCPERCENT", "Keltner Percent B", M, {"n": 20, "mult": 2.0}, ("percent",), False, keltner_percent,
        "Position de la clôture dans le canal de Keltner, 0 en bas et 1 en haut.",
          "Au-dessus de 1 la clôture sort par le haut, au-dessous de 0 par le bas.",
          f"m = EMA(clôture, n), D = mult × ATR(n). Résultat = (clôture - (m - D)) / (2 × D), vide si D est nul.{_EMA}{_ATR}",
          "keltner %b, percent k, kc percent, keltner percent", ("value", .5)),
    Entry("SQUEEZEFIRE", "Squeeze Release", M, {"n": 20, "bands": 2.0, "channel": 1.5}, SIDE, False, squeeze_fire,
        "Signale la barre où les bandes de Bollinger ressortent du canal de Keltner.",
          "1 si la sortie de compression se fait au-dessus de la moyenne, -1 au-dessous.",
          "m = moyenne simple et s = écart type des clôtures sur n barres. r = moyenne simple sur n barres de l'amplitude vraie max(plus haut, clôture[1]) - "
          "min(plus bas, clôture[1]), connue dès la barre 1. Compression si bands × s < channel × r. Signal sur la première barre sans compression après une "
          f"barre en compression : signe de clôture - m, sinon 0.{_SD}{_TIE}",
          "squeeze fired, squeeze release, ttm squeeze, sortie de compression, squeeze breakout", ("moment",), (), (-1, 1)),
    Entry("BBTOUCH", "First Touch of a Bollinger Band", M, {"n": 20, "mult": 2.0}, SIDE, False, band_touch,
        "Signale le premier contact d'une mèche avec une bande de Bollinger.",
          "1 au premier contact de la bande basse et -1 à celui de la bande haute, dans une lecture de retour à la moyenne.",
          "Haut et bas = moyenne simple des n dernières clôtures plus ou moins mult × écart type. Bas touché si plus bas <= bande basse et plus bas[1] > bande "
          "basse[1]. Haut touché si plus haut >= bande haute et plus haut[1] < bande haute[1]. Résultat = 1 pour le bas, -1 pour le haut, 0 sinon ou si les "
          f"deux.{_SD}{_TIE}",
          "bollinger touch, touche bollinger, tag bollinger, mean reversion", ("moment",), (), (-1, 1)),
    Entry("BBRETURN", "Return inside the Bollinger Bands", M, {"n": 20, "mult": 2.0}, SIDE, False, band_return,
        "Signale une clôture qui rentre dans les bandes de Bollinger après en être sortie.",
          "1 pour un retour par le bas et -1 pour un retour par le haut.",
          "Haut et bas = moyenne simple des n dernières clôtures plus ou moins mult × écart type. 1 si clôture[1] < bande basse[1] et clôture >= bande basse. -1 "
          f"si clôture[1] > bande haute[1] et clôture <= bande haute. 0 sinon ou si les deux.{_SD}{_TIE}",
          "bollinger reentry, réintégration bollinger, retour dans les bandes, bollinger reversal", ("moment",), (), (-1, 1)),
    Entry("BBBREAK", "Bollinger Band Breakout", M, {"n": 20, "mult": 2.0}, SIDE, False, band_break, "Signale la première clôture hors des bandes de Bollinger.",
          "1 pour une sortie par le haut et -1 par le bas, dans une lecture de cassure.",
          "Haut et bas = moyenne simple des n dernières clôtures plus ou moins mult × écart type. 1 si clôture[1] <= bande haute[1] et clôture > bande haute. -1 "
          f"si clôture[1] >= bande basse[1] et clôture < bande basse. 0 sinon ou si les deux.{_SD}{_TIE}",
          "bollinger breakout, cassure bollinger, sortie des bandes, volatility breakout", ("moment",), (), (-1, 1)),
    Entry("BANDWALK", "Bollinger Band Walk", T, {"n": 20, "bars": 4}, SIDE, False, band_walk,
        "Repère un prix qui longe une bande de Bollinger plusieurs barres de suite.",
          "1 quand les clôtures restent au-delà d'un écart type au-dessus de la moyenne, -1 au-dessous, 0 le reste du temps.",
          "m = moyenne simple et s = écart type des n dernières clôtures. 1 si les bars dernières clôtures, actuelle comprise, sont toutes > m + s (m et s de "
          "leur propre barre). -1 si elles sont toutes < m - s. 0 sinon. Le seuil est d'un seul écart type, et non des deux des bandes habituelles. bars ramené "
          f"à 1 au minimum.{_SD}{_TIE}",
          "band walk, walking the bands, marche sur les bandes, bollinger walk", ("signed",), (), (-1, 1)),

    # crossings and ribbons
    Entry("GOLDENCROSS", "Golden Cross and Death Cross", T, {"fast": 50, "slow": 200}, SIDE, False, golden_cross,
        "Indique si la moyenne de 50 barres est au-dessus ou au-dessous de celle de 200 barres.",
          "Le passage à 1 est la croix dorée et le passage à -1 la croix de la mort.",
          f"Signe de SMA(clôture, fast) - SMA(clôture, slow), 0 tant que l'une est vide.{_SMA}{_TIE}",
          "golden cross, death cross, croix dorée, croix de la mort, croix d'or, croisement 50 200", ("signed",), (), (-1, 1)),
    Entry("CROSSAGE", "Bars since the Averages Crossed", T, {"fast": 20, "slow": 50}, ("bars",), False, cross_age,
        "Compte les barres depuis le dernier croisement de deux moyennes simples.",
          "Positif depuis un croisement haussier, négatif depuis un croisement baissier, et plus le nombre est grand plus la tendance est vieille.",
          "s = signe de SMA(clôture, fast) - SMA(clôture, slow). Un croisement a lieu quand s n'est pas nul et diffère du dernier s non nul. Il compte 1 sur sa "
          f"barre, puis 1 de plus par barre, multiplié par le nouveau signe. Une égalité ne change rien. Vide avant le premier croisement.{_SMA}{_TIE}",
          "crossover age, age du croisement, barres depuis croisement, bars since cross", ("signed",)),
    Entry("EMACROSS", "EMA Crossover", T, {"fast": 9, "slow": 21}, SIDE, False, ema_cross, "Signale la barre où deux moyennes exponentielles se croisent.",
          "1 quand la rapide passe au-dessus de la lente et -1 quand elle passe au-dessous.",
          "s = signe de EMA(clôture, fast) - EMA(clôture, slow). Résultat = s sur la barre où s n'est pas nul et est l'opposé du dernier s non nul, 0 partout "
          f"ailleurs.{_EMA}{_TIE}",
          "ema crossover, croisement de moyennes, croisement ema, ma cross, 9 21", ("moment",), (), (-1, 1)),
    Entry("CROSSPRICE", "Price at which the Averages Cross", O, {"fast": 10, "slow": 20}, ("price",), True, cross_price,
        "Prix de clôture qui ferait se croiser les deux moyennes simples à la barre suivante.",
          "Avec une moyenne rapide plus courte, une prochaine clôture au-dessus de ce prix la met au-dessus de la lente.",
          "p = fast (2 au minimum), q = slow (3 au minimum, q = q + 1 si p = q). Sp = somme des p - 1 dernières clôtures, actuelle comprise. Sq = somme des q - "
          "1 dernières. Résultat = (p × Sq - q × Sp) / (q - p), solution de (Sp + X) / p = (Sq + X) / q. Vide tant qu'une somme est incomplète.",
          "crossover price, reverse engineering moving average, prix de croisement, tsokakis", _LEVEL),
    Entry("MAGAP", "Gap between Two Averages, in ATR", T, {"fast": 20, "slow": 50}, ("gap",), False, ma_gap, "Écart entre deux moyennes exponentielles, mesuré en ATR.",
          "Un écart qui grandit montre une tendance qui s'installe et un écart qui se réduit une tendance qui ralentit.",
          f"(EMA(clôture, fast) - EMA(clôture, slow)) / ATR(14), vide si l'ATR est nul.{_EMA}{_ATR}",
          "ma distance, ecart entre moyennes, ema spread, moving average gap", ("signed",)),
    Entry("ABOVECOUNT", "Number of Averages under the Price", T, {}, ("count",), False, above_count,
        "Compte combien de moyennes simples se trouvent sous le prix, de 0 à 5.",
          "5 montre un prix au-dessus de toutes ses moyennes et 0 un prix au-dessous de toutes.",
          f"Nombre de SMA(clôture, n) strictement inférieures à la clôture pour n = 10, 20, 50, 100 et 200. Vide tant que la plus longue est vide.{_SMA}{_TIE}",
          "nombre de moyennes, above moving averages, ma score, moyennes sous le prix", ("value", 2.5), (), (0, 5)),
    Entry("RIBBONWIDTH", "Moving Average Ribbon Width %", X, {}, ("width",), False, ribbon_width,
        "Largeur d'un ruban de huit moyennes exponentielles, en pourcentage du prix.",
          "Un ruban étroit annonce un marché comprimé et un ruban large une tendance développée.",
          f"100 × (plus grande - plus petite des EMA(clôture, n) pour n = 20, 25, 30, 35, 40, 45, 50, 55) / clôture. Vide tant que l'une est vide.{_EMA}",
          "ribbon width, largeur du ruban, ema ribbon, ruban de moyennes, ribbon compression", ("strength",), (), (0, None)),
    Entry("RIBBONORDER", "Moving Average Ribbon Order", T, {}, ("order",), False, ribbon_order,
        "Mesure si les huit moyennes d'un ruban sont rangées dans le bon ordre, de -100 à 100.",
          "100 montre un ruban parfaitement haussier et -100 un ruban parfaitement baissier.",
          "EMA(clôture, n) pour n = 20, 25, 30, 35, 40, 45, 50, 55. Pour chacune des 28 paires, 1 si la plus courte est au-dessus, -1 au-dessous, 0 à égalité. "
          f"Résultat = 100 × moyenne des 28 notes. Vide tant que l'une des moyennes est vide.{_EMA}{_TIE}",
          "ribbon alignment, ema ribbon, ruban aligné, ma stack, alignement des moyennes", ("signed",), (), (-100, 100)),
    Entry("GMMAOSC", "Guppy Oscillator", M, {"signal": 13}, ("line", "signal"), False, guppy_osc, "Écart entre les moyennes courtes et longues de Guppy, en pourcentage.",
          "Au-dessus de zéro le groupe court domine, et la ligne au-dessus de son signal montre une accélération.",
          "C = somme des EMA(clôture, n) pour n = 3, 5, 8, 10, 12, 15. L = somme pour n = 30, 35, 40, 45, 50, 60. Ligne = 100 × (C - L) / L. Signal = EMA(ligne, "
          f"signal).{_EMA}", "guppy oscillator, gmma oscillator, oscillateur guppy", ("signed", 0)),
    Entry("DAILYMA", "Daily Moving Average on any Chart", T, {"days": 20}, ("line",), True, daily_average,
        "Moyenne des clôtures journalières, visible depuis n'importe quelle unité de temps.",
          "Un prix au-dessus montre un régime haussier en journalier, et 200 jours est le réglage le plus suivi.",
          "Jours coupés à 00:00 UTC, clôture du jour = clôture de sa dernière barre. Résultat = moyenne simple des clôtures des days derniers jours présents "
          "dans les données et terminés, le jour en cours étant exclu, répétée sur toutes les barres du jour. Vide tant que days jours complets ne précèdent "
          "pas. Le premier jour des données compte même s'il est partiel. days ramené à 1 au minimum.",
          "200 day moving average, mm200, moyenne 200 jours, 200 dma, 50 day average, daily sma, regime", _LEVEL),
    Entry("ABOVESHARE", "Share of Closes above the Average %", T, {"n": 50, "window": 50}, ("share",), False, above_share,
        "Part des dernières clôtures situées au-dessus de leur moyenne simple.",
          "Près de 100 la tendance haussière est constante, près de 0 la tendance baissière l'est.",
          "100 × nombre de barres, sur les window dernières, où clôture > SMA(clôture, n) de la même barre / window. window ramené à 2 au minimum. Vide tant que "
          f"la moyenne manque sur l'une d'elles.{_SMA}{_TIE}", "percent above ma, part au-dessus de la moyenne, trend persistence, time above average", ("value", 50), (), (0, 100)),
    Entry("RAINBOWMA", "Rainbow Moving Averages", O, {}, tuple(f"r{k}" for k in range(1, 11)), True, rainbow,
        "Dix moyennes de deux barres calculées l'une sur l'autre, en éventail.",
          "La première ligne au-dessus de la dernière indique une hausse, au-dessous une baisse.",
          "r1 = (clôture + clôture[1]) / 2, puis chaque ligne est la moyenne simple sur 2 barres de la ligne précédente : r2 = (r1 + r1[1]) / 2, jusqu'à r10. La "
          "ligne rk est vide avant la barre k.",
          "rainbow, arc en ciel, rainbow charts, widner, moyennes arc-en-ciel", ("pair", 0, 9)),
    Entry("BBI", "Bull and Bear Index", O, {}, ("bbi",), True, bbi, "Moyenne de quatre moyennes simples de 3, 6, 12 et 24 barres.",
          "Un prix au-dessus donne l'avantage aux acheteurs, au-dessous aux vendeurs.",
          f"(SMA(clôture, 3) + SMA(clôture, 6) + SMA(clôture, 12) + SMA(clôture, 24)) / 4.{_SMA}", "bbi, bull bear index, average of averages, moyenne de moyennes", _LEVEL),
    _channel("BBIBOLL", "BBI Bollinger Bands", {"n": 11, "mult": 6.0}, bbi_bands, "Bandes autour de l'indice BBI, larges comme ses propres variations.",
             "Des bandes qui s'ouvrent montrent un mouvement qui prend de la vitesse.",
             "Milieu = BBI = (SMA(clôture, 3) + SMA(clôture, 6) + SMA(clôture, 12) + SMA(clôture, 24)) / 4. s = écart type du BBI sur n barres avec division par n "
             f"- 1. Haut et bas = BBI plus ou moins mult × s. n ramené à 2 au minimum.{_SMA} Haut et bas vides tant que leur fenêtre n'est pas complète, milieu "
             "donné dès que sa moyenne est connue.", "bbiboll, bbi boll, bbi bollinger"),
    Entry("TI65", "Trend Intensity TI65", M, {"fast": 7, "slow": 65}, ("ratio",), False, ti65, "Rapport entre une moyenne de 7 barres et une moyenne de 65 barres.",
          "Au-dessus de 100 la tendance monte, et beaucoup de traders retiennent 105 pour une tendance forte.",
          f"100 × SMA(clôture, fast) / SMA(clôture, slow).{_SMA}", "ti65, trend intensity, intensité de tendance, bonde", ("value", 100)),
    Entry("VEGAS", "Vegas Tunnel", T, {}, ("ema12", "ema144", "ema169", "ema576", "ema676"), True, vegas,
        "Tunnel de moyennes exponentielles 144 et 169, avec un filtre court et un tunnel lent.",
          "Un prix ou une EMA 12 au-dessus du tunnel indique une hausse, au-dessous une baisse.", f"EMA(clôture, n) pour n = 12, 144, 169, 576 et 676.{_EMA}",
          "vegas tunnel, tunnel vegas, 144 169, vegas", ("pair", 0, 2)),
    Entry("EMACLOUD", "EMA Cloud", T, {"fast": 34, "slow": 50}, ("fast", "slow", "side"), True, ema_cloud,
        "Nuage entre deux moyennes exponentielles du milieu des barres.",
          "Le côté vaut 1 quand la clôture est au-dessus du nuage, -1 au-dessous et 0 dedans.",
          "p = (plus haut + plus bas) / 2. fast = EMA(p, fast), slow = EMA(p, slow). side = 1 si clôture > les deux, -1 si clôture < les deux, sinon 0 (0 aussi "
          f"tant que l'une est vide).{_EMA}", "ema cloud, nuage ema, ma cloud, 34 50 cloud, nuage de moyennes", ("signed", 2), ("side",)),
    Entry("STAGE", "Weinstein Stage Analysis", "Market Context", {"n": 150, "lag": 20}, ("stage", "side"), False, stage,
        "Classe le marché dans l'une des quatre étapes de Stan Weinstein.",
          "L'étape 2 est la hausse, la 4 la baisse, la 1 une base et la 3 un sommet possible, avec des longueurs pensées pour un graphique journalier.",
          "m = SMA(clôture, n), montante si m > m[lag], sinon non montante. Étape 2 : clôture > m et m montante. Étape 1 : clôture > m et m non montante. Étape "
          "3 : clôture <= m et m montante. Étape 4 : clôture <= m et m non montante. side = 1 à l'étape 2, -1 à l'étape 4, sinon 0. stage est vide et side vaut "
          "0 tant que m[lag] manque. Deux valeurs qui diffèrent de moins de 1e-9 fois la seconde sont comptées égales. Simplification par barre de la méthode, "
          f"sans volume ni force relative. lag ramené à 1 au minimum.{_SMA}",
          "stage analysis, weinstein, étapes de weinstein, stage 2, 30 week average, phases de marché", ("signed", 1)),
    Entry("TRENDTEMPLATE", "Trend Template Score", "Market Context", {}, ("score",), False, template,
        "Compte combien des sept critères de tendance de Mark Minervini sont remplis.",
          "7 montre une tendance haussière complète et un score proche de 0 une tendance faible ou baissière, avec des longueurs pensées pour un graphique journalier.",
          "Sur des SMA de la clôture à 50, 150 et 200 barres, un point pour chaque condition vraie : clôture > SMA150 et clôture > SMA200, SMA150 > SMA200, "
          "SMA200 > SMA200[22], SMA50 > SMA150 et SMA50 > SMA200, clôture > SMA50, clôture >= 1,3 × plus bas minimal de 250 barres, clôture >= 0,75 × plus haut "
          "maximal de 250 barres (barre actuelle comprise). Pour les comparaisons strictes, deux valeurs qui diffèrent de moins de 1e-9 fois la seconde sont "
          "comptées égales. Le critère de force relative est laissé de côté. Vide tant que SMA200[22] ou la fenêtre de 250 "
          f"barres manque.{_SMA}",
          "minervini, trend template, modèle de tendance, vcp, sepa", ("value", 3.5), (), (0, 7)),

    # differences of averages
    Entry("HULLMACD", "MACD with Hull Averages", M, {"fast": 12, "slow": 26, "signal": 9}, THREE, False, hull_macd,
        "MACD calculé avec des moyennes de Hull, plus rapide que le classique.",
          "La ligne au-dessus de son signal indique une poussée haussière, au-dessous une poussée baissière.",
          "HMA(n) = WMA(2 × WMA(clôture, partie entière de n / 2) - WMA(clôture, n), partie entière de racine(n)), n ramené à 4 au minimum. Ligne = HMA(fast) - "
          f"HMA(slow). Signal = EMA(ligne, signal). Histogramme = ligne - signal.{_WMA}{_EMA}", "hull macd, macd hma, macd de hull", ("pair", 0, 1)),
    Entry("KAMAMACD", "MACD with Kaufman Averages", M, {"fast": 12, "slow": 26, "signal": 9}, THREE, False, kama_macd,
        "MACD calculé avec des moyennes adaptatives de Kaufman, plus calme en marché plat.",
          "La ligne au-dessus de son signal indique une poussée haussière, au-dessous une poussée baissière.",
          "KAMA(n) : R = abs(clôture - clôture[n]) / somme des abs(clôture - clôture[1]) sur n barres, 1 si cette somme est nulle. c = (R × (2/3 - 2/31) + "
          "2/31)². y = y[1] + c × (clôture - y[1]), avec y = clôture à la barre n - 1 et première sortie à la barre n. Ligne = KAMA(fast) - KAMA(slow). Signal = "
          f"EMA(ligne, signal). Histogramme = ligne - signal.{_EMA}", "kama macd, macd kaufman, adaptive macd, macd adaptatif", ("pair", 0, 1)),
    Entry("DEMAMACD", "Zero Lag MACD (DEMA)", M, {"fast": 12, "slow": 26, "signal": 9}, THREE, False, dema_macd,
        "MACD calculé avec des moyennes doubles exponentielles pour réduire le retard.",
          "La ligne au-dessus de son signal indique une poussée haussière, au-dessous une poussée baissière.",
          "DEMA(x, n) = 2 × EMA(x, n) - EMA(EMA(x, n), n). Ligne = DEMA(clôture, fast) - DEMA(clôture, slow). Signal = DEMA(ligne, signal). Histogramme = ligne "
          f"- signal.{_EMA}", "macd leader dema, zero lag macd, macd zero lag, zlmacd, dema macd, macd sans retard", ("pair", 0, 1)),
    Entry("MACDCOLOR", "MACD Histogram Colour and Slope", M, {"fast": 12, "slow": 26, "signal": 9}, ("colour", "slope"), False, macd_colour,
        "Résume l'histogramme du MACD en quatre couleurs, selon son signe et son sens.",
          "2 monte au-dessus de zéro, 1 faiblit au-dessus, -1 remonte sous zéro et -2 descend sous zéro.",
          "L = EMA(clôture, fast) - EMA(clôture, slow), H = L - EMA(L, signal), H compté 0 si abs(H) ne dépasse pas 1e-9 × clôture. d = H - H[1]. colour : si H "
          "> 0, 2 quand d > 1e-9 × clôture, sinon 1. Si H < 0, -2 quand d < -1e-9 × clôture, sinon -1. Si H = 0, 0. slope = d / ATR(14), vide si l'ATR est nul. "
          f"Vide tant que H[1] manque.{_EMA}{_ATR}",
          "macd histogram color, osma, histogramme macd, macd 4 couleurs, pente histogramme, histogram slope", ("signed", 0)),
    Entry("EWO", "Elliott Wave Oscillator %", M, {"fast": 5, "slow": 35}, ("ewo",), False, elliott,
        "Écart entre une moyenne de 5 et une de 35 barres, utilisé pour compter les vagues d'Elliott.",
          "Le plus haut de l'oscillateur accompagne souvent la vague 3, et le signe donne le sens.",
          f"100 × (SMA(clôture, fast) - SMA(clôture, slow)) / clôture. La clôture remplace ici le prix médian (plus haut + plus bas) / 2 de l'original.{_SMA}",
          "elliott wave oscillator, ewo, vagues d'elliott, eliott, 5/35", ("signed",)),
    Entry("MADH", "Ehlers MADH Oscillator", M, {"fast": 8, "cycle": 27}, ("madh",), False, madh, "Différence de deux moyennes à fenêtre de Hann, en pourcentage.",
          "Au-dessus de zéro la poussée est haussière, et un creux ou un sommet qui tourne montre un changement de rythme.",
          "Hn(n) = moyenne des n dernières clôtures avec les poids 1 - cos(2 × pi × (k + 1) / (n + 1)), k = 0 pour la barre actuelle, divisée par la somme des "
          "poids. fast ramené à 2 au minimum, cycle aussi. n long = partie entière de (fast + cycle / 2). Résultat = 100 × (Hn(fast) - Hn(n long)) / Hn(n long). "
          "Vide tant que la fenêtre longue n'est pas complète.", "madh, moving average difference hann, ehlers mad", ("signed",)),
    Entry("MACZ", "MAC-Z", M, {"fast": 12, "slow": 25, "signal": 9}, THREE, False, mac_z,
        "Addition d'un écart au prix moyen pondéré par le volume et d'un MACD, les deux en écarts types.",
          "La ligne au-dessus de son signal indique une poussée haussière, au-dessous une poussée baissière.",
          "P = somme(clôture × volume) / somme(volume) sur slow barres. Z = (clôture - P) / racine de la moyenne simple de (clôture - P)² sur slow barres, "
          "chaque barre avec son propre P. B = (SMA(clôture, fast) - SMA(clôture, slow)) / écart type des clôtures sur slow barres. Ligne = Z + B. Signal = "
          "SMA(ligne, signal). Histogramme = ligne - signal. Un diviseur qui ne dépasse pas 1e-12 fois la clôture compte pour nul, et la ligne est alors vide. "
          f"Signal et histogramme restent vides tant que les signal dernières valeurs de la ligne ne sont pas toutes connues, y compris après un trou.{_SMA}{_SD}",
          "mac-z, macz, macd z score, z vwap", ("pair", 0, 1)),

    # candles rebuilt
    Entry("LINREGCANDLES", "Linear Regression Candles", T, {"n": 11, "signal": 11}, ("open", "high", "low", "close", "signal"), True, reg_candles,
        "Bougies dont chaque prix est remplacé par le bout d'une droite de régression.",
          "Une clôture lissée au-dessus de la ligne de signal indique une hausse, au-dessous une baisse.",
          "Pour l'ouverture, le plus haut, le plus bas et la clôture, chacun à part : valeur à la barre actuelle de la droite de moindres carrés des n dernières "
          f"valeurs. signal = SMA(clôture ainsi obtenue, signal). Les quatre prix ne sont pas réordonnés. n ramené à 2 au minimum.{_SMA}{_FULL}",
          "linear regression candles, bougies de régression, linreg candles", ("pair", 3, 4)),

    # entries built on one average
    Entry("SETUP91", "Larry Williams 9.1 Setup", "Price Action", {"n": 9}, SIDE, False, setup_91,
        "Retournement d'une moyenne exponentielle de 9 barres, confirmé par la cassure de la barre du virage.",
          "1 quand la barre du virage haussier est dépassée par le haut, -1 pour le cas inverse.",
          "E = EMA(clôture, n). sens = signe de E - E[1], écart compté nul jusqu'à 1e-9 × E de la barre actuelle. À chaque barre, dans cet ordre : 1) si le sens "
          "est non nul et l'opposé de celui de la barre précédente, armer un signal dans ce sens avec pour niveau le plus haut (hausse) ou le plus bas (baisse) "
          "de cette barre, à la place du précédent. 2) sinon, si un signal est armé et que le sens lui est opposé, l'annuler. 3) sinon, signal 1 si armé à la "
          f"hausse et plus haut > niveau, -1 si armé à la baisse et plus bas < niveau, puis désarmer. 0 le reste du temps.{_EMA}",
          "9.1, setup 9.1, larry williams, ema 9 turn, retournement ema 9", ("moment",), (), (-1, 1)),
    Entry("HOLYGRAIL", "Holy Grail Pullback", "Price Action", {"n": 20, "period": 14, "level": 30.0, "wait": 5}, SIDE, False, holy_grail,
        "Repli sur la moyenne de 20 barres dans une tendance forte selon l'ADX, repris par la cassure de la barre de contact.",
          "1 pour une reprise à la hausse et -1 pour une reprise à la baisse.",
          "E = EMA(clôture, n), ADX, DI+ et DI- de Wilder sur period, détail à la fin. À chaque barre où ADX et E[1] sont connus : 1) si un contact "
          "haussier est en attente depuis wait barres au plus et que plus haut > plus haut de la barre de contact, signal 1 et l'attente finit. Pour un contact "
          "baissier, plus bas < plus bas de la barre de contact, signal -1. 2) ensuite, si ADX > level et ADX > ADX[1], nouveau contact haussier quand DI+ > "
          "DI-, plus bas <= E "
          "et plus bas[1] > E[1], ou baissier quand DI- > DI+, plus haut >= E et plus haut[1] < E[1]. Un nouveau contact remplace l'ancien. La limite de wait "
          "barres est un choix fait ici, absent de la règle de Linda Raschke. wait ramené à 1 au minimum. 0 le reste du "
          f"temps.{_EMA}{_ADX}",
          "holy grail, saint graal, raschke, connors, adx pullback, repli ema 20", ("moment",), (), (-1, 1)),

    # trailing line, bands, oscillators and candles
    Entry("NRTR", "Nick Rypock Trailing Reverse", T, {"pct": 2.0}, ("line", "side"), True, nrtr,
        "Ligne suiveuse placée à un pourcentage fixe du meilleur prix atteint dans la tendance.",
          "Le côté vaut 1 en tendance haussière et -1 en tendance baissière, et change quand la clôture traverse la ligne.",
          "K = pct / 100 (pct limité entre 0,01 et 50). Départ à la barre 0 : côté 1, extrême E = clôture. En hausse : E = max(E, clôture), si clôture < E × (1 "
          "- K) le côté passe à -1 et E = clôture. En baisse : E = min(E, clôture), si clôture > E × (1 + K) le côté passe à 1 et E = clôture. Ligne = E × (1 - "
          "K) en hausse, E × (1 + K) en baisse, après le changement éventuel.",
          "nrtr, nick rypock, trailing reverse, stop suiveur pourcentage", ("signed", 1), ("side",)),
    _channel("ATRBANDS", "ATR Bands", {"n": 14, "mult": 2.0}, atr_bands, "Distance d'ATR au-dessus et au-dessous de la clôture.",
             "Ces niveaux servent souvent à placer un stop ou un objectif adapté à la volatilité.",
             f"Milieu = clôture. Haut et bas = clôture plus ou moins mult × ATR(n). n ramené à 2 au minimum.{_ATR}",
             "atr bands, bandes atr, stop atr, atr stop loss", stance=None),
    _channel("AUTOENVELOPE", "Elder AutoEnvelope", {"n": 22, "window": 100, "mult": 2.7}, auto_envelope,
        "Enveloppe d'Alexander Elder qui se règle seule sur les écarts récents du prix à sa moyenne.",
             "Un prix près de la ligne haute paraît cher et près de la ligne basse bon marché, selon la moyenne.",
             "m = EMA(clôture, n). s = racine de la moyenne simple de (clôture / m - 1)² sur window barres. Haut et bas = m × (1 plus ou moins mult × s). "
             f"Reconstruction de l'idée publiée, le code d'origine étant fermé.{_EMA} window ramené à 2 au minimum. Haut et bas vides tant que leur fenêtre n'est "
             "pas complète, milieu donné dès que sa moyenne est connue.", "autoenvelope, elder envelope, enveloppe elder, elder channel"),
    Entry("BBWP", "Bollinger BandWidth Percentile", X, {"n": 13, "window": 252}, ("percentile",), False, bbw_percentile,
        "Place de la largeur des bandes de Bollinger parmi ses valeurs récentes.",
          "Près de 0 les bandes sont exceptionnellement serrées, près de 100 exceptionnellement larges.",
          "L = écart type des clôtures sur n barres / leur moyenne simple. Résultat = 100 × nombre de valeurs de L parmi les window barres précédentes, barre "
          f"actuelle exclue, inférieures ou égales à L / window. n et window ramenés à 2 au minimum. Vide tant que ces window valeurs ne sont pas toutes connues. "
          f"Deux L qui diffèrent de moins de 1e-12 sont comptées égales.{_SD}",
          "bbwp, bandwidth percentile, bbw percentile, largeur bollinger, squeeze", ("strength",), (), (0, 100)),
    Entry("MACDLEADER", "MACD Leader", M, {"fast": 12, "slow": 26}, ("leader", "macd"), False, macd_leader,
        "Version du MACD en avance, obtenue en ajoutant l'erreur lissée de chaque moyenne.",
          "Le leader au-dessus du MACD annonce une poussée haussière, au-dessous une poussée baissière.",
          "L(n) = EMA(clôture, n) + EMA(clôture - EMA(clôture, n), n), égal à 2 × EMA(clôture, n) - EMA(EMA(clôture, n), n). leader = L(fast) - L(slow). macd = "
          f"EMA(clôture, fast) - EMA(clôture, slow). Version de Giorgos Siligardos.{_EMA}", "macd leader, siligardos, leader of the macd", ("pair", 0, 1)),
    Entry("HASMOOTH", "Smoothed Heikin-Ashi", T, {"n": 10, "smooth": 10}, ("open", "high", "low", "close", "side"), True, smoothed_ha,
        "Bougies Heikin-Ashi construites sur des prix lissés, puis lissées encore.",
          "Le côté vaut 1 pour une bougie lissée haussière et -1 pour une baissière.",
          "o, h, b, c = EMA de l'ouverture, du plus haut, du plus bas et de la clôture sur n. HC = (o + h + b + c) / 4. HO = (HO[1] + HC[1]) / 2, sur la "
          "première barre connue HO = (o + c) / 2. HH = max(h, HO, HC). HB = min(b, HO, HC). Sorties open, high, low, close = EMA(smooth) de HO, HH, HB, HC. "
          f"side = signe de close - open, 0 si l'une manque.{_EMA}{_TIE}",
          "smoothed heikin ashi, heikin ashi lissé, heiken ashi smoothed, haiken, shas", ("signed", 4), ("side",)),
]
