"""The few TA-Lib functions that the other indicators call, in numpy and plain Python, so that the exported file needs neither.

Same first value and same start as TA-Lib. The exporter copies only the functions a strategy needs. tests/test_export.py compares each one.
"""
from __future__ import annotations

import numpy as np


def _windows(x, n):
    return np.lib.stride_tricks.sliding_window_view(np.asarray(x, "float64"), n)


def _put(size, start, values):
    out = np.full(size, np.nan)
    if start < size:
        out[start:] = values
    return out


def SMA(x, n=30):
    return _put(len(x), n - 1, _windows(x, n).mean(axis=1)) if len(x) >= n else np.full(len(x), np.nan)


def SUM(x, n=30):
    return _put(len(x), n - 1, _windows(x, n).sum(axis=1)) if len(x) >= n else np.full(len(x), np.nan)


def WMA(x, n=30):
    w = np.arange(1, n + 1)
    return _put(len(x), n - 1, _windows(x, n) @ w / w.sum()) if len(x) >= n else np.full(len(x), np.nan)


def _smooth_from(x, first, n, alpha, seed):
    out, last = np.full(len(x), np.nan), seed
    if first < len(x):
        out[first] = last
        for i in range(first + 1, len(x)):
            last += alpha * (x[i] - last)
            out[i] = last
    return out


def _start(x):
    """Number of missing values at the start."""
    good = np.isfinite(x)
    return int(good.argmax()) if good.any() else len(x)


def EMA(x, n=30, first=None):
    x = np.asarray(x, "float64")
    k = _start(x)
    first = k + n - 1 if first is None else first
    return _smooth_from(x, first, n, 2 / (n + 1), x[first - n + 1:first + 1].mean() if first < len(x) else np.nan)


def _wilder(x, n):
    k = _start(x)
    first = k + n - 1
    return _smooth_from(x, first, n, 1 / n, x[k:first + 1].mean() if first < len(x) else np.nan)


def TRANGE(h, low, c):
    out = np.full(len(c), np.nan)
    out[1:] = np.maximum(h[1:] - low[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(low[1:] - c[:-1])))
    return out


def ATR(h, low, c, n=14):
    return TRANGE(h, low, c) if n == 1 else _wilder(TRANGE(h, low, c), n)


def RSI(x, n=14):
    d = np.diff(np.asarray(x, "float64"), prepend=np.nan)
    a, b = _wilder(np.where(d > 0, d, np.where(np.isnan(d), np.nan, 0.0)), n), _wilder(np.where(d < 0, -d, np.where(np.isnan(d), np.nan, 0.0)), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isnan(a), np.nan, np.where(a + b > 0, 100 * a / (a + b), 50.0))


def _wilder_sum(x, n):
    out, s = np.full(len(x), np.nan), 0.0
    for i in range(1, len(x)):
        s = s - s / n + x[i] if i >= n else s + x[i]
        out[i] = s
    return out


def _dmi(h, low, c, n):
    up, dn = np.diff(h, prepend=np.nan), -np.diff(low, prepend=np.nan)
    p, m, t = (_wilder_sum(x, n) for x in (np.where((up > dn) & (up > 0), up, 0.0), np.where((dn > up) & (dn > 0), dn, 0.0), TRANGE(h, low, c)))
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = np.where(t > 0, 100 * p / t, 0.0), np.where(t > 0, 100 * m / t, 0.0)
    a[:n] = b[:n] = np.nan
    return a, b


def PLUS_DI(h, low, c, n=14):
    return _dmi(h, low, c, n)[0]


def MINUS_DI(h, low, c, n=14):
    return _dmi(h, low, c, n)[1]


def ADX(h, low, c, n=14):
    a, b = _dmi(h, low, c, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        dx = np.where(np.isnan(a), np.nan, np.where(a + b > 0, 100 * np.abs(a - b) / (a + b), 0.0))
    return _wilder(dx, n)


def _far(h, n, how):
    return _put(len(h), n - 1, getattr(_windows(h, n), how)(axis=1)) if len(h) >= n else np.full(len(h), np.nan)


def CCI(h, low, c, n=14):
    x = (h + low + c) / 3
    if len(x) < n:
        return np.full(len(x), np.nan)
    w = _windows(x, n)
    m = w.mean(axis=1)
    d = np.abs(w - m[:, None]).mean(axis=1)
    far = x[n - 1:] - m
    with np.errstate(divide="ignore", invalid="ignore"):
        return _put(len(x), n - 1, np.where((d != 0) & (far != 0), far / (0.015 * d), 0.0))


def WILLR(h, low, c, n=14):
    a, b = _far(h, n, "max"), _far(low, n, "min")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a == b, 0.0, -100 * (a - c) / (a - b))


def STOCHF(h, low, c, fastk_period=5, fastd_period=3, fastd_matype=0):
    a, b = _far(h, fastk_period, "max"), _far(low, fastk_period, "min")
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(a == b, 0.0, 100 * (c - b) / (a - b))
    d = _average(k, fastd_period, fastd_matype)
    return np.where(np.isnan(d), np.nan, k), d


def _average(x, n, kind=0):
    if kind not in (0, 1, 2):
        raise ValueError("moving average type")
    k = _start(x)
    return x if n == 1 else np.r_[np.full(k, np.nan), {0: SMA, 1: EMA, 2: WMA}[kind](x[k:], n)]


def STOCH(h, low, c, fastk_period=5, slowk_period=3, slowk_matype=0, slowd_period=3, slowd_matype=0):
    k = _average(STOCHF(h, low, c, fastk_period, 1)[0], slowk_period, slowk_matype)
    d = _average(k, slowd_period, slowd_matype)
    return np.where(np.isnan(d), np.nan, k), d


def MACD(x, fastperiod=12, slowperiod=26, signalperiod=9):
    f, s = sorted((fastperiod, slowperiod))
    m = EMA(x, f, s - 1) - EMA(x, s)
    g = EMA(m, signalperiod)
    return np.where(np.isnan(g), np.nan, m), g, m - g


def VAR(x, n=5, nbdev=1.0):
    return _put(len(x), n - 1, _windows(x, n).var(axis=1)) if len(x) >= n else np.full(len(x), np.nan)


def STDDEV(x, n=5, nbdev=1.0):
    return np.sqrt(VAR(x, n)) * nbdev


def TRIMA(x, n=30):
    a, b = ((n + 1) // 2, (n + 1) // 2) if n % 2 else (n // 2, n // 2 + 1)
    return _average(SMA(x, a), b)


def MOM(x, n=10):
    x = np.asarray(x, "float64")
    return _put(len(x), n, x[n:] - x[:-n]) if len(x) > n else np.full(len(x), np.nan)


def _line(x, n):
    t = np.arange(n) - (n - 1) / 2
    w = _windows(x, n)
    return w @ t / (t @ t), w.mean(axis=1)


def LINEARREG_SLOPE(x, n=14):
    return _put(len(x), n - 1, _line(x, n)[0]) if len(x) >= n else np.full(len(x), np.nan)


def LINEARREG(x, n=14):
    if len(x) < n:
        return np.full(len(x), np.nan)
    s, m = _line(x, n)
    return _put(len(x), n - 1, m + s * (n - 1) / 2)


def KAMA(x, n=30):
    x, out = np.asarray(x, "float64"), np.full(len(x), np.nan)
    if len(x) <= n:
        return out
    path = np.convolve(np.abs(np.diff(x)), np.ones(n), "valid")
    last = x[n - 1]
    for i in range(n, len(x)):
        p = path[i - n]
        k = (min(abs(x[i] - x[i - n]) / p, 1.0) if p > 0 else 1.0) * (2 / 3 - 2 / 31) + 2 / 31
        last += k * k * (x[i] - last)
        out[i] = last
    return out


def MFI(h, low, c, v, n=14):
    x = (h + low + c) / 3
    f, d = x * v, np.diff(x, prepend=np.nan)
    up, dn = np.where(d > 0, f, 0.0), np.where(d < 0, f, 0.0)
    a, b = SUM(up, n), SUM(dn, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(a + b < 1, 0.0, 100 * a / (a + b))
    out[:n] = np.nan
    return out


def CORREL(x, y, n=30):
    if len(x) < n:
        return np.full(len(x), np.nan)
    a, b = _windows(x, n), _windows(y, n)
    a, b = a - a.mean(axis=1)[:, None], b - b.mean(axis=1)[:, None]
    s = (a * a).sum(axis=1) * (b * b).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return _put(len(x), n - 1, np.where(s > 0, (a * b).sum(axis=1) / np.sqrt(s), 0.0))

