# ruff: noqa: E501  (one paragraph of formula per indicator)
"""Oscillators: momentum, Ehlers cycle tools, volume and money flow. Written from the published definitions.

Shared pieces first (averages, windows, filters), then one function per indicator, then LIST. The value at bar i uses bars 0..i only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

from ..extra import apart, in_atr, trading_day
from . import Entry

PI = np.pi


# ---------------------------------------------------------------- windows and averages

def _col(df, *names):
    out = tuple(df[c].to_numpy("float64").copy() for c in names)
    return out if len(out) > 1 else out[0]


def _int(n, low=1):
    return max(low, int(n))


def _back(x, k=1):
    out = np.full(len(x), np.nan)
    k = max(0, int(k))
    if k < len(x):
        out[k:] = x[:len(x) - k]
    return out


def _diff(x, k=1):
    return x - _back(x, k)


def _div(a, b, zero=np.nan):
    a, b = np.broadcast_arrays(np.asarray(a, "float64"), np.asarray(b, "float64"))
    out = np.full(a.shape, float(zero))
    out[np.isnan(a) | np.isnan(b)] = np.nan
    np.divide(a, b, out=out, where=(b != 0) & ~np.isnan(a) & ~np.isnan(b))
    return out


def _pos(x):
    return np.where(np.isnan(x), np.nan, np.maximum(x, 0.0))


def _side(up, dn):
    return np.where(up, 1.0, np.where(dn, -1.0, 0.0))


def _over(a, b):
    """a goes above b on this bar."""
    b = np.broadcast_to(np.asarray(b, "float64"), a.shape)
    d = a - b
    d = np.where(np.abs(d) <= 1e-9 * np.abs(b), 0.0, d)  # equal but for the rounding of the machine
    return (d > 0) & (_back(d) <= 0)


def _cross(a, b, c=None):
    """1 when a goes above b, -1 when a goes below c (b when not given)."""
    c = b if c is None else c
    return _side(_over(a, b), _over(-a, -np.asarray(c, "float64")))


@njit(cache=True)
def _sum(x, n):
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        t = 0.0
        for k in range(i - n + 1, i + 1):
            t += x[k]
        out[i] = t
    return out


def _mean(x, n):
    return _sum(np.asarray(x, "float64"), n) / n


@njit(cache=True)
def _std(x, n):
    """Population standard deviation, exactly 0 on a flat window."""
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        a = x[i - n + 1:i + 1]
        t = 0.0
        flat = True
        for k in range(n):
            t += a[k]
            flat = flat and a[k] == a[0]
        if np.isnan(t):
            continue
        m, s = t / n, 0.0
        for k in range(n):
            s += (a[k] - m) ** 2
        out[i] = 0.0 if flat else np.sqrt(s / n)
    return out


@njit(cache=True)
def _max(x, n):
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        m = x[i]
        for k in range(i - n + 1, i + 1):
            if np.isnan(x[k]):
                m = np.nan
                break
            if x[k] > m:
                m = x[k]
        out[i] = m
    return out


def _min(x, n):
    return -_max(-x, n)


@njit(cache=True)
def _smooth(x, n, a):
    """Recursive average, seeded with the plain mean of the first n known values. Missing values are skipped."""
    out = np.full(len(x), np.nan)
    seen, total, y = 0, 0.0, np.nan
    for i in range(len(x)):
        if not np.isnan(x[i]):
            seen += 1
            if seen < n:
                total += x[i]
            elif seen == n:
                y = (total + x[i]) / n
            else:
                y += a * (x[i] - y)
        out[i] = y
    return out


def _ema(x, n):
    n = _int(n)
    return _smooth(np.asarray(x, "float64"), n, 2 / (n + 1))


def _wilder(x, n):
    n = _int(n)
    return _smooth(np.asarray(x, "float64"), n, 1 / n)


@njit(cache=True)
def _fir(x, w):
    """Weighted mean of the last len(w) values, w[0] on the current bar."""
    out = np.full(len(x), np.nan)
    n, total = len(w), w.sum()
    for i in range(n - 1, len(x)):
        t = 0.0
        for k in range(n):
            t += w[k] * x[i - k]
        out[i] = t / total
    return out


def _wma(x, n):
    return _fir(x, np.arange(n, 0, -1).astype("float64"))


@njit(cache=True)
def _line(y, n):
    """Straight line fitted on n values: slope, last point, share explained."""
    m = len(y)
    slope, last, r2 = np.full(m, np.nan), np.full(m, np.nan), np.full(m, np.nan)
    mx = (n - 1) / 2
    sxx = n * (n * n - 1) / 12
    for i in range(n - 1, m):
        t = 0.0
        for k in range(n):
            t += y[i - n + 1 + k]
        if np.isnan(t):
            continue
        my, sxy, syy, flat = t / n, 0.0, 0.0, True
        for k in range(n):
            v = y[i - n + 1 + k]
            sxy += (k - mx) * (v - my)
            syy += (v - my) ** 2
            flat = flat and v == y[i]
        b = 0.0 if flat else sxy / sxx
        slope[i], last[i] = b, my + b * mx
        if not flat and syy > 0:
            r2[i] = b * b * sxx / syy
    return slope, last, r2


def _rsi(x, n):
    d = _diff(x)
    up, dn = _wilder(_pos(d), n), _wilder(_pos(-d), n)
    return 100 * _div(up, up + dn, .5)


def _place(x, hi, lo, n):
    """Place of x between the lowest lo and the highest hi of n bars, 0 to 100."""
    a, b = _min(lo, n), _max(hi, n)
    return 100 * _div(x - a, b - a, .5)


def _true_range(df):
    h, low, c = _col(df, "high", "low", "close")
    p = _back(c)
    return np.where(np.isnan(p), np.nan, np.maximum(h, np.nan_to_num(p)) - np.where(np.isnan(p), low, np.minimum(low, p)))


def _atr(df, n):
    return _wilder(_true_range(df), n)


def _typ(df):
    h, low, c = _col(df, "high", "low", "close")
    return (h + low + c) / 3


def _med(df):
    h, low = _col(df, "high", "low")
    return (h + low) / 2


@njit(cache=True)
def _mean_dev(x, m, n):
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        t = 0.0
        for k in range(i - n + 1, i + 1):
            t += abs(x[k] - m[i])
        out[i] = t / n
    return out


def _cci(df, n):
    t = _typ(df)
    m = _mean(t, n)
    m = np.where(_max(t, n) == _min(t, n), t, m)
    return _div(t - m, .015 * _mean_dev(t, m, n), 0)


# ---------------------------------------------------------------- filters of John Ehlers

@njit(cache=True)
def _ss(x, n):
    """Two-pole super smoother. The first two outputs are the input itself."""
    a = np.exp(-1.414 * np.pi / n)
    c2, c3 = 2 * a * np.cos(1.414 * np.pi / n), -a * a
    c1 = 1 - c2 - c3
    out = np.full(len(x), np.nan)
    k = 0
    for i in range(len(x)):
        if np.isnan(x[i]):
            continue
        k += 1
        out[i] = x[i] if k < 3 else c1 * (x[i] + x[i - 1]) / 2 + c2 * out[i - 1] + c3 * out[i - 2]
    return out


@njit(cache=True)
def _hp_run(x, c0, c2, c3):
    out = np.full(len(x), np.nan)
    k = 0
    for i in range(len(x)):
        if np.isnan(x[i]):
            continue
        k += 1
        out[i] = 0.0 if k < 3 else c0 * (x[i] - 2 * x[i - 1] + x[i - 2]) + c2 * out[i - 1] + c3 * out[i - 2]
    return out


def _alpha(period, k=1.0):
    w = 2 * PI * k / period
    return (np.cos(w) + np.sin(w) - 1) / np.cos(w)


def _hp(x, n):
    """Two-pole high-pass of the roofing filter."""
    a = _alpha(max(3, n), .707)
    return _hp_run(x, (1 - a / 2) ** 2, 2 * (1 - a), -(1 - a) ** 2)


def _hp2(x, n):
    """Two-pole high-pass, version with the coefficients of the super smoother."""
    a = np.exp(-1.414 * PI / n)
    c2, c3 = 2 * a * np.cos(1.414 * PI / n), -a * a
    return _hp_run(x, (1 + c2 - c3) / 4, c2, c3)


def _roof(df, slow=48, fast=10):
    return _ss(_hp(_col(df, "close"), slow), fast)


@njit(cache=True)
def _agc(x):
    """Divides by a peak that fades by 0.9 % per bar: result between -1 and 1."""
    out = np.full(len(x), np.nan)
    peak = 0.0
    for i in range(len(x)):
        if np.isnan(x[i]):
            continue
        peak = max(.991 * peak, abs(x[i]))
        out[i] = x[i] / peak if peak > 0 else 0.0
    return out


def _rms(x, n):
    return np.sqrt(_mean(x * x, n))


def _fisher(x, top=.999):
    x = np.clip(x, -top, top)
    return .5 * np.log((1 + x) / (1 - x))


# ================================================================ momentum

def dss_bressert(df, n=13, smooth=8):
    h, low, c = _col(df, "high", "low", "close")
    n = _int(n, 2)
    x = _ema(_place(c, h, low, n), smooth)
    return _ema(_place(x, x, x, n), smooth),


@njit(cache=True)
def _project(c, h, low, a, b, n):
    out = np.full(len(c), np.nan)
    for i in range(n - 1, len(c)):
        up, dn = h[i], low[i]
        for k in range(1, n):
            up = max(up, h[i - k] + k * a[i])
            dn = min(dn, low[i - k] + k * b[i])
        out[i] = 100 * (c[i] - dn) / (up - dn) if up > dn else 50.0
    return out


def projection(df, n=14, smooth=3):
    h, low, c = _col(df, "high", "low", "close")
    n = _int(n, 2)
    x = _project(c, h, low, _line(h, n)[0], _line(low, n)[0], n)
    return x, _ema(x, smooth)


def inertia(df, n=20, vol=10, smooth=14):
    c = _col(df, "close")
    s, d = _std(c, _int(vol, 2)), _diff(c)
    bad = np.isnan(s) | np.isnan(d)
    up, dn = _wilder(np.where(bad, np.nan, np.where(d > 0, s, 0)), smooth), _wilder(np.where(bad, np.nan, np.where(d < 0, s, 0)), smooth)
    return _line(100 * _div(up, up + dn, .5), _int(n, 2))[1],


@njit(cache=True)
def _vary(d, length):
    out = np.full(len(d), np.nan)
    for i in range(len(d)):
        if np.isnan(length[i]):
            continue
        n = int(length[i])
        if i < n:
            continue
        up = dn = 0.0
        for k in range(i - n + 1, i + 1):
            up += max(d[k], 0.0)
            dn += max(-d[k], 0.0)
        out[i] = 100 * up / (up + dn) if up + dn > 0 else 50.0
    return out


def dynamic_momentum(df, n=14, shortest=3, longest=30):
    c = _col(df, "close")
    s = _std(c, 5)
    lo = _int(shortest)
    v = _div(s, _mean(s, 10))
    x = np.where(np.isnan(v), np.nan, np.where(v == 0, np.inf, _int(n) / np.where(v > 0, v, 1)))
    return _vary(_diff(c), np.clip(np.floor(np.round(x, 9)), lo, max(lo, int(longest)))),


def traders_dynamic(df, n=13, band=34, price=2, signal=7):
    r = _rsi(_col(df, "close"), _int(n))
    m, s = _mean(r, _int(band, 2)), _std(r, _int(band, 2))
    return _mean(r, _int(price)), _mean(r, _int(signal)), m, m + 1.6185 * s, m - 1.6185 * s


def trend_trigger(df, n=15):
    h, low = _col(df, "high", "low")
    n = _int(n)
    a, b = _max(h, n), _min(low, n)
    buy, sell = a - _back(b, n), _back(a, n) - b
    return 100 * _div(buy - sell, .5 * (buy + sell)),


@njit(cache=True)
def _runs(up):
    """Running total of the moves of one side, back to 0 on a bar without such a move."""
    out = np.full(len(up), np.nan)
    t = 0.0
    for i in range(len(up)):
        if not np.isnan(up[i]):
            t = t + up[i] if up[i] > 0 else 0.0
            out[i] = t
    return out


def _pct(x, k=1):
    p = _back(x, k)
    return 100 * _div(x - p, p)


def trend_continuation(df, n=35):
    d = _pct(_col(df, "close"))
    up, dn = _pos(d), _pos(-d)
    return _sum(up - _runs(dn), _int(n)), _sum(dn - _runs(up), _int(n))


def trend_detection(df, n=20):
    n = _int(n)
    d = _pct(_col(df, "close"), n)
    s = _sum(d, n)
    return np.abs(s) - (_sum(np.abs(d), 2 * n) - _sum(np.abs(d), n)), s


def directional_trend(df, first=14, second=10, third=5):
    h, low = _col(df, "high", "low")
    x = _pos(_diff(h)) - _pos(-_diff(low))

    def smooth(y):
        return _ema(_ema(_ema(y, first), second), third)
    return 100 * _div(smooth(x), smooth(np.abs(x)), 0),


def _share(d, n):
    up, dn = _sum(_pos(d), n), _sum(_pos(-d), n)
    return 100 * _div(up, up + dn, .5)


def cutler(df, n=14):
    return _share(_diff(_col(df, "close")), _int(n)),


def smoothed_rsi(df, n=10):
    return _share(_diff(_fir(_col(df, "close"), np.array([1., 2, 2, 1]))), _int(n)),


def volume_rsi(df, n=14):
    return _rsi(_col(df, "volume"), _int(n)),


def rsi_zones(df, n=14, window=70, share=10.0):
    r = _rsi(_col(df, "close"), _int(n))
    q = min(max(float(share), 0), 50) / 100
    w = pd.Series(r).rolling(_int(window, 2))
    return r, w.quantile(1 - q).to_numpy("float64"), w.quantile(q).to_numpy("float64")


def rsi_bands(df, n=14, high=70.0, low=30.0):
    c, n = _col(df, "close"), _int(n, 2)
    d = _diff(c)
    up, dn = _wilder(_pos(d), n), _wilder(_pos(-d), n)

    def at(level):
        k = min(max(level, 1), 99)
        x = (n - 1) * (dn * k / (100 - k) - up)
        return c + np.where(x >= 0, x, x * (100 - k) / k)
    return at(high), at(50), at(low)


def _slow_k(df, n, smooth):
    h, low, c = _col(df, "high", "low", "close")
    return _mean(_place(c, h, low, _int(n, 2)), _int(smooth))


def stoch_pop(df, n=14, smooth=3, level=75.0):
    return _cross(_slow_k(df, n, smooth), level, 100 - level),


def price_zone(df, n=14):
    c = _col(df, "close")
    s = np.sign(_diff(c))
    return 100 * _div(_ema(s * c, n), _ema(np.where(np.isnan(s), np.nan, c), n)),


def absolute_strength(df, n=9, smooth=3):
    d = _pct(_col(df, "close"))
    return _ema(_ema(_pos(d), n), smooth), _ema(_ema(_pos(-d), n), smooth)


@njit(cache=True)
def _mean_back(c, m, n):
    out = np.full(len(c), np.nan)
    for i in range(n - 1, len(c)):
        k = 0
        for j in range(i - n + 1, i):
            if (c[j] > m[i] and c[j] > c[j + 1]) or (c[j] < m[i] and c[j] < c[j + 1]):
                k += 1
        out[i] = 100 * k / (n - 1)
    return out


def meanness(df, n=200):
    c, n = _col(df, "close"), _int(n, 3)
    return _mean_back(c, pd.Series(c).rolling(n).median().to_numpy("float64"), n),


def demarker(df, n=14):
    h, low = _col(df, "high", "low")
    a, b = _sum(_pos(_diff(h)), _int(n)), _sum(_pos(-_diff(low)), _int(n))
    return _div(a, a + b, .5),


@njit(cache=True)
def _countdown(h, low, c, combo):
    m = len(c)
    out = np.zeros((3, m))
    run = np.zeros(2, np.int64)
    on = np.zeros(2, np.bool_)
    count = np.zeros(2, np.int64)
    eighth, last = np.zeros(2), np.zeros(2)
    for i in range(4, m):
        for s in range(2):  # 0: buy, 1: sell, same rules on mirrored prices
            k = 1.0 if s == 0 else -1.0
            run[s] = run[s] + 1 if k * c[i] < k * c[i - 4] else 0
        for s in range(2):
            first = i
            if run[s] == 9:
                on[1 - s], count[1 - s] = False, 0
                if not on[s]:
                    on[s], count[s] = True, 0
                    last[s] = np.inf
                    if combo:
                        first = i - 8
            if not on[s]:
                continue
            k = 1.0 if s == 0 else -1.0
            ext = low if s == 0 else h
            for j in range(first, i + 1):
                x = k * c[j]
                if x > k * ext[j - 2]:
                    continue
                if combo:
                    if k * ext[j] >= k * ext[j - 1] or x >= k * c[j - 1] or x >= last[s]:
                        continue
                elif count[s] == 12 and k * ext[j] > eighth[s]:
                    continue
                count[s] += 1
                last[s] = x
                if count[s] == 8:
                    eighth[s] = x
                if count[s] == 13:
                    break
        for s in range(2):
            out[s, i] = count[s]
            if count[s] == 13:
                out[2, i] = 1.0 if s == 0 else -1.0
                on[s], count[s] = False, 0
    return out


def td_countdown(df):
    return tuple(_countdown(*_col(df, "high", "low", "close"), False))


def td_combo(df):
    return tuple(_countdown(*_col(df, "high", "low", "close"), True))


def smooth_cci(df, n=20, smooth=5):
    return _ema(_cci(df, _int(n, 2)), smooth),


def _inverse(x, smooth):
    return np.tanh(_wma(.1 * (x - 50), _int(smooth)))


def ifish_rsi(df, n=5, smooth=9):
    return _inverse(_rsi(_col(df, "close"), _int(n)), smooth),


def ifish_stoch(df, n=5, smooth=9):
    h, low, c = _col(df, "high", "low", "close")
    return _inverse(_place(c, h, low, _int(n, 2)), smooth),


def ifish_mfi(df, n=5, smooth=9):
    t = _typ(df)
    d, flow = _diff(t), t * _col(df, "volume")
    up = _sum(np.where(np.isnan(d), np.nan, np.where(d > 0, flow, 0)), _int(n))
    dn = _sum(np.where(np.isnan(d), np.nan, np.where(d < 0, flow, 0)), _int(n))
    return _inverse(100 * _div(up, up + dn, .5), smooth),


def fisher_rsi(df, n=14):
    return _fisher(_rsi(_col(df, "close"), _int(n)) / 50 - 1),


@njit(cache=True)
def _reach(lh, ll, v, a, b):
    out = np.full(len(lh), np.nan)
    for i in range(b, len(lh)):
        if not v[i] > 0:
            continue
        up = dn = -np.inf
        for k in range(a, b + 1):
            up = max(up, (lh[i] - ll[i - k]) / np.sqrt(k))
            dn = max(dn, (lh[i - k] - ll[i]) / np.sqrt(k))
        out[i] = (up - dn) / v[i]
    return out


def kase_peak(df, fast=8, slow=65):
    h, low, c = (np.log(x) for x in _col(df, "high", "low", "close"))
    a, b = sorted((_int(fast), _int(slow)))
    return _mean(_reach(h, low, _mean(_std(_diff(c), 9), 30), a, b), 3),


def kase_cd(df, fast=8, slow=65, signal=8):
    x = kase_peak(df, fast, slow)[0]
    return x - _mean(x, _int(signal, 2)),


def gain_loss(df, n=20):
    d, n = _pct(_col(df, "close")), _int(n, 2)
    up, dn = _pos(d), _pos(-d)
    return _div(_div(_sum(up, n), _sum(np.where(np.isnan(d), np.nan, d > 0), n)), _div(_sum(dn, n), _sum(np.where(np.isnan(d), np.nan, d < 0), n))),


def acceleration(df, n=10, lag=10):
    return _diff(_pct(_col(df, "close"), _int(n)), _int(lag)),


def smooth_roc(df, n=13, lag=21):
    return _pct(_ema(_col(df, "close"), n), _int(lag)),


def clenow(df, n=90, year=252):
    b, _, r2 = _line(np.log(_col(df, "close")), _int(n, 3))
    return 100 * (np.exp(np.clip(b * _int(year), -20, 20)) - 1) * r2,


def ts_momentum(df, n=252, skip=21):
    c, skip = _col(df, "close"), max(0, int(skip))
    a, b = _back(c, skip), _back(c, max(skip + 1, int(n)))
    return 100 * _div(a - b, b),


def momentum_atr(df, n=20):
    c = _col(df, "close")
    return in_atr(_diff(c, _int(n)), _atr(df, n), c),


def special_k(df):
    c = _col(df, "close")
    total = np.zeros(len(c))
    for lag, n, w in ((10, 10, 1), (15, 10, 2), (20, 10, 3), (30, 15, 4), (40, 50, 1), (65, 65, 2), (75, 75, 3), (100, 100, 4), (195, 130, 1), (265, 130, 2), (390, 130, 3), (530, 195, 4)):
        total = total + w * _mean(_pct(c, lag), n)
    return total, _mean(total, 100)


def _calm(x, df):
    """A difference of prices, exactly 0 when it is only rounding noise (1e-9 of the close)."""
    return np.where(np.abs(x) <= 1e-9 * np.abs(_col(df, "close")), 0.0, x)


def _awesome(df):
    m = _med(df)
    return _mean(m, 5) - _mean(m, 34)


def ao_saucer(df):
    a = _awesome(df)
    b, x, y = _calm(_back(a), df), _calm(_diff(a), df), _calm(_back(_diff(a)), df)
    return _side((b > 0) & (y < 0) & (x > 0), (b < 0) & (y > 0) & (x < 0)),


def ao_cross(df):
    return _cross(_calm(_awesome(df), df), 0.0),


def trix_signal(df, n=15, signal=9):
    x = _pct(_ema(_ema(_ema(_col(df, "close"), n), n), n))
    s = _ema(x, signal)
    return x, s, x - s


@njit(cache=True)
def _failure(r, low, high):
    out = np.zeros(len(r))
    on = np.zeros(2, np.bool_)
    dip = np.zeros(2, np.bool_)
    peak = np.full(2, np.nan)
    for i in range(len(r)):
        if np.isnan(r[i]):
            continue
        for s in range(2):
            x, level = (r[i], low) if s == 0 else (100 - r[i], 100 - high)
            if x < level:
                on[s], dip[s], peak[s] = True, False, np.nan
            elif on[s]:
                if np.isnan(peak[s]):
                    peak[s] = x
                elif x > peak[s]:
                    if dip[s]:
                        out[i] = 1.0 if s == 0 else -1.0
                        on[s] = False
                    else:
                        peak[s] = x
                elif x < peak[s]:
                    dip[s] = True
    return out


def rsi_failure(df, n=14, low=30.0, high=70.0):
    return _failure(np.round(_rsi(_col(df, "close"), _int(n)), 8), min(low, 50), max(high, 50)),


def rsi2(df, n=2, trend=200, low=10.0, high=90.0):
    c = _col(df, "close")
    r, m = np.round(_rsi(c, _int(n)), 8), _calm(c - _mean(c, _int(trend)), df)
    s = _side((m > 0) & (r < low), (m < 0) & (r > high))
    return np.where(s == np.r_[0.0, s[:-1]], 0.0, s),


def cumulative_rsi(df, n=2, bars=2):
    return _sum(_rsi(_col(df, "close"), _int(n)), _int(bars)),


def rsi_exit(df, n=14, low=30.0, high=70.0):
    return _cross(_rsi(_col(df, "close"), _int(n)), low, high),


def cci_exit(df, n=20, level=100.0):
    return _cross(np.round(_cci(df, _int(n, 2)), 8), -level, level),


def stoch_cross(df, n=14, smooth=3, signal=3, zone=20.0):
    k = _slow_k(df, n, smooth)
    k, d = np.round(k, 8), np.round(_mean(k, _int(signal, 2)), 8)
    s = _cross(k, d)
    return np.where(((s > 0) & (_back(k) < zone)) | ((s < 0) & (_back(k) > 100 - zone)), s, 0.0),


def _macd(df, fast, slow, signal=9):
    c = _col(df, "close")
    x = _ema(c, fast) - _ema(c, slow)
    return x, _ema(x, signal)


def macd_zero(df, fast=12, slow=26):
    return _cross(_macd(df, fast, slow)[0], 0.0),


def macd_cross(df, fast=12, slow=26, signal=9):
    return _cross(*_macd(df, fast, slow, signal)),


def macd_turn(df, fast=12, slow=26, signal=9):
    x, s = _macd(df, fast, slow, signal)
    h = x - s
    a, b = _back(h), _back(h, 2)
    return _side((h < 0) & (h > a) & (a <= b), (h > 0) & (h < a) & (a >= b)),


def _mid(df, n):
    h, low = _col(df, "high", "low")
    return (_max(h, _int(n)) + _min(low, _int(n))) / 2


def _cloud(df, conversion, base, span):
    return _back((_mid(df, conversion) + _mid(df, base)) / 2, _int(base)), _back(_mid(df, span), _int(base))


def cloud_thickness(df, conversion=9, base=26, span=52):
    a, b = _cloud(df, conversion, base, span)
    return 100 * np.abs(a - b) / _col(df, "close"),


def tenkan_kijun(df, conversion=9, base=26):
    return _cross(_mid(df, conversion), _mid(df, base)),


def chikou(df, base=26):
    h, low, c = _col(df, "high", "low", "close")
    return _side(c > _back(h, _int(base)), c < _back(low, _int(base))),


def cloud_break(df, conversion=9, base=26, span=52):
    a, b = _cloud(df, conversion, base, span)
    return _cross(_col(df, "close"), np.maximum(a, b), np.minimum(a, b)),


def kijun_distance(df, base=26, n=14):
    c = _col(df, "close")
    return in_atr(apart(c, _mid(df, base)), _atr(df, n), c),


def cloud_twist(df, conversion=9, base=26, span=52):
    return _cross((_mid(df, conversion) + _mid(df, base)) / 2, _mid(df, span)),


def _dm(df):
    h, low = _col(df, "high", "low")
    up, dn = _diff(h), -_diff(low)
    bad = np.isnan(up)
    return np.where(bad, np.nan, np.where((up > dn) & (up > 0), up, 0)), np.where(bad, np.nan, np.where((dn > up) & (dn > 0), dn, 0))


def _di(df, n):
    a, b = _dm(df)
    r = _atr(df, n)
    return 100 * _div(_wilder(a, n), r, 0), 100 * _div(_wilder(b, n), r, 0)


def di_cross(df, n=14):
    return _cross(*_di(df, n)),


def adx_turn(df, n=14):
    a, b = _di(df, n)
    x = _wilder(100 * _div(np.abs(a - b), a + b, 0), n)
    y, z = _back(x), _back(x, 2)
    turn = (x > y + 1e-9) & (y <= z + 1e-9)  # an ADX that no longer moves does not turn
    return _side(turn & (a > b), turn & (a < b)),


@njit(cache=True)
def _aroon(h, low, n):
    a, b = np.full(len(h), np.nan), np.full(len(h), np.nan)
    for i in range(n, len(h)):
        p = q = 0
        for k in range(1, n + 1):
            if h[i - k] > h[i - p]:
                p = k
            if low[i - k] < low[i - q]:
                q = k
        a[i], b[i] = n - p, n - q
    return a, b


def aroon_cross(df, n=25):
    return _cross(*_aroon(*_col(df, "high", "low"), _int(n, 2))),


def composite(df, n=14, momentum=9, fast=13, slow=33):
    c = _col(df, "close")
    x = _diff(_rsi(c, _int(n)), _int(momentum)) + _mean(_rsi(c, 3), 3)
    return x, _mean(x, _int(fast)), _mean(x, _int(slow))


def _double(x, n):
    e = _ema(x, n)
    return 2 * e - _ema(e, n)


def impulse_macd(df, n=34, signal=9):
    h, low, c = _col(df, "high", "low", "close")
    a, b, m = _wilder(h, n), _wilder(low, n), _double(_typ(df), n)
    x = 100 * np.where(np.isnan(m) | np.isnan(a), np.nan, np.where(m > a, m - a, np.where(m < b, m - b, 0))) / c
    s = _mean(x, _int(signal))
    return x, s, x - s


def td_rei(df, n=5):
    h, low, c = _col(df, "high", "low", "close")
    a, b = _diff(h, 2), _diff(low, 2)
    c7, c8 = _back(c, 7), _back(c, 8)
    weak = (_back(h, 2) < c7) & (_back(h, 2) < c8) & (h < _back(h, 5)) & (h < _back(h, 6))
    strong = (_back(low, 2) > c7) & (_back(low, 2) > c8) & (low > _back(low, 5)) & (low > _back(low, 6))
    x = np.where(np.isnan(c8), np.nan, np.where(weak | strong, 0.0, a + b))
    return 100 * _div(_sum(x, _int(n)), _sum(np.abs(a) + np.abs(b), _int(n)), 0),


def rainbow(df, n=10):
    c, n = _col(df, "close"), _int(n, 2)
    lines, x = [], c
    for _ in range(10):
        x = _mean(x, 2)
        lines.append(x)
    r = np.array(lines)
    width = _max(c, n) - _min(c, n)
    return 100 * _div(c - r.mean(axis=0), width), 100 * _div(r.max(axis=0) - r.min(axis=0), width)


def three_ten(df, fast=3, slow=10, signal=16):
    c = _col(df, "close")
    x = 100 * (_mean(c, _int(fast)) - _mean(c, _int(slow))) / c
    return x, _mean(x, _int(signal))


def pinball(df, n=3):
    return _rsi(_diff(_col(df, "close")), _int(n)),


def trend_score(df, first=11, last=20):
    c = _col(df, "close")
    a, b = sorted((_int(first), _int(last)))
    total = np.zeros(len(c))
    for k in range(a, b + 1):
        p = _back(c, k)
        total = total + np.where(np.isnan(p), np.nan, np.where(c >= p, 1.0, -1.0))
    return total,


def stochastic_macd(df, n=45, fast=12, slow=26, signal=9):
    h, low, c = _col(df, "high", "low", "close")
    n = _int(n, 2)
    x = 100 * _div(_ema(c, fast) - _ema(c, slow), _max(h, n) - _min(low, n), 0)
    return x, _ema(x, signal)


def slow_rsi(df, smooth=6, n=14):
    c = _col(df, "close")
    d = c - _ema(c, smooth)
    up, dn = _wilder(_pos(d), n), _wilder(_pos(-d), n)
    return 100 * _div(up, up + dn, .5),


def bw_zone(df):
    a = _awesome(df)
    b = a - _mean(a, 5)
    x, y = _calm(_diff(a), df), _calm(_diff(b), df)
    return _side((x > 0) & (y > 0), (x < 0) & (y < 0)),


# ================================================================ cycles

@njit(cache=True)
def _flex(f, n, trend):
    out = np.full(len(f), np.nan)
    ms = np.nan
    for i in range(n, len(f)):
        slope = 0.0 if trend else (f[i - n] - f[i]) / n
        t = 0.0
        for k in range(1, n + 1):
            t += f[i] + k * slope - f[i - k]
        t /= n
        if np.isnan(t):
            continue
        ms = t * t if np.isnan(ms) else .04 * t * t + .96 * ms
        out[i] = t / np.sqrt(ms) if ms > 0 else 0.0
    return out


def trendflex(df, n=20):
    n = _int(n, 2)
    return _flex(_ss(_col(df, "close"), n / 2), n, True),


def reflex(df, n=20):
    n = _int(n, 2)
    return _flex(_ss(_col(df, "close"), n / 2), n, False),


def rocket_rsi(df, n=10, smooth=8):
    n = _int(n, 2)
    x = _ss(_diff(_col(df, "close"), n - 1), _int(smooth, 2))
    return _fisher(_share(apart(_diff(x), 0, _col(df, "close")), n) / 50 - 1),


@njit(cache=True)
def _one_pole(c, a):
    out = np.zeros(len(c))
    for i in range(1, len(c)):
        out[i] = .5 * (1 + a) * (c[i] - c[i - 1]) + a * out[i - 1]
    return out


def even_sine(df, n=40, smooth=10):
    w = 2 * PI / _int(n, 5)
    f = _ss(_one_pole(_col(df, "close"), (1 - np.sin(w)) / np.cos(w)), _int(smooth, 2))
    return _div(_mean(f, 3), _rms(f, 3), 0),


@njit(cache=True)
def _wheel(c, n):
    out = np.full((4, len(c)), np.nan)
    j = 2 * np.pi * np.arange(n) / n
    wave = np.stack((np.cos(j), -np.sin(j)))
    prev = np.nan
    for i in range(n - 1, len(c)):
        m, s, flat = 0.0, 0.0, True
        for k in range(n):
            m += c[i - k] / n
            flat = flat and c[i - k] == c[i]
        for k in range(n):
            s += (c[i - k] - m) ** 2
        r = np.zeros(2)
        for q in range(2):
            wm, ws, x = wave[q].mean(), 0.0, 0.0
            for k in range(n):
                ws += (wave[q, k] - wm) ** 2
                x += (wave[q, k] - wm) * (c[i - k] - m)
            if not flat and s > 0 and ws > 0:
                r[q] = round(x / np.sqrt(s * ws), 9)
        a = prev if not np.isnan(prev) else 0.0
        if r[1] != 0:
            a = 90 + np.degrees(np.arctan(r[0] / r[1]))
            if r[1] > 0:
                a -= 180
            a = round(a, 8)
        if not np.isnan(prev) and prev - a < 270 and a < prev:
            a = prev
        state = 0.0
        if not np.isnan(prev) and abs(a - prev) < 9:
            state = 1.0 if a >= 0 else -1.0
        out[0, i], out[1, i], out[2, i], out[3, i] = r[0], r[1], a, state
        prev = a
    return out


def correlation_cycle(df, n=20):
    return tuple(_wheel(_col(df, "close"), _int(n, 4)))


@njit(cache=True)
def _band(x, f, s):
    out = np.zeros(len(x))
    for i in range(2, len(x)):
        out[i] = .5 * (1 - s) * (x[i] - x[i - 2]) + f * (1 + s) * out[i - 1] - s * out[i - 2]
    return out


def _band_terms(n, width):
    g = 1 / np.cos(2 * PI * min(max(width, .01), .9) / n)
    return np.cos(2 * PI / n), g - np.sqrt(g * g - 1)


@njit(cache=True)
def _voss(f, order):
    out = np.zeros(len(f))
    for i in range(len(f)):
        t = 0.0
        for k in range(order):
            if i - order + k >= 0:
                t += (k + 1) / order * out[i - order + k]
        out[i] = (3 + order) / 2 * f[i] - t
    return out


def voss(df, n=20, predict=3, width=0.25):
    c = _col(df, "close")
    f = _band(c, *_band_terms(_int(n, 5), width))
    return 100 * _voss(f, 3 * _int(predict)) / c, 100 * f / c


@njit(cache=True, fastmath=True)
def _power(corr, cs, sn):
    a = b = 0.0
    for k in range(len(corr)):
        a += corr[k] * cs[k]
        b += corr[k] * sn[k]
    return a * a + b * b


@njit(cache=True)
def _periodogram(f):
    m = len(f)
    out = np.full(m, np.nan)
    cs, sn = np.zeros((49, 49)), np.zeros((49, 49))
    for p in range(10, 49):
        for k in range(3, 49):
            cs[p, k], sn[p, k] = np.cos(2 * np.pi * k / p), np.sin(2 * np.pi * k / p)
    r, corr = np.zeros(49), np.zeros(49)
    top, dc = 0.0, np.nan
    for i in range(50, m):
        x0, x1, x2 = f[i], f[i - 1], f[i - 2]
        mx = (x0 + x1 + x2) / 3
        x0, x1, x2 = x0 - mx, x1 - mx, x2 - mx
        sx = x0 * x0 + x1 * x1 + x2 * x2
        for k in range(3, 49):
            y0, y1, y2 = f[i - k], f[i - k - 1], f[i - k - 2]
            my = (y0 + y1 + y2) / 3
            y0, y1, y2 = y0 - my, y1 - my, y2 - my
            q = sx * (y0 * y0 + y1 * y1 + y2 * y2)
            corr[k] = (x0 * y0 + x1 * y1 + x2 * y2) / np.sqrt(q) if q > 0 else 0.0
        top *= .995
        for p in range(10, 49):
            q = _power(corr, cs[p], sn[p])
            r[p] = .2 * q * q + .8 * r[p]
            if r[p] > top:
                top = r[p]
        if top > 0:
            u = v = 0.0
            for p in range(10, 49):
                if r[p] >= .5 * top:
                    u += p * r[p]
                    v += r[p]
            if v > 0:
                dc = u / v
        out[i] = dc
    return out


def autocorr_period(df):
    return _periodogram(_roof(df)),


@njit(cache=True)
def _adaptive(f, dc, kind):
    out = np.full(len(f), np.nan)
    for i in range(len(f)):
        if np.isnan(dc[i]):
            continue
        n = int(np.floor(dc[i] / (2 if kind == 0 else 1) + 1e-6))
        if kind == 0:
            up = dn = 0.0
            for k in range(n):
                d = f[i - k] - f[i - k - 1]
                up += max(d, 0.0)
                dn += max(-d, 0.0)
            out[i] = 100 * up / (up + dn) if up + dn > 0 else 50.0
            continue
        a = f[i - n + 1:i + 1]
        if kind == 1:
            hi, lo = a.max(), a.min()
            out[i] = 100 * (f[i] - lo) / (hi - lo) if hi > lo else 50.0
        else:
            m, t = a.mean(), 0.0
            for k in range(n):
                t += (a[k] - m) ** 2
            out[i] = (f[i] - m) / (.015 * np.sqrt(t / n)) if t > 0 else 0.0
    return out


def _adapt(kind):
    def f(df):
        x = _roof(df)
        return _ss(_adaptive(x, _periodogram(x), kind), 10),
    return f


def decycler_osc(df, fast=100, slow=125):
    c = _col(df, "close")

    def osc(n, k):
        return 100 * k * _hp(c - _hp(c, n), n / 2) / c
    return osc(_int(fast, 6), 1.2), osc(_int(slow, 6), 1.0)


def _hann(n):
    return 1 - np.cos(2 * PI * np.arange(1, n + 1) / (n + 1))


def hann_rsi(df, n=14):
    d, w = _diff(_col(df, "close")), _hann(_int(n, 2))
    up, dn = _fir(_pos(d), w), _fir(_pos(-d), w)
    return _div(up - dn, up + dn, 0),


def hann_dmi(df, n=14):
    a, b = _dm(df)
    return 100 * _fir(_wilder(a - b, n), _hann(_int(n, 2))) / _col(df, "close"),


@njit(cache=True)
def _passband(c, a, b):
    out = np.zeros(len(c))
    for i in range(2, len(c)):
        out[i] = (a - b) * c[i] + (b * (1 - a) - a * (1 - b)) * c[i - 1] + (2 - a - b) * out[i - 1] - (1 - a) * (1 - b) * out[i - 2]
    return out


def super_passband(df, fast=40, slow=60, window=50):
    c = _col(df, "close")
    x = _passband(c, 5 / _int(fast, 6), 5 / _int(slow, 6))
    r = _rms(x, _int(window, 2))
    return 100 * x / c, 100 * r / c, -100 * r / c


@njit(cache=True)
def _lead(x, a):
    out = np.zeros(len(x))
    for i in range(1, len(x)):
        out[i] = (1 + a / 2) * (x[i] - x[i - 1]) + (1 - a) * out[i - 1]
    return out


def bandpass(df, n=20, width=0.3):
    n, width = _int(n, 6), min(max(width, .01), .9)
    x = _agc(_band(_lead(_col(df, "close"), _alpha(n, .25 * width)), *_band_terms(n, width)))
    return x, _lead(x, _alpha(n, 1.5 * width))


def _gravity(df, n):
    p = _med(df)
    up = _fir(p, np.arange(1.0, n + 1)) * (n * (n + 1) / 2)
    return -_div(up, _sum(p, n)) + (n + 1) / 2


def _stoch4(x, n):
    a, b = _min(x, n), _max(x, n)
    return _fir(_div(x - a, b - a, 0), np.array([4., 3, 2, 1]))


def stoch_cg(df, n=8):
    n = _int(n, 2)
    x = 2 * (_stoch4(_gravity(df, n), n) - .5)
    return x, .96 * (_back(x) + .02)


def fisher_cg(df, n=8):
    n = _int(n, 2)
    x = _fisher(1.98 * (_stoch4(_gravity(df, n), n) - .5))
    return x, _back(x)


def stoch_cyber(df, alpha=0.07, n=8):
    a = min(max(alpha, .001), .99)
    x = _hp_run(_fir(_med(df), np.array([1., 2, 2, 1])), (1 - a / 2) ** 2, 2 * (1 - a), -(1 - a) ** 2)
    y = 2 * (_stoch4(x, _int(n, 2)) - .5)
    return y, .96 * (_back(y) + .02)


def universal(df, n=20):
    return _agc(_ss(_diff(_col(df, "close"), 2) / 2, _int(n, 2))),


@njit(cache=True)
def _cut_band(c, f, s, n):
    out = np.full(len(c), np.nan)
    for i in range(n + 1, len(c)):
        a = b = 0.0
        for k in range(n - 1, -1, -1):
            a, b = .5 * (1 - s) * (c[i - k] - c[i - k - 2]) + f * (1 + s) * a - s * b, a
        out[i] = a
    return out


def truncated_band(df, n=20, width=0.1, bars=10):
    c = _col(df, "close")
    f, s = _band_terms(_int(n, 5), width)
    return 100 * _cut_band(c, f, s, _int(bars)) / c, 100 * _band(c, f, s) / c


@njit(cache=True)
def _synthetic(p, dc):
    out = np.full(len(p), np.nan)
    a = b = np.nan
    for i in range(len(p)):
        if np.isnan(dc[i]):
            continue
        if np.isnan(a):
            a = b = p[i]
        else:
            a += 2 / (dc[i] / 4 + 1) * (p[i] - a)
            b += 2 / (dc[i] / 2 + 1) * (p[i] - b)
        out[i] = 100 * (a - b) / p[i]
    return out


def synthetic_price(df):
    return _synthetic(_med(df), _periodogram(_roof(df))),


@njit(cache=True)
def _turning(x, q, lo, hi):
    out = np.full(len(x), np.nan)
    p = (lo + hi) / 2
    for i in range(1, len(x)):
        if np.isnan(q[i - 1]):
            continue
        w = q[i] * (x[i] - x[i - 1]) - x[i] * (q[i] - q[i - 1])
        if w > 0:
            p = min(max(2 * np.pi * (x[i] ** 2 + q[i] ** 2) / w, lo), hi)
        out[i] = p
    return out


def instant_period(df, fast=8, slow=48):
    a, b = sorted((_int(fast, 3), _int(slow, 4)))
    x = _agc(_roof(df, b, a))
    return np.clip(_ss(_turning(x, _agc(_diff(x)), float(a), float(b)), a), a, b),


def onset(df, slow=100, fast=30):
    x = _agc(_roof(df, _int(slow, 4), _int(fast, 2)))
    return tuple((x + k) / (k * x + 1) for k in (.85, .4))


def mesa_stoch(df, n=20):
    x = _roof(df)
    return _ss(_place(x, x, x, _int(n, 2)), 10),


@njit(cache=True)
def _hold_fisher(x):
    out = np.full(len(x), np.nan)
    y = np.nan
    for i in range(len(x)):
        if abs(x[i]) < 2:
            y = .5 * np.log((1 + x[i] / 2) / (1 - x[i] / 2))
        out[i] = y
    return out


def deviation_osc(df, n=40):
    n = _int(n, 4)
    f = _ss(_diff(_col(df, "close"), 2), n / 2)
    return _hold_fisher(_div(f, _rms(f, n), 0)),


def elegant(df, n=20, window=50):
    d = _diff(_col(df, "close"), 2)
    return _ss(np.tanh(_div(d, _rms(d, _int(window, 2)), 0)), _int(n, 2)),


def cybernetic(df, slow=30, fast=20, window=100):
    x = _ss(_hp2(_col(df, "close"), _int(slow, 3)), _int(fast, 2))
    return _div(x, _rms(x, _int(window, 2)), 0),


def precision_trend(df, slow=250, fast=40):
    c = _col(df, "close")
    x = _hp2(c, _int(slow, 3)) - _hp2(c, _int(fast, 3))
    return 100 * x / c, 100 * _int(fast, 3) / (2 * PI) * _diff(x) / c


@njit(cache=True)
def _follow(x, a):
    out = np.full(len(x), np.nan)
    y = np.nan
    for i in range(len(x)):
        if not np.isnan(x[i]):
            y = x[i] if np.isnan(y) else y + a * (x[i] - y)
        out[i] = y
    return out


def recursive_median(df, fast=12, slow=30):
    c = _col(df, "close")
    m = pd.Series(c).rolling(5).median().to_numpy("float64")
    return 100 * _hp(_follow(m, _alpha(_int(fast, 5))), _int(slow, 3)) / c,


# ================================================================ volume

def volume_roc(df, n=14):
    return _pct(_col(df, "volume"), _int(n)),


@njit(cache=True)
def _tvi(d, v, tick):
    out = np.zeros(len(d))
    side = 0.0
    for i in range(1, len(d)):
        if d[i] > tick:
            side = 1.0
        elif d[i] < -tick:
            side = -1.0
        out[i] = out[i - 1] + side * v[i]
    return out


def trade_volume(df, tick=0.05):
    return _tvi(_pct(_col(df, "close")), _col(df, "volume"), abs(tick)),


def finite_volume(df, n=22, cutoff=0.3):
    h, low, c, v = _col(df, "high", "low", "close", "volume")
    t = _typ(df)
    m = c - (h + low) / 2 + _diff(t)
    k = abs(cutoff) / 100 * c
    f = np.where(np.isnan(m), np.nan, _side(m > k, m < -k))
    return 100 * _div(_sum(f * v, _int(n)), _sum(v, _int(n)), 0),


def volume_flow(df, n=130, cutoff=0.2, cap=2.5, smooth=3):
    c, v = _col(df, "close", "volume")
    t, n = _typ(df), _int(n)
    k = abs(cutoff) * _std(_diff(np.log(t)), 30) * c
    usual = _back(_mean(v, n))
    d = _diff(t)
    x = np.where(np.isnan(k) | np.isnan(usual), np.nan, _side(d > k, d < -k) * np.minimum(v, np.nan_to_num(usual) * cap))
    return _ema(_div(_sum(x, n), usual), smooth),


def demand_index(df, n=19, usual=10):
    h, low, c, v = _col(df, "high", "low", "close", "volume")
    p, usual = h + low + 2 * c, _int(usual)
    q = _back(p)
    r = _mean(_max(h, 2) - _min(low, 2), usual)
    w = _div(v, _mean(v, usual), 0)
    k = np.minimum(_div(.375 * (p + q), r, 0) * np.abs(p - q) / np.fmin(p, q), 50)
    weak = w * np.exp(-k)
    bad = np.isnan(k) | np.isnan(w)
    buy = _ema(np.where(bad, np.nan, np.where(p >= q, w, weak)), n)
    sell = _ema(np.where(bad, np.nan, np.where(p <= q, w, weak)), n)
    return 100 * _div(buy - sell, np.maximum(buy, sell), 0),


def _total(x):
    return np.cumsum(np.nan_to_num(x))


def balance_range(df):
    c = _col(df, "close")
    return _total(100 * np.sign(_diff(c)) * _true_range(df) / c),


def _obv(df):
    c, v = _col(df, "close", "volume")
    return _total(np.sign(_diff(c)) * v)


def obv_modified(df, smooth=7, signal=10):
    x = _ema(_obv(df), smooth)
    return x, _ema(x, signal)


def obv_osc(df, fast=5, slow=20):
    x = _obv(df)
    return _div(_ema(x, fast) - _ema(x, slow), _mean(_col(df, "volume"), _int(slow))),


def obv_rsi(df, n=14):
    return _rsi(_obv(df), _int(n)),


def net_volume(df):
    c, v = _col(df, "close", "volume")
    return np.sign(_diff(c)) * v,


def vw_rsi(df, n=14):
    c, v = _col(df, "close", "volume")
    d = _diff(c) * v
    up, dn = _wilder(_pos(d), n), _wilder(_pos(-d), n)
    return 100 * _div(up, up + dn, .5),


def vw_momentum(df, n=20):
    d, v = _pct(_col(df, "close")), _col(df, "volume")
    return _div(_sum(d * v, _int(n)), _sum(np.where(np.isnan(d), np.nan, v), _int(n)), 0),


def volume_accumulation(df, n=20):
    c, v = _col(df, "close", "volume")
    return 100 * _div(_sum(v * (c - _med(df)), _int(n)), _sum(v * c, _int(n)), 0),


@njit(cache=True)
def _same_slot(slot, x, n):
    """x against the mean of the last n values met in the same slot, this bar left out."""
    out = np.full(len(x), np.nan)
    past, seen = np.zeros((7 * 1440, n)), np.zeros(7 * 1440, np.int64)
    for i in range(len(x)):
        s = slot[i]
        if seen[s] >= n:
            m = past[s].sum() / n
            if m > 0:
                out[i] = x[i] / m
        past[s, seen[s] % n] = x[i]
        seen[s] += 1
    return out


def _slot(df):
    t = df["timestamp"].dt
    return (t.hour * 60 + t.minute).to_numpy("int64"), t.day_of_week.to_numpy("int64")


def weekday_volume(df, weeks=4):
    m, d = _slot(df)
    return _same_slot(d * 1440 + m, _col(df, "volume"), _int(weeks)),


def day_rvol(df, days=10):
    t = df["timestamp"]
    if (trading_day(df) != t.dt.floor("D")).any():  # a market that reopens on Sunday evening: its day runs from 17:00 to 17:00 in New York
        t = t.dt.tz_convert("America/New_York").dt.tz_localize(None) + pd.Timedelta(hours=7)
    total = df["volume"].groupby(t.dt.floor("D")).cumsum().to_numpy("float64")
    return _same_slot((t.dt.hour * 60 + t.dt.minute).to_numpy("int64"), total, _int(days)),


def volume_spike(df, n=20, mult=2.0):
    o, c, v = _col(df, "open", "close", "volume")
    big = v > mult * _back(_mean(v, _int(n)))
    return _side(big & (c > o), big & (c < o)),


def volume_dry(df, n=20, share=0.6):
    v, n = _col(df, "volume"), _int(n, 2)
    return ((v == _min(v, n)) & (v < share * _back(_mean(v, n)))).astype("float64"),


def pocket_pivot(df, n=10):
    c, v = _col(df, "close", "volume")
    d = _diff(c)
    dn = _back(_max(np.where(np.isnan(d), np.nan, np.where(d < 0, v, 0)), _int(n)))
    return ((d > 0) & (v > dn)).astype("float64"),


@njit(cache=True)
def _distribution(c, v, n, drop, forget):
    out = np.full(len(c), np.nan)
    for i in range(n, len(c)):
        k, top = 0, 0.0
        for j in range(i, i - n, -1):
            if c[j] <= c[j - 1] * (1 - drop / 100) and v[j] > v[j - 1] and top < c[j] * (1 + forget / 100):
                k += 1
            top = max(top, c[j])
        out[i] = k
    return out


def distribution_days(df, n=25, drop=0.2, forget=5.0):
    return _distribution(*_col(df, "close", "volume"), _int(n), abs(drop), abs(forget)),


def smart_money(df, first=30, last=60):
    o, c = _col(df, "open", "close")
    t = df["timestamp"]
    step = t.diff().median().total_seconds() / 60 if len(t) > 1 else 1440
    if not step <= 120:
        return np.full(len(c), np.nan),
    ny = t.dt.tz_convert("America/New_York").dt
    m = (ny.hour * 60 + ny.minute).to_numpy()
    move = 100 * (c / o - 1)
    early, late = (m + step > 570) & (m < 570 + first), (m + step > 960 - last) & (m < 960)
    return np.cumsum(np.where(late, move, 0) - np.where(early, move, 0)),


@njit(cache=True)
def _corr(x, y, n):
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        a, b = x[i - n + 1:i + 1], y[i - n + 1:i + 1]
        if a.max() == a.min() or b.max() == b.min():
            continue
        p, q = a - a.mean(), b - b.mean()
        out[i] = (p * q).sum() / np.sqrt((p * p).sum() * (q * q).sum())
    return out


def pv_corr(df, n=20):
    return _corr(*_col(df, "close", "volume"), _int(n, 3)),


def volume_confirmation(df, fast=5, slow=20, signal=8):
    c, v = _col(df, "close", "volume")
    a, b, k = _int(fast), _int(slow, 2), _int(signal)

    def weighted(x, n):
        return _div(_sum(x * v, n), _sum(v, n))
    x = 100 * (weighted(c, b) / _mean(c, b) - 1) * weighted(c, a) / _mean(c, a) * _div(_mean(v, a), _mean(v, b))
    return x, weighted(x, k)


@njit(cache=True)
def _rank(x, n):
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        k = 0
        for j in range(i - n + 1, i + 1):
            k += x[j] <= x[i]
        out[i] = 100 * k / n
    return out


def volume_percentile(df, n=100):
    return _rank(_col(df, "volume"), _int(n, 2)),


def dollar_volume(df, n=20):
    c, v = _col(df, "close", "volume")
    return _mean(c * v, _int(n)),


def cumulative_flow(df):
    t = _typ(df)
    return _total(np.sign(_diff(t)) * t * _col(df, "volume")),


def volume_trend(df, n=20):
    v, n = _col(df, "volume"), _int(n, 2)
    return 100 * _div(_line(v, n)[0], _mean(v, n), 0),


def ar_br(df, n=26):
    o, h, low, c = _col(df, "open", "high", "low", "close")
    n, p = _int(n), _back(c)
    return 100 * _div(_sum(h - o, n), _sum(o - low, n)), 100 * _div(_sum(_pos(h - p), n), _sum(_pos(p - low), n))


def cr_energy(df, n=26):
    h, low = _col(df, "high", "low")
    m, n = _back(_med(df)), _int(n)
    return 100 * _div(_sum(_pos(h - m), n), _sum(_pos(m - low), n)),


def td_pressure(df, n=10):
    o, h, low, c, v = _col(df, "open", "high", "low", "close", "volume")
    return 100 * _div(_sum(_div(c - o, h - low, 0) * v, _int(n)), _sum(v, _int(n)), 0),


def better_volume(df, n=20):
    o, h, low, c, v = _col(df, "open", "high", "low", "close", "volume")
    r, n = h - low, _int(n, 2)
    buy = np.where(c > o, _div(r, 2 * r + o - c, .5), np.where(c < o, _div(r + c - o, 2 * r + c - o, .5), .5)) * v
    up, dn = buy * r, (v - buy) * r
    dense = _div(v, r, 0)
    climb, fall = (c > o) & (up == _max(up, n)) & (up > 0), (c < o) & (dn == _max(dn, n)) & (dn > 0)
    churn = (dense == _max(dense, n)) & (dense > 0)
    return np.select([_max(v, n) == 0, (climb | fall) & churn, climb, fall, churn, v == _min(v, n)], [np.nan, 4.0, 1.0, 2.0, 3.0, 5.0], 0.0),


def nvi_signal(df, n=255):
    c, v = _col(df, "close", "volume")
    x = 1000 * np.exp(_total(np.where(v < _back(v), _diff(np.log(c)), 0)))
    return x, _ema(x, n)


def facilitation(df):
    h, low, v = _col(df, "high", "low", "volume")
    a, b = _diff(_div(h - low, v)), _diff(v)
    return np.select([(a > 0) & (b > 0), (a < 0) & (b < 0), (a > 0) & (b < 0), (a < 0) & (b > 0)], [1.0, 2.0, 3.0, 4.0], 0.0),


def money_flow_osc(df, n=20):
    h, low, v = _col(df, "high", "low", "volume")
    a, b = h - _back(low), _back(h) - low
    k = _div(a - b, a + b, 0)
    return _div(_sum(k * v, _int(n)), _sum(np.where(np.isnan(k), np.nan, v), _int(n)), 0),


def pv_rank(df):
    c, v = _col(df, "close", "volume")
    a, b = _diff(c), _diff(v)
    return np.where(np.isnan(a), np.nan, np.where(a >= 0, np.where(b >= 0, 1.0, 2.0), np.where(b < 0, 3.0, 4.0))),


# ================================================================ texts shared by the formulas

T = {
    "ema": "EMA(x, n) : première valeur sur la n-ième valeur connue de x = moyenne simple de ces n valeurs, NaN avant, puis y = y[1] + 2 / (n + 1) × (x - y[1]).",
    "wil": "Wilder(x, n) : première valeur sur la n-ième valeur connue de x = moyenne simple de ces n valeurs, NaN avant, puis y = y[1] + (x - y[1]) / n.",
    "rsi": "RSI(x, n) : d = x - x[1] (NaN sur la première valeur), U = Wilder(max(d, 0), n), D = Wilder(max(-d, 0), n), RSI = 100 × U / (U + D), et 50 si U + D = 0.",
    "sto": "Stoch(x, h, l, n) = 100 × (x - plus petit l des n barres) / (plus grand h - plus petit l des n barres), et 50 si les deux sont égaux.",
    "atr": "ATR(n) = Wilder(TR, n) avec TR = max(H, C[1]) - min(L, C[1]), NaN sur la première barre.",
    "wma": "WMA(x, n) : moyenne pondérée, poids n sur la barre courante, puis n - 1, jusqu'à 1 sur la plus ancienne.",
    "ss": "SS(x, p) : a = exp(-1.414 π / p), c2 = 2 a cos(1.414 π / p) (radians), c3 = -a², c1 = 1 - c2 - c3, y = c1 (x + x[1]) / 2 + c2 y[1] + c3 y[2], et les deux premières sorties valent x.",
    "hp": "HP(x, p) : w = 0.707 × 2π / p, a = (cos w + sin w - 1) / cos w, y = (1 - a/2)² (x - 2 x[1] + x[2]) + 2 (1 - a) y[1] - (1 - a)² y[2], et les deux premières sorties valent 0.",
    "hp2": "HP(x, p) : a = exp(-1.414 π / p), c2 = 2 a cos(1.414 π / p) (radians), c3 = -a², y = (1 + c2 - c3) / 4 × (x - 2 x[1] + x[2]) + c2 y[1] + c3 y[2], et les deux premières sorties valent 0.",
    "agc": "AGC(x) : pic = max(0.991 × pic[1], valeur absolue de x), pic = 0 avant la première valeur connue, AGC = x / pic, et 0 si pic = 0.",
    "cross": "a croise b à la hausse quand a > b et a[1] <= b[1], à la baisse quand a < b et a[1] >= b[1]. Un écart de 1e-9 × b au plus compte comme une égalité. Une valeur NaN ne donne pas de croisement.",
    "side": "Sinon 0, y compris tant qu'une valeur manque.",
    "std": "Écart-type : celui de la population (diviseur n).",
    "bp": "BP(x) : f = cos(2π / n), g = 1 / cos(2π × width / n), s = g - racine(g² - 1), y = 0.5 (1 - s)(x - x[2]) + f (1 + s) y[1] - s y[2], et y = 0 sur les deux premières barres.",
    "roof": "Filt = SS(HP(C, 48), 10).",
    "dc": "Période dominante DC (périodogramme d'autocorrélation d'Ehlers), calculée à partir de la barre d'indice 50 (la première barre a l'indice 0), NaN avant. Pour chaque retard k de 3 à 48 : r(k) = corrélation de "
          "Pearson entre (Filt, Filt[1], Filt[2]) et (Filt[k], Filt[k+1], Filt[k+2]), 0 si un des deux est constant. Pour chaque période p de 10 à 48 : A = somme sur k de r(k) cos(2πk / p), "
          "B = somme sur k de r(k) sin(2πk / p), S = A² + B², R(p) = 0.2 S² + 0.8 R(p)[1], R(p) partant de 0. M = le plus grand entre 0.995 × M[1] et tous les R(p), M partant de 0. "
          "DC = somme de p × R(p) / somme de R(p), sur les seules périodes où R(p) >= 0.5 M. Si aucune ne convient ou si M = 0, DC garde sa valeur d'avant.",
    "macd": "MACD = EMA(C, fast) - EMA(C, slow), signal = EMA(MACD, signal).",
    "ao": "AO = moyenne simple 5 - moyenne simple 34 de (H + L) / 2.",
    "mid": "Milieu(n) = (plus haut H + plus bas L des n barres) / 2.",
    "di": "hausse = H - H[1], baisse = L[1] - L, DM+ = hausse si hausse > baisse et hausse > 0, sinon 0, DM- = baisse si baisse > hausse et baisse > 0, sinon 0 (NaN sur la première barre). "
          "DI+ = 100 × Wilder(DM+, n) / ATR(n), DI- = 100 × Wilder(DM-, n) / ATR(n), 0 si ATR = 0.",
    "cci": "TP = (H + L + C) / 3, CCI(n) = (TP - moyenne simple de TP) / (0.015 × moyenne sur n barres des écarts absolus à cette moyenne), et 0 si le diviseur est nul.",
    "cloud": "A = (Milieu(conversion) + Milieu(base)) / 2 et B = Milieu(span), tous deux pris base barres plus tôt (nuage affiché sous la barre courante). Décalage de base barres pleines, comme ICHIMOKU ici, alors que certains graphiques décalent de base - 1.",
    "obv": "OBV : part de 0 sur la première barre, + V si C > C[1], - V si C < C[1], inchangé sinon.",
    "cd": "Setup : achat = barres de suite où C < C[4], vente = barres de suite où C > C[4]. Quand une suite atteint exactement 9 : le compte du côté opposé est annulé, et le compte de ce côté s'ouvre à 0 s'il n'est pas déjà ouvert "
          "(un compte ouvert continue sans repartir).",
}
TAIL = "Notation : O, H, L, C, V = ouverture, plus haut, plus bas, clôture, volume, x[k] = valeur k barres avant. Une fenêtre de n barres comprend la barre courante et donne NaN tant qu'une de ses valeurs manque. Sauf mention, diviser par zéro donne NaN."
NEEDS = {"rsi": ("wil",), "atr": ("wil",), "di": ("atr", "wil"), "dc": ("roof", "hp", "ss"), "macd": ("ema",)}
G, Y, W, U = "Momentum Indicators", "Cycle Indicators", "Volume Indicators", "Trend"
SIDE = ("side",)
LIST: list[Entry] = []


def _add(name, label, group, params, outputs, compute, what, read, formula, uses="", words="", stance=None, bounds=None, overlay=False):
    keys = []
    for k in uses.split():
        keys += [q for q in (k, *NEEDS.get(k, ())) if q not in keys]
    default = "Réglages par défaut : " + ", ".join(f"{k} = {v}" for k, v in params.items()) + "." if params else ""
    text = " ".join(x for x in (formula, *(T[k] for k in keys), TAIL, default) if x)
    LIST.append(Entry(name, label, group, params, outputs, overlay, compute, what, read, text, words, stance, (), bounds))


# ---------------------------------------------------------------- momentum
_add("DSSBRESSERT", "Double Smoothed Stochastic (Bressert)", G, {"n": 13, "smooth": 8}, ("dss",), dss_bressert,
     "Un stochastique calculé deux fois et lissé deux fois.", "Au-dessus de 80 le prix est haut dans sa zone, au-dessous de 20 il est bas, et le passage de 50 donne le sens.",
     "X = EMA(Stoch(C, H, L, n), smooth), puis DSS = EMA(Stoch(X, X, X, n), smooth).", "sto ema", "dss, bressert, double stochastique, double stochastic, stochastique double lissé", ("value", 50), (0, 100))
_add("PROJOSC", "Projection Oscillator", G, {"n": 14, "smooth": 3}, ("line", "signal"), projection,
     "La place du prix entre deux bandes inclinées selon la pente récente.", "Près de 100 le prix touche le haut de sa bande inclinée, près de 0 le bas.",
     "Version de Mel Widner. a = pente de la droite des moindres carrés de H sur n barres, b = même pente pour L. Haut = maximum pour k de 0 à n - 1 de H[k] + k × a, Bas = minimum pour k de 0 à n - 1 de L[k] + k × b. "
     "line = 100 × (C - Bas) / (Haut - Bas), 50 si Haut = Bas. signal = EMA(line, smooth).", "ema", "oscillateur de projection, projection bands, widner", ("value", 50), (0, 100))
_add("INERTIA", "Inertia", G, {"n": 20, "vol": 10, "smooth": 14}, ("inertia",), inertia,
     "La tendance de fond de la volatilité relative, dans quel sens le marché est lancé.", "Au-dessus de 50 l'élan est à la hausse, au-dessous il est à la baisse.",
     "Version de Donald Dorsey sur les clôtures. Sa version révisée, non reprise ici, fait la moyenne du même calcul sur les hauts et sur les bas. s = écart-type de C sur vol barres. U = Wilder(s si C > C[1], sinon 0, smooth), D = Wilder(s si C < C[1], sinon 0, smooth), la première valeur étant celle où s et C[1] sont connus. "
     "RVI = 100 × U / (U + D), 50 si U + D = 0. Résultat = valeur à la barre courante de la droite des moindres carrés de RVI sur n barres.", "wil std", "inertie, dorsey, inertia indicator", ("value", 50))
_add("DYMI", "Dynamic Momentum Index", G, {"n": 14, "shortest": 3, "longest": 30}, ("rsi",), dynamic_momentum,
     "Un RSI dont la durée raccourcit quand le marché s'agite et s'allonge quand il se calme.", "Au-dessus de 70 le prix a beaucoup monté, au-dessous de 30 beaucoup baissé, plus tôt qu'avec un RSI fixe.",
     "Version de Chande et Kroll. s = écart-type de C sur 5 barres, v = s / moyenne simple de s sur 10 barres (NaN si cette moyenne est nulle). m = partie entière de n / v (arrondi à 9 décimales), bornée entre shortest et longest (longest si v = 0). "
     "Résultat = 100 × U / (U + D), U = somme des hausses et D = somme des baisses de clôture sur les m dernières variations (sommes simples), 50 si U + D = 0, NaN s'il y a moins de m variations.", "std",
     "chande dynamic momentum index, dmi chande, rsi dynamique, rsi variable", ("value", 50), (0, 100))
_add("TDI", "Traders Dynamic Index", G, {"n": 13, "band": 34, "price": 2, "signal": 7}, ("price", "signal", "base", "upper", "lower"), traders_dynamic,
     "Le RSI lissé, son signal, sa ligne de fond et ses bandes de volatilité.", "La ligne de prix au-dessus du signal penche à la hausse, plus encore au-dessus de la ligne de fond.",
     "R = RSI(C, n). price = moyenne simple de R sur price barres, signal = sur signal barres, base = sur band barres. upper = base + 1.6185 × écart-type de R sur band barres, lower = base - la même chose.", "rsi std",
     "tdi, dean malone, rsi bandes de bollinger, trader dynamic index", ("pair", 0, 1))
_add("TTF", "Trend Trigger Factor", G, {"n": 15}, ("ttf",), trend_trigger,
     "La force des acheteurs contre celle des vendeurs entre deux périodes voisines.", "Au-dessus de 100 la tendance monte nettement, au-dessous de -100 elle baisse nettement.",
     "Version de M. H. Pee. HH = plus haut H des n barres, LL = plus bas L des n barres. Achat = HH - LL[n], Vente = HH[n] - LL. TTF = 100 × (Achat - Vente) / (0.5 × (Achat + Vente)).", "",
     "trend trigger factor, pee, facteur de déclenchement de tendance", ("signed",))
_add("TCF", "Trend Continuation Factor", G, {"n": 35}, ("up", "down"), trend_continuation,
     "Mesure si une hausse ou une baisse se poursuit, en opposant les séries de barres.", "up au-dessus de zéro signale une hausse qui dure, down au-dessus de zéro une baisse qui dure.",
     "Version de M. H. Pee, en variations de % pour comparer les marchés. d = 100 × (C / C[1] - 1), P = max(d, 0), M = max(-d, 0). CP = CP[1] + P si P > 0, sinon 0. CM = CM[1] + M si M > 0, sinon 0 (départ à 0). "
     "up = somme sur n barres de P - CM, down = somme sur n barres de M - CP. La première barre n'a pas de d.", "", "facteur de continuation de tendance, pee", ("pair", 0, 1))
_add("TRENDDETECT", "Trend Detection Index", G, {"n": 20}, ("index", "direction"), trend_detection,
     "Dit si le marché est en tendance, et dans quel sens.", "index au-dessus de zéro signale une tendance, direction donne son sens.",
     "Version de M. H. Pee, en % pour comparer les marchés. M = 100 × (C / C[n] - 1). direction = somme de M sur n barres. "
     "index = valeur absolue de direction - (somme des valeurs absolues de M sur 2n barres - somme des valeurs absolues de M sur n barres).", "",
     "tdi pee, trend detection index, indice de détection de tendance", ("signed", 1))
_add("DTI", "Directional Trend Index", G, {"first": 14, "second": 10, "third": 5}, ("dti",), directional_trend,
     "L'élan des nouveaux hauts contre celui des nouveaux bas, lissé trois fois.", "Au-dessus de zéro la tendance monte, au-dessous elle baisse, et au-delà de 25 elle est nette.",
     "Version de William Blau. X = max(H - H[1], 0) - max(L[1] - L, 0). L3(x) = EMA(EMA(EMA(x, first), second), third). DTI = 100 × L3(X) / L3(valeur absolue de X), 0 si le diviseur est nul.", "ema",
     "blau, directional trend index, indice de tendance directionnel", ("signed",), (-100, 100))
_add("CUTLERRSI", "Cutler's RSI", G, {"n": 14}, ("rsi",), cutler,
     "Un RSI calculé avec des sommes simples, sans mémoire au-delà de n barres.", "Au-dessus de 50 les hausses dominent, au-dessus de 70 le prix a beaucoup monté.",
     "U = somme de max(C - C[1], 0) et D = somme de max(C[1] - C, 0) sur les n dernières variations. Résultat = 100 × U / (U + D), 50 si U + D = 0.", "", "cutler, rsi sma, rsi simple, gain loss ratio cutler, myrsi, ehlers rsi", ("value", 50), (0, 100))
_add("SMOOTHRSI", "Ehlers Smoothed RSI", G, {"n": 10}, ("rsi",), smoothed_rsi,
     "Un RSI calculé sur un prix lissé, pour enlever les à-coups d'une barre.", "Au-dessus de 50 les hausses dominent, et les retournements près de 0 ou de 100 sont plus nets.",
     "S = (C + 2 C[1] + 2 C[2] + C[3]) / 6. U = somme de max(S - S[1], 0), D = somme de max(S[1] - S, 0) sur les n dernières variations. Résultat = 100 × U / (U + D), 50 si U + D = 0.", "",
     "rsi lissé, smoothed rsi, ehlers rsi", ("value", 50), (0, 100))
_add("RSIVOL", "RSI of Volume", W, {"n": 14}, ("rsi",), volume_rsi,
     "Le RSI appliqué au volume, l'activité augmente-t-elle ou diminue-t-elle.", "Au-dessus de 50 le volume augmente plus souvent qu'il ne baisse.",
     "Résultat = RSI(V, n).", "rsi", "volume rsi, rsi du volume, vrsi", ("strength",), (0, 100))
_add("RSIZONES", "RSI with Dynamic Zones", G, {"n": 14, "window": 70, "share": 10.0}, ("rsi", "upper", "lower"), rsi_zones,
     "Le RSI avec des seuils haut et bas qui s'adaptent à ses valeurs récentes.", "Le RSI au-dessus de upper est haut pour ce marché, au-dessous de lower il est bas.",
     "rsi = RSI(C, n). upper = quantile (100 - share) % et lower = quantile share % de rsi sur window barres, avec interpolation linéaire : valeurs triées, position (window - 1) × q. share est borné entre 0 et 50.", "rsi",
     "dynamic zones, zones dynamiques, zamansky stendahl, rsi seuils adaptatifs", ("value", 50), (0, 100))
_add("RSIBANDS", "RSI Bands on Price", "Channels", {"n": 14, "high": 70.0, "low": 30.0}, ("upper", "middle", "lower"), rsi_bands,
     "Les prix auxquels le RSI atteindrait 70, 50 et 30 à la barre suivante.", "Un prix au-dessus de middle va avec un RSI au-dessus de 50, et upper et lower montrent les zones extrêmes.",
     "U = Wilder(max(C - C[1], 0), n), D = Wilder(max(C[1] - C, 0), n). Pour un niveau k (borné entre 1 et 99) : x = (n - 1) × (D × k / (100 - k) - U), prix = C + x si x >= 0, sinon C + x × (100 - k) / k. "
     "upper prend k = high, middle k = 50, lower k = low. n vaut au moins 2.", "wil", "bandes rsi, reverse rsi, reverse engineering rsi, rsi inversé, prix du rsi 70", ("level", 1), None, True)
_add("STOCHPOP", "Stochastic Pop", G, {"n": 14, "smooth": 3, "level": 75.0}, SIDE, stoch_pop,
     "Repère l'entrée du stochastique dans sa zone haute ou basse, vue comme un départ et non comme un excès.", "1 quand la force s'accélère à la hausse, -1 à la baisse.",
     "Version simple de Jake Bernstein. K = moyenne simple sur smooth barres de Stoch(C, H, L, n). side = 1 quand K croise level à la hausse, -1 quand K croise 100 - level à la baisse.", "sto cross side",
     "stochastic pop and drop, bernstein, stochastique pop", ("moment",), (-1, 1))
_add("PZO", "Price Zone Oscillator", G, {"n": 14}, ("pzo",), price_zone,
     "La part du prix portée par les barres de hausse, moins celle des barres de baisse.", "Au-dessus de 15 le marché penche à la hausse, au-dessous de -15 à la baisse, et 40 ou -40 sont des excès.",
     "Version de Khalil et Steckler. s = 1 si C > C[1], -1 si C < C[1], 0 sinon. PZO = 100 × EMA(s × C, n) / EMA(C, n), les deux moyennes partant de la deuxième barre.", "ema",
     "price zone, oscillateur de zone de prix, steckler", ("signed",), (-100, 100))
_add("ABSSTRENGTH", "Absolute Strength", G, {"n": 9, "smooth": 3}, ("bulls", "bears"), absolute_strength,
     "La force des hausses et celle des baisses, sur deux lignes séparées.", "bulls au-dessus de bears donne la main aux acheteurs, et l'écart montre la netteté.",
     "Mode RSI de l'Absolute Strength Histogram, en % pour comparer les marchés. d = 100 × (C / C[1] - 1). bulls = EMA(EMA(max(d, 0), n), smooth), bears = EMA(EMA(max(-d, 0), n), smooth).", "ema",
     "absolute strength index, absolute strength histogram, ash, force absolue", ("pair", 0, 1))
_add("MMI", "Market Meanness Index", "Statistic Functions", {"n": 200}, ("mmi",), meanness,
     "La part des barres qui reviennent vers le prix médian, le marché tire-t-il ou revient-il sans cesse.", "Un prix qui avance au hasard donne environ 50, et des valeurs sans mémoire environ 75. Plus c'est haut, plus le marché revient sur ses pas.",
     "m = médiane de C sur n barres. Parmi les n - 1 paires de barres voisines de la fenêtre (ancienne a, suivante b) : on compte celles où a > m et a > b, ou a < m et a < b (inégalités strictes). Résultat = 100 × compte / (n - 1).", "",
     "market meanness, retour à la médiane, meanness index", ("strength",), (0, 100))
_add("DEMARKER", "DeMarker", G, {"n": 14}, ("demarker",), demarker,
     "Compare les nouveaux hauts aux nouveaux bas des dernières barres.", "Au-dessus de 0.7 le prix est tendu à la hausse, au-dessous de 0.3 à la baisse.",
     "A = somme sur n barres de max(H - H[1], 0), B = somme sur n barres de max(L[1] - L, 0). Résultat = A / (A + B), 0.5 si A + B = 0.", "", "demarker, de marker, dem, tom demark", ("value", .5), (0, 1))
_add("TDCOUNTDOWN", "TD Sequential Countdown", "Bar Structure", {}, ("buy", "sell", "side"), td_countdown,
     "Le deuxième compte de DeMark, jusqu'à 13, qui commence après un setup de 9 barres, sans l'annulation par le niveau TDST ni le recyclage.", "13 côté achat signale une baisse qui s'épuise, 13 côté vente une hausse qui s'épuise.",
     "La barre du 9 compte déjà. Côté achat : + 1 si C <= L[2]. Pour passer de 12 à 13 il faut en plus L <= clôture de la barre comptée 8, sinon la barre est ignorée. Côté vente : + 1 si C >= H[2], et pour 13 il faut H >= clôture de la "
     "barre comptée 8. buy et sell donnent le compte en cours (0 si fermé). À 13 : side = 1 côté achat, -1 côté vente, sur cette seule barre (la valeur affichée est 13), puis le compte se ferme. side vaut 0 sinon. "
     "Les annulations par le niveau TDST et le recyclage ne sont pas repris.", "cd", "td sequential 13, countdown, compte à rebours demark, demark 13, séquentiel", ("moment", 2))
_add("TDCOMBO", "TD Combo Countdown", "Bar Structure", {}, ("buy", "sell", "side"), td_combo,
     "La variante du compte de DeMark qui commence dès la première barre du setup.", "13 côté achat signale une baisse qui s'épuise, souvent plus tôt que le compte séquentiel.",
     "Quand le compte s'ouvre, on applique la règle dans l'ordre aux 9 barres du setup, puis à chaque barre suivante. Côté achat : + 1 si C <= L[2] et L < L[1] et C < C[1] et C < clôture de la dernière barre comptée (sans objet pour la première). "
     "Côté vente : + 1 si C >= H[2] et H > H[1] et C > C[1] et C > clôture de la dernière barre comptée. buy et sell donnent le compte en cours (0 si fermé), visible à partir de la barre du 9. "
     "À 13 : side = 1 côté achat, -1 côté vente, sur cette seule barre (la valeur affichée est 13), puis le compte se ferme. side vaut 0 sinon. C'est la version I de DeMark : les quatre conditions valent pour les 13 barres, alors que la version II les assouplit de la 11 à la 13. Le recyclage n'est pas repris.", "cd",
     "td combo, demark combo, combo 13", ("moment", 2))
_add("SMOOTHCCI", "Smoothed CCI", G, {"n": 20, "smooth": 5}, ("cci",), smooth_cci,
     "Le CCI passé dans une moyenne, pour moins de faux signaux.", "Au-dessus de zéro le prix est au-dessus de sa moyenne, au-dessus de 100 il s'en écarte nettement.",
     "Résultat = EMA(CCI(n), smooth).", "cci ema", "cci lissé, smooth cci, cci ema", ("signed",))
_INV = "Résultat = (exp(2v) - 1) / (exp(2v) + 1), c'est-à-dire tanh(v)."
_add("IFISHRSI", "Inverse Fisher Transform of RSI", G, {"n": 5, "smooth": 9}, ("ift",), ifish_rsi,
     "Le RSI poussé vers -1 ou 1, pour des retournements francs.", "Le passage de -0.5 vers le haut penche à l'achat, celui de 0.5 vers le bas à la vente.",
     "Version de John Ehlers. v = WMA(0.1 × (RSI(C, n) - 50), smooth). " + _INV, "rsi wma", "inverse fisher rsi, ift rsi, fisher inverse", ("signed",), (-1, 1))
_add("IFISHSTOCH", "Inverse Fisher Transform of Stochastic", G, {"n": 5, "smooth": 9}, ("ift",), ifish_stoch,
     "Le stochastique poussé vers -1 ou 1, pour des retournements francs.", "Le passage de -0.5 vers le haut penche à l'achat, celui de 0.5 vers le bas à la vente.",
     "v = WMA(0.1 × (Stoch(C, H, L, n) - 50), smooth). " + _INV, "sto wma", "inverse fisher stochastique, ift stochastic", ("signed",), (-1, 1))
_add("IFISHMFI", "Inverse Fisher Transform of Money Flow", W, {"n": 5, "smooth": 9}, ("ift",), ifish_mfi,
     "Le Money Flow Index poussé vers -1 ou 1, prix et volume dans un signal franc.", "Le passage de -0.5 vers le haut penche à l'achat, celui de 0.5 vers le bas à la vente.",
     "TP = (H + L + C) / 3. A = somme sur n barres de TP × V quand TP > TP[1], B = même somme quand TP < TP[1] (la première barre n'a pas de valeur). MFI = 100 × A / (A + B), 50 si A + B = 0. v = WMA(0.1 × (MFI - 50), smooth). " + _INV, "wma",
     "inverse fisher mfi, ift money flow", ("signed",), (-1, 1))
_add("FISHERRSI", "Fisher Transform of RSI", G, {"n": 14}, ("fisher",), fisher_rsi,
     "Le RSI étiré à ses extrêmes, pour mieux voir les valeurs rares.", "Au-dessus de zéro les hausses dominent, et une valeur loin de zéro est rare.",
     "x = RSI(C, n) / 50 - 1, borné entre -0.999 et 0.999. Résultat = 0.5 × ln((1 + x) / (1 - x)).", "rsi", "fisher rsi, transformée de fisher du rsi", ("signed",))
_KASE = ("r = ln(C / C[1]), v = moyenne simple sur 30 barres de l'écart-type de r sur 9 barres. Haut = maximum pour k entier de fast à slow compris de ln(H / L[k]) / (v × racine de k), "
         "Bas = maximum pour les mêmes k de ln(H[k] / L) / (v × racine de k). KPO = moyenne simple sur 3 barres de Haut - Bas, NaN si v = 0.")
_add("KASEPEAK", "Kase Peak Oscillator", G, {"fast": 8, "slow": 65}, ("kpo",), kase_peak,
     "La force statistique de la tendance, comparée à une marche au hasard sur de nombreuses durées.", "Au-dessus de zéro la tendance monte, et un sommet très haut suivi d'un repli signale un mouvement étiré.",
     "Version ouverte du principe de Cynthia Kase, sans les lignes d'extrême (peak-out) de l'original. " + _KASE, "std", "kase, peak oscillator, oscillateur de pic, kpo", ("signed",))
_add("KASECD", "Kase Convergence Divergence", G, {"fast": 8, "slow": 65, "signal": 8}, ("kcd",), kase_cd,
     "L'écart entre l'oscillateur de Kase et sa moyenne, à la façon d'un histogramme de MACD.", "Au-dessus de zéro la tendance accélère, au-dessous elle ralentit.",
     "Version ouverte du principe de Cynthia Kase, sans les lignes d'extrême (peak-out) de l'original. " + _KASE + " Résultat = KPO - moyenne simple de KPO sur signal barres.", "std", "kase cd, kcd, kase convergence", ("signed",))
_add("GAINLOSS", "Average Gain to Average Loss", G, {"n": 20}, ("ratio",), gain_loss,
     "La taille moyenne des barres de hausse divisée par celle des barres de baisse.", "Au-dessus de 1 les hausses sont plus amples que les baisses.",
     "d = 100 × (C / C[1] - 1). Sur n barres : ratio = (somme des d > 0 / nombre de d > 0) / (valeur absolue de la somme des d < 0 / nombre de d < 0). NaN s'il n'y a aucune hausse ou aucune baisse.", "",
     "gain loss ratio, ratio gains pertes, payoff ratio", ("value", 1), (0, None))
_add("ACCEL", "Momentum of Momentum", G, {"n": 10, "lag": 10}, ("acceleration",), acceleration,
     "La variation de l'élan, le mouvement accélère-t-il ou freine-t-il.", "Au-dessus de zéro l'élan augmente, au-dessous il diminue.",
     "M = 100 × (C / C[n] - 1). Résultat = M - M[lag].", "", "accélération, momentum du momentum, roc of roc, acceleration", ("signed",))
_add("SROC", "Smoothed Rate of Change", G, {"n": 13, "lag": 21}, ("sroc",), smooth_roc,
     "La variation en % d'une moyenne, plus lisse que celle du prix.", "Au-dessus de zéro la moyenne monte, et un retournement montre un changement de rythme.",
     "Version de Fred Schutzman. E = EMA(C, n). Résultat = 100 × (E / E[lag] - 1).", "ema", "s-roc, roc lissé, schutzman, rate of change of moving average", ("signed",))
_add("CLENOW", "Clenow Regression Momentum", G, {"n": 90, "year": 252}, ("score",), clenow,
     "La pente de la tendance ramenée à l'année, réduite quand le chemin est irrégulier.", "Plus la valeur est haute, plus la hausse est forte et régulière.",
     "Droite des moindres carrés de ln(C) sur n barres : pente b par barre, R² = part expliquée (carré de la corrélation avec le temps). Résultat = 100 × (exp(b × year) - 1) × R², b × year étant borné entre -20 et 20. NaN si les prix sont constants. "
     "year est le nombre de barres d'une année, 252 en barres journalières.", "", "clenow, stocks on the move, momentum exponentiel, exponential regression slope", ("signed",))
_add("TSMOM", "Time-Series Momentum with Skip", G, {"n": 252, "skip": 21}, ("momentum",), ts_momentum,
     "La hausse ou la baisse de la dernière année, sans le dernier mois.", "Au-dessus de zéro la tendance longue monte, au-dessous elle baisse.",
     "Résultat = 100 × (C[skip] / C[m] - 1), avec m = le plus grand entre n et skip + 1. Mesure 12 mois moins 1 mois en barres journalières.", "", "momentum 12-1, momentum 12 mois, time series momentum, tsmom", ("signed",))
_add("MOMATR", "Momentum in ATR", G, {"n": 20}, ("momentum",), momentum_atr,
     "Le chemin parcouru en n barres, compté en amplitudes moyennes de barre.", "Une valeur de 3 dit que le prix a monté de trois ATR, ce qui se compare d'un marché à l'autre.",
     "Résultat = (C - C[n]) / ATR(n).", "atr", "momentum ajusté du risque, risk adjusted momentum, volatility adjusted momentum, momentum normalisé", ("signed",))
_add("SPECIALK", "Pring's Special K", G, {}, ("line", "signal"), special_k,
     "Somme de douze variations de prix, des plus courtes aux plus longues.", "Au-dessus de son signal la tendance de fond s'améliore, au-dessous elle se dégrade.",
     "Version journalière de Martin Pring. R(k) = 100 × (C / C[k] - 1), M(k, m) = moyenne simple de R(k) sur m barres. line = 1 M(10,10) + 2 M(15,10) + 3 M(20,10) + 4 M(30,15) + 1 M(40,50) + 2 M(65,65) + 3 M(75,75) + 4 M(100,100) "
     "+ 1 M(195,130) + 2 M(265,130) + 3 M(390,130) + 4 M(530,195). signal = moyenne simple de line sur 100 barres. Il faut 725 barres.", "", "special k, pring, kst long terme", ("pair", 0, 1))
_add("AOSAUCER", "Awesome Oscillator Saucer", G, {}, SIDE, ao_saucer,
     "Le signal en soucoupe de Bill Williams, un court repli de l'élan qui repart.", "1 quand la hausse repart après une pause, -1 quand la baisse repart.",
     "side = 1 si AO[1] > 0, AO[2] > AO[1] et AO > AO[1]. side = -1 si AO[1] < 0, AO[2] < AO[1] et AO < AO[1]. Un écart de 1e-9 × C au plus compte comme nul.", "ao side", "soucoupe, saucer, awesome saucer, bill williams", ("moment",), (-1, 1))
_add("AOCROSS", "Awesome Oscillator Zero Cross", G, {}, SIDE, ao_cross,
     "Le passage de l'Awesome Oscillator par zéro.", "1 quand l'élan devient positif, -1 quand il devient négatif.",
     "side = 1 quand AO croise 0 à la hausse, -1 quand AO croise 0 à la baisse. AO est compté nul jusqu'à 1e-9 × C.", "ao cross side", "ao zero cross, nought line cross, croisement zéro awesome", ("moment",), (-1, 1))
_add("TRIXSIGNAL", "TRIX with Signal and Histogram", G, {"n": 15, "signal": 9}, ("line", "signal", "histogram"), trix_signal,
     "La variation d'une moyenne lissée trois fois, avec son signal.", "La ligne au-dessus de son signal penche à la hausse.",
     "E = EMA(EMA(EMA(C, n), n), n). line = 100 × (E / E[1] - 1), signal = EMA(line, signal), histogram = line - signal.", "ema", "trix histogramme, trix signal, trix cross", ("pair", 0, 1))
_add("RSISWING", "RSI Failure Swing", G, {"n": 14, "low": 30.0, "high": 70.0}, SIDE, rsi_failure,
     "Le retournement de Wilder, le RSI sort d'un excès, hésite sans y revenir, puis repart.", "1 quand un creux est confirmé, -1 quand un sommet est confirmé.",
     "R = RSI(C, n) arrondi à 8 décimales, pour qu'une clôture inchangée ne compte pas comme un mouvement. Côté achat : dès que R < low, le suivi s'ouvre et le pic s'efface. Ensuite, sur chaque barre où R >= low : la première donne le pic. Tant qu'il n'y a pas eu de repli, un R > pic devient le pic. Un R < pic marque un repli. "
     "Après un repli, le premier R > pic donne side = 1 et ferme le suivi. Côté vente : mêmes règles sur 100 - R avec le seuil 100 - high, side = -1. low est limité à 50 au plus et high à 50 au moins.", "rsi side",
     "failure swing, swing raté rsi, wilder failure swing", ("moment",), (-1, 1))
_add("RSI2", "Connors RSI(2) Setup", G, {"n": 2, "trend": 200, "low": 10.0, "high": 90.0}, SIDE, rsi2,
     "Un repli très court dans le sens de la tendance longue.", "1 quand le prix recule dans une hausse de fond, -1 quand il rebondit dans une baisse de fond.",
     "M = moyenne simple de C sur trend barres, R = RSI(C, n). État = 1 si C > M et R < low, -1 si C < M et R > high, sinon 0. R est arrondi à 8 décimales et un écart C - M de 1e-9 × C au plus compte comme nul. side = état sur la première barre où il change (état différent de état[1], qui vaut 0 avant la première barre), sinon 0.", "rsi",
     "rsi 2, connors, rsi2, larry connors", ("moment",), (-1, 1))
_add("CUMRSI", "Cumulative RSI", G, {"n": 2, "bars": 2}, ("total",), cumulative_rsi,
     "La somme des derniers RSI très courts, depuis combien de temps le prix est tendu.", "Une somme sous 35 signale un repli qui dure, et une somme haute un prix tendu.",
     "Résultat = somme de RSI(C, n) sur bars barres.", "rsi", "rsi cumulé, cumulative rsi, connors cumulative", ("value", 100), (0, None))
_add("RSIEXIT", "RSI Leaving an Extreme", G, {"n": 14, "low": 30.0, "high": 70.0}, SIDE, rsi_exit,
     "Le moment où le RSI sort de sa zone de survente ou de surachat.", "1 quand il repasse au-dessus de 30, -1 quand il repasse au-dessous de 70.",
     "R = RSI(C, n). side = 1 quand R croise low à la hausse, -1 quand R croise high à la baisse.", "rsi cross side", "sortie de survente, sortie de surachat, oversold, overbought, rsi 30 70", ("moment",), (-1, 1))
_add("CCIEXIT", "CCI Leaving an Extreme", G, {"n": 20, "level": 100.0}, SIDE, cci_exit,
     "Le moment où le CCI revient d'un excès.", "1 quand il repasse au-dessus de -100, -1 quand il repasse au-dessous de 100.",
     "side = 1 quand CCI(n) croise -level à la hausse, -1 quand CCI(n) croise level à la baisse. CCI arrondi à 8 décimales.", "cci cross side", "cci survente surachat, cci 100, sortie cci", ("moment",), (-1, 1))
_add("STOCHCROSS", "Stochastic Cross in an Extreme", G, {"n": 14, "smooth": 3, "signal": 3, "zone": 20.0}, SIDE, stoch_cross,
     "Le croisement des deux lignes du stochastique, gardé seulement dans les zones extrêmes.", "1 pour un croisement à la hausse en zone basse, -1 pour un croisement à la baisse en zone haute.",
     "K = moyenne simple sur smooth barres de Stoch(C, H, L, n), D = moyenne simple de K sur signal barres. side = 1 quand K croise D à la hausse avec K[1] < zone, -1 quand K croise D à la baisse avec K[1] > 100 - zone. K et D arrondis à 8 décimales pour ces comparaisons.", "sto cross side",
     "croisement stochastique, stochastic crossover, k d cross", ("moment",), (-1, 1))
_add("MACDZERO", "MACD Zero Cross", G, {"fast": 12, "slow": 26}, SIDE, macd_zero,
     "Le passage du MACD par zéro, c'est-à-dire le croisement de ses deux moyennes.", "1 quand le MACD devient positif, -1 quand il devient négatif.",
     "MACD = EMA(C, fast) - EMA(C, slow). side = 1 quand MACD croise 0 à la hausse, -1 quand il croise 0 à la baisse.", "ema cross side", "macd zéro, macd centerline, macd zero line", ("moment",), (-1, 1))
_add("MACDCROSS", "MACD Signal Cross", G, {"fast": 12, "slow": 26, "signal": 9}, SIDE, macd_cross,
     "Le croisement du MACD et de sa ligne de signal.", "1 quand le MACD passe au-dessus de son signal, -1 quand il passe au-dessous.",
     "side = 1 quand MACD croise signal à la hausse, -1 quand il le croise à la baisse.", "macd cross side", "croisement macd, macd crossover, macd signal", ("moment",), (-1, 1))
_add("MACDTURN", "MACD Histogram Turn", G, {"fast": 12, "slow": 26, "signal": 9}, SIDE, macd_turn,
     "Le moment où l'histogramme du MACD cesse de s'éloigner de zéro.", "1 quand la baisse commence à freiner, -1 quand la hausse commence à freiner.",
     "X = MACD - signal. side = 1 si X < 0, X > X[1] et X[1] <= X[2]. side = -1 si X > 0, X < X[1] et X[1] >= X[2].", "macd side", "histogramme macd retournement, macd histogram reversal, elder histogram", ("moment",), (-1, 1))
_CL = {"conversion": 9, "base": 26, "span": 52}
_add("KUMOTHICK", "Ichimoku Cloud Thickness %", U, dict(_CL), ("thickness",), cloud_thickness,
     "L'épaisseur du nuage d'Ichimoku sous la barre courante, en % du prix.", "Un nuage épais résiste mieux, un nuage mince se traverse facilement.",
     "Résultat = 100 × valeur absolue de (A - B) / C.", "cloud mid", "épaisseur du nuage, kumo, ichimoku cloud thickness", ("strength",), (0, None))
_add("TKCROSS", "Ichimoku Tenkan and Kijun Cross", U, {"conversion": 9, "base": 26}, SIDE, tenkan_kijun,
     "Le croisement de la ligne rapide et de la ligne lente d'Ichimoku.", "1 quand la Tenkan passe au-dessus de la Kijun, -1 quand elle passe au-dessous.",
     "side = 1 quand Milieu(conversion) croise Milieu(base) à la hausse, -1 à la baisse.", "mid cross side", "tenkan kijun, tk cross, croisement ichimoku", ("moment",), (-1, 1))
_add("CHIKOU", "Ichimoku Chikou against Price", U, {"base": 26}, SIDE, chikou,
     "La ligne en retard d'Ichimoku, comparée à la barre qu'elle recouvre.", "1 quand elle est au-dessus de l'ancien prix, -1 quand elle est au-dessous.",
     "side = 1 si C > H[base], -1 si C < L[base]. Décalage de base barres pleines, comme ICHIMOKU ici, alors que certains graphiques décalent de base - 1.", "side", "chikou span, lagging span, ligne retardée", ("signed",), (-1, 1))
_add("KUMOBREAK", "Ichimoku Cloud Breakout", U, dict(_CL), SIDE, cloud_break,
     "La sortie du prix hors du nuage d'Ichimoku.", "1 quand la clôture sort par le haut, -1 quand elle sort par le bas.",
     "side = 1 quand C croise max(A, B) à la hausse, -1 quand C croise min(A, B) à la baisse.", "cloud mid cross side", "kumo breakout, cassure du nuage, cloud breakout", ("moment",), (-1, 1))
_add("KIJUNDIST", "Distance to the Kijun, in ATR", U, {"base": 26, "n": 14}, ("distance",), kijun_distance,
     "L'écart entre le prix et la Kijun d'Ichimoku, en amplitudes moyennes de barre.", "Au-dessus de zéro le prix est au-dessus de la Kijun, et un grand écart appelle souvent une pause.",
     "Résultat = (C - Milieu(base)) / ATR(n).", "mid atr", "distance kijun, kijun sen, élastique ichimoku", ("signed",))
_add("KUMOTWIST", "Ichimoku Cloud Twist", U, dict(_CL), SIDE, cloud_twist,
     "Le moment où le nuage futur d'Ichimoku change de couleur.", "1 quand il devient haussier, -1 quand il devient baissier.",
     "A = (Milieu(conversion) + Milieu(base)) / 2 et B = Milieu(span), calculés sur la barre courante, sans décalage. side = 1 quand A croise B à la hausse, -1 à la baisse.", "mid cross side",
     "kumo twist, senkou cross, retournement du nuage", ("moment",), (-1, 1))
_add("DICROSS", "Directional Indicator Cross", U, {"n": 14}, SIDE, di_cross,
     "Le croisement des lignes DI+ et DI- de Wilder.", "1 quand la pression haussière prend le dessus, -1 quand c'est la pression baissière.",
     "side = 1 quand DI+ croise DI- à la hausse, -1 à la baisse.", "di cross side", "croisement di, dmi cross, di+ di-", ("moment",), (-1, 1))
_add("ADXTURN", "ADX Turning Up", U, {"n": 14}, SIDE, adx_turn,
     "Le moment où l'ADX recommence à monter, une tendance reprend de la force.", "1 quand cette reprise va avec une pression haussière, -1 avec une pression baissière.",
     "DX = 100 × valeur absolue de (DI+ - DI-) / (DI+ + DI-), 0 si la somme est nulle. ADX = Wilder(DX, n). Reprise si ADX > ADX[1] et ADX[1] <= ADX[2]. side = 1 si reprise et DI+ > DI-, -1 si reprise et DI+ < DI-.", "di side",
     "adx monte, adx rising, reprise de tendance", ("moment",), (-1, 1))
_add("AROONCROSS", "Aroon Cross", U, {"n": 25}, SIDE, aroon_cross,
     "Le croisement des lignes Aroon, le dernier sommet devient plus récent que le dernier creux, ou l'inverse.", "1 quand la hausse prend le dessus, -1 quand c'est la baisse.",
     "Sur les n + 1 dernières barres : p = nombre de barres depuis le plus haut H, q = depuis le plus bas L (à égalité, la barre la plus récente). up = n - p, down = n - q. side = 1 quand up croise down à la hausse, -1 à la baisse.", "cross side",
     "croisement aroon, aroon crossover", ("moment",), (-1, 1))
_add("COMPOSITE", "Composite Index (Constance Brown)", G, {"n": 14, "momentum": 9, "fast": 13, "slow": 33}, ("line", "fast", "slow"), composite,
     "L'élan du RSI ajouté à un RSI court, pour voir des divergences que le RSI cache.", "La ligne au-dessus de ses moyennes penche à la hausse.",
     "line = RSI(C, n) - RSI(C, n)[momentum] + moyenne simple sur 3 barres de RSI(C, 3). fast et slow = moyennes simples de line sur fast et slow barres.", "rsi", "composite index, constance brown, indice composite", ("pair", 0, 2))
_add("IMPULSEMACD", "Impulse MACD", G, {"n": 34, "signal": 9}, ("line", "signal", "histogram"), impulse_macd,
     "Un MACD qui reste à zéro tant que le prix ne sort pas d'un couloir de moyennes.", "Zéro signale un marché sans direction, au-dessus la hausse est lancée, au-dessous la baisse.",
     "En % du prix. A = Wilder(H, n), B = Wilder(L, n), TP = (H + L + C) / 3, E = EMA(TP, n), M = 2 E - EMA(E, n). line = 100 × (M - A) / C si M > A, 100 × (M - B) / C si M < B, sinon 0. "
     "signal = moyenne simple de line sur signal barres, histogram = line - signal.", "wil ema", "impulse macd, macd impulsion", ("signed",))
_add("TDREI", "TD Range Expansion Index", G, {"n": 5}, ("rei",), td_rei,
     "Mesure la vitesse du prix, mise à zéro quand le mouvement est trop régulier pour annoncer un retournement.", "Au-dessus de 45 le prix est tendu à la hausse, au-dessous de -45 à la baisse.",
     "Version de Tom DeMark, avec H[5], H[6] et L[5], L[6] : certaines plateformes croisent hauts et bas. X = (H - H[2]) + (L - L[2]), mis à 0 si H[2] < C[7] et H[2] < C[8] et H < H[5] et H < H[6], ou si L[2] > C[7] et L[2] > C[8] et L > L[5] et L > L[6]. X est NaN sur les 8 premières barres. "
     "REI = 100 × somme de X sur n barres / somme sur n barres de (valeur absolue de H - H[2] + valeur absolue de L - L[2]), 0 si le diviseur est nul.", "", "td rei, range expansion index, demark rei", ("signed",), (-100, 100))
_add("RAINBOWOSC", "Rainbow Oscillator", G, {"n": 10}, ("line", "width"), rainbow,
     "L'écart entre le prix et dix moyennes empilées, et la largeur de cet arc-en-ciel.", "Au-dessus de zéro le prix est au-dessus de l'arc-en-ciel, et une grande largeur montre une tendance avancée.",
     "Version de Mel Widner. R1 = moyenne simple de C sur 2 barres, puis chaque Rk = moyenne simple de R(k-1) sur 2 barres, jusqu'à R10. E = plus haut C - plus bas C sur n barres. "
     "line = 100 × (C - moyenne des dix R) / E, width = 100 × (plus grand R - plus petit R) / E.", "", "arc-en-ciel oscillateur, rainbow oscillator, widner", ("signed",))
_add("LBR310", "3-10 Oscillator", G, {"fast": 3, "slow": 10, "signal": 16}, ("line", "signal"), three_ten,
     "L'écart entre deux moyennes très courtes, avec un signal lent.", "La ligne au-dessus de son signal penche à la hausse, et le signal au-dessus de zéro donne la tendance.",
     "Version de Linda Raschke, en % du prix. line = 100 × (moyenne simple de C sur fast barres - moyenne simple sur slow barres) / C. signal = moyenne simple de line sur signal barres.", "",
     "3 10 oscillator, raschke, oscillateur 3-10, three ten", ("pair", 0, 1))
_add("PINBALL", "Momentum Pinball (LBR/RSI)", G, {"n": 3}, ("rsi",), pinball,
     "Un RSI très court appliqué à la variation d'une barre.", "Au-dessous de 30 un rebond est plus probable, au-dessus de 70 un repli.",
     "D = C - C[1]. Résultat = RSI(D, n), appliqué aux valeurs de D (première valeur de D sur la deuxième barre).", "rsi", "momentum pinball, lbr rsi, raschke, taylor", ("value", 50), (0, 100))
_add("TRENDSCORE", "Chande TrendScore", G, {"first": 11, "last": 20}, ("score",), trend_score,
     "Un vote, le prix est-il au-dessus de chacune des clôtures d'il y a 11 à 20 barres.", "10 signale une hausse nette, -10 une baisse nette, et autour de zéro il n'y a pas de tendance.",
     "Somme pour k entier de first à last compris de : 1 si C >= C[k], sinon -1. NaN tant que C[last] manque.", "", "trendscore, chande, score de tendance", ("signed",))
_add("STMACD", "Stochastic MACD Oscillator", G, {"n": 45, "fast": 12, "slow": 26, "signal": 9}, ("line", "signal"), stochastic_macd,
     "Le MACD divisé par l'amplitude récente du marché, pour avoir des seuils fixes.", "Au-dessus de 10 le prix est tendu à la hausse, au-dessous de -10 à la baisse, et le croisement du signal donne le sens.",
     "Version de Vitali Apirine. line = 100 × (EMA(C, fast) - EMA(C, slow)) / (plus haut H - plus bas L sur n barres), 0 si le diviseur est nul. signal = EMA(line, signal).", "ema", "stmacd, macd stochastique, apirine", ("pair", 0, 1))
_add("SLOWRSI", "Slow RSI", G, {"smooth": 6, "n": 14}, ("rsi",), slow_rsi,
     "Un RSI qui compare le prix à sa moyenne courte plutôt qu'à la barre d'avant.", "Au-dessus de 50 le prix tient au-dessus de sa moyenne, et 80 ou 20 signalent un excès.",
     "Version de Vitali Apirine. d = C - EMA(C, smooth). U = Wilder(max(d, 0), n), D = Wilder(max(-d, 0), n). Résultat = 100 × U / (U + D), 50 si U + D = 0.", "ema wil", "srsi, rsi lent, apirine", ("value", 50), (0, 100))
_add("BWZONE", "Bill Williams Zone", G, {}, SIDE, bw_zone,
     "La couleur de zone de Bill Williams, élan et accélération vont-ils dans le même sens.", "1 pour une zone verte, -1 pour une zone rouge, 0 quand les deux se contredisent.",
     "AC = AO - moyenne simple de AO sur 5 barres. side = 1 si AO > AO[1] et AC > AC[1], -1 si AO < AO[1] et AC < AC[1]. Un écart de 1e-9 × C au plus compte comme nul.", "ao side", "zone trading, zone verte, zone rouge, bill williams zone", ("signed",), (-1, 1))

# ---------------------------------------------------------------- cycles
_FLEX = " MS = 0.04 × X² + 0.96 × MS[1], partant de X² à la première valeur. Résultat = X / racine(MS), 0 si MS = 0. Première valeur sur la barre d'indice n (la première barre a l'indice 0)."
_add("TRENDFLEX", "Ehlers Trendflex", Y, {"n": 20}, ("trendflex",), trendflex,
     "L'écart entre le prix lissé et ses valeurs récentes, avec très peu de retard.", "Au-dessus de zéro la tendance monte, au-dessous elle baisse.",
     "F = SS(C, n / 2). X = moyenne pour k de 1 à n de F - F[k]." + _FLEX, "ss", "trendflex, trend flex, ehlers", ("signed",))
_add("REFLEX", "Ehlers Reflex", Y, {"n": 20}, ("reflex",), reflex,
     "L'écart entre le prix lissé et la droite qui relie ses deux extrémités, la partie cycle du mouvement.", "Les sommets et les creux suivent ceux du cycle, et le passage de zéro donne le sens.",
     "F = SS(C, n / 2), p = (F[n] - F) / n. X = moyenne pour k de 1 à n de F + k × p - F[k]." + _FLEX, "ss", "reflex, ehlers", ("signed",))
_add("ROCKETRSI", "Ehlers RocketRSI", Y, {"n": 10, "smooth": 8}, ("rocket",), rocket_rsi,
     "Un RSI de l'élan lissé, étiré pour faire ressortir les retournements de cycle.", "Au-delà de 2 ou de -2 un retournement du cycle est plus probable.",
     "M = C - C[n - 1], F = SS(M, smooth). U = somme de max(F - F[1], 0), D = somme de max(F[1] - F, 0) sur les n dernières variations. x = 2 × U / (U + D) - 1, 0 si U + D = 0, borné entre -0.999 et 0.999. Résultat = 0.5 × ln((1 + x) / (1 - x)).", "ss",
     "rocket rsi, ehlers", ("signed",))
_add("EVENSINE", "Even Better Sinewave", Y, {"n": 40, "smooth": 10}, ("wave",), even_sine,
     "Une onde entre -1 et 1 qui reste collée à un bord quand une tendance est là.", "Près de 1 la hausse tient, près de -1 la baisse tient, et entre les deux le marché tourne.",
     "Version de John Ehlers. w = 2π / n (n au moins 5), a = (1 - sin w) / cos w. X = 0.5 (1 + a)(C - C[1]) + a X[1], X = 0 sur la première barre. F = SS(X, smooth). Résultat = moyenne de F sur 3 barres / racine(moyenne de F² sur 3 barres), 0 si le diviseur est nul.", "ss",
     "even better sinewave, ebsw, sinus ehlers", ("signed",), (-1, 1))
_add("CORRCYCLE", "Ehlers Correlation Cycle and Angle", Y, {"n": 20}, ("real", "imaginary", "angle", "state"), correlation_cycle,
     "Compare le prix à un cycle parfait et donne la ressemblance, l'angle dans le cycle et l'état du marché.", "state vaut 1 en tendance haussière, -1 en tendance baissière et 0 quand le marché tourne en cycle.",
     "Version de John Ehlers. Pour j de 0 à n - 1 : real = corrélation de Pearson entre C[j] et cos(2πj / n), imaginary = entre C[j] et -sin(2πj / n), arrondies à 9 décimales, 0 si les prix sont constants. "
     "Si imaginary n'est pas nul : angle = 90 + arctan(real / imaginary) en degrés, moins 180 si imaginary > 0, arrondi à 8 décimales. Si imaginary = 0 : angle d'avant (0 au départ). Puis l'angle ne recule pas : si angle[1] - angle < 270 et angle < angle[1], angle = angle[1]. Cette dernière règle ne s'applique pas à la première valeur. "
     "state : si la valeur absolue de angle - angle[1] est < 9, 1 si angle >= 0 et -1 si angle < 0, sinon 0 (0 sur la première valeur). n vaut au moins 4.", "",
     "correlation cycle, correlation angle, market state, angle de corrélation", ("signed", 3))
_add("VOSS", "Ehlers Voss Predictor", Y, {"n": 20, "predict": 3, "width": 0.25}, ("voss", "filter"), voss,
     "Un filtre de cycle et sa version avancée de quelques barres.", "La ligne avancée qui passe au-dessus du filtre annonce un creux du cycle, au-dessous un sommet.",
     "Version de John Ehlers, en % du prix. F = BP(C). m = 3 × predict. P = (3 + m) / 2 × F - somme pour k de 0 à m - 1 de ((k + 1) / m) × P[m - k], les P d'avant la première barre valant 0. voss = 100 × P / C, filter = 100 × F / C. "
     "n vaut au moins 5, width est borné entre 0.01 et 0.9.", "bp", "voss predictor, filtre prédictif, ehlers", ("pair", 0, 1))
_add("ACPERIOD", "Autocorrelation Periodogram Cycle", Y, {}, ("period",), autocorr_period,
     "La durée du cycle dominant, en barres, mesurée par la ressemblance du prix avec son passé.", "Une valeur de 20 dit que le marché oscille à peu près toutes les 20 barres.",
     "Résultat = DC.", "dc", "dominant cycle, cycle dominant, autocorrelation periodogram, périodogramme", None, (10, 48))
_add("ADAPTRSI", "Ehlers Adaptive RSI", Y, {}, ("rsi",), _adapt(0),
     "Un RSI dont la durée suit le cycle du marché.", "Au-dessus de 50 les hausses du cycle dominent, et 70 ou 30 signalent un excès.",
     "m = partie entière de DC / 2 + 0.000001. U = somme de max(Filt - Filt[1], 0), D = somme de max(Filt[1] - Filt, 0) sur les m dernières variations. X = 100 × U / (U + D), 50 si U + D = 0. Résultat = SS(X, 10).", "dc",
     "adaptive rsi, rsi adaptatif", ("value", 50))
_add("ADAPTSTOCH", "Ehlers Adaptive Stochastic", Y, {}, ("stoch",), _adapt(1),
     "Un stochastique dont la durée suit le cycle du marché.", "Au-dessus de 50 le prix est dans le haut de son cycle, et 80 ou 20 signalent un excès.",
     "m = partie entière de DC + 0.000001. X = 100 × (Filt - plus petit Filt) / (plus grand Filt - plus petit Filt) sur m barres, 50 si égaux. Résultat = SS(X, 10).", "dc",
     "adaptive stochastic, stochastique adaptatif", ("value", 50))
_add("ADAPTCCI", "Ehlers Adaptive CCI", Y, {}, ("cci",), _adapt(2),
     "Un CCI dont la durée suit le cycle du marché.", "Au-dessus de zéro le prix est au-dessus du milieu de son cycle.",
     "m = partie entière de DC + 0.000001. X = (Filt - moyenne de Filt) / (0.015 × écart-type de population de Filt), sur m barres, 0 si l'écart-type est nul. Résultat = SS(X, 10).", "dc", "adaptive cci, cci adaptatif", ("signed",))
_add("DECYCLEOSC", "Ehlers Decycler Oscillator", Y, {"fast": 100, "slow": 125}, ("fast", "slow"), decycler_osc,
     "Deux mesures de la tendance de fond, débarrassée des petits cycles.", "La ligne rapide au-dessus de la lente penche à la hausse.",
     "Pour une période p et un gain g : D = C - HP(C, p), ligne = 100 × g × HP(D, p / 2) / C. fast prend p = fast et g = 1.2, slow prend p = slow et g = 1.", "hp", "decycler oscillator, oscillateur décycleur", ("pair", 0, 1))
_add("RSIHANN", "Ehlers Hann-Windowed RSI", Y, {"n": 14}, ("rsi",), hann_rsi,
     "Un RSI entre -1 et 1 dont les poids montent puis descendent en douceur.", "Au-dessus de zéro les hausses dominent, et la courbe n'a presque pas d'à-coups.",
     "Pour k de 1 à n : w(k) = 1 - cos(2πk / (n + 1)), d(k) = C[k-1] - C[k]. U = somme de w(k) × max(d(k), 0), D = somme de w(k) × max(-d(k), 0). Résultat = (U - D) / (U + D), 0 si U + D = 0.", "",
     "rsih, rsi hann, hann window", ("signed",), (-1, 1))
_add("DMH", "Ehlers Directional Movement with Hann", Y, {"n": 14}, ("dmh",), hann_dmi,
     "Le mouvement directionnel de Wilder en une seule ligne lisse.", "Au-dessus de zéro la pression est haussière, au-dessous elle est baissière.",
     "En % du prix. hausse = H - H[1], baisse = L[1] - L. DM+ = hausse si hausse > baisse et hausse > 0, sinon 0. DM- = baisse si baisse > hausse et baisse > 0, sinon 0. E = Wilder(DM+ - DM-, n). Pour k de 1 à n : w(k) = 1 - cos(2πk / (n + 1)). "
     "Résultat = 100 × (somme de w(k) × E[k-1] / somme des w(k)) / C.", "wil", "dmh, dmi hann, directional movement ehlers", ("signed",))
_add("SUPERPASS", "Ehlers Super Passband", Y, {"fast": 40, "slow": 60, "window": 50}, ("line", "upper", "lower"), super_passband,
     "La différence de deux moyennes très lisse, avec une enveloppe à sa taille habituelle.", "Le passage au-dessus de lower penche à l'achat, celui sous upper à la vente.",
     "En % du prix. a = 5 / fast, b = 5 / slow (fast et slow au moins 6). P = (a - b) C + (b (1 - a) - a (1 - b)) C[1] + (2 - a - b) P[1] - (1 - a)(1 - b) P[2], P = 0 sur les deux premières barres. R = racine(moyenne de P² sur window barres). "
     "line = 100 × P / C, upper = 100 × R / C, lower = -upper.", "", "super passband filter, passe-bande, ehlers", ("signed",))
_add("BANDPASS", "Ehlers Band-Pass with Trigger", Y, {"n": 20, "width": 0.3}, ("signal", "trigger"), bandpass,
     "Le cycle d'une durée choisie, ramené entre -1 et 1, avec une ligne en avance.", "La ligne trigger au-dessus de signal annonce un cycle qui monte.",
     "Alpha(q) : w = 2π × q / n, (cos w + sin w - 1) / cos w. LEAD(x, a) : y = (1 + a/2)(x - x[1]) + (1 - a) y[1], y = 0 sur la première barre. signal = AGC(BP(LEAD(C, Alpha(0.25 × width)))), trigger = LEAD(signal, Alpha(1.5 × width)). "
     "n vaut au moins 6, width est borné entre 0.01 et 0.9.", "bp agc", "bandpass filter, passe-bande, ehlers bandpass", ("pair", 1, 0))
_CG = ("P = (H + L) / 2. CG = (n + 1) / 2 - somme pour k de 0 à n - 1 de (k + 1) × P[k] / somme de P sur n barres. S = (CG - plus petit CG) / (plus grand CG - plus petit CG) sur n barres, 0 si égaux. "
       "X = (4 S + 3 S[1] + 2 S[2] + S[3]) / 10. ")
_add("STOCHCG", "Stochastic Center of Gravity", Y, {"n": 8}, ("line", "trigger"), stoch_cg,
     "Le centre de gravité d'Ehlers passé dans un stochastique, un oscillateur sans presque aucun retard.", "La ligne au-dessus de trigger penche à la hausse, surtout en venant de -1.",
     _CG + "line = 2 × (X - 0.5), trigger = 0.96 × (line[1] + 0.02).", "", "stochastic cg, centre de gravité stochastique", ("pair", 0, 1), (-1, 1))
_add("FISHERCG", "Fisher Stochastic Center of Gravity", Y, {"n": 8}, ("line", "trigger"), fisher_cg,
     "Le centre de gravité stochastique étiré pour des retournements plus nets.", "La ligne au-dessus de trigger penche à la hausse.",
     _CG + "x = 1.98 × (X - 0.5). line = 0.5 × ln((1 + x) / (1 - x)), trigger = line[1].", "", "fisher stochastic cg, fisher cg oscillator", ("pair", 0, 1))
_add("STOCHCYBER", "Stochastic Cyber Cycle", Y, {"alpha": 0.07, "n": 8}, ("line", "trigger"), stoch_cyber,
     "Le cycle d'Ehlers passé dans un stochastique, pour des seuils fixes.", "La ligne au-dessus de trigger penche à la hausse, surtout en venant de -1.",
     "P = (H + L) / 2, S = (P + 2 P[1] + 2 P[2] + P[3]) / 6. Y = (1 - alpha/2)² (S - 2 S[1] + S[2]) + 2 (1 - alpha) Y[1] - (1 - alpha)² Y[2], Y = 0 sur les deux premières valeurs connues de S. "
     "K = (Y - plus petit Y) / (plus grand Y - plus petit Y) sur n barres, 0 si égaux. X = (4 K + 3 K[1] + 2 K[2] + K[3]) / 10. line = 2 × (X - 0.5), trigger = 0.96 × (line[1] + 0.02).", "",
     "stochastic cyber cycle, cycle stochastique", ("pair", 0, 1), (-1, 1))
_add("UNIVERSALOSC", "Ehlers Universal Oscillator", Y, {"n": 20}, ("line",), universal,
     "Un oscillateur entre -1 et 1 qui s'adapte seul à l'amplitude du marché.", "Au-dessus de zéro le prix monte, au-dessous il baisse.",
     "W = (C - C[2]) / 2. Résultat = AGC(SS(W, n)).", "ss agc", "universal oscillator, oscillateur universel", ("signed",), (-1, 1))
_add("TRUNCBP", "Ehlers Truncated Band-Pass", Y, {"n": 20, "width": 0.1, "bars": 10}, ("truncated", "bandpass"), truncated_band,
     "Un filtre de cycle qui oublie tout au-delà de quelques barres, à côté du filtre normal.", "Après un choc de prix la ligne tronquée redevient fiable bien plus vite.",
     "En % du prix. bandpass = 100 × BP(C) / C. truncated : même récurrence BP refaite à chaque barre sur les bars dernières barres seulement, avec y[1] = y[2] = 0 avant la première des bars barres, la dernière valeur étant gardée puis multipliée par 100 / C. "
     "NaN tant que C[bars + 1] manque. n vaut au moins 5, width est borné entre 0.01 et 0.9.", "bp", "truncated indicators, bandpass tronqué", ("signed",))
_add("DSP", "Detrended Synthetic Price", Y, {}, ("dsp",), synthetic_price,
     "L'écart entre deux moyennes réglées sur le quart et la moitié du cycle du marché.", "Au-dessus de zéro le cycle monte, au-dessous il descend.",
     "Version de John Ehlers avec la durée mesurée, en % du prix. P = (H + L) / 2. A = A[1] + 2 / (DC / 4 + 1) × (P - A[1]), B = B[1] + 2 / (DC / 2 + 1) × (P - B[1]), A = B = P à la première barre où DC est connu. Résultat = 100 × (A - B) / P.", "dc",
     "detrended synthetic price, prix synthétique, dsp", ("signed",))
_add("INSTPERIOD", "Dual Differentiator Cycle Period", Y, {"fast": 8, "slow": 48}, ("period",), instant_period,
     "La durée instantanée du cycle, tirée de la vitesse à laquelle il tourne.", "Une valeur basse signale un marché qui oscille vite, une valeur haute un marché lent ou en tendance.",
     "X = AGC(SS(HP(C, slow), fast)), Q = AGC(X - X[1]). w = Q × (X - X[1]) - X × (Q - Q[1]). Si w > 0 : P = 2π × (X² + Q²) / w, borné entre fast et slow, sinon P garde sa valeur d'avant ((fast + slow) / 2 au départ). "
     "Première valeur quand Q[1] est connu. Résultat = SS(P, fast), borné entre fast et slow (le filtre peut dépasser un peu).", "hp ss agc", "instantaneous frequency, fréquence instantanée, dual differentiator, période instantanée", None)
_add("ONSETTREND", "Ehlers Early Onset Trend", Y, {"slow": 100, "fast": 30}, ("early", "late"), onset,
     "Un détecteur de début de tendance, avec une ligne pour entrer et une pour sortir.", "early au-dessus de zéro signale une hausse qui commence, late au-dessous de zéro qu'elle est finie.",
     "X = AGC(SS(HP(C, slow), fast)). Pour un facteur k : (X + k) / (k × X + 1). early prend k = 0.85, late prend k = 0.4.", "hp ss agc", "early onset trend, quotient transform, début de tendance", ("signed",), (-1, 1))
_add("MESASTOCH", "Ehlers MESA Stochastic", Y, {"n": 20}, ("stoch",), mesa_stoch,
     "Un stochastique calculé sur un prix sans tendance ni bruit.", "Au-dessus de 80 le cycle est haut, au-dessous de 20 il est bas.",
     "Résultat = SS(Stoch(Filt, Filt, Filt, n), 10).", "roof hp ss sto", "mesa stochastic, stochastique mesa, ehlers stochastic", ("value", 50))
_add("DSO", "Ehlers Deviation-Scaled Oscillator", Y, {"n": 40}, ("dso",), deviation_osc,
     "Un oscillateur compté en écarts habituels du marché, étiré à ses extrêmes.", "Au-delà de 2 ou de -2 le mouvement est rare et peut s'essouffler.",
     "F = SS(C - C[2], n / 2), X = F / racine(moyenne de F² sur n barres), 0 si le diviseur est nul. Si la valeur absolue de X est < 2 : résultat = 0.5 × ln((1 + X/2) / (1 - X/2)), sinon la valeur d'avant est gardée, et le résultat reste NaN s'il n'y en a pas encore.", "ss",
     "deviation scaled oscillator, dso, fisherized", ("signed",))
_add("ELEGANT", "Ehlers Elegant Oscillator", Y, {"n": 20, "window": 50}, ("line",), elegant,
     "Un oscillateur lisse entre -1 et 1, à la même échelle sur tous les marchés.", "Au-dessus de zéro le prix monte, et un sommet près de 1 signale un excès.",
     "D = C - C[2], X = D / racine(moyenne de D² sur window barres), 0 si le diviseur est nul. Résultat = SS(tanh(X), n).", "ss", "elegant oscillator, inverse fisher oscillator", ("signed",))
_add("CYBERNETIC", "Ehlers Cybernetic Oscillator", Y, {"slow": 30, "fast": 20, "window": 100}, ("line",), cybernetic,
     "La partie du prix comprise entre deux durées, comptée en écarts habituels.", "Au-dessus de zéro le cycle est dans sa moitié haute, au-dessous dans sa moitié basse.",
     "F = SS(HP(C, slow), fast). Résultat = F / racine(moyenne de F² sur window barres), 0 si le diviseur est nul.", "hp2 ss", "cybernetic oscillator, oscillateur cybernétique", ("signed",))
_add("PRECISIONTREND", "Ehlers Precision Trend Analysis", Y, {"slow": 250, "fast": 40}, ("trend", "speed"), precision_trend,
     "La tendance sans son retard habituel, avec sa vitesse.", "trend au-dessus de zéro signale une hausse, et speed change de signe à son sommet.",
     "En % du prix. X = HP(C, slow) - HP(C, fast). trend = 100 × X / C, speed = 100 × fast / (2π) × (X - X[1]) / C.", "hp2", "precision trend analysis, tendance de précision", ("signed",))
_add("RECMEDIAN", "Ehlers Recursive Median Oscillator", Y, {"fast": 12, "slow": 30}, ("line",), recursive_median,
     "Un oscillateur qui ignore les pointes isolées grâce à une médiane.", "Au-dessus de zéro le prix est dans la partie haute de son cycle, sans être trompé par une mèche.",
     "En % du prix. M = médiane de C sur 5 barres. w = 2π / fast (fast au moins 5), a = (cos w + sin w - 1) / cos w. R = R[1] + a (M - R[1]), R = M à la première valeur. Résultat = 100 × HP(R, slow) / C.", "hp",
     "recursive median, médiane récursive, rmo", ("signed",))

# ---------------------------------------------------------------- volume
_add("VROC", "Volume Rate of Change", W, {"n": 14}, ("vroc",), volume_roc,
     "La variation du volume en % par rapport à n barres plus tôt.", "Au-dessus de zéro l'activité est plus forte qu'avant.",
     "Résultat = 100 × (V / V[n] - 1).", "", "volume roc, variation du volume, vroc", ("strength",))
_add("TVI", "Trade Volume Index", W, {"tick": 0.05}, ("tvi",), trade_volume,
     "Ajoute le volume quand le prix monte vraiment et le retire quand il baisse vraiment.", "Une ligne qui monte montre des achats, une ligne qui descend des ventes.",
     "d = 100 × (C / C[1] - 1). sens = 1 si d > tick, -1 si d < -tick, sinon le sens d'avant (0 au départ). TVI = TVI[1] + sens × V, 0 sur la première barre. tick est le plus petit mouvement compté, en % du prix.", "",
     "trade volume index, tvi, indice du volume traité", ("rising",))
_add("FVE", "Finite Volume Elements", W, {"n": 22, "cutoff": 0.3}, ("fve",), finite_volume,
     "La part du volume qui entre ou sort, en ignorant les mouvements trop petits.", "Au-dessus de zéro l'argent entre, au-dessous il sort.",
     "Version d'origine de Markos Katsanos. TP = (H + L + C) / 3, M = C - (H + L) / 2 + TP - TP[1], seuil = cutoff / 100 × C. f = 1 si M > seuil, -1 si M < -seuil, sinon 0. FVE = 100 × somme de f × V / somme de V sur n barres, 0 si le volume est nul.", "",
     "finite volume elements, katsanos, éléments de volume finis", ("signed",), (-100, 100))
_add("VFI", "Volume Flow Indicator", W, {"n": 130, "cutoff": 0.2, "cap": 2.5, "smooth": 3}, ("vfi",), volume_flow,
     "Le flux d'argent sur une longue durée, sans les petites variations ni les pics de volume.", "Au-dessus de zéro les acheteurs dominent sur la durée.",
     "Version de Markos Katsanos. TP = (H + L + C) / 3, seuil = cutoff × écart-type de ln(TP / TP[1]) sur 30 barres × C, Vm = moyenne simple de V sur n barres, prise une barre avant, Vc = min(V, cap × Vm). "
     "x = Vc si TP - TP[1] > seuil, -Vc si TP - TP[1] < -seuil, sinon 0, NaN tant que seuil ou Vm manque. VFI = EMA(somme de x sur n barres / Vm, smooth).", "ema std", "volume flow, katsanos, indicateur de flux de volume", ("signed",))
_add("DEMANDINDEX", "Demand Index", W, {"n": 19, "usual": 10}, ("index",), demand_index,
     "Compare la pression des achats à celle des ventes, à partir du prix et du volume.", "Au-dessus de zéro les achats pèsent plus, au-dessous ce sont les ventes.",
     "Version ouverte et simplifiée de l'idée de James Sibbet. P = H + L + 2 C, E = moyenne simple sur usual barres de (plus haut H - plus bas L sur 2 barres), v = V / moyenne simple de V sur usual barres (0 si nulle). "
     "k = 0.375 × (P + P[1]) / E × valeur absolue de (P - P[1]) / min(P, P[1]), limité à 50, 0 si E = 0. Si P > P[1] : achat = v et vente = v × exp(-k). Si P < P[1] : vente = v et achat = v × exp(-k). Si égaux : v des deux côtés. "
     "BP = EMA(achat, n), SP = EMA(vente, n). Résultat = 100 × (BP - SP) / max(BP, SP), 0 si le diviseur est nul.", "ema", "demand index, sibbet, indice de demande", ("signed",), (-100, 100))
_add("OBTR", "On-Balance True Range", W, {}, ("obtr",), balance_range,
     "Comme l'OBV, mais en ajoutant l'amplitude des barres au lieu du volume.", "Une ligne qui monte montre que les grandes barres sont plutôt des hausses.",
     "TR = max(H, C[1]) - min(L, C[1]). Départ à 0 sur la première barre, puis + 100 × TR / C si C > C[1], - 100 × TR / C si C < C[1], inchangé sinon.", "", "on balance true range, obv range, sans volume", ("rising",))
_add("OBVM", "On-Balance Volume with Average", W, {"smooth": 7, "signal": 10}, ("obv", "signal"), obv_modified,
     "L'OBV lissé et sa moyenne, pour lire le sens du volume.", "L'OBV au-dessus de sa moyenne penche à la hausse.",
     "Version modifiée de Vitali Apirine. obv = EMA(OBV, smooth), signal = EMA(obv, signal).", "obv ema", "obv moyenne, obv signal, obv modifié, obvm", ("pair", 0, 1))
_add("OBVOSC", "On-Balance Volume Oscillator", W, {"fast": 5, "slow": 20}, ("osc",), obv_osc,
     "L'écart entre deux moyennes de l'OBV, compté en volumes moyens.", "Au-dessus de zéro le volume pousse à la hausse.",
     "Résultat = (EMA(OBV, fast) - EMA(OBV, slow)) / moyenne simple de V sur slow barres.", "obv ema", "obv oscillator, oscillateur obv", ("signed",))
_add("OBVRSI", "RSI of On-Balance Volume", W, {"n": 14}, ("rsi",), obv_rsi,
     "Le RSI appliqué à l'OBV, le volume va-t-il avec les hausses ou avec les baisses.", "Au-dessus de 50 le volume accompagne plutôt les hausses.",
     "Résultat = RSI(OBV, n).", "obv rsi", "obv rsi, rsi de l'obv", ("value", 50), (0, 100))
_add("NETVOL", "Net Volume", W, {}, ("net",), net_volume,
     "Le volume de la barre, compté en plus si elle monte et en moins si elle baisse.", "Au-dessus de zéro la barre a monté, et la hauteur montre l'activité.",
     "Résultat = V si C > C[1], -V si C < C[1], 0 si égal, NaN sur la première barre.", "", "net volume, volume net, volume signé", ("signed",))
_add("VWRSI", "Volume-Weighted RSI", W, {"n": 14}, ("rsi",), vw_rsi,
     "Un RSI où chaque variation compte selon son volume.", "Au-dessus de 50 les hausses avec du volume dominent.",
     "d = (C - C[1]) × V. U = Wilder(max(d, 0), n), D = Wilder(max(-d, 0), n). Résultat = 100 × U / (U + D), 50 si U + D = 0.", "wil", "rsi pondéré par le volume, volume weighted rsi", ("value", 50), (0, 100))
_add("VWMOM", "Volume-Weighted Momentum", W, {"n": 20}, ("momentum",), vw_momentum,
     "La variation moyenne par barre, en donnant plus de poids aux barres actives.", "Au-dessus de zéro les barres actives sont plutôt des hausses.",
     "d = 100 × (C / C[1] - 1). Résultat = somme de d × V / somme de V sur n barres, 0 si le volume est nul.", "", "momentum pondéré par le volume, volume weighted momentum", ("signed",))
_add("VOLACC", "Volume Accumulation Oscillator", W, {"n": 20}, ("osc",), volume_accumulation,
     "Le volume pondéré par la distance entre la clôture et le milieu de la barre.", "Au-dessus de zéro les clôtures hautes portent le volume, signe d'achats.",
     "M = (H + L) / 2. Résultat = 100 × somme de V × (C - M) / somme de V × C, sur n barres, 0 si le diviseur est nul.", "", "volume accumulation oscillator, vao, accumulation de volume", ("signed",))
_add("WEEKDAYVOL", "Volume against the Same Weekday", W, {"weeks": 4}, ("ratio",), weekday_volume,
     "Le volume comparé à celui du même jour et de la même heure des semaines passées.", "2 dit que l'activité est deux fois plus forte que d'habitude à ce moment de la semaine.",
     "Groupe = même jour de la semaine, même heure et même minute de début de barre, en UTC. Résultat = V / moyenne simple des weeks valeurs précédentes de V dans ce groupe, barre courante exclue. NaN s'il y en a moins de weeks ou si la moyenne est nulle.", "",
     "volume relatif par jour, rvol weekday, volume du lundi", ("strength",), (0, None))
_add("RVOLDAY", "Relative Volume of the Day so far", W, {"days": 10}, ("ratio",), day_rvol,
     "Le volume du jour jusqu'ici, comparé à celui des jours passés à la même heure.", "Au-dessus de 1 la journée est plus active que d'habitude.",
     "T = somme de V depuis le début du jour, barre courante comprise. Le jour commence à 00:00 UTC, ou à 17:00 à New York pour un marché qui rouvre le dimanche soir. Résultat = T / moyenne simple des days valeurs précédentes de T à la même heure et même minute du jour. NaN s'il y en a moins de days ou si la moyenne est nulle.", "",
     "rvol cumulé, relative volume day, volume relatif du jour, rvol at time", ("strength",), (0, None))
_add("VOLSPIKE", "Volume Spike", W, {"n": 20, "mult": 2.0}, SIDE, volume_spike,
     "Repère une barre au volume anormalement fort, avec sa couleur.", "1 pour un pic sur une barre de hausse, -1 sur une barre de baisse.",
     "M = moyenne simple de V sur les n barres précédentes, barre courante exclue. side = 1 si V > mult × M et C > O, -1 si V > mult × M et C < O.", "side", "pic de volume, volume spike, volume anormal", ("moment",), (-1, 1))
_add("VOLDRY", "Volume Dry-Up", W, {"n": 20, "share": 0.6}, ("hit",), volume_dry,
     "Repère une barre où le volume s'assèche.", "1 quand plus personne ne traite, ce qui précède souvent un mouvement, sans dire lequel.",
     "hit = 1 si V est égal au plus petit V des n barres (barre courante comprise) et V < share × moyenne simple de V sur les n barres précédentes (barre courante exclue), sinon 0, y compris tant qu'une valeur manque.", "",
     "volume dry up, assèchement du volume, vdu, volume faible", None, (0, 1))
_add("POCKETPIVOT", "Pocket Pivot", W, {"n": 10}, ("hit",), pocket_pivot,
     "Une hausse dont le volume dépasse celui de toutes les baisses récentes.", "1 signale des achats importants, 0 rien de particulier, ce signal n'existe qu'à l'achat.",
     "Principe de Morales et Kacher, sans leurs filtres de tendance. D = plus grand V des barres de baisse (C < C[1]) parmi les n barres précédentes, 0 s'il n'y en a pas. Les n barres doivent toutes avoir un C[1]. hit = 1 si C > C[1] et V > D.", "side",
     "pocket pivot, morales, kacher, pivot de poche", None, (0, 1))
_add("DISTDAYS", "Distribution Day Count", W, {"n": 25, "drop": 0.2, "forget": 5.0}, ("count",), distribution_days,
     "Le nombre de barres récentes où le prix a baissé avec plus de volume que la veille.", "À partir de 5 en 25 jours, les ventes des gros intervenants pèsent sur le marché.",
     "Règle de William O'Neil. Une barre j est comptée si C(j) <= C(j-1) × (1 - drop / 100), V(j) > V(j-1), et si aucune clôture après j jusqu'à la barre courante n'atteint C(j) × (1 + forget / 100). "
     "Résultat = nombre de barres comptées parmi les n dernières, barre courante comprise. NaN sur les n premières barres.", "", "distribution day, jour de distribution, o'neil, canslim", ("strength",), (0, None))
_add("SMARTMONEY", "Smart Money Index", W, {"first": 30, "last": 60}, ("index",), smart_money,
     "Retire les mouvements du début de séance à New York et garde ceux de la dernière heure.", "Une ligne qui monte quand le prix baisse suggère des achats de fin de séance.",
     "En %, d = 100 × (C / O - 1) par barre. pas = écart médian entre deux barres, en minutes. m = minute du jour du début de la barre, heure de New York avec heure d'été. Début de séance : m + pas > 570 et m < 570 + first. "
     "Fin de séance : m + pas > 960 - last et m < 960. Résultat = somme depuis la première barre de (d si fin de séance) - (d si début de séance). NaN partout si le pas dépasse 120 minutes.", "",
     "smart money index, smi, don hays, smart money flow", ("rising",))
_add("PVCORR", "Price and Volume Correlation", W, {"n": 20}, ("corr",), pv_corr,
     "Dit si le volume monte avec le prix ou contre lui.", "Près de 1 le volume accompagne les prix hauts, près de -1 il accompagne les prix bas.",
     "Corrélation de Pearson entre C et V sur n barres, NaN si l'un des deux est constant.", "", "corrélation prix volume, price volume correlation", None, (-1, 1))
_add("VPCI", "Volume Price Confirmation Indicator", W, {"fast": 5, "slow": 20, "signal": 8}, ("vpci", "signal"), volume_confirmation,
     "Vérifie que le volume confirme la tendance du prix.", "Au-dessus de zéro le volume confirme une hausse, et au-dessous il la contredit.",
     "Version de Buff Dormeier, en % du prix. P(x, n) = somme de x × V / somme de V sur n barres, M(x, n) = moyenne simple. vpci = 100 × (P(C, slow) / M(C, slow) - 1) × P(C, fast) / M(C, fast) × M(V, fast) / M(V, slow). signal = P(vpci, signal).", "",
     "vpci, dormeier, confirmation prix volume", ("signed",))
_add("VOLPCT", "Volume Percentile", W, {"n": 100}, ("rank",), volume_percentile,
     "La place du volume parmi ceux des dernières barres.", "95 dit que le volume dépasse presque tous les volumes récents.",
     "Résultat = 100 × nombre de V <= V courant dans les n barres (barre courante comprise) / n.", "", "percentile du volume, volume rank, rang du volume", ("strength",), (0, 100))
_add("DOLLARVOL", "Average Traded Value", W, {"n": 20}, ("value",), dollar_volume,
     "L'argent échangé par barre en moyenne, soit le prix multiplié par le volume.", "Plus la valeur est haute, plus il est facile d'entrer et de sortir.",
     "Résultat = moyenne simple de C × V sur n barres.", "", "dollar volume, volume en dollars, capitaux échangés, turnover", ("strength",), (0, None))
_add("CUMMF", "Cumulative Money Flow", W, {}, ("flow",), cumulative_flow,
     "L'argent échangé, ajouté quand le prix moyen monte et retiré quand il baisse.", "Une ligne qui monte montre que l'argent va avec les hausses.",
     "TP = (H + L + C) / 3. Départ à 0 sur la première barre, puis + TP × V si TP > TP[1], - TP × V si TP < TP[1], inchangé sinon.", "", "money flow cumulé, cumulative money flow, flux d'argent", ("rising",))
_add("VOLTREND", "Volume Trend %", W, {"n": 20}, ("slope",), volume_trend,
     "La pente du volume, combien il gagne ou perd par barre, en % de sa moyenne.", "Au-dessus de zéro l'activité augmente, au-dessous elle diminue.",
     "b = pente par barre de la droite des moindres carrés de V sur n barres. Résultat = 100 × b / moyenne simple de V sur n barres, 0 si elle est nulle.", "", "pente du volume, volume slope, tendance du volume", ("strength",))
_add("ARBR", "AR and BR Sentiment", G, {"n": 26}, ("ar", "br"), ar_br,
     "Deux mesures de la pression des acheteurs contre celle des vendeurs, depuis l'ouverture et depuis la clôture d'avant.", "Au-dessus de 100 les acheteurs poussent plus que les vendeurs.",
     "ar = 100 × somme de (H - O) / somme de (O - L) sur n barres. br = 100 × somme de max(H - C[1], 0) / somme de max(C[1] - L, 0) sur n barres.", "", "arbr, brar, buying selling pressure ratio, pression acheteuse", ("value", 100, 1), (0, None))
_add("CR", "CR Energy Index", G, {"n": 26}, ("cr",), cr_energy,
     "La force des hausses contre celle des baisses, mesurée depuis le milieu de la barre d'avant.", "Au-dessus de 100 les hausses ont plus d'énergie.",
     "M = (H[1] + L[1]) / 2. Résultat = 100 × somme de max(H - M, 0) / somme de max(M - L, 0) sur n barres.", "", "cr indicator, energy index, indice d'énergie", ("value", 100), (0, None))
_add("TDPRESSURE", "TD Pressure", W, {"n": 10}, ("pressure",), td_pressure,
     "La part du volume qui pousse dans le sens du corps des bougies.", "Au-dessus de zéro les corps haussiers portent le volume.",
     "Version simple de Tom DeMark, sans le cas particulier des écarts d'ouverture. k = (C - O) / (H - L), 0 si H = L. Résultat = 100 × somme de k × V / somme de V sur n barres, 0 si le volume est nul.", "",
     "td pressure, wvad, williams variable accumulation distribution, pression demark", ("signed",), (-100, 100))
_add("BETTERVOLUME", "Better Volume Classes (One Bar)", W, {"n": 20}, ("class",), better_volume,
     "Range chaque barre selon son volume et son amplitude, sans les groupes de deux barres de l'indicateur d'origine.", "1 et 2 sont des excès d'achat et de vente, 3 un volume sans avancée, 4 un excès sans avancée et 5 un volume mort.",
     "Version simplifiée sur une barre. R = H - L. Part acheteuse a = R / (2R + O - C) si C > O, (R + C - O) / (2R + C - O) si C < O, 0.5 si égaux ou si le diviseur est nul. A = a × V × R, B = (1 - a) × V × R, E = V / R (0 si R = 0). "
     "Excès d'achat : C > O, A > 0 et A égal à son plus grand des n barres. Excès de vente : C < O, B > 0 et B égal à son plus grand. Sans avancée : E > 0 et E égal à son plus grand. "
     "Dans cet ordre : 4 si un excès et sans avancée, 1 si excès d'achat, 2 si excès de vente, 3 si sans avancée, 5 si V est égal au plus petit des n barres, sinon 0 (0 aussi tant que la fenêtre n'est pas pleine).", "",
     "better volume, volume climax churn, classes de volume", None, (0, 5))
_add("NVISIGNAL", "Negative Volume Index with Average", W, {"n": 255}, ("nvi", "signal"), nvi_signal,
     "Le chemin du prix les seuls jours de volume en baisse, avec sa moyenne d'un an.", "Au-dessus de sa moyenne, la lecture de Fosback penche pour un marché haussier.",
     "nvi = 1000 sur la première barre, puis nvi[1] × C / C[1] si V < V[1], sinon nvi[1]. signal = EMA(nvi, n).", "ema", "nvi fosback, nvi ema 255, volume négatif", ("pair", 0, 1))
_add("MFCOLOR", "Market Facilitation Colours", W, {}, ("class",), facilitation,
     "Les quatre couleurs de Bill Williams, le prix avance-t-il, et avec combien de volume.", "1 vert le mouvement est suivi, 2 pâle il s'éteint, 3 faux il manque de volume, 4 écrasé une lutte précède une cassure.",
     "M = (H - L) / V. class = 1 si M > M[1] et V > V[1], 2 si M < M[1] et V < V[1], 3 si M > M[1] et V < V[1], 4 si M < M[1] et V > V[1], 0 sinon ou si une valeur manque.", "",
     "squat, fade, fake, green, market facilitation index couleurs, bw mfi", None, (0, 4))
_add("MFO", "Money Flow Oscillator", W, {"n": 20}, ("mfo",), money_flow_osc,
     "Le flux d'argent mesuré par la place de chaque barre par rapport à la précédente.", "Au-dessus de zéro l'argent entre, au-dessous il sort.",
     "Version de Vitali Apirine. a = H - L[1], b = H[1] - L, k = (a - b) / (a + b), 0 si a + b = 0. Résultat = somme de k × V / somme de V sur n barres (à partir de la deuxième barre), 0 si le volume est nul.", "",
     "money flow oscillator, apirine, mfo", ("signed",))
_add("PVRANK", "Price Volume Rank", W, {}, ("rank",), pv_rank,
     "Range chaque barre en quatre cas selon le sens du prix et du volume.", "1 est le plus favorable avec prix et volume en hausse, 4 le moins favorable avec un prix qui baisse sur volume en hausse.",
     "1 si C >= C[1] et V >= V[1], 2 si C >= C[1] et V < V[1], 3 si C < C[1] et V < V[1], 4 si C < C[1] et V >= V[1]. NaN sur la première barre.", "", "price volume rank, pvr, rang prix volume", None, (1, 4))
