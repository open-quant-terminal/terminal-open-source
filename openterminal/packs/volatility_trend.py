"""Volatility, trailing stops, trend followers, regimes, charts without time (computed on time bars) and risk ratios of the price."""
from __future__ import annotations

from math import erf

import numpy as np
import talib
from numba import njit

from ..extra import S, apart, col, div, ema, hlc, in_atr, period, roll, sma
from . import Entry

NAN = np.nan


# ---------------------------------------------------------------- shared pieces

def back(x, n=1):
    return S(x).shift(int(n)).to_numpy("float64")


def ret(df):
    return np.r_[NAN, np.diff(np.log(col(df, "close")))]


def tr(df):
    h, low, c = hlc(df)
    p = back(c)
    return np.where(np.isnan(p), NAN, np.maximum(h, p) - np.minimum(low, p))


@njit(cache=True)
def _wilder(x, n):
    out = np.full(len(x), np.nan)
    total, seen, last = 0.0, 0, 0.0
    for i in range(len(x)):
        if np.isnan(x[i]):
            continue
        seen += 1
        if seen <= n:
            total += x[i]
            last = total / seen
        else:
            last = (last * (n - 1) + x[i]) / n
        if seen >= n:
            out[i] = last
    return out


def wil(x, n):
    return _wilder(np.asarray(x, "float64"), max(1, int(n)))


def atr(df, n):
    return wil(tr(df), n)


@njit(cache=True)
def _dev(x, n, ddof):
    """Mean and standard deviation of the last n values, each window on its own: exactly the value and 0 when it is flat."""
    mean, out = np.full(len(x), np.nan), np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        t, flat = 0.0, True
        for j in range(i - n + 1, i + 1):
            t += x[j]
            flat = flat and x[j] == x[i]
        if np.isnan(t):
            continue
        m, v = t / n, 0.0
        for j in range(i - n + 1, i + 1):
            v += (x[j] - m) ** 2
        mean[i], out[i] = (x[i], 0.0) if flat else (m, np.sqrt(v / (n - ddof)))
    return mean, out


def dev(x, n, ddof=1):
    return _dev(np.asarray(x, "float64"), max(ddof + 1, int(n)), ddof)[1]


def hv(df, n):
    return 100 * dev(ret(df), n)


def pct(df, x):
    return 100 * x / col(df, "close")


def known(ok, x):
    return np.where(ok, np.asarray(x, "float64"), NAN)


def side(up, dn):
    return np.where(up, 1.0, np.where(dn, -1.0, 0.0))


def keep(up, dn):
    return S(np.where(up, 1.0, np.where(dn, -1.0, NAN))).ffill().fillna(0).to_numpy("float64")


@njit(cache=True)
def _below(x, n):
    """Share of the n values before this one that are lower, in %. A gap under one part in a billion is a tie."""
    out = np.full(len(x), np.nan)
    for i in range(n, len(x)):
        if np.isnan(x[i]) or np.isnan(x[i - n]):
            continue
        k = 0
        for j in range(i - n, i):
            k += x[j] < x[i] - 1e-9 * abs(x[i])
        out[i] = 100.0 * k / n
    return out


def below(x, n):
    return _below(np.asarray(x, "float64"), max(2, int(n)))


def place(x, n):
    lo, hi = roll(x, max(2, int(n)), "min"), roll(x, max(2, int(n)), "max")
    return np.clip(100 * div(x - lo, hi - lo), 0, 100)


@njit(cache=True)
def _reg(y, n):
    """Least squares line on the last n values: slope, share explained, standard error of the slope."""
    m = len(y)
    slope, r2, err = np.full(m, np.nan), np.full(m, np.nan), np.full(m, np.nan)
    mid, sxx = (n - 1) / 2, n * (n * n - 1) / 12
    for i in range(n - 1, m):
        mean = 0.0
        for j in range(n):
            mean += y[i - n + 1 + j]
        mean /= n
        sxy = syy = 0.0
        for j in range(n):
            d = y[i - n + 1 + j] - mean
            sxy += (j - mid) * d
            syy += d * d
        if np.isnan(syy):
            continue
        slope[i] = sxy / sxx
        if syy > 1e-20 * mean * mean and syy > 0:
            r2[i] = min(1.0, sxy * sxy / (sxx * syy))
            err[i] = np.sqrt(max(0.0, syy - sxy * sxy / sxx) / (n - 2) / sxx)
    return slope, r2, err


def pivots(df, n):
    n = max(1, int(n))
    h, low = df["high"], df["low"]
    top = h.shift(n).where(h.shift(n) == h.rolling(2 * n + 1).max())
    bot = low.shift(n).where(low.shift(n) == low.rolling(2 * n + 1).min())
    return top.to_numpy("float64"), bot.to_numpy("float64")


def fill(x):
    return S(x).ffill().to_numpy("float64")


def days(df):
    """One line per day (UTC) and the day of each bar."""
    k = period(df, "day")
    return df.groupby(k).agg({"open": "first", "high": "max", "low": "min", "close": "last"}), k


def spread(x, k):
    return x.reindex(k).to_numpy("float64")


# ---------------------------------------------------------------- volatility

def _wvf(df, n):
    top = roll(col(df, "close"), max(1, int(n)), "max")
    return 100 * div(top - col(df, "low"), top)


def wvf(df, n=22):
    return _wvf(df, n),


def wvf_signal(df, n=22, bands=20, mult=2.0, lookback=50):
    x = _wvf(df, n)
    mean, spread_ = _dev(x, max(2, int(bands)), 0)
    limit = mean + mult * spread_
    top = 0.85 * roll(x, max(2, int(lookback)), "max")
    return known(~np.isnan(limit + top), (x > 0) & ((apart(x, limit) >= 0) | (apart(x, top) >= 0))),


def hist_vol(df, n=20, year=252):
    return hv(df, n) * np.sqrt(max(1, year)),


def hv_percentile(df, n=20, window=252):
    return below(hv(df, n), window),


def hv_rank(df, n=20, window=252):
    return place(hv(df, n), window),


def schwager(df, n=14):
    h, low, c = hlc(df)
    n = max(1, int(n))
    first = back(c, n + 1)
    hi, lo = np.maximum(back(roll(h, n, "max")), first), np.minimum(back(roll(low, n, "min")), first)
    return div(tr(df), hi - lo),


def hodges(df, n=60, step=5):
    h = max(1, int(step))
    n = max(2 * h, int(n), 2)
    x = np.log(col(df, "close"))
    m = 1 / (1 - h / n + (h * h - 1) / (3 * n * n))
    return 100 * dev(x - back(x, h), n, 0) * np.sqrt(m / h),


@njit(cache=True)
def _garch(r, usual, a, g, b):
    out = np.full(len(r), np.nan)
    v = np.nan
    w = 1 - a - g / 2 - b
    for i in range(len(r)):
        if np.isnan(usual[i]):
            continue
        q = r[i] * r[i]
        v = usual[i] if np.isnan(v) else w * usual[i] + (a + (g if r[i] < 0 else 0.0)) * q + b * v
        out[i] = v
    return out


def _fixed(df, n, a, g, b):
    r = ret(df)
    a, g, b = max(0.0, a), max(0.0, g), max(0.0, b)
    total = a + g / 2 + b
    if total > 0.999:
        a, g, b = (x * 0.999 / total for x in (a, g, b))
    return 100 * np.sqrt(np.clip(_garch(r, roll(r * r, max(2, int(n))), a, g, b), 0, None)),


def garch(df, n=100, alpha=0.08, beta=0.9):
    return _fixed(df, n, alpha, 0.0, beta)


def gjr(df, n=100, alpha=0.03, gamma=0.09, beta=0.9):
    return _fixed(df, n, alpha, gamma, beta)


def bipower(df, n=20):
    a = np.abs(ret(df))
    return 100 * np.sqrt(np.clip(np.pi / 2 * roll(a * back(a), max(1, int(n))), 0, None)),


def jump_share(df, n=50):
    a, n = np.abs(ret(df)), max(3, int(n))
    smooth = np.pi / 2 * n / (n - 1) * roll(a * back(a), n - 1, "sum")
    return np.clip(100 * (1 - div(smooth, roll(a * a, n, "sum"))), 0, 100),


def semi_vol(df, n=20):
    r, n = ret(df), max(1, int(n))
    return tuple(100 * np.sqrt(np.clip(roll(np.where(np.isnan(r), NAN, np.clip(s * r, 0, None) ** 2), n), 0, None)) for s in (1, -1))


def night_vol(df, n=200):
    t = df["timestamp"].dt.tz_convert("America/New_York")
    m = (t.dt.hour * 60 + t.dt.minute).to_numpy()
    r2, n = ret(df) ** 2, max(2, int(n))
    out = []
    for inside in ((m >= 570) & (m < 960), (m < 570) | (m >= 960)):
        total = roll(np.where(np.isnan(r2), NAN, np.where(inside, r2, 0.0)), n, "sum")
        out.append(100 * np.sqrt(np.clip(div(total, np.round(roll(inside.astype(float), n, "sum"))), 0, None)))
    return tuple(out)


def vol_of_vol(df, n=20, window=50):
    x, k = hv(df, n), max(2, int(window))
    return 100 * div(dev(x, k), roll(x, k)),


def tr_z(df, n=50):
    x, n = tr(df), max(2, int(n))
    return div(x - roll(x, n), dev(x, n)),


def tr_rank(df, n=100):
    return below(tr(df), n),


def wide_bar(df, n=14, mult=2.0):
    o, c = col(df, "open", "close")
    big = tr(df) > mult * back(atr(df, n))
    return side(big & (c > o), big & (c < o)),


def shrink(df):
    r = (df["high"] - df["low"]).to_numpy("float64")
    less = np.r_[False, r[1:] < r[:-1]]
    k = np.arange(len(r))
    return (k - np.maximum.accumulate(np.where(less, 0, k))).astype("float64"),


def narrow_inside(df, n=4):
    h, low, _ = hlc(df)
    r = h - low
    lowest = back(roll(r, max(1, int(n) - 1), "min"))
    return known(~np.isnan(lowest), (r < lowest) & (h < back(h)) & (low > back(low))),


def keltner_width(df, n=20, mult=2.0):
    return 100 * div(2 * mult * atr(df, n), ema(col(df, "close"), n)),


def cone(df, window=250):
    return sum(place(hv(df, k), window) for k in (10, 20, 40, 80)) / 4,


def range_pct(df):
    h, low, _ = hlc(df)
    return pct(df, h - low),


def adr_left(df, days_=5):
    b, k = days(df)
    usual = spread((b["high"] - b["low"]).rolling(max(1, int(days_))).mean().shift(), k)
    g = df.groupby(k)
    return g["low"].cummin().to_numpy("float64") + usual, g["high"].cummax().to_numpy("float64") - usual


def expected_move(df, days_=20, mult=1.0):
    b, k = days(df)
    s = spread(S(dev(np.log(b["close"]).diff(), days_), index=b.index).shift(), k)
    o = spread(b["open"], k)
    return o * (1 + mult * s), o * (1 - mult * s)


def thermometer(df, n=22):
    h, low, _ = hlc(df)
    x = pct(df, np.maximum(np.maximum(h - back(h), back(low) - low), 0))
    return x, ema(x, n)


def vol_regime(df, n=20, window=252, low=25.0, high=75.0):
    p = below(hv(df, n), window)
    return known(~np.isnan(p), np.where(p > high, 2.0, np.where(p < low, 0.0, 1.0))),


def vol_break(df, n=14, mult=1.0):
    c, a = col(df, "close"), mult * back(atr(df, n))
    return keep(c > back(c) + a, c < back(c) - a),


@njit(cache=True)
def _channel(c, mid, d):
    out = np.zeros(len(c))
    s = 0.0
    for i in range(len(c)):
        if np.isnan(mid[i]) or np.isnan(d[i]):
            continue
        e = 1e-9 * abs(mid[i])  # equal but for the rounding of the machine
        if (s > 0 and c[i] < mid[i] - e) or (s < 0 and c[i] > mid[i] + e):
            s = 0.0
        if c[i] > mid[i] + d[i] + e:
            s = 1.0
        elif c[i] < mid[i] - d[i] - e:
            s = -1.0
        out[i] = s
    return out


def atr_channel(df, n=50, atr_n=20, mult=2.0):
    c = col(df, "close")
    return _channel(c, sma(c, n), mult * atr(df, atr_n)),


def iqr(df, n=50):
    r, n = ret(df), max(2, int(n))
    return 100 * (roll(r, n, "quantile", q=0.75) - roll(r, n, "quantile", q=0.25)),


def abdi(df, n=21):
    h, low, c = (np.log(x) for x in hlc(df))
    m = (h + low) / 2
    return 100 * np.sqrt(np.clip(roll(4 * (back(c) - back(m)) * (back(c) - m), max(1, int(n))), 0, None)),


def path(df, n=20):
    c = col(df, "close")
    return pct(df, roll(np.abs(c - back(c)), max(1, int(n)), "sum")),


def avg_body(df, n=14):
    o, c = col(df, "open", "close")
    return roll(pct(df, np.abs(c - o)), max(1, int(n))),


def wick_share(df, n=14):
    o, h, low, c = col(df, "open", "high", "low", "close")
    n = max(1, int(n))
    return np.clip(100 * (1 - div(roll(np.abs(c - o), n, "sum"), roll(h - low, n, "sum"))), 0, 100),


def atr_slope(df, n=14, lag=5):
    a, c = atr(df, n), col(df, "close")
    return 100 * (in_atr(a, back(a, max(1, int(lag))), c) - 1),


def atr_ratio(df, fast=7, slow=28):
    return in_atr(atr(df, fast), atr(df, slow), col(df, "close")),


def clustering(df, n=100):
    r = S(ret(df) ** 2)
    a, b, k = r.to_numpy(), back(r), max(5, int(n))
    top = roll(a * b, k) - roll(np.where(np.isnan(b), NAN, a), k) * roll(b, k)
    va, vb = dev(np.where(np.isnan(b), NAN, a), k, 0) ** 2, dev(b, k, 0) ** 2
    return np.clip(div(top, np.sqrt(np.clip(va * vb, 0, None))), -1, 1),


@njit(cache=True)
def _damp(x, k):
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        if np.isnan(x[i]):
            continue
        a = out[i - 1] if i >= 1 and not np.isnan(out[i - 1]) else 0.0
        b = out[i - 3] if i >= 3 and not np.isnan(out[i - 3]) else 0.0
        out[i] = x[i] + k * (a - b)
    return out


def damiani(df, fast=13, slow=40, level=1.4):
    c = col(df, "close")
    return _damp(div(atr(df, fast), atr(df, slow)), 0.5), level - div(dev(c, 20, 0), dev(c, 100, 0))


def waddah(df, fast=20, slow=40, power=150.0):
    c = col(df, "close")
    m = ema(c, fast) - ema(c, slow)
    t = pct(df, (m - back(m)) * power)
    return np.where(np.isnan(t), NAN, np.maximum(t, 0)), np.where(np.isnan(t), NAN, np.maximum(-t, 0)), pct(df, 4 * dev(c, 20, 0)), pct(df, 3.7 * atr(df, 100))


def squeeze_pro(df, n=20):
    n = max(2, int(n))
    s, a = 2 * dev(col(df, "close"), n, 0), roll(tr(df), n)
    return known(~np.isnan(a), sum((apart(s, k * a) < 0).astype(float) for k in (1, 1.5, 2))),


def vol_target(df, n=20, target=10.0, cap=3.0, year=252):
    return np.minimum(div(np.full(len(df), float(target)), hv(df, n) * np.sqrt(max(1, year))), cap),


# ---------------------------------------------------------------- trailing stops

@njit(cache=True)
def _vstop(c, a):
    line, s = np.full(len(c), np.nan), np.zeros(len(c))
    d, best, stop = 1.0, np.nan, np.nan
    for i in range(len(c)):
        if np.isnan(a[i]):
            continue
        if np.isnan(best):
            best = c[i]
        elif (c[i] - stop) * d < 0:
            d, best = -d, c[i]
        else:
            best = max(best, c[i]) if d > 0 else min(best, c[i])
        stop = best - d * a[i]
        line[i], s[i] = stop, d
    return line, s


def vol_stop(df, n=7, mult=3.0):
    return _vstop(col(df, "close"), mult * atr(df, n))


@njit(cache=True)
def _flip(lo, hi, x, lag):
    """Two one-way lines around x. The side changes when x crosses the opposite line of the bar before."""
    line, s = np.full(len(x), np.nan), np.zeros(len(x))
    a = b = np.nan
    d = 1.0
    for i in range(len(x)):
        if np.isnan(lo[i]) or np.isnan(hi[i]) or np.isnan(x[i]):
            continue
        if np.isnan(a):
            a, b = lo[i], hi[i]
        else:
            if x[i] > b:
                d = 1.0
            elif x[i] < a:
                d = -1.0
            w = x[i - lag]
            a = max(a, lo[i]) if w > a else lo[i]
            b = min(b, hi[i]) if w < b else hi[i]
        line[i], s[i] = (a if d > 0 else b), d
    return line, s


def chandelier(df, n=22, mult=3.0):
    h, low, c = hlc(df)
    a, k = mult * atr(df, n), max(1, int(n))
    return _flip(roll(h, k, "max") - a, roll(low, k, "min") + a, c, 1)


@njit(cache=True)
def _sar(h, low, c, step, top):
    m = len(c)
    s, bars = np.zeros(m), np.zeros(m)
    if m < 2:
        return s, bars
    d = 1.0 if c[1] >= c[0] else -1.0
    x = low[0] if d > 0 else h[0]
    ep = max(h[0], h[1]) if d > 0 else min(low[0], low[1])
    af, k = step, 1
    s[1], bars[1] = d, d
    for i in range(2, m):
        x += af * (ep - x)
        k += 1
        if d > 0:
            x = min(x, low[i - 1], low[i - 2])
            if low[i] <= x:
                d, x, ep, af, k = -1.0, max(ep, h[i]), low[i], step, 1
            elif h[i] > ep:
                ep, af = h[i], min(af + step, top)
        else:
            x = max(x, h[i - 1], h[i - 2])
            if h[i] >= x:
                d, x, ep, af, k = 1.0, min(ep, low[i]), h[i], step, 1
            elif low[i] < ep:
                ep, af = low[i], min(af + step, top)
        s[i], bars[i] = d, d * k
    return s, bars


def sar_state(df, step=0.02, top=0.2):
    return _sar(*hlc(df), float(step), float(max(step, top)))


@njit(cache=True)
def _centre(top, bot):
    out = np.full(len(top), np.nan)
    x = np.nan
    for i in range(len(top)):
        p = top[i] if not np.isnan(top[i]) else bot[i]
        if not np.isnan(p):
            x = p if np.isnan(x) else (2 * x + p) / 3
        out[i] = x
    return out


def pivot_supertrend(df, n=2, atr_n=10, mult=3.0):
    m, a = _centre(*pivots(df, n)), mult * atr(df, atr_n)
    return _flip(m - a, m + a, col(df, "close"), 1)


def _super(df, n, mult):
    h, low, c = hlc(df)
    m, a = (h + low) / 2, mult * atr(df, n)
    return _flip(m - a, m + a, c, 1)[1]


def triple_supertrend(df):
    return _super(df, 10, 1.0) + _super(df, 11, 2.0) + _super(df, 12, 3.0),


@njit(cache=True)
def _vidya(c, cmo, alpha):
    out = np.full(len(c), np.nan)
    x = np.nan
    for i in range(len(c)):
        if np.isnan(cmo[i]):
            continue
        k = alpha * abs(cmo[i])
        x = c[i] if np.isnan(x) else k * c[i] + (1 - k) * x
        out[i] = x
    return out


def ott(df, n=2, percent=1.4):
    c = col(df, "close")
    d = c - back(c)
    cmo = np.where(np.isnan(roll(d, 9, "sum")), NAN, np.nan_to_num(div(roll(d, 9, "sum"), roll(np.abs(d), 9, "sum"))))
    m = _vidya(c, np.clip(cmo, -1, 1), 2 / (max(1, int(n)) + 1))
    line = _flip(m * (1 - percent / 100), m * (1 + percent / 100), m, 0)[0]
    line = back(np.where(m > line, line * (200 + percent) / 200, line * (200 - percent) / 200), 2)
    return m, line, side(m > line, m < line)


def pmax(df, n=10, atr_n=10, mult=3.0):
    h, low, _ = hlc(df)
    m, a = ema((h + low) / 2, n), mult * atr(df, atr_n)
    return m, *_flip(m - a, m + a, m, 0)


@njit(cache=True)
def _step(x, d):
    line, s = np.full(len(x), np.nan), np.zeros(len(x))
    last, k = np.nan, 0.0
    for i in range(len(x)):
        if np.isnan(x[i]) or np.isnan(d[i]):
            continue
        if np.isnan(last):
            last = x[i]
        elif abs(x[i] - last) > d[i]:
            k = 1.0 if x[i] > last else -1.0
            last = x[i]
        line[i], s[i] = last, k
    return line, s


def held_average(df, n=20, mult=0.5):
    return _step(ema(col(df, "close"), n), mult * atr(df, n))


def dev_stop(df, n=30, look=20):
    h, low, c = hlc(df)
    n, k = max(2, int(n)), max(1, int(look))
    p = back(c, 2)
    two = np.maximum(np.maximum(h, back(h)), p) - np.minimum(np.minimum(low, back(low)), p)
    mean, wide = roll(two, n), dev(two, n, 0)
    up = apart(talib.SMA(c, 10), talib.SMA(c, 21)) > 0
    return tuple(np.where(up, roll(h - mean - f * wide, k, "max"), roll(low + mean + f * wide, k, "min")) for f in (0.0, 1.0, 2.2, 3.6))


def safe_zone(df, n=22, look=10, mult=2.0):
    h, low, c = hlc(df)
    k = max(1, int(look))

    def usual(x):
        x = np.where(np.isnan(x), NAN, np.maximum(x, 0))
        total, count = roll(x, k, "sum"), roll(np.where(np.isnan(x), NAN, (x > 0).astype(float)), k, "sum")
        return np.where(np.isnan(total), NAN, np.nan_to_num(div(total, np.round(count))))
    lo = roll(back(low - mult * usual(back(low) - low)), 3, "max")
    hi = roll(back(h + mult * usual(h - back(h))), 3, "min")
    e = ema(c, n)
    s = keep(e > back(e), e < back(e))
    s = np.where(np.isnan(lo), 0.0, s)
    return np.where(s > 0, lo, np.where(s < 0, hi, NAN)), s


@njit(cache=True)
def _followline(h, low, c, top, bot, a):
    line, s = np.full(len(c), np.nan), np.zeros(len(c))
    last, d = np.nan, 0.0
    for i in range(len(c)):
        if np.isnan(top[i]) or np.isnan(a[i]):
            continue
        new = last
        if c[i] > top[i]:
            new = low[i] - a[i]
            if new < last:
                new = last
        elif c[i] < bot[i]:
            new = h[i] + a[i]
            if new > last:
                new = last
        if new > last:
            d = 1.0
        elif new < last:
            d = -1.0
        last = new
        line[i], s[i] = last, d
    return line, s


def follow_line(df, n=21, mult=1.0, atr_n=5):
    h, low, c = hlc(df)
    n = max(2, int(n))
    m, d = roll(c, n), mult * dev(c, n, 0)
    return _followline(h, low, c, m + d, m - d, atr(df, atr_n))


def turtle(df, fast=20, slow=55):
    h, low, _ = hlc(df)
    out = []
    for n in (fast, slow):
        n = max(1, int(n))
        up, dn = h > back(roll(h, n, "max")), low < back(roll(low, n, "min"))
        out.append(keep(up & ~dn, dn & ~up))
    return tuple(out)


@njit(cache=True)
def _trailing(h, low, c, hi, lo):
    line, s = np.full(len(c), np.nan), np.zeros(len(c))
    stop, d = np.nan, 1.0
    for i in range(len(c)):
        if np.isnan(hi[i]) or np.isnan(lo[i]):
            continue
        if np.isnan(stop):
            stop = lo[i]
        stop = max(stop, lo[i]) if d > 0 else min(stop, hi[i])
        if d > 0 and c[i] < stop:
            d, stop = -1.0, max(hi[i], h[i])
        elif d < 0 and c[i] > stop:
            d, stop = 1.0, min(lo[i], low[i])
        line[i], s[i] = stop, d
    return line, s


def swing_stop(df, n=3):
    top, bot = pivots(df, n)
    return _trailing(*hlc(df), fill(top), fill(bot))


def bar_stop(df, n=10):
    h, low, c = hlc(df)
    n = max(1, int(n))
    return _trailing(h, low, c, back(roll(h, n, "max")), back(roll(low, n, "min")))


# ---------------------------------------------------------------- trend and regime

def r_squared(df, n=14):
    return 100 * _reg(col(df, "close"), max(3, int(n)))[1],


def reg_trend(df, n=50, floor=0.5):
    slope, r2, _ = _reg(col(df, "close"), max(3, int(n)))
    ok = r2 >= floor
    return side(ok & (slope > 0), ok & (slope < 0)),


@njit(cache=True)
def _quality(c, side_, k):
    trend, noise = np.full(len(c), np.nan), np.full(len(c), np.nan)
    last = total = t = 0.0
    for i in range(1, len(c)):
        if np.isnan(side_[i]):
            continue
        if side_[i] != last:
            last, total, t = side_[i], 0.0, 0.0
        else:
            total += c[i] - c[i - 1]
            t += k * (total - t)
        trend[i], noise[i] = t, abs(total - t)
    return trend, noise


def quality(df, fast=7, slow=15, smooth=4, noise=250):
    c = col(df, "close")
    a, b = ema(c, fast), ema(c, slow)
    t, d = _quality(c, np.where(np.isnan(a + b), NAN, np.where(a > b, 1.0, -1.0)), 2 / (max(1, smooth) + 1))
    return in_atr(0.01 * t, 0.02 * roll(d, max(2, int(noise))), c),  # noise under 1e-6 of the price: a halt


def _di(df, n):
    h, low, _ = hlc(df)
    a, b = h - back(h), back(low) - low
    t = atr(df, n)
    up, dn = (np.where(np.isnan(a), NAN, np.where(x, y, 0.0)) for x, y in (((a > b) & (a > 0), a), ((b > a) & (b > 0), b)))
    return 100 * div(wil(up, n), t), 100 * div(wil(dn, n), t)


def adx_state(df, n=14, level=25.0):
    p, m = _di(df, n)
    x = wil(np.where(np.isnan(p), NAN, np.nan_to_num(100 * div(np.abs(p - m), p + m))), n)
    return side((x > level) & (p > m), (x > level) & (p < m)),


def dmi_osc(df, n=14):
    p, m = _di(df, n)
    return p - m,


def chop_state(df, n=14, level=38.2):
    h, low, c = hlc(df)
    n = max(2, int(n))
    x = div(roll(tr(df), n, "sum"), roll(h, n, "max") - roll(low, n, "min"))
    x = 100 * np.log10(np.where(x > 0, x, NAN)) / np.log10(n)
    p = back(c, n)
    return side((x < level) & (c > p), (x < level) & (c < p)),


def market_state(df, n=20, window=100, efficiency=0.3):
    c, k = col(df, "close"), max(1, int(n))
    e = np.abs(div(c - back(c, k), roll(np.abs(c - back(c)), k, "sum")))
    p = below(pct(df, atr(df, n)), window)
    return known(~np.isnan(p), np.where(p > 80, 2.0, np.where(e > efficiency, 1.0, 0.0))),


@njit(cache=True)
def _rwi(h, low, t, first, n):
    a, b = np.full(len(h), np.nan), np.full(len(h), np.nan)
    for i in range(n, len(h)):
        total = 0.0
        x = y = -np.inf
        for k in range(1, n + 1):
            total += t[i - k + 1]
            if total <= 0 or k < first:
                continue
            d = total / k * np.sqrt(k)
            x, y = max(x, (h[i] - low[i - k]) / d), max(y, (h[i - k] - low[i]) / d)
        if x > -np.inf:
            a[i], b[i] = x, y
    return a, b


def rwi_state(df, first=8, last=64):
    h, low, _ = hlc(df)
    first = max(2, int(first))
    a, b = _rwi(h, low, tr(df), first, max(first, int(last)))
    return side((a > 1) & (b <= 1), (b > 1) & (a <= 1)),


@njit(cache=True)
def _vr(x, n, q):
    out = np.full(len(x), np.nan)
    scale = np.sqrt(2 * (2 * q - 1) * (q - 1) / (3 * q * n))
    m = q * (n - q + 1) * (1 - q / n)
    for i in range(n, len(x)):
        mu = (x[i] - x[i - n]) / n
        a = b = 0.0
        for j in range(i - n + 1, i + 1):
            a += (x[j] - x[j - 1] - mu) ** 2
            if j - q >= i - n:
                b += (x[j] - x[j - q] - q * mu) ** 2
        if a > 1e-24:
            out[i] = ((b / m) / (a / (n - 1)) - 1) / scale
    return out


def vr_test(df, n=100, q=4):
    q = max(2, int(q))
    return _vr(np.log(col(df, "close")), max(2 * q, int(n)), q),


def since_extreme(df, n=50):
    h, low, _ = hlc(df)
    n, k = max(1, int(n)), np.arange(len(h), dtype="float64")
    return tuple(k - fill(np.where(hit, k, NAN)) for hit in (h > back(roll(h, n, "max")), low < back(roll(low, n, "min"))))


def hhll(df, n=10):
    h, low, _ = hlc(df)
    a, b = h - back(h), low - back(low)
    x = np.where(np.isnan(a), NAN, side((a > 0) & (b > 0), (a < 0) & (b < 0)))
    return np.round(roll(x, max(1, int(n)), "sum")),


@njit(cache=True)
def _runs(p):
    out = np.full(len(p), np.nan)
    last, k = np.nan, 0.0
    for i in range(len(p)):
        if not np.isnan(p[i]):
            if p[i] > last:
                k = max(k, 0.0) + 1
            elif p[i] < last:
                k = min(k, 0.0) - 1
            else:
                k = 0.0
            last = p[i]
        if not np.isnan(last):
            out[i] = k
    return out


def swing_count(df, n=5):
    top, bot = pivots(df, n)
    return _runs(top), _runs(bot)


@njit(cache=True)
def _dow(c, top, bot):
    out = np.zeros(len(c))
    a = a1 = b = b1 = np.nan
    s = 0.0
    for i in range(len(c)):
        if not np.isnan(top[i]):
            a1, a = a, top[i]
        if not np.isnan(bot[i]):
            b1, b = b, bot[i]
        if a > a1 and b > b1 and c[i] >= b:
            s = 1.0
        elif a < a1 and b < b1 and c[i] <= a:
            s = -1.0
        elif (s > 0 and c[i] < b) or (s < 0 and c[i] > a):
            s = 0.0
        out[i] = s
    return out


def dow(df, n=5):
    return _dow(col(df, "close"), *pivots(df, n)),


@njit(cache=True)
def _age(x, n):
    """Bars since the highest of the last n + 1 values, the most recent one when equal."""
    out = np.full(len(x), np.nan)
    for i in range(n, len(x)):
        k = i
        for j in range(i - 1, i - n - 1, -1):
            if x[j] > x[k]:
                k = j
        out[i] = i - k
    return out


def aroon_state(df, n=25, level=70.0):
    h, low, _ = hlc(df)
    n = max(1, int(n))
    up, dn = 100 * (n - _age(h, n)) / n, 100 * (n - _age(-low, n)) / n
    return side((up >= level) & (dn <= 100 - level), (dn >= level) & (up <= 100 - level)),


def exhaustion(df, fast=21, slow=112, level=20.0):
    h, low, c = hlc(df)

    def place_(n, smooth):
        n = max(2, int(n))
        hi, lo = roll(h, n, "max"), roll(low, n, "min")
        return ema(np.where(np.isnan(hi), NAN, np.where(hi > lo, -100 * (hi - c) / np.where(hi > lo, hi - lo, 1), -50.0)), smooth)
    a, b = place_(fast, 7), place_(slow, 3)
    top, bottom = (a >= -level) & (b >= -level), (a <= level - 100) & (b <= level - 100)
    return side(np.r_[False, bottom[:-1] & ~bottom[1:]], np.r_[False, top[:-1] & ~top[1:]]),


def ladder(df, fast=23, slow=89):
    h, low, _ = hlc(df)
    a, b, x, y = ema(h, fast), ema(low, fast), ema(h, slow), ema(low, slow)
    return a, b, x, y, side((a > x) & (b > y), (a < x) & (b < y))


def cmi(df, n=30):
    h, low, c = hlc(df)
    n = max(2, int(n))
    return np.clip(100 * div(np.abs(c - back(c, n - 1)), roll(h, n, "max") - roll(low, n, "min")), 0, 100),


def ravi(df, fast=7, slow=65):
    c = col(df, "close")
    return 100 * div(np.abs(sma(c, fast) - sma(c, slow)), sma(c, slow)),


def chop_zone(df, n=30, ema_n=34):
    h, low, c = hlc(df)
    n = max(2, int(n))
    hi, lo, e = roll(h, n, "max"), roll(low, n, "min"), ema(c, ema_n)
    y = div((e - back(e)) * 25 * lo * 3, (h + low + c) * (hi - lo))
    return np.sign(y) * np.floor(np.degrees(np.arctan(np.abs(y))) + 0.5),


@njit(cache=True)
def _andean(o, c, k):
    bull, bear = np.empty(len(c)), np.empty(len(c))
    u, v, d, e = c[0], c[0] ** 2, c[0], c[0] ** 2
    for i in range(len(c)):
        x, y = c[i], c[i] ** 2
        u, v = max(x, o[i], u - k * (u - x)), max(y, o[i] ** 2, v - k * (v - y))
        d, e = min(x, o[i], d + k * (x - d)), min(y, o[i] ** 2, e + k * (y - e))
        a, b = e - d * d, v - u * u
        bull[i], bear[i] = np.sqrt(a if a > 1e-12 * y else 0.0), np.sqrt(b if b > 1e-12 * y else 0.0)  # under that, rounding of the squares
    return bull, bear


def andean(df, n=50, signal=9):
    a, b = (pct(df, x) for x in _andean(*col(df, "open", "close"), 2 / (max(1, int(n)) + 1)))
    return a, b, ema(np.maximum(a, b), signal)


def bb_trend(df, fast=20, slow=50, mult=2.0):
    c = col(df, "close")
    fast, slow = max(2, int(fast)), max(2, int(slow))
    a, b = roll(c, fast), roll(c, slow)
    s, t = mult * dev(c, fast, 0), mult * dev(c, slow, 0)
    return 100 * div(np.abs((a - s) - (b - t)) - np.abs((a + s) - (b + t)), a),


# ---------------------------------------------------------------- charts without time

@njit(cache=True)
def _renko(c, a, mult):
    line, s, count = np.full(len(c), np.nan), np.zeros(len(c)), np.zeros(len(c))
    hi = lo = brick = np.nan
    d = k = 0.0
    for i in range(len(c)):
        if np.isnan(a[i]):
            continue
        if np.isnan(hi):
            hi = lo = c[i]
            brick = mult * a[i]
        if brick > 1e-9 * c[i]:
            new = False
            while c[i] >= hi + brick:
                lo, hi, d, k, new = hi, hi + brick, 1.0, max(k, 0.0) + 1, True
            while not new and c[i] <= lo - brick:
                while c[i] <= lo - brick:
                    hi, lo, d, k = lo, lo - brick, -1.0, min(k, 0.0) - 1
                new = True
            if new:
                brick = mult * a[i]
        else:
            brick = mult * a[i]
        line[i], s[i], count[i] = (lo if d < 0 else hi), d, k
    return line, s, count


def renko(df, n=14, mult=1.0):
    return _renko(col(df, "close"), atr(df, n), float(mult))


@njit(cache=True)
def _grid(x, back_):
    """Boxes of size 1. A box against the move needs back_ boxes from the last one."""
    level, s, count = np.zeros(len(x)), np.zeros(len(x)), np.zeros(len(x))
    k = d = run = 0.0
    for i in range(len(x)):
        if x[i] >= k + (back_ if d < 0 else 1):
            new = np.floor(x[i])
            run = new - k - (back_ - 1 if d < 0 else 0) + (run if d > 0 else 0)
            k, d = new, 1.0
        elif x[i] <= k - (back_ if d > 0 else 1):
            new = np.ceil(x[i])
            run = new - k + (back_ - 1 if d > 0 else 0) + (run if d < 0 else 0)
            k, d = new, -1.0
        level[i], s[i], count[i] = k, d, run
    return level, s, count


def _boxes(df, size, back_):
    c = col(df, "close")
    step = np.log1p(max(float(size), 0.01) / 100)
    level, s, count = _grid(np.round(np.log(c / c[0]) / step, 9), back_)
    return c[0] * np.exp(level * step), s, count


def renko_pct(df, size=1.0):
    return _boxes(df, size, 2)


def range_bar(df, size=1.0):
    return _boxes(df, size, 1)


@njit(cache=True)
def _pnf(x, back_):
    level, s, count = np.zeros(len(x)), np.zeros(len(x)), np.zeros(len(x))
    k = d = run = 0.0
    for i in range(len(x)):
        up, dn = np.floor(x[i]), np.ceil(x[i])
        if d >= 0 and up >= k + 1:
            run, k, d = run + up - k, up, 1.0
        elif d <= 0 and dn <= k - 1:
            run, k, d = run + dn - k, dn, -1.0
        elif d > 0 and dn <= k - back_:
            run, k, d = dn - k, dn, -1.0
        elif d < 0 and up >= k + back_:
            run, k, d = up - k, up, 1.0
        level[i], s[i], count[i] = k, d, run
    return level, s, count


def pnf(df, size=0.5, reversal=3):
    c = col(df, "close")
    step = np.log1p(max(float(size), 0.01) / 100)
    level, s, count = _pnf(np.round(np.log(c / c[0]) / step, 9), max(1, int(reversal)))
    return c[0] * np.exp(level * step), s, count


@njit(cache=True)
def _kagi(c, k):
    line, yang, way = np.empty(len(c)), np.zeros(len(c)), np.zeros(len(c))
    end, d, y, top, bot = c[0], 0.0, 0.0, np.nan, np.nan
    for i in range(len(c)):
        if d >= 0 and c[i] <= end * (1 - k):
            if d > 0:
                top = end
            d, end = -1.0, c[i]
        elif d <= 0 and c[i] >= end * (1 + k):
            if d < 0:
                bot = end
            d, end = 1.0, c[i]
        elif (d > 0 and c[i] > end) or (d < 0 and c[i] < end):
            end = c[i]
        if d > 0 and end > top:
            y = 1.0
        elif d < 0 and end < bot:
            y = -1.0
        line[i], yang[i], way[i] = end, y, d
    return line, yang, way


def kagi(df, reversal=1.0):
    return _kagi(col(df, "close"), min(max(reversal, 0.01), 90.0) / 100)


@njit(cache=True)
def _break(c, n):
    line, s, count = np.empty(len(c)), np.zeros(len(c)), np.zeros(len(c))
    a, b = np.empty(len(c) + 1), np.empty(len(c) + 1)  # open and close of each line
    m, k = 0, 0.0
    for i in range(len(c)):
        if m == 0:
            if c[i] != c[0]:
                a[0], b[0], m = c[0], c[i], 1
                k = 1.0 if c[i] > c[0] else -1.0
        else:
            hi, lo = -np.inf, np.inf
            for j in range(max(0, m - n), m):
                hi, lo = max(hi, a[j], b[j]), min(lo, a[j], b[j])
            up = b[m - 1] > a[m - 1]
            if c[i] > hi:
                a[m], b[m] = (b[m - 1] if up else a[m - 1]), c[i]
                m, k = m + 1, max(k, 0.0) + 1
            elif c[i] < lo:
                a[m], b[m] = (a[m - 1] if up else b[m - 1]), c[i]
                m, k = m + 1, min(k, 0.0) - 1
        line[i], s[i], count[i] = (b[m - 1] if m else c[0]), np.sign(k), k
    return line, s, count


def line_break(df, n=3):
    return _break(col(df, "close"), max(1, int(n)))


@njit(cache=True)
def _ha(o, h, low, c):
    a, b = np.full(len(c), np.nan), np.full(len(c), np.nan)
    for i in range(len(c)):
        if np.isnan(o[i]) or np.isnan(c[i]):
            continue
        b[i] = (o[i] + h[i] + low[i] + c[i]) / 4
        a[i] = (a[i - 1] + b[i - 1]) / 2 if i and not np.isnan(a[i - 1]) else (o[i] + c[i]) / 2
    return a, b


def ha_run(df):
    a, b = _ha(*col(df, "open", "high", "low", "close"))
    s = np.sign(b - a)
    k = np.arange(len(s))
    start = np.maximum.accumulate(np.where(np.r_[True, s[1:] != s[:-1]], k, 0))
    return s * (k - start + 1.0),


def ha_doji(df, share=10.0):
    o, h, low, c = col(df, "open", "high", "low", "close")
    a, b = _ha(o, h, low, c)
    size = np.maximum(np.maximum(h, a), b) - np.minimum(np.minimum(low, a), b)
    return ((size > 0) & (100 * np.abs(b - a) <= share * size)).astype("float64"),


# ---------------------------------------------------------------- risk

@njit(cache=True)
def _falls(c, n):
    """In each window of n closes, falls in % from the highest close seen since the window started: worst, mean, root mean square."""
    worst, mean, rms = np.full(len(c), np.nan), np.full(len(c), np.nan), np.full(len(c), np.nan)
    for i in range(n - 1, len(c)):
        top = big = total = sq = 0.0
        for j in range(i - n + 1, i + 1):
            top = max(top, c[j])
            d = 100 * (1 - c[j] / top)
            big, total, sq = max(big, d), total + d, sq + d * d
        worst[i], mean[i], rms[i] = big, total / n, np.sqrt(sq / n)
    return worst, mean, rms


def falls(df, n):
    return _falls(col(df, "close"), max(2, int(n)))


def gain(df, n):
    c = col(df, "close")
    return c / back(c, max(2, int(n)) - 1)


def upi(df, n=100):
    return div(100 * (gain(df, n) - 1), falls(df, n)[2]),


def calmar(df, n=250, year=252):
    g = np.exp(np.clip(np.log(gain(df, n)) * year / (max(2, int(n)) - 1), -20, 20))
    return div(100 * (g - 1), falls(df, n)[0]),


def gain_pain(df, n=100):
    r, n = ret(df), max(2, int(n))
    r = np.expm1(r)
    return div(roll(r, n, "sum"), roll(np.where(np.isnan(r), NAN, np.maximum(-r, 0)), n, "sum")),


@njit(cache=True)
def _tails(x, n, k):
    """Mean of the k lowest and of the k highest of the last n values. x[0] is missing."""
    lo, hi = np.full(len(x), np.nan), np.full(len(x), np.nan)
    b = np.empty(n + 1)
    m = 0
    for i in range(1, len(x)):
        if m == n:
            j = np.searchsorted(b[:m], x[i - n])
            b[j:m - 1] = b[j + 1:m].copy()
            m -= 1
        j = np.searchsorted(b[:m], x[i])
        b[j + 1:m + 1] = b[j:m].copy()
        b[j] = x[i]
        m += 1
        if m == n:
            lo[i], hi[i] = b[:k].mean(), b[n - k:n].mean()
    return lo, hi


def _level(x):
    return min(max(float(x), 50.0), 99.9)


def _tail(df, n, level):
    n = max(5, int(n))
    return _tails(ret(df), n, min(n, max(1, int(n * (100 - _level(level)) / 100 + 1e-9))))


def hist_var(df, n=250, level=95.0):
    return -100 * roll(ret(df), max(5, int(n)), "quantile", q=1 - _level(level) / 100),


def cvar(df, n=250, level=95.0):
    return -100 * _tail(df, n, level)[0],


def rachev(df, n=250, level=95.0):
    lo, hi = _tail(df, n, level)
    return div(hi, np.where(lo < 0, -lo, NAN)),


def tail_ratio(df, n=250):
    r, n = ret(df), max(5, int(n))
    return div(np.abs(roll(r, n, "quantile", q=0.95)), np.abs(roll(r, n, "quantile", q=0.05))),


def kelly(df, n=100):
    r, n = np.expm1(ret(df)), max(2, int(n))
    ok = ~np.isnan(r)
    win, loss = known(ok, r > 0), known(ok, r < 0)
    a, b = np.round(roll(win, n, "sum")), np.round(roll(loss, n, "sum"))
    up, dn = div(roll(known(ok, np.maximum(r, 0)), n, "sum"), a), div(roll(known(ok, np.maximum(-r, 0)), n, "sum"), b)
    p = div(a, a + b)
    return 100 * (p - (1 - p) * div(dn, up)),


def underwater(df, n=250):
    return _age(col(df, "close"), max(1, int(n) - 1)),


def max_dd(df, n=100):
    return falls(df, n)[0],


def pain(df, n=100):
    return falls(df, n)[1],


@njit(cache=True)
def _psr(r, n):
    out = np.full(len(r), np.nan)
    for i in range(n, len(r)):
        w = r[i - n + 1:i + 1]
        mu = w.mean()
        a = b = d = 0.0
        for x in w:
            e = x - mu
            a, b, d = a + e * e, b + e ** 3, d + e ** 4
        a /= n
        if a < 1e-20:
            continue
        g3, g4 = b / n / a ** 1.5, d / n / a ** 2
        sr = mu / np.sqrt(a * n / (n - 1))
        v = 1 - g3 * sr + (g4 - 1) / 4 * sr * sr
        if v > 0:
            out[i] = 50 * (1 + erf(sr * np.sqrt((n - 1) / v) / np.sqrt(2)))
    return out


def psr(df, n=100):
    return _psr(ret(df), max(5, int(n))),


def k_ratio(df, n=100):
    n = max(5, int(n))
    slope, _, err = _reg(np.log(col(df, "close")), n)
    return div(slope, err * n),


# ---------------------------------------------------------------- texts shared by the formulas

NOTE = "Notations : o, h, l, c = ouverture, haut, bas, clôture, x[-k] = valeur k barres plus tôt, la première barre porte le numéro 0. "
FULL = " NaN tant qu'une valeur nécessaire manque ou qu'une fenêtre n'est pas pleine."
ZERO = " NaN si le diviseur est nul."
R = "r = ln(c / c[-1]) dès la barre 1. "
RS = "r = c / c[-1] - 1 dès la barre 1. "
W = "W(x, n), moyenne de Wilder : première valeur = moyenne simple des n premières valeurs connues de x, placée sur la n-ième, puis W = (W[-1] * (n - 1) + x) / n. "
TR = "TR = max(h, c[-1]) - min(l, c[-1]) dès la barre 1. "
ATR = TR + W + "ATR(n) = W(TR, n), donc connu dès la barre n. "
EMA = ("EMA(x, n) : première valeur = moyenne simple des n premières valeurs connues de x, placée sur la n-ième, puis EMA = EMA[-1] + 2 / (n + 1) * (x - EMA[-1]), "
       "avec n d'au moins 2. ")
STD = "écart-type de population (ddof 0)"
HV = R + "v = 100 * écart-type (ddof 1) des n derniers r. "
BELOW = "100 * (nombre des window valeurs précédentes, barre actuelle exclue, strictement inférieures à la valeur actuelle) / window (un écart relatif sous 1e-9 compte comme une égalité)"
PIV = ("Sommet confirmé à la barre i si h[i-n] est égal au plus haut des 2n+1 barres i-2n à i (égalités admises), sa valeur est h[i-n]. "
       "Creux confirmé de même avec l[i-n] égal au plus bas. Un sommet plat (plusieurs barres au même plus haut) confirme donc un pivot pour chacune de ces barres, "
       "l'un après l'autre et à la même valeur, un creux plat aussi. ")
FLIP = ("Deux lignes A (sous le prix) et B (au-dessus), side vaut 1 au départ. Première barre où bas et haut sont connus : A = bas, B = haut. Ensuite, dans cet ordre : "
        "1) avec A et B de la barre précédente, si x > B side = 1, sinon si x < A side = -1, sinon inchangé. "
        "2) si z > A alors A = max(A, bas), sinon A = bas. 3) si z < B alors B = min(B, haut), sinon B = haut. line = A si side vaut 1, B sinon. Avant la première barre, line NaN et side 0. ")
GRID = "g = ln(1 + size / 100), size d'au moins 0.01. x = ln(c / première clôture du fichier) / g, arrondi à 9 décimales. Départ : k = 0, side = 0, count = 0. "
SIDE0 = " side vaut 0 tant que les données manquent."
FALL = "Fenêtre des n dernières clôtures, barre actuelle comprise. Pour chaque barre j de la fenêtre, d_j = 100 * (1 - c_j / plus haute clôture entre le début de la fenêtre et j). "
REG = "Régression des moindres carrés de y sur t = 0, 1, ..., n-1 (t = n-1 pour la barre actuelle), sur les n dernières barres. "

V, T, C, L, B, X, P = "Volatility Indicators", "Trend", "Channels", "Levels", "Bar Structure", "Statistic Functions", "Price Transform"
STRENGTH, SIGNED, MOMENT = ("strength",), ("signed",), ("moment",)


def e(name, label, group, params, outputs, overlay, compute, what, read, formula, words="", stance=None, off_price=(), bounds=None):
    return Entry(name, label, group, params, outputs, overlay, compute, what, read, NOTE + formula, words, stance, off_price, bounds)


def renamed(fn, **names):
    """The public parameter 'days' would hide the helper of the same name."""
    def f(df, **p):
        return fn(df, **{names.get(k, k): v for k, v in p.items()})
    return f


LIST: list[Entry] = [
    # volatility
    e("WVF", "Williams VIX Fix", V, {"n": 22}, ("wvf",), False, wvf,
      "Mesure la peur en comparant le bas du jour à la plus haute clôture récente.", "Un pic signale une panique, souvent proche d'un creux.",
      "H = plus haute clôture des n dernières barres, actuelle comprise. wvf = 100 * (H - l) / H." + FULL,
      "vix fix, williams vix fix, vix synthétique, indice de peur, cm williams vix fix, larry williams vix", STRENGTH),
    e("WVFSIGNAL", "Williams VIX Fix Panic Signal", V, {"n": 22, "bands": 20, "mult": 2.0, "lookback": 50}, ("hit",), False, wvf_signal,
      "Repère les barres où le VIX Fix de Williams atteint un niveau de panique.", "1 pendant un pic de peur, 0 le reste du temps.",
      "w = 100 * (H - l) / H avec H = plus haute clôture des n dernières barres. U = moyenne simple des bands dernières w + mult * " + STD
      + " des mêmes w. M = 0.85 * plus haute w des lookback dernières barres. Fenêtres avec la barre actuelle. hit = 1 si w > 0 et (w >= U ou w >= "
      "M), sinon 0. Si les bands valeurs de w sont égales, U est exactement cette valeur. "
      "Un écart de 1e-9 fois le seuil au plus compte comme une égalité." + FULL,
      "vix fix signal, panique, capitulation, market bottom, signal de creux"),
    e("HISTVOL", "Historical Volatility, Annualised %", V, {"n": 20, "year": 252}, ("vol",), False, hist_vol,
      "Volatilité des rendements ramenée à une année.", "Plus la valeur monte, plus les mouvements sont amples.",
      HV + "vol = v * racine(year). year = nombre de barres dans une année, 252 par défaut quel que soit l'intervalle." + FULL,
      "historical volatility, hv, volatilité historique, volatilité annualisée, volatilité réalisée annualisée", STRENGTH, bounds=(0, None)),
    e("HVPERCENTILE", "Historical Volatility Percentile", V, {"n": 20, "window": 252}, ("percentile",), False, hv_percentile,
      "Part des valeurs passées de la volatilité qui étaient plus basses qu'aujourd'hui.", "Près de 100 la volatilité est rare par sa force, près de 0 par son calme.",
      HV + "percentile = " + BELOW + ", appliqué à v." + FULL,
      "hv percentile, iv percentile, percentile de volatilité, volatility percentile, volatility switch", STRENGTH, bounds=(0, 100)),
    e("HVRANK", "Historical Volatility Rank", V, {"n": 20, "window": 252}, ("rank",), False, hv_rank,
      "Place de la volatilité entre son plus bas et son plus haut récents.", "0 au plus bas de la période, 100 au plus haut.",
      HV + "m et M = plus basse et plus haute v des window dernières barres, actuelle comprise. rank = 100 * (v - m) / (M - m)." + FULL + ZERO,
      "hv rank, iv rank, ivr, rang de volatilité, volatility rank", STRENGTH, bounds=(0, 100)),
    e("SCHWAGERVR", "Schwager Volatility Ratio", V, {"n": 14}, ("ratio",), False, schwager,
      "Compare l'amplitude de la barre à celle de toute la période précédente.", "Au-dessus de 0.5, la barre est exceptionnellement large.",
      TR + "H = max(plus haut h des barres i-n à i-1, c[i-n-1]), B = min(plus bas l des barres i-n à i-1, c[i-n-1]). ratio = TR / (H - B). "
      "Version de Jack Schwager, la barre actuelle est exclue du diviseur." + FULL + ZERO,
      "volatility ratio, schwager, ratio de volatilité, wide ranging day", STRENGTH, bounds=(0, None)),
    e("HODGESTOMPKINS", "Hodges-Tompkins Volatility %", V, {"n": 60, "step": 5}, ("vol",), False, hodges,
      "Volatilité tirée de rendements qui se chevauchent, corrigée du biais que cela crée.", "Se lit comme une volatilité par barre, plus stable que la version simple.",
      "s = step (au moins 1), n au moins 2 * s. y = ln(c / c[-s]). V = variance de population (ddof 0) des n dernières y. m = 1 / (1 - s / n + (s * s - 1) / (3 * n * n)). "
      "vol = 100 * racine(V * m / s)." + FULL,
      "hodges tompkins, volatilité non biaisée, overlapping returns", STRENGTH, bounds=(0, None)),
    e("GARCH", "GARCH(1,1) Volatility %, Fixed Parameters", V, {"n": 100, "alpha": 0.08, "beta": 0.9}, ("vol",), False, garch,
      "Prévision de la volatilité de la prochaine barre par un modèle GARCH à réglages fixes.", "Monte vite après un choc puis revient lentement vers la normale.",
      R + "U = moyenne des n derniers r*r. Première barre où U est connue (barre n) : V = U. Ensuite V = (1 - alpha - beta) * U + alpha * r*r + beta * V[-1], avec U et r de la barre actuelle. "
      "vol = 100 * racine(V). Si alpha + beta dépasse 0.999, les deux sont multipliés par 0.999 / (alpha + beta)." + FULL,
      "garch, garch 1 1, volatilité conditionnelle, prévision de volatilité, arch", STRENGTH, bounds=(0, None)),
    e("GJRGARCH", "GJR-GARCH Volatility %, Fixed Parameters", V, {"n": 100, "alpha": 0.03, "gamma": 0.09, "beta": 0.9}, ("vol",), False, gjr,
      "Prévision de volatilité où les baisses pèsent plus que les hausses.", "Monte davantage après une chute qu'après une hausse de même taille.",
      R + "U = moyenne des n derniers r*r. Première barre où U est connue (barre n) : V = U. Ensuite V = (1 - alpha - gamma / 2 - beta) * U + (alpha + gamma * I) * r*r + beta * V[-1], "
      "I = 1 si r < 0 sinon 0. vol = 100 * racine(V). Si T = alpha + gamma / 2 + beta dépasse 0.999, les trois sont multipliés par 0.999 / T." + FULL,
      "gjr, gjr garch, tgarch, garch asymétrique, effet de levier", STRENGTH, bounds=(0, None)),
    e("BIPOWER", "Bipower Variation Volatility %", V, {"n": 20}, ("vol",), False, bipower,
      "Volatilité peu sensible aux sauts isolés.", "Si elle reste basse quand la volatilité simple monte, le mouvement vient d'un saut.",
      R + "vol = 100 * racine(pi / 2 * moyenne des n derniers produits abs(r) * abs(r[-1]))." + FULL,
      "bipower variation, variation bipuissance, barndorff-nielsen, volatilité robuste aux sauts", STRENGTH, bounds=(0, None)),
    e("JUMPSHARE", "Share of the Variance Made by Jumps %", V, {"n": 50}, ("share",), False, jump_share,
      "Part de la variance récente due à des sauts plutôt qu'à un mouvement continu.", "Proche de 0 le marché glisse, plus haut il avance par à-coups.",
      R + "n au moins 3. RV = somme des n derniers r*r. BV = pi / 2 * n / (n - 1) * somme des n - 1 derniers produits abs(r) * abs(r[-1]). "
      "share = 100 * (1 - BV / RV), borné entre 0 et 100." + FULL + ZERO,
      "jump share, jump variation, part des sauts, relative jump", STRENGTH, bounds=(0, 100)),
    e("SEMIVOL", "Realised Semivolatility, Up and Down %", V, {"n": 20}, ("up", "down"), False, semi_vol,
      "Sépare la volatilité des hausses de celle des baisses.", "up au-dessus de down, les grands mouvements vont vers le haut.",
      R + "up = 100 * racine(moyenne sur n barres de max(r, 0) au carré). down = 100 * racine(moyenne sur n barres de max(-r, 0) au carré). On divise toujours par n." + FULL,
      "semivolatility, semi variance, semi-deviation, semi-écart-type, downside deviation, upside volatility, volatilité baissière", ("pair", 0, 1), bounds=(0, None)),
    e("NIGHTVOL", "Day Against Overnight Volatility %", V, {"n": 200}, ("day", "night"), False, night_vol,
      "Compare l'agitation pendant la séance de New York et en dehors.", "day bien au-dessus de night, l'activité se concentre dans la séance.",
      R + "Une barre est de jour si son horodatage de début, en heure de New York (heure d'été comprise), est >= 9:30 et < 16:00, sinon elle est de nuit. "
      "day = 100 * racine(somme des r*r des barres de jour / nombre de barres de jour) sur les n dernières barres, night de même avec les barres de nuit. "
      "La fenêtre doit contenir n valeurs de r connues. NaN si la fenêtre n'a aucune barre du type voulu.",
      "overnight volatility, intraday volatility, volatilité de nuit, volatilité intraday, séance", STRENGTH, bounds=(0, None)),
    e("VOLOFVOL", "Volatility of Volatility %", V, {"n": 20, "window": 50}, ("vov",), False, vol_of_vol,
      "Mesure à quel point la volatilité elle-même change.", "Haute, le régime de marché est instable.",
      HV + "vov = 100 * écart-type (ddof 1) des window dernières v / moyenne des mêmes v." + FULL + ZERO,
      "vol of vol, vvix, volatilité de la volatilité, vov", STRENGTH, bounds=(0, None)),
    e("TRZ", "True Range Z-Score", V, {"n": 50}, ("z",), False, tr_z,
      "Écart de l'amplitude de la barre à son habitude, en écarts-types.", "Au-dessus de 2, la barre est anormalement large.",
      TR + "z = (TR - moyenne des n derniers TR) / écart-type (ddof 1) des n derniers TR, barre actuelle comprise." + FULL + ZERO,
      "true range z-score, atr z score, amplitude normalisée", STRENGTH),
    e("TRRANK", "True Range Percentile", V, {"n": 100}, ("percentile",), False, tr_rank,
      "Part des barres récentes moins larges que celle-ci.", "Près de 100 la barre est l'une des plus larges, près de 0 l'une des plus étroites.",
      TR + "percentile = 100 * (nombre des n valeurs TR précédentes, barre actuelle exclue, strictement inférieures au TR actuel) / n (un écart relatif sous 1e-9 compte comme une égalité)." + FULL,
      "true range percentile, percentile d'amplitude, range percentile", STRENGTH, bounds=(0, 100)),
    e("WIDEBAR", "Wide Range Bar", B, {"n": 14, "mult": 2.0}, ("side",), False, wide_bar,
      "Repère une barre bien plus large que d'habitude.", "1 si elle clôture en hausse, -1 en baisse, 0 si la barre est ordinaire.",
      ATR + "La barre est large si TR > mult * ATR[-1]. side = 1 si large et c > o, -1 si large et c < o, sinon 0 (aussi quand une donnée manque).",
      "wide range bar, wrb, wide range candle, grande bougie, barre large, elephant bar", MOMENT, bounds=(-1, 1)),
    e("RANGESHRINK", "Bars of Shrinking Range in a Row", B, {}, ("count",), False, shrink,
      "Nombre de barres d'affilée plus étroites que la précédente.", "Plus le compte monte, plus le marché se comprime.",
      "a = h - l. count = 0 à la barre 0. Si a < a[-1] strictement, count = count[-1] + 1, sinon 0.",
      "range contraction, contraction, compression, vcp, barres de plus en plus petites", STRENGTH, bounds=(0, None)),
    e("NRINSIDE", "Inside Bar and Narrowest Range (ID/NR4)", B, {"n": 4}, ("hit",), False, narrow_inside,
      "Barre contenue dans la précédente et la plus étroite des dernières.", "1 annonce un marché comprimé, sans dire de quel côté il partira.",
      "a = h - l. m = plus petit a des n - 1 barres précédentes. hit = 1 si a < m et h < h[-1] et l > l[-1], tout strict, sinon 0. NaN tant que m est inconnu. n = 4 donne ID/NR4, "
      "n = 7 donne ID/NR7.",
      "id/nr4, idnr4, idnr7, nr4 inside, nr7 inside bar, crabel, toby crabel"),
    e("KELTNERWIDTH", "Keltner Channel Width %", V, {"n": 20, "mult": 2.0}, ("width",), False, keltner_width,
      "Largeur du canal de Keltner en pourcentage de sa ligne centrale.", "Un canal étroit indique un marché calme, un canal large un marché agité.",
      ATR + EMA + "width = 100 * 2 * mult * ATR(n) / EMA(c, n)." + FULL,
      "keltner width, largeur keltner, kcw", STRENGTH, bounds=(0, None)),
    e("VOLCONE", "Position in the Volatility Cone", V, {"window": 250}, ("position",), False, cone,
      "Place de la volatilité actuelle dans son cône historique, sur quatre horizons.", "Près de 100 la volatilité est haute sur tous les horizons, près de 0 basse sur tous.",
      R + "Pour k = 10, 20, 40 et 80 : v = écart-type (ddof 1) des k derniers r, p = 100 * (v - plus basse v) / (plus haute v - plus basse v) sur les window dernières v, actuelle comprise. "
      "position = moyenne simple des quatre p." + FULL + ZERO,
      "volatility cone, cône de volatilité, vol cone", STRENGTH, bounds=(0, 100)),
    e("RANGEPCT", "Range of the Bar %", V, {}, ("range",), False, range_pct,
      "Taille de la barre en pourcentage du prix.", "Plus la valeur est haute, plus la barre est large.",
      "range = 100 * (h - l) / c.", "bar range, high low range, amplitude, taille de la bougie, normalized range", STRENGTH, bounds=(0, None)),
    e("ADRTARGET", "Levels Left by the Average Day Range", L, {"days": 5}, ("upper", "lower"), True, renamed(adr_left, days="days_"),
      "Niveaux où la journée aurait parcouru son amplitude habituelle.", "upper part du plus bas du jour, lower du plus haut du jour.",
      "Journées de 00:00 à 24:00 UTC, seules celles présentes dans le fichier comptent. A = moyenne de (plus haut - plus bas) des days journées terminées précédentes. "
      "upper = plus bas de la journée en cours jusqu'à cette barre + A. lower = plus haut de la journée en cours jusqu'à cette barre - A. NaN s'il manque des journées.",
      "average daily range left, adr target, adr restant, amplitude restante, objectif adr"),
    e("EXPMOVE", "Expected Move of the Day from Realised Volatility", L, {"days": 20, "mult": 1.0}, ("upper", "lower"), True, renamed(expected_move, days="days_"),
      "Zone que la journée devrait couvrir d'après la volatilité des jours passés.", "Un prix hors de la zone a fait plus que son mouvement habituel.",
      "Journées de 00:00 à 24:00 UTC, seules celles présentes dans le fichier comptent. q = ln(clôture du jour / clôture du jour précédent). s = écart-type (ddof 1) des days derniers q de "
      "journées terminées. O = ouverture de la première barre du jour. upper = O * (1 + mult * s), lower = O * (1 - mult * s). NaN s'il manque des journées.",
      "expected move, mouvement attendu, implied move, sigma levels, 1 sd move", ("breakout", 0, 1)),
    e("THERMOMETER", "Elder Market Thermometer", V, {"n": 22}, ("heat", "average"), False, thermometer,
      "Mesure de combien la barre dépasse la précédente.", "heat bien au-dessus de sa moyenne signale un marché surchauffé.",
      EMA + "heat = 100 * max(h - h[-1], l[-1] - l, 0) / c, dès la barre 1. average = EMA(heat, n). Alexander Elder donne la mesure en prix, elle est ici en pourcentage de la clôture.",
      "elder thermometer, thermomètre, market thermometer, température du marché", STRENGTH, bounds=(0, None)),
    e("VOLREGIME", "Volatility Regime", V, {"n": 20, "window": 252, "low": 25.0, "high": 75.0}, ("state",), False, vol_regime,
      "Classe le marché en calme, normal ou agité.", "0 calme, 1 normal, 2 agité.",
      HV + "p = " + BELOW + ", appliqué à v. state = 2 si p > high, 0 si p < low, sinon 1." + FULL,
      "volatility regime, régime de volatilité, marché calme, marché agité", STRENGTH, bounds=(0, 2)),
    e("VOLBREAK", "Volatility Breakout State", T, {"n": 14, "mult": 1.0}, ("side",), False, vol_break,
      "Direction du dernier mouvement d'une barre supérieur à la volatilité normale.", "1 après une poussée à la hausse, -1 après une poussée à la baisse.",
      ATR + "side passe à 1 si c > c[-1] + mult * ATR[-1], à -1 si c < c[-1] - mult * ATR[-1], sinon garde sa valeur. 0 avant le premier signal.",
      "volatility breakout, volatility system, cassure de volatilité, open range volatility", SIGNED, bounds=(-1, 1)),
    e("ATRCHANNEL", "ATR Channel Breakout System", T, {"n": 50, "atr": 20, "mult": 2.0}, ("side",), False, renamed(atr_channel, atr="atr_n"),
      "Tendance ouverte par une sortie du canal ATR et fermée au retour à la moyenne.", "1 en tendance haussière, -1 baissière, 0 sans tendance.",
      ATR + "M = moyenne simple des n dernières clôtures (n au moins 2), D = mult * ATR(atr). side part de 0. À chaque barre où M et D sont connus : 1) si side = 1 et c < M, "
      "ou side = -1 et c > M, side = 0. "
      "2) si c > M + D side = 1, sinon si c < M - D side = -1. side vaut 0 avant. Un écart de 1e-9 * M au plus compte comme une égalité.",
      "atr channel breakout, cassure de canal atr, système des tortues, atr breakout", SIGNED, bounds=(-1, 1)),
    e("IQR", "Interquartile Range of Returns %", X, {"n": 50}, ("iqr",), False, iqr,
      "Largeur de la moitié centrale des rendements, sans les extrêmes.", "Hausse quand les barres ordinaires s'agrandissent, pas seulement quelques-unes.",
      R + "iqr = 100 * (quantile 75% - quantile 25%) des n derniers r. Quantiles à interpolation linéaire, position q * (n - 1) dans la liste triée." + FULL,
      "interquartile range, écart interquartile, iqr, dispersion robuste", STRENGTH, bounds=(0, None)),
    e("ABDIRANALDO", "Abdi-Ranaldo Spread %", V, {"n": 21}, ("spread",), False, abdi,
      "Estime l'écart entre achat et vente à partir des clôtures, hauts et bas.", "Plus il est haut, plus il coûte cher d'entrer et de sortir.",
      "m = (ln h + ln l) / 2, k = ln c. q = 4 * (k[-1] - m[-1]) * (k[-1] - m) dès la barre 1. spread = 100 * racine(max(0, moyenne des n derniers q)). "
      "Version corrigée sur la période : la moyenne est prise avant de couper à zéro." + FULL,
      "abdi ranaldo, bid ask spread, écart achat vente, fourchette, chl estimator, liquidité", STRENGTH, bounds=(0, None)),
    e("KAUFMANVOL", "Kaufman Path Volatility %", V, {"n": 20}, ("path",), False, path,
      "Distance totale parcourue par les clôtures.", "Haute, le prix bouge beaucoup, même s'il ne va nulle part.",
      "path = 100 * somme des n derniers abs(c - c[-1]) / c." + FULL,
      "kaufman volatility, path length, longueur du chemin, bruit, noise", STRENGTH, bounds=(0, None)),
    e("AVGBODY", "Average Candle Body %", B, {"n": 14}, ("body",), False, avg_body,
      "Taille moyenne du corps des bougies.", "Des corps qui grandissent indiquent des barres plus décidées.",
      "body = moyenne des n derniers 100 * abs(c - o) / c." + FULL,
      "average body, corps moyen, taille moyenne des bougies, body size", STRENGTH, bounds=(0, None)),
    e("WICKSHARE", "Share of the Range Made of Wicks %", B, {"n": 14}, ("share",), False, wick_share,
      "Part des mèches dans l'amplitude des dernières bougies.", "Haute, le marché hésite et revient souvent sur ses pas.",
      "share = 100 * (1 - somme des n derniers abs(c - o) / somme des n derniers (h - l)), borné entre 0 et 100." + FULL + ZERO,
      "wick share, part des mèches, shadow ratio, noise ratio", STRENGTH, bounds=(0, 100)),
    e("ATRSLOPE", "ATR Slope %", V, {"n": 14, "lag": 5}, ("slope",), False, atr_slope,
      "Variation récente de l'amplitude moyenne des barres.", "Au-dessus de 0 la volatilité augmente, en dessous elle se calme.",
      ATR + "slope = 100 * (ATR(n) / ATR(n)[-lag] - 1)." + FULL + ZERO,
      "atr slope, pente atr, atr roc, atr rising, atr en hausse", STRENGTH),
    e("ATRRATIO", "Fast ATR over Slow ATR", V, {"fast": 7, "slow": 28}, ("ratio",), False, atr_ratio,
      "Compare l'amplitude récente à l'amplitude de fond.", "Au-dessus de 1 la volatilité s'étend, en dessous elle se contracte.",
      ATR + "ratio = ATR(fast) / ATR(slow)." + FULL + ZERO,
      "atr ratio, ratio atr, atr court long, volatility expansion", STRENGTH, bounds=(0, None)),
    e("VOLCLUSTER", "Volatility Clustering", X, {"n": 100}, ("corr",), False, clustering,
      "Mesure si un grand mouvement en appelle un autre.", "Au-dessus de 0, l'agitation d'une barre se prolonge sur la suivante.",
      R + "corr = corrélation de Pearson entre r*r et r[-1]*r[-1] sur les n derniers couples, n au moins 5." + FULL + ZERO,
      "volatility clustering, arch effect, effet arch, grappes de volatilité, autocorrelation of squared returns", STRENGTH, bounds=(-1, 1)),
    e("DAMIANI", "Damiani Volatmeter", V, {"fast": 13, "slow": 40, "level": 1.4}, ("vol", "threshold"), False, damiani,
      "Dit si le marché bouge assez pour être suivi.", "vol au-dessus de threshold, le marché est actif, en dessous il dort.",
      ATR + "vol = ATR(fast) / ATR(slow) + 0.5 * (vol[-1] - vol[-3]), une valeur passée absente compte pour 0. "
      "threshold = level - (" + STD + " des 20 dernières clôtures) / (même écart-type sur 100 clôtures)." + FULL + ZERO,
      "damiani, volatmeter, damiani volatmeter, filtre de volatilité", STRENGTH),
    e("WADDAH", "Waddah Attar Explosion", V, {"fast": 20, "slow": 40, "power": 150.0}, ("up", "down", "explosion", "dead"), False, waddah,
      "Compare la force de la poussée à la largeur des bandes et à une zone morte.", "La poussée compte quand up ou down dépasse explosion et dead.",
      ATR + EMA + "m = EMA(c, fast) - EMA(c, slow). t = 100 * power * (m - m[-1]) / c. up = max(t, 0), down = max(-t, 0). "
      "explosion = 100 * 4 * " + STD + " des 20 dernières clôtures / c. dead = 100 * 3.7 * ATR(100) / c. Mesures ramenées en pourcentage de la clôture." + FULL,
      "waddah attar explosion, wae, explosion", ("pair", 0, 1), bounds=(0, None)),
    e("SQUEEZEPRO", "Squeeze Level in Three Steps", V, {"n": 20}, ("level",), False, squeeze_pro,
      "Compte combien de canaux de Keltner contiennent les bandes de Bollinger.", "0 sans compression, 3 au plus fort de la compression.",
      TR + "S = 2 * " + STD + " des n dernières clôtures. A = moyenne simple des n derniers TR. level = nombre de conditions vraies parmi S < A, S < 1.5 * A, S < 2 * A (strict, "
      "un écart de 1e-9 fois le second terme au plus compte comme une égalité)." + FULL,
      "squeeze pro, ttm squeeze pro, compression, bollinger keltner", STRENGTH, bounds=(0, 3)),
    e("VOLTARGET", "Volatility Targeting Exposure", V, {"n": 20, "target": 10.0, "cap": 3.0, "year": 252}, ("exposure",), False, vol_target,
      "Exposition qui ramènerait la volatilité à un niveau choisi.", "2 veut dire deux fois la taille normale, 0.5 la moitié.",
      HV + "exposure = min(cap, target / (v * racine(year))). target en pourcentage annuel, year = nombre de barres par an." + FULL + ZERO,
      "volatility targeting, vol target, taille de position, position sizing, ciblage de volatilité", STRENGTH, bounds=(0, None)),

    # trailing stops
    e("VOLSTOP", "Wilder Volatility Stop", T, {"n": 7, "mult": 3.0}, ("line", "side"), True, vol_stop,
      "Stop placé à une distance de volatilité de la meilleure clôture depuis l'entrée.", "side change quand la clôture passe la ligne de la barre précédente.",
      ATR + "D = mult * ATR(n). Première barre où D est connu : side = 1, S = c. Ensuite : si side = 1 et c < line[-1], ou side = -1 et c > line[-1], side s'inverse et S = c, "
      "sinon S = max(S, c) quand side = 1, min(S, c) quand side = -1. line = S - side * D, avec D de la barre actuelle. La ligne peut reculer si l'ATR grandit, comme chez Wilder." + SIDE0,
      "volatility stop, vstop, wilder volatility system, stop de volatilité, arc, sic", ("level",), ("side",)),
    e("CHANDELIER", "Chandelier Exit with Reversal", T, {"n": 22, "mult": 3.0}, ("line", "side"), True, chandelier,
      "Stop suspendu sous le plus haut récent, qui change de côté quand il est touché.", "Ligne sous le prix en hausse, au-dessus en baisse.",
      ATR + "bas = plus haut h des n dernières barres - mult * ATR(n). haut = plus bas l des n dernières barres + mult * ATR(n). x = c, z = c[-1]. " + FLIP,
      "chandelier exit flip, chandelier stop, stop chandelier, ce buy sell, le beau", ("signed", 1), ("side",)),
    e("SARSTATE", "Parabolic SAR Side and Age", T, {"step": 0.02, "top": 0.2}, ("side", "bars"), False, sar_state,
      "Sens du SAR parabolique et nombre de barres depuis son dernier retournement.", "bars positif en hausse, négatif en baisse, proche de 0 juste après un retournement.",
      "Barre 1 : side = 1 si c >= c[-1] sinon -1. Si side = 1, S = l[-1] et E = max(h, h[-1]), sinon S = h[-1] et E = min(l, l[-1]). F = step, âge = 1. Barres suivantes : "
      "S = S + F * (E - S), âge + 1. "
      "Si side = 1 : S = min(S, l[-1], l[-2]), puis si l <= S retournement (side = -1, S = max(E, h), E = l, F = step, âge = 1), sinon si h > E alors E = h et F = min(F + step, top). "
      "Si side = -1 : S = max(S, h[-1], h[-2]), puis si h >= S retournement (side = 1, S = min(E, l), E = h, F = step, âge = 1), sinon si l < E alors E = l et F = min(F + step, top). "
      "bars = side * âge. top vaut au moins step. 0 et 0 à la barre 0.",
      "parabolic sar trend, sar flip, sar parabolique, psar, retournement du sar", SIGNED),
    e("PIVOTST", "Pivot Point Supertrend", T, {"n": 2, "atr": 10, "mult": 3.0}, ("line", "side"), True, renamed(pivot_supertrend, atr="atr_n"),
      "Supertrend centré sur une moyenne des derniers sommets et creux.", "side vaut 1 en tendance haussière et -1 en baissière.",
      ATR + PIV + "M = premier pivot confirmé, puis à chaque nouveau pivot p, M = (2 * M + p) / 3. Si un sommet et un creux sont confirmés sur la même barre, seul le sommet compte. "
      "bas = M - mult * ATR(atr), haut = M + mult * ATR(atr). x = c, z = c[-1]. " + FLIP,
      "pivot point supertrend, supertrend pivots, pp supertrend", ("signed", 1), ("side",)),
    e("TRIPLEST", "Triple Supertrend Agreement", T, {}, ("score",), False, triple_supertrend,
      "Somme des sens de trois supertrends de sensibilité différente.", "3 quand les trois sont haussiers, -3 quand les trois sont baissiers.",
      ATR + "Supertrend(p, k) : bas = (h + l) / 2 - k * ATR(p), haut = (h + l) / 2 + k * ATR(p), x = c, z = c[-1]. " + FLIP
      + "score = somme des side de Supertrend(10, 1), Supertrend(11, 2) et Supertrend(12, 3), un side absent compte pour 0.",
      "triple supertrend, 3 supertrend, trois supertrends", SIGNED, bounds=(-3, 3)),
    e("OTT", "Optimized Trend Tracker", T, {"n": 2, "percent": 1.4}, ("average", "line", "side"), True, ott,
      "Stop suiveur en pourcentage posé sur une moyenne adaptative.", "Tendance haussière quand la moyenne est au-dessus de la ligne.",
      "d = c - c[-1]. q = abs(somme des 9 derniers d) / somme des 9 derniers abs(d), 0 si le diviseur est nul, connu dès la barre 9. a = 2 / (n + 1) * q. Moyenne m : c à la barre 9, "
      "puis m = a * c + (1 - a) * m[-1]. "
      "bas = m * (1 - percent / 100), haut = m * (1 + percent / 100), x = m, z = m. " + FLIP
      + "Appelons L cette line. O = L * (200 + percent) / 200 si m > L, sinon L * (200 - percent) / 200. Sorties : average = m, line = O[-2] (deux barres plus tôt), "
      "side = 1 si m > O[-2], -1 si m < O[-2], sinon 0 (remplace le side intermédiaire). Formule publiée par Anil Özekşi.",
      "ott, optimized trend tracker, anil ozeksi, özekşi", ("pair", 0, 1), ("side",)),
    e("PMAX", "Profit Maximizer", T, {"n": 10, "atr": 10, "mult": 3.0}, ("average", "line", "side"), True, renamed(pmax, atr="atr_n"),
      "Supertrend posé sur une moyenne mobile au lieu du prix.", "Tendance haussière quand la moyenne est au-dessus de la ligne.",
      ATR + EMA + "m = EMA((h + l) / 2, n), sortie average. bas = m - mult * ATR(atr), haut = m + mult * ATR(atr), x = m, z = m. " + FLIP,
      "pmax, profit maximizer, supertrend sur moyenne mobile", ("signed", 2), ("side",)),
    e("ATRHOLDMA", "EMA Held until an ATR Move", T, {"n": 20, "mult": 0.5}, ("line", "side"), True, held_average,
      "Moyenne exponentielle qui reste figée tant qu'elle ne s'est pas assez éloignée, puis saute à sa valeur du moment.", "Plate en marché hésitant, side donne le sens de la dernière marche.",
      ATR + EMA + "m = EMA(c, n), D = mult * ATR(n). Première barre où les deux sont connus : line = m, side = 0. Ensuite si abs(m - line[-1]) > D, line = m et side = signe de (m - line[-1]), "
      "sinon rien ne change. Construction simple, différente du StepMA d'Igor Durkin, qui avance par pas réguliers." + SIDE0,
      "step ma, step average, moyenne en escalier, stepma, moyenne figée, held ema", ("signed", 1), ("side",)),
    e("DEVSTOP", "Kase DevStop", T, {"n": 30, "look": 20}, ("warning", "dev1", "dev2", "dev3"), True, dev_stop,
      "Quatre stops gradués, calculés sur la moyenne et la dispersion de l'amplitude de deux barres.", "Plus le prix franchit de lignes, plus la sortie est pressante.",
      "D = max(h, h[-1], c[-2]) - min(l, l[-1], c[-2]) dès la barre 2. M = moyenne des n derniers D, S = " + STD + " des mêmes D. "
      "Hausse si la moyenne simple de 10 clôtures est strictement au-dessus de celle de 21 (un écart de 1e-9 fois la seconde au plus compte comme une égalité), "
      "sinon baisse. Pour f = 0, 1, 2.2 et 3.6 (warning, dev1, dev2, dev3) : en hausse, plus grande valeur de h - M - f * S sur les look dernières barres, en baisse, "
      "plus petite valeur de l + M + f * S. Une version parmi plusieurs en circulation du stop de Cynthia Kase : elles diffèrent surtout par la mesure d'amplitude sur deux barres." + FULL,
      "kase dev stop, devstop, cynthia kase, kase stop", ("level", 3)),
    e("SAFEZONE", "Elder SafeZone Stop", T, {"n": 22, "look": 10, "mult": 2.0}, ("line", "side"), True, safe_zone,
      "Stop placé au-delà du bruit moyen des dernières barres.", "Sous le prix quand la moyenne monte, au-dessus quand elle baisse.",
      EMA + "u = max(l[-1] - l, 0), w = max(h - h[-1], 0), dès la barre 1. Bruit(u) = somme des look derniers u / nombre de ces u strictement positifs, 0 s'il n'y en a pas. Bruit(w) de même. "
      "A = l - mult * Bruit(u), B = h + mult * Bruit(w). bas = max(A[-1], A[-2], A[-3]), haut = min(B[-1], B[-2], B[-3]). side = 1 si EMA(c, n) > sa valeur précédente, -1 si inférieure, "
      "inchangé si égale. "
      "line = bas si side = 1, haut si side = -1. side vaut 0 et line NaN tant que bas ou l'EMA précédente manque.",
      "safezone, safe zone, elder stop, stop d'elder", ("signed", 1), ("side",)),
    e("FOLLOWLINE", "Follow Line", T, {"n": 21, "mult": 1.0, "atr": 5}, ("line", "side"), True, renamed(follow_line, atr="atr_n"),
      "Ligne qui n'avance que lorsque le prix sort de ses bandes de Bollinger.", "side vaut 1 après une marche vers le haut, -1 après une marche vers le bas.",
      ATR + "M = moyenne simple de n clôtures, S = " + STD + " des mêmes clôtures. Si c > M + mult * S : line = max(l - ATR(atr), line[-1]). Si c < M - mult * S : line = min(h + ATR(atr), "
      "line[-1]). Sinon line = line[-1]. "
      "Une line[-1] absente est ignorée dans max et min, et line reste NaN avant la première sortie. side = 1 si line > line[-1], -1 si line < line[-1], sinon inchangé, 0 au départ.",
      "follow line, followline, ligne suiveuse", ("signed", 1), ("side",)),
    e("TURTLETREND", "Turtle Trend, 20 and 55 Bars", T, {"fast": 20, "slow": 55}, ("fast", "slow"), False, turtle,
      "Sens de la dernière cassure du canal des Tortues, court et long.", "1 après un nouveau plus haut, -1 après un nouveau plus bas.",
      "Pour n = fast puis slow : hausse si h > plus haut h des n barres précédentes, baisse si l < plus bas l des n barres précédentes (barre actuelle exclue, strict). "
      "La sortie passe à 1 sur une hausse seule, à -1 sur une baisse seule, garde sa valeur si aucune ou les deux. 0 avant le premier signal.",
      "turtle trading, tortues, donchian trend, turtle 20 55, richard dennis, 4 week rule", ("signed", 1), bounds=(-1, 1)),
    e("SWINGSTOP", "Trailing Stop on Swing Lows and Highs", T, {"n": 3}, ("line", "side"), True, swing_stop,
      "Stop remonté sous chaque nouveau creux, ou descendu au-dessus de chaque sommet.", "side s'inverse quand la clôture casse le stop.",
      PIV + "H et B = dernier sommet et dernier creux confirmés. Départ à la première barre où les deux existent : side = 1, line = B. À chaque barre, départ compris : 1) "
      "si side = 1 line = max(line, B), sinon line = min(line, H). "
      "2) si side = 1 et c < line, side = -1 et line = max(H, h), sinon si side = -1 et c > line, side = 1 et line = min(B, l)." + SIDE0,
      "swing trailing stop, structure stop, stop sous les creux, stop suiveur swing", ("signed", 1), ("side",)),
    e("BARSTOP", "Trailing Stop on the n-Bar Low and High", T, {"n": 10}, ("line", "side"), True, bar_stop,
      "Stop posé sur le plus bas ou le plus haut des dernières barres.", "side s'inverse quand la clôture casse le stop.",
      "H = plus haut h et B = plus bas l des n barres précédentes, barre actuelle exclue. Départ à la première barre où ils existent : side = 1, line = B. À chaque barre, départ compris : "
      "1) si side = 1 line = max(line, B), sinon line = min(line, H). 2) si side = 1 et c < line, side = -1 et line = max(H, h), sinon si side = -1 et c > line, side = 1 et line = min(B, "
      "l)." + SIDE0,
      "n bar trailing stop, stop plus bas n barres, bar by bar stop, donchian stop", ("signed", 1), ("side",)),

    # trend and regime
    e("RSQUARED", "R-Squared of the Trend %", T, {"n": 14}, ("r2",), False, r_squared,
      "Dit à quel point les clôtures suivent une ligne droite.", "Près de 100 la tendance est régulière, près de 0 il n'y en a pas.",
      REG + "y = c. r2 = 100 * carré de la corrélation entre y et t. n au moins 3." + FULL + " NaN si toutes les clôtures sont égales.",
      "r squared, r2, r carré, coefficient de détermination, moving r2, trend strength", STRENGTH, bounds=(0, 100)),
    e("REGTREND", "Linear Regression Trend State", T, {"n": 50, "floor": 0.5}, ("side",), False, reg_trend,
      "Sens de la droite de régression quand elle décrit bien le prix.", "1 en hausse régulière, -1 en baisse régulière, 0 sans tendance nette.",
      REG + "y = c. q = carré de la corrélation entre y et t, de 0 à 1. side = signe de la pente si q >= floor, sinon 0, y compris quand une donnée manque.",
      "linear regression trend, tendance par régression, regression slope filter", SIGNED, bounds=(-1, 1)),
    e("QINDICATOR", "Trend Quality Q-Indicator", T, {"fast": 7, "slow": 15, "smooth": 4, "noise": 250}, ("q",), False, quality,
      "Rapport entre la tendance accumulée et le bruit autour d'elle.", "Au-delà de 2 ou de -2 la tendance se détache du bruit.",
      EMA + "s = 1 si EMA(c, fast) > EMA(c, slow), sinon -1. À la première barre où s est connu et à chaque changement de s : P = 0 et T = 0. "
      "Sinon P = P[-1] + c - c[-1] puis T = T[-1] + 2 / (smooth + 1) * (P - T[-1]). "
      "N = 2 * moyenne des noise dernières valeurs de abs(P - T). q = T / N. Version de David Sepiashvili à bruit linéaire." + FULL + ZERO,
      "trend quality, qualité de tendance, sepiashvili, q indicator, trend quality indicator", SIGNED),
    e("ADXSTATE", "ADX Regime with Direction", T, {"n": 14, "level": 25.0}, ("side",), False, adx_state,
      "Donne le sens du marché seulement quand l'ADX confirme une tendance.", "1 en tendance haussière, -1 en baissière, 0 sans tendance.",
      ATR + "a = h - h[-1], b = l[-1] - l. U = a si a > b et a > 0 sinon 0. D = b si b > a et b > 0 sinon 0. P = 100 * W(U, n) / ATR(n), M = 100 * W(D, n) / ATR(n). "
      "X = 100 * abs(P - M) / (P + M), 0 si le diviseur est nul. ADX = W(X, n). side = 1 si ADX > level et P > M, -1 si ADX > level et P < M, sinon 0. Aucune somme de départ particulière.",
      "adx filter, filtre adx, adx regime, adx trend, dmi trend", SIGNED, bounds=(-1, 1)),
    e("DMIOSC", "Directional Movement Oscillator", T, {"n": 14}, ("dmi",), False, dmi_osc,
      "Différence entre la pression haussière et la pression baissière de Wilder.", "Au-dessus de 0 les acheteurs dominent, en dessous les vendeurs.",
      ATR + "a = h - h[-1], b = l[-1] - l. U = a si a > b et a > 0 sinon 0. D = b si b > a et b > 0 sinon 0. dmi = 100 * (W(U, n) - W(D, n)) / ATR(n)." + FULL + ZERO,
      "dmi oscillator, di difference, di+ di-, dmi, adx oscillator, écart des di", SIGNED, bounds=(-100, 100)),
    e("CHOPSTATE", "Choppiness Regime with Direction", T, {"n": 14, "level": 38.2}, ("side",), False, chop_state,
      "Donne le sens du marché seulement quand il n'est pas haché.", "1 ou -1 en tendance, 0 quand le marché tourne en rond.",
      TR + "n au moins 2. X = 100 * log10(somme des n derniers TR / (plus haut h - plus bas l des n dernières barres)) / log10(n). "
      "side = 1 si X < level et c > c[-n], -1 si X < level et c < c[-n], sinon 0, y compris quand une donnée manque ou que le diviseur est nul.",
      "choppiness filter, chop regime, marché haché, filtre choppiness", SIGNED, bounds=(-1, 1)),
    e("MARKETSTATE", "Market State (Range, Trend or Volatile)", T, {"n": 20, "window": 100, "efficiency": 0.3}, ("state",), False, market_state,
      "Classe le marché en range, en tendance ou en agitation.", "0 range, 1 tendance, 2 volatil.",
      ATR + "E = abs(c - c[-n]) / somme des n derniers abs(c - c[-1]). A = ATR(n) / c. p = " + BELOW + ", appliqué à A. state = 2 si p > 80, sinon 1 si E > efficiency, "
      "sinon 0 (aussi quand E n'est pas défini). NaN tant que p manque.",
      "market regime, régime de marché, trend or range, détection de range, market state", None, bounds=(0, 2)),
    e("RWISTATE", "Random Walk Test State", T, {"first": 8, "last": 64}, ("side",), False, rwi_state,
      "Dit si le mouvement dépasse celui d'une marche au hasard.", "1 ou -1 quand seule la hausse ou seule la baisse dépasse le hasard, 0 sinon.",
      TR + "first au moins 2, last au moins first. Pour k = first à last : A_k = moyenne des k derniers TR, U_k = (h - l[-k]) / (A_k * racine(k)), "
      "D_k = (h[-k] - l) / (A_k * racine(k)), un A_k nul est ignoré. "
      "U = plus grand U_k, "
      "D = plus grand D_k. "
      "side = 1 si U > 1 et D <= 1, -1 si D > 1 et U <= 1, sinon 0. Vaut 0 avant la barre last. Version de Michael Poulos, durées longues (8 à 64), avec le maximum sur toutes les durées.",
      "random walk index, rwi, marche aléatoire, poulos, random walk test", SIGNED, bounds=(-1, 1)),
    e("VRTEST", "Lo-MacKinlay Variance Ratio Test", X, {"n": 100, "q": 4}, ("z",), False, vr_test,
      "Teste si le prix se comporte comme une marche au hasard.", "Au-dessus de 2 le prix prolonge ses mouvements, sous -2 il revient en arrière.",
      "x = ln(c), q au moins 2, n au moins 2 * q. Fenêtre des n derniers rendements, soit x de i-n à i. mu = (x_i - x_(i-n)) / n. a = somme des (x_j - x_(j-1) - mu) au carré / (n - 1), "
      "j de i-n+1 à i. "
      "b = somme des (x_j - x_(j-q) - q * mu) au carré / m, j de i-n+q à i, m = q * (n - q + 1) * (1 - q / n). z = (b / a - 1) / racine(2 * (2q - 1) * (q - 1) / (3 * q * n)). "
      "Statistique homoscédastique. NaN avant la barre n ou si a est nul.",
      "variance ratio test, lo mackinlay, test de marche aléatoire, random walk test", STRENGTH),
    e("SINCEEXTREME", "Bars since the Last New High and Low", T, {"n": 50}, ("since_high", "since_low"), False, since_extreme,
      "Nombre de barres depuis le dernier nouveau plus haut et le dernier nouveau plus bas.", "since_high petit et since_low grand, le marché continue de monter.",
      "Nouveau plus haut si h > plus haut h des n barres précédentes, nouveau plus bas si l < plus bas l des n barres précédentes (strict, barre actuelle exclue). "
      "since_high = numéro de la barre actuelle - numéro du dernier nouveau plus haut, 0 sur cette barre, sans limite. since_low de même. NaN avant le premier.",
      "bars since new high, time since high, barres depuis le plus haut, new high", ("pair", 1, 0), bounds=(0, None)),
    e("HHLLCOUNT", "Higher Bars minus Lower Bars", T, {"n": 10}, ("balance",), False, hhll,
      "Compte les barres au haut et bas plus hauts, moins celles au haut et bas plus bas.", "Positif en progression régulière, négatif en recul régulier.",
      "s = 1 si h > h[-1] et l > l[-1], -1 si h < h[-1] et l < l[-1], sinon 0, dès la barre 1. balance = somme des n derniers s." + FULL,
      "higher highs higher lows, hh hl count, plus hauts plus bas ascendants, compte des sommets", SIGNED),
    e("SWINGCOUNT", "Rising or Falling Swings in a Row", T, {"n": 5}, ("highs", "lows"), False, swing_count,
      "Nombre de sommets et de creux successifs qui montent ou descendent.", "highs à 3 veut dire trois sommets d'affilée de plus en plus hauts, -3 l'inverse.",
      PIV + "Pour chaque série (sommets pour highs, creux pour lows), à chaque nouveau pivot p comparé au précédent q : si p > q compte = max(compte, 0) + 1, si p < q compte = min(compte, 0) "
      "- 1, si égal ou premier pivot compte = 0. "
      "Entre deux pivots la valeur est gardée. NaN avant le premier pivot.",
      "swing count, comptage de swings, higher highs count, vagues", SIGNED),
    e("DOWTREND", "Dow Theory Trend", T, {"n": 5}, ("side",), False, dow,
      "Tendance selon Dow, avec sommets et creux montants ou descendants.", "1 en tendance haussière, -1 en baissière, 0 quand la structure est rompue.",
      PIV + "a et a1 = dernier sommet et avant-dernier, b et b1 = dernier creux et avant-dernier. À chaque barre, après mise à jour des pivots : si a > a1 et b > b1 et c >= b, side = 1. "
      "Sinon si a < a1 et b < b1 et c <= a, side = -1. Sinon si side = 1 et c < b, ou side = -1 et c > a, side = 0. Sinon inchangé. side part de 0, une comparaison avec un pivot absent est fausse.",
      "dow theory, théorie de dow, dow trend, tendance de dow, market structure", SIGNED, bounds=(-1, 1)),
    e("AROONSTATE", "Aroon Trend State", T, {"n": 25, "level": 70.0}, ("side",), False, aroon_state,
      "Tendance déclarée quand le plus haut est récent et le plus bas ancien.", "1 en tendance haussière, -1 en baissière, 0 entre les deux.",
      "Sur les n + 1 dernières barres, U = 100 * (n - nombre de barres depuis le plus haut h) / n, D de même avec le plus bas l. En cas d'égalité, on prend l'extrême le plus récent. "
      "side = 1 si U >= level et D <= 100 - level, -1 si D >= level et U <= 100 - level, sinon 0. 0 avant la barre n.",
      "aroon trend, aroon filter, tendance aroon", SIGNED, bounds=(-1, 1)),
    e("EXHAUSTION", "Trend Exhaustion", T, {"fast": 21, "slow": 112, "level": 20.0}, ("side",), False, exhaustion,
      "Repère la fin d'un excès présent à la fois sur le court et le long terme.", "1 à la sortie d'une zone survendue, -1 à la sortie d'une zone surachetée.",
      EMA + "R(p) = -100 * (H - c) / (H - B), H et B = plus haut h et plus bas l des p dernières barres, -50 si H = B. x = EMA(R(fast), 7), y = EMA(R(slow), 3). haut = x >= -level et y >= -level. "
      "bas = x <= level - 100 et y <= level - 100. side = -1 si haut était vrai à la barre précédente et ne l'est plus, 1 si bas était vrai et ne l'est plus, sinon 0. "
      "Une comparaison avec une valeur absente est fausse. Si les deux arrivent ensemble, 1 l'emporte.",
      "trend exhaustion, épuisement de tendance, %r trend exhaustion, williams r double", MOMENT, bounds=(-1, 1)),
    e("LADDER", "Moving Average Ladder (Simplified)", T, {"fast": 23, "slow": 89}, ("fast_top", "fast_bottom", "slow_top", "slow_bottom", "side"), True, ladder,
      "Deux bandes faites des moyennes des hauts et des bas, une rapide et une lente.", "side vaut 1 quand la bande rapide est au-dessus de la lente, -1 en dessous.",
      EMA + "fast_top = EMA(h, fast), fast_bottom = EMA(l, fast), slow_top = EMA(h, slow), slow_bottom = EMA(l, slow). "
      "side = 1 si fast_top > slow_top et fast_bottom > slow_bottom, -1 si fast_top < slow_top et fast_bottom < slow_bottom, sinon 0. "
      "Version simplifiée : une même durée pour le haut et le bas de chaque bande." + SIDE0,
      "ladder, échelle, blue ladder, yellow ladder, ema high low bands", ("signed", 4), ("side",)),
    e("CMI", "Choppy Market Index", T, {"n": 30}, ("cmi",), False, cmi,
      "Compare le chemin net à l'amplitude de la période.", "Sous 20 le marché est haché, au-dessus de 60 il suit une tendance.",
      "n au moins 2. cmi = 100 * abs(c - c[-(n-1)]) / (plus haut h - plus bas l des n dernières barres), borné entre 0 et 100." + FULL + ZERO,
      "choppy market index, cmi, marché haché", STRENGTH, bounds=(0, 100)),
    e("RAVI", "Chande Range Action Verification Index", T, {"fast": 7, "slow": 65}, ("ravi",), False, ravi,
      "Écart entre une moyenne rapide et une moyenne lente, sans son sens.", "Sous 3 en données journalières, Chande parle de marché sans tendance.",
      "F et S = moyennes simples des fast et slow dernières clôtures (au moins 2). ravi = 100 * abs(F - S) / S." + FULL,
      "ravi, range action verification index, chande", STRENGTH, bounds=(0, None)),
    e("CHOPZONE", "Chop Zone Angle", T, {"n": 30, "ema": 34}, ("angle",), False, renamed(chop_zone, ema="ema_n"),
      "Angle de la moyenne mobile, corrigé de l'amplitude récente.", "Au-delà de 5 degrés la pente est nette, entre -1 et 1 le marché est plat.",
      EMA + "H et B = plus haut h et plus bas l des n dernières barres. m = EMA(c, ema). y = (m - m[-1]) / ((h + l + c) / 3) * 25 * B / (H - B). "
      "angle = signe(y) * partie entière de (arctangente(abs(y)) en degrés + 0.5)." + FULL + ZERO,
      "chop zone, chopzone, angle de moyenne mobile, ema angle", SIGNED, bounds=(-90, 90)),
    e("ANDEAN", "Andean Oscillator", T, {"n": 50, "signal": 9}, ("bull", "bear", "signal"), False, andean,
      "Mesure séparément la force des hausses et des baisses avec deux enveloppes.", "bull au-dessus de bear, la tendance est haussière.",
      EMA + "k = 2 / (n + 1). u = d = c et v = w = c*c de la barre 0 au départ, puis à chaque barre, barre 0 comprise : u = max(c, o, u - k * (u - c)), v = max(c*c, o*o, v - k * (v - c*c)), "
      "d = min(c, o, d + k * (c - d)), w = min(c*c, o*o, w + k * (c*c - w)). bull = 100 * racine(max(0, w - d*d)) / c. bear = 100 * racine(max(0, v - u*u)) / c. signal = EMA(max(bull, bear), "
      "signal). "
      "Valeurs ramenées en pourcentage de la clôture.",
      "andean oscillator, oscillateur andin, alexgrover", ("pair", 0, 1), bounds=(0, None)),
    e("BBTREND", "Bollinger Band Trend", T, {"fast": 20, "slow": 50, "mult": 2.0}, ("trend",), False, bb_trend,
      "Compare des bandes de Bollinger courtes et longues pour trouver la tendance.", "Au-dessus de 0 la tendance est haussière, en dessous baissière.",
      "Bandes(n) = moyenne simple de n clôtures plus ou moins mult * " + STD + " des mêmes clôtures. "
      "trend = 100 * (abs(basse(fast) - basse(slow)) - abs(haute(fast) - haute(slow))) / moyenne simple de fast clôtures." + FULL,
      "bbtrend, bollinger trend, john bollinger, tendance bollinger", SIGNED),

    # charts without time
    e("RENKO", "Renko with ATR Bricks", P, {"n": 14, "mult": 1.0}, ("line", "side", "count"), True, renko,
      "Briques renko calculées sur les clôtures, sans tenir compte du temps.", "count donne le nombre de briques d'affilée, positif en hausse, négatif en baisse.",
      ATR + "Première barre où l'ATR est connu : H = B = c, T = mult * ATR(n), side = 0, count = 0. À chaque barre (celle-ci comprise) avec la taille T en cours : tant que c >= H + T, B = H, "
      "H = H + T, side = 1, count = max(count, 0) + 1. "
      "S'il n'y a eu aucune brique haussière, tant que c <= B - T, H = B, B = B - T, side = -1, count = min(count, 0) - 1. Si au moins une brique est née, T = mult * ATR(n) "
      "de cette barre pour les suivantes. "
      "Un T nul (<= 1e-9 * c) ne crée aucune brique et est recalculé avec l'ATR de la barre. line = B si side = -1, sinon H. Avant : line NaN, side et count 0.",
      "renko, briques, renko atr, brick chart", ("signed", 1), ("side", "count")),
    e("RENKOPCT", "Renko with Percent Bricks", P, {"size": 1.0}, ("line", "side", "count"), True, renko_pct,
      "Briques renko de taille fixe en pourcentage.", "Une brique contraire demande deux tailles de brique, ce qui filtre le bruit.",
      GRID + "À chaque barre : seuil haut = k + 2 si side = -1, sinon k + 1. Seuil bas = k - 2 si side = 1, sinon k - 1. Si x >= seuil haut : K = partie entière inférieure de x, "
      "nouvelles = K - k, moins 1 si side = -1, "
      "count = nouvelles + (count si side = 1, sinon 0), k = K, side = 1. Sinon si x <= seuil bas : K = partie entière supérieure de x, nouvelles = k - K, moins 1 si side = 1, "
      "count = -nouvelles + (count si side = -1, sinon 0), k = K, side = -1. line = première clôture * exp(k * g).",
      "renko pourcentage, renko percent, briques en pourcentage", ("signed", 1), ("side", "count")),
    e("RANGEBARS", "Range Bars State", P, {"size": 1.0}, ("line", "side", "count"), True, range_bar,
      "Barres de taille fixe en pourcentage, refaites à partir des clôtures.", "side donne le sens de la dernière barre terminée, count leur nombre d'affilée.",
      GRID + "À chaque barre : si x >= k + 1, K = partie entière inférieure de x, count = (K - k) + (count si side = 1, sinon 0), k = K, side = 1. Sinon si x <= k - 1, "
      "K = partie entière supérieure de x, "
      "count = (K - k) + (count si side = -1, sinon 0), k = K, side = -1. count est négatif en baisse. line = première clôture * exp(k * g).",
      "range bars, barres de range, range chart, barres à amplitude constante", ("signed", 1), ("side", "count")),
    e("PNF", "Point and Figure", P, {"size": 0.5, "reversal": 3}, ("line", "side", "count"), True, pnf,
      "Colonnes de croix et de ronds calculées sur les clôtures.", "side vaut 1 dans une colonne de croix, -1 dans une colonne de ronds, count donne sa hauteur en cases.",
      GRID + "U = partie entière inférieure de x, D = partie entière supérieure de x. À chaque barre, premier cas vrai seulement : 1) side >= 0 et U >= k + 1 : count = count + U - k, k = U, "
      "side = 1. "
      "2) side <= 0 et D <= k - 1 : count = count + D - k, k = D, side = -1. 3) side = 1 et D <= k - reversal : count = D - k, k = D, side = -1. 4) side = -1 et U >= k + reversal : "
      "count = U - k, k = U, side = 1. "
      "line = première clôture * exp(k * g). count est négatif en baisse.",
      "point and figure, points et figures, pnf, p&f, croix et ronds", ("signed", 1), ("side", "count")),
    e("KAGI", "Kagi Chart", P, {"reversal": 1.0}, ("line", "side", "direction"), True, kagi,
      "Ligne kagi qui ne tourne qu'après un recul suffisant.", "side vaut 1 quand la ligne est épaisse (yang), -1 quand elle est fine (yin).",
      "k = reversal / 100. Barre 0 : E = c, direction = 0, side = 0, S (épaule) et T (taille) absents. À chaque barre, premier cas vrai : 1) direction >= 0 et c <= E * (1 - k) : "
      "si direction = 1 alors S = E, puis direction = -1, E = c. "
      "2) direction <= 0 et c >= E * (1 + k) : si direction = -1 alors T = E, puis direction = 1, E = c. 3) direction = 1 et c > E, ou direction = -1 et c < E : E = c. "
      "Ensuite side = 1 si direction = 1 et E > S, side = -1 si direction = -1 et E < T, sinon inchangé (comparaison avec un niveau absent fausse). line = E.",
      "kagi, graphique kagi, yin yang", ("signed", 1), ("side", "direction")),
    e("LINEBREAK", "Three Line Break", P, {"n": 3}, ("line", "side", "count"), True, line_break,
      "Trace une nouvelle ligne seulement quand la clôture dépasse les précédentes.", "Un retournement demande de casser les trois dernières lignes.",
      "Chaque ligne a une ouverture et une clôture. Première ligne à la première clôture différente de celle de la barre 0 : de c de la barre 0 à c. Ensuite, "
      "H et B = plus haut et plus bas des ouvertures et clôtures des n dernières lignes (ou moins s'il y en a moins). "
      "Si c > H, nouvelle ligne haussière de clôture c, si c < B, nouvelle ligne baissière de clôture c. Son ouverture est la clôture de la dernière ligne si le sens est le même, "
      "l'ouverture de la dernière ligne si le sens change. "
      "count = nombre de lignes d'affilée dans le même sens, négatif en baisse. side = signe de count. line = clôture de la dernière ligne, c de la barre 0 avant la première.",
      "three line break, 3 line break, line break, cassure de trois lignes, tlb", ("signed", 1), ("side", "count")),
    e("HARUN", "Heikin-Ashi Run Length", B, {}, ("run",), False, ha_run,
      "Nombre de bougies Heikin-Ashi d'affilée de la même couleur.", "Positif en série haussière, négatif en série baissière.",
      "C = (o + h + l + c) / 4. O = (o + c) / 2 à la barre 0, puis O = (O[-1] + C[-1]) / 2. s = signe de (C - O). run = s * nombre de barres d'affilée, actuelle comprise, ayant ce même s. "
      "0 si C = O.",
      "heikin ashi streak, heiken ashi, série heikin ashi, ha trend", SIGNED),
    e("HADOJI", "Heikin-Ashi Doji", B, {"share": 10.0}, ("hit",), False, ha_doji,
      "Repère une bougie Heikin-Ashi presque sans corps.", "1 signale une hésitation, souvent en fin de série.",
      "C = (o + h + l + c) / 4. O = (o + c) / 2 à la barre 0, puis O = (O[-1] + C[-1]) / 2. H = max(h, O, C), B = min(l, O, C). hit = 1 si H > B et 100 * abs(C - O) <= share * (H - B), sinon 0.",
      "heikin ashi doji, heiken ashi doji, toupie heikin ashi"),

    # risk
    e("UPI", "Ulcer Performance Index (Martin Ratio)", X, {"n": 100}, ("upi",), False, upi,
      "Rendement de la période rapporté à la douleur des baisses.", "Plus il est haut, plus la hausse a été douce.",
      FALL + "n au moins 2. U = racine(moyenne des d_j au carré). upi = 100 * (c / c[-(n-1)] - 1) / U. Rendement de la période, non annualisé, sans taux sans risque." + FULL + ZERO,
      "ulcer performance index, martin ratio, ratio de martin, upi", SIGNED),
    e("CALMAR", "Rolling Calmar Ratio", X, {"n": 250, "year": 252}, ("calmar",), False, calmar,
      "Rendement annualisé rapporté à la pire baisse de la période.", "Au-dessus de 1 le gain annuel dépasse la pire baisse.",
      FALL + "n au moins 2. M = plus grand d_j. A = 100 * (exp(ln(c / c[-(n-1)]) * year / (n - 1)) - 1), l'argument de l'exponentielle est borné entre -20 et 20. calmar = A / M." + FULL + ZERO,
      "calmar, ratio de calmar, mar ratio, recovery factor, facteur de récupération, return over max drawdown, romad", SIGNED),
    e("GAINPAIN", "Gain to Pain Ratio", X, {"n": 100}, ("ratio",), False, gain_pain,
      "Somme des rendements rapportée à la somme des pertes.", "Au-dessus de 0 les gains l'emportent, 1 veut dire un gain net égal aux pertes.",
      RS + "ratio = somme des n derniers r / somme des n derniers max(-r, 0). Version de Jack Schwager, égale au ratio Omega de seuil 0 moins 1." + FULL + ZERO,
      "gain to pain, gpr, ratio gain douleur, omega ratio, omega, profit factor", SIGNED, bounds=(-1, None)),
    e("HISTVAR", "Historical Value at Risk %", X, {"n": 250, "level": 95.0}, ("var",), False, hist_var,
      "Perte par barre qui n'a été dépassée que rarement.", "2 veut dire que 95% des barres ont perdu moins de 2%.",
      R + "level est borné entre 50 et 99.9. var = -100 * quantile de niveau (1 - level / 100) des n derniers r, interpolation linéaire à la position "
      "q * (n - 1) de la liste triée. n au moins 5." + FULL,
      "value at risk, var, valeur à risque, var historique", STRENGTH),
    e("CVAR", "Conditional Value at Risk %", X, {"n": 250, "level": 95.0}, ("cvar",), False, cvar,
      "Perte moyenne des pires barres.", "Plus la valeur est haute, plus les mauvaises barres font mal.",
      R + "level est borné entre 50 et 99.9. n au moins 5. K = partie entière de n * (100 - level) / 100, au moins 1. cvar = -100 * moyenne des K plus petits r parmi les n derniers." + FULL,
      "cvar, expected shortfall, es, perte moyenne extrême, conditional var", STRENGTH),
    e("RACHEV", "Rachev Ratio", X, {"n": 250, "level": 95.0}, ("ratio",), False, rachev,
      "Moyenne des meilleures barres rapportée à celle des pires.", "Au-dessus de 1 les grandes hausses dépassent les grandes baisses.",
      R + "level est borné entre 50 et 99.9. n au moins 5. K = partie entière de n * (100 - level) / 100, au moins 1. ratio = moyenne des K plus "
      "grands r / opposé de la moyenne des K plus petits r, parmi les n derniers. "
      "NaN si la moyenne des plus petits n'est pas négative." + FULL,
      "rachev, rachev ratio, ratio de rachev, etr", ("value", 1)),
    e("TAILRATIO", "Tail Ratio", X, {"n": 250}, ("ratio",), False, tail_ratio,
      "Compare la taille des hausses rares à celle des baisses rares.", "Au-dessus de 1 les extrêmes sont plus grands à la hausse.",
      R + "ratio = abs(quantile 95%) / abs(quantile 5%) des n derniers r, interpolation linéaire à la position q * (n - 1) de la liste triée. n au moins 5." + FULL + ZERO,
      "tail ratio, ratio des queues, queues de distribution", ("value", 1), bounds=(0, None)),
    e("KELLY", "Kelly Fraction of the Price %", X, {"n": 100}, ("kelly",), False, kelly,
      "Fraction de Kelly calculée sur les hausses et les baisses du prix.", "Au-dessus de 0 le passé récent favorise les hausses, en dessous les baisses.",
      RS + "Sur les n derniers r : p = nombre de r > 0 / nombre de r non nuls, G = moyenne des r > 0, D = moyenne des -r pour r < 0. kelly = 100 * (p - (1 - p) * D / G). "
      "NaN s'il n'y a aucun r > 0 ou aucun r < 0." + FULL,
      "kelly, critère de kelly, kelly criterion, fraction de kelly", SIGNED, bounds=(None, 100)),
    e("UNDERWATER", "Bars under the Highest Close", X, {"n": 250}, ("bars",), False, underwater,
      "Temps écoulé depuis la plus haute clôture.", "0 sur un sommet, grand quand la reprise se fait attendre.",
      "Fenêtre des n dernières clôtures (n au moins 2), actuelle comprise. bars = nombre de barres depuis la plus haute, la plus récente en cas d'égalité." + FULL,
      "drawdown duration, durée du drawdown, time under water, temps sous l'eau", STRENGTH, bounds=(0, None)),
    e("MAXDD", "Rolling Maximum Drawdown %", X, {"n": 100}, ("drawdown",), False, max_dd,
      "Pire baisse entre un sommet et un creux de la période.", "10 veut dire que le prix a perdu jusqu'à 10% depuis un sommet.",
      FALL + "n au moins 2. drawdown = plus grand d_j, valeur positive." + FULL,
      "maximum drawdown, max drawdown, mdd, perte maximale, drawdown maximal", STRENGTH, bounds=(0, 100)),
    e("PAININDEX", "Pain Index %", X, {"n": 100}, ("pain",), False, pain,
      "Profondeur moyenne des baisses de la période.", "Proche de 0 le prix reste près de ses sommets.",
      FALL + "n au moins 2. pain = moyenne des n valeurs d_j." + FULL,
      "pain index, indice de douleur, average drawdown, drawdown moyen", STRENGTH, bounds=(0, 100)),
    e("PSR", "Probabilistic Sharpe Ratio %", X, {"n": 100}, ("probability",), False, psr,
      "Probabilité estimée que le vrai ratio de Sharpe soit positif.", "Au-dessus de 95 la hausse a peu de chances d'être due au hasard de l'échantillon.",
      R + "Sur les n derniers r (n au moins 5) : m = moyenne, m2, m3, m4 = moments centrés divisés par n. S = m / racine(m2 * n / (n - 1)). g3 = m3 / m2^1.5, g4 = m4 / m2^2 (kurtosis non réduite). "
      "z = S * racine(n - 1) / racine(1 - g3 * S + (g4 - 1) / 4 * S * S). probability = 100 * fonction de répartition normale de z. Seuil de Sharpe à 0. "
      "NaN si m2 < 1e-20 ou si la racine n'existe pas." + FULL,
      "probabilistic sharpe, psr, sharpe probabiliste, lopez de prado", ("value", 50), bounds=(0, 100)),
    e("KRATIO", "Kestner K-Ratio", X, {"n": 100}, ("ratio",), False, k_ratio,
      "Pente du prix rapportée à son incertitude.", "Plus il s'éloigne de 0, plus la progression ou la baisse est régulière.",
      REG + "y = ln(c), n au moins 5. p = pente. E = racine(somme des résidus au carré / (n - 2) / somme des (t - moyenne de t) au carré). ratio = p / (E * n). "
      "Version 2003 de Lars Kestner." + FULL + ZERO,
      "k-ratio, k ratio, kestner, t-stat de la pente, trend t-statistic", SIGNED),
]
