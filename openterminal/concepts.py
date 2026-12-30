"""Price action, chart patterns, divergences, key levels and market context: what traders draw by hand, written as fixed rules.

The value at bar i uses bars 0..i only. A swing is known n bars after it happened, and a pattern signals once, on the close that completes it.
A side is 1 for a buying signal, -1 for a selling one, 0 for nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import talib
from numba import njit

from . import smc
from .extra import S, apart, atr, col, in_atr, trading_day
from .smc import ZONE, clock, ny, pivots

P, D, K, C, W = "Price Action", "Divergences", "Levels", "Market Context", "Wyckoff and Volume"
SIDE = ("side",)


def _side(up, dn):
    return np.asarray(up, "float64") - np.asarray(dn, "float64"),


def _div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, a / np.where(b != 0, b, 1), np.nan)


def _back(x, k=1):
    return S(x).shift(int(k)).to_numpy("float64")


# ---------------------------------------------------------------- candles

def pinbar(df, ratio=2.0):
    o, h, low, c = col(df, "open", "high", "low", "close")
    body, top, bot = np.abs(c - o), h - np.maximum(o, c), np.minimum(o, c) - low
    return _side((bot > ratio * body) & (bot > 2 * top), (top > ratio * body) & (top > 2 * bot))


def inside_break(df):
    h, low, c = col(df, "high", "low", "close")
    h1, h2, l1, l2 = _back(h), _back(h, 2), _back(low), _back(low, 2)
    inside = (h1 < h2) & (l1 > l2)
    return _side(inside & (c > h2), inside & (c < l2))


def fakey(df):
    h, low, c = col(df, "high", "low", "close")
    h1, h2, l1, l2 = _back(h), _back(h, 2), _back(low), _back(low, 2)
    inside = (h1 < h2) & (l1 > l2)
    return _side(inside & (low < l2) & (c > l2), inside & (h > h2) & (c < h2))


def two_bar(df):
    o, h, low, c = col(df, "open", "high", "low", "close")
    place = _div(c - low, h - low)
    o1, c1, p1 = _back(o), _back(c), _back(place)
    return _side((c1 < o1) & (p1 <= 1 / 3) & (c > o) & (place >= 2 / 3) & (c >= o1), (c1 > o1) & (p1 >= 2 / 3) & (c < o) & (place <= 1 / 3) & (c <= o1))


def key_reversal(df, n=10):
    h, low, c = col(df, "high", "low", "close")
    top, bot = _back(S(h).rolling(int(n)).max()), _back(S(low).rolling(int(n)).min())
    return _side((low < bot) & (c > _back(h)), (h > top) & (c < _back(low)))


def three_bar(df):
    o, h, low, c = col(df, "open", "high", "low", "close")
    h1, h2, l1, l2, o2, c2 = _back(h), _back(h, 2), _back(low), _back(low, 2), _back(o, 2), _back(c, 2)
    return _side((c2 < o2) & (l1 < l2) & (l1 < low) & (c > h1), (c2 > o2) & (h1 > h2) & (h1 > h) & (c < l1))


def wicks(df, n=10):
    o, h, low, c = col(df, "open", "high", "low", "close")
    net = (np.minimum(o, c) - low) - (h - np.maximum(o, c))
    total = S(h - low).rolling(int(n)).sum().to_numpy()
    return np.clip(100 * _div(S(net).rolling(int(n)).sum().to_numpy(), np.where(total > 1e-9 * c, total, 0)), -100, 100),


# ---------------------------------------------------------------- chart patterns

@njit(cache=True)
def _alt(top, bot, n):
    """Alternating swings: the last eight prices, where they happened, side of the last one, number of changes."""
    m = len(top)
    p, x, side, turn = np.full((8, m), np.nan), np.full((8, m), -1, np.int64), np.zeros(m), np.zeros(m, np.int64)
    a, b, t, e = np.full(8, np.nan), np.full(8, -1, np.int64), 0, 0
    for i in range(m):
        for s, v in ((1, top[i]), (-1, bot[i])):
            if np.isnan(v):
                continue
            if t != s:
                for k in range(7, 0, -1):
                    a[k], b[k] = a[k - 1], b[k - 1]
                a[0], b[0], t = v, i - n, s
                e += 1
            elif s * (v - a[0]) > 0:
                a[0], b[0] = v, i - n
                e += 1
        p[:, i], x[:, i], side[i], turn[i] = a, b, t, e
    return p, x, side, turn


@njit(cache=True)
def _once(up, dn, turn):
    """One signal per set of swings."""
    out, used = np.zeros(len(up)), -1
    for i in range(len(up)):
        if turn[i] != used and (up[i] or dn[i]):
            out[i], used = (1 if up[i] else -1), turn[i]
    return out


def _swings(df, n):
    n = max(1, int(n))
    return _alt(*pivots(df, n), n)


def _four(p, t):
    """Last and previous high, last and previous low."""
    up = t > 0
    return np.where(up, p[0], p[1]), np.where(up, p[2], p[3]), np.where(up, p[1], p[0]), np.where(up, p[3], p[2])


def _edges(p, x, t):
    """Slope of the line through the last two highs and of the one through the last two lows, then where both stand at each bar."""
    h1, h0, l1, l0 = _four(p, t)
    a1, a0, b1, b0 = _four(x.astype("float64"), t)
    i, sh, sl = np.arange(p.shape[1]), _div(h1 - h0, a1 - a0), _div(l1 - l0, b1 - b0)
    return sh, sl, h1 + sh * (i - a1), l1 + sl * (i - b1)


def _neck(p, x):
    """Neckline of a head and shoulders at each bar: the line through the two points between the head and the shoulders."""
    return p[1] + _div(p[1] - p[3], x[1] - x[3]) * (np.arange(p.shape[1]) - x[1])


def double(df, n=5, tol=0.5):
    """A pattern of reversal: the move that leads to the first top starts below the neckline."""
    p, _, t, e = _swings(df, n)
    c, near = col(df, "close"), np.abs(p[0] - p[2]) <= tol * atr(df, 14)
    return _once(near & (t < 0) & (p[3] > p[1]) & (c > p[1]), near & (t > 0) & (p[3] < p[1]) & (c < p[1]), e),


def head_shoulders(df, n=5, tol=1.0):
    p, x, t, e = _swings(df, n)
    c, near, neck = col(df, "close"), np.abs(p[0] - p[4]) <= tol * atr(df, 14), _neck(p, x)
    return _once(near & (t < 0) & (p[2] < p[0]) & (p[2] < p[4]) & (p[5] > p[3]) & (c > neck), near & (t > 0) & (p[2] > p[0]) & (p[2] > p[4]) & (p[5] < p[3]) & (c < neck), e),


def triangle(df, n=5):
    """The two edges come together, and the close leaves them before they meet."""
    p, x, t, e = _swings(df, n)
    sh, sl, top, bot = _edges(p, x, t)
    c, tight = col(df, "close"), (sh < 0) & (sl > 0) & (top > bot)
    return _once(tight & (c > top), tight & (c < bot), e),


def wedge(df, n=5):
    p, x, t, e = _swings(df, n)
    sh, sl, top, bot = _edges(p, x, t)
    c, tight = col(df, "close"), (sh < sl) & (top > bot)
    return _once(tight & (sl < 0) & (c > top), tight & (sh > 0) & (c < bot), e),


def abcd(df, n=5, tol=0.15):
    p, _, t, e = _swings(df, n)
    ab, bc, cd = np.abs(p[3] - p[2]), np.abs(p[1] - p[2]), np.abs(p[1] - p[0])
    back = _div(bc, ab)
    good = (np.r_[0, np.diff(e)] > 0) & (back >= 0.382) & (back <= 0.886) & (np.abs(_div(cd, ab) - 1) <= tol)
    return _side(good & (t < 0), good & (t > 0))


def flag(df, n=10, pause=5, mult=3.0):
    """A strong run, a short pause that keeps more than half of it, then a close out of the pause."""
    h, low, c = col(df, "high", "low", "close")
    pause = max(2, int(pause))
    end = _back(c, pause)
    run, unit = end - _back(c, pause + int(n)), mult * _back(atr(df, 14), pause)
    top, bot = _back(S(h).rolling(pause - 1).max()), _back(S(low).rolling(pause - 1).min())
    return _side((run > unit) & (bot > end - run / 2) & (c > top), (run < -unit) & (top < end - run / 2) & (c < bot))


@njit(cache=True)
def _retest(h, low, c, top, bot, n, wait):
    """The signals, and for each one the bar of the swing that gave the level."""
    m = len(c)
    out, start, a, b, k = np.zeros(m), np.full(m, -1, np.int64), -1, -1, -1
    hi, lo, level, side, left = np.nan, np.nan, np.nan, 0, 0
    for i in range(m):
        if not np.isnan(top[i]):
            hi, a = top[i], i - n
        if not np.isnan(bot[i]):
            lo, b = bot[i], i - n
        if side:
            left -= 1
            if side * (c[i] - level) < 0:
                side = 0
            elif (low[i] <= level) if side > 0 else (h[i] >= level):
                out[i], start[i], side = side, k, 0
            elif left <= 0:
                side = 0
        if c[i] > hi:
            level, side, left, hi, k = hi, 1, wait, np.nan, a
        elif c[i] < lo:
            level, side, left, lo, k = lo, -1, wait, np.nan, b
    return out, start


def break_retest(df, n=5, wait=20):
    return _retest(*col(df, "high", "low", "close"), *pivots(df, n), max(1, int(n)), int(wait))[:1]


@njit(cache=True)
def _lines(x, n, sign):
    """Line through the last two swings, when it leans the right way."""
    m = len(x)
    out, a, b, ia, ib = np.full(m, np.nan), np.nan, np.nan, 0, 0
    for i in range(m):
        if not np.isnan(x[i]):
            a, ia, b, ib = b, ib, x[i], i - n
        if sign * (b - a) > 0:
            out[i] = b + (b - a) / (ib - ia) * (i - ib)
    return out


def trendline(df, n=5):
    top, bot = pivots(df, n)
    return _lines(top, max(1, int(n)), -1), _lines(bot, max(1, int(n)), 1)


@njit(cache=True)
def _shelves(c, unit, top, bot):
    m = len(c)
    up, dn, kept, k = np.full(m, np.nan), np.full(m, np.nan), np.full(20, np.nan), 0
    for i in range(m):
        for x in (top[i], bot[i]):
            if not np.isnan(x):
                kept[k % 20] = x
                k += 1
        for a in range(20):
            if np.isnan(kept[a]) or kept[a] == c[i]:
                continue
            touched = False
            for b in range(20):
                if a != b and abs(kept[a] - kept[b]) <= unit[i]:
                    touched = True
                    break
            if touched and kept[a] > c[i] and not up[i] <= kept[a]:
                up[i] = kept[a]
            if touched and kept[a] < c[i] and not dn[i] >= kept[a]:
                dn[i] = kept[a]
    return up, dn


def shelves(df, n=5, tol=0.5):
    return _shelves(col(df, "close"), tol * atr(df, 14), *pivots(df, n))


def fibo(df, n=5):
    p = _swings(df, n)[0]
    return tuple(p[0] + f * (p[1] - p[0]) for f in (0.382, 0.5, 0.618))


def fibo_target(df, n=5):
    p = _swings(df, n)[0]
    return tuple(p[1] + f * (p[0] - p[1]) for f in (1.272, 1.618))


def round_number(df):
    c = col(df, "close")
    step = 10 ** np.floor(np.log10(c) + 1e-9) / 10
    return 100 * (c - np.round(c / step) * step) / c,


# ---------------------------------------------------------------- divergences

@njit(cache=True)
def _diverge(top, bot, x, n, hidden):
    m = len(x)
    out, ph, pl, xh, xl = np.zeros(m), np.nan, np.nan, np.nan, np.nan
    for i in range(m):
        s = 0
        if not np.isnan(bot[i]):
            p, v = bot[i], x[i - n]
            if (p > pl and v < xl) if hidden else (p < pl and v > xl):
                s += 1
            pl, xl = p, v
        if not np.isnan(top[i]):
            p, v = top[i], x[i - n]
            if (p < ph and v > xh) if hidden else (p > ph and v < xh):
                s -= 1
            ph, xh = p, v
        out[i] = s
    return out


def _against(read, hidden=False):
    def fn(df, n=5, **p):
        return _diverge(*pivots(df, n), np.round(read(df, **p), 6), max(1, int(n)), hidden),
    return fn


def _rsi(df, timeperiod=14):
    return talib.RSI(col(df, "close"), int(timeperiod))


def _macd(df):
    c = df["close"] / df["close"].iloc[0]  # same reading whatever the price scale
    return (100 * (c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean())).to_numpy("float64")


def _obv(df):
    c, v = col(df, "close", "volume")
    return np.cumsum(np.sign(np.r_[0, np.diff(c)]) * v)


def _mfi(df, timeperiod=14):
    h, low, c, v = col(df, "high", "low", "close", "volume")
    t = (h + low + c) / 3
    move, flow, n = np.r_[0, np.diff(t)], t * v, int(timeperiod)
    a, b = (S(np.where(k, flow, 0.0)).rolling(n).sum().to_numpy() for k in (move > 0, move < 0))
    return 100 * _div(a, np.where(a + b > 1e-6, a + b, 0))


def _stoch(df, timeperiod=14):
    h, low, c = col(df, "high", "low", "close")
    top, bot = S(h).rolling(int(timeperiod)).max().to_numpy(), S(low).rolling(int(timeperiod)).min().to_numpy()
    return 100 * _div(c - bot, top - bot)


# ---------------------------------------------------------------- levels

def _periods(key, df):
    """Open, high, low, close of each period, in order, and the rank of the period of each bar."""
    g = df.groupby(np.asarray(key), sort=True)
    return g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last")).reset_index(drop=True), g.ngroup().to_numpy()


def _month(df):
    t = df["timestamp"].dt
    return t.year * 12 + t.month


def _day(df):
    return trading_day(df)


def _spread(values, rank):
    return np.asarray(values, "float64")[rank]


def prev_month(df):
    b, k = _periods(_month(df), df)
    return tuple(_spread(b[x].shift(), k) for x in ("high", "low", "close"))


def month_open(df):
    b, k = _periods(_month(df), df)
    return _spread(b["open"], k),


@njit(cache=True)
def _window(h, low, inside, day):
    n = len(h)
    a, b = np.full(n, np.nan), np.full(n, np.nan)
    hi = lo = done_hi = done_lo = np.nan
    key = -1
    for i in range(n):
        if key >= 0 and (not inside[i] or day[i] != key):
            done_hi, done_lo, key = hi, lo, -1
        if inside[i]:
            if key < 0:
                key, hi, lo = day[i], h[i], low[i]
            else:
                hi, lo = max(hi, h[i]), min(lo, low[i])
        a[i], b[i] = done_hi, done_lo
    return a, b


def _number(day):
    return ((day.dt.tz_localize(None) if day.dt.tz is not None else day) - pd.Timestamp("1970-01-01")).dt.days.to_numpy("int64")


def monday_range(df):
    return _window(*col(df, "high", "low"), (df["timestamp"].dt.day_of_week == 0).to_numpy(), _number(_day(df)))


def _hours(start, end):
    def fn(df):
        x = clock(df)
        return _window(*col(df, "high", "low"), (x >= start) & (x < end), _number(ny(df).dt.floor("D")))
    return fn


def _busiest(v, n):
    """Position of the busiest of the last n bars, the most recent one when several are equal. -1 before n bars, or when there is no volume at all."""
    out = np.full(len(v), -1, np.int64)
    if len(v) >= n:
        at = np.arange(n - 1, len(v)) - np.argmax(np.lib.stride_tricks.sliding_window_view(v, n)[:, ::-1], axis=1)
        out[n - 1:] = np.where(v[at] > 0, at, -1)
    return out


def volume_bar(df, n=50):
    h, low, v = col(df, "high", "low", "volume")
    at = _busiest(v, int(n))
    return np.where(at >= 0, h[at], np.nan), np.where(at >= 0, low[at], np.nan)


@njit(cache=True)
def _anchored(pv, v, x, n):
    m = len(v)
    out, a, b, on = np.full(m, np.nan), 0.0, 0.0, False
    for i in range(m):
        if not np.isnan(x[i]):
            a, b, on = 0.0, 0.0, True
            for j in range(i - n, i):
                a += pv[j]
                b += v[j]
        if on:
            a += pv[i]
            b += v[i]
            if b > 0:
                out[i] = a / b
    return out


def anchored_vwap(df, n=5):
    h, low, c, v = col(df, "high", "low", "close", "volume")
    top, bot = pivots(df, n)
    pv, n = (h + low + c) / 3 * v, max(1, int(n))
    return _anchored(pv, v, top, n), _anchored(pv, v, bot, n)


def adr_bands(df, days=5):
    b, k = _periods(_day(df), df)
    usual = (b["high"] - b["low"]).rolling(int(days)).mean().shift()
    return _spread(b["open"] + usual, k), _spread(b["open"] - usual, k)


# ---------------------------------------------------------------- context

def _ema(df, n):
    return talib.EMA(col(df, "close"), int(n))


def stack(df, fast=20, mid=50, slow=200):
    a, b, z = (_ema(df, n) for n in (fast, mid, slow))
    return _side((a > b) & (b > z), (a < b) & (b < z))


def pullback(df, n=20, trend=100):
    h, low, c = col(df, "high", "low", "close")
    a, b = _ema(df, n), _ema(df, trend)
    return _side((c > b) & (a > b) & (low <= a) & (c > a), (c < b) & (a < b) & (h >= a) & (c < a))


def ma_distance(df, n=50):
    c = col(df, "close")
    return in_atr(apart(c, _ema(df, n)), atr(df, 14), c),


def ma_slope(df, n=50, lag=5):
    a = _ema(df, n)
    return in_atr(apart(a, _back(a, lag)) / int(lag), atr(df, 14), col(df, "close")),


def vwap_distance(df):
    h, low, c, v = col(df, "high", "low", "close", "volume")
    day = _day(df)
    total = S(v).groupby(day).cumsum().to_numpy()
    return in_atr(apart(c, _div(S((h + low + c) / 3 * v).groupby(day).cumsum().to_numpy(), total)), atr(df, 14), c),


def fall(df, n=250):
    c = df["close"]
    return (100 * (c / c.rolling(int(n)).max() - 1)).to_numpy("float64"),


def climb(df, n=250):
    c = df["close"]
    return (100 * (c / c.rolling(int(n)).min() - 1)).to_numpy("float64"),


def day_move(df):
    b, k = _periods(_day(df), df)
    return 100 * (col(df, "close") / _spread(b["open"], k) - 1),


def day_used(df, days=5):
    b, k = _periods(_day(df), df)
    usual = _spread((b["high"] - b["low"]).rolling(int(days)).mean().shift(), k)
    g = df.groupby(k)
    return 100 * _div((g["high"].cummax() - g["low"].cummin()).to_numpy("float64"), usual),


def _returns(df):
    return np.r_[np.nan, np.diff(np.log(col(df, "close")))]


def ewma_vol(df, decay=0.94):
    return 100 * np.sqrt(S(_returns(df) ** 2).ewm(alpha=1 - min(max(decay, 0.0), 0.999), adjust=False).mean().to_numpy()),


def down_share(df, n=50):
    r = _returns(df)
    low = np.where(np.isnan(r), np.nan, np.where(r < 0, r * r, 0.0))
    return np.clip(100 * _div(S(low).rolling(int(n)).sum().to_numpy(), S(r * r).rolling(int(n)).sum().to_numpy()), 0, 100),


def jump(df, n=50, mult=3.0):
    r = _returns(df)
    usual = _back(S(r).rolling(int(n)).std().to_numpy())
    return _side(r > mult * usual, r < -mult * usual)


def variance_ratio(df, n=100, k=5):
    r, x = _returns(df), np.log(col(df, "close"))
    k = max(2, int(k))
    one = S(r).rolling(int(n)).var(ddof=0).to_numpy()
    return _div(S(x - _back(x, k)).rolling(int(n)).var(ddof=0).to_numpy(), np.where(one > 1e-18, k * one, np.nan)),


@njit(cache=True)
def _track(c, alpha, beta):
    level, slope = np.empty(len(c)), np.empty(len(c))
    a, b = c[0], 0.0
    for i in range(len(c)):
        a += b
        e = c[i] - a
        a += alpha * e
        b += beta * e
        level[i], slope[i] = a, b
    return level, slope


def tracker(df, alpha=0.1, beta=0.01):
    level, slope = _track(col(df, "close"), float(alpha), float(beta))
    return level, 100 * slope / level


def day_trend(df, days=10):
    b, k = _periods(_day(df), df)
    gap = b["close"] - b["close"].rolling(int(days)).mean()
    return _spread(np.sign(gap.where(gap.abs() > 1e-9 * b["close"], 0 * gap)).shift(), k),


def day_colour(df):
    b, k = _periods(_day(df), df)
    return _spread(np.sign(b["close"] - b["open"]).shift(), k),


# ---------------------------------------------------------------- volume

def _usual(v, n):
    return _back(S(v).rolling(int(n)).mean().to_numpy())


def spring(df, n=20, mult=1.0):
    h, low, c, v = col(df, "high", "low", "close", "volume")
    top, bot, busy = _back(S(h).rolling(int(n)).max()), _back(S(low).rolling(int(n)).min()), v > mult * _usual(v, n)
    return _side((low < bot) & (c > bot) & busy, (h > top) & (c < top) & busy)


def stopping(df, n=20, mult=2.0):
    h, low, c, v = col(df, "high", "low", "close", "volume")
    busy, half = v > mult * _usual(v, n), (h + low) / 2
    return _side(busy & (c < _back(c)) & (c > half), busy & (c > _back(c)) & (c < half))


def volume_break(df, n=20, mult=1.5):
    h, low, c, v = col(df, "high", "low", "close", "volume")
    busy = v > mult * _usual(v, n)
    return _side(busy & (c > _back(S(h).rolling(int(n)).max())), busy & (c < _back(S(low).rolling(int(n)).min())))


def campaign(df, n=25):
    c, v = col(df, "close", "volume")
    more = v > _back(v)
    return S(_side(more & (c > _back(c)), more & (c < _back(c)))[0]).rolling(int(n)).sum().to_numpy(),


# ---------------------------------------------------------------- ICT

def candle_range(df):
    h, low, c = col(df, "high", "low", "close")
    a, b = _back(h), _back(low)
    return _side((low < b) & (h <= a) & (c > b), (h > a) & (low >= b) & (c < a))


@njit(cache=True)
def _delivery(o, c):
    out, run, down, up = np.zeros(len(c)), 0, np.nan, np.nan
    for i in range(len(c)):
        if c[i] < o[i] and run >= 0:
            run, down = -1, o[i]
        elif c[i] > o[i] and run <= 0:
            run, up = 1, o[i]
        if c[i] > down:
            out[i], down = 1, np.nan
        elif c[i] < up:
            out[i], up = -1, np.nan
    return out


def delivery(df):
    return _delivery(*col(df, "open", "close")),


@njit(cache=True)
def _rejection(o, c, top, bot, n):
    m = len(c)
    a, b = np.full((m, 4), np.nan), np.full(4, np.nan)
    for i in range(m):
        if not np.isnan(bot[i]) and min(o[i - n], c[i - n]) > bot[i]:
            b[0], b[1] = min(o[i - n], c[i - n]), bot[i]
        if not np.isnan(top[i]) and max(o[i - n], c[i - n]) < top[i]:
            b[2], b[3] = top[i], max(o[i - n], c[i - n])
        if c[i] < b[1]:
            b[0] = b[1] = np.nan
        if c[i] > b[2]:
            b[2] = b[3] = np.nan
        a[i] = b
    return a


def rejection(df, n=5):
    return tuple(_rejection(*col(df, "open", "close"), *pivots(df, n), max(1, int(n))).T)


MACROS = ((153, 180), (243, 270), (530, 550), (590, 610), (650, 670), (710, 730), (790, 820), (915, 945))  # minutes of the day in New York


def macro_hours(df):
    m = np.round(clock(df) * 60)
    return np.any([(m >= a) & (m < b) for a, b in MACROS], axis=0).astype("float64"),


def quarters(df):
    m = (np.round(clock(df) * 60) - 18 * 60) % 1440
    return m // 360 + 1, m % 360 // 90 + 1


def gap_middle(df, size=0.0):
    a, b, c, d = smc.fvg_zone(df, size)
    return (a + b) / 2, (c + d) / 2


def day_bias(df):
    b, k = _periods(_day(df), df)
    h, low, c, h0, l0 = b["high"], b["low"], b["close"], b["high"].shift(), b["low"].shift()
    over, under = h > h0, low < l0
    v = np.select([c > h0, c < l0, over & ~under, under & ~over], [1.0, -1.0, -1.0, 1.0], 0.0)
    return _spread(S(v).where(h0.notna()).shift(), k),


def session_id(df):
    x = clock(df)
    return np.select([(x >= 18) | (x < 2), x < 8, x < 17], [1.0, 2.0, 3.0], 0.0),


def since_open(df):
    return np.round(clock(df) * 60) - 570,


def month_end(df):
    t = df["timestamp"].dt
    return (t.days_in_month - t.day).to_numpy("float64"),


I, T = smc.G, "Time"
LIST = [
    ("PINBAR", "Pin Bar", P, {"ratio": 2.0}, SIDE, False, pinbar),
    ("INSIDEBREAK", "Inside Bar Breakout", P, {}, SIDE, False, inside_break),
    ("FAKEY", "Inside Bar False Breakout", P, {}, SIDE, False, fakey),
    ("TWOBAR", "Two-Bar Reversal", P, {}, SIDE, False, two_bar),
    ("KEYREVERSAL", "Key Reversal Bar", P, {"n": 10}, SIDE, False, key_reversal),
    ("THREEBAR", "Three-Bar Reversal", P, {}, SIDE, False, three_bar),
    ("WICKS", "Wick Pressure %", P, {"n": 10}, ("pressure",), False, wicks),
    ("DOUBLE", "Double Top and Double Bottom", P, {"n": 5, "tol": 0.5}, SIDE, False, double),
    ("HEADSHOULDERS", "Head and Shoulders", P, {"n": 5, "tol": 1.0}, SIDE, False, head_shoulders),
    ("TRIANGLE", "Triangle Breakout", P, {"n": 5}, SIDE, False, triangle),
    ("WEDGE", "Rising and Falling Wedge", P, {"n": 5}, SIDE, False, wedge),
    ("ABCD", "AB = CD Pattern", P, {"n": 5, "tol": 0.15}, SIDE, False, abcd),
    ("FLAG", "Flag Breakout", P, {"n": 10, "pause": 5, "mult": 3.0}, SIDE, False, flag),
    ("BREAKRETEST", "Break and Retest", P, {"n": 5, "wait": 20}, SIDE, False, break_retest),
    ("TRENDLINE", "Automatic Trendlines", P, {"n": 5}, ("resistance", "support"), True, trendline),

    ("SRLEVEL", "Support and Resistance Touched Twice", K, {"n": 5, "tol": 0.5}, ("resistance", "support"), True, shelves),
    ("FIBO", "Fibonacci Retracement of the Last Leg", K, {"n": 5}, ("r382", "r500", "r618"), True, fibo),
    ("FIBOTARGET", "Fibonacci Extension of the Last Leg", K, {"n": 5}, ("t1272", "t1618"), True, fibo_target),
    ("ROUNDNUMBER", "Distance to the Nearest Round Number %", K, {}, ("distance",), False, round_number),
    ("PREVMONTH", "Previous Month High, Low and Close", K, {}, ("high", "low", "close"), True, prev_month),
    ("MONTHOPEN", "Month Open", K, {}, ("open",), True, month_open),
    ("MONDAYRANGE", "Monday Range", K, {}, ("high", "low"), True, monday_range),
    ("LONDONRANGE", "London Session Range", K, {}, ("high", "low"), True, _hours(2, 5)),
    ("NYRANGE", "New York Session Range", K, {}, ("high", "low"), True, _hours(9.5, 16)),
    ("VOLUMEBAR", "High and Low of the Busiest Bar", K, {"n": 50}, ("high", "low"), True, volume_bar),
    ("ANCHOREDVWAP", "VWAP Anchored on the Last Swings", K, {"n": 5}, ("from_high", "from_low"), True, anchored_vwap),
    ("ADRBANDS", "Day Open plus or minus the Average Daily Range", K, {"days": 5}, ("upper", "lower"), True, adr_bands),

    ("RSIDIV", "RSI Divergence", D, {"timeperiod": 14, "n": 5}, SIDE, False, _against(_rsi)),
    ("HIDDENDIV", "Hidden RSI Divergence", D, {"timeperiod": 14, "n": 5}, SIDE, False, _against(_rsi, True)),
    ("MACDDIV", "MACD Divergence", D, {"n": 5}, SIDE, False, _against(_macd)),
    ("STOCHDIV", "Stochastic Divergence", D, {"timeperiod": 14, "n": 5}, SIDE, False, _against(_stoch)),
    ("OBVDIV", "OBV Divergence", D, {"n": 5}, SIDE, False, _against(_obv)),
    ("MFIDIV", "Money Flow Divergence", D, {"timeperiod": 14, "n": 5}, SIDE, False, _against(_mfi)),

    ("MASTACK", "Moving Averages in Order", C, {"fast": 20, "mid": 50, "slow": 200}, SIDE, False, stack),
    ("PULLBACK", "Pullback to the Average in a Trend", C, {"n": 20, "trend": 100}, SIDE, False, pullback),
    ("MADISTANCE", "Distance to the Average, in ATR", C, {"n": 50}, ("distance",), False, ma_distance),
    ("MASLOPE", "Slope of the Average, in ATR per Bar", C, {"n": 50, "lag": 5}, ("slope",), False, ma_slope),
    ("VWAPDIST", "Distance to the Daily VWAP, in ATR", C, {}, ("distance",), False, vwap_distance),
    ("DRAWDOWN", "Fall from the Highest Close %", C, {"n": 250}, ("fall",), False, fall),
    ("RUNUP", "Climb from the Lowest Close %", C, {"n": 250}, ("climb",), False, climb),
    ("DAYMOVE", "Move since the Day Open %", C, {}, ("move",), False, day_move),
    ("DAYUSED", "Share of the Usual Daily Range Already Done %", C, {"days": 5}, ("used",), False, day_used),
    ("DAYTREND", "Daily Trend seen from a Small Chart", C, {"days": 10}, SIDE, False, day_trend),
    ("DAYCOLOR", "Colour of Yesterday's Candle", C, {}, SIDE, False, day_colour),
    ("EWMAVOL", "EWMA Volatility %", C, {"decay": 0.94}, ("vol",), False, ewma_vol),
    ("DOWNSHARE", "Share of the Volatility that is Downside %", C, {"n": 50}, ("share",), False, down_share),
    ("JUMP", "Abnormal Move", C, {"n": 50, "mult": 3.0}, SIDE, False, jump),
    ("VARRATIO", "Variance Ratio", C, {"n": 100, "k": 5}, ("ratio",), False, variance_ratio),
    ("ALPHABETA", "Alpha-Beta Filter", C, {"alpha": 0.1, "beta": 0.01}, ("level", "slope"), True, tracker, ("slope",)),

    ("SPRING", "Wyckoff Spring and Upthrust", W, {"n": 20, "mult": 1.0}, SIDE, False, spring),
    ("STOPVOLUME", "Stopping Volume", W, {"n": 20, "mult": 2.0}, SIDE, False, stopping),
    ("VOLUMEBREAK", "Breakout with Volume", W, {"n": 20, "mult": 1.5}, SIDE, False, volume_break),
    ("CAMPAIGN", "Accumulation minus Distribution Bars", W, {"n": 25}, ("balance",), False, campaign),

    ("CRT", "Candle Range Theory", I, {}, SIDE, False, candle_range),
    ("CISD", "Change in State of Delivery", I, {}, SIDE, False, delivery),
    ("REJECTION", "Rejection Blocks", I, {"n": 5}, ZONE, True, rejection),
    ("FVGMIDDLE", "Middle of the Open Fair Value Gaps", I, {"size": 0.0}, ("bull", "bear"), True, gap_middle),
    ("DAYBIAS", "Daily Bias", I, {}, SIDE, False, day_bias),
    ("MACROTIME", "ICT Macro Minutes", I, {}, ("window",), False, macro_hours),
    ("QUARTERS", "Quarterly Theory Session and 90-Minute Cycle", I, {}, ("session", "cycle"), False, quarters),

    ("SESSIONID", "Trading Session", T, {}, ("session",), False, session_id),
    ("SINCEOPEN", "Minutes since the New York Open", T, {}, ("minutes",), False, since_open),
    ("MONTHEND", "Days Left in the Month", T, {}, ("days",), False, month_end),
]
