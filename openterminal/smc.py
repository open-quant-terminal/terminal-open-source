"""ICT and Smart Money Concepts, written from their public definitions.

These ideas are usually drawn by hand, with hindsight. Here each one has a fixed rule and the value at bar i uses bars 0..i only:
a swing is known n bars after it happened, a zone appears when it is confirmed and disappears when price cancels it.
Session times are New York times, daylight saving included.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

from .extra import S, atr, col

G = "ICT and SMC"
ZONE = ("bull_top", "bull_bottom", "bear_top", "bear_bottom")


def pivots(df, n):
    """Price of the swing confirmed at this bar (it happened n bars before), else missing."""
    n = max(1, int(n))
    h, low = df["high"], df["low"]
    top = h.shift(n).where(h.shift(n) == h.rolling(2 * n + 1).max())
    bot = low.shift(n).where(low.shift(n) == low.rolling(2 * n + 1).min())
    return top.to_numpy("float64"), bot.to_numpy("float64")


@njit(cache=True)
def _breaks(c, top, bot):
    """Closes beyond the last swing. Each swing breaks once. bos: with the trend, choch: against it."""
    m = len(c)
    bos, choch, trend = np.zeros(m), np.zeros(m), np.zeros(m)
    hi = lo = np.nan
    t = 0
    for i in range(m):
        if not np.isnan(top[i]):
            hi = top[i]
        if not np.isnan(bot[i]):
            lo = bot[i]
        s = 0
        if c[i] > hi:
            s, hi = 1, np.nan
        elif c[i] < lo:
            s, lo = -1, np.nan
        if s:
            if t == -s:
                choch[i] = s
            else:
                bos[i] = s
            t = s
        trend[i] = t
    return bos, choch, trend


def bos_choch(df, n=5):
    return _breaks(col(df, "close"), *pivots(df, n))


def _displaced(df, n, mult):
    o, h, low, c = col(df, "open", "high", "low", "close")
    size = np.abs(c - o)
    usual = S(size).rolling(int(n)).mean().shift().to_numpy()
    return np.where((size > mult * usual) & (size >= 0.6 * (h - low)), np.sign(c - o), 0.0)


def displacement(df, n=20, mult=2.0):
    return _displaced(df, n, mult),


def shift(df, n=5, mult=1.5):
    turn = bos_choch(df, n)[1]
    return np.where(turn == _displaced(df, 20, mult), turn, 0.0),


@njit(cache=True)
def _starts(c, top, bot, n):
    """Bar of the swing that each break goes beyond, -1 when there is no break."""
    m = len(c)
    out = np.full(m, -1, np.int64)
    hi = lo = np.nan
    a = b = -1
    for i in range(m):
        if not np.isnan(top[i]):
            hi, a = top[i], i - n
        if not np.isnan(bot[i]):
            lo, b = bot[i], i - n
        if c[i] > hi:
            out[i], hi = a, np.nan
        elif c[i] < lo:
            out[i], lo = b, np.nan
    return out


@njit(cache=True)
def _origins(o, h, low, c, s, start):
    """Order block of each break: from the broken swing to the break, take the far extreme, then the last opposite candle up to it. -1 without one."""
    m = len(c)
    out = np.full(m, -1, np.int64)
    for i in range(m):
        if start[i] < 0:
            continue
        k = i
        for j in range(i, start[i] - 1, -1):
            if (s[i] > 0 and low[j] < low[k]) or (s[i] < 0 and h[j] > h[k]):
                k = j
        while k >= start[i] and (c[k] - o[k]) * s[i] >= 0:
            k -= 1
        if k >= start[i]:
            out[i] = k
    return out


def origins(df, n):
    """Side of each break of structure, and the bar of its order block."""
    n = max(1, int(n))
    o, h, low, c = col(df, "open", "high", "low", "close")
    top, bot = pivots(df, n)
    bos, choch, _ = _breaks(c, top, bot)
    return bos + choch, _origins(o, h, low, c, bos + choch, _starts(c, top, bot, n))


@njit(cache=True)
def _blocks(h, low, c, s, origin):
    """Order blocks, and what they become once broken (breakers). Zone: the whole range of the candle of origin."""
    m = len(c)
    ob, br = np.full((4, m), np.nan), np.full((4, m), np.nan)
    a = np.full(4, np.nan)  # bull top, bull bottom, bear top, bear bottom
    b = np.full(4, np.nan)
    for i in range(m):
        if c[i] < b[1]:
            b[0] = b[1] = np.nan
        if c[i] > b[2]:
            b[2] = b[3] = np.nan
        if c[i] < a[1]:  # a broken demand zone turns into supply
            b[2], b[3] = a[0], a[1]
            a[0] = a[1] = np.nan
        if c[i] > a[2]:
            b[0], b[1] = a[2], a[3]
            a[2] = a[3] = np.nan
        j = origin[i]
        if j >= 0:
            if s[i] > 0:
                a[0], a[1] = h[j], low[j]
            else:
                a[2], a[3] = h[j], low[j]
        ob[:, i], br[:, i] = a, b
    return ob, br


def order_block(df, n=5):
    return tuple(_blocks(*col(df, "high", "low", "close"), *origins(df, n))[0])


def breaker(df, n=5):
    return tuple(_blocks(*col(df, "high", "low", "close"), *origins(df, n))[1])


@njit(cache=True)
def _gaps(h, low, c, least):
    """Last open fair value gaps, and the gaps closed through (inversions)."""
    m = len(c)
    fvg, inv = np.full((4, m), np.nan), np.full((4, m), np.nan)
    a = np.full(4, np.nan)
    b = np.full(4, np.nan)
    g = np.full(4, np.nan)  # same gaps, kept after a wick has filled them: only a close through them counts here
    for i in range(m):
        if c[i] < b[1]:
            b[0] = b[1] = np.nan
        if c[i] > b[2]:
            b[2] = b[3] = np.nan
        if c[i] < g[1]:
            b[2], b[3] = g[0], g[1]
            g[0] = g[1] = np.nan
        if c[i] > g[2]:
            b[0], b[1] = g[2], g[3]
            g[2] = g[3] = np.nan
        if low[i] <= a[1]:
            a[0] = a[1] = np.nan
        if h[i] >= a[2]:
            a[2] = a[3] = np.nan
        if i > 1:
            if low[i] - h[i - 2] > least[i]:
                a[0] = g[0] = low[i]
                a[1] = g[1] = h[i - 2]
            if low[i - 2] - h[i] > least[i]:
                a[2] = g[2] = low[i - 2]
                a[3] = g[3] = h[i]
        fvg[:, i], inv[:, i] = a, b
    return fvg, inv


def fvg_zone(df, size=0.0):
    return tuple(_gaps(*col(df, "high", "low", "close"), np.nan_to_num(size * atr(df, 14)))[0])


def inversion(df, size=0.0):
    return tuple(_gaps(*col(df, "high", "low", "close"), np.nan_to_num(size * atr(df, 14)))[1])


@njit(cache=True)
def _balanced(h, low, n):
    m = len(h)
    top, bottom = np.full(m, np.nan), np.full(m, np.nan)
    up, dn = (np.nan, np.nan, -10**9), (np.nan, np.nan, -10**9)
    z0 = z1 = np.nan
    born = -10**9
    for i in range(2, m):
        made = False
        if low[i] > h[i - 2]:
            up, made = (low[i], h[i - 2], i), True
        elif h[i] < low[i - 2]:
            dn, made = (low[i - 2], h[i], i), True
        if made and abs(up[2] - dn[2]) <= n:
            a, b = min(up[0], dn[0]), max(up[1], dn[1])
            if a > b:
                z0, z1, born = a, b, i
        if i - born <= n:
            top[i], bottom[i] = z0, z1
    return top, bottom


def balanced_range(df, n=20):
    return _balanced(*col(df, "high", "low"), int(n))


@njit(cache=True)
def _sweeps(h, low, c, top, bot):
    m = len(c)
    out = np.zeros(m)
    hi = lo = np.nan
    for i in range(m):
        if not np.isnan(top[i]):
            hi = top[i]
        if not np.isnan(bot[i]):
            lo = bot[i]
        up, dn = low[i] < lo, h[i] > hi
        out[i] = (1 if up and c[i] > lo else 0) - (1 if dn and c[i] < hi else 0)
        if up:
            lo = np.nan
        if dn:
            hi = np.nan
    return out


def sweep(df, n=5):
    return _sweeps(*col(df, "high", "low", "close"), *pivots(df, n)),


def turtle_soup(df, n=20):
    """Linda Raschke's rule: the extreme that is taken must be at least four bars old, or it is the same move that goes on."""
    h, low, c, near = df["high"], df["low"], df["close"], min(3, int(n) - 1)
    a, b = h.rolling(int(n)).max().shift(), low.rolling(int(n)).min().shift()
    old_a, old_b = (h.rolling(near).max().shift() < a, low.rolling(near).min().shift() > b) if near else (True, True)
    return (((low < b) & (c > b) & old_b).astype(float) - ((h > a) & (c < a) & old_a).astype(float)).to_numpy(),


@njit(cache=True)
def _equal(h, low, top, bot, near):
    m = len(h)
    a, b = np.full(m, np.nan), np.full(m, np.nan)
    h1 = l1 = hi = lo = np.nan
    for i in range(m):
        if h[i] > hi:
            hi = np.nan
        if low[i] < lo:
            lo = np.nan
        if not np.isnan(top[i]):
            if abs(top[i] - h1) <= near[i]:
                hi = max(top[i], h1)
            h1 = top[i]
        if not np.isnan(bot[i]):
            if abs(bot[i] - l1) <= near[i]:
                lo = min(bot[i], l1)
            l1 = bot[i]
        a[i], b[i] = hi, lo
    return a, b


def equal_levels(df, n=3, tol=0.2):
    return _equal(*col(df, "high", "low"), *pivots(df, n), tol * atr(df, 14))


@njit(cache=True)
def _pools(h, low, top, bot):
    """Nearest swing high above and swing low below that price has not crossed yet, among the last 200."""
    m, size = len(h), 200
    a, b = np.full(m, np.nan), np.full(m, np.nan)
    hs, ls = np.full(size, np.nan), np.full(size, np.nan)
    nh = nl = 0
    for i in range(m):
        for k in range(size):
            if h[i] > hs[k]:
                hs[k] = np.nan
            if low[i] < ls[k]:
                ls[k] = np.nan
        if not np.isnan(top[i]):
            hs[nh % size] = top[i]
            nh += 1
        if not np.isnan(bot[i]):
            ls[nl % size] = bot[i]
            nl += 1
        x, y = np.inf, -np.inf
        for k in range(size):
            if hs[k] < x:
                x = hs[k]
            if ls[k] > y:
                y = ls[k]
        if x < np.inf:
            a[i] = x
        if y > -np.inf:
            b[i] = y
    return a, b


def liquidity(df, n=5):
    return _pools(*col(df, "high", "low"), *pivots(df, n))


@njit(cache=True)
def _legs(top, bot):
    """Last two swing highs, last two swing lows, and 1 when the last swing is a high, -1 when it is a low."""
    m = len(top)
    out = np.full((5, m), np.nan)
    now = np.full(5, np.nan)
    for i in range(m):
        x, y = not np.isnan(top[i]), not np.isnan(bot[i])
        if x:
            now[1], now[0] = now[0], top[i]
        if y:
            now[3], now[2] = now[2], bot[i]
        if x != y:
            now[4] = 1 if x else -1
        out[:, i] = now
    return out


def swing_trend(df, n=5):
    a, a1, b, b1, _ = _legs(*pivots(df, n))
    return ((a > a1) & (b > b1)).astype(float) - ((a < a1) & (b < b1)).astype(float),


def premium(df, n=5):
    a, _, b, _, _ = _legs(*pivots(df, n))
    size = np.where(a > b, a - b, np.nan)
    return np.clip(100 * (col(df, "close") - b) / size, 0, 100),


def entry_zone(df, n=5):
    """62% to 79% retracement of the last leg: a buy zone after a leg up (side 1), a sell zone after a leg down (side -1)."""
    a, _, b, _, side = _legs(*pivots(df, n))
    size = np.where(a > b, a - b, np.nan)
    top = np.where(side > 0, a - 0.62 * size, b + 0.79 * size)
    bottom = np.where(side > 0, a - 0.79 * size, b + 0.62 * size)
    return np.where(np.isnan(side), np.nan, top), np.where(np.isnan(side), np.nan, bottom), np.nan_to_num(side)


def imbalance(df):
    """Bodies that do not overlap while the wicks do."""
    o, h, low, c = col(df, "open", "high", "low", "close")
    top, bot = np.maximum(o, c), np.minimum(o, c)
    out = np.zeros(len(c))
    out[1:] = ((bot[1:] > top[:-1]) & (low[1:] <= h[:-1])).astype(float) - ((top[1:] < bot[:-1]) & (h[1:] >= low[:-1])).astype(float)
    return out,


# ---------------------------------------------------------------- New York clock

def ny(df):
    return df["timestamp"].dt.tz_convert("America/New_York").dt.tz_localize(None)


def clock(df):
    t = ny(df)
    return (t.dt.hour + t.dt.minute / 60).to_numpy("float64")


def killzone(df):
    x = clock(df)
    return np.select([x >= 20, (x >= 2) & (x < 5), (x >= 7) & (x < 10), (x >= 10) & (x < 12)], [1.0, 2.0, 3.0, 4.0], 0.0),


def silver_bullet(df):
    x = np.floor(clock(df))
    return np.select([x == 3, x == 10, x == 14], [1.0, 2.0, 3.0], 0.0),


def midnight(df):
    """Empty on a day whose first bar is not the one of midnight: a Sunday that opens in the evening, a share that opens at 9:30."""
    first = S(clock(df)).groupby(ny(df).dt.floor("D").to_numpy()).transform("first").to_numpy()
    return np.where(first < 1, df["open"].groupby(ny(df).dt.floor("D").to_numpy()).transform("first").to_numpy("float64"), np.nan),


@njit(cache=True)
def _asia(h, low, x, day):
    m = len(h)
    a, b = np.full(m, np.nan), np.full(m, np.nan)
    hi = lo = done_hi = done_lo = np.nan
    key = -1
    for i in range(m):
        inside = x[i] >= 20
        if key >= 0 and (not inside or day[i] != key):  # the session is over
            done_hi, done_lo, key = hi, lo, -1
        if inside:
            if key < 0:
                key, hi, lo = day[i], h[i], low[i]
            else:
                hi, lo = max(hi, h[i]), min(lo, low[i])
        a[i], b[i] = done_hi, done_lo
    return a, b


def asian_range(df):
    """Empty when a bar lasts more than 4 hours: a daily bar dated 20:00 in New York would show the range of its whole day."""
    if len(df) > 1 and df["timestamp"].diff().median() > pd.Timedelta(hours=4):
        return np.full(len(df), np.nan), np.full(len(df), np.nan)
    day = (ny(df).dt.floor("D") - pd.Timestamp("1970-01-01")).dt.days.to_numpy("int64")
    return _asia(*col(df, "high", "low"), clock(df), day)


def judas(df):
    """Asian range crossed then closed back inside, between midnight and 5:00 in New York: later, it is no longer a Judas swing."""
    h, low, c = col(df, "high", "low", "close")
    a, b = asian_range(df)
    up, dn = (low < b) & (c > b), (h > a) & (c < a)
    return np.where(clock(df) < 5, up.astype(float) - dn.astype(float), 0.0),


def _opening(days):
    def fn(df):
        """Prices between the last close and the next open. The trading day starts at 18:00 in New York. The week starts on Sunday at 17:00, when currencies reopen:
        futures, closed until 18:00, get the same gap."""
        t = (ny(df) + pd.Timedelta(hours=7 if days == 7 else 6)).dt.floor("D")
        if days == 7:
            t = t - pd.to_timedelta(t.dt.day_of_week, unit="D")
        new = (t != t.shift()) & (np.arange(len(t)) > 0)
        first, last = df["open"].where(new).ffill(), df["close"].shift().where(new).ffill()
        return np.maximum(first, last).to_numpy("float64"), np.minimum(first, last).to_numpy("float64")
    return fn


LIST = [
    ("BOSCHOCH", "Break of Structure and Change of Character", G, {"n": 5}, ("bos", "choch", "trend"), False, bos_choch),
    ("MSS", "Market Structure Shift with Displacement", G, {"n": 5, "mult": 1.5}, ("side",), False, shift),
    ("SWINGTREND", "Higher Highs and Lows, or Lower", G, {"n": 5}, ("side",), False, swing_trend),
    ("ORDERBLOCK", "Order Blocks", G, {"n": 5}, ZONE, True, order_block),
    ("BREAKER", "Breaker Blocks", G, {"n": 5}, ZONE, True, breaker),
    ("FVGZONE", "Open Fair Value Gaps", G, {"size": 0.0}, ZONE, True, fvg_zone),
    ("IFVG", "Inversion Fair Value Gaps", G, {"size": 0.0}, ZONE, True, inversion),
    ("BPR", "Balanced Price Range", G, {"n": 20}, ("top", "bottom"), True, balanced_range),
    ("VOLIMBALANCE", "Volume Imbalance between Bodies", G, {}, ("side",), False, imbalance),
    ("DISPLACEMENT", "Displacement Candle", G, {"n": 20, "mult": 2.0}, ("side",), False, displacement),
    ("SWEEP", "Liquidity Sweep of a Swing", G, {"n": 5}, ("side",), False, sweep),
    ("TURTLESOUP", "Turtle Soup", G, {"n": 20}, ("side",), False, turtle_soup),
    ("EQHL", "Equal Highs and Equal Lows", G, {"n": 3, "tol": 0.2}, ("high", "low"), True, equal_levels),
    ("LIQUIDITY", "Nearest Untouched Swing High and Low", G, {"n": 5}, ("buy_side", "sell_side"), True, liquidity),
    ("PREMIUM", "Premium and Discount", G, {"n": 5}, ("position",), False, premium),
    ("OTE", "Optimal Trade Entry", G, {"n": 5}, ("top", "bottom", "side"), True, entry_zone, ("side",)),
    ("KILLZONE", "Kill Zones", G, {}, ("zone",), False, killzone),
    ("SILVERBULLET", "Silver Bullet Hours", G, {}, ("window",), False, silver_bullet),
    ("MIDNIGHT", "New York Midnight Open", G, {}, ("open",), True, midnight),
    ("ASIARANGE", "Asian Range", G, {}, ("high", "low"), True, asian_range),
    ("JUDAS", "Judas Swing on the Asian Range", G, {}, ("side",), False, judas),
    ("NWOG", "New Week Opening Gap", G, {}, ("top", "bottom"), True, _opening(7)),
    ("NDOG", "New Day Opening Gap", G, {}, ("top", "bottom"), True, _opening(1)),
]
