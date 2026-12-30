"""Order flow read from bars.

Real order flow needs every trade with its aggressor side. Bars only hold prices and total volume, so what follows estimates it with
published formulas: close location, bulk volume classification (Easley, Lopez de Prado, O'Hara), Amihud, Kyle, Roll, Corwin and Schultz.
Volume must be real: on spot forex most sources only count price changes.
"""
from __future__ import annotations

import math

import numpy as np
import talib
from numba import njit

from .extra import S, atr, col, div, roll, trading_day

F = "Order Flow"


def ohlcv(df):
    return col(df, "open", "high", "low", "close", "volume")


def prior(x, n):
    """Average of the n bars before this one."""
    return S(x).rolling(int(n)).mean().shift().to_numpy()


def _place(df):
    """Where the bar closes in its range: 1 at the high, -1 at the low, exactly 0 in the middle whatever the rounding."""
    _, h, low, c, _ = ohlcv(df)
    x = np.nan_to_num(div(2 * c - h - low, h - low))
    return np.where(np.abs(x) < 1e-9, 0.0, x)


def _delta(df):
    return col(df, "volume") * _place(df)


def delta(df):
    return _delta(df),


def delta_share(df, n=1):
    v = col(df, "volume")
    n = max(1, int(n))
    return 100 * div(talib.SUM(_delta(df), n) if n > 1 else _delta(df), talib.SUM(v, n) if n > 1 else v),


def cvd(df):
    return S(_delta(df)).groupby(trading_day(df).to_numpy()).cumsum().to_numpy(),


def cvd_roll(df, n=50):
    return roll(_delta(df), n, "sum"),


@njit(cache=True)
def _normal(x):
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        if np.isfinite(x[i]):
            out[i] = math.erf(x[i] / math.sqrt(2))
    return out


def _bulk(df, n):
    d = np.r_[np.nan, np.diff(col(df, "close"))]
    return _normal(div(d, roll(d, n, "std")))


def bulk(df, n=50):
    return 100 * _bulk(df, n),


def vpin(df, n=50):
    v, x = col(df, "volume"), np.abs(_bulk(df, n))
    return div(roll(v * x, n, "sum"), roll(np.where(np.isnan(x), np.nan, v), n, "sum")),


def delta_divergence(df, n=20):
    c, d = df["close"], S(np.cumsum(_delta(df)))
    n = int(n)
    dust = 1e-9 * df["volume"].cumsum()  # a running total is never exact
    up = (c < c.rolling(n).min().shift()) & (d > d.rolling(n).min().shift() + dust)
    dn = (c > c.rolling(n).max().shift()) & (d < d.rolling(n).max().shift() - dust)
    return up.to_numpy("float64") - dn.to_numpy("float64"),


def absorption(df, n=20, mult=1.5):
    _, h, low, _, v = ohlcv(df)
    hit = (v > mult * prior(v, n)) & (h - low < prior(h - low, n) * (1 - 1e-9))
    return np.where(hit, np.sign(_place(df)), 0.0),


def effort(df, n=20):
    _, h, low, _, v = ohlcv(df)
    return div(div(v, prior(v, n)), div(h - low, prior(h - low, n))),


def climax(df, n=20, mult=2.0):
    o, h, low, c, v = ohlcv(df)
    return np.where((v > mult * prior(v, n)) & (h - low > mult * prior(h - low, n)), np.sign(c - o), 0.0),


def no_demand(df):
    """A narrow rise on falling volume says -1, a narrow fall on falling volume says 1."""
    c, v, r = df["close"], df["volume"], df["high"] - df["low"]
    quiet = (r < r.shift()) & (v < v.shift()) & (v < v.shift(2))
    return np.where(quiet, -np.sign(c - c.shift()), 0.0),


@njit(cache=True)
def _profile(h, low, v, a, b, bins, area):
    """Point of control and value area of bars a..b-1. The volume of a bar is spread evenly between its low and its high."""
    top, bot = h[a:b].max(), low[a:b].min()
    step = (top - bot) / bins
    total = v[a:b].sum()
    if step <= 0 or total <= 0:
        return np.nan, np.nan, np.nan
    q = np.zeros(bins)
    for i in range(a, b):
        r = h[i] - low[i]
        first = min(bins - 1, int((low[i] - bot) / step + 1e-9))
        if r <= 0:
            q[first] += v[i]
            continue
        for k in range(first, bins):
            x = bot + k * step
            if x >= h[i]:
                break
            q[k] += v[i] * max(0.0, min(h[i], x + step) - max(low[i], x)) / r
    p, most = 0, q.max() * (1 - 1e-9)
    for k in range(bins):  # same volume in several slices: the one nearest to the middle
        if q[k] >= most and (q[p] < most or abs(2 * k + 1 - bins) < abs(2 * p + 1 - bins)):
            p = k
    lo = hi = p
    got = q[p]
    while got < area * total * (1 - 1e-9) and (lo > 0 or hi < bins - 1):
        under = q[lo - 1] if lo > 0 else -1.0
        over = q[hi + 1] if hi < bins - 1 else -1.0
        if over >= under * (1 - 1e-9):
            hi += 1
            got += over
        else:
            lo -= 1
            got += under
    return bot + (p + 0.5) * step, bot + (hi + 1) * step, bot + lo * step


@njit(cache=True)
def _rolling_profile(h, low, v, n, bins, area):
    out = np.full((3, len(h)), np.nan)
    for i in range(n - 1, len(h)):
        out[0, i], out[1, i], out[2, i] = _profile(h, low, v, i - n + 1, i + 1, bins, area)
    return out


@njit(cache=True)
def _daily_profile(h, low, v, day, bins, area):
    out = np.full((3, len(h)), np.nan)
    start, x, y, z = 0, np.nan, np.nan, np.nan
    for i in range(len(h)):
        if i and day[i] != day[i - 1]:
            x, y, z = _profile(h, low, v, start, i, bins, area)
            start = i
        out[0, i], out[1, i], out[2, i] = x, y, z
    return out


def profile(df, n=100, bins=30, area=70.0):
    return tuple(_rolling_profile(*col(df, "high", "low", "volume"), max(2, int(n)), max(3, int(bins)), area / 100))


def day_profile(df, bins=30, area=70.0):
    day = (trading_day(df).astype("int64")).to_numpy()
    return tuple(_daily_profile(*col(df, "high", "low", "volume"), day, max(3, int(bins)), area / 100))


def amihud(df, n=20):
    """Percent of price move per million traded, in the currency of the price."""
    c, v = col(df, "close", "volume")
    move = np.r_[np.nan, np.abs(c[1:] / c[:-1] - 1)] * 100
    return roll(div(move, c * v / 1e6), n),


@njit(cache=True)
def _slope(y, x, v, n):
    out = np.full(len(y), np.nan)
    for i in range(n, len(y)):
        a, b = x[i - n + 1:i + 1], y[i - n + 1:i + 1]
        d = a - a.mean()
        k = (d * d).sum()
        if k > 0:
            out[i] = (d * (b - b.mean())).sum() / k * v[i - n + 1:i + 1].mean()
    return out


def kyle(df, n=50):
    """Price move, in hundredths of a percent, when buyers or sellers hold a whole average bar of volume."""
    c, v = col(df, "close", "volume")
    return _slope(np.r_[0.0, c[1:] / c[:-1] - 1] * 1e4, _delta(df), v, max(3, int(n))),


@njit(cache=True)
def _roll_spread(c, n):
    out = np.full(len(c), np.nan)
    d = np.diff(c)
    for i in range(n + 1, len(c)):
        a, b = d[i - n:i], d[i - n - 1:i - 1]
        k = ((a - a.mean()) * (b - b.mean())).mean()
        out[i] = 200 * math.sqrt(max(0.0, -k)) / c[i]
    return out


def roll_spread(df, n=50):
    return _roll_spread(col(df, "close"), max(3, int(n))),


def corwin(df, n=20):
    h, low = col(df, "high", "low")
    one = np.log(h / low) ** 2
    beta = one[1:] + one[:-1]
    gamma = np.log(np.maximum(h[1:], h[:-1]) / np.minimum(low[1:], low[:-1])) ** 2
    k = 3 - 2 * math.sqrt(2)
    a = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    return roll(np.r_[np.nan, np.maximum(0, 200 * (np.exp(a) - 1) / (1 + np.exp(a)))], n),


def up_volume(df, n=20):
    c, v = col(df, "close", "volume")
    d = np.r_[np.nan, np.diff(c)]
    return 100 * div(roll(np.where(np.isnan(d), np.nan, np.where(d > 0, v, 0.0)), n, "sum"), roll(np.where(np.isnan(d), np.nan, v), n, "sum")),


def time_volume(df, days=10):
    """Volume against its average at the same time of day over the last days."""
    t = df["timestamp"]
    g = df["volume"].groupby((t.dt.hour * 60 + t.dt.minute).to_numpy())
    usual = g.transform(lambda x: x.rolling(int(days)).mean().shift())
    return div(col(df, "volume"), usual.to_numpy("float64")),


@njit(cache=True)
def _weis(c, v, r):
    out = np.full(len(c), np.nan)
    side, last, total = 0, np.nan, 0.0
    for i in range(len(c)):
        if np.isnan(r[i]):
            continue
        if side == 0:
            side, last = 1, c[i]
        if (side > 0 and c[i] < last - r[i]) or (side < 0 and c[i] > last + r[i]):
            side, last, total = -side, c[i], 0.0
        elif (c[i] - last) * side > 0:
            last = c[i]
        total += v[i]
        out[i] = side * total
    return out


def weis(df, mult=2.0):
    c, v = col(df, "close", "volume")
    return _weis(c, v, mult * atr(df, 14)),


LIST = [
    ("DELTA", "Estimated Volume Delta", F, {}, ("delta",), False, delta),
    ("DELTASHARE", "Estimated Delta in % of Volume", F, {"n": 1}, ("share",), False, delta_share),
    ("CVD", "Cumulative Volume Delta of the Day", F, {}, ("cvd",), False, cvd),
    ("CVDROLL", "Cumulative Volume Delta over n Bars", F, {"n": 50}, ("cvd",), False, cvd_roll),
    ("DELTADIV", "Price against Delta Divergence", F, {"n": 20}, ("side",), False, delta_divergence),
    ("BVC", "Bulk Volume Classification", F, {"n": 50}, ("share",), False, bulk),
    ("VPIN", "Order Flow Toxicity (VPIN on Time Bars)", F, {"n": 50}, ("vpin",), False, vpin),
    ("ABSORPTION", "Absorption", F, {"n": 20, "mult": 1.5}, ("side",), False, absorption),
    ("EFFORT", "Effort against Result", F, {"n": 20}, ("ratio",), False, effort),
    ("CLIMAX", "Volume Climax", F, {"n": 20, "mult": 2.0}, ("side",), False, climax),
    ("NODEMAND", "No Demand, No Supply", F, {}, ("side",), False, no_demand),
    ("WEISWAVE", "Weis Wave Volume", F, {"mult": 2.0}, ("wave",), False, weis),
    ("UPVOLUME", "Share of Volume on Rising Bars", F, {"n": 20}, ("share",), False, up_volume),
    ("TIMEVOLUME", "Volume against the Same Time of Day", F, {"days": 10}, ("ratio",), False, time_volume),
    ("VPROFILE", "Rolling Volume Profile", F, {"n": 100, "bins": 30, "area": 70.0}, ("poc", "vah", "val"), True, profile),
    ("DAYPROFILE", "Volume Profile of the Previous Day", F, {"bins": 30, "area": 70.0}, ("poc", "vah", "val"), True, day_profile),
    ("AMIHUD", "Amihud Illiquidity", F, {"n": 20}, ("illiquidity",), False, amihud),
    ("KYLE", "Kyle Price Impact", F, {"n": 50}, ("impact",), False, kyle),
    ("ROLLSPREAD", "Roll Implied Spread %", F, {"n": 50}, ("spread",), False, roll_spread),
    ("CORWIN", "Corwin-Schultz Spread %", F, {"n": 20}, ("spread",), False, corwin),
]
