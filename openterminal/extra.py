"""Indicators that TA-Lib does not have. Each one is (name, label, group, parameters, outputs, overlay, function, flag outputs).

Same rule as everywhere: the value at bar i uses bars 0..i only. Days and weeks start at 00:00 UTC, and the few hours of a Sunday evening count with Monday (see trading_day).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import talib
from numba import njit

S = pd.Series


def col(df, *names):
    out = tuple(df[c].to_numpy("float64") for c in names)
    return out if len(out) > 1 else out[0]


def hlc(df):
    return col(df, "high", "low", "close")


def apart(a, b, size=None):
    """a - b, exactly 0 when it is only rounding noise: 1e-9 of b, or of the given size."""
    d = a - b
    return np.where(np.abs(d) <= 1e-9 * np.abs(b if size is None else size), 0.0, d)


def roll(x, n, how="mean", **kw):
    return getattr(S(x).rolling(int(n)), how)(**kw).to_numpy()


def after(fn, x, *args):
    """TA-Lib function on a series that starts with missing values."""
    good = np.isfinite(x)
    out = np.full(len(x), np.nan)
    if good.any():
        k = int(good.argmax())
        if len(x) - k > 1:
            out[k:] = fn(np.nan_to_num(x[k:]), *args)
    return out


def ema(x, n):
    return after(talib.EMA, np.asarray(x, "float64"), max(2, int(n)))


def sma(x, n):
    return after(talib.SMA, np.asarray(x, "float64"), max(2, int(n)))


def wma(x, n):
    return after(talib.WMA, np.asarray(x, "float64"), max(2, int(n)))


def div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(b) > 0, a / b, np.nan)


def atr(df, n):
    return talib.ATR(*hlc(df), int(n))


def in_atr(x, unit, c):
    """x counted in average ranges. A range under 1e-8 of the price is a market that stands still: no unit, so no value."""
    return div(x, np.where(unit > 1e-8 * c, unit, np.nan))


def steady(fn, prices, kept=()):
    """Same outputs without the dust of rounding around 0, whose sign would trigger rules on a market that does not move.

    Dust: under 1e-11 of the price for an output in price units, under 1e-9 for a percentage or a ratio. `kept`: numbers of the outputs left alone.
    """
    def f(df, **params):
        size = 1e-11 * np.abs(col(df, "close")) if prices else 1e-9
        return tuple(v if k in kept else np.where(np.abs(v) <= size, 0.0, v) for k, v in enumerate(fn(df, **params)))
    return f


def whole(fn, unit, back=0):
    """Same outputs, empty while they rest on a calendar period whose start is missing from the data: a year that begins in October has no open and no high.

    `back`: 1 when the values come from the period before. A period counts as whole when its first bar comes within 4 days (holidays), 1 for a week.
    """
    def f(df, **params):
        out = fn(df, **params)
        day = (trading_day(df) if unit == "week" else df["timestamp"].dt.floor("D")).dt.tz_convert(None)
        key = day - pd.to_timedelta(day.dt.day_of_week, unit="D") if unit == "week" else day.dt.to_period({"month": "M", "quarter": "Q", "year": "Y"}[unit]).dt.start_time
        if not len(df) or (day.iloc[0] - key.iloc[0]).days <= (1 if unit == "week" else 4):
            return out
        rank = (key != key.shift()).cumsum().to_numpy()
        return tuple(np.where(rank > 1 + back, v, np.nan) for v in out)
    return f


# ---------------------------------------------------------------- levels of the day and of the week

def trading_day(df):
    """Day of each bar, at 00:00 UTC. A Sunday that opens after a closed Saturday belongs to Monday, as on every trading platform and in data.day_bars:
    alone, its two hours would pass for the day before on Monday, and for the end of the week before. A market that never closes keeps its Sunday."""
    t = df["timestamp"]
    day = t.dt.floor("D")
    sunday = (day.dt.day_of_week == 6).to_numpy()
    if not sunday.any():
        return day
    first = sunday & (day != day.shift()).to_numpy()
    late = S(np.where(first, (t.diff() > pd.Timedelta(days=1)).to_numpy("float64"), np.nan)).ffill().to_numpy() == 1
    return day.where(~(sunday & late), day + pd.Timedelta(days=1))


def period(df, unit):
    if unit == "month":
        day = df["timestamp"].dt.floor("D")
        return day - pd.to_timedelta(day.dt.day - 1, unit="D")
    day = trading_day(df)
    if unit == "week":
        return day - pd.to_timedelta(day.dt.day_of_week, unit="D")
    return day


def previous(df, unit="day"):
    """Open, high, low and close of the last finished day or week, repeated on each bar."""
    key = period(df, unit)
    g = df.groupby(key).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).shift()
    return tuple(g[c].reindex(key).to_numpy("float64") for c in ("open", "high", "low", "close"))


def pivot(df):
    _, h, low, c = previous(df)
    p = (h + low + c) / 3
    return p, 2 * p - low, p + h - low, h + 2 * (p - low), 2 * p - h, p - h + low, low - 2 * (h - p)


def fib_pivot(df):
    _, h, low, c = previous(df)
    p, r = (h + low + c) / 3, h - low
    return p, p + .382 * r, p + .618 * r, p + r, p - .382 * r, p - .618 * r, p - r


def camarilla(df):
    _, h, low, c = previous(df)
    r = (h - low) * 1.1
    return c + r / 4, c + r / 2, c - r / 4, c - r / 2


def woodie(df):
    _, h, low, c = previous(df)
    p = (h + low + 2 * c) / 4
    return p, 2 * p - low, p + h - low, 2 * p - h, p - h + low


def demark(df):
    o, h, low, c = previous(df)
    x = np.where(c < o, h + 2 * low + c, np.where(c > o, 2 * h + low + c, h + low + 2 * c))
    return x / 4, x / 2 - low, x / 2 - h


def prev_day(df):
    return previous(df)[1:]


def prev_week(df):
    return previous(df, "week")[1:]


def first_of(unit):
    def f(df):
        return df["open"].groupby(period(df, unit)).transform("first").to_numpy("float64"),
    return f


def day_range(df):
    k = period(df, "day")
    return df["high"].groupby(k).cummax().to_numpy(), df["low"].groupby(k).cummin().to_numpy()


def _minutes(df):
    return (df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute).to_numpy()


def _session_bars(df, start, end):
    """Bars inside the session, and the day it belongs to."""
    m, day = _minutes(df) / 60, df["timestamp"].dt.floor("D")  # the date itself: Sunday evening is its own session
    inside = (m >= start) & (m < end) if start <= end else (m >= start) | (m < end)
    if start > end:  # over midnight: belongs to the day it started
        day = day - pd.to_timedelta((m < end).astype(int), unit="D")
    return inside, day


def session(df, start=7, end=16):
    """High and low of the session: being built while it runs, then kept until the next one."""
    inside, day = _session_bars(df, start, end)
    hi = df["high"].where(inside).groupby(day).cummax()
    lo = df["low"].where(inside).groupby(day).cummin()
    return hi.ffill().to_numpy("float64"), lo.ffill().to_numpy("float64")


def opening_range(df, start=13.5, minutes=30):
    """Known only once the range is over. Empty before that, every day."""
    step = df["timestamp"].diff().median().total_seconds() / 60
    m, day = _minutes(df), df["timestamp"].dt.floor("D")
    inside = (m >= start * 60) & (m < start * 60 + max(minutes, step))
    known = m + step >= start * 60 + max(minutes, step)
    hi = df["high"].where(inside).groupby(day).cummax().groupby(day).ffill().where(known)
    lo = df["low"].where(inside).groupby(day).cummin().groupby(day).ffill().where(known)
    return hi.to_numpy("float64"), lo.to_numpy("float64")


# ---------------------------------------------------------------- volume

def typical(df):
    return (df["high"] + df["low"] + df["close"]) / 3


def _anchored(df, unit):
    k, v, t = period(df, unit), df["volume"], typical(df)
    vol = v.groupby(k).cumsum()
    vol = vol.where(vol > 0)
    mean = (t * v).groupby(k).cumsum() / vol
    var = (t * t * v).groupby(k).cumsum() / vol - mean ** 2
    return mean.to_numpy("float64"), np.sqrt(var.clip(lower=0)).to_numpy("float64")


def vwap_bands(df, mult=2.0):
    m, s = _anchored(df, "day")
    return m, m + mult * s, m - mult * s


def rolling_vwap(df, n=20):
    v = df["volume"]
    return div(roll(typical(df) * v, n, "sum"), roll(v, n, "sum")),


def twap(df):
    x = df[["open", "high", "low", "close"]].mean(axis=1)
    return x.groupby(period(df, "day")).expanding().mean().droplevel(0).sort_index().to_numpy("float64"),


def volume_osc(df, fast=5, slow=10):
    v = col(df, "volume")
    return 100 * div(sma(v, fast) - sma(v, slow), sma(v, slow)),


def vzo(df, n=14):
    c, v = col(df, "close", "volume")
    return 100 * div(ema(np.r_[0, np.sign(np.diff(c))] * v, n), ema(v, n)),


def vw_macd(df, fast=12, slow=26, signal=9):
    c, v = col(df, "close", "volume")

    def vw(n):
        return div(roll(c * v, n, "sum"), roll(v, n, "sum"))
    line = vw(fast) - vw(slow)
    s = ema(line, signal)
    return line, s, line - s


def volume_z(df, n=20):
    v = col(df, "volume")
    return div(v - roll(v, n), roll(v, n, "std")),


def twiggs(df, n=21):
    h, low, c = hlc(df)
    p = np.r_[np.nan, c[:-1]]
    hi, lo = np.fmax(h, p), np.fmin(low, p)
    ad = np.nan_to_num(div(2 * c - hi - lo, hi - lo)) * col(df, "volume")

    def wilder(x):
        return S(x).ewm(alpha=1 / n, adjust=False, min_periods=int(n)).mean().to_numpy()
    return div(wilder(ad), wilder(col(df, "volume"))),


@njit(cache=True)
def _evwma(c, v, total):
    out = np.full(len(c), np.nan)
    last = c[0]
    for i in range(len(c)):
        if total[i] > 0:
            last = ((total[i] - v[i]) * last + v[i] * c[i]) / total[i]
            out[i] = last
    return out


def evwma(df, n=20):
    c, v = col(df, "close", "volume")
    return _evwma(c, v, np.nan_to_num(roll(v, n, "sum"))),


# ---------------------------------------------------------------- momentum

def smi_ergodic(df, long=20, short=5, signal=5):
    d = np.r_[np.nan, np.diff(col(df, "close"))]
    line = 100 * div(ema(ema(d, long), short), ema(ema(np.abs(d), long), short))
    s = ema(line, signal)
    return line, s, line - s


def _sym(x):
    x = S(x)
    return ((x + 2 * x.shift(1) + 2 * x.shift(2) + x.shift(3)) / 6).to_numpy()


def vigor(df, n=10):
    o, h, low, c = col(df, "open", "high", "low", "close")
    r = div(roll(_sym(c - o), n, "sum"), roll(_sym(h - low), n, "sum"))
    return r, _sym(r)


@njit(cache=True)
def _rci(c, n):
    """Correlation of the ranks: equal closes share their average rank, a flat window has no value."""
    out = np.full(len(c), np.nan)
    mid = (n + 1) / 2
    for i in range(n - 1, len(c)):
        both = own = 0.0
        for a in range(n):
            x, rank = c[i - a], 1.0
            for b in range(n):
                y = c[i - b]
                rank += 1.0 if y > x else 0.5 if y == x and a != b else 0.0
            both += (a + 1 - mid) * (rank - mid)
            own += (rank - mid) ** 2
        if own > 0:
            out[i] = 100 * both / np.sqrt(own * n * (n * n - 1) / 12)
    return out


def rci(df, n=9):
    return _rci(col(df, "close"), max(3, int(n))),


@njit(cache=True)
def _laguerre(c, g):
    rsi, line = np.zeros(len(c)), np.zeros(len(c))
    a = b = d = e = c[0]
    for i in range(len(c)):
        a1, b1, d1 = a, b, d
        a = (1 - g) * c[i] + g * a
        b = -g * a + a1 + g * b
        d = -g * b + b1 + g * d
        e = -g * d + d1 + g * e
        up = max(a - b, 0) + max(b - d, 0) + max(d - e, 0)
        dn = max(b - a, 0) + max(d - b, 0) + max(e - d, 0)
        rsi[i] = 100 * up / (up + dn) if up + dn > 0 else 50
        line[i] = (a + 2 * b + 2 * d + e) / 6
    return rsi, line


def laguerre_rsi(df, gamma=0.5):
    return _laguerre(col(df, "close"), min(max(gamma, 0), .99))[0],


def laguerre(df, gamma=0.8):
    h, low, _ = hlc(df)
    return _laguerre((h + low) / 2, min(max(gamma, 0), .99))[1],


@njit(cache=True)
def _trail(x, dist):
    """Line that follows x at a distance and only moves in the direction of the trend."""
    n = len(x)
    line, side = np.full(n, np.nan), np.zeros(n)
    s, last = 0.0, np.nan
    for i in range(n):
        if np.isnan(x[i]) or np.isnan(dist[i]):
            continue
        if np.isnan(last):
            s, last = 1.0, x[i] - dist[i]
        elif x[i] > last:
            last = max(last, x[i] - dist[i]) if s > 0 else x[i] - dist[i]
            s = 1.0
        elif x[i] < last:
            last = min(last, x[i] + dist[i]) if s < 0 else x[i] + dist[i]
            s = -1.0
        line[i], side[i] = last, s
    return line, side


def qqe(df, n=14, smooth=5, factor=4.236):
    r = ema(talib.RSI(col(df, "close"), int(n)), smooth)
    d = ema(ema(np.abs(np.r_[np.nan, np.diff(r)]), 2 * n - 1), 2 * n - 1) * factor
    return r, _trail(r, d)[0]


def ut_bot(df, n=10, mult=1.0):
    return _trail(col(df, "close"), atr(df, n) * mult)


def woodies_cci(df, n=14, turbo=6):
    return talib.CCI(*hlc(df), int(n)), talib.CCI(*hlc(df), int(turbo))


def elder_impulse(df, n=13):
    c = col(df, "close")
    e, m = talib.EMA(c, int(n)), talib.MACD(c)[2]
    a, b = np.r_[np.nan, np.diff(e)], np.r_[np.nan, np.diff(m)]
    return np.where((a > 0) & (b > 0), 1.0, np.where((a < 0) & (b < 0), -1.0, 0.0)),


def rating(df):
    """Average vote of 11 averages and 7 oscillators, from -1 to 1."""
    h, low, c = hlc(df)
    votes = []
    for n in (10, 20, 30, 50, 100):
        for f in (talib.SMA, talib.EMA):
            votes.append(np.sign(apart(c, f(c, n))))
    votes.append(np.sign(apart(c, after(talib.WMA, 2 * talib.WMA(c, 5) - talib.WMA(c, 9), 3))))
    m, (r, k, cci, adx, plus, minus, w) = talib.MACD(c), np.round([  # thresholds must not hang on rounding noise
        talib.RSI(c, 14), talib.STOCH(h, low, c, 14, 3, 0, 3, 0)[0], talib.CCI(h, low, c, 20), talib.ADX(h, low, c, 14), talib.PLUS_DI(h, low, c, 14),
        talib.MINUS_DI(h, low, c, 14), talib.WILLR(h, low, c, 14)], 8)
    votes += [np.where(np.isnan(r), np.nan, np.where(r < 30, 1, np.where(r > 70, -1, 0))), np.where(k < 20, 1, np.where(k > 80, -1, 0)), np.sign(apart(m[0], m[1], c)),
              np.sign(talib.MOM(c, 10)), np.where(cci < -100, 1, np.where(cci > 100, -1, 0)),
              np.where(adx > 20, np.sign(plus - minus), 0),
              np.where(w < -80, 1, np.where(w > -20, -1, 0))]
    v = np.array(votes, float)
    return np.where(np.isnan(v).any(axis=0), np.nan, np.nansum(v, axis=0) / len(v)),


def pmo(df, first=35, second=20, signal=10):
    c = col(df, "close")

    def smooth(x, n):
        return S(x).ewm(alpha=2 / n, adjust=False).mean().to_numpy()
    line = smooth(10 * smooth(np.r_[0, 100 * (c[1:] / c[:-1] - 1)], first), second)
    s = ema(line, signal)
    return line, s, line - s


def rmi(df, n=14, momentum=5):
    d = S(col(df, "close")).diff(int(momentum)).to_numpy()

    def w(x):
        return S(x).ewm(alpha=1 / n, adjust=False, min_periods=int(n)).mean().to_numpy()
    up, dn = w(np.where(np.isnan(d), np.nan, np.clip(d, 0, None))), w(np.where(np.isnan(d), np.nan, np.clip(-d, 0, None)))
    return 100 * div(up, up + dn),


def disparity(df, n=20):
    c = col(df, "close")
    return 100 * (c / talib.SMA(c, int(n)) - 1),


def pfe(df, n=10, smooth=5):
    c = S(col(df, "close"))
    n = int(n)
    d = c - c.shift(n)
    step = np.sqrt((c / c.shift() - 1).mul(100) ** 2 + 1).rolling(n).sum()
    line = 100 * np.sign(d) * np.sqrt((100 * d / c.shift(n)) ** 2 + n * n) / step
    return ema(line.to_numpy(), smooth),


def tii(df, n=60):
    d = col(df, "close") - talib.SMA(col(df, "close"), int(n))
    up, dn = roll(np.where(np.isnan(d), np.nan, np.clip(d, 0, None)), n // 2, "sum"), roll(np.where(np.isnan(d), np.nan, np.clip(-d, 0, None)), n // 2, "sum")
    return 100 * div(up, up + dn),


def random_walk(df, n=14):
    h, low, _ = hlc(df)
    a = roll(talib.TRANGE(*hlc(df)), n)
    root = np.sqrt(n)
    return div(h - S(low).shift(int(n)).to_numpy(), a * root), div(S(h).shift(int(n)).to_numpy() - low, a * root)


def ttm_trend(df, n=6):
    mid = roll((df["high"] + df["low"]) / 2, n)
    return np.nan_to_num(np.sign(apart(col(df, "close"), S(mid).shift().to_numpy()))),


def anchored_mom(df, n=7):
    c = col(df, "close")
    return 100 * div(ema(c, n), sma(c, 2 * int(n) + 1)) - 100,


def bb_squeeze(df, n=20, bands=2.0, channel=1.5):
    """1 while the Bollinger bands are inside the Keltner channel."""
    c = col(df, "close")
    s, m = talib.STDDEV(c, int(n), 1), talib.SMA(c, int(n))
    r = roll(talib.TRANGE(*hlc(df)), n)
    return np.where(np.isnan(m) | np.isnan(r), 0.0, (apart(s * bands, r * channel) < 0).astype(float)),


# ---------------------------------------------------------------- trend lines with a side

def _sides(up, dn):
    """1 after an up event, -1 after a down event, kept in between."""
    return S(np.where(up, 1.0, np.where(dn, -1.0, np.nan))).ffill().fillna(0).to_numpy()


def ssl(df, n=10):
    h, low, c = hlc(df)
    a, b = talib.SMA(h, int(n)), talib.SMA(low, int(n))
    s = _sides(apart(c, a) > 0, apart(c, b) < 0)
    return np.where(s < 0, b, a), np.where(s < 0, a, b), s


def gann_hilo(df, n=3):
    h, low, c = hlc(df)
    a, b = talib.SMA(h, max(2, int(n))), talib.SMA(low, max(2, int(n)))
    s = _sides(apart(c, S(a).shift().to_numpy()) > 0, apart(c, S(b).shift().to_numpy()) < 0)  # the close against the averages of the bar before
    return np.where(s > 0, b, a), s


@njit(cache=True)
def _filter(c, r):
    line = np.full(len(c), np.nan)
    last = np.nan
    for i in range(len(c)):
        if np.isnan(r[i]):
            continue
        if np.isnan(last):
            last = c[i]
        elif c[i] > last + r[i]:
            last = c[i] - r[i]
        elif c[i] < last - r[i]:
            last = c[i] + r[i]
        line[i] = last
    return line


def range_filter(df, n=50, mult=3.0):
    c = col(df, "close")
    line = _filter(c, ema(ema(np.abs(np.r_[np.nan, np.diff(c)]), n), 2 * n - 1) * mult)
    d = np.r_[np.nan, np.diff(line)]
    return line, _sides(d > 0, d < 0)


@njit(cache=True)
def _half(h, low, c, hh, ll, ha, la):
    n = len(c)
    line, side = np.full(n, np.nan), np.zeros(n)
    trend, level, top, floor = 1.0, np.nan, np.inf, -np.inf
    for i in range(1, n):
        if np.isnan(ha[i]):
            continue
        if np.isnan(level):
            level, floor, top = low[i], ll[i], hh[i]
        if trend > 0:  # after a turn, the line starts from where the other side stopped
            floor = max(floor, ll[i])
            if ha[i] < floor - 1e-9 * abs(floor) and c[i] < low[i - 1]:
                trend, top = -1.0, hh[i]
            else:
                level = max(level, floor)
        else:
            top = min(top, hh[i])
            if la[i] > top + 1e-9 * abs(top) and c[i] > h[i - 1]:
                trend, floor = 1.0, ll[i]
            else:
                level = min(level, top)
        line[i], side[i] = level, trend
    return line, side


def half_trend(df, n=2):
    h, low, c = hlc(df)
    n = max(2, int(n))
    return _half(h, low, c, roll(h, n, "max"), roll(low, n, "min"), talib.SMA(h, n), talib.SMA(low, n))


@njit(cache=True)
def _magic(h, low, cci, a):
    line = np.full(len(h), np.nan)
    last = np.nan
    for i in range(len(h)):
        if np.isnan(cci[i]) or np.isnan(a[i]):
            continue
        if cci[i] >= 0:
            x = low[i] - a[i]
            last = x if np.isnan(last) else max(last, x)
        else:
            x = h[i] + a[i]
            last = x if np.isnan(last) else min(last, x)
        line[i] = last
    return line


def trend_magic(df, n=20, period=5, mult=1.0):
    h, low, c = hlc(df)
    k = np.round(talib.CCI(h, low, c, int(n)), 8)  # a price on its average gives 0, not noise
    return _magic(h, low, k, roll(talib.TRANGE(h, low, c), period) * mult), np.where(np.isnan(k), 0.0, np.where(k >= 0, 1.0, -1.0))


# ---------------------------------------------------------------- averages and filters

def gmma(df):
    c = col(df, "close")
    return tuple(talib.EMA(c, n) for n in (3, 5, 8, 10, 12, 15, 30, 35, 40, 45, 50, 60))


def ehma(df, n=20):
    c, n = col(df, "close"), max(4, int(n))
    return ema(2 * ema(c, n // 2) - ema(c, n), max(2, int(np.sqrt(n)))),


def thma(df, n=30):
    c, n = col(df, "close"), max(6, int(n))
    return wma(3 * wma(c, n // 3) - wma(c, n // 2) - wma(c, n), n),


def swma(df, n=10):
    n = max(3, int(n))
    w = np.sin(np.pi * np.arange(1, n + 1) / (n + 1))
    c = col(df, "close")
    out = np.full(len(c), np.nan)
    if len(c) >= n:
        out[n - 1:] = np.convolve(c, w / w.sum(), "valid")
    return out,


def geomean(df, n=20):
    return np.exp(roll(np.log(col(df, "close")), n)),


@njit(cache=True)
def _high_pass(c, a):
    out = np.zeros(len(c))
    for i in range(2, len(c)):
        out[i] = (1 - a / 2) ** 2 * (c[i] - 2 * c[i - 1] + c[i - 2]) + 2 * (1 - a) * out[i - 1] - (1 - a) ** 2 * out[i - 2]
    return out


@njit(cache=True)
def _smooth(x, n):
    a = np.exp(-1.414 * np.pi / n)
    b = 2 * a * np.cos(1.414 * np.pi / n)
    out = np.zeros(len(x))
    for i in range(2, len(x)):
        out[i] = (1 - b + a * a) * (x[i] + x[i - 1]) / 2 + b * out[i - 1] - a * a * out[i - 2]
    return out


def _angle(n):
    w = .707 * 2 * np.pi / max(3, n)
    return (np.cos(w) + np.sin(w) - 1) / np.cos(w)


def decycler(df, n=60):
    c = col(df, "close")
    return c - _high_pass(c, _angle(n)),


def roofing(df, slow=48, fast=10):
    return _smooth(_high_pass(col(df, "close"), _angle(slow)), max(3, fast)),


@njit(cache=True)
def _cyber(p, a):
    n = len(p)
    s, y = p.copy(), np.zeros(n)
    for i in range(3, n):
        s[i] = (p[i] + 2 * p[i - 1] + 2 * p[i - 2] + p[i - 3]) / 6
    for i in range(2, n):
        y[i] = (1 - a / 2) ** 2 * (s[i] - 2 * s[i - 1] + s[i - 2]) + 2 * (1 - a) * y[i - 1] - (1 - a) ** 2 * y[i - 2]
    return y


def cyber_cycle(df, alpha=0.07):
    y = _cyber(((df["high"] + df["low"]) / 2).to_numpy("float64"), alpha)
    return y, np.r_[np.nan, y[:-1]]


def reg_channel(df, n=100, mult=2.0):
    c, n = col(df, "close"), max(3, int(n))
    mid, slope = talib.LINEARREG(c, n), talib.LINEARREG_SLOPE(c, n)
    left = talib.VAR(c, n, 1) - slope ** 2 * (n * n - 1) / 12  # variance not explained by the line
    d = mult * np.sqrt(np.clip(left, 0, None))
    return mid + d, mid, mid - d


# ---------------------------------------------------------------- volatility and statistics

def parkinson(df, n=20):
    h, low, _ = hlc(df)
    return 100 * np.sqrt(roll(np.log(h / low) ** 2, n) / (4 * np.log(2))),


def garman_klass(df, n=20):
    o, h, low, c = col(df, "open", "high", "low", "close")
    return 100 * np.sqrt(np.clip(roll(.5 * np.log(h / low) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2, n), 0, None)),


def yang_zhang(df, n=20):
    o, h, low, c = col(df, "open", "high", "low", "close")
    n = max(3, int(n))
    night, day = np.log(o / np.r_[np.nan, c[:-1]]), np.log(c / o)
    rs = np.log(h / c) * np.log(h / o) + np.log(low / c) * np.log(low / o)
    k = .34 / (1.34 + (n + 1) / (n - 1))
    return 100 * np.sqrt(np.clip(roll(night, n, "var") + k * roll(day, n, "var") + (1 - k) * roll(rs, n), 0, None)),


def hurst(df, n=100):
    """Slope of the spread of log-price moves over 2 to 16 bars. 0.5 for a random walk."""
    x = S(np.log(col(df, "close")))
    lags = np.array([2, 4, 8, 16])
    y = np.array([np.log(np.where((v := x.diff(int(k)).rolling(int(max(n, 20))).std().to_numpy()) > 0, v, np.nan)) for k in lags])
    t = np.log(lags) - np.log(lags).mean()
    return (t[:, None] * y).sum(axis=0) / (t @ t),


def atr_rank(df, n=14, window=100):
    return 100 * S(atr(df, n)).rolling(int(window)).rank(pct=True).to_numpy(),


def vol_ratio(df, fast=10, slow=50):
    r = np.r_[np.nan, np.diff(np.log(col(df, "close")))]
    return div(roll(r, fast, "std"), roll(r, slow, "std")),


def channel_width(df, n=20):
    h, low, c = hlc(df)
    return 100 * (roll(h, n, "max") - roll(low, n, "min")) / c,


def autocorr(df, n=50, lag=1):
    r = S(np.r_[np.nan, np.diff(np.log(col(df, "close")))])
    return r.rolling(int(n)).corr(r.shift(max(1, int(lag)))).to_numpy(),


def entropy(df, n=50):
    """Disorder of the up and down moves, from 0 to 1."""
    c = S(col(df, "close"))
    p = (c.diff() > 0).astype(float).where(c.diff().notna()).rolling(int(n)).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        e = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return np.where(np.isnan(p), np.nan, np.nan_to_num(e)),


# ---------------------------------------------------------------- structure of the bars

@njit(cache=True)
def _count(up, dn):
    a, b = np.zeros(len(up)), np.zeros(len(up))
    for i in range(1, len(up)):
        a[i] = a[i - 1] + 1 if up[i] else 0
        b[i] = b[i - 1] + 1 if dn[i] else 0
    return a, b


def td_setup(df):
    c = S(col(df, "close"))
    return _count((c < c.shift(4)).to_numpy(), (c > c.shift(4)).to_numpy())


def streak(df):
    c = S(col(df, "close"))
    a, b = _count((c > c.shift()).to_numpy(), (c < c.shift()).to_numpy())
    return a - b,


def narrow(df, n=7):
    r = df["high"] - df["low"]
    return (r <= r.rolling(int(n)).min() + 1e-9 * df["close"].abs()).astype(float).to_numpy(),  # 0.3 and 0.3 are the same size, whatever their last digit


def inside(df):
    h, low = df["high"], df["low"]
    return ((h < h.shift()) & (low > low.shift())).astype(float).to_numpy(),


def outside(df):
    h, low = df["high"], df["low"]
    return ((h > h.shift()) & (low < low.shift())).astype(float).to_numpy(),


def fair_gap(df):
    """1 when the low is above the high of two bars before, -1 for the opposite."""
    h, low = df["high"], df["low"]
    return ((low > h.shift(2)).astype(float) - (h < low.shift(2)).astype(float)).to_numpy(),


def swings(df, n=5):
    """Last swing high and low. A swing is known n bars after it happened, never before."""
    n = max(1, int(n))
    h, low = df["high"], df["low"]
    top = h.shift(n).where(h.shift(n) == h.rolling(2 * n + 1).max())
    bot = low.shift(n).where(low.shift(n) == low.rolling(2 * n + 1).min())
    return top.ffill().to_numpy("float64"), bot.ffill().to_numpy("float64")


def structure(df, n=5):
    """1 after a close above the last swing high, -1 after a close below the last swing low."""
    a, b = swings(df, n)
    c = col(df, "close")
    return _sides(c > a, c < b),


def gap(df):
    o, c = df["open"], df["close"]
    return (100 * (o / c.shift() - 1)).to_numpy("float64"),


def body(df):
    o, h, low, c = col(df, "open", "high", "low", "close")
    return np.nan_to_num(100 * div(c - o, h - low)),


# ---------------------------------------------------------------- time

def minute(df):
    return _minutes(df).astype("float64"),


def ny_hour(df):
    t = df["timestamp"].dt.tz_convert("America/New_York")
    return (t.dt.hour + t.dt.minute / 60).to_numpy("float64"),


def month(df):
    return df["timestamp"].dt.month.to_numpy("float64"),


def month_day(df):
    return df["timestamp"].dt.day.to_numpy("float64"),


L, V, M, T, O, A, X, Z = ("Levels", "Volume Indicators", "Momentum Indicators", "Trend", "Overlap Studies", "Statistic Functions", "Volatility Indicators", "Bar Structure")
THREE = ("line", "signal", "histogram")
LIST = [
    ("PIVOT", "Classic Pivot Points", L, {}, ("pivot", "r1", "r2", "r3", "s1", "s2", "s3"), True, pivot),
    ("PIVOTFIB", "Fibonacci Pivot Points", L, {}, ("pivot", "r1", "r2", "r3", "s1", "s2", "s3"), True, fib_pivot),
    ("CAMARILLA", "Camarilla Pivot Points", L, {}, ("r3", "r4", "s3", "s4"), True, camarilla),
    ("WOODIE", "Woodie Pivot Points", L, {}, ("pivot", "r1", "r2", "s1", "s2"), True, woodie),
    ("DEMARK", "DeMark Pivot Points", L, {}, ("pivot", "r1", "s1"), True, demark),
    ("PREVDAY", "Previous Day High, Low, Close", L, {}, ("high", "low", "close"), True, prev_day),
    ("PREVWEEK", "Previous Week High, Low, Close", L, {}, ("high", "low", "close"), True, prev_week),
    ("DAYOPEN", "Open of the Day", L, {}, ("open",), True, first_of("day")),
    ("WEEKOPEN", "Open of the Week", L, {}, ("open",), True, first_of("week")),
    ("DAYRANGE", "High and Low of the Day so far", L, {}, ("high", "low"), True, day_range),
    ("SESSION", "Session High and Low", L, {"start": 7, "end": 16}, ("high", "low"), True, session),
    ("OPENRANGE", "Opening Range", L, {"start": 13.5, "minutes": 30}, ("high", "low"), True, opening_range),
    ("SWING", "Last Swing High and Low", L, {"n": 5}, ("high", "low"), True, swings),
    ("WEEKVWAP", "Weekly VWAP", V, {}, ("vwap",), True, lambda df: _anchored(df, "week")[:1]),
    ("MONTHVWAP", "Monthly VWAP", V, {}, ("vwap",), True, lambda df: _anchored(df, "month")[:1]),
    ("VWAPBANDS", "Daily VWAP Bands", V, {"mult": 2.0}, ("vwap", "upper", "lower"), True, vwap_bands),
    ("RVWAP", "Rolling VWAP", V, {"n": 20}, ("vwap",), True, rolling_vwap),
    ("TWAP", "Daily TWAP", V, {}, ("twap",), True, twap),
    ("EVWMA", "Elastic Volume Weighted Average", V, {"n": 20}, ("evwma",), True, evwma),
    ("VOLOSC", "Volume Oscillator", V, {"fast": 5, "slow": 10}, ("vo",), False, volume_osc),
    ("VZO", "Volume Zone Oscillator", V, {"n": 14}, ("vzo",), False, vzo),
    ("VWMACD", "Volume Weighted MACD", V, {"fast": 12, "slow": 26, "signal": 9}, THREE, False, vw_macd),
    ("VOLUMEZ", "Volume Z-Score", V, {"n": 20}, ("z",), False, volume_z),
    ("TWIGGS", "Twiggs Money Flow", V, {"n": 21}, ("tmf",), False, twiggs),
    ("SMIERGODIC", "SMI Ergodic Oscillator", M, {"long": 20, "short": 5, "signal": 5}, THREE, False, smi_ergodic),
    ("VIGOR", "Relative Vigor Index", M, {"n": 10}, ("line", "signal"), False, vigor),
    ("RCI", "Rank Correlation Index", M, {"n": 9}, ("rci",), False, rci),
    ("LAGUERRERSI", "Laguerre RSI", M, {"gamma": 0.5}, ("rsi",), False, laguerre_rsi),
    ("QQE", "Quantitative Qualitative Estimation", M, {"n": 14, "smooth": 5, "factor": 4.236}, ("line", "signal"), False, qqe),
    ("WOODIESCCI", "Woodies CCI", M, {"n": 14, "turbo": 6}, ("cci", "turbo"), False, woodies_cci),
    ("ELDERIMPULSE", "Elder Impulse System", M, {"n": 13}, ("side",), False, elder_impulse),
    ("RATING", "Technical Rating", M, {}, ("rating",), False, rating),
    ("PMO", "Price Momentum Oscillator", M, {"first": 35, "second": 20, "signal": 10}, THREE, False, pmo),
    ("RMI", "Relative Momentum Index", M, {"n": 14, "momentum": 5}, ("rmi",), False, rmi),
    ("DISPARITY", "Disparity Index", M, {"n": 20}, ("disparity",), False, disparity),
    ("PFE", "Polarized Fractal Efficiency", M, {"n": 10, "smooth": 5}, ("pfe",), False, pfe),
    ("TII", "Trend Intensity Index", M, {"n": 60}, ("tii",), False, tii),
    ("RWI", "Random Walk Index", M, {"n": 14}, ("up", "down"), False, random_walk),
    ("AMOM", "Anchored Momentum", M, {"n": 7}, ("amom",), False, anchored_mom),
    ("SSL", "SSL Channel", T, {"n": 10}, ("up", "down", "side"), True, ssl, ("side",)),
    ("GANNHILO", "Gann HiLo Activator", T, {"n": 3}, ("line", "side"), True, gann_hilo, ("side",)),
    ("UTBOT", "ATR Trailing Stop (UT Bot)", T, {"n": 10, "mult": 1.0}, ("line", "side"), True, ut_bot, ("side",)),
    ("RANGEFILTER", "Range Filter", T, {"n": 50, "mult": 3.0}, ("line", "side"), True, range_filter, ("side",)),
    ("HALFTREND", "HalfTrend", T, {"n": 2}, ("line", "side"), True, half_trend, ("side",)),
    ("TRENDMAGIC", "Trend Magic", T, {"n": 20, "period": 5, "mult": 1.0}, ("line", "side"), True, trend_magic, ("side",)),
    ("TTMTREND", "TTM Trend", T, {"n": 6}, ("side",), False, ttm_trend),
    ("GMMA", "Guppy Multiple Moving Averages", O, {}, tuple(f"ema{n}" for n in (3, 5, 8, 10, 12, 15, 30, 35, 40, 45, 50, 60)), True, gmma),
    ("EHMA", "Exponential Hull Moving Average", O, {"n": 20}, ("ehma",), True, ehma),
    ("THMA", "Triple Hull Moving Average", O, {"n": 30}, ("thma",), True, thma),
    ("SWMA", "Sine Weighted Moving Average", O, {"n": 10}, ("swma",), True, swma),
    ("GEOMEAN", "Geometric Moving Average", O, {"n": 20}, ("gma",), True, geomean),
    ("LAGUERRE", "Laguerre Filter", O, {"gamma": 0.8}, ("line",), True, laguerre),
    ("DECYCLER", "Ehlers Decycler", O, {"n": 60}, ("line",), True, decycler),
    ("REGCHANNEL", "Linear Regression Channel", "Channels", {"n": 100, "mult": 2.0}, ("upper", "middle", "lower"), True, reg_channel),
    ("ROOFING", "Ehlers Roofing Filter", "Cycle Indicators", {"slow": 48, "fast": 10}, ("roof",), False, roofing),
    ("CYBERCYCLE", "Ehlers Cyber Cycle", "Cycle Indicators", {"alpha": 0.07}, ("cycle", "trigger"), False, cyber_cycle),
    ("SQUEEZE", "Bollinger inside Keltner", X, {"n": 20, "bands": 2.0, "channel": 1.5}, ("on",), False, bb_squeeze),
    ("PARKINSON", "Parkinson Volatility %", X, {"n": 20}, ("vol",), False, parkinson),
    ("GARMANKLASS", "Garman-Klass Volatility %", X, {"n": 20}, ("vol",), False, garman_klass),
    ("YANGZHANG", "Yang-Zhang Volatility %", X, {"n": 20}, ("vol",), False, yang_zhang),
    ("ATRRANK", "ATR Percentile", X, {"n": 14, "window": 100}, ("rank",), False, atr_rank),
    ("VOLRATIO", "Fast / Slow Volatility", X, {"fast": 10, "slow": 50}, ("ratio",), False, vol_ratio),
    ("WIDTH", "Donchian Width %", X, {"n": 20}, ("width",), False, channel_width),
    ("HURST", "Hurst Exponent", A, {"n": 100}, ("hurst",), False, hurst),
    ("AUTOCORR", "Autocorrelation of Returns", A, {"n": 50, "lag": 1}, ("corr",), False, autocorr),
    ("ENTROPY", "Entropy of Moves", A, {"n": 50}, ("entropy",), False, entropy),
    ("TDSETUP", "TD Sequential Setup Count", Z, {}, ("buy", "sell"), False, td_setup),
    ("STREAK", "Bars in a Row", Z, {}, ("streak",), False, streak),
    ("NARROW", "Narrowest Range (NR7)", Z, {"n": 7}, ("hit",), False, narrow),
    ("INSIDE", "Inside Bar", Z, {}, ("hit",), False, inside),
    ("OUTSIDE", "Outside Bar", Z, {}, ("hit",), False, outside),
    ("FVG", "Fair Value Gap", Z, {}, ("side",), False, fair_gap),
    ("STRUCTURE", "Market Structure Break", Z, {"n": 5}, ("side",), False, structure),
    ("GAP", "Opening Gap %", Z, {}, ("gap",), False, gap),
    ("BODY", "Body Share of the Bar %", Z, {}, ("body",), False, body),
    ("MINUTE", "Minute of the Day (UTC)", "Time", {}, ("minute",), False, minute),
    ("NYHOUR", "New York Hour", "Time", {}, ("hour",), False, ny_hour),
    ("MONTHDAY", "Day of the Month", "Time", {}, ("day",), False, month_day),
    ("MONTH", "Month", "Time", {}, ("month",), False, month),
]
