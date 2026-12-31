"""VWAP, opening ranges, sessions, levels and calendar.

Times are bar opening times. A session is known by the clock of its own city, daylight saving included. Levels of a finished period
appear on the first bar after it. "Period" values of a week, a month or a year use UTC dates, weeks start on Monday.
"""
# ruff: noqa: E501  (one line of text per indicator)
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

from ..extra import S, atr, col, div, in_atr
from ..extra import trading_day as real_day
from . import Entry

NY, LON, FRA, TOK, UTC = "America/New_York", "Europe/London", "Europe/Berlin", "Asia/Tokyo", "UTC"
DAY, WEEK = 1440, 10080
# city clock, minute of the opening, length in minutes
CASH, LONDON, FRANKFURT = (NY, 570, 390), (LON, 480, 510), (FRA, 480, 570)
ASIA, GLOBEX, TOKYO = (NY, 1200, 240), (NY, 1080, 1380), (TOK, 540, 390)
FUTURES_WEEK = (NY, 3 * DAY + 1080, 5 * DAY - 60)  # Sunday 18:00 to Friday 17:00


# ---------------------------------------------------------------- clock and periods

def local(df, zone=UTC):
    """Minutes since 1970 on the wall clock of the city."""
    t = df["timestamp"].dt.tz_convert(zone).dt.tz_localize(None).to_numpy()
    return t.astype("datetime64[m]").astype("int64")


def step(df):
    m = local(df)
    return float(np.median(np.diff(m))) if len(m) > 1 else 0.0


def parts(m):
    """Year, month, day of the month of each minute."""
    d = m.astype("datetime64[m]")
    months = d.astype("datetime64[M]")
    n = months.astype("int64")
    return 1970 + n // 12, n % 12 + 1, (d.astype("datetime64[D]") - months.astype("datetime64[D]")).astype("int64") + 1


def weekday(m):
    return (m // DAY + 3) % 7


def period(df, unit):
    m = local(df)
    if unit in ("month", "quarter", "year"):
        y, mo, _ = parts(m)
        return {"month": y * 12 + mo, "quarter": y * 4 + (mo - 1) // 3, "year": y}[unit]
    if unit == "hour":
        return m // 60
    d = local(df.assign(timestamp=real_day(df))) // DAY
    return d if unit == "day" else (d + 3) // 7


def rank(key):
    """0 for the first run of equal keys, 1 for the next one..."""
    return np.cumsum(np.r_[0, np.diff(key) != 0]).astype("int64")


def candles(df, unit):
    """Open, high, low, close of each period, and the rank of the period of each bar."""
    k = rank(period(df, unit))
    a = np.flatnonzero(np.r_[True, np.diff(k) != 0])
    o, h, low, c = col(df, "open", "high", "low", "close")
    return o[a], np.maximum.reduceat(h, a), np.minimum.reduceat(low, a), c[np.r_[a[1:], len(c)] - 1], k


def pick(x, k):
    """Value number k, missing when there is none."""
    x = np.asarray(x, "float64")
    return np.where((k >= 0) & (k < len(x)), x[np.clip(k, 0, max(0, len(x) - 1))], np.nan) if len(x) else np.full(len(k), np.nan)


def before(df, unit):
    o, h, low, c, k = candles(df, unit)
    return tuple(pick(x, k - 1) for x in (o, h, low, c))


def sessions(df, place, every=DAY, most=240):
    """(date of the session, minutes since its opening, bar inside, number of the last session started)."""
    zone, start, length = place
    m = local(df, zone) - start
    key, since = m // every, m % every
    inside = (since < length) & (step(df) <= most)
    new, i = np.zeros(len(m), "int64"), np.flatnonzero(inside)
    new[i] = np.r_[True, np.diff(key[i]) != 0][:len(i)]
    return key, since, inside, np.cumsum(new) - 1


def session_candles(df, place, every=DAY, most=240):
    _, _, inside, k = sessions(df, place, every, most)
    i = np.flatnonzero(inside)
    if not len(i):
        return (np.empty(0),) * 4 + (k, inside)
    o, h, low, c = (x[i] for x in col(df, "open", "high", "low", "close"))
    a = np.flatnonzero(np.r_[True, np.diff(k[i]) != 0])
    return o[a], np.maximum.reduceat(h, a), np.minimum.reduceat(low, a), c[np.r_[a[1:], len(c)] - 1], k, inside


def last_session(place, what="hl"):
    def fn(df):
        o, h, low, c, k, inside = session_candles(df, place)
        return tuple(pick({"o": o, "h": h, "l": low, "c": c}[x], k - inside) for x in what)
    return fn


@njit(cache=True)
def _run(k, h, low, use):
    """Highest and lowest since the start of the group, on the chosen bars."""
    m = len(h)
    a, b, hi, lo = np.full(m, np.nan), np.full(m, np.nan), np.nan, np.nan
    for i in range(m):
        if i == 0 or k[i] != k[i - 1]:
            hi = lo = np.nan
        if use[i]:
            hi, lo = h[i] if np.isnan(hi) else max(hi, h[i]), low[i] if np.isnan(lo) else min(lo, low[i])
        a[i], b[i] = hi, lo
    return a, b


# ---------------------------------------------------------------- VWAP

def typical(df):
    h, low, c = col(df, "high", "low", "close")
    return (h + low + c) / 3


@njit(cache=True)
def _vwap(k, p, v):
    """Weighted mean and deviation since the start of the group. Group -1: nothing."""
    m = len(p)
    a, b = np.full(m, np.nan), np.full(m, np.nan)
    w = mean = s = 0.0
    for i in range(m):
        if i == 0 or k[i] != k[i - 1]:
            w = mean = s = 0.0
        if k[i] < 0:
            continue
        if v[i] > 0:
            if w == 0:
                mean = p[i]  # exact, no rounding noise in the deviation
            w += v[i]
            d = p[i] - mean
            mean += d * v[i] / w
            s += v[i] * d * (p[i] - mean)
        if w > 0:
            a[i], b[i] = mean, np.sqrt(max(0.0, s / w))
    return a, b


def vwap_by(df, unit="day"):
    return _vwap(rank(period(df, unit)), typical(df), col(df, "volume"))


def from_open(place):
    def fn(df):
        return _vwap(sessions(df, place)[3], typical(df), col(df, "volume"))[0],
    return fn


def from_period(unit):
    return lambda df: (vwap_by(df, unit)[0],)


def _seven(w, s):
    return w, w + s, w - s, w + 2 * s, w - 2 * s, w + 3 * s, w - 3 * s


def bands_period(unit):
    return lambda df: _seven(*vwap_by(df, unit))


def bands_cash(df):
    _, _, inside, k = sessions(df, CASH)
    return _seven(*(np.where(inside, x, np.nan) for x in _vwap(k, typical(df), col(df, "volume"))))


@njit(cache=True)
def _rolling(p, v, n):
    m = len(p)
    a, b = np.full(m, np.nan), np.full(m, np.nan)
    for i in range(n - 1, m):
        w = x = s = 0.0
        for j in range(i - n + 1, i + 1):
            w += v[j]
            x += v[j] * (p[j] - p[i])
        if w > 0:
            x = p[i] + x / w
            for j in range(i - n + 1, i + 1):
                s += v[j] * (p[j] - x) ** 2
            a[i], b[i] = x, np.sqrt(s / w)
    return a, b


def bands_rolling(df, n=50):
    return _seven(*_rolling(typical(df), col(df, "volume"), max(2, int(n))))


@njit(cache=True)
def _since_top(x, p, v, n):
    """VWAP since the highest x of the last n bars, the latest one when equal."""
    m = len(p)
    out, pv, vv, top = np.full(m, np.nan), np.zeros(m + 1), np.zeros(m + 1), -1
    for i in range(m):
        pv[i + 1], vv[i + 1] = pv[i] + (p[i] - p[0]) * v[i], vv[i] + v[i]
        if top < i - n + 1 or top < 0:
            top = max(0, i - n + 1)
            for j in range(top, i + 1):
                if x[j] >= x[top]:
                    top = j
        elif x[i] >= x[top]:
            top = i
        w = vv[i + 1] - vv[top]
        if i >= n - 1 and w > 0:
            out[i] = p[0] + (pv[i + 1] - pv[top]) / w
    return out


def vwap_busy(df, n=50):
    v = col(df, "volume")
    return _since_top(v, typical(df), v, max(2, int(n))),


def vwap_extreme(df, n=200):
    h, low, v = col(df, "high", "low", "volume")
    p, n = typical(df), max(2, int(n))
    return _since_top(h, p, v, n), _since_top(-low, p, v, n)


def vwap_gap(df, size=0.5):
    o, c = col(df, "open", "close")
    if step(df) > 240:
        g, start = 100 * (o / S(c).shift().to_numpy() - 1), np.ones(len(c), bool)
    else:
        a, _, _, z, k, _ = session_candles(df, CASH)
        g = pick(100 * (a / np.r_[np.nan, z[:-1]] - 1) if len(a) else a, k)
        start = np.diff(k, prepend=-1) != 0
    return _vwap(np.cumsum(start & (np.abs(g) >= size)) - 1, typical(df), col(df, "volume"))[0],


def vwap_days(df, days=5):
    """VWAP since the start of the day that opened days - 1 days ago."""
    k, v, days = rank(period(df, "day")), col(df, "volume"), max(1, int(days))
    first, p = np.flatnonzero(np.r_[True, np.diff(k) != 0]), typical(df)
    pv, vv = np.r_[0, np.cumsum((p - p[0]) * v)], np.r_[0, np.cumsum(v)]
    a = first[np.maximum(k - days + 1, 0)]
    i = np.arange(1, len(v) + 1)
    return np.where(k >= days - 1, p[0] + div(pv[i] - pv[a], vv[i] - vv[a]), np.nan),


def vwap_before(unit):
    def fn(df):
        k, w = rank(period(df, unit)), vwap_by(df, unit)[0]
        return pick(w[np.flatnonzero(np.r_[np.diff(k) != 0, True])], k - 1),
    return fn


def _wide(s, w):
    return s > 1e-7 * w


def vwap_z(df):
    w, s = vwap_by(df)
    return div(col(df, "close") - w, np.where(_wide(s, w), s, 0)),


def vwap_slope(df, lag=5):
    lag, k, w = max(1, int(lag)), S(rank(period(df, "day"))), S(vwap_by(df)[0])
    return in_atr((w - w.shift(lag)).where(k == k.shift(lag)).to_numpy() / lag, atr(df, 14), col(df, "close")),


def _place(c, w):
    """1 above the line, -1 below, 0 on it or unknown."""
    d = c - w
    return (d > 1e-9 * w).astype("float64") - (d < -1e-9 * w)


@njit(cache=True)
def _reclaim(k, side, n):
    out, run, last = np.zeros(len(side)), 0, 0.0
    for i in range(len(side)):
        if i == 0 or k[i] != k[i - 1]:
            run, last = 0, 0.0
        if side[i] != last:
            if side[i] != 0 and last == -side[i] and run >= n:
                out[i] = side[i]
            run, last = 0, side[i]
        run += 1
    return out


def reclaim(df, n=3):
    return _reclaim(rank(period(df, "day")), _place(col(df, "close"), vwap_by(df)[0]), max(1, int(n))),


def reject(df):
    h, low, c = col(df, "high", "low", "close")
    k, w = rank(period(df, "day")), vwap_by(df)[0]
    p = _place(c, w)
    old = np.where(np.diff(k, prepend=-1) == 0, np.r_[0, p[:-1]], 0)
    return ((old > 0) & (p > 0) & (low <= w)).astype("float64") - ((old < 0) & (p < 0) & (h >= w)),


@njit(cache=True)
def _touch(k, h, low, c, w, a, away):
    out, far, done = np.zeros(len(c)), 0, False
    for i in range(len(c)):
        if i == 0 or k[i] != k[i - 1]:
            far, done = 0, False
        if done or not a[i] > 0:
            continue
        if far > 0 and low[i] <= w[i] or far < 0 and h[i] >= w[i]:
            out[i], done = far, True
        elif far == 0:
            d = c[i] - w[i]
            far = 1 if d >= away * a[i] else -1 if d <= -away * a[i] else 0
    return out


def touch(df, away=1.0):
    return _touch(rank(period(df, "day")), *col(df, "high", "low", "close"), vwap_by(df)[0], atr(df, 14), max(0.01, float(away))),


def above_share(df):
    w, k = vwap_by(df)[0], rank(period(df, "day"))
    known = np.isfinite(w)
    up = S(_place(col(df, "close"), w) > 0).astype("float64").groupby(k).cumsum().to_numpy()
    return 100 * div(up, np.where(known, S(known.astype("float64")).groupby(k).cumsum().to_numpy(), 0)),


def vwap_twap(df):
    k = rank(period(df, "day"))
    x = S(sum(col(df, "open", "high", "low", "close")) / 4).groupby(k)
    return 100 * (vwap_by(df)[0] / (x.cumsum().to_numpy() / (x.cumcount().to_numpy() + 1)) - 1),


def vwap_mean(df, n=20):
    return S(vwap_by(df)[0]).rolling(max(2, int(n))).mean().to_numpy(),


def band_touch(df, mult=2.0):
    h, low, c = col(df, "high", "low", "close")
    w, s = vwap_by(df)
    ok, up, dn = _wide(s, w), w + mult * s, w - mult * s
    return (ok & (low <= dn) & (c > dn)).astype("float64") - (ok & (h >= up) & (c < up)),


@njit(cache=True)
def _crosses(k, side):
    out, n, last = np.zeros(len(side)), 0, 0.0
    for i in range(len(side)):
        if i == 0 or k[i] != k[i - 1]:
            n, last = 0, 0.0
        if side[i] != 0:
            n += last == -side[i]
            last = side[i]
        out[i] = n
    return out


def crosses(df):
    return _crosses(rank(period(df, "day")), _place(col(df, "close"), vwap_by(df)[0])),


def vwap_stack(df):
    c = col(df, "close")
    x = sum(_place(c, vwap_by(df, u)[0]) for u in ("day", "week", "month"))
    return (x == 3).astype("float64") - (x == -3),


def vwap_width(df):
    w, s = vwap_by(df)
    return 100 * div(2 * np.where(_wide(s, w) | np.isnan(s), s, 0), w),


# ---------------------------------------------------------------- opening ranges

def opening(df, place, minutes):
    """High and low of the first minutes, once they are over. Also: group, window, bars after it, minutes since the opening."""
    size = step(df)
    key, since, _, _ = sessions(df, place)
    k, wide = rank(key), max(min(max(int(minutes), 1), 720), size)
    inside = (since < wide) & (size <= 240)
    hi, lo = _run(k, *col(df, "high", "low"), inside)
    known = since + size >= wide
    return np.where(known, hi, np.nan), np.where(known, lo, np.nan), k, inside, ~inside, since


def first_minutes(place):
    return lambda df, minutes=30: opening(df, place, minutes)[:2]


def balance(df):
    return opening(df, CASH, 60)[:2]


def balance_targets(df):
    hi, lo = balance(df)
    r = hi - lo
    return hi + r / 2, lo - r / 2, hi + r, lo - r, hi + 2 * r, lo - 2 * r


def range_targets(df, minutes=30, first=1.0, second=2.0):
    hi, lo = opening(df, CASH, minutes)[:2]
    r = hi - lo
    return hi + first * r, lo - first * r, hi + second * r, lo - second * r


def range_middle(df, minutes=30):
    hi, lo = opening(df, CASH, minutes)[:2]
    return (hi + lo) / 2,


def range_width(df, minutes=30, days=10):
    hi, lo = opening(df, CASH, minutes)[:2]
    _, h, low, _, k, inside = session_candles(df, CASH)
    usual = S(h - low).rolling(max(1, int(days))).mean().to_numpy()
    return 100 * div(hi - lo, np.nan_to_num(pick(usual, k - inside))),


@njit(cache=True)
def _breaks(k, live, h, low, c, v, hi, lo, usual, mult):
    m = len(c)
    state, first, busy, again, failed = np.full(m, np.nan), np.zeros(m), np.zeros(m), np.zeros(m), np.zeros(m)
    side, wait, done, tested = 0, False, False, False
    for i in range(m):
        if i == 0 or k[i] != k[i - 1]:
            side, wait, done, tested = 0, False, False, False
        if np.isnan(hi[i]):
            continue
        if live[i]:
            s = 1 if c[i] > hi[i] else -1 if c[i] < lo[i] else 0
            if s and not done and usual[i] > 0 and v[i] >= mult * usual[i]:
                busy[i], done = s, True
            if side == 0:
                if s:
                    side, first[i], wait = s, s, True
            elif wait and s != side:
                failed[i], wait = -side, False
            elif wait and not tested and (low[i] <= hi[i] if side > 0 else h[i] >= lo[i]):
                again[i], tested = side, True
        state[i] = side
    return state, first, busy, again, failed


def breaks(number, place=CASH, until=None):
    def fn(df, minutes=30, mult=0.0):
        hi, lo, k, inside, after, since = opening(df, place, minutes)
        g = S(col(df, "volume")).where(inside).groupby(k)
        usual = g.transform("mean").to_numpy()
        live = after & (since < (until or place[2]))
        return _breaks(k, live, *col(df, "high", "low", "close", "volume"), hi, lo, usual, float(mult))[number],
    return fn


def london_break(df):
    return breaks(1, (LON, 0, 720))(df, 480)


def first_candle(df, minutes=5):
    hi, _, k, inside, _, _ = opening(df, CASH, minutes)
    o, c = (S(x).where(inside).groupby(k) for x in col(df, "open", "close"))
    return np.where(np.isfinite(hi), np.sign(c.ffill().to_numpy() - o.transform("first").to_numpy()), np.nan),


def open_extreme(df, minutes=15):
    hi, lo, k, inside, _, _ = opening(df, CASH, minutes)
    o = S(col(df, "open")).where(inside).groupby(k).transform("first").to_numpy()
    return np.where(np.isfinite(hi), (o == lo).astype("float64") - (o == hi), np.nan),


def first_week(df):
    """Days 1 to 7 of the month, once they are over."""
    y, mo, d = parts(local(df))
    inside, h, low = d <= 7, *col(df, "high", "low")
    hi, lo = _run(rank(y * 12 + mo), h, low, inside)
    return np.where(inside, np.nan, hi), np.where(inside, np.nan, lo)


def cash_gap(df):
    o, _, _, c, k, _ = session_candles(df, CASH)
    return pick(100 * (o / np.r_[np.nan, c[:-1]] - 1) if len(o) else o, k),


@njit(cache=True)
def _fill(k, h, low, o, ref):
    m = len(h)
    level, side, s = np.full(m, np.nan), np.full(m, np.nan), 0.0
    for i in range(m):
        if k[i] < 1:
            continue
        if k[i] != k[i - 1]:
            s = np.sign(o[i] - ref[i])
        if s > 0 and low[i] <= ref[i] or s < 0 and h[i] >= ref[i]:
            s = 0.0
        side[i] = s
        if s != 0:
            level[i] = ref[i]
    return level, side


def gap_fill(place, every=DAY, most=240):
    def fn(df):
        _, _, _, c, k, _ = session_candles(df, place, every, most)
        return _fill(k, *col(df, "high", "low", "open"), pick(c, k - 1))
    return fn


def weekend_gap(df):
    o, _, _, c, k, _ = session_candles(df, FUTURES_WEEK, WEEK, DAY)
    return pick(100 * (o / np.r_[np.nan, c[:-1]] - 1) if len(o) else o, k),


def open_at(df, hour=9.5):
    start = int(round(min(max(float(hour), 0.0), 23.99) * 60))
    o, _, _, _, k, _ = session_candles(df, (NY, start, 240))
    return pick(o, k),


def open_location(df):
    o, h, low, _, k, _ = session_candles(df, CASH)
    if not len(o):
        return np.full(len(k), np.nan),
    h, low = np.r_[np.nan, h[:-1]], np.r_[np.nan, low[:-1]]
    return pick(np.where(np.isnan(h), np.nan, (o > h).astype("float64") - (o < low)), k),


# ---------------------------------------------------------------- pivots and levels

def _classic(o, h, low, c):
    p = (h + low + c) / 3
    return p, 2 * p - low, p + h - low, h + 2 * (p - low), 2 * p - h, p - h + low, low - 2 * (h - p)


def _fibonacci(o, h, low, c):
    p, r = (h + low + c) / 3, h - low
    return p, p + .382 * r, p + .618 * r, p + r, p - .382 * r, p - .618 * r, p - r


def _camarilla(o, h, low, c):
    r = (h - low) * 1.1
    return c + r / 4, c + r / 2, c - r / 4, c - r / 2


def _woodie(o, h, low, c):
    p = (h + low + 2 * c) / 4
    return p, 2 * p - low, p + h - low, 2 * p - h, p - h + low


def _demark(o, h, low, c):
    x = np.where(c < o, h + 2 * low + c, np.where(c > o, 2 * h + low + c, h + low + 2 * c))
    return x / 4, x / 2 - low, x / 2 - h


def _central(o, h, low, c):
    p, b = (h + low + c) / 3, (h + low) / 2
    return np.maximum(b, 2 * p - b), p, np.minimum(b, 2 * p - b)


def _breaker(o, h, low, c):
    sell, buy, mid = h + .35 * (c - low), low - .35 * (h - c), 1.07 / 2 * (h + low)
    return sell + .25 * (sell - buy), sell, mid - .07 * low, mid - .07 * h, buy, buy - .25 * (sell - buy)


def on(unit, fn):
    return lambda df: tuple(fn(*before(df, unit)))


def chosen(fn, keep):
    return lambda df: tuple(x for i, x in enumerate(fn(df)) if i in keep)


def high_low(unit):
    return on(unit, lambda o, h, low, c: (h, low))


def middle(unit):
    return on(unit, lambda o, h, low, c: ((h + low) / 2,))


def central_width(df):
    top, p, bottom = _central(*before(df, "day"))
    return 100 * (top - bottom) / p,


def so_far(unit):
    def fn(df):
        return _run(rank(period(df, unit)), *col(df, "high", "low"), np.ones(len(df), bool))
    return fn


def half_back(df):
    h, low = so_far("day")(df)
    return (h + low) / 2,


def open_of(unit):
    def fn(df):
        o, *_, k = candles(df, unit)
        return o[k],
    return fn


def move(unit):
    return lambda df: (100 * (col(df, "close") / open_of(unit)(df)[0] - 1),)


def previous_hour(df):
    return high_low("hour")(df) if step(df) <= 60 else (np.full(len(df), np.nan),) * 2


def day_channel(df, days=20):
    _, h, low, _, k = candles(df, "day")
    n = max(1, int(days))
    return pick(S(h).rolling(n).max().to_numpy(), k - 1), pick(S(low).rolling(n).min().to_numpy(), k - 1)


def usual_range(unit, name):
    def fn(df, **p):
        o, h, low, _, k = candles(df, unit)
        return pick(S(100 * (h - low) / o).rolling(max(1, int(p[name]))).mean().to_numpy(), k - 1),
    return fn


def inside_day(df):
    _, h, low, _, k = candles(df, "day")
    x = np.r_[np.nan, ((h[1:] < h[:-1]) & (low[1:] > low[:-1])).astype("float64")]
    return pick(x, k - 1),


def narrow_day(df, days=7):
    _, h, low, _, k = candles(df, "day")
    r = S(h - low)
    least = r.rolling(max(2, int(days))).min()
    return pick((r <= least).astype("float64").where(least.notna()).to_numpy(), k - 1),


def year_extremes(df):
    t, (h, low) = df["timestamp"], col(df, "high", "low")
    known = ((t - t.iloc[0]) >= pd.Timedelta("364D")).to_numpy()
    a, b = S(h, index=t).rolling("364D").max().to_numpy(), S(low, index=t).rolling("364D").min().to_numpy()
    return np.where(known, a, np.nan), np.where(known, b, np.nan)


def year_distance(df):
    c, (h, low) = col(df, "close"), year_extremes(df)
    return 100 * (c / h - 1), 100 * (c / low - 1)


def all_time_high(df):
    return np.maximum.accumulate(col(df, "high")),


def murrey(df, n=64):
    h, low = col(df, "high", "low")
    n = max(2, int(n))
    a, b = S(low).rolling(n).min().to_numpy(), S(h).rolling(n).max().to_numpy()
    return tuple(a + (b - a) * i / 8 for i in range(9))


def square_of_nine(df, angle=45):
    c, turn = col(df, "close"), min(max(int(angle), 1), 360) / 180
    c = np.where(c > 0, c, np.nan)
    unit = 10.0 ** (3 - np.floor(np.log10(c) + 1e-9))  # price written with four digits before the point
    k = np.floor(np.sqrt(c * unit) / turn + 1e-9)
    return 100 * (((k + 1) * turn) ** 2 / unit / c - 1), 100 * ((k * turn) ** 2 / unit / c - 1)


@njit(cache=True)
def _gann(h, low, n):
    out, up, dn, s = np.zeros(len(h)), 0, 0, 0
    for i in range(1, len(h)):
        up = up + 1 if h[i] > h[i - 1] else 0
        dn = dn + 1 if low[i] < low[i - 1] else 0
        if (up >= n) != (dn >= n):
            s = 1 if up >= n else -1
        out[i] = s
    return out


def gann_swing(df, n=2):
    return _gann(*col(df, "high", "low"), max(1, int(n))),


@njit(cache=True)
def _darvas(h, low, c, n):
    """Top and bottom of the last box, and the bar that made its top."""
    m = len(h)
    at, k, last = np.full(m, -1, np.int64), 0, -1
    a, b = np.full(m, np.nan), np.full(m, np.nan)
    top = bottom = np.nan  # box on show
    x, y, count, stage = h[0], np.nan, 0, 0
    for i in range(m):
        if stage == 0 or stage == 1 and h[i] > x:
            if h[i] > x or stage == 1:
                x, count, stage, k = h[i], 0, 0, i
            elif i:
                count += 1
                if count == n:
                    stage, y, count = 1, low[i], 0
        elif stage == 1:
            if low[i] < y:
                y, count = low[i], 0
            else:
                count += 1
                if count == n:
                    stage, top, bottom, last = 2, x, y, k
        elif c[i] > top or c[i] < bottom:
            stage, x, count, k = 0, h[i], 0, i
        a[i], b[i], at[i] = top, bottom, last
    return a, b, at


def darvas(df, n=3):
    return _darvas(*col(df, "high", "low", "close"), max(1, int(n)))[:2]


def dual_thrust(df, days=4, up=0.5, down=0.5):
    o, h, low, c, k = candles(df, "day")
    n = max(1, int(days))
    h, low, c = S(h).rolling(n), S(low).rolling(n), S(c).rolling(n)
    r = np.maximum((h.max() - c.min()).to_numpy(), (c.max() - low.min()).to_numpy())
    return o[k] + up * pick(r, k - 1), o[k] - down * pick(r, k - 1)


def williams_break(df, mult=0.6):
    o, h, low, _, k = candles(df, "day")
    r = mult * pick(h - low, k - 1)
    return o[k] + r, o[k] - r


def stretch(df, days=10):
    o, h, low, _, k = candles(df, "day")
    r = pick(S(np.minimum(h - o, o - low)).rolling(max(1, int(days))).mean().to_numpy(), k - 1)
    return o[k] + r, o[k] - r


def level_sweep(unit):
    def fn(df):
        h, low, c = col(df, "high", "low", "close")
        _, a, b, _ = before(df, unit)
        return ((low < b) & (c > b)).astype("float64") - ((h > a) & (c < a)),
    return fn


# ---------------------------------------------------------------- calendar

def _float(x):
    return np.asarray(x, "float64")


def workdays(m):
    """(working day, its number in the month, how many are left in the month with this one). Monday to Friday, holidays ignored."""
    day = m.astype("datetime64[m]").astype("datetime64[D]")
    month = day.astype("datetime64[M]")
    first, end = month.astype("datetime64[D]"), (month + np.timedelta64(1, "M")).astype("datetime64[D]")
    return weekday(m) < 5, np.busday_count(first, day + np.timedelta64(1, "D")), np.busday_count(day, end)


def quarter(df):
    return _float((parts(local(df))[1] - 1) // 3 + 1),


def week_of_year(df):
    return _float(df["timestamp"].dt.isocalendar().week),


def day_of_year(df):
    return _float(df["timestamp"].dt.day_of_year),


def week_of_month(df):
    return _float((parts(local(df))[2] - 1) // 7 + 1),


def trading_day(df):
    return _float(workdays(local(df))[1]),


def turn_of_month(df, before=1, after=3):
    work, n, left = workdays(local(df))
    return _float(work & ((n <= int(after)) | (left <= int(before)))),


def santa(df):
    m = local(df)
    work, n, left = workdays(m)
    month = parts(m)[1]
    return _float(work & ((month == 12) & (left <= 5) | (month == 1) & (n <= 2))),


def halloween(df):
    m = local(df)
    y, mo, _ = parts(m)
    strong = (mo >= 11) | (mo <= 4)
    turn = np.where(strong, (y + (mo >= 11) - 1970) * 12 + 4, (y - 1970) * 12 + 10).astype("datetime64[M]").astype("datetime64[D]").astype("int64")
    return _float(np.where(strong, 1, -1) * (turn - m // DAY)),


def expiry(quarterly=False):
    def fn(df):
        m = local(df, NY)
        w = weekday(m)
        _, mo, d = parts(m - (w - 4) * DAY)  # the Friday of the same week, Monday first
        good = (d >= 15) & (d <= 21) & ((mo % 3 == 0) | (not quarterly))
        return _float(good & (w == 4)), _float(good & (w < 5))
    return fn


def first_friday(df):
    m = local(df, NY)
    return _float((weekday(m) == 4) & (parts(m)[2] <= 7)),


def overlap(df):
    a, b = local(df, NY) % DAY, local(df, LON) % DAY
    return _float((a >= 480) & (a < 1020) & (b >= 480) & (b < 1020)),


def clock_flag(start, end):
    def fn(df):
        x = local(df, NY) % DAY
        return _float((x >= start) & (x < end)),
    return fn


def since_london(df):
    return _float(local(df, LON) % DAY - 480),


def bar_of_day(df):
    k = S(rank(period(df, "day")))
    return _float(k.groupby(k).cumcount() + 1),


def moon(df):
    month = 29.530588853
    age = ((local(df) - 15786374) / DAY) % month  # new moon of 6 January 2000, 18:14 UTC
    return age, 50 * (1 - np.cos(2 * np.pi * age / month))


def funding(df):
    return _float(480 - local(df) % 480),


@njit(cache=True)
def _habit(r, key, n, least):
    out = np.full(len(r), np.nan)
    for i in range(len(r)):
        s, k = 0.0, 0
        for j in range(i - 1, -1, -1):
            if key[j] == key[i]:
                s += r[j]
                k += 1
                if k == n:
                    break
        if k >= least:
            out[i] = s / k
    return out


def habit(unit, name, least):
    def fn(df, **p):
        if unit == "hour" and step(df) > 60:
            return np.full(len(df), np.nan),
        o, _, _, c, k = candles(df, unit)
        key = period(df, unit)[np.flatnonzero(np.r_[True, np.diff(k) != 0])] % {"day": 7, "hour": 24, "month": 12}[unit]
        return _habit(100 * (c / o - 1), key, max(least, int(p[name])), least)[k],
    return fn


# ---------------------------------------------------------------- catalogue

V, K, T, P, C = "Volume Indicators", "Levels", "Time", "Price Action", "Market Context"
SIDE, HL, FLAG = ("side",), ("high", "low"), (0, 1)
BANDS = ("vwap", "upper1", "lower1", "upper2", "lower2", "upper3", "lower3")

TP = "Cours typique p = (haut + bas + clôture) / 3 et volume v. VWAP = somme(p × v) / somme(v), bougie en cours comprise, vide tant que la somme des volumes est nulle."
SD = "Écart type s = racine(somme(v × (p - VWAP)²) / somme(v)) sur les mêmes bougies, avec le VWAP de la bougie en cours."
SEVEN = "Sorties : VWAP, VWAP + s, VWAP - s, VWAP + 2 s, VWAP - 2 s, VWAP + 3 s, VWAP - 3 s."
STEP = "L'heure d'une bougie est celle de son ouverture. Pas = médiane des écarts entre bougies voisines sur tout le tableau, en minutes."
GATE = "Si le pas dépasse 240 minutes, les niveaux sont vides et les signaux restent à 0."
NYC = "Séance de New York = bougies dont l'heure est >= 9 h 30 et < 16 h 00 à New York, heure d'été comprise."
PART = "La première période du tableau compte, même incomplète."
UDAY = "Jour = date UTC, le dimanche soir compte avec le lundi quand le marché ferme le week-end."
DV = f"VWAP du jour : {TP} Les sommes repartent de zéro à 00:00 UTC, le dimanche soir compte avec le lundi quand le marché ferme le week-end."
SIDEOF = "La clôture est au-dessus si clôture - VWAP > 1e-9 × VWAP, en dessous si clôture - VWAP < -1e-9 × VWAP, sinon neutre."
ATR14 = ("ATR(14) de Wilder : amplitude vraie = max(haut, clôture précédente) - min(bas, clôture précédente), vide à la bougie 0, première valeur à la bougie 14 = moyenne simple des "
         "amplitudes 1 à 14, puis ATR = (13 × ATR précédent + amplitude) / 14.")
SIGNAL = "1 pour l'achat, -1 pour la vente, 0 sinon."


def line(name, label, params, outputs, fn, what, read, formula, words, stance=("level",), group=K, off=()):
    return Entry(name, label, group, params, outputs, True, fn, what, read, formula, words, stance, off)


def gauge(name, label, group, params, outputs, fn, what, read, formula, words, stance=None, bounds=None):
    return Entry(name, label, group, params, outputs, False, fn, what, read, formula, words, stance, (), bounds)


def anchored(name, city, place, hours, words):
    return line(name, f"VWAP from the {city[0]} Open", {}, ("vwap",), from_open(place), f"Prix moyen payé depuis l'ouverture de {city[1]}, pondéré par les volumes.",
                "Au-dessus, les acheteurs de la séance gagnent en moyenne, en dessous ce sont les vendeurs.",
                f"{STEP} {GATE} Séance = {hours}, heure d'été comprise. Point de départ = première bougie de chaque séance, la première séance du tableau comptant même incomplète. "
                f"Le calcul continue après la fin de la séance, jusqu'au départ de la séance suivante. Vide avant le premier départ. {TP}", words, group=V)


def by_period(name, label, unit, french, start, words):
    return line(name, label, {}, ("vwap",), from_period(unit), f"Prix moyen payé depuis le début {french}, pondéré par les volumes.", "Sert de prix d'équilibre à long terme, le cours au-dessus montre des acheteurs en gain.",
                f"{TP} Les sommes repartent de zéro à la première bougie {french} en UTC ({start}). {PART}", words, group=V)


def banded(name, label, unit, french, start, words):
    return line(name, label, {}, BANDS, bands_period(unit), f"VWAP {french} entouré de bandes à 1, 2 et 3 écarts types.", "Près de la bande 2 ou 3, le prix est loin de la moyenne payée sur la période.",
                f"{TP} {SD} Les sommes repartent de zéro {start}, en UTC. {PART} {SEVEN}", words, group=V)


def closed(name, label, unit, french, start, words):
    return line(name, label, {}, ("vwap",), vwap_before(unit), f"Dernière valeur du VWAP {french}.", "Niveau souvent surveillé comme support ou résistance.",
                f"{TP} Les sommes repartent de zéro {start}, en UTC. Valeur = VWAP de la dernière bougie de la période précédente présente dans le tableau, répété sur toute la période en cours. "
                f"Vide pendant la première période. {PART}", words, group=V)


OR = ("Durée D = max(minutes, pas), minutes borné entre 1 et 720. Fenêtre = bougies ouvertes entre l'ouverture (comprise) et l'ouverture + D (non comprise). Range = plus haut des hauts et plus bas des bas de la "
      "fenêtre. Il est connu dès la bougie dont l'heure + pas >= ouverture + D, il reste affiché jusqu'à l'ouverture du lendemain, et il est vide avant et les jours sans bougie dans la fenêtre.")
ORNY = f"{STEP} {GATE} Ouverture = 9 h 30 à New York, heure d'été comprise. La journée va de 9 h 30 à 9 h 30. {OR}"
LIVE = "Bougies actives = après la fenêtre et avant 16 h 00 à New York. Première cassure = première bougie active du jour qui clôture strictement au-dessus du haut du range (sens 1) ou strictement sous son bas (sens -1)."


def orb(name, city, place, hour, words):
    return line(name, f"{city[0]} Opening Range", {"minutes": 30}, HL, first_minutes(place), f"Plus haut et plus bas des premières minutes de {city[1]}.",
                "Une clôture hors du range montre le côté qui prend la main, un retour dedans montre un échec.",
                f"{STEP} {GATE} Ouverture = {hour}, heure d'été comprise. La journée va d'une ouverture à la suivante. {OR}", words, ("breakout", 0, 1))


PREVIOUS = {"week": ("la semaine précédente", "semaine du lundi 00:00 UTC au dimanche"), "month": ("le mois précédent", "mois civil UTC"), "day": ("la veille", "jour UTC"),
            "quarter": ("le trimestre précédent", "trimestre civil UTC"), "year": ("l'année précédente", "année civile UTC")}


def previous_of(unit):
    who, which = PREVIOUS[unit]
    return f"O, H, B, C = première ouverture, plus haut, plus bas et dernière clôture {('de ' + who).replace('de le ', 'du ')} ({which}), c'est-à-dire de la période d'avant présente dans le tableau. {PART if unit != 'week' else 'Une première semaine commencée en route ne compte pas.'} Vide tant qu'aucune période n'est finie."


def pivots(kind, label, outputs, fn, recipe, words, stance):
    out = []
    far = [i for i, x in enumerate(outputs) if x not in ("r3", "s3")] if fn is _classic else range(len(outputs))
    for unit, tag, en, fr in (("week", "WEEK", "Weekly", "hebdomadaires"), ("month", "MONTH", "Monthly", "mensuels")):
        who = "semaine précédente" if unit == "week" else "mois précédent"
        keep = far if unit == "month" else range(len(outputs))  # the third monthly levels are too far to be of use
        out.append(line(tag + kind, f"{en} {label}", {}, tuple(outputs[i] for i in keep), chosen(on(unit, fn), keep), f"Niveaux {fr} tirés du haut, du bas et de la clôture {'de la' if unit == 'week' else 'du'} {who}.",
                        "Repères de support et de résistance, valables jusqu'à la fin de la période.", f"{previous_of(unit)} {recipe}{' R3 et S3 ne sont pas donnés.' if len(keep) < len(outputs) else ''}",
                        ", ".join(f"{w} {x}" for w in words for x in ((en.lower(), "hebdo", "semaine") if unit == "week" else (en.lower(), "mensuel", "mois"))), stance))
    return out


def finished(name, label, place, french, hours, words, outputs=HL, what="hl"):
    text = "plus haut et plus bas" if what == "hl" else "dernière clôture"
    return line(name, label, {}, outputs, last_session(place, what), f"{text[0].upper() + text[1:]} de la dernière {french} terminée.", "Niveaux où dorment des ordres, à surveiller pendant la suite de la journée.",
                f"{STEP} {GATE} Séance = {hours}, heure d'été comprise. Valeur = {text} des bougies de la dernière séance terminée. Elle change à la première bougie hors de la séance, "
                f"et pendant une séance on garde la précédente. Vide tant qu'aucune séance n'est finie. La première séance du tableau compte, même incomplète.", words,
                ("breakout", 0, 1) if what == "hl" else ("level",))


def flag(name, label, fn, what, read, formula, words, params=None, outputs=("window",)):
    return gauge(name, label, T, params or {}, outputs, fn, what, read, formula, words, None, FLAG)


def count(name, label, fn, what, read, formula, words, outputs, bounds=None, stance=None):
    return gauge(name, label, T, {}, outputs, fn, what, read, formula, words, stance, bounds)


def signal(name, label, params, fn, what, read, formula, words, group=P, kind="moment"):
    return gauge(name, label, group, params, SIDE, fn, what, read, formula, words, (kind,), (-1, 1))


LIST: list[Entry] = [
    anchored("VWAPNY", ("New York Cash", "New York"), CASH, "bougies dont l'heure est >= 9 h 30 et < 16 h 00 à New York", "vwap session, vwap 9h30, vwap 9:30, vwap ouverture us, rth vwap, vwap new york, session vwap"),
    anchored("VWAPLONDON", ("London", "Londres"), LONDON, "bougies dont l'heure est >= 8 h 00 et < 16 h 30 à Londres", "vwap londres, london vwap, vwap europe, vwap 8h"),
    anchored("VWAPASIA", ("Asian", "l'Asie"), ASIA, "bougies dont l'heure est >= 20 h 00 et < 24 h 00 à New York", "vwap asie, asian vwap, asia vwap, vwap tokyo"),
    anchored("VWAPGLOBEX", ("Globex", "Globex à 18 h, heure de New York"), GLOBEX, "bougies dont l'heure est >= 18 h 00 à New York, jusqu'à 17 h 00 non compris le lendemain",
             "eth vwap, vwap globex, vwap 18h, vwap futures, vwap overnight, electronic session vwap"),
    by_period("VWAPQUARTER", "Quarterly VWAP", "quarter", "du trimestre", "janvier, avril, juillet, octobre", "vwap trimestriel, qvwap, quarter vwap, vwap trimestre"),
    by_period("VWAPYEAR", "Yearly VWAP", "year", "de l'année", "1er janvier", "vwap annuel, yvwap, ytd vwap, year to date vwap, yearly vwap"),
    line("VWAPHIGHVOL", "VWAP from the Busiest Bar", {"n": 50}, ("vwap",), vwap_busy, "VWAP calculé depuis la bougie au plus gros volume des n dernières.", "Montre si ceux entrés depuis le pic de volume sont gagnants ou perdants.",
         f"Départ = bougie de plus gros volume parmi les n dernières, bougie en cours comprise, la plus récente en cas d'égalité. {TP} Sommes du départ à la bougie en cours. Vide avant la bougie n - 1 (la première est 0).",
         "vwap ancré volume, anchored vwap highest volume, avwap volume, vwap pic de volume", group=V),
    line("VWAPEXTREME", "VWAP from the Highest High and the Lowest Low", {"n": 200}, ("from_high", "from_low"), vwap_extreme, "VWAP calculés depuis le plus haut et depuis le plus bas des n dernières bougies.",
         "Entre les deux lignes, acheteurs du bas et vendeurs du haut sont tous gagnants, la sortie donne le ton.",
         f"Départs = bougie du plus haut des hauts et bougie du plus bas des bas parmi les n dernières, bougie en cours comprise, la plus récente en cas d'égalité. {TP} Sommes du départ à la bougie en cours. Vide avant la bougie n - 1.",
         "anchored vwap, avwap, vwap ancré plus haut, vwap ancré plus bas, vwap swing high, vwap swing low, vwap pinch, midas", ("breakout", 0, 1), V),
    line("VWAPGAP", "VWAP from the Last Gap", {"size": 0.5}, ("vwap",), vwap_gap, "VWAP calculé depuis le dernier gap d'ouverture.", "Tant que le prix tient au-dessus après un gap haussier, les acheteurs du gap restent gagnants.",
         f"{STEP} {NYC} Pas <= 240 minutes : gap = 100 × (ouverture de la première bougie de la séance / dernière clôture de la séance précédente - 1). Pas > 240 minutes : gap = 100 × (ouverture / clôture de la bougie précédente - 1), "
         f"à chaque bougie. Le départ passe à cette bougie d'ouverture quand la valeur absolue du gap est >= size (en %). {TP} Sommes depuis le dernier départ. Vide avant le premier.",
         "vwap ancré gap, anchored vwap gap, avwap gap, vwap earnings gap", group=V),
    line("VWAPDAYS", "Multi-Day VWAP", {"days": 5}, ("vwap",), vwap_days, "VWAP des derniers jours, journée en cours comprise.", "Prix moyen payé sur plusieurs jours, utile pour situer un swing court.",
         f"{UDAY} {TP} Sommes depuis la première bougie du jour situé days - 1 jours plus tôt parmi les jours présents dans le tableau. Vide tant qu'il n'y a pas days jours. {PART}",
         "vwap 5 jours, 5 day vwap, vwap plusieurs jours, multi day vwap, vwap 2 jours", group=V),
    banded("VWAPWEEKBANDS", "Weekly VWAP Bands", "week", "de la semaine", "chaque lundi à 00:00", "bandes vwap hebdo, weekly vwap bands, vwap semaine écart type, vwap weekly sigma"),
    banded("VWAPMONTHBANDS", "Monthly VWAP Bands", "month", "du mois", "le 1er de chaque mois à 00:00", "bandes vwap mensuel, monthly vwap bands, vwap mois écart type"),
    line("VWAPNYBANDS", "New York Session VWAP Bands", {}, BANDS, bands_cash, "VWAP de la séance de New York avec bandes à 1, 2 et 3 écarts types.", "Près de la bande 2 ou 3, le prix est étiré par rapport à la séance.",
         f"{STEP} {GATE} {NYC} {TP} {SD} Les sommes ne prennent que les bougies de la séance et repartent de zéro à chacune. {SEVEN} Vide hors séance.",
         "vwap bands rth, bandes vwap session, vwap standard deviation, vwap écart type, vwap sigma new york", group=V),
    line("RVWAPBANDS", "Rolling VWAP Bands", {"n": 50}, BANDS, bands_rolling, "VWAP des n dernières bougies avec bandes à 1, 2 et 3 écarts types.", "Donne un écart à la moyenne payée sans remise à zéro au changement de jour.",
         f"{TP} {SD} Fenêtre = n dernières bougies, bougie en cours comprise. {SEVEN} Vide avant la bougie n - 1 et si le volume de la fenêtre est nul.",
         "rolling vwap bands, bandes vwap glissant, vwap mobile écart type, rvwap", group=V),
    closed("VWAPPREVDAY", "Previous Day VWAP", "day", "de la veille", "chaque jour à 00:00", "vwap veille, previous day vwap, pvwap, prior vwap, vwap clôture veille, naked vwap"),
    closed("VWAPPREVWEEK", "Previous Week VWAP", "week", "de la semaine précédente", "chaque lundi à 00:00", "vwap semaine dernière, previous week vwap, pwvwap"),
    closed("VWAPPREVMONTH", "Previous Month VWAP", "month", "du mois précédent", "le 1er de chaque mois à 00:00", "vwap mois dernier, previous month vwap, pmvwap"),
    gauge("VWAPZ", "Distance to the Daily VWAP, in Deviations", V, {}, ("zscore",), vwap_z, "Distance entre la clôture et le VWAP du jour, en écarts types.", "Au-delà de 2 ou de -2, le prix est loin de la moyenne payée dans la journée.",
          f"{DV} {SD} Valeur = (clôture - VWAP) / s, vide si s <= 1e-7 × VWAP.", "vwap zscore, z-score vwap, distance vwap sigma, vwap deviation, écart vwap", ("signed",)),
    gauge("VWAPSLOPE", "Slope of the Daily VWAP, in ATR per Bar", V, {"lag": 5}, ("slope",), vwap_slope, "Vitesse à laquelle le VWAP du jour monte ou descend.", "Positif, la moyenne payée monte, négatif elle baisse, près de 0 la journée est sans tendance.",
          f"{DV} Valeur = (VWAP - VWAP d'il y a lag bougies) / lag / ATR(14). Vide si les deux bougies ne sont pas du même jour UTC ou si l'ATR est nul. {ATR14}", "pente vwap, vwap slope, vwap angle, inclinaison vwap", ("signed",)),
    signal("VWAPRECLAIM", "VWAP Reclaim", {"n": 3}, reclaim, "Repère le retour de la clôture de l'autre côté du VWAP du jour après plusieurs clôtures du même côté.", "Un achat signale une reprise du VWAP, une vente signale sa perte.",
           f"{DV} {SIDEOF} Signal 1 si la clôture est au-dessus et si au moins n bougies de suite, juste avant et dans le même jour UTC, étaient en dessous. Signal -1 dans le cas inverse. Une bougie neutre coupe la suite. 0 sinon.",
           "vwap reclaim, reprise du vwap, cassure vwap, vwap cross, croisement vwap, vwap loss"),
    signal("VWAPREJECT", "VWAP Rejection", {}, reject, "Repère un test du VWAP du jour suivi d'une clôture qui repart du même côté.", "Un achat montre un VWAP qui a servi de support, une vente un VWAP qui a servi de résistance.",
           f"{DV} {SIDEOF} Signal 1 si la bougie précédente (même jour UTC) clôture au-dessus de son VWAP, si le bas de la bougie en cours est <= VWAP en cours et si sa clôture est au-dessus. "
           "Signal -1 si la précédente clôture en dessous, si le haut est >= VWAP et si la clôture est en dessous. 0 sinon.", "rebond vwap, vwap bounce, rejet vwap, vwap rejection, pullback vwap, vwap hold"),
    signal("VWAPTOUCH", "First Touch of the VWAP", {"away": 1.0}, touch, "Repère le premier retour du prix sur le VWAP du jour après s'en être éloigné.", "Le sens indique d'où vient le prix, achat s'il redescend sur le VWAP, vente s'il y remonte.",
           f"{DV} {ATR14} Chaque jour UTC, on attend la première clôture à au moins away ATR du VWAP (clôture - VWAP >= away × ATR : côté 1, clôture - VWAP <= -away × ATR : côté -1). À partir de la bougie suivante, le premier bas <= VWAP "
           "(côté 1) ou haut >= VWAP (côté -1) donne le signal, égal au côté. Un seul par jour, 0 sinon. Les bougies sans ATR ou à ATR nul sont ignorées. away vaut au moins 0,01.",
           "vwap first touch, premier test du vwap, first pullback vwap, retour au vwap"),
    gauge("VWAPABOVE", "Share of the Day Closed above the VWAP %", V, {}, ("share",), above_share, "Part des bougies du jour qui ont clôturé au-dessus du VWAP.", "Au-dessus de 50, les acheteurs ont tenu la plus grande partie de la journée.",
          f"{DV} {SIDEOF} Valeur = 100 × nombre de clôtures au-dessus / nombre de bougies au VWAP connu, depuis 00:00 UTC, bougie en cours comprise. Vide si le VWAP est inconnu.",
          "temps au-dessus du vwap, time above vwap, pourcentage vwap", ("value", 50), (0, 100)),
    gauge("VWAPTWAP", "VWAP versus TWAP %", V, {}, ("gap",), vwap_twap, "Écart entre le prix moyen pondéré par les volumes et le prix moyen dans le temps.", "Positif, les volumes se sont faits plutôt sur les prix hauts du jour.",
          f"{DV} TWAP = moyenne simple de (ouverture + haut + bas + clôture) / 4 depuis 00:00 UTC, bougie en cours comprise. Valeur = 100 × (VWAP / TWAP - 1).", "vwap twap, vwap vs twap, écart vwap twap", ("signed",)),
    line("VWAPMA", "Moving Average of the VWAP", {"n": 20}, ("average",), vwap_mean, "Moyenne mobile du VWAP du jour.", "Lisse le VWAP et adoucit sa remise à zéro quotidienne.",
         f"{DV} Valeur = moyenne simple des n dernières valeurs du VWAP, bougie en cours comprise, sans tenir compte des changements de jour. Vide s'il en manque une.", "mvwap, moving vwap, moyenne vwap, vwap lissé", group=V),
    signal("VWAPBANDTOUCH", "VWAP Band Rejection", {"mult": 2.0}, band_touch, "Repère une bougie qui touche une bande du VWAP du jour puis clôture à l'intérieur.", "Un achat vient de la bande basse, une vente de la bande haute, dans l'idée d'un retour vers la moyenne.",
           f"{DV} {SD} Bandes = VWAP ± mult × s. Signal 1 si bas <= bande basse et clôture > bande basse, -1 si haut >= bande haute et clôture < bande haute, somme des deux si les deux arrivent, 0 sinon ou si s <= 1e-7 × VWAP.",
           "vwap mean reversion, retour au vwap, touche bande vwap, vwap band touch, vwap fade"),
    gauge("VWAPCROSSES", "Number of VWAP Crosses in the Day", V, {}, ("crosses",), crosses, "Nombre de fois où la clôture a changé de côté du VWAP depuis le début du jour.", "Un chiffre élevé signale une journée sans direction, un chiffre bas une journée tenue par un camp.",
          f"{DV} {SIDEOF} On compte depuis 00:00 UTC les passages d'un côté à l'autre, les bougies neutres étant sautées. Commence à 0 chaque jour.", "vwap chop, croisements vwap, vwap cross count", None, (0, None)),
    signal("VWAPSTACK", "Price against the Daily, Weekly and Monthly VWAP", {}, vwap_stack, "Dit si la clôture est du même côté des VWAP du jour, de la semaine et du mois.", "1 au-dessus des trois, -1 en dessous des trois, 0 quand ils se contredisent.",
           f"{TP} Trois VWAP, remis à zéro chaque jour à 00:00 UTC, chaque lundi 00:00 UTC et chaque 1er du mois 00:00 UTC. {SIDEOF} 1 si la clôture est au-dessus des trois, -1 si elle est en dessous des trois, 0 sinon.",
           "vwap alignment, vwap multi timeframe, mtf vwap, alignement vwap, confluence vwap", V, "signed"),
    gauge("VWAPWIDTH", "Width of the Daily VWAP Bands %", V, {}, ("width",), vwap_width, "Largeur des bandes à un écart type autour du VWAP du jour.", "Étroit, la journée est calme, large, le prix s'est déjà beaucoup dispersé.",
          f"{DV} {SD} Valeur = 100 × 2 × s / VWAP, 0 si s <= 1e-7 × VWAP.", "vwap band width, largeur bandes vwap, vwap squeeze", ("strength",), (0, None)),

    orb("ORBNY", ("New York", "la séance de New York"), CASH, "9 h 30 à New York", "opening range breakout, orb, cassure d'ouverture, range d'ouverture us, orb 15, orb 30, orb 5 minutes, orb new york, opening range"),
    orb("ORBLONDON", ("London", "la séance de Londres"), LONDON, "8 h 00 à Londres", "orb londres, london opening range, london orb, range ouverture londres, orb dax, dax opening range, xetra, ouverture 9h paris"),
    orb("ORBFRANKFURT", ("Frankfurt Forex", "la séance de Francfort"), FRANKFURT, "8 h 00 à Berlin (soit une heure avant Londres, l'heure des changes ; les actions et le DAX ouvrent à 9 h 00 comme Londres, voir ORBLONDON)", "orb francfort, frankfurt opening range, frankfurt orb, range ouverture francfort, frankfurt breakout"),
    orb("ORBASIA", ("Asian", "la séance asiatique"), ASIA, "20 h 00 à New York", "orb asie, asian opening range, tokyo opening range, range ouverture asie"),
    orb("ORBGLOBEX", ("Globex", "la journée Globex"), GLOBEX, "18 h 00 à New York", "orb globex, globex opening range, orb futures, range ouverture 18h"),
    line("IB", "Initial Balance", {}, HL, balance, "Plus haut et plus bas de la première heure de New York.", "Une journée qui sort peu de cette zone est souvent équilibrée, une sortie nette annonce une journée directionnelle.",
         ORNY.replace("max(minutes, pas), minutes borné entre 1 et 720", "max(60, pas)"), "initial balance, balance initiale, première heure, first hour range, market profile ib", ("breakout", 0, 1)),
    line("IBEXT", "Initial Balance Extensions", {}, ("up50", "down50", "up100", "down100", "up200", "down200"), balance_targets, "Projections de la première heure de New York à 50%, 100% et 200% de sa hauteur.",
         "Objectifs fréquents quand le prix sort de la première heure.", ORNY.replace("max(minutes, pas), minutes borné entre 1 et 720", "max(60, pas)") + " R = haut - bas. Sorties : haut + R / 2, bas - R / 2, haut + R, bas - R, haut + 2 R, bas - 2 R.",
         "ib extension, extension initial balance, ib 1.5, ib 2x, range extension", None),
    line("ORBTARGETS", "Opening Range Targets", {"minutes": 30, "first": 1.0, "second": 2.0}, ("up1", "down1", "up2", "down2"), range_targets, "Objectifs placés à des multiples du range d'ouverture de New York.",
         "Aide à situer un objectif après une cassure du range d'ouverture.", f"{ORNY} R = haut - bas. Sorties : haut + first × R, bas - first × R, haut + second × R, bas - second × R.", "orb targets, objectif orb, orb extension, orb projection, cible range d'ouverture", None),
    line("ORBMID", "Opening Range Midpoint", {"minutes": 30}, ("middle",), range_middle, "Milieu du range d'ouverture de New York.", "Au-dessus du milieu les acheteurs dominent l'ouverture, en dessous ce sont les vendeurs.",
         f"{ORNY} Valeur = (haut + bas) / 2.", "orb midpoint, milieu orb, opening range middle, 50 % orb"),
    gauge("ORBWIDTH", "Opening Range against the Usual Session Range %", K, {"minutes": 30, "days": 10}, ("width",), range_width, "Hauteur du range d'ouverture comparée à l'amplitude habituelle d'une séance de New York.",
          "Un range étroit laisse de la place au mouvement, un range large en a déjà consommé une bonne part.",
          f"{ORNY} {NYC} Amplitude d'une séance = plus haut - plus bas de ses bougies. Valeur = 100 × (haut - bas du range) / moyenne des amplitudes des days dernières séances terminées. Vide s'il en manque ou si la moyenne est nulle. "
          "Une séance est terminée à la première bougie hors séance.", "orb width, largeur orb, orb atr, opening range atr, range d'ouverture étroit", ("strength",), (0, None)),
    signal("ORBSIDE", "First Breakout Side of the Day", {"minutes": 30}, breaks(0), "Côté de la première cassure du range d'ouverture de New York.", "Reste à 1 ou à -1 jusqu'à l'ouverture suivante, et à 0 tant que rien n'a cassé.",
           f"{ORNY} {LIVE} Valeur = 0 dès que le range est connu, puis le sens de la première cassure jusqu'à l'ouverture du lendemain. Vide quand le range est vide.", "orb direction, sens orb, biais orb, orb bias", C, "signed"),
    signal("ORBBREAK", "Opening Range Breakout", {"minutes": 30}, breaks(1), "Signal sur la première clôture hors du range d'ouverture de New York.", "Un achat casse par le haut, une vente casse par le bas, une seule fois par jour.",
           f"{ORNY} {LIVE} Valeur = sens de la première cassure sur sa bougie, 0 partout ailleurs.", "opening range breakout, orb signal, cassure orb, cassure range d'ouverture, orb breakout"),
    signal("ORBVOLUME", "Opening Range Breakout with Volume", {"minutes": 30, "mult": 1.5}, breaks(2), "Cassure du range d'ouverture de New York accompagnée d'un volume élevé.", "Le volume montre que la sortie du range est suivie par du monde.",
           f"{ORNY} Bougies actives = après la fenêtre et avant 16 h 00 à New York. Volume de référence = moyenne des volumes des bougies de la fenêtre. Signal sur la première bougie active du jour qui clôture strictement au-dessus du haut (1) ou "
           "strictement sous le bas (-1) avec un volume >= mult × référence, même si une cassure sans volume a eu lieu avant. Un seul par jour, aucun si la référence est nulle, 0 ailleurs.",
           "orb volume, orb rvol, cassure avec volume, opening range volume"),
    signal("ORBRETEST", "Opening Range Retest", {"minutes": 30}, breaks(3), "Retour sur le bord du range d'ouverture après sa cassure, sans clôturer dedans.", "Un achat montre que l'ancien haut tient comme support, une vente que l'ancien bas tient comme résistance.",
           f"{ORNY} {LIVE} Sur les bougies actives suivantes, sens 1 : premier bas <= haut du range avec clôture > haut du range donne 1. Sens -1 : premier haut >= bas du range avec clôture < bas du range donne -1. "
           "La recherche s'arrête dès qu'une clôture n'est plus strictement au-delà du bord cassé. Un seul par jour, 0 ailleurs.", "orb retest, retest range d'ouverture, orb pullback, break and retest orb"),
    signal("ORBFAIL", "Failed Opening Range Breakout", {"minutes": 30}, breaks(4), "Première cassure du range d'ouverture de New York qui échoue.", "Le signal va contre la cassure, vente après un échec par le haut, achat après un échec par le bas.",
           f"{ORNY} {LIVE} Première bougie active suivante dont la clôture n'est plus strictement au-delà du bord cassé (clôture <= haut pour le sens 1, >= bas pour le sens -1) : signal égal à l'opposé du sens. Un seul par jour, 0 ailleurs.",
           "orb fakeout, fausse cassure orb, failed orb, orb reversal, piège ouverture"),
    signal("ORBCANDLE", "Direction of the First Candle", {"minutes": 5}, first_candle, "Sens des premières minutes de la séance de New York.", "1 si l'ouverture a été achetée, -1 si elle a été vendue.",
           f"{ORNY} Valeur = signe de (clôture de la dernière bougie de la fenêtre - ouverture de la première), affichée quand le range est connu, vide sinon.", "first candle, première bougie, orb 5 min, first 5 minute candle, bougie de 9h30", C, "signed"),
    signal("OHOL", "Open Equals High or Low", {"minutes": 15}, open_extreme, "Repère une séance de New York dont l'ouverture reste l'extrême des premières minutes.", "1 si le prix n'est jamais passé sous l'ouverture, -1 s'il n'est jamais passé au-dessus.",
           f"{ORNY} O = ouverture de la première bougie de la fenêtre. Valeur = (O égale au bas du range) - (O égale au haut du range), soit 1, -1 ou 0. Affichée quand le range est connu, vide sinon.",
           "open high low, open equals low, open equals high, ohl strategy, open drive", C, "signed"),
    signal("LONDONBREAK", "London Breakout", {}, london_break, "Première sortie du range de la nuit pendant la matinée de Londres.", "Un achat sort par le haut du range de la nuit, une vente sort par le bas.",
           f"{STEP} {GATE} Heures de Londres, heure d'été comprise. Range = plus haut et plus bas des bougies ouvertes entre 0 h 00 et 8 h 00 non compris. Signal sur la première bougie ouverte entre 8 h 00 et 12 h 00 non compris qui clôture strictement "
           "au-dessus (1) ou strictement en dessous (-1). Un seul par jour, 0 ailleurs.", "london breakout, cassure de londres, asian range breakout, cassure range asiatique, breakout asie, london box"),
    line("MONTHFIRSTWEEK", "First Week of the Month Range", {}, HL, first_week, "Plus haut et plus bas des sept premiers jours du mois.", "La sortie de cette zone donne souvent le ton du reste du mois.",
         "Mois et jours en UTC. Plus haut et plus bas des bougies datées du 1 au 7, affichés du 8 à la fin du mois. Vide du 1 au 7, et quand le tableau ne contient aucune bougie de ces jours. Si le tableau commence entre le 1 et le 7, on prend ce qui existe.",
         "monthly opening range, première semaine du mois, first week range, monthly initial balance", ("breakout", 0, 1)),
    finished("PREMARKET", "Pre-Market High and Low", (NY, 240, 330), "séance d'avant-bourse américaine", "bougies dont l'heure est >= 4 h 00 et < 9 h 30 à New York", "premarket high, premarket low, pmh, pml, pré-marché, avant bourse, pre market"),
    finished("OVERNIGHT", "Overnight High and Low", (NY, 1080, 930), "nuit de New York", "bougies dont l'heure est >= 18 h 00 à New York, jusqu'à 9 h 30 non compris le lendemain", "overnight high, overnight low, onh, onl, range de nuit, globex high low"),
    finished("TOKYORANGE", "Tokyo Session Range", TOKYO, "séance de Tokyo", "bougies dont l'heure est >= 9 h 00 et < 15 h 30 à Tokyo", "tokyo high low, session tokyo, range tokyo, japon"),
    finished("LONDONDAY", "Full London Session Range", LONDON, "séance complète de Londres", "bougies dont l'heure est >= 8 h 00 et < 16 h 30 à Londres", "london high low, session londres, previous london high, haut bas londres"),
    finished("CBDR", "Central Bank Dealers Range", (NY, 840, 360), "plage de 14 h à 20 h, heure de New York,", "bougies dont l'heure est >= 14 h 00 et < 20 h 00 à New York", "cbdr, central bank dealers range, ict cbdr"),
    finished("RTHCLOSE", "Previous Regular Session Close", CASH, "séance de New York", "bougies dont l'heure est >= 9 h 30 et < 16 h 00 à New York",
             "regular close, clôture cash, clôture 16h, rth close, previous close, settlement, clôture veille", ("close",), "c"),
    line("OPENAT", "Opening Price at a New York Hour", {"hour": 9.5}, ("open",), open_at, "Prix d'ouverture à une heure choisie, heure de New York.", "Au-dessus de l'ouverture les acheteurs de la séance gagnent, en dessous ce sont les vendeurs.",
         f"{STEP} {GATE} hour en heures décimales (9.5 = 9 h 30), borné entre 0 et 23.99, arrondi à la minute. Valeur = ouverture de la première bougie dont l'heure de New York est >= hour et < hour + 4 h, gardée jusqu'à celle du jour suivant. Vide avant la première.",
         "rth open, ouverture new york, ouverture 9h30, 8:30 open, 10:00 open, cash open, prix d'ouverture us, ouverture 8h30"),
    gauge("RTHGAP", "Regular Session Gap %", K, {}, ("gap",), cash_gap, "Écart entre l'ouverture de New York et la clôture de la séance précédente.", "Positif, le marché a ouvert plus haut que la veille, négatif plus bas.",
          f"{STEP} {GATE} {NYC} Valeur = 100 × (ouverture de la première bougie de la séance / clôture de la dernière bougie de la séance précédente - 1), gardée jusqu'à la séance suivante. Vide pendant la première séance.",
          "gap ouverture, overnight gap, gap us, opening gap, rendement overnight", ("signed",)),
    line("RTHGAPFILL", "Open Regular Session Gap", {}, ("level", "side"), gap_fill(CASH), "Clôture de la séance précédente tant que le gap d'ouverture de New York n'est pas comblé.", "Le niveau disparaît quand le prix revient le toucher, le gap est alors comblé.",
         f"{STEP} {GATE} {NYC} R = clôture de la dernière bougie de la séance précédente. À la première bougie de la séance, sens = signe de (ouverture - R). Le gap est comblé dès que le bas <= R (sens 1) ou que le haut >= R (sens -1), "
         "première bougie comprise, et toutes les bougies comptent jusqu'à la séance suivante. level = R tant qu'il est ouvert, vide sinon. side = sens tant qu'il est ouvert, 0 ensuite. Tout est vide pendant la première séance.",
         "gap fill, comblement de gap, gap non comblé, fermeture du gap, unfilled gap", ("signed", 1), off=("side",)),
    line("CMEGAP", "Open Weekend Gap of the Futures", {}, ("level", "side"), gap_fill(FUTURES_WEEK, WEEK, DAY), "Clôture du vendredi des contrats à terme tant que le gap du week-end n'est pas comblé.", "Le niveau disparaît quand le prix revient le toucher. Depuis fin mai 2026 le bitcoin du CME cote aussi le week-end, ce gap ne se forme donc plus sur lui.",
         f"{STEP} Si le pas dépasse 1440 minutes, tout est vide. Semaine = bougies ouvertes du dimanche 18 h 00 au vendredi 17 h 00 non compris, heure de New York, heure d'été comprise. R = clôture de la dernière bougie de la semaine précédente. "
         "À la première bougie de la semaine, sens = signe de (ouverture - R). Comblé dès que le bas <= R (sens 1) ou que le haut >= R (sens -1), première bougie comprise, week-end suivant compris. "
         "level = R tant qu'il est ouvert, vide sinon. side = sens tant qu'il est ouvert, 0 ensuite. Tout est vide pendant la première semaine.", "cme gap, gap cme bitcoin, gap week-end, btc gap, weekend gap level", ("signed", 1), off=("side",)),
    signal("OPENLOCATION", "Open against the Previous Session Range", {}, open_location, "Place de l'ouverture de New York par rapport au range de la séance précédente.", "Ouvrir hors du range de la veille annonce souvent une journée plus active.",
           f"{STEP} {GATE} {NYC} 1 si l'ouverture de la première bougie de la séance est strictement au-dessus du plus haut de la séance précédente, -1 si elle est strictement sous son plus bas, 0 entre les deux. Gardé jusqu'à la séance suivante, vide pendant la première.",
           "open outside range, ouverture hors range, open type, market profile open", C, "signed"),

    line("DAYCPR", "Daily Central Pivot Range", {}, ("top", "pivot", "bottom"), on("day", _central), "Zone centrale des pivots, tirée de la veille.", "Au-dessus de la zone le biais est acheteur, en dessous il est vendeur.",
         f"{previous_of('day')} P = (H + B + C) / 3, M = (H + B) / 2, N = 2 P - M. Sorties : max(M, N), P, min(M, N).", "cpr, central pivot range, pivot central, cpr journalier, daily cpr", ("level", 1)),
    *pivots("CPR", "Central Pivot Range", ("top", "pivot", "bottom"), _central, "P = (H + B + C) / 3, M = (H + B) / 2, N = 2 P - M. Sorties : max(M, N), P, min(M, N).", ("cpr", "central pivot range"), ("level", 1)),
    *pivots("PIVOT", "Classic Pivot Points", ("pivot", "r1", "r2", "r3", "s1", "s2", "s3"), _classic,
            "P = (H + B + C) / 3, R1 = 2 P - B, R2 = P + H - B, R3 = H + 2 (P - B), S1 = 2 P - H, S2 = P - H + B, S3 = B - 2 (H - P).", ("pivot", "floor pivots", "points pivots"), ("level",)),
    *pivots("PIVOTFIB", "Fibonacci Pivot Points", ("pivot", "r1", "r2", "r3", "s1", "s2", "s3"), _fibonacci,
            "P = (H + B + C) / 3, E = H - B. R1, R2, R3 = P + 0,382 E, P + 0,618 E, P + E. S1, S2, S3 = P - 0,382 E, P - 0,618 E, P - E.", ("pivot fibonacci", "fib pivots"), ("level",)),
    *pivots("CAMARILLA", "Camarilla Levels", ("r3", "r4", "s3", "s4"), _camarilla, "E = 1,1 × (H - B). R3 = C + E / 4, R4 = C + E / 2, S3 = C - E / 4, S4 = C - E / 2.", ("camarilla", "camarilla pivots"), ("breakout", 1, 3)),
    *pivots("WOODIE", "Woodie Pivot Points", ("pivot", "r1", "r2", "s1", "s2"), _woodie,
            "P = (H + B + 2 C) / 4, avec la clôture de la période précédente (et non l'ouverture en cours). R1 = 2 P - B, R2 = P + H - B, S1 = 2 P - H, S2 = P - H + B.", ("woodie", "pivot woodie"), ("level",)),
    *pivots("DEMARK", "DeMark Pivot Points", ("pivot", "r1", "s1"), _demark, "X = H + 2 B + C si C < O, 2 H + B + C si C > O, H + B + 2 C si C = O. P = X / 4, R1 = X / 2 - B, S1 = X / 2 - H.", ("demark", "pivot demark"), ("level",)),
    gauge("CPRWIDTH", "Width of the Daily Central Pivot Range %", K, {}, ("width",), central_width, "Largeur de la zone centrale des pivots du jour.", "Une zone étroite précède souvent une journée de tendance, une zone large une journée de range.",
          f"{previous_of('day')} P = (H + B + C) / 3, M = (H + B) / 2, N = 2 P - M. Valeur = 100 × (max(M, N) - min(M, N)) / P.", "narrow cpr, cpr étroit, cpr width, largeur cpr", ("strength",), (0, None)),
    line("RBREAKER", "R-Breaker Levels", {}, ("break_up", "sell_setup", "sell_enter", "buy_enter", "buy_setup", "break_down"), on("day", _breaker), "Six niveaux tirés de la veille, pour suivre une cassure ou jouer un retournement.",
         "Au-delà des niveaux extrêmes on suit la cassure, entre setup et enter on surveille un retournement.",
         f"{previous_of('day')} Réglages usuels 0,35, 0,07 et 0,25. SS = H + 0,35 (C - B), BS = B - 0,35 (H - C), SE = 1,07 / 2 × (H + B) - 0,07 B, BE = 1,07 / 2 × (H + B) - 0,07 H, BB = SS + 0,25 (SS - BS), SB = BS - 0,25 (SS - BS). "
         "Sorties dans l'ordre : BB, SS, SE, BE, BS, SB.", "r-breaker, r breaker, rbreaker", ("breakout", 0, 5)),
    line("DUALTHRUST", "Dual Thrust", {"days": 4, "up": 0.5, "down": 0.5}, ("upper", "lower"), dual_thrust, "Seuils de cassure placés autour de l'ouverture du jour selon l'amplitude des derniers jours.", "Une clôture au-delà d'un seuil donne le sens de la journée.",
         f"{UDAY} {PART} Sur les days derniers jours terminés : HH plus haut des hauts, LC plus basse clôture, HC plus haute clôture, LL plus bas des bas. R = max(HH - LC, HC - LL). Sorties : ouverture du jour + up × R, ouverture du jour - down × R. "
         "Vide tant qu'il n'y a pas days jours terminés.", "dual thrust, dualthrust, double poussée", ("breakout", 0, 1)),
    line("LWBREAK", "Larry Williams Volatility Breakout", {"mult": 0.6}, ("upper", "lower"), williams_break, "Ouverture du jour plus ou moins une part de l'amplitude de la veille.", "Une sortie au-delà d'un seuil montre une accélération par rapport à la veille.",
         f"{UDAY} {PART} A = plus haut - plus bas du jour précédent présent dans le tableau. Sorties : première ouverture du jour + mult × A, première ouverture du jour - mult × A. Vide le premier jour.",
         "larry williams, volatility breakout, cassure de volatilité, williams breakout, range expansion", ("breakout", 0, 1)),
    line("STRETCH", "Crabel Stretch Levels", {"days": 10}, ("upper", "lower"), stretch, "Ouverture du jour plus ou moins le petit écart habituel autour de l'ouverture, selon Toby Crabel.", "Dépasser ces seuils montre un mouvement plus fort que le bruit normal de l'ouverture.",
         f"{UDAY} {PART} Écart d'un jour = min(plus haut - ouverture, ouverture - plus bas). Stretch = moyenne simple des écarts des days derniers jours terminés. Sorties : première ouverture du jour + stretch, première ouverture du jour - stretch. "
         "Vide tant qu'il n'y a pas days jours terminés.", "crabel, stretch, toby crabel, orb crabel, crabel orb", ("breakout", 0, 1)),
    line("PREVQUARTER", "Previous Quarter High and Low", {}, HL, high_low("quarter"), "Plus haut et plus bas du trimestre précédent.", "Niveaux de long terme dont la cassure est suivie par beaucoup d'intervenants.",
         f"{previous_of('quarter')} Sorties : H, B.", "trimestre précédent, previous quarter high, pqh, pql", ("breakout", 0, 1)),
    line("PREVYEAR", "Previous Year High and Low", {}, HL, high_low("year"), "Plus haut et plus bas de l'année précédente.", "Niveaux de long terme dont la cassure est suivie par beaucoup d'intervenants.",
         f"{previous_of('year')} Sorties : H, B.", "année précédente, previous year high, pyh, pyl, plus haut de l'an dernier", ("breakout", 0, 1)),
    line("HILO52", "52-Week High and Low", {}, HL, year_extremes, "Plus haut et plus bas des 52 dernières semaines.", "Un nouveau plus haut de 52 semaines signale une tendance forte, un nouveau plus bas une faiblesse marquée.",
         "À l'instant t de l'ouverture de la bougie : plus haut des hauts et plus bas des bas des bougies ouvertes après t - 364 jours (non compris) et jusqu'à t compris, bougie en cours comprise. Vide tant que t - première bougie du tableau < 364 jours.",
         "52 week high, 52 semaines, plus haut 52 semaines, 52w high, plus haut annuel, 1 year high", ("breakout", 0, 1)),
    gauge("DIST52", "Distance to the 52-Week High and Low %", K, {}, ("from_high", "from_low"), year_distance, "Distance entre la clôture et les extrêmes des 52 dernières semaines.", "Proche de 0 sur la première ligne, le prix est près de son plus haut annuel.",
          "À l'instant t : H et B = plus haut des hauts et plus bas des bas des bougies ouvertes après t - 364 jours (non compris) et jusqu'à t compris. Sorties : 100 × (clôture / H - 1), 100 × (clôture / B - 1). Vide tant que t - première bougie < 364 jours.",
          "distance 52 week high, proximité plus haut annuel, 52w distance"),
    line("ATH", "All-Time High so Far", {}, ("high",), all_time_high, "Plus haut atteint depuis le début des données.", "Quand le prix le dépasse, plus aucun vendeur coincé ne se trouve au-dessus.",
         "Maximum des hauts de la première bougie du tableau à la bougie en cours comprise. Il dépend donc de la profondeur de l'historique chargé.", "all time high, plus haut historique, record, sommet historique, ath", None),
    line("QUARTEROPEN", "Quarter Open", {}, ("open",), open_of("quarter"), "Prix d'ouverture du trimestre.", "Au-dessus, le trimestre est haussier, en dessous il est baissier.", f"Première ouverture du trimestre civil UTC, répétée jusqu'à sa fin. {PART}", "ouverture du trimestre, quarterly open, qo"),
    line("YEAROPEN", "Year Open", {}, ("open",), open_of("year"), "Prix d'ouverture de l'année.", "Au-dessus, l'année est haussière, en dessous elle est baissière.", f"Première ouverture de l'année civile UTC, répétée jusqu'à sa fin. {PART}", "ouverture de l'année, yearly open, yo"),
    *(gauge(name, f"Move since the {en} Open %", C, {}, ("move",), move(unit), f"Performance depuis l'ouverture {fr}.", "Positif, la période est en hausse, négatif elle est en baisse.",
            f"Valeur = 100 × (clôture / première ouverture {fr} - 1), {cal}. {PART}", words, ("signed",))
      for name, en, unit, fr, cal, words in (
          ("WEEKMOVE", "Week", "week", "de la semaine", "semaine du lundi 00:00 UTC au dimanche", "wtd, week to date, performance semaine, variation hebdo"),
          ("MONTHMOVE", "Month", "month", "du mois", "mois civil UTC", "mtd, month to date, performance du mois, variation mensuelle"),
          ("YEARMOVE", "Year", "year", "de l'année", "année civile UTC", "ytd, year to date, performance annuelle, depuis le 1er janvier"))),
    line("PREVDAYMID", "Middle of the Previous Day", {}, ("middle",), middle("day"), "Milieu entre le plus haut et le plus bas de la veille.", "Au-dessus, les acheteurs ont repris plus de la moitié de la veille.", f"{previous_of('day')} Valeur = (H + B) / 2.",
         "milieu de la veille, previous day equilibrium, pd eq, mid veille, half back veille, 50 % veille"),
    line("PREVWEEKMID", "Middle of the Previous Week", {}, ("middle",), middle("week"), "Milieu entre le plus haut et le plus bas de la semaine précédente.", "Au-dessus, le prix est dans la moitié chère de la semaine passée.", f"{previous_of('week')} Valeur = (H + B) / 2.",
         "milieu semaine précédente, previous week equilibrium, pw eq, 50 % semaine"),
    line("HALFBACK", "Half-Back of the Day", {}, ("middle",), half_back, "Milieu entre le plus haut et le plus bas du jour en cours.", "Un repli qui tient au-dessus du milieu laisse la main aux acheteurs du jour.",
         f"{UDAY} Valeur = (plus haut + plus bas) / 2 depuis 00:00 UTC, bougie en cours comprise. {PART}", "half back, halfback, milieu du jour, mid of day, 50 % du jour"),
    line("WEEKRANGE", "High and Low of the Week so far", {}, HL, so_far("week"), "Plus haut et plus bas de la semaine en cours.", "Un nouvel extrême de la semaine montre que le mouvement s'étend.",
         f"Plus haut des hauts et plus bas des bas depuis le lundi 00:00 UTC, bougie en cours comprise. {PART}", "range de la semaine, week high low, plus haut de la semaine, current week high", ("breakout", 0, 1)),
    line("MONTHRANGE", "High and Low of the Month so far", {}, HL, so_far("month"), "Plus haut et plus bas du mois en cours.", "Un nouvel extrême du mois montre que le mouvement s'étend.",
         f"Plus haut des hauts et plus bas des bas depuis le 1er du mois 00:00 UTC, bougie en cours comprise. {PART}", "range du mois, month high low, plus haut du mois, current month high", ("breakout", 0, 1)),
    line("PREVHOUR", "Previous Hour High and Low", {}, HL, previous_hour, "Plus haut et plus bas de l'heure précédente.", "Leur cassure ou leur rejet sert de repère sur les petites unités de temps.",
         f"{STEP} Si le pas dépasse 60 minutes, tout est vide. Heure = heure pleine UTC. Plus haut et plus bas des bougies de l'heure d'avant présente dans le tableau. {PART} Vide pendant la première heure.",
         "previous hour high, heure précédente, phh, phl, hourly high low", ("breakout", 0, 1)),
    line("DAYCHANNEL", "Channel of the Last Days", {"days": 20}, HL, day_channel, "Plus haut et plus bas des derniers jours terminés, vus depuis une petite unité de temps.", "Une clôture au-delà est une cassure de plusieurs jours, comme chez les Turtles.",
         f"{UDAY} {PART} Plus haut des hauts et plus bas des bas des days derniers jours terminés, jour en cours exclu. Vide tant qu'il n'y en a pas days.", "20 day high, plus haut 20 jours, turtle breakout, canal journalier, ipda, 5 day high", ("breakout", 0, 1)),
    gauge("ADRPCT", "Average Daily Range %", "Volatility Indicators", {"days": 14}, ("range",), usual_range("day", "days"), "Amplitude moyenne des derniers jours, en pourcentage.", "Donne le chemin habituel d'une journée, utile pour des objectifs réalistes.",
          f"{UDAY} {PART} Amplitude d'un jour = 100 × (plus haut - plus bas) / ouverture. Valeur = moyenne simple des days derniers jours terminés, jour en cours exclu. Vide tant qu'il n'y en a pas days.",
          "adr, average daily range, amplitude moyenne journalière, daily atr, adr %", ("strength",), (0, None)),
    gauge("AWR", "Average Weekly Range %", "Volatility Indicators", {"weeks": 4}, ("range",), usual_range("week", "weeks"), "Amplitude moyenne des dernières semaines, en pourcentage.", "Donne le chemin habituel d'une semaine.",
          f"Semaine du lundi 00:00 UTC au dimanche. {PART} Amplitude = 100 × (plus haut - plus bas) / ouverture. Valeur = moyenne simple des weeks dernières semaines terminées, semaine en cours exclue. Vide tant qu'il n'y en a pas weeks.",
          "awr, average weekly range, amplitude hebdomadaire moyenne", ("strength",), (0, None)),
    gauge("INSIDEDAY", "Yesterday was an Inside Day", C, {}, ("hit",), inside_day, "Dit si la veille est restée à l'intérieur du jour d'avant.", "À 1, le marché s'est resserré et une sortie de range devient plus probable.",
          f"{UDAY} {PART} 1 si plus haut de la veille < plus haut de l'avant-veille et plus bas de la veille > plus bas de l'avant-veille, 0 sinon. Vide pendant les deux premiers jours.", "inside day, jour intérieur, journée interne, id nr", None, FLAG),
    gauge("NARROWDAY", "Yesterday was the Narrowest Day (NR7)", C, {"days": 7}, ("hit",), narrow_day, "Dit si la veille a eu la plus petite amplitude des derniers jours.", "À 1, le calme de la veille précède souvent un mouvement plus ample.",
          f"{UDAY} {PART} Amplitude = plus haut - plus bas. 1 si l'amplitude de la veille est <= à la plus petite des days derniers jours terminés (veille comprise), 0 sinon. Vide tant qu'il n'y a pas days jours terminés.",
          "nr7, nr4, narrow range day, jour étroit, crabel nr7", None, FLAG),
    line("MURREY", "Murrey Math Lines", {"n": 64}, tuple(f"line{i}" for i in range(9)), murrey, "Découpe le range récent en huit parts égales.", "Les lignes 0 et 8 sont des extrêmes, la ligne 4 est l'équilibre.",
         "Version à huitièmes du range, la plus répandue en graphique, et non l'octave fixe d'origine. A = plus bas des bas et Z = plus haut des hauts des n dernières bougies, bougie en cours comprise. Ligne i = A + (Z - A) × i / 8 pour i de 0 à 8. Vide avant la bougie n - 1.",
         "murrey math, murray math, murrey lines, lignes de murrey, huitièmes de gann, gann eighths", ("level", 4)),
    gauge("SQUARE9", "Distance to the Gann Square of Nine Levels %", K, {"angle": 45}, ("up", "down"), square_of_nine, "Distance entre la clôture et les niveaux du carré de neuf de Gann les plus proches.", "Près de 0, le prix est sur un niveau du carré de neuf.",
          "t = angle / 180, angle entier borné entre 1 et 360. U = 10^(3 - partie entière inférieure de (log10(clôture) + 1e-9)), qui écrit le prix avec quatre chiffres avant la virgule. k = partie entière inférieure de (racine(clôture × U) / t + 1e-9). "
          "Niveau du dessus = ((k + 1) t)² / U, niveau du dessous = (k t)² / U. Sorties : 100 × (dessus / clôture - 1), 100 × (dessous / clôture - 1). Vide si la clôture est <= 0.", "gann square of nine, square of 9, carré de neuf, carré de 9, so9, gann levels", None),
    signal("GANNSWING", "Gann Swing Direction", {"n": 2}, gann_swing, "Sens du dernier swing de Gann, fondé sur des hauts ou des bas qui s'enchaînent.", "1 après plusieurs hauts croissants, -1 après plusieurs bas décroissants.",
           "Deux compteurs : hauts strictement supérieurs au haut précédent, à la suite, et bas strictement inférieurs au bas précédent, à la suite. Un compteur retombe à 0 dès que sa suite est rompue. Le sens passe à 1 quand le premier est >= n et pas le second, "
           "à -1 quand le second est >= n et pas le premier, et reste inchangé sinon. Il commence à 0 à la première bougie.", "gann swing, gann swing chart, swing de gann, 2 bar swing, trend de gann", "Trend", "signed"),
    line("DARVAS", "Darvas Box", {"n": 3}, ("top", "bottom"), darvas, "Boîte formée par un sommet puis un creux que le prix ne dépasse plus.", "Une clôture au-dessus de la boîte relance la hausse, une clôture en dessous l'annule.",
           "Recherche du sommet : candidat x = haut de la première bougie. À chaque bougie suivante, si haut > x alors x = haut et compteur = 0, sinon compteur + 1. Au n-ième, le sommet est x, le candidat de creux y est le bas de cette bougie, compteur = 0. "
           "Recherche du creux, dès la bougie suivante : si haut > x, on revient à la recherche du sommet avec x = haut et compteur = 0. Sinon si bas < y alors y = bas et compteur = 0, sinon compteur + 1. Au n-ième la boîte (x, y) est complète et s'affiche dès cette bougie. "
           "Ensuite, une clôture > sommet ou < creux de la boîte relance la recherche du sommet avec x = haut de cette bougie et compteur = 0. La dernière boîte complète reste affichée jusqu'à la suivante. Vide avant la première.",
           "darvas, boîte de darvas, nicolas darvas, darvas box", ("breakout", 0, 1)),
    signal("PREVDAYSWEEP", "Sweep of the Previous Day High or Low", {}, level_sweep("day"), "Repère une bougie qui dépasse un extrême de la veille puis clôture du bon côté.", "Un achat vient d'un faux passage sous le plus bas de la veille, une vente d'un faux passage au-dessus du plus haut.",
           f"{previous_of('day')} Valeur = (bas < B et clôture > B) - (haut > H et clôture < H), soit 1, -1 ou 0. 0 tant que H et B sont inconnus.", "pdh sweep, pdl sweep, fausse cassure veille, balayage veille, liquidity sweep previous day"),
    signal("PREVWEEKSWEEP", "Sweep of the Previous Week High or Low", {}, level_sweep("week"), "Repère une bougie qui dépasse un extrême de la semaine précédente puis clôture du bon côté.",
           "Un achat vient d'un faux passage sous le plus bas de la semaine passée, une vente d'un faux passage au-dessus du plus haut.",
           f"{previous_of('week')} Valeur = (bas < B et clôture > B) - (haut > H et clôture < H), soit 1, -1 ou 0. 0 tant que H et B sont inconnus.", "pwh sweep, pwl sweep, fausse cassure semaine, liquidity sweep previous week"),

    count("QUARTER", "Quarter of the Year", quarter, "Numéro du trimestre en cours.", "Permet de garder ou d'écarter certains trimestres.", "Trimestre civil de la date UTC de la bougie : 1 de janvier à mars, 4 d'octobre à décembre.", "trimestre, quarter, q1 q2 q3 q4", ("quarter",), (1, 4)),
    count("WEEKOFYEAR", "Week of the Year", week_of_year, "Numéro de la semaine dans l'année.", "Permet de tester des effets de calendrier précis.", "Numéro de semaine ISO 8601 de la date UTC, de 1 à 53 (la semaine 1 contient le premier jeudi de l'année).", "semaine de l'année, week number, iso week, numéro de semaine",
          ("week",), (1, 53)),
    count("YEARDAY", "Day of the Year", day_of_year, "Numéro du jour dans l'année.", "Permet de tester une saisonnalité jour par jour.", "Rang de la date UTC dans l'année, 1 pour le 1er janvier, 365 ou 366 pour le 31 décembre.", "jour de l'année, day of year, quantième", ("day",), (1, 366)),
    count("WEEKOFMONTH", "Week of the Month", week_of_month, "Numéro de la semaine dans le mois, de 1 à 5.", "Permet de garder ou d'écarter le début ou la fin du mois.", "Partie entière de ((jour du mois UTC - 1) / 7) + 1 : jours 1 à 7 = 1, 8 à 14 = 2, et ainsi de suite.",
          "semaine du mois, week of month", ("week",), (1, 5)),
    count("TRADINGDAY", "Trading Day of the Month", trading_day, "Rang du jour ouvré dans le mois.", "Sert aux effets de calendrier comptés en jours de bourse.", "Nombre de jours du lundi au vendredi entre le 1er du mois et la date UTC de la bougie, tous deux compris. Les jours fériés ne sont pas retirés. Le week-end garde le rang du vendredi, 0 si le mois n'a pas encore eu de jour ouvré.",
          "trading day of month, tdom, jour ouvré du mois, jour de bourse", ("day",), (0, 23)),
    flag("TURNOFMONTH", "Turn of the Month", turn_of_month, "Dit si l'on est autour du changement de mois.", "À 1, on se trouve dans les jours où les flux de fin et de début de mois se concentrent.",
         "Jours ouvrés = lundi à vendredi, dates UTC, jours fériés non retirés. 1 si la date est un jour ouvré et fait partie des before derniers ou des after premiers jours ouvrés de son mois, 0 sinon.", "turn of the month, tom, effet fin de mois, début de mois, changement de mois",
         {"before": 1, "after": 3}),
    flag("SANTARALLY", "Santa Claus Rally Days", santa, "Dit si l'on est dans les jours du rallye de Noël.", "À 1, on se trouve dans la courte période suivie chaque fin d'année.",
         "Jours ouvrés = lundi à vendredi, dates UTC, jours fériés non retirés (Noël et le 1er janvier comptent donc). 1 pendant les 5 derniers jours ouvrés de décembre et les 2 premiers de janvier, 0 sinon.", "santa rally, rallye de noël, santa claus rally, fin d'année"),
    count("HALLOWEEN", "Halloween Season", halloween, "Jours restants dans la saison forte de novembre à avril, en négatif pendant la saison faible.", "Positif de novembre à avril, négatif de mai à octobre.",
          "Date UTC. De novembre à avril : nombre de jours jusqu'au prochain 1er mai. De mai à octobre : moins le nombre de jours jusqu'au prochain 1er novembre.", "sell in may, halloween effect, saisonnalité, vendre en mai, best six months, effet halloween", ("days",), (-184, 182), ("signed",)),
    flag("OPEX", "Monthly Option Expiry", expiry(), "Repère le jour et la semaine d'expiration mensuelle des options américaines.", "Les volumes et les mouvements y sont souvent inhabituels.",
         "Dates de New York. Échéance = troisième vendredi du mois, soit le vendredi dont le quantième est entre 15 et 21. day = 1 ce jour-là. week = 1 du lundi au vendredi de cette semaine. 0 sinon. Les jours fériés ne sont pas pris en compte.",
         "opex, expiration des options, option expiration, third friday, troisième vendredi, monthly expiry", outputs=("day", "week")),
    flag("QUADWITCH", "Quadruple Witching", expiry(True), "Repère le jour et la semaine des quatre sorcières.", "Options et contrats à terme expirent ensemble, ce qui gonfle les volumes.",
         "Dates de New York. Troisième vendredi (quantième de 15 à 21) de mars, juin, septembre et décembre. day = 1 ce jour-là. week = 1 du lundi au vendredi de cette semaine. 0 sinon. Les jours fériés ne sont pas pris en compte.",
         "quadruple witching, triple witching, quatre sorcières, trois sorcières, witching day", outputs=("day", "week")),
    flag("FIRSTFRIDAY", "First Friday of the Month", first_friday, "Dit si l'on est le premier vendredi du mois.", "C'est en général le jour des chiffres de l'emploi américain.", "Date de New York. 1 si c'est un vendredi dont le quantième est entre 1 et 7, 0 sinon. Le calendrier officiel peut décaler la publication.",
         "nfp, non farm payrolls, premier vendredi, emploi américain, jobs report"),
    flag("OVERLAP", "London and New York Overlap", overlap, "Dit si Londres et New York sont ouvertes en même temps.", "À 1, on est dans les heures où le marché des changes est le plus actif.",
         "1 si l'heure d'ouverture de la bougie est >= 8 h 00 et < 17 h 00 à la fois à Londres et à New York, chacune avec son heure d'été, 0 sinon.", "overlap, chevauchement, london new york overlap, session overlap"),
    flag("LUNCHHOUR", "New York Lunch Hour", clock_flag(720, 780), "Dit si l'on est à l'heure du déjeuner à New York.", "À 1, l'activité est souvent plus faible et les cassures moins fiables.", "1 si l'heure d'ouverture de la bougie est >= 12 h 00 et < 13 h 00 à New York, heure d'été comprise, 0 sinon.",
         "lunch, midi new york, pause déjeuner, lunch hour, no trade zone"),
    flag("FIRSTHOUR", "First Hour of New York", clock_flag(570, 630), "Dit si l'on est dans la première heure de la séance de New York.", "À 1, les volumes sont élevés et les mouvements rapides.", "1 si l'heure d'ouverture de la bougie est >= 9 h 30 et < 10 h 30 à New York, heure d'été comprise, 0 sinon.",
         "first hour, première heure, opening hour, ouverture us"),
    flag("POWERHOUR", "Last Hour of New York", clock_flag(900, 960), "Dit si l'on est dans la dernière heure de la séance de New York.", "À 1, les volumes remontent à l'approche de la clôture.", "1 si l'heure d'ouverture de la bougie est >= 15 h 00 et < 16 h 00 à New York, heure d'été comprise, 0 sinon.",
         "power hour, dernière heure, last hour, closing hour, clôture us"),
    count("SINCELONDON", "Minutes since the London Open", since_london, "Minutes écoulées depuis l'ouverture de Londres.", "Négatif avant 8 h à Londres, positif ensuite.", "Heure de Londres de la bougie en minutes depuis minuit, heure d'été comprise, moins 480.", "minutes depuis londres, london open, ouverture de londres, time since london",
          ("minutes",), (-480, 959)),
    count("BAROFDAY", "Bar Number in the Day", bar_of_day, "Rang de la bougie dans la journée.", "Permet de viser une bougie précise du jour.", f"{UDAY} 1 pour la première bougie du jour présente dans le tableau, puis 1 de plus à chaque bougie.", "numéro de bougie, bar number, bar count, bougie du jour", ("bar",), (1, None)),
    count("FUNDINGTIME", "Minutes to the Next Funding", funding, "Minutes avant le prochain paiement de financement des contrats perpétuels.", "Près de 0, certains positionnements se ferment avant le paiement. Compté toutes les 8 heures comme sur Binance, certaines plateformes paient toutes les heures.",
          "Paiements à 00:00, 08:00 et 16:00 UTC. Valeur = 480 - (minutes depuis minuit UTC modulo 480), donc 480 à l'heure exacte du paiement.", "funding, funding rate time, financement perpétuel, crypto funding countdown", ("minutes",), (1, 480)),
    count("MOONPHASE", "Moon Phase", moon, "Âge de la lune en jours et part éclairée en pourcentage.", "Autour de 14,8 jours c'est la pleine lune, autour de 0 ou de 29,5 la nouvelle lune.",
          "Lune moyenne. age = (minutes entre le 6 janvier 2000 18:14 UTC et l'ouverture de la bougie) / 1440, modulo 29,530588853. light = 50 × (1 - cos(2 pi × age / 29,530588853)).", "phase de la lune, lune, moon, full moon, new moon, pleine lune, nouvelle lune",
          ("age", "light"), (0, 100)),
    gauge("WEEKENDGAP", "Weekend Gap %", K, {}, ("gap",), weekend_gap, "Écart entre la reprise du dimanche soir et la clôture du vendredi.", "Positif, la semaine a rouvert plus haut, négatif plus bas.",
          f"{STEP} Si le pas dépasse 1440 minutes, tout est vide. Semaine = bougies ouvertes du dimanche 18 h 00 au vendredi 17 h 00 non compris, heure de New York, heure d'été comprise. Valeur = 100 × (ouverture de la première bougie de la semaine / "
          "clôture de la dernière bougie de la semaine précédente - 1), gardée jusqu'à la semaine suivante. Vide pendant la première semaine.", "gap du week-end, weekend gap, sunday gap, gap du lundi, monday gap", ("signed",)),
    *(gauge(name, label, C, {par: n}, ("drift",), habit(unit, par, least), what, "Positif, ce moment a plutôt été haussier dans le passé récent, sans garantie pour la suite.",
            f"{cal} {PART} Rendement d'une période = 100 × (dernière clôture / première ouverture - 1). Valeur = moyenne simple des rendements des {par} dernières périodes terminées {same}, période en cours exclue. S'il y en a moins, on prend celles qui existent, "
            f"et la valeur est vide sous {least}. {par} vaut au moins {least}.", words, ("signed",))
      for name, label, par, n, unit, least, what, cal, same, words in (
          ("WEEKDAYDRIFT", "Usual Move of this Weekday %", "weeks", 12, "day", 4, "Mouvement moyen des mêmes jours de la semaine dans le passé.", "Période = jour UTC.", "du même jour de la semaine",
           "effet jour de la semaine, day of week effect, saisonnalité lundi, weekday seasonality"),
          ("HOURDRIFT", "Usual Move of this Hour %", "days", 20, "hour", 5, "Mouvement moyen de la même heure les jours passés.", f"{STEP} Si le pas dépasse 60 minutes, tout est vide. Période = heure pleine UTC.", "à la même heure UTC",
           "saisonnalité intraday, hour of day effect, time of day, effet horaire"),
          ("MONTHDRIFT", "Usual Move of this Month %", "years", 10, "month", 2, "Mouvement moyen du même mois les années passées.", "Période = mois civil UTC.", "du même mois de l'année",
           "saisonnalité mensuelle, seasonality, monthly seasonality, effet janvier, january effect"))),
]
