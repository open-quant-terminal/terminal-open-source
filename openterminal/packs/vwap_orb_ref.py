"""Second version of the vwap_orb family, written from the text of the formulas only: plain loops, nothing shared with the first one."""
from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from ..reference_extra import monday

NAN = float("nan")
NY, LONDON, BERLIN, TOKYO = "America/New_York", "Europe/London", "Europe/Berlin", "Asia/Tokyo"
CASH = (NY, 570, 960)


# ---------------------------------------------------------------- shared pieces

def arr(df, *names):
    return [[float(x) for x in df[k]] for k in names]


def blank(n, x=NAN):
    return np.full(n, x)


def seconds(df):
    return [int(t.timestamp()) for t in df["timestamp"]]


def clock(df, tz=None):
    zone = ZoneInfo(tz) if tz else UTC
    return [datetime.fromtimestamp(s, zone) for s in seconds(df)]


def minute_of(t):
    return t.hour * 60 + t.minute + t.second / 60


def step_of(df):
    s = seconds(df)
    return float(np.median([(b - a) / 60 for a, b in zip(s, s[1:], strict=False)])) if len(s) > 1 else 0.0


def session_days(df, tz, start, end):
    """Day on which the session of each bar started, None outside."""
    out = []
    for t in clock(df, tz):
        m = minute_of(t)
        if start < end:
            out.append(t.date() if start <= m < end else None)
        elif m >= start:
            out.append(t.date())
        else:
            out.append(t.date() - timedelta(days=1) if m < end else None)
    return out


def future_weeks(df):
    """Sunday on which the week of the futures started, None from Friday 17:00 to Sunday 18:00 in New York."""
    out = []
    for t in clock(df, NY):
        w, m = t.isoweekday() % 7, minute_of(t)  # Sunday is 0
        closed = w == 6 or (w == 5 and m >= 1020) or (w == 0 and m < 1080)
        out.append(None if closed else t.date() - timedelta(days=w))
    return out


def starts(ids):
    """(first bar of a session, last bar of the session before or None)."""
    out, last_id, last = {}, None, None
    for i, k in enumerate(ids):
        if k is None:
            continue
        if k != last_id:
            out[i] = last
            last_id = k
        last = i
    return out


def period_ids(df, unit):
    out = []
    for t, real in zip(clock(df), clock(monday(df)), strict=True):  # a Sunday evening goes with Monday
        d, r = t.date(), real.date()
        out.append({"hour": (d, t.hour), "day": r, "week": r - timedelta(days=r.weekday()), "month": (d.year, d.month),
                    "quarter": (d.year, (d.month - 1) // 3), "year": d.year}[unit])
    return out


class Periods:
    def __init__(self, df, unit):
        o, h, low, c = arr(df, "open", "high", "low", "close")
        self.of, self.rows, self.first, self.keys = [], [], [], []
        for i, k in enumerate(period_ids(df, unit)):
            if not self.keys or self.keys[-1] != k:
                self.keys.append(k)
                self.first.append(i)
                self.rows.append([o[i], h[i], low[i], c[i]])
            else:
                r = self.rows[-1]
                r[1], r[2], r[3] = max(r[1], h[i]), min(r[2], low[i]), c[i]
            self.of.append(len(self.keys) - 1)

    def done(self, i, n):
        """The n periods finished before the one of bar i, or None."""
        k = self.of[i]
        return self.rows[k - n:k] if k >= n else None


def spans(df, first, dev=False):
    """VWAP, and deviation, from bar first[i] to bar i. first[i] is None when unknown."""
    h, low, c, v = arr(df, "high", "low", "close", "volume")
    p = np.array([(a + b + d) / 3 for a, b, d in zip(h, low, c, strict=True)])
    v = np.array(v)
    m, s = blank(len(p)), blank(len(p))
    old, pv, vv = None, 0.0, 0.0
    for i, a in enumerate(first):
        if a is None:
            old = None
            continue
        if a == old:
            pv, vv = pv + p[i] * v[i], vv + v[i]
        else:
            pv, vv, old = float((p[a:i + 1] * v[a:i + 1]).sum()), float(v[a:i + 1].sum()), a
        if vv > 0:
            m[i] = pv / vv
            if dev:
                s[i] = math.sqrt(max(0.0, float((v[a:i + 1] * (p[a:i + 1] - m[i]) ** 2).sum()) / vv))
    return m, s


def since_period(df, unit):
    x = Periods(df, unit)
    return [x.first[k] for k in x.of]


def day_vwap(df, dev=False):
    return spans(df, since_period(df, "day"), dev)


def fan(m, s):
    return m, m + s, m - s, m + 2 * s, m - 2 * s, m + 3 * s, m - 3 * s


def atr14(df):
    h, low, c = arr(df, "high", "low", "close")
    out, t, a = blank(len(c)), [], NAN
    for i in range(1, len(c)):
        t.append(max(h[i], c[i - 1]) - min(low[i], c[i - 1]))
        if i == 14:
            a = sum(t) / 14
        elif i > 14:
            a = (13 * a + t[-1]) / 14
        out[i] = a
    return out


def camp(c, m):
    """1 above the VWAP, -1 under, 0 neutral or unknown."""
    return [1 if x - y > 1e-9 * y else -1 if x - y < -1e-9 * y else 0 for x, y in zip(c, m, strict=True)]


# ---------------------------------------------------------------- VWAP

def session_vwap(tz, start, end):
    def f(df, p):
        if step_of(df) > 240:
            return blank(len(df))
        s, last, first = starts(session_days(df, tz, start, end)), None, []
        for i in range(len(df)):
            last = i if i in s else last
            first.append(last)
        return spans(df, first)[0]
    return f


def period_vwap(unit):
    return lambda df, p: spans(df, since_period(df, unit))[0]


def busiest(df, p):
    n, (v,) = max(1, int(p["n"])), arr(df, "volume")
    first = [None if i < n - 1 else max(range(i - n + 1, i + 1), key=lambda j: (v[j], j)) for i in range(len(v))]
    return spans(df, first)[0]


def extreme(df, p):
    n, (h, low) = max(1, int(p["n"])), arr(df, "high", "low")
    out = []
    for x in (h, [-a for a in low]):
        first = []
        for i in range(len(x)):
            if i < n - 1:
                first.append(None)
                continue
            w = x[i - n + 1:i + 1][::-1]
            first.append(i - w.index(max(w)))
        out.append(spans(df, first)[0])
    return tuple(out)


def gap_vwap(df, p):
    o, c = arr(df, "open", "close")
    s = {i: i - 1 if i else None for i in range(len(o))} if step_of(df) > 240 else starts(session_days(df, *CASH))
    last, first = None, []
    for i in range(len(o)):
        if s.get(i) is not None and abs(100 * (o[i] / c[s[i]] - 1)) >= p["size"]:
            last = i
        first.append(last)
    return spans(df, first)[0]


def days_vwap(df, p):
    x, n = Periods(df, "day"), max(1, int(p["days"]))
    return spans(df, [x.first[k - n + 1] if k >= n - 1 else None for k in x.of])[0]


def period_bands(unit):
    return lambda df, p: fan(*spans(df, since_period(df, unit), True))


def cash_bands(df, p):
    if step_of(df) > 240:
        return tuple(blank(len(df)) for _ in range(7))
    ids, last, first = session_days(df, *CASH), None, []
    s = starts(ids)
    for i, k in enumerate(ids):
        last = i if i in s else last
        first.append(None if k is None else last)
    return fan(*spans(df, first, True))


def rolling_bands(df, p):
    n = max(1, int(p["n"]))
    return fan(*spans(df, [i - n + 1 if i >= n - 1 else None for i in range(len(df))], True))


def previous_vwap(unit):
    def f(df, p):
        x, m = Periods(df, unit), spans(df, since_period(df, unit))[0]
        return np.array([m[x.first[k] - 1] if k else NAN for k in x.of])
    return f


def vwap_z(df, p):
    m, s = day_vwap(df, True)
    return np.array([(c - a) / b if b > 1e-7 * a else NAN for c, a, b in zip(arr(df, "close")[0], m, s, strict=True)])


def vwap_slope(df, p):
    lag, m, a, d = max(1, int(p["lag"])), day_vwap(df)[0], atr14(df), period_ids(df, "day")
    return np.array([(m[i] - m[i - lag]) / lag / a[i] if i >= lag and d[i] == d[i - lag] and a[i] > 0 else NAN for i in range(len(m))])


def reclaim(df, p):
    n, d = max(1, int(p["n"])), period_ids(df, "day")
    s, out = camp(arr(df, "close")[0], day_vwap(df)[0]), blank(len(df), 0)
    for i in range(n, len(s)):
        if s[i] and d[i] == d[i - n] and all(s[j] == -s[i] for j in range(i - n, i)):
            out[i] = s[i]
    return out


def reject(df, p):
    h, low, c = arr(df, "high", "low", "close")
    m, d, out = day_vwap(df)[0], period_ids(df, "day"), blank(len(df), 0)
    s = camp(c, m)
    for i in range(1, len(c)):
        if d[i] == d[i - 1] and s[i] == s[i - 1] and ((s[i] > 0 and low[i] <= m[i]) or (s[i] < 0 and h[i] >= m[i])):
            out[i] = s[i]
    return out


def first_touch(df, p):
    h, low, c = arr(df, "high", "low", "close")
    m, a, d, out = day_vwap(df)[0], atr14(df), period_ids(df, "day"), blank(len(df), 0)
    away, side, over = max(0.01, p["away"]), 0, False
    for i in range(len(c)):
        if i == 0 or d[i] != d[i - 1]:
            side, over = 0, False
        if over or not a[i] > 0:
            continue
        if side == 0:
            side = 1 if c[i] - m[i] >= away * a[i] else -1 if c[i] - m[i] <= -away * a[i] else 0
        elif (side > 0 and low[i] <= m[i]) or (side < 0 and h[i] >= m[i]):
            out[i], over = side, True
    return out


def above_share(df, p):
    m, x, out = day_vwap(df)[0], Periods(df, "day"), blank(len(df))
    s = camp(arr(df, "close")[0], m)
    for i, k in enumerate(x.of):
        w = [s[j] for j in range(x.first[k], i + 1) if m[j] == m[j]]
        if m[i] == m[i]:
            out[i] = 100 * w.count(1) / len(w)
    return out


def against_twap(df, p):
    q, x, m = [sum(r) / 4 for r in zip(*arr(df, "open", "high", "low", "close"), strict=True)], Periods(df, "day"), day_vwap(df)[0]
    return np.array([100 * (m[i] / (sum(q[x.first[k]:i + 1]) / (i + 1 - x.first[k])) - 1) for i, k in enumerate(x.of)])


def vwap_mean(df, p):
    n, m = max(1, int(p["n"])), day_vwap(df)[0]
    return np.array([sum(m[i - n + 1:i + 1]) / n if i >= n - 1 else NAN for i in range(len(m))])


def band_touch(df, p):
    h, low, c = arr(df, "high", "low", "close")
    m, s = day_vwap(df, True)
    out = blank(len(c), 0)
    for i in range(len(c)):
        if s[i] > 1e-7 * m[i]:
            up, dn = m[i] + p["mult"] * s[i], m[i] - p["mult"] * s[i]
            out[i] = int(low[i] <= dn < c[i]) - int(h[i] >= up > c[i])
    return out


def crosses(df, p):
    s, d, out = camp(arr(df, "close")[0], day_vwap(df)[0]), period_ids(df, "day"), blank(len(df), 0)
    last = k = 0
    for i, x in enumerate(s):
        if i == 0 or d[i] != d[i - 1]:
            last = k = 0
        if x:
            k += last == -x
            last = x
        out[i] = k
    return out


def stack(df, p):
    c = arr(df, "close")[0]
    s = [camp(c, spans(df, since_period(df, u))[0]) for u in ("day", "week", "month")]
    return np.array([float(a) if a == b == d else 0.0 for a, b, d in zip(*s, strict=True)])


def band_width(df, p):
    m, s = day_vwap(df, True)
    return 200 * np.where(s <= 1e-7 * m, 0, s) / m


# ---------------------------------------------------------------- opening range

class Opening:
    """Range of the first minutes after an opening hour. The day runs from one opening to the next."""

    def __init__(self, df, tz, at, minutes):
        self.o, self.h, self.low, self.c, self.v = arr(df, "open", "high", "low", "close", "volume")
        self.n, step = len(self.c), step_of(df)
        self.on = step <= 240
        size = max(min(max(int(minutes), 1), 720), step)
        self.day, self.age, self.known, self.window, self.box = [], [], [], [], []
        old, w = None, []
        for i, t in enumerate(clock(df, tz)):
            m = minute_of(t)
            d, age = (t.date(), m - at) if m >= at else (t.date() - timedelta(days=1), m - at + 1440)
            if d != old:
                old, w = d, []
            if age < size:
                w = [*w, i]
            known = self.on and bool(w) and age + step >= size
            self.day.append(d)
            self.age.append(age)
            self.known.append(known)
            self.window.append(w)
            self.box.append((max(self.h[j] for j in w), min(self.low[j] for j in w)) if known else (NAN, NAN))
        self.size = size

    def new_day(self, i):
        return i == 0 or self.day[i] != self.day[i - 1]

    def active(self, i):
        return self.known[i] and self.size <= self.age[i] < 390

    def beyond(self, i):
        up, dn = self.box[i]
        return 1 if self.c[i] > up else -1 if self.c[i] < dn else 0


def opening(tz, at):
    def f(df, p):
        x = Opening(df, tz, at, p.get("minutes", 60))
        return np.array([b[0] for b in x.box]), np.array([b[1] for b in x.box])
    return f


def cash_open(df, p):
    return Opening(df, NY, 570, p.get("minutes", 60))


def extensions(df, p):
    a, b = opening(NY, 570)(df, p)
    r = a - b
    return a + r / 2, b - r / 2, a + r, b - r, a + 2 * r, b - 2 * r


def targets(df, p):
    a, b = opening(NY, 570)(df, p)
    r = a - b
    return a + p["first"] * r, b - p["first"] * r, a + p["second"] * r, b - p["second"] * r


def middle(df, p):
    a, b = opening(NY, 570)(df, p)
    return (a + b) / 2


def finished(df, tz, start, end):
    """For each bar, the list of finished sessions so far: (high, low, last close)."""
    h, low, c = arr(df, "high", "low", "close")
    out, done, now, old = [], [], None, None
    for i, k in enumerate(session_days(df, tz, start, end)):
        if now is not None and k != old:
            done, now = [*done[-400:], tuple(now)], None
        if k is not None:
            now = [h[i], low[i], c[i]] if now is None else [max(now[0], h[i]), min(now[1], low[i]), c[i]]
        old = k
        out.append(done)
    return out


def opening_width(df, p):
    x, n, out = cash_open(df, p), max(1, int(p["days"])), blank(len(df))
    for i, done in enumerate(finished(df, *CASH)):
        if x.known[i] and len(done) >= n:
            usual = sum(a - b for a, b, _ in done[-n:]) / n
            if usual > 0:
                out[i] = 100 * (x.box[i][0] - x.box[i][1]) / usual
    return out


def breaks(x):
    """Side of the first break and its bar, as known at each bar."""
    side, bar, out = 0, None, []
    for i in range(x.n):
        if x.new_day(i):
            side, bar = 0, None
        if side == 0 and x.active(i) and x.beyond(i):
            side, bar = x.beyond(i), i
        out.append((side, bar))
    return out


def break_side(df, p):
    x = cash_open(df, p)
    return np.array([float(s) if k else NAN for k, (s, _) in zip(x.known, breaks(x), strict=True)])


def break_bar(df, p):
    return np.array([float(s) if b == i else 0.0 for i, (s, b) in enumerate(breaks(cash_open(df, p)))])


def break_volume(df, p):
    x, out, over = cash_open(df, p), blank(len(df), 0), False
    for i in range(x.n):
        over = False if x.new_day(i) else over
        if not over and x.active(i) and x.beyond(i):
            usual = sum(x.v[j] for j in x.window[i]) / len(x.window[i])
            if usual > 0 and x.v[i] >= p["mult"] * usual:
                out[i], over = x.beyond(i), True
    return out


def retest(df, p, fail=False):
    x, out, over = cash_open(df, p), blank(len(df), 0), False
    for i, (s, bar) in enumerate(breaks(x)):
        over = False if x.new_day(i) else over
        if over or not s or i == bar or not x.active(i):
            continue
        if x.beyond(i) != s:
            out[i], over = (-s if fail else 0), True
        elif not fail and (x.low[i] <= x.box[i][0] if s > 0 else x.h[i] >= x.box[i][1]):
            out[i], over = s, True
    return out


def first_candle(df, p):
    x = cash_open(df, p)
    return np.array([float(np.sign(x.c[w[-1]] - x.o[w[0]])) if k else NAN for k, w in zip(x.known, x.window, strict=True)])


def open_extreme(df, p):
    x = cash_open(df, p)
    return np.array([float(x.o[w[0]] == b[1]) - float(x.o[w[0]] == b[0]) if k else NAN for k, w, b in zip(x.known, x.window, x.box, strict=True)])


def london_break(df, p):
    h, low, c = arr(df, "high", "low", "close")
    out, old, up, dn, over = blank(len(c), 0), None, NAN, NAN, False
    if step_of(df) > 240:
        return blank(len(c))
    for i, t in enumerate(clock(df, LONDON)):
        m = minute_of(t)
        if t.date() != old:
            old, up, dn, over = t.date(), NAN, NAN, False
        if m < 480:
            up, dn = max(h[i], up) if up == up else h[i], min(low[i], dn) if dn == dn else low[i]
        elif m < 720 and not over and (c[i] > up or c[i] < dn):
            out[i], over = (1 if c[i] > up else -1), True
    return out


def first_week(df, p):
    h, low = arr(df, "high", "low")
    a, b, old, w = blank(len(h)), blank(len(h)), None, []
    for i, t in enumerate(clock(df)):
        if (t.year, t.month) != old:
            old, w = (t.year, t.month), []
        if t.day <= 7:
            w.append(i)
        elif w:
            a[i], b[i] = max(h[j] for j in w), min(low[j] for j in w)
    return a, b


# ---------------------------------------------------------------- last sessions and gaps

def last_session(tz, start, end, what=(0, 1)):
    def f(df, p):
        done = finished(df, tz, start, end) if step_of(df) <= 240 else [[]] * len(df)
        return tuple(np.array([d[-1][k] if d else NAN for d in done]) for k in what)
    return f


def open_at(df, p):
    o, out, last, old = arr(df, "open")[0], blank(len(df)), NAN, None
    if step_of(df) > 240:
        return out
    at = round(min(max(p["hour"], 0), 23.99) * 60)
    for i, t in enumerate(clock(df, NY)):
        m = minute_of(t)
        d, age = (t.date(), m - at) if m >= at else (t.date() - timedelta(days=1), m - at + 1440)
        if age < 240 and d != old:
            old, last = d, o[i]
        out[i] = last
    return out


def session_gap(ids_of, limit):
    def f(df, p):
        o, c = arr(df, "open", "close")
        out, last = blank(len(o)), NAN
        if step_of(df) > limit:
            return out
        for i, prev in ((i, starts_.get(i, -1)) for starts_ in [starts(ids_of(df))] for i in range(len(o))):
            if prev is not None and prev >= 0:
                last = 100 * (o[i] / c[prev] - 1)
            out[i] = last
        return out
    return f


def open_gap(ids_of, limit):
    def f(df, p):
        o, h, low, c = arr(df, "open", "high", "low", "close")
        level, side, r, s, seen = blank(len(o)), blank(len(o)), NAN, 0, False
        if step_of(df) > limit:
            return level, side
        begin = starts(ids_of(df))
        for i in range(len(o)):
            if begin.get(i) is not None:
                seen, r = True, c[begin[i]]
                s = (o[i] > r) - (o[i] < r)
            if (s > 0 and low[i] <= r) or (s < 0 and h[i] >= r):
                s = 0
            if seen:
                side[i] = s
                level[i] = r if s else NAN
        return level, side
    return f


def cash_days(df):
    return session_days(df, *CASH)


def open_location(df, p):
    o, out, now = arr(df, "open")[0], blank(len(df)), NAN
    if step_of(df) > 240:
        return out
    begin, done = starts(cash_days(df)), finished(df, *CASH)
    for i in range(len(o)):
        if begin.get(i) is not None:
            up, dn, _ = done[i][-1]
            now = float(o[i] > up) - float(o[i] < dn)
        out[i] = now
    return out


# ---------------------------------------------------------------- levels of a period

def from_last(unit, width, fn):
    """fn(open, high, low, close) of the period before."""
    def f(df, p):
        x = Periods(df, unit)
        rows = [tuple(fn(*x.rows[k - 1])) if k else (NAN,) * width for k in x.of]
        return tuple(np.array(y, float) for y in zip(*rows, strict=True))
    return f


def cpr(o, h, b, c):
    p, m = (h + b + c) / 3, (h + b) / 2
    n = 2 * p - m
    return max(m, n), p, min(m, n)


def classic(o, h, b, c):
    p = (h + b + c) / 3
    return p, 2 * p - b, p + h - b, h + 2 * (p - b), 2 * p - h, p - h + b, b - 2 * (h - p)


def fibonacci(o, h, b, c):
    p, e = (h + b + c) / 3, h - b
    return p, p + .382 * e, p + .618 * e, p + e, p - .382 * e, p - .618 * e, p - e


def camarilla(o, h, b, c):
    e = 1.1 * (h - b)
    return c + e / 4, c + e / 2, c - e / 4, c - e / 2


def woodie(o, h, b, c):
    p = (h + b + 2 * c) / 4
    return p, 2 * p - b, p + h - b, 2 * p - h, p - h + b


def demark(o, h, b, c):
    x = h + 2 * b + c if c < o else 2 * h + b + c if c > o else h + b + 2 * c
    return x / 4, x / 2 - b, x / 2 - h


def r_breaker(o, h, b, c):
    ss, bs = h + .35 * (c - b), b - .35 * (h - c)
    return ss + .25 * (ss - bs), ss, 1.07 / 2 * (h + b) - .07 * b, 1.07 / 2 * (h + b) - .07 * h, bs, bs - .25 * (ss - bs)


def cpr_width(o, h, b, c):
    a, p, d = cpr(o, h, b, c)
    return (100 * (a - d) / p,)


def from_days(unit, key, width, fn):
    """fn(finished periods, open of the current one, params)."""
    def f(df, p):
        x, n = Periods(df, unit), max(1, int(p[key])) if key in p else int(key)
        rows = []
        for i, k in enumerate(x.of):
            w = x.done(i, n)
            rows.append(tuple(fn(w, x.rows[k][0], p)) if w else (NAN,) * width)
        return tuple(np.array(y, float) for y in zip(*rows, strict=True))
    return f


def dual_thrust(w, o, p):
    c = [r[3] for r in w]
    size = max(max(r[1] for r in w) - min(c), max(c) - min(r[2] for r in w))
    return o + p["up"] * size, o - p["down"] * size


def lw_break(w, o, p):
    a = p["mult"] * (w[0][1] - w[0][2])
    return o + a, o - a


def crabel(w, o, p):
    a = sum(min(r[1] - r[0], r[0] - r[2]) for r in w) / len(w)
    return o + a, o - a


def mean_range(w, o, p):
    return (sum(100 * (r[1] - r[2]) / r[0] for r in w) / len(w),)


def narrowest(w, o, p):
    s = [r[1] - r[2] for r in w]
    return (float(s[-1] <= min(s)),)


def year_extremes(df, p=None):
    h, low, s = arr(df, "high", "low") + [seconds(df)]
    h, low, a = np.array(h), np.array(low), 0
    up, dn, span = blank(len(h)), blank(len(h)), 364 * 86400
    for i, t in enumerate(s):
        while s[a] <= t - span:
            a += 1
        if t - s[0] >= span:
            up[i], dn[i] = h[a:i + 1].max(), low[a:i + 1].min()
    return up, dn


def year_distance(df, p):
    c, (up, dn) = np.array(arr(df, "close")[0]), year_extremes(df)
    return 100 * (c / up - 1), 100 * (c / dn - 1)


def highest(df, p):
    out, x = [], -math.inf
    for h in arr(df, "high")[0]:
        x = max(x, h)
        out.append(x)
    return np.array(out)


def open_of(unit):
    def f(df, p):
        x = Periods(df, unit)
        return np.array([x.rows[k][0] for k in x.of])
    return f


def move_of(unit):
    return lambda df, p: 100 * (np.array(arr(df, "close")[0]) / open_of(unit)(df, p) - 1)


def running(unit):
    def f(df, p):
        h, low = arr(df, "high", "low")
        a, b = [], []
        for i, j in enumerate(since_period(df, unit)):
            a.append(h[i] if i == j else max(a[-1], h[i]))
            b.append(low[i] if i == j else min(b[-1], low[i]))
        return np.array(a), np.array(b)
    return f


def half_back(df, p):
    a, b = running("day")(df, p)
    return (a + b) / 2


def previous_hour(df, p):
    if step_of(df) > 60:
        return blank(len(df)), blank(len(df))
    return from_last("hour", 2, lambda o, h, b, c: (h, b))(df, p)


def sweep(unit):
    def f(df, p):
        h, low, c = arr(df, "high", "low", "close")
        x, out = Periods(df, unit), blank(len(c), 0)
        for i, k in enumerate(x.of):
            if k:
                _, up, dn, _ = x.rows[k - 1]
                out[i] = (low[i] < dn and c[i] > dn) - (h[i] > up and c[i] < up)
        return out
    return f


def murrey(df, p):
    n, (h, low) = max(1, int(p["n"])), arr(df, "high", "low")
    out = [blank(len(h)) for _ in range(9)]
    for i in range(n - 1, len(h)):
        a, z = min(low[i - n + 1:i + 1]), max(h[i - n + 1:i + 1])
        for k in range(9):
            out[k][i] = a + (z - a) * k / 8
    return tuple(out)


def square_nine(df, p):
    t, up, dn = min(max(int(p["angle"]), 1), 360) / 180, blank(len(df)), blank(len(df))
    for i, c in enumerate(arr(df, "close")[0]):
        if c > 0:
            u = 10.0 ** (3 - math.floor(math.log10(c) + 1e-9))
            k = math.floor(math.sqrt(c * u) / t + 1e-9)
            up[i], dn[i] = 100 * (((k + 1) * t) ** 2 / u / c - 1), 100 * ((k * t) ** 2 / u / c - 1)
    return up, dn


def gann_swing(df, p):
    n, (h, low), out = max(1, int(p["n"])), arr(df, "high", "low"), blank(len(df), 0)
    a = b = side = 0
    for i in range(1, len(h)):
        a, b = (a + 1 if h[i] > h[i - 1] else 0), (b + 1 if low[i] < low[i - 1] else 0)
        if (a >= n) != (b >= n):
            side = 1 if a >= n else -1
        out[i] = side
    return out


def darvas(df, p):
    n, (h, low, c) = max(1, int(p["n"])), arr(df, "high", "low", "close")
    top, bot, shown = blank(len(h)), blank(len(h)), (NAN, NAN)
    state, x, y, k = "top", h[0], NAN, 0
    for i in range(1, len(h)):
        if state == "box":
            if c[i] > x or c[i] < y:
                state, x, k = "top", h[i], 0
        elif h[i] > x:
            state, x, k = "top", h[i], 0
        elif state == "top":
            k += 1
            if k == n:
                state, y, k = "bottom", low[i], 0
        elif low[i] < y:
            y, k = low[i], 0
        else:
            k += 1
            if k == n:
                state, shown = "box", (x, y)
        top[i], bot[i] = shown
    return top, bot


# ---------------------------------------------------------------- calendar

def of_time(fn, tz=None):
    return lambda df, p: np.array([float(fn(t, p)) for t in clock(df, tz)])


def work_days(y, m):
    d, out = date(y, m, 1), []
    while d.month == m:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def turn(t, p):
    w, a, b = work_days(t.year, t.month), max(0, int(p["before"])), max(0, int(p["after"]))
    return t.date() in w[:b] or t.date() in w[max(0, len(w) - a):]


def santa(t, p):
    w = work_days(t.year, t.month)
    return (t.month == 12 and t.date() in w[-5:]) or (t.month == 1 and t.date() in w[:2])


def halloween(t, p):
    d = t.date()
    if 5 <= d.month <= 10:
        return -(date(d.year, 11, 1) - d).days
    return (date(d.year + (d.month >= 11), 5, 1) - d).days


def expiry(months):
    def day(t, p):
        return t.month in months and t.weekday() == 4 and 15 <= t.day <= 21

    def week(t, p):
        f = t.date() + timedelta(days=4 - t.weekday())
        return t.weekday() < 5 and f.month in months and 15 <= f.day <= 21
    return lambda df, p: (of_time(day, NY)(df, p), of_time(week, NY)(df, p))


def between(a, b, tz=NY):
    return of_time(lambda t, p: a <= minute_of(t) < b, tz)


def overlap(df, p):
    return between(480, 1020, LONDON)(df, p) * between(480, 1020, NY)(df, p)


def bar_of_day(df, p):
    return np.array([i - j + 1.0 for i, j in enumerate(since_period(df, "day"))])


def moon(df, p):
    zero, month = int(datetime(2000, 1, 6, 18, 14, tzinfo=UTC).timestamp()), 29.530588853
    age = np.array([((s - zero) / 86400) % month for s in seconds(df)])
    return age, np.array([50 * (1 - math.cos(2 * math.pi * a / month)) for a in age])


def drift(unit, key, least, same):
    def f(df, p):
        if unit == "hour" and step_of(df) > 60:
            return blank(len(df))
        x, n = Periods(df, unit), max(least, int(p[key]))
        past, value = {}, []
        for k, (o, _, _, c) in zip(x.keys, x.rows, strict=True):
            w = past.setdefault(same(k), [])
            value.append(sum(w[-n:]) / len(w[-n:]) if len(w) >= least else NAN)
            w.append(100 * (c / o - 1))
        return np.array([value[k] for k in x.of])
    return f


def levels(o, h, b, c):
    return h, b


def mid(o, h, b, c):
    return ((h + b) / 2,)


REF = {
    "VWAPNY": session_vwap(*CASH), "VWAPLONDON": session_vwap(LONDON, 480, 990), "VWAPASIA": session_vwap(NY, 1200, 1440), "VWAPGLOBEX": session_vwap(NY, 1080, 1020),
    "VWAPQUARTER": period_vwap("quarter"), "VWAPYEAR": period_vwap("year"), "VWAPHIGHVOL": busiest, "VWAPEXTREME": extreme, "VWAPGAP": gap_vwap, "VWAPDAYS": days_vwap,
    "VWAPWEEKBANDS": period_bands("week"), "VWAPMONTHBANDS": period_bands("month"), "VWAPNYBANDS": cash_bands, "RVWAPBANDS": rolling_bands,
    "VWAPPREVDAY": previous_vwap("day"), "VWAPPREVWEEK": previous_vwap("week"), "VWAPPREVMONTH": previous_vwap("month"), "VWAPZ": vwap_z, "VWAPSLOPE": vwap_slope,
    "VWAPRECLAIM": reclaim, "VWAPREJECT": reject, "VWAPTOUCH": first_touch, "VWAPABOVE": above_share, "VWAPTWAP": against_twap, "VWAPMA": vwap_mean, "VWAPBANDTOUCH": band_touch,
    "VWAPCROSSES": crosses, "VWAPSTACK": stack, "VWAPWIDTH": band_width,
    "ORBNY": opening(NY, 570), "ORBLONDON": opening(LONDON, 480), "ORBFRANKFURT": opening(BERLIN, 480), "ORBASIA": opening(NY, 1200), "ORBGLOBEX": opening(NY, 1080),
    "IB": opening(NY, 570), "IBEXT": extensions, "ORBTARGETS": targets, "ORBMID": middle, "ORBWIDTH": opening_width, "ORBSIDE": break_side, "ORBBREAK": break_bar,
    "ORBVOLUME": break_volume, "ORBRETEST": retest, "ORBFAIL": lambda df, p: retest(df, p, True), "ORBCANDLE": first_candle, "OHOL": open_extreme, "LONDONBREAK": london_break,
    "MONTHFIRSTWEEK": first_week, "PREMARKET": last_session(NY, 240, 570), "OVERNIGHT": last_session(NY, 1080, 570), "TOKYORANGE": last_session(TOKYO, 540, 930),
    "LONDONDAY": last_session(LONDON, 480, 990), "CBDR": last_session(NY, 840, 1200), "RTHCLOSE": last_session(*CASH, what=(2,)), "OPENAT": open_at,
    "RTHGAP": session_gap(cash_days, 240), "RTHGAPFILL": open_gap(cash_days, 240), "CMEGAP": open_gap(future_weeks, 1440), "OPENLOCATION": open_location,
    "WEEKENDGAP": session_gap(future_weeks, 1440),
    "DAYCPR": from_last("day", 3, cpr), "WEEKCPR": from_last("week", 3, cpr), "MONTHCPR": from_last("month", 3, cpr),
    "WEEKPIVOT": from_last("week", 7, classic), "MONTHPIVOT": from_last("month", 5, lambda *x: [classic(*x)[k] for k in (0, 1, 2, 4, 5)]),
    "WEEKPIVOTFIB": from_last("week", 7, fibonacci), "MONTHPIVOTFIB": from_last("month", 7, fibonacci),
    "WEEKCAMARILLA": from_last("week", 4, camarilla), "MONTHCAMARILLA": from_last("month", 4, camarilla), "WEEKWOODIE": from_last("week", 5, woodie), "MONTHWOODIE": from_last("month", 5, woodie),
    "WEEKDEMARK": from_last("week", 3, demark), "MONTHDEMARK": from_last("month", 3, demark), "CPRWIDTH": from_last("day", 1, cpr_width), "RBREAKER": from_last("day", 6, r_breaker),
    "DUALTHRUST": from_days("day", "days", 2, dual_thrust), "LWBREAK": from_days("day", "1", 2, lw_break), "STRETCH": from_days("day", "days", 2, crabel),
    "PREVQUARTER": from_last("quarter", 2, levels), "PREVYEAR": from_last("year", 2, levels), "HILO52": year_extremes, "DIST52": year_distance, "ATH": highest,
    "QUARTEROPEN": open_of("quarter"), "YEAROPEN": open_of("year"), "WEEKMOVE": move_of("week"), "MONTHMOVE": move_of("month"), "YEARMOVE": move_of("year"),
    "PREVDAYMID": from_last("day", 1, mid), "PREVWEEKMID": from_last("week", 1, mid), "HALFBACK": half_back, "WEEKRANGE": running("week"), "MONTHRANGE": running("month"),
    "PREVHOUR": previous_hour, "DAYCHANNEL": from_days("day", "days", 2, lambda w, o, p: (max(r[1] for r in w), min(r[2] for r in w))),
    "ADRPCT": from_days("day", "days", 1, mean_range), "AWR": from_days("week", "weeks", 1, mean_range),
    "INSIDEDAY": from_days("day", "2", 1, lambda w, o, p: (float(w[1][1] < w[0][1] and w[1][2] > w[0][2]),)), "NARROWDAY": from_days("day", "days", 1, narrowest),
    "MURREY": murrey, "SQUARE9": square_nine, "GANNSWING": gann_swing, "DARVAS": darvas, "PREVDAYSWEEP": sweep("day"), "PREVWEEKSWEEP": sweep("week"),
    "QUARTER": of_time(lambda t, p: (t.month - 1) // 3 + 1), "WEEKOFYEAR": of_time(lambda t, p: t.isocalendar()[1]), "YEARDAY": of_time(lambda t, p: t.timetuple().tm_yday),
    "WEEKOFMONTH": of_time(lambda t, p: (t.day - 1) // 7 + 1), "TRADINGDAY": of_time(lambda t, p: sum(d <= t.date() for d in work_days(t.year, t.month))),
    "TURNOFMONTH": of_time(turn), "SANTARALLY": of_time(santa), "HALLOWEEN": of_time(halloween), "OPEX": expiry(range(1, 13)), "QUADWITCH": expiry((3, 6, 9, 12)),
    "FIRSTFRIDAY": of_time(lambda t, p: t.weekday() == 4 and t.day <= 7, NY), "OVERLAP": overlap, "LUNCHHOUR": between(720, 780), "FIRSTHOUR": between(570, 630),
    "POWERHOUR": between(900, 960), "SINCELONDON": of_time(lambda t, p: minute_of(t) - 480, LONDON), "BAROFDAY": bar_of_day,
    "FUNDINGTIME": of_time(lambda t, p: 480 - minute_of(t) % 480), "MOONPHASE": moon,
    "WEEKDAYDRIFT": drift("day", "weeks", 4, lambda k: k.weekday()), "HOURDRIFT": drift("hour", "days", 5, lambda k: k[1]), "MONTHDRIFT": drift("month", "years", 2, lambda k: k[1]),
}
