"""Second version of the patterns and statistics family, written from the text of each formula only: plain loops, one bar after the other."""
from __future__ import annotations

import math

import numpy as np

REF = {}
NAN = float("nan")


class Bars:
    def __init__(self, df):
        self.o, self.h, self.l, self.c, self.v = (df[k].to_numpy("float64") for k in ("open", "high", "low", "close", "volume"))
        self.t = df["timestamp"]
        self.n = len(df)
        self.zero = np.zeros(self.n)
        self.void = np.full(self.n, NAN)

    def days(self):
        """Day number (0 is a Monday) in UTC."""
        t = self.t.dt.tz_convert("UTC")
        return [x.toordinal() - 1 for x in t.dt.date]

    def new_york(self):
        t = self.t.dt.tz_convert("America/New_York")
        return [x.toordinal() for x in t.dt.date], [h + m / 60 for h, m in zip(t.dt.hour, t.dt.minute, strict=True)]


def ref(name):
    def add(fn):
        REF[name] = lambda df, p: fn(Bars(df), p)
        return fn
    return add


def side(name):
    """For rules that look at one bar: fn(d, p) gives a function of i returning (buy, sell)."""
    def add(fn):
        def run(df, p):
            d = Bars(df)
            rule, out = fn(d, p), np.zeros(len(df))
            for i in range(d.n):
                buy, sell = rule(i)
                out[i] = 1 if buy else -1 if sell else 0
            return out
        REF[name] = run
        return fn
    return add


# ---------------------------------------------------------------- small tools

def sma(x, n):
    out = np.full(len(x), NAN)
    for i in range(n - 1, len(x)):
        out[i] = sum(x[i - n + 1:i + 1]) / n
    return out


def above(a, b):
    """1 above, -1 below, 0 when both are equal to 1e-9 or when one is missing."""
    return 0 if a != a or b != b or abs(a - b) <= 1e-9 * abs(b) else 1 if a > b else -1


def ema(x, n):
    n, out, seen, y = max(2, n), np.full(len(x), NAN), [], 0.0
    for i, v in enumerate(x):
        if math.isnan(v):
            continue
        if len(seen) < n:
            seen.append(v)
            y = sum(seen) / len(seen)
        else:
            y += (v - y) * 2 / (n + 1)
        if len(seen) == n:
            out[i] = y
    return out


def ranges(d):
    out = np.full(d.n, NAN)
    for i in range(1, d.n):
        out[i] = max(d.h[i], d.c[i - 1]) - min(d.l[i], d.c[i - 1])
    return out


def atr(d, k=14):
    r, out = ranges(d), np.full(d.n, NAN)
    for i in range(k, d.n):
        out[i] = sum(r[1:k + 1]) / k if i == k else (out[i - 1] * (k - 1) + r[i]) / k
    return out


def before(x, n, fn):
    """fn over the n bars before each one."""
    out = np.full(len(x), NAN)
    for i in range(n, len(x)):
        out[i] = fn(x[i - n:i])
    return out


def rsi(x, n, first):
    """first: first bar that has a change."""
    out, up, dn = np.full(len(x), NAN), 0.0, 0.0
    for i in range(first, len(x)):
        a = x[i] - x[i - 1]
        u, b, k = max(a, 0), max(-a, 0), i - first + 1
        if k <= n:
            up, dn = up + u / n, dn + b / n
        else:
            up, dn = (up * (n - 1) + u) / n, (dn * (n - 1) + b) / n
        if k >= n:
            out[i] = 100 * up / (up + dn) if up + dn > 0 else 0
    return out


def pivots(d, n):
    """For each bar, the bar of the pivot high and of the pivot low confirmed now, or None."""
    n, out = max(1, n), []
    for i in range(d.n):
        if i < 2 * n:
            out.append((None, None))
            continue
        a, b = d.h[i - 2 * n:i + 1], d.l[i - 2 * n:i + 1]
        out.append((i - n if a[n] == max(a) else None, i - n if b[n] == min(b) else None))
    return out


def zigzag(d, n):
    """For each bar: (points, newest first, as (price, bar, 1 for a high or -1 for a low), has it changed)."""
    pts, out = [], []
    for top, bottom in pivots(d, n):
        moved = False
        for at, kind, x in ((top, 1, d.h), (bottom, -1, d.l)):
            if at is None:
                continue
            if not pts or pts[0][2] != kind:
                pts = [(x[at], at, kind), *pts[:9]]
                moved = True
            elif (x[at] - pts[0][0]) * kind > 0:
                pts = [(x[at], at, kind), *pts[1:]]
                moved = True
        out.append((pts, moved))
    return out


def once(name, need, on_change=False, key="n"):
    """Rule on the points of the zigzag: rule(i, prices, bars, kind of p0) -> (buy, sell)."""
    def add(fn):
        def run(df, p):
            d = Bars(df)
            rule, out, ready = fn(d, p), np.zeros(d.n), False
            for i, (pts, moved) in enumerate(zigzag(d, p[key])):
                ready = moved if on_change else ready or moved
                if ready and len(pts) >= need:
                    buy, sell = rule(i, [q[0] for q in pts], [q[1] for q in pts], pts[0][2])
                    if buy or sell:
                        out[i], ready = 1 if buy else -1, False
            return out
        REF[name] = run
        return fn
    return add


# ---------------------------------------------------------------- harmonic patterns

def harmonic(name, **want):
    @once(name, 5, on_change=True)
    def _(d, p):
        def rule(i, q, x, kind):
            D, C, B, A, X = q[:5]
            size = {"XA": X - A, "AB": A - B, "BC": B - C, "CD": C - D, "AD": A - D, "XC": X - C}
            good = True
            for pair, (lo, hi) in want.items():
                a, b = (abs(size[k]) for k in pair.split("_"))
                good = good and b > 0 and lo * (1 - p["tol"]) <= a / b <= hi * (1 + p["tol"])
            return good and kind < 0, good and kind > 0
        return rule


harmonic("GARTLEY", AB_XA=(.618, .618), BC_AB=(.382, .886), CD_BC=(1.13, 1.618), AD_XA=(.786, .786))
harmonic("BAT", AB_XA=(.382, .5), BC_AB=(.382, .886), CD_BC=(1.618, 2.618), AD_XA=(.886, .886))
harmonic("BUTTERFLY", AB_XA=(.786, .786), BC_AB=(.382, .886), CD_BC=(1.618, 2.24), AD_XA=(1.272, 1.618))
harmonic("CRAB", AB_XA=(.382, .618), BC_AB=(.382, .886), CD_BC=(2.618, 3.618), AD_XA=(1.618, 1.618))
harmonic("DEEPCRAB", AB_XA=(.886, .886), BC_AB=(.382, .886), CD_BC=(2.24, 3.618), AD_XA=(1.618, 1.618))
harmonic("SHARK", BC_AB=(1.13, 1.618), CD_BC=(1.618, 2.24), AD_XA=(.886, 1.13))
harmonic("CYPHER", AB_XA=(.382, .618), XC_XA=(1.13, 1.414), CD_XC=(.786, .786))
harmonic("FIVEZERO", AB_XA=(1.13, 1.618), BC_AB=(1.618, 2.24), CD_BC=(.5, .5))


@once("THREEDRIVES", 6, on_change=True)
def _(d, p):
    def rule(i, q, x, kind):
        good = True
        for a, b, lo, hi in ((q[4] - q[3], q[4] - q[5], .618, .786), (q[2] - q[3], q[4] - q[3], 1.272, 1.618),
                             (q[2] - q[1], q[2] - q[3], .618, .786), (q[0] - q[1], q[2] - q[1], 1.272, 1.618)):
            good = good and b != 0 and lo * (1 - p["tol"]) <= abs(a) / abs(b) <= hi * (1 + p["tol"])
        return good and kind < 0, good and kind > 0
    return rule


# ---------------------------------------------------------------- chart patterns on the zigzag

@once("TRIPLETOP", 6)
def _(d, p):
    a = atr(d)

    def rule(i, q, x, kind):
        near = all(abs(u - v) <= p["tol"] * a[i] for u, v in ((q[0], q[2]), (q[2], q[4]), (q[0], q[4])))
        return near and kind < 0 and min(d.c[i], q[5]) > max(q[1], q[3]), near and kind > 0 and max(d.c[i], q[5]) < min(q[1], q[3])
    return rule


@once("CUPHANDLE", 4)
def _(d, p):
    def rule(i, q, x, kind):
        deep = abs(q[1] - q[2])
        good = abs(q[3] - q[1]) <= p["tol"] * deep and abs(q[1] - q[0]) <= deep / 2 and i - x[1] <= x[1] - x[3]
        return good and kind < 0 and d.c[i] > max(q[1], q[3]), good and kind > 0 and d.c[i] < min(q[1], q[3])
    return rule


def two_sides(fn):
    """h1, h0, l1, l0 with their bars, from the four last points."""
    def make(d, p):
        test = fn(d, p)

        def rule(i, q, x, kind):
            a, b = (0, 1) if kind > 0 else (1, 0)
            return test(i, (q[a], x[a]), (q[a + 2], x[a + 2]), (q[b], x[b]), (q[b + 2], x[b + 2]))
        return rule
    return make


def along(old, new, i):
    """Price at bar i of the line through two points (price, bar)."""
    return new[0] + (new[0] - old[0]) / (new[1] - old[1]) * (i - new[1])


@once("RECTANGLE", 4)
@two_sides
def _(d, p):
    a = atr(d)

    def test(i, h1, h0, l1, l0):
        good = abs(h1[0] - h0[0]) <= p["tol"] * a[i] and abs(l1[0] - l0[0]) <= p["tol"] * a[i]
        return good and d.c[i] > max(h1[0], h0[0]), good and d.c[i] < min(l1[0], l0[0])
    return test


@once("ASCTRIANGLE", 4)
@two_sides
def _(d, p):
    a = atr(d)

    def test(i, h1, h0, l1, l0):
        roof, floor = max(h1[0], h0[0]), along(l0, l1, i)
        good = abs(h1[0] - h0[0]) <= p["tol"] * a[i] and l1[0] - l0[0] > p["tol"] * a[i] and floor < roof
        return good and d.c[i] > roof, good and d.c[i] < floor
    return test


@once("DESCTRIANGLE", 4)
@two_sides
def _(d, p):
    a = atr(d)

    def test(i, h1, h0, l1, l0):
        roof, floor = along(h0, h1, i), min(l1[0], l0[0])
        good = abs(l1[0] - l0[0]) <= p["tol"] * a[i] and h0[0] - h1[0] > p["tol"] * a[i] and floor < roof
        return good and d.c[i] > roof, good and d.c[i] < floor
    return test


@once("CHANNELBREAK", 4)
@two_sides
def _(d, p):
    def test(i, h1, h0, l1, l0):
        up, dn = ((a[0] - b[0]) / (a[1] - b[1]) for a, b in ((h1, h0), (l1, l0)))
        good = abs(up - dn) <= p["tol"] * max(abs(up), abs(dn))
        return (good and up < 0 and dn < 0 and d.c[i] > h1[0] + up * (i - h1[1]),
                good and up > 0 and dn > 0 and d.c[i] < l1[0] + dn * (i - l1[1]))
    return test


@once("BROADENING", 4)
@two_sides
def _(d, p):
    def test(i, h1, h0, l1, l0):
        good = h1[0] > h0[0] and l1[0] < l0[0]
        return good and d.c[i] > along(h0, h1, i), good and d.c[i] < along(l0, l1, i)
    return test


def one_two_three(d, i, q, kind):
    return (kind < 0 and q[2] < q[4] and q[1] < q[3] and q[0] > q[2] and d.c[i] > q[1],
            kind > 0 and q[2] > q[4] and q[1] > q[3] and q[0] < q[2] and d.c[i] < q[1])


@once("REVERSAL123", 5)
def _(d, p):
    return lambda i, q, x, kind: one_two_three(d, i, q, kind)


@ref("ROSSHOOK")
def _(d, p):
    out, found = d.zero, pivots(d, p["n"])
    ready, s, stop, hook, born = False, 0, 0.0, None, 0
    for i, (pts, moved) in enumerate(zigzag(d, p["n"])):
        if s:
            if (d.c[i] - stop) * s < 0:
                s = 0
            elif hook is not None and (d.c[i] - hook) * s > 0:
                out[i], s = s, 0
            elif hook is None:
                at = found[i][0 if s > 0 else 1]
                if at is not None and at >= born:
                    hook = d.h[at] if s > 0 else d.l[at]
        ready = ready or moved
        if ready and len(pts) >= 5:
            buy, sell = one_two_three(d, i, [q[0] for q in pts], pts[0][2])
            if buy or sell:
                ready, s, stop, hook, born = False, 1 if buy else -1, pts[0][0], None, i
    return out


@once("WOLFE", 5, on_change=True)
def _(d, p):
    def rule(i, q, x, kind):
        line = q[4] + (q[2] - q[4]) * (x[0] - x[4]) / (x[2] - x[4])
        return kind < 0 and q[2] < q[4] < q[1] < q[3] and q[0] < line, kind > 0 and q[2] > q[4] > q[1] > q[3] and q[0] > line
    return rule


@once("DEADCAT", 3)
def _(d, p):
    a = atr(d)

    def rule(i, q, x, kind):
        leg = abs(q[2] - q[1])
        good = leg > 0 and leg >= p["mult"] * a[i] and .2 <= abs(q[0] - q[1]) / leg <= .5
        return good and kind < 0 and d.c[i] > q[1], good and kind > 0 and d.c[i] < q[1]
    return rule


@ref("MEASUREDMOVE")
def _(d, p):
    a, b = d.void, d.zero
    for i, (q, _) in enumerate(zigzag(d, p["n"])):
        if len(q) >= 3:
            a[i], b[i] = q[0][0] + q[1][0] - q[2][0], -q[0][2]
    return a, b


@once("VCP", 6)
def _(d, p):
    m = sma(d.c, p["trend"])

    def rule(i, q, x, kind):
        if kind > 0:
            return False, False
        far, mid, near = ((q[k + 1] - q[k]) / q[k + 1] for k in (4, 2, 0))
        return near > 0 and mid <= p["shrink"] * far and near <= p["shrink"] * mid and d.c[i] > q[1] and above(d.c[i], m[i]) > 0, False
    return rule


@once("QUASIMODO", 4)
def _(d, p):
    return lambda i, q, x, kind: (kind > 0 and q[1] < q[3] and q[0] > q[2] and d.l[i] <= q[3] and d.c[i] > q[1],
                                  kind < 0 and q[1] > q[3] and q[0] < q[2] and d.h[i] >= q[3] and d.c[i] < q[1])


@once("THREEPUSH", 5)
def _(d, p):
    return lambda i, q, x, kind: (kind < 0 and q[0] < q[2] < q[4] and q[2] - q[0] < q[4] - q[2] and d.c[i] > q[1],
                                  kind > 0 and q[0] > q[2] > q[4] and q[0] - q[2] < q[2] - q[4] and d.c[i] < q[1])


@once("TWOLEGS", 5)
def _(d, p):
    return lambda i, q, x, kind: (kind < 0 and q[4] < q[0] < q[2] and q[1] < q[3] and d.c[i] > q[1],
                                  kind > 0 and q[4] > q[0] > q[2] and q[1] > q[3] and d.c[i] < q[1])


def bollinger(c, n, mult):
    mid, dev = np.full(len(c), NAN), np.full(len(c), NAN)
    for i in range(n - 1, len(c)):
        w = c[i - n + 1:i + 1]
        mid[i] = sum(w) / n
        dev[i] = mult * math.sqrt(sum((w - mid[i]) ** 2) / n)
    return mid + dev, mid, mid - dev


@once("BBWM", 3, key="swing")
def _(d, p):
    up, _, dn = bollinger(d.c, p["n"], p["mult"])
    return lambda i, q, x, kind: (kind < 0 and above(q[2], dn[x[2]]) < 0 < above(q[0], dn[x[0]]) and d.c[i] > q[1],
                                  kind > 0 and above(q[2], up[x[2]]) > 0 > above(q[0], up[x[0]]) and d.c[i] < q[1])


@ref("STDVPROJ")
def _(d, p):
    out = [np.full(d.n, NAN) for _ in range(4)]
    for i, (q, _) in enumerate(zigzag(d, p["n"])):
        if len(q) >= 2:
            for x, k in zip(out, (1, 2, 2.5, 4), strict=True):
                x[i] = q[1][0] + k * (q[1][0] - q[0][0])
    return tuple(out)


# ---------------------------------------------------------------- other chart patterns

@ref("ROUNDING")
def _(d, p):
    n, out, old = max(6, p["n"]), d.zero, 0
    u = np.arange(n) - (n - 1) / 2
    for i in range(n - 1, d.n):
        w = d.c[i - n + 1:i + 1]
        now, total = 0, sum((w - w.mean()) ** 2)
        if max(w) > min(w):
            a2, a1, a0 = np.polyfit(u, w - w.mean(), 2)
            left = sum((w - w.mean() - a0 - a1 * u - a2 * u * u) ** 2)
            if a2 != 0 and 1 - left / total >= p["fit"] and abs(a1 / (2 * a2)) <= n / 6:
                now = 1 if a2 > 0 else -1
        if now != old:
            out[i] = now
        old = now
    return out


@side("PENNANT")
def _(d, p):
    a, k, n = atr(d), max(2, p["pause"] // 2), p["n"]

    def rule(i):
        e = i - 2 * k - 1
        if e - n < 0:
            return False, False
        run = d.c[e] - d.c[e - n]
        t1, b1, t2, b2 = max(d.h[i - 2 * k:i - k]), min(d.l[i - 2 * k:i - k]), max(d.h[i - k:i]), min(d.l[i - k:i])
        tight, half = t2 < t1 and b2 > b1, d.c[e] - run / 2
        return tight and run > p["mult"] * a[e] and b1 > half and d.c[i] > t2, tight and run < -p["mult"] * a[e] and t1 < half and d.c[i] < b2
    return rule


@side("ISLAND")
def _(d, p):
    def rule(i):
        up = dn = False
        for k in range(1, min(p["n"], i - 1) + 1):
            lo, hi = min(d.l[i - k:i]), max(d.h[i - k:i])
            dn = dn or lo > d.h[i] and lo > d.h[i - k - 1]
            up = up or hi < d.l[i] and hi < d.l[i - k - 1]
        return up, dn
    return rule


@ref("VREVERSAL")
def _(d, p):
    a, n, out, used = atr(d), p["n"], d.zero, [None, None]
    for i in range(1, d.n):
        for k, s, x, y in ((0, 1, d.l, d.h), (1, -1, -d.h, -d.l)):  # upside down for the tops
            if out[i]:
                continue
            e = i - 1
            for j in range(i - 2, max(0, i - n) - 1, -1):
                if x[j] < x[e]:
                    e = j
            first = max(0, e - n)
            if e == first or e == used[k] or min(x[first:e]) < x[e]:
                continue
            drop = max(y[first:e]) - x[e]
            if drop > 0 and drop >= p["mult"] * a[i] and s * d.c[i] - x[e] >= .618 * drop:
                out[i], used[k] = s, e
    return out


@side("BASEBREAK")
def _(d, p):
    a, top, bot = atr(d), before(d.h, p["n"], max), before(d.l, p["n"], min)

    def rule(i):
        good = i > 0 and top[i] - bot[i] <= p["mult"] * a[i - 1]
        return good and d.c[i] > top[i], good and d.c[i] < bot[i]
    return rule


# ---------------------------------------------------------------- a few bars

@side("OUTSIDEBREAK")
def _(d, p):
    def rule(i):
        good = i > 0 and d.h[i] > d.h[i - 1] and d.l[i] < d.l[i - 1]
        return good and d.c[i] > d.h[i - 1], good and d.c[i] < d.l[i - 1]
    return rule


@side("ENGULFTREND")
def _(d, p):
    e, o, c = ema(d.c, p["trend"]), d.o, d.c
    return lambda i: (i > 0 and c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] <= c[i - 1] and c[i] > o[i - 1] and c[i] > e[i],
                      i > 0 and c[i - 1] > o[i - 1] and c[i] < o[i] and o[i] >= c[i - 1] and c[i] < o[i - 1] and c[i] < e[i])


def mothers(d):
    m = 0
    for i in range(d.n):
        if d.h[i] > d.h[m] or d.l[i] < d.l[m]:
            m = i
        yield i, m


@ref("INSIDECOUNT")
def _(d, p):
    return np.array([float(i - m) for i, m in mothers(d)])


@ref("MOTHERBAR")
def _(d, p):
    m = [m for _, m in mothers(d)]
    return d.h[m], d.l[m]


@side("DOUBLEINSIDE")
def _(d, p):
    def rule(i):
        good = i > 2 and d.h[i - 1] < d.h[i - 2] < d.h[i - 3] and d.l[i - 1] > d.l[i - 2] > d.l[i - 3]
        return good and d.c[i] > d.h[i - 2], good and d.c[i] < d.l[i - 2]
    return rule


def mean(x):
    return sum(x) / len(x)


@side("RAILWAY")
def _(d, p):
    b, n = d.c - d.o, p["n"]

    def rule(i):
        if i - n - 1 < 0:
            return False, False
        small, big = sorted((abs(b[i]), abs(b[i - 1])))
        good = small > p["mult"] * mean(abs(b[i - n - 1:i - 1])) and small >= .75 * big
        return good and b[i] > 0 > b[i - 1], good and b[i] < 0 < b[i - 1]
    return rule


def where(d, x, i):
    """Place of x in the range of bar i, from 0 to 1."""
    return (x[i] - d.l[i]) / (d.h[i] - d.l[i]) if d.h[i] > d.l[i] else NAN


@side("EXHAUSTBAR")
def _(d, p):
    r, n = d.h - d.l, p["n"]

    def rule(i):
        if i < n or not r[i] > p["mult"] * mean(r[i - n:i]):
            return False, False
        z = where(d, d.c, i)
        return d.l[i] < min(d.l[i - n:i]) and z >= .5, d.h[i] > max(d.h[i - n:i]) and z <= .5
    return rule


def narrow(d, n, i):
    r = d.h - d.l
    return i >= n and r[i - 1] <= min(r[i - n:i])


@side("NRBREAK")
def _(d, p):
    def rule(i):
        good = narrow(d, max(2, p["n"]), i)
        return good and d.c[i] > d.h[i - 1], good and d.c[i] < d.l[i - 1]
    return rule


@side("IDNR4")
def _(d, p):
    def rule(i):
        good = narrow(d, max(2, p["n"]), i) and d.h[i - 1] < d.h[i - 2] and d.l[i - 1] > d.l[i - 2]
        return good and d.c[i] > d.h[i - 1], good and d.c[i] < d.l[i - 1]
    return rule


def strong_bar(d, j, n, mult):
    """Large body against the n bars before j, and most of the bar."""
    body = abs(d.c - d.o)
    return j - n >= 0 and body[j] > mult * mean(body[j - n:j]) and body[j] >= .6 * (d.h[j] - d.l[j])


@side("WIDEFOLLOW")
def _(d, p):
    def rule(i):
        good = i > 0 and strong_bar(d, i - 1, p["n"], p["mult"])
        return good and d.c[i - 1] > d.o[i - 1] and d.c[i] > d.h[i - 1], good and d.c[i - 1] < d.o[i - 1] and d.c[i] < d.l[i - 1]
    return rule


@side("GAPGO")
def _(d, p):
    return lambda i: (i > 0 and d.o[i] > d.h[i - 1] and d.c[i] > d.o[i], i > 0 and d.o[i] < d.l[i - 1] and d.c[i] < d.o[i])


@side("DOJITREND")
def _(d, p):
    a, n = atr(d), p["n"]

    def rule(i):
        if i - 2 - n < 0:
            return False, False
        doji = d.h[i - 1] > d.l[i - 1] and abs(d.c[i - 1] - d.o[i - 1]) <= .1 * (d.h[i - 1] - d.l[i - 1])
        push, limit = d.c[i - 2] - d.c[i - 2 - n], p["mult"] * a[i - 1]
        return doji and push < -limit and d.c[i] > d.h[i - 1], doji and push > limit and d.c[i] < d.l[i - 1]
    return rule


@side("MARUBOZUVOL")
def _(d, p):
    def rule(i):
        good = i >= p["n"] and abs(d.c[i] - d.o[i]) >= .9 * (d.h[i] - d.l[i]) and d.v[i] > p["mult"] * mean(d.v[i - p["n"]:i])
        return good and d.c[i] > d.o[i], good and d.c[i] < d.o[i]
    return rule


@side("TWEEZER")
def _(d, p):
    a, n = atr(d), p["n"]

    def rule(i):
        if i < max(1, n - 1):
            return False, False
        lows, tops, near = d.l[i - n + 1:i + 1], d.h[i - n + 1:i + 1], p["tol"] * a[i]
        return (abs(d.l[i] - d.l[i - 1]) <= near and d.c[i - 1] < d.o[i - 1] and d.c[i] > d.o[i] and min(d.l[i], d.l[i - 1]) <= min(lows),
                abs(d.h[i] - d.h[i - 1]) <= near and d.c[i - 1] > d.o[i - 1] and d.c[i] < d.o[i] and max(d.h[i], d.h[i - 1]) >= max(tops))
    return rule


def tries(d, n):
    a, b = np.zeros(d.n), np.zeros(d.n)
    for out, x in ((a, d.h), (b, -d.l)):
        k, armed = 0, False
        for i in range(1, d.n):
            if i >= n and x[i] >= max(x[i - n:i]):
                k, armed = 0, False
            elif x[i] < x[i - 1]:
                armed = True
            elif x[i] > x[i - 1] and armed:
                k, armed = k + 1, False
            out[i] = k
    return a, b


@ref("BARCOUNT")
def _(d, p):
    return tries(d, p["n"])


@side("SECONDENTRY")
def _(d, p):
    n = max(2, p["n"])
    (a, b), e = tries(d, n), ema(d.c, n)
    return lambda i: (i > 0 and a[i - 1] == 1 and a[i] == 2 and d.c[i] > e[i], i > 0 and b[i - 1] == 1 and b[i] == 2 and d.c[i] < e[i])


@ref("ALWAYSIN")
def _(d, p):
    e, out, s = ema(d.c, p["n"]), d.zero, 0

    def frank(i):
        if abs(d.c[i] - d.o[i]) < .5 * (d.h[i] - d.l[i]):
            return 0
        return 1 if d.c[i] > d.o[i] and d.c[i] > e[i] else -1 if d.c[i] < d.o[i] and d.c[i] < e[i] else 0
    for i in range(1, d.n):
        k = frank(i)
        if k and frank(i - 1) == k and (d.c[i] - d.c[i - 1]) * k > 0:
            s = k
        out[i] = s
    return out


@ref("BARBWIRE")
def _(d, p):
    n, out = max(2, p["n"]), d.zero
    for i in range(n - 1, d.n):
        w = range(i - n + 1, i + 1)
        size = mean([d.h[j] - d.l[j] for j in w])
        shared = min(d.h[j] for j in w) - max(d.l[j] for j in w)
        out[i] = size > 0 and shared >= .5 * size and any(abs(d.c[j] - d.o[j]) <= .25 * (d.h[j] - d.l[j]) for j in w)
    return out


@side("LIZARD")
def _(d, p):
    def rule(i):
        if i < p["n"]:
            return False, False
        a, z = where(d, d.o, i), where(d, d.c, i)
        return a >= .75 and z >= .75 and d.l[i] < min(d.l[i - p["n"]:i]), a <= .25 and z <= .25 and d.h[i] > max(d.h[i - p["n"]:i])
    return rule


@side("SMASHDAY")
def _(d, p):
    return lambda i: (i > 1 and d.c[i - 1] < d.l[i - 2] and d.h[i] > d.h[i - 1], i > 1 and d.c[i - 1] > d.h[i - 2] and d.l[i] < d.l[i - 1])


@side("HIDDENSMASH")
def _(d, p):
    def rule(i):
        if i < 2:
            return False, False
        z = where(d, d.c, i - 1)
        return d.c[i - 1] > d.c[i - 2] and z <= .25 and d.h[i] > d.h[i - 1], d.c[i - 1] < d.c[i - 2] and z >= .75 and d.l[i] < d.l[i - 1]
    return rule


@side("COOPER180")
def _(d, p):
    a, b = sma(d.c, 10), sma(d.c, 50)

    def rule(i):
        if i < 1:
            return False, False
        y, z = round(where(d, d.c, i - 1), 9), round(where(d, d.c, i), 9)
        u, v = above(d.c[i], a[i]), above(d.c[i], b[i])
        return y <= .25 and z >= .75 and u > 0 and v > 0, y >= .75 and z <= .25 and u < 0 and v < 0
    return rule


@side("COOPER1234")
def _(d, p):
    k, tr = 14, ranges(d)
    total, plus, minus, adx, dxs = np.zeros(3), np.full(d.n, NAN), np.full(d.n, NAN), np.full(d.n, NAN), []
    for i in range(1, d.n):
        up, dn = d.h[i] - d.h[i - 1], d.l[i - 1] - d.l[i]
        x = np.array([up if up > 0 and up > dn else 0, dn if dn > 0 and dn > up else 0, tr[i]])
        if i < k:
            total += x
            continue
        total = total - total / k + x
        plus[i], minus[i] = (100 * total[:2] / total[2]) if total[2] > 0 else (0, 0)
        both = plus[i] + minus[i]
        dxs.append(100 * abs(plus[i] - minus[i]) / both if both > 0 else 0)
        if len(dxs) == k:
            adx[i] = mean(dxs)
        elif len(dxs) > k:
            adx[i] = (adx[i - 1] * (k - 1) + dxs[-1]) / k

    def rule(i):
        if i < 4 or not adx[i - 1] > p["level"]:
            return False, False
        a, b = d.l[i - 4:i], d.h[i - 4:i]
        return plus[i - 1] > minus[i - 1] and a[3] < a[2] < a[1] < a[0] and d.c[i] > b[3], plus[i - 1] < minus[i - 1] and b[3] > b[2] > b[1] > b[0] and d.c[i] < a[3]
    return rule


@side("EXPANSION")
def _(d, p):
    r, n, w = d.h - d.l, p["n"], p["width"]

    def rule(i):
        if i < n or i < w - 1 or r[i] < max(r[i - w + 1:i + 1]):
            return False, False
        up, dn = d.h[i] > max(d.h[i - n:i]), d.l[i] < min(d.l[i - n:i])
        return up and not dn, dn and not up
    return rule


# ---------------------------------------------------------------- published short-term methods

@side("ANTI")
def _(d, p):
    n, raw = p["n"], d.void
    for i in range(n - 1, d.n):
        hi, lo = max(d.h[i - n + 1:i + 1]), min(d.l[i - n + 1:i + 1])
        raw[i] = 100 * (d.c[i] - lo) / (hi - lo) if hi > lo else NAN
    k = sma(raw, p["smooth"])
    s = sma(k, p["slow"]).round(8)
    k = k.round(8)
    return lambda i: (i > 1 and s[i] > s[i - 1] and k[i - 1] < k[i - 2] and k[i] > k[i - 1], i > 1 and s[i] < s[i - 1] and k[i - 1] > k[i - 2] and k[i] < k[i - 1])


@side("PINBALLBREAK")
def _(d, p):
    m = d.void
    for i in range(1, d.n):
        m[i] = d.c[i] - d.c[i - 1]
    x = rsi(m, max(2, p["n"]), 2)
    return lambda i: (i > 0 and x[i - 1] < p["low"] and d.c[i] > d.h[i - 1], i > 0 and x[i - 1] > p["high"] and d.c[i] < d.l[i - 1])


@side("TRIPLESCREEN")
def _(d, p):
    k = p["factor"]
    line = ema(d.c, 12 * k) - ema(d.c, 26 * k)
    hist, push = line - ema(line, 9 * k), d.void
    for i in range(1, d.n):
        push[i] = (d.c[i] - d.c[i - 1]) * d.v[i]
    force = ema(push, 2)
    return lambda i: (i > 0 and hist[i] > hist[i - 1] and force[i] < 0, i > 0 and hist[i] < hist[i - 1] and force[i] > 0)


@ref("DOUBLESEVEN")
def _(d, p):
    m, n, s, out = sma(d.c, p["trend"]), p["n"], 0, d.zero
    for i in range(n - 1, d.n):
        w = d.c[i - n + 1:i + 1]
        if s == 1:
            s = 0 if d.c[i] >= max(w) else 1
        elif above(d.c[i], m[i]) > 0 and d.c[i] <= min(w):
            s = 1
        out[i] = s
    return out


@ref("R3")
def _(d, p):
    m, x, s, out = sma(d.c, p["trend"]), rsi(d.c, p["n"], 1), 0, d.zero
    for i in range(3, d.n):
        if s:
            if s == 1 and x[i] > 70 or s == -1 and x[i] < 30:
                s = 0
        elif above(d.c[i], m[i]) > 0 and x[i] < x[i - 1] < x[i - 2] < x[i - 3] and x[i - 3] < 60 and x[i] < 10:
            s = 1
        elif above(d.c[i], m[i]) < 0 and x[i] > x[i - 1] > x[i - 2] > x[i - 3] and x[i - 3] > 40 and x[i] > 90:
            s = -1
        out[i] = s
    return out


@side("MULTIDOWN")
def _(d, p):
    k = max(2, p["short"])
    slow, fast = sma(d.c, p["trend"]), sma(d.c, k)

    def rule(i):
        if i < k:
            return False, False
        step = [d.c[j] - d.c[j - 1] for j in range(i - k + 1, i + 1)]
        u, v = above(d.c[i], slow[i]), above(d.c[i], fast[i])
        return (u > 0 > v and sum(x < 0 for x in step) >= k - 1,
                u < 0 < v and sum(x > 0 for x in step) >= k - 1)
    return rule


@ref("FIRSTPULLBACK")
def _(d, p):
    e, top, bot = ema(d.c, p["n"]), before(d.h, p["n"], max), before(d.l, p["n"], min)
    regime, armed, out = 0, False, d.zero
    for i, c in enumerate(d.c):
        now = 1 if c > top[i] else -1 if c < bot[i] else 0
        if now and now != regime:
            regime, armed = now, True
        elif armed and (regime == 1 and d.l[i] <= e[i] and c > e[i] or regime == -1 and d.h[i] >= e[i] and c < e[i]):
            out[i], armed = regime, False
    return out


@side("SQUEEZEBREAK")
def _(d, p):
    up, mid, dn = bollinger(d.c, p["n"], p["mult"])
    w, k = (up - dn) / mid, p["window"]
    calm = [j - k + 1 >= p["n"] - 1 and w[j] <= min(w[j - k + 1:j + 1]) + 1e-12 for j in range(d.n)]

    def rule(i):
        good = i > 0 and any(calm[max(0, i - p["wait"]):i])
        if not good:
            return False, False
        u, v = ([above(d.c[j], b[j]) for j in (i - 1, i)] for b in (up, dn))
        return u[0] <= 0 < u[1], v[0] >= 0 > v[1]
    return rule


@ref("BOWTIE")
def _(d, p):
    a, b, z, out = sma(d.c, 10), ema(d.c, 20), ema(d.c, 30), d.zero
    order = [1 if a[i] > b[i] > z[i] else -1 if a[i] < b[i] < z[i] else 0 for i in range(d.n)]
    s, seen = 0, False
    for i in range(1, d.n):
        if s and order[i] != s:
            s = 0
        if s:
            if seen and (d.c[i] > d.h[i - 1] if s > 0 else d.c[i] < d.l[i - 1]):
                out[i], s = s, 0
            elif (d.h[i] - d.h[i - 1]) * s < 0 and (d.l[i] - d.l[i - 1]) * s < 0:
                seen = True
        elif order[i] and order[i - 1] != order[i] and -order[i] in order[max(0, i - p["wait"]):i]:
            s, seen = order[i], False
    return out


# ---------------------------------------------------------------- days and weeks

def groups(d, keys):
    """For each bar: (first bar of its period, open, high, low, close of the periods before, newest last)."""
    done, first = [], 0
    for i in range(d.n):
        if i and keys[i] != keys[i - 1]:
            done = [*done[-2:], (keys[first], d.o[first], max(d.h[first:i]), min(d.l[first:i]), d.c[i - 1])]
            first = i
        yield i, first, done


@ref("GAPFILL")
def _(d, p):
    out = d.void
    for i, first, done in groups(d, d.days()):
        if done:
            last = done[-1][4]
            gap = d.o[first] - last
            if abs(gap) > 1e-9 * last:
                back = d.o[first] - min(d.l[first:i + 1]) if gap > 0 else max(d.h[first:i + 1]) - d.o[first]
                out[i] = min(100, max(0, 100 * back / abs(gap)))
    return out


def daily(name):
    """Rule that speaks once a day on each side."""
    def add(fn):
        def run(df, p):
            d = Bars(df)
            keys, out, told = d.days(), np.zeros(len(df)), set()
            for i, first, done in groups(d, keys):
                if i == first:
                    told = set()
                if done:
                    for s, hit in zip((1, -1), fn(d, i, first, done[-1], keys[i]), strict=True):
                        if hit and s not in told:
                            told.add(s)
                            out[i] += s
            return out
        REF[name] = run
        return fn
    return add


@daily("OOPS")
def _(d, i, first, y, key):
    return d.o[first] < y[3] and d.c[i] > y[3], d.o[first] > y[2] and d.c[i] < y[2]


@daily("EIGHTYTWENTY")
def _(d, i, first, y, key):
    _, o, h, low, c = y
    if h <= low:
        return False, False
    a, z = (o - low) / (h - low), (c - low) / (h - low)
    return a >= .8 and z <= .2 and min(d.l[first:i + 1]) < low < d.c[i], a <= .2 and z >= .8 and max(d.h[first:i + 1]) > h > d.c[i]


@daily("MONDAYREVERSAL")
def _(d, i, first, y, key):
    if key % 7:
        return False, False
    return min(d.l[first:i + 1]) < y[3] < d.c[i], max(d.h[first:i + 1]) > y[2] > d.c[i]


@ref("TURNTUESDAY")
def _(d, p):
    keys, out = d.days(), d.zero
    for i, _, done in groups(d, keys):
        out[i] = keys[i] % 7 == 1 and len(done) > 1 and done[-1][0] == keys[i] - 1 and done[-1][4] < done[-2][4]
    return out


@ref("WEEKBIAS")
def _(d, p):
    out = d.void
    for i, _, done in groups(d, [k // 7 for k in d.days()]):
        if len(done) > 1:
            (_, _, zh, zl, _), (_, _, ah, al, ac) = done[-2:]
            up, dn = ah > zh, al < zl
            out[i] = 1 if ac > zh else -1 if ac < zl else -1 if up and not dn else 1 if dn and not up else 0
    return out


def finished_range(d, inside):
    """High and low of the last finished window, and whether each bar is in the window."""
    day, hour = d.new_york()
    top, bot, live, old = np.full(d.n, NAN), np.full(d.n, NAN), None, (NAN, NAN)
    for i in range(d.n):
        now = inside(hour[i])
        if live and (not now or live[0] != day[i]):
            old, live = live[1:], None
        if now:
            live = (day[i], max(live[1], d.h[i]), min(live[2], d.l[i])) if live else (day[i], d.h[i], d.l[i])
        top[i], bot[i] = old
    return top, bot, hour


@ref("LONDONSWEEP")
def _(d, p):
    top, bot, _ = finished_range(d, lambda h: 2 <= h < 5)
    out = d.zero
    for s, x, level in ((1, d.l, bot), (-1, -d.h, -top)):
        armed = False
        for i in range(d.n):
            if math.isnan(level[i]):
                continue
            if i == 0 or level[i] != level[i - 1]:
                armed = True
            if armed and x[i] < level[i]:
                armed = False
                out[i] += s if s * d.c[i] > level[i] else 0
    return out


@ref("AMDPHASE")
def _(d, p):
    top, bot, hour = finished_range(d, lambda h: h >= 20)
    phases, sides, phase, way, fake = d.zero, np.zeros(d.n), 0, 0, 0
    for i in range(d.n):
        moved = i > 0 and not np.array_equal([top[i], bot[i]], [top[i - 1], bot[i - 1]], equal_nan=True)
        if hour[i] >= 20 or moved:
            phase, way = 1, 0
        if hour[i] < 20 and phase and not math.isnan(top[i]):
            if phase == 1:
                up, dn = d.h[i] > top[i], d.l[i] < bot[i]
                if up or dn:
                    phase, fake = 2, (-1 if d.c[i] >= d.o[i] else 1) if up and dn else 1 if up else -1
            if phase == 2 and (fake > 0 and d.c[i] < bot[i] or fake < 0 and d.c[i] > top[i]):
                phase, way = 3, -fake
        phases[i], sides[i] = phase, way
    return phases, sides


# ---------------------------------------------------------------- structure, blocks and gaps

def structure(d, n):
    """For each bar: (side of the break or 0, trend before, trend after, last pivots high and low as bars, newest first)."""
    tops, lows, hi, lo, trend, out = [], [], None, None, 0, []
    for i, (a, b) in enumerate(pivots(d, n)):
        if a is not None:
            tops, hi = [a, *tops[:1]], d.h[a]
        if b is not None:
            lows, lo = [b, *lows[:1]], d.l[b]
        s, old = 0, trend
        if hi is not None and d.c[i] > hi:
            s, hi = 1, None
        elif lo is not None and d.c[i] < lo:
            s, lo = -1, None
        trend = s or trend
        out.append((s, old, trend, tops, lows))
    return out


def origin(d, i, s, n):
    """Last candle against the move, from the swing that bar i breaks to the extreme that follows it. None without one."""
    far, x = (d.h, d.l) if s > 0 else (-d.l, -d.h)
    first = i - n
    while far[first] < far[first - n:first + n + 1].max():
        first -= 1
    k = i - int(np.argmin(x[first:i + 1][::-1]))
    return next((j for j in range(k, first - 1, -1) if (d.c[j] - d.o[j]) * s < 0), None)


def zones(d, born):
    """born(i) gives the zones (side, top, bottom) that appear at bar i. A close through the far edge removes the old one first."""
    out, bull, bear = [np.full(d.n, NAN) for _ in range(4)], None, None
    for i in range(d.n):
        if bull and d.c[i] < bull[1]:
            bull = None
        if bear and d.c[i] > bear[0]:
            bear = None
        for s, top, bottom in born(i):
            if s > 0:
                bull = top, bottom
            else:
                bear = top, bottom
        for k, z in ((0, bull), (2, bear)):
            if z:
                out[k][i], out[k + 1][i] = z
    return tuple(out)


def gap(d, i):
    """(side, top, bottom) of the gap born at bar i, or None."""
    if i > 1 and d.l[i] > d.h[i - 2]:
        return 1, d.l[i], d.h[i - 2]
    if i > 1 and d.h[i] < d.l[i - 2]:
        return -1, d.l[i - 2], d.h[i]
    return None


@ref("UNICORN")
def _(d, p):
    n = max(1, p["n"])
    out, block, breaker, hole = [np.full(d.n, NAN) for _ in range(4)], {1: None, -1: None}, {1: None, -1: None}, {1: None, -1: None}
    for i, (s, *_) in enumerate(structure(d, n)):
        c = d.c[i]
        if breaker[1] and c < breaker[1][1]:
            breaker[1] = None
        if breaker[-1] and c > breaker[-1][0]:
            breaker[-1] = None
        if block[1] and c < block[1][1]:
            breaker[-1], block[1] = block[1], None
        if block[-1] and c > block[-1][0]:
            breaker[1], block[-1] = block[-1], None
        if s:
            j = origin(d, i, s, n)
            if j is not None:
                block[s] = d.h[j], d.l[j]
        if hole[1] and d.l[i] <= hole[1][1]:
            hole[1] = None
        if hole[-1] and d.h[i] >= hole[-1][0]:
            hole[-1] = None
        g = gap(d, i)
        if g:
            hole[g[0]] = g[1:]
        for k, way in ((0, 1), (2, -1)):
            if breaker[way] and hole[way]:
                top, bottom = min(breaker[way][0], hole[way][0]), max(breaker[way][1], hole[way][1])
                if top > bottom:
                    out[k][i], out[k + 1][i] = top, bottom
    return tuple(out)


@ref("MITIGATION")
def _(d, p):
    n = max(1, p["n"])
    state = structure(d, n)

    def born(i):
        s, _, _, tops, lows = state[i]
        x = tops if s < 0 else lows
        if s and len(x) > 1 and (d.h[x[0]] < d.h[x[1]] if s < 0 else d.l[x[0]] > d.l[x[1]]):
            for j in range(x[0], max(0, x[0] - 4 * n) - 1, -1):
                if (d.c[j] - d.o[j]) * s < 0:
                    return [(s, d.h[j], d.l[j])]
        return []
    return zones(d, born)


@ref("OBVOLUME")
def _(d, p):
    n, k = max(1, p["n"]), p["usual"]
    state = structure(d, n)

    def born(i):
        if state[i][0]:
            j = origin(d, i, state[i][0], n)
            if j is not None and j >= k and d.v[j] > p["mult"] * mean(d.v[j - k:j]):
                return [(state[i][0], d.h[j], d.l[j])]
        return []
    return zones(d, born)


@ref("PROPULSION")
def _(d, p):
    n, block = max(1, p["n"]), {1: None, -1: None}
    state = structure(d, n)

    def born(i):
        for s, edge in ((1, d.l), (-1, d.h)):
            if block[s] is not None and (d.c[i] - edge[block[s]]) * s < 0:
                block[s] = None
        s = state[i][0]
        if not s:
            return []
        j, old = origin(d, i, s, n), block[s]
        if j is None:
            return []
        block[s] = j
        x = d.l[j] if s > 0 else d.h[j]
        return [(s, d.h[j], d.l[j])] if old is not None and j > old and d.l[old] <= x <= d.h[old] else []
    return zones(d, born)


def raids(d, n):
    """1 when the last pivot low is pierced and taken back, -1 on the other side, the sum of both."""
    hi = lo = None
    out = []
    for i, (a, b) in enumerate(pivots(d, n)):
        s = 0
        hi, lo = d.h[a] if a is not None else hi, d.l[b] if b is not None else lo
        if lo is not None and d.l[i] < lo:
            s += d.c[i] > lo
            lo = None
        if hi is not None and d.h[i] > hi:
            s -= d.c[i] < hi
            hi = None
        out.append(int(s))
    return out


@ref("INDUCEMENT")
def _(d, p):
    return np.array([float(s) if s and s == x[2] else 0. for s, x in zip(raids(d, p["small"]), structure(d, p["n"]), strict=True)])


@ref("IMPLIEDFVG")
def _(d, p):
    def born(i):
        j = i - 1
        if i < 2 or not strong_bar(d, j, p["n"], p["mult"]):
            return []
        if d.c[j] > d.o[j] and d.l[i] <= d.h[i - 2]:
            top, bottom = (d.l[i] + min(d.o[i], d.c[i])) / 2, (d.h[i - 2] + max(d.o[i - 2], d.c[i - 2])) / 2
            return [(1, top, bottom)] if top > bottom else []
        if d.c[j] < d.o[j] and d.h[i] >= d.l[i - 2]:
            top, bottom = (d.l[i - 2] + min(d.o[i - 2], d.c[i - 2])) / 2, (d.h[i] + max(d.o[i], d.c[i])) / 2
            return [(-1, top, bottom)] if top > bottom else []
        return []
    return zones(d, born)


@ref("FIRSTGAP")
def _(d, p):
    day, hour = d.new_york()
    a, b, s, keep = d.void, np.full(d.n, NAN), d.zero, None
    for i in range(d.n):
        if i and day[i] != day[i - 1]:
            keep = None
        if keep is None and i and day[i - 1] == day[i] and hour[i - 1] >= p["start"]:
            keep = gap(d, i)
        if keep:
            s[i], a[i], b[i] = keep
    return a, b, s


@ref("INTEXT")
def _(d, p):
    return tuple(np.array([float(x[2]) for x in structure(d, p[k])]) for k in ("small", "n"))


@ref("STRONGWEAK")
def _(d, p):
    a, b, way, strong, weak = d.void, np.full(d.n, NAN), 0, NAN, NAN
    for i, (s, _, _, tops, lows) in enumerate(structure(d, p["n"])):
        if s:
            way = s
            strong = (d.l[lows[0]] if lows else NAN) if s > 0 else d.h[tops[0]] if tops else NAN
            weak = d.h[i] if s > 0 else d.l[i]
        elif way:
            weak = max(weak, d.h[i]) if way > 0 else min(weak, d.l[i])
        a[i], b[i] = strong, weak
    return a, b


@ref("MODEL2022")
def _(d, p):
    out, s, born, valid = d.zero, 0, 0, False
    for i, (raid, x) in enumerate(zip(raids(d, p["n"]), structure(d, p["small"]), strict=True)):
        if raid:
            s, born, valid = raid, i, False
        if s and i - born > p["wait"]:
            s = 0
        if s:
            valid = valid or x[0] == s
            g = gap(d, i)
            if valid and i > born and g and g[0] == s:
                out[i], s = s, 0
    return out


@ref("LIQVOID")
def _(d, p):
    way = [g[0] if (g := gap(d, i)) else 0 for i in range(d.n)]

    def born(i):
        s, f = way[i], i
        while f > 0 and way[f - 1] == s:
            f -= 1
        if not s or f == i:
            return []
        z = (1, d.l[i], d.h[f - 2]) if s > 0 else (-1, d.l[f - 2], d.h[i])
        return [z] if z[1] > z[2] else []
    return zones(d, born)


@ref("OPENGAPS")
def _(d, p):
    a, b, up, dn = d.zero, np.zeros(d.n), [], []
    for i in range(d.n):
        up = [x for x in up if d.l[i] > x[0] and x[1] > i - p["n"]]
        dn = [x for x in dn if d.h[i] < x[0] and x[1] > i - p["n"]]
        g = gap(d, i)
        if g:
            (up if g[0] > 0 else dn).append((g[2] if g[0] > 0 else g[1], i))
        a[i], b[i] = len(up), len(dn)
    return a, b


@ref("LINESWEEP")
def _(d, p):
    out, tops, lows = d.zero, [], []
    for i, (a, b) in enumerate(pivots(d, p["n"])):
        tops = [a, *tops[:1]] if a is not None else tops
        lows = [b, *lows[:1]] if b is not None else lows
        for s, x, y, at in ((1, d.l, d.c, lows), (-1, -d.h, -d.c, tops)):
            if len(at) > 1 and x[at[0]] > x[at[1]]:
                line = x[at[0]] + (x[at[0]] - x[at[1]]) / (at[0] - at[1]) * (i - at[0])
                out[i] += s if x[i] < line < y[i] else 0
    return out


@ref("INVERSION")
def _(d, p):
    out, bull, bear = d.zero, None, None
    for i in range(d.n):
        if bull is not None and d.c[i] < bull:
            out[i], bull = out[i] - 1, None
        if bear is not None and d.c[i] > bear:
            out[i], bear = out[i] + 1, None
        g = gap(d, i)
        if g and g[0] > 0:
            bull = g[2]
        elif g:
            bear = g[1]
    return out


@ref("SUPPLYDEMAND")
def _(d, p):
    def born(i):
        j = i - 1
        if i < 1 or not d.h[j] > d.l[j] or abs(d.c[j] - d.o[j]) > .5 * (d.h[j] - d.l[j]) or not strong_bar(d, i, p["n"], p["mult"]):
            return []
        if d.c[i] > d.o[i] and d.c[i] > d.h[j]:
            return [(1, d.h[j], d.l[j])]
        return [(-1, d.h[j], d.l[j])] if d.c[i] < d.o[i] and d.c[i] < d.l[j] else []
    return zones(d, born)


# ---------------------------------------------------------------- statistics

def windows(name, least, returns=False, key="n", log=False):
    """fn(w, p) on the last n values, oldest first: log returns, log closes or closes. None means unknown."""
    def add(fn):
        def run(df, p):
            c, n = df["close"].to_numpy("float64"), max(least, p[key])
            x, out = np.log(c) if log or returns else c, np.full(len(c), NAN)
            if returns:
                x = np.concatenate([[NAN], x[1:] - x[:-1]])
            for i in range(n if returns else n - 1, len(c)):
                w = x[i - n + 1:i + 1]
                if returns and name not in SPREADLESS and ((w - w.mean()) ** 2).sum() <= 1e-18:
                    continue
                y = fn(w, p)
                out[i] = NAN if y is None else y
            return out
        REF[name] = run
        return fn
    return add


SPREADLESS = {"RUNSTEST", "HILLTAIL", "DFA", "ARCHLM"}


def autoregression(w):
    y, z = w[1:], w[:-1]
    spread = ((z - z.mean()) ** 2).sum()
    if spread <= 1e-18:
        return None
    b = ((z - z.mean()) * (y - y.mean())).sum() / spread
    a = y.mean() - b * z.mean()
    return (a, b, ((y - a - b * z) ** 2).sum()) if 0 < b < 1 else None


@windows("HALFLIFE", 10, log=True)
def _(w, p):
    fit = autoregression(w)
    return fit and min(-math.log(2) / math.log(fit[1]), 10 * len(w))


@windows("OUZ", 10, log=True)
def _(w, p):
    fit = autoregression(w)
    if not fit:
        return None
    a, b, e = fit
    gap = math.sqrt(e / (len(w) - 3) / (1 - b * b))
    return (w[-1] - a / (1 - b)) / gap if gap > 1e-9 else None


@windows("ADF", 10, log=True)
def _(w, p):
    step = w[1:] - w[:-1]
    y, u, v = step[1:], w[1:-1], step[:-1]
    y, u, v = y - y.mean(), u - u.mean(), v - v.mean()
    uu, vv, uv = (u * u).sum(), (v * v).sum(), (u * v).sum()
    det = uu * vv - uv * uv
    if uu <= 1e-18 or vv <= 1e-18 or det <= 1e-9 * uu * vv:
        return None
    a, b = ((u * y).sum() * vv - (v * y).sum() * uv) / det, ((v * y).sum() * uu - (u * y).sum() * uv) / det
    noise = ((y - a * u - b * v) ** 2).sum() / (len(y) - 3)
    return a / math.sqrt(noise * vv / det) if noise > 1e-18 else None


@windows("KPSS", 10, log=True)
def _(w, p):
    n, e = len(w), w - w.mean()
    lags, total = int(4 * (n / 100) ** .25), (e * e).sum()
    for q in range(1, lags + 1):
        total += 2 * (1 - q / (lags + 1)) * (e[q:] * e[:-q]).sum()
    return (np.cumsum(e) ** 2).sum() / (n * total) if total > 1e-18 else None


def slope(x, y):
    x, y = np.asarray(x) - np.mean(x), np.asarray(y) - np.mean(y)
    return (x * y).sum() / (x * x).sum()


@windows("DFA", 32, returns=True)
def _(w, p):
    n, y, box, xs, ys = len(w), np.cumsum(w - w.mean()), 4, [], []
    while box <= n // 4:
        rows = y[:n // box * box].reshape(-1, box)
        t = np.arange(box) - (box - 1) / 2
        rows = rows - rows.mean(axis=1)[:, None]
        rows = rows - ((rows * t).sum(axis=1) / (t * t).sum())[:, None] * t
        f = (rows ** 2).mean()
        if f <= 1e-24:
            return None
        xs.append(math.log(box))
        ys.append(math.log(f) / 2)
        box *= 2
    return slope(xs, ys)


def alike(w, k, count, tol):
    """Table of the motifs of k values that look the same."""
    limit = tol * math.sqrt(((w - w.mean()) ** 2).mean())
    rows = np.array([w[j:j + count] for j in range(k)])
    return (abs(rows[:, :, None] - rows[:, None, :]).max(axis=0)) <= limit


@windows("APEN", 10, returns=True)
def _(w, p):
    phi = [np.log(alike(w, k, len(w) - k + 1, p["tol"]).mean(axis=1)).mean() for k in (2, 3)]
    return phi[0] - phi[1]


@windows("SAMPEN", 10, returns=True)
def _(w, p):
    n = len(w) - 2
    b, a = ((alike(w, k, n, p["tol"]).sum() - n) / 2 for k in (2, 3))
    return -math.log(a / b) if a > 0 else None


@windows("PERMEN", 6)
def _(w, p):
    count = {}
    for j in range(len(w) - 2):
        order = tuple(sorted(range(3), key=lambda k, j=j: (w[j + k], k)))
        count[order] = count.get(order, 0) + 1
    return -sum(k / (len(w) - 2) * math.log(k / (len(w) - 2)) for k in count.values()) / math.log(6)


def flat(w):
    return max(w) - min(w) <= 1e-12 * w[0]


@windows("KATZFD", 10)
def _(w, p):
    if flat(w):
        return None
    k = math.log(len(w) - 1)
    return k / (k + math.log(abs(w - w[0]).max() / abs(np.diff(w)).sum()))


@windows("SEVCIKFD", 10)
def _(w, p):
    if flat(w):
        return None
    k = len(w) - 1
    y = (w - w.min()) / (w.max() - w.min())
    return 1 + math.log(np.sqrt(1 / k ** 2 + np.diff(y) ** 2).sum()) / math.log(2 * k)


@windows("PETROSIANFD", 10)
def _(w, p):
    if flat(w):
        return None
    way = [x > 0 for x in np.diff(w) if x != 0]
    n, k = len(w), sum(a != b for a, b in zip(way, way[1:], strict=False))
    return math.log(n) / (math.log(n) + math.log(n / (n + .4 * k)))


@ref("HIGUCHIFD")
def _(d, p):
    top = max(2, p["k"])
    n, out = max(3 * top, p["n"]), d.void
    for i in range(n - 1, d.n):
        w, ys = d.c[i - n + 1:i + 1], []
        for q in range(1, top + 1):
            jump = abs(w[q:] - w[:-q])  # the start s + 1 of the text uses one jump out of q
            ys.append(sum(jump[s::q].sum() / ((n - s - 1) // q) for s in range(q)) * (n - 1) / q ** 3)
        if min(ys) > 1e-12 * w[0]:
            out[i] = slope([-math.log(q) for q in range(1, top + 1)], np.log(ys))
    return out


def line(w):
    """slope, last residual, squares of the residuals, squares of x, None when flat or perfect."""
    x, y = np.arange(len(w)) - (len(w) - 1) / 2, w - w.mean()
    total, xx = (y * y).sum(), (x * x).sum()
    if total <= 1e-18 * w[-1] ** 2:
        return None
    b = (x * y).sum() / xx
    e = y - b * x
    left = (e * e).sum()
    return (b, e[-1], left / (len(w) - 2), xx) if left / total > 1e-9 else None


@windows("TRENDT", 5)
def _(w, p):
    fit = line(w)
    return fit and fit[0] / math.sqrt(fit[2] / fit[3])


@windows("REGZ", 5)
def _(w, p):
    fit = line(w)
    return fit and fit[1] / math.sqrt(fit[2])


@windows("MANNKENDALL", 4)
def _(w, p):
    n = len(w)
    s = np.triu(np.sign(w[None, :] - w[:, None])).sum()
    return (s - np.sign(s)) / math.sqrt(n * (n - 1) * (2 * n + 5) / 18)


@windows("THEILSEN", 3, log=True)
def _(w, p):
    return 100 * np.median([(w[b] - w[a]) / (b - a) for a in range(len(w)) for b in range(a + 1, len(w))])


@windows("ROBUSTZ", 3)
def _(w, p):
    mid = np.median(w)
    gap = 1.4826 * np.median(abs(w - mid))
    return (w[-1] - mid) / gap if gap > 1e-9 * mid else None


@windows("RETURNZ", 3, returns=True)
def _(w, p):
    return (w[-1] - w.mean()) / math.sqrt(((w - w.mean()) ** 2).sum() / (len(w) - 1))


@windows("JARQUEBERA", 4, returns=True)
def _(w, p):
    e = w - w.mean()
    m2, m3, m4 = ((e ** k).mean() for k in (2, 3, 4))
    return len(w) / 6 * ((m3 / m2 ** 1.5) ** 2 + (m4 / m2 ** 2 - 3) ** 2 / 4)


@ref("CUSUMFILTER")
def _(d, p):
    n, out, a, b = max(3, p["n"]), d.zero, 0.0, 0.0
    r = np.concatenate([[NAN], np.diff(np.log(d.c))])
    for i in range(n, d.n):
        w = r[i - n + 1:i + 1]
        spread = ((w - w.mean()) ** 2).sum()
        limit = p["mult"] * math.sqrt(spread / (n - 1))
        if spread <= 1e-18 or limit <= 0:
            continue
        a, b = max(0, a + r[i]), min(0, b + r[i])
        if a > limit:
            out[i], a = 1, 0
        elif b < -limit:
            out[i], b = -1, 0
    return out


@windows("CUSUMBREAK", 5, returns=True)
def _(w, p):
    e = w - w.mean()
    return abs(np.cumsum(e)).max() / math.sqrt((e * e).sum())


@ref("LJUNGBOX")
def _(d, p):
    n, out = max(p["lags"] + 5, p["n"]), d.void
    r = np.concatenate([[NAN], np.diff(np.log(d.c))])
    for i in range(n, d.n):
        e = r[i - n + 1:i + 1]
        e = e - e.mean()
        total = (e * e).sum()
        if total > 1e-18:
            out[i] = n * (n + 2) * sum(((e[k:] * e[:-k]).sum() / total) ** 2 / (n - k) for k in range(1, p["lags"] + 1))
    return out


@windows("RUNSTEST", 5, returns=True)
def _(w, p):
    way = [x > 0 for x in w if x != 0]
    a = sum(way)
    b, t = len(way) - a, len(way)
    if a == 0 or b == 0:
        return None
    k = 1 + sum(x != y for x, y in zip(way, way[1:], strict=False))
    var = 2 * a * b * (2 * a * b - t) / (t * t * (t - 1))
    return (k - 2 * a * b / t - 1) / math.sqrt(var) if var > 0 else None


@windows("ARCHLM", 10, returns=True)
def _(w, p):
    e = (w - w.mean()) ** 2
    x, y = e[:-1], e[1:]
    xx, yy = ((x - x.mean()) ** 2).sum(), ((y - y.mean()) ** 2).sum()
    if min(x.mean(), y.mean()) <= 1e-18 or xx <= 1e-9 * x.mean() ** 2 or yy <= 1e-9 * y.mean() ** 2:
        return None
    return len(x) * ((x - x.mean()) * (y - y.mean())).sum() ** 2 / (xx * yy)


@windows("HILLTAIL", 20, returns=True)
def _(w, p):
    x, k = sorted(abs(w), reverse=True), max(3, len(w) // 10)
    if x[k] == 0:
        return None
    total = sum(math.log(v / x[k]) for v in x[:k])
    return k / total if total > 1e-9 else None


def after_like(d, state, gain, least):
    """Mean of gain(j + 1) over the past bars j that had the same state as the last one."""
    out, seen = d.void, {}
    for i in range(1, d.n):
        if i > 1:
            k, total = seen.get(state[i - 1], (0, 0.0))
            seen[state[i - 1]] = k + 1, total + gain(i)
        k, total = seen.get(state[i], (0, 0.0))
        if k and k >= least:
            out[i] = 100 * total / k
    return out


@ref("STREAKPROB")
def _(d, p):
    s, state = 0, [0]
    for i in range(1, d.n):
        way = int(np.sign(d.c[i] - d.c[i - 1]))
        s = s + way if way * s > 0 else way
        state.append(max(-5, min(5, s)))
    return after_like(d, state, lambda i: float(d.c[i] > d.c[i - 1]), p["least"])


@ref("NEXTDRIFT")
def _(d, p):
    r = np.concatenate([[0], np.diff(np.log(d.c))])
    return after_like(d, [int(x) for x in np.sign(r)], lambda i: r[i], p["least"])


@ref("WAVELETNOISE")
def _(d, p):
    n, out, x, parts = max(4, p["n"]), d.void, np.log(d.c), []
    for q in range(4):
        old = np.array([x[i - 2 ** q] if i >= 2 ** q else NAN for i in range(d.n)])
        low = (x + old) / 2
        parts.append((x - low) ** 2)
        x = low
    for i in range(n + 14, d.n):
        e = [part[i - n + 1:i + 1].sum() for part in parts]
        if sum(e) > 1e-18:
            out[i] = 100 * (e[0] + e[1]) / sum(e)
    return out


@windows("PRICEMODE", 2)
def _(w, p):
    lo, hi, k = min(w), max(w), max(2, p["bins"])
    if hi - lo <= 1e-12 * hi:
        return w[-1]
    count = [0] * k
    for x in w:
        count[min(k - 1, int((x - lo) / (hi - lo) * k))] += 1
    return lo + (count.index(max(count)) + .5) * (hi - lo) / k


@ref("PRICEDENSITY")
def _(d, p):
    n, out = max(2, p["n"]), d.void
    for i in range(n - 1, d.n):
        h, low = d.h[i - n + 1:i + 1], d.l[i - n + 1:i + 1]
        span = max(h) - min(low)
        if span > 1e-12 * d.c[i]:
            out[i] = sum(h - low) / span
    return out
