"""Second formula of concepts.py: plain Python written from the definitions, sharing no code with the first version."""
from __future__ import annotations

import math
from itertools import pairwise

from .reference_extra import by_day
from .reference_flow import NAN, _fvg, local, mean, ratio, rows, tops, wilder


def each(d, fn, start=0):
    """fn(bars, i) on every bar, 0 before `start`."""
    b = rows(d)
    return [fn(b, i) if i >= start else 0 for i in range(len(b))]


def side(up, down):
    return int(bool(up)) - int(bool(down))


def ema(x, n):
    out = [NAN] * len(x)
    if len(x) >= n:
        out[n - 1] = mean(x[:n])
        for i in range(n, len(x)):
            out[i] = out[i - 1] + 2 / (n + 1) * (x[i] - out[i - 1])
    return out


def deviation(x, less=0):
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - less))


def units(b):
    return [NAN if x is None else x for x in wilder(b)]


# ---------------------------------------------------------------- candles

def _pin(d, p):
    def one(b, i):
        x = b[i]
        body, top, bot = abs(x.close - x.open), x.high - max(x.open, x.close), min(x.open, x.close) - x.low
        return side(bot > p["ratio"] * body and bot > 2 * top, top > p["ratio"] * body and top > 2 * bot)
    return each(d, one)


def _mother(b, i):
    a, m = b[i - 1], b[i - 2]
    return m if a.high < m.high and a.low > m.low else None


def _inside_out(d, p):
    return each(d, lambda b, i: side(b[i].close > m.high, b[i].close < m.low) if (m := _mother(b, i)) else 0, 2)


def _fake(d, p):
    return each(d, lambda b, i: side(b[i].low < m.low < b[i].close, b[i].high > m.high > b[i].close) if (m := _mother(b, i)) else 0, 2)


def _two(d, p):
    def one(b, i):
        a, x = b[i - 1], b[i]
        if a.high == a.low or x.high == x.low:
            return 0
        u, v = ((k.close - k.low) / (k.high - k.low) for k in (a, x))
        return side(a.close < a.open <= x.close and u <= 1 / 3 and v >= 2 / 3 and x.close > x.open, a.close > a.open >= x.close and u >= 2 / 3 and v <= 1 / 3 and x.close < x.open)
    return each(d, one, 1)


def _key(d, p):
    def one(b, i):
        w, x = b[i - p["n"]:i], b[i]
        return side(x.low < min(k.low for k in w) and x.close > w[-1].high, x.high > max(k.high for k in w) and x.close < w[-1].low)
    return each(d, one, p["n"])


def _three(d, p):
    def one(b, i):
        a, m, x = b[i - 2:i + 1]
        return side(a.close < a.open and m.low < min(a.low, x.low) and x.close > m.high, a.close > a.open and m.high > max(a.high, x.high) and x.close < m.low)
    return each(d, one, 2)


def _wick(d, p):
    b, n = rows(d), p["n"]
    out = []
    for i in range(len(b)):
        w = b[max(0, i - n + 1):i + 1]
        below, above = sum(min(x.open, x.close) - x.low for x in w), sum(x.high - max(x.open, x.close) for x in w)
        out.append(100 * ratio(below - above, sum(x.high - x.low for x in w)) if i >= n - 1 else NAN)
    return out


# ---------------------------------------------------------------- swings

def path(b, n):
    """For each bar: the alternating swings known so far as (price, bar), newest first, whether the newest is a high, and how often the list changed."""
    hi, lo = tops(b, n)
    seen, changes, out = [], 0, []
    for i in range(len(b)):
        for high, found in ((True, hi), (False, lo)):
            if i not in found:
                continue
            x = found[i]
            if not seen or seen[-1][0] != high:
                seen.append((high, x, i - n))
            elif (x > seen[-1][1]) if high else (x < seen[-1][1]):
                seen[-1] = (high, x, i - n)
            else:
                continue
            changes += 1
        out.append(([(v, k) for _, v, k in seen[-6:]][::-1], bool(seen) and seen[-1][0], changes))
    return out


def shape(need, rule):
    """Pattern on the last `need` swings, told once per set of swings. The rule receives the closing price and the number of the bar."""
    def fn(d, p):
        b, used, out = rows(d), None, []
        u = units(b)
        for i, (x, r, (s, high, k)) in enumerate(zip(b, u, path(b, p["n"]), strict=True)):
            v = rule(s, high, x.close, r, p, i) if len(s) >= need else 0
            if v and k != used:
                used = k
            else:
                v = 0
            out.append(v)
        return out
    return fn


def reach(old, new, i):
    """Rise per bar of the line through two swings, and its price at bar i."""
    rise = (new[0] - old[0]) / (new[1] - old[1])
    return rise, new[0] + rise * (i - new[1])


def _double(s, high, c, r, p, i):
    (last, _), (neck, _), (first, _), (origin, _) = s[:4]
    if not abs(last - first) <= p["tol"] * r:
        return 0
    return -int(c < neck and origin < neck) if high else int(c > neck and origin > neck)


def _head(s, high, c, r, p, i):
    right, _, head, armpit, left, origin = s[:6]
    if not abs(right[0] - left[0]) <= p["tol"] * r:
        return 0
    neck = reach(armpit, s[1], i)[1]
    if high:
        return -int(head[0] > max(right[0], left[0]) and origin[0] < armpit[0] and c < neck)
    return int(head[0] < min(right[0], left[0]) and origin[0] > armpit[0] and c > neck)


def _borders(s, high, i):
    a, b = reach(s[2], s[0], i), reach(s[3], s[1], i)
    return (*a, *b) if high else (*b, *a)


def _tight(s, high, c, r, p, i):
    up, top, dn, bottom = _borders(s, high, i)
    return side(c > top, c < bottom) if up < 0 < dn and top > bottom else 0


def _wedge(s, high, c, r, p, i):
    up, top, dn, bottom = _borders(s, high, i)
    if not (up < dn and top > bottom) or up <= 0 <= dn:
        return 0
    return int(c > top) if dn < 0 else -int(c < bottom)


def _legs(d, p):
    b, out, before = rows(d), [], 0
    for s, high, k in path(b, p["n"]):
        v = 0
        if k != before and len(s) >= 4:
            ab, bc, cd = (abs(s[a][0] - s[a - 1][0]) for a in (3, 2, 1))
            if ab and 0.382 <= bc / ab <= 0.886 and abs(cd / ab - 1) <= p["tol"]:
                v = -1 if high else 1
        before = k
        out.append(v)
    return out


def _pole(d, p):
    b = rows(d)
    u, n, k = units(b), p["n"], max(2, p["pause"])

    def one(b, i):
        top, start, w = b[i - k].close, b[i - k - n].close, b[i - k + 1:i]
        run, least, half = top - start, p["mult"] * u[i - k], top - (top - start) / 2
        return side(run > least and min(x.low for x in w) > half and b[i].close > max(x.high for x in w),
                    run < -least and max(x.high for x in w) < half and b[i].close < min(x.low for x in w))
    return each(d, one, k + n)


def _again(d, p):
    b = rows(d)
    hi, lo = tops(b, p["n"])
    top, bot, wait, out = math.inf, -math.inf, None, []
    for i, x in enumerate(b):
        top, bot, v = hi.get(i, top), lo.get(i, bot), 0
        if wait:
            s, level, born = wait
            if s * (x.close - level) < 0:
                wait = None
            elif (x.low <= level) if s > 0 else (x.high >= level):
                v, wait = s, None
            elif i - born >= p["wait"]:
                wait = None
        if x.close > top:
            wait, top = (1, top, i), math.inf
        elif x.close < bot:
            wait, bot = (-1, bot, i), -math.inf
        out.append(v)
    return out


def _line(found, m, n, lean):
    out, pts = [], []
    for i in range(m):
        if i in found:
            pts.append((i - n, found[i]))
        v = NAN
        if len(pts) > 1:
            (a, x), (z, y) = pts[-2:]
            if lean * (y - x) > 0:
                v = x + (y - x) * (i - a) / (z - a)
        out.append(v)
    return out


def _trend(d, p):
    b = rows(d)
    hi, lo = tops(b, p["n"])
    return _line(hi, len(b), p["n"], -1), _line(lo, len(b), p["n"], 1)


def _shelf(d, p):
    b = rows(d)
    hi, lo = tops(b, p["n"])
    seen, up, dn = [], [], []
    for i, (x, u) in enumerate(zip(b, units(b), strict=True)):
        seen += [f[i] for f in (hi, lo) if i in f]
        near = seen[-20:]
        kept = [a for j, a in enumerate(near) if any(j != k and abs(a - z) <= p["tol"] * u for k, z in enumerate(near))]
        up.append(min((a for a in kept if a > x.close), default=NAN))
        dn.append(max((a for a in kept if a < x.close), default=NAN))
    return up, dn


def _leg(levels, back):
    def fn(d, p):
        out = []
        for s, _, _ in path(rows(d), p["n"]):
            out.append([(s[0][0] * (1 - f) + s[1][0] * f if back else s[1][0] * (1 - f) + s[0][0] * f) for f in levels] if len(s) > 1 else [NAN] * len(levels))
        return tuple(zip(*out, strict=True))
    return fn


def _round(d, p):
    out = []
    for x in rows(d):
        step = 10.0 ** math.floor(math.log10(x.close) + 1e-9) / 10
        out.append(100 * (x.close - round(x.close / step) * step) / x.close)
    return out


# ---------------------------------------------------------------- divergences

def _disagree(read, hidden=False):
    def fn(d, p):
        b, n = rows(d), p["n"]
        x = [round(v, 6) if v == v else NAN for v in read(b, p)]
        out = [0] * len(b)
        for s, found in zip((-1, 1), tops(b, n), strict=True):
            for (k, a), (i, z) in pairwise(found.items()):
                price, value = s * (z - a), s * (x[i - n] - x[k - n])  # below zero: further out than the last swing
                if (price > 0 > value) if hidden else (price < 0 < value):
                    out[i] += s
        return out
    return fn


def _rsi(b, p):
    n, c = p["timeperiod"], [x.close for x in b]
    out, up, dn = [NAN] * len(b), None, None
    m = [z - a for a, z in pairwise(c)]
    for i in range(n, len(b)):
        if i == n:
            up, dn = mean([max(x, 0) for x in m[:n]]), mean([max(-x, 0) for x in m[:n]])
        else:
            up, dn = (up * (n - 1) + max(m[i - 1], 0)) / n, (dn * (n - 1) + max(-m[i - 1], 0)) / n
        out[i] = 100 * up / (up + dn) if up + dn else 0
    return out


def _macd(b, p):
    fast = slow = b[0].close
    out = []
    for x in b:
        fast, slow = fast + 2 / 13 * (x.close - fast), slow + 2 / 27 * (x.close - slow)
        out.append(100 * (fast - slow) / b[0].close)
    return out


def _obv(b, p):
    out = [0.0]
    for a, x in pairwise(b):
        out.append(out[-1] + (x.volume if x.close > a.close else -x.volume if x.close < a.close else 0))
    return out


def _stoch(b, p):
    n, out = p["timeperiod"], []
    for i, x in enumerate(b):
        w = b[max(0, i - n + 1):i + 1]
        lo = min(k.low for k in w)
        out.append(100 * ratio(x.close - lo, max(k.high for k in w) - lo) if i >= n - 1 else NAN)
    return out


def _mfi(b, p):
    n, t = p["timeperiod"], [(x.high + x.low + x.close) / 3 for x in b]
    up = [0] + [x.volume * z if z > a else 0 for x, (a, z) in zip(b[1:], pairwise(t), strict=True)]
    dn = [0] + [x.volume * z if z < a else 0 for x, (a, z) in zip(b[1:], pairwise(t), strict=True)]
    out = []
    for i in range(len(b)):
        u, v = sum(up[max(0, i - n + 1):i + 1]), sum(dn[max(0, i - n + 1):i + 1])
        out.append(100 * u / (u + v) if i >= n - 1 and u + v > 1e-6 else NAN)
    return out


# ---------------------------------------------------------------- calendar

def day(x):
    return x.timestamp.date()


def month(x):
    return x.timestamp.year, x.timestamp.month


def by(b, key):
    """{period: its bars}, in order of time."""
    out = {}
    for x in b:
        out.setdefault(key(x), []).append(x)
    return out


def earlier(d, key, fn, width):
    """fn(list of the finished periods before this one) on every bar."""
    b = rows(d)
    g = by(b, key)
    keys, done = list(g), {}
    for i, k in enumerate(keys):
        done[k] = fn([g[a] for a in keys[:i]], g[k][0])
    out = [done[key(x)] for x in b]
    return out if width == 1 else tuple(zip(*out, strict=True))


def cut(first):
    """The data starts after the 5th: this month has no known open, high or low."""
    return first.timestamp.day > 5


def _last_month(d, p):
    def fn(old, _):
        if not old or len(old) == 1 and cut(old[0][0]):
            return (NAN,) * 3
        return max(x.high for x in old[-1]), min(x.low for x in old[-1]), old[-1][-1].close
    return earlier(d, month, fn, 3)


def session(inside, clock):
    """High and low of the last finished session."""
    def fn(d, p):
        b, a, z, now, done, key = rows(d), [], [], [], (NAN, NAN), None
        for x in b:
            t = clock(x)
            if now and (not inside(t) or t.date() != key):
                done, now = (max(y.high for y in now), min(y.low for y in now)), []
            if inside(t):
                now, key = [*now, x], t.date()
            a.append(done[0])
            z.append(done[1])
        return a, z
    return fn


def _busy(d, p):
    b, n = rows(d), p["n"]
    out = []
    for i in range(len(b)):
        k = max(range(i - n + 1, i + 1), key=lambda j: (b[j].volume, j)) if i >= n - 1 else None
        out.append((NAN, NAN) if k is None or b[k].volume <= 0 else (b[k].high, b[k].low))
    return tuple(zip(*out, strict=True))


def _anchor(d, p):
    b, out = rows(d), []
    for found in tops(b, p["n"]):
        start, line = None, []
        for i in range(len(b)):
            start = i - p["n"] if i in found else start
            w = b[start:i + 1] if start is not None else []
            line.append(ratio(sum((x.high + x.low + x.close) / 3 * x.volume for x in w), sum(x.volume for x in w)))
        out.append(line)
    return tuple(out)


def usual_day(old, n):
    return mean([max(x.high for x in g) - min(x.low for x in g) for g in old[-n:]]) if len(old) >= n else NAN


def _bands(d, p):
    return earlier(d, day, lambda old, x: (x.open + usual_day(old, p["days"]), x.open - usual_day(old, p["days"])), 2)


def _used(d, p):
    b, now, out = rows(d), {}, []
    for x, u in zip(b, earlier(d, day, lambda old, _: usual_day(old, p["days"]), 1), strict=True):
        g = now.setdefault(day(x), [])
        g.append(x)
        out.append(100 * ratio(max(y.high for y in g) - min(y.low for y in g), u))
    return out


def _day_trend(d, p):
    def one(old, _):
        if len(old) < p["days"]:
            return NAN
        c = [g[-1].close for g in old[-p["days"]:]]
        gap = c[-1] - mean(c)
        return 0 if abs(gap) <= 1e-9 * c[-1] else math.copysign(1, gap)
    return earlier(d, day, one, 1)


def _colour(d, p):
    return earlier(d, day, lambda old, _: side(old[-1][-1].close > old[-1][0].open, old[-1][-1].close < old[-1][0].open) if old else NAN, 1)


def _bias(d, p):
    def one(old, _):
        if len(old) < 2:
            return NAN
        a, x = old[-2:]
        hi, lo, c = max(y.high for y in a), min(y.low for y in a), x[-1].close
        if c > hi or c < lo:
            return 1 if c > hi else -1
        return side(min(y.low for y in x) < lo, max(y.high for y in x) > hi)  # one side taken then refused; both cancel out
    return earlier(d, day, one, 1)


# ---------------------------------------------------------------- context

def _order(d, p):
    c = d["close"].tolist()
    return [side(a > b > z, a < b < z) for a, b, z in zip(*(ema(c, p[k]) for k in ("fast", "mid", "slow")), strict=True)]


def _pull(d, p):
    c = d["close"].tolist()
    return [side(x.close > z and a > z and x.low <= a < x.close, x.close < z and a < z and x.high >= a > x.close)
            for x, a, z in zip(rows(d), ema(c, p["n"]), ema(c, p["trend"]), strict=True)]


def _far(d, p):
    return [ratio(x.close - a, u) for x, a, u in zip(rows(d), ema(d["close"].tolist(), p["n"]), units(rows(d)), strict=True)]


def _slope(d, p):
    a, u, k = ema(d["close"].tolist(), p["n"]), units(rows(d)), p["lag"]
    return [ratio((a[i] - a[i - k]) / k, u[i]) if i >= k else NAN for i in range(len(a))]


def _from_vwap(d, p):
    b, now, out = rows(d), {}, []
    for x, u in zip(b, units(b), strict=True):
        s = now.setdefault(day(x), [0, 0])
        s[0] += (x.high + x.low + x.close) / 3 * x.volume
        s[1] += x.volume
        out.append(ratio(x.close - ratio(*s), u))
    return out


def _versus(pick):
    def fn(d, p):
        c, n = d["close"].tolist(), p["n"]
        return [100 * (c[i] - pick(c[i - n + 1:i + 1])) / pick(c[i - n + 1:i + 1]) if i >= n - 1 else NAN for i in range(len(c))]
    return fn


def _today(d, p):
    b = rows(d)
    g = by(b, day)
    return [100 * (x.close - g[day(x)][0].open) / g[day(x)][0].open for x in b]


def moves(d):
    return [NAN] + [math.log(z / a) for a, z in pairwise(d["close"].tolist())]


def _ewma(d, p):
    out, v = [NAN], None
    for r in moves(d)[1:]:
        v = r * r if v is None else p["decay"] * v + (1 - p["decay"]) * r * r
        out.append(100 * math.sqrt(v))
    return out


def _down(d, p):
    r, n = moves(d), p["n"]
    return [100 * ratio(sum(x * x for x in r[i - n + 1:i + 1] if x < 0), sum(x * x for x in r[i - n + 1:i + 1])) if i >= n else NAN for i in range(len(r))]


def _jump(d, p):
    r, n = moves(d), p["n"]
    return [0 if i <= n else side(r[i] > (s := p["mult"] * deviation(r[i - n:i], 1)), r[i] < -s) for i in range(len(r))]


def _variance(d, p):
    r, n, k = moves(d), p["n"], max(2, p["k"])
    long = [sum(r[i - k + 1:i + 1]) if i >= k else NAN for i in range(len(r))]
    return [ratio(deviation(long[i - n + 1:i + 1]) ** 2, k * deviation(r[i - n + 1:i + 1]) ** 2) if i >= n + k - 1 else NAN for i in range(len(r))]


def _follow(d, p):
    c = d["close"].tolist()
    at, speed, a, z = c[0], 0.0, [], []
    for x in c:
        miss = x - (at + speed)
        at, speed = at + speed + p["alpha"] * miss, speed + p["beta"] * miss
        a.append(at)
        z.append(100 * speed / at)
    return a, z


# ---------------------------------------------------------------- volume

def busy(b, i, p):
    return b[i].volume > p["mult"] * mean([x.volume for x in b[i - p["n"]:i]])


def _spring(d, p):
    def one(b, i):
        w, x = b[i - p["n"]:i], b[i]
        top, bot = max(k.high for k in w), min(k.low for k in w)
        return side(x.low < bot < x.close, x.high > top > x.close) if busy(b, i, p) else 0
    return each(d, one, p["n"])


def _stop(d, p):
    def one(b, i):
        a, x = b[i - 1], b[i]
        half = (x.high + x.low) / 2
        return side(a.close > x.close > half, a.close < x.close < half) if busy(b, i, p) else 0
    return each(d, one, p["n"])


def _burst(d, p):
    def one(b, i):
        w, x = b[i - p["n"]:i], b[i]
        return side(x.close > max(k.high for k in w), x.close < min(k.low for k in w)) if busy(b, i, p) else 0
    return each(d, one, p["n"])


def _campaign(d, p):
    s, n = each(d, lambda b, i: side(b[i].close > b[i - 1].close, b[i].close < b[i - 1].close) if b[i].volume > b[i - 1].volume else 0, 1), p["n"]
    return [sum(s[i - n + 1:i + 1]) if i >= n - 1 else NAN for i in range(len(s))]


# ---------------------------------------------------------------- ICT

def _crt(d, p):
    def one(b, i):
        a, x = b[i - 1], b[i]
        below, above = x.low < a.low, x.high > a.high
        return side(below and not above and x.close > a.low, above and not below and x.close < a.high)
    return each(d, one, 1)


def _cisd(d, p):
    """Close beyond the open of the first candle of the last opposite run. Candles without body do not end a run."""
    b, out, run, first = rows(d), [], 0, {1: None, -1: None}
    for x in b:
        s = side(x.close > x.open, x.close < x.open)
        if s and s != run:
            run, first[s] = s, x.open
        v = 0
        for k in (1, -1):
            if first[-k] is not None and k * (x.close - first[-k]) > 0:
                v, first[-k] = k, None
                break
        out.append(v)
    return out


def _wick_zone(d, p):
    b, n = rows(d), p["n"]
    hi, lo = tops(b, n)
    bull = bear = None
    out = []
    for i, x in enumerate(b):
        k = b[i - n] if i >= n else None
        if i in lo and min(k.open, k.close) > k.low:
            bull = (min(k.open, k.close), k.low)
        if i in hi and max(k.open, k.close) < k.high:
            bear = (k.high, max(k.open, k.close))
        bull = None if bull and x.close < bull[1] else bull
        bear = None if bear and x.close > bear[0] else bear
        out.append((*(bull or (NAN, NAN)), *(bear or (NAN, NAN))))
    return tuple(zip(*out, strict=True))


def minute(x):
    t = local(x)
    return t.hour * 60 + t.minute


def _middle(d, p):
    a, b, c, e = _fvg(d, p)
    return [(x + y) / 2 for x, y in zip(a, b, strict=True)], [(x + y) / 2 for x, y in zip(c, e, strict=True)]


def _which(d, p):
    names = {**dict.fromkeys([18, 19, 20, 21, 22, 23, 0, 1], 1), **dict.fromkeys(range(2, 8), 2), **dict.fromkeys(range(8, 17), 3), 17: 0}
    return [names[local(x).hour] for x in rows(d)]


def _left(d, p):
    out = []
    for x in rows(d):
        t = day(x)
        end = t.replace(year=t.year + t.month // 12, month=t.month % 12 + 1, day=1)
        out.append((end - t).days - 1)
    return out


CONCEPTS = {
    "PINBAR": _pin, "INSIDEBREAK": _inside_out, "FAKEY": _fake, "TWOBAR": _two, "KEYREVERSAL": _key, "THREEBAR": _three, "WICKS": _wick,
    "DOUBLE": shape(4, _double), "HEADSHOULDERS": shape(6, _head), "TRIANGLE": shape(4, _tight), "WEDGE": shape(4, _wedge), "ABCD": _legs, "FLAG": _pole,
    "BREAKRETEST": _again, "TRENDLINE": _trend, "SRLEVEL": _shelf, "FIBO": _leg((0.382, 0.5, 0.618), True), "FIBOTARGET": _leg((1.272, 1.618), False),
    "ROUNDNUMBER": _round, "PREVMONTH": _last_month, "MONTHOPEN": lambda d, p: earlier(d, month, lambda old, x: NAN if not old and cut(x) else x.open, 1),
    "MONDAYRANGE": session(lambda t: t.weekday() == 0, lambda x: x.timestamp), "LONDONRANGE": session(lambda t: 2 <= t.hour < 5, local),
    "NYRANGE": session(lambda t: 570 <= t.hour * 60 + t.minute < 960, local), "VOLUMEBAR": _busy, "ANCHOREDVWAP": _anchor, "ADRBANDS": _bands,
    "RSIDIV": _disagree(_rsi), "HIDDENDIV": _disagree(_rsi, True), "MACDDIV": _disagree(_macd), "STOCHDIV": _disagree(_stoch), "OBVDIV": _disagree(_obv), "MFIDIV": _disagree(_mfi),
    "MASTACK": _order, "PULLBACK": _pull, "MADISTANCE": _far, "MASLOPE": _slope, "VWAPDIST": _from_vwap, "DRAWDOWN": _versus(max), "RUNUP": _versus(min),
    "DAYMOVE": _today, "DAYUSED": _used, "DAYTREND": _day_trend, "DAYCOLOR": _colour, "EWMAVOL": _ewma, "DOWNSHARE": _down, "JUMP": _jump, "VARRATIO": _variance, "ALPHABETA": _follow,
    "SPRING": _spring, "STOPVOLUME": _stop, "VOLUMEBREAK": _burst, "CAMPAIGN": _campaign, "CRT": _crt, "CISD": _cisd, "REJECTION": _wick_zone, "FVGMIDDLE": _middle, "DAYBIAS": _bias,
    "MACROTIME": lambda d, p: [int(any(a <= f"{minute(x) // 60:02d}h{minute(x) % 60:02d}" < z for a, z in (
        w.split("-") for w in "02h33-03h00 04h03-04h30 08h50-09h10 09h50-10h10 10h50-11h10 11h50-12h10 13h10-13h40 15h15-15h45".split()))) for x in rows(d)],
    "QUARTERS": lambda d, p: ([(minute(x) + 360) % 1440 // 360 + 1 for x in rows(d)], [minute(x) % 360 // 90 + 1 for x in rows(d)]),
    "SESSIONID": _which, "SINCEOPEN": lambda d, p: [minute(x) - 9 * 60 - 30 for x in rows(d)], "MONTHEND": _left,
}
CONCEPTS.update({k: by_day(CONCEPTS[k]) for k in "ADRBANDS VWAPDIST DAYMOVE DAYUSED DAYTREND DAYCOLOR DAYBIAS".split()})  # a Sunday evening goes with Monday
