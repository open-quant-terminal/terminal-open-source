"""Second formula of smc.py and orderflow.py: plain Python written from the definitions, sharing no code with the first version."""
from __future__ import annotations

import math
from datetime import timedelta
from itertools import pairwise
from statistics import NormalDist
from zoneinfo import ZoneInfo

from .reference_extra import by_day

NAN = float("nan")
NY = ZoneInfo("America/New_York")


def rows(d):
    return list(d.itertuples(index=False))


def mean(x):
    return sum(x) / len(x)


def local(b):
    return b.timestamp.to_pydatetime().astimezone(NY).replace(tzinfo=None)


def tops(b, n):
    """{bar of confirmation: price} of the swing highs and of the swing lows."""
    hi, lo = {}, {}
    for k in range(n, len(b) - n):
        near = b[k - n:k + n + 1]
        if all(b[k].high >= x.high for x in near):
            hi[k + n] = b[k].high
        if all(b[k].low <= x.low for x in near):
            lo[k + n] = b[k].low
    return hi, lo


def wilder(b, n=14):
    out, last, tr = [], None, []
    for i, x in enumerate(b):
        if i:
            tr.append(max(x.high - x.low, abs(x.high - b[i - 1].close), abs(x.low - b[i - 1].close)))
        if len(tr) == n:
            last = mean(tr)
        elif len(tr) > n:
            last = (last * (n - 1) + tr[-1]) / n
        out.append(last)
    return out


def events(b, n):
    """[(bar, side, against the trend)]"""
    hi, lo = tops(b, n)
    level, out, trend = {1: None, -1: None}, [], 0
    for i, x in enumerate(b):
        level[1], level[-1] = hi.get(i, level[1]), lo.get(i, level[-1])
        for s in (1, -1):
            if level[s] is not None and s * (x.close - level[s]) > 0:
                out.append((i, s, trend == -s))
                level[s], trend = None, s
                break
    return out


def _bos(d, p):
    b = rows(d)
    bos, choch, trend = [0] * len(b), [0] * len(b), [0] * len(b)
    ev = events(b, p["n"])
    for i, s, turn in ev:
        (choch if turn else bos)[i] = s
    for (i, s, _), stop in zip(ev, ([e[0] for e in ev[1:]] + [len(b)])[:len(ev)], strict=True):
        trend[i:stop] = [s] * (stop - i)
    return bos, choch, trend


def _push(d, p):
    b, n, out = rows(d), p["n"], []
    for i, x in enumerate(b):
        size = abs(x.close - x.open)
        big = i >= n and size > p["mult"] * mean([abs(y.close - y.open) for y in b[i - n:i]]) and size >= 0.6 * (x.high - x.low)
        out.append((1 if x.close > x.open else -1) if big and size else 0)
    return out


def _mss(d, p):
    turn, big = _bos(d, p)[1], _push(d, {"n": 20, "mult": p["mult"]})
    return [a if a == b else 0 for a, b in zip(turn, big, strict=True)]


def _zones(b, born, alive):
    """born: {bar: [(kind, top, bottom)]}. alive(kind, top, bottom, bar) is asked for each later bar. Returns the four lines and the deaths."""
    out, now, dead = [[NAN] * len(b) for _ in range(4)], {}, []
    for i, x in enumerate(b):
        for k in list(now):
            if not alive(k, *now[k], x):
                dead.append((i, k, *now.pop(k)))
        for k, top, bottom in born.get(i, []):
            now[k] = (top, bottom)
        for k, z in now.items():
            j = 0 if k > 0 else 2
            out[j][i], out[j + 1][i] = z
    return tuple(out), dead


def _holds(k, top, bottom, x):
    return x.close >= bottom if k > 0 else x.close <= top


def _flip(b, dead):
    born = {}
    for i, k, top, bottom in dead:
        born.setdefault(i, []).append((-k, top, bottom))
    return _zones(b, born, _holds)[0]


def _broken_swing(b, i, s, n):
    """The latest confirmed swing on that side: the one a close at bar i goes beyond."""
    x = [s * (y.high if s > 0 else y.low) for y in b[:i + 1]]
    return next(k for k in range(i - n, n - 1, -1) if x[k] == max(x[k - n:k + n + 1]))


def _ob(d, p, broken=False):
    b, n, born = rows(d), p["n"], {}
    for i, s, _ in events(b, n):
        span = range(_broken_swing(b, i, s, n), i + 1)
        far = min(b[j].low for j in span) if s > 0 else max(b[j].high for j in span)
        k = max(j for j in span if (b[j].low if s > 0 else b[j].high) == far)
        against = [j for j in span if j <= k and s * (b[j].close - b[j].open) < 0]
        if against:
            born[i] = [(s, b[against[-1]].high, b[against[-1]].low)]
    lines, dead = _zones(b, born, _holds)
    return _flip(b, dead) if broken else lines


def _fvg_born(b, size):
    r, born = wilder(b), {}
    for i in range(2, len(b)):
        least = size * (r[i] or 0)
        if b[i].low - b[i - 2].high > least:
            born.setdefault(i, []).append((1, b[i].low, b[i - 2].high))
        if b[i - 2].low - b[i].high > least:
            born.setdefault(i, []).append((-1, b[i - 2].low, b[i].high))
    return born


def _open_gap(k, top, bottom, x):
    return x.low > bottom if k > 0 else x.high < top


def _fvg(d, p):
    b = rows(d)
    return _zones(b, _fvg_born(b, p["size"]), _open_gap)[0]


def _ifvg(d, p):
    b = rows(d)
    return _flip(b, _zones(b, _fvg_born(b, p["size"]), _holds)[1])


def _bpr(d, p):
    b, n = rows(d), p["n"]
    born = _fvg_born(b, 0)
    last, top, bottom, zone = {}, [NAN] * len(b), [NAN] * len(b), None
    for i in range(len(b)):
        for k, a, z in born.get(i, []):
            last[k] = (i, a, z)
            if -k in last and i - last[-k][0] <= n:
                a, z = min(a, last[-k][1]), max(z, last[-k][2])
                zone = (i, a, z) if a > z else zone
        if zone and i - zone[0] <= n:
            top[i], bottom[i] = zone[1:]
    return top, bottom


def _sweep(d, p):
    b = rows(d)
    hi, lo = tops(b, p["n"])
    a = z = None
    out = []
    for i, x in enumerate(b):
        a, z = hi.get(i, a), lo.get(i, z)
        s = 0
        if z is not None and x.low < z:
            s += x.close > z
            z = None
        if a is not None and x.high > a:
            s -= x.close < a
            a = None
        out.append(s)
    return out


def _soup(d, p):
    b, n, out = rows(d), p["n"], []
    for i, x in enumerate(b):
        if i < n:
            out.append(0)
            continue
        a, z = max(y.high for y in b[i - n:i]), min(y.low for y in b[i - n:i])
        last = b[max(i - 3, i - n + 1):i]
        out.append(int(x.low < z < x.close and all(y.low > z for y in last)) - int(x.close < a < x.high and all(y.high < a for y in last)))
    return out


def _eq(d, p):
    b = rows(d)
    r = wilder(b)
    out = []
    for levels, pick, s in zip(tops(b, p["n"]), (max, min), (1, -1), strict=True):
        line, old, now = [], None, None
        for i, x in enumerate(b):
            if now is not None and s * ((x.high if s > 0 else x.low) - now) > 0:
                now = None
            if i in levels:
                if old is not None and r[i] is not None and abs(levels[i] - old) <= p["tol"] * r[i]:
                    now = pick(levels[i], old)
                old = levels[i]
            line.append(NAN if now is None else now)
        out.append(line)
    return tuple(out)


def _pool(d, p):
    b = rows(d)
    hi, lo = tops(b, p["n"])
    a, z = [], []
    ups, downs = list(hi.items()), list(lo.items())
    crossed = set()
    for i, x in enumerate(b):
        known = [(k, v) for k, v in ups if k < i][-200:], [(k, v) for k, v in downs if k < i][-200:]
        crossed |= {(1, k) for k, v in known[0] if x.high > v} | {(-1, k) for k, v in known[1] if x.low < v}
        up = [v for k, v in [(k, v) for k, v in ups if k <= i][-200:] if (1, k) not in crossed]
        dn = [v for k, v in [(k, v) for k, v in downs if k <= i][-200:] if (-1, k) not in crossed]
        a.append(min(up, default=NAN))
        z.append(max(dn, default=NAN))
    return a, z


def _path(d, n):
    """For each bar: swing highs known so far, swing lows known so far, side of the last one."""
    b = rows(d)
    hi, lo = tops(b, n)
    a, z, side = [], [], 0
    for i, x in enumerate(b):
        if i in hi:
            a.append(hi[i])
        if i in lo:
            z.append(lo[i])
        if (i in hi) != (i in lo):
            side = 1 if i in hi else -1
        yield x, a, z, side


def _trend(d, p):
    out = []
    for _, a, z, _ in _path(d, p["n"]):
        full = len(a) > 1 and len(z) > 1
        out.append(int(full and a[-1] > a[-2] and z[-1] > z[-2]) - int(full and a[-1] < a[-2] and z[-1] < z[-2]))
    return out


def _premium(d, p):
    return [100 * min(1, max(0, (x.close - z[-1]) / (a[-1] - z[-1]))) if a and z and a[-1] > z[-1] else NAN for x, a, z, _ in _path(d, p["n"])]


def _ote(d, p):
    top, bottom, sides = [], [], []
    for _, a, z, s in _path(d, p["n"]):
        ok = s and a and z and a[-1] > z[-1]
        far, near = (a[-1], z[-1]) if ok and s > 0 else (z[-1], a[-1]) if ok else (NAN, NAN)
        x, y = far + 0.62 * (near - far), far + 0.79 * (near - far)
        top.append(max(x, y) if ok else NAN)
        bottom.append(min(x, y) if ok else NAN)
        sides.append(s)
    return top, bottom, sides


def _bodies(d, p):
    b, out = rows(d), [0]
    for a, x in zip(b, b[1:], strict=False):
        touch = x.low <= a.high and x.high >= a.low
        out.append(0 if not touch else 1 if min(x.open, x.close) > max(a.open, a.close) else -1 if max(x.open, x.close) < min(a.open, a.close) else 0)
    return out


def _kill(d, p):
    zone = {20: 1, 21: 1, 22: 1, 23: 1, 2: 2, 3: 2, 4: 2, 7: 3, 8: 3, 9: 3, 10: 4, 11: 4}
    return [zone.get(local(x).hour, 0) for x in rows(d)]


def _midnight(d, p):
    first = {}
    return [first.setdefault(local(x).date(), x.open if local(x).hour == 0 else NAN) for x in rows(d)]


def _asia(d, p):
    b, days, a, z = rows(d), {}, [], []
    gaps = sorted((y.timestamp - x.timestamp).total_seconds() for x, y in pairwise(b))
    if gaps and gaps[len(gaps) // 2] > 14400:
        return [NAN] * len(b), [NAN] * len(b)
    for x in b:
        t = local(x)
        if t.hour >= 20:
            days.setdefault(t.date(), []).append(x)
        done = [k for k in list(days)[-2:] if t.hour < 20 or k != t.date()]
        a.append(max(y.high for y in days[done[-1]]) if done else NAN)
        z.append(min(y.low for y in days[done[-1]]) if done else NAN)
    return a, z


def _judas(d, p):
    out = []
    for x, a, z in zip(rows(d), *_asia(d, p), strict=True):
        out.append(int(x.low < z < x.close) - int(x.close < a < x.high) if local(x).hour < 5 else 0)
    return out


def _gap(week):
    def fn(d, p):
        top, bottom, key, last, zone = [], [], None, None, (NAN, NAN)
        for x in rows(d):
            t = (local(x) + timedelta(hours=7 if week else 6)).date()
            k = t.isocalendar()[:2] if week else t
            if key is not None and k != key:
                zone = (max(x.open, last), min(x.open, last))
            key, last = k, x.close
            top.append(zone[0])
            bottom.append(zone[1])
        return top, bottom
    return fn


# ---------------------------------------------------------------- order flow

def balance(x):
    """Volume of buyers minus volume of sellers, from where the bar closes in its range."""
    r = x.high - x.low
    return x.volume * ((x.close - x.low) - (x.high - x.close)) / r if r > 0 else 0.0


def windows(b, n, fn, start=None):
    start = n - 1 if start is None else start
    return [fn(b[i - n + 1:i + 1]) if i >= start else NAN for i in range(len(b))]


def ratio(a, b):
    return a / b if b else NAN


def _cvd(d, p):
    total, out = {}, []
    for x in rows(d):
        k = x.timestamp.date()
        total[k] = total.get(k, 0) + balance(x)
        out.append(total[k])
    return out


def _bvc(b, n):
    d = [NAN] + [y.close - x.close for x, y in zip(b, b[1:], strict=False)]
    out = []
    for i in range(len(b)):
        if i < n:
            out.append(NAN)
            continue
        w = d[i - n + 1:i + 1]
        sd = math.sqrt(sum((x - mean(w)) ** 2 for x in w) / (n - 1))
        out.append(2 * NormalDist().cdf(d[i] / sd) - 1 if sd > 0 else NAN)
    return out


def _vpin(d, p):
    b, n = rows(d), p["n"]
    s = _bvc(b, n)
    return [ratio(sum(b[k].volume * abs(s[k]) for k in range(i - n + 1, i + 1)), sum(b[k].volume for k in range(i - n + 1, i + 1))) if i >= 2 * n - 1 else NAN
            for i in range(len(b))]


def _div(d, p):
    b, n, out = rows(d), p["n"], []
    x = [balance(y) for y in b]
    for i in range(len(b)):
        if i < n:
            out.append(0)
            continue
        past, flow = [y.close for y in b[i - n:i]], [0.0]
        for v in x[i - n + 1:i + 1]:  # running total from the first of the n bars before
            flow.append(flow[-1] + v)
        out.append(int(b[i].close < min(past) and flow[-1] > min(flow[:-1]) + 1e-6) - int(b[i].close > max(past) and flow[-1] < max(flow[:-1]) - 1e-6))
    return out


def _against(d, n, fn):
    """fn(bar, usual volume, usual range) with averages of the n bars before."""
    b = rows(d)
    return [fn(x, mean([y.volume for y in b[i - n:i]]), mean([y.high - y.low for y in b[i - n:i]])) if i >= n else None for i, x in enumerate(b)]


def _absorb(d, p):
    def one(x, v, r):
        mid, dust = (x.high + x.low) / 2, 1e-9 * (x.high - x.low)
        return (int(x.close > mid + dust) - int(x.close < mid - dust)) if x.volume > p["mult"] * v and x.high - x.low < r * (1 - 1e-9) else 0
    return [0 if v is None else v for v in _against(d, p["n"], one)]


def _climax(d, p):
    def one(x, v, r):
        return (int(x.close > x.open) - int(x.close < x.open)) if x.volume > p["mult"] * v and x.high - x.low > p["mult"] * r else 0
    return [0 if v is None else v for v in _against(d, p["n"], one)]


def _effort(d, p):
    out = _against(d, p["n"], lambda x, v, r: ratio(ratio(x.volume, v) * r, x.high - x.low))
    return [NAN if v is None else v for v in out]


def _quiet(d, p):
    b, out = rows(d), [0, 0]
    for a, y, x in zip(b, b[1:], b[2:], strict=False):
        calm = x.volume < min(a.volume, y.volume) and x.high - x.low < y.high - y.low
        out.append(int(x.close < y.close) - int(x.close > y.close) if calm else 0)
    return out


def _weis(d, p):
    b, out = rows(d), []
    side, far, total = 1, None, 0
    for x, r in zip(b, wilder(b), strict=True):
        if r is None:
            out.append(NAN)
            continue
        far = x.close if far is None else far
        if side * (far - x.close) > p["mult"] * r:
            side, far, total = -side, x.close, 0
        far = max(far, x.close) if side > 0 else min(far, x.close)
        total += x.volume
        out.append(side * total)
    return out


def _same_time(d, p):
    seen, out = {}, []
    for x in rows(d):
        past = seen.setdefault((x.timestamp.hour, x.timestamp.minute), [])
        out.append(ratio(x.volume, mean(past[-p["days"]:])) if len(past) >= p["days"] else NAN)
        past.append(x.volume)
    return out


def _volume_at(w, bins, area):
    top, bot = max(x.high for x in w), min(x.low for x in w)
    total = sum(x.volume for x in w)
    if top <= bot or total <= 0:
        return NAN, NAN, NAN
    edge = [bot + (top - bot) * k / bins for k in range(bins + 1)]
    q = []
    for a, z in zip(edge, edge[1:], strict=False):
        q.append(sum(x.volume * (min(z, x.high) - max(a, x.low)) / (x.high - x.low) for x in w if x.low < z and x.high > a and x.high > x.low))
    for x in w:
        if x.high == x.low:  # one single price: all in its slice, the upper one when it sits on an edge
            q[min(bins - 1, math.floor((x.low - bot) / (top - bot) * bins + 1e-9))] += x.volume
    p = min((k for k in range(bins) if q[k] >= max(q) * (1 - 1e-9)), key=lambda k: abs(k + 0.5 - bins / 2))
    used = [p]
    while sum(q[k] for k in used) < area / 100 * total * (1 - 1e-9) and len(used) < bins:
        a, z = min(used) - 1, max(used) + 1
        used.append(z if a < 0 or (z < bins and q[z] >= q[a] * (1 - 1e-9)) else a)
    return (edge[p] + edge[p + 1]) / 2, edge[max(used) + 1], edge[min(used)]


def _profile(d, p):
    b, n = rows(d), p["n"]
    late = max(0, len(b) - 400)  # slow: only the last bars are checked
    return tuple(zip(*[_volume_at(b[i - n + 1:i + 1], p["bins"], p["area"]) if i >= max(n - 1, late) else (NAN,) * 3 for i in range(len(b))], strict=True))


def _yesterday(d, p):
    b, days = rows(d), {}
    for x in b:
        days.setdefault(x.timestamp.date(), []).append(x)
    keys = list(days)
    done = {k: _volume_at(days[a], p["bins"], p["area"]) for a, k in zip(keys, keys[1:], strict=False)}
    return tuple(zip(*[done.get(x.timestamp.date(), (NAN,) * 3) for x in b], strict=True))


def _amihud(d, p):
    b = rows(d)
    x = [NAN] + [ratio(100 * abs(y.close - a.close) / a.close, y.close * y.volume / 1e6) for a, y in zip(b, b[1:], strict=False)]
    return windows(x, p["n"], mean, p["n"])


def _kyle(d, p):
    b = rows(d)
    r = [0.0] + [1e4 * (y.close - a.close) / a.close for a, y in zip(b, b[1:], strict=False)]

    def one(w):
        x, y = [balance(k[0]) for k in w], [k[1] for k in w]
        xx = mean([a * a for a in x]) - mean(x) ** 2
        return ratio(mean([a * c for a, c in zip(x, y, strict=True)]) - mean(x) * mean(y), xx) * mean([k[0].volume for k in w])
    return windows(list(zip(b, r, strict=True)), p["n"], one, p["n"])


def _roll(d, p):
    b, n, out = rows(d), p["n"], []
    m = [y.close - a.close for a, y in zip(b, b[1:], strict=False)]
    for i in range(len(b)):
        if i < n + 1:
            out.append(NAN)
            continue
        a, z = m[i - n:i], m[i - n - 1:i - 1]
        cov = sum((x - mean(a)) * (y - mean(z)) for x, y in zip(a, z, strict=True)) / n
        out.append(200 * math.sqrt(-cov) / b[i].close if cov < 0 else 0)
    return out


def _corwin(d, p):
    b = rows(d)
    s = [NAN]
    for a, x in zip(b, b[1:], strict=False):
        beta = math.log(a.high / a.low) ** 2 + math.log(x.high / x.low) ** 2
        gamma = math.log(max(a.high, x.high) / min(a.low, x.low)) ** 2
        k = 3 - 2 ** 1.5
        alpha = (math.sqrt(2) - 1) * math.sqrt(beta) / k - math.sqrt(gamma / k)
        s.append(100 * max(0, 2 * math.tanh(alpha / 2)))
    return windows(s, p["n"], mean, p["n"])


def _rising(d, p):
    b = rows(d)
    x = [(0, 0)] + [(y.volume if y.close > a.close else 0, y.volume) for a, y in zip(b, b[1:], strict=False)]
    return windows(x, p["n"], lambda w: 100 * ratio(sum(k[0] for k in w), sum(k[1] for k in w)), p["n"])


FLOW = {
    "BOSCHOCH": _bos, "MSS": _mss, "SWINGTREND": _trend, "ORDERBLOCK": _ob, "BREAKER": lambda d, p: _ob(d, p, True), "FVGZONE": _fvg, "IFVG": _ifvg, "BPR": _bpr,
    "VOLIMBALANCE": _bodies, "DISPLACEMENT": _push, "SWEEP": _sweep, "TURTLESOUP": _soup, "EQHL": _eq, "LIQUIDITY": _pool, "PREMIUM": _premium, "OTE": _ote,
    "KILLZONE": _kill, "SILVERBULLET": lambda d, p: [{3: 1, 10: 2, 14: 3}.get(local(x).hour, 0) for x in rows(d)], "MIDNIGHT": _midnight, "ASIARANGE": _asia,
    "JUDAS": _judas, "NWOG": _gap(True), "NDOG": _gap(False),
    "DELTA": lambda d, p: [balance(x) for x in rows(d)], "CVD": _cvd, "CVDROLL": lambda d, p: windows([balance(x) for x in rows(d)], p["n"], sum),
    "DELTASHARE": lambda d, p: windows(rows(d), p["n"], lambda w: 100 * ratio(sum(balance(x) for x in w), sum(x.volume for x in w))),
    "DELTADIV": _div, "BVC": lambda d, p: [100 * x for x in _bvc(rows(d), p["n"])], "VPIN": _vpin, "ABSORPTION": _absorb, "EFFORT": _effort, "CLIMAX": _climax,
    "NODEMAND": _quiet, "WEISWAVE": _weis, "UPVOLUME": _rising, "TIMEVOLUME": _same_time, "VPROFILE": _profile, "DAYPROFILE": _yesterday, "AMIHUD": _amihud,
    "KYLE": _kyle, "ROLLSPREAD": _roll, "CORWIN": _corwin,
}
FLOW.update({k: by_day(FLOW[k]) for k in "CVD DAYPROFILE".split()})  # a Sunday evening goes with Monday
