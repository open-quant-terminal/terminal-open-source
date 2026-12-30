"""Second formula of the indicators in extra.py: plain loops over the bars, slow on purpose, sharing no code with the first version."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

NAN = float("nan")


def bars(d):
    return list(d.itertuples(index=False))


def monday(d):
    """The same bars, those of a Sunday evening dated Monday 00:00 when the market was closed since Friday: what the calendar of the second formulas reads."""
    when, last, late = [], None, False
    for t in d["timestamp"]:
        if t.weekday() != 6:
            late = False
        elif last is None or t.date() != last.date():
            late = last is not None and (t - last).total_seconds() > 86400
        when.append(t.normalize() + pd.Timedelta(days=1) if late else t)
        last = t
    return d.assign(timestamp=pd.DatetimeIndex(when))


def by_day(f):
    """The second formula f, read on these days."""
    return lambda d, p: f(monday(d), p)


def each(d, n, fn):
    """fn receives the last n bars, oldest first."""
    b, n = bars(d), int(n)
    return [fn(b[i - n + 1:i + 1]) if i >= n - 1 else NAN for i in range(len(b))]


def avg(x):
    return sum(x) / len(x)


def exp(x, n):
    out, last, seen = [], None, []
    for v in x:
        if v is None or math.isnan(v):
            out.append(NAN)
            continue
        if last is None:
            seen.append(v)
            last = avg(seen) if len(seen) == n else None
        else:
            last += 2 / (n + 1) * (v - last)
        out.append(NAN if last is None else last)
    return out


def ago(d, fn, unit="day"):
    """fn(open, high, low, close) of the previous day."""
    done, now, key, out = None, None, None, []
    for b in bars(d):
        k = b.timestamp.date() if unit == "day" else b.timestamp.isocalendar()[:2]
        if k != key:
            done, key, now = now, k, [b.open, b.high, b.low, b.close]
        now[1], now[2], now[3] = max(now[1], b.high), min(now[2], b.low), b.close
        out.append(fn(*done) if done else None)
    first = next((x for x in out if x is not None), None)
    if first is None:
        raise NotImplementedError("not enough days")
    size = len(first)
    return tuple([NAN if x is None else x[i] for x in out] for i in range(size))


def _classic(o, h, low, c):
    p = (h + low + c) / 3
    r1, s1 = 2 * p - low, 2 * p - h
    return p, r1, p + (r1 - s1), h + 2 * (p - low), s1, p - (r1 - s1), low - 2 * (h - p)


def _fib(o, h, low, c):
    p = (h + low + c) / 3
    return (p, *(p + k * (h - low) for k in (.382, .618, 1, -.382, -.618, -1)))


def _demark(o, h, low, c):
    x = h + low + 2 * c if c == o else (2 * h + low + c if c > o else h + 2 * low + c)
    return x / 4, x / 2 - low, x / 2 - h


def _weighted(d, same):
    key, pv, v, out = None, 0.0, 0.0, []
    for b in bars(d):
        if same(b.timestamp) != key:
            key, pv, v = same(b.timestamp), 0.0, 0.0
        pv, v = pv + (b.high + b.low + b.close) / 3 * b.volume, v + b.volume
        out.append(pv / v if v else NAN)
    return out


def _twap(d):
    key, seen, out = None, [], []
    for b in bars(d):
        if b.timestamp.date() != key:
            key, seen = b.timestamp.date(), []
        seen.append((b.open + b.high + b.low + b.close) / 4)
        out.append(avg(seen))
    return out


def _spearman(w):
    x = pd.Series([b.close for b in w]).rank()
    return 100 * np.corrcoef(x, np.arange(len(w)))[0, 1]


def _streak(d):
    out, last, run = [], None, 0
    for b in bars(d):
        way = 0 if last is None else (b.close > last) - (b.close < last)
        run = run + way if way and run * way >= 0 else way
        last = b.close
        out.append(run)
    return out


def _setup(d):
    c, up, dn = [b.close for b in bars(d)], [0], [0]
    for i in range(1, len(c)):
        up.append(up[-1] + 1 if i >= 4 and c[i] < c[i - 4] else 0)
        dn.append(dn[-1] + 1 if i >= 4 and c[i] > c[i - 4] else 0)
    return up, dn


def _fvg(d):
    b = bars(d)
    return [0 if i < 2 else 1 if b[i].low > b[i - 2].high else -1 if b[i].high < b[i - 2].low else 0 for i in range(len(b))]


def _swing(d, n):
    b, hi, lo, out = bars(d), NAN, NAN, ([], [])
    for i in range(len(b)):
        if i >= 2 * n:
            w = b[i - 2 * n:i + 1]
            if w[n].high == max(x.high for x in w):
                hi = w[n].high
            if w[n].low == min(x.low for x in w):
                lo = w[n].low
        out[0].append(hi)
        out[1].append(lo)
    return out


def _structure(d, n):
    a, b = _swing(d, n)
    s, out = 0, []
    for c, x, y in zip(d.close, a, b, strict=True):
        s = 1 if c > x else -1 if c < y else s
        out.append(s)
    return out


def _regression(d, n, k):
    def f(w):
        t = np.arange(len(w))
        y = np.array([b.close for b in w])
        line = np.polyval(np.polyfit(t, y, 1), t)
        return line[-1], np.sqrt(((y - line) ** 2).mean())
    r = [x if isinstance(x, tuple) else (NAN, NAN) for x in each(d, n, f)]
    return [m + k * s for m, s in r], [m for m, _ in r], [m - k * s for m, s in r]


def _ssl(d, n):
    side, out = 0, ([], [], [])
    for c, h, low in zip(d.close, each(d, n, lambda w: avg([b.high for b in w])), each(d, n, lambda w: avg([b.low for b in w])), strict=True):
        side = 1 if c - h > 1e-9 * abs(h) else -1 if low - c > 1e-9 * abs(low) else side
        for x, v in zip(out, (low if side < 0 else h, h if side < 0 else low, side), strict=True):
            x.append(v)
    return out


def _yang(w):
    o, h, low, c = (np.array([getattr(b, k) for b in w[1:]]) for k in ("open", "high", "low", "close"))
    before = np.array([b.close for b in w[:-1]])
    n = len(o)
    k = .34 / (1.34 + (n + 1) / (n - 1))
    rs = (np.log(h / c) * np.log(h / o) + np.log(low / c) * np.log(low / o)).mean()
    return 100 * math.sqrt(np.log(o / before).var(ddof=1) + k * np.log(c / o).var(ddof=1) + (1 - k) * rs)


def _tii(d, n):
    dev = [c - m for c, m in zip(d.close, each(d, n, lambda w: avg([b.close for b in w])), strict=True)]
    k, out = n // 2, []
    for i in range(len(dev)):
        w = dev[max(0, i - k + 1):i + 1]
        ok = len(w) == k and not any(math.isnan(x) for x in w)
        out.append(100 * sum(x for x in w if x > 0) / sum(abs(x) for x in w) if ok else NAN)
    return out


def _vigor(d, n):
    b = bars(d)

    def sym(i, f):
        return (f(b[i]) + 2 * f(b[i - 1]) + 2 * f(b[i - 2]) + f(b[i - 3])) / 6
    line = [sum(sym(j, lambda x: x.close - x.open) for j in range(i - n + 1, i + 1)) / sum(sym(j, lambda x: x.high - x.low) for j in range(i - n + 1, i + 1))
            if i >= n + 2 else NAN for i in range(len(b))]
    return line, [(line[i] + 2 * line[i - 1] + 2 * line[i - 2] + line[i - 3]) / 6 if i >= 3 else NAN for i in range(len(b))]


def _range(d):
    b = bars(d)
    return [NAN] + [max(x.high, p.close) - min(x.low, p.close) for p, x in zip(b[:-1], b[1:], strict=True)]


def _ut(d, n, k):
    tr, a, line, side, out = _range(d), NAN, NAN, 0, ([], [])
    seen = []
    for i, c in enumerate(d.close):
        if i:
            seen.append(tr[i])
            if len(seen) == n:
                a = avg(seen)
            elif len(seen) > n:
                a = (a * (n - 1) + tr[i]) / n
        if not math.isnan(a):
            if math.isnan(line):
                side, line = 1, c - k * a
            elif c > line:
                line, side = (max(line, c - k * a) if side == 1 else c - k * a), 1
            elif c < line:
                line, side = (min(line, c + k * a) if side == -1 else c + k * a), -1
        out[0].append(line)
        out[1].append(side)
    return out


def _smi(d, p):
    m = [NAN, *np.diff(d.close)]
    top, bottom = (exp(exp(x, p["long"]), p["short"]) for x in (m, [abs(v) for v in m]))
    line = [100 * a / b for a, b in zip(top, bottom, strict=True)]
    s = exp(line, p["signal"])
    return line, s, [a - b for a, b in zip(line, s, strict=True)]


def _walk(d, n):
    b, tr, out = bars(d), _range(d), ([], [])
    for i in range(len(b)):
        k = NAN if i < n else avg(tr[i - n + 1:i + 1]) * math.sqrt(n)
        out[0].append((b[i].high - b[i - n].low) / k if i >= n else NAN)
        out[1].append((b[i - n].high - b[i].low) / k if i >= n else NAN)
    return out


def _squeeze(d, p):
    n, tr, c = p["n"], _range(d), list(d.close)
    return [0 if i < n else int(p["bands"] * np.std(c[i - n + 1:i + 1]) < p["channel"] * avg(tr[i - n + 1:i + 1]) * (1 - 1e-9)) for i in range(len(c))]


def _vwma(w):
    return sum(b.close * b.volume for b in w) / sum(b.volume for b in w)


def _ny(t):
    x = t.tz_convert("America/New_York")
    return x.hour + x.minute / 60


def _woodie(o, h, low, c):
    p = (h + low + 2 * c) / 4
    return p, 2 * p - low, p + h - low, 2 * p - h, p - h + low


EXTRA = {
    "PIVOT": lambda d, p: ago(d, _classic), "PIVOTFIB": lambda d, p: ago(d, _fib), "DEMARK": lambda d, p: ago(d, _demark),
    "CAMARILLA": lambda d, p: ago(d, lambda o, h, low, c: tuple(c + (h - low) * 1.1 / k for k in (4, 2, -4, -2))),
    "WOODIE": lambda d, p: ago(d, _woodie),
    "PREVDAY": lambda d, p: ago(d, lambda o, h, low, c: (h, low, c)), "PREVWEEK": lambda d, p: ago(d, lambda o, h, low, c: (h, low, c), "week"),
    "WEEKVWAP": lambda d, p: _weighted(d, lambda t: t.isocalendar()[:2]), "MONTHVWAP": lambda d, p: _weighted(d, lambda t: (t.year, t.month)),
    "TWAP": lambda d, p: _twap(d), "SWING": lambda d, p: _swing(d, p["n"]), "STRUCTURE": lambda d, p: _structure(d, p["n"]),
    "RVWAP": lambda d, p: each(d, p["n"], lambda w: sum((b.high + b.low + b.close) / 3 * b.volume for b in w) / sum(b.volume for b in w)),
    "VOLOSC": lambda d, p: [100 * (a / b - 1) for a, b in zip(*(each(d, p[k], lambda w: avg([b.volume for b in w])) for k in ("fast", "slow")), strict=True)],
    "VOLUMEZ": lambda d, p: each(d, p["n"], lambda w: (w[-1].volume - avg([b.volume for b in w])) / np.std([b.volume for b in w], ddof=1)),
    "VWMACD": lambda d, p: _vwmacd(d, p), "SMIERGODIC": _smi, "VIGOR": lambda d, p: _vigor(d, p["n"]), "RCI": lambda d, p: each(d, p["n"], _spearman),
    "DISPARITY": lambda d, p: each(d, p["n"], lambda w: 100 * (w[-1].close / avg([b.close for b in w]) - 1)), "TII": lambda d, p: _tii(d, p["n"]),
    "RWI": lambda d, p: _walk(d, p["n"]), "SSL": lambda d, p: _ssl(d, p["n"]), "UTBOT": lambda d, p: _ut(d, p["n"], p["mult"]),
    "GMMA": lambda d, p: tuple(exp(d.close, n) for n in (3, 5, 8, 10, 12, 15, 30, 35, 40, 45, 50, 60)),
    "EHMA": lambda d, p: exp([2 * a - b for a, b in zip(exp(d.close, p["n"] // 2), exp(d.close, p["n"]), strict=True)], int(math.sqrt(p["n"]))),
    "SWMA": lambda d, p: each(d, p["n"], lambda w: sum(math.sin(math.pi * i / (len(w) + 1)) * b.close for i, b in enumerate(w, 1))
                              / sum(math.sin(math.pi * i / (len(w) + 1)) for i in range(1, len(w) + 1))),
    "GEOMEAN": lambda d, p: each(d, p["n"], lambda w: math.exp(avg([math.log(b.close) for b in w]))), "REGCHANNEL": lambda d, p: _regression(d, p["n"], p["mult"]),
    "SQUEEZE": _squeeze, "PARKINSON": lambda d, p: each(d, p["n"], lambda w: 100 * math.sqrt(avg([math.log(b.high / b.low) ** 2 for b in w]) / (4 * math.log(2)))),
    "GARMANKLASS": lambda d, p: each(d, p["n"], lambda w: 100 * math.sqrt(avg([math.log(b.high / b.low) ** 2 / 2 - (2 * math.log(2) - 1) * math.log(b.close / b.open) ** 2
                                                                              for b in w]))),
    "YANGZHANG": lambda d, p: each(d, p["n"] + 1, _yang),
    "WIDTH": lambda d, p: each(d, p["n"], lambda w: 100 * (max(b.high for b in w) - min(b.low for b in w)) / w[-1].close),
    "TDSETUP": lambda d, p: _setup(d), "STREAK": lambda d, p: _streak(d), "FVG": lambda d, p: _fvg(d),
    "NARROW": lambda d, p: [0 if x != x else x for x in each(d, p["n"], lambda w: int(w[-1].high - w[-1].low <= min(b.high - b.low for b in w)))],
    "INSIDE": lambda d, p: [0 if x != x else x for x in each(d, 2, lambda w: int(w[1].high < w[0].high and w[1].low > w[0].low))],
    "OUTSIDE": lambda d, p: [0 if x != x else x for x in each(d, 2, lambda w: int(w[1].high > w[0].high and w[1].low < w[0].low))],
    "GAP": lambda d, p: each(d, 2, lambda w: 100 * (w[1].open - w[0].close) / w[0].close), "MINUTE": lambda d, p: [t.hour * 60 + t.minute for t in d.timestamp],
    "NYHOUR": lambda d, p: [_ny(t) for t in d.timestamp], "MONTH": lambda d, p: [t.month for t in d.timestamp], "MONTHDAY": lambda d, p: [t.day for t in d.timestamp],
}


def _vwmacd(d, p):
    line = [a - b for a, b in zip(each(d, p["fast"], _vwma), each(d, p["slow"], _vwma), strict=True)]
    s = exp(line, p["signal"])
    return line, s, [a - b for a, b in zip(line, s, strict=True)]
