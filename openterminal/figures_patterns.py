"""Chart patterns, divergences and levels drawn from the candles that form them.

Each figure is rebuilt from the swings, windows and parameters the signal itself used, at the bar of the signal: `known` is that bar.
Points sit on real highs, lows or closes. The only exceptions are the ends of a line carried on, the bowl of a rounding bottom, and a target.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import concepts, extra
from .extra import col
from .indicators import CATALOG
from .packs import patterns_stats as stats
from .packs import vwap_orb as orb
from .shapes import box, path
from .smc import clock, ny, pivots

MOST = 3000


# ---------------------------------------------------------------- tools

def _keep(groups):
    """Shapes in order of their first bar. Beyond the limit, the oldest figures go whole."""
    out = []
    for g in reversed(groups):
        if len(out) + len(g) > MOST:
            break
        out += g
    return sorted(out, key=lambda z: z["a"] if z["kind"] == "box" else z["points"][0][0])


def _out(name, df, p):
    return tuple(np.asarray(x, "float64") for x in CATALOG[name].compute(df, **p))


def _n(p):
    return max(1, int(p["n"]))


def _signals(name, draw):
    """One figure for each bar where the indicator speaks. draw(df, p) gives a function of (bar, side) that returns its shapes."""
    def fn(df, p):
        side = _out(name, df, p)[0]
        one = draw(df, p)
        return _keep([one(int(i), int(side[i])) for i in np.flatnonzero(np.nan_to_num(side))[-MOST:]])
    return fn


def _level(a, i, price, side, text="", known=None):
    return path([(a, price), (i, price)], side, text, i if known is None else known, dash=True)


def _runs(new, m):
    """(first bar, last bar) of each run that starts where `new` is true."""
    k = np.flatnonzero(new)
    return zip(k.tolist(), [*(k[1:] - 1).tolist(), m - 1], strict=True) if len(k) else ()


# ---------------------------------------------------------------- patterns on the alternating swings

def _shape(name, draw, words):
    """draw(at, i, side, close, text, high): at(k) is the swing number k, 0 for the last one, high says that this last one is a high.
    words: text of a buying figure, of a selling one."""
    def make(df, p):
        q, x, t, _ = concepts._swings(df, _n(p))
        c = col(df, "close")
        return lambda i, s: draw(lambda k: (int(x[k, i]), float(q[k, i])), i, s, (i, c[i]), words[0 if s > 0 else 1], t[i] > 0)
    return _signals(name, make)


def _broken(count, level, names=(), neck=""):
    """The swings, then the close that breaks the level. `level`: numbers of the swings that give it, the furthest one in the direction of the signal wins."""
    def draw(at, i, s, close, text, high):
        a, price = max((at(k) for k in level), key=lambda z: s * z[1])
        return [path([at(k) for k in range(count - 1, -1, -1)] + [close], s, text, i, names=names), _level(a, i, price, s, neck)]
    return draw


def _along(a, b, i):
    """Price at bar i of the line through two points."""
    return b[1] + (b[1] - a[1]) / (b[0] - a[0]) * (i - b[0])


def _shoulders(at, i, s, close, text, high):
    neck = _along(at(3), at(1), i)
    return [path([*(at(k) for k in range(5, -1, -1)), close], s, text, i, names=("", "Épaule", "", "Tête", "", "Épaule", "")),
            path([at(3), at(1), (i, neck)], s, "Ligne de cou", i, dash=True)]


def _sides(at, high):
    """Two last highs and two last lows, oldest first."""
    a, b = (at(2), at(0)), (at(3), at(1))
    return (a, b) if high else (b, a)


def _between(flat=""):
    """The two edges, each from its first swing to the bar of the signal. flat: the edge that is horizontal."""
    def draw(at, i, s, close, text, high):
        top, bot = _sides(at, high)
        lines = []
        for edge, far in ((top, max), (bot, min)):
            level = flat == ("top" if far is max else "bottom")
            x = far(z[1] for z in edge) if level else None
            lines.append(path([(edge[0][0], x), (i, x)] if level else [*edge, (i, _along(*edge, i))], s, "" if lines else text, i))
        return lines
    return draw


def _corridor(at, i, s, close, text, high):
    top, bot = _sides(at, high)
    return [box(min(top[0][0], bot[0][0]), i, max(z[1] for z in top), min(z[1] for z in bot), s, text, i)]


def _harmonic(names=("X", "A", "B", "C", "D")):
    return lambda at, i, s, close, text, high: [path([at(k) for k in range(len(names) - 1, -1, -1)], s, text, i, fill=len(names) == 5, names=names)]


def _wolfe(at, i, s, close, text, high):
    one, three, four, five = at(4), at(2), at(1), at(0)
    return [path([at(k) for k in range(4, -1, -1)], s, text, i, names=("1", "2", "3", "4", "5")), path([one, three, (five[0], _along(one, three, five[0]))], s, "", i, dash=True),
            path([one, four, (i, _along(one, four, i))], s, "Objectif", i, dash=True)]


def _quasimodo(at, i, s, close, text, high):
    return [path([*(at(k) for k in range(3, -1, -1)), close], s, text, i, names=("Épaule", "", "Tête", "", "")), _level(at(3)[0], i, at(3)[1], s)]


# ---------------------------------------------------------------- patterns with their own rule

def _hooks(df, p):
    """The 1-2-3, the hook that follows it, then the level of the hook up to the close that goes beyond it."""
    n = _n(p)
    q, x, *_ = concepts._swings(df, n)
    h, low, c = col(df, "high", "low", "close")
    q0, side = stats._one_two_three(df, n)
    _, first, hook = stats._hook(c, side, q0[0], *pivots(df, n), n)

    def one(i, s):
        b, k = int(first[i]), int(hook[i])
        level = h[k] if s > 0 else low[k]
        return [path([*((x[j, b], q[j, b]) for j in (2, 1, 0)), (k, level)], s, "", i, names=("1", "2", "3", "Rh")), _level(k, i, level, s, "Crochet de Ross")]
    return one


def _rounding(df, p):
    """The curve fitted on the closes of the window."""
    n, c = max(6, int(p["n"])), col(df, "close")
    u = np.arange(n) - (n - 1) / 2
    seen = np.unique(np.linspace(0, n - 1, min(n, 13)).round().astype(int))

    def one(i, s):
        w = c[i - n + 1:i + 1]
        y = np.polyval(np.polyfit(u, w - w.mean(), 2), u[seen]) + w.mean()
        return [path(zip(i - n + 1 + seen, y, strict=True), s, "Creux arrondi" if s > 0 else "Sommet arrondi", i)]
    return one


def _pole(c, start, end, s, text, i):
    return path([(start, c[start]), (end, c[end])], s, text, i)


def _flag(df, p):
    h, low, c = col(df, "high", "low", "close")
    n, pause = int(p["n"]), max(2, int(p["pause"]))

    def one(i, s):
        a = i - pause + 1
        return [_pole(c, i - pause - n, i - pause, s, "", i), box(a, i, h[a:i].max(), low[a:i].min(), s, "Drapeau", i)]
    return one


def _pennant(df, p):
    """The pole, then the edges of the pause, through the extremes of its two halves."""
    h, low, c = col(df, "high", "low", "close")
    n, half = _n(p), max(2, int(p["pause"]) // 2)

    def one(i, s):
        a, b = i - 2 * half, i - half
        out = [_pole(c, a - 1 - n, a - 1, s, "Fanion", i)]
        for x, far in ((h, np.argmax), (low, np.argmin)):
            j, k = a + int(far(x[a:b])), b + int(far(x[b:i]))
            out.append(path([(j, x[j]), (k, x[k])], s, "", i))
        return out
    return one


def _island(df, p):
    h, low = col(df, "high", "low")
    start = stats._island(h, low, _n(p))[1]
    return lambda i, s: [box(start[i], i - 1, h[start[i]:i].max(), low[start[i]:i].min(), s, "Îlot", i)]


def _vee(df, p):
    """The extreme before the move, the tip, and the close that takes most of it back."""
    h, low, c = col(df, "high", "low", "close")
    n = _n(p)

    def one(i, s):
        far, near = (h, low) if s > 0 else (-low, -h)
        a = max(0, i - n)
        e = i - 1 - int(np.argmin(near[a:i][::-1]))
        b = max(0, e - n)
        k = b + int(np.argmax(far[b:e]))
        return [path([(k, abs(far[k])), (e, abs(near[e])), (i, c[i])], s, "Creux en V" if s > 0 else "Sommet en V", i)]
    return one


def _window(size, text, back=0, inner=False):
    """Box over the bars that form the range, up to the bar of the signal. size: how many bars before the signal it starts, or the parameter that says it."""
    def make(df, p):
        h, low = col(df, "high", "low")
        n = max(2, int(p[size])) if isinstance(size, str) else size

        def one(i, s):
            a, b = i - n, i if isinstance(size, str) else i - n + 1
            out = [box(a, i, h[a:b].max(), low[a:b].min(), s, text, i)]
            return [*out, _level(i - 2, i, h[i - 2] if s > 0 else low[i - 2], s)] if inner else out
        return one
    return make


def _retest(df, p):
    n = _n(p)
    h, low, c = col(df, "high", "low", "close")
    start = concepts._retest(h, low, c, *pivots(df, n), n, int(p["wait"]))[1]
    return lambda i, s: [path([(start[i], h[start[i]] if s > 0 else low[start[i]]), (i, h[start[i]] if s > 0 else low[start[i]])], s, "Retest", i)]


def _spring(df, p):
    h, low = col(df, "high", "low")
    n = int(p["n"])

    def one(i, s):
        x, far = (low, np.argmin) if s > 0 else (h, np.argmax)
        k = i - n + int(far(x[i - n:i]))
        return [_level(k, i, x[k], s, "Spring" if s > 0 else "Upthrust")]
    return one


# ---------------------------------------------------------------- swings of one kind

def _marks(df, n):
    """Swings of each kind, highs then lows: (bars where they are confirmed, prices)."""
    return [(np.flatnonzero(~np.isnan(x)), x[~np.isnan(x)]) for x in pivots(df, n)]


def _pair(marks, i):
    """The last two swings of one kind known at bar i: numbers in the list."""
    k = int(np.searchsorted(marks[0], i, side="right")) - 1
    return k - 1, k


def _divergence(text):
    def make(df, p):
        n = _n(p)
        highs, lows = _marks(df, n)

        def one(i, s):
            m = lows if s > 0 else highs
            return [path([(m[0][k] - n, m[1][k]) for k in _pair(m, i)], s, text, i)]
        return one
    return make


def _sweep_line(df, p):
    n = _n(p)
    highs, lows = _marks(df, n)

    def one(i, s):
        m = lows if s > 0 else highs
        a, b = ((m[0][k] - n, m[1][k]) for k in _pair(m, i))
        return [path([a, b, (i, _along(a, b, i))], s, "Sweep", i, dash=True)]
    return one


def trendlines(df, p):
    """From the first swing, through the second, until a new swing changes the line."""
    n, out = _n(p), []
    for (at, price), s in zip(_marks(df, n), (-1, 1), strict=True):
        for k in range(1, len(at)):
            if s * (price[k] - price[k - 1]) > 0:
                a, b = (at[k - 1] - n, price[k - 1]), (at[k] - n, price[k])
                end = at[k + 1] - 1 if k + 1 < len(at) else len(df) - 1
                out.append([path([a, b, (end, _along(a, b, end))] if end > b[0] else [a, b], s, "", at[k])])
    return _keep(sorted(out, key=lambda g: g[0]["known"]))


def swings(df, p):
    """From the candle of the swing until the next one of the same kind is confirmed."""
    n, out = _n(p), []
    for (at, price), s in zip(_marks(df, n), (-1, 1), strict=True):
        for k, end in enumerate([*(at[1:] - 1).tolist(), len(df) - 1][:len(at)]):
            out.append([path([(at[k] - n, price[k]), (end, price[k])], s, "", at[k])])
    return _keep(sorted(out, key=lambda g: g[0]["known"]))


def shelves(df, p):
    """From the swing that gives the price, as long as the level comes back on the chart."""
    n, out = _n(p), []
    pool = sorted((int(i), float(v)) for at, price in _marks(df, n) for i, v in zip(at, price, strict=True))
    for x, s in zip(_out("SRLEVEL", df, p), (-1, 1), strict=True):
        origin, seen, j = {}, {}, 0
        new = ~np.isnan(x) & (x != np.r_[np.nan, x[:-1]])
        last = np.flatnonzero(~np.isnan(x) & (x != np.r_[x[1:], np.nan]))
        for i, end in zip(np.flatnonzero(new).tolist(), last.tolist(), strict=True):
            while j < len(pool) and pool[j][0] <= i:
                origin[pool[j][1]] = pool[j][0] - n
                j += 1
            a = origin[x[i]]
            seen[a] = (seen[a][0] if a in seen else i, end, x[i])
        out += [[path([(a, v), (end, v)], s, "", known)] for a, (known, end, v) in seen.items()]
    return _keep(sorted(out, key=lambda g: g[0]["known"]))


def _leg(levels, back):
    """The leg, then the levels measured on it, from its end until a new swing changes it."""
    def fn(df, p):
        q, x, t, e = concepts._swings(df, _n(p))
        out = []
        for i, end in _runs((np.diff(e, prepend=0) > 0) & ~np.isnan(q[1]), len(df)):
            a, b, s = (int(x[1, i]), q[1, i]), (int(x[0, i]), q[0, i]), t[i]
            out.append([path([a, b], s, "", i, dash=True)] + [path([(b[0], v), (end, v)], s, text, i) for f, text in levels
                                                               for v in [b[1] + f * (a[1] - b[1]) if back else a[1] + f * (b[1] - a[1])]])
        return _keep(out)
    return fn


def measured(df, p):
    """The push, the pause, and the same push carried on from its end."""
    q, x, t, e = concepts._swings(df, _n(p))
    out = []
    for i, end in _runs((np.diff(e, prepend=0) > 0) & ~np.isnan(q[2]), len(df)):
        three = [(int(x[k, i]), q[k, i]) for k in (2, 1, 0)]
        out.append([path(three, -t[i], "", i, names=("A", "B", "C")), _level(three[2][0], end, q[0, i] + q[1, i] - q[2, i], -t[i], "Objectif", i)])
    return _keep(out)


def zigzag(df, p):
    """Leg by leg, each one known when the price has turned back far enough."""
    value, trend, at = _out("ZIGZAG", df, p)
    turn = np.flatnonzero((trend[1:] != trend[:-1]) & (trend[:-1] != 0)) + 1
    ends = [(int(at[i - 1]), value[i - 1], int(i)) for i in turn]
    return _keep([[path([a[:2], b[:2]], 1 if b[1] > a[1] else -1, "", b[2])] for a, b in zip(ends, ends[1:], strict=False)])


# ---------------------------------------------------------------- boxes

def darvas(df, p):
    """From the candle of the top to the close that leaves the box."""
    h, low, c = col(df, "high", "low", "close")
    top, bot, at = orb._darvas(h, low, c, _n(p))
    out = []
    for i, end in _runs((at >= 0) & (at != np.r_[-1, at[:-1]]), len(df)):
        gone = (c[i + 1:end + 1] > top[i]) | (c[i + 1:end + 1] < bot[i])
        out.append([box(at[i], i + 1 + int(gone.argmax()) if gone.any() else None, top[i], bot[i], 0, "Darvas", i)])
    return _keep(out)


def mothers(df, p):
    """Only the bars that really hold the next one, until a bar goes out."""
    h, low = col(df, "high", "low")
    count = stats._mother(h, low)[2]
    return _keep([[box(a, b + 1 if b + 1 < len(df) else None, h[a], low[a], 0, "Bougie mère", a + 1)] for a, b in _runs(count == 0, len(df)) if b > a])


def busiest(df, p):
    h, low, v = col(df, "high", "low", "volume")
    at = concepts._busiest(v, int(p["n"]))
    return _keep([[box(at[i], end + 1 if end + 1 < len(df) else None, h[at[i]], low[at[i]], 0, "Volume", i)] for i, end in _runs(at != np.r_[-1, at[:-1]], len(df)) if at[i] >= 0])


# ---------------------------------------------------------------- ranges formed during a window

def _spans(inside, key):
    """First and last bar of each window."""
    i = np.flatnonzero(inside)
    if not len(i):
        return i, i
    new = np.r_[True, (np.diff(key[i]) != 0) | (np.diff(i) > 1)]
    return i[new], i[np.r_[new[1:], True]]


def _range(name, bars, text):
    """The box over the bars that made the range, then its high and low as long as the indicator shows them. bars(df, p): (bar inside, number of its window)."""
    def fn(df, p):
        inside, key = bars(df, p)
        a, b = _spans(np.asarray(inside, bool), np.asarray(key))
        if not len(a):
            return []
        h, low = col(df, "high", "low")
        top, bot = _out(name, df, p)[:2]
        same = np.r_[False, ((top[1:] == top[:-1]) & (bot[1:] == bot[:-1]))]
        change, m, groups = np.append(np.flatnonzero(~same), len(df)), len(df), []
        for j in range(max(0, len(a) - MOST), len(a)):
            i, k = int(a[j]), int(b[j])
            hi, lo = h[i:k + 1].max(), low[i:k + 1].min()
            known = next((x for x in (k, k + 1) if x < m and top[x] == hi and bot[x] == lo), None)
            if known is None:  # the indicator never shows it: a market that closes, or a window still open
                continue
            end = min(int(change[np.searchsorted(change, known, side="right")]) - 1, int(b[j + 1]) if j + 1 < len(b) else m)
            shapes = [box(i, k, hi, lo, 0, text, known)]
            if end > k:
                shapes += [path([(k, v), (end, v)], 0, "", known, dash=True) for v in (hi, lo)]
            groups.append(shapes)
        return _keep(groups)
    return fn


def _hours(start, end):
    return lambda df, p: ((clock(df) >= start) & (clock(df) < end), concepts._number(ny(df).dt.floor("D")))


def _monday(df, p):
    return df["timestamp"].dt.day_of_week == 0, concepts._number(extra.trading_day(df))


def _rank(day):
    return np.cumsum((day != day.shift()).to_numpy())


def _session(df, p):
    inside, day = extra._session_bars(df, p["start"], p["end"])
    return inside, _rank(day)


def _first_minutes(df, p):
    m, start = extra._minutes(df), p["start"] * 60
    return (m >= start) & (m < start + max(p["minutes"], df["timestamp"].diff().median() / pd.Timedelta(minutes=1))), _rank(extra.period(df, "day"))


def _opening(place, minutes=None):
    def bars(df, p):
        _, _, k, inside, *_ = orb.opening(df, place, p["minutes"] if minutes is None else minutes)
        return inside, k
    return bars


def _finished(place):
    def bars(df, p):
        _, _, inside, k = orb.sessions(df, place)
        return inside, k
    return bars


def _week_one(df, p):
    y, mo, d = orb.parts(orb.local(df))
    return d <= 7, y * 12 + mo


# ---------------------------------------------------------------- signals on such a range

def _edge(place, text, minutes=None, against=False):
    """The range, and the edge concerned from the candle that made it to the signal. against: the signal goes against the break."""
    def make(df, p):
        h, low = col(df, "high", "low")
        hi, lo, k, inside, *_ = orb.opening(df, place, p["minutes"] if minutes is None else minutes)
        a, b = _spans(inside, k)
        group = k[a]

        def one(i, s):
            j = int(np.searchsorted(group, k[i]))
            first, last, up = int(a[j]), int(b[j]), (s > 0) != against
            x, level = (h, hi[i]) if up else (low, lo[i])
            return [box(first, last, hi[i], lo[i], 0, text, i), _level(last - int(np.argmax(x[first:last + 1][::-1] == level)), i, level, s)]
        return one
    return make


def _before(unit, high, low_):
    """High or low of the period before, from the candle that made it to the one that sweeps it."""
    def make(df, p):
        h, low = col(df, "high", "low")
        k = orb.rank(orb.period(df, unit))
        start = np.flatnonzero(np.r_[True, np.diff(k) != 0])

        def one(i, s):
            a, b = start[k[i] - 1], start[k[i]]
            j = a + int(np.argmin(low[a:b]) if s > 0 else np.argmax(h[a:b]))
            return [_level(j, i, low[j] if s > 0 else h[j], s, low_ if s > 0 else high)]
        return one
    return make


# ---------------------------------------------------------------- catalogue

NECK = "Ligne de cou"
XABCD = {"GARTLEY": "Gartley", "BAT": "Bat", "BUTTERFLY": "Papillon", "CRAB": "Crabe", "DEEPCRAB": "Deep Crab", "CYPHER": "Cypher", "FIVEZERO": "5-0"}
_CASH, _TOKYO, _LONDON = orb.CASH, orb.TOKYO, orb.LONDON
_RANGES = {
    "OPENRANGE": (_first_minutes, "Ouverture"), "SESSION": (_session, "Session"), "MONDAYRANGE": (_monday, "Lundi"), "LONDONRANGE": (_hours(2, 5), "Londres"),
    "NYRANGE": (_hours(9.5, 16), "New York"), "ORBNY": (_opening(_CASH), "ORB"), "ORBLONDON": (_opening(_LONDON), "ORB"), "ORBFRANKFURT": (_opening(orb.FRANKFURT), "ORB"),
    "ORBASIA": (_opening(orb.ASIA), "ORB"), "ORBGLOBEX": (_opening(orb.GLOBEX), "ORB"), "IB": (_opening(_CASH, 60), "IB"), "TOKYORANGE": (_finished(_TOKYO), "Tokyo"),
    "PREMARKET": (_finished((orb.NY, 240, 330)), "Pré-marché"), "OVERNIGHT": (_finished((orb.NY, 1080, 930)), "Nuit"), "CBDR": (_finished((orb.NY, 840, 360)), "CBDR"),
    "LONDONDAY": (_finished(_LONDON), "Londres"), "MONTHFIRSTWEEK": (_week_one, "1re semaine"),
}
_SHAPES = {
    "DOUBLE": (_broken(4, (1,), neck=NECK), "Double creux", "Double sommet"), "TRIPLETOP": (_broken(6, (1, 3), neck=NECK), "Triple creux", "Triple sommet"),
    "HEADSHOULDERS": (_shoulders, "ETE inversée", "ETE"), "QUASIMODO": (_quasimodo, "Quasimodo", "Quasimodo"),
    "TRIANGLE": (_between(), "Triangle", "Triangle"), "ASCTRIANGLE": (_between("top"), "Triangle ascendant", "Triangle ascendant"),
    "DESCTRIANGLE": (_between("bottom"), "Triangle descendant", "Triangle descendant"), "WEDGE": (_between(), "Biseau descendant", "Biseau ascendant"),
    "CHANNELBREAK": (_between(), "Canal baissier", "Canal haussier"), "BROADENING": (_between(), "Élargissement", "Élargissement"), "RECTANGLE": (_corridor, "Rectangle", "Rectangle"),
    "CUPHANDLE": (_broken(4, (1, 3), ("Bord", "Fond", "Bord", "Anse", "")), "Tasse et anse", "Tasse inversée"),
    "ABCD": (_harmonic(("A", "B", "C", "D")), "AB=CD", "AB=CD"), "THREEDRIVES": (_harmonic(("", "1", "A", "2", "B", "3")), "Three Drives", "Three Drives"),
    "SHARK": (_harmonic(("0", "X", "A", "B", "C")), "Shark", "Shark"), **{k: (_harmonic(), v, v) for k, v in XABCD.items()}, "WOLFE": (_wolfe, "Vague de Wolfe", "Vague de Wolfe"),
    "REVERSAL123": (_broken(4, (1,), ("", "1", "2", "3", "")), "1-2-3", "1-2-3"), "DEADCAT": (_broken(3, (1,)), "Rebond du chat mort", "Rebond du chat mort"),
    "THREEPUSH": (_broken(5, (1,), ("1", "", "2", "", "3", "")), "Trois poussées", "Trois poussées"), "VCP": (_broken(6, (1,)), "VCP", "VCP"),
    "TWOLEGS": (_broken(5, (1,), ("", "", "1", "", "2", "")), "Repli en deux jambes", "Repli en deux jambes"),
}
_SIGNALS = {
    "ROSSHOOK": _hooks, "ROUNDING": _rounding, "FLAG": _flag, "PENNANT": _pennant, "ISLAND": _island, "VREVERSAL": _vee, "BREAKRETEST": _retest, "LINESWEEP": _sweep_line, "SPRING": _spring,
    "BASEBREAK": _window("n", "Base"), "INSIDEBREAK": _window(2, "Bougie mère"), "FAKEY": _window(2, "Bougie mère"), "DOUBLEINSIDE": _window(3, "Bougie mère", inner=True),
    "OUTSIDEBREAK": _window(1, "Bougie avalée"),
    "RSIDIV": _divergence("Div. RSI"), "HIDDENDIV": _divergence("Div. cachée"), "MACDDIV": _divergence("Div. MACD"), "STOCHDIV": _divergence("Div. stoch."),
    "OBVDIV": _divergence("Div. OBV"), "MFIDIV": _divergence("Div. MFI"),
    "ORBBREAK": _edge(_CASH, "ORB"), "ORBVOLUME": _edge(_CASH, "ORB"), "ORBRETEST": _edge(_CASH, "ORB"), "ORBFAIL": _edge(_CASH, "ORB", against=True),
    "LONDONBREAK": _edge((orb.LON, 0, 720), "Nuit", 480), "PREVDAYSWEEP": _before("day", "PDH", "PDL"), "PREVWEEKSWEEP": _before("week", "PWH", "PWL"),
}
PATTERNS = {
    **{k: _shape(k, draw, words) for k, (draw, *words) in _SHAPES.items()}, **{k: _signals(k, v) for k, v in _SIGNALS.items()}, **{k: _range(k, *v) for k, v in _RANGES.items()},
    "TRENDLINE": trendlines, "SWING": swings, "SRLEVEL": shelves, "FIBO": _leg(((.382, "38.2%"), (.5, "50%"), (.618, "61.8%")), True),
    "FIBOTARGET": _leg(((1.272, "127.2%"), (1.618, "161.8%")), False), "MEASUREDMOVE": measured, "ZIGZAG": zigzag, "DARVAS": darvas, "MOTHERBAR": mothers, "VOLUMEBAR": busiest,
}

ENGLISH: dict[str, str] = {
    "Ligne de cou": "Neckline", "Épaule": "Shoulder", "Tête": "Head", "Objectif": "Target", "Bord": "Rim", "Fond": "Bottom", "Anse": "Handle",
    "Double creux": "Double bottom", "Double sommet": "Double top", "Triple creux": "Triple bottom", "Triple sommet": "Triple top", "ETE inversée": "Inverse H&S", "ETE": "H&S",
    "Triangle ascendant": "Ascending triangle", "Triangle descendant": "Descending triangle", "Biseau descendant": "Falling wedge", "Biseau ascendant": "Rising wedge",
    "Canal baissier": "Falling channel", "Canal haussier": "Rising channel", "Élargissement": "Broadening", "Tasse et anse": "Cup and handle", "Tasse inversée": "Inverted cup",
    "Creux arrondi": "Rounding bottom", "Sommet arrondi": "Rounding top", "Papillon": "Butterfly", "Crabe": "Crab", "Vague de Wolfe": "Wolfe wave", "Crochet de Ross": "Ross hook",
    "Trois poussées": "Three pushes", "Repli en deux jambes": "Two-legged pullback", "Rebond du chat mort": "Dead cat bounce", "Drapeau": "Flag", "Fanion": "Pennant", "Îlot": "Island",
    "Creux en V": "V bottom", "Sommet en V": "V top", "Bougie mère": "Mother bar", "Bougie avalée": "Engulfed bar",
    "Div. cachée": "Hidden div.", "Ouverture": "Opening", "Lundi": "Monday", "Londres": "London", "Pré-marché": "Pre-market", "Nuit": "Overnight", "1re semaine": "First week",
}
