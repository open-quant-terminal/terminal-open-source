"""Smart money concepts drawn as they are taught: a zone starts at its candle of origin and stops when price cancels it, a break is a line from the broken swing to the candle that breaks it.

Same rules and same parameters as smc.py: the zone read by a strategy at a bar is always the latest one still alive here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

from . import smc
from .extra import atr, col
from .shapes import box, path

MOST = 3000


def _ends(c, h, low, zones, rule):
    """First bar that cancels each zone (side, origin, known, top, bottom), None when it still holds. rule: close beyond the far edge, or a wick that fills it."""
    out, m = [], len(c)
    for s, _, k, top, bottom in zones:
        if rule == "close":
            test = (lambda a, b, z=bottom: c[a:b] < z) if s > 0 else (lambda a, b, z=top: c[a:b] > z)
        else:
            test = (lambda a, b, z=bottom: low[a:b] <= z) if s > 0 else (lambda a, b, z=top: h[a:b] >= z)
        i, size, end = k + 1, 64, None
        while i < m:
            hit = test(i, min(m, i + size))
            if hit.any():
                end = i + int(hit.argmax())
                break
            i, size = i + size, size * 4
        out.append(end)
    return out


def _drawn(df, zones, text, rule="close"):
    zones = zones[-MOST:]
    c, h, low = col(df, "close", "high", "low")
    return [box(a, end, top, bottom, s, text, k) for (s, a, k, top, bottom), end in zip(zones, _ends(c, h, low, zones, rule), strict=True)]


def _blocks(df, n):
    s, j = smc.origins(df, n)
    h, low = col(df, "high", "low")
    return [(int(s[i]), int(j[i]), int(i), h[j[i]], low[j[i]]) for i in np.flatnonzero(j >= 0)]


def order_blocks(df, p):
    return _drawn(df, _blocks(df, p["n"]), "OB")


def breakers(df, p):
    """The rule follows one block per side: a block is watched until a newer one replaces it."""
    zones, h, low, c = _blocks(df, p["n"]), *col(df, "high", "low", "close")
    out = []
    for z, end in zip(zones, _ends(c, h, low, zones, "close"), strict=True):
        later = next((y[2] for y in zones[zones.index(z) + 1:] if y[0] == z[0]), None) if end is not None else None
        if end is not None and (later is None or later >= end):
            out.append((-z[0], z[1], end, z[3], z[4]))
    return _drawn(df, sorted(out, key=lambda z: z[2]), "Breaker")


def _born(values, origin):
    """Zones read back from the outputs of an indicator: a new pair of prices is a new zone. origin(i, side) gives the candle where it starts."""
    out = []
    for s, a, b in ((1, 0, 1), (-1, 2, 3)):
        top, bot = np.asarray(values[a], float), np.asarray(values[b], float)
        new = ~np.isnan(top) & ((top != np.r_[np.nan, top[:-1]]) | (bot != np.r_[np.nan, bot[:-1]]))
        out += [(s, int(origin(i, s, top[i], bot[i])), int(i), top[i], bot[i]) for i in np.flatnonzero(new)]
    return sorted(out, key=lambda z: z[2])


def _candle(df, back=2000):
    """The candle whose whole range is the zone."""
    h, low = col(df, "high", "low")

    def find(i, s, top, bottom):
        a = max(0, i - back)
        hit = np.flatnonzero((h[a:i + 1] == top) & (low[a:i + 1] == bottom))
        return a + hit[-1] if len(hit) else i
    return find


def _same(name, text, origin, rule="close"):
    def fn(df, p):
        from .indicators import CATALOG
        return _drawn(df, _born(CATALOG[name].compute(df, **p), origin(df) if callable(origin) else lambda i, *_: max(0, i - origin)), text, rule)
    return fn


def _runs(name, text, origin=0, side=None):
    """A zone that lasts as long as the indicator shows it."""
    def fn(df, p):
        from .indicators import CATALOG
        v = [np.asarray(x, float) for x in CATALOG[name].compute(df, **p)]
        top, bot, on = v[0], v[1], ~np.isnan(v[0]) & ~np.isnan(v[1]) & (v[0] != v[1])
        new = on & ((top != np.r_[np.nan, top[:-1]]) | (bot != np.r_[np.nan, bot[:-1]]))
        change = np.flatnonzero(new | (~on & np.r_[False, on[:-1]]))
        out = []
        for i, end in zip(change, [*change, None][1:], strict=False):
            if on[i]:
                out.append(box(max(0, i - origin), end, top[i], bot[i], v[side][i] if side is not None else 0, text, i))
        return out[-MOST:]
    return fn


def gaps(df, p):
    c, h, low = col(df, "close", "high", "low")
    least = np.nan_to_num(p["size"] * atr(df, 14))
    up = np.r_[False, False, low[2:] - h[:-2] > least[2:]]
    dn = np.r_[False, False, low[:-2] - h[2:] > least[2:]]
    zones = [(1, i - 1, i, low[i], h[i - 2]) if up[i] else (-1, i - 1, i, low[i - 2], h[i]) for i in np.flatnonzero(up | dn)]
    return zones, (c, h, low)


def open_gaps(df, p):
    return _drawn(df, gaps(df, p)[0], "FVG", "wick")


def inversions(df, p):
    """Like the rule: only the latest gap of each side can turn."""
    zones, (c, h, low) = gaps(df, p)
    ends, out, later = _ends(c, h, low, zones, "close"), [], {1: None, -1: None}
    for z, end in zip(reversed(zones), reversed(ends), strict=True):
        if end is not None and (later[z[0]] is None or later[z[0]] >= end):
            out.append((-z[0], z[1], end, z[3], z[4]))
        later[z[0]] = z[2]
    return _drawn(df, sorted(out, key=lambda z: z[2]), "iFVG")


def _swings(df, n):
    """(bar, price, bar where it is confirmed) of the swing highs and lows."""
    n = max(1, int(n))
    return tuple([(int(i) - n, x[i], int(i)) for i in np.flatnonzero(~np.isnan(x))] for x in smc.pivots(df, n))


def _broken(df, n, keep, name):
    n = max(1, int(n))
    c, h, low = col(df, "close", "high", "low")
    top, bot = smc.pivots(df, n)
    start = smc._starts(c, top, bot, n)
    out = []
    for i in np.flatnonzero(start >= 0):
        s = keep[i]
        if s:
            a = start[i]
            out.append(path([(a, h[a] if s > 0 else low[a]), (i, h[a] if s > 0 else low[a])], s, name(i), i))
    return out[-MOST:]


def structure(df, p):
    bos, choch, _ = smc.bos_choch(df, p["n"])
    return _broken(df, p["n"], bos + choch, lambda i: "CHoCH" if choch[i] else "BOS")


def shifts(df, p):
    side = smc.shift(df, p["n"], p["mult"])[0]
    return _broken(df, p["n"], side, lambda i: "MSS")


def _taken(df, n, keep, text):
    """A swing pierced by a wick, then closed back: a line from the swing to the bar that takes it."""
    h, low = col(df, "high", "low")
    hs, ls = _swings(df, n)
    out = []
    for swings, x, s in ((hs, h, -1), (ls, -low, 1)):
        at = np.array([k for _, _, k in swings], np.int64)
        for i in np.flatnonzero(keep == s):
            j = int(np.searchsorted(at, i, side="right")) - 1
            if j >= 0 and x[i] > (swings[j][1] if s < 0 else -swings[j][1]):
                out.append(path([(swings[j][0], swings[j][1]), (i, swings[j][1])], s, text, i, dash=True))
    return sorted(out, key=lambda f: f["known"])[-MOST:]


def sweeps(df, p):
    return _taken(df, p["n"], smc.sweep(df, p["n"])[0], "Sweep")


def inducements(df, p):
    from .indicators import CATALOG
    return _taken(df, p["small"], CATALOG["INDUCEMENT"].compute(df, **p)[0], "IDM")


def soups(df, p):
    side, n = smc.turtle_soup(df, p["n"])[0], int(p["n"])
    h, low = col(df, "high", "low")
    out = []
    for i in np.flatnonzero(side):
        a, s = i - n, side[i]
        k = a + int(np.argmax(h[a:i]) if s < 0 else np.argmin(low[a:i]))
        x = h[k] if s < 0 else low[k]
        out.append(path([(k, x), (i, x)], s, "Turtle Soup", i, dash=True))
    return out[-MOST:]


def equals(df, p):
    """The two swings that match are joined, then the level goes on until price takes it."""
    h, low = col(df, "high", "low")
    near, out = p["tol"] * atr(df, 14), []
    for swings, x, s, text in ((_swings(df, p["n"])[0], h, -1, "EQH"), (_swings(df, p["n"])[1], -low, 1, "EQL")):
        for (a, pa, _), (b, pb, k) in zip(swings, swings[1:], strict=False):
            if abs(pa - pb) <= near[k]:
                level = max(pa, pb) if s < 0 else min(pa, pb)
                hit = np.flatnonzero(x[k + 1:] > (level if s < 0 else -level))
                out.append(path([(a, pa), (b, pb)], s, text, k))
                out.append(path([(b, level), (k + 1 + int(hit[0]) if len(hit) else len(h) - 1, level)], s, "", k, dash=True))
    return sorted(out, key=lambda f: f["points"][0][0])[-MOST:]


def pools(df, p):
    """Every swing keeps its liquidity until a wick goes beyond it. A swing already taken when it is confirmed never counts."""
    h, low = col(df, "high", "low")
    out = []
    for swings, x, s, text in ((_swings(df, p["n"])[0], h, -1, "BSL"), (_swings(df, p["n"])[1], -low, 1, "SSL")):
        for a, price, k in swings[-MOST:]:
            hit = np.flatnonzero(x[k + 1:] > (price if s < 0 else -price))
            out.append(path([(a, price), (k + 1 + int(hit[0]) if len(hit) else len(h) - 1, price)], s, text, k, dash=bool(len(hit))))
    return sorted(out, key=lambda f: f["points"][0][0])[-MOST:]


def entries(df, p):
    """The leg, then its 62% to 79% retracement, until the next swing."""
    top, bottom, side = smc.entry_zone(df, p["n"])
    hs, ls = _swings(df, p["n"])
    new = np.flatnonzero(~np.isnan(top) & ((top != np.r_[np.nan, top[:-1]]) | (bottom != np.r_[np.nan, bottom[:-1]])))
    ha, la, out = np.array([k for *_, k in hs]), np.array([k for *_, k in ls]), []
    for i, end in zip(new, [*new, None][1:], strict=False):
        a, b = hs[np.searchsorted(ha, i, side="right") - 1], ls[np.searchsorted(la, i, side="right") - 1]
        first, last = sorted((a, b))
        s = side[i]
        out += [path([first[:2], last[:2]], s, "", i, dash=True), box(last[0], end, top[i], bottom[i], s, "OTE", i)]
    return out[-MOST:]


def sessions(first, last, text):
    """The box of the session itself, on the bars that made it, then its two edges until the next one."""
    def fn(df, p):
        if len(df) > 1 and df["timestamp"].diff().median() > pd.Timedelta(hours=4):
            return []
        x, h, low = smc.clock(df), *col(df, "high", "low")
        day = smc.ny(df).dt.floor("D").to_numpy()
        inside = (x >= first) & (x < last)
        start = np.flatnonzero(inside & ~(np.r_[False, inside[:-1]] & np.r_[False, day[1:] == day[:-1]]))
        out = []
        for a, after in zip(start, [*start[1:], len(x)], strict=True):
            b = a
            while b + 1 < len(x) and inside[b + 1] and day[b + 1] == day[a]:
                b += 1
            top, bottom = h[a:b + 1].max(), low[a:b + 1].min()
            out.append(box(a, b, top, bottom, 0, text, b))
            if after - 1 > b:
                out += [path([(b, v), (after - 1, v)], 0, "", b, dash=True) for v in (top, bottom)]
        return out[-MOST:]
    return fn


def raids(df, p):
    """Judas swing: the edge of the Asian range that is crossed, from the candle that made it."""
    side, (top, bottom), h, low = smc.judas(df)[0], smc.asian_range(df), *col(df, "high", "low")
    out = []
    for i in np.flatnonzero(side):
        x, row = (bottom[i], low) if side[i] > 0 else (top[i], h)
        a = max(0, i - 2000)
        k = np.flatnonzero(row[a:i] == x)
        out.append(path([(a + int(k[-1]) if len(k) else i, x), (i, x)], side[i], "Judas", i, dash=True))
    return out[-MOST:]


@njit(cache=True)
def _run_opens(o, c):
    """Same rule as concepts._delivery, keeping the bar whose open is crossed."""
    out, run, down, up = np.full(len(c), -1, np.int64), 0, -1, -1
    for i in range(len(c)):
        if c[i] < o[i] and run >= 0:
            run, down = -1, i
        elif c[i] > o[i] and run <= 0:
            run, up = 1, i
        if down >= 0 and c[i] > o[down]:
            out[i], down = down, -1
        elif up >= 0 and c[i] < o[up]:
            out[i], up = up, -1
    return out


def deliveries(df, p):
    """The open of the run of candles that a close goes back beyond."""
    o, c = col(df, "open", "close")
    j = _run_opens(o, c)
    return [path([(j[i], o[j[i]]), (i, o[j[i]])], 1 if c[i] > o[j[i]] else -1, "CISD", i) for i in np.flatnonzero(j >= 0)[-MOST:]]


def voids(df, p):
    """A run of gaps of the same side, seen as one empty space."""
    h, low = col(df, "high", "low")
    up, dn = np.r_[False, False, low[2:] > h[:-2]], np.r_[False, False, h[2:] < low[:-2]]
    g, zones, i = up.astype(int) - dn, [], 2
    while i < len(g):
        j = i
        while g[i] and j + 1 < len(g) and g[j + 1] == g[i]:
            j += 1
        if g[i] and j > i:
            z = (1, i - 1, j, low[j], h[i - 2]) if g[i] > 0 else (-1, i - 1, j, low[i - 2], h[j])
            if z[3] > z[4]:
                zones.append(z)
        i = j + 1
    return _drawn(df, zones, "Vide")


def ranges(df, p):
    """Candle range theory: high and low of the first candle, over the one that sweeps it."""
    from .indicators import CATALOG
    h, low = col(df, "high", "low")
    return [box(i - 1, i, h[i - 1], low[i - 1], s, "CRT", i) for i, s in ((i, x) for i, x in enumerate(CATALOG["CRT"].compute(df)[0]) if x)][-MOST:]


def middles(df, p):
    """The gap and its middle line (consequent encroachment)."""
    out = []
    for z in open_gaps(df, p):
        half, end = (z["top"] + z["bottom"]) / 2, len(df) - 1 if z["b"] is None else z["b"]
        out += [z, path([(z["a"], half), (end, half)], z["side"], "", z["known"], dash=True)]
    return out[-MOST:]


FIGURES = {
    "ORDERBLOCK": order_blocks, "BREAKER": breakers, "MITIGATION": _same("MITIGATION", "MB", _candle), "OBVOLUME": _same("OBVOLUME", "OB", _candle),
    "PROPULSION": _same("PROPULSION", "PB", _candle), "FVGZONE": open_gaps, "IFVG": inversions, "FVGMIDDLE": middles, "IMPLIEDFVG": _same("IMPLIEDFVG", "FVG implicite", 1),
    "LIQVOID": voids, "SUPPLYDEMAND": _same("SUPPLYDEMAND", "S/D", 1), "UNICORN": _runs("UNICORN", "Unicorn"), "BPR": _runs("BPR", "BPR", 1),
    "FIRSTGAP": _runs("FIRSTGAP", "FVG", 1, 2), "NWOG": _runs("NWOG", "NWOG", 1), "NDOG": _runs("NDOG", "NDOG", 1),
    "BOSCHOCH": structure, "MSS": shifts, "SWEEP": sweeps, "INDUCEMENT": inducements, "TURTLESOUP": soups, "EQHL": equals, "LIQUIDITY": pools, "OTE": entries,
    "ASIARANGE": sessions(20, 24, "Asie"), "JUDAS": raids, "CISD": deliveries, "CRT": ranges,
}


def rejections(df, p):
    n = max(1, int(p["n"]))
    return _drawn(df, _born(smc_rejection(df, n), lambda i, *_: max(0, i - n)), "RB")


def smc_rejection(df, n):
    from .concepts import rejection
    return rejection(df, n)


FIGURES["REJECTION"] = rejections


def figures(name, df, params):
    """Shapes of an indicator, None when it has none of its own."""
    from .figures_patterns import PATTERNS
    from .indicators import CATALOG
    fn = FIGURES.get(name) or PATTERNS.get(name)
    return None if fn is None else fn(df, {k: type(v)(params.get(k, v)) for k, v in CATALOG[name].params.items()})


def moved(shapes, first):
    """The same shapes on the bars that start at `first`: those that ended before are left out."""
    out = []
    for f in shapes:
        last = f["b"] if f["kind"] == "box" else f["points"][-1][0]
        if last is not None and last < first:
            continue
        g = {**f, "known": f["known"] - first}
        if f["kind"] == "box":
            g.update(a=f["a"] - first, b=None if f["b"] is None else f["b"] - first)
        else:
            g["points"] = [[i - first, x] for i, x in f["points"]]
        out.append(g)
    return out
