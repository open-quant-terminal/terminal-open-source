"""Third opinion on the best known indicators: plain Python loops written from the published definition, with no pandas, no TA-Lib and nothing from reference*.py.

Each entry names its author or the variant. Values are compared on the last bars, once the start of the history no longer counts.
"""
from math import atanh, exp, fsum, log, log10, sqrt

import numpy as np
import pytest

from openterminal.connectors import demo
from openterminal.indicators import Cache

N = 1500
D = demo("TRUTH", "1h", N)
O, H, L, C, V = (D[k].tolist() for k in ("open", "high", "low", "close", "volume"))
DAY = [t.date() for t in D["timestamp"]]
R = range(N)
_ = None


def lift(f, *xs):
    return [_ if any(x[i] is _ for x in xs) else f(*(x[i] for x in xs)) for i in R]


def win(f, x, n):
    """f on the last n values, oldest first."""
    return [_ if i < n - 1 or any(v is _ for v in x[i - n + 1:i + 1]) else f(x[i - n + 1:i + 1]) for i in R]


def sma(x, n):
    return win(lambda w: fsum(w) / n, x, n)


def wma(x, n):
    return win(lambda w: fsum(v * (k + 1) for k, v in enumerate(w)) / (n * (n + 1) / 2), x, n)


def smooth(x, a, start=1):
    """Exponential smoothing: new = old + a (x - old), started on the average of the first `start` values."""
    out, last, seen = [], _, []
    for v in x:
        if v is _:
            out.append(_)
            continue
        if last is _:
            seen.append(v)
            last = fsum(seen) / start if len(seen) == start else _
        else:
            last += a * (v - last)
        out.append(last)
    return out


def ema(x, n):
    return smooth(x, 2 / (n + 1), n)


def wilder(x, n):
    return smooth(x, 1 / n, n)


def dev(w, less=0):
    m = fsum(w) / len(w)
    return sqrt(fsum((v - m) ** 2 for v in w) / (len(w) - less))


def back(x, k):
    return [_] * k + x[:N - k]


def line(w):
    """Least squares on w: value at the first bar, slope."""
    n = len(w)
    t, m = (n - 1) / 2, fsum(w) / n
    b = fsum((k - t) * (v - m) for k, v in enumerate(w)) / fsum((k - t) ** 2 for k in range(n))
    return m - b * t, b


sub, add, mul = (lambda a, b: a - b), (lambda a, b: a + b), (lambda a, b: a * b)
TP = [(h + lo + c) / 3 for h, lo, c in zip(H, L, C, strict=True)]
HL = [(h + lo) / 2 for h, lo in zip(H, L, strict=True)]
TR = [_] + [max(H[i], C[i - 1]) - min(L[i], C[i - 1]) for i in R[1:]]
UP = [_] + [max(C[i] - C[i - 1], 0) for i in R[1:]]
DN = [_] + [max(C[i - 1] - C[i], 0) for i in R[1:]]
CLV = [((c - lo) - (h - c)) / (h - lo) if h > lo else 0 for h, lo, c in zip(H, L, C, strict=True)]


def highest(n, x=H):
    return win(max, x, n)


def lowest(n, x=L):
    return win(min, x, n)


def roc(x, n):
    return lift(lambda a, b: 100 * (a / b - 1), x, back(x, n))


def total(x):
    s, out = 0.0, []
    for v in x:
        s += v or 0
        out.append(s)
    return out


def rsi(x=C, n=14):
    u = wilder([_] + [_ if x[i - 1] is _ else max(x[i] - x[i - 1], 0) for i in R[1:]], n)
    d = wilder([_] + [_ if x[i - 1] is _ else max(x[i - 1] - x[i], 0) for i in R[1:]], n)
    return lift(lambda a, b: 100 * a / (a + b) if a + b else 0, u, d)


def dm(n=14):
    p = [_] + [H[i] - H[i - 1] if H[i] - H[i - 1] > max(L[i - 1] - L[i], 0) else 0 for i in R[1:]]
    m = [_] + [L[i - 1] - L[i] if L[i - 1] - L[i] > max(H[i] - H[i - 1], 0) else 0 for i in R[1:]]
    t = wilder(TR, n)
    return [lift(lambda a, b: 100 * a / b, wilder(x, n), t) for x in (p, m)]


def adx():
    return wilder(lift(lambda a, b: 100 * abs(a - b) / (a + b), *dm()), 14)


def stoch(n=5):
    return lift(lambda c, h, lo: 100 * (c - lo) / (h - lo), C, highest(n), lowest(n))


def cci(n=14):
    return win(lambda w: (w[-1] - fsum(w) / n) / (0.015 * fsum(abs(v - fsum(w) / n) for v in w) / n), TP, n)


def mfi(n=14):
    f = [0] + [TP[i] * V[i] * ((TP[i] > TP[i - 1]) - (TP[i] < TP[i - 1])) for i in R[1:]]
    return win(lambda w: 100 * fsum(max(v, 0) for v in w) / fsum(abs(v) for v in w), f, n)


def supertrend(n=10, k=3):
    a, out, up, lo, hi = wilder(TR, n), [], True, _, _
    for i in R:
        if a[i] is _:
            out.append(_)
            continue
        b, t = HL[i] - k * a[i], HL[i] + k * a[i]
        lo = b if lo is _ or b > lo or C[i - 1] < lo else lo
        hi = t if hi is _ or t < hi or C[i - 1] > hi else hi
        up = C[i] >= lo if up else C[i] > hi
        out.append(lo if up else hi)
    return out


def sar(step=0.02, top=0.2):
    up, s, ep, a, out = H[1] - H[0] > L[0] - L[1], _, _, step, [_]
    s, ep = (L[0], H[1]) if up else (H[0], L[1])
    for i in R[1:]:
        if up and L[i] <= s or not up and H[i] >= s:
            up = not up
            s = max(ep, H[i], H[i - 1]) if not up else min(ep, L[i], L[i - 1])
            out.append(s)
            ep, a = (H[i] if up else L[i]), step
        else:
            out.append(s)
            if (H[i] > ep) if up else (L[i] < ep):
                ep, a = (H[i] if up else L[i]), min(a + step, top)
        s += a * (ep - s)
        s = min(s, L[i], L[i - 1]) if up else max(s, H[i], H[i - 1])
    return out


def heikin():
    c = [(a + b + d + e) / 4 for a, b, d, e in zip(O, H, L, C, strict=True)]
    o = [(O[0] + C[0]) / 2]
    for i in R[1:]:
        o.append((o[-1] + c[i - 1]) / 2)
    return o, [max(x) for x in zip(H, o, c, strict=True)], [min(x) for x in zip(L, o, c, strict=True)], c


def kama(n=30):
    out, k = [_] * N, C[n - 1]
    for i in R[n:]:
        path = fsum(abs(C[j] - C[j - 1]) for j in range(i - n + 1, i + 1))
        sc = (abs(C[i] - C[i - n]) / path * (2 / 3 - 2 / 31) + 2 / 31) ** 2
        k += sc * (C[i] - k)
        out[i] = k
    return out


def fisher(n=10):
    v = f = 0.0
    out = []
    for i, (h, lo) in enumerate(zip(highest(n, HL), lowest(n, HL), strict=True)):
        if h is _:
            out.append(_)
            continue
        v = 0.66 * ((HL[i] - lo) / (h - lo) - 0.5) + 0.67 * v
        v = 0.999 if v > 0.99 else -0.999 if v < -0.99 else v
        f = atanh(v) + 0.5 * f
        out.append(f)
    return out


def yesterday():
    """High, low and close of the last finished day (UTC)."""
    h, lo, c, out, now, last = _, _, _, [], _, (_, _, _)
    for i in R:
        if DAY[i] != now:
            last, now, h, lo = (h, lo, c), DAY[i], H[i], L[i]
        h, lo, c = max(h, H[i]), min(lo, L[i]), C[i]
        out.append(last)
    return [[x[k] for x in out] for k in range(3)]


def vwap(price=TP, vol=V):
    out, now, a, b = [], _, 0, 0
    for i in R:
        if DAY[i] != now:
            now, a, b = DAY[i], 0, 0
        a, b = a + price[i] * vol[i], b + vol[i]
        out.append(a / b)
    return out


def streak():
    out = [0]
    for i in R[1:]:
        s = (C[i] > C[i - 1]) - (C[i] < C[i - 1])
        out.append(0 if not s else out[-1] + s if out[-1] * s > 0 else s)
    return out


def crsi():
    r1 = roc(C, 1)
    rank = [_ if i < 101 else 100 * sum(r1[j] < r1[i] for j in range(i - 100, i)) / 100 for i in R]
    return lift(lambda a, b, c: (a + b + c) / 3, rsi(C, 3), rsi(streak(), 2), rank)


def ultimate():
    bp = [_] + [C[i] - min(L[i], C[i - 1]) for i in R[1:]]
    a, b, c = (lift(lambda x, y: x / y, sma(bp, n), sma(TR, n)) for n in (7, 14, 28))
    return lift(lambda x, y, z: 100 * (4 * x + 2 * y + z) / 7, a, b, c)


def vortex(n=14):
    p = [_] + [abs(H[i] - L[i - 1]) for i in R[1:]]
    m = [_] + [abs(L[i] - H[i - 1]) for i in R[1:]]
    return tuple(lift(lambda a, b: a / b, sma(x, n), sma(TR, n)) for x in (p, m))


def chop(n=14):
    top = highest(n, [_] + [max(H[i], C[i - 1]) for i in R[1:]])
    low = lowest(n, [_] + [min(L[i], C[i - 1]) for i in R[1:]])
    return lift(lambda s, h, lo: 100 * log10(s * n / (h - lo)) / log10(n), sma(TR, n), top, low)


def yang_zhang(n=20):
    o = [_] + [log(O[i] / C[i - 1]) for i in R[1:]]
    c = [log(C[i] / O[i]) for i in R]
    rs = [log(H[i] / C[i]) * log(H[i] / O[i]) + log(L[i] / C[i]) * log(L[i] / O[i]) for i in R]
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    return lift(lambda a, b, r: 100 * sqrt(a * a + k * b * b + (1 - k) * r), win(lambda w: dev(w, 1), o, n), win(lambda w: dev(w, 1), c, n), sma(rs, n))


def nvi():
    x, out = 1000.0, [1000.0]
    for i in R[1:]:
        x *= C[i] / C[i - 1] if V[i] < V[i - 1] else 1
        out.append(x)
    return out


def bands(mid, wide):
    return lift(add, mid, wide), mid, lift(sub, mid, wide)


def macd():
    m = lift(sub, ema(C, 12), ema(C, 26))
    s = ema(m, 9)
    return m, s, lift(sub, m, s)


def pivot():
    h, lo, c = yesterday()
    p = lift(lambda a, b, d: (a + b + d) / 3, h, lo, c)
    return (p, *(lift(f, h, lo, p) for f in (lambda h, b, p: 2 * p - b, lambda h, b, p: p + h - b, lambda h, b, p: h + 2 * (p - b),
                                              lambda h, b, p: 2 * p - h, lambda h, b, p: p - h + b, lambda h, b, p: b - 2 * (h - p))))


def camarilla():
    return tuple(lift(lambda h, b, c, k=k: c + (h - b) * 1.1 / k, *yesterday()) for k in (4, 2, -4, -2))


def kst():
    x = [sma(roc(C, a), b) for a, b in ((10, 10), (15, 10), (20, 10), (30, 15))]
    k = lift(lambda a, b, c, d: a + 2 * b + 3 * c + 4 * d, *x)
    return k, sma(k, 9)


def t3(n=5, v=0.7):
    e = [C]
    for _k in range(6):
        e.append(ema(e[-1], n))
    return lift(lambda a, b, c, d: -v ** 3 * a + 3 * v * v * (1 + v) * b - 3 * v * (1 + v) ** 2 * c + (1 + v) ** 3 * d, e[6], e[5], e[4], e[3])


def donchian():
    h, lo = highest(20), lowest(20)
    return h, lift(lambda a, b: (a + b) / 2, h, lo), lo


def tsi():
    m = [_] + [C[i] - C[i - 1] for i in R[1:]]
    a, b = (ema(ema(x, 25), 13) for x in (m, [_ if v is _ else abs(v) for v in m]))
    return lift(lambda x, y: 100 * x / y, a, b)


def hull(n=20):
    return wma(lift(lambda a, b: 2 * a - b, wma(C, n // 2), wma(C, n)), round(sqrt(n)))


def ao():
    return lift(sub, sma(HL, 5), sma(HL, 34))


TRUTH = {
    "SMA": lambda: sma(C, 30), "EMA": lambda: ema(C, 30), "WMA": lambda: wma(C, 30),
    "HMA": hull,  # Alan Hull
    "KAMA": kama,  # Perry Kaufman, fast 2 and slow 30
    "T3": t3,  # Tim Tillson
    "VWMA": lambda: lift(lambda a, b: a / b, sma(lift(mul, C, V), 30), sma(V, 30)),
    "DEMA": lambda: lift(lambda a, b: 2 * a - b, ema(C, 30), ema(ema(C, 30), 30)),
    "ALMA": lambda: win(lambda w: fsum(v * exp(-(k - 6) ** 2 / (2 * (9 / 6) ** 2)) for k, v in enumerate(w)) / fsum(exp(-(k - 6) ** 2 / (2 * (9 / 6) ** 2)) for k in range(9)), C, 9),
    # ALMA: Arnaud Legoux rounds the place of the peak down, 0.85 x 8 = 6.8 gives bar 6. Some charts keep 6.8.
    "LINEARREG": lambda: win(lambda w: line(w)[0] + 13 * line(w)[1], C, 14),
    "RSI": rsi,  # Wilder
    "MACD": macd,  # Gerald Appel, three exponential averages
    "BBANDS": lambda: bands(sma(C, 20), win(lambda w: 2 * dev(w), C, 20)),  # population deviation, as Bollinger does
    "DONCHIAN": donchian, "SUPERTREND": lambda: (supertrend(),), "SAR": sar,  # Wilder
    "KELTNER": lambda: bands(ema(C, 20), lift(lambda a: 2 * a, wilder(TR, 20))),
    "HA": heikin,
    "ICHIMOKU": lambda: tuple(lift(lambda a, b: (a + b) / 2, highest(n), lowest(n)) for n in (9, 26)),
    "ATR": lambda: wilder(TR, 14), "NATR": lambda: lift(lambda a, c: 100 * a / c, wilder(TR, 14), C), "TRANGE": lambda: TR,
    "PLUS_DI": lambda: dm()[0], "MINUS_DI": lambda: dm()[1], "ADX": adx,  # Wilder
    "AROON": lambda: tuple(win(lambda w, f=f: 100 * max(k for k in range(15) if w[k] == f(w)) / 14, x, 15) for f, x in ((min, L), (max, H))),
    "VORTEX": vortex,  # Botes and Siepman
    "CHOP": chop,  # Dreiss, with the true high and low of the window
    "VHF": lambda: lift(lambda h, lo, p: (h - lo) / p, highest(28, C), lowest(28, C), [_] * 28 + [fsum(abs(C[j] - C[j - 1]) for j in range(i - 27, i + 1)) for i in R[28:]]),
    "ER": lambda: [_] * 10 + [abs(C[i] - C[i - 10]) / fsum(abs(C[j] - C[j - 1]) for j in range(i - 9, i + 1)) for i in R[10:]],
    "STOCH": lambda: (sma(stoch(), 3), sma(sma(stoch(), 3), 3)),  # George Lane, slow
    "STOCHF": lambda: (stoch(), sma(stoch(), 3)),
    "WILLR": lambda: lift(lambda c, h, lo: -100 * (h - c) / (h - lo), C, highest(14), lowest(14)),
    "CCI": cci,  # Donald Lambert
    "MFI": mfi, "ULTOSC": ultimate,  # Larry Williams
    "CRSI": crsi,  # Larry Connors: 3, 2, 100
    "TSI": tsi,  # William Blau
    "CMO": lambda: lift(lambda a, b: 100 * (a - b) / (a + b), wilder(UP, 14), wilder(DN, 14)),  # Wilder smoothing, as TA-Lib. CMOU is the sum of Chande
    "CMOU": lambda: lift(lambda a, b: 100 * (a - b) / (a + b), sma(UP, 14), sma(DN, 14)),
    "ROC": lambda: roc(C, 10), "MOM": lambda: lift(sub, C, back(C, 10)),
    "TRIX": lambda: roc(ema(ema(ema(C, 30), 30), 30), 1),
    "PPO": lambda: lift(lambda a, b: 100 * (a / b - 1), ema(C, 12), ema(C, 26)),
    "KST": kst,  # Martin Pring, short term
    "COPPOCK": lambda: wma(lift(add, roc(C, 11), roc(C, 14)), 10),
    "DPO": lambda: lift(sub, back(C, 11), sma(C, 20)),  # shifted into the past: no look-ahead
    "AO": ao, "AC": lambda: lift(sub, ao(), sma(ao(), 5)),  # Bill Williams
    "FISHER": lambda: (fisher(),),  # Ehlers 2002
    "IBS": lambda: [(C[i] - L[i]) / (H[i] - L[i]) for i in R], "BOP": lambda: [(C[i] - O[i]) / (H[i] - L[i]) for i in R],
    "ZSCORE": lambda: win(lambda w: (w[-1] - fsum(w) / 20) / dev(w, 1), C, 20),  # sample deviation
    "MASSI": lambda: win(fsum, lift(lambda a, b: a / b, ema([H[i] - L[i] for i in R], 9), ema(ema([H[i] - L[i] for i in R], 9), 9)), 25),  # Donald Dorsey
    "ULCER": lambda: win(lambda w: sqrt(fsum((100 * (v / max(w[:k + 1]) - 1)) ** 2 for k, v in enumerate(w)) / 14), C, 14),  # Peter Martin: the high counts from the start of the window
    "ULCER_ROLL": lambda: [_] * 26 + [sqrt(fsum((100 * (C[j] / max(C[j - 13:j + 1]) - 1)) ** 2 for j in range(i - 13, i + 1)) / 14) for i in R[26:]],  # against its own 14 bar high
    "CTI": lambda: win(lambda w: line(w)[1] * dev(list(range(20))) / dev(w), C, 20),  # Ehlers: correlation with a straight line
    "OBV": lambda: total([V[0]] + [V[i] * ((C[i] > C[i - 1]) - (C[i] < C[i - 1])) for i in R[1:]]),  # Joe Granville
    "AD": lambda: total(lift(mul, CLV, V)), "ADOSC": lambda: lift(sub, smooth(total(lift(mul, CLV, V)), 2 / 4), smooth(total(lift(mul, CLV, V)), 2 / 11)),  # Marc Chaikin
    "CMF": lambda: lift(lambda a, b: a / b, sma(lift(mul, CLV, V), 20), sma(V, 20)),
    "EFI": lambda: ema([_] + [(C[i] - C[i - 1]) * V[i] for i in R[1:]], 13),  # Alexander Elder
    "PVT": lambda: total([0] + [V[i] * (C[i] / C[i - 1] - 1) for i in R[1:]]), "NVI": nvi,
    "VWAP": vwap, "TWAP": lambda: vwap([(a + b + c + d) / 4 for a, b, c, d in zip(O, H, L, C, strict=True)], [1] * N),
    "PIVOT": pivot, "CAMARILLA": camarilla,
    "PARKINSON": lambda: win(lambda w: 100 * sqrt(fsum(w) / 20 / (4 * log(2))), [log(H[i] / L[i]) ** 2 for i in R], 20),
    "GARMANKLASS": lambda: win(lambda w: 100 * sqrt(fsum(w) / 20), [log(H[i] / L[i]) ** 2 / 2 - (2 * log(2) - 1) * log(C[i] / O[i]) ** 2 for i in R], 20),
    "YANGZHANG": yang_zhang,
}
CUMULATED = {"OBV", "AD", "PVT", "NVI"}  # the first bar is a convention: only the moves count


@pytest.fixture(scope="module")
def shown():
    return Cache(D)


@pytest.mark.parametrize("name", TRUTH)
def test_matches_the_published_definition(name, shown):
    want = TRUTH[name]()
    want = want if isinstance(want, tuple) else (want,)
    for k, (a, b) in enumerate(zip(shown.get(name), want, strict=False)):
        a, b = a[-300:], np.array(b[-300:], float)
        if name in CUMULATED:
            a, b = (np.diff(a) / a[:-1], np.diff(b) / b[:-1]) if name == "NVI" else (np.diff(a), np.diff(b))
        assert np.isfinite(b).all()
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6 * np.abs(b).mean() + 1e-12, err_msg=f"{name} output {k}")
