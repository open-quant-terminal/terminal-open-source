"""The mainstream indicators in the small language of core.py, with the warm-up and the first value of the terminal.

A kernel receives the graph and the settings, and returns the names of its series, in the order of the catalogue.
tests/test_export.py compares every one of them with the catalogue, bar by bar, missing values included.
"""
from __future__ import annotations

from collections.abc import Callable

from .core import Graph, Unsupported, number

KERNELS: dict[str, Callable] = {}
C, H, L, O, V = "close", "high", "low", "open", "volume"


def kernel(*names):
    def add(fn):
        for n in names:
            KERNELS[n] = fn
        return fn
    return add


def one(name):
    """A kernel with a single output."""
    def add(fn):
        KERNELS[name] = lambda g, **p: (fn(g, **p),)
        return fn
    return add


# ---------------------------------------------------------------- bricks

def sma(g: Graph, x, n):
    n = int(n)
    if n == 1:
        return x
    return g.once(("sma", x, n), lambda: g.block(f"SMA {n} : {x}", ("sma",), f"""
        s: float = 0
        for j in range({n}):
            s += {x}[j]
        $sma = s / {n}
    """)[0])


def total(g, x, n):
    n = int(n)
    return g.once(("sum", x, n), lambda: g.block(f"SUM {n} : {x}", ("sum",), f"""
        s: float = 0
        for j in range({n}):
            s += {x}[j]
        $sum = s
    """)[0])


def wma(g, x, n):
    n = int(n)
    return x if n == 1 else g.once(("wma", x, n), lambda: g.block(f"WMA {n} : {x}", ("wma",), f"""
        s: float = 0
        for j in range({n}):
            s += {x}[j] * ({n} - j)
        $wma = s / {n * (n + 1) / 2}
    """)[0])


def ema(g, x, n, alpha=None, start=None, title="EMA"):
    """Starts with the average of the first n values. `start`: the average ends on that value number instead."""
    n = int(n)
    first, a = int(start or n), f"2 / {n + 1}" if alpha is None else alpha
    if n == 1 and alpha is None:
        return x
    return g.once(("ema", x, n, a, first), lambda: g.block(f"{title} {n} : {x}", ("seen", "ema"), f"""
        c: float = $seen[1] if ok($seen[1]) else 0
        if ok({x}):
            c += 1
        $seen = c
        if c > {first} and ok({x}):
            $ema = $ema[1] + {a} * ({x} - $ema[1])
        elif c > {first}:
            $ema = $ema[1]
        elif c == {first}:
            s: float = 0
            for j in range({n}):
                s += {x}[j]
            $ema = s / {n}
    """)[1])


def rma(g, x, n):
    return ema(g, x, n, f"1 / {int(n)}", title="Wilder")


def peak(g, x, n, up=True):
    n, sign, tag = int(n), ">" if up else "<", "highest" if up else "lowest"
    if n == 1:
        return x
    return g.once((tag, x, n), lambda: g.block(f"{tag.upper()} {n} : {x}", (tag,), f"""
        if ok({x}) and ok({x}[{n - 1}]):
            m: float = {x}
            for j in range(1, {n}):
                if {x}[j] {sign} m:
                    m = {x}[j]
            ${tag} = m
    """)[0])


def stdev(g, x, n, ddof=0):
    n = int(n)
    m = sma(g, x, n)
    return g.once(("std", x, n, ddof), lambda: g.block(f"STDEV {n} : {x}", ("std",), f"""
        q: float = 0
        for j in range({n}):
            q += ({x}[j] - {m}) * ({x}[j] - {m})
        $std = sqrt(q / {n - ddof})
    """)[0])


def meandev(g, x, n):
    n = int(n)
    m = sma(g, x, n)
    return g.once(("dev", x, n), lambda: g.block(f"MEAN DEVIATION {n} : {x}", ("dev",), f"""
        q: float = 0
        for j in range({n}):
            q += abs({x}[j] - {m})
        $dev = q / {n}
    """)[0])


def average(g, x, n, kind=0):
    n, kind = int(n), int(kind)
    known = {0: sma, 1: ema, 2: wma, 3: dema, 4: tema, 13: rma}
    if kind not in known:
        raise Unsupported(f"type de moyenne {kind}")
    return known[kind](g, x, n)


def dema(g, x, n):
    a = ema(g, x, n)
    return g.let("dema", f"2 * {a} - {ema(g, a, n)}")


def tema(g, x, n):
    a = ema(g, x, n)
    b = ema(g, a, n)
    return g.let("tema", f"3 * {a} - 3 * {b} + {ema(g, b, n)}")


def ratio(g, hint, a, b, other="0", scale=""):
    """a / b, or `other` when b is 0."""
    return g.once(("ratio", hint, a, b, other, scale), lambda: g.block("", (hint,), f"""
        if ok({b}):
            ${hint} = {scale}{a} / {b} if {b} != 0 else {other}
    """)[0])


def typical(g):
    return g.let("typical", "(high + low + close) / 3")


def middle(g):
    return g.let("median", "(high + low) / 2")


def move(g, x=C):
    return g.let("change", f"{x} - {x}[1]")


def ups(g, x, up=True):
    m = move(g, x)
    k = "gain" if up else "loss"
    return g.once((k, x), lambda: g.block("", (k,), f"if ok({m}):\n    ${k} = max({'' if up else '-'}{m}, 0)")[0])


def true_range(g):
    return g.once("tr", lambda: g.block("TRUE RANGE", ("tr",), """
        if ok(close[1]):
            $tr = max(high - low, max(abs(high - close[1]), abs(low - close[1])))
    """)[0])


def atr(g, n):
    return true_range(g) if int(n) == 1 else rma(g, true_range(g), n)


def rsi(g, x, n):
    a, b = rma(g, ups(g, x), n), rma(g, ups(g, x, False), n)
    return g.once(("rsi", x, n), lambda: g.block(f"RSI {n} : {x}", ("rsi",), f"""
        if ok({a}):
            $rsi = 100 * {a} / ({a} + {b}) if {a} + {b} > 0 else 50
    """)[0])


# ---------------------------------------------------------------- averages

for _n, _f in {"SMA": sma, "EMA": ema, "WMA": wma, "DEMA": dema, "TEMA": tema, "RMA": rma}.items():
    KERNELS[_n] = lambda g, timeperiod, f=_f: (f(g, C, timeperiod),)


@one("MA")
def _ma(g, timeperiod, matype):
    return average(g, C, timeperiod, matype)


@one("HMA")
def _hma(g, n):
    n = max(4, int(n))
    raw = g.let("hull", f"2 * {wma(g, C, n // 2)} - {wma(g, C, n)}")
    return wma(g, raw, max(2, int(n ** 0.5)))


@one("TRIMA")
def _trima(g, timeperiod):
    n = int(timeperiod)
    a, b = ((n + 1) // 2, (n + 1) // 2) if n % 2 else (n // 2, n // 2 + 1)
    return sma(g, sma(g, C, a), b)


@one("VWMA")
def _vwma(g, timeperiod):
    return ratio(g, "vwma", total(g, g.let("money", "close * volume"), timeperiod), total(g, V, timeperiod), "nan")


@one("ZLEMA")
def _zlema(g, timeperiod):
    return ema(g, g.let("ahead", f"2 * close - close[{(int(timeperiod) - 1) // 2}]"), timeperiod)


@one("KAMA")
def _kama(g, timeperiod):
    n = int(timeperiod)
    return g.block(f"KAMA {n}", ("kama",), f"""
        if ok(close[{n}]):
            path: float = 0
            for j in range({n}):
                path += abs(close[j] - close[j + 1])
            speed: float = 1
            if path > 0:
                speed = min(abs(close - close[{n}]) / path, 1)
            k: float = speed * {number(2 / 3 - 2 / 31)} + {number(2 / 31)}
            last: float = $kama[1] if ok($kama[1]) else close[1]
            $kama = last + k * k * (close - last)
    """)[0]


@one("MIDPOINT")
def _midpoint(g, timeperiod):
    return g.let("mid", f"({peak(g, C, timeperiod)} + {peak(g, C, timeperiod, False)}) / 2")


@one("MIDPRICE")
def _midprice(g, timeperiod):
    return g.let("mid", f"({peak(g, H, timeperiod)} + {peak(g, L, timeperiod, False)}) / 2")


@one("T3")
def _t3(g, timeperiod, vfactor):
    e, x, v = [], C, vfactor
    for _ in range(6):
        x = ema(g, x, timeperiod)
        e.append(x)
    k = (1 + 3 * v + 3 * v**2 + v**3, -3 * v - 6 * v**2 - 3 * v**3, 3 * v**2 + 3 * v**3, -v**3)
    return g.let("t3", " + ".join(f"({number(a)}) * {b}" for a, b in zip(k, e[2:], strict=True)))


@kernel("BBANDS")
def _bbands(g, timeperiod, nbdevup, nbdevdn, matype):
    m, s = average(g, C, timeperiod, matype), stdev(g, C, timeperiod)
    return g.let("upper", f"{m} + {number(nbdevup)} * {s}"), m, g.let("lower", f"{m} - {number(nbdevdn)} * {s}")


@one("PERCENTB")
def _percent_b(g, **p):
    up, _, dn = _bbands(g, **p)
    return ratio(g, "percentb", g.let("above", f"close - {dn}"), g.let("width", f"{up} - {dn}"), "0.5")


@one("BBW")
def _bbw(g, **p):
    up, m, dn = _bbands(g, **p)
    return g.let("bbw", f"100 * ({up} - {dn}) / {m}")


@kernel("DONCHIAN")
def _donchian(g, n):
    a, b = peak(g, H, n), peak(g, L, n, False)
    return a, g.let("mid", f"({a} + {b}) / 2"), b


@kernel("KELTNER")
def _keltner(g, n, mult):
    m, a = ema(g, C, n), atr(g, n)
    return g.let("upper", f"{m} + {number(mult)} * {a}"), m, g.let("lower", f"{m} - {number(mult)} * {a}")


@kernel("KC")
def _kc(g, timeperiod, atrperiod, nbdev):
    n, k = int(timeperiod), int(atrperiod)
    m, a = ema(g, typical(g), n, start=max(n, k + 1)), ema(g, true_range(g), k, f"1 / {k}", start=max(k, n - 1), title="Wilder")
    return g.let("upper", f"{m} + {number(nbdev)} * {a}"), m, g.let("lower", f"{m} - {number(nbdev)} * {a}")


@kernel("MAENV")
def _maenv(g, timeperiod, percentup, percentdn, matype):
    m = average(g, C, timeperiod, matype)
    return g.let("upper", f"{m} * {number(1 + percentup / 100)}"), m, g.let("lower", f"{m} * {number(1 - percentdn / 100)}")


@kernel("ACCBANDS")
def _accbands(g, timeperiod):
    k = g.let("accel", "4 * (high - low) / (high + low)")
    return sma(g, g.let("over", f"high * (1 + {k})"), timeperiod), sma(g, C, timeperiod), sma(g, g.let("under", f"low * (1 - {k})"), timeperiod)


@kernel("ICHIMOKU")
def _ichimoku(g, conversion, base, span):
    def mid(n):
        return g.let("mid", f"({peak(g, H, n)} + {peak(g, L, n, False)}) / 2")
    a, b, c, k = mid(conversion), mid(base), mid(span), int(base)
    lead = g.let("lead", f"({a} + {b}) / 2")
    return a, b, g.let("spana", f"{lead}[{k}]"), g.let("spanb", f"{c}[{k}]")


@kernel("CE")
def _chandelier(g, timeperiod, multiplier):
    a, k = atr(g, timeperiod), number(multiplier)
    return g.let("celong", f"{peak(g, H, timeperiod)} - {k} * {a}"), g.let("ceshort", f"{peak(g, L, timeperiod, False)} + {k} * {a}")


@kernel("SUPERTREND")
def _supertrend(g, n, mult):
    a, k = atr(g, n), number(mult)
    up, dn, side, line = g.block(f"SUPERTREND {n} x {k}", ("top", "bottom", "side", "line"), f"""
        if ok({a}):
            u: float = (high + low) / 2 + {k} * {a}
            d: float = (high + low) / 2 - {k} * {a}
            s: float = 1
            if ok($top[1]):
                s = $side[1]
                if u >= $top[1] and close[1] <= $top[1]:
                    u = $top[1]
                if d <= $bottom[1] and close[1] >= $bottom[1]:
                    d = $bottom[1]
            if s > 0 and close < d:
                s = -1
            elif s < 0 and close > u:
                s = 1
            $top = u
            $bottom = d
            $side = s
            $line = d if s > 0 else u
    """)
    return line, side


@one("SAR")
def _sar(g, acceleration, maximum):
    a, top = number(min(acceleration, maximum)), number(maximum)
    return g.block(f"PARABOLIC SAR {a} / {top}", ("sar", "nextsar", "ep", "af", "up"), f"""
        if ok(close[1]):
            u: float = 1
            s: float = low[1]
            e: float = high
            oldhigh: float = high
            oldlow: float = low
            f: float = {a}
            if ok($up[1]):
                u = $up[1]
                s = $nextsar[1]
                e = $ep[1]
                f = $af[1]
                oldhigh = high[1]
                oldlow = low[1]
            elif low[1] - low > max(high - high[1], 0):
                u = -1
                s = high[1]
                e = low
            if u > 0 and low <= s:
                u = -1
                s = max(e, max(high, oldhigh))
                e = low
                f = {a}
            elif u < 0 and high >= s:
                u = 1
                s = min(e, min(low, oldlow))
                e = high
                f = {a}
            elif u > 0 and high > e:
                e = high
                f = min({top}, f + {a})
            elif u < 0 and low < e:
                e = low
                f = min({top}, f + {a})
            $sar = s
            $up = u
            $ep = e
            $af = f
            $nextsar = min(s + f * (e - s), min(low, oldlow)) if u > 0 else max(s + f * (e - s), max(high, oldhigh))
    """)[0]


# ---------------------------------------------------------------- oscillators

@one("RSI")
def _rsi(g, timeperiod):
    return rsi(g, C, int(timeperiod))


@one("CMO")
def _cmo(g, timeperiod):
    a, b = rma(g, ups(g, C), timeperiod), rma(g, ups(g, C, False), timeperiod)
    return ratio(g, "cmo", g.let("net", f"100 * ({a} - {b})"), g.let("path", f"{a} + {b}"))


def macd_lines(g, m, signal, slow):
    s = ema(g, m, signal)
    # The terminal shows the MACD only from the first value of its signal.
    a = g.once(("shown", m, s), lambda: g.block("", ("macd",), f"if ok({s}):\n    $macd = {m}")[0])
    return a, s, g.let("histogram", f"{m} - {s}")


@kernel("MACD")
def _macd(g, fastperiod, slowperiod, signalperiod):
    f, s = sorted((int(fastperiod), int(slowperiod)))
    return macd_lines(g, g.let("macdraw", f"{ema(g, C, f, start=s)} - {ema(g, C, s)}", f"MACD {f} / {s}"), signalperiod, s)


@kernel("MACDFIX")
def _macdfix(g, signalperiod):
    return macd_lines(g, g.let("macdraw", f"{ema(g, C, 12, '0.15', start=26)} - {ema(g, C, 26, '0.075')}", "MACD 12 / 26"), signalperiod, 26)


def gap(g, x, fast, slow, kind, pct):
    f, s, kind = *sorted((int(fast), int(slow))), int(kind)
    a, b = average(g, x, f, kind), average(g, x, s, kind)
    if kind not in (0, 1, 2):
        raise Unsupported(f"type de moyenne {kind}")
    return ratio(g, "ppo", g.let("gap", f"100 * ({a} - {b})"), b) if pct else g.let("apo", f"{a} - {b}")


@one("APO")
def _apo(g, fastperiod, slowperiod, matype):
    return gap(g, C, fastperiod, slowperiod, matype, False)


@one("PPO")
def _ppo(g, fastperiod, slowperiod, matype):
    return gap(g, C, fastperiod, slowperiod, matype, True)


@one("PVO")
def _pvo(g, fastperiod, slowperiod, matype):
    return gap(g, V, fastperiod, slowperiod, matype, True)


@one("MOM")
def _mom(g, timeperiod):
    return g.let("mom", f"close - close[{int(timeperiod)}]")


def roc(g, x, n):
    return g.once(("roc", x, n), lambda: g.block(f"ROC {n} : {x}", ("roc",), f"""
        if ok({x}[{int(n)}]):
            $roc = 100 * ({x} / {x}[{int(n)}] - 1) if {x}[{int(n)}] != 0 else 0
    """)[0])


@one("ROC")
def _roc(g, timeperiod):
    return roc(g, C, int(timeperiod))


for _n, _x in {"ROCP": "close / close[{0}] - 1", "ROCR": "close / close[{0}]", "ROCR100": "100 * close / close[{0}]"}.items():
    KERNELS[_n] = lambda g, timeperiod, x=_x: (g.let("rate", x.format(int(timeperiod))),)


@one("TRIX")
def _trix(g, timeperiod):
    return roc(g, ema(g, ema(g, ema(g, C, timeperiod), timeperiod), timeperiod), 1)


@one("CCI")
def _cci(g, timeperiod):
    x = typical(g)
    m, d = sma(g, x, timeperiod), meandev(g, x, timeperiod)
    return ratio(g, "cci", g.let("far", f"{x} - {m}"), g.let("usual", f"0.015 * {d}"))


@one("WILLR")
def _willr(g, timeperiod):
    a, b = peak(g, H, timeperiod), peak(g, L, timeperiod, False)
    return ratio(g, "willr", g.let("under", f"-100 * ({a} - close)"), g.let("span", f"{a} - {b}"))


def fast_k(g, n, h=H, low=L, c=C):
    a, b = peak(g, h, n), peak(g, low, n, False)
    return ratio(g, "fastk", g.let("over", f"100 * ({c} - {b})"), g.let("span", f"{a} - {b}"))


def both(g, k, d):
    """Both lines start together, as in the terminal."""
    return g.once(("both", k, d), lambda: g.block("", ("shown",), f"if ok({d}):\n    $shown = {k}")[0]), d


@kernel("STOCH")
def _stoch(g, fastk_period, slowk_period, slowk_matype, slowd_period, slowd_matype):
    k = average(g, fast_k(g, fastk_period), slowk_period, slowk_matype)
    return both(g, k, average(g, k, slowd_period, slowd_matype))


@kernel("KDJ")
def _kdj(g, **p):
    k, d = _stoch(g, **p)
    return k, d, g.let("j", f"3 * {k} - 2 * {d}")


@kernel("STOCHF")
def _stochf(g, fastk_period, fastd_period, fastd_matype):
    k = fast_k(g, fastk_period)
    return both(g, k, average(g, k, fastd_period, fastd_matype))


@kernel("STOCHRSI")
def _stochrsi(g, timeperiod, fastk_period, fastd_period, fastd_matype):
    raw = rsi(g, C, int(timeperiod))
    r = g.once(("rounded", raw), lambda: g.block("", ("rounded",), f"if ok({raw}):\n    $rounded = floor({raw} * 100000000 + 0.5) / 100000000")[0])
    k = fast_k(g, fastk_period, r, r, r)
    return both(g, k, average(g, k, fastd_period, fastd_matype))


@one("ULTOSC")
def _ultosc(g, timeperiod1, timeperiod2, timeperiod3):
    bp = g.once("bp", lambda: g.block("", ("pressure",), "if ok(close[1]):\n    $pressure = close - min(low, close[1])")[0])
    tr = true_range(g)
    a, b, c = (ratio(g, "part", total(g, bp, n), total(g, tr, n)) for n in sorted((timeperiod1, timeperiod2, timeperiod3)))
    return g.let("ultosc", f"100 * (4 * {a} + 2 * {b} + {c}) / 7")


@kernel("AROON")
def _aroon(g, timeperiod):
    n = int(timeperiod)
    return g.once(("aroon", n), lambda: g.block(f"AROON {n}", ("aroondown", "aroonup"), f"""
        if ok(close[{n}]):
            a: float = 0
            b: float = 0
            top: float = high
            bottom: float = low
            for j in range(1, {n + 1}):
                if high[j] > top:
                    top = high[j]
                    a = j
                if low[j] < bottom:
                    bottom = low[j]
                    b = j
            $aroondown = 100 * ({n} - b) / {n}
            $aroonup = 100 * ({n} - a) / {n}
    """))


@one("AROONOSC")
def _aroonosc(g, timeperiod):
    a, b = _aroon(g, timeperiod)
    return g.let("aroonosc", f"{b} - {a}")


def wilder_sum(g, x, n):
    """Wilder's running sum: plain on the first n - 1 values, then one part in n leaves at each bar."""
    n = int(n)
    if n < 2:
        raise Unsupported("période inférieure à 2")
    return g.once(("wsum", x, n), lambda: g.block(f"WILDER SUM {n} : {x}", ("wseen", "wsum"), f"""
        c: float = $wseen[1] if ok($wseen[1]) else 0
        if ok({x}):
            c += 1
            $wsum = $wsum[1] - $wsum[1] / {n} + {x} if c >= {n} else ($wsum[1] + {x} if c > 1 else {x})
        $wseen = c
    """))


def directional(g, n):
    """+DI, -DI and their strength, before any smoothing."""
    def raw():
        return g.block("DIRECTIONAL MOVEMENT", ("dmup", "dmdown"), """
            if ok(close[1]):
                u: float = high - high[1]
                d: float = low[1] - low
                $dmup = u if u > d and u > 0 else 0
                $dmdown = d if d > u and d > 0 else 0
        """)
    p, m = g.once("dm", raw)
    c, t = wilder_sum(g, true_range(g), n)
    a, b = wilder_sum(g, p, n)[1], wilder_sum(g, m, n)[1]
    return g.once(("di", n), lambda: g.block(f"DMI {n}", ("plusdi", "minusdi", "dx"), f"""
        if {c} >= {int(n)}:
            $plusdi = 100 * {a} / {t} if {t} > 0 else 0
            $minusdi = 100 * {b} / {t} if {t} > 0 else 0
            $dx = 100 * abs($plusdi - $minusdi) / ($plusdi + $minusdi) if $plusdi + $minusdi > 0 else 0
    """)), (c, a, b)


for _k, _n in enumerate(("PLUS_DI", "MINUS_DI", "DX")):
    KERNELS[_n] = lambda g, timeperiod, k=_k: (directional(g, timeperiod)[0][k],)


@one("PLUS_DM")
def _plus_dm(g, timeperiod, k=1):
    raw = directional(g, timeperiod)[1]
    return g.block("", ("dmsum",), f"if {raw[0]} >= {int(timeperiod) - 1}:\n    $dmsum = {raw[k]}")[0]


KERNELS["MINUS_DM"] = lambda g, timeperiod: (_plus_dm(g, timeperiod, 2),)


@one("ADX")
def _adx(g, timeperiod):
    return rma(g, directional(g, timeperiod)[0][2], timeperiod)


@one("ADXR")
def _adxr(g, timeperiod):
    a = _adx(g, timeperiod)
    return g.let("adxr", f"({a} + {a}[{int(timeperiod) - 1}]) / 2")


@one("BOP")
def _bop(g):
    return g.let("bop", "(close - open) / (high - low) if high > low else 0")


@one("AO")
def _ao(g, fastperiod, slowperiod):
    f, s = sorted((int(fastperiod), int(slowperiod)))
    return g.let("ao", f"{sma(g, middle(g), f)} - {sma(g, middle(g), s)}")


@one("AC")
def _ac(g, fastperiod, slowperiod, signalperiod):
    a = _ao(g, fastperiod, slowperiod)
    return g.let("ac", f"{a} - {sma(g, a, signalperiod)}")


@one("ER")
def _er(g, timeperiod):
    n = int(timeperiod)
    path = total(g, g.let("step", "abs(close - close[1])"), n)
    return ratio(g, "er", g.let("net", f"abs(close - close[{n}])"), path, "1")


@one("VHF")
def _vhf(g, timeperiod):
    path = total(g, g.let("step", "abs(close - close[1])"), timeperiod)
    return ratio(g, "vhf", g.let("net", f"{peak(g, C, timeperiod)} - {peak(g, C, timeperiod, False)}"), path)


@one("CHOP")
def _chop(g, timeperiod):
    from math import log
    t, span = total(g, true_range(g), timeperiod), g.let("span", f"{peak(g, H, timeperiod)} - {peak(g, L, timeperiod, False)}")
    return g.block(f"CHOPPINESS {int(timeperiod)}", ("chop",), f"if ok({t}) and ok({span}):\n    $chop = 100 * log({t} / {span}) / {number(log(timeperiod))} if {span} > 0 and {t} > 0 else 100")[0]


@kernel("VORTEX")
def _vortex(g, timeperiod):
    t = total(g, true_range(g), timeperiod)
    return tuple(ratio(g, "vortex", total(g, g.let("reach", x), timeperiod), t) for x in ("abs(high - low[1])", "abs(low - high[1])"))


@one("PSY")
def _psy(g, timeperiod):
    up = g.once("rise", lambda: g.block("", ("rise",), "if ok(close[1]):\n    $rise = 1 if close > close[1] else 0")[0])
    return g.let("psy", f"100 * {sma(g, up, timeperiod)}")


@one("CMOU")
def _cmou(g, timeperiod):
    a, b = total(g, ups(g, C), timeperiod), total(g, ups(g, C, False), timeperiod)
    return ratio(g, "cmo", g.let("net", f"100 * ({a} - {b})"), g.let("path", f"{a} + {b}"))


# ---------------------------------------------------------------- volatility and statistics

@one("TRANGE")
def _trange(g):
    return true_range(g)


@one("ATR")
def _atr(g, timeperiod):
    return atr(g, timeperiod)


@one("NATR")
def _natr(g, timeperiod):
    return g.let("natr", f"100 * {atr(g, timeperiod)} / close")


@one("STDDEV")
def _stddev(g, timeperiod, nbdev):
    return g.let("deviation", f"{number(nbdev)} * {stdev(g, C, timeperiod)}")


@one("VAR")
def _var(g, timeperiod, nbdev):
    s = stdev(g, C, timeperiod)
    return g.let("variance", f"{s} * {s}")


@one("AVGDEV")
def _avgdev(g, timeperiod):
    return meandev(g, C, timeperiod)


@one("ZSCORE")
def _zscore(g, n):
    return ratio(g, "zscore", g.let("far", f"close - {sma(g, C, n)}"), stdev(g, C, n, 1), "nan")


@one("REALVOL")
def _realvol(g, n):
    r = g.once("logret", lambda: g.block("", ("logret",), "if ok(close[1]):\n    $logret = log(close / close[1])")[0])
    return g.let("realvol", f"100 * {stdev(g, r, n, 1)}")


def line(g, n):
    """Least squares line on the close: slope, and mean of the window."""
    n = int(n)
    return g.once(("slope", n), lambda: g.block(f"LINEAR REGRESSION {n}", ("slope",), f"""
        s: float = 0
        for j in range({n}):
            s += close[j] * ({number((n - 1) / 2)} - j)
        $slope = s / {number(n * (n * n - 1) / 12)}
    """)[0]), sma(g, C, n)


@one("LINEARREG_SLOPE")
def _slope(g, timeperiod):
    return line(g, timeperiod)[0]


for _n, _k in {"LINEARREG": 0.5, "TSF": 0.5, "LINEARREG_INTERCEPT": -0.5}.items():
    KERNELS[_n] = lambda g, timeperiod, k=_k, more=_n == "TSF": (g.let("regression", "{1} + {0} * ({2})".format(*line(g, timeperiod), number(k * (timeperiod - 1) + more))),)


@one("LINEARREG_ANGLE")
def _angle(g, timeperiod):
    return g.let("angle", f"atan({line(g, timeperiod)[0]}) * 57.29577951308232")


# ---------------------------------------------------------------- volume

@one("OBV")
def _obv(g):
    return g.block("OBV", ("obv",), """
        if not ok($obv[1]):
            $obv = volume
        elif close > close[1]:
            $obv = $obv[1] + volume
        elif close < close[1]:
            $obv = $obv[1] - volume
        else:
            $obv = $obv[1]
    """)[0]


def money_flow(g):
    return g.let("flow", "(2 * close - high - low) / (high - low) * volume if high > low else 0")


@one("AD")
def _ad(g):
    f = money_flow(g)
    return g.once("ad", lambda: g.block("ACCUMULATION / DISTRIBUTION", ("ad",), f"$ad = $ad[1] + {f} if ok($ad[1]) else {f}")[0])


@one("ADOSC")
def _adosc(g, fastperiod, slowperiod):
    a = _ad(g)
    f, s, n = 2 / (fastperiod + 1), 2 / (slowperiod + 1), max(int(fastperiod), int(slowperiod))
    return g.block(f"CHAIKIN OSCILLATOR {int(fastperiod)} / {int(slowperiod)}", ("fast", "slow", "adosc"), f"""
        $fast = $fast[1] + {number(f)} * ({a} - $fast[1]) if ok($fast[1]) else {a}
        $slow = $slow[1] + {number(s)} * ({a} - $slow[1]) if ok($slow[1]) else {a}
        if ok(close[{n - 1}]):
            $adosc = $fast - $slow
    """)[2]


@one("CMF")
def _cmf(g, timeperiod):
    return ratio(g, "cmf", total(g, money_flow(g), timeperiod), total(g, V, timeperiod))


@one("MFI")
def _mfi(g, timeperiod):
    x = typical(g)
    up, dn = g.once("mfiparts", lambda: g.block("MONEY FLOW", ("inflow", "outflow"), f"""
        if ok({x}[1]):
            same: float = 0.000000001 * {x}
            $inflow = {x} * volume if {x} - {x}[1] > same else 0
            $outflow = {x} * volume if {x}[1] - {x} > same else 0
    """))
    a, b = total(g, up, timeperiod), total(g, dn, timeperiod)
    return g.block(f"MFI {int(timeperiod)}", ("mfi",), f"if ok({a}):\n    $mfi = 100 * {a} / ({a} + {b}) if {a} + {b} >= 1 else 0")[0]


@one("RVOL")
def _rvol(g, timeperiod):
    return ratio(g, "rvol", V, g.let("usualvolume", f"{sma(g, V, timeperiod)}[1]"))


@one("RVWAP")
def _rvwap(g, n):
    return ratio(g, "rvwap", total(g, g.let("money", f"{typical(g)} * volume"), n), total(g, V, n), "nan")


@one("EFI")
def _efi(g, timeperiod):
    return ema(g, g.let("force", f"{move(g)} * volume"), timeperiod)


def anchored(g, key):
    x = typical(g)
    return g.once(("vwap", key), lambda: g.block(f"VWAP : {key}", ("paid", "traded", "vwap"), f"""
        if ok({key}[1]) and {key}[1] == {key}:
            $paid = $paid[1] + {x} * volume
            $traded = $traded[1] + volume
        else:
            $paid = {x} * volume
            $traded = volume
        if $traded > 0:
            $vwap = $paid / $traded
    """)[2])


def day(g):
    """Number of the day that is traded, like extra.trading_day: a Sunday evening that opens after a closed Saturday belongs to Monday."""
    return g.once(("tradingday", 0), lambda: g.block("DAY : a Sunday evening goes with Monday", ("sundayopen", "tradingday"), """
        $sundayopen = 0
        if utc_day + 3 - 7 * floor((utc_day + 3) / 7) == 6 and ok(utc_day[1]):
            if utc_day[1] == utc_day:
                $sundayopen = $sundayopen[1]
            elif 1440 * (utc_day - utc_day[1]) + utc_minute - utc_minute[1] > 1440:
                $sundayopen = 1
        $tradingday = utc_day + $sundayopen
    """)[1])


def week(g):
    d = day(g)
    return g.let("week", f"floor(({d} + 3) / 7)")


@one("VWAP")
def _vwap(g):
    return anchored(g, day(g))


@one("WEEKVWAP")
def _week_vwap(g):
    return whole(g, week(g), [anchored(g, week(g))], 0)[0]


@one("MONTHVWAP")
def _month_vwap(g):
    return whole(g, "utc_month", [anchored(g, "utc_month")], 0)[0]


# ---------------------------------------------------------------- prices, time and levels

for _n, _x in {"AVGPRICE": "(open + high + low + close) / 4", "MEDPRICE": "(high + low) / 2", "TYPPRICE": "(high + low + close) / 3", "WCLPRICE": "(high + low + 2 * close) / 4"}.items():
    KERNELS[_n] = lambda g, x=_x: (g.let("price", x),)


@kernel("HA")
def _heikin(g):
    c = g.let("haclose", "(open + high + low + close) / 4")
    o = g.block("HEIKIN ASHI", ("haopen",), f"$haopen = ($haopen[1] + {c}[1]) / 2 if ok($haopen[1]) else (open + close) / 2")[0]
    return o, g.let("hahigh", f"max(high, max({o}, {c}))"), g.let("halow", f"min(low, min({o}, {c}))"), c


@one("HOUR")
def _hour(g):
    return g.let("hour", "floor(utc_minute / 60)")


@one("WEEKDAY")
def _weekday(g):
    return g.let("weekday", "utc_day + 3 - 7 * floor((utc_day + 3) / 7)")


def previous(g, key):
    """Open, high, low and close of the last finished day, week or month."""
    return g.once(("previous", key), lambda: g.block(f"PREVIOUS PERIOD : {key}", ("nowopen", "nowhigh", "nowlow", "oldopen", "oldhigh", "oldlow", "oldclose"), f"""
        if ok({key}[1]) and {key}[1] == {key}:
            $nowopen = $nowopen[1]
            $nowhigh = max($nowhigh[1], high)
            $nowlow = min($nowlow[1], low)
            $oldopen = $oldopen[1]
            $oldhigh = $oldhigh[1]
            $oldlow = $oldlow[1]
            $oldclose = $oldclose[1]
        else:
            $oldopen = $nowopen[1]
            $oldhigh = $nowhigh[1]
            $oldlow = $nowlow[1]
            $oldclose = close[1]
            $nowopen = open
            $nowhigh = high
            $nowlow = low
    """))


def whole(g, key, xs, back):
    """Empty while the values rest on a week or a month whose start is missing from the data, like extra.whole: the first bar must come on day 1 or 2 of the week, on day 1 to 5 of the month."""
    if key == "utc_month":  # day of the month from the number of days since 1970, by years that begin in March
        d = g.once(("era", 0), lambda: g.block("DAY OF THE MONTH", ("era", "yearofera", "dayofyear", "monthday"), """
            $era = utc_day + 719468 - 146097 * floor((utc_day + 719468) / 146097)
            $yearofera = floor(($era - floor($era / 1460) + floor($era / 36524) - floor($era / 146096)) / 365)
            $dayofyear = $era - (365 * $yearofera + floor($yearofera / 4) - floor($yearofera / 100))
            $monthday = $dayofyear - floor((153 * floor((5 * $dayofyear + 2) / 153) + 2) / 5) + 1
        """)[3])
        fits = f"{d} <= 5"
    else:
        fits = f"{day(g)} + 3 - 7 * {key} <= 1"
    rank = g.once(("rank", key), lambda: g.block(f"WHOLE PERIODS : {key}", ("rank",), f"""
        if ok({key}[1]):
            $rank = $rank[1] if {key}[1] == {key} else $rank[1] + 1
        else:
            $rank = 1 if {fits} else 0
    """)[0])
    outs = [f"whole{i}" for i in range(len(xs))]
    return g.block("ONLY WHOLE PERIODS", tuple(outs), f"if {rank} >= {1 + back}:\n" + "\n".join(f"    ${o} = {x}" for o, x in zip(outs, xs, strict=True)))


KERNELS["PREVDAY"] = lambda g: previous(g, day(g))[4:]
KERNELS["PREVWEEK"] = lambda g: whole(g, week(g), previous(g, week(g))[4:], 1)
KERNELS["PREVMONTH"] = lambda g: whole(g, "utc_month", previous(g, "utc_month")[4:], 1)
KERNELS["DAYOPEN"] = lambda g: previous(g, day(g))[:1]
KERNELS["WEEKOPEN"] = lambda g: whole(g, week(g), previous(g, week(g))[:1], 0)
KERNELS["MONTHOPEN"] = lambda g: whole(g, "utc_month", previous(g, "utc_month")[:1], 0)
KERNELS["DAYRANGE"] = lambda g: previous(g, day(g))[1:3]


@kernel("PIVOT")
def _pivot(g):
    h, low, c = previous(g, day(g))[4:]
    p = g.let("pivot", f"({h} + {low} + {c}) / 3")
    return p, *(g.let("level", x) for x in (f"2 * {p} - {low}", f"{p} + {h} - {low}", f"{h} + 2 * ({p} - {low})", f"2 * {p} - {h}", f"{p} - {h} + {low}", f"{low} - 2 * ({h} - {p})"))


@kernel("SWING")
def _swing(g, n):
    n = max(1, int(n))
    a, b = peak(g, H, 2 * n + 1), peak(g, L, 2 * n + 1, False)
    return g.block(f"SWINGS {n}", ("swinghigh", "swinglow"), f"""
        $swinghigh = $swinghigh[1]
        $swinglow = $swinglow[1]
        if ok({a}):
            if high[{n}] == {a}:
                $swinghigh = high[{n}]
            if low[{n}] == {b}:
                $swinglow = low[{n}]
    """)


@kernel("SESSION")
def _session(g, start, end):
    a, b = number(60 * start), number(60 * end)
    if start <= end:
        inside, day = f"utc_minute >= {a} and utc_minute < {b}", "utc_day"
    else:
        inside, day = f"utc_minute >= {a} or utc_minute < {b}", f"utc_day - (1 if utc_minute < {b} else 0)"
    return g.block(f"SESSION {start:g} h - {end:g} h UTC", ("sessionday", "sessionhigh", "sessionlow"), f"""
        $sessionday = $sessionday[1]
        $sessionhigh = $sessionhigh[1]
        $sessionlow = $sessionlow[1]
        if {inside}:
            d: float = {day}
            if ok($sessionday) and $sessionday == d:
                $sessionhigh = max($sessionhigh, high)
                $sessionlow = min($sessionlow, low)
            else:
                $sessionhigh = high
                $sessionlow = low
            $sessionday = d
    """)[1:]


@kernel("OPENRANGE")
def _open_range(g, start, minutes):
    a, wide = number(60 * start), number(60 * start + max(minutes, g.minutes))
    return g.block(f"OPENING RANGE {start:g} h UTC, {minutes:g} min", ("rangehigh", "rangelow", "opening", "bottom"), f"""
        if ok(utc_day[1]) and utc_day[1] == utc_day:
            $rangehigh = $rangehigh[1]
            $rangelow = $rangelow[1]
        if utc_minute >= {a} and utc_minute < {wide}:
            $rangehigh = max($rangehigh, high) if ok($rangehigh) else high
            $rangelow = min($rangelow, low) if ok($rangelow) else low
        if utc_minute + {g.minutes} >= {wide}:
            $opening = $rangehigh
            $bottom = $rangelow
    """)[2:]


def opening(g, city, start, minutes):
    """High and low of the first minutes after an opening, on the clock of the city, once they are over."""
    if g.minutes > 240:
        raise Unsupported("range d'ouverture au-delà du 4 heures")
    wide = number(max(min(max(int(minutes), 1), 720), g.minutes))
    m = g.let("since", f"{city}_minute - {start} + (1440 if {city}_minute < {start} else 0)")
    d = g.let("sessionkey", f"{city}_day - (1 if {city}_minute < {start} else 0)")
    return g.once(("opening", city, start, wide), lambda: g.block(f"OPENING RANGE {city} {start // 60} h {start % 60:02d}, {wide} min", ("rangehigh", "rangelow", "opening", "bottom"), f"""
        if ok({d}[1]) and {d}[1] == {d}:
            $rangehigh = $rangehigh[1]
            $rangelow = $rangelow[1]
        if {m} < {wide}:
            $rangehigh = max($rangehigh, high) if ok($rangehigh) else high
            $rangelow = min($rangelow, low) if ok($rangelow) else low
        if {m} + {g.minutes} >= {wide}:
            $opening = $rangehigh
            $bottom = $rangelow
    """))[2:]


for _n, _p in {"ORBNY": ("ny", 570), "ORBLONDON": ("london", 480), "ORBFRANKFURT": ("berlin", 480), "ORBASIA": ("ny", 1200), "ORBGLOBEX": ("ny", 1080)}.items():
    KERNELS[_n] = lambda g, minutes, p=_p: opening(g, *p, minutes)
KERNELS["IB"] = lambda g: opening(g, "ny", 570, 60)


@one("ORBMID")
def _orb_middle(g, minutes):
    a, b = opening(g, "ny", 570, minutes)
    return g.let("rangemid", f"({a} + {b}) / 2")


@one("STREAK")
def _streak(g):
    return g.block("BARS IN A ROW", ("streak",), """
        $streak = 0
        if ok(close[1]):
            if close > close[1]:
                $streak = max($streak[1], 0) + 1
            elif close < close[1]:
                $streak = min($streak[1], 0) - 1
    """)[0]


@one("INSIDE")
def _inside(g):
    return g.block("INSIDE BAR", ("inside",), "$inside = 1 if ok(close[1]) and high < high[1] and low > low[1] else 0")[0]


@one("OUTSIDE")
def _outside(g):
    return g.block("OUTSIDE BAR", ("outside",), "$outside = 1 if ok(close[1]) and high > high[1] and low < low[1] else 0")[0]


# ---------------------------------------------------------------- candle patterns

def usual(g, kind):
    """Usual size, on the bars before the one measured, with the default candle settings of the terminal."""
    x, n = {"body": ("abs(close - open)", 10), "range": ("high - low", 10), "range5": ("high - low", 5), "shadow": ("(high - low - abs(close - open)) / 2", 10)}[kind]
    s = sma(g, g.let("size", x), n)
    return g.let(f"usual{kind}", f"{s}[1]")


def candle(name, count, rule, **scale):
    """rule: text, with {body}, {range}, {near}, {far}, {equal} and {tuft} for the usual sizes. o0 is the open of this bar, o1 of the bar before..."""
    def fn(g, penetration=0.0):
        u = {k: usual(g, k) for k in ("body", "range", "range5", "shadow") if k in rule}
        warm = count - 1 + (10 if u.keys() - {"range5"} else 5 if u else 1)
        code = [f"if bar >= {warm}:"]
        for k in range(count - 1, -1, -1):
            at = f"[{k}]" if k else ""
            for part, x in {"o": f"open{at}", "h": f"high{at}", "l": f"low{at}", "c": f"close{at}", "b": f"abs(close{at} - open{at})", "t": f"max(close{at}, open{at})",
                "w": f"min(close{at}, open{at})",
                            "u": f"high{at} - max(close{at}, open{at})", "d": f"min(close{at}, open{at}) - low{at}", "s": f"1 if close{at} >= open{at} else -1"}.items():
                if f"{part}{k}" in rule.replace("(", " ").replace(")", " ").replace("-", " ").split():
                    code.append(f"    {part}{k}: float = {x}")
        text = rule
        for k, v in u.items():
            for i in range(count):
                text = text.replace(f"{k}@{i}", f"{v}[{i}]" if i else v)
        return g.block(name, ("bars", "candle"), "$bars = $bars[1] + 1 if ok($bars[1]) else 0\n$candle = 0\n" + "\n".join(code).replace("bar >=",
            "$bars >=") + f"\n    $candle = {text.replace('PEN', number(penetration))}")[1:]
    KERNELS[name] = fn


_SMALL_UP = "d0 > b0 and u0 < 0.1 * range@0"      # long lower shadow, almost none above
_SMALL_DN = "u0 > b0 and d0 < 0.1 * range@0"
candle("CDLDOJI", 1, "100 if b0 <= 0.1 * range@0 else 0")
candle("CDLDRAGONFLYDOJI", 1, "100 if b0 <= 0.1 * range@0 and u0 < 0.1 * range@0 and d0 > 0.1 * range@0 else 0")
candle("CDLGRAVESTONEDOJI", 1, "100 if b0 <= 0.1 * range@0 and d0 < 0.1 * range@0 and u0 > 0.1 * range@0 else 0")
candle("CDLLONGLEGGEDDOJI", 1, "100 if b0 <= 0.1 * range@0 and ( u0 > b0 or d0 > b0 ) else 0")
candle("CDLMARUBOZU", 1, "100 * s0 if b0 > body@0 and u0 < 0.1 * range@0 and d0 < 0.1 * range@0 else 0")
candle("CDLSPINNINGTOP", 1, "100 * s0 if b0 < body@0 and u0 > b0 and d0 > b0 else 0")
candle("CDLHIGHWAVE", 1, "100 * s0 if b0 < body@0 and u0 > 2 * b0 and d0 > 2 * b0 else 0")
candle("CDLBELTHOLD", 1, "100 * s0 if b0 > body@0 and ( s0 > 0 and d0 < 0.1 * range@0 or s0 < 0 and u0 < 0.1 * range@0 ) else 0")
candle("CDLCLOSINGMARUBOZU", 1, "100 * s0 if b0 > body@0 and ( s0 > 0 and u0 < 0.1 * range@0 or s0 < 0 and d0 < 0.1 * range@0 ) else 0")
candle("CDLHAMMER", 2, f"100 if b0 < body@0 and {_SMALL_UP} and w0 <= l1 + 0.2 * range5@1 else 0")
candle("CDLHANGINGMAN", 2, f"-100 if b0 < body@0 and {_SMALL_UP} and w0 >= h1 - 0.2 * range5@1 else 0")
candle("CDLINVERTEDHAMMER", 2, f"100 if b0 < body@0 and {_SMALL_DN} and t0 < w1 else 0")
candle("CDLSHOOTINGSTAR", 2, f"-100 if b0 < body@0 and {_SMALL_DN} and w0 > t1 else 0")
candle("CDLENGULFING", 2, "( 100 * s0 if o0 != c1 and c0 != o1 else 80 * s0 ) if s1 != s0 and ( c0 - o1 ) * s0 >= 0 and ( o0 - c1 ) * s0 <= 0 and ( c0 != o1 or o0 != c1 ) else 0")
candle("CDLHARAMI", 2, "( -100 * s1 if t0 < t1 and w0 > w1 else -80 * s1 ) if b1 > body@1 and b0 <= body@0 and t0 <= t1 and w0 >= w1 else 0")
candle("CDLHARAMICROSS", 2, "( -100 * s1 if t0 < t1 and w0 > w1 else -80 * s1 ) if b1 > body@1 and b0 <= 0.1 * range@0 and t0 <= t1 and w0 >= w1 else 0")
candle("CDLPIERCING", 2, "100 if s1 < 0 and b1 > body@1 and s0 > 0 and b0 > body@0 and o0 < l1 and c0 < o1 and c0 > c1 + 0.5 * b1 else 0")
candle("CDLDARKCLOUDCOVER", 2, "-100 if s1 > 0 and b1 > body@1 and s0 < 0 and o0 > h1 and c0 > o1 and c0 < c1 - PEN * b1 else 0")
candle("CDLMORNINGSTAR", 3, "100 if s2 < 0 and b2 > body@2 and b1 <= body@1 and t1 < w2 and b0 > body@0 and s0 > 0 and c0 > c2 + PEN * b2 else 0")
candle("CDLEVENINGSTAR", 3, "-100 if s2 > 0 and b2 > body@2 and b1 <= body@1 and w1 > t2 and b0 > body@0 and s0 < 0 and c0 < c2 - PEN * b2 else 0")
candle("CDLMORNINGDOJISTAR", 3, "100 if s2 < 0 and b2 > body@2 and b1 <= 0.1 * range@1 and t1 < w2 and b0 > body@0 and s0 > 0 and c0 > c2 + PEN * b2 else 0")
candle("CDLEVENINGDOJISTAR", 3, "-100 if s2 > 0 and b2 > body@2 and b1 <= 0.1 * range@1 and w1 > t2 and b0 > body@0 and s0 < 0 and c0 < c2 - PEN * b2 else 0")
candle("CDL3OUTSIDE", 3, "100 * s1 if s2 != s1 and ( c1 - o2 ) * s1 > 0 and ( o1 - c2 ) * s1 < 0 and ( c0 - c1 ) * s1 > 0 else 0")
candle("CDL3INSIDE", 3, "-100 * s2 if b2 > body@2 and b1 <= body@1 and t1 < t2 and w1 > w2 and s0 != s2 and ( c0 - o2 ) * s2 < 0 else 0")
