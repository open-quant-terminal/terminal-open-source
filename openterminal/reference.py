"""Second, independent implementation of the common indicators, written from their definitions with pandas only.

The indicator sheet compares both: if they agree, the curve on the chart is the indicator it claims to be.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import derived, extra, packs
from .derived_ref import REF as DERIVED
from .indicators import _PERIOD, CATALOG
from .reference_concepts import CONCEPTS
from .reference_extra import EXTRA, by_day
from .reference_flow import FLOW
from .reference_more import REF as MORE

S = pd.Series


def _ema(x: S, n: float, alpha: float | None = None) -> S:
    """Exponential average started with the simple average of the first n values."""
    n, first = int(n), x.first_valid_index() or 0
    y = x.copy()
    seed = first + n - 1
    y.iloc[:seed] = np.nan
    if seed < len(x):
        y.iloc[seed] = x.iloc[first:seed + 1].mean()
    return y.ewm(alpha=alpha or 2 / (n + 1), adjust=False, ignore_na=True).mean().where(np.arange(len(x)) >= seed)


def _wma(x: S, n: int) -> S:
    w = np.arange(1, n + 1)
    return x.rolling(n).apply(lambda v: v @ w / w.sum(), raw=True)


def _line(x: S, n: int) -> tuple[S, S]:
    """Least squares: slope and value at the start of the window."""
    t = np.arange(n) - (n - 1) / 2
    slope = x.rolling(n).apply(lambda v: v @ t / (t @ t), raw=True)
    return slope, x.rolling(n).mean() - slope * (n - 1) / 2


def _tr(d) -> S:
    p = d.close.shift()
    return pd.concat([d.high - d.low, (d.high - p).abs(), (d.low - p).abs()], axis=1).max(axis=1).where(p.notna())


def _dm(d, n: int) -> tuple[S, S, S]:
    up, dn = d.high.diff(), -d.low.diff()
    wild = {}
    for k, v in {"p": up.where((up > dn) & (up > 0), 0.0), "m": dn.where((dn > up) & (dn > 0), 0.0), "t": _tr(d)}.items():
        wild[k] = _ema(v.where(up.notna()), n, 1 / n)
    return 100 * wild["p"] / wild["t"], 100 * wild["m"] / wild["t"], wild["t"]


def _macd(x: S, f: int, s: int, g: int):
    m = _ema(x, f) - _ema(x, s)
    sig = _ema(m, g)
    return m, sig, m - sig


def _rsi(x: S, n: int) -> S:
    c = x.diff()
    up, dn = _ema(c.clip(lower=0), n, 1 / n), _ema(-c.clip(upper=0), n, 1 / n)
    return 100 * up / (up + dn)


def _correl(d, n):
    """High against low. A side that did not move has no correlation: 0, as in TA-Lib."""
    still = (d.high.rolling(n).max() == d.high.rolling(n).min()) | (d.low.rolling(n).max() == d.low.rolling(n).min())
    return d.high.rolling(n).corr(d.low).mask(still, 0.0)


def _typ(d) -> S:
    return (d.high + d.low + d.close) / 3


def _flow(d) -> S:
    span = d.high - d.low
    return ((2 * d.close - d.high - d.low) / span.where(span > 0)).fillna(0) * d.volume


def _avg(x: S, n: float, kind: float = 0) -> S:
    """Average of the requested type. Types without a second version are reported as such, never guessed."""
    n = int(n)
    known = {0: lambda: x.rolling(n).mean(), 1: lambda: _ema(x, n), 2: lambda: _wma(x, n), 13: lambda: _ema(x, n, 1 / n)}
    if int(kind) not in known:
        raise NotImplementedError
    return known[int(kind)]()


def _bands(d, p):
    if p.get("matype"):
        raise NotImplementedError
    m, s = d.close.rolling(p["timeperiod"]).mean(), d.close.rolling(p["timeperiod"]).std(ddof=0)
    return m + p["nbdevup"] * s, m, m - p["nbdevdn"] * s


def _mfi(d, n):
    raw, up = _typ(d) * d.volume, _typ(d).diff()
    up = up.mask(up.abs() <= 1e-9 * _typ(d).abs(), 0)
    a, b = raw.where(up > 0, 0).rolling(n).sum(), raw.where(up < 0, 0).rolling(n).sum()
    return (100 * a / (a + b)).where(up.notna().rolling(n).sum() == n)


def _cci(d, n):
    x = _typ(d)
    return (x - x.rolling(n).mean()) / (0.015 * x.rolling(n).apply(lambda v: np.abs(v - v.mean()).mean(), raw=True))


def _aroon(d, n):
    return (d.low.rolling(n + 1).apply(lambda v: 100 * (n - np.argmin(v[::-1])) / n, raw=True),
            d.high.rolling(n + 1).apply(lambda v: 100 * (n - np.argmax(v[::-1])) / n, raw=True))


def _ultosc(d, p):
    pc = d.close.shift()
    low = pd.concat([d.low, pc], axis=1).min(axis=1)
    bp, tr = (d.close - low).where(pc.notna()), _tr(d)
    r = [bp.rolling(p[f"timeperiod{i}"]).sum() / tr.rolling(p[f"timeperiod{i}"]).sum() for i in (1, 2, 3)]
    return 100 * (4 * r[0] + 2 * r[1] + r[2]) / 7


def _trima(x, n):
    a, b = ((n + 1) // 2, (n + 1) // 2) if n % 2 else (n // 2, n // 2 + 1)
    return x.rolling(a).mean().rolling(b).mean()


def _adx(d, n):
    p, m, _ = _dm(d, n)
    return _ema(100 * (p - m).abs() / (p + m), n, 1 / n)


def _dema(x, n):
    e = _ema(x, n)
    return 2 * e - _ema(e, n)


def _tema(x, n):
    a = _ema(x, n)
    b = _ema(a, n)
    return 3 * a - 3 * b + _ema(b, n)


def _donchian(d, n):
    up, dn = d.high.rolling(n).max(), d.low.rolling(n).min()
    return up, (up + dn) / 2, dn


def _keltner(d, n, k):
    m, a = _ema(d.close, n), _ema(_tr(d), n, 1 / n)
    return m + k * a, m, m - k * a


def _ichimoku(d, p):
    def mid(n):
        return (d.high.rolling(n).max() + d.low.rolling(n).min()) / 2
    a, b = mid(p["conversion"]), mid(p["base"])
    return a, b, ((a + b) / 2).shift(p["base"]), mid(p["span"]).shift(p["base"])


def _vwap(d):
    day = d.timestamp.dt.floor("D")
    return (_typ(d) * d.volume).groupby(day).cumsum() / d.volume.groupby(day).cumsum()


def _stoch(d, n, x=None):
    hi, lo, c = (d.high, d.low, d.close) if x is None else (x, x, x)
    a, b = lo.rolling(int(n)).min(), hi.rolling(int(n)).max()
    return (100 * (c - a) / (b - a)).mask(b == a, 0.0)  # no range: 0, as in TA-Lib


def _stoch_slow(d, p):
    k = _avg(_stoch(d, p["fastk_period"]), p["slowk_period"], p["slowk_matype"])
    return k, _avg(k, p["slowd_period"], p["slowd_matype"])


def _stochf(d, p, x=None):
    k = _stoch(d, p["fastk_period"], x)
    return k, _avg(k, p["fastd_period"], p["fastd_matype"])


def _kdj(d, p):
    k, dd = _stoch_slow(d, p)
    return k, dd, 3 * k - 2 * dd


def _dm_raw(d, n):
    p, m, t = _dm(d, n)
    return p * t * n / 100, m * t * n / 100


def _dx(d, n):
    p, m, _ = _dm(d, n)
    return 100 * (p - m).abs() / (p + m)


def _macd_types(d, p):
    m = _avg(d.close, p["fastperiod"], p["fastmatype"]) - _avg(d.close, p["slowperiod"], p["slowmatype"])
    s = _avg(m, p["signalperiod"], p["signalmatype"])
    return m, s, m - s


def _macd_fixed(d, p):
    m = _ema(d.close, 12, 0.15) - _ema(d.close, 26, 0.075)
    s = _ema(m, p["signalperiod"])
    return m, s, m - s


def _macdv(d, p):
    m = 100 * (_ema(d.close, p["fastperiod"]) - _ema(d.close, p["slowperiod"])) / _ema(_tr(d), p["slowperiod"], 1 / p["slowperiod"])
    s = _ema(m, p["signalperiod"])
    return m, s, m - s


def _ao(d, p):
    mid = (d.high + d.low) / 2
    return mid.rolling(p["fastperiod"]).mean() - mid.rolling(p["slowperiod"]).mean()


def _gap(x, p, pct=False):
    a, b = _avg(x, p["fastperiod"], p["matype"]), _avg(x, p["slowperiod"], p["matype"])
    return 100 * (a / b - 1) if pct else a - b


def _roc(x, n):
    return 100 * x.pct_change(int(n))


def _kst(d, p):
    k = sum(i * _roc(d.close, p[f"roc{i}period"]).rolling(p[f"sma{i}period"]).mean() for i in (1, 2, 3, 4))
    return k, k.rolling(p["signalperiod"]).mean()


def _vortex(d, n):
    t = _tr(d).rolling(n).sum()
    return (d.high - d.low.shift()).abs().rolling(n).sum() / t, (d.low - d.high.shift()).abs().rolling(n).sum() / t


def _wad(d):
    c = d.close.shift()
    step = (d.close - np.minimum(d.low, c)).where(d.close > c, (d.close - np.maximum(d.high, c)).where(d.close < c, 0.0))
    return step.where(c.notna(), 0.0).cumsum()


def _acc(d, n):
    k = 4 * (d.high - d.low) / (d.high + d.low)
    return (d.high * (1 + k)).rolling(n).mean(), d.close.rolling(n).mean(), (d.low * (1 - k)).rolling(n).mean()


def _alligator(d, p):
    mid = (d.high + d.low) / 2
    return tuple(_ema(mid, p[f"{k}period"], 1 / p[f"{k}period"]).shift(int(p[f"{k}shift"])) for k in ("jaw", "teeth", "lips"))


def _gator(d, p):
    a, b, c = _alligator(d, p)
    return (a - b).abs(), -(b - c).abs()


def _alma(x, n, sigma, offset):
    w = np.exp(-((np.arange(n) - np.floor(offset * (n - 1))) ** 2) / (2 * (n / sigma) ** 2))
    return x.rolling(n).apply(lambda v: v @ w / w.sum(), raw=True)


def _chandelier(d, n, k):
    a = k * _ema(_tr(d), n, 1 / n)
    return d.high.rolling(n).max() - a, d.low.rolling(n).min() + a


def _kama(x, n):
    v, out = x.to_numpy(), np.full(len(x), np.nan)
    er = _er(x, n).fillna(1).to_numpy()
    last = v[n - 1] if len(v) >= n else np.nan
    for i in range(n, len(v)):
        last += (er[i] * (2 / 3 - 2 / 31) + 2 / 31) ** 2 * (v[i] - last)
        out[i] = last
    return S(out)


def _er(x, n):
    return x.diff(n).abs() / x.diff().abs().rolling(n).sum()


def _kc(d, p):
    m, a = _ema(_typ(d), p["timeperiod"]), _ema(_tr(d), p["atrperiod"], 1 / p["atrperiod"])
    return m + p["nbdev"] * a, m, m - p["nbdev"] * a


def _envelope(d, p):
    m = _avg(d.close, p["timeperiod"], p["matype"])
    return m * (1 + p["percentup"] / 100), m, m * (1 - p["percentdn"] / 100)


def _mcginley(x, n):
    v, out = x.to_numpy(), np.full(len(x), np.nan)
    last = v[:n].mean()
    for i in range(n, len(v)):
        last += (v[i] - last) / (n * (v[i] / last) ** 4)
        out[i] = last
    return S(out)


def _sar(d, p):
    """Wilder's parabolic stop."""
    h, low, acc, top = d.high.to_numpy(), d.low.to_numpy(), p["acceleration"], p["maximum"]
    out = np.full(len(h), np.nan)
    up = not (low[0] - low[1] > max(h[1] - h[0], 0))
    sar, ep, af = (low[0], h[1], acc) if up else (h[0], low[1], acc)
    for i in range(1, len(h)):
        if up and low[i] <= sar or not up and h[i] >= sar:
            up = not up
            sar = max(ep, h[i], h[i - 1]) if not up else min(ep, low[i], low[i - 1])
            ep, af = (h[i] if up else low[i]), acc
        elif i > 1 and (up and h[i] > ep or not up and low[i] < ep):
            ep, af = (h[i] if up else low[i]), min(top, af + acc)
        out[i] = sar
        sar += af * (ep - sar)
        sar = min(sar, low[i], low[i - 1]) if up else max(sar, h[i], h[i - 1])
    return S(out)


def _supertrend(d, n, k):
    mid, a, c = ((d.high + d.low) / 2).to_numpy(), k * _ema(_tr(d), n, 1 / n).to_numpy(), d.close.to_numpy()
    line, side = np.full(len(c), np.nan), np.full(len(c), np.nan)
    hi = lo = s = None
    for i in range(len(c)):
        if np.isnan(a[i]):
            continue
        up, dn = mid[i] + a[i], mid[i] - a[i]
        if hi is None:
            hi, lo, s = up, dn, 1
        else:
            up, dn = (up if up < hi or c[i - 1] > hi else hi), (dn if dn > lo or c[i - 1] < lo else lo)
            s = -1 if s == 1 and c[i] < dn else 1 if s == -1 and c[i] > up else s
            hi, lo = up, dn
        line[i], side[i] = (lo if s == 1 else hi), s
    return S(line), S(side)


def _t3(x, n, v):
    def g(y):
        e = _ema(y, n)
        return e * (1 + v) - _ema(e, n) * v
    return g(g(g(x)))


def _heikin(d):
    c, o = (d.open + d.high + d.low + d.close) / 4, d.open.to_numpy().copy()
    o[0] = (d.open[0] + d.close[0]) / 2
    for i in range(1, len(o)):
        o[i] = (o[i - 1] + c[i - 1]) / 2
    o = S(o)
    return o, pd.concat([d.high, o, c], axis=1).max(axis=1), pd.concat([d.low, o, c], axis=1).min(axis=1), c


def _volume_index(d, rising):
    move, dv = d.close.pct_change().fillna(0), d.volume.diff()
    return 1000 * (1 + move.where(dv > 0 if rising else dv < 0, 0)).cumprod()


def _swing(d, limit):
    pc, po = d.close.shift(), d.open.shift()
    a, b, e = (d.high - pc).abs(), (d.low - pc).abs(), (pc - po).abs()
    r = pd.Series(np.select([(a >= b) & (a >= d.high - d.low), (b >= a) & (b >= d.high - d.low)],
                            [a - b / 2 + e / 4, b - a / 2 + e / 4], d.high - d.low + e / 4))
    return 50 * (d.close - pc + (d.close - d.open) / 2 + (pc - po) / 4) / r * np.maximum(a, b) / limit


def _tsi(x, a, b):
    m = x.diff()
    return 100 * _ema(_ema(m, a), b) / _ema(_ema(m.abs(), a), b)


def _smi(d, p):
    hi, lo = d.high.rolling(p["timeperiod"]).max(), d.low.rolling(p["timeperiod"]).min()

    def twice(x):
        return _ema(_ema(x, p["slowperiod"]), p["fastperiod"])
    v = 100 * twice(d.close - (hi + lo) / 2) / (twice(hi - lo) / 2)
    return v, _ema(v, p["signalperiod"])


def _wavetrend(d, p):
    x = _typ(d)
    m = _ema(x, p["channelperiod"])
    w = _ema((x - m) / (0.015 * _ema((x - m).abs(), p["channelperiod"])), p["averageperiod"])
    return w, w.rolling(p["signalperiod"]).mean()


def _fractal(d, p):
    a, b = int(p["leftbars"]), int(p["rightbars"])
    n = a + b + 1
    top = d.high.rolling(n).apply(lambda v: v[a] > np.delete(v, a).max(), raw=True)
    bot = d.low.rolling(n).apply(lambda v: v[a] < np.delete(v, a).min(), raw=True)
    return 100 * (top == 1), 100 * (bot == 1)


def _corr_line(x, n):
    t = np.arange(n)
    return x.rolling(n).apply(lambda v: np.corrcoef(v, t)[0, 1], raw=True)


def _imi(d, n):
    g = d.close - d.open
    a, b = g.clip(lower=0).rolling(n).sum(), (-g).clip(lower=0).rolling(n).sum()
    return 100 * a / (a + b)


def _cmou(x, n):
    a, b = x.diff().clip(lower=0).rolling(n).sum(), (-x.diff()).clip(lower=0).rolling(n).sum()
    return 100 * (a - b) / (a + b)


def _vidya(x, n, m):
    v, k, out = x.to_numpy(), (_cmou(x, m).abs() / 100).to_numpy(), np.full(len(x), np.nan)
    last = v[m]
    for i in range(m + 1, len(v)):
        last += 2 / (n + 1) * k[i] * (v[i] - last)
        out[i] = last
    return S(out)


def _percent_b(d, p):
    up, _, dn = _bands(d, p)
    return (d.close - dn) / (up - dn)


def _bbw(d, p):
    up, m, dn = _bands(d, p)
    return 100 * (up - dn) / m


def _crsi(x, p):
    s, streak = np.zeros(len(x)), np.sign(x.diff().fillna(0)).to_numpy()
    for i in range(1, len(x)):
        s[i] = 0 if streak[i] == 0 else streak[i] + (s[i - 1] if s[i - 1] * streak[i] > 0 else 0)
    n = int(p["rankperiod"])
    rank = x.pct_change().rolling(n + 1).apply(lambda v: 100 * (v[:-1] < v[-1]).mean(), raw=True)
    return (_rsi(x, p["timeperiod"]) + _rsi(S(s), p["streakperiod"]) + rank) / 3


# name -> function(bars, parameters), same outputs and order as the main catalogue
REFERENCE = {
    "SMA": lambda d, p: d.close.rolling(p["timeperiod"]).mean(), "EMA": lambda d, p: _ema(d.close, p["timeperiod"]),
    "WMA": lambda d, p: _wma(d.close, p["timeperiod"]), "DEMA": lambda d, p: _dema(d.close, p["timeperiod"]),
    "TEMA": lambda d, p: _tema(d.close, p["timeperiod"]), "TRIMA": lambda d, p: _trima(d.close, p["timeperiod"]),
    "RMA": lambda d, p: _ema(d.close, p["timeperiod"], 1 / p["timeperiod"]),
    "HMA": lambda d, p: _wma(2 * _wma(d.close, p["n"] // 2) - _wma(d.close, p["n"]), int(p["n"] ** 0.5)),
    "VWMA": lambda d, p: (d.close * d.volume).rolling(p["timeperiod"]).sum() / d.volume.rolling(p["timeperiod"]).sum(),
    "BBANDS": _bands, "DONCHIAN": lambda d, p: _donchian(d, p["n"]), "KELTNER": lambda d, p: _keltner(d, p["n"], p["mult"]),
    "ICHIMOKU": _ichimoku, "VWAP": lambda d, p: _vwap(d),
    "MIDPOINT": lambda d, p: (d.close.rolling(p["timeperiod"]).max() + d.close.rolling(p["timeperiod"]).min()) / 2,
    "MIDPRICE": lambda d, p: (d.high.rolling(p["timeperiod"]).max() + d.low.rolling(p["timeperiod"]).min()) / 2,
    "RSI": lambda d, p: _rsi(d.close, p["timeperiod"]), "CMO": lambda d, p: 2 * _rsi(d.close, p["timeperiod"]) - 100,
    "MACD": lambda d, p: _macd(d.close, p["fastperiod"], p["slowperiod"], p["signalperiod"]),
    "MOM": lambda d, p: d.close.diff(p["timeperiod"]), "ROC": lambda d, p: 100 * d.close.pct_change(p["timeperiod"]),
    "ROCP": lambda d, p: d.close.pct_change(p["timeperiod"]), "ROCR": lambda d, p: d.close / d.close.shift(p["timeperiod"]),
    "ROCR100": lambda d, p: 100 * d.close / d.close.shift(p["timeperiod"]),
    "CCI": lambda d, p: _cci(d, p["timeperiod"]), "MFI": lambda d, p: _mfi(d, p["timeperiod"]),
    "WILLR": lambda d, p: -100 * (d.high.rolling(p["timeperiod"]).max() - d.close)
    / (d.high.rolling(p["timeperiod"]).max() - d.low.rolling(p["timeperiod"]).min()),
    "AROON": lambda d, p: _aroon(d, p["timeperiod"]), "AROONOSC": lambda d, p: _aroon(d, p["timeperiod"])[1] - _aroon(d, p["timeperiod"])[0],
    "ULTOSC": _ultosc, "BOP": lambda d, p: (d.close - d.open) / (d.high - d.low), "IBS": lambda d, p: (d.close - d.low) / (d.high - d.low),
    "PLUS_DI": lambda d, p: _dm(d, p["timeperiod"])[0], "MINUS_DI": lambda d, p: _dm(d, p["timeperiod"])[1], "ADX": lambda d, p: _adx(d, p["timeperiod"]),
    "TRANGE": lambda d, p: _tr(d), "ATR": lambda d, p: _ema(_tr(d), p["timeperiod"], 1 / p["timeperiod"]),
    "NATR": lambda d, p: 100 * _ema(_tr(d), p["timeperiod"], 1 / p["timeperiod"]) / d.close,
    "STDDEV": lambda d, p: p["nbdev"] * d.close.rolling(p["timeperiod"]).apply(np.std, raw=True), "VAR": lambda d, p: d.close.rolling(p["timeperiod"]).var(ddof=0),
    "MEDIAN": lambda d, p: d.close.rolling(p["timeperiod"]).median(),
    "ZSCORE": lambda d, p: (d.close - d.close.rolling(p["n"]).mean()) / d.close.rolling(p["n"]).std(),
    "REALVOL": lambda d, p: 100 * np.log(d.close).diff().rolling(p["n"]).std(),
    "LINEARREG_SLOPE": lambda d, p: _line(d.close, p["timeperiod"])[0], "LINEARREG_INTERCEPT": lambda d, p: _line(d.close, p["timeperiod"])[1],
    "LINEARREG": lambda d, p: _line(d.close, p["timeperiod"])[1] + _line(d.close, p["timeperiod"])[0] * (p["timeperiod"] - 1),
    "TSF": lambda d, p: _line(d.close, p["timeperiod"])[1] + _line(d.close, p["timeperiod"])[0] * p["timeperiod"],
    "LINEARREG_ANGLE": lambda d, p: np.degrees(np.arctan(_line(d.close, p["timeperiod"])[0])),
    "AVGPRICE": lambda d, p: (d.open + d.high + d.low + d.close) / 4, "MEDPRICE": lambda d, p: (d.high + d.low) / 2, "TYPPRICE": lambda d, p: _typ(d),
    "WCLPRICE": lambda d, p: (d.high + d.low + 2 * d.close) / 4, "AD": lambda d, p: _flow(d).cumsum(),
    "CMF": lambda d, p: _flow(d).rolling(p["timeperiod"]).sum() / d.volume.rolling(p["timeperiod"]).sum(),
    "OBV": lambda d, p: (np.sign(d.close.diff()).fillna(1) * d.volume).cumsum(),
    "MA": lambda d, p: _avg(d.close, p["timeperiod"], p["matype"]), "AO": _ao, "AC": lambda d, p: _ao(d, p) - _ao(d, p).rolling(p["signalperiod"]).mean(),
    "ADXR": lambda d, p: (_adx(d, p["timeperiod"]) + _adx(d, p["timeperiod"]).shift(p["timeperiod"] - 1)) / 2,
    "DX": lambda d, p: _dx(d, p["timeperiod"]), "PLUS_DM": lambda d, p: _dm_raw(d, p["timeperiod"])[0], "MINUS_DM": lambda d, p: _dm_raw(d, p["timeperiod"])[1],
    "APO": lambda d, p: _gap(d.close, p), "PPO": lambda d, p: _gap(d.close, p, True), "PVO": lambda d, p: _gap(d.volume, p, True),
    "MACDFIX": _macd_fixed, "MACDEXT": _macd_types, "MACDV": _macdv,
    "STOCH": _stoch_slow, "STOCHF": _stochf, "KDJ": _kdj, "STOCHRSI": lambda d, p: _stochf(d, p, _rsi(d.close, p["timeperiod"]).round(8)),
    "COPPOCK": lambda d, p: _wma(_roc(d.close, p["roc1period"]) + _roc(d.close, p["roc2period"]), p["wmaperiod"]), "KST": _kst,
    "TRIX": lambda d, p: _roc(_ema(_ema(_ema(d.close, p["timeperiod"]), p["timeperiod"]), p["timeperiod"]), 1),
    "TSI": lambda d, p: _tsi(d.close, p["firstperiod"], p["secondperiod"]), "SMI": _smi, "WAVETREND": _wavetrend,
    "ER": lambda d, p: _er(d.close, p["timeperiod"]), "VORTEX": lambda d, p: _vortex(d, p["timeperiod"]), "WAD": lambda d, p: _wad(d),
    "VHF": lambda d, p: (d.close.rolling(p["timeperiod"]).max() - d.close.rolling(p["timeperiod"]).min())
    / d.close.diff().abs().rolling(p["timeperiod"]).sum(),
    "CHOP": lambda d, p: 100 * np.log10(_tr(d).rolling(p["timeperiod"]).sum() / (d.high.rolling(p["timeperiod"]).max()
                                                                                 - d.low.rolling(p["timeperiod"]).min())) / np.log10(p["timeperiod"]),
    "CTI": lambda d, p: _corr_line(d.close, p["timeperiod"]),
    "ERI": lambda d, p: (d.high - _ema(d.close, p["timeperiod"]), d.low - _ema(d.close, p["timeperiod"])),
    "FOSC": lambda d, p: 100 * (d.close - REFERENCE["TSF"](d, p).shift()) / d.close, "FRACTAL": _fractal, "IMI": lambda d, p: _imi(d, p["timeperiod"]),
    "CMOU": lambda d, p: _cmou(d.close, p["timeperiod"]), "PSY": lambda d, p: 100 * (d.close.diff() > 0).rolling(p["timeperiod"]).mean(),
    "QSTICK": lambda d, p: (d.close - d.open).rolling(p["timeperiod"]).mean(), "SI": lambda d, p: _swing(d, p["limitmove"]),
    "ASI": lambda d, p: _swing(d, p["limitmove"]).cumsum(), "CRSI": lambda d, p: _crsi(d.close, p),
    "DPO": lambda d, p: d.close.shift(p["timeperiod"] // 2 + 1) - d.close.rolling(p["timeperiod"]).mean(),
    "ACCBANDS": lambda d, p: _acc(d, p["timeperiod"]), "ALLIGATOR": _alligator, "GATOR": _gator,
    "ALMA": lambda d, p: _alma(d.close, p["timeperiod"], p["sigma"], p["offset"]), "CE": lambda d, p: _chandelier(d, p["timeperiod"], p["multiplier"]),
    "KAMA": lambda d, p: _kama(d.close, p["timeperiod"]), "KC": _kc, "MAENV": _envelope, "MCGD": lambda d, p: _mcginley(d.close, p["timeperiod"]), "SAR": _sar,
    "SUPERTREND": lambda d, p: _supertrend(d, p["n"], p["mult"]), "T3": lambda d, p: _t3(d.close, p["timeperiod"], p["vfactor"]),
    "VIDYA": lambda d, p: _vidya(d.close, p["timeperiod"], p["cmoperiod"]),
    "ZLEMA": lambda d, p: _ema(2 * d.close - d.close.shift((p["timeperiod"] - 1) // 2), p["timeperiod"]), "HA": lambda d, p: _heikin(d),
    "AVGDEV": lambda d, p: d.close.rolling(p["timeperiod"]).apply(lambda v: np.abs(v - v.mean()).mean(), raw=True),
    "CORREL": lambda d, p: _correl(d, p["timeperiod"]), "SKEW": lambda d, p: d.close.rolling(p["timeperiod"]).skew(),
    "BETA": lambda d, p: d.high.pct_change().rolling(p["timeperiod"]).cov(d.low.pct_change()) / d.high.pct_change().rolling(p["timeperiod"]).var(),
    "KURTOSIS": lambda d, p: d.close.rolling(p["timeperiod"]).kurt(),
    "PERCENTILE": lambda d, p: d.close.rolling(p["timeperiod"]).quantile(p["percentile"] / 100, interpolation="lower"),
    "PERCENTRANK": lambda d, p: d.close.rolling(p["timeperiod"] + 1).apply(lambda v: 100 * (v[:-1] < v[-1]).mean(), raw=True),
    "SHARPE": lambda d, p: (d.close.pct_change().rolling(p["timeperiod"]).mean() - p["riskfreerate"] / p["annualization"])
    / d.close.pct_change().rolling(p["timeperiod"]).std() * p["annualization"] ** 0.5,
    "SORTINO": lambda d, p: d.close.pct_change().rolling(p["timeperiod"]).mean()
    / (d.close.pct_change().clip(upper=0) ** 2).rolling(p["timeperiod"]).mean() ** 0.5 * p["annualization"] ** 0.5,
    "ADR": lambda d, p: (d.high - d.low).rolling(p["timeperiod"]).mean(), "BBW": _bbw, "PERCENTB": _percent_b,
    "CVI": lambda d, p: _roc(_ema(d.high - d.low, p["timeperiod"]), p["rocperiod"]),
    "MASSI": lambda d, p: (_ema(d.high - d.low, p["fastperiod"]) / _ema(_ema(d.high - d.low, p["fastperiod"]), p["fastperiod"])).rolling(p["slowperiod"]).sum(),
    "ROGERSSATCHELL": lambda d, p: (np.log(d.high / d.close) * np.log(d.high / d.open) + np.log(d.low / d.close) * np.log(d.low / d.open))
    .rolling(p["timeperiod"]).mean() ** 0.5 * p["annualization"] ** 0.5,
    "ULCER_ROLL": lambda d, p: ((100 * (d.close / d.close.rolling(p["timeperiod"]).max() - 1)) ** 2).rolling(p["timeperiod"]).mean() ** 0.5,
    "ULCER": lambda d, p: d.close.rolling(p["timeperiod"]).apply(lambda v: ((100 * (v / np.maximum.accumulate(v) - 1)) ** 2).mean() ** 0.5, raw=True),
    "ADOSC": lambda d, p: _flow(d).cumsum().ewm(span=p["fastperiod"], adjust=False).mean() - _flow(d).cumsum().ewm(span=p["slowperiod"], adjust=False).mean(),
    "EFI": lambda d, p: _ema(d.close.diff() * d.volume, p["timeperiod"]), "MARKETFI": lambda d, p: (d.high - d.low) / d.volume,
    "EMV": lambda d, p: (((d.high + d.low) / 2).diff() * (d.high - d.low) * p["volumedivisor"] / d.volume).rolling(p["timeperiod"]).mean(),
    "NVI": lambda d, p: _volume_index(d, False), "PVI": lambda d, p: _volume_index(d, True),
    "PVT": lambda d, p: (d.close.pct_change().fillna(0) * d.volume).cumsum(),
    "RVOL": lambda d, p: d.volume / d.volume.shift().rolling(p["timeperiod"]).mean(),
}


REFERENCE.update(EXTRA)
REFERENCE.update(FLOW | CONCEPTS | packs.references())
REFERENCE.update({k: f for k, f in MORE.items() if k not in REFERENCE})
# These count in days or weeks: the few hours of a Sunday evening go with Monday.
REFERENCE.update({k: by_day(REFERENCE[k]) for k in """
    VWAP PIVOT PIVOTFIB CAMARILLA WOODIE DEMARK PREVDAY PREVWEEK DAYOPEN WEEKOPEN DAYRANGE WEEKVWAP VWAPBANDS TWAP DAILYMA ADRTARGET EXPMOVE GAPFILL OOPS
    EIGHTYTWENTY MONDAYREVERSAL TURNTUESDAY WEEKBIAS""".split()})


def _made(base: str, key: str, outs: tuple[int, ...]):
    """A reading of derived.py from its second version, on the second version of the indicator it is made on."""
    read = extra.whole(lambda d, **p: (v if isinstance(v := REFERENCE[base](d, p), tuple) else (v,)), *_PERIOD[base]) if base in _PERIOD else REFERENCE[base]

    def f(d, p):
        own = {k: v for k, v in p.items() if k not in derived.READINGS[key].params}

        def get(scale=1, df=None):
            q = derived.scaled({**CATALOG[base].params, **own}, scale)
            v = read(d if df is None else df, **q) if base in _PERIOD else read(d if df is None else df, q)
            v = v if isinstance(v, tuple) else (v,)
            v = [np.asarray(v[o], "float64").tolist() for o in outs]
            if base in ("MINUS_DI", "MINUS_DM", "TDSETUP") and key in ("TURN", "EXIT", "RECORD", "DIV") or base == "CDLGRAVESTONEDOJI":  # see derived.twist
                v = [[-x for x in y] for y in v]
            if base == "ATRBANDS" and key == "PLACE":
                v = [[np.nan, *y[:-1]] for y in v]
            return tuple(np.array(y, "float64") for y in v)
        return DERIVED[key](d, get, p)
    return f


REFERENCE.update({n: _made(*b) for n, b in derived.BASE.items() if b[0] in REFERENCE})


def compare(name: str, df: pd.DataFrame, params: dict, values: tuple[np.ndarray, ...]) -> dict | None:
    """Largest gap between both versions, relative to the size of the values. None when there is no second version."""
    if name not in REFERENCE:
        return None
    try:
        other = REFERENCE[name](df.reset_index(drop=True), params)
    except (NotImplementedError, ZeroDivisionError):  # no volume at all: nothing to compare
        return None
    other = other if isinstance(other, tuple) else (other,)
    worst, points = 0.0, 0
    for a, b in zip(values, other, strict=True):
        b = np.asarray(b, "float64")
        ok = np.isfinite(a) & np.isfinite(b)
        ok[:len(ok) // 3] = False  # both may start differently: compare once warmed up
        if not ok.any():
            continue
        scale = max(float(np.abs(a[ok]).mean()), 1e-12)
        worst, points = max(worst, float(np.abs(a[ok] - b[ok]).max() / scale)), points + int(ok.sum())
    if not points and not any(np.isfinite(np.asarray(v, float)).any() for v in (*values, *other)):  # an opening range on daily bars: both have nothing to say
        return None
    return {"gap": worst, "points": points, "ok": points > 0 and worst < 1e-5}
