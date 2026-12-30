"""Indicator catalogue: every TA-Lib function plus a few that TA-Lib lacks.

Rule for all of them: the value at bar i uses bars 0..i only (checked by tests/test_indicators.py).
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import talib
from numba import njit
from talib import abstract

from . import concepts, derived, extra, orderflow, packs, smc

# Element-wise maths and helpers, useless as chart indicators.
_SKIP_GROUPS = {"Math Operators", "Math Transform"}
_ON_PRICE = {"LINEARREG", "TSF", "LINEARREG_INTERCEPT", "MEDIAN", "PERCENTILE"}
_SKIP = {"MAVP"}  # needs a second user series


@dataclass(frozen=True)
class Indicator:
    name: str
    label: str
    group: str
    params: dict[str, float]
    outputs: tuple[str, ...]
    overlay: bool
    compute: Callable[..., tuple[np.ndarray, ...]]
    off_price: tuple[str, ...] = ()  # outputs of an overlay that are flags, not prices


def _talib(name: str) -> Indicator:
    info = abstract.Function(name).info

    def values(df: pd.DataFrame, **params):
        if name == "FRAMA" and "timeperiod" in params:  # its window is cut in two halves: even lengths only
            params["timeperiod"] = max(4, int(params["timeperiod"]) // 2 * 2)
        if name == "ALMA" and "offset" in params:  # a place inside the window, from 0 to 1
            params["offset"] = min(max(float(params["offset"]), 0.0), 1.0)
        fn = abstract.Function(name)
        arrays = {c: df[c].to_numpy("float64") for c in ("open", "high", "low", "close", "volume")}
        if name == "GATOR":  # built on the Alligator as drawn, shift included
            jaw, teeth, lips = CATALOG["ALLIGATOR"].compute(df, **params)
            return np.abs(jaw - teeth), -np.abs(teeth - lips)
        if name in _CLEAN:
            return _CLEAN[name](df, {**info["parameters"], **params})
        out = fn(arrays, **params)
        out = tuple(np.asarray(o, "float64") for o in (out if isinstance(out, (list, tuple)) else [out]))
        # Extended SAR marks short trades with a minus sign: the level itself is the absolute value.
        if name == "ALLIGATOR":  # TA-Lib leaves the forward shift to the chart: applied here, so that rules and chart agree
            p = {**info["parameters"], **params}
            return tuple(pd.Series(o).shift(int(p[f"{k}shift"])).to_numpy() for k, o in zip(("jaw", "teeth", "lips"), out, strict=True))
        return tuple(np.abs(o) for o in out) if name == "SAREXT" else out

    def compute(df: pd.DataFrame, **params):
        return (extra.steady(values, name in _DUST_PRICE) if name in _DUST_PRICE | _DUST_UNIT else values)(df, **params)

    overlay = (info["group"] in ("Overlap Studies", "Price Transform") or name in _ON_PRICE) and name != "AVGDEV"
    return Indicator(name, info["display_name"].split(":")[0].strip(), info["group"], dict(info["parameters"]), tuple(info["output_names"]), overlay, compute,
                     ("trend", "pivotidx") if name == "ZIGZAG" else ())


# TA-Lib functions whose answer hangs on the last decimal when a price falls exactly on a threshold: same formulas, equality counted as equality.

def _ten(x):
    """Ten digits: prices equal but for the rounding of the machine become equal."""
    unit = 10.0 ** (9 - np.floor(np.log10(np.maximum(np.abs(x), 1e-300))))
    return np.round(x * unit) / unit


def _mfi(df, p):
    t = _ten(sum(_arr(df, "high", "low", "close")) / 3)  # an unchanged typical price is no flow
    return talib.MFI(t, t, t, *_arr(df, "volume"), int(p["timeperiod"])),


def _correl(df, p):
    h, low = _arr(df, "high", "low")
    n = int(p["timeperiod"])
    still = (_roll(h, n, "max") == _roll(h, n, "min")) | (_roll(low, n, "max") == _roll(low, n, "min"))
    return np.where(still, 0.0, talib.CORREL(h, low, n)),


def _sortino(df, p):
    """No bar under the target: no downside deviation, so no ratio (TA-Lib answers infinity)."""
    out = talib.SORTINO(*_arr(df, "close"), int(p["timeperiod"]), float(p["mar"]), float(p["annualization"]))
    return np.where(np.isfinite(out), out, np.nan),


def _rvol(df, p):
    """No volume at all on the bars before: nothing to compare with (TA-Lib divides by 0 or by the dust of its running sum)."""
    v, n = _arr(df, "volume")[0], int(p["timeperiod"])
    seen = pd.Series(v).shift().rolling(n).max().to_numpy() > 0
    return np.where(seen, talib.RVOL(v, n), np.nan),


def _cvi(df, p):
    """Change of the average range, in %. An average range under 1e-8 of the price was a market that stood still: nothing to compare with."""
    h, low, c = _arr(df, "high", "low", "close")
    n, k = int(p["timeperiod"]), int(p["rocperiod"])
    base = pd.Series(talib.EMA(h - low, n)).shift(k).to_numpy()
    return np.where(base > 1e-8 * c, talib.CVI(h, low, n, k), np.nan),


def _fisher(df, p):
    m = _ten(sum(_arr(df, "high", "low")) / 2)
    return tuple(talib.FISHER(m, m, int(p["timeperiod"])))


def _stochrsi(df, p):
    r = np.round(talib.RSI(*_arr(df, "close"), int(p["timeperiod"])), 8)  # a flat RSI has no range
    first, k, d = int(np.isfinite(r).argmax()), np.full(len(r), np.nan), np.full(len(r), np.nan)
    x = r[first:]
    if len(x) > 1 and np.isfinite(x[0]):
        k[first:], d[first:] = talib.STOCHF(x, x, x, int(p["fastk_period"]), int(p["fastd_period"]), int(p["fastd_matype"]))
    return k, d


def _nudged(name, *keys):
    """Thresholds moved by one part in 1e8, so that a price exactly on one always falls on the same side: reversal reached, squeeze on."""
    def run(df, p):
        out = abstract.Function(name)({c: df[c].to_numpy("float64") for c in ("open", "high", "low", "close", "volume")}, **{**p, **{k: p[k] * (1 + _NUDGE[name]) for k in keys}})
        return tuple(np.asarray(o, "float64") for o in out)
    return run


def _zigzag(df, p):
    """Nothing before the first full leg: TA-Lib calls the market falling from bar 1, whatever it does."""
    h, low = _arr(df, "high", "low")
    k = p["sensitivity"] * (1 + _NUDGE["ZIGZAG"]) / 100
    known = np.logical_or.accumulate((low <= np.maximum.accumulate(h) * (1 - k)) | (h >= np.minimum.accumulate(low) * (1 + k)))
    return tuple(np.where(known, x, void) for x, void in zip(_nudged("ZIGZAG", "sensitivity")(df, p), (np.nan, 0.0, 0.0), strict=True))


@njit(cache=True)
def _cycle(x):
    """Ehlers' homodyne discriminator, as in TA-Lib: smoothed price, both parts of the cycle and its smoothed period."""
    n = len(x)
    s, det, q1, i1, i2, q2, sp = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    re = im = per = 0.0

    def quad(y, i, k):
        return (0.0962 * y[i] + 0.5769 * y[i - 2] - 0.5769 * y[i - 4] - 0.0962 * y[i - 6]) * k
    for i in range(12, n):
        s[i] = (4 * x[i] + 3 * x[i - 1] + 2 * x[i - 2] + x[i - 3]) / 10
        k = 0.075 * per + 0.54
        det[i] = quad(s, i, k)
        q1[i], i1[i] = quad(det, i, k), det[i - 3]
        i2[i] = 0.2 * (i1[i] - quad(q1, i, k)) + 0.8 * i2[i - 1]
        q2[i] = 0.2 * (q1[i] + quad(i1, i, k)) + 0.8 * q2[i - 1]
        re = 0.2 * (i2[i] * i2[i - 1] + q2[i] * q2[i - 1]) + 0.8 * re
        im = 0.2 * (i2[i] * q2[i - 1] - q2[i] * i2[i - 1]) + 0.8 * im
        t = 360 / np.degrees(np.arctan(im / re)) if re != 0 and im != 0 else per
        t = max(min(t, 1.5 * per), 0.67 * per)
        per = 0.2 * max(6.0, min(50.0, t)) + 0.8 * per
        sp[i] = 0.33 * per + 0.67 * sp[i - 1]
    return s, i1, q1, sp


@njit(cache=True)
def _mesa(x, fast, slow):
    """MAMA and FAMA. An in-phase part under 1e-9 of the price counts as 0: its phase would be noise."""
    n = len(x)
    _, i1, q1, _ = _cycle(x)
    a, b = np.full(n, np.nan), np.full(n, np.nan)
    m = f = x[0] if n else 0.0
    old = 0.0
    for i in range(1, n):
        z = np.degrees(np.arctan(q1[i] / i1[i])) if abs(i1[i]) > 1e-9 * abs(x[i]) else 0.0
        w = max(slow, fast / max(1.0, old - z))
        m = w * x[i] + (1 - w) * m
        f = w / 2 * m + (1 - w / 2) * f
        old = z
        if i >= 32:
            a[i], b[i] = m, f
    return a, b


@njit(cache=True)
def _dominant(x):
    """Phase of the dominant cycle and its period. A part under 1e-9 of the price counts as 0: a flat market has no phase, only noise."""
    s, _, _, sp = _cycle(x)
    out = np.full(len(x), np.nan)
    for i in range(63, len(x)):
        n, real, imag = int(sp[i] + 0.5), 0.0, 0.0
        for k in range(n):
            real += np.sin(2 * np.pi * k / n) * s[i - k]
            imag += np.cos(2 * np.pi * k / n) * s[i - k]
        dust = 1e-9 * abs(x[i])
        real, imag = (0.0 if abs(real) <= dust else real), (0.0 if abs(imag) <= dust else imag)
        z = np.degrees(np.arctan(real / imag)) if imag != 0 else 90 * np.sign(real)
        z += 90 + 360 / sp[i] + (180 if imag < 0 else 0)
        out[i] = z - 360 if z > 315 else z
    return out, sp, s


def _sine(df, p):
    z = np.radians(_dominant(*_arr(df, "close"))[0])
    return np.sin(z), np.sin(z + np.pi / 4)


@njit(cache=True)
def _mode(z, sp, s, line):
    """1 in a trend, 0 in a cycle."""
    out, days = np.zeros(len(z)), 0
    a, b = np.sin(np.radians(z)), np.sin(np.radians(z) + np.pi / 4)
    for i in range(64, len(z)):
        on = 1.0
        if (a[i] > b[i] and a[i - 1] <= b[i - 1]) or (a[i] < b[i] and a[i - 1] >= b[i - 1]):
            days, on = 0, 0.0
        days += 1
        if days < 0.5 * sp[i] or 0.67 * 360 / sp[i] < z[i] - z[i - 1] < 1.5 * 360 / sp[i]:
            on = 0.0
        if line[i] != 0 and abs((s[i] - line[i]) / line[i]) >= 0.015:
            on = 1.0
        out[i] = on
    return out


# Outputs around 0 that a market standing still leaves at 1e-15 instead of 0, see extra.steady: first those in price units, then percentages and ratios.
_DUST_PRICE = {"AO", "AC", "APO", "CYBERCYCLE", "DEMAMACD", "DPO", "EFI", "ERI", "GATOR", "HT_PHASOR", "HULLMACD", "KAMAMACD", "LINEARREG_ANGLE", "LINEARREG_SLOPE", "MACD", "MACDEXT", "MACDFIX",
               "MACDLEADER", "ROOFING", "SQZMOM", "SWAK_2PHP", "SWAK_BP", "SWAK_HP", "VWMACD", "MOM", "QSTICK", "AVGDEV"}
_DUST_UNIT = {"ALPHABETA", "AMOM", "CMF", "CPRWIDTH", "DECYCLEOSC", "DISPARITY", "DMH", "DOSC", "DSP", "ELEGANT", "EWO", "FOSC", "GMMAOSC", "IMPULSEMACD", "KDJ", "KST", "KSTEXT", "LBR310", "MACDV",
              "MADH", "OBVOSC", "PFE", "PMO", "PPO", "PSO", "PVO", "PZO", "RAVI", "RECMEDIAN", "RIBBONWIDTH", "SMIERGODIC", "STMACD", "STOCH", "STOCHF", "STOCHRSI", "SUPERPASS", "TRIX", "TRIXSIGNAL",
              "TWIGGS", "UNIVERSALOSC", "VOSS", "VPCI", "VWAPTWAP", "VZO", "WAVETREND"}
_DUST_KEEP = {"ALPHABETA": (0,)}  # a price among the outputs
# Built on calendar periods: (unit, 1 when it reads the period before). See extra.whole.
_PERIOD = {**dict.fromkeys(("YEAROPEN", "YEARMOVE", "VWAPYEAR"), ("year", 0)), "PREVYEAR": ("year", 1), **dict.fromkeys(("QUARTEROPEN", "VWAPQUARTER"), ("quarter", 0)), "PREVQUARTER": ("quarter", 1),
           **dict.fromkeys(("MONTHOPEN", "MONTHVWAP", "MONTHMOVE", "MONTHRANGE", "VWAPMONTHBANDS", "MONTHFIRSTWEEK"), ("month", 0)),
           **dict.fromkeys(("PREVMONTH", "MONTHCPR", "MONTHPIVOT", "MONTHPIVOTFIB", "MONTHCAMARILLA", "MONTHWOODIE", "MONTHDEMARK", "VWAPPREVMONTH"), ("month", 1)),
           **dict.fromkeys(("WEEKOPEN", "WEEKVWAP", "WEEKMOVE", "WEEKRANGE", "VWAPWEEKBANDS"), ("week", 0)),
           **dict.fromkeys(("PREVWEEK", "WEEKCPR", "WEEKPIVOT", "WEEKPIVOTFIB", "WEEKCAMARILLA", "WEEKWOODIE", "WEEKDEMARK", "PREVWEEKMID", "VWAPPREVWEEK"), ("week", 1))}
_NUDGE = {"ZIGZAG": -1e-8, "SQZMOM": 1e-8}
_CLEAN = {"MFI": _mfi, "SORTINO": _sortino, "CVI": _cvi, "RVOL": _rvol, "FISHER": _fisher, "CORREL": _correl, "STOCHRSI": _stochrsi, "ZIGZAG": _zigzag,
          "SQZMOM": _nudged("SQZMOM", "factorwide", "factornormal", "factornarrow"),
          "HT_DCPHASE": lambda df, p: _dominant(*_arr(df, "close"))[:1], "HT_SINE": _sine,
          "HT_TRENDMODE": lambda df, p: (_mode(*_dominant(*_arr(df, "close")), talib.HT_TRENDLINE(*_arr(df, "close"))),),
          "MAMA": lambda df, p: _mesa(*_arr(df, "close"), float(p["fastlimit"]), float(p["slowlimit"]))}


def _arr(df, *cols):
    return tuple(df[c].to_numpy("float64") for c in cols)


def _roll(x: np.ndarray, n: int, how: str) -> np.ndarray:
    return getattr(pd.Series(x).rolling(int(n)), how)().to_numpy()


def donchian(df, n=20):
    h, low = _arr(df, "high", "low")
    up, dn = _roll(h, n, "max"), _roll(low, n, "min")
    return up, (up + dn) / 2, dn


def keltner(df, n=20, mult=2.0):
    h, low, c = _arr(df, "high", "low", "close")
    mid, atr = talib.EMA(c, int(n)), talib.ATR(h, low, c, int(n))
    return mid + mult * atr, mid, mid - mult * atr


def ichimoku(df, conversion=9, base=26, span=52):
    """The cloud is shifted forward, so today's cloud comes from the past. The lagging span is left out."""
    h, low = _arr(df, "high", "low")

    def mid(n):
        return (_roll(h, n, "max") + _roll(low, n, "min")) / 2
    conv, bas = mid(conversion), mid(base)
    shift = int(base)
    return conv, bas, pd.Series((conv + bas) / 2).shift(shift).to_numpy(), pd.Series(mid(span)).shift(shift).to_numpy()


@njit(cache=True)
def _supertrend(h, low, c, atr, mult):
    n = len(c)
    line, side = np.full(n, np.nan), np.full(n, np.nan)
    up = dn = np.nan
    d = 1.0
    for i in range(n):
        if np.isnan(atr[i]):
            continue
        m = (h[i] + low[i]) / 2
        u, b = m + mult * atr[i], m - mult * atr[i]
        if np.isnan(up):
            up, dn = u, b
        else:
            prev = c[i - 1]
            up = u if u < up or prev > up else up
            dn = b if b > dn or prev < dn else dn
        if d > 0 and c[i] < dn:
            d = -1.0
        elif d < 0 and c[i] > up:
            d = 1.0
        line[i], side[i] = (dn if d > 0 else up), d
    return line, side


def supertrend(df, n=10, mult=3.0):
    h, low, c = _arr(df, "high", "low", "close")
    return _supertrend(h, low, c, talib.ATR(h, low, c, int(n)), float(mult))


def vwap(df):
    """Volume-weighted price since 00:00 UTC."""
    typical = (df["high"] + df["low"] + df["close"]) / 3
    day = extra.trading_day(df)
    volume = df["volume"].groupby(day).cumsum()
    return ((typical * df["volume"]).groupby(day).cumsum() / volume.where(volume > 0)).to_numpy("float64"),


def hma(df, n=20):
    c, = _arr(df, "close")
    n = max(4, int(n))
    raw = 2 * talib.WMA(c, n // 2) - talib.WMA(c, n)
    first = n - 1
    out = np.full(len(c), np.nan)
    if len(c) > first + 2:
        out[first:] = talib.WMA(raw[first:], max(2, int(np.sqrt(n))))
    return out,


def zscore(df, n=20):
    c, = _arr(df, "close")
    # On a window with one price the rolling sums leave a dust of rounding: no spread, so no value.
    std = np.where(_roll(c, n, "max") > _roll(c, n, "min"), _roll(c, n, "std"), 0)
    return (c - _roll(c, n, "mean")) / np.where(std > 0, std, np.nan),


def realized_vol(df, n=20):
    c, = _arr(df, "close")
    r = np.r_[np.nan, np.diff(np.log(c))]
    return _roll(r, n, "std") * 100,


def hour(df):
    return df["timestamp"].dt.hour.to_numpy("float64"),


def weekday(df):
    return df["timestamp"].dt.day_of_week.to_numpy("float64"),


CATALOG: dict[str, Indicator] = {}
for _group, _names in talib.get_function_groups().items():
    if _group not in _SKIP_GROUPS:
        for _n in _names:
            if _n not in _SKIP:
                CATALOG[_n] = _talib(_n)
for _i in [
    Indicator("DONCHIAN", "Donchian Channel", "Channels", {"n": 20}, ("upper", "middle", "lower"), True, donchian),
    Indicator("KELTNER", "Keltner Channel", "Channels", {"n": 20, "mult": 2.0}, ("upper", "middle", "lower"), True, keltner),
    Indicator("ICHIMOKU", "Ichimoku Cloud", "Channels", {"conversion": 9, "base": 26, "span": 52},
              ("conversion", "base", "span_a", "span_b"), True, ichimoku),
    Indicator("SUPERTREND", "Supertrend", "Trend", {"n": 10, "mult": 3.0}, ("line", "side"), True, supertrend, ("side",)),
    Indicator("VWAP", "Daily VWAP", "Volume Indicators", {}, ("vwap",), True, vwap),
    Indicator("HMA", "Hull Moving Average", "Overlap Studies", {"n": 20}, ("hma",), True, hma),
    Indicator("ZSCORE", "Price Z-Score", "Statistic Functions", {"n": 20}, ("zscore",), False, zscore),
    Indicator("REALVOL", "Realized Volatility %", "Volatility Indicators", {"n": 20}, ("vol",), False, realized_vol),
    Indicator("HOUR", "Hour (UTC)", "Time", {}, ("hour",), False, hour),
    Indicator("WEEKDAY", "Weekday", "Time", {}, ("weekday",), False, weekday),
    *(Indicator(*x) for x in [*extra.LIST, *smc.LIST, *orderflow.LIST, *concepts.LIST]),
]:
    CATALOG[_i.name] = _i
PACKS = {e.name: e for e in packs.entries()}
for _e in PACKS.values():
    if _e.name in CATALOG:
        raise RuntimeError(f"{_e.name} exists twice")
    CATALOG[_e.name] = Indicator(_e.name, _e.label, _e.group, _e.params, _e.outputs, _e.overlay, _e.compute, _e.off_price)
for _n, _i in CATALOG.items():
    if _n in _DUST_PRICE | _DUST_UNIT and not _i.compute.__qualname__.startswith("_talib"):
        CATALOG[_n] = replace(_i, compute=extra.steady(_i.compute, _n in _DUST_PRICE, _DUST_KEEP.get(_n, ())))
    elif _n in _PERIOD:
        CATALOG[_n] = replace(_i, compute=extra.whole(_i.compute, *_PERIOD[_n]))

for _e in derived.entries(CATALOG):  # readings made on the ones above
    PACKS[_e.name] = _e
    CATALOG[_e.name] = Indicator(_e.name, _e.label, _e.group, _e.params, _e.outputs, _e.overlay, _e.compute, _e.off_price)


class Cache:
    """Computes each (indicator, parameters) once per dataset."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self._store: dict[str, tuple[np.ndarray, ...]] = {}

    def get(self, name: str, params: dict | None = None) -> tuple[np.ndarray, ...]:
        ind = CATALOG.get(name)
        if ind is None:
            raise ValueError(f"unknown indicator: {name}")
        unknown = set(params or {}) - set(ind.params)
        if unknown:
            raise ValueError(f"{name}: unknown parameters {sorted(unknown)}")
        full = {k: type(v)((params or {}).get(k, v)) for k, v in ind.params.items()}
        key = name + json.dumps(full, sort_keys=True)
        if key not in self._store:
            if len(self._store) > 3000:
                self._store.clear()
            try:
                self._store[key] = self._heard(name, ind.compute(self.df, **full))
            except Exception as e:
                raise ValueError(f"{name} {full}: {e}") from e
        return self._store[key]

    def _heard(self, name: str, values: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
        """An indicator that reads the volume says nothing before the first volume: a 0, a 50 or a 1000 would pass for a reading. Its arrows stay at 0."""
        from .display import NEEDS_VOLUME, describe  # display reads the catalogue made here
        if name not in NEEDS_VOLUME or not len(self.df) or self.df["volume"].iloc[0] > 0:
            return values
        mute = ~(self.df["volume"].to_numpy() > 0).cumsum().astype(bool)
        draws = describe(name)["outputs"].values()
        silent = [d["draw"] in ("arrow", "dots") and not np.nan_to_num(v[mute]).any() for v, d in zip(values, draws, strict=True)]
        return tuple(v if ok else np.where(mute, np.nan, v) for v, ok in zip(values, silent, strict=True))
