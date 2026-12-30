# ruff: noqa: E501  (one paragraph of formula per reading)
"""Readings made on top of an indicator: its rank, its divergence with the price, its value on the daily bars, a false break of its level...

READINGS says what each one computes, in words complete enough to write it again: `derived_ref.py` was written from these texts only.
`derived_names.py` holds the pairs (reading, indicator) that were kept: those that gave the same curve as another indicator are not there.
The value at bar i uses bars 0..i only.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from .derived_names import NAMES
from .extra import trading_day
from .packs import Entry

EPS = 1e-9


@dataclass(frozen=True)
class Reading:
    key: str                    # end of the name: RSI_RANK
    label: str                  # English, {b} is the indicator
    group: str
    params: dict
    outputs: tuple[str, ...]
    overlay: bool
    needs: str                  # what it is made on: curve, gauge, line, signal, band
    compute: Callable           # (df, get, params) -> tuple of arrays. get(scale=1, df=None) gives the arrays of the indicator
    short: str                  # French, on the chart, before the name of the indicator
    what: str
    read: str
    formula: str
    stance: tuple | None        # None: the one of the indicator
    bounds: tuple | None = None


# ---------------------------------------------------------------- tools

@njit(cache=True)
def _cmp(a, b):
    """-1, 0 or 1. Two values equal but for the rounding of the machine are equal."""
    d = a - b
    if abs(d) <= EPS * max(abs(a), abs(b)):
        return 0
    return 1 if d > 0 else -1


@njit(cache=True)
def _ema(x, n):
    out = np.full(len(x), np.nan)
    total, seen, last = 0.0, 0, np.nan
    for i in range(len(x)):
        v = x[i]
        if np.isnan(v):
            continue
        if seen < n:
            total += v
            seen += 1
            if seen == n:
                last = total / n
                out[i] = last
        else:
            last += 2.0 / (n + 1) * (v - last)
            out[i] = last
    return out


@njit(cache=True)
def _ends(x, n):
    """Lowest and highest of the n values that end at each bar, NaN while one is missing."""
    lo, hi, known = np.full(len(x), np.nan), np.full(len(x), np.nan), 0
    for i in range(len(x)):
        known = 0 if np.isnan(x[i]) else known + 1
        if known >= n:
            a = b = x[i]
            for j in range(i - n + 1, i):
                a, b = min(a, x[j]), max(b, x[j])
            lo[i], hi[i] = a, b
    return lo, hi


def _minus(a, b):
    d = a - b
    return np.where(np.abs(d) <= EPS * np.maximum(np.abs(a), np.abs(b)), 0.0, d)


def _back(x, k=1):
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[:len(x) - k]
    return out


def _cols(df, *names):
    return tuple(df[c].to_numpy("float64") for c in names)


def _mean(x, n):
    return pd.Series(x).rolling(n).mean().to_numpy()


def _atr(df, n=14):
    h, low, c = _cols(df, "high", "low", "close")
    p = _back(c)
    out = _mean(np.maximum(h, p) - np.minimum(low, p), n)
    return np.where(out > 1e-8 * c, out, np.nan)


def _n(p, key, low=2):
    return max(low, int(p[key]))


# ---------------------------------------------------------------- on a curve

@njit(cache=True)
def _rank(x, n):
    out, known = np.full(len(x), np.nan), 0
    for i in range(len(x)):
        known = 0 if np.isnan(x[i]) else known + 1
        if known >= n:
            t = 0.0
            for j in range(i - n + 1, i):
                s = _cmp(x[i], x[j])
                t += 1.0 if s > 0 else 0.5 if s == 0 else 0.0
            out[i] = 100 * t / (n - 1)
    return out


@njit(cache=True)
def _turn(x, n):
    out = np.zeros(len(x))
    for i in range(n + 1, len(x)):
        if np.isnan(x[i - n - 1:i + 1]).any():
            continue
        up = down = True
        for j in range(i - n - 1, i - 1):
            s = _cmp(x[i - 1], x[j])
            up, down = up and s < 0, down and s > 0
        s = _cmp(x[i], x[i - 1])
        out[i] = 1.0 if up and s > 0 else -1.0 if down and s < 0 else 0.0
    return out


@njit(cache=True)
def _exit(x, n, edge):
    m = len(x)
    out, lo, hi, known = np.zeros(m), np.full(m, np.nan), np.full(m, np.nan), 0
    for i in range(m):
        known = 0 if np.isnan(x[i]) else known + 1
        if known >= n:
            w = np.sort(x[i - n + 1:i + 1])
            for q, side in ((edge / 100, lo), (1 - edge / 100, hi)):
                at = q * (n - 1)
                k = min(int(np.floor(at + EPS)), n - 1)
                side[i] = w[k] + max(at - k, 0.0) * (w[min(k + 1, n - 1)] - w[k])
        if i and not np.isnan(lo[i - 1]) and not np.isnan(lo[i]):
            if _cmp(x[i - 1], lo[i - 1]) < 0 and _cmp(x[i], lo[i]) >= 0:
                out[i] = 1.0
            elif _cmp(x[i - 1], hi[i - 1]) > 0 and _cmp(x[i], hi[i]) <= 0:
                out[i] = -1.0
    return out


@njit(cache=True)
def _record(x, n):
    """1 on the bar that leaves the range of the n bars before by the top, -1 by the bottom, only the first time."""
    lo, hi = _ends(x, n)
    out, before = np.zeros(len(x)), 0
    for i in range(1, len(x)):
        side = 0
        if not np.isnan(x[i]) and not np.isnan(hi[i - 1]):
            side = 1 if _cmp(x[i], hi[i - 1]) > 0 else -1 if _cmp(x[i], lo[i - 1]) < 0 else 0
        out[i] = side if side != before else 0
        before = side
    return out


@njit(cache=True)
def _div(c, x, n):
    lo, hi = _ends(x, n + 1)
    cl, ch = _ends(c, n)
    out = np.zeros(len(x))
    for i in range(1, len(x)):
        if np.isnan(lo[i]) or np.isnan(cl[i - 1]) or _cmp(hi[i], lo[i]) == 0:
            continue
        place = (x[i] - lo[i]) / (hi[i] - lo[i])
        if _cmp(c[i], cl[i - 1]) < 0 and place > 0.25 + EPS:
            out[i] = 1.0
        elif _cmp(c[i], ch[i - 1]) > 0 and place < 0.75 - EPS:
            out[i] = -1.0
    return out


def _day(df, get):
    """The indicator on daily bars, as known at the end of the day before."""
    day = trading_day(df)
    g = df.groupby(day, sort=False)
    d = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last(), "volume": g["volume"].sum()})
    d = d.reset_index(names="timestamp")
    at = pd.factorize(day)[0] - 1
    return tuple(np.where(at >= 0, v[np.maximum(at, 0)], np.nan) for v in get(df=d))


def _usual(df, x, n):
    slot = (df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute).to_numpy()
    base = pd.Series(x).groupby(slot).transform(lambda s: s.shift().rolling(n).mean()).to_numpy()
    return np.where(base > 1e-12, 100 * x / np.where(base > 1e-12, base, 1), np.nan)


def _push(df, x, n):
    c, = _cols(df, "close")
    p = _back(c)
    move = np.where(np.abs(c - p) <= EPS * c, 0.0, np.sign(c - p))
    return np.where((_record(x, n) > 0) & np.isfinite(p), move, 0.0)


@njit(cache=True)
def _calm(h, low, c, x, n):
    rank = _rank(x, n)
    top, bottom = _ends(h, 10)[1], _ends(low, 10)[0]
    out = np.zeros(len(x))
    for i in range(10, len(x)):
        if rank[i - 1] <= 20 + EPS:
            out[i] = 1.0 if _cmp(c[i], top[i - 1]) > 0 else -1.0 if _cmp(c[i], bottom[i - 1]) < 0 else 0.0
    return out


# ---------------------------------------------------------------- on a line drawn on the price

def _slope(df, m, n):
    return (m - _back(m, n)) / (n * _atr(df))


def _cross(a, b):
    d = np.where(np.abs(a - b) <= EPS * np.abs(b), 0.0, a - b)
    p = _back(d)
    return np.where((d > 0) & (p <= 0), 1.0, np.where((d < 0) & (p >= 0), -1.0, 0.0))


def _bounce(df, m, n):
    h, low, c = _cols(df, "high", "low", "close")
    p, before, pc = _back(m, n), _back(m), _back(c)
    e = EPS * np.abs(m)
    up = (m - p > e) & (low - m <= e) & (c - m > e) & (pc - before > e)
    dn = (p - m > e) & (m - h <= e) & (m - c > e) & (before - pc > e)
    return np.where(up, 1.0, np.where(dn, -1.0, 0.0))


# ---------------------------------------------------------------- on a signal

@njit(cache=True)
def _after(h, low, c, s, n, failed):
    """What the price does in the n bars after a signal: a close beyond its bar confirms it, a close on the other side cancels it."""
    out, side, at = np.zeros(len(s)), 0, 0
    for i in range(len(s)):
        if side and i - at <= n:
            over, under = _cmp(c[i], h[at]) > 0, _cmp(c[i], low[at]) < 0
            good, bad = (over, under) if side > 0 else (under, over)
            if good or bad:
                if good and not failed:
                    out[i] = side
                elif bad and failed:
                    out[i] = -side
                side = 0
        if not np.isnan(s[i]) and s[i] != 0:
            side, at = 1 if s[i] > 0 else -1, i
    return out


def _edge(df, s, n):
    h, low = _cols(df, "high", "low")
    near, far = _ends(low, 3)[0], _ends(low, n)[0]
    near2, far2 = _ends(h, 3)[1], _ends(h, n)[1]
    return np.where((s > 0) & (near - far <= EPS * np.abs(far)), 1.0, np.where((s < 0) & (far2 - near2 <= EPS * np.abs(far2)), -1.0, 0.0))


# ---------------------------------------------------------------- on two levels, one above, one below

def _sweep(df, up, dn):
    h, low, c = _cols(df, "high", "low", "close")
    u, d = _back(up), _back(dn)
    e = EPS * np.abs(c)
    a, b = (h - u > e) & (u - c > e), (d - low > e) & (c - d > e)
    return np.where(b & ~a, 1.0, np.where(a & ~b, -1.0, 0.0))


@njit(cache=True)
def _hold(c, up, dn):
    out = np.zeros(len(c))
    for i in range(3, len(c)):
        u, d = up[i - 3], dn[i - 3]
        if _cmp(c[i - 2], u) <= 0 and _cmp(c[i - 1], u) > 0 and _cmp(c[i], u) > 0 and not np.isnan(u):
            out[i] = 1.0
        elif _cmp(c[i - 2], d) >= 0 and _cmp(c[i - 1], d) < 0 and _cmp(c[i], d) < 0 and not np.isnan(d):
            out[i] = -1.0
    return out


@njit(cache=True)
def _retest(h, low, c, up, dn, n):
    out, side, level, at = np.zeros(len(c)), 0, 0.0, 0
    for i in range(2, len(c)):
        if side and i - at <= n:
            back = _cmp(c[i], level) * side
            touch = _cmp(low[i], level) <= 0 if side > 0 else _cmp(h[i], level) >= 0
            if back <= 0:
                side = 0
            elif touch:
                out[i] = side
                side = 0
        u, d = up[i - 1], dn[i - 1]
        if not np.isnan(u) and _cmp(c[i], u) > 0 and _cmp(c[i - 1], u) <= 0:
            side, level, at = 1, u, i
        elif not np.isnan(d) and _cmp(c[i], d) < 0 and _cmp(c[i - 1], d) >= 0:
            side, level, at = -1, d, i
    return out


def _place(df, up, dn):
    c, = _cols(df, "close")
    w = up - dn
    return np.where(w > 1e-8 * c, 100 * (c - dn) / np.where(w > 1e-8 * c, w, 1), np.nan)


# ---------------------------------------------------------------- the readings

NOTE = ("Notation : O, H, L, C, V = ouverture, plus haut, plus bas, clôture, volume. x[k] = valeur k barres avant. Deux valeurs dont l'écart ne dépasse pas 1e-9 fois la plus grande en valeur absolue comptent comme égales. "
        "Une fenêtre de n barres comprend la barre courante et ne donne rien tant qu'une de ses valeurs manque. Un signal vaut 1 à la hausse, -1 à la baisse, 0 sinon, y compris tant qu'une valeur manque.")
ATR = "ATR = moyenne simple sur 14 barres de max(H, C[1]) - min(L, C[1]), vide si elle ne dépasse pas 1e-8 × C. La première barre n'a pas de valeur."
EMA = "EMA(y, n) : la première valeur est la moyenne simple des n premières valeurs connues de y, puis e = e[1] + 2 / (n + 1) × (y - e[1]). Une valeur manquante de y ne donne rien et laisse la moyenne où elle est."

SIDE = ("side",)
K, X, D, S, P = "Rank and Extremes", "Turns and Records", "Divergence Readings", "Confirmed Signals", "Level Reactions"
READINGS = {r.key: r for r in [
    Reading("RANK", "{b}, Percentile Rank", K, {"look": 250}, ("rank",), False, "curve gauge",
            lambda df, get, p: (_rank(get()[0], _n(p, "look")),),
            "Rang", "Place de {b} parmi ses propres valeurs récentes, de 0 à 100.",
            "Près de 100, la valeur est haute pour ce marché en ce moment. Les seuils s'adaptent seuls, contrairement à un 70 ou un 30 fixe.",
            "x = valeur de l'indicateur. Rang = 100 × (nombre de valeurs strictement plus petites que x parmi les look - 1 valeurs précédentes, plus la moitié des valeurs égales) / (look - 1). Il faut look valeurs connues de suite.",
            ("value", 50), (0, 100)),
    Reading("GAP", "{b} minus its Average", K, {"signal": 9}, ("gap",), False, "curve",
            lambda df, get, p: (_minus(get()[0], _ema(get()[0], _n(p, "signal"))),),
            "Écart", "Distance entre {b} et sa propre moyenne récente.",
            "Au-dessus de zéro, l'indicateur dépasse sa moyenne récente, donc il monte. Il descend sous sa moyenne avant de devenir bas, d'où un signal plus rapide et plus de fausses alertes.",
            "x = valeur de l'indicateur. Écart = x - EMA(x, signal), 0 si les deux sont égales. " + EMA, ("signed",)),
    Reading("PACE", "{b}, Fast minus Slow", K, {"wide": 3}, ("pace",), False, "curve",
            lambda df, get, p: (_minus(get()[0], get(max(2, int(p["wide"])))[0]),),
            "Allure", "Différence entre {b} et le même calcul sur une durée plus longue.",
            "Au-dessus de zéro, le court terme est plus fort que le long terme.",
            "x = valeur de l'indicateur avec ses réglages, y = le même indicateur avec toutes ses durées d'au moins 3 barres multipliées par wide. Allure = x - y, 0 si les deux sont égales.", ("signed",)),
    Reading("TURN", "{b} Turning Point", X, {"look": 5}, SIDE, False, "curve",
            lambda df, get, p: (_turn(get()[0], _n(p, "look", 1)),),
            "Virage", "Barre où {b} repart après un creux ou un sommet récent.",
            "Une flèche vers le haut dit que l'indicateur remonte depuis un creux. Le signal vient une barre après le creux, jamais avant.",
            "x = valeur de l'indicateur. 1 si x[1] est strictement plus petit que chacune des look valeurs avant lui (x[2] à x[look + 1]) et si x > x[1]. -1 si x[1] est strictement plus grand que chacune d'elles et si x < x[1].",
            ("moment",), (-1, 1)),
    Reading("EXIT", "{b} Leaves an Extreme", X, {"look": 100, "edge": 10}, SIDE, False, "curve",
            lambda df, get, p: (_exit(get()[0], _n(p, "look"), min(max(float(p["edge"]), 1.0), 49.0)),),
            "Sortie", "Barre où {b} quitte ses valeurs les plus basses ou les plus hautes du moment.",
            "Une flèche vers le haut suit un excès de baisse. En forte tendance, plusieurs signaux contraires peuvent se suivre.",
            "x = valeur de l'indicateur. B et T = quantiles edge % et 100 - edge % des look dernières valeurs (interpolation linéaire entre les valeurs triées, position q × (look - 1)). 1 si x[1] < B[1] et x >= B. Sinon -1 si x[1] > T[1] et x <= T.",
            ("moment",), (-1, 1)),
    Reading("RECORD", "{b} New High or Low", X, {"look": 50}, SIDE, False, "curve",
            lambda df, get, p: (_record(get()[0], _n(p, "look")),),
            "Record", "Barre où {b} dépasse toutes ses valeurs récentes, vers le haut ou vers le bas.",
            "Un record de l'indicateur précède parfois celui du prix. Seule la première barre du record est marquée.",
            "x = valeur de l'indicateur. État = 1 si x est plus grand que chacune des look valeurs précédentes, -1 s'il est plus petit que chacune d'elles, 0 sinon ou si une valeur manque. Signal = état quand il diffère de l'état de la barre d'avant, 0 sinon.",
            ("moment",), (-1, 1)),
    Reading("DIV", "{b} Divergence", D, {"look": 30}, SIDE, False, "curve",
            lambda df, get, p: (_div(*_cols(df, "close"), get()[0], _n(p, "look")),),
            "Diverg.", "Barre où le prix fait un nouveau plus bas ou plus haut que {b} ne confirme pas.",
            "Une flèche vers le haut dit que le prix baisse encore, mais que l'indicateur ne suit plus. Une divergence peut durer longtemps.",
            "x = valeur de l'indicateur, m et M = plus petite et plus grande valeur de x sur les look + 1 dernières barres, rien si M = m. Place = (x - m) / (M - m). 1 si C est plus petit que chacune des look clôtures précédentes et si place > 0.25 + 1e-9. "
            "-1 si C est plus grand que chacune d'elles et si place < 0.75 - 1e-9.",
            ("moment",), (-1, 1)),
    Reading("DAY", "{b} on Daily Bars", K, {}, ("value",), False, "curve gauge",
            lambda df, get, p: _day(df, get),
            "Jour", "Valeur de {b} calculée sur des bougies d'un jour, connue à la fin de la veille.",
            "Donne la tendance de fond pendant que tu travailles sur une unité plus courte. La valeur ne bouge pas dans la journée.",
            "Les barres sont réunies par jour UTC : première ouverture, plus haut, plus bas, dernière clôture, somme des volumes. L'indicateur est calculé sur ces jours. Chaque barre reçoit la valeur du jour précédent présent dans les données.", None),
    Reading("USUAL", "{b} vs the Usual at this Time", K, {"days": 20}, ("usual",), False, "gauge",
            lambda df, get, p: (_usual(df, get()[0], _n(p, "days")),),
            "Usuel", "{b} comparé à ses valeurs habituelles à la même heure, en %.",
            "100 est normal pour cette heure. 200 est deux fois plus que d'habitude, même la nuit.",
            "x = valeur de l'indicateur. Base = moyenne des days valeurs précédentes de x à la même heure et à la même minute UTC (une par jour, sans la barre courante, toutes connues). Résultat = 100 × x / base, vide si la base ne dépasse pas 1e-12.",
            ("strength",), (0, None)),
    Reading("PUSH", "Move on a Record {b}", X, {"look": 50}, SIDE, False, "gauge",
            lambda df, get, p: (_push(df, get()[0], _n(p, "look")),),
            "Poussée", "Barre où {b} fait un record, dans le sens où le prix est parti.",
            "Un marché qui s'agite d'un coup part souvent d'un côté. Le signal suit ce côté.",
            "x = valeur de l'indicateur. État = 1 si x est plus grand que chacune des look valeurs précédentes, -1 s'il est plus petit que chacune d'elles, 0 sinon. Quand l'état passe à 1 (il ne valait pas 1 à la barre d'avant), signal = signe de C - C[1]. Sinon 0.",
            ("moment",), (-1, 1)),
    Reading("CALM", "Break after a Low {b}", X, {"look": 100}, SIDE, False, "gauge",
            lambda df, get, p: (_calm(*_cols(df, "high", "low", "close"), get()[0], _n(p, "look")),),
            "Calme", "Cassure des 10 dernières barres alors que {b} était très bas.",
            "Le calme précède souvent un mouvement. Le sens est celui de la cassure, et une fausse cassure reste possible.",
            "R = 100 × (nombre de valeurs strictement plus petites que x parmi les look - 1 précédentes, plus la moitié des égales) / (look - 1). Si R[1] <= 20 + 1e-9 : 1 si C dépasse le plus haut H des 10 barres précédentes, -1 si C passe sous leur plus bas L. Sinon 0.",
            ("moment",), (-1, 1)),
    Reading("SLOPE", "{b} Slope", K, {"look": 5}, ("slope",), False, "line",
            lambda df, get, p: (_slope(df, get()[0], _n(p, "look", 1)),),
            "Pente", "Pente de {b}, en part de la bougie habituelle.",
            "Positive, la ligne monte. Proche de zéro, le marché n'a pas de direction sur cette durée.",
            "m = la ligne de l'indicateur. Pente = (m - m[look]) / (look × ATR). " + ATR, ("signed",)),
    Reading("CROSS", "{b}, Fast and Slow Cross", X, {"wide": 3}, SIDE, False, "line",
            lambda df, get, p: (_cross(get()[0], get(max(2, int(p["wide"])))[0]),),
            "Croix", "Barre où {b} croise la même ligne calculée sur une durée plus longue.",
            "Une flèche vers le haut dit que le court terme passe au-dessus du long terme. Beaucoup de faux signaux sans tendance.",
            "a = la ligne avec ses réglages, b = la même avec toutes ses durées d'au moins 3 barres multipliées par wide. 1 si a > b et a[1] <= b[1]. -1 si a < b et a[1] >= b[1]. Ici a et b comptent comme égales si leur écart ne dépasse pas 1e-9 × |b|.",
            ("moment",), (-1, 1)),
    Reading("BOUNCE", "Bounce on {b}", P, {"look": 5}, SIDE, False, "line",
            lambda df, get, p: (_bounce(df, get()[0], _n(p, "look", 1)),),
            "Rebond", "Barre qui touche {b} dans le sens de sa pente et clôture du bon côté.",
            "Sert à entrer sur un repli dans une tendance. Le signal ne vaut rien si la ligne est plate.",
            "m = la ligne de l'indicateur. 1 si m > m[look], L <= m, C > m et C[1] > m[1]. -1 si m < m[look], H >= m, C < m et C[1] < m[1]. Ici l'égalité est prise partout à 1e-9 × |m| près, m à la barre courante.",
            ("moment",), (-1, 1)),
    Reading("PULSE", "{b} Oscillator", K, {"wide": 3, "signal": 9}, ("line", "signal"), False, "line",
            lambda df, get, p: (lambda y: (y, _ema(y, _n(p, "signal"))))((get()[0] - get(max(2, int(p["wide"])))[0]) / _atr(df)),
            "Élan", "Écart entre {b} et la même ligne plus lente, avec une ligne de signal.",
            "Se lit comme un MACD. Le croisement des deux lignes annonce un changement d'élan.",
            "a = la ligne avec ses réglages, b = la même avec toutes ses durées d'au moins 3 barres multipliées par wide. Ligne = (a - b) / ATR, signal = EMA(ligne, signal). " + ATR + " " + EMA, ("pair", 0, 1)),
    Reading("CONFIRM", "{b}, Confirmed", S, {"wait": 3}, SIDE, False, "signal",
            lambda df, get, p: (_after(*_cols(df, "high", "low", "close"), get()[0], _n(p, "wait", 1), False),),
            "Confirmé", "Signal de {b} gardé seulement si le prix clôture ensuite au-delà de sa barre.",
            "Moins de signaux et une entrée plus tardive, mais le marché a déjà donné raison à la figure.",
            "s = signal de l'indicateur (son signe). À la barre j où s n'est pas nul, on attend, et ce signal remplace celui qui attendait. Sur chacune des wait barres suivantes, pour une hausse : si C > H de la barre j, signal 1 et l'attente finit. "
            "Si C < L de la barre j, l'attente finit sans signal. Pour une baisse, l'inverse avec -1. Sur une même barre, l'attente en cours est jugée d'abord, puis un nouveau s est pris.",
            ("moment",), (-1, 1)),
    Reading("FAIL", "{b}, Failed", S, {"wait": 5}, SIDE, False, "signal",
            lambda df, get, p: (_after(*_cols(df, "high", "low", "close"), get()[0], _n(p, "wait", 1), True),),
            "Échec", "Signal de {b} démenti par le prix peu après, donc lu dans l'autre sens.",
            "Ceux qui ont suivi la figure sont piégés et doivent sortir. La flèche va dans le sens contraire du signal de départ.",
            "s = signal de l'indicateur (son signe). À la barre j où s n'est pas nul, on attend, et ce signal remplace celui qui attendait. Sur chacune des wait barres suivantes, pour une hausse : si C < L de la barre j, signal -1 et l'attente finit. "
            "Si C > H de la barre j, l'attente finit sans signal. Pour une baisse, l'inverse avec 1. Sur une même barre, l'attente en cours est jugée d'abord, puis un nouveau s est pris.",
            ("moment",), (-1, 1)),
    Reading("EDGE", "{b} at an Extreme", S, {"look": 20}, SIDE, False, "signal",
            lambda df, get, p: (_edge(df, get()[0], _n(p, "look", 4)),),
            "Extrême", "Signal de {b} qui arrive au plus bas ou au plus haut du moment.",
            "La même figure au milieu de nulle part compte moins. Ici elle se forme là où le marché peut tourner.",
            "s = signal de l'indicateur. 1 si s > 0 et si le plus petit L des 3 dernières barres est aussi le plus petit L des look dernières. -1 si s < 0 et si le plus grand H des 3 dernières barres est aussi le plus grand H des look dernières.",
            ("moment",), (-1, 1)),
    Reading("SWEEP", "{b}, False Break", P, {}, SIDE, False, "band",
            lambda df, get, p: (_sweep(df, *get()[:2]),),
            "Piège", "Barre qui dépasse le niveau de {b}, puis clôture de l'autre côté.",
            "Les ordres placés derrière le niveau ont été pris, puis le prix est revenu. Se lit dans le sens du retour.",
            "u et d = niveau haut et niveau bas de l'indicateur à la barre d'avant. Haut piégé si H > u et C < u. Bas piégé si L < d et C > d. 1 si le bas seul est piégé, -1 si le haut seul est piégé. Un niveau qui manque ne dit rien de son côté et n'empêche pas l'autre. Ici l'égalité est prise à 1e-9 × |C| près.",
            ("moment",), (-1, 1)),
    Reading("HOLD", "{b}, Break that Holds", P, {}, SIDE, False, "band",
            lambda df, get, p: (_hold(*_cols(df, "close"), *get()[:2]),),
            "Tenue", "Deuxième clôture de suite au-delà du niveau de {b}.",
            "Attendre une deuxième clôture écarte une partie des fausses cassures.",
            "u et d = niveaux haut et bas de l'indicateur 3 barres avant. 1 si C[2] <= u, C[1] > u et C > u. -1 si C[2] >= d, C[1] < d et C < d. Un niveau qui manque ne dit rien de son côté et n'empêche pas l'autre.",
            ("moment",), (-1, 1)),
    Reading("RETEST", "{b}, Break and Retest", P, {"wait": 10}, SIDE, False, "band",
            lambda df, get, p: (_retest(*_cols(df, "high", "low", "close"), *get()[:2], _n(p, "wait", 1)),),
            "Retour", "Retour du prix sur le niveau de {b} qu'il vient de casser, et qui tient.",
            "Le niveau cassé sert d'appui. L'entrée est moins bonne si le retour se fait attendre.",
            "u et d = niveaux haut et bas de l'indicateur à la barre d'avant. Cassure à la hausse si C > u et C[1] <= u : on retient le niveau u et la barre, et cette cassure remplace celle qui attendait. À la baisse si C < d et C[1] >= d, regardée seulement s'il n'y a pas de cassure à la hausse. "
            "Sur chacune des wait barres suivantes, pour une hausse : si C <= niveau, l'attente finit. Sinon, si L <= niveau, signal 1 et l'attente finit. Pour une baisse, l'inverse avec H et -1. Sur une même barre, l'attente en cours est jugée d'abord, puis une nouvelle cassure est prise. Un niveau qui manque ne dit rien de son côté et n'empêche pas l'autre.",
            ("moment",), (-1, 1)),
    Reading("PLACE", "Place inside {b}", K, {}, ("place",), False, "band",
            lambda df, get, p: (_place(df, *get()[:2]),),
            "Place", "Place du prix entre le niveau bas et le niveau haut de {b}, en %.",
            "0 est le niveau bas, 100 le niveau haut. Au-delà, le prix est sorti.",
            "u et d = niveaux haut et bas de l'indicateur à la barre courante. Place = 100 × (C - d) / (u - d), vide si u - d ne dépasse pas 1e-8 × C.", ("value", 50)),
]}


# ---------------------------------------------------------------- made on the catalogue

def lengths(params: dict) -> list[str]:
    """Settings that are durations: those a longer version multiplies."""
    return [k for k, v in params.items() if isinstance(v, int) and not isinstance(v, bool) and v >= 3 and "type" not in k and "shift" not in k and k not in ("start", "end", "annualization", "year")]


def scaled(params: dict, scale: int) -> dict:
    long = lengths(params) if scale != 1 else ()
    return {k: v * scale if k in long else v for k, v in params.items()}


def reading(df, params, base, calc, outs, own, sign=1, late=0):
    """`calc` made on the outputs `outs` of the function `base`. `own` names the settings of the reading, the others go to the indicator.
    `sign` and `late`: see twist."""
    store: dict = {}
    usual = {k: v for k, v in params.items() if k not in own}

    def get(scale=1, df=df):
        at = (scale, id(df))
        if at not in store:
            values = base(df, **scaled(usual, scale))
            values = values if isinstance(values, tuple) else (values,)
            store[at] = tuple(np.r_[np.full(late, np.nan), sign * np.asarray(values[o], "float64")][:len(df)] for o in outs)
        return store[at]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return tuple(np.asarray(v, "float64") for v in calc(df, get, params))


# They go up when the price goes down: their arrows are turned over, so that an arrow up always speaks of a rising price, and stance.py reads their curves the other way.
AGAINST = {"MINUS_DI", "MINUS_DM", "TDSETUP"}
ARROWS = ("TURN", "EXIT", "RECORD", "DIV")


def twist(base: str, key: str) -> tuple[int, int]:
    """(sign given to the indicator, bars it is delayed by) before the reading. TA-Lib marks the gravestone doji with 100 although it is a bearish candle.
    The ATR bands are centred on the close: measured inside the bands of its own bar, the price would always be in the middle."""
    return -1 if base == "CDLGRAVESTONEDOJI" or base in AGAINST and key in ARROWS else 1, 1 if (base, key) == ("ATRBANDS", "PLACE") else 0


_FALL = "Attention, cet indicateur monte quand le prix baisse. "
_ANGLE = "La valeur est un angle qui repart du début à chaque tour, donc un saut vient souvent de ce retour et non du marché."
_HABIT = "C'est une habitude du calendrier, qui ne change qu'avec l'heure ou le jour. Elle ne dit rien de l'élan du moment."
_ONCE = "La valeur ne bouge pas pendant toute la période, donc le signal vient surtout du prix ou du changement de période."
_STATE = "La valeur lue est l'état du marché, -1, 0 ou 1. Il s'agit donc surtout de ses changements d'état."
CAUTION = {  # what the general text does not say of one indicator: (indicator, reading), or the indicator for all its readings
    **{(b, "GAP"): _FALL + "Au-dessus de zéro, la pression à la baisse augmente." for b in AGAINST},
    **{(b, k): _FALL + "Une valeur en hausse est donc un signe de faiblesse." for b in AGAINST for k in ("DAY", "PACE", "RANK")},
    **{(b, "TURN"): _FALL + "La flèche est donc retournée, vers le haut quand il redescend depuis un sommet. Le signal vient une barre après, jamais avant." for b in AGAINST},
    **{(b, "EXIT"): _FALL + "La flèche est donc retournée, vers le haut quand il quitte ses valeurs les plus hautes. En forte tendance, plusieurs signaux contraires peuvent se suivre." for b in AGAINST},
    **{(b, "RECORD"): _FALL + "La flèche est donc retournée, vers le bas quand il fait un nouveau plus haut. Seule la première barre du record est marquée." for b in AGAINST},
    ("ATRBANDS", "PLACE"): "Les bandes sont celles de la bougie d'avant. 50 veut dire que la clôture n'a pas bougé.",
    ("RVI", "CALM"): "Attention, un RVI bas dit que l'agitation vient des baisses, pas que le marché est calme.",
    ("WEEKENDGAP", "DIV"): _ONCE, ("WEEKENDGAP", "EXIT"): _ONCE, ("WEEKENDGAP", "RECORD"): _ONCE, ("RTHGAP", "DIV"): _ONCE, ("RTHGAP", "EXIT"): _ONCE, ("RTHGAP", "RECORD"): _ONCE,
    "HT_DCPHASE": _ANGLE, "WEEKDAYDRIFT": _HABIT, "HOURDRIFT": _HABIT, "CORRCYCLE": _STATE, "CDLGRAVESTONEDOJI": "Le doji pierre tombale est une figure de baisse, il est donc lu à la baisse.",
    "ROUNDNUMBER": "Il s'agit de la distance au chiffre rond le plus proche. Elle repart à chaque niveau et ne donne pas le sens du marché.",
    "PVCORR": "Ce lien entre le prix et le volume ne dit pas dans quel sens va le prix.",
    "SKEW": "L'asymétrie parle de la forme des variations passées, pas du sens du prix.",
    "DPO": "Le DPO compare une clôture passée à la moyenne actuelle, il décrit donc un cycle avec retard.",
}


def make(ind, key: str, outs: tuple[int, ...]) -> Entry:
    r = READINGS[key]
    own, bent = set(r.params), twist(ind.name, key)
    lost = {k: v for k, v in ind.params.items() if k in own}  # a setting of the indicator with the name of one of the reading keeps its usual value

    def base(df, **p):
        return ind.compute(df, **{**p, **lost})

    def compute(df, **p):
        return reading(df, p, base, r.compute, outs, own, *bent)
    b, warn = ind.name.replace("_", " "), CAUTION.get((ind.name, key)) or CAUTION.get(ind.name)
    seen = "" if len(ind.outputs) == 1 else f"La sortie lue est {ind.outputs[outs[0]]}. " if len(outs) == 1 else f"Les sorties lues sont {ind.outputs[outs[0]]} et {ind.outputs[outs[1]]}. "
    seen += "Ses valeurs sont d'abord changées de signe. " * (bent[0] < 0) + "Ses valeurs sont celles de la barre d'avant. " * bent[1]
    params = {**{k: v for k, v in ind.params.items() if k not in own}, **r.params}
    return Entry(f"{ind.name}_{key}", r.label.format(b=ind.label), r.group, params, r.outputs, r.overlay, compute, r.what.format(b=b), warn if ind.name in AGAINST and key in ARROWS else " ".join(x for x in (r.read, warn) if x),
                 f"Fait à partir de l'indicateur {b}. {seen}{r.formula} {NOTE}", f"{r.short.lower()} {b.lower()}", r.stance, (), r.bounds)


BASE: dict[str, tuple[str, str, tuple[int, ...]]] = {}  # name -> indicator it is made on, reading, outputs
for _key, _names in NAMES.items():
    for _x in _names:
        _name, *_outs = _x.split(".")
        BASE[f"{_name}_{_key}"] = _name, _key, tuple(map(int, _outs)) or ((0, 1) if READINGS[_key].needs == "band" else (0,))


def entries(catalog: dict) -> list[Entry]:
    return [make(catalog[b], key, outs) for b, key, outs in BASE.values()]
